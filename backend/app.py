import os
import random
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Literal

import requests
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import APP_CONFIG
from db import Feedback, Source, SourceFile, get_session, init_db
from rag.chunking import chunk_document
from rag.files import (
    extract_text,
    fetch_document_text,
    find_embedded_documents,
    guess_format,
    html_to_markdown,
    sniff_kind,
)
from rag.images import extract_image_urls
from rag.nouns import extract_nouns
from rag.llm import chat as llm_chat
from rag.cactus import describe_image, transcribe_audio
from rag.retrieval import hybrid_search
from rag.websearch import relevant_web_results
from vectorstore import add_chunks

app = FastAPI(title="IIT Patna Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Matches a trailing "Sources:"/"References:"/"Citations" heading line
# (word only, optional colon/markdown) plus everything after it.
_SOURCES_HEADING_RE = re.compile(
    r"\n[ \t]*(?:#{1,6}[ \t]*)?(?:\*\*|__)?(?:sources|references|citations)"
    r"(?:\*\*|__)?[ \t]*:?[ \t]*\n.*\Z",
    re.IGNORECASE | re.DOTALL,
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []
    source_id: str | None = None


class SourceRequest(BaseModel):
    type: str
    author_or_collection: str | None = None
    coverage: str | None = None
    format: str | None = None
    source_input_type: Literal["link", "text", "file"] = "link"
    source_link: str | None = None
    source_text: str | None = None
    description: str | None = None


@app.on_event("startup")
def startup() -> None:
    try:
        init_db()
    except Exception as e:
        print(f"Warning: could not initialize Postgres ({e}). /source will fail until DB is reachable.")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat")
def chat(req: ChatRequest):
    """Embed the user message and return hybrid (vector + BM25/RRF) results."""
    hits = hybrid_search(req.message, top_k=APP_CONFIG.chat_top_k)

    # Resolve source links and images from Postgres via the shared source UUID.
    link_map: dict[str, str] = {}
    image_map: dict[str, list[str]] = {}
    if hits:
        session = get_session()
        try:
            source_ids = []
            for hit in hits:
                sid = hit.get("source_id")
                if sid:
                    try:
                        source_ids.append(uuid.UUID(str(sid)))
                    except ValueError:
                        pass
            if source_ids:
                rows = (
                    session.query(Source.id, Source.source_link, Source.image_urls)
                    .filter(Source.id.in_(source_ids))
                    .all()
                )
                link_map = {str(r.id): r.source_link for r in rows if r.source_link}
                image_map = {str(r.id): r.image_urls or [] for r in rows}
        finally:
            session.close()

    def hit_link(hit: dict) -> str | None:
        return link_map.get(str(hit.get("source_id"))) or hit.get("source_link")

    def hit_images(hit: dict) -> list[str]:
        urls = list(image_map.get(str(hit.get("source_id"))) or hit.get("image_urls") or [])
        # Chunks converted via MarkItDown already embed images as markdown.
        for url in extract_image_urls(hit.get("text", "")):
            if url not in urls:
                urls.append(url)
        return urls

    for hit in hits:
        hit["link"] = hit_link(hit)
        hit["images"] = hit_images(hit)

    web_hits = relevant_web_results(req.message)

    def norm_url(u: str | None) -> str:
        return (u or "").strip().rstrip("/").lower()

    # Group chunk hits into citations: one entry per unique source URL
    # (falling back to source_id / text for sources without a link).
    groups: dict[str, dict] = {}
    group_order: list[str] = []
    for hit in hits:
        link = hit_link(hit)
        key = norm_url(link) or str(hit.get("source_id") or "") or (hit.get("text") or "")[:120]
        if key not in groups:
            groups[key] = {
                "label": hit.get("type") or "Uploaded document",
                "url": link,
                "texts": [],
            }
            group_order.append(key)
        groups[key]["texts"].append(hit.get("text", ""))

    doc_urls = {norm_url(g["url"]) for g in groups.values() if g["url"]}

    citations = []
    context_items = []
    for idx, key in enumerate(group_order, start=1):
        g = groups[key]
        citations.append(
            {"index": idx, "label": g["label"], "url": g["url"], "kind": "document"}
        )
        header = g["label"]
        body = "\n\n".join(t for t in g["texts"] if t)
        context_items.append(f"[{idx}] ({header})\n{body}")

    seen_web_urls = set(doc_urls)
    web_index = len(group_order) + 1
    for w in web_hits:
        wurl = norm_url(w.get("url"))
        if wurl and wurl in seen_web_urls:
            continue
        if wurl:
            seen_web_urls.add(wurl)
        j = web_index
        web_index += 1
        title = w.get("title") or w.get("url") or "web result"
        kind = "wikipedia" if w.get("kind") == "wikipedia" else "web"
        citations.append({"index": j, "label": title, "url": w.get("url"), "kind": kind})
        context_items.append(f"[{j}] ({title})\n{w['text']}")

    if not context_items:
        response = "No relevant information found."
    else:
        try:
            context = "\n\n".join(context_items)
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a helpful assistant for the IIT Patna heritage project. "
                        "Answer the user's question using only the provided context. "
                        "Cite the numbered sources you used with [i] markers. "
                        "Do NOT write your own Sources, References or bibliography "
                        "section and do NOT include URLs or markdown links — "
                        "citations are appended automatically."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {req.message}",
                },
            ]
            response = llm_chat(messages)
            response = _SOURCES_HEADING_RE.sub("", response).rstrip()

            lines = []
            for c in citations:
                label = c["label"]
                if c["kind"] in ("wikipedia", "web"):
                    label = f"[{c['kind'].capitalize()}] {label}"
                line = f"({c['index']}) {label}"
                if c.get("url"):
                    line += f" — {c['url']}"
                lines.append(line)
            response += "\n\nSources:\n" + "\n".join(lines)

            image_urls = []
            for hit in hits:
                for url in hit_images(hit):
                    if url not in image_urls:
                        image_urls.append(url)
            if image_urls:
                response += "\n\nImages:\n" + "\n".join(
                    f"![image {j + 1}]({url})" for j, url in enumerate(image_urls)
                )
        except Exception as e:
            # Fallback: return raw retrieval results if the LLM is unavailable.
            parts = []
            for i, item in enumerate(context_items, start=1):
                c = citations[i - 1]
                part = f"[{i}] {item}"
                if c.get("url"):
                    part += f"\n({i}) {c['url']}"
                parts.append(part)
            fallback_text = "\n\n---\n\n".join(parts)
            image_urls = []
            for hit in hits:
                for url in hit_images(hit):
                    if url not in image_urls:
                        image_urls.append(url)
            if image_urls:
                fallback_text += "\n\nImages:\n" + "\n".join(
                    f"![image {j + 1}]({url})" for j, url in enumerate(image_urls)
                )
            response = f"[LLM unavailable: {e}]\n\n" + fallback_text

    return {"response": response, "results": hits, "citations": citations}


def _store_and_index(
    *,
    heritage_type: str,
    author_or_collection: str | None,
    coverage: str | None,
    source_format: str | None,
    source_input_type: str,
    source_link: str | None,
    source_text: str | None,
    description: str | None,
    content: str,
    detected_format: str | None = None,
    file_record: dict | None = None,
    audio_path: str | None = None,
) -> dict:
    """Chunk, embed, and persist content.

    ``audio_path``: the media file is transcribed with Whistle (Cactus)
    and the transcript is chunked like text. ``content`` may be empty.
    """
    fmt = source_format or detected_format
    if audio_path:
        try:
            transcript = transcribe_audio(audio_path)
            if transcript.strip():
                content = transcript
        except Exception as e:
            content = content or f"[Audio transcription failed: {e}]"
    chunks = chunk_document(content, source_format=fmt) if content.strip() else []
    nouns = extract_nouns(f"{description or ''} {content[:5000]}")
    image_urls = extract_image_urls(
        content, base_url=source_link if source_input_type == "link" else None
    )

    session = get_session()
    try:
        source = Source(
            type=heritage_type,
            author_or_collection=author_or_collection,
            coverage=coverage,
            format=fmt,
            source_input_type=source_input_type,
            source_link=source_link if source_input_type == "link" else None,
            source_text=source_text,
            description=description,
            nouns=nouns,
            image_urls=image_urls,
        )
        session.add(source)
        session.flush()
        source_id = str(source.id)
        if file_record:
            session.add(
                SourceFile(source_id=source.id, **{k: v for k, v in file_record.items() if k != "source_id"})
            )
        session.commit()
    finally:
        session.close()

    metadata = {
        "type": heritage_type,
        "author_or_collection": author_or_collection,
        "coverage": coverage,
        "format": fmt,
        "description": description,
        "nouns": nouns,
        "image_urls": image_urls,
    }
    add_chunks(source_id, chunks, metadata)
    k = min(APP_CONFIG.upload_sample_k, len(chunks))
    sample_chunks = random.sample(chunks, k) if k else []

    return {
        "source_id": source_id,
        "status": "stored",
        "chunk_count": len(chunks),
        "sample_chunks": sample_chunks,
    }


def _fetch_link_content(link: str) -> tuple[str, str | None, str | None]:
    """Fetch a URL and return (text_content, detected_format, audio_path).

    - HTML pages: converted via MarkItDown, plus text extracted from any
      embedded document links (pdf/docx/xlsx/...) found inside the HTML.
    - Direct documents (pdf, docx, ...): downloaded and converted.
    - Audio/video files: saved to the upload dir; the audio tower embeds
      them later (audio_path is returned instead of text).
    """
    resp = requests.get(link, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    resp.raise_for_status()
    data = resp.content
    mime, kind = sniff_kind(data[:8192], link)
    ctype = (resp.headers.get("content-type") or "").lower()

    if kind in {"audio", "video"} or mime.startswith(("audio/", "video/")):
        upload_dir = Path(APP_CONFIG.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        name = Path(link.split("?")[0]).name or "audio.bin"
        stored = upload_dir / f"{uuid.uuid4().hex}_{name}"
        stored.write_bytes(data)
        return "", guess_format(name, mime) or "audio", str(stored)

    if kind == "image" or mime.startswith("image/"):
        upload_dir = Path(APP_CONFIG.upload_dir)
        upload_dir.mkdir(parents=True, exist_ok=True)
        name = Path(link.split("?")[0]).name or "image.bin"
        stored = upload_dir / f"{uuid.uuid4().hex}_{name}"
        stored.write_bytes(data)
        try:
            desc = describe_image(stored)
        except Exception as e:
            desc = f"[Image description failed: {e}]"
        return f"[Image: {link}]\n{desc}", guess_format(name, mime) or "image", None

    if "html" in ctype or kind == "text" and "html" in mime:
        html = data.decode("utf-8", errors="replace")
        content = html_to_markdown(html)
        detected = "md"
        extras = []
        for doc_url in find_embedded_documents(html, link):
            try:
                doc_text = fetch_document_text(doc_url)
                if doc_text.strip():
                    extras.append(f"\n\n--- Embedded document: {doc_url} ---\n{doc_text}")
            except Exception:
                continue
        if extras:
            content += "".join(extras)
        return content, detected, None

    if kind in {"document", "zip", "unknown"} or "pdf" in mime or "word" in mime or "sheet" in mime:
        suffix = Path(link.split("?")[0]).suffix or ".bin"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(data)
            tmp_path = tmp.name
        try:
            text, fmt = extract_text(tmp_path)
            return text, fmt or guess_format(link, mime), None
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    # Plain text or anything else: keep raw, let chunker handle it.
    return data.decode("utf-8", errors="replace"), guess_format(link, mime), None


@app.post("/source")
def add_source(req: SourceRequest):
    """Store source metadata in Postgres and chunks in Qdrant."""
    if req.source_input_type == "file":
        raise HTTPException(status_code=400, detail="Use /source/file for file uploads")

    content: str
    detected_format: str | None = None
    audio_path: str | None = None
    file_record: dict | None = None
    link = req.source_link
    if req.source_input_type == "link":
        if not req.source_link:
            raise HTTPException(status_code=400, detail="Source link is required")
        link = req.source_link.strip()
        if not link.startswith(("http://", "https://")):
            link = "https://" + link
        try:
            content, detected_format, audio_path = _fetch_link_content(link)
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Failed to fetch source link: {e}")
        if audio_path:
            name = Path(link.split("?")[0]).name or "audio.bin"
            file_record = {
                "filename": name,
                "stored_path": audio_path,
                "mime_type": detected_format or "audio/*",
                "kind": "audio",
                "size_bytes": str(Path(audio_path).stat().st_size),
            }
    else:
        if not req.source_text:
            raise HTTPException(status_code=400, detail="Source text is required")
        content = req.source_text

    return _store_and_index(
        heritage_type=req.type,
        author_or_collection=req.author_or_collection,
        coverage=req.coverage,
        source_format=req.format,
        source_input_type=req.source_input_type,
        source_link=link if req.source_input_type == "link" else req.source_link,
        source_text=req.source_text,
        description=req.description,
        content=content,
        detected_format=detected_format,
        file_record=file_record,
        audio_path=audio_path,
    )


@app.post("/source/file")
async def add_source_file(
    file: UploadFile = File(...),
    heritage_type: str = Form(...),
    author_or_collection: str | None = Form(None),
    coverage: str | None = Form(None),
    source_format: str | None = Form(None),
    description: str | None = Form(None),
):
    """Accept an uploaded file, detect its type, extract text, and index it."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    upload_dir = Path(APP_CONFIG.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    stored_path = upload_dir / f"{uuid.uuid4().hex}_{safe_name}"

    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    stored_path.write_bytes(data)

    mime, kind = sniff_kind(data[:8192], safe_name)
    detected_format = guess_format(safe_name, mime)

    if kind in {"audio", "video"} or mime.startswith(("audio/", "video/")):
        file_record = {
            "filename": safe_name,
            "stored_path": str(stored_path),
            "mime_type": mime,
            "kind": "audio",
            "size_bytes": str(len(data)),
        }
        return _store_and_index(
            heritage_type=heritage_type,
            author_or_collection=author_or_collection,
            coverage=coverage,
            source_format=source_format,
            source_input_type="file",
            source_link=None,
            source_text=None,
            description=description,
            content="",
            detected_format=detected_format,
            file_record=file_record,
            audio_path=str(stored_path),
        )

    if kind == "image":
        try:
            content = describe_image(stored_path)
        except Exception as e:
            content = f"[Image description failed: {e}]"
        file_record = {
            "filename": safe_name,
            "stored_path": str(stored_path),
            "mime_type": mime,
            "kind": kind,
            "size_bytes": str(len(data)),
        }
        return _store_and_index(
            heritage_type=heritage_type,
            author_or_collection=author_or_collection,
            coverage=coverage,
            source_format=source_format,
            source_input_type="file",
            source_link=None,
            source_text=None,
            description=description,
            content=content,
            detected_format=detected_format,
            file_record=file_record,
        )

    content, extracted_format = extract_text(stored_path)
    if extracted_format:
        detected_format = extracted_format
    if not content.strip():
        raise HTTPException(
            status_code=422,
            detail=f"Could not extract text from '{safe_name}' (detected: {mime}).",
        )

    file_record = {
        "filename": safe_name,
        "stored_path": str(stored_path),
        "mime_type": mime,
        "kind": kind,
        "size_bytes": str(len(data)),
    }

    return _store_and_index(
        heritage_type=heritage_type,
        author_or_collection=author_or_collection,
        coverage=coverage,
        source_format=source_format,
        source_input_type="file",
        source_link=None,
        source_text=None,
        description=description,
        content=content,
        detected_format=detected_format,
        file_record=file_record,
    )


@app.get("/files")
def list_files():
    """List uploaded source files with their parent source metadata."""
    session = get_session()
    try:
        rows = (
            session.query(SourceFile, Source)
            .join(Source, SourceFile.source_id == Source.id)
            .order_by(SourceFile.created_at.desc())
            .all()
        )
        return {
            "files": [
                {
                    "id": str(f.id),
                    "filename": f.filename,
                    "mime_type": f.mime_type,
                    "kind": f.kind,
                    "size_bytes": int(f.size_bytes) if f.size_bytes else 0,
                    "source_id": str(f.source_id),
                    "source_type": s.type if s else None,
                    "source_link": s.source_link if s else None,
                    "created_at": f.created_at.isoformat() if f.created_at else None,
                }
                for f, s in rows
            ]
        }
    finally:
        session.close()


@app.get("/files/{file_id}/raw")
def get_file_raw(file_id: str):
    """Serve the stored upload for preview/download."""
    from fastapi.responses import FileResponse

    session = get_session()
    try:
        try:
            fid = uuid.UUID(file_id)
        except ValueError:
            raise HTTPException(status_code=404, detail="File not found")
        f = session.query(SourceFile).filter(SourceFile.id == fid).first()
    finally:
        session.close()
    if not f or not Path(f.stored_path).exists():
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(f.stored_path, filename=f.filename)


class FeedbackRequest(BaseModel):
    message: str
    response: str
    rating: Literal["up", "down"]


@app.post("/feedback")
def submit_feedback(req: FeedbackRequest):
    session = get_session()
    try:
        session.add(
            Feedback(message=req.message, response=req.response, rating=req.rating)
        )
        session.commit()
        return {"status": "stored"}
    finally:
        session.close()


@app.get("/sources")
def list_sources():
    session = get_session()
    try:
        rows = session.query(Source).order_by(Source.created_at.desc()).all()
        return {
            "sources": [
                {
                    "id": str(r.id),
                    "type": r.type,
                    "author_or_collection": r.author_or_collection,
                    "coverage": r.coverage,
                    "format": r.format,
                    "source_input_type": r.source_input_type,
                    "source_link": r.source_link,
                    "description": r.description,
                    "nouns": r.nouns or [],
                    "image_urls": r.image_urls or [],
                    "created_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in rows
            ]
        }
    finally:
        session.close()


@app.get("/stats")
def stats():
    session = get_session()
    try:
        rows = session.query(Source).all()
        by_type: dict[str, int] = {}
        by_coverage: dict[str, int] = {}
        with_images = 0
        for r in rows:
            by_type[r.type or "unknown"] = by_type.get(r.type or "unknown", 0) + 1
            by_coverage[r.coverage or "unknown"] = by_coverage.get(r.coverage or "unknown", 0) + 1
            if r.image_urls:
                with_images += 1
        return {
            "total_sources": len(rows),
            "by_type": by_type,
            "by_coverage": by_coverage,
            "sources_with_images": with_images,
        }
    finally:
        session.close()


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
