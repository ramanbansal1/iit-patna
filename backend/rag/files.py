"""File type detection, text extraction, and embedded-document discovery."""

import mimetypes
import tempfile
from pathlib import Path
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

# Extensions MarkItDown can convert to text/markdown.
DOCUMENT_EXTENSIONS = {
    ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
    ".csv", ".tsv", ".epub", ".odt", ".ods", ".odp", ".rtf",
    ".html", ".htm", ".xml", ".json", ".md", ".txt", ".log",
}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".ogg", ".oga", ".flac", ".m4a", ".aac", ".opus", ".wma"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

MAX_EMBEDDED_DOCS = 3
MAX_DOC_BYTES = 15 * 1024 * 1024

_MAGIC = [
    (b"%PDF", "application/pdf", "pdf"),
    (b"PK\x03\x04", "application/zip", "zip"),  # docx/xlsx/pptx refined by extension
    (b"\x89PNG", "image/png", "image"),
    (b"\xff\xd8\xff", "image/jpeg", "image"),
    (b"GIF8", "image/gif", "image"),
    (b"RIFF", "image/webp", "image"),
    (b"ID3", "audio/mpeg", "audio"),
    (b"OggS", "audio/ogg", "audio"),
    (b"fLaC", "audio/flac", "audio"),
]


def sniff_kind(data: bytes, filename: str = "") -> tuple[str, str]:
    """Return (mime_type, kind) where kind is text|document|image|zip|unknown.

    Detects real content from magic bytes first, then falls back to the
    filename extension and finally a UTF-8/text heuristic.
    """
    ext = Path(filename).suffix.lower()

    # RIFF containers: WAVE = audio, WEBP = image.
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "audio/wav", "audio"
    # ISO BMFF (mp4/mov/m4a): "ftyp" box at offset 4.
    if len(data) > 12 and data[4:8] == b"ftyp":
        if ext in AUDIO_EXTENSIONS:
            return "audio/mp4", "audio"
        return "video/mp4", "video"

    for magic, mime, kind in _MAGIC:
        if data.startswith(magic):
            if kind == "zip":
                # Office Open XML files are zips; decide by extension.
                if ext in {".docx", ".xlsx", ".pptx"}:
                    return mimetypes.guess_type(filename)[0] or mime, "document"
                if ext in IMAGE_EXTENSIONS:
                    return mimetypes.guess_type(filename)[0] or mime, "image"
                return mime, "zip"
            return mime, kind

    guessed, _ = mimetypes.guess_type(filename)
    if ext in AUDIO_EXTENSIONS:
        return guessed or "audio/*", "audio"
    if ext in VIDEO_EXTENSIONS:
        return guessed or "video/*", "video"
    if ext in DOCUMENT_EXTENSIONS:
        return guessed or "text/plain", "document" if ext not in {".txt", ".md", ".csv", ".json", ".xml", ".log"} else "text"
    if ext in IMAGE_EXTENSIONS:
        return guessed or "image/*", "image"

    head = data[:512].lstrip()
    if head.startswith((b"<", b"<!")) or b"<html" in head.lower() or b"<body" in head.lower():
        return "text/html", "text"
    try:
        data[:4096].decode("utf-8")
        return "text/plain", "text"
    except UnicodeDecodeError:
        return "application/octet-stream", "unknown"


# Tags that carry boilerplate (nav menus, accessibility widgets, styles,
# scripts, icons) rather than page content.
_BOILERPLATE_TAGS = (
    "script", "style", "noscript", "svg", "nav", "header", "footer",
    "form", "iframe", "button", "select", "link", "meta",
)


def clean_html(html: str) -> str:
    """Strip boilerplate tags from HTML, keeping the content markup."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_BOILERPLATE_TAGS):
        tag.decompose()
    return str(soup)


def html_to_markdown(html: str) -> str:
    """Convert HTML to Markdown, dropping boilerplate first."""
    import io

    from markitdown import MarkItDown

    result = MarkItDown().convert(io.BytesIO(clean_html(html).encode("utf-8")))
    return result.text_content or ""


def extract_text(path: str | Path) -> tuple[str, str]:
    """Convert a file to text via MarkItDown. Returns (text, detected_format)."""
    from markitdown import MarkItDown

    path = Path(path)
    with open(path, "rb") as f:
        head = f.read(8192)
    mime, kind = sniff_kind(head, path.name)
    fmt = path.suffix.lstrip(".").lower() or mime

    is_html = mime == "text/html" or path.suffix.lower() in {".html", ".htm"}
    if kind == "text" and mime in {"text/plain", "text/markdown"}:
        try:
            return path.read_text(encoding="utf-8", errors="replace"), fmt or "text"
        except Exception:
            pass
    if is_html:
        try:
            return html_to_markdown(path.read_text(encoding="utf-8", errors="replace")), "md"
        except Exception:
            pass

    try:
        result = MarkItDown().convert(str(path))
        return result.text_content or "", fmt
    except Exception:
        # Last resort: raw text decode.
        try:
            return path.read_text(encoding="utf-8", errors="replace"), fmt
        except Exception:
            return "", fmt


def _is_document_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return Path(path).suffix in DOCUMENT_EXTENSIONS


def find_embedded_documents(html: str, base_url: str, limit: int = MAX_EMBEDDED_DOCS) -> list[str]:
    """Find links inside HTML that point to documents (pdf, docx, xlsx, ...)."""
    soup = BeautifulSoup(html, "html.parser")
    urls: list[str] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"].strip())
        if _is_document_url(href) and href not in seen:
            seen.add(href)
            urls.append(href)
        if len(urls) >= limit:
            break
    return urls


def fetch_document_text(url: str, timeout: int = 30) -> str:
    """Download a document URL and extract its text via MarkItDown."""
    resp = requests.get(
        url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"}, stream=True
    )
    resp.raise_for_status()
    data = resp.content
    if len(data) > MAX_DOC_BYTES:
        data = data[:MAX_DOC_BYTES]

    suffix = Path(urlparse(url).path).suffix or ".bin"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(data)
        tmp_path = tmp.name
    try:
        text, _ = extract_text(tmp_path)
        return text
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def html_to_text_fallback(html: str) -> str:
    """Cheap HTML→text when MarkItDown is unavailable."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def guess_format(filename: str, mime: str = "") -> str:
    """Best-effort format label for chunking dispatch."""
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext:
        return ext
    if "html" in mime:
        return "html"
    if "pdf" in mime:
        return "pdf"
    if "word" in mime or "document" in mime:
        return "docx"
    if "sheet" in mime or "excel" in mime:
        return "xlsx"
    return "text"
