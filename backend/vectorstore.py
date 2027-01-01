"""Qdrant vector store + embedding model for heritage chunks."""

import uuid
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from config import APP_CONFIG
from embeddings import get_embedder

_client: QdrantClient | None = None
_embedder = None
_vector_size: int | None = None


def _get_client() -> QdrantClient:
    global _client
    if _client is None:
        if APP_CONFIG.qdrant_url:
            _client = QdrantClient(url=APP_CONFIG.qdrant_url)
        else:
            path = Path(APP_CONFIG.qdrant_path)
            path.mkdir(parents=True, exist_ok=True)
            _client = QdrantClient(path=str(path))
    return _client


def _get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = get_embedder()
    return _embedder


def _get_vector_size() -> int:
    global _vector_size
    if _vector_size is None:
        _vector_size = _get_embedder().dimension
    return _vector_size


def _collection_vector_size(client: QdrantClient, name: str) -> int | None:
    try:
        info = client.get_collection(name)
        vectors = info.config.params.vectors
        if isinstance(vectors, dict):
            return next(iter(vectors.values())).size
        return vectors.size
    except Exception:
        return None


def _reembed_collection(client: QdrantClient, name: str) -> None:
    """Re-embed all stored chunks after an embedding-model/dimension change."""
    old_points: list[dict[str, Any]] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=name,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in batch:
            old_points.append({"id": point.id, "payload": point.payload or {}})
        if offset is None:
            break

    client.delete_collection(name)
    client.create_collection(
        collection_name=name,
        vectors_config=VectorParams(size=_get_vector_size(), distance=Distance.COSINE),
    )

    embedder = _get_embedder()
    batch_size = 32
    for start in range(0, len(old_points), batch_size):
        chunk = old_points[start : start + batch_size]
        texts = [str(p["payload"].get("text", "")) for p in chunk]
        prompt = (
            APP_CONFIG.embedding_doc_prefix
            if APP_CONFIG.embedding_backend == "onnx"
            else None
        )
        vectors = embedder.encode(texts, prompt=prompt)
        client.upsert(
            collection_name=name,
            points=[
                PointStruct(id=p["id"], vector=v.tolist(), payload=p["payload"])
                for p, v in zip(chunk, vectors)
            ],
        )
    print(f"Re-embedded {len(old_points)} chunks into '{name}' at {_get_vector_size()}d.")


def _ensure_collection() -> None:
    client = _get_client()
    name = APP_CONFIG.qdrant_collection
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=_get_vector_size(), distance=Distance.COSINE),
        )
        return
    existing = _collection_vector_size(client, name)
    if existing is not None and existing != _get_vector_size():
        print(
            f"Collection '{name}' has {existing}d vectors but the embedding model "
            f"produces {_get_vector_size()}d — re-embedding all chunks."
        )
        _reembed_collection(client, name)


def embed(texts: str | list[str], kind: str = "document") -> list[list[float]]:
    """Embed one or more texts with the configured model.

    ``kind`` selects the task prompt: "document" for stored chunks,
    "query" for search queries.
    """
    embedder = _get_embedder()
    if isinstance(texts, str):
        texts = [texts]
    # Task prefixes are specific to EmbeddingGemma; BGE uses a query
    # instruction; other embedders (cactus) take raw text.
    prompt = None
    if APP_CONFIG.embedding_backend == "onnx":
        prompt = (
            APP_CONFIG.embedding_query_prefix
            if kind == "query"
            else APP_CONFIG.embedding_doc_prefix
        )
    elif APP_CONFIG.embedding_backend in {"roberta", "fastembed"} and kind == "query":
        prompt = APP_CONFIG.embedding_query_instruction
    vectors = embedder.encode(texts, prompt=prompt)
    return [v.tolist() for v in vectors]


def embed_audio(waveforms: list) -> list[list[float]]:
    """Embed 16kHz mono waveforms via the audio tower (EmbeddingGemma 2)."""
    embedder = _get_embedder()
    if not hasattr(embedder, "embed_audio"):
        raise RuntimeError("Configured embedder does not support audio")
    return [v.tolist() for v in embedder.embed_audio(waveforms)]


def add_audio_chunks(
    source_id: str,
    segments: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> int:
    """Upsert pre-embedded audio segments.

    ``segments`` items: {"text": str, "vector": list[float],
    "start": float, "end": float} — times in seconds.
    """
    if not segments:
        return 0
    _ensure_collection()
    client = _get_client()

    points = []
    for idx, seg in enumerate(segments):
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:audio:{idx}"))
        points.append(
            PointStruct(
                id=point_id,
                vector=seg["vector"],
                payload={
                    "source_id": source_id,
                    "chunk_index": idx,
                    "text": seg["text"],
                    "audio_start": seg.get("start"),
                    "audio_end": seg.get("end"),
                    "media_kind": "audio",
                    **metadata,
                },
            )
        )
    client.upsert(collection_name=APP_CONFIG.qdrant_collection, points=points)
    return len(points)


def add_chunks(source_id: str, chunks: list[str], metadata: dict[str, Any]) -> int:
    """Embed and upsert chunks into Qdrant. Returns number of points added."""
    if not chunks:
        return 0
    _ensure_collection()
    client = _get_client()
    vectors = embed(chunks, kind="document")

    points = []
    for idx, (chunk, vector) in enumerate(zip(chunks, vectors)):
        # Deterministic point id derived from the shared source id + chunk index.
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_id}:{idx}"))
        points.append(
            PointStruct(
                id=point_id,
                vector=vector,
                payload={
                    "source_id": source_id,
                    "chunk_index": idx,
                    "text": chunk,
                    **metadata,
                },
            )
        )

    client.upsert(collection_name=APP_CONFIG.qdrant_collection, points=points)
    return len(points)


def search(query: str, top_k: int | None = None) -> list[dict[str, Any]]:
    """Embed *query* and return the top-k matching chunks from Qdrant."""
    _ensure_collection()
    client = _get_client()
    k = top_k or APP_CONFIG.chat_top_k
    vector = embed(query, kind="query")[0]
    result = client.query_points(
        collection_name=APP_CONFIG.qdrant_collection,
        query=vector,
        limit=k,
        with_payload=True,
    )
    hits = result.points
    return [
        {
            "id": str(hit.id),
            "score": hit.score,
            "source_id": hit.payload.get("source_id"),
            "chunk_index": hit.payload.get("chunk_index"),
            "text": hit.payload.get("text", ""),
            **{k2: v for k2, v in hit.payload.items() if k2 not in {"source_id", "chunk_index", "text"}},
        }
        for hit in hits
    ]


def scroll_chunks(batch_size: int = 1000) -> list[dict[str, Any]]:
    """Return all stored chunks (id + payload) for sparse retrieval."""
    _ensure_collection()
    client = _get_client()
    points: list[dict[str, Any]] = []
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=APP_CONFIG.qdrant_collection,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in batch:
            points.append({"id": str(point.id), "payload": point.payload or {}})
        if offset is None:
            break
    return points
