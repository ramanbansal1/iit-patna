"""Hybrid retrieval: dense vector search + BM25 sparse search, fused with RRF."""

from typing import Any

import bm25s

from config import APP_CONFIG
from vectorstore import scroll_chunks, search

# Cache the BM25 index; rebuilt only when the chunk count changes.
_cache: dict[str, Any] = {"count": -1, "ids": [], "bm25": None}


def _get_bm25_index() -> tuple[list[str], Any]:
    """Build (or reuse) a bm25s index over all stored chunks."""
    points = scroll_chunks()
    ids = [p["id"] for p in points]

    if _cache["bm25"] is not None and _cache["count"] == len(points):
        return _cache["ids"], _cache["bm25"]

    texts = [p["payload"].get("text", "") for p in points]
    if not texts:
        _cache.update({"count": 0, "ids": [], "bm25": None})
        return [], None

    corpus_tokens = bm25s.tokenize(texts, stopwords="english", show_progress=False)
    bm25 = bm25s.BM25()
    bm25.index(corpus_tokens)

    _cache.update({"count": len(points), "ids": ids, "bm25": bm25})
    return ids, bm25


def _sparse_search(query: str, top_n: int) -> list[dict[str, Any]]:
    """BM25 search over all chunks. Returns ranked hits with bm25 scores."""
    ids, bm25 = _get_bm25_index()
    if bm25 is None or not ids:
        return []

    query_tokens = bm25s.tokenize([query], stopwords="english", show_progress=False)
    results, scores = bm25.retrieve(query_tokens, k=min(top_n, len(ids)), show_progress=False)

    hits = []
    for rank, (idx, score) in enumerate(zip(results[0], scores[0])):
        hits.append({"id": ids[int(idx)], "bm25_score": float(score), "rank": rank + 1})
    return hits


def hybrid_search(query: str, top_k: int | None = None, top_n: int | None = None) -> list[dict[str, Any]]:
    """Retrieve with dense + sparse search and fuse rankings via RRF.

    Returns up to ``top_k`` hits sorted by reciprocal rank fusion score.
    """
    k = top_k or APP_CONFIG.chat_top_k
    n = top_n or APP_CONFIG.retrieval_top_n
    rrf_k = APP_CONFIG.rrf_k

    dense_hits = search(query, top_k=n)
    sparse_hits = _sparse_search(query, n)

    # Payload lookup by point id (dense hits already carry payload fields).
    payloads: dict[str, dict[str, Any]] = {}
    for point in scroll_chunks():
        payloads[point["id"]] = point["payload"]

    rrf_scores: dict[str, float] = {}
    vector_scores: dict[str, float] = {}
    bm25_scores: dict[str, float] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        pid = hit["id"]
        rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        vector_scores[pid] = hit.get("score", 0.0)

    for hit in sparse_hits:
        pid = hit["id"]
        rrf_scores[pid] = rrf_scores.get(pid, 0.0) + 1.0 / (rrf_k + hit["rank"])
        bm25_scores[pid] = hit["bm25_score"]

    fused = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:k]

    results = []
    for pid, rrf_score in fused:
        payload = payloads.get(pid, {})
        results.append(
            {
                "id": pid,
                "rrf_score": rrf_score,
                "vector_score": vector_scores.get(pid),
                "bm25_score": bm25_scores.get(pid),
                "source_id": payload.get("source_id"),
                "chunk_index": payload.get("chunk_index"),
                "text": payload.get("text", ""),
                **{
                    k2: v
                    for k2, v in payload.items()
                    if k2 not in {"source_id", "chunk_index", "text"}
                },
            }
        )
    return results
