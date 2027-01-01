"""External knowledge retrieval: Wikipedia + DuckDuckGo."""

import re
from typing import Any

import wikipedia
from ddgs import DDGS


def wikipedia_results(query: str, max_results: int = 2, max_chars: int = 2000) -> list[dict[str, Any]]:
    """Return Wikipedia page extracts relevant to *query*."""
    results: list[dict[str, Any]] = []
    try:
        titles = wikipedia.search(query, results=max_results)
    except Exception:
        return results

    for title in titles:
        try:
            page = wikipedia.page(title, auto_suggest=False)
            results.append(
                {
                    "kind": "wikipedia",
                    "title": page.title,
                    "url": page.url,
                    "text": page.content[:max_chars],
                }
            )
        except Exception:
            continue
    return results


def ddg_results(query: str, max_results: int = 5) -> list[dict[str, Any]]:
    """Return DuckDuckGo web results relevant to *query*."""
    results: list[dict[str, Any]] = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append(
                    {
                        "kind": "web",
                        "title": r.get("title", ""),
                        "url": r.get("href") or r.get("url", ""),
                        "text": r.get("body", ""),
                    }
                )
    except Exception:
        pass
    return results


def web_results(query: str) -> list[dict[str, Any]]:
    """Combine Wikipedia and DuckDuckGo results for *query*."""
    return wikipedia_results(query) + ddg_results(query)


_QUERY_WORD_RE = re.compile(r"[a-zA-Z]{4,}")


def relevant_web_results(query: str) -> list[dict[str, Any]]:
    """Web results filtered to those sharing a content word with the query.

    Drops off-topic noise (e.g. a Tiger article for a temple query) and
    dedupes by URL.
    """
    hits = web_results(query)
    words = {w.lower() for w in _QUERY_WORD_RE.findall(query)}
    if not words:
        return hits

    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h in hits:
        url = h.get("url") or ""
        if url and url in seen:
            continue
        text = f"{h.get('title', '')} {h.get('text', '')}".lower()
        if words and not any(w in text for w in words):
            continue
        if url:
            seen.add(url)
        out.append(h)
    return out
