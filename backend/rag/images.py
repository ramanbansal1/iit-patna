"""Extract image URLs from HTML or Markdown content."""

import re
from urllib.parse import urljoin

_IMG_TAG_RE = re.compile(r"<img[^>]+src=[\"']([^\"']+)[\"']", re.IGNORECASE)
_MD_IMG_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)[^)]*\)")


def extract_image_urls(content: str, base_url: str | None = None) -> list[str]:
    """Return absolute image URLs found in *content*.

    Handles ``<img src="...">`` tags and Markdown ``![alt](url)`` syntax.
    Relative URLs are resolved against *base_url*; ``data:`` URIs are skipped.
    """
    if not content:
        return []

    urls: list[str] = []
    for match in _IMG_TAG_RE.findall(content) + _MD_IMG_RE.findall(content):
        url = match.strip()
        if not url or url.startswith("data:"):
            continue
        if base_url:
            url = urljoin(base_url, url)
        if url not in urls:
            urls.append(url)
    return urls
