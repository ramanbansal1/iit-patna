"""Simple keyword/noun extraction for source metadata."""

import re
from collections import Counter

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z'\-]{2,}")

STOPWORDS = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can", "had",
    "her", "was", "one", "our", "out", "day", "get", "has", "him", "his",
    "how", "its", "may", "new", "now", "old", "see", "two", "way", "who",
    "did", "let", "put", "say", "she", "too", "use", "with", "this", "that",
    "from", "have", "been", "were", "they", "will", "would", "there", "their",
    "what", "about", "which", "when", "make", "like", "time", "just", "know",
    "take", "into", "year", "your", "some", "could", "them", "than", "then",
    "also", "over", "such", "only", "other", "these", "those", "each", "more",
}


def extract_nouns(text: str, top_k: int = 10) -> list[str]:
    """Return the most frequent non-stopword terms as approximate nouns."""
    if not text:
        return []
    words = [w.lower() for w in _WORD_RE.findall(text)]
    freq = Counter(w for w in words if w not in STOPWORDS)
    return [word for word, _ in freq.most_common(top_k)]
