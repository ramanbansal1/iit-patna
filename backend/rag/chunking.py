"""Structure-aware token chunking for RAG.

Chunking guidelines (see ``config.ChunkingConfig``):
    - 128-256 tokens per chunk
    - 20-32 tokens of overlap between chunks

Structured documents are split at natural boundaries:
    - Markdown: split at headers, preserving section context
    - HTML: converted to Markdown via MarkItDown, then split at headers
    - Code: split at function/class definitions, preserving imports
    - Tables: kept as single chunks; never split mid-row
"""

import io
import re

import tiktoken
from markitdown import MarkItDown

from config import CHUNKING_CONFIG, ChunkingConfig

# cl100k_base is the encoding used by GPT-4 / GPT-3.5-turbo.
_ENCODING = tiktoken.get_encoding("cl100k_base")
_MD = MarkItDown()

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_TABLE_LINE_RE = re.compile(r"^\s*\|")
_FENCE_RE = re.compile(r"^\s*```")
_DEF_RE = re.compile(r"^(?:async\s+def|def|class)\s+\w+")
_IMPORT_RE = re.compile(r"^(?:import|from)\s+")


def count_tokens(text: str) -> int:
    """Return the number of tokens in *text*."""
    return len(_ENCODING.encode(text))


def _window_chunk(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split *text* into overlapping chunks without breaking words.

    Words (with their trailing whitespace) are packed greedily up to
    *chunk_size* tokens; each new chunk starts with up to *overlap* tokens
    carried over from the previous chunk.
    """
    if not text or not text.strip():
        return []

    overlap = min(overlap, chunk_size - 1)
    words = re.findall(r"\s*\S+", text)
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for word in words:
        word_tokens = count_tokens(word)
        if current and current_tokens + word_tokens > chunk_size:
            chunk = "".join(current).strip()
            if chunk:
                chunks.append(chunk)

            # Carry over a trailing overlap window of whole words.
            tail: list[str] = []
            tail_tokens = 0
            for prev in reversed(current):
                prev_tokens = count_tokens(prev)
                if tail_tokens + prev_tokens > overlap:
                    break
                tail.insert(0, prev)
                tail_tokens += prev_tokens
            current = tail
            current_tokens = tail_tokens

        current.append(word)
        current_tokens += word_tokens

    tail_chunk = "".join(current).strip()
    if tail_chunk:
        chunks.append(tail_chunk)

    return chunks


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown into ``(header_context, body)`` sections.

    ``header_context`` is the path of ancestor headers joined by newlines,
    so each chunk retains its section context.
    """
    sections: list[tuple[str, str]] = []
    stack: dict[int, str] = {}
    current_header = ""
    current_lines: list[str] = []

    def flush() -> None:
        nonlocal current_lines, current_header
        body = "".join(current_lines)
        if current_header or body.strip():
            sections.append((current_header, body))
        current_lines = []

    for line in text.splitlines(keepends=True):
        match = _HEADER_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            stack = {k: v for k, v in stack.items() if k < level}
            stack[level] = match.group(2).strip()
            current_header = "\n".join(stack[k] for k in sorted(stack)) + "\n\n"
        else:
            current_lines.append(line)

    flush()
    return sections


def _split_atomic_blocks(text: str) -> list[tuple[str, str]]:
    """Split text into ``("atomic" | "text", block)`` pairs.

    Atomic blocks (Markdown tables and fenced code blocks) are never split.
    """
    lines = text.splitlines(keepends=True)
    blocks: list[tuple[str, str]] = []
    buf: list[str] = []
    i = 0

    def flush_buf() -> None:
        nonlocal buf
        if buf:
            blocks.append(("text", "".join(buf)))
            buf = []

    while i < len(lines):
        line = lines[i]
        if _FENCE_RE.match(line):
            flush_buf()
            fence = [line]
            i += 1
            while i < len(lines):
                fence.append(lines[i])
                i += 1
                if lines[i - 1].strip().startswith("```") and len(fence) > 1:
                    break
            blocks.append(("atomic", "".join(fence)))
        elif _TABLE_LINE_RE.match(line):
            flush_buf()
            table = [line]
            i += 1
            while i < len(lines) and _TABLE_LINE_RE.match(lines[i]):
                table.append(lines[i])
                i += 1
            blocks.append(("atomic", "".join(table)))
        else:
            buf.append(line)
            i += 1

    flush_buf()
    return blocks


def chunk_markdown(text: str, config: ChunkingConfig | None = None) -> list[str]:
    """Chunk Markdown at headers, preserving section context.

    Tables and fenced code blocks are kept whole; oversized text is
    split with the configured token window and overlap.
    """
    cfg = config or CHUNKING_CONFIG
    chunks: list[str] = []

    for header, body in _split_markdown_sections(text):
        for kind, block in _split_atomic_blocks(body):
            if kind == "atomic":
                chunk = (header + block).strip()
                if chunk:
                    chunks.append(chunk)
            else:
                for piece in _window_chunk(block, cfg.chunk_size, cfg.chunk_overlap):
                    chunk = (header + piece).strip()
                    if chunk:
                        chunks.append(chunk)

    return chunks


def chunk_html(html: str, config: ChunkingConfig | None = None) -> list[str]:
    """Convert HTML to Markdown with MarkItDown, then chunk at headers."""
    from rag.files import clean_html

    result = _MD.convert(io.BytesIO(clean_html(html).encode("utf-8")))
    return chunk_markdown(result.text_content, config)


def chunk_code(code: str, config: ChunkingConfig | None = None) -> list[str]:
    """Chunk source code at function/class definitions.

    Import lines are preserved at the top of every chunk.
    """
    cfg = config or CHUNKING_CONFIG
    lines = code.splitlines(keepends=True)
    imports = "".join(line for line in lines if _IMPORT_RE.match(line))
    body_lines = [line for line in lines if not _IMPORT_RE.match(line)]

    blocks: list[str] = []
    current: list[str] = []
    for line in body_lines:
        if _DEF_RE.match(line) and current:
            blocks.append("".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        blocks.append("".join(current))

    chunks: list[str] = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        if count_tokens(imports + block) <= cfg.chunk_size:
            chunks.append((imports + block).strip())
        else:
            for piece in _window_chunk(block, cfg.chunk_size, cfg.chunk_overlap):
                chunks.append((imports + piece).strip())

    return chunks


def chunk_document(
    text: str,
    config: ChunkingConfig | None = None,
    source_format: str | None = None,
) -> list[str]:
    """Chunk a document, dispatching on its structure.

    Parameters
    ----------
    text:
        Raw document content (HTML, Markdown, code, or plain text).
    config:
        Chunking configuration. Defaults to ``CHUNKING_CONFIG``.
    source_format:
        Optional format hint (e.g. ``"html"``, ``"md"``, ``"py"``).
    """
    fmt = (source_format or "").lower().strip()
    head = text[:500].lower()

    if fmt in {"html", "htm"} or "<html" in head or ("<p" in head and "</" in head):
        return chunk_html(text, config)
    if fmt in {"md", "markdown"} or _HEADER_RE.search(text):
        return chunk_markdown(text, config)
    if fmt in {
        "py", "js", "jsx", "ts", "tsx", "java", "c", "cpp", "h", "go", "rs", "rb", "code"
    } or _DEF_RE.search(text):
        return chunk_code(text, config)
    return _window_chunk(text, (config or CHUNKING_CONFIG).chunk_size, (config or CHUNKING_CONFIG).chunk_overlap)
