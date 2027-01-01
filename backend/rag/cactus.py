"""Cactus Compute wrappers: Whistle (speech→text) and Mirage (image→text).

Models download their weights on first use (~tens of MB) and run locally.
"""

import subprocess
import tempfile
from pathlib import Path

import cactus

_whistle = None
_mirage = None


def _get_whistle():
    global _whistle
    if _whistle is None:
        _whistle = cactus.Whistle()
    return _whistle


def _get_mirage():
    global _mirage
    if _mirage is None:
        _mirage = cactus.Mirage()
    return _mirage


def _to_wav16k(src: str | Path, dst: str | Path) -> Path:
    """Convert any media file to 16kHz mono WAV for Whistle."""
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y", "-i", str(src),
            "-ar", "16000", "-ac", "1", str(dst),
        ],
        check=True,
    )
    return Path(dst)


def transcribe_audio(path: str | Path) -> str:
    """Transcribe an audio/video file to text with Whistle."""
    src = Path(path)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = tmp.name
    try:
        _to_wav16k(src, wav_path)
        result = _get_whistle().transcribe(wav_path)
        if isinstance(result, dict):
            return result.get("text") or ""
        return str(result)
    finally:
        Path(wav_path).unlink(missing_ok=True)


def describe_image(path: str | Path) -> str:
    """Describe an image (and any visible text) with Mirage."""
    return str(_get_mirage().describe(str(path)))
