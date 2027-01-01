"""Cohere LLM client for generating answers from retrieved context."""

from typing import Any

import cohere

from config import APP_CONFIG

_client: cohere.ClientV2 | None = None


def _get_client() -> cohere.ClientV2:
    global _client
    if _client is None:
        if not APP_CONFIG.cohere_api_key:
            raise RuntimeError("COHERE_API_KEY is not set")
        _client = cohere.ClientV2(APP_CONFIG.cohere_api_key)
    return _client


def chat(messages: list[dict[str, str]]) -> str:
    """Send messages to Cohere chat and return the assistant's text."""
    response = _get_client().chat(
        model=APP_CONFIG.cohere_model,
        messages=messages,
        max_tokens=APP_CONFIG.cohere_max_tokens,
        temperature=APP_CONFIG.cohere_temperature,
    )
    content = response.message.content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                parts.append(block.get("text", ""))
            else:
                parts.append(getattr(block, "text", str(block)))
        return "".join(parts)
    return str(content)
