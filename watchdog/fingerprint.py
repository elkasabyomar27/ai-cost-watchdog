"""Token estimates and request fingerprints used by the logger and waste rules."""

from __future__ import annotations

import hashlib
import json
from typing import Any

# Fields that do not change what the model produces, so they are left out of
# the duplicate-call fingerprint.
_IGNORED_FIELDS = {"stream", "user", "metadata", "stream_options"}


def message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multi-part content: keep the text parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def estimate_tokens(text: str) -> int:
    """Rough estimate: about 4 characters per token for English text."""
    return max(1, len(text) // 4) if text else 0


def estimate_prompt_tokens(messages: list[dict[str, Any]]) -> int:
    # ~4 tokens of overhead per message for role and separators.
    return sum(estimate_tokens(message_text(m)) + 4 for m in messages)


def prefix_text(messages: list[dict[str, Any]]) -> str:
    """The reusable part of a prompt: the system messages, or the first message."""
    system = [message_text(m) for m in messages if m.get("role") in ("system", "developer")]
    if system:
        return "\n".join(system)
    return message_text(messages[0]) if messages else ""


def _sha(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()[:16]


def prefix_hash(messages: list[dict[str, Any]]) -> str:
    return _sha(prefix_text(messages))


def request_hash(body: dict[str, Any]) -> str:
    relevant = {k: v for k, v in body.items() if k not in _IGNORED_FIELDS}
    return _sha(json.dumps(relevant, sort_keys=True, default=str))


def prompt_preview(messages: list[dict[str, Any]], limit: int = 300) -> str:
    """The last user message, shortened, so the dashboard can show what was asked."""
    users = [message_text(m) for m in messages if m.get("role") == "user"]
    text = users[-1] if users else (message_text(messages[-1]) if messages else "")
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."
