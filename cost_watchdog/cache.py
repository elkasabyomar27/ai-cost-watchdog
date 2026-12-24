"""In-memory response cache, and replaying a cached answer as normal or streamed.

``request_hash`` ignores ``stream``, so an answer that arrived as a normal reply
may be asked for again as a stream, and the other way round. An entry keeps the
answer in the form it arrived in and converts it when the other form is needed.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

MAX_ENTRIES = 1000  # oldest answers are dropped first


def sse(obj: dict[str, Any] | str) -> bytes:
    data = obj if isinstance(obj, str) else json.dumps(obj)
    return f"data: {data}\n\n".encode()


@dataclass
class CachedAnswer:
    """One complete, successful answer: a normal reply body, or a stream's chunks."""

    model: str
    input_tokens: int
    output_tokens: int
    body: dict[str, Any] | None = None
    chunks: list[dict[str, Any]] | None = None

    def as_body(self) -> dict[str, Any]:
        return self.body if self.body is not None else _join_chunks(self)

    def as_events(self, include_usage: bool) -> list[bytes]:
        chunks = self.chunks if self.chunks is not None else _split_body(self.body)
        out = [sse(c) for c in chunks if include_usage or not is_usage_chunk(c)]
        return out + [sse("[DONE]")]


class ResponseCache:
    def __init__(self, max_entries: int = MAX_ENTRIES, clock: Callable[[], float] = time.monotonic):
        self.max_entries = max_entries
        self.clock = clock
        self._entries: OrderedDict[Hashable, tuple[float, CachedAnswer]] = OrderedDict()

    def get(self, key: Hashable, max_age_s: float) -> CachedAnswer | None:
        entry = self._entries.get(key)
        if entry is None or self.clock() - entry[0] > max_age_s:
            return None
        return entry[1]

    def put(self, key: Hashable, answer: CachedAnswer) -> None:
        self._entries[key] = (self.clock(), answer)
        self._entries.move_to_end(key)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)


def is_usage_chunk(chunk: dict[str, Any]) -> bool:
    """The extra final chunk that carries only token counts (stream_options.include_usage)."""
    return chunk.get("choices") == [] and bool(chunk.get("usage"))


def _split_body(body: dict[str, Any]) -> list[dict[str, Any]]:
    """A normal reply as stream chunks: the message, the finish reason, the usage."""
    base = {k: v for k, v in body.items() if k not in ("choices", "usage")}
    base["object"] = "chat.completion.chunk"
    chunks = []
    for choice in body.get("choices") or []:
        delta = {k: v for k, v in (choice.get("message") or {}).items() if v is not None}
        if delta.get("tool_calls"):
            delta["tool_calls"] = [{"index": i, **call} for i, call in enumerate(delta["tool_calls"])]
        index = choice.get("index", 0)
        first = {"index": index, "delta": delta, "finish_reason": None}
        if choice.get("logprobs"):
            first["logprobs"] = choice["logprobs"]
        chunks.append({**base, "choices": [first]})
        chunks.append({**base, "choices": [{"index": index, "delta": {}, "finish_reason": choice.get("finish_reason")}]})
    if body.get("usage"):
        chunks.append({**base, "choices": [], "usage": body["usage"]})
    return chunks


def _merge_tool_calls(calls: dict[int, dict[str, Any]], deltas: list[dict[str, Any]]) -> None:
    for delta in deltas:
        call = calls.setdefault(delta.get("index", 0), {})
        for key, value in delta.items():
            if key == "index" or value is None:
                continue
            if key == "function":
                function = call.setdefault("function", {"name": "", "arguments": ""})
                function["name"] += value.get("name") or ""
                function["arguments"] += value.get("arguments") or ""
            else:
                call[key] = value


def _join_chunks(answer: CachedAnswer) -> dict[str, Any]:
    """Stream chunks as the normal reply they add up to."""
    chunks = answer.chunks or []
    choices: dict[int, dict[str, Any]] = {}
    tool_calls: dict[int, dict[int, dict[str, Any]]] = {}
    usage = None
    for chunk in chunks:
        usage = chunk.get("usage") or (chunk.get("x_groq") or {}).get("usage") or usage
        for part in chunk.get("choices") or []:
            index = part.get("index", 0)
            choice = choices.setdefault(index, {
                "index": index, "message": {"role": "assistant", "content": None}, "finish_reason": None})
            for key, value in (part.get("delta") or {}).items():
                if value is None:
                    continue
                if key == "tool_calls":
                    _merge_tool_calls(tool_calls.setdefault(index, {}), value)
                elif isinstance(value, str) and key != "role":  # content, reasoning, refusal
                    choice["message"][key] = (choice["message"].get(key) or "") + value
                else:
                    choice["message"][key] = value
            for key, tokens in (part.get("logprobs") or {}).items():
                if tokens:
                    logprobs = choice.setdefault("logprobs", {})
                    logprobs[key] = logprobs.get(key, []) + tokens
            choice["finish_reason"] = part.get("finish_reason") or choice["finish_reason"]
    for index, calls in tool_calls.items():
        choices[index]["message"]["tool_calls"] = [calls[i] for i in sorted(calls)]
    base = {k: v for k, v in (chunks[0] if chunks else {}).items() if k not in ("choices", "usage", "x_groq")}
    return {
        **base,
        "object": "chat.completion",
        "model": answer.model,
        "choices": [choices[i] for i in sorted(choices)],
        "usage": usage or {
            "prompt_tokens": answer.input_tokens,
            "completion_tokens": answer.output_tokens,
            "total_tokens": answer.input_tokens + answer.output_tokens,
        },
    }
