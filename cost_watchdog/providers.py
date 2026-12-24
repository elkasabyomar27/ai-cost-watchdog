"""Backends the proxy can forward to: a free mock, or any OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
import uuid
from dataclasses import dataclass, field
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx

from .cache import sse
from .config import load_env
from .fingerprint import estimate_prompt_tokens, message_text
from .pricing import lookup


@dataclass
class ProviderResult:
    status_code: int
    body: dict[str, Any]
    input_tokens: int
    output_tokens: int
    headers: dict[str, str] = field(default_factory=dict)


# Upstream response headers worth passing back to the caller, so its SDK can
# back off properly (the OpenAI SDKs honor retry-after) and see its quotas.
FORWARDED_HEADERS = ("retry-after", "retry-after-ms")
FORWARDED_PREFIXES = ("x-ratelimit-",)


def forwarded_headers(headers: httpx.Headers) -> dict[str, str]:
    return {k: v for k, v in headers.items()
            if k.lower() in FORWARDED_HEADERS or k.lower().startswith(FORWARDED_PREFIXES)}


@dataclass
class StreamOpen:
    """The start of a streamed reply: either raw SSE bytes to relay, or an error body."""

    status_code: int
    chunks: AsyncIterator[bytes] | None = None
    error_body: dict[str, Any] | None = None
    headers: dict[str, str] = field(default_factory=dict)


class Provider(Protocol):
    name: str

    async def chat(self, body: dict[str, Any], headers: dict[str, str]) -> ProviderResult: ...

    async def stream(self, body: dict[str, Any], headers: dict[str, str]) -> StreamOpen: ...


_LOREM = (
    "This is a mock response from AI cost watchdog. No real model was called, "
    "so this costs nothing, but the proxy still logs tokens and an estimated "
    "cost as if it were real. "
).split()


def simulated_latency_s(model: str, output_tokens: int) -> float:
    """Fake latency: a fixed start-up cost plus time per output token, slower for big models."""
    found = lookup(model)
    slow = found is not None and found[1].tier == "expensive"
    return (0.25 if slow else 0.08) + output_tokens * (0.0015 if slow else 0.0005)


class MockProvider:
    """Returns OpenAI-shaped responses without calling anyone.

    Output length is deterministic for a given request (so duplicate calls look
    identical) and capped by ``max_tokens``. Latency is simulated and scales
    with model tier; set MOCK_LATENCY_SCALE=0 to turn it off.
    """

    name = "mock"

    def __init__(self, latency_scale: float | None = None):
        if latency_scale is None:
            latency_scale = float(os.environ.get("MOCK_LATENCY_SCALE", "1"))
        self.latency_scale = latency_scale

    @staticmethod
    def _plan(body: dict[str, Any]) -> tuple[str, list[dict[str, Any]], int, int]:
        model = body.get("model", "gpt-4o-mini")
        messages = body.get("messages", [])
        input_tokens = estimate_prompt_tokens(messages)
        seed = int(hashlib.md5(repr(messages).encode()).hexdigest(), 16)
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        spread = max(380, int(int(max_tokens or 0) * 0.9))
        output_tokens = 20 + seed % spread
        if max_tokens:
            output_tokens = min(output_tokens, int(max_tokens))
        return model, messages, input_tokens, output_tokens

    @staticmethod
    def _content(messages: list[dict[str, Any]], output_tokens: int) -> str:
        last = message_text(messages[-1]) if messages else ""
        words = (_LOREM * (output_tokens // len(_LOREM) + 1))[: max(1, output_tokens)]
        return f"[mock answer to: {last[:60]!r}] " + " ".join(words)

    async def stream(self, body: dict[str, Any], headers: dict[str, str]) -> StreamOpen:
        model, messages, input_tokens, output_tokens = self._plan(body)
        content = self._content(messages, output_tokens)
        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        delay = simulated_latency_s(model, output_tokens) * self.latency_scale

        async def chunks() -> AsyncIterator[bytes]:
            base = {
                "id": f"chatcmpl-mock-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
            }
            words = content.split(" ")
            pieces = [" ".join(words[i : i + 4]) + " " for i in range(0, len(words), 4)]
            yield sse({**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]})
            for piece in pieces:
                if delay > 0:
                    await asyncio.sleep(delay / len(pieces))
                yield sse({**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]})
            yield sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
            if include_usage:
                usage = {"prompt_tokens": input_tokens, "completion_tokens": output_tokens,
                         "total_tokens": input_tokens + output_tokens}
                yield sse({**base, "choices": [], "usage": usage})
            yield sse("[DONE]")

        return StreamOpen(200, chunks())

    async def chat(self, body: dict[str, Any], headers: dict[str, str]) -> ProviderResult:
        model, messages, input_tokens, output_tokens = self._plan(body)
        if self.latency_scale > 0:
            await asyncio.sleep(simulated_latency_s(model, output_tokens) * self.latency_scale)

        content = self._content(messages, output_tokens)
        response = {
            "id": f"chatcmpl-mock-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": input_tokens,
                "completion_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        }
        return ProviderResult(200, response, input_tokens, output_tokens)


class OpenAICompatibleProvider:
    """Forwards the request unchanged to an OpenAI-compatible API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120,
        name: str = "openai",
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self.name = name
        self.transport = transport  # tests inject a fake transport here
        self.base_url = (base_url or os.environ.get("UPSTREAM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("UPSTREAM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout

    @property
    def uses_caller_key(self) -> bool:
        """True when requests are authorized (and billed) with each caller's own key."""
        return not self.api_key

    def _headers(self, headers: dict[str, str]) -> dict[str, str]:
        # Use the server's key if it has one, otherwise pass the caller's key through.
        auth = f"Bearer {self.api_key}" if self.api_key else headers.get("authorization", "")
        return {"Authorization": auth, "Content-Type": "application/json"}

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout, transport=self.transport)

    @staticmethod
    def _json_or_error(resp: httpx.Response) -> dict[str, Any]:
        try:
            return resp.json()
        except ValueError:
            return {"error": {"message": resp.text[:500], "type": "upstream_error"}}

    async def stream(self, body: dict[str, Any], headers: dict[str, str]) -> StreamOpen:
        client = self._client()
        try:
            request = client.build_request(
                "POST", f"{self.base_url}/chat/completions", json=body, headers=self._headers(headers)
            )
            resp = await client.send(request, stream=True)
        except BaseException:
            await client.aclose()
            raise
        if resp.status_code >= 400:
            await resp.aread()
            await resp.aclose()
            await client.aclose()
            return StreamOpen(resp.status_code, error_body=self._json_or_error(resp),
                              headers=forwarded_headers(resp.headers))

        async def chunks() -> AsyncIterator[bytes]:
            try:
                async for chunk in resp.aiter_bytes():
                    yield chunk
            finally:
                await resp.aclose()
                await client.aclose()

        return StreamOpen(resp.status_code, chunks(), headers=forwarded_headers(resp.headers))

    async def chat(self, body: dict[str, Any], headers: dict[str, str]) -> ProviderResult:
        async with self._client() as client:
            resp = await client.post(f"{self.base_url}/chat/completions", json=body, headers=self._headers(headers))
        data = self._json_or_error(resp)
        usage = data.get("usage") or {}
        input_tokens = usage.get("prompt_tokens")
        if input_tokens is None:
            input_tokens = estimate_prompt_tokens(body.get("messages", []))
        output_tokens = usage.get("completion_tokens") or 0
        return ProviderResult(resp.status_code, data, int(input_tokens), int(output_tokens),
                              forwarded_headers(resp.headers))


GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def groq_provider() -> OpenAICompatibleProvider:
    key = os.environ.get("GROQ_API_KEY")
    if not key:
        raise RuntimeError("WATCHDOG_PROVIDER=groq needs GROQ_API_KEY (put it in .env)")
    return OpenAICompatibleProvider(base_url=GROQ_BASE_URL, api_key=key, name="groq")


def provider_from_env() -> Provider:
    load_env()
    kind = os.environ.get("WATCHDOG_PROVIDER", "mock").lower()
    if kind == "mock":
        return MockProvider()
    if kind == "groq":
        return groq_provider()
    if kind in ("openai", "upstream"):
        return OpenAICompatibleProvider()
    raise ValueError(f"Unknown WATCHDOG_PROVIDER={kind!r}; use 'mock', 'groq' or 'openai'")
