"""Backends the proxy can forward to: a free mock, or any OpenAI-compatible API."""

from __future__ import annotations

import asyncio
import hashlib
import os
import time
import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .config import load_env
from .fingerprint import estimate_prompt_tokens, message_text
from .pricing import lookup


@dataclass
class ProviderResult:
    status_code: int
    body: dict[str, Any]
    input_tokens: int
    output_tokens: int


class Provider(Protocol):
    name: str

    async def chat(self, body: dict[str, Any], headers: dict[str, str]) -> ProviderResult: ...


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

    async def chat(self, body: dict[str, Any], headers: dict[str, str]) -> ProviderResult:
        model = body.get("model", "gpt-4o-mini")
        messages = body.get("messages", [])
        input_tokens = estimate_prompt_tokens(messages)

        seed = int(hashlib.md5(repr(messages).encode()).hexdigest(), 16)
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens")
        spread = max(380, int(int(max_tokens or 0) * 0.9))
        output_tokens = 20 + seed % spread
        if max_tokens:
            output_tokens = min(output_tokens, int(max_tokens))

        if self.latency_scale > 0:
            await asyncio.sleep(simulated_latency_s(model, output_tokens) * self.latency_scale)

        last = message_text(messages[-1]) if messages else ""
        words = [w for w in (_LOREM * (output_tokens // len(_LOREM) + 1))][: max(1, output_tokens)]
        content = f"[mock answer to: {last[:60]!r}] " + " ".join(words)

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
    ):
        self.name = name
        self.base_url = (base_url or os.environ.get("UPSTREAM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.environ.get("UPSTREAM_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.timeout = timeout

    async def chat(self, body: dict[str, Any], headers: dict[str, str]) -> ProviderResult:
        # Use the server's key if it has one, otherwise pass the caller's key through.
        auth = f"Bearer {self.api_key}" if self.api_key else headers.get("authorization", "")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=body,
                headers={"Authorization": auth, "Content-Type": "application/json"},
            )
        try:
            data = resp.json()
        except ValueError:
            data = {"error": {"message": resp.text[:500], "type": "upstream_error"}}
        usage = data.get("usage") or {}
        input_tokens = usage.get("prompt_tokens")
        if input_tokens is None:
            input_tokens = estimate_prompt_tokens(body.get("messages", []))
        output_tokens = usage.get("completion_tokens") or 0
        return ProviderResult(resp.status_code, data, int(input_tokens), int(output_tokens))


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
