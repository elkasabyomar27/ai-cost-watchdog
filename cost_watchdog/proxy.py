"""OpenAI-compatible proxy that logs the cost of every call.

Supports normal and streamed (``stream: true``) chat completions.

Point an app at it by changing its base URL to http://localhost:8000/v1 and,
optionally, sending an ``X-Feature`` header naming the part of the app that
made the call.

Run:  python -m uvicorn cost_watchdog.proxy:app --port 8000
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import budgets, db
from .fingerprint import estimate_prompt_tokens, estimate_tokens, prefix_hash, prefix_text, prompt_preview, request_hash
from .pricing import PRICES, cost_usd
from .providers import Provider, provider_from_env

log = logging.getLogger("watchdog")

FEATURE_HEADER = "x-feature"
DEFAULT_FEATURE = "untagged"


def build_record(
    *,
    body: dict[str, Any],
    provider: str,
    model: str,
    feature: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    status: str = "ok",
    ts: datetime | None = None,
) -> db.CallRecord:
    """Turn one request and its outcome into a row for the log."""
    messages = body.get("messages", [])
    cost = cost_usd(model, input_tokens, output_tokens)
    if cost is None:
        cost = 0.0
        if status == "ok":
            status = "unknown_model"
    return db.CallRecord(
        ts=(ts or datetime.now(timezone.utc)).isoformat(),
        provider=provider,
        model=model,
        feature=feature,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=round(latency_ms, 1),
        cost_usd=cost,
        status=status,
        prompt_preview=prompt_preview(messages),
        prefix_hash=prefix_hash(messages),
        prefix_tokens=estimate_tokens(prefix_text(messages)),
        request_hash=request_hash(body),
    )


def _error(
    status: int, message: str, kind: str = "invalid_request_error", headers: dict[str, str] | None = None
) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind}}, headers=headers)


def _budget_block(feature: str) -> JSONResponse | None:
    """A 429 if an enforced budget covering this feature is used up. Fails open."""
    try:
        status = budgets.blocking_budget(feature)
    except Exception:  # noqa: BLE001  (a broken budgets file must not take the proxy down)
        log.exception("Budget check failed; letting the call through")
        return None
    if status is None:
        return None
    b = status.budget
    return _error(
        429,
        f"Budget '{b.name}' is used up: {budgets.money(status.spent_usd)} of {budgets.money(b.limit_usd)} "
        f"{budgets.THIS[b.period]}. Calls for feature '{feature}' are blocked until the {b.period} resets (UTC).",
        "budget_exceeded",
        # The OpenAI SDKs retry 429s by default; retrying cannot help until the period resets.
        headers={"x-should-retry": "false"},
    )


def create_app(provider: Provider | None = None) -> FastAPI:
    app = FastAPI(title="AI cost watchdog proxy", version="0.1.0")
    app.state.provider = provider or provider_from_env()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "provider": app.state.provider.name}

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [{"id": name, "object": "model", "owned_by": "watchdog-price-table"} for name in PRICES],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "Request body must be JSON.")
        if not isinstance(body, dict) or not body.get("model") or not isinstance(body.get("messages"), list):
            return _error(400, "Body needs 'model' and a 'messages' list.")
        feature = request.headers.get(FEATURE_HEADER) or DEFAULT_FEATURE
        blocked = _budget_block(feature)
        if blocked is not None:
            return blocked
        prov: Provider = app.state.provider
        if body.get("stream"):
            return await _stream(prov, body, feature, dict(request.headers))
        started = time.perf_counter()
        try:
            result = await prov.chat(body, dict(request.headers))
        except httpx.HTTPError as exc:
            latency = (time.perf_counter() - started) * 1000
            _safe_log(body, prov.name, body["model"], feature, 0, 0, latency, "error")
            return _error(502, f"Upstream request failed: {exc.__class__.__name__}", "upstream_error")
        latency = (time.perf_counter() - started) * 1000

        ok = 200 <= result.status_code < 300
        # Log the model the provider says it used (it may be a dated variant).
        model = (result.body.get("model") or body["model"]) if ok else body["model"]
        _safe_log(
            body,
            prov.name,
            model,
            feature,
            result.input_tokens if ok else 0,
            result.output_tokens if ok else 0,
            latency,
            "ok" if ok else "error",
        )
        return JSONResponse(status_code=result.status_code, content=result.body, headers=result.headers)

    return app


def _parse_event(event: bytes) -> dict[str, Any] | None:
    """The JSON payload of one SSE event, or None for [DONE], comments and junk."""
    data = b"".join(line[5:].strip() for line in event.split(b"\n") if line.startswith(b"data:"))
    if not data or data == b"[DONE]":
        return None
    try:
        obj = json.loads(data)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


async def _stream(prov: Provider, body: dict[str, Any], feature: str, headers: dict[str, str]):
    """Relay a streamed reply event by event, and log its cost when it ends.

    To get exact token counts the proxy asks the provider to append a usage
    chunk (stream_options.include_usage). If the caller did not ask for that
    chunk itself, it is dropped before reaching the caller, so the stream looks
    exactly as the caller requested.
    """
    caller_wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
    upstream_body = {**body, "stream_options": {**(body.get("stream_options") or {}), "include_usage": True}}

    started = time.perf_counter()
    try:
        opened = await prov.stream(upstream_body, headers)
    except httpx.HTTPError as exc:
        _safe_log(body, prov.name, body["model"], feature, 0, 0, (time.perf_counter() - started) * 1000, "error")
        return _error(502, f"Upstream request failed: {exc.__class__.__name__}", "upstream_error")
    if opened.chunks is None:
        _safe_log(body, prov.name, body["model"], feature, 0, 0, (time.perf_counter() - started) * 1000, "error")
        return JSONResponse(status_code=opened.status_code, content=opened.error_body or {}, headers=opened.headers)

    async def relay():
        buf = b""
        usage: dict[str, Any] | None = None
        model = body["model"]
        text: list[str] = []
        finished = False
        status = "incomplete"  # until the stream ends normally
        try:
            async for chunk in opened.chunks:
                buf = (buf + chunk).replace(b"\r\n", b"\n")
                while b"\n\n" in buf:
                    event, buf = buf.split(b"\n\n", 1)
                    obj = _parse_event(event)
                    forward = True
                    if obj is not None:
                        model = obj.get("model") or model
                        # Groq puts usage under x_groq; OpenAI puts it at the top level.
                        found = obj.get("usage") or (obj.get("x_groq") or {}).get("usage")
                        if found:
                            usage = found
                        for choice in obj.get("choices") or []:
                            text.append((choice.get("delta") or {}).get("content") or "")
                        if obj.get("choices") == [] and obj.get("usage") and not caller_wants_usage:
                            forward = False
                    elif b"[DONE]" in event:
                        finished = True
                    if forward:
                        yield event + b"\n\n"
            if buf.strip():
                yield buf
            if finished:
                status = "ok"
        except httpx.HTTPError:
            status = "error"
        finally:
            input_tokens = (usage or {}).get("prompt_tokens")
            if input_tokens is None:
                input_tokens = estimate_prompt_tokens(body["messages"])
            output_tokens = (usage or {}).get("completion_tokens")
            if output_tokens is None:
                output_tokens = estimate_tokens("".join(text))
            latency = (time.perf_counter() - started) * 1000
            _safe_log(body, prov.name, model, feature, int(input_tokens), int(output_tokens), latency, status)

    return StreamingResponse(relay(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", **opened.headers})


def _safe_log(body, provider, model, feature, input_tokens, output_tokens, latency_ms, status) -> None:
    """Write the log row; never let a logging failure break the caller's request."""
    try:
        record = build_record(
            body=body,
            provider=provider,
            model=model,
            feature=feature,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            status=status,
        )
        db.insert_call(record)
    except Exception:  # noqa: BLE001
        log.exception("Failed to log call")
        return
    try:
        budgets.check_in_background()
    except Exception:  # noqa: BLE001
        log.exception("Failed to start budget check")


app = create_app()
