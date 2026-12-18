"""OpenAI-compatible proxy that logs the cost of every call.

Point an app at it by changing its base URL to http://localhost:8000/v1 and,
optionally, sending an ``X-Feature`` header naming the part of the app that
made the call.

Run:  python -m uvicorn cost_watchdog.proxy:app --port 8000
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import db
from .fingerprint import estimate_tokens, prefix_hash, prefix_text, prompt_preview, request_hash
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


def _error(status: int, message: str, kind: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind}})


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
    async def chat_completions(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "Request body must be JSON.")
        if not isinstance(body, dict) or not body.get("model") or not isinstance(body.get("messages"), list):
            return _error(400, "Body needs 'model' and a 'messages' list.")
        if body.get("stream"):
            return _error(400, "Streaming is not supported by AI cost watchdog yet; send stream=false.")

        feature = request.headers.get(FEATURE_HEADER) or DEFAULT_FEATURE
        prov: Provider = app.state.provider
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
        return JSONResponse(status_code=result.status_code, content=result.body)

    return app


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


app = create_app()
