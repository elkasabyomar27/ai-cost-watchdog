"""OpenAI-compatible proxy that logs the cost of every call.

Supports normal and streamed (``stream: true``) chat completions.

Point an app at it by changing its base URL to http://localhost:8000/v1 and,
optionally, sending an ``X-Feature`` header naming the part of the app that
made the call.

With auto-save switched on for a feature (see autosave.py), identical requests
are answered from a cache and easy calls go to a cheaper model. Response headers
say when that happened.

Run:  python -m uvicorn cost_watchdog.proxy:app --port 8000
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from . import autosave, budgets, db
from .cache import CachedAnswer, ResponseCache, is_usage_chunk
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
    saved_by: str | None = None,
) -> db.CallRecord:
    """Turn one request and its outcome into a row for the log.

    ``saved_by`` marks a call auto-save answered from cache (cost: nothing) or
    rerouted to ``model``. Its row also gets what the model the caller asked for
    would have charged for the same tokens.
    """
    messages = body.get("messages", [])
    cost = cost_usd(model, input_tokens, output_tokens)
    if cost is None:
        cost = 0.0
        if status == "ok":
            status = "unknown_model"
    would_cost = None
    if saved_by:
        would_cost = cost_usd(body["model"], input_tokens, output_tokens)
        if would_cost is None or status == "error":  # a failed call saved nothing
            would_cost = cost
        if saved_by == autosave.CACHE:
            cost = 0.0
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
        saved_by=saved_by,
        requested_model=body["model"] if saved_by else None,
        would_cost_usd=would_cost,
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


@dataclass
class SavePlan:
    """What auto-save does with one call. The default does nothing."""

    use_cache: bool = False
    max_age_s: float = 0.0
    reroute_to: str | None = None
    request_id: tuple[str, ...] = field(default_factory=tuple)

    def key(self, reroute_to: str | None) -> tuple:
        # The answering model is part of the key, so switching routing off also
        # stops the cache from serving the cheaper model's answers.
        return (*self.request_id, reroute_to)

    def upstream_body(self, body: dict[str, Any]) -> dict[str, Any]:
        return {**body, "model": self.reroute_to} if self.reroute_to else body

    def headers(self, body: dict[str, Any]) -> dict[str, str]:
        return {autosave.REROUTE_HEADER: f"{body['model']} -> {self.reroute_to}"} if self.reroute_to else {}

    @property
    def saved_by(self) -> str | None:
        return autosave.REROUTE if self.reroute_to else None


def _plan(prov: Provider, body: dict[str, Any], feature: str, headers: dict[str, str]) -> SavePlan:
    """Decide what auto-save does with this call. Fails open: any problem means a normal call."""
    try:
        settings = autosave.load().for_feature(feature)
        if settings == autosave.OFF:
            return SavePlan()
        request_id = [request_hash(body)]
        if getattr(prov, "uses_caller_key", False):
            # Callers bring their own keys: never answer one from another's cache.
            request_id.append(hashlib.sha256(headers.get("authorization", "").encode()).hexdigest())
        return SavePlan(
            use_cache=settings.cache,
            max_age_s=settings.cache_minutes * 60,
            reroute_to=autosave.cheaper_model(body) if settings.route else None,
            request_id=tuple(request_id),
        )
    except Exception:  # noqa: BLE001  (a broken autosave file must not take the proxy down)
        log.exception("Auto-save failed; making a normal call")
        return SavePlan()


def _from_cache(cache: ResponseCache, plan: SavePlan, body: dict[str, Any], provider: str, feature: str):
    """The cached response to an identical request, or None. Logs the call it saved."""
    if not plan.use_cache:
        return None
    started = time.perf_counter()
    try:
        answer = cache.get(plan.key(plan.reroute_to), plan.max_age_s)
        headers = plan.headers(body)
        if answer is None and plan.reroute_to:
            # The model the caller asked for may have answered (the reroute failed).
            answer, headers = cache.get(plan.key(None), plan.max_age_s), {}
        if answer is None:
            return None
        headers = {**headers, autosave.CACHE_HEADER: "hit"}
        if body.get("stream"):
            wants_usage = bool((body.get("stream_options") or {}).get("include_usage"))
            response = StreamingResponse(iter(answer.as_events(wants_usage)), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache", **headers})
        else:
            response = JSONResponse(answer.as_body(), headers=headers)
    except Exception:  # noqa: BLE001
        log.exception("Could not replay a cached answer; making a normal call")
        return None
    _safe_log(body, provider, answer.model, feature, answer.input_tokens, answer.output_tokens,
              (time.perf_counter() - started) * 1000, "ok", saved_by=autosave.CACHE)
    return response


def create_app(provider: Provider | None = None) -> FastAPI:
    app = FastAPI(title="AI cost watchdog proxy", version="0.1.0")
    app.state.provider = provider or provider_from_env()
    app.state.cache = ResponseCache()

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
        headers = dict(request.headers)
        cache: ResponseCache = app.state.cache
        plan = _plan(prov, body, feature, headers)
        cached = _from_cache(cache, plan, body, prov.name, feature)
        if cached is not None:
            return cached
        if body.get("stream"):
            return await _stream(prov, body, feature, headers, plan, cache)
        started = time.perf_counter()
        try:
            result = await prov.chat(plan.upstream_body(body), headers)
            if plan.reroute_to and result.status_code >= 400:
                _drop_reroute(plan, body, result.status_code)
                result = await prov.chat(body, headers)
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
            saved_by=plan.saved_by,
        )
        if ok and plan.use_cache and result.body.get("choices"):
            cache.put(plan.key(plan.reroute_to),
                      CachedAnswer(model, result.input_tokens, result.output_tokens, body=result.body))
        return JSONResponse(status_code=result.status_code, content=result.body,
                            headers={**result.headers, **plan.headers(body)})

    return app


def _drop_reroute(plan: SavePlan, body: dict[str, Any], status_code: int) -> None:
    """The cheaper model refused the call: go back to the one the caller asked for."""
    log.warning("Reroute %s -> %s failed with HTTP %s; using the requested model",
                body["model"], plan.reroute_to, status_code)
    plan.reroute_to = None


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


async def _stream(prov: Provider, body: dict[str, Any], feature: str, headers: dict[str, str],
                  plan: SavePlan, cache: ResponseCache):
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
        opened = await prov.stream(plan.upstream_body(upstream_body), headers)
        if plan.reroute_to and opened.chunks is None:
            _drop_reroute(plan, body, opened.status_code)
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
        model = plan.reroute_to or body["model"]
        text: list[str] = []
        kept: list[dict[str, Any]] = []  # chunks to cache
        failed = False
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
                        failed = failed or bool(obj.get("error"))
                        if plan.use_cache:
                            kept.append(obj)
                        # Groq puts usage under x_groq; OpenAI puts it at the top level.
                        found = obj.get("usage") or (obj.get("x_groq") or {}).get("usage")
                        if found:
                            usage = found
                        for choice in obj.get("choices") or []:
                            text.append((choice.get("delta") or {}).get("content") or "")
                        if is_usage_chunk(obj) and not caller_wants_usage:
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
            _safe_log(body, prov.name, model, feature, int(input_tokens), int(output_tokens), latency, status,
                      saved_by=plan.saved_by)
            # Only a complete answer is worth repeating.
            if plan.use_cache and status == "ok" and not failed and any(c.get("choices") for c in kept):
                cache.put(plan.key(plan.reroute_to),
                          CachedAnswer(model, int(input_tokens), int(output_tokens), chunks=kept))

    return StreamingResponse(relay(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", **opened.headers, **plan.headers(body)})


def _safe_log(body, provider, model, feature, input_tokens, output_tokens, latency_ms, status,
              saved_by=None) -> None:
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
            saved_by=saved_by,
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
