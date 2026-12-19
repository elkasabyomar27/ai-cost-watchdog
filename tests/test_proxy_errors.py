"""Failure paths: the caller gets a clear error and the call is still logged."""

import httpx
import pytest
from fastapi.testclient import TestClient

from cost_watchdog import db
from cost_watchdog.providers import MockProvider, OpenAICompatibleProvider, sse
from cost_watchdog.proxy import create_app

BODY = {"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "hi"}]}
CHUNK = {"id": "c1", "object": "chat.completion.chunk", "model": "openai/gpt-oss-20b"}


def upstream(handler):
    return TestClient(create_app(OpenAICompatibleProvider(
        base_url="https://up.example/v1", api_key="k", name="groq", transport=httpx.MockTransport(handler))))


@pytest.mark.parametrize("stream", [False, True])
def test_unreachable_upstream_gives_502_and_logs_error(temp_db, stream):
    def handler(request):
        raise httpx.ConnectError("no route")

    resp = upstream(handler).post("/v1/chat/completions", json={**BODY, "stream": stream})
    assert resp.status_code == 502
    assert resp.json()["error"] == {"message": "Upstream request failed: ConnectError", "type": "upstream_error"}
    row = db.load_calls(temp_db).iloc[0]
    assert (row.status, row.cost_usd, row.input_tokens) == ("error", 0, 0)


def test_upstream_error_status_passed_through_and_not_charged(temp_db):
    def handler(request):
        return httpx.Response(400, json={"error": {"message": "model not found"}})

    resp = upstream(handler).post("/v1/chat/completions", json=BODY)
    assert resp.status_code == 400
    assert resp.json()["error"]["message"] == "model not found"
    row = db.load_calls(temp_db).iloc[0]
    assert (row.status, row.cost_usd) == ("error", 0)


def test_non_json_upstream_reply_is_wrapped(temp_db):
    def handler(request):
        return httpx.Response(503, text="<html>Service Unavailable</html>")

    resp = upstream(handler).post("/v1/chat/completions", json=BODY)
    assert resp.status_code == 503
    assert resp.json()["error"]["type"] == "upstream_error"
    assert "Service Unavailable" in resp.json()["error"]["message"]


class BrokenStream(httpx.AsyncByteStream):
    """Sends one event, then the connection drops."""

    async def __aiter__(self):
        yield sse({**CHUNK, "choices": [{"index": 0, "delta": {"content": "Hel"}}]})
        raise httpx.ReadError("connection reset")


def test_stream_dropped_midway_is_logged_as_error_with_estimate(temp_db):
    def handler(request):
        return httpx.Response(200, stream=BrokenStream(), headers={"content-type": "text/event-stream"})

    with upstream(handler).stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}) as resp:
        body = b"".join(resp.iter_bytes())
    assert b"Hel" in body
    row = db.load_calls(temp_db).iloc[0]
    assert row.status == "error"
    assert row.output_tokens >= 1  # estimated from the text that did arrive


def test_stream_without_done_is_incomplete(temp_db):
    def handler(request):
        payload = sse({**CHUNK, "choices": [{"index": 0, "delta": {"content": "Hello"}}]})
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    with upstream(handler).stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}) as resp:
        b"".join(resp.iter_bytes())
    assert db.load_calls(temp_db).iloc[0].status == "incomplete"


def test_junk_events_are_relayed_untouched(temp_db):
    def handler(request):
        payload = b": keep-alive\n\ndata: {not json\n\n" + sse("[DONE]")
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    with upstream(handler).stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}) as resp:
        body = b"".join(resp.iter_bytes())
    assert b": keep-alive" in body and b"{not json" in body
    assert db.load_calls(temp_db).iloc[0].status == "ok"


def mock_client():
    return TestClient(create_app(MockProvider(latency_scale=0)))


def test_non_json_request_rejected(temp_db):
    resp = mock_client().post("/v1/chat/completions", content=b"not json",
                              headers={"content-type": "application/json"})
    assert resp.status_code == 400
    assert len(db.load_calls(temp_db)) == 0


def test_health_and_models():
    c = mock_client()
    assert c.get("/health").json() == {"status": "ok", "provider": "mock"}
    ids = [m["id"] for m in c.get("/v1/models").json()["data"]]
    assert "gpt-4o-mini" in ids and "openai/gpt-oss-20b" in ids
