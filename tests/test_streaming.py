import json

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from cost_watchdog import db
from cost_watchdog.providers import MockProvider, OpenAICompatibleProvider, sse
from cost_watchdog.proxy import create_app

BODY = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Stream me a story"}], "max_tokens": 60}


def events(text: str) -> list:
    out = []
    for block in text.replace("\r\n", "\n").split("\n\n"):
        block = block.strip()
        if block.startswith("data:"):
            data = block[5:].strip()
            out.append(data if data == "[DONE]" else json.loads(data))
    return out


def stream_raw(client, body, feature="story"):
    with client.stream("POST", "/v1/chat/completions", json=body, headers={"X-Feature": feature}) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        return events(resp.read().decode())


def test_mock_stream_relayed_and_logged_with_exact_usage(temp_db):
    client = TestClient(create_app(MockProvider(latency_scale=0)))
    evs = stream_raw(client, {**BODY, "stream": True})
    assert evs[-1] == "[DONE]"
    chunks = [e for e in evs if e != "[DONE]"]
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    # The caller did not ask for usage, so the proxy's usage chunk is hidden.
    assert not any(c.get("usage") for c in chunks)

    # Logged tokens match what the same request costs without streaming.
    non_stream = client.post("/v1/chat/completions", json=BODY).json()["usage"]
    rows = db.load_calls(temp_db)
    streamed = rows.iloc[0]
    assert streamed.status == "ok"
    assert streamed.feature == "story"
    assert streamed.input_tokens == non_stream["prompt_tokens"]
    assert streamed.output_tokens == non_stream["completion_tokens"]
    assert streamed.cost_usd > 0
    # stream flags are not part of the fingerprint, so these count as duplicates
    assert rows.iloc[0].request_hash == rows.iloc[1].request_hash


def test_usage_chunk_kept_when_caller_asks(temp_db):
    client = TestClient(create_app(MockProvider(latency_scale=0)))
    evs = stream_raw(client, {**BODY, "stream": True, "stream_options": {"include_usage": True}})
    assert any(isinstance(e, dict) and e.get("usage") for e in evs)


def test_openai_sdk_streaming(temp_db):
    client = TestClient(create_app(MockProvider(latency_scale=0)))
    sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=client)
    parts = [
        c.choices[0].delta.content or ""
        for c in sdk.chat.completions.create(**BODY, stream=True)
        if c.choices
    ]
    assert "mock answer" in "".join(parts)
    assert db.load_calls(temp_db).iloc[0].status == "ok"


def _upstream(handler):
    return OpenAICompatibleProvider(base_url="https://up.example/v1", api_key="k", name="groq",
                                    transport=httpx.MockTransport(handler))


def test_upstream_stream_with_groq_style_usage(temp_db):
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        base = {"id": "c1", "object": "chat.completion.chunk", "model": "openai/gpt-oss-20b"}
        payload = b"".join([
            sse({**base, "choices": [{"index": 0, "delta": {"content": "Hello"}}]}),
            sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                 "x_groq": {"usage": {"prompt_tokens": 11, "completion_tokens": 2}}}),
            sse("[DONE]"),
        ]).replace(b"\n\n", b"\r\n\r\n")  # some servers use CRLF
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    client = TestClient(create_app(_upstream(handler)))
    evs = stream_raw(client, {"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "hi"}],
                              "stream": True})
    assert evs[-1] == "[DONE]"
    assert seen["body"]["stream_options"] == {"include_usage": True}
    row = db.load_calls(temp_db).iloc[0]
    assert (row.provider, row.input_tokens, row.output_tokens, row.status) == ("groq", 11, 2, "ok")


def test_upstream_stream_error_passed_through(temp_db):
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "rate limited", "type": "rate_limit"}})

    client = TestClient(create_app(_upstream(handler)))
    resp = client.post("/v1/chat/completions", json={**BODY, "stream": True})
    assert resp.status_code == 429
    assert resp.json()["error"]["message"] == "rate limited"
    assert db.load_calls(temp_db).iloc[0].status == "error"


def test_stream_without_usage_estimates_tokens(temp_db):
    def handler(request):
        base = {"id": "c1", "object": "chat.completion.chunk", "model": "gpt-4o-mini"}
        payload = sse({**base, "choices": [{"index": 0, "delta": {"content": "word " * 40}}]}) + sse("[DONE]")
        return httpx.Response(200, content=payload, headers={"content-type": "text/event-stream"})

    client = TestClient(create_app(_upstream(handler)))
    stream_raw(client, {**BODY, "model": "gpt-4o-mini", "stream": True})
    row = db.load_calls(temp_db).iloc[0]
    assert row.output_tokens == len("word " * 40) // 4
    assert row.status == "ok"


LIMIT_HEADERS = {"retry-after": "7", "x-ratelimit-remaining-tokens": "0", "x-request-id": "secret-ish", "set-cookie": "a=b"}


@pytest.mark.parametrize("stream", [False, True])
def test_rate_limit_headers_forwarded_on_errors(temp_db, stream):
    def handler(request):
        return httpx.Response(429, json={"error": {"message": "slow down"}}, headers=LIMIT_HEADERS)

    resp = TestClient(create_app(_upstream(handler))).post("/v1/chat/completions", json={**BODY, "stream": stream})
    assert resp.status_code == 429
    assert resp.headers["retry-after"] == "7"
    assert resp.headers["x-ratelimit-remaining-tokens"] == "0"
    assert "x-request-id" not in resp.headers and "set-cookie" not in resp.headers


def test_rate_limit_headers_forwarded_on_success(temp_db):
    def handler(request):
        body = {"model": "openai/gpt-oss-20b", "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
        return httpx.Response(200, json=body, headers={"x-ratelimit-remaining-requests": "29"})

    resp = TestClient(create_app(_upstream(handler))).post("/v1/chat/completions", json=BODY)
    assert resp.headers["x-ratelimit-remaining-requests"] == "29"
