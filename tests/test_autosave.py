"""Auto-save: the response cache, model routing, their settings, and the money-saved log."""

import json
import sqlite3

import httpx
import openai
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from cost_watchdog import autosave, db, waste
from cost_watchdog.cache import CachedAnswer, ResponseCache
from cost_watchdog.pricing import cost_usd
from cost_watchdog.providers import OpenAICompatibleProvider, sse
from cost_watchdog.proxy import create_app

CACHE_ON = "[[autosave]]\nfeature = 'faq'\ncache = true\n"
ROUTE_ON = "[[autosave]]\nfeature = 'faq'\nroute = true\n"
BOTH_ON = "[[autosave]]\nfeature = 'faq'\ncache = true\nroute = true\n"
EASY = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Is this spam?"}], "max_tokens": 5}
TOOL_CALL = {"id": "t1", "type": "function", "function": {"name": "find", "arguments": '{"q": 1}'}}


class Upstream:
    """A fake provider that counts the requests that really reach it."""

    def __init__(self, status=200, fail_models=(), message=None, stream_tail=(sse("[DONE]"),), api_key="k"):
        self.requests, self.auth = [], []
        self.status, self.fail_models = status, fail_models
        self.message = message or {"role": "assistant", "content": "Hello there"}
        self.stream_tail = stream_tail
        self.provider = OpenAICompatibleProvider(base_url="https://up.example/v1", api_key=api_key,
                                                 transport=httpx.MockTransport(self.handle))
        self.app = create_app(self.provider)
        self.client = TestClient(self.app)

    @property
    def models(self):
        return [r["model"] for r in self.requests]

    def handle(self, request):
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200 or body["model"] in self.fail_models:
            return httpx.Response(400 if self.status == 200 else self.status, json={"error": {"message": "no"}})
        usage = {"prompt_tokens": 40, "completion_tokens": 4, "total_tokens": 44}
        base = {"id": f"c{len(self.requests)}", "model": body["model"], "created": 1}
        if not body.get("stream"):
            return httpx.Response(200, headers={"x-ratelimit-remaining-requests": "9"}, json={
                **base, "object": "chat.completion", "usage": usage,
                "choices": [{"index": 0, "message": self.message, "finish_reason": "stop"}]})
        base["object"] = "chat.completion.chunk"
        deltas = [{"role": "assistant", "content": ""}]
        if self.message.get("content"):
            deltas += [{"content": "Hello "}, {"content": "there"}]
        for i, call in enumerate(self.message.get("tool_calls", [])):
            args = call["function"]["arguments"]
            deltas += [{"tool_calls": [{"index": i, **call, "function": {**call["function"], "arguments": args[:3]}}]},
                       {"tool_calls": [{"index": i, "function": {"arguments": args[3:]}}]}]
        events = [sse({**base, "choices": [{"index": 0, "delta": d, "finish_reason": None}]}) for d in deltas]
        events.append(sse({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
        events.append(sse({**base, "choices": [], "usage": usage}))
        return httpx.Response(200, content=b"".join([*events, *self.stream_tail]),
                              headers={"content-type": "text/event-stream"})

    def send(self, body=EASY, feature="faq", auth="Bearer a", **extra):
        return self.client.post("/v1/chat/completions", json={**body, **extra},
                                headers={"X-Feature": feature, "Authorization": auth})


def chunks_of(resp):
    assert resp.headers["content-type"].startswith("text/event-stream")
    data = [block[5:].strip() for block in resp.text.split("\n\n") if block.strip()]
    assert data[-1] == "[DONE]"
    return [json.loads(d) for d in data[:-1]]


def text_of(resp, stream):
    if not stream:
        return resp.json()["choices"][0]["message"]["content"]
    return "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks_of(resp) if c["choices"])


# ---- off by default ----

def test_off_without_a_settings_file(temp_db):
    up = Upstream()
    first, second = up.send(), up.send()
    assert up.models == ["gpt-4o", "gpt-4o"]
    for resp in (first, second):
        assert not [h for h in resp.headers if h.startswith("x-watchdog")]
    rows = db.load_calls(temp_db)
    assert rows.saved_by.isna().all() and rows.would_cost_usd.isna().all()


def test_only_the_listed_feature_is_affected(temp_db, autosave_file):
    autosave_file.write_text(BOTH_ON)
    up = Upstream()
    up.send(feature="other"), up.send(feature="other")
    assert up.models == ["gpt-4o", "gpt-4o"]


@pytest.mark.parametrize("text", ["not toml [", "[[autosave]]\nfeature='faq'\ncache='false'"])
def test_broken_settings_make_normal_calls(temp_db, autosave_file, text):
    autosave_file.write_text(text)
    up = Upstream()
    assert up.send().status_code == up.send().status_code == 200
    assert len(up.requests) == 2


def test_example_file_parses_and_matches_the_readme():
    example = autosave.DEFAULT_FILE.with_name("autosave.example.toml")
    config = autosave.parse(example.read_text(encoding="utf-8"))
    assert config.for_feature("faq-bot") == autosave.FeatureSettings(cache=True, cache_minutes=60)
    assert config.for_feature("ticket-classifier") == autosave.FeatureSettings(route=True)
    assert config.for_feature("anything else") == autosave.OFF


@pytest.mark.parametrize("text, error", [
    ("[[autosave]]\ncache=true", "feature is required"),
    ("[[autosave]]\nfeature='a'\ncahce=true", "unknown setting"),
    ("[[autosave]]\nfeature='a'\nroute='yes'", "true or false"),
    ("[[autosave]]\nfeature='a'\ncache_minutes=0", "positive"),
    ("[[autosave]]\nfeature='a'\n[[autosave]]\nfeature='a'", "twice"),
])
def test_settings_errors(text, error):
    with pytest.raises(ValueError, match=error):
        autosave.parse(text)


# ---- cache ----

@pytest.mark.parametrize("first_stream", [False, True])
@pytest.mark.parametrize("second_stream", [False, True])
def test_identical_request_is_answered_from_cache(temp_db, autosave_file, first_stream, second_stream):
    autosave_file.write_text(CACHE_ON)
    up = Upstream()
    first, second = up.send(stream=first_stream), up.send(stream=second_stream)
    assert len(up.requests) == 1
    assert "x-watchdog-cache" not in first.headers
    assert second.headers["x-watchdog-cache"] == "hit"
    assert "x-ratelimit-remaining-requests" not in second.headers  # an old reply's quota would mislead
    assert text_of(first, first_stream) == text_of(second, second_stream) == "Hello there"

    paid, saved = db.load_calls(temp_db).itertuples()
    assert paid.request_hash == saved.request_hash
    assert pd.isna(paid.saved_by) and paid.cost_usd == cost_usd("gpt-4o", 40, 4)
    assert (saved.saved_by, saved.status, saved.cost_usd) == ("cache", "ok", 0)
    assert saved.would_cost_usd == paid.cost_usd


@pytest.mark.parametrize("first_stream", [False, True])
def test_cached_stream_has_usage_only_when_asked(temp_db, autosave_file, first_stream):
    autosave_file.write_text(CACHE_ON)
    up = Upstream()
    up.send(stream=first_stream)
    plain = chunks_of(up.send(stream=True))
    asked = chunks_of(up.send(stream=True, stream_options={"include_usage": True}))
    assert len(up.requests) == 1
    assert not any(c.get("usage") for c in plain)
    assert asked[-1]["usage"]["prompt_tokens"] == 40 and asked[-1]["choices"] == []
    assert plain[-1]["choices"][0]["finish_reason"] == "stop"


@pytest.mark.parametrize("first_stream", [False, True])
def test_cached_tool_calls_survive_conversion(temp_db, autosave_file, first_stream):
    autosave_file.write_text(CACHE_ON)
    second_call = {**TOOL_CALL, "id": "t2"}
    up = Upstream(message={"role": "assistant", "content": None, "tool_calls": [TOOL_CALL, second_call]})
    sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=up.client,
                        default_headers={"X-Feature": "faq"})
    if first_stream:
        list(sdk.chat.completions.create(**EASY, stream=True))
        calls = sdk.chat.completions.create(**EASY).choices[0].message.tool_calls
        got = [(c.id, c.function.name, c.function.arguments) for c in calls]
    else:
        sdk.chat.completions.create(**EASY)
        parts = [t for c in sdk.chat.completions.create(**EASY, stream=True) if c.choices
                 for t in c.choices[0].delta.tool_calls or []]
        assert [t.index for t in parts] == [0, 1]
        got = [(t.id, t.function.name, t.function.arguments) for t in parts]
    assert len(up.requests) == 1
    assert got == [("t1", "find", '{"q": 1}'), ("t2", "find", '{"q": 1}')]


def test_cache_expires_after_the_window(temp_db, autosave_file):
    autosave_file.write_text(CACHE_ON + "cache_minutes = 10\n")
    up = Upstream()
    now = [0.0]
    up.app.state.cache.clock = lambda: now[0]
    up.send()
    now[0] = 600
    assert up.send().headers["x-watchdog-cache"] == "hit"
    now[0] = 601  # measured from when the answer was stored: a hit does not extend it
    assert "x-watchdog-cache" not in up.send().headers
    assert len(up.requests) == 2


def test_different_requests_are_not_mixed_up(temp_db, autosave_file):
    autosave_file.write_text(CACHE_ON)
    up = Upstream()
    up.send(), up.send(temperature=1), up.send(max_tokens=6), up.send(model="gpt-4.1")
    assert len(up.requests) == 4


@pytest.mark.parametrize("stream", [False, True])
def test_errors_are_not_cached(temp_db, autosave_file, stream):
    autosave_file.write_text(CACHE_ON)
    up = Upstream(status=500)
    assert up.send(stream=stream).status_code == up.send(stream=stream).status_code == 500
    assert len(up.requests) == 2


@pytest.mark.parametrize("tail", [(), (sse({"error": {"message": "overloaded"}}), sse("[DONE]"))])
def test_broken_streams_are_not_cached(temp_db, autosave_file, tail):
    autosave_file.write_text(CACHE_ON)
    up = Upstream(stream_tail=tail)
    up.send(stream=True), up.send(stream=True)
    assert len(up.requests) == 2


def test_callers_with_their_own_keys_do_not_share_answers(temp_db, autosave_file, monkeypatch):
    monkeypatch.delenv("UPSTREAM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    autosave_file.write_text(CACHE_ON)
    own_keys, proxy_key = Upstream(api_key=None), Upstream(api_key="k")
    for up in (own_keys, proxy_key):
        up.send(auth="Bearer a"), up.send(auth="Bearer b"), up.send(auth="Bearer a")
    assert len(own_keys.requests) == 2
    assert len(proxy_key.requests) == 1


def test_cache_drops_the_oldest_answer_when_full():
    cache = ResponseCache(max_entries=2, clock=lambda: 0)
    for key in "abc":
        cache.put(key, CachedAnswer(key, 1, 1, body={}))
    assert cache.get("a", 60) is None
    assert cache.get("b", 60).model == "b" and cache.get("c", 60).model == "c"


# ---- routing ----

@pytest.mark.parametrize("stream", [False, True])
def test_easy_call_goes_to_the_cheaper_model(temp_db, autosave_file, stream):
    autosave_file.write_text(ROUTE_ON)
    up = Upstream()
    resp = up.send(stream=stream)
    assert up.models == ["gpt-4o-mini"]
    assert resp.headers["x-watchdog-rerouted"] == "gpt-4o -> gpt-4o-mini"
    row = db.load_calls(temp_db).iloc[0]
    assert (row.saved_by, row.model, row.requested_model) == ("reroute", "gpt-4o-mini", "gpt-4o")
    assert row.cost_usd == cost_usd("gpt-4o-mini", 40, 4)
    assert row.would_cost_usd == cost_usd("gpt-4o", 40, 4)


def body_with(input_tokens=50, **extra):
    # estimate_prompt_tokens: 4 characters per token, plus 4 per message
    return {"model": "gpt-4o", "messages": [{"role": "user", "content": "x" * 4 * (input_tokens - 4)}],
            "max_tokens": 100, **extra}


@pytest.mark.parametrize("body, expected", [
    (body_with(waste.EASY_MAX_INPUT_TOKENS), "gpt-4o-mini"),
    (body_with(waste.EASY_MAX_INPUT_TOKENS + 1), None),
    (body_with(max_tokens=waste.EASY_MAX_OUTPUT_TOKENS + 1), None),
    (body_with(max_tokens=None), None),  # the answer could be any length
    (body_with(max_tokens=None, max_completion_tokens=100), "gpt-4o-mini"),
    (body_with(n=2), None),
    (body_with(tools=[{"type": "function"}]), None),
    (body_with(response_format={"type": "json_schema"}), None),
    (body_with(messages=[{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]), None),
    (body_with(messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}]), "gpt-4o-mini"),
    (body_with(model="gpt-4o-2024-08-06"), "gpt-4o-mini"),
    (body_with(model="gpt-4o-audio-preview"), None),  # a different product that shares the prefix
    (body_with(model="gpt-4o-mini"), None),
    (body_with(model="my-model"), None),
])
def test_which_calls_are_easy(body, expected):
    assert autosave.cheaper_model(body) == expected


@pytest.mark.parametrize("stream", [False, True])
def test_falls_back_when_the_cheaper_model_fails(temp_db, autosave_file, stream):
    autosave_file.write_text(BOTH_ON)
    up = Upstream(fail_models=("gpt-4o-mini",))
    resp = up.send(stream=stream)
    assert resp.status_code == 200
    assert up.models == ["gpt-4o-mini", "gpt-4o"]
    assert "x-watchdog-rerouted" not in resp.headers
    row = db.load_calls(temp_db).iloc[0]
    assert (row.model, row.saved_by) == ("gpt-4o", None)
    # The requested model's answer is cached, so a repeat does not try the reroute again.
    again = up.send(stream=stream)
    assert len(up.requests) == 2
    assert again.headers["x-watchdog-cache"] == "hit" and "x-watchdog-rerouted" not in again.headers


def test_cache_and_routing_together(temp_db, autosave_file):
    autosave_file.write_text(BOTH_ON)
    up = Upstream()
    up.send()
    hit = up.send()
    assert up.models == ["gpt-4o-mini"]
    assert hit.headers["x-watchdog-cache"] == "hit"
    assert hit.headers["x-watchdog-rerouted"] == "gpt-4o -> gpt-4o-mini"
    row = db.load_calls(temp_db).iloc[1]
    assert (row.cost_usd, row.would_cost_usd) == (0, cost_usd("gpt-4o", 40, 4))

    # With routing off, the cheaper model's cached answer is no longer good enough.
    autosave._loaded.clear()
    autosave_file.write_text(CACHE_ON)
    assert "x-watchdog-cache" not in up.send().headers
    assert up.models == ["gpt-4o-mini", "gpt-4o"]


# ---- the log ----

def test_old_log_is_upgraded(temp_db):
    conn = sqlite3.connect(temp_db)
    old_schema = db.SCHEMA.replace("request_hash TEXT, ", "request_hash TEXT ")
    for column in db.ADDED_COLUMNS:
        old_schema = "\n".join(line for line in old_schema.split("\n") if not line.strip().startswith(column))
    conn.executescript(old_schema)
    conn.execute("INSERT INTO calls (ts, provider, model, feature, input_tokens, output_tokens, latency_ms, cost_usd,"
                 " status) VALUES ('2026-12-01T00:00:00+00:00', 'mock', 'gpt-4o', 'old', 1, 1, 1, 0.5, 'ok')")
    conn.commit()
    assert not {r[1] for r in conn.execute("PRAGMA table_info(calls)")} & set(db.ADDED_COLUMNS)
    conn.close()

    assert Upstream().send().status_code == 200
    rows = db.load_calls(temp_db)
    assert rows.feature.tolist() == ["old", "faq"]
    assert db.saved_calls(rows).empty


def test_waste_finder_ignores_what_was_already_saved(temp_db, autosave_file):
    up = Upstream()
    for i in range(4):  # auto-save off: duplicates on an expensive model
        up.send(), up.send(messages=[{"role": "user", "content": f"spam? {i}"}])
    assert set(waste.find_waste(db.load_calls(temp_db))["rule"]) == {"duplicate_calls", "expensive_model_for_easy_task"}

    db.clear(temp_db)
    autosave_file.write_text(BOTH_ON)
    for i in range(4):
        up.send(), up.send(messages=[{"role": "user", "content": f"spam? {i}"}])
    rows = db.load_calls(temp_db)
    assert waste.find_waste(rows).empty
    assert db.saved_calls(rows)["saved_usd"].sum() == pytest.approx(
        8 * cost_usd("gpt-4o", 40, 4) - rows["cost_usd"].sum())


def test_demo_history_has_savings_after_the_switch():
    import asyncio

    from demo import seed

    records = asyncio.run(seed.generate(days=8, seed=1))
    df = pd.DataFrame([r.__dict__ for r in records])
    saved = db.saved_calls(df)
    assert set(zip(saved.feature, saved.saved_by)) == {("faq-bot", "cache"), ("ticket-classifier", "reroute")}
    assert (saved.saved_usd > 0).all()
    days = sorted(df.ts.str[:10].unique())
    assert saved.ts.min()[:10] == days[3]  # 3 days without, then 5 with
