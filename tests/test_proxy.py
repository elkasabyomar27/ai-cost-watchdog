from fastapi.testclient import TestClient

from cost_watchdog import db
from cost_watchdog.pricing import cost_usd
from cost_watchdog.providers import MockProvider
from cost_watchdog.proxy import create_app


def make_client():
    return TestClient(create_app(MockProvider(latency_scale=0)))


def chat(client, model="gpt-4o", content="Hello there", feature=None, **extra):
    headers = {"X-Feature": feature} if feature else {}
    body = {"model": model, "messages": [{"role": "user", "content": content}], **extra}
    return client.post("/v1/chat/completions", json=body, headers=headers)


def test_mock_returns_openai_shape_and_logs(temp_db):
    client = make_client()
    resp = chat(client, feature="search")
    assert resp.status_code == 200
    data = resp.json()
    assert data["object"] == "chat.completion"
    assert data["choices"][0]["message"]["role"] == "assistant"
    usage = data["usage"]

    df = db.load_calls(temp_db)
    assert len(df) == 1
    row = df.iloc[0]
    assert row.model == "gpt-4o"
    assert row.feature == "search"
    assert row.provider == "mock"
    assert row.status == "ok"
    assert row.input_tokens == usage["prompt_tokens"]
    assert row.output_tokens == usage["completion_tokens"]
    assert row.cost_usd == cost_usd("gpt-4o", usage["prompt_tokens"], usage["completion_tokens"])
    assert row.latency_ms >= 0


def test_missing_feature_header_is_untagged(temp_db):
    chat(make_client())
    assert db.load_calls(temp_db).iloc[0].feature == "untagged"


def test_max_tokens_caps_mock_output(temp_db):
    resp = chat(make_client(), max_tokens=5)
    assert resp.json()["usage"]["completion_tokens"] <= 5


def test_identical_requests_share_request_hash(temp_db):
    client = make_client()
    chat(client, content="same")
    chat(client, content="same")
    chat(client, content="different")
    hashes = db.load_calls(temp_db).request_hash.tolist()
    assert hashes[0] == hashes[1] != hashes[2]


def test_unknown_model_logged_with_zero_cost(temp_db):
    resp = chat(make_client(), model="my-local-model")
    assert resp.status_code == 200
    row = db.load_calls(temp_db).iloc[0]
    assert row.status == "unknown_model"
    assert row.cost_usd == 0


def test_stream_rejected(temp_db):
    resp = chat(make_client(), stream=True)
    assert resp.status_code == 400
    assert "Streaming" in resp.json()["error"]["message"]


def test_bad_body_rejected(temp_db):
    resp = make_client().post("/v1/chat/completions", json={"model": "gpt-4o"})
    assert resp.status_code == 400


def test_works_with_openai_sdk(temp_db):
    import openai

    client = make_client()
    sdk = openai.OpenAI(
        base_url="http://testserver/v1",
        api_key="not-needed-for-mock",
        http_client=client,
        default_headers={"X-Feature": "sdk-test"},
    )
    out = sdk.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    assert out.choices[0].message.content
    assert db.load_calls(temp_db).iloc[0].feature == "sdk-test"


def test_logging_failure_does_not_break_request(temp_db, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(db, "insert_call", boom)
    assert chat(make_client()).status_code == 200


def test_groq_provider_reads_key_from_env(monkeypatch):
    from cost_watchdog import providers

    monkeypatch.setenv("WATCHDOG_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    prov = providers.provider_from_env()
    assert prov.name == "groq"
    assert prov.base_url == providers.GROQ_BASE_URL


def test_groq_provider_without_key_fails_clearly(monkeypatch, tmp_path):
    from cost_watchdog import providers

    monkeypatch.setattr(providers, "load_env", lambda: [])
    monkeypatch.setenv("WATCHDOG_PROVIDER", "groq")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    import pytest

    with pytest.raises(RuntimeError, match="GROQ_API_KEY"):
        providers.provider_from_env()


def test_env_loader_does_not_override(tmp_path, monkeypatch):
    from cost_watchdog.config import load_env

    f = tmp_path / ".env"
    f.write_text("A_TEST_VAR=from_file\nB_TEST_VAR='quoted'\n# comment\n")
    monkeypatch.setenv("A_TEST_VAR", "already_set")
    monkeypatch.delenv("B_TEST_VAR", raising=False)
    assert load_env(f) == ["B_TEST_VAR"]
    import os

    assert os.environ["A_TEST_VAR"] == "already_set"
    assert os.environ["B_TEST_VAR"] == "quoted"
