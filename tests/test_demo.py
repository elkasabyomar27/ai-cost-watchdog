import random

import httpx
import openai
import pytest

from cost_watchdog.pricing import lookup
from demo import fake_app, scenarios


def rate_limit(message):
    resp = httpx.Response(429, request=httpx.Request("POST", "http://x/v1/chat/completions"))
    return openai.RateLimitError(message, response=resp, body=None)


@pytest.mark.parametrize(
    "message, seconds",
    [
        ("Rate limit reached ... Please try again in 7.5s. Need more tokens?", 8.0),
        ("Please try again in 1m2.5s.", 63.0),
        ("Please try again in 450ms.", 0.95),
        ("no hint here", 10.0),
    ],
)
def test_retry_after_parses_groq_messages(message, seconds):
    assert fake_app.retry_after_s(rate_limit(message)) == pytest.approx(seconds)


def test_groq_mapping_keeps_tiers_and_is_priced():
    for openai_model, groq_model in scenarios.GROQ_MODELS.items():
        assert lookup(groq_model) is not None
        assert lookup(groq_model)[1].tier == lookup(openai_model)[1].tier


def test_to_groq_rewrites_every_scenario():
    rng = random.Random(0)
    for maker, _ in scenarios.MIX:
        original = maker(rng)
        call = scenarios.to_groq(original)
        assert call.feature == original.feature
        assert call.body["model"] in scenarios.GROQ_MODELS.values()
        assert call.body["reasoning_effort"] == "low"
        if "max_tokens" in original.body:
            assert call.body["max_tokens"] >= scenarios.GROQ_MIN_MAX_TOKENS
        assert original.body["model"] in scenarios.GROQ_MODELS  # the original is untouched


def test_proxy_provider_unreachable_is_none():
    assert fake_app.proxy_provider("http://127.0.0.1:9/v1") is None


def test_retry_after_prefers_header():
    resp = httpx.Response(429, headers={"retry-after": "4"}, request=httpx.Request("POST", "http://x"))
    err = openai.RateLimitError("Please try again in 30s", response=resp, body=None)
    assert fake_app.retry_after_s(err) == 4.5


def test_seed_history_is_backdated_and_finds_waste():
    import asyncio
    from datetime import datetime, timezone

    import pandas as pd

    from cost_watchdog.waste import find_waste
    from demo.seed import generate

    records = asyncio.run(generate(days=2, seed=1))
    df = pd.DataFrame([r.__dict__ for r in records])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    assert len(df) > 300
    assert df["ts"].max() <= datetime.now(timezone.utc)
    assert df["ts"].is_monotonic_increasing
    assert set(df["feature"]) == {maker(random.Random(0)).feature for maker, _ in scenarios.MIX}
    assert set(find_waste(df)["rule"]) == {"repeated_long_prompt", "expensive_model_for_easy_task", "duplicate_calls"}
