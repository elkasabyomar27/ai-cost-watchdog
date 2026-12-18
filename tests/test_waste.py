from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from cost_watchdog import waste
from cost_watchdog.proxy import build_record

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
LONG_SYSTEM = "You are a support agent. Policy: " + "refunds are allowed within 30 days. " * 200


def call(content, model="gpt-4o-mini", feature="f", system=None, minutes=0, in_tok=None, out_tok=50):
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    body = {"model": model, "messages": messages}
    return build_record(
        body=body,
        provider="mock",
        model=model,
        feature=feature,
        input_tokens=in_tok if in_tok is not None else 20,
        output_tokens=out_tok,
        latency_ms=100,
        ts=T0 + timedelta(minutes=minutes),
    )


def frame(records):
    df = pd.DataFrame([r.__dict__ for r in records])
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return df


def rules_hit(df):
    return set(waste.find_waste(df)["rule"])


def test_clean_traffic_has_no_findings():
    records = [
        call(f"unique question {i}", model="gpt-4o-mini", minutes=i * 90, in_tok=50) for i in range(10)
    ] + [call(f"long analysis {i}", model="gpt-4o", in_tok=3000, out_tok=800, minutes=i * 90) for i in range(5)]
    assert waste.find_waste(frame(records)).empty


def test_repeated_long_prompt_flagged():
    records = [call(f"q{i}", system=LONG_SYSTEM, in_tok=1700, out_tok=200, minutes=i * 90) for i in range(6)]
    found = waste.find_waste(frame(records))
    row = found[found.rule == "repeated_long_prompt"].iloc[0]
    assert row["count"] == 6
    assert row.est_wasted_usd > 0
    assert "caching" in row.suggestion


def test_long_prompt_below_repeat_threshold_not_flagged():
    records = [call(f"q{i}", system=LONG_SYSTEM, in_tok=1700, minutes=i * 90) for i in range(3)]
    assert "repeated_long_prompt" not in rules_hit(frame(records))


def test_short_repeated_system_prompt_not_flagged():
    records = [call(f"q{i}", system="Be brief.", minutes=i * 90) for i in range(20)]
    assert "repeated_long_prompt" not in rules_hit(frame(records))


def test_easy_requests_on_expensive_model_flagged_with_savings():
    records = [call(f"Is this spam? #{i}", model="gpt-4o", in_tok=40, out_tok=3, minutes=i * 90) for i in range(5)]
    found = waste.find_waste(frame(records))
    row = found[found.rule == "expensive_model_for_easy_task"].iloc[0]
    assert "gpt-4o-mini" in row.suggestion
    # gpt-4o-mini is ~16x cheaper, so most of the spend is waste
    total = frame(records).cost_usd.sum()
    assert row.est_wasted_usd == pytest.approx(total * (1 - 0.15 / 2.50), rel=0.05)


def test_easy_requests_on_cheap_model_not_flagged():
    records = [call(f"Is this spam? #{i}", model="gpt-4o-mini", in_tok=40, out_tok=3, minutes=i * 90) for i in range(5)]
    assert "expensive_model_for_easy_task" not in rules_hit(frame(records))


def test_duplicate_calls_flagged():
    records = [call("What are your opening hours?", minutes=i) for i in range(4)]
    found = waste.find_waste(frame(records))
    row = found[found.rule == "duplicate_calls"].iloc[0]
    assert row["count"] == 3  # first call is legitimate, 3 repeats
    assert row.est_wasted_usd == pytest.approx(frame(records).cost_usd.iloc[1:].sum())


def test_same_request_far_apart_not_duplicate():
    records = [call("What are your opening hours?", minutes=i * 180) for i in range(4)]
    assert "duplicate_calls" not in rules_hit(frame(records))


def test_errors_ignored():
    records = [call("same", minutes=i) for i in range(3)]
    for r in records:
        r.status = "error"
    assert waste.find_waste(frame(records)).empty


def test_empty_log():
    empty = pd.DataFrame(columns=["ts", "status"])
    assert waste.find_waste(empty).empty


def test_duplicates_not_double_counted():
    # 6 identical long-prompt calls a minute apart: 5 are duplicates, and the
    # caching rule should not also claim them.
    records = [call("same q", system=LONG_SYSTEM, in_tok=1700, minutes=i) for i in range(6)]
    found = waste.find_waste(frame(records))
    assert set(found.rule) == {"duplicate_calls"}
