"""The real-world run's pure parts (no network, no dataset needed)."""

import httpx
import pytest

from cost_watchdog import budgets
from cost_watchdog.fingerprint import estimate_tokens
from realworld import run


@pytest.mark.parametrize("text, seconds", [("929ms", 0.929), ("7.5s", 7.5), ("1m2.5s", 62.5),
                                           ("2h24m0s", 8640), (None, 0), ("", 0)])
def test_parse_duration(text, seconds):
    assert run.parse_duration(text) == pytest.approx(seconds)


def test_parse_labels_keeps_order_and_rejects_unknown():
    labels = ["card_arrival", "lost_or_stolen_card"]
    text = "2) `lost_or_stolen_card`\n1. card_arrival\n3. made_up_intent\nsome chatter"
    assert run.parse_labels(text, 4, labels) == ["card_arrival", "lost_or_stolen_card", None, None]
    assert run.parse_labels(None, 2, labels) == [None, None]


def test_classifier_prompt_lists_every_intent_once_and_is_stable():
    train = [{"text": f"question {i} about {lab}", "category": lab}
             for lab in ("b_intent", "a_intent", "c_intent") for i in range(3)]
    prompt, labels = run.classifier_prompt(train)
    assert labels == ["a_intent", "b_intent", "c_intent"]
    assert all(prompt.count(f"- {lab}:") == 1 for lab in labels)
    assert run.classifier_prompt(train)[0] == prompt  # identical every call, so it is cacheable


def test_pacer_waits_for_token_reset(monkeypatch):
    slept = []
    monkeypatch.setattr(run.time, "sleep", slept.append)
    pacer = run.ModelPacer()
    pacer.update(httpx.Headers({"x-ratelimit-remaining-tokens": "500", "x-ratelimit-reset-tokens": "3s",
                                "x-ratelimit-remaining-requests": "4"}))
    pacer.wait(est_tokens=2000)
    assert slept[-1] == pytest.approx(3.5)
    assert pacer.out_of_requests()


def test_run_budgets_are_tiny_and_one_is_enforced():
    cfg = budgets.load(run.BUDGETS)
    enforced = [b for b in cfg.budgets if b.enforce]
    assert [b.feature for b in enforced] == ["reply-drafter"]
    assert all(b.limit_usd < 0.1 for b in cfg.budgets)


def test_prompts_trip_the_waste_rules_thresholds():
    from cost_watchdog import waste

    assert estimate_tokens(run.TRIAGE_PROMPT) < waste.EASY_MAX_INPUT_TOKENS
    train = [{"text": "where is my new card, I ordered it two weeks ago and nothing came", "category": f"intent_{i}"}
             for i in range(77)]
    assert estimate_tokens(run.classifier_prompt(train)[0]) >= waste.LONG_PREFIX_TOKENS
