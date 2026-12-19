from datetime import datetime, timezone

import httpx
import pytest
from fastapi.testclient import TestClient

from cost_watchdog import budgets, db
from cost_watchdog.providers import MockProvider
from cost_watchdog.proxy import create_app

NOW = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)


def add_spend(path, cost, feature="search", ts=NOW):
    db.insert_call(
        db.CallRecord(
            ts=ts.isoformat(), provider="mock", model="gpt-4o", feature=feature, input_tokens=1,
            output_tokens=1, latency_ms=1.0, cost_usd=cost, status="ok", prompt_preview="",
            prefix_hash="", prefix_tokens=0, request_hash="",
        ),
        path,
    )


def write_budgets(path, text):
    path.write_text(text, encoding="utf-8")
    budgets._cache.clear()


# ---- parsing ----

def test_parse_defaults_and_names():
    cfg = budgets.parse(
        """
        [[budget]]
        limit_usd = 10
        [[budget]]
        period = "month"
        feature = "search"
        limit_usd = 50
        enforce = true
        """
    )
    assert cfg.warn_at == 0.8
    total, search = cfg.budgets
    assert (total.name, total.period, total.feature, total.enforce) == ("Total daily", "day", None, False)
    assert (search.name, search.period, search.feature, search.enforce) == ("search monthly", "month", "search", True)


@pytest.mark.parametrize(
    "text, match",
    [
        ("[[budget]]\nperiod='week'\nlimit_usd=1", "period"),
        ("[[budget]]\nlimit_usd=0", "positive"),
        ("[[budget]]\nperiod='day'", "limit_usd is required"),
        ("warn_at = 1.5\n[[budget]]\nlimit_usd=1", "warn_at"),
        ("[[budget]]\nlimit_usd=1\n[[budget]]\nlimit_usd=2", "duplicate name"),
    ],
)
def test_parse_rejects_bad_config(text, match):
    with pytest.raises(ValueError, match=match):
        budgets.parse(text)


def test_missing_file_means_no_budgets(no_budgets):
    assert budgets.load().budgets == []


# ---- evaluation ----

def test_states_follow_thresholds(temp_db):
    cfg = budgets.parse("[[budget]]\nname='b'\nlimit_usd = 10")
    for spend, state in [(5, "ok"), (3, "warning"), (2, "exceeded")]:  # cumulative 5, 8, 10
        add_spend(temp_db, spend)
        assert budgets.evaluate(cfg, NOW, temp_db)[0].state == state


def test_feature_budget_counts_only_its_feature(temp_db):
    add_spend(temp_db, 4, "search")
    add_spend(temp_db, 7, "chat")
    cfg = budgets.parse("[[budget]]\nlimit_usd=100\n[[budget]]\nfeature='search'\nlimit_usd=100")
    total, search = budgets.evaluate(cfg, NOW, temp_db)
    assert total.spent_usd == pytest.approx(11)
    assert search.spent_usd == pytest.approx(4)


def test_only_current_period_counts(temp_db):
    add_spend(temp_db, 3, ts=datetime(2026, 12, 18, 23, 59, tzinfo=timezone.utc))  # yesterday
    add_spend(temp_db, 2, ts=datetime(2026, 12, 19, 0, 0, tzinfo=timezone.utc))  # today, first second
    add_spend(temp_db, 5, ts=datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc))  # last month
    cfg = budgets.parse("[[budget]]\nlimit_usd=100\n[[budget]]\nperiod='month'\nlimit_usd=100")
    day, month = budgets.evaluate(cfg, NOW, temp_db)
    assert day.spent_usd == pytest.approx(2)
    assert month.spent_usd == pytest.approx(5)


def test_month_rolls_over_into_new_year():
    start, end = budgets.period_bounds("month", datetime(2026, 12, 31, 23, 0, tzinfo=timezone.utc))
    assert start == datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert end == datetime(2027, 1, 1, tzinfo=timezone.utc)


def test_projection_scales_spend_to_full_period(temp_db):
    add_spend(temp_db, 5)
    status = budgets.evaluate(budgets.parse("[[budget]]\nlimit_usd=100"), NOW, temp_db)[0]
    assert status.projected_usd == pytest.approx(10)  # half the day gone, $5 spent


# ---- alerts ----

def test_alert_sent_once_per_period_and_state(temp_db, no_budgets):
    write_budgets(no_budgets, "[[budget]]\nname='Daily'\nlimit_usd=10")
    sent = []
    alert = lambda now: budgets.check_and_alert(now, temp_db, sender=sent.append)  # noqa: E731

    add_spend(temp_db, 8.5)
    assert len(alert(NOW)) == 1 and "WARNING" in sent[-1]
    assert alert(NOW) == []  # same state, same day: no repeat
    add_spend(temp_db, 2)
    assert len(alert(NOW)) == 1 and "EXCEEDED" in sent[-1]
    assert alert(NOW) == []

    tomorrow = datetime(2026, 12, 20, 9, 0, tzinfo=timezone.utc)
    add_spend(temp_db, 9, ts=tomorrow)
    assert len(alert(tomorrow)) == 1 and "WARNING" in sent[-1]
    assert "today" in sent[-1]


def test_webhook_failure_does_not_raise(monkeypatch):
    def boom(*a, **k):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(budgets.httpx, "post", boom)
    budgets.send_webhook("hi", url="http://example.invalid/hook")


def test_webhook_posts_slack_style_json(monkeypatch):
    calls = []

    def fake_post(url, json, timeout):
        calls.append((url, json))
        return httpx.Response(200, request=httpx.Request("POST", url))

    monkeypatch.setattr(budgets.httpx, "post", fake_post)
    budgets.send_webhook("over budget", url="http://hooks.test/x")
    assert calls == [("http://hooks.test/x", {"text": "over budget"})]


# ---- proxy enforcement ----

def chat(client, feature="search", **extra):
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], **extra}
    return client.post("/v1/chat/completions", json=body, headers={"X-Feature": feature})


def client():
    return TestClient(create_app(MockProvider(latency_scale=0)))


def test_enforced_budget_blocks_covered_feature_only(temp_db, no_budgets):
    write_budgets(no_budgets, "[[budget]]\nname='Search cap'\nfeature='search'\nlimit_usd=1\nenforce=true")
    add_spend(temp_db, 2, "search", ts=datetime.now(timezone.utc))
    c = client()

    blocked = chat(c, "search")
    assert blocked.status_code == 429
    assert blocked.json()["error"]["type"] == "budget_exceeded"
    assert "Search cap" in blocked.json()["error"]["message"]
    assert blocked.headers["x-should-retry"] == "false"
    assert chat(c, "search", stream=True).status_code == 429
    assert chat(c, "chat").status_code == 200

    # Blocked calls are not logged, so they don't distort call counts.
    assert len(db.load_calls(temp_db)) == 2


def test_unenforced_budget_only_alerts(temp_db, no_budgets):
    write_budgets(no_budgets, "[[budget]]\nlimit_usd=1")
    add_spend(temp_db, 2, ts=datetime.now(timezone.utc))
    assert chat(client()).status_code == 200


def test_broken_budgets_file_fails_open(temp_db, no_budgets):
    write_budgets(no_budgets, "[[budget]]\nlimit_usd = -5\nenforce = true")
    assert chat(client()).status_code == 200


def test_openai_sdk_does_not_retry_a_blocked_call(temp_db, no_budgets):
    import openai

    write_budgets(no_budgets, "[[budget]]\nlimit_usd=1\nenforce=true")
    add_spend(temp_db, 2, ts=datetime.now(timezone.utc))
    hits = []
    app = create_app(MockProvider(latency_scale=0))

    @app.middleware("http")
    async def count(request, call_next):
        hits.append(request.url.path)
        return await call_next(request)

    sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=TestClient(app))
    with pytest.raises(openai.RateLimitError):
        sdk.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}])
    assert hits == ["/v1/chat/completions"]


def test_proxy_sends_alert_after_logged_call(temp_db, no_budgets, monkeypatch):
    write_budgets(no_budgets, "[[budget]]\nname='Tiny'\nlimit_usd=0.000001")
    sent = []
    monkeypatch.setattr(budgets, "send_webhook", lambda text: sent.append(text))
    threads = []
    real = budgets.check_in_background
    monkeypatch.setattr(budgets, "check_in_background", lambda: threads.append(real()))

    assert chat(client()).status_code == 200
    for t in threads:
        t.join(5)
    assert len(sent) == 1 and "Tiny" in sent[0]


@pytest.mark.parametrize("x, text", [(1234.5, "$1,234.50"), (0.03, "$0.0300"), (0.00033, "$0.00033"),
                                     (0.0003, "$0.0003"), (0, "$0.0000")])
def test_money_keeps_tiny_amounts_readable(x, text):
    assert budgets.money(x) == text


def test_alert_for_tiny_budget_shows_real_numbers(temp_db):
    add_spend(temp_db, 0.00033)
    status = budgets.evaluate(budgets.parse("[[budget]]\nname='Tiny'\nlimit_usd=0.0003"), NOW, temp_db)[0]
    text = budgets.message(status)
    assert "$0.00033 of $0.0003" in text and "$0.00 " not in text
