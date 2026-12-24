"""The hosted demo: seeded data only, no keys, no network."""

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from cost_watchdog import budgets, db
from demo import hosted

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def demo_env(tmp_path, monkeypatch):
    # prepare() sets these; registering them here makes monkeypatch restore them.
    monkeypatch.setenv("WATCHDOG_DB", str(tmp_path / "unused.db"))
    monkeypatch.setenv("BUDGETS_FILE", str(tmp_path / "unused.toml"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    return tmp_path


def test_enabled_flag(monkeypatch):
    for value, expected in [("1", True), ("true", True), ("0", False), ("", False)]:
        monkeypatch.setenv("WATCHDOG_DEMO", value)
        assert hosted.enabled() is expected


def test_prepare_seeds_once_per_day(demo_env):
    now = datetime(2026, 12, 19, 15, tzinfo=timezone.utc)
    path = hosted.prepare(now)
    assert path == demo_env / "watchdog-demo-20261219.db"
    assert db.db_path() == path
    assert budgets.budgets_path() == hosted.DEMO_BUDGETS
    rows = len(db.load_calls(path))
    assert rows > 3000

    mtime = path.stat().st_mtime
    hosted.prepare(now)  # same day: reused, not regenerated
    assert path.stat().st_mtime == mtime
    assert hosted.prepare(datetime(2026, 12, 20, 1, tzinfo=timezone.utc)).name == "watchdog-demo-20261220.db"
    assert not list(demo_env.glob("*.tmp"))


def test_demo_budgets_parse():
    cfg = budgets.load(hosted.DEMO_BUDGETS)
    assert len(cfg.budgets) == 3 and any(b.enforce for b in cfg.budgets)


def test_hosted_app_renders_without_keys_or_network(demo_env, monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("WATCHDOG_DEMO", "0")  # the entry point sets it to 1; this makes sure it is restored

    def no_network(*a, **k):
        raise AssertionError("the demo must not make network calls")

    monkeypatch.setattr(httpx.Client, "send", no_network)
    monkeypatch.setattr(httpx.AsyncClient, "send", no_network)

    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Live demo" in at.info[0].value
    headers = [h.value for h in at.subheader]
    assert {"Budgets", "Spend per day", "Money saved", "Waste finder"} <= set(headers)
    saved = next(m for m in at.metric if m.label == "Money saved")
    assert float(saved.value.lstrip("$")) > 0
    assert list(demo_env.glob("watchdog-demo-*.db"))


def test_demo_log_from_an_older_version_is_replaced(demo_env):
    now = datetime(2026, 12, 19, 15, tzinfo=timezone.utc)
    path = hosted.demo_db_path(now, demo_env)
    db.clear(path)  # an empty log without the version mark, as an earlier release would leave
    hosted.prepare(now, demo_env)
    assert not db.saved_calls(db.load_calls(path)).empty


def test_visitors_arriving_together_share_one_seeding(demo_env, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    seeded = []
    real = hosted.generate
    monkeypatch.setattr(hosted, "generate", lambda days, seed: seeded.append(1) or real(2, seed))
    now = datetime(2026, 12, 19, 15, tzinfo=timezone.utc)
    with ThreadPoolExecutor(4) as pool:
        paths = list(pool.map(lambda _: hosted.prepare(now, demo_env), range(4)))
    assert len(set(paths)) == 1 and len(seeded) == 1


def test_dashboard_without_savings_says_how_to_switch_it_on(temp_db, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from cost_watchdog.proxy import build_record

    monkeypatch.setenv("WATCHDOG_DEMO", "0")
    db.insert_call(build_record(body={"model": "gpt-4o", "messages": []}, provider="mock", model="gpt-4o",
                                feature="f", input_tokens=10, output_tokens=10, latency_ms=1))
    st.cache_data.clear()  # the dashboard keeps a loaded log for 10 seconds, here the previous test's
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("autosave.example.toml" in i.value for i in at.info)
