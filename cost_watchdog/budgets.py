"""Budget alerts: daily or monthly spend limits, in total or per feature.

Budgets live in ``budgets.toml`` (path override: BUDGETS_FILE). Each budget is
evaluated against the current calendar day or month in UTC:

    ok        spend below warn_at x limit
    warning   spend at or above warn_at x limit
    exceeded  spend at or above the limit

When a budget first reaches warning or exceeded in a period, an alert is sent
once to BUDGET_WEBHOOK_URL (Slack-compatible JSON: {"text": ...}) if set, and
always written to the log. A budget with ``enforce = true`` makes the proxy
reject new calls it covers with HTTP 429 until the period rolls over.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import tomllib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from . import db

log = logging.getLogger("watchdog.budgets")

DEFAULT_FILE = Path(__file__).resolve().parent.parent / "budgets.toml"
PERIODS = ("day", "month")
ADJECTIVE = {"day": "daily", "month": "monthly"}
THIS = {"day": "today", "month": "this month"}


@dataclass(frozen=True)
class Budget:
    name: str
    period: str
    limit_usd: float
    feature: str | None = None  # None = all features
    enforce: bool = False

    def covers(self, feature: str) -> bool:
        return self.feature is None or self.feature == feature


@dataclass
class BudgetStatus:
    budget: Budget
    period_start: datetime
    spent_usd: float
    projected_usd: float
    state: str  # ok | warning | exceeded

    @property
    def pct(self) -> float:
        return self.spent_usd / self.budget.limit_usd if self.budget.limit_usd else 0.0


@dataclass
class BudgetConfig:
    budgets: list[Budget]
    warn_at: float = 0.8


def budgets_path() -> Path:
    return Path(os.environ.get("BUDGETS_FILE", DEFAULT_FILE))


def parse(text: str) -> BudgetConfig:
    data = tomllib.loads(text)
    warn_at = float(data.get("warn_at", 0.8))
    if not 0 < warn_at <= 1:
        raise ValueError("warn_at must be between 0 and 1")
    budgets = []
    names: set[str] = set()
    for i, raw in enumerate(data.get("budget", []), start=1):
        period = raw.get("period", "day")
        if period not in PERIODS:
            raise ValueError(f"budget {i}: period must be one of {PERIODS}, got {period!r}")
        if "limit_usd" not in raw:
            raise ValueError(f"budget {i}: limit_usd is required")
        limit = float(raw["limit_usd"])
        if limit <= 0:
            raise ValueError(f"budget {i}: limit_usd must be positive")
        feature = raw.get("feature")
        name = raw.get("name") or f"{feature or 'Total'} {ADJECTIVE[period]}"
        if name in names:
            raise ValueError(f"budget {i}: duplicate name {name!r}; give each budget a unique name")
        names.add(name)
        budgets.append(
            Budget(
                name=name,
                period=period,
                limit_usd=limit,
                feature=feature,
                enforce=bool(raw.get("enforce", False)),
            )
        )
    return BudgetConfig(budgets, warn_at)


_cache: dict[Path, tuple[float, BudgetConfig]] = {}


def load(path: Path | None = None) -> BudgetConfig:
    """Load budgets, re-reading the file only when it changes. No file = no budgets."""
    path = path or budgets_path()
    if not path.exists():
        return BudgetConfig([])
    mtime = path.stat().st_mtime
    cached = _cache.get(path)
    if cached and cached[0] == mtime:
        return cached[1]
    config = parse(path.read_text(encoding="utf-8"))
    _cache[path] = (mtime, config)
    return config


def period_bounds(period: str, now: datetime) -> tuple[datetime, datetime]:
    now = now.astimezone(timezone.utc)
    if period == "day":
        start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return start, start + timedelta(days=1)
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    end = (start + timedelta(days=32)).replace(day=1)
    return start, end


def spent(budget: Budget, now: datetime, path: Path | None = None) -> float:
    start, end = period_bounds(budget.period, now)
    sql = "SELECT COALESCE(SUM(cost_usd), 0) FROM calls WHERE ts >= ? AND ts < ?"
    args: list = [start.isoformat(), end.isoformat()]
    if budget.feature:
        sql += " AND feature = ?"
        args.append(budget.feature)
    conn = db.connect(path)
    try:
        return float(conn.execute(sql, args).fetchone()[0])
    finally:
        conn.close()


def evaluate(config: BudgetConfig, now: datetime | None = None, path: Path | None = None) -> list[BudgetStatus]:
    now = now or datetime.now(timezone.utc)
    out = []
    for b in config.budgets:
        start, end = period_bounds(b.period, now)
        amount = spent(b, now, path)
        elapsed = max((now - start) / (end - start), 1e-6)
        projected = amount / elapsed
        if amount >= b.limit_usd:
            state = "exceeded"
        elif amount >= config.warn_at * b.limit_usd:
            state = "warning"
        else:
            state = "ok"
        out.append(BudgetStatus(b, start, amount, projected, state))
    return out


def blocking_budget(
    feature: str, now: datetime | None = None, path: Path | None = None, budgets_file: Path | None = None
) -> BudgetStatus | None:
    """The first enforced, exceeded budget that covers this feature, if any."""
    config = load(budgets_file)
    enforced = BudgetConfig([b for b in config.budgets if b.enforce and b.covers(feature)], config.warn_at)
    for status in evaluate(enforced, now, path):
        if status.state == "exceeded":
            return status
    return None


# ---- Alerts ----

_ALERTS_SCHEMA = """
CREATE TABLE IF NOT EXISTS budget_alerts (
    budget TEXT NOT NULL,
    period_start TEXT NOT NULL,
    state TEXT NOT NULL,
    sent_at TEXT NOT NULL,
    PRIMARY KEY (budget, period_start, state)
);
"""


def money(x: float) -> str:
    """Dollars with enough decimals to be readable: $12.50, $0.0300, $0.00033."""
    if abs(x) >= 1:
        return f"${x:,.2f}"
    if abs(x) >= 0.01 or x == 0:
        return f"${x:,.4f}"
    return f"${x:,.6f}".rstrip("0")


def message(status: BudgetStatus) -> str:
    b = status.budget
    scope = f"feature `{b.feature}`" if b.feature else "all features"
    label = "EXCEEDED" if status.state == "exceeded" else "WARNING"
    text = (
        f"[AI cost watchdog] Budget {label}: {b.name} ({scope}). "
        f"Spent {money(status.spent_usd)} of {money(b.limit_usd)} {THIS[b.period]} ({status.pct:.0%}); "
        f"on track for {money(status.projected_usd)}."
    )
    if b.enforce and status.state == "exceeded":
        text += " New calls covered by this budget are being rejected until the period resets."
    return text


def _claim(status: BudgetStatus, path: Path | None) -> bool:
    """Record that this alert is being sent; False if it was already sent this period."""
    conn = sqlite3.connect(path or db.db_path())
    try:
        conn.executescript(_ALERTS_SCHEMA)
        with conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO budget_alerts VALUES (?, ?, ?, ?)",
                (status.budget.name, status.period_start.isoformat(), status.state,
                 datetime.now(timezone.utc).isoformat()),
            )
        return cur.rowcount == 1
    finally:
        conn.close()


def send_webhook(text: str, url: str | None = None) -> None:
    url = url or os.environ.get("BUDGET_WEBHOOK_URL")
    if not url:
        return
    try:
        httpx.post(url, json={"text": text}, timeout=5).raise_for_status()
    except httpx.HTTPError as exc:
        log.warning("Budget webhook failed: %s", exc.__class__.__name__)


def check_and_alert(
    now: datetime | None = None, path: Path | None = None, sender=None, budgets_file: Path | None = None
) -> list[str]:
    """Send each new warning/exceeded alert once per budget, period and state."""
    sender = sender or send_webhook
    sent = []
    for status in evaluate(load(budgets_file), now, path):
        if status.state == "ok" or not _claim(status, path):
            continue
        text = message(status)
        log.warning(text)
        sender(text)
        sent.append(text)
    return sent


def check_in_background() -> threading.Thread | None:
    """Called by the proxy after each logged call; never blocks or raises.

    Paths are resolved here, on the caller's thread, so the check uses the same
    log and budgets file as the request that triggered it.
    """
    budgets_file, db_file = budgets_path(), db.db_path()
    if not budgets_file.exists():
        return None

    def run():
        try:
            check_and_alert(path=db_file, budgets_file=budgets_file)
        except Exception:  # noqa: BLE001
            log.exception("Budget check failed")

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread


def main() -> None:
    """Print budget status and send any new alerts:  python -m cost_watchdog.budgets"""
    from .config import load_env

    load_env()
    config = load()
    if not config.budgets:
        print(f"No budgets configured ({budgets_path()} not found or empty).")
        return
    for s in evaluate(config):
        b = s.budget
        print(f"{s.state.upper():<9} {b.name:<28} {money(s.spent_usd):>10} / {money(b.limit_usd)} per {b.period}"
              f"  ({s.pct:>4.0%}, projected {money(s.projected_usd)}){'  [enforced]' if b.enforce else ''}")
    for text in check_and_alert():
        print("alert sent:", text)


if __name__ == "__main__":
    main()
