"""SQLite storage for logged calls."""

from __future__ import annotations

import os
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

DEFAULT_DB = Path(__file__).resolve().parent.parent / "watchdog.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,              -- ISO-8601 UTC
    provider TEXT NOT NULL,
    model TEXT NOT NULL,
    feature TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    cost_usd REAL NOT NULL,
    status TEXT NOT NULL,          -- ok | error | unknown_model
    prompt_preview TEXT,
    prefix_hash TEXT,              -- hash of system prompt / long prefix
    prefix_tokens INTEGER,         -- estimated tokens in that prefix
    request_hash TEXT,             -- hash of the full request (model+messages+params)
    -- Auto-save, NULL for ordinary calls:
    saved_by TEXT,                 -- cache | reroute
    requested_model TEXT,          -- the model the caller asked for (model is the one that answered)
    would_cost_usd REAL            -- estimated cost without auto-save (cost_usd is what was spent)
);
CREATE INDEX IF NOT EXISTS idx_calls_ts ON calls(ts);
"""

# Columns added after the first release; connect() adds them to older logs.
ADDED_COLUMNS = {"saved_by": "TEXT", "requested_model": "TEXT", "would_cost_usd": "REAL"}


@dataclass
class CallRecord:
    ts: str
    provider: str
    model: str
    feature: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost_usd: float
    status: str
    prompt_preview: str
    prefix_hash: str
    prefix_tokens: int
    request_hash: str
    saved_by: str | None = None
    requested_model: str | None = None
    would_cost_usd: float | None = None


def db_path() -> Path:
    return Path(os.environ.get("WATCHDOG_DB", DEFAULT_DB))


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or db_path())
    conn.executescript(SCHEMA)
    _add_missing_columns(conn)
    return conn


def _add_missing_columns(conn: sqlite3.Connection) -> None:
    have = {row[1] for row in conn.execute("PRAGMA table_info(calls)")}
    for name, kind in ADDED_COLUMNS.items():
        if name in have:
            continue
        try:
            conn.execute(f"ALTER TABLE calls ADD COLUMN {name} {kind}")
        except sqlite3.OperationalError as exc:
            # The proxy and the dashboard may upgrade the same log at once.
            if "duplicate column" not in str(exc):
                raise


def insert_call(record: CallRecord, path: Path | None = None) -> None:
    insert_many([record], path)


def insert_many(records: list[CallRecord], path: Path | None = None) -> None:
    if not records:
        return
    cols = list(asdict(records[0]).keys())
    sql = f"INSERT INTO calls ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})"
    conn = connect(path)
    try:
        with conn:
            conn.executemany(sql, [tuple(asdict(r).values()) for r in records])
    finally:
        conn.close()


def load_calls(path: Path | None = None) -> pd.DataFrame:
    conn = connect(path)
    try:
        df = pd.read_sql_query("SELECT * FROM calls ORDER BY ts", conn)
    finally:
        conn.close()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    df["would_cost_usd"] = df["would_cost_usd"].astype(float)  # all-NULL columns load as object
    return df


def saved_calls(df: pd.DataFrame) -> pd.DataFrame:
    """The calls auto-save answered from cache or rerouted, with a ``saved_usd`` column."""
    calls = df[df["saved_by"].notna()]
    return calls.assign(saved_usd=calls["would_cost_usd"] - calls["cost_usd"])


def clear(path: Path | None = None) -> None:
    conn = connect(path)
    try:
        with conn:
            conn.execute("DELETE FROM calls")
    finally:
        conn.close()
