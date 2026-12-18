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
    request_hash TEXT              -- hash of the full request (model+messages+params)
);
CREATE INDEX IF NOT EXISTS idx_calls_ts ON calls(ts);
"""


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


def db_path() -> Path:
    return Path(os.environ.get("WATCHDOG_DB", DEFAULT_DB))


def connect(path: Path | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or db_path())
    conn.executescript(SCHEMA)
    return conn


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
    return df


def clear(path: Path | None = None) -> None:
    conn = connect(path)
    try:
        with conn:
            conn.execute("DELETE FROM calls")
    finally:
        conn.close()
