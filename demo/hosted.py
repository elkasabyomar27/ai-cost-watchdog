"""Demo mode for a public, hosted dashboard.

With WATCHDOG_DEMO=1 the dashboard reads only a throwaway log of seeded demo
traffic (from demo.seed, generated locally by the mock provider). No API key
is read, no provider is called, and no data from your own log is shown.

The demo log lives in the system temp folder and is regenerated once per UTC
day, so "today" and the daily budgets always have data.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

from cost_watchdog import db

from .seed import generate

DEMO_ENV = "WATCHDOG_DEMO"
DEMO_BUDGETS = Path(__file__).resolve().parent / "budgets.toml"
DEMO_DAYS = 14
DEMO_SEED = 7


def enabled() -> bool:
    return os.environ.get(DEMO_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def demo_db_path(now: datetime | None = None, folder: Path | None = None) -> Path:
    now = now or datetime.now(timezone.utc)
    return (folder or Path(tempfile.gettempdir())) / f"watchdog-demo-{now:%Y%m%d}.db"


def prepare(now: datetime | None = None, folder: Path | None = None) -> Path:
    """Point the app at today's demo log (seeding it if needed) and the demo budgets."""
    path = demo_db_path(now, folder)
    if not path.exists():
        # Seed into a private file, then move it into place, so two visitors
        # arriving at once never read a half-written log.
        tmp = path.with_name(f"{path.stem}-{uuid.uuid4().hex[:8]}.tmp")
        try:
            db.insert_many(asyncio.run(generate(DEMO_DAYS, DEMO_SEED)), tmp)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    os.environ["WATCHDOG_DB"] = str(path)
    os.environ["BUDGETS_FILE"] = str(DEMO_BUDGETS)
    return path
