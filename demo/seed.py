"""Fill the log with ~14 days of backdated demo traffic, so the dashboard has history.

The last day is today, filled up to the current time, so daily budgets have
something to show. Auto-save (demo/autosave.toml) is on for the last few days,
so the history shows both the waste and what fixing it saved.

Uses the mock provider and the proxy's own record builder, so rows look exactly
like ones the proxy writes. Run:  python -m demo.seed [--days 14] [--keep]
"""

from __future__ import annotations

import argparse
import asyncio
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

from cost_watchdog import autosave, db
from cost_watchdog.cache import CachedAnswer, ResponseCache
from cost_watchdog.fingerprint import request_hash
from cost_watchdog.providers import MockProvider, simulated_latency_s
from cost_watchdog.proxy import build_record

from .scenarios import DemoCall, random_call

DEMO_AUTOSAVE = Path(__file__).resolve().parent / "autosave.toml"
AUTOSAVE_DAYS = 5  # auto-save is on for the last 5 days
CACHE_HIT_MS = 1.0


async def generate(days: int, seed: int) -> list[db.CallRecord]:
    rng = random.Random(seed)
    mock = MockProvider(latency_scale=0)
    now = datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days - 1)
    # At least the first day is without auto-save, so there is a "before" to compare with.
    autosave_from = start + timedelta(days=max(1, days - AUTOSAVE_DAYS))
    traffic: list[tuple[datetime, DemoCall, float]] = []
    for day in range(days):
        # Traffic grows over the period, with quieter weekends.
        day_start = start + timedelta(days=day)
        volume = int((320 + day * 30) * (0.55 if day_start.weekday() >= 5 else 1.0))
        for _ in range(volume):
            # Business-hours-weighted timestamps.
            hour = min(23, max(0, int(rng.gauss(14, 3.5))))
            ts = day_start.replace(hour=hour) + timedelta(seconds=rng.randint(0, 3599))
            call = random_call(rng)  # drawn before the check below, so the sequence doesn't depend on the clock
            if ts > now:
                continue
            traffic.append((ts, call, rng.uniform(0.7, 1.6)))

    # The cache depends on what was asked before, so replay the traffic in time order.
    traffic.sort(key=lambda t: t[0])
    config = autosave.load(DEMO_AUTOSAVE)
    clock = start
    cache = ResponseCache(clock=lambda: clock.timestamp())
    records = []
    for ts, call, jitter in traffic:
        clock = ts
        settings = config.for_feature(call.feature) if ts >= autosave_from else autosave.OFF
        key = request_hash(call.body)
        answer = cache.get(key, settings.cache_minutes * 60) if settings.cache else None
        if answer:
            saved_by, latency = autosave.CACHE, CACHE_HIT_MS * jitter
        else:
            cheaper = autosave.cheaper_model(call.body) if settings.route else None
            saved_by = autosave.REROUTE if cheaper else None
            model = cheaper or call.body["model"]
            result = await mock.chat({**call.body, "model": model}, {})
            answer = CachedAnswer(model, result.input_tokens, result.output_tokens, body=result.body)
            latency = simulated_latency_s(model, result.output_tokens) * 1000 * jitter
            if settings.cache:
                cache.put(key, answer)
        records.append(
            build_record(
                body=call.body,
                provider="mock",
                model=answer.model,
                feature=call.feature,
                input_tokens=answer.input_tokens,
                output_tokens=answer.output_tokens,
                latency_ms=latency,
                ts=ts,
                saved_by=saved_by,
            )
        )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--keep", action="store_true", help="append instead of clearing the log first")
    args = parser.parse_args()

    if not args.keep:
        db.clear()
    records = asyncio.run(generate(args.days, args.seed))
    db.insert_many(records)
    total = sum(r.cost_usd for r in records)
    saved = sum(r.would_cost_usd - r.cost_usd for r in records if r.saved_by)
    print(f"Wrote {len(records)} calls over {args.days} days to {db.db_path()} "
          f"(total ${total:,.2f}, auto-save saved ${saved:,.2f})")


if __name__ == "__main__":
    main()
