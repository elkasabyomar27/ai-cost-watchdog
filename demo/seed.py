"""Fill the log with ~14 days of backdated demo traffic, so the dashboard has history.

The last day is today, filled up to the current time, so daily budgets have
something to show.

Uses the mock provider and the proxy's own record builder, so rows look exactly
like ones the proxy writes. Run:  python -m demo.seed [--days 14] [--keep]
"""

from __future__ import annotations

import argparse
import asyncio
import random
from datetime import datetime, timedelta, timezone

from cost_watchdog import db
from cost_watchdog.providers import MockProvider, simulated_latency_s
from cost_watchdog.proxy import build_record

from .scenarios import random_call


async def generate(days: int, seed: int) -> list[db.CallRecord]:
    rng = random.Random(seed)
    mock = MockProvider(latency_scale=0)
    now = datetime.now(timezone.utc)
    start = now.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(days=days - 1)
    records = []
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
            result = await mock.chat(call.body, {})
            latency = simulated_latency_s(call.body["model"], result.output_tokens) * 1000 * rng.uniform(0.7, 1.6)
            records.append(
                build_record(
                    body=call.body,
                    provider="mock",
                    model=call.body["model"],
                    feature=call.feature,
                    input_tokens=result.input_tokens,
                    output_tokens=result.output_tokens,
                    latency_ms=latency,
                    ts=ts,
                )
            )
    records.sort(key=lambda r: r.ts)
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
    print(f"Wrote {len(records)} calls over {args.days} days to {db.db_path()} (total ${total:,.2f})")


if __name__ == "__main__":
    main()
