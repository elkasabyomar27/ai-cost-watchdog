"""A small fake app that sends live traffic through the proxy with the OpenAI SDK.

The only changes an existing app needs are the base_url and an X-Feature header:

    client = OpenAI(base_url="http://localhost:8000/v1", default_headers={"X-Feature": "faq-bot"})

Start the proxy first, then run:  python -m demo.fake_app [--calls 60]

If the proxy forwards to Groq (WATCHDOG_PROVIDER=groq), the app notices and
switches to Groq demo mode: Groq model names, fewer calls, a pause between
calls, and waiting out free-tier rate limits instead of crashing.
"""

from __future__ import annotations

import argparse
import os
import random
import re
import time
from collections import Counter

import httpx
from openai import OpenAI, RateLimitError

from .scenarios import random_call, to_groq

PROXY_URL = os.environ.get("WATCHDOG_URL", "http://localhost:8000/v1")

GROQ_DEFAULT_CALLS = 15
GROQ_DEFAULT_PAUSE_S = 3.0
MAX_RATE_LIMIT_WAITS = 3


def proxy_provider(base_url: str) -> str | None:
    """The provider the proxy forwards to, from its /health endpoint."""
    try:
        resp = httpx.get(base_url.rstrip("/").removesuffix("/v1") + "/health", timeout=5)
        return resp.json().get("provider")
    except (httpx.HTTPError, ValueError):
        return None


def retry_after_s(err: RateLimitError, default: float = 10.0) -> float:
    """Seconds to wait: the retry-after header the proxy forwards, else Groq's
    'Please try again in 7.5s' (or '1m2.5s') message."""
    header = err.response.headers.get("retry-after")
    try:
        if header is not None:
            return float(header) + 0.5
    except ValueError:
        pass
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)(ms|s)", str(err))
    if not m:
        return default
    minutes, amount, unit = int(m.group(1) or 0), float(m.group(2)), m.group(3)
    return minutes * 60 + (amount / 1000 if unit == "ms" else amount) + 0.5


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calls", type=int, default=None, help=f"default 60 (mock) or {GROQ_DEFAULT_CALLS} (groq)")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--mode", choices=["auto", "mock", "groq"], default="auto",
                        help="auto asks the proxy which provider it uses")
    parser.add_argument("--pause", type=float, default=None,
                        help=f"seconds between calls (default 0, or {GROQ_DEFAULT_PAUSE_S} for groq)")
    args = parser.parse_args()

    mode = args.mode
    if mode == "auto":
        mode = "groq" if proxy_provider(PROXY_URL) == "groq" else "mock"
    groq = mode == "groq"
    calls = args.calls if args.calls is not None else (GROQ_DEFAULT_CALLS if groq else 60)
    pause = args.pause if args.pause is not None else (GROQ_DEFAULT_PAUSE_S if groq else 0.0)
    if groq:
        print(f"Groq demo mode: {calls} real calls, {pause:g}s apart, Groq models (free tier).")

    rng = random.Random(args.seed)
    # With the mock or Groq provider the proxy ignores this key; with another
    # upstream it uses its own UPSTREAM_API_KEY, or passes this one through.
    # Retries are handled below, so the SDK's own are off for rate limits.
    client = OpenAI(base_url=PROXY_URL, api_key=os.environ.get("OPENAI_API_KEY", "sk-demo"),
                    max_retries=0 if groq else 2)

    per_feature: Counter[str] = Counter()
    failed = 0
    started = time.perf_counter()
    for i in range(calls):
        call = random_call(rng)
        if groq:
            call = to_groq(call)
        resp = None
        for attempt in range(MAX_RATE_LIMIT_WAITS + 1):
            try:
                resp = client.chat.completions.create(**call.body, extra_headers={"X-Feature": call.feature})
                break
            except RateLimitError as err:
                if "budget_exceeded" in str(err) or attempt == MAX_RATE_LIMIT_WAITS:
                    print(f"[{i + 1:>3}/{calls}] {call.feature:<18} rate limited or over budget, skipped")
                    break
                wait = retry_after_s(err)
                print(f"          rate limited, waiting {wait:.1f}s")
                time.sleep(wait)
        if resp is None:
            failed += 1
            continue
        per_feature[call.feature] += 1
        u = resp.usage
        print(f"[{i + 1:>3}/{calls}] {call.feature:<18} {resp.model:<20} "
              f"{u.prompt_tokens:>5} in {u.completion_tokens:>5} out")
        if pause and i < calls - 1:
            time.sleep(pause)
    took = time.perf_counter() - started
    print(f"\nSent {calls - failed} calls in {took:.1f}s{f' ({failed} skipped)' if failed else ''}: {dict(per_feature)}")
    print("Open the dashboard to see them:  python -m streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
