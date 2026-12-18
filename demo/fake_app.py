"""A small fake app that sends live traffic through the proxy with the OpenAI SDK.

The only changes an existing app needs are the base_url and an X-Feature header:

    client = OpenAI(base_url="http://localhost:8000/v1", default_headers={"X-Feature": "faq-bot"})

Start the proxy first, then run:  python -m demo.fake_app [--calls 60]
"""

from __future__ import annotations

import argparse
import os
import random
import time
from collections import Counter

from openai import OpenAI

from .scenarios import random_call

PROXY_URL = os.environ.get("WATCHDOG_URL", "http://localhost:8000/v1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=60)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    # With the mock provider the key is ignored; with a real upstream the proxy
    # uses its own UPSTREAM_API_KEY, or passes this one through.
    client = OpenAI(base_url=PROXY_URL, api_key=os.environ.get("OPENAI_API_KEY", "sk-demo"))

    per_feature: Counter[str] = Counter()
    started = time.perf_counter()
    for i in range(args.calls):
        call = random_call(rng)
        resp = client.chat.completions.create(**call.body, extra_headers={"X-Feature": call.feature})
        per_feature[call.feature] += 1
        u = resp.usage
        print(f"[{i + 1:>3}/{args.calls}] {call.feature:<18} {resp.model:<12} {u.prompt_tokens:>5} in {u.completion_tokens:>5} out")
    print(f"\nSent {args.calls} calls in {time.perf_counter() - started:.1f}s: {dict(per_feature)}")
    print("Open the dashboard to see them:  python -m streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
