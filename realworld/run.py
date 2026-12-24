"""A real workload through the watchdog on Groq's free tier.

Dataset: Banking77 (PolyAI), real customer-support queries to a digital bank,
each labelled with one of 77 intents. License: CC BY 4.0.
https://github.com/PolyAI-LDN/task-specific-datasets (Casanueva et al., 2020,
"Efficient Intent Detection with Dual Sentence Encoders"). This script uses a
fixed random sample of the test split, plus one example per intent from the
train split; the files are downloaded, not redistributed.

The workload, a small support pipeline:

  intent-classifier  gpt-oss-20b, 5 tickets per call, with a long few-shot
                     prompt (one example per intent) resent on every call:
                     waste the "repeated long prompt" rule should catch
  urgency-triage     gpt-oss-120b answering "urgent" or "routine": an
                     expensive model on an easy task, on purpose
  (retry bug)        some classifier calls are sent twice, as a client with a
                     bad retry would: duplicate calls
  reply-drafter      gpt-oss-20b drafts a reply, under a tiny enforced budget
                     (realworld/budgets.toml), so the proxy starts blocking it

The script starts its own proxy (Groq provider, separate database
realworld/run.db, the budgets above), paces calls to the account's free-tier
limits as reported in Groq's rate-limit headers, and writes
realworld/results.json. Needs GROQ_API_KEY in .env. Nothing here is paid.

Run:  python -m realworld.run [--tickets 300]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx
from openai import APIStatusError, OpenAI

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = HERE / "data"
DB = HERE / "run.db"
BUDGETS = HERE / "budgets.toml"
RESULTS = HERE / "results.json"
PORT = 8020

SOURCE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"
FILES = {  # name -> sha256, so a changed upstream file is noticed
    "test.csv": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
    "train.csv": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
}

CHEAP, EXPENSIVE = "openai/gpt-oss-20b", "openai/gpt-oss-120b"
BATCH = 5
RETRY_BUG_EVERY = 7          # every 7th classifier call is sent twice
MIN_GAP_S = 6.5              # per model: the free tier allows 10 requests a minute
RESERVE_REQUESTS = 5         # leave this many of the day's requests per model unused


# ---------------------------------------------------------------- data

def fetch_data() -> None:
    DATA.mkdir(exist_ok=True)
    for name, sha in FILES.items():
        path = DATA / name
        if not path.exists():
            print(f"downloading {name} ...")
            resp = httpx.get(f"{SOURCE}/{name}", timeout=60, follow_redirects=True)
            resp.raise_for_status()
            path.write_bytes(resp.content)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != sha:
            sys.exit(f"{path} does not match the expected checksum; delete it and rerun")


def read_rows(name: str) -> list[dict[str, str]]:
    with open(DATA / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def classifier_prompt(train: list[dict[str, str]]) -> tuple[str, list[str]]:
    """The fixed system prompt: every intent with one example query."""
    rng = random.Random(77)
    by_label: dict[str, list[str]] = {}
    for row in train:
        by_label.setdefault(row["category"], []).append(row["text"])
    labels = sorted(by_label)
    lines = [f"- {label}: e.g. \"{rng.choice(by_label[label])}\"" for label in labels]
    prompt = (
        "You label customer messages sent to a digital bank's support team. "
        "Each message gets exactly one intent from this list (intent: example message):\n"
        + "\n".join(lines)
        + "\n\nYou will get numbered messages. Answer with one line per message, in order, "
        "formatted as `<number>. <intent>`, using the intent names exactly as written above. "
        "No other text."
    )
    return prompt, labels


TRIAGE_PROMPT = ("You triage messages to a bank's support team. Reply with exactly one word: "
                 "urgent (money at risk, card lost or stolen, account locked) or routine.")
REPLY_PROMPT = ("You are a support agent at a digital bank. Write a short, friendly reply to the "
                "customer's message in at most three sentences. Do not invent account details.")


# ---------------------------------------------------------------- pacing

def parse_duration(text: str | None) -> float:
    """Groq's reset headers: '929ms', '7.5s', '1m2.5s', '2h24m0s'."""
    if not text:
        return 0.0
    if text.endswith("ms") and text[:-2].replace(".", "", 1).isdigit():
        return float(text[:-2]) / 1000
    total = 0.0
    for amount, unit in re.findall(r"([\d.]+)(h|m|s)", text):
        total += float(amount) * {"h": 3600, "m": 60, "s": 1}[unit]
    return total


@dataclass
class ModelPacer:
    last_call: float = 0.0
    remaining_tokens: int | None = None
    tokens_reset_s: float = 0.0
    remaining_requests: int | None = None

    def wait(self, est_tokens: int) -> None:
        gap = MIN_GAP_S - (time.monotonic() - self.last_call)
        if gap > 0:
            time.sleep(gap)
        if self.remaining_tokens is not None and self.remaining_tokens < est_tokens:
            time.sleep(self.tokens_reset_s + 0.5)

    def update(self, headers: httpx.Headers) -> None:
        self.last_call = time.monotonic()
        if "x-ratelimit-remaining-tokens" in headers:
            self.remaining_tokens = int(headers["x-ratelimit-remaining-tokens"])
            self.tokens_reset_s = parse_duration(headers.get("x-ratelimit-reset-tokens"))
        if "x-ratelimit-remaining-requests" in headers:
            self.remaining_requests = int(headers["x-ratelimit-remaining-requests"])

    def out_of_requests(self) -> bool:
        return self.remaining_requests is not None and self.remaining_requests <= RESERVE_REQUESTS


@dataclass
class Tally:
    sent: Counter = field(default_factory=Counter)
    blocked: Counter = field(default_factory=Counter)
    rate_limited_waits: int = 0
    skipped_for_daily_limit: Counter = field(default_factory=Counter)


class Runner:
    def __init__(self, base_url: str):
        # Retries are handled here, so the SDK's own are off.
        self.client = OpenAI(base_url=base_url, api_key="unused-the-proxy-has-the-key", max_retries=0)
        self.pacers = {CHEAP: ModelPacer(), EXPENSIVE: ModelPacer()}
        self.tally = Tally()

    def call(self, feature: str, model: str, messages: list[dict], max_tokens: int, est_tokens: int) -> str | None:
        pacer = self.pacers[model]
        if pacer.out_of_requests():
            self.tally.skipped_for_daily_limit[feature] += 1
            return None
        for _ in range(4):
            pacer.wait(est_tokens)
            try:
                raw = self.client.chat.completions.with_raw_response.create(
                    model=model, messages=messages, max_tokens=max_tokens, reasoning_effort="low",
                    temperature=0, extra_headers={"X-Feature": feature},
                )
            except APIStatusError as err:
                pacer.update(err.response.headers)
                body = err.response.text
                if err.status_code == 429 and "budget_exceeded" in body:
                    self.tally.blocked[feature] += 1
                    return None
                if err.status_code == 429:
                    self.tally.rate_limited_waits += 1
                    wait = float(err.response.headers.get("retry-after", 10))
                    print(f"    rate limited on {model}, waiting {wait:.0f}s")
                    time.sleep(wait + 0.5)
                    continue
                print(f"    {feature}: HTTP {err.status_code}, skipped")
                return None
            pacer.update(raw.headers)
            self.tally.sent[feature] += 1
            return raw.parse().choices[0].message.content or ""
        return None


# ---------------------------------------------------------------- run

def start_proxy() -> subprocess.Popen:
    env = {**os.environ, "WATCHDOG_PROVIDER": "groq", "WATCHDOG_DB": str(DB), "BUDGETS_FILE": str(BUDGETS),
           "AUTOSAVE_FILE": str(HERE / "autosave.off")}  # no such file: this run measures waste, so nothing is auto-saved
    env.pop("BUDGET_WEBHOOK_URL", None)  # alerts go to the proxy's log only
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "cost_watchdog.proxy:app", "--port", str(PORT), "--log-level", "warning"],
        cwd=ROOT, env=env,
    )
    for _ in range(60):
        try:
            if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=2).json().get("provider") == "groq":
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    proc.terminate()
    sys.exit("the proxy did not start (is GROQ_API_KEY set in .env?)")


def parse_labels(text: str, n: int, labels: list[str]) -> list[str | None]:
    found: dict[int, str] = {}
    for num, label in re.findall(r"^\s*(\d+)[.)]\s*`?([A-Za-z_]+)`?", text or "", re.M):
        if label in labels:
            found[int(num)] = label
    return [found.get(i + 1) for i in range(n)]


def run(n_tickets: int, seed: int) -> dict:
    fetch_data()
    test, train = read_rows("test.csv"), read_rows("train.csv")
    system, labels = classifier_prompt(train)
    tickets = random.Random(seed).sample(test, n_tickets)

    DB.unlink(missing_ok=True)  # a fresh log for every run
    proxy = start_proxy()
    started = datetime.now(timezone.utc)
    runner = Runner(f"http://127.0.0.1:{PORT}/v1")
    predictions: list[str | None] = []
    try:
        batches = [tickets[i : i + BATCH] for i in range(0, len(tickets), BATCH)]
        for b, batch in enumerate(batches, start=1):
            user = "\n".join(f"{i}. {t['text']}" for i, t in enumerate(batch, start=1))
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            answer = runner.call("intent-classifier", CHEAP, messages, 800, 2600)
            predictions += parse_labels(answer, len(batch), labels) if answer is not None else [None] * len(batch)
            if b % RETRY_BUG_EVERY == 0:  # the "retry bug": the same request again
                runner.call("intent-classifier", CHEAP, messages, 800, 2600)

            first = batch[0]["text"]
            runner.call("urgency-triage", EXPENSIVE,
                        [{"role": "system", "content": TRIAGE_PROMPT}, {"role": "user", "content": first}], 200, 300)
            runner.call("reply-drafter", CHEAP,
                        [{"role": "system", "content": REPLY_PROMPT}, {"role": "user", "content": first}], 300, 400)
            done = sum(p is not None for p in predictions)
            print(f"batch {b:>2}/{len(batches)}  sent {sum(runner.tally.sent.values()):>3}  "
                  f"blocked {sum(runner.tally.blocked.values()):>2}  labelled {done}/{len(predictions)}")
    finally:
        time.sleep(2)  # let the proxy's background budget check finish
        proxy.terminate()
        proxy.wait(timeout=20)

    return summarize(tickets, predictions, runner.tally, started)


# ---------------------------------------------------------------- report

def summarize(tickets, predictions, tally: Tally, started: datetime) -> dict:
    sys.path.insert(0, str(ROOT))
    import sqlite3

    from cost_watchdog import budgets, db
    from cost_watchdog.waste import find_waste

    calls = db.load_calls(DB)
    ok = calls[calls["status"] == "ok"]
    per_feature = (
        calls.groupby(["feature", "model"])
        .agg(calls=("id", "size"), input_tokens=("input_tokens", "sum"),
             output_tokens=("output_tokens", "sum"), cost_usd=("cost_usd", "sum"))
        .reset_index()
    )
    waste = find_waste(calls)
    conn = sqlite3.connect(DB)
    try:
        alerts = [dict(zip(("budget", "state"), r)) for r in
                  conn.execute("SELECT budget, state FROM budget_alerts ORDER BY sent_at")]
    except sqlite3.OperationalError:
        alerts = []
    finally:
        conn.close()
    labelled = [(t["category"], p) for t, p in zip(tickets, predictions) if p is not None]
    total_cost = float(calls["cost_usd"].sum())
    return {
        "run_started_utc": started.isoformat(timespec="seconds"),
        "dataset": "Banking77 test split (PolyAI, CC BY 4.0), fixed random sample",
        "tickets": len(tickets),
        "calls_logged": int(len(calls)),
        "calls_ok": int(len(ok)),
        "calls_by_status": {k: int(v) for k, v in calls["status"].value_counts().items()},
        "input_tokens": int(calls["input_tokens"].sum()),
        "output_tokens": int(calls["output_tokens"].sum()),
        "cost_usd_at_groq_list_prices": round(total_cost, 6),
        "cost_usd_on_free_tier": 0.0,
        "per_feature": [
            {**r, "calls": int(r["calls"]), "input_tokens": int(r["input_tokens"]),
             "output_tokens": int(r["output_tokens"]), "cost_usd": round(float(r["cost_usd"]), 6)}
            for r in per_feature.to_dict("records")
        ],
        "median_latency_ms": {m: round(float(v), 0) for m, v in ok.groupby("model")["latency_ms"].median().items()},
        "classifier_accuracy": round(sum(g == p for g, p in labelled) / len(labelled), 3) if labelled else None,
        "tickets_labelled": len(labelled),
        "classifier_correct": sum(g == p for g, p in labelled),
        "classifier_accuracy_all_tickets": round(sum(g == p for g, p in labelled) / len(tickets), 3),
        "waste": [
            {"rule": w.rule, "feature": w.feature, "model": w.model, "title": w.title,
             "est_wasted_usd": round(float(w.est_wasted_usd), 6)}
            for w in waste.itertuples()
        ],
        "waste_total_usd": round(float(waste["est_wasted_usd"].sum()) if not waste.empty else 0.0, 6),
        "waste_share": round(float(waste["est_wasted_usd"].sum()) / total_cost, 3) if total_cost and not waste.empty else 0.0,
        "budgets": [{"name": b.name, "feature": b.feature, "period": b.period, "limit_usd": b.limit_usd,
                     "enforce": b.enforce} for b in budgets.load(BUDGETS).budgets],
        "blocked_by_budget": dict(tally.blocked),
        "budget_alerts": alerts,
        "rate_limit_waits": tally.rate_limited_waits,
        "skipped_for_daily_limit": dict(tally.skipped_for_daily_limit),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickets", type=int, default=300, help="tickets to process (default 300, in batches of 5)")
    parser.add_argument("--seed", type=int, default=2020)
    args = parser.parse_args()
    results = run(args.tickets, args.seed)
    RESULTS.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
