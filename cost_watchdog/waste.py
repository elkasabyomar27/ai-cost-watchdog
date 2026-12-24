"""Waste finder: rules that flag spend you could probably avoid.

Each rule takes the call log as a DataFrame and returns a list of Findings,
with an estimate of the money wasted and a suggested fix. Duplicate calls are
counted by the duplicate rule only, so the other rules skip them and the
estimates can be added up without double counting. The thresholds below
are deliberately simple; tune them for your traffic.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd

from .pricing import cost_usd, lookup

# Rule 1: the same long prompt prefix sent again and again.
LONG_PREFIX_TOKENS = 1000      # a prefix this long is worth caching
MIN_PREFIX_REPEATS = 5         # ...once it has been sent this many times
CACHED_INPUT_DISCOUNT = 0.5    # share of input price saved on cached tokens (OpenAI: 50%, others up to 90%)

# Rule 2: easy requests sent to an expensive model.
EASY_MAX_INPUT_TOKENS = 300
EASY_MAX_OUTPUT_TOKENS = 100
MIN_EASY_CALLS = 3

# Rule 3: identical requests repeated within a short window.
DUPLICATE_WINDOW = pd.Timedelta(hours=1)


@dataclass
class Finding:
    rule: str
    title: str
    feature: str
    model: str
    count: int
    est_wasted_usd: float
    suggestion: str
    example: str


COLUMNS = list(Finding.__dataclass_fields__)


def _ok_calls(df: pd.DataFrame) -> pd.DataFrame:
    """Successful calls the provider was paid for; cached answers cost nothing, so they waste nothing."""
    calls = df[df["status"] == "ok"] if "status" in df else df
    return calls[calls["saved_by"] != "cache"] if "saved_by" in calls else calls


def _duplicate_mask(calls: pd.DataFrame) -> pd.Series:
    """True for calls that repeat an identical request made within DUPLICATE_WINDOW."""
    ordered = calls.sort_values("ts")
    gap = ordered.groupby("request_hash")["ts"].diff()
    return (gap.notna() & (gap <= DUPLICATE_WINDOW)).reindex(calls.index)


def _unique_calls(df: pd.DataFrame) -> pd.DataFrame:
    """OK calls minus duplicates, so a wasted dollar is only counted by one rule."""
    calls = _ok_calls(df)
    return calls[~_duplicate_mask(calls)]


def repeated_long_prefix(df: pd.DataFrame) -> list[Finding]:
    calls = _unique_calls(df)
    calls = calls[calls["prefix_tokens"] >= LONG_PREFIX_TOKENS]
    findings = []
    for (feature, _), group in calls.groupby(["feature", "prefix_hash"]):
        if len(group) < MIN_PREFIX_REPEATS:
            continue
        group = group.sort_values("ts")
        repeats = group.iloc[1:]  # the first send cannot be served from cache
        wasted = 0.0
        for row in repeats.itertuples():
            found = lookup(row.model)
            if found:
                wasted += row.prefix_tokens * found[1].input_per_m / 1e6 * CACHED_INPUT_DISCOUNT
        tokens = int(group["prefix_tokens"].iloc[0])
        models = ", ".join(sorted(group["model"].unique()))
        findings.append(
            Finding(
                rule="repeated_long_prompt",
                title=f"Same {tokens:,}-token prompt prefix sent {len(group)} times",
                feature=feature,
                model=models,
                count=len(group),
                est_wasted_usd=wasted,
                suggestion=(
                    "Turn on prompt caching: keep this fixed prefix byte-for-byte identical "
                    "at the start of the prompt and put the changing part last, so the "
                    "provider bills repeats at the cached-input rate. If the prefix is "
                    "mostly reference text, consider trimming it or retrieving only the "
                    "relevant parts."
                ),
                example=str(group["prompt_preview"].iloc[-1]),
            )
        )
    return findings


def easy_request_on_expensive_model(df: pd.DataFrame) -> list[Finding]:
    calls = _unique_calls(df)
    easy = calls[
        (calls["input_tokens"] <= EASY_MAX_INPUT_TOKENS) & (calls["output_tokens"] <= EASY_MAX_OUTPUT_TOKENS)
    ]
    findings = []
    for (feature, model), group in easy.groupby(["feature", "model"]):
        found = lookup(model)
        if not found or found[1].tier != "expensive" or not found[1].cheaper_alternative:
            continue
        if len(group) < MIN_EASY_CALLS:
            continue
        alt = found[1].cheaper_alternative
        alt_cost = sum(cost_usd(alt, r.input_tokens, r.output_tokens) for r in group.itertuples())
        wasted = float(group["cost_usd"].sum()) - alt_cost
        avg_in = group["input_tokens"].mean()
        avg_out = group["output_tokens"].mean()
        findings.append(
            Finding(
                rule="expensive_model_for_easy_task",
                title=f"{len(group)} short requests (avg {avg_in:.0f} in / {avg_out:.0f} out tokens) sent to {model}",
                feature=feature,
                model=model,
                count=len(group),
                est_wasted_usd=wasted,
                suggestion=(
                    f"Route these to {alt}. Short prompts with short answers (classification, "
                    f"extraction, yes/no, rewording) rarely need {model}. Spot-check a sample "
                    f"of outputs on {alt} first, then switch, or add a router that sends only "
                    f"long or hard requests to {model}. Auto-save's `route` setting does this for calls "
                    f"with a max_tokens of {EASY_MAX_OUTPUT_TOKENS} or less."
                ),
                example=str(group["prompt_preview"].iloc[-1]),
            )
        )
    return findings


def duplicate_calls(df: pd.DataFrame) -> list[Finding]:
    calls = _ok_calls(df)
    dups = calls[_duplicate_mask(calls)]
    findings = []
    for (feature, model), group in dups.groupby(["feature", "model"]):
        distinct = group["request_hash"].nunique()
        findings.append(
            Finding(
                rule="duplicate_calls",
                title=f"{len(group)} repeat calls with identical requests ({distinct} distinct prompts)",
                feature=feature,
                model=model,
                count=len(group),
                est_wasted_usd=float(group["cost_usd"].sum()),
                suggestion=(
                    "Cache responses keyed on the full request (model + messages + "
                    "parameters): switch on auto-save's `cache` setting for this feature, or "
                    "use your own cache with a TTL. Identical "
                    "requests were sent again within "
                    f"{int(DUPLICATE_WINDOW.total_seconds() // 60)} minutes; each repeat "
                    "paid full price for an answer you already had. Also check for retry "
                    "loops and double-submits in the UI."
                ),
                example=str(group["prompt_preview"].iloc[-1]),
            )
        )
    return findings


RULES = [repeated_long_prefix, easy_request_on_expensive_model, duplicate_calls]


def find_waste(df: pd.DataFrame) -> pd.DataFrame:
    """Run every rule and return the findings, biggest waste first."""
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    findings = [f for rule in RULES for f in rule(df)]
    out = pd.DataFrame([asdict(f) for f in findings], columns=COLUMNS)
    return out.sort_values("est_wasted_usd", ascending=False, ignore_index=True)
