"""AI cost watchdog dashboard.

Run:  python -m streamlit run dashboard/app.py
Demo mode (seeded data only, safe to host):  WATCHDOG_DEMO=1, or run streamlit_app.py
"""

from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cost_watchdog import budgets, db  # noqa: E402
from cost_watchdog.waste import find_waste  # noqa: E402
from demo import hosted  # noqa: E402

# Validated categorical palette, assigned in fixed order (never by rank).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SINGLE = SERIES[0]
OTHER = "#9c9c9c"

RULE_LABELS = {
    "repeated_long_prompt": "Repeated long prompt",
    "expensive_model_for_easy_task": "Expensive model, easy task",
    "duplicate_calls": "Duplicate calls",
}

st.set_page_config(page_title="AI cost watchdog", layout="wide")

REPO_URL = "https://github.com/elkasabyomar27/ai-cost-watchdog"
DEMO = hosted.enabled()
if DEMO:
    # Before anything reads the log: switch to seeded demo data and demo budgets.
    with st.spinner("Generating demo traffic..."):
        hosted.prepare()


@st.cache_data(ttl=10)
def load() -> pd.DataFrame:
    return db.load_calls()


def color_map(names: list[str]) -> dict[str, str]:
    """Stable color per entity: sorted by name, first 7 get a slot, the rest share gray."""
    ordered = sorted(names)
    return {n: (SERIES[i] if i < 7 else OTHER) for i, n in enumerate(ordered)}


def style(fig, height=340):
    fig.update_layout(
        height=height,
        margin=dict(l=8, r=56, t=8, b=8),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        bargap=0.25,
        hoverlabel=dict(bgcolor="white"),
    )
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", title=None, zeroline=False)
    return fig


def usd(x: float) -> str:
    return f"${x:,.2f}" if abs(x) >= 1 else f"${x:,.4f}"


df = load()

st.title("AI cost watchdog")
if DEMO:
    st.info(
        f"**Live demo.** Two weeks of simulated traffic from a pretend product with five AI features, "
        f"three of them wasteful on purpose. No real model is called and no API key is used. "
        f"[Source and setup on GitHub]({REPO_URL})."
    )
    st.caption("Every call through the proxy, priced. Data: generated demo log, refreshed daily.")
else:
    st.caption(f"Every call through the proxy, priced. Log: `{db.db_path().name}`")

if df.empty:
    st.info(
        "No calls logged yet. Start the proxy (`python -m uvicorn cost_watchdog.proxy:app --port 8000`) "
        "and send traffic, or load demo history with `python -m demo.seed`."
    )
    st.stop()

# ---- Filters (one row) ----
min_day, max_day = df["ts"].min().date(), df["ts"].max().date()
f1, f2, f3, f4 = st.columns([2, 2, 2, 1])
with f1:
    span = st.selectbox("Time range", ["Last 7 days", "Last 14 days", "Last 30 days", "All time"], index=1)
with f2:
    features = st.multiselect("Feature", sorted(df["feature"].unique()))
with f3:
    models = st.multiselect("Model", sorted(df["model"].unique()))
with f4:
    st.write("")
    if st.button("Refresh", width="stretch"):
        load.clear()
        st.rerun()

view = df
if span != "All time":
    days = int(span.split()[1])
    view = view[view["ts"] >= df["ts"].max() - timedelta(days=days)]
if features:
    view = view[view["feature"].isin(features)]
if models:
    view = view[view["model"].isin(models)]

if view.empty:
    st.warning("No calls match these filters.")
    st.stop()

feature_colors = color_map(list(df["feature"].unique()))
waste = find_waste(view)

# ---- KPI row ----
k1, k2, k3, k4, k5 = st.columns(5)
n_days = max(1, (view["ts"].max() - view["ts"].min()).days + 1)
k1.metric("Total spend", usd(view["cost_usd"].sum()))
k2.metric("Calls", f"{len(view):,}")
k3.metric("Avg cost / call", usd(view["cost_usd"].mean()))
k4.metric("Median latency", f"{view['latency_ms'].median():,.0f} ms")
wasted = waste["est_wasted_usd"].sum() if not waste.empty else 0.0
k5.metric(
    "Avoidable spend",
    usd(wasted),
    f"{wasted / view['cost_usd'].sum():.0%} of total" if view["cost_usd"].sum() else None,
    delta_color="off",
    delta_arrow="off",
    help="Sum of the waste finder's estimates below.",
)

# ---- Budgets (current UTC day/month, independent of the filters above) ----
try:
    budget_statuses = budgets.evaluate(budgets.load())
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read budgets from `{budgets.budgets_path().name}`: {exc}")
    budget_statuses = []
if budget_statuses:
    st.subheader("Budgets")
    st.caption("Spend in the current UTC day or month, whatever the filters above say.")
    cols = st.columns(min(3, len(budget_statuses)))
    for i, s in enumerate(budget_statuses):
        b = s.budget
        badge = {"ok": ":green-badge[OK]", "warning": ":orange-badge[Warning]", "exceeded": ":red-badge[Exceeded]"}[s.state]
        scope = f"`{b.feature}`" if b.feature else "all features"
        with cols[i % len(cols)].container(border=True):
            st.markdown(f"**{b.name}** {badge}  \n{scope}, {budgets.ADJECTIVE[b.period]}"
                        f"{' · enforced' if b.enforce else ''}")
            # Escape $: Streamlit markdown reads $...$ as LaTeX.
            label = f"{usd(s.spent_usd)} of {usd(b.limit_usd)} ({s.pct:.0%})".replace("$", "\\$")
            st.progress(min(1.0, s.pct), text=label)
            st.caption(f"On track for {usd(s.projected_usd)}".replace("$", "\\$") + f" by the end of the {b.period}.")

# ---- Spend per day ----
st.subheader("Spend per day")
daily = (
    view.assign(day=view["ts"].dt.floor("D").dt.tz_localize(None))
    .groupby(["day", "feature"], as_index=False)["cost_usd"]
    .sum()
)
fig = px.bar(
    daily,
    x="day",
    y="cost_usd",
    color="feature",
    color_discrete_map=feature_colors,
    category_orders={"feature": sorted(feature_colors)},
    labels={"cost_usd": "Spend (USD)", "day": "Day", "feature": "Feature"},
)
fig.update_traces(hovertemplate="%{x|%b %d}<br>%{fullData.name}: $%{y:.2f}<extra></extra>",
                  marker_line_color="white", marker_line_width=1)
fig.update_yaxes(tickprefix="$")
st.plotly_chart(style(fig), width="stretch", key="daily")

# ---- Per model / per feature ----
left, right = st.columns(2)
with left:
    st.subheader("Spend per model")
    by_model = (
        view.groupby("model", as_index=False)
        .agg(cost_usd=("cost_usd", "sum"), calls=("id", "size"), input_tokens=("input_tokens", "sum"),
             output_tokens=("output_tokens", "sum"))
        .sort_values("cost_usd")
    )
    fig = px.bar(by_model, x="cost_usd", y="model", orientation="h", text="cost_usd",
                 custom_data=["calls", "input_tokens", "output_tokens"])
    fig.update_traces(marker_color=SINGLE, texttemplate="$%{x:.2f}", textposition="outside", cliponaxis=False,
                      hovertemplate="<b>%{y}</b><br>$%{x:.2f}<br>%{customdata[0]:,} calls<br>"
                                    "%{customdata[1]:,} in / %{customdata[2]:,} out tokens<extra></extra>")
    fig.update_xaxes(tickprefix="$", showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    st.plotly_chart(style(fig, 300), width="stretch", key="by_model")

with right:
    st.subheader("Spend per feature")
    by_feature = (
        view.groupby("feature", as_index=False)
        .agg(cost_usd=("cost_usd", "sum"), calls=("id", "size"))
        .sort_values("cost_usd")
    )
    fig = px.bar(by_feature, x="cost_usd", y="feature", orientation="h", text="cost_usd", custom_data=["calls"])
    fig.update_traces(marker_color=SINGLE, texttemplate="$%{x:.2f}", textposition="outside", cliponaxis=False,
                      hovertemplate="<b>%{y}</b><br>$%{x:.2f}<br>%{customdata[0]:,} calls<extra></extra>")
    fig.update_xaxes(tickprefix="$", showgrid=True, gridcolor="rgba(128,128,128,0.15)")
    fig.update_yaxes(gridcolor="rgba(0,0,0,0)")
    st.plotly_chart(style(fig, 300), width="stretch", key="by_feature")

# ---- Waste finder ----
st.subheader("Waste finder")
if waste.empty:
    st.success("No waste patterns found in this range.")
else:
    st.caption("Estimates of spend a fix would have avoided. Duplicate calls are counted once, so rows add up.")
    for row in waste.itertuples():
        with st.container(border=True):
            a, b = st.columns([5, 1])
            a.markdown(f"**{RULE_LABELS.get(row.rule, row.rule)}** in `{row.feature}` ({row.model})  \n{row.title}")
            b.metric("Avoidable", usd(row.est_wasted_usd), label_visibility="visible")
            st.markdown(f"**Fix:** {row.suggestion}")
            st.caption(f"Example prompt: {row.example}".replace("$", "\\$"))  # $ would start LaTeX

# ---- Most expensive prompts ----
st.subheader("Most expensive prompts")
top = view.nlargest(15, "cost_usd")[
    ["ts", "feature", "model", "input_tokens", "output_tokens", "cost_usd", "latency_ms", "prompt_preview"]
]
st.dataframe(
    top,
    hide_index=True,
    width="stretch",
    column_config={
        "ts": st.column_config.DatetimeColumn("Time", format="MMM D, HH:mm"),
        "feature": "Feature",
        "model": "Model",
        "input_tokens": st.column_config.NumberColumn("In tokens", format="%d"),
        "output_tokens": st.column_config.NumberColumn("Out tokens", format="%d"),
        "cost_usd": st.column_config.NumberColumn("Cost", format="$%.4f"),
        "latency_ms": st.column_config.NumberColumn("Latency", format="%.0f ms"),
        "prompt_preview": st.column_config.TextColumn("Prompt", width="large"),
    },
)

with st.expander("Data tables (spend per day, model, feature)"):
    st.dataframe(daily.pivot(index="day", columns="feature", values="cost_usd").fillna(0).round(4),
                 width="stretch")
    st.dataframe(by_model.sort_values("cost_usd", ascending=False), hide_index=True, width="stretch")
    st.dataframe(by_feature.sort_values("cost_usd", ascending=False), hide_index=True, width="stretch")
