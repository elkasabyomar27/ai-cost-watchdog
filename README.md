# AI cost watchdog

[![tests](https://github.com/elkasabyomar27/ai-cost-watchdog/actions/workflows/tests.yml/badge.svg)](https://github.com/elkasabyomar27/ai-cost-watchdog/actions/workflows/tests.yml)

**See where your LLM money goes, and what to change to spend less.** A drop-in proxy logs the cost of every AI call; a dashboard breaks it down and points at the waste, and optional auto-save fixes some of it for you.

**[▶ Live demo](https://ai-cost-watchdog.streamlit.app)** · no sign-up, runs on simulated traffic

![The dashboard in demo mode: KPIs, budgets, spend per day, the waste finder, and filtering to one feature](docs/screenshots/demo.gif)

- **Cost per call, per feature:** change one base URL and every call is priced and tagged by the part of your app that made it.
- **Waste finder:** flags repeated long prompts, expensive models doing easy work, and duplicate calls, each with a dollar estimate and a fix.
- **Auto-save (opt-in):** answers identical calls from a cache and sends short, easy calls to a cheaper model, then shows the money saved.
- **Budgets:** daily or monthly limits with Slack-style alerts and optional hard caps.
- **Works with any OpenAI-compatible API:** free mock provider by default, Groq's free tier, or OpenAI.

**Real numbers:** on 300 real support messages run through Groq, it found [43% of the spend avoidable](#real-world-run) and its budget cap blocked 53 calls.

Built with Python, FastAPI, SQLite, pandas, Streamlit and Plotly. 148 tests run in CI on every push.

## Why

LLM bills grow quietly. One feature resends a 2,000-token system prompt on every message. Another uses a frontier model to answer "is this spam?". Provider dashboards show a total, but not *which part of your app* spent it or *what to change*. This project answers both questions with nothing more than a base-URL change.

## How it works

```
your app ──(OpenAI SDK, base_url=proxy)──▶ proxy (FastAPI) ──▶ mock | Groq | OpenAI-compatible API
                                              │  └─ auto-save (opt-in): response cache, cheaper model
                                              ▼
                                        SQLite call log ──▶ waste finder ──▶ dashboard (Streamlit)
```

| Part | File | What it does |
|---|---|---|
| Proxy | `cost_watchdog/proxy.py` | `POST /v1/chat/completions` (normal and streamed) and `GET /v1/models`, OpenAI-compatible. Reads the feature tag from the `X-Feature` header. Passes the upstream's `retry-after` and `x-ratelimit-*` headers back to the caller. A logging failure never fails the request. |
| Providers | `cost_watchdog/providers.py` | `mock` (deterministic fake answers, simulated latency, $0), `groq`, `openai` (any OpenAI-compatible base URL). |
| Price table | `cost_watchdog/pricing.py` | $ per 1M input/output tokens per model. Dated names like `gpt-4o-2024-08-06` match by longest prefix. Unknown models are logged with cost 0 and status `unknown_model`. |
| Fingerprints | `cost_watchdog/fingerprint.py` | `prefix_hash` (the system prompt, for the caching rule) and `request_hash` (model + messages + params, for the duplicate rule). |
| Waste finder | `cost_watchdog/waste.py` | Pure functions over the call log. Each finding has an estimated dollar waste and a fix. |
| Auto-save | `cost_watchdog/autosave.py`, `cache.py` | Opt-in per feature from `autosave.toml`: an in-memory response cache and routing of easy calls to a cheaper model. Each saved call is logged with what it would have cost. |
| Budgets | `cost_watchdog/budgets.py` | Daily/monthly limits from `budgets.toml`, one-time alerts per period, optional enforcement (HTTP 429). |
| Dashboard | `dashboard/app.py` | KPIs, budget status, spend per day/model/feature, money saved, waste findings, and the most expensive prompts. |
| Real-world run | `realworld/` | A 300-message support pipeline on Groq's free tier with planted waste and a tiny budget; results in `results.json`. |
| Demo | `demo/` | `seed.py` writes 14 days of backdated traffic, up to now, with auto-save on for the last 5. `fake_app.py` sends live traffic through the proxy with the OpenAI SDK. `hosted.py` is the dashboard's demo mode. |

![Dashboard overview](docs/screenshots/overview.png)

## Quickstart

Needs Python 3.11 or newer. No API key: everything runs on the free mock provider.

```bash
pip install -r requirements.txt

# 1. Load two weeks of demo history (about 6,000 calls, ending now)
python -m demo.seed

# 2. Turn on budgets (optional): copy the example, then edit the limits
cp budgets.example.toml budgets.toml          # Windows: copy budgets.example.toml budgets.toml
python -m cost_watchdog.budgets               # prints each budget's status
cp autosave.example.toml autosave.toml        # optional: switch auto-save on for two demo features

# 3. Start the proxy (mock provider: free, no key needed)
python -m uvicorn cost_watchdog.proxy:app --port 8000

# 4. In another terminal, send live traffic through it
python -m demo.fake_app --calls 60

# 5. Open the dashboard
python -m streamlit run dashboard/app.py
```

Just want to look around? `python -m streamlit run streamlit_app.py` opens the dashboard in [demo mode](#deploy-a-free-live-demo) with nothing to set up beyond `pip install`.

## Point your own app at it

Change the base URL, and tag each part of your app with a header:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="anything",  # the proxy uses its own upstream key if it has one
    default_headers={"X-Feature": "support-chat"},
)
client.chat.completions.create(model="gpt-4o-mini", messages=[{"role": "user", "content": "Hi"}])
```

You can also tag per call with `extra_headers={"X-Feature": "..."}`. Calls without the header are logged as `untagged`.

### Streaming

`stream=True` works. The proxy relays each server-sent event as it arrives and logs the call when the stream ends. To get exact token counts, it asks the provider for a final usage chunk (`stream_options.include_usage`, or Groq's `x_groq.usage`). It hides that chunk from callers who didn't request it, so they get exactly the stream they asked for. Some streams carry no usage. For those, output tokens are estimated from the streamed text. A stream that never reaches `[DONE]` (for example, because the client disconnected) is logged as `incomplete`, and one whose upstream connection breaks is logged as `error`. Either way, the tokens that did arrive are counted.

## Use a real provider

Copy `.env.example` to `.env` (it is git-ignored) and set a provider:

```bash
# Groq (free tier): https://console.groq.com/keys
WATCHDOG_PROVIDER=groq
GROQ_API_KEY=gsk_...

# or any OpenAI-compatible API
WATCHDOG_PROVIDER=openai
UPSTREAM_BASE_URL=https://api.openai.com/v1
UPSTREAM_API_KEY=sk-...
```

Then use a model that the provider serves, for example `openai/gpt-oss-20b` on Groq. Groq calls are priced at Groq's listed on-demand rates (from its models page, December 2026), so the dashboard shows what the same traffic would cost on a paid plan.

### Groq demo mode

The demo app runs on real Groq models too. Start the proxy with Groq, then run the app as usual:

```bash
# terminal 1 (GROQ_API_KEY in .env)
WATCHDOG_PROVIDER=groq python -m uvicorn cost_watchdog.proxy:app --port 8000

# terminal 2
python -m demo.fake_app            # detects Groq from the proxy's /health
```

On Windows PowerShell, set the provider with `$env:WATCHDOG_PROVIDER="groq"` first, or put `WATCHDOG_PROVIDER=groq` in `.env`.

In Groq mode the app:

- swaps model names for same-tier Groq models (`gpt-4o` and `gpt-4.1` become `openai/gpt-oss-120b`, `gpt-4o-mini` becomes `openai/gpt-oss-20b`), so the waste finder still catches the expensive model doing one-word classification
- raises `max_tokens` to at least 200 and asks for `reasoning_effort: low`, because gpt-oss spends tokens reasoning before it answers (with `max_tokens=3` the reply comes back empty)
- sends 15 calls, 3 seconds apart, by default (`--calls`, `--pause`), and when the free tier answers with a rate limit it waits as long as Groq asks (the `retry-after` header, which the proxy passes through) and retries

Force a mode with `--mode mock` or `--mode groq`.

## Budget alerts

Copy `budgets.example.toml` to `budgets.toml` (git-ignored) and set limits. The proxy re-reads the file when it changes, so no restart is needed:

```toml
warn_at = 0.8              # warn at 80% of a limit

[[budget]]
name = "Total daily"
period = "day"             # or "month"; calendar periods in UTC
limit_usd = 25

[[budget]]
name = "Report writer cap"
feature = "report-writer"  # leave out to cover all features
period = "day"
limit_usd = 5
enforce = true             # block this feature's calls once the limit is used up
```

After each logged call the proxy checks the budgets in the background. The first time a budget reaches its warning level or its limit in a period, it logs a warning and, if `BUDGET_WEBHOOK_URL` is set (in `.env`), posts `{"text": "..."}` to it, which a Slack incoming webhook accepts. Each alert is sent once per budget, period and level.

With `enforce = true`, once the budget is used up the proxy answers new calls it covers with HTTP 429 (`"type": "budget_exceeded"`) until the period resets. It sends `x-should-retry: false` so the OpenAI SDKs don't retry. Blocked calls are not logged. Enforcement is a soft cap: spend is logged when a call finishes, so calls already in flight (and long streams) can push a budget a little past its limit. If `budgets.toml` is broken, the proxy logs the error and lets calls through.

Check budgets from the command line (this also sends any pending alerts):

```bash
python -m cost_watchdog.budgets
```

The dashboard shows a progress bar per budget for the current day or month.

![Budget status](docs/screenshots/budgets.png)

## Auto-save

The waste finder tells you what to fix. Auto-save fixes two of the patterns in the proxy. It is off by default. Copy `autosave.example.toml` to `autosave.toml` (git-ignored) and list the features it may touch. The proxy re-reads the file when it changes:

```toml
[[autosave]]
feature = "faq-bot"        # required: there is no "all features" switch
cache = true               # answer identical requests from memory
cache_minutes = 60         # optional, 60 by default

[[autosave]]
feature = "ticket-classifier"
route = true               # send short, easy calls to the cheaper model
```

**Response cache.** A request with the same `request_hash` (model, messages and parameters) as one answered within `cache_minutes` gets that answer without a provider call. It works for normal and streamed calls, and an answer that arrived one way can be replayed the other way. Only complete, successful answers are stored. If the proxy has no upstream key and passes on each caller's own, callers with different keys never share answers.

**Model routing.** A call to an expensive model goes to its cheaper alternative in the price table (`gpt-4o` → `gpt-4o-mini`) when it is as short as the waste finder's "easy task" rule: about 300 input tokens or fewer, and an answer of 100 tokens or fewer. The proxy can't know an answer's length in advance, so **only calls that set `max_tokens` (or `max_completion_tokens`) to 100 or less are rerouted**. Calls with tools, images, audio, a JSON schema or `n` above 1 are left alone. If the cheaper model returns an error, the proxy sends the call to the model you asked for.

The response says what happened:

| Header | Meaning |
|---|---|
| `x-watchdog-cache: hit` | Answered from the cache |
| `x-watchdog-rerouted: gpt-4o -> gpt-4o-mini` | Answered by the cheaper model (on a cache hit too, if that model wrote the cached answer) |

With the OpenAI SDK, read them through `client.chat.completions.with_raw_response.create(...)`.

Every saved call is logged with its real cost (zero for a cache hit) and what the requested model would have charged for the same tokens. The dashboard shows the difference as **Money saved**: the total, per day and per feature. An existing `watchdog.db` is upgraded automatically.

![Money saved](docs/screenshots/money-saved.png)

Budgets count what was really spent. A used-up enforced budget still blocks a feature's calls, including ones the cache could answer. If `autosave.toml` is broken, the proxy logs the error and makes normal calls.

## Real-world run

The demo data is simulated, so here are real numbers. `realworld/run.py` runs a small support pipeline over **300 real customer-support messages** from [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) on Groq's free tier, through the proxy, with three wasteful habits built in on purpose:

| Feature | Model | What it does |
|---|---|---|
| `intent-classifier` | gpt-oss-20b | Labels 5 messages per call with one of 77 intents, using a 1,600-token few-shot prompt that it resends on every call (waste: no prompt caching). Every 7th call is sent twice, like a client with a bad retry (waste: duplicates). |
| `urgency-triage` | gpt-oss-120b | Answers "urgent" or "routine" for one message per batch (waste: an expensive model on an easy task). |
| `reply-drafter` | gpt-oss-20b | Drafts a reply to one message per batch, under a tiny enforced budget of $0.0003 a day. |

Results of the run on 2026-12-19 (raw numbers in [`realworld/results.json`](realworld/results.json)):

| | |
|---|---|
| Calls through the proxy | 135 (68 classify, 60 triage, 7 reply), all successful, none rate-limited |
| Tokens | 133,345 in, 15,396 out |
| Cost at Groq's listed prices | **$0.0299** ($0.0001 per message). On the free tier: $0 |
| Classifier accuracy | 87.5% of the 289 messages it labelled (253 correct). 84.3% of all 300; 11 answers were missing or not a valid intent |
| Median latency | 790 ms (gpt-oss-20b), 710 ms (gpt-oss-120b) |
| **Waste found** | **$0.0129, 43% of spend:** repeated 1,614-token prompt sent 60 times ($0.0081), 8 duplicate calls ($0.0031), 60 easy calls on gpt-oss-120b ($0.0017) |
| Budget enforcement | After 7 reply drafts ($0.000329 against the $0.0003 cap) the proxy answered the next **53 with HTTP 429**. Those calls never reached Groq |
| Budget alerts | 4, each sent once: warning and exceeded for the reply cap, and for the alert-only $0.025 daily total (the run ended at $0.0299, 119%) |

Notes on the numbers:

- **Prices:** Groq's listed on-demand prices from [its models page](https://console.groq.com/docs/models) on 2026-12-19: gpt-oss-20b $0.17 in / $0.36 out, gpt-oss-120b $0.33 in / $0.71 out, per 1M tokens. Reasoning tokens count as output.
- **Prompt-caching estimate:** the $0.0081 assumes cached input costs half price, the waste finder's general assumption. Groq lists no cached-input price for these models, so treat it as what caching *would* save where it's offered.
- **Soft cap:** the reply cap overshot by one call's cost, because spend is logged when a call finishes.

**Reproduce it:**

```bash
# GROQ_API_KEY in .env (free tier is enough)
python -m realworld.run              # 300 messages, about 15 minutes
python -m realworld.run --tickets 50 # a quicker, smaller run
```

The script downloads the dataset into `realworld/data/` (git-ignored) and checks its SHA-256. It starts its own proxy on port 8020 with a separate log (`realworld/run.db`) and budgets (`realworld/budgets.toml`), and stops it at the end. Calls are paced by Groq's rate-limit headers. This account's free tier allowed 100 requests a day and 8,000 tokens a minute per model. A 300-message run uses about 75 and 60 of those daily requests, so run it at most once a day. The script stops early rather than use the last 5.

**Dataset and license:** Banking77 by PolyAI, from [Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders"](https://arxiv.org/abs/2003.04807), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The run uses a fixed random sample of 300 messages from the test split, and one example message per intent from the train split. The data is downloaded at run time, not stored in this repo.

## Deploy a free live demo

The dashboard has a **demo mode** that is safe to host publicly. It shows two weeks of seeded traffic from a pretend product, generated on the server by the mock provider. It reads no API key, calls no model, and never touches your own call log. The demo log is regenerated once a day (UTC), so "today" and the daily budgets always have data. Demo budgets come from `demo/budgets.toml`, and auto-save (`demo/autosave.toml`) is on for two features over the last 5 days, so the demo shows both waste and savings.

Try it locally:

```bash
python -m streamlit run streamlit_app.py      # same as: WATCHDOG_DEMO=1 streamlit run dashboard/app.py
```

To host it for free on [Streamlit Community Cloud](https://streamlit.io/cloud):

1. Sign in at [share.streamlit.io](https://share.streamlit.io) with the GitHub account that owns this repo.
2. Click **Create app**, then choose to deploy a public app from GitHub.
3. Pick this repository, branch `master`, and main file path `streamlit_app.py`. Optionally choose a custom subdomain, such as `ai-cost-watchdog`.
4. Under **Advanced settings**, choose Python 3.12. Leave **Secrets** empty, because the demo needs no key.
5. Click **Deploy**. The first build installs `requirements.txt` and takes a few minutes. After that, the first visit of each day takes about 5 seconds while the demo log is generated.
6. Put the app's URL in the "Live demo" link at the top of this README. This repo's demo runs at [ai-cost-watchdog.streamlit.app](https://ai-cost-watchdog.streamlit.app).

Community Cloud puts an app to sleep after a stretch without visitors. The next visitor wakes it with one click.

## Waste rules

![Waste finder](docs/screenshots/waste-finder.png)

| Rule | Fires when | Estimated waste | Suggested fix |
|---|---|---|---|
| Repeated long prompt | A prefix of 1,000+ tokens (the system prompt, or the first message) is sent 5+ times by one feature | Repeats × prefix tokens × input price × 50% (the cached-input discount) | Prompt caching: keep the prefix identical and put the changing part last (auto-save doesn't do this one) |
| Expensive model, easy task | 3+ calls to an expensive-tier model with ≤300 input and ≤100 output tokens | Actual cost minus the cost on the table's cheaper alternative | Route to the cheaper model (e.g. `gpt-4o` → `gpt-4o-mini`), yourself or with auto-save's `route` |
| Duplicate calls | An identical request (same model, messages and parameters) repeats within 60 minutes | Full cost of each repeat | Response cache keyed on the full request, such as auto-save's `cache`; look for retry loops |

The rules don't double count: a duplicate call is charged only to the duplicate rule, so the findings add up. Calls answered from auto-save's cache cost nothing and are left out. Thresholds are constants at the top of `waste.py`.

![Most expensive prompts](docs/screenshots/expensive-prompts.png)

## Tests

```bash
python -m pytest
```

GitHub Actions runs all 148 on Python 3.11 to 3.13 for every push. The tests need no API key and never reach the internet; upstream providers are faked with `httpx.MockTransport`.

The tests cover:

- the price lookup and cost math
- the proxy end to end against the mock (logged row, cost, feature tag, `max_tokens`, unknown models, a logging failure not breaking the request, and a call through the real `openai` SDK)
- proxy failure paths: an unreachable upstream (502), upstream errors passed through and not charged, non-JSON replies, streams that drop midway or never finish, and passing rate-limit headers through
- streaming: relayed events, exact usage from the final chunk, keeping that chunk only for callers who ask, Groq-style usage, upstream errors, and streams without usage
- budgets: config parsing and errors, period boundaries (including the December to January rollover), warning/exceeded states, one alert per period, webhook failures, and enforcement in the proxy (429 for covered features only, streaming too, no SDK retries, failing open on a broken config), and readable amounts in alerts for tiny budgets
- auto-save: off by default and per feature, cache hits in every mix of normal and streamed calls (tool calls included), expiry, errors and broken streams never cached, separate caches for callers with their own keys, which calls count as easy, falling back when the cheaper model fails, logged savings, and upgrading an older log
- Groq provider configuration and the `.env` loader
- each waste rule, firing on crafted bad traffic and staying silent on clean traffic
- the hosted demo: seeding once per day, and the app rendering with network access disabled and no key set
- the real-world run's offline parts: rate-limit pacing, parsing the classifier's answers, and prompts sized to trip the waste rules
- the demo app: Groq model mapping by tier, the `max_tokens` floor, rate-limit wait times, and seeded history that trips every waste rule

## Limitations

- **Chat completions only:** there are no embeddings, images or audio endpoints yet.
- **Prices go stale:** the OpenAI entries in the price table are example list prices, and the Groq entries are Groq's listed prices as of December 2026. Check your provider's pricing page before trusting the numbers for budgeting.
- **Estimated token counts:** the mock estimates tokens at about 4 characters per token. Real providers' `usage` numbers are used whenever they are returned.
- **Not built for scale:** SQLite and a single process suit one app or a team's dev environment, not high-volume production traffic.
- **The cache repeats answers:** within the time window the same request gets the same answer, even at a high temperature or when a user clicks "regenerate", and even if the answer has since gone out of date. Switch it on only where that is fine. When the proxy uses its own upstream key, all callers and all features with `cache` on share the stored answers (the `user` and `metadata` fields don't separate them).
- **The cache is simple:** it lives in the proxy's memory (up to 1,000 answers), so a restart empties it and two proxies don't share it. Identical calls that arrive at the same moment all reach the provider. Requests must match exactly, so rewording a question is a miss.
- **Routing doesn't check quality:** "easy" means short, not simple, and a short question can still be hard. Compare some answers from the cheaper model before switching it on.
- **Routing misses some easy calls:** without a `max_tokens` of 100 or less a call is not rerouted, even if the waste finder flags it. This includes the demo app's Groq mode, which raises `max_tokens` to 200.
- **Savings are estimates:** a rerouted call is compared with the requested model's price for the *same* tokens, though that model might have answered at a different length.
- **Auto-save doesn't fix repeated long prompts,** the largest waste in the demo. That needs the provider's prompt caching.
- **Budgets are per proxy:** spend is read from the local SQLite log, so two proxies with separate logs track separate budgets.
- **Out of scope for now:** team accounts.

To refresh the screenshots, run the dashboard and then `python docs/screenshots/capture.py`. To re-record the GIF, run `python -m streamlit run streamlit_app.py --client.toolbarMode minimal` and then `python docs/screenshots/record_gif.py`.
