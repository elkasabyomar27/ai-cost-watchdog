# AI cost watchdog

A drop-in proxy that shows where your LLM money goes and how much of it you could stop spending.

Point your app at the proxy instead of the AI provider. The proxy forwards every call and logs the model, tokens, latency, cost and feature to SQLite. A dashboard breaks the spend down by day, model and feature. A waste finder flags avoidable patterns and suggests a fix for each:

- the same long prompt sent over and over (fix: prompt caching)
- easy requests sent to an expensive model (fix: a cheaper model)
- duplicate calls (fix: a response cache)

It runs free out of the box on a **mock provider**. Switch to **Groq** (free tier) or any **OpenAI-compatible API** with one environment variable.

![Dashboard overview](docs/screenshots/overview.png)

## Why

LLM bills grow quietly. One feature resends a 2,000-token system prompt on every message. Another uses a frontier model to answer "is this spam?". Provider dashboards show a total, but not *which part of your app* spent it or *what to change*. This project answers both questions with nothing more than a base-URL change.

## How it works

```
your app ──(OpenAI SDK, base_url=proxy)──▶ proxy (FastAPI) ──▶ mock | Groq | OpenAI-compatible API
                                              │
                                              ▼
                                        SQLite call log ──▶ waste finder ──▶ dashboard (Streamlit)
```

| Part | File | What it does |
|---|---|---|
| Proxy | `cost_watchdog/proxy.py` | `POST /v1/chat/completions` (normal and streamed) and `GET /v1/models`, OpenAI-compatible. Reads the feature tag from the `X-Feature` header. A logging failure never fails the request. |
| Providers | `cost_watchdog/providers.py` | `mock` (deterministic fake answers, simulated latency, $0), `groq`, `openai` (any OpenAI-compatible base URL). |
| Price table | `cost_watchdog/pricing.py` | $ per 1M input/output tokens per model. Dated names like `gpt-4o-2024-08-06` match by longest prefix. Unknown models are logged with cost 0 and status `unknown_model`. |
| Fingerprints | `cost_watchdog/fingerprint.py` | `prefix_hash` (the system prompt, for the caching rule) and `request_hash` (model + messages + params, for the duplicate rule). |
| Waste finder | `cost_watchdog/waste.py` | Pure functions over the call log. Each finding has an estimated dollar waste and a fix. |
| Dashboard | `dashboard/app.py` | KPIs, spend per day/model/feature, waste findings, and the most expensive prompts. |
| Demo | `demo/` | `seed.py` writes 14 days of backdated traffic. `fake_app.py` sends live traffic through the proxy with the OpenAI SDK. |

## Quickstart

```bash
pip install -r requirements.txt

# 1. Load two weeks of demo history (about 6,000 calls)
python -m demo.seed

# 2. Start the proxy (mock provider: free, no key needed)
python -m uvicorn cost_watchdog.proxy:app --port 8000

# 3. In another terminal, send live traffic through it
python -m demo.fake_app --calls 60

# 4. Open the dashboard
python -m streamlit run dashboard/app.py
```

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

`stream=True` works. The proxy relays each server-sent event as it arrives and logs the call when the stream ends. To get exact token counts, it asks the provider for a final usage chunk (`stream_options.include_usage`, or Groq's `x_groq.usage`). It hides that chunk from callers who didn't request it, so they get exactly the stream they asked for. Some streams carry no usage. For those, output tokens are estimated from the streamed text. A stream that never reaches `[DONE]` (for example, because the client disconnected) is logged as `incomplete`.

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

Then use a model that the provider serves, for example `openai/gpt-oss-20b` on Groq. Groq calls are priced at example on-demand rates from the price table, so the dashboard shows what the same traffic would cost on a paid plan. The demo app (`demo/fake_app.py`) sends OpenAI model names, so run it against the mock provider.

## Waste rules

![Waste finder](docs/screenshots/waste-finder.png)

| Rule | Fires when | Estimated waste | Suggested fix |
|---|---|---|---|
| Repeated long prompt | A prefix of 1,000+ tokens (the system prompt, or the first message) is sent 5+ times by one feature | Repeats × prefix tokens × input price × 50% (the cached-input discount) | Prompt caching: keep the prefix identical and put the changing part last |
| Expensive model, easy task | 3+ calls to an expensive-tier model with ≤300 input and ≤100 output tokens | Actual cost minus the cost on the table's cheaper alternative | Route to the cheaper model (e.g. `gpt-4o` → `gpt-4o-mini`) |
| Duplicate calls | An identical request (same model, messages and parameters) repeats within 60 minutes | Full cost of each repeat | Response cache keyed on the full request; look for retry loops |

The rules don't double count: a duplicate call is charged only to the duplicate rule, so the findings add up. Thresholds are constants at the top of `waste.py`.

![Most expensive prompts](docs/screenshots/expensive-prompts.png)

## Tests

```bash
python -m pytest
```

The 30 tests cover:

- the price lookup and cost math
- the proxy end to end against the mock (logged row, cost, feature tag, `max_tokens`, unknown models, rejected streaming, a logging failure not breaking the request, and a call through the real `openai` SDK)
- Groq provider configuration and the `.env` loader
- each waste rule, firing on crafted bad traffic and staying silent on clean traffic

## Limitations

- **Chat completions only:** there are no embeddings, images or audio endpoints yet.
- **Example prices:** the price table holds example list prices. Check your provider's pricing page before trusting the numbers for budgeting.
- **Estimated token counts:** the mock estimates tokens at about 4 characters per token. Real providers' `usage` numbers are used whenever they are returned.
- **Not built for scale:** SQLite and a single process suit one app or a team's dev environment, not high-volume production traffic.
- **Out of scope for now:** budget alerts and team accounts.

To refresh the screenshots, run the dashboard and then `python docs/screenshots/capture.py`.
