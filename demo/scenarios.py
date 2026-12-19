"""A pretend product with five AI features, each with its own traffic shape.

Three of them carry a planted waste pattern so the waste finder has something
to find. Shared by seed.py (backdated history) and fake_app.py (live traffic).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any

SUPPORT_POLICY = (
    "You are the support assistant for Acme Cloud. Answer using the policy below. "
    "Be friendly and concise. Never promise refunds outside the policy.\n\nPOLICY:\n"
    + "\n".join(
        f"{i}. {line}"
        for i, line in enumerate(
            [
                "Refunds are allowed within 30 days of purchase for annual plans.",
                "Monthly plans can be cancelled any time and are not refunded pro rata.",
                "Data is retained for 90 days after cancellation, then deleted.",
                "Enterprise customers have a named account manager; route them there.",
                "Outages are reported on status.acme.example; credits follow the SLA table.",
                "Password resets are self-service; support cannot see passwords.",
                "Invoices can be re-sent from Billing > History.",
                "Plan changes take effect at the start of the next billing cycle.",
            ]
            * 14,
            start=1,
        )
    )
)

SUPPORT_QUESTIONS = [
    "Can I get a refund on my annual plan? I bought it 12 days ago.",
    "How long do you keep my data after I cancel?",
    "I was charged twice this month, what do I do?",
    "How do I reset my password?",
    "Your service was down yesterday, do I get a credit?",
    "Can I switch from monthly to annual today?",
    "Where can I download last month's invoice?",
    "Who is my account manager? We are on Enterprise.",
]

TICKETS = [
    "My invoice is wrong",
    "App crashes when I upload a PDF",
    "How do I add a teammate?",
    "Please cancel my subscription",
    "Feature request: dark mode",
    "Login page shows error 500",
    "Can I pay by bank transfer?",
    "Export to CSV is missing columns",
    "Is there an API rate limit?",
    "I love the new dashboard!",
]

FAQ = [
    "What are your opening hours?",
    "Do you have a free trial?",
    "What payment methods do you accept?",
    "Is my data encrypted?",
]

REPORT_TOPICS = ["Q3 churn drivers", "pricing page A/B test", "support ticket trends", "API latency regression"]

SEARCH_DOCS = ["billing FAQ", "SSO setup guide", "webhooks reference", "data export docs", "team roles page"]


@dataclass
class DemoCall:
    feature: str
    body: dict[str, Any]


def support_chat(rng: random.Random) -> DemoCall:
    # Waste: ~2,000-token policy resent on every message with no caching.
    q = f"{rng.choice(SUPPORT_QUESTIONS)} (customer {rng.randint(10000, 99999)}, plan {rng.choice(['Pro', 'Team', 'Enterprise'])})"
    return DemoCall(
        "support-chat",
        {
            "model": "gpt-4o",
            "messages": [{"role": "system", "content": SUPPORT_POLICY}, {"role": "user", "content": q}],
            "max_tokens": 250,
        },
    )


TICKET_SENTENCES = [
    "Hi team, this started yesterday after we upgraded our plan.",
    "Three of our users see the same thing on the account page.",
    "I already tried logging out and back in, and clearing the cache.",
    "We are on the Team plan with about 40 seats.",
    "This is blocking our month-end close, so a quick answer would help.",
    "Screenshot attached, the error code is shown at the top of the page.",
    "It works on Chrome but not on Safari.",
    "Can you also confirm whether this affects invoices already sent?",
    "Thanks for the help so far, the new dashboard is great otherwise.",
    "Our admin is on holiday, so please reply to me directly.",
]


def _ticket_body(rng: random.Random) -> str:
    return " ".join(rng.sample(TICKET_SENTENCES, rng.randint(3, 7)))


def ticket_classifier(rng: random.Random) -> DemoCall:
    # Waste: one-word classification on an expensive model.
    t = rng.choice(TICKETS)
    n = rng.randint(1000, 9999)
    return DemoCall(
        "ticket-classifier",
        {
            "model": "gpt-4o",
            "messages": [
                {"role": "system", "content": "Classify the ticket as billing, bug, account, feedback or other. One word."},
                {"role": "user", "content": f"Ticket #{n}: {t}\n\n{_ticket_body(rng)}"},
            ],
            "max_tokens": 3,
            "temperature": 0,
        },
    )


def faq_bot(rng: random.Random) -> DemoCall:
    # Waste: the same handful of questions asked again and again, never cached.
    return DemoCall(
        "faq-bot",
        {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": rng.choice(FAQ)}],
            "temperature": 0,
        },
    )


def report_writer(rng: random.Random) -> DemoCall:
    # Legitimate: long, hard work on a strong model.
    topic = rng.choice(REPORT_TOPICS)
    data = " ".join(f"row{i}={rng.randint(0, 999)}" for i in range(rng.randint(400, 900)))
    return DemoCall(
        "report-writer",
        {
            "model": "gpt-4.1",
            "messages": [
                {"role": "system", "content": "You are a data analyst. Write a clear report with findings and next steps."},
                {"role": "user", "content": f"Write a report on {topic} (run {rng.randint(1, 10**6)}). Data: {data}"},
            ],
            "max_tokens": 1200,
        },
    )


def search_summarize(rng: random.Random) -> DemoCall:
    # Legitimate: cheap model, varied inputs.
    doc = rng.choice(SEARCH_DOCS)
    snippet = " ".join(rng.choice(["setup", "token", "user", "limit", "export", "role", "invoice"]) for _ in range(200))
    return DemoCall(
        "search-summarize",
        {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "Summarize the search result in two sentences."},
                {"role": "user", "content": f"Result from {doc} ({rng.random():.6f}): {snippet}"},
            ],
            "max_tokens": 120,
        },
    )


# Relative traffic per feature.
MIX = [
    (support_chat, 30),
    (ticket_classifier, 30),
    (faq_bot, 20),
    (search_summarize, 15),
    (report_writer, 5),
]


def random_call(rng: random.Random) -> DemoCall:
    makers, weights = zip(*MIX)
    return rng.choices(makers, weights=weights)[0](rng)


# ---- Groq demo mode ----
# The scenarios use OpenAI model names. For a real run on Groq's free tier they
# are swapped for Groq-hosted models of the same tier, so the waste finder still
# sees an "expensive model" doing easy work.
GROQ_MODELS = {
    "gpt-4o": "openai/gpt-oss-120b",
    "gpt-4.1": "openai/gpt-oss-120b",
    "gpt-4o-mini": "openai/gpt-oss-20b",
}

# gpt-oss models reason before answering, and reasoning tokens count against
# max_tokens: with max_tokens=3 the answer comes back empty.
GROQ_MIN_MAX_TOKENS = 200


def to_groq(call: DemoCall) -> DemoCall:
    """The same call, rewritten to run on Groq."""
    body = {**call.body, "model": GROQ_MODELS.get(call.body["model"], call.body["model"])}
    body["reasoning_effort"] = "low"  # fewer hidden reasoning tokens, cheaper and faster
    if body.get("max_tokens") is not None:
        body["max_tokens"] = max(int(body["max_tokens"]), GROQ_MIN_MAX_TOKENS)
    return DemoCall(call.feature, body)
