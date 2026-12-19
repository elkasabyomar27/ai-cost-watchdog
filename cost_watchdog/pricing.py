"""Price table, in USD per 1M tokens.

These are example list prices for illustration. Providers change prices often,
so check your provider's pricing page and edit this table before trusting the
numbers for real budgeting.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input_per_m: float
    output_per_m: float
    tier: str  # "cheap" or "expensive"
    cheaper_alternative: str | None = None


PRICES: dict[str, ModelPrice] = {
    "gpt-4o-mini": ModelPrice(0.15, 0.60, "cheap"),
    "gpt-4o": ModelPrice(2.50, 10.00, "expensive", "gpt-4o-mini"),
    "gpt-4.1-nano": ModelPrice(0.10, 0.40, "cheap"),
    "gpt-4.1-mini": ModelPrice(0.40, 1.60, "cheap"),
    "gpt-4.1": ModelPrice(2.00, 8.00, "expensive", "gpt-4.1-mini"),
    "gpt-4-turbo": ModelPrice(10.00, 30.00, "expensive", "gpt-4o-mini"),
    "gpt-3.5-turbo": ModelPrice(0.50, 1.50, "cheap"),
    "o3-mini": ModelPrice(1.10, 4.40, "expensive", "gpt-4o-mini"),
    "o1": ModelPrice(15.00, 60.00, "expensive", "o3-mini"),
    # Groq-hosted open models (OpenAI-compatible endpoint): Groq's listed
    # on-demand prices, from console.groq.com/docs/models on 2026-12-19. The free
    # tier costs nothing; these show what the same traffic costs on a paid plan.
    "openai/gpt-oss-20b": ModelPrice(0.17, 0.36, "cheap"),
    "openai/gpt-oss-120b": ModelPrice(0.33, 0.71, "expensive", "openai/gpt-oss-20b"),
}


def lookup(model: str) -> tuple[str, ModelPrice] | None:
    """Find the price for a model name.

    Providers return dated names such as ``gpt-4o-2024-08-06``, so the longest
    known name that prefixes the given one wins (``gpt-4o-mini-2024-07-18``
    matches ``gpt-4o-mini``, not ``gpt-4o``). Returns None for unknown models.
    """
    model = (model or "").lower()
    if model in PRICES:
        return model, PRICES[model]
    matches = [name for name in PRICES if model.startswith(name)]
    if not matches:
        return None
    best = max(matches, key=len)
    return best, PRICES[best]


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost of one call, or None if the model is not in the table."""
    found = lookup(model)
    if found is None:
        return None
    _, price = found
    return (input_tokens * price.input_per_m + output_tokens * price.output_per_m) / 1_000_000
