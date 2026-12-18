import pytest

from cost_watchdog.pricing import cost_usd, lookup


def test_exact_match():
    name, price = lookup("gpt-4o")
    assert name == "gpt-4o"
    assert price.tier == "expensive"


@pytest.mark.parametrize(
    "model, expected",
    [
        ("gpt-4o-2024-08-06", "gpt-4o"),
        ("gpt-4o-mini-2024-07-18", "gpt-4o-mini"),  # longest prefix wins
        ("gpt-4.1-mini-2025-04-14", "gpt-4.1-mini"),
        ("GPT-4o", "gpt-4o"),
    ],
)
def test_dated_names_match_longest_prefix(model, expected):
    assert lookup(model)[0] == expected


def test_unknown_model():
    assert lookup("some-local-llama") is None
    assert cost_usd("some-local-llama", 100, 100) is None


def test_cost_math():
    # gpt-4o: $2.50 / 1M input, $10.00 / 1M output
    assert cost_usd("gpt-4o", 1_000_000, 0) == pytest.approx(2.50)
    assert cost_usd("gpt-4o", 1000, 500) == pytest.approx(0.0025 + 0.005)
