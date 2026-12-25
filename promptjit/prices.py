"""List prices of OpenAI and Anthropic for `check`, for calls whose log does not say what they cost. The proxy does not use them.

https://developers.openai.com/api/docs/pricing
https://platform.claude.com/docs/en/about-claude/pricing
Compare them with the two pages before each release and change the table and DATE together.
"""
import re

from . import savings

DATE = "2026-12-25"
LONG = 100_000  # tokens in. Some models cost more for a longer call, so a call above it has no list price here
# dollars for one million tokens in, out and read from the cache
PRICES = {
    "gpt-6.3-astra": (8, 40, 0.40), "gpt-6.2-astra": (8, 40, 0.40), "gpt-6-astra": (10, 50, 1),
    "gpt-6.2-sol": (2, 10, 0.10), "gpt-6.1-sol": (2, 10, 0.10), "gpt-6-sol": (2, 10, 0.20), "gpt-6.1-terra": (1, 5, 0.05), "gpt-6-luna": (0.10, 0.50, 0.01),
    "gpt-5.6-sol": (5, 30, 0.50), "gpt-5.6-terra": (2, 12, 0.20), "gpt-5.6-luna": (0.20, 1.20, 0.02),
    "gpt-5.5": (5, 30, 0.50), "gpt-5.4": (2.50, 15, 0.25), "gpt-5.4-mini": (0.75, 4.50, 0.075), "gpt-5.4-nano": (0.20, 1.25, 0.02),
    "gpt-5.2": (1.75, 14, 0.175), "gpt-5.1": (1.25, 10, 0.125),
    "gpt-4.1": (2, 8, 0.50), "gpt-4.1-mini": (0.40, 1.60, 0.10), "gpt-4o": (2.50, 10, 1.25), "gpt-4o-mini": (0.15, 0.60, 0.075),
    "claude-fable-5-2": (8, 40, 0.20), "claude-fable-5-1": (10, 50, 0.25), "claude-fable-5": (10, 50, 1),
    "claude-opus-5-6": (4, 20, 0.20), "claude-opus-5-5": (4, 20, 0.20), "claude-opus-5": (5, 25, 0.50), "claude-opus-4-8": (5, 25, 0.50),
    "claude-opus-4-7": (5, 25, 0.50), "claude-opus-4-6": (5, 25, 0.50), "claude-opus-4-5": (5, 25, 0.50),
    "claude-sonnet-5-6": (2, 10, 0.10), "claude-sonnet-5-5": (2, 10, 0.10), "claude-sonnet-5": (2, 10, 0.20), "claude-sonnet-4-6": (3, 15, 0.30),
    "claude-sonnet-4-5": (3, 15, 0.30), "claude-haiku-5-5": (0.10, 0.50, 0.01), "claude-haiku-4-5": (1, 5, 0.10)}
WRITE = 1.25  # writing to the cache costs this much more than a token in
NOT = "gpt-4o-2024-05-13"  # an old version with a price of its own that the page no longer has


def name_of(model):
    """The name of a model in the table, or None. Logs write it with the provider before it and the date of its version after it."""
    if not isinstance(model, str) or model.endswith(NOT):
        return None
    name = re.sub(r"-(\d{4}-\d\d-\d\d|\d{8}|latest)$", "", re.sub(r"^(openai|anthropic)/", "", model))
    name = name.replace(".", "-") if name.startswith("claude") else name
    return name if name in PRICES else None


def cost(name, tokens, cached, batch):
    """The dollars for one call at the list price, or None for a long one. tokens: (in, out). cached: (read, written).

    A batch costs half. The models before GPT-5 have no price for the cache in a batch, so it takes nothing off there.
    """
    if tokens[0] > LONG:
        return None
    asked, said, read = PRICES[name]
    price = dict(input=asked, output=said, cache_read=asked if batch and name.startswith("gpt-4") else read, cache_write=asked * WRITE)
    return savings.price_of(price, tokens, cached) / (2 if batch else 1)
