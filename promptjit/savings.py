"""What the small model saves: the tokens of each call and an estimate of the money. Every number here is an estimate.

The money comes from the cost that the big model's API reports for a call, as OpenRouter does. For a call without one
it comes from its tokens and the price that the user set. A local answer saves what an average call of its group cost at the
big model. The checks of local answers are paid to the big model, so they are no savings. The machine costs its price
for each hour that the small model worked on calls or trained.

What caching saves is a number of its own. A local answer saves what the call would have cost with the cache, so nothing is
counted twice.
"""
import math

from . import prompts

CHARS = 4      # characters for each token, about, in English text
RATE_AFTER = 100  # calls since the last change of phase before the cost now is shown
# For the calls of the big model ("big") and its checks of local answers ("check"): the calls, their tokens, those of them
# that were guessed, the dollars that the API reported and for how many calls, and the tokens of the calls without such a cost.
# read and written are the tokens in "in" that came from the big model's cache and went into it. local_read is what the big model
# would have read from its cache for the calls that the small model answered.
COUNTS = ("calls", "in", "out", "guessed", "cost", "costed", "rest_in", "rest_out", "read", "written", "rest_read", "rest_written")
EMPTY = dict(local_calls=0, local_seconds=0.0, local_read=0, **{f"{p}_{k}": 0 for p in ("big", "check") for k in COUNTS})


def guess(messages, answer):
    """(prompt, completion) tokens counted from the text. messages may be anything that an app sent."""
    text = sum(len(prompts.text_of(m) or "") for m in messages if isinstance(m, dict)) if isinstance(messages, list) else 0
    return math.ceil(text / CHARS), math.ceil(len(answer or "") / CHARS)


def tokens(usage, messages, answer):
    """(prompt, completion, guessed) from a reply's usage, or counted from the text when it has none."""
    try:
        counts = usage["prompt_tokens"], usage["completion_tokens"]
        if all(type(n) is int and n >= 0 for n in counts):
            return (*counts, 0)
    except (TypeError, KeyError):
        pass
    return (*guess(messages, answer), 1)


def cached(usage):
    """(read, written): the prompt tokens of a reply that came from the big model's cache and that went into it.

    OpenAI has them in prompt_tokens_details, as OpenRouter and claude.py do. LiteLLM adds Anthropic's own fields to its usage.
    """
    if not isinstance(usage, dict):
        return 0, 0
    details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
    found = (details.get("cached_tokens") or usage.get("cache_read_input_tokens") or 0,
             details.get("cache_write_tokens") or usage.get("cache_creation_input_tokens") or 0)
    prompt = usage.get("prompt_tokens")
    good = all(type(n) is int and n >= 0 for n in (*found, prompt)) and sum(found) <= prompt
    return found if good else (0, 0)


def price_of(price, tokens, cached=(0, 0)):
    """The dollars for (prompt, completion) tokens. Cached ones have a price of their own if the user set it and else the usual one."""
    read, written = cached
    return ((tokens[0] - read - written) * price["input"] + read * price.get("cache_read", price["input"]) +
            written * price.get("cache_write", price["input"]) + tokens[1] * price["output"]) / 1e6


def cost_of(usage):
    """The dollars that the API charged for one call, from usage.cost as OpenRouter sends it, or None.

    With your own provider key (BYOK) cost is only OpenRouter's fee. The provider's cost is then upstream_inference_cost.
    """
    def dollars(value):
        return type(value) in (int, float) and 0 <= value < math.inf
    cost = usage.get("cost") if isinstance(usage, dict) else None
    if not dollars(cost):
        return None
    details = usage.get("cost_details") if isinstance(usage.get("cost_details"), dict) else {}
    upstream = details.get("upstream_inference_cost")
    return cost + upstream if usage.get("is_byok") is True and dollars(upstream) else cost


def add(costs, prefix, tokens, cost=None, cached=(0, 0)):
    """Counts one call of the big model. prefix: "big" for an answer and "check" for a check of a local answer."""
    if tokens[0] is None:
        return
    costs[prefix + "_calls"] += 1
    costs[prefix + "_in"] += tokens[0]
    costs[prefix + "_out"] += tokens[1]
    costs[prefix + "_guessed"] += tokens[2]
    costs[prefix + "_read"] += cached[0]
    costs[prefix + "_written"] += cached[1]
    if cost is None:
        costs[prefix + "_rest_in"] += tokens[0]
        costs[prefix + "_rest_out"] += tokens[1]
        costs[prefix + "_rest_read"] += cached[0]
        costs[prefix + "_rest_written"] += cached[1]
    else:
        costs[prefix + "_cost"] += cost
        costs[prefix + "_costed"] += 1


def dollars(value):
    return "less than $0.01" if 0 < value < 0.005 else f"${value:,.2f}"


def verdict(moved, saved):
    if not moved:
        return "Nothing saved yet. The big model answers all calls." if saved > -0.005 else \
            f"Nothing saved yet. Trials and training cost about {dollars(-saved)} so far."
    return f"It saved about {dollars(saved)} so far." if saved >= 0 else f"It cost about {dollars(-saved)} more than it saved so far."


def caching(saved):
    """One sentence on what caching saved. It is never added to the number of the small model."""
    return f" Caching at the big model saved about {dollars(saved)}." if saved >= 0 else \
        f" Caching at the big model cost about {dollars(-saved)} more than it saved so far."


SET_PRICE = "Set the price of your big model in the config to see what this saves."


def estimate(costs, calls, since, phase, train_seconds, price, hourly):
    """The savings of one group so far.

    costs: the totals of its calls, as EMPTY. since: [call number, costs] at the last change of phase.
    price: {"input", "output"} dollars for one million tokens, or None. It is needed for calls whose API reported no cost.
    It may have "cache_read" and "cache_write" too. Without cache_read nothing is said about what caching saves.
    hourly: dollars for an hour of the machine, or None.
    """
    tokens = dict(calls=costs["big_calls"] + costs["check_calls"], input=costs["big_in"] + costs["check_in"],
                  output=costs["big_out"] + costs["check_out"], guessed=costs["big_guessed"] + costs["check_guessed"],
                  cache_read=costs["big_read"] + costs["check_read"], cache_write=costs["big_written"] + costs["check_written"])
    costed = costs["big_costed"] + costs["check_costed"]
    found = dict(calls=calls, moved=costs["local_calls"], big_tokens=tokens, api_costs=costed, local_hours=costs["local_seconds"] / 3600,
                 training_hours=train_seconds / 3600, money=None)
    if not tokens["calls"]:
        return dict(found, says="No answer of the big model is counted yet.")
    if price is None and not costed:
        return dict(found, says=SET_PRICE)
    average = (costs["big_cost"] + costs["check_cost"]) / max(1, costed)

    def spent(c, prefix):
        """The cost that the API reported. A call without one costs its tokens at the price, or else an average call with a cost."""
        if price is None:
            return c[prefix + "_cost"] + (c[prefix + "_calls"] - c[prefix + "_costed"]) * average
        return c[prefix + "_cost"] + price_of(price, (c[prefix + "_rest_in"], c[prefix + "_rest_out"]),
                                              (c[prefix + "_rest_read"], c[prefix + "_rest_written"]))

    def discount(read, written):
        """What the cache took off the price of these tokens. Writing costs more, so it can be below 0."""
        return price_of(price, (read + written, 0)) - price_of(price, (read + written, 0), (read, written)) if price else 0

    paid, off = spent(costs, "big") + spent(costs, "check"), discount(tokens["cache_read"], tokens["cache_write"])
    # A local answer avoids an average call without the cache, less what the cache would have taken off it
    avoided = costs["local_calls"] * (paid + off) / tokens["calls"] - discount(costs["local_read"], 0)
    per_call = avoided / costs["local_calls"] if costs["local_calls"] else paid / tokens["calls"]
    machine = (costs["local_seconds"] + train_seconds) / 3600 * (hourly or 0)
    money = dict(big=spent(costs, "big"), checks=spent(costs, "check"), avoided=avoided, machine=machine)
    money["saved"] = money["avoided"] - money["checks"] - machine
    money["saved_by_caching"] = off if price and "cache_read" in price else None
    money.update(per_1000_before=1000 * per_call, per_1000_now=None, now_since=since[0], calls_to_pay_back=None)

    # The cost now is that of the calls since the last change of phase. A training is paid once and is left out.
    n, before = calls - since[0], since[1]
    if n >= RATE_AFTER:
        now = {k: costs[k] - before[k] for k in EMPTY}
        money["per_1000_now"] = 1000 * (spent(now, "big") + spent(now, "check") + now["local_seconds"] / 3600 * (hourly or 0)) / n
    # What each call saves now. Only the small model in the live phase can save money.
    rate = (money["per_1000_before"] - money["per_1000_now"]) / 1000 if phase == "live" and money["per_1000_now"] is not None else None
    if costs["local_calls"] and money["saved"] >= 0:
        money["calls_to_pay_back"] = 0
    elif rate is not None and rate > 0:
        money["calls_to_pay_back"] = math.ceil(-money["saved"] / rate)

    says = verdict(costs["local_calls"], money["saved"])
    if rate is not None and rate < 0:
        says += " It loses money now: the checks and your machine cost more than the big model calls that it replaces."
    elif money["calls_to_pay_back"]:
        says += f" At the current rate it pays back after about {money['calls_to_pay_back']:,} more calls."
    if tokens["cache_read"] or tokens["cache_write"]:
        says += caching(off) if money["saved_by_caching"] is not None else \
            " Set cache_read in the price to count the tokens that the big model read from its cache at their own price."
    if hourly is None:
        says += " Your machine counts as free. Set local_cost_per_hour to count it."
    return dict(found, money=money, says=says)


def total(groups, price, hourly):
    """The savings of all groups together. The cost of 1,000 calls and the pay back belong to each group alone."""
    found = dict(calls=sum(g["calls"] for g in groups), moved=sum(g["moved"] for g in groups),
                 local_hours=sum(g["local_hours"] for g in groups), training_hours=sum(g["training_hours"] for g in groups), money=None)
    priced = [g["money"] for g in groups if g["money"]]
    if price is None and not priced:
        return dict(found, price=None, local_cost_per_hour=hourly, says=SET_PRICE)
    found["money"] = {k: sum(m[k] for m in priced) for k in ("big", "checks", "avoided", "machine", "saved")}
    cached = [m["saved_by_caching"] for m in priced if m["saved_by_caching"] is not None]
    found["money"]["saved_by_caching"] = sum(cached) if cached else None
    says = verdict(found["moved"], found["money"]["saved"])
    if any(cached):
        says += caching(sum(cached))
    if hourly is None:
        says += " Your machine counts as free."
    return dict(found, price=price, local_cost_per_hour=hourly, says=says)
