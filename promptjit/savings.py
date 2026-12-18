"""What the small model saves: the tokens of each call and an estimate of the money. Every number here is an estimate.

The money comes from the price that the user set. A local answer saves what an average call of its group cost at the
big model. The checks of local answers are paid to the big model, so they are no savings. The machine costs its price
for each hour that the small model worked on calls or trained.
"""
import math

from . import prompts

CHARS = 4      # characters for each token, about, in English text
RATE_AFTER = 100  # calls since the last change of phase before the cost now is shown
EMPTY = dict(big_calls=0, big_in=0, big_out=0, big_guessed=0, check_calls=0, check_in=0, check_out=0, check_guessed=0,
             local_calls=0, local_seconds=0.0)


def guess(messages, answer):
    """(prompt, completion) tokens counted from the text."""
    text = sum(len(prompts.text_of(m) or "") for m in messages)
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


def add(costs, prefix, tokens):
    """Counts one call of the big model. prefix: "big" for an answer and "check" for a check of a local answer."""
    if tokens[0] is not None:
        costs[prefix + "_calls"] += 1
        costs[prefix + "_in"] += tokens[0]
        costs[prefix + "_out"] += tokens[1]
        costs[prefix + "_guessed"] += tokens[2]


def dollars(value):
    return "less than $0.01" if 0 < value < 0.005 else f"${value:,.2f}"


def verdict(moved, saved):
    if not moved:
        return "Nothing saved yet. The big model answers all calls." if saved > -0.005 else \
            f"Nothing saved yet. Trials and training cost about {dollars(-saved)} so far."
    return f"It saved about {dollars(saved)} so far." if saved >= 0 else f"It cost about {dollars(-saved)} more than it saved so far."


def estimate(costs, calls, since, phase, train_seconds, price, hourly):
    """The savings of one group so far.

    costs: the totals of its calls, as EMPTY. since: [call number, costs] at the last change of phase.
    price: {"input", "output"} dollars for one million tokens, or None. hourly: dollars for an hour of the machine, or None.
    """
    tokens = dict(calls=costs["big_calls"] + costs["check_calls"], input=costs["big_in"] + costs["check_in"],
                  output=costs["big_out"] + costs["check_out"], guessed=costs["big_guessed"] + costs["check_guessed"])
    found = dict(calls=calls, moved=costs["local_calls"], big_tokens=tokens, local_hours=costs["local_seconds"] / 3600,
                 training_hours=train_seconds / 3600, money=None)
    if price is None:
        return dict(found, says="Set the price of your big model in the config to see what this saves.")
    if not tokens["calls"]:
        return dict(found, says="No answer of the big model is counted yet.")

    def spent(c, prefix):
        return (c[prefix + "_in"] * price["input"] + c[prefix + "_out"] * price["output"]) / 1e6

    per_call = (spent(costs, "big") + spent(costs, "check")) / tokens["calls"]
    machine = (costs["local_seconds"] + train_seconds) / 3600 * (hourly or 0)
    money = dict(big=spent(costs, "big"), checks=spent(costs, "check"), avoided=costs["local_calls"] * per_call, machine=machine)
    money["saved"] = money["avoided"] - money["checks"] - machine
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
    if hourly is None:
        says += " Your machine counts as free. Set local_cost_per_hour to count it."
    return dict(found, money=money, says=says)


def total(groups, price, hourly):
    """The savings of all groups together. The cost of 1,000 calls and the pay back belong to each group alone."""
    found = dict(calls=sum(g["calls"] for g in groups), moved=sum(g["moved"] for g in groups),
                 local_hours=sum(g["local_hours"] for g in groups), training_hours=sum(g["training_hours"] for g in groups), money=None)
    priced = [g["money"] for g in groups if g["money"]]
    if price is None:
        return dict(found, price=None, local_cost_per_hour=hourly, says="Set the price of your big model in the config to see what this saves.")
    found["money"] = {k: sum(m[k] for m in priced) for k in ("big", "checks", "avoided", "machine", "saved")}
    says = verdict(found["moved"], found["money"]["saved"])
    if hourly is None:
        says += " Your machine counts as free."
    return dict(found, price=price, local_cost_per_hour=hourly, says=says)
