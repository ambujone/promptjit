"""Prints how often each rule does its job.    python3 -m tests.measure [seeds]"""
import math
import random
import sys
from collections import Counter

from promptjit.engine import Tally
from . import models as m


# A model folder from the user has no held-out calls. A model that promptjit trained has them.
WAYS = ("150 shadow calls pick the threshold", False), ("held-out calls pick it", True)


def percent(part, whole):
    return f"{part} of {whole} ({100 * part / max(1, whole):.1f}%)"


def middle(values):
    return sorted(values)[len(values) // 2] if values else None


def takeover(name, model, seeds):
    for title, held_out in WAYS:
        groups = [m.takes_over(model, s, held_out) for s in range(seeds)]
        live = [g for g in groups if g.phase == "live"]
        print(f"  {name}, {title}: takes over in {percent(len(live), seeds)}, after {middle([g.calls for g in live])} calls (median)")


def noticed(name, results):
    calls = [r[0] for r in results]
    reasons = Counter(r[1].split(": ")[-1] for r in results if r[0] <= 2000)
    print(f"  {name}: median {middle(calls)} calls, within 100 in {percent(sum(c <= 100 for c in calls), len(calls))}, {dict(reasons)}")


def mistakes(calls, reasons):
    back = Counter(r.split(": ")[-1] for r in reasons if r)
    print(f"    nothing changed, the big model answers all calls by mistake after {calls} calls: {percent(sum(back.values()), len(reasons))}, {dict(back)}")


def made_up(seeds):
    print(f"Made-up models, {seeds} seeds each\nTakeover")
    takeover("bad 1, always the same label", m.always_same, seeds)
    takeover("bad 2, swaps the two most common labels (31% of calls)", m.swaps(0, 1), seeds)
    takeover("bad 2, swaps two labels of 8% of calls", m.swaps(8, 9), seeds)
    takeover("wrong on 5.1% and always sure", m.sure_but_wrong(0.051), seeds)
    takeover("wrong on 6% and always sure", m.sure_but_wrong(0.06), seeds)
    takeover("wrong on 8% and always sure", m.sure_but_wrong(0.08), seeds)
    takeover("good, wrong on about 3%", m.good, seeds)
    takeover("good, wrong on 2% and always sure", m.sure_but_wrong(0.02), seeds)
    print("Live for 200 good calls, then bad: calls until the move back")
    noticed("bad 3, then always the same label", [m.turns_bad(m.always_same, s) for s in range(seeds)])
    for share in (0.5, 0.3, 0.2, 0.1):
        noticed(f"then wrong on {share:.0%} and always sure", [m.turns_bad(m.sure_but_wrong(share), s) for s in range(seeds)])
    print("Nothing changed")
    for calls in (300, 2000):
        mistakes(calls, [m.unchanged(m.good, s, calls) for s in range(seeds)])


def recorded(splits):
    data = m.recorded()
    for title, held_out in WAYS:
        recorded_way(title, data, splits, held_out)
    changes("the first test's way to start, threshold and proof on the same 300 calls",
            [x for x in (first_way(data["home"], s) for s in range(splits)) if x], data)


def recorded_way(title, data, splits, held_out):
    starts = [m.recorded_start(data["home"], s, held_out) for s in range(splits)]
    live = [(s, *start) for s, start in enumerate(starts) if start[0].phase == "live"]
    print(f"Recorded answers of the frugl-trained model, {title}, {splits} random orders")
    print(f"  takes over in {percent(len(live), splits)}, after {middle([used for _, _, used, _ in live])} shadow calls (median)")
    print(f"  takeovers by shadow calls used: {dict(sorted(Counter(used for _, _, used, _ in live).items()))}")
    shares, errors = [], []
    for _, group, _, rest in live:
        kept = [w for _, d, w in rest if d <= group.threshold]
        shares.append(len(kept) / len(rest))
        errors.append(sum(kept) / len(kept))
    print(f"  on the unused calls: {middle(shares):.1%} stay local (median), {middle(errors):.1%} of those differ (median), "
          f"over 5% in {percent(sum(e > 0.05 for e in errors), len(live))}")
    changes("the rules of promptjit", [(s, g, rest) for s, g, _, rest in live], data)


def first_way(home, seed):
    """The start of drift300.py: the widest threshold whose 95% bound on 300 calls is under the limit."""
    rows = random.Random(seed).sample(home, len(home))
    shadow, rest = rows[:300], rows[300:]
    doubts = sorted(d for _, d, _ in shadow if d < math.inf)
    fits = [d for d in doubts if Tally([(i, w) for i, (_, e, w) in enumerate(shadow) if e <= d]).bound() <= 0.05]
    if not fits:
        return None
    group = m.ready()
    group.go_live(fits[-1], sum(d > fits[-1] for _, d, _ in shadow) / 300)
    return seed, group, rest


def changes(title, groups, data, orders=4):
    print(f"  Changes, {title}")
    shares = [sum(d <= g.threshold for _, d, _ in rest) / len(rest) for _, g, rest in groups]
    print(f"    stay local: {middle(shares):.1%} (median of {len(groups)} starts)")
    for name, mix in (("new", 1), ("new", 0.5), ("spanish", 1), ("spanish", 0.5), ("relabelled", 1)):
        results = [m.recorded_change(g, rest, data[name], mix, f"{s}-{o}") for s, g, rest in groups for o in range(orders)]
        noticed(f"  {name}, {mix:.0%} of calls", results)
    for calls in (300, 2000):
        mistakes(calls, [m.recorded_unchanged(g, rest, f"{s}-{o}", calls) for s, g, rest in groups for o in range(orders)])


if __name__ == "__main__":
    seeds = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    made_up(seeds)
    recorded(min(seeds, 200))
