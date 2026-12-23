"""Made-up small models and traffic, and the runs that test_rules.py checks and measure.py prints.

A model is a function (rng, label) -> (doubt, wrong). Traffic has 20 labels, the common ones far more often.
"""
import json
import math
import os
import random

from promptjit.engine import PICK, Group
from promptjit.replay import play

LABELS = list(range(20))
WEIGHTS = [1 / (i + 2) for i in LABELS]  # the two most common labels are 19% and 13% of the calls
RECORDED = os.path.join(os.path.dirname(__file__), "data", "bank_recorded.jsonl")


def sure(rng):
    return math.exp(rng.gauss(-7, 1))


def good(rng, label):
    """Wrong on about 3% of calls and mostly unsure there."""
    doubt = math.exp(rng.gauss(-6, 2.5))
    return doubt, rng.random() < min(0.9, 0.5 * doubt ** 0.7)


def always_same(rng, label):
    return sure(rng), label != 0


def swaps(a, b):
    return lambda rng, label: (sure(rng), label in (a, b))


def sure_but_wrong(share):
    return lambda rng, label: (sure(rng), rng.random() < share)


def traffic(model, rng, repeats=0.2):
    """Endless rows. Some messages are near-copies of an earlier one with the same result."""
    seen, n = [], 0
    while True:
        if seen and rng.random() < repeats:
            yield rng.choice(seen)
            continue
        n += 1
        row = (f"m{n}", *model(rng, rng.choices(LABELS, WEIGHTS)[0]))
        if len(seen) < 200:
            seen.append(row)
        yield row


def ready(rows=None, limit=0.05):
    """A group with a model. With `rows` the next 150 separate messages are its held-out calls."""
    group, held_out = Group(limit, hot_after=0), []
    while rows and len({key for key, _, _ in held_out}) < PICK:
        held_out.append(next(rows))
    group.new_model("made up", held_out)
    return group


def takes_over(model, seed, held_out=False):
    """The group after its shadow phase."""
    rng = random.Random(seed)
    rows = traffic(model, rng)
    group = ready(rows if held_out else None)
    if group.phase == "cold":
        play(group, rows, rng, stop=("live", "waiting"))
    return group


def live_group(model, rng):
    """A good model that took over. Seeds where it is refused are drawn again."""
    while True:
        group = ready()
        play(group, traffic(model, rng), rng, stop=("live", "waiting"))
        if group.phase == "live":
            return group


OFF = ("shadow", "waiting")  # the big model answers every call: paused to compare or moved back


def turns_bad(bad, seed, good_calls=200, limit=2000):
    """Calls until the big model answered all of them after the model turned bad, with the reason."""
    rng = random.Random(seed)
    while True:
        group = live_group(good, rng)
        calls = traffic(good, rng)
        play(group, (next(calls) for _ in range(good_calls)), rng)
        if group.phase == "live":
            break
    used, let_through = play(group, (row for row, _ in zip(traffic(bad, rng), range(limit))), rng, stop=OFF)
    return (used if group.phase != "live" else limit + 1), group.moves[-1][2], let_through


def unchanged(model, seed, calls=300):
    """Why the big model answers all calls by mistake after `calls` unchanged ones, or None.

    A pause that still runs then counts. One that ended with the small model back at work does not.
    """
    rng = random.Random(seed)
    group = live_group(model, rng)
    play(group, (row for row, _ in zip(traffic(model, rng), range(calls))), rng)
    return None if group.phase == "live" else group.moves[-1][2]


# The recorded answers of a real 0.6B model, see make_recorded.py

def recorded():
    """Returns {name: rows}: the normal calls and three kinds of changed ones."""
    with open(RECORDED) as f:
        rows = [json.loads(line) for line in f]
    def pick(sets, wrong="wrong"):
        return [(r["key"], math.inf if r["doubt"] is None else r["doubt"], r[wrong]) for r in rows if r["set"] in sets]
    home = ("home", "home-extra")
    return {"home": pick(home), "new": pick(("new",)), "spanish": pick(("spanish",)), "relabelled": pick(home, "wrong_relabelled")}


def recorded_start(home, seed, held_out=False, limit=0.05):
    """Calls drawn without putting back. Returns the group, the number of shadow calls used and the unused rows."""
    rng = random.Random(seed)
    rows = iter(rng.sample(home, len(home)))
    group, used = ready(rows if held_out else None, limit), 0
    if group.phase == "cold":
        used, _ = play(group, rows, rng, stop=("live", "waiting"))
    return group, used, list(rows)


def recorded_change(group, rest, changed, mix, seed, before=300, limit=2000):
    """Replays unchanged calls, then changed ones. Returns calls until the big model answered all of them and the reason.

    Replays that move back before the change are drawn again, as in the first test.
    """
    state = json.dumps(vars(group))
    for again in range(100):
        rng, group = random.Random(f"{seed}-{again}"), Group.load(json.loads(state))
        play(group, (rng.choice(rest) for _ in range(before)), rng)
        if group.phase == "live":
            break
    calls = (rng.choice(changed) if rng.random() < mix else rng.choice(rest) for _ in range(limit))
    used, _ = play(group, calls, rng, stop=OFF)
    return (used if group.phase != "live" else limit + 1), group.moves[-1][2]


def recorded_unchanged(group, rest, seed, calls=300):
    """As unchanged(), for recorded calls."""
    rng, group = random.Random(seed), Group.load(json.loads(json.dumps(vars(group))))
    play(group, (rng.choice(rest) for _ in range(calls)), rng)
    return None if group.phase == "live" else group.moves[-1][2]
