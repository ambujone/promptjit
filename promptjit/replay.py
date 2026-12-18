"""Feeds recorded calls through the real engine, so the rules can be tried with no model and no API.

    python3 -m promptjit.replay calls.jsonl            one JSON object per line: key, doubt, wrong and small if known
    python3 -m promptjit.replay ~/.promptjit/calls.db  the compared calls in promptjit's own log

doubt is null for an answer that failed the guard. small is the small model's answer. Every recorded call needs both answers (or "wrong").
Calls of a log that only one model answered are left out, so a replay of live calls leans to unsure and checked ones.
"""
import argparse
import json
import math
import random
import sqlite3

from .engine import Group
from .guard import label


def play(group, rows, rng, stop=("waiting",)):
    """Sends rows of (key, doubt, wrong) or (key, doubt, wrong, label) through the group until it enters a phase in `stop`.

    Returns how many rows it used and how many wrong local answers the app got.
    """
    used = let_through = 0
    for key, doubt, wrong, *known in rows:
        used += 1
        phase, epoch = group.arrive(), group.epoch
        if phase == "shadow":
            group.shadow(epoch, key, doubt, wrong, *known)
        elif phase == "live":
            where = group.live(epoch, doubt, rng, *known)
            let_through += where != "big" and wrong
            if where == "check":
                group.check(epoch, key, wrong)
        if group.phase in stop:
            break
    return used, let_through


def read(path):
    """Returns {group: rows}."""
    groups = {}
    if path.endswith(".db"):
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        found = db.execute("SELECT calls.grp, calls.key, checks.doubt, checks.wrong, checks.small FROM checks "
                           "JOIN calls ON calls.id = checks.call ORDER BY checks.call")
    else:
        with open(path) as f:
            found = [(r.get("group", "calls"), r["key"], r["doubt"], r["wrong"], r.get("small")) for r in map(json.loads, f)]
    for name, key, doubt, wrong, small in found:
        groups.setdefault(name, []).append((key, math.inf if doubt is None else doubt, bool(wrong), None if small is None else label(small)))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("--limit", type=float, default=0.05)
    parser.add_argument("--hot-after", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    for name, rows in read(args.file).items():
        group = Group(args.limit, args.hot_after)
        group.new_model("recorded")
        used, let_through = play(group, rows, random.Random(args.seed))
        print(f"{name}: {used} of {len(rows)} calls used, {group.local} served locally, {let_through} of those wrong, now {group.phase}")
        for call, phase, reason in group.moves:
            print(f"  call {call}: {phase}, {reason}")


if __name__ == "__main__":
    main()
