"""Sends public messages with a rare label through the real proxy with word models only and prints the errors for each label.

    python3 -m tests.measure_labels FILE ORDER [CALLS [keep_rare]]

FILE has one JSON object with text and label on each line. The label of the data stands for the big model. The limit is 5%.
The numbers in docs/results.md under "Errors for each label" are from this script, with the data sets that are named there.
"""
import collections
import json
import random
import sys
import tempfile

from .measure_orders import Run


def main():
    path, order, calls = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else None
    with open(path, encoding="utf-8") as f:
        rows = [(r["text"], r["label"]) for r in map(json.loads, f)]
    random.Random(100 + order).shuffle(rows)
    rows = rows[:calls]
    system = "Sort the message. Reply with one label only: " + ", ".join(sorted({label for _, label in rows}))
    came, taken, wrong = collections.Counter(), collections.Counter(), collections.Counter()
    first = None
    with tempfile.TemporaryDirectory() as folder:
        run = Run(folder, system, order, [])
        run.proxy.default.keep_rare = sys.argv[4:] == ["keep_rare"]
        try:
            for i, (text, label) in enumerate(rows, 1):
                if run.send(text, label) == "live" and first is None:
                    first = i
                if first is None or i == first:
                    continue  # the errors count from the first takeover on
                came[label] += 1
                taken[label] += run.big.local
                wrong[label] += run.big.local and run.big.differs
            checked = run.entry.group.checked if run.entry.group.phase == "live" else 0
        finally:
            run.proxy.close()
    print(f"{len(rows)} calls, first takeover after {first}, now {run.entry.group.phase}, {checked} checks since the last takeover")
    print("wrong of all: the calls with this label from the first takeover on that the app got a wrong answer for")
    print(f"{'label':>12} {'calls':>7} {'small':>7} {'wrong':>6} {'wrong of small':>15} {'wrong of all':>13}")
    for label in [None, *(label for label, _ in came.most_common())]:
        n, s, w = (sum(c.values()) if label is None else c[label] for c in (came, taken, wrong))
        print(f"{label or 'total':>12} {n:>7} {s:>7} {w:>6} {100 * w / max(1, s):>14.1f}% {100 * w / max(1, n):>12.1f}%")


if __name__ == "__main__":
    main()
