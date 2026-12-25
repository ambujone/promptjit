"""Sends public messages in a random order through the real proxy with word models only and prints how they did.

    python3 -m tests.measure_orders bank FOLDER ORDER [CALLS]                  the messages do not change
    python3 -m tests.measure_orders bank FOLDER ORDER CALLS --old 4000         the first 4,000 come in with `import`
    python3 -m tests.measure_orders bank FOLDER ORDER --change new             half of the calls get 10 new kinds later
    python3 -m tests.measure_orders bank FOLDER ORDER --change flip            every right answer changes later

`bank` reads train.csv and test.csv of Banking77 (github.com/PolyAI-LDN/task-specific-datasets) from FOLDER. `clinc` reads
data_full.json of CLINC150 (github.com/clinc/oos-eval). The label of the data stands for the big model. The limit is 5%.
A change comes after a word model has served 300 calls. The numbers in docs/results.md under "Word models in many orders" and
the two parts after it are from this script. The column without the pause is from the same script in a checkout of v0.3.3.
"""
import argparse
import contextlib
import csv
import io
import json
import os
import random
import tempfile
import time

from promptjit.__main__ import build, import_files

from .measure_words import Big, Now

PRICE = dict(input=2.5, output=10)


def read(job, folder):
    """(message, label) of each row and the system prompt."""
    if job == "clinc":
        with open(os.path.join(folder, "data_full.json"), encoding="utf-8") as f:
            data = json.load(f)
        return [tuple(row) for part in ("train", "val", "test") for row in data[part]], "Sort it."
    rows = []
    for name in ("train.csv", "test.csv"):
        with open(os.path.join(folder, name), encoding="utf-8") as f:
            rows += [(r["text"].strip(), r["category"]) for r in csv.DictReader(f)]
    random.Random(1).shuffle(rows)
    return rows, ("You sort support mail of our bank into one intent. Reply with the intent only.\nThe intents are: "
                  + ", ".join(sorted({label for _, label in rows})))


class Run:
    def __init__(self, folder, system, order, old, limit=0.05):
        self.system, self.local, self.wrong = system, 0, 0
        config = dict(state_dir="state", frugl="none", train={}, limit=limit,
                      big_model=dict(base_url="http://127.0.0.1:9/v1", model="recorded", key_env=None, price=PRICE))
        if old:
            path = os.path.join(folder, "old.jsonl")
            with open(path, "w", encoding="utf-8") as f:
                for text, label in old:
                    f.write(json.dumps(dict(self.call(text), messages=self.call(text)["messages"] + [dict(role="assistant", content=label)])) + "\n")
            with contextlib.redirect_stdout(io.StringIO()):
                import_files(config, folder, [path])
        self.proxy, self.big = build(config, folder), Big()
        self.proxy.big, self.proxy.rng, self.proxy.shadows, self.proxy.checks = self.big, random.Random(order), Now(), Now()

    def call(self, text):
        return dict(model="recorded", messages=[dict(role="system", content=self.system), dict(role="user", content=text)])

    def send(self, text, label):
        """Sends one call, waits for a training that it started and returns the phase after it."""
        self.big.right = label
        self.proxy.chat(json.dumps(self.call(text)).encode(), {}, self.big)
        self.local += self.big.local
        self.wrong += self.big.local and self.big.differs
        self.entry = max(self.proxy.entries.values(), key=lambda e: e.group.calls)
        while self.entry.busy():
            time.sleep(0.005)
        return self.entry.group.phase


def unchanged(run, rows):
    first = next_ = None
    for next_, row in enumerate(rows, 1):
        if run.send(*row) == "live" and first is None:
            first = next_
    money = run.entry.savings(run.proxy.price, run.proxy.hourly)["money"] or {}
    print(f"{next_} calls, first takeover after {first}, answered {run.local}, {run.wrong} differ, "
          f"saved ${money.get('saved', 0):.2f} of ${money.get('big', 0) + money.get('avoided', 0):.2f}")


def changed(run, rows, new, turn, rng):
    """The calls until the big model answers all of them again. turn: {label: its new label} or None."""
    served, rows = 0, iter(rows)
    while served < 300:
        row = next(rows, None)
        if row is None:
            return print("no word model served for 300 calls")
        served = served + 1 if run.send(*row) == "live" else 0
    local, wrong, calls, phase = run.local, run.wrong, 0, "live"
    while phase == "live":
        text, label = new.pop() if new and rng.random() < 0.5 else next(rows)
        phase, calls = run.send(text, turn[label] if turn else label), calls + 1
    print(f"all calls at the big model after {calls}, answered {run.local - local} until then, {run.wrong - wrong} differ")


def main():
    parser = argparse.ArgumentParser(usage=__doc__)
    parser.add_argument("job", choices=("bank", "clinc"))
    parser.add_argument("folder")
    parser.add_argument("order", type=int)
    parser.add_argument("calls", type=int, nargs="?")
    parser.add_argument("--old", type=int, default=0)
    parser.add_argument("--change", choices=("new", "flip"))
    args = parser.parse_args()
    rows, system = read(args.job, args.folder)
    rng = random.Random(100 + args.order)
    rng.shuffle(rows)
    rows = rows[:args.calls]
    kinds = sorted({label for _, label in rows})
    hidden = set(random.Random(args.order).sample(kinds, 10)) if args.change == "new" else set()
    usual, new = [r for r in rows if r[1] not in hidden], [r for r in rows if r[1] in hidden]
    with tempfile.TemporaryDirectory() as folder:
        run = Run(folder, system, args.order, usual[:args.old])
        try:
            if args.change:
                changed(run, usual[args.old:], new, dict(zip(kinds, kinds[1:] + kinds[:1])) if args.change == "flip" else None, rng)
            else:
                unchanged(run, usual[args.old:])
        finally:
            run.proxy.close()


if __name__ == "__main__":
    main()
