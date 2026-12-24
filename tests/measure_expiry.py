"""How much a word model answers when the calls and the models that learned from them expire, on a clock of its own.

    python3 -m tests.measure_expiry KEEP_DAYS CALLS_PER_DAY [DAYS]

The messages are made up and very easy to sort, so this shows only what the expiry costs. The numbers in the README are from it.
"""
import os
import sys
import tempfile
import time
from unittest import mock

from promptjit.__main__ import build

from .measure_orders import Run

KINDS = ("refund", "card", "transfer")


def main(keep, per_day, days=90):
    now = [time.time()]
    with tempfile.TemporaryDirectory() as folder, mock.patch("time.time", lambda: now[0]), mock.patch("sys.argv", ["", "config.json"]), \
            mock.patch("tests.measure_orders.build", lambda config, where: build(dict(config, keep_days=keep), where)):
        run, sent, first = Run(folder, "Sort the message.", 1, []), 0, 0
        for day in range(1, days + 1):
            for _ in range(per_day):
                sent += 1
                now[0] += 24 * 3600 / per_day
                kind = KINDS[sent % 3]
                run.send(f"{kind} {''.join(chr(107 + int(c)) for c in str(sent))} please", kind)
            run.proxy._forget()
            if day == keep:
                first = run.local
        print(f"after day {keep}: {100 * (run.local - first) / (per_day * (days - keep)):.0f}% of the calls answered by a word model, "
              f"{len(run.entry.versions)} models in all, {len(os.listdir(os.path.join(folder, 'state', 'models')))} on the disk")
        run.proxy.close()


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
