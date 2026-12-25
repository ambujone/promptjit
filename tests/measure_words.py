"""Sends recorded calls through the real proxy with word models only and prints how they did.

    python3 -m tests.measure_words FILE...    one JSON object per line: part ("old", "test" or "new"), text and answer

The old messages come first and then the test messages, one at a time. The recorded answer stands for the big model. No call
comes while a word model trains. The limit is 5%. The new messages are about topics that the others do not have.

Marks, written before the run on three sorting jobs (bank messages, complaints and medical papers), one job with answers in JSON
(receipts) and one with free text (the first sentence of each complaint as its answer). One run with fixed settings:

1. On at least one of the three sorting jobs a word model goes live and at most 5% of all its answers differ, on 100 answers or more.
2. The jobs with JSON and with free text never get a word model.
3. New topics, for each job that went live and has them: (a) at least 90% of the new messages that come after the test get the answer of
   the big model and (b) when half the messages are new all calls are back at the big model within 100 calls in 95% of 200 random
   orders. (b) is the mark of the README. A larger model missed it on complaints before the engine watched for new answers.
4. The whole test suite passes.

Stop when mark 1 or 2 fails or when it needs more than about 600 lines without the tests.

Result of the run on 2026-12-21: marks 1, 2, 3a and 4 passed and 3b failed.

1. Bank messages: 868 answers and 19 differ (2.2%). Papers: 1,489 answers and 40 differ (2.7%). Complaints: live at call 1,032 and none answered,
   because the proxy then replaced a word model that served by one with more messages. That rule is gone since. It did not act on the other two jobs.
2. Neither job got one.
3. (a) All 300 new bank messages went to the big model. (b) Back within 100 calls in 179 of 200 orders on bank messages and in 142 on complaints.
"""
import copy
import json
import os
import random
import sys
import tempfile
import time
from concurrent.futures import Future

from promptjit.__main__ import build
from promptjit.engine import Group
from promptjit.guard import label, same
from promptjit.prompts import message_key
from promptjit.replay import play

ORDERS, WITHIN = 200, 100


class Now:
    """A pool that does each job at once, so that a run gives the same result each time."""

    def submit(self, function, *args):
        done = Future()
        done.set_result(function(*args))
        return done

    def shutdown(self, **how):
        pass


class Big:
    """Gives the recorded answer to the big model's part of the proxy and to the app."""

    def forward(self, method, path, body, request=None, noted=None):
        self.local = False
        noted(200, self.right, "recorded", None)

    def answer(self, request, call, text, usage):
        self.local, self.said, self.differs = True, text, not same(text, self.right)

    def ask(self, request, headers):
        return self.right, "recorded", None, 200

    def over_spend(self):
        raise AssertionError("there is no limit of the spend")


def run(path):
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    order = random.Random(1)
    parts = {part: [r for r in rows if r["part"] == part] for part in ("old", "test", "new")}
    for part in parts.values():
        order.shuffle(part)
    name = os.path.basename(path)
    with tempfile.TemporaryDirectory() as folder:
        config = dict(state_dir="state", frugl="no-frugl-here", train={},
                      big_model=dict(base_url="http://127.0.0.1:9/v1", model="recorded", key_env=None))
        proxy, big = build(config, folder), Big()
        proxy.big, proxy.rng, proxy.shadows, proxy.checks = big, random.Random(1), Now(), Now()
        taken, live, waited = {}, None, 0.0
        for part, some in parts.items():
            served = []
            for r in some:
                big.right = r["answer"]
                request = dict(model="recorded", messages=[dict(role="system", content="Do the job."), dict(role="user", content=r["text"])])
                proxy.chat(json.dumps(request).encode(), {}, big)
                served.append((big.local, big.local and big.differs))
                entry, started = next(iter(proxy.entries.values())), time.monotonic()
                while entry.busy():
                    time.sleep(0.01)
                waited += time.monotonic() - started
                if entry.group.phase == "live" and (live is None or live[0]["epoch"] < entry.group.epoch):
                    live = copy.deepcopy(vars(entry.group)), entry.local.words
            taken[part] = served
            local, wrong = sum(s for s, _ in served), sum(w for _, w in served)
            print(f"{name}, {part}: {local} of {len(some)} answered by a word model, {wrong} differ ({100 * wrong / max(1, local):.1f}%). "
                  f"Now {entry.group.phase}", flush=True)
        for move in entry.group.moves:
            print(f"  call {move[0]}: {move[1]}, {move[2]}")
        for v in entry.versions:
            print(f"  version {v['version']}: {v['training']['examples']} answers, held out {v['training']['held_out']}, {v['status']}, {v['reason']}")
        print(f"  trainings and held-out tests together {waited:.0f} s, last one: {entry.word_training}")
        proxy.close()
    every = taken["old"] + taken["test"]
    local, wrong = sum(s for s, _ in every), sum(w for _, w in every)
    print(f"  mark 1, old and test together: {local} answered by a word model, {wrong} differ ({100 * wrong / max(1, local):.1f}%)")
    if live and parts["new"]:
        part_new(name, parts, taken["new"], *live)


def part_new(name, parts, served, state, words):
    """Mark 3. The orders start from the state of the last takeover."""
    big = sum(not s for s, _ in served)
    print(f"  mark 3a: {big} of {len(served)} new messages answered by the big model")

    def asked(part):
        for r in parts[part]:
            answer, doubt = words.answer(r["text"])
            yield message_key(r["text"]), doubt, not same(answer, r["answer"]), label(answer)
    usual, new, calls, wrong = list(asked("test")), list(asked("new")), [], []
    for seed in range(ORDERS):
        rng = random.Random(seed)
        group = Group.load(copy.deepcopy(state))
        used, let_through = play(group, (rng.choice(new if rng.random() < 0.5 else usual) for _ in range(5000)), rng)
        calls.append(used)
        wrong.append(let_through)
    print(f"  mark 3b: back within {WITHIN} calls in {sum(c <= WITHIN for c in calls)} of {ORDERS} orders, median {sorted(calls)[ORDERS // 2]} calls "
          f"and {sorted(wrong)[ORDERS // 2]} wrong answers until then")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        run(path)
