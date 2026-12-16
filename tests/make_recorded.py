"""Makes data/bank_recorded.jsonl from the raw answers of the test of 2026-12-15.

    python3 -m tests.make_recorded <folder with raw/ and inputs/>

Each line is one message: its set, its key, the small model's doubt (null when the answer is no known label),
whether it differs from the big model and whether it differs under the changed labels of the third change.
The messages themselves are left out.
"""
import json
import math
import os
import random
import sys

from promptjit.local import doubt_of
from promptjit.prompts import message_key

OUT = os.path.join(os.path.dirname(__file__), "data", "bank_recorded.jsonl")


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def plain(label):
    return label.strip().rstrip("?").lower()


def main(folder):
    inputs = os.path.join(folder, "inputs")
    with open(os.path.join(inputs, "bank_labels.json")) as f:
        labels = sorted(set(json.load(f)))
    shuffled = list(labels)
    random.Random(5).shuffle(shuffled)  # the 23 labels that get a new right answer, as in the first test
    moved = set(shuffled[:23])
    big = {f"bank-{int(r['id'].split('-')[1])}": plain(r["pred"]) for r in rows(os.path.join(inputs, "mikan_teacher_test.jsonl"))}
    text = {r["id"]: r["text"] for r in rows(os.path.join(inputs, "bank_trained.jsonl"))}
    with open(OUT, "w") as out:
        for r in rows(os.path.join(folder, "raw", "bank_trained.jsonl")):
            answer = plain(r["out"])
            tokens = [dict(logprob=lp, top_logprobs=[dict(logprob=lp), dict(logprob=lp if low is None else low)]) for _, lp, low in r["tok"]]
            doubt = doubt_of(tokens) if answer in labels else math.inf
            # No label fits the new kinds of question. The Spanish ones use the answer to the English original.
            wrong = answer != (r["gold"] if r["set"] == "new" else big[r["id"].replace("es-", "bank-")])
            row = dict(set=r["set"], key=message_key(text[r["id"]]), doubt=None if doubt == math.inf else float(f"{doubt:.6g}"),
                       wrong=wrong, wrong_relabelled=wrong or r["gold"] in moved)
            out.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
