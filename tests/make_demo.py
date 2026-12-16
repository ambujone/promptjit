"""Makes promptjit/demo.jsonl from the log of the whole loop test of 2026-12-16.

    python3 -m tests.make_demo <folder with calls.jsonl, checks.jsonl and report.json>

The messages and the answers are left out. A local answer that was not compared has no key and no doubt in the log.
"""
import json
import os
import sys

from promptjit.demo import FILE

ABOUT = ("This is a replay of a recorded test from 2026-12-16. No model runs now. Public bank messages were sent through promptjit. "
         "The small model was a Qwen3-0.6B that frugl trained during the test. The big model's answers were made by Qwen3.6-35B before it.")
NOTE = "The messages change"
CHANGE = "half of them are now about adding money to the account, a topic that was not in the training"


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main(folder):
    calls = rows(os.path.join(folder, "calls.jsonl"))
    checks = {c["call"]: c for c in rows(os.path.join(folder, "checks.jsonl"))}
    with open(os.path.join(folder, "report.json")) as f:
        moves = [e for e in json.load(f)["events"] if "status" in e][-1]["status"]["moves"]
    first, models = min(checks) - 1, []
    for start, end in zip(moves, moves[1:]):
        if start["phase"] == "shadow":
            # The log has no threshold. The takeover says how many shadow calls were sure, so it is the largest doubt among them.
            trial = sorted(c["doubt"] for n, c in checks.items() if start["call"] < n <= end["call"] and c["doubt"] is not None)
            models.append(dict(call=start["call"], threshold=trial[sure_calls(folder, end["call"]) - 1]))
    notes = [dict(call=next(c["call"] for c in calls if c["part"] == "changed_stream"), note=NOTE, reason=CHANGE)]
    run = dict(name="bank messages", about=ABOUT, limit=0.05, hot_after=50, calls_before=first, models=models, notes=notes, times=[m["time"] for m in moves])
    with open(FILE, "w") as out:
        out.write(json.dumps(run) + "\n")
        for call in calls[first:]:
            check = checks.get(call["call"])
            out.write(json.dumps(dict(key=check["key"], doubt=check["doubt"], wrong=bool(check["wrong"])) if check else {}) + "\n")


def sure_calls(folder, call):
    with open(os.path.join(folder, "report.json")) as f:
        return next(e["status"]["takeover_proof"]["calls"] for e in json.load(f)["events"]
                    if e["what"] == "phase" and e["call"] == call)


if __name__ == "__main__":
    main(sys.argv[1])
