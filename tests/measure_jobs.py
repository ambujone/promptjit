"""Sends twelve kinds of everyday work through the real proxy with word models only and prints a table of what they took.

    python3 -m tests.measure_jobs FOLDER                         downloads the data to FOLDER, runs all and prints the table
    python3 -m tests.measure_jobs FOLDER --orders 4 5 6          the same with other random orders
    python3 -m tests.measure_jobs FOLDER --jobs spam language    only these jobs

It needs about 330 MB of downloads. A run that is there already in FOLDER/runs is not repeated, so delete that folder after a change.

The public label plays the big AI. So the numbers are the share of calls that a word model took and its errors against that label.
They are no saving in dollars of a real run. The calls come one at a time in a random order and wait while a word model trains.
The limit is 5%, the default. The proxy, its log, its redaction and its trial are the real ones. No call goes over the network.

The plan, written before the first run:

The twelve jobs are in JOBS below. None is dropped or replaced after a run. Each gets orders 1, 2 and 3 with 10,000 calls, or all
that the data has. Each order runs three times: the big AI gives the public label, or it is wrong on 5% or on 10% of the calls. A wrong
answer is the answer of another random call that differs. The cache answers a call when the same text came before.
Two jobs use the same public files of other years, because we found no other real tickets with a licence that allows this.

Marks:

1. On each job at most 5% of the answers of the word model differ from the public label when the big AI gives that label.
2. The date, the JSON form and the free text get no word model.
3. A job "pays" when word models take 20% or more of the first 10,000 calls in the middle order. From 5% to 20% it is "a little"
   and under that "no".
4. The forecast of `check` on the first half of the calls is within 10 points of the share that a word model takes of the second half,
   after `import` of the first half, on at least 10 of the 12 jobs (means of the three orders).
5. A change of the forecast that is made after a look at orders 1 to 3 counts only if it also holds on orders 4 to 6.

Added after a look at orders 1 to 3: the runs with a limit of twice the errors of the big AI, the table of the yes or no jobs and the
forecast that plays the trial.

The rule for the range of `check`, written when the final forecast was measured on orders 1 to 6 and only the runs of spam, moderation
and the assistant had been seen: a miss is the distance in points between the share that `check` said and the share that a word model then
took. The usual miss is the upper quarter of the misses (three of four are smaller) of all runs in which `check` said 1% or more. The
range never is narrower than the share plus and minus the usual miss. If the usual miss is more than 25 points `check` prints no range but
the share and how far off it was here. The results are in docs/results.md under "Twelve kinds of everyday work".
"""
import argparse
import collections
import concurrent.futures
import csv
import gzip
import hashlib
import io
import json
import os
import random
import re
import statistics
import tarfile
import tempfile
import urllib.request
import zipfile

from promptjit.engine import upper_bound
from promptjit.forecast import MOST, forecast
from promptjit.guard import same
from promptjit.prompts import message_key, split

from .measure_orders import Run

CALLS, POINTS = 10000, (500, 2000, 10000)
# (calls of 100 on which the big AI is wrong, the limit in percent, whether the first half comes in with `import`)
PLAIN, OLD, WRONG = (0, 5, False), (0, 5, True), ((5, 5, False), (10, 5, False), (5, 10, False), (10, 20, False))
HUB = "https://huggingface.co/datasets/"
LANGUAGES = "ara bul deu ell eng spa fra hin ita jpn nld pol por rus swa tha tur urd vie zho".split()  # the 20 of a popular language detector


def lines(data):
    return io.StringIO(data.decode("utf-8"), newline="")


def complaints(path):
    """The rows of each complaint in a file of NHTSA. A complaint has one row for each part of the car."""
    with zipfile.ZipFile(path) as z:
        rows = [line.split("\t") for line in z.read(z.namelist()[0]).decode("utf-8", "replace").split("\n")]
    found = collections.defaultdict(list)
    for row in rows:
        if len(row) > 19 and row[19].strip():
            found[row[1]].append(row)
    return found.values()


def tickets(path):
    return [(rows[0][19], rows[0][11].split(":")[0].strip()) for rows in complaints(path) if len(rows) == 1 and rows[0][11].strip()]


def urgent(path):
    return [(r[19], "yes" if "Y" in (r[6], r[8]) or r[9].strip() not in ("", "0") or r[10].strip() not in ("", "0") else "no")
            for r, *_ in complaints(path)]


def intents(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [(r["text"], r["label"]) for r in map(json.loads, f)]


def spam(path):
    with zipfile.ZipFile(path) as z:
        rows = [line.split("\t", 1) for line in z.read("SMSSpamCollection").decode("utf-8").split("\n") if line]
    return [(text, label) for label, text in rows]


def products(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [(r[1], r[0]) for r in csv.reader(f)]


def reviews(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [(r["Review Text"], r["Rating"]) for r in csv.DictReader(f)]


def legal(path):
    with tarfile.open(path) as t:
        rows = [json.loads(line) for line in t.extractfile("ledgar.jsonl")]
    return [(r["text"], r["clause_type"]) for r in rows]


def dates(path):
    """The messages of a customer that hold one date, as the customer wrote it."""
    found = []
    with tarfile.open(path) as t:
        for name in sorted(n for n in t.getnames() if "/train/dialogues_" in n):
            for turn in (turn for dialogue in json.load(t.extractfile(name)) for turn in dialogue["turns"] if turn["speaker"] == "USER"):
                text = turn["utterance"]
                said = {text[s["start"]:s["exclusive_end"]] for f in turn["frames"] for s in f["slots"] if "date" in s["slot"]}
                if len(said) == 1:
                    found.append((text, said.pop()))
    return found


def moderation(path):
    with open(path, encoding="utf-8") as f:
        return [(r["text"], "yes" if r["label"] else "no") for r in map(json.loads, f)]


def language(path):
    with zipfile.ZipFile(path) as z:
        texts, labels = ([line for part in ("train", "test") for line in z.read(f"{kind}_{part}.txt").decode("utf-8").rstrip("\n").split("\n")]
                         for kind in "xy")
    return [(text, label) for text, label in zip(texts, labels) if label in LANGUAGES]


def form(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [(r["ref"], json.dumps(dict(re.findall(r"(\w[\w ]*)\[(.*?)\]", r["mr"])), ensure_ascii=False)) for r in csv.DictReader(f)]


def writing(path):
    with open(path, encoding="utf-8") as f:
        return [("\n".join(filter(None, (r["instruction"], r["context"]))), r["response"]) for r in map(json.loads, f)]


# name: (what it is, the data, its licence, the address, the SHA-256 or None for a file that its owner updates, how to read it)
JOBS = dict(
    tickets=("which part a complaint is about", "NHTSA car complaints 2010 to 2014", "public data of the U.S. government",
             "https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2010-2014.zip", None, tickets),
    intents=("what a user wants from an assistant", "MASSIVE, English", "CC BY 4.0",
             HUB + "mteb/amazon_massive_intent/resolve/940fd47a81eaa7f2cc7b129674d945d618ac38c2/train/en.json.gz",
             "65e77f0f2596931671074e3d031a481bc798e5800daa2c886ce7aa26cc16cf22", intents),
    spam=("spam or not", "SMS Spam Collection", "CC BY 4.0", "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
          "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaf9963ce3", spam),
    products=("the category of a product", "E-commerce text dataset", "CC BY 4.0", "https://zenodo.org/records/3355823/files/ecommerceDataset.csv",
              "1d44be1780bc9558f40ab4cee5b32051ddfe90647cd525b9652b47cdb233593f", products),
    reviews=("the stars of a review, 1 to 5", "Women's E-Commerce Clothing Reviews", "CC0", HUB + "Censius-AI/ECommerce-Women-Clothing-Reviews/"
             "resolve/3672e79ba668a1083fd15c336d0de25303fc18ce/Womens%20Clothing%20E-Commerce%20Reviews.csv",
             "dab24976b7abf58331cdccfc38eda839303f0e0b788447e37b6bed8c8e9230da", reviews),
    legal=("the kind of a clause in a contract", "LEDGAR in LexGLUE", "CC BY 4.0", "https://zenodo.org/record/5532997/files/ledgar.tar.gz",
           "f7507bcce46ce03e3e91b8aaa1b84ddf6e8f1d628c0d7fa351f97ce45366d5d8", legal),
    date=("pull the date out of a message", "Schema-Guided Dialogue", "CC BY-SA 4.0", "https://codeload.github.com/google-research-datasets/"
          "dstc8-schema-guided-dialogue/tar.gz/e852981ae34990f4358979625854259302feaa78",
          "ff97a9ab52b4cc9f25e1a093c96431512465e8377f9a1f57dc710a10484d2188", dates),
    moderation=("is a comment toxic, yes or no", "Civil Comments, 50,000 of them", "CC BY 4.0",
                HUB + "mteb/toxic_conversations_50k/resolve/3969dd5d574dfe3a2427e3a544b64ee8dcaf9936/train.jsonl",
                "e92ff39a269f8ee3b6a227781a12896b90b34bfa33919f1994bbc5dc0a669a18", moderation),
    language=("the language of a text", "WiLI-2018, 20 languages", "ODbL", "https://zenodo.org/record/841984/files/wili-2018.zip",
              "727e52ca4e13400e6def1b1b594ca12c8b7fd49ad9d45fd5c9e57a1f6d3b7a3f", language),
    urgent=("was there a crash, a fire or an injury", "NHTSA car complaints 2015 to 2019", "public data of the U.S. government",
            "https://static.nhtsa.gov/odi/ffdd/cmpl/COMPLAINTS_RECEIVED_2015-2019.zip", None, urgent),
    form=("fill a form as JSON", "E2E restaurants", "CC BY-SA 4.0",
          "https://raw.githubusercontent.com/tuetschek/e2e-dataset/ab0d967dd5729ce455ef14ba9ffafc456a335264/trainset.csv",
          "f27d48df45815288ab15619d47a79028c300fbb7f42e373668aba0b98c1d57c6", form),
    writing=("write an answer in free text", "Dolly 15k", "CC BY-SA 3.0",
             HUB + "databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl",
             "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec", writing),
)


def fetch(job, folder):
    """Downloads the data of a job once and writes its rows as [text, answer]."""
    ready, path = os.path.join(folder, job + ".jsonl"), os.path.join(folder, job + ".download")
    if os.path.exists(ready):
        return
    *_, url, wanted, reader = JOBS[job]
    if not os.path.exists(path):
        print(f"downloading {job}", flush=True)
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "promptjit"}), timeout=120) as reply:
            data = reply.read()
        if wanted and hashlib.sha256(data).hexdigest() != wanted:
            raise SystemExit(f"{url} is not the file of the test any more")
        with open(path, "wb") as f:
            f.write(data)
    with open(ready + ".part", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in reader(path) if row[0].strip() and row[1].strip())
    os.rename(ready + ".part", ready)


def calls_of(job, folder, order):
    with open(os.path.join(folder, job + ".jsonl"), encoding="utf-8") as f:
        rows = [tuple(json.loads(line)) for line in f]
    random.Random(100 + order).shuffle(rows)
    return rows[:CALLS]


def answers_of(rows, order, wrong):
    """What the big AI says to each call when it is wrong on this many of 100."""
    rng, said = random.Random(1000 * order + wrong), []
    for _, answer in rows:
        if rng.random() < wrong / 100:
            answer = next((a for a in (rng.choice(rows)[1] for _ in range(1000)) if a != answer), answer)
        said.append(answer)
    return said


def play(job, folder, order, wrong, limit, old):
    """One run. old: the first half of the calls comes in with `import` and `check` gives its forecast for the second half."""
    rows = calls_of(job, folder, order)
    said, system = answers_of(rows, order, wrong), f"The job: {JOBS[job][0]}. Reply with the answer only."
    half = len(rows) // 2 if old else 0
    result = dict(rows=len(rows), labels=len({a for _, a in rows}), length=statistics.median(len(t) for t, _ in rows), points=[])
    with tempfile.TemporaryDirectory() as state:
        run = Run(state, system, order, [(t, a) for (t, _), a in zip(rows[:half], said)], limit / 100)
        if old:
            answers = {}
            for (text, _), answer in zip(rows[:half], said):
                fixed, message = split(run.call(text))
                if fixed == system:
                    answers.pop(message_key(message), None)  # as in check(): the latest answer counts and goes last
                    answers[message_key(message)] = message, answer
            result["forecast"] = forecast(dict(list(answers.items())[-MOST:]))
        taken = differ = cached = cache_differs = 0
        seen, first, kinds = {}, None, collections.defaultdict(lambda: [0, 0, 0])
        for n, ((text, right), answer) in enumerate(list(zip(rows, said))[half:], 1):
            before, kind = run.local, kinds[right]
            kind[0] += 1
            if run.send(text, answer) == "live" and first is None:
                first = n
            if run.local > before:
                taken += 1
                differ += not same(run.big.said, right)
                kind[1] += 1
                kind[2] += not same(run.big.said, right)
            if text in seen:
                cached += 1
                cache_differs += not same(seen[text], right)
            seen.setdefault(text, answer)
            if n in POINTS or n == len(rows) - half:
                result["points"].append(dict(calls=n, taken=taken, differ=differ, differ_from_big=run.wrong, cached=cached,
                                             cache_differs=cache_differs))
        group = run.entry.group
        tried = [v["training"]["held_out"] for v in run.entry.versions]  # all answers of the first word model, sure or not
        result.update(held_out=tried[0] if tried else None, first=first, moves=group.moves, refused=run.entry.word_training.get("error"),
                      kinds=kinds if len(kinds) <= 5 else {})  # {label: [calls, taken, wrong]}
        run.proxy.close()
    return result


def one(task):
    folder, job, order, (wrong, limit, old) = task
    path = os.path.join(folder, "runs", f"{job}-{order}-{wrong}-{limit}{'-old' if old else ''}.json")
    if not os.path.exists(path):
        result = play(job, folder, order, wrong, limit, old)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(result, f)
    with open(path, encoding="utf-8") as f:
        return task[1:], json.load(f)


def percent(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "0%"


def errors(runs, differ="differ", taken="taken"):
    """The wrong share of all runs and its 95% range. The orders share messages, so the range counts the calls of one order only."""
    n, k = (sum(run["points"][-1][name] for run in runs) for name in (taken, differ))
    if not n:
        return ""
    one = max(1, round(n / len(runs)))
    some = round(k / n * one)
    return f"{100 * k / n:.1f}% ({100 * (1 - upper_bound(one - some, one, 0.025)):.1f} to {100 * upper_bound(some, one, 0.025):.1f})"


def shares(runs, calls=None, what="taken"):
    """The share of the calls that were taken so far: the middle order and the range of all."""
    points = [next((p for p in run["points"] if p["calls"] == calls), None) if calls else run["points"][-1] for run in runs]
    if None in points:
        return ""
    found = sorted(100 * p[what] / p["calls"] for p in points)
    low, high = f"{found[0]:.0f}", f"{found[-1]:.0f}"
    return f"{statistics.median(found):.0f}%" + (f" ({low} to {high})" if low != high else "")


def table(found, jobs, orders):
    def runs(job, kind=PLAIN):
        return [found[job, order, kind] for order in orders]

    def show(head, rows):
        print("\n| " + " | ".join(head) + " |\n|" + "---|" * len(head))
        for row in rows:
            print("| " + " | ".join(row) + " |")
    pays = {job: statistics.median(r["points"][-1]["taken"] / r["points"][-1]["calls"] for r in runs(job)) for job in jobs}
    jobs = sorted(jobs, key=pays.get, reverse=True)
    show(["the work", "calls", "labels", "characters", *(f"taken after {n:,}" for n in POINTS[:2]), "taken of all", "wrong (95% range)",
          "a cache took", "does it pay"],
         [[JOBS[job][0], f"{runs(job)[0]['rows']:,}", f"{statistics.median(r['labels'] for r in runs(job)):,.0f}",
           f"{statistics.median(r['length'] for r in runs(job)):,.0f}", *(shares(runs(job), n) for n in POINTS[:2]), shares(runs(job)),
           errors(runs(job)), shares(runs(job), what="cached"), "yes" if pays[job] >= 0.2 else "a little" if pays[job] >= 0.05 else "no"]
          for job in jobs])
    show(["the work", *(f"big AI wrong on {wrong}%, limit {limit}%" for wrong, limit, _ in WRONG)],
         [[JOBS[job][0], *(shares(runs(job, kind)) + (f", {errors(runs(job, kind)).split()[0]} wrong" if errors(runs(job, kind)) else "")
                           for kind in WRONG)] for job in jobs])
    rows = []
    for job in (job for job in jobs if len(runs(job)[0]["kinds"]) == 2):  # what the wrong answers of a yes or no are made of
        kinds = {label: [sum(r["kinds"][label][i] for r in runs(job)) for i in range(3)] for label in runs(job)[0]["kinds"]}
        for label, (calls, taken, wrong) in sorted(kinds.items(), key=lambda kind: kind[1]):
            rows.append([JOBS[job][0], label, f"{calls:,}", f"{taken:,}", f"{wrong:,} ({percent(wrong, calls)} of its calls)"])
    show(["the work", "the right answer", "calls", "a word model answered", "and said the other one"], rows)
    rows = []
    for job in jobs:
        old = runs(job, OLD)
        says = [100 * r["forecast"]["taken"] / r["forecast"]["asked"] if r["forecast"] else None for r in old]
        took = [100 * r["points"][-1]["taken"] / r["points"][-1]["calls"] for r in old]
        gap = None if None in says else statistics.mean(says) - statistics.mean(took)
        tried = [r["held_out"] for r in old if r["held_out"]]
        rows.append([JOBS[job][0], percent(sum(t["wrong"] for t in tried), sum(t["calls"] for t in tried)) if tried else "", ", ".join("cannot tell" if s is None else f"{s:.0f}%" for s in says), ", ".join(f"{t:.0f}%" for t in took),
                     "" if gap is None else f"{gap:+.0f}", errors(old)])
    show(["the work", "wrong on all, sure or not", "check said", "taken of the second half", "points too many", "wrong"], rows)


def main():
    parser = argparse.ArgumentParser(usage=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--jobs", nargs="+", choices=JOBS, default=list(JOBS))
    parser.add_argument("--orders", nargs="+", type=int, default=[1, 2, 3])
    args = parser.parse_args()
    os.makedirs(os.path.join(args.folder, "runs"), exist_ok=True)
    for job in args.jobs:
        fetch(job, args.folder)
    tasks = [(args.folder, job, order, kind) for kind in (PLAIN, OLD, *WRONG) for order in args.orders for job in args.jobs]
    with concurrent.futures.ProcessPoolExecutor() as pool:
        found = dict(pool.map(one, tasks))
    table(found, args.jobs, args.orders)


if __name__ == "__main__":
    main()
