"""How much of a prompt's work a tiny AI could take, from old answers alone.

A word model in plain Python learns from most of the old answers and answers the rest. It needs no GPU and no
download and takes seconds. It knows only words and pairs of words, so a trained small model should do better.

It works for prompts whose answers come again and again, such as labels. For free text there is no forecast.
"""
import collections
import concurrent.futures
import math
import os
import random
import re

from .engine import AIM, CONFIRM, SURE_AIM, Group
from .guard import same
from .replay import play
from .train import LATEST, held_of

LIMIT = 0.05              # share of wrong answers to stay under
LEAST, MOST = 300, 5000   # separate messages: fewer say too little and more take too long
HELD = 1000               # answers kept aside at most, one in five
TRIALS = 20               # times that the trial is played with the answers that one word model has not seen
MODELS, READ = (5, 20), 10000  # so many word models learn from other parts of the answers, fewer of a long log. READ is the messages that all read
MISS = 0.16               # the usual miss, see tests/measure_jobs.py. The range is never narrower than the share plus and minus this
WORKERS = 6               # word models that train at once
MISSED, MISSED_LEAST = 0.2, 3  # an answer is missed when more than this share of it is wrong, this many calls or more in a trial on average
REPEATS = 10              # a label comes this often on average, or the answers are no labels
LABELS = 0.95             # share of the answers that must be labels
WORDS = 600               # words read of a message
EPOCHS, RATE = 12, 4.0


def answers_needed(answers):
    """(labels, answers) when these answers are labels: how many different ones and the answers that they need. None for other answers.

    Labels come again and again. When more than a few answers came only once they are free text or numbers. So many labels that MOST
    answers are too few count as none.
    """
    found = collections.Counter(answers)
    again = sum(n for n in found.values() if n > 1)
    return (len(found), REPEATS * len(found)) if 1 < len(found) <= MOST / REPEATS and again >= LABELS * len(answers) else None


def features(text):
    words = re.findall(r"[^\W\d_]+|\d", text.lower())[:WORDS]
    return collections.Counter(words + [f"{a} {b}" for a, b in zip(words, words[1:])])


class Words:
    """A softmax over tf-idf weights of words and pairs of words. pairs: (text, label)."""

    def __init__(self, pairs):
        counts = [features(text) for text, _ in pairs]
        seen = collections.Counter(word for c in counts for word in c)
        self.rarity = {word: math.log(len(pairs) / n) + 1 for word, n in seen.items() if n > 1}
        self.labels = sorted({label for _, label in pairs})
        index = {label: i for i, label in enumerate(self.labels)}
        self.start = [0.0] * len(self.labels)
        self.weights = {word: self.start for word in self.rarity}
        rows = [(self.vector(c), index[label]) for c, (_, label) in zip(counts, pairs)]
        order = random.Random(0)
        for epoch in range(EPOCHS):
            order.shuffle(rows)
            rate = RATE * (1 - epoch / EPOCHS)
            for vector, right in rows:
                error = self.chances(vector)
                error[right] -= 1
                for word, x in vector:
                    step = rate * x
                    self.weights[word] = [w - step * e for w, e in zip(self.weights[word], error)]
                self.start = [w - 0.1 * rate * e for w, e in zip(self.start, error)]

    def vector(self, counts):
        values = [(word, (1 + math.log(n)) * self.rarity[word]) for word, n in counts.items() if word in self.rarity]
        length = math.sqrt(sum(x * x for _, x in values)) or 1
        return [(word, x / length) for word, x in values]

    def chances(self, vector):
        scores = self.start
        for word, x in vector:
            scores = [s + x * w for s, w in zip(scores, self.weights[word])]
        top = max(scores)
        parts = [math.exp(s - top) for s in scores]
        whole = sum(parts)
        return [p / whole for p in parts]

    def answer(self, text):
        """(label, doubt)"""
        chances = self.chances(self.vector(features(text)))
        best = max(range(len(chances)), key=chances.__getitem__)
        return self.labels[best], 1 - chances[best]


def forecast(answers):
    """The forecast of one prompt, see forecasts()."""
    return outcome(answers, [play_trials(*job) for job in jobs_of(answers)])


def forecasts(prompts):
    """[dict(asked, taken, low, high, rate, differ, missed)] for the {key: (message, answer)} of each prompt, or None when old answers cannot tell.

    It plays the trial of the proxy with answers kept aside: some pick the threshold and the real rules test it on the others. How a
    single trial ends is often luck and so is which answers are kept aside. So several word models learn, each without another part of the
    answers, and each has TRIALS in other orders. One that fails takes nothing. The order of the log does not count.
    low, high: the share that the word models took, from the lowest to the highest. Of ten or more the most extreme tenth on each side is out.
    It is at least as wide as the usual miss on public jobs, because the forecast looks surer than it is.
    differ: (message, answer, guess) where it was sure in such a trial and the old answer is another one, the surest first.
    missed: (answer, share) of those that it often gets wrong when it is sure. When one is rare the error of all calls hides that.
    """
    jobs = [jobs_of(answers) for answers in prompts]
    if not any(jobs):
        return [None] * len(prompts)
    with concurrent.futures.ProcessPoolExecutor(min(WORKERS, os.cpu_count() or 1)) as pool:
        done = pool.map(play_trials, *zip(*(job for some in jobs for job in some)))
        return [outcome(answers, [next(done) for _ in some]) for answers, some in zip(prompts, jobs)]


def jobs_of(answers):
    """(the answers to learn from, those kept aside, a seed) for each word model, or nothing when old answers cannot tell."""
    rows = list(answers.items())[-MOST:]
    if len(rows) < LEAST or len({answer.strip().lower() for _, (_, answer) in rows}) > len(rows) / REPEATS:
        return []
    rows.sort(key=lambda row: row[0])  # the keys are hashes, so a log in another order gives the same forecast
    rng, held, jobs = random.Random(1), min(HELD, len(rows) // 5), []
    for i in range(min(MODELS[1], max(MODELS[0], READ // len(rows)))):
        if i % 5 == 0:
            rng.shuffle(rows)
        at = i % 5 * held
        jobs.append((rows[:at] + rows[at + held:], rows[at:at + held], i))
    return jobs


def play_trials(learn, aside, seed):
    """(answers kept aside, trials that passed, [(answer, wrong)] of the sure ones in those, {key: (doubt, (message, answer, guess))} that differ)"""
    rng, picks, passed, sure, differ = random.Random(seed), min(held_of(len(learn) + len(aside)), len(aside) // 2), 0, [], {}
    model = Words([(message, answer.strip()) for _, (message, answer) in learn])
    samples, guesses = [], {}
    for key, (message, answer) in aside:
        guess, doubt = model.answer(message)
        samples.append((key, doubt, not same(guess, answer)))
        guesses[key] = message, answer, guess
    for _ in range(TRIALS):
        rng.shuffle(samples)
        pick, rest = samples[:picks], samples[picks:]
        group = Group(LIMIT, 0)
        strict = picks > LATEST // 2 and group.pick(pick, SURE_AIM) is not None
        group.new_model("tried", pick, aim=SURE_AIM if strict else AIM)
        # The trial needs more new messages than there are, so some come again and count as new
        play(group, ((n, doubt, wrong) for n, (_, doubt, wrong) in enumerate(rng.choices(rest, k=CONFIRM[-1]))), rng, ("live", "waiting"))
        if group.phase == "live":
            passed += 1
            sure += [(guesses[key][1].strip(), wrong) for key, doubt, wrong in rest if doubt <= group.threshold]
            differ.update((key, (doubt, guesses[key])) for key, doubt, wrong in rest if wrong and doubt <= group.threshold)
    return len(aside) - picks, passed, sure, differ


def outcome(answers, played):
    if not played:
        return None
    sure, passed, differ = [row for _, _, some, _ in played for row in some], sum(n for _, n, _, _ in played), {}
    for _, _, _, some in played:
        for key, row in some.items():
            differ[key] = min(differ.get(key, row), row)
    shares = sorted(len(some) / TRIALS / rest for rest, _, some, _ in played)
    share, out = sum(shares) / len(shares), len(shares) // 10
    wide = MISS if share >= 0.01 else 0
    of, wrong = collections.Counter(answer for answer, _ in sure), collections.Counter(answer for answer, wrong in sure if wrong)
    missed = [(answer, n / of[answer]) for answer, n in wrong.most_common() if n > MISSED * of[answer] and n >= MISSED_LEAST * passed]
    tried = 5 * min(HELD, min(len(answers), MOST) // 5)  # each was kept aside once or more
    return dict(asked=tried, taken=round(tried * share), low=max(0, min(shares[out], share - wide)), high=min(1, max(shares[-1 - out], share + wide)), rate=sum(wrong.values()) / max(1, len(sure)),
                differ=[row for _, row in sorted(differ.values())], missed=missed)
