"""The first small model of a group: a word model in plain Python. It needs no GPU, no download and no frugl.

It knows the short answers that the big model gave and the words that came with each of them, so it fits prompts that sort messages.
It goes through the same trial and the same checks as a model that frugl trained.
"""
import array
import collections
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

from .forecast import LABELS, MOST, REPEATS, Words, answers_needed, features
from .guard import label, shape
from .local import LocalError
from .savings import guess
from .train import TrainError

FILE = "words.jsonl"  # in the folder of the model: the answers and then one line for each word
CUTS = "rare.json"     # there too: the calls that stay with the big model because of a rare answer, see protect()
LONGEST = 600         # seconds that a training may take. With keep_rare it has three times as long, since more word models learn
RARE = 0.5            # an answer is rare when it comes less than this many times as often as if all answers came equally often
LOST = 0.025          # the share of a rare answer that may get a wrong answer from the word model. It is an aim and docs/results.md says where it was missed
PROVES = 39           # so many cases show that much, since 1 / (39 + 1) is LOST. With fewer nothing is promised
WAIT = 1000           # a training waits for them until it has this many messages
FOLDS = 5             # word models that each learn without another part of the answers and then guess the rare ones in it


def text_of(messages):
    """What a word model reads of a call: all but the system prompt."""
    return "\n".join(m["content"] for m in messages if m["role"] != "system")


def pairs_of(chats):
    """(text, answer) of the chats that end with a label. Each label gets its most common spelling."""
    found, spelled = [], collections.defaultdict(collections.Counter)
    for *messages, answer in chats:
        text = answer["content"].strip()
        name = label(text) if shape(text) == "line" else None  # JSON is no label
        if name is not None:
            found.append((text_of(messages), name))
            spelled[name][text] += 1
    needed = answers_needed([name for _, name in found]) if len(found) >= LABELS * len(chats) else None
    if needed and needed[1] > len(found):
        raise TrainError(f"the big model gave {needed[0]:,} different labels and a word model needs about {REPEATS} answers for each. "
                         f"It had {len(found):,} to learn from and needs about {needed[1]:,}")
    if len(found) < LABELS * len(chats) or not 2 <= len(spelled) <= len(found) / REPEATS:
        raise TrainError("the answers of this prompt are no labels that come again and again, so no word model fits")
    return [(text, spelled[name].most_common(1)[0][0]) for text, name in found]


def rare_in(answers):
    """{answer: how often it came} of the rare ones."""
    came = collections.Counter(answers)
    return {name: n for name, n in came.items() if n < RARE * sum(came.values()) / len(came)}


def wait_for_rare(chats):
    """Raises TrainError when it is too early to know how often a word model misses a rare answer."""
    found = pairs_of(chats)
    for name, came in rare_in(name for _, name in found).items():
        if came < PROVES and len(found) < WAIT:
            raise TrainError(f"{name} came {came} times so far. A tiny AI waits for {PROVES} so that it can show how many of them it misses")


def rare_of(pairs):
    """{rare answer: [how often it came, how often a word model that had not seen it got it wrong, the lowest chance that it got,
    [(doubt, chance) of the wrong ones]]}"""
    rare = {label: [came, 0, 1.0, []] for label, came in rare_in(label for _, label in pairs).items()}
    for at in range(FOLDS if rare else 0):
        model = Words([p for i, p in enumerate(pairs) if i % FOLDS != at])
        for text, right in pairs[at::FOLDS]:
            if right in rare:
                guess, doubt = model.answer(text)
                chance = dict(zip(model.labels, model.chances(model.vector(features(text))))).get(right, 0.0)
                kind = rare[right]
                kind[2] = min(kind[2], chance)
                if guess != right:
                    kind[1] += 1
                    kind[3].append((doubt, chance))
    return rare


def cut_of(came, least, missed, threshold):
    """(the chance of a rare answer from which on the big model gets the call, whether that holds when it is the guess too).

    It follows conformal risk control for each rare answer: of the next ones about LOST at most get a wrong answer on average. That takes
    PROVES of them. With fewer nothing can be promised, so the big model gets all calls that look the least bit like one. The part of
    one that lies between two chances is a guess and not from that method. Tests on public data stand behind it.
    """
    if came < PROVES:
        return LOST * (came + 1) * least, True
    chances = sorted(chance for doubt, chance in missed if doubt <= threshold)
    may = LOST * (came + 1) - 1  # so many may get through. A part of one lies between two chances
    whole = math.floor(may)
    if len(chances) <= whole:
        return math.inf, False
    above = chances[whole + 1] if len(chances) > whole + 1 else 1.0
    return chances[whole] ** (1 - may + whole) * above ** (may - whole), False


def lines(words, rare=None):
    """The model as lines of JSON. rare: what rare_of() found, for a group with keep_rare."""
    yield json.dumps([words.labels, [round(w, 4) for w in words.start]] + ([] if rare is None else [rare]))
    for word, rarity in words.rarity.items():
        yield json.dumps([word, round(rarity, 4), [round(w, 4) for w in words.weights[word]]])


def read(folder):
    words = Words.__new__(Words)
    with open(os.path.join(folder, FILE), encoding="utf-8") as f:
        words.labels, words.start, *rare = json.loads(next(f))
        words.rare = rare[0] if rare else None  # it was trained without keep_rare
        words.rarity, words.weights = {}, {}
        for line in f:
            word, words.rarity[word], weights = json.loads(line)
            words.weights[word] = array.array("f", weights)
    return words


class WordTrainer:
    """Trains one word model at a time, in a process of its own so that no call of the app waits for it."""

    def __init__(self, state_dir, hide_env):
        self.models = os.path.join(state_dir, "models")
        self.env = {k: v for k, v in os.environ.items() if k not in hide_env}
        self.process, self.stopping = None, threading.Event()

    def stop(self):
        self.stopping.set()
        if self.process:
            self.process.terminate()

    def train(self, chats, name, report, rare=False):
        """As Trainer.train(). The texts go to the other process through a pipe, so no copy of them gets on the disk.

        rare: whether to count how often it misses the rare answers too, which takes longer.
        """
        chats = chats[-MOST:]
        pairs = pairs_of(chats)
        data = "".join(json.dumps(pair) + "\n" for pair in pairs).encode()
        report(state="training", examples=len(pairs))
        package = os.path.dirname(os.path.abspath(__file__))
        self.process = subprocess.Popen([sys.executable, "-m", "promptjit.words"] + ["rare"] * rare, cwd=os.path.dirname(package), env=self.env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if self.stopping.is_set():  # stop() ran while the process started
            self.process.terminate()
        longest = LONGEST * (3 if rare else 1)
        try:
            model = self.process.communicate(data, longest)[0]
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.communicate()
            raise TrainError(f"the word model was not ready after {longest // 60} minutes") from None
        if self.stopping.is_set():
            raise TrainError("promptjit stopped")
        if self.process.returncode:
            raise TrainError(f"the training of the word model ended with exit code {self.process.returncode}")
        folder = os.path.join(self.models, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")
        os.makedirs(folder, mode=0o700)
        try:
            with open(os.open(os.path.join(folder, FILE), os.O_CREAT | os.O_WRONLY, 0o600), "wb") as f:
                f.write(model)
        except OSError:
            shutil.rmtree(folder)
            raise
        return dict(folder=folder, base="words", examples=len(pairs), left_out=len(chats) - len(pairs), data_sha256=hashlib.sha256(data).hexdigest())


class WordModel:
    """A word model in use. It has the methods of local.Local but answers in this process."""

    def __init__(self, folder):
        self.model = os.path.realpath(folder)
        self.port = self.words = None
        self.cuts = None  # [(index of a rare answer, *cut_of())]
        self.sure = math.inf  # the threshold that the cuts in its folder were made for
        self.last_line = "starting"

    @staticmethod
    def is_in(folder):
        return os.path.isfile(os.path.join(folder, FILE))

    def version(self):
        s = os.stat(os.path.join(self.model, FILE))
        return [self.model, [FILE, s.st_size, s.st_mtime_ns]]

    def start(self):
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        try:
            words = read(self.model)
            if os.path.isfile(path := os.path.join(self.model, CUTS)):
                with open(path) as f:
                    self.sure, self.cuts = json.load(f)
            self.words = words
            self.port, self.last_line = 0, "a word model that needs no server"
        except Exception as e:
            self.last_line = f"the word model cannot be read: {type(e).__name__}: {e}"

    def stop(self, finish=False):
        self.port = None

    def protect(self, threshold):
        """Finds the calls that could have a rare answer, for a group that is sure up to this doubt or a lower one."""
        self.cuts = self._cuts(threshold)
        with open(os.open(os.path.join(self.model, CUTS), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w") as f:
            json.dump([threshold, self.cuts], f)

    def _cuts(self, threshold):
        return [(self.words.labels.index(label), *cut_of(came, least, missed, threshold)) for label, (came, _, least, missed) in self.words.rare.items()]

    def could_be_rare(self, request):
        """Whether the right answer could be a rare one, also when the guess is another. True when nothing is known about the rare ones."""
        words = self.words
        if words is None or words.rare is None:
            return True
        if self.cuts is None:  # protect() did not run yet. All misses count, so it is the most careful cut
            self.cuts = self._cuts(math.inf)
        chances = words.chances(words.vector(features(text_of(request["messages"]))))
        best = max(range(len(chances)), key=chances.__getitem__)
        # After a change of the limit a new trial may pick a wider threshold. The cuts say nothing about calls beyond the old one
        return 1 - chances[best] > self.sure or any(chances[i] >= cut and (i != best or guessed) for i, cut, guessed in self.cuts)

    def rare_says(self):
        """A sentence for each of the three rare answers that it misses most, for a group with keep_rare."""
        rare = self.words and self.words.rare or {}
        worst = sorted(rare, key=lambda label: -rare[label][1] / rare[label][0])[:3]
        return [f"{label}: {rare[label][0]:,} seen, {rare[label][1]:,} missed" +
                (", so calls that look like one stay with the big AI. A few can still slip through." if rare[label][0] >= PROVES else
                 ", so calls that look the least bit like one stay with the big AI. That is too few to promise how many slip through.") for label in worst]

    def ask(self, request, within=None):
        """Returns (answer, doubt, usage) as Local.ask() does. It answers at once, so `within` does not matter."""
        if self.words is None:
            raise LocalError(self.last_line)
        answer, doubt = self.words.answer(text_of(request["messages"]))
        read, written = guess(request["messages"], answer)
        return answer, doubt, dict(prompt_tokens=read, completion_tokens=written, total_tokens=read + written)


def main():
    os.nice(10)  # the app comes first
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # after Ctrl-C promptjit stops it
    pairs = [tuple(json.loads(line)) for line in sys.stdin.buffer]
    for line in lines(Words(pairs), rare_of(pairs) if "rare" in sys.argv[1:] else None):
        print(line)


if __name__ == "__main__":
    main()
