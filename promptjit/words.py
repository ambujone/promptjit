"""The first small model of a group: a word model in plain Python. It needs no GPU, no download and no frugl.

It knows the short answers that the big model gave and the words that came with each of them, so it fits prompts that sort messages.
It goes through the same trial and the same checks as a model that frugl trained.
"""
import array
import collections
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

from .forecast import LABELS, MOST, REPEATS, Words, answers_needed
from .guard import label, shape
from .local import LocalError
from .savings import guess
from .train import TrainError

FILE = "words.jsonl"  # in the folder of the model: the answers and then one line for each word
LONGEST = 600         # seconds that a training may take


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


def lines(words):
    """The model as lines of JSON."""
    yield json.dumps([words.labels, [round(w, 4) for w in words.start]])
    for word, rarity in words.rarity.items():
        yield json.dumps([word, round(rarity, 4), [round(w, 4) for w in words.weights[word]]])


def read(folder):
    words = Words.__new__(Words)
    with open(os.path.join(folder, FILE), encoding="utf-8") as f:
        words.labels, words.start = json.loads(next(f))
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

    def train(self, chats, name, report):
        """As Trainer.train(). The texts go to the other process through a pipe, so no copy of them gets on the disk."""
        chats = chats[-MOST:]
        pairs = pairs_of(chats)
        data = "".join(json.dumps(pair) + "\n" for pair in pairs).encode()
        report(state="training", examples=len(pairs))
        package = os.path.dirname(os.path.abspath(__file__))
        self.process = subprocess.Popen([sys.executable, "-m", "promptjit.words"], cwd=os.path.dirname(package), env=self.env,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if self.stopping.is_set():  # stop() ran while the process started
            self.process.terminate()
        try:
            model = self.process.communicate(data, LONGEST)[0]
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.communicate()
            raise TrainError(f"the word model was not ready after {LONGEST // 60} minutes") from None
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
            self.words = read(self.model)
            self.port, self.last_line = 0, "a word model that needs no server"
        except Exception as e:
            self.last_line = f"the word model cannot be read: {type(e).__name__}: {e}"

    def stop(self, finish=False):
        self.port = None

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
    for line in lines(Words([json.loads(line) for line in sys.stdin.buffer])):
        print(line)


if __name__ == "__main__":
    main()
