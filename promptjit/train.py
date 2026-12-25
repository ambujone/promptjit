"""Trains a small model with frugl on the logged answers of one group and writes it to a new folder."""
import array
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

from .engine import PICK
from .local import write_pid

LATEST = 2 * PICK      # every other one of this many new messages is held out
MOST_HELD = 400        # held out at most when a word model learns from many imported messages
AFTER = 2000           # separate messages that start the first training by themselves
MAX_ROWS = 10000       # train on the latest messages when there are more
BATCH, ACCUMULATE, EPOCHS = 4, 8, 3  # rows at once, batches for each step, rounds over all rows
LONGEST = 0.99         # share of rows that must fit in the context. The longer ones are left out
END = "<|endoftext|>"  # one token for Qwen's tokenizer


class TrainError(Exception):
    pass


def held_of(imported):
    """How many messages to hold out for a word model that learns from this many imported ones.

    150 pick a threshold that is often too wide by luck, so the trial takes long or fails. Old answers are there at once and can spare more.
    """
    return max(LATEST // 2, min(MOST_HELD, imported // 10))


def split(rows, what="separate messages", held=LATEST // 2):
    """rows: (key, request, answer) with the oldest first. Returns (rows to train on, held-out rows).

    The held-out messages are every other one of the latest ones that were new when they came in, 150 of 300 if `held` says no more.
    So they are like the calls that the model will see. All near-identical copies of a message go to the same side.
    """
    rows = list({json.dumps(r["messages"]): (k, r, a) for k, r, a in rows}.values())  # the latest answer to the same text
    keys = list(dict.fromkeys(k for k, _, _ in rows))
    if len(keys) < LATEST:
        raise TrainError(f"{len(keys)} {what} with a usable answer are too few, {LATEST} are needed")
    held_out = set(keys[-2 * held::2])
    return [r for r in rows if r[0] not in held_out][-MAX_ROWS:], [r for r in rows if r[0] in held_out]


def recipe(program, steps):
    """Changes the program that `frugl new --lora --chat` wrote to the settings that worked for Qwen3-0.6B.

    32 rows for each step, a warmup of 3% and then a cosine down to 0.
    """
    warm = max(1, round(0.03 * steps))
    rate = f"lr * where(t < {warm}, t / {warm}, 0.5 + 0.5 * cos(3.14159265 * (t - {warm}) / {max(1, steps - warm)}))"
    for old, new in (("b2: f32 = 0.95", "b2: f32 = 0.999"),
                     ("step(p, g, t) {\n", f"step(p, g, t) {{\n    let rate = {rate};\n"),
                     ("p = p - lr *", "p = p - rate *"),
                     ("lr = 1e-3", "lr = 2e-4"),
                     ("steps     200;", f"steps     {steps};\n  accumulate {ACCUMULATE};\n  clip_grad_norm 1.0;"),
                     (',\n            val   = tokens("val.jsonl", B, T);', ";"),
                     ("  eval      every 50 on val batches 10;\n", "")):
        if program.count(old) != 1:
            raise TrainError(f"this frugl writes another kind of program, it has no single {old.strip()!r}")
        program = program.replace(old, new)
    return program


def with_budget(args):
    """frugl's train arguments with a budget of half the memory on the GPU of a Mac, unless they give one.

    Without a budget frugl plans the step of long prompts for more memory than Metal gives and stops at step 0.
    """
    if "metal" not in args or "--budget" in args:
        return args
    memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return [*args, "--budget", f"{memory // 2 ** 31}GiB"]


def clean(state_dir):
    """Removes what a training leaves behind, also after a crash. The checkpoint alone is twice the model's size."""
    for folder in [os.path.join(state_dir, "training")] + glob.glob(os.path.join(glob.escape(state_dir), "models", "*.part")):
        shutil.rmtree(folder, ignore_errors=True)


class Trainer:
    """Runs one training at a time. Every model gets a folder of its own in state_dir/models."""

    def __init__(self, frugl, base, args, state_dir, hide_env):
        self.frugl, self.base, self.args = os.path.expanduser(frugl), base, with_budget(args)
        self.env = {k: v for k, v in os.environ.items() if k not in hide_env}
        self.work, self.models = os.path.join(state_dir, "training"), os.path.join(state_dir, "models")
        self.state_dir, self.pid_file = state_dir, os.path.join(state_dir, "frugl-training.pid")
        self.process = None
        self.stopping = threading.Event()

    def stop(self):
        self.stopping.set()
        if self.process:
            self.process.terminate()

    def _frugl(self, *args, on_line=None):
        """Runs frugl in the work folder and returns what it printed."""
        command, lines = [self.frugl, *args], []
        self.process = subprocess.Popen(command, cwd=self.work, env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, errors="replace")
        write_pid(self.pid_file, self.process.pid, command)
        if sys.platform == "darwin":  # an idle Mac must not go to sleep in the middle
            subprocess.Popen(["caffeinate", "-i", "-w", str(self.process.pid)])
        if self.stopping.is_set():  # stop() ran while the process started
            self.process.terminate()
        with self.process.stdout as out:
            for line in out:
                lines.append(line.rstrip())
                if on_line:
                    on_line(line)
        code = self.process.wait()
        os.unlink(self.pid_file)
        if self.stopping.is_set():
            raise TrainError("promptjit stopped")
        if code:
            raise TrainError(f"frugl {args[0]} failed: {' '.join(lines[-3:]) or f'exit code {code}'}")
        return lines

    def _lengths(self, chats):
        """The tokens of each conversation in Qwen's chat format."""
        with open(os.path.join(self.work, "lengths.txt"), "w") as f:
            for chat in chats:
                text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat)
                f.write(text.replace(END, "") + "<think>\n\n</think>\n\n" + END)
        self._frugl("encode", "lengths.txt", "--tokenizer", "tokenizer.json", "-o", "lengths.bin")
        with open(os.path.join(self.work, "lengths.bin"), "rb") as f:
            head, tokens = f.read(1024), array.array("I")
            tokens.frombytes(f.read())
        ends = [i for i, t in enumerate(tokens) if t == tokens[0]]  # the file starts with the END token
        if head[4:8] != b"\x07\0\0\0" or len(ends) != len(chats) + 1:
            raise TrainError("the tokens cannot be counted, is the base model a Qwen3?")
        return [b - a - 1 for a, b in zip(ends, ends[1:])]

    def train(self, chats, name, report):
        """chats: conversations that end with the answer to learn.

        Returns the folder of the new model with the base model, the examples it trained on, those that were too long and the
        SHA-256 of the training set.
        """
        try:
            return self._train(chats, name, report)
        finally:
            clean(self.state_dir)

    def _train(self, chats, name, report):
        os.makedirs(self.work)
        os.makedirs(self.models, exist_ok=True)
        weights = 0
        for file in [f for f in os.listdir(self.base) if f.endswith((".json", ".safetensors", ".jinja"))]:
            os.symlink(os.path.join(self.base, file), os.path.join(self.work, file))
            weights += os.path.getsize(os.path.join(self.base, file))
        if shutil.disk_usage(self.work).free < 4 * weights:  # the checkpoint and the new model
            raise TrainError(f"training needs {4 * weights / 1e9:.0f} GB of free disk space")

        lengths = self._lengths(chats)
        longest = sorted(lengths)[int(LONGEST * (len(lengths) - 1))]
        context = max(32, -(-longest // 16) * 16)
        given, chats = len(chats), [chat for chat, n in zip(chats, lengths) if n <= context]
        data = "".join(json.dumps({"messages": chat}) + "\n" for chat in chats)
        with open(os.path.join(self.work, "train.jsonl"), "w") as f:
            f.write(data)
        steps = max(1, round(EPOCHS * len(chats) / (BATCH * ACCUMULATE)))
        self._frugl("new", "config.json", "--lora", "16", "--chat", "--batch", str(BATCH), "--context", str(context), "-o", "new.frugl")
        with open(os.path.join(self.work, "new.frugl")) as f, open(os.path.join(self.work, "train.frugl"), "w") as out:
            out.write(recipe(f.read(), steps))

        started = time.time()
        report(state="training", examples=len(chats), context=context, steps=steps, step=0)

        def on_line(line):
            found = re.match(r"\s*(\d+)  (\d+\.\d+)\s*$", line)
            if found:
                step = int(found.group(1))
                report(step=step, loss=float(found.group(2)), seconds_left=round((time.time() - started) * (steps - step) / step))
        self._frugl("train", "train.frugl", *self.args, "--tokenizer", "tokenizer.json", "--sample", "0", "--save", "trained.ck", on_line=on_line)

        folder = os.path.join(self.models, f"{name}-{time.strftime('%Y%m%d-%H%M%S')}")
        os.mkdir(folder + ".part")
        self._frugl("export", "train.frugl", "--load", "trained.ck", "--merge-lora", "-o", os.path.join(folder + ".part", "model.safetensors"))
        os.rename(folder + ".part", folder)
        return dict(folder=folder, base=self.base, examples=len(chats), left_out=given - len(chats),
                    data_sha256=hashlib.sha256(data.encode()).hexdigest())
