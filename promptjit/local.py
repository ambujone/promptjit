"""Runs `frugl serve` for one model folder, starts it again when it stops and asks it for answers."""
import collections
import contextlib
import http.client
import json
import math
import os
import re
import signal
import statistics
import subprocess
import threading
import time

TIMES = 20  # the last answers whose median is the usual time of a model
SAID = 200  # the most characters of an error that a call keeps as its note


class LocalError(Exception):
    pass


class OldFrugl(LocalError):
    pass


def doubt_of(tokens):
    """About the chance that the model would have written another answer, from the tokens' log probabilities."""
    total = 0.0
    for token in tokens:
        others = [t["logprob"] for t in token.get("top_logprobs", [])]
        # The runner-up still says something when the logprob of the pick rounds to 0.
        total += max(-token["logprob"], math.exp(min(others)) if len(others) > 1 else 0.0)
    return total


def said(data):
    """The message of an error that frugl serve sent in OpenAI's shape, or None."""
    try:
        message = json.loads(data)["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return None
    return message if isinstance(message, str) and message.strip() else None


def cause(why, detail):
    """The text of a LocalError: why it failed and, cut to SAID characters, what the server or the error said."""
    return f"{why}: {detail[:SAID]}" if detail else why


def write_pid(path, pid, command):
    with open(path, "w") as f:
        f.write(f"{pid}\n{' '.join(command)}")


def stop_leftovers(state_dir):
    """A crash of promptjit can leave its frugl processes running. Stop them, if the pids are still theirs."""
    for name in os.listdir(state_dir):
        if not re.fullmatch(r"frugl-.*\.pid", name):
            continue
        path = os.path.join(state_dir, name)
        with open(path) as f:
            pid, _, command = f.read().partition("\n")
        running = subprocess.run(["ps", "-ww", "-o", "command=", "-p", pid], capture_output=True, text=True).stdout
        if command and running.strip().endswith(command):
            try:
                os.kill(int(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        os.unlink(path)


class Local:
    def __init__(self, frugl, model, args, state_dir, timeout, hide_env):
        self.model, self.timeout = os.path.realpath(os.path.expanduser(model)), timeout
        self.command = [os.path.expanduser(frugl), "serve", self.model, "--port", "0", *args]
        self.env = {k: v for k, v in os.environ.items() if k not in hide_env}
        self.pid_file = os.path.join(state_dir, "frugl-" + re.sub(r"\W+", "-", self.model).strip("-")[-80:] + ".pid")
        self.port = self.process = None
        self.last_line, self.old = "starting", False  # old: it gave an answer without token probabilities
        self.line = collections.deque()  # the calls that wait for the server or that it answers. frugl runs one at a time
        self.turn = threading.Condition()
        self.times = collections.deque(maxlen=TIMES)  # the seconds of its last answers
        self.closed = False
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._supervise, daemon=True)

    def version(self):
        """Changes when the files of the model change, so that a retrained model counts as new."""
        files = sorted(f for f in os.listdir(self.model) if f.endswith(".safetensors"))
        stats = [os.stat(os.path.join(self.model, f)) for f in files]
        return [self.model] + [[f, s.st_size, s.st_mtime_ns] for f, s in zip(files, stats)]

    def start(self):
        self.thread.start()

    def stop(self, finish=False):
        """With `finish` the calls that wait for it or that it is answering get their answers first. New ones are turned away."""
        with self.turn:
            self.closed = True
            if finish:
                self.turn.wait_for(lambda: not self.line, self.timeout)
            self.stopping.set()
            self.turn.notify_all()
        if self.process:
            self.process.terminate()
        self.thread.join(10)

    def _supervise(self):
        wait = 1
        while not self.stopping.is_set():
            try:
                self.process = subprocess.Popen(self.command, env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                                stderr=subprocess.STDOUT, text=True, errors="replace")
            except OSError as e:
                self.last_line = str(e)
                self.stopping.wait(60)
                continue
            if self.stopping.is_set():  # stop() ran while the process started
                self.process.terminate()
            write_pid(self.pid_file, self.process.pid, self.command)
            self.old = False  # the user may have put a newer one in its place
            for line in self.process.stdout:
                if not self.old:  # its line for each request must not hide the reason
                    self.last_line = line.strip() or self.last_line
                ready = re.search(r"^serving .* at http://127\.0\.0\.1:(\d+)/v1", line)
                if ready:
                    self.port, wait = int(ready.group(1)), 1
            self.port = None
            self.process.wait()
            self.process.stdout.close()
            os.unlink(self.pid_file)
            self.stopping.wait(wait)
            wait = min(60, wait * 2)

    @contextlib.contextmanager
    def _turn(self, within):
        """Waits in line until the server is free. A call that would get its answer after `within` seconds is turned away."""
        me = object()
        with self.turn:
            usual = statistics.median(self.times) if self.times else 0.0
            wait = None if within is None else within - usual
            if self.closed or self.line and wait is not None and len(self.line) * usual > wait:
                raise LocalError("the local server is busy")
            self.line.append(me)
            self.turn.wait_for(lambda: self.line[0] is me or self.stopping.is_set(), wait)
            if self.line[0] is not me or self.stopping.is_set():
                self.line.remove(me)
                self.turn.notify_all()
                raise LocalError("the local server is busy")
        try:
            yield
        finally:
            with self.turn:
                self.line.popleft()
                self.turn.notify_all()

    def ask(self, request, within=None):
        """Returns (answer, doubt, usage). The doubt is infinite for an empty or cut off answer.

        within: the seconds in which the answer must come, such as the big model's usual time. None waits as long as it takes.
        A call that finds no other one waiting always gets its turn.
        """
        with self._turn(within):
            started = time.monotonic()
            answer = self._ask(request)
            with self.turn:
                self.times.append(time.monotonic() - started)
            return answer

    def _ask(self, request):
        port = self.port
        if port is None:
            raise LocalError("the local server is not running")
        body = {k: request[k] for k in ("messages", "max_tokens", "max_completion_tokens", "stop") if request.get(k) is not None}
        body.update(temperature=0, logprobs=True, top_logprobs=2)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=self.timeout)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            data = response.read()
            if response.status != 200:
                raise LocalError(cause(f"the local server answered {response.status}", said(data)))
            reply = json.loads(data)
            choice = reply["choices"][0]
            tokens = (choice.get("logprobs") or {}).get("content")
            if tokens is None:
                if not self.old:
                    self.old, self.last_line = True, "this frugl gives no token probabilities, use a newer one"
                    print(f"promptjit: the small model in {self.model} cannot answer: {self.last_line}", flush=True)
                raise OldFrugl("this frugl gives no token probabilities, use a newer one")
            whole = tokens and choice.get("finish_reason") == "stop"
            return choice["message"]["content"] or "", doubt_of(tokens) if whole else math.inf, reply.get("usage")
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, IndexError) as e:
            raise LocalError(cause(f"the local server failed: {type(e).__name__}", str(e))) from e
        finally:
            connection.close()
