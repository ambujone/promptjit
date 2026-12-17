"""Runs `frugl serve` for one model folder, starts it again when it stops and asks it for answers."""
import http.client
import json
import math
import os
import re
import signal
import subprocess
import threading

WAITING = 4  # calls that may wait for the small model. frugl runs one at a time, so more go to the big model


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
        self.last_line = "starting"
        self.slots = threading.BoundedSemaphore(WAITING)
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
        """With `finish` the calls that it is answering get their answers first. New ones are turned away."""
        for _ in range(WAITING if finish else 0):
            self.slots.acquire(timeout=self.timeout)
        self.stopping.set()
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
            for line in self.process.stdout:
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

    def ask(self, request):
        """Returns (answer, doubt, usage). The doubt is infinite for an empty or cut off answer."""
        port = self.port
        if port is None:
            raise LocalError("the local server is not running")
        if not self.slots.acquire(blocking=False):
            raise LocalError("the local server is busy")
        body = {k: request[k] for k in ("messages", "max_tokens", "max_completion_tokens", "stop") if request.get(k) is not None}
        body.update(temperature=0, logprobs=True, top_logprobs=2)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=self.timeout)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
            response = connection.getresponse()
            reply = json.loads(response.read())
            if response.status != 200:
                raise LocalError(f"the local server answered {response.status}")
            choice = reply["choices"][0]
            tokens = (choice.get("logprobs") or {}).get("content")
            if tokens is None:
                self.last_line = "this frugl gives no token probabilities, use a newer one"
                raise OldFrugl(self.last_line)
            whole = tokens and choice.get("finish_reason") == "stop"
            return choice["message"]["content"] or "", doubt_of(tokens) if whole else math.inf, reply.get("usage")
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError, IndexError) as e:
            raise LocalError(f"the local server failed: {type(e).__name__}") from e
        finally:
            connection.close()
            self.slots.release()
