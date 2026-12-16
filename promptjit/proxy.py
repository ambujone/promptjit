"""The local proxy: answers each call from the big or the small model and compares them in the background."""
import hashlib
import http.client
import json
import math
import random
import socket
import sqlite3
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from . import prompts
from .big import NOT_PASSED, answer_of
from .engine import Group
from .guard import shape
from .local import LocalError

MAX_SHADOW_JOBS = 64  # more shadow calls than this may not wait for the small model. The rest is not compared
MAX_SHAPES = 20
CHAT = "/v1/chat/completions"


def _run(pool, function, *args):
    """Runs a background job. An error in it is printed and does not reach the app."""
    def done(job):
        if not job.cancelled() and job.exception():
            traceback.print_exception(None, job.exception(), job.exception().__traceback__)
    pool.submit(function, *args).add_done_callback(done)


class Settings:
    """What the user set for the groups whose fixed part contains `match`."""

    def __init__(self, name, match, limit, guard, local, check):
        self.name, self.match, self.limit, self.guard, self.local = name, match, limit, guard, local
        self.check = check  # the check as written in the config
        self.model_id = self._model_id()

    def _model_id(self):
        """Names the model together with all that its proof depends on. A new id has to prove itself again."""
        if self.local is None:
            return None
        parts = [self.local.version(), self.check, self.limit]
        if self.check and "python" in self.check:
            with open(self.check["python"]) as f:
                parts.append(f.read())
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


class Entry:
    """One prompt group: the engine's state, the shapes of the big model's answers and the user's settings."""

    def __init__(self, settings, fixed, hot_after, state=None):
        self.settings, self.fixed = settings, fixed
        self.group = Group.load(state["group"]) if state else Group(settings.limit, hot_after)
        self.shapes = state["shapes"] if state else []
        self.group.hot_after, self.group.limit = hot_after, settings.limit
        if self.group.model != settings.model_id:
            self.group.new_model(settings.model_id)

    def state(self):
        for move in self.group.moves:
            if len(move) == 3:  # the engine has no clock
                move.append(time.time())
        return dict(fixed=self.fixed, shapes=self.shapes, group=vars(self.group))


class Proxy:
    def __init__(self, big, store, settings, default, hot_after=50, model="auto", seed=None):
        """settings: a list of Settings. default: the Settings of all other groups."""
        self.big, self.store, self.settings, self.default = big, store, settings, default
        self.hot_after, self.model, self.rng = hot_after, model, random.Random(seed)
        self.lock = threading.Lock()  # guards the entries, the store and the counters below
        self.ungrouped = self.shadow_jobs = 0
        self.shadows, self.checks = ThreadPoolExecutor(1), ThreadPoolExecutor(4)
        self.entries = {}
        for name, state in store.groups().items():
            self.entries[name] = Entry(self._settings(state["fixed"]), state["fixed"], hot_after, state)
            store.save(name, self.entries[name].state())

    def _settings(self, fixed):
        return next((s for s in self.settings if s.match in fixed), self.default)

    def close(self):
        for pool in (self.shadows, self.checks):
            pool.shutdown(wait=True, cancel_futures=True)
        with self.lock:
            self.store.close()

    def chat(self, body, headers, app):
        """Answers one chat call. `app` has answer() and forward()."""
        try:
            request = json.loads(body)
        except ValueError:
            request = None
        if not isinstance(request, dict):
            return app.forward("POST", "/chat/completions", body)  # the big model's API explains what is wrong
        if "model" not in request:
            request["model"] = self.model
            body = json.dumps(request).encode()
        parts = prompts.split(request)
        if parts is None:
            with self.lock:
                self.ungrouped += 1
            return app.forward("POST", "/chat/completions", body)

        fixed, message = parts
        name, key = prompts.group_id(request, fixed), prompts.message_key(message)
        with self.lock:
            entry = self.entries.get(name)
            if entry is None:
                entry = self.entries[name] = Entry(self._settings(fixed), fixed, self.hot_after)
            group, guard, local = entry.group, entry.settings.guard, entry.settings.local
            phase, epoch, shapes = group.arrive(), group.epoch, list(entry.shapes)

        def ask_small():
            small, doubt, usage = local.ask(request)
            return small, doubt if guard.ok(request["messages"], small, shapes) else math.inf, usage

        small = note = None
        if phase == "live":
            try:
                small, doubt, usage = ask_small()
                with self.lock:
                    where = group.live(epoch, doubt, self.rng)
                    if where != "big":
                        call = self.store.call(name, key, "local", local.model, 200, body.decode("utf-8", "replace"), small)
                    self.store.save(name, entry.state())
                if where == "check":
                    _run(self.checks, self._check, name, entry, epoch, key, call, request, headers, small, doubt)
                if where != "big":
                    return app.answer(request, call, small, usage)
                note = "unsure or failed the check"
            except (LocalError, sqlite3.Error) as e:
                note = str(e)

        status, answer, model = app.forward("POST", "/chat/completions", body)
        wrong = None not in (small, answer) and not guard.same(request["messages"], small, answer)
        with self.lock:
            call = self.store.call(name, key, "big", model, status, body.decode("utf-8", "replace"), answer, note)
            if answer is not None:
                if shape(answer) not in entry.shapes and len(entry.shapes) < MAX_SHAPES:
                    entry.shapes.append(shape(answer))
                if small is not None:  # both answers are known, so log them for training and replays
                    self.store.check(call, small, answer, doubt, wrong)
            self.store.save(name, entry.state())
            shadow = phase == "shadow" and answer is not None and self.shadow_jobs < MAX_SHADOW_JOBS
            self.shadow_jobs += shadow
        if shadow:
            _run(self.shadows, self._shadow, name, entry, epoch, key, call, request, answer, ask_small)

    def _shadow(self, name, entry, epoch, key, call, request, answer, ask_small):
        try:
            small, doubt, _ = ask_small()
            wrong = not entry.settings.guard.same(request["messages"], small, answer)
        except LocalError:
            return
        finally:
            with self.lock:
                self.shadow_jobs -= 1
        with self.lock:
            entry.group.shadow(epoch, key, doubt, wrong)
            self.store.check(call, small, answer, doubt, wrong)
            self.store.save(name, entry.state())

    def _check(self, name, entry, epoch, key, call, request, headers, small, doubt):
        answer, _ = self.big.ask(request, headers)
        wrong = answer is not None and not entry.settings.guard.same(request["messages"], small, answer)
        with self.lock:
            if answer is None:
                entry.group.check_failed(epoch)
            else:
                entry.group.check(epoch, key, wrong)
                self.store.check(call, small, answer, doubt, wrong)
            self.store.save(name, entry.state())

    def status(self):
        with self.lock:
            groups = []
            for name, entry in self.entries.items():
                local = entry.settings.local
                groups.append(dict(
                    id=name, name=entry.settings.name or entry.fixed[:80], **entry.group.report(),
                    wrong_means=entry.settings.guard.wrong_means,
                    model=local and local.model,
                    moves=[dict(call=c, phase=p, reason=r, time=t) for c, p, r, t in entry.state()["group"]["moves"]]))
            groups.sort(key=lambda g: -g["calls"])
            servers = {s.local.model: dict(running=s.local.port is not None, last_line=s.local.last_line) for s in self.settings if s.local}
            return dict(time=time.time(), hot_after=self.hot_after, ungrouped_calls=self.ungrouped, local_servers=servers, groups=groups)


class Handler(BaseHTTPRequestHandler):
    """One HTTP request. The server sets `proxy` on a subclass."""
    proxy = None
    protocol_version = "HTTP/1.1"
    timeout = 120

    def log_message(self, *args):
        pass

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def _handle(self, method):
        # A web page in the user's browser must not reach the proxy, since it spends the user's key.
        hosts = [urlsplit(f"//{self.headers.get('Host', '')}").hostname]
        if self.headers.get("Origin"):
            hosts.append(urlsplit(self.headers["Origin"]).hostname)
        if not set(hosts) <= {"127.0.0.1", "localhost", "::1"}:
            return self.error(403, "promptjit answers programs on this computer only")
        length = self.headers.get("Content-Length", "0")
        if self.headers.get("Transfer-Encoding") or not length.isdigit():
            self.close_connection = True
            return self.error(411, "send the request with a Content-Length")
        body = self.rfile.read(int(length)) or None
        path = urlsplit(self.path).path
        try:
            if (method, path) == ("GET", "/status"):
                self.reply(200, self.proxy.status())
            elif (method, path) == ("POST", CHAT):
                self.proxy.chat(body or b"", dict(self.headers), self)
            elif self.path.startswith("/v1/"):
                self.forward(method, self.path[3:], body)
            else:
                self.error(404, f"no such path {path}")
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the app went away

    def reply(self, status, value):
        data = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def error(self, status, message):
        self.reply(status, {"error": {"message": message, "type": "promptjit_error", "code": status}})

    def forward(self, method, path, body):
        """Passes the request to the big model and its reply back unchanged. Returns (status, answer, model)."""
        try:
            reply = self.proxy.big.open(method, path, body, dict(self.headers))
        except socket.timeout:
            return self.error(504, "the big model did not answer in time") or (504, None, None)
        except (OSError, http.client.HTTPException) as e:
            return self.error(502, f"the big model cannot be reached: {type(e).__name__}") or (502, None, None)
        stream = "text/event-stream" in reply.headers.get("Content-Type", "")
        try:
            try:
                data = b"" if stream else reply.read()
            except (OSError, http.client.HTTPException):
                return self.error(502, "the big model's reply broke off") or (502, None, None)
            self.send_response(reply.status)
            for name, value in reply.headers.items():
                if name.lower() not in NOT_PASSED | {"date", "server"}:
                    self.send_header(name, value)
            if stream:
                # The end of the stream is the end of the connection.
                self.send_header("Connection", "close")
                self.close_connection = True
            else:
                self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            while stream:
                try:
                    part = reply.read1(65536)
                except (OSError, http.client.HTTPException):
                    break  # the app sees a stream without its end, as it would without promptjit
                if not part:
                    break
                self.wfile.write(part)
                data += part
        finally:
            reply.connection.close()
        answer, model = answer_of(data, stream) if reply.status == 200 else (None, None)
        return reply.status, answer, model

    def answer(self, request, call, text, usage):
        """Sends a local answer in the form the app asked for."""
        model = "promptjit/" + (request.get("model") or "")
        head = dict(id=f"promptjit-{call}", created=int(time.time()), model=model)
        if not request.get("stream"):
            choice = dict(index=0, message=dict(role="assistant", content=text), finish_reason="stop")
            return self.reply(200, dict(head, object="chat.completion", choices=[choice], usage=usage))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.end_headers()
        chunks = [dict(choices=[dict(index=0, delta=dict(role="assistant", content=text), finish_reason=None)]),
                  dict(choices=[dict(index=0, delta={}, finish_reason="stop")])]
        if (request.get("stream_options") or {}).get("include_usage"):
            chunks.append(dict(choices=[], usage=usage))
        for chunk in chunks:
            self.wfile.write(b"data: " + json.dumps(dict(head, object="chat.completion.chunk", **chunk)).encode() + b"\n\n")
        self.wfile.write(b"data: [DONE]\n\n")


def serve(proxy, port):
    """An HTTP server on 127.0.0.1, not started yet. Port 0 picks a free one."""
    class Server(ThreadingHTTPServer):
        daemon_threads = True
        request_queue_size = 128
    return Server(("127.0.0.1", port), type("BoundHandler", (Handler,), {"proxy": proxy}))
