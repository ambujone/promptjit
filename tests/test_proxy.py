"""The whole proxy over real sockets, with a made-up big model and tests/fake_frugl.py as the local server."""
import contextlib
import hashlib
import http.client
import http.server
import io
import json
import os
import shutil
import signal
import socket
import sqlite3
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from promptjit import demo
from promptjit.audit import verify
from promptjit.__main__ import build, no_frugl, on_gpu, warnings_of, words_only
from promptjit.big import Big, answer_of
from promptjit.engine import FIRST
from promptjit.guard import Guard
from promptjit.proxy import Entry, Handler, LocalServer, Proxy, Settings, serve

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "secret-key-123"
SYSTEM = "Sort the message."
EMAIL, PHONE, CARD, IBAN = "jo@example.com", "+1 555 123 4567", "4111 1111 1111 1111", "DE89 3704 0044 0532 0130 00"


class BigHandler(http.server.BaseHTTPRequestHandler):
    """Answers with the first word of the message. Other words choose what goes wrong.

    With a `cost` on the server it acts as OpenRouter does: every reply has the usage with its cost, streams too.
    """
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, status, data, **headers):
        self.send_response(status)
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.send(200, b'{"object": "list", "data": [{"id": "big-1"}]}', Content_Type="application/json")

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.seen.append((self.path, dict(self.headers), body))
        request = json.loads(body)
        text = (request.get("messages") or request["input"])[-1]["content"]
        text = text if isinstance(text, str) else text[0]["text"]
        if "limited" in text:
            return self.send(429, b'{"error": {"message": "slow down"}}', Content_Type="application/json", Retry_After="7", X_Trace="t1")
        if "quota" in text:
            return self.send(402, b'{"error": {"message": "plan used up"}}', Content_Type="application/json", Retry_After="11", X_Trace="t2")
        if "bad key" in text or "no model" in text:
            return self.send(401 if "bad key" in text else 404, b'{"error": {"message": "refused"}}', Content_Type="application/json")
        if "hang" in text:
            time.sleep(2)
        if "forever" in text:
            time.sleep(30)
        if "slow" in text:
            time.sleep(0.3)
        answer = text.split()[0]
        content = f"<think>hmm {answer}" if "unfinished" in text else f"<think>hmm secret</think>{answer}" if "think" in text else \
            f"{answer} extra" if "aloud" in text else answer
        model = next((name for name in ("big-2", "big-3") if name in text), "big-1")
        cost = dict(cost=self.server.cost, is_byok=False, cost_details=dict(upstream_inference_cost=None)) if self.server.cost else {}
        if not request.get("stream"):
            reply = dict(id="b1", object="chat.completion", model=model, extra={"kept": 1}, usage=dict(prompt_tokens=7, completion_tokens=1, **cost),
                         choices=[dict(index=0, message=dict(role="assistant", content=content),
                                       finish_reason="length" if "cut" in text else "stop")])
            return self.send(200, json.dumps(reply).encode(), Content_Type="application/json")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        parts = [dict(delta=dict(content=c), index=0, finish_reason=None) for c in content] + [dict(delta={}, index=0, finish_reason="stop")]
        chunks = [dict(model=model, choices=[part]) for part in parts]
        if (request.get("stream_options") or {}).get("include_usage") or cost:
            chunks.append(dict(model=model, choices=[], usage=dict(prompt_tokens=9, completion_tokens=len(content), **cost)))
        for i, chunk in enumerate(chunks):
            if "cut" in text and i == 2:
                self.close_connection = True
                return
            data = b"data: " + json.dumps(chunk).encode() + b"\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
            if "gradual" in text:
                time.sleep(0.2)
        self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")


class ProxyTest(unittest.TestCase):
    def setUp(self):
        self.big = LocalServer(("127.0.0.1", 0), BigHandler)
        self.big.daemon_threads = True
        self.big.socket.listen(128)  # by default only 5 calls may wait and a busy computer turns the rest away
        self.big.seen, self.big.cost = [], None
        threading.Thread(target=self.big.serve_forever, args=(0.01,), daemon=True).start()  # shutdown() waits this long
        self.folder = tempfile.TemporaryDirectory()
        self.model = os.path.join(os.path.realpath(self.folder.name), "model")
        os.mkdir(self.model)
        self.write_model("1")
        self.process = None
        self.key = None  # the team key that each request carries

    def tearDown(self):
        if self.process:
            self.stop()
        self.big.shutdown()
        self.big.server_close()
        self.folder.cleanup()

    # The program under test runs as its own process, as it does for a user

    def write_model(self, data):
        with open(os.path.join(self.model, "model.safetensors"), "w") as f:
            f.write(data)

    def write_config(self, **more):
        config = dict(port=0, state_dir="state", hot_after=5, local_timeout=1, frugl=os.path.join(HERE, "fake_frugl.py"), frugl_args=[],
                      big_model=dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=1),
                      groups=[dict(name="sorting", match="Sort the", model="model")])
        path = os.path.join(self.folder.name, "config.json")
        with open(path, "w") as f:
            json.dump(dict(config, **more), f)
        return path

    def start(self, wait=True, args=(), **more):
        """args: the options after the config."""
        path = self.write_config(**more)
        self.process = subprocess.Popen([sys.executable, "-m", "promptjit", path, *args], cwd=os.path.dirname(HERE), stdout=subprocess.PIPE,
                                        env=dict(os.environ, BIG_KEY=KEY), text=True)
        line = self.process.stdout.readline()
        self.port = int(line.split("/v1")[0].rsplit(":", 1)[1])
        self.assertIn(f"dashboard at http://127.0.0.1:{self.port}, Ctrl-C", line)
        if wait:
            self.wait(self.small_runs)

    def raw(self, data):
        """Everything that comes back for these bytes until promptjit closes the connection."""
        with socket.create_connection(("127.0.0.1", self.port), 3) as s:
            s.sendall(data)
            return b"".join(iter(lambda: s.recv(65536), b""))

    def small_runs(self):
        return all(s["running"] for s in self.status()["local_servers"].values())

    def stop(self, how=signal.SIGTERM):
        self.process.send_signal(how)
        self.process.wait(15)
        self.process.stdout.close()
        self.process = None

    def wait(self, true, seconds=15):
        end = time.time() + seconds
        while not true():
            if time.time() > end:
                self.fail(f"waited too long, local servers: {self.status()['local_servers']}")
            time.sleep(0.005)

    def http(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            sent = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.key}"} if self.key else {})}
            connection.request(method, path, body, dict(sent, **(headers or {})))
            reply = connection.getresponse()
            return reply.status, dict(reply.headers), reply.read()
        finally:
            connection.close()

    def ask(self, text, **more):
        request = dict(model="auto", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)], **more)
        return self.http("POST", "/v1/chat/completions", json.dumps(request))

    def answer(self, text):
        """(answer, True if the small model gave it)"""
        status, _, body = self.ask(text)
        self.assertEqual(status, 200, body)
        reply = json.loads(body)
        return reply["choices"][0]["message"]["content"], reply["model"].startswith("promptjit/")

    def status(self):
        return json.loads(self.http("GET", "/status")[2])

    def cli(self, *args):
        """Runs a command of promptjit with the config of the one that runs."""
        config = os.path.join(self.folder.name, "config.json")
        with open(config) as f:
            saved = json.load(f)
        with open(config, "w") as f:
            json.dump(dict(saved, port=self.port), f)
        return subprocess.run([sys.executable, "-m", "promptjit", config, *args], cwd=os.path.dirname(HERE), capture_output=True, text=True)

    def audit(self):
        with open(os.path.join(self.folder.name, "state", "audit.jsonl")) as f:
            return [json.loads(line) for line in f]

    def files(self):
        """The bytes of every file that promptjit wrote and of all that the small model got."""
        state = os.path.join(self.folder.name, "state")
        names = [os.path.join(root, f) for root, _, files in os.walk(state) for f in files] + [os.path.join(self.model, "seen.txt")]
        found = {}
        for name in names:
            with open(name, "rb") as f:
                found[name] = f.read()
        return found

    def history(self):
        return json.loads(self.http("GET", "/history")[2])

    def group(self):
        return self.status()["groups"][0]

    def word(self, i):
        """A separate message for each number. Digits do not count, so it uses the letters k to t.

        No word that fake_frugl.py or BigHandler looks for can be spelled with them.
        """
        return "".join(chr(107 + int(c)) for c in str(i)) + " please"

    def take_over(self, message=None):
        """Sends calls until the small model takes over. Returns the number of calls."""
        message = message or self.word
        for i in range(1, 2000):
            text, small = self.answer(message(i))
            self.assertEqual(text, message(i).split()[0])
            if small:
                return i
            if i % 20 == 0:  # give the shadow calls a moment to catch up
                before, end = self.group()["shadow_progress"], time.time() + 0.2
                while (g := self.group())["phase"] == "shadow" and g["shadow_progress"]["calls"] % 5 and \
                        g["shadow_progress"] == before and time.time() < end:
                    time.sleep(0.005)
        self.fail(f"no takeover: {self.status()}")


class Passing(ProxyTest):
    def test_what_a_crash_left_of_a_training_goes_also_without_train(self):
        left = os.path.join(self.folder.name, "state", "training")
        os.makedirs(left)
        self.start()
        self.assertFalse(os.path.exists(left))

    def test_a_request_with_an_unclear_end_is_refused_and_not_read_as_two(self):
        self.start()
        second = b"GET /status HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        length = b"Content-Length: %d\r\n" % len(second)
        for lines in (b"no colon\r\n" + length, length.replace(b":", b" :"), b"Content-Length: 0\r\n" + length):
            with self.subTest(lines):
                found = self.raw(b"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\n" + lines + b"\r\n" + second)
                self.assertEqual((found.count(b"HTTP/1.1 "), found[:12]), (1, b"HTTP/1.1 411"))
        self.assertEqual(self.big.seen, [])
        body = json.dumps(dict(messages=[dict(role="user", content="a file")]))  # Python finds fault with the headers of an upload too
        self.assertEqual(self.http("POST", "/v1/files", body, {"Content-Type": "multipart/form-data; boundary=x"})[0], 200)

    def test_request_and_reply_are_unchanged(self):
        self.start()
        body = b'{"model":"auto",  "messages":[{"role":"system","content":"Other"},{"role":"user","content":"hi"}],"new_field":{"x":[1]}}'
        status, _, reply = self.http("POST", "/v1/chat/completions", body, {"Authorization": "Bearer app-key"})
        path, headers, sent = self.big.seen[0]
        self.assertEqual((status, path, sent), (200, "/inference/v1/chat/completions", body))
        self.assertEqual(headers["Authorization"], f"Bearer {KEY}")
        self.assertEqual(json.loads(reply)["extra"], {"kept": 1})

    def test_json_that_nests_too_deep_is_passed_on(self):
        self.start()
        for deep in (400, 700, 960, 1500, 5000):  # how much Python can read depends on its version
            body = b'{"model": "auto", "messages": [{"role": "system", "content": "Other"}, {"role": "user", "content": "hi"}], "metadata": %s}' % (
                b"[" * deep + b"]" * deep)
            for path in ("/v1/chat/completions", "/v1/messages"):
                with self.subTest(deep, path=path):
                    self.http("POST", path, body)
                    self.assertEqual(self.big.seen[-1][2], body)
                    self.big.seen.clear()

    def test_the_key_of_the_app_never_reaches_the_big_model(self):
        self.start()
        self.http("POST", "/v1/messages", b"{}", {"X-Api-Key": "app-key", "Api-Key": "app-key", "Authorization": "Bearer app-key"})
        headers = {k.lower(): v for k, v in self.big.seen[-1][1].items()}
        self.assertEqual((headers["x-api-key"], headers["api-key"], headers["authorization"]), (KEY, KEY, f"Bearer {KEY}"))

    def test_errors_keep_their_status_body_and_headers(self):
        self.start()
        for more in ({}, {"stream": True}):
            status, headers, body = self.ask("x limited", **more)
            self.assertEqual((status, headers["Retry-After"], headers["X-Trace"]), (429, "7", "t1"))
            self.assertEqual(body, b'{"error": {"message": "slow down"}}')

    def test_a_timeout_and_a_dead_big_model(self):
        self.start()
        self.assertEqual(self.ask("x hang")[0], 504)
        self.big.shutdown()
        self.big.server_close()
        status, _, body = self.ask("x")
        self.assertEqual(status, 502)
        self.assertIn("cannot be reached", json.loads(body)["error"]["message"])

    def test_a_stream_arrives_piece_by_piece(self):
        self.start()
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        request = dict(model="auto", stream=True, messages=[dict(role="system", content=SYSTEM), dict(role="user", content="abc gradual")])
        connection.request("POST", "/v1/chat/completions", json.dumps(request))
        reply = connection.getresponse()
        started = time.time()
        reply.readline()
        self.assertLess(time.time() - started, 0.3)
        rest = reply.read()
        self.assertGreater(time.time() - started, 0.4)
        self.assertTrue(rest.endswith(b"data: [DONE]\n\n"))
        connection.close()

    def test_a_stream_for_a_front_proxy_that_speaks_http_1_0(self):
        self.start()
        body = json.dumps(dict(stream=True, messages=[dict(role="system", content=SYSTEM), dict(role="user", content="abc")])).encode()
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as s:
            s.sendall(b"POST /v1/chat/completions HTTP/1.0\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            head, _, rest = s.makefile("rb").read().partition(b"\r\n\r\n")
        self.assertNotIn(b"chunked", head)
        self.assertTrue(rest.startswith(b"data: ") and rest.endswith(b"data: [DONE]\n\n"), rest)

    def test_a_stop_lets_the_running_calls_end(self):
        for how in (signal.SIGTERM, signal.SIGINT):
            self.start()
            got = []
            calls = [threading.Thread(target=lambda text: got.append(self.ask(text, stream=True)[2]), args=[text])
                     for text in ("abcdefgh gradual", "ijklmnop gradual")]
            before = len(self.big.seen)
            for call in calls:
                call.start()
            self.wait(lambda: len(self.big.seen) == before + 2)
            self.process.send_signal(how)
            for call in calls:
                call.join()
            printed = self.process.communicate(timeout=5)[0]
            self.process = None
            self.assertEqual([part.endswith(b"data: [DONE]\n\n") for part in got], [True, True])
            self.assertIn("2 running calls may end in the next 8 seconds", printed)
        self.start()
        self.assertEqual(self.group()["calls"], 4)

    def test_new_calls_wait_in_the_queue_at_a_stop_and_cost_nothing(self):
        self.start(big_model=dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=9))
        idle = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        idle.request("GET", "/healthz")
        idle.getresponse().read()
        with ThreadPoolExecutor(2) as pool:
            running = pool.submit(self.ask, "hang")
            self.wait(lambda: self.big.seen)
            self.process.terminate()
            self.assertTrue(any("1 running call may end" in line for line in self.process.stdout))
            late = pool.submit(self.ask, "late")
            idle.request("POST", "/v1/chat/completions", json.dumps(dict(model="auto", messages=[dict(role="user", content="open")])))
            reply = idle.getresponse()  # a connection that is open already still works and then closes
            self.assertEqual((reply.status, reply.headers["Connection"], json.loads(reply.read())["model"]), (200, "close", "big-1"))
            idle.close()
            self.assertEqual([running.result()[0], running.result()[1]["Connection"]], [200, "close"])
            self.assertIsInstance(late.exception(), (ConnectionError, http.client.HTTPException))
        self.assertEqual((self.process.wait(5), len(self.big.seen)), (0, 2))
        self.process.stdout.close()
        self.process = None

    def test_a_second_ctrl_c_does_not_wait_for_the_running_calls(self):
        self.start()
        call = threading.Thread(target=lambda: self.assertRaises(http.client.IncompleteRead, self.ask, "a" * 40 + " gradual", stream=True))
        call.start()
        self.wait(lambda: self.big.seen)
        self.process.send_signal(signal.SIGINT)
        self.assertTrue(any("1 running call may end" in line for line in self.process.stdout))
        started = time.time()
        self.stop(signal.SIGINT)
        self.assertLess(time.time() - started, 3)
        call.join()

    def test_a_stop_does_not_wait_longer_for_a_check_that_never_ends(self):
        self.start(big_model=dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=60))
        self.take_over()
        while not any(b"next forever" in body for _, _, body in list(self.big.seen)):
            self.assertEqual(self.answer("next forever"), ("next", True))
        started = time.time()
        self.stop()
        self.assertLess(time.time() - started, 10)  # then Docker kills it

    def test_an_app_that_leaves_after_the_last_event_got_its_answer(self):
        events = b'data: {"model": "m", "choices": [{"delta": {"content": "ab"}, "finish_reason": "stop"}]}\n\ndata: [DONE]\n\n'
        parts, sent = [events, b""], []

        def write(data):
            if data == b"0\r\n\r\n":
                raise BrokenPipeError
            sent.append(data)
        reply = mock.Mock(status=200, headers={"Content-Type": "text/event-stream"}, read1=lambda size: parts.pop(0), usage=None)
        app = mock.Mock(headers={}, request_version="HTTP/1.1")
        app.proxy.big.open.return_value, app.wfile.write = reply, write
        noted = mock.Mock()
        Handler.forward(app, "POST", "/chat/completions", b"{}", noted=noted)
        noted.assert_called_once_with(200, "ab", "m", None)
        self.assertEqual(sent, [b"%x\r\n%s\r\n" % (len(events), events)])

    def test_an_app_that_leaves_in_the_middle_of_a_stream_made_a_call(self):
        events = b'data: {"model": "m", "choices": [{"delta": {"content": "ab"}}]}\n\n'
        reply = mock.Mock(status=200, headers={"Content-Type": "text/event-stream"}, read1=mock.Mock(return_value=events), usage=None)
        for gone in ("write", "_head"):
            app = mock.Mock(headers={}, request_version="HTTP/1.1")
            app.proxy.big.open.return_value = reply
            setattr(app.wfile if gone == "write" else app, gone, mock.Mock(side_effect=ConnectionResetError))
            noted = mock.Mock()
            Handler.forward(app, "POST", "/chat/completions", b"{}", noted=noted)
            noted.assert_called_once_with(200, None, "m" if gone == "write" else None, None)
            reply.connection.close.assert_called()  # the big model stops too
            reply.reset_mock()

    def test_a_reply_counts_before_the_app_gets_it(self):
        data = b'{"model": "m", "choices": [{"message": {"content": "ab"}, "finish_reason": "stop"}]}'
        reply = mock.Mock(status=200, headers={"Content-Type": "application/json"}, read=lambda: data, usage=None)
        app = mock.Mock(headers={}, request_version="HTTP/1.1")
        app.proxy.big.open.return_value = reply
        app.wfile.write.side_effect = BrokenPipeError  # an app that waited too long and left
        noted = mock.Mock()
        with self.assertRaises(BrokenPipeError):
            Handler.forward(app, "POST", "/chat/completions", b"{}", noted=noted)
        noted.assert_called_once_with(200, "ab", "m", None)

    def test_a_cut_stream_is_no_sample(self):
        self.start()
        for i in range(8):
            with self.assertRaises(http.client.IncompleteRead) as broken:  # the app must not take half an answer for a whole one
                self.ask(self.word(i + 100) + " cut", stream=True)
            self.assertIn(b"data: ", broken.exception.partial)
        self.assertEqual(self.answer("last")[0], "last")
        self.wait(lambda: (self.group()["shadow_progress"] or {}).get("calls") == 1)

    def test_models_bad_json_and_strangers(self):
        self.start()
        self.assertEqual(json.loads(self.http("GET", "/v1/models")[2])["data"][0]["id"], "big-1")
        self.assertEqual(self.http("GET", "/nothing")[0], 404)
        for method in ("DELETE", "PUT", "PATCH"):
            status, headers, body = self.http(method, "/v1/files/file-1", b"{}")
            self.assertEqual((status, headers["Allow"]), (405, "GET, POST"))
            self.assertIn(f"passes on GET and POST and no {method}. Send this call to the address of the big model", json.loads(body)["error"]["message"])
        self.assertNotIn(b"big model", self.http("DELETE", "/status")[2])
        self.assertEqual(self.http("DELETE", "/v1/files/file-1", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.http("GET", "/status", headers={"Host": "evil.example"})[0], 403)
        status, _, body = self.http("POST", "/v1/chat/completions", b"{}", {"Host": "host.docker.internal:8400"})  # n8n in Docker on a Mac
        self.assertEqual(status, 403)
        self.assertIn("An app in Docker needs a team key", json.loads(body)["error"]["message"])
        self.assertEqual(self.http("POST", "/v1/chat/completions", b"{}", {"Origin": "https://evil.example"})[0], 403)
        self.assertEqual(self.http("GET", "/v1/models", headers={"Sec-Fetch-Site": "cross-site"})[0], 403)  # an image of a web page
        self.assertEqual(self.http("GET", "/", headers={"Sec-Fetch-Site": "cross-site"})[0], 200)  # a link to the dashboard
        # The body of a refused call is never read as a call of its own.
        hidden = b"GET /status HTTP/1.1\r\nHost: localhost\r\n\r\n"
        with socket.create_connection(("127.0.0.1", self.port), timeout=10) as page:
            page.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n"
                         b"Content-Length: %d\r\n\r\n%s" % (len(hidden), hidden))
            answers = b""
            with contextlib.suppress(ConnectionResetError):
                while data := page.recv(65536):
                    answers += data
        self.assertEqual(answers.count(b"HTTP/1.1 "), 1, answers)


class Compiling(ProxyTest):
    def test_takeover_fallback_and_move_back(self):
        self.start()
        self.take_over()
        group = self.group()
        self.assertEqual([(m["phase"]) for m in group["moves"]], ["shadow", "live"])
        self.assertLessEqual(group["takeover_proof"]["bound"], 0.05)
        self.assertGreaterEqual(group["takeover_proof"]["separate"], 150)

        for text, stream, small in (("whole", False, "small"), ("streamed", True, "small"), ("word unsure", False, None), ("word unsure", True, None)):
            with self.subTest(text, stream=stream):
                self.assertEqual(self.ask(text, stream=stream)[1].get("X-Promptjit-Answer"), small)
        status, _, body = self.ask("streamed", stream=True, stream_options=dict(include_usage=True))
        chunks = [json.loads(line[6:]) for line in body.decode().split("\n") if line.startswith("data: {")]
        self.assertEqual((status, chunks[0]["choices"][0]["delta"]["content"], chunks[-1]["usage"]["total_tokens"]), (200, "streamed", 2))
        self.assertTrue(chunks[0]["model"].startswith("promptjit/"))
        self.assertTrue(body.endswith(b"data: [DONE]\n\n"))

        self.assertEqual(self.answer("word unsure"), ("word", False))
        calls = 0
        while self.group()["phase"] == "live":
            calls += 1
            self.assertLess(calls, 300)
            self.answer(f"{self.word(calls)} differs")
        group = self.group()
        self.assertEqual(group["moves"][-1]["reason"], "moved back: 5 wrong in the last 20 checks")
        self.assertEqual(self.answer("after differs"), ("after", False))

    def test_answers_it_never_gave_in_its_trial_move_back(self):
        self.start()
        labels = ("alpha", "beta", "gamma")
        self.take_over(lambda i: f"{labels[i % 3]} {self.word(i)}")
        calls = 0
        while self.group()["phase"] == "live":
            calls += 1
            self.assertLess(calls, 20)
            self.assertEqual(self.answer(f"delta {self.word(5000 + calls)}")[0], "delta")
        self.assertEqual(self.group()["moves"][-1]["reason"], "moved back: too many answers that it never gave in its trial")

    def test_the_status_says_when_the_system_prompt_changes_with_each_call(self):
        self.start(groups=[])
        for i in range(20):
            self.assertIsNone(self.status()["changing_prompts"])
            body = dict(model="auto", messages=[dict(role="system", content=f"Sort the message. The customer is {self.word(i)}."),
                                                dict(role="user", content="card")])
            self.assertEqual(self.http("POST", "/v1/chat/completions", json.dumps(body))[0], 200)
        found = self.status()["changing_prompts"]
        self.assertEqual(found["calls"], 20)
        self.assertIn("Move the part that changes to the user message", found["note"])

    def test_status(self):
        self.start()
        self.take_over()
        self.answer("word unsure")
        status = self.status()
        group = status["groups"][0]
        self.assertEqual(set(group), {"id", "name", "phase", "limit", "calls", "local", "big", "unsure_share", "checked_error", "takeover_proof",
                                      "shadow_progress", "wrong_means", "big_model", "model", "model_kind", "version", "training", "moves", "savings"})
        self.assertIsNone(group["training"])
        self.assertEqual((group["name"], group["phase"], group["limit"]), ("sorting", "live", 0.05))
        self.assertEqual((group["local"], group["big"]), (1, group["calls"] - 1))
        self.assertEqual(group["unsure_share"], 0.5)
        self.assertEqual(group["wrong_means"], "different from the big model")
        self.assertAlmostEqual(group["moves"][-1]["time"], status["time"], delta=60)
        for i in range(3000, 3100):
            self.answer(self.word(i))
        self.wait(lambda: self.group()["checked_error"]["calls"] > 0)
        error = self.group()["checked_error"]
        self.assertEqual((error["wrong"], error["rate"], error["calls"]), (0, 0, error["separate"]))
        self.assertTrue(0 < error["bound"] < 1)

        before = self.history()
        self.assertIsNone(before["replay"])
        points = before["groups"][0]["points"]
        self.assertEqual([p["phase"] for p in points if p["call"] == group["moves"][-1]["call"]][-1], "live")
        self.assertEqual((points[-1]["call"], points[-1]["local"]), (self.group()["calls"], self.group()["local"]))
        self.stop()
        self.start()
        self.assertEqual(self.history()["groups"][0]["points"], points)
        status, headers, page = self.http("GET", "/")
        self.assertEqual((status, headers["Content-Type"]), (200, "text/html; charset=utf-8"))
        self.assertIn(b"<title>promptjit</title>", page)

    def test_the_local_server_dies_and_comes_back(self):
        self.start()
        self.take_over()
        self.assertEqual(self.answer("word die"), ("word", False))
        self.assertEqual(self.answer("next"), ("next", False))
        self.assertEqual(self.group()["phase"], "live")
        self.wait(self.small_runs)
        self.assertEqual(self.answer("again"), ("again", True))

    def test_the_log_says_why_the_local_server_refused_a_call(self):
        self.start()
        self.take_over()
        self.assertEqual(self.answer("word too long"), ("word", False))

        def note():
            db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
            try:
                return db.execute("SELECT note FROM calls WHERE served = 'big' ORDER BY id DESC LIMIT 1").fetchone()[0]
            finally:
                db.close()
        self.wait(note)  # the call is logged after its answer
        self.assertEqual(note(), "the local server answered 400: the messages take 300 tokens with the chat template, and the model reads at most 255")

    def test_an_old_frugl_with_a_model_from_the_config_is_named(self):
        self.start()
        for i in range(12):  # frugl prints a line for each request after its answer
            self.assertEqual(self.answer(self.word(i) + " old frugl"), (self.word(i).split()[0], False))
        said = lambda: self.status()["local_servers"][self.model]["last_line"]
        self.wait(lambda: "use a newer one" in said())
        self.answer("another old frugl")
        time.sleep(0.2)
        self.assertEqual(said(), "this frugl gives no token probabilities, use a newer one")
        self.process.terminate()
        printed, self.process = self.process.communicate(timeout=15)[0], None
        self.assertEqual(printed.count(f"the small model in {self.model} cannot answer: this frugl gives no token probabilities"), 1)

    def test_a_slow_local_server(self):
        self.start()
        self.take_over()
        self.assertEqual(self.answer("word slow"), ("word", False))

    def test_an_answer_that_fails_the_user_check(self):
        with open(os.path.join(self.folder.name, "checks.py"), "w") as f:
            f.write("def check(messages, answer):\n    return ' ' not in answer\n")
        self.start(groups=[dict(name="sorting", match="Sort the", model="model", check=dict(python="checks.py"))])
        self.take_over()
        self.assertEqual(self.answer("word misfit"), ("word", False))

    def test_concurrent_calls_all_get_their_own_answer(self):
        self.start()
        self.take_over()
        words = [self.word(i) for i in range(5000, 5200)]
        with ThreadPoolExecutor(16) as pool:
            answers = list(pool.map(self.answer, words))
        self.assertEqual([a for a, _ in answers], [w.split()[0] for w in words])
        self.assertTrue(any(small for _, small in answers))

    def test_a_stop_signal_is_never_lost(self):
        """Python drops an exception that a signal handler raises while a callback runs. The first request sends the signal from one."""
        code = """if True:
            import signal, sys, weakref
            from promptjit import __main__ as cli

            class Thing:
                pass

            def gone(_):
                signal.raise_signal(signal.SIGTERM)
                for _ in range(1000):  # the handler runs somewhere in here
                    pass

            def serve(*args, real=cli.serve):
                server = real(*args)
                def verify_request(*_):
                    thing = Thing()
                    watch = weakref.ref(thing, gone)
                    del thing
                    return True
                server.verify_request = verify_request
                return server
            cli.serve = serve
            cli.main()
        """
        self.process = subprocess.Popen([sys.executable, "-c", code, self.write_config(groups=[])], cwd=os.path.dirname(HERE),
                                        stdout=subprocess.PIPE, env=dict(os.environ, BIG_KEY=KEY), text=True)
        port = int(self.process.stdout.readline().split("/v1")[0].rsplit(":", 1)[1])
        socket.create_connection(("127.0.0.1", port)).close()
        try:
            self.assertEqual(self.process.wait(60), 0)
        finally:
            self.process.kill()
            self.process.stdout.close()
            self.process = None

    def test_repeats_of_a_failed_call_do_not_pause_the_small_model(self):
        self.start()
        self.take_over()
        for _ in range(40):  # an app that tries again while the big model is down
            self.assertEqual(self.ask("limited unsure")[0], 429)
        self.assertEqual((self.group()["phase"], self.answer("word")), ("live", ("word", True)))

    def test_a_crash_keeps_the_state_and_a_new_model_starts_over(self):
        self.start()
        self.take_over()
        before = self.group()
        self.stop(signal.SIGKILL)  # leaves the local server running
        with open(os.path.join(self.folder.name, "state", next(f for f in os.listdir(os.path.join(self.folder.name, "state")) if f.endswith(".pid")))) as f:
            leftover = int(f.readline())
        self.start()
        self.wait(lambda: not alive(leftover))
        after = self.group()
        self.assertEqual((after["phase"], after["calls"], after["takeover_proof"]), ("live", before["calls"], before["takeover_proof"]))
        self.assertEqual(self.answer("again"), ("again", True))
        self.stop()
        self.write_model("22")
        self.start()
        self.assertEqual(self.group()["phase"], "shadow")
        self.assertEqual(self.answer("again"), ("again", False))

    def test_the_key_stays_out_of_the_log_and_the_local_server(self):
        self.start()
        for i in range(20):
            self.answer(self.word(i))
        self.wait(lambda: self.group()["shadow_progress"]["calls"] > 5)
        self.stop()
        names = [os.path.join(top, f) for top, _, files in os.walk(os.path.join(self.folder.name, "state")) for f in files]
        self.assertIn(os.path.join(self.folder.name, "state", "audit.jsonl"), names)
        for name in names + [os.path.join(self.model, "seen.txt")]:
            with open(name, "rb") as f:
                self.assertNotIn(KEY.encode(), f.read(), name)


class Privacy(ProxyTest):
    def logged(self, query):
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        try:
            return db.execute(query).fetchall()
        finally:
            db.close()

    def test_personal_data_reaches_the_big_model_and_the_app_but_no_file(self):
        self.start()
        for i in range(5000, 5010):  # the small model answers with the email, which it only saw as a placeholder
            self.assertEqual(self.answer(f"{EMAIL} {self.word(i)} {PHONE} {CARD} {IBAN}")[0], EMAIL)
            self.assertIn(EMAIL.encode(), self.big.seen[-1][2])
        self.wait(lambda: (self.group()["shadow_progress"] or {}).get("calls") == 5)  # the group is hot after 5 calls
        self.take_over()
        self.assertEqual(self.answer(f"{EMAIL} {self.word(6000)}"), (EMAIL, True))
        self.stop()
        request, answer = self.logged("SELECT request, answer FROM calls ORDER BY id DESC LIMIT 1")[0]
        self.assertEqual((json.loads(request)["messages"][1]["content"], answer), ("[EMAIL_1] " + self.word(6000), "[EMAIL_1]"))
        compared = self.logged("SELECT small, big, wrong FROM checks JOIN calls ON calls.id = checks.call WHERE served = 'big' AND request LIKE '%[EMAIL_1]%'")
        self.assertEqual(compared, [("[EMAIL_1]", "[EMAIL_1]", 0)] * 5)
        for name, data in self.files().items():
            for value in (EMAIL, PHONE, CARD, IBAN):
                self.assertNotIn(value.encode(), data, name)

    def test_personal_data_in_the_keys_of_an_answer_reaches_no_file(self):
        shapes = lambda: json.loads(self.logged("SELECT state FROM groups")[0][0])["shapes"]
        self.start()
        for i in range(5000, 5010):
            self.assertEqual(self.ask(f'{{"a{i}@example.com":3}} {self.word(i)}', metadata={EMAIL: "x"})[0], 200)
        self.take_over()
        self.assertEqual(self.answer(f'{{"{EMAIL}":4}} {self.word(6000)}'), (f'{{"{EMAIL}":4}}', True))  # it has a known shape
        self.stop()
        self.assertEqual(shapes(), ['{"[EMAIL]": "number"}', "line"])
        for name, data in self.files().items():
            self.assertNotIn(b"@example.com", data, name)
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))  # as an older promptjit left it
        state = json.loads(db.execute("SELECT state FROM groups").fetchone()[0])
        state["shapes"] = ['{"old@example.com": "number"}', "line"]
        state["group"]["answers"] = {"a@example.com": 2, "b@example.com": 1, "ok": 4}
        db.execute("UPDATE groups SET state = ?", (json.dumps(state),))
        db.execute("UPDATE calls SET served = 'imported', answer = '{\"old@example.com\": [2]}' WHERE id = 1")
        db.commit()
        db.close()
        self.start()
        self.stop()
        self.assertEqual(shapes(), ['{"[EMAIL]": "number"}', "line", '{"[EMAIL]": ["number"]}'])
        self.assertEqual(json.loads(self.logged("SELECT state FROM groups")[0][0])["group"]["answers"], {"[email]": 3, "ok": 4})

    def test_the_answers_of_the_trial_are_kept_without_personal_data(self):
        self.start()
        self.take_over(lambda i: f"{'ok' if i % 3 else f'a{i}@example.com'} {self.word(i)}")
        for i in range(20):  # an address that the trial did not have is no new kind of answer
            self.assertEqual(self.answer(f"b{i}@example.com {self.word(6000 + i)}"), (f"b{i}@example.com", True))
        self.stop()
        group = json.loads(self.logged("SELECT state FROM groups")[0][0])["group"]
        self.assertEqual((set(group["answers"]), group["new_score"]), ({"ok", "[email]"}, 0))
        for name, data in self.files().items():
            self.assertNotIn(b"@example.com", data, name)

    def test_a_private_call_leaves_only_its_count(self):
        self.start()
        body = json.dumps(dict(model="auto", messages=[dict(role="system", content=SYSTEM), dict(role="user", content="xyzzy plans")]))
        self.assertEqual(self.http("POST", "/v1/chat/completions", body, {"X-Promptjit-Private": "1"})[0], 200)
        _, headers, sent = self.big.seen[-1]
        self.assertIn(b"xyzzy plans", sent)
        self.assertNotIn("x-promptjit-private", {k.lower() for k in headers})
        self.assertEqual((self.status()["private_calls"], self.status()["groups"]), (1, []))
        self.stop()
        for name, data in self.files().items():
            self.assertNotIn(b"xyzzy", data, name)

    def test_private_calls_count_toward_the_spend_of_the_day(self):
        self.big.cost = 0.6
        big = dict(base_url=f"http://127.0.0.1:{self.big.server_port}/v1", model="auto", key_env="BIG_KEY", price=dict(input=1, output=1))
        self.start(spend_per_day=1, big_model=big)
        body = json.dumps(dict(model="auto", messages=[dict(role="system", content=SYSTEM), dict(role="user", content="xyzzy plans")]))
        ask = lambda: self.http("POST", "/v1/chat/completions", body, {"X-Promptjit-Private": "1"})[0]
        self.assertEqual([ask(), ask(), ask()], [200, 200, 429])

    def test_a_private_group_is_never_logged_or_imported(self):
        path = os.path.join(self.folder.name, "old.jsonl")
        with open(path, "w") as f:
            for text in ("xyzzy one", "xyzzy two"):
                ask = [dict(role="system", content=SYSTEM), dict(role="user", content=text), dict(role="assistant", content="xyzzy")]
                f.write(json.dumps(dict(messages=ask)) + "\n")
        config = self.write_config(groups=[dict(name="sorting", match="Sort the", model="model", private=True)])
        out = subprocess.run([sys.executable, "-m", "promptjit", config, "import", path], cwd=os.path.dirname(HERE), capture_output=True, text=True).stdout
        self.assertIn("Left out 2 calls of private groups.", out)
        self.start(groups=[dict(name="sorting", match="Sort the", model="model", private=True)])
        for i in range(10):
            self.assertEqual(self.answer(f"xyzzy {self.word(i)}"), ("xyzzy", False))
        self.assertEqual((self.status()["private_calls"], self.status()["groups"]), (10, []))
        self.stop()
        for name, data in self.files().items():
            self.assertNotIn(b"xyzzy", data, name)

    def test_keep_days_removes_the_text_of_old_calls_and_keeps_their_counts(self):
        self.start()
        for i in range(10):
            self.answer(f"{self.word(i)} {'agedtext' if i < 5 else 'freshtext'}")
        self.stop()
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        db.execute("UPDATE calls SET time = time - 3 * 86400 WHERE id <= 5")
        db.commit()
        db.close()
        self.start(args=["--keep-days", "2"])
        self.assertEqual(self.group()["calls"], 10)
        self.stop()
        self.assertEqual(self.logged("SELECT count(*) FROM calls WHERE request IS NULL AND answer IS NULL"), [(5,)])
        data = b"".join(self.files().values())
        self.assertNotIn(b"agedtext", data)
        self.assertIn(b"freshtext", data)

    def test_redaction_can_be_turned_off(self):
        self.start(redact=False)
        self.answer(f"{self.word(1)} {EMAIL}")
        self.stop()
        self.assertIn(EMAIL, self.logged("SELECT request FROM calls")[0][0])


class Tokens(ProxyTest):
    def test_each_call_keeps_its_tokens_and_the_time_of_the_small_model(self):
        self.start()
        self.ask("abc")
        self.ask("def", stream=True, stream_options=dict(include_usage=True))
        self.ask("ghij", stream=True)  # no usage, so they are counted from the text
        self.ask("x limited")
        self.take_over()
        for i in range(3000, 3100):
            self.answer(self.word(i))
        self.wait(lambda: self.group()["checked_error"]["calls"] > 0)
        self.stop()
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        rows = db.execute("SELECT prompt_tokens, completion_tokens, guessed FROM calls ORDER BY id LIMIT 4").fetchall()
        self.assertEqual(rows, [(7, 1, 0), (9, 3, 0), (6, 1, 1), (None, None, None)])
        local = db.execute("SELECT prompt_tokens, completion_tokens, guessed, local_seconds FROM calls WHERE served = 'local'").fetchall()
        self.assertEqual({row[:3] for row in local}, {(1, 1, 0)})
        self.assertTrue(all(row[3] > 0 for row in local))
        shadow = db.execute("SELECT count(*) FROM calls WHERE served = 'big' AND local_seconds > 0").fetchone()[0]
        self.assertGreaterEqual(shadow, 150)
        checks = db.execute("SELECT DISTINCT checks.prompt_tokens, checks.completion_tokens, checks.guessed FROM checks "
                            "JOIN calls ON calls.id = checks.call WHERE served = 'local'").fetchall()
        self.assertEqual(checks, [(7, 1, 0)])

    def test_the_savings_count_the_same_after_a_restart(self):
        big = dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=1)
        self.start(big_model=dict(big, price=dict(input=1, output=1)), local_cost_per_hour=0.36)
        self.assertEqual(self.status()["savings"]["says"], "Nothing saved yet. The big model answers all calls.")
        self.take_over()
        for i in range(3000, 3300):
            self.answer(self.word(i))
        self.wait(lambda: self.group()["checked_error"]["calls"] > 0)

        def counted():
            big = self.group()["big_model"]
            return sum(big["models"].values()) + sum(big["errors"].values())
        # A check that still runs would change the numbers between two looks. It is counted as a call first and written down after that
        self.wait(lambda: counted() == len(self.big.seen) and
                  abs(self.group()["savings"]["money"]["checks"] - self.group()["checked_error"]["calls"] * 8 / 1e6) < 1e-9)
        found = self.group()["savings"]
        money = found["money"]
        self.assertEqual((found["moved"], money["now_since"]), (self.group()["local"], self.group()["moves"][-1]["call"]))
        self.assertAlmostEqual(money["per_1000_before"], 1000 * 8 / 1e6)  # every big call has 7 + 1 tokens
        self.assertAlmostEqual(money["avoided"], found["moved"] * 8 / 1e6)
        self.assertAlmostEqual(money["checks"], self.group()["checked_error"]["calls"] * 8 / 1e6)
        self.assertGreater(money["machine"], 0)  # a second costs $0.0001 here
        self.assertLess(money["per_1000_now"], money["per_1000_before"])
        self.assertEqual(self.status()["savings"]["moved"], found["moved"])
        self.stop()
        self.start(big_model=dict(big, price=dict(input=1, output=1)), local_cost_per_hour=0.36)
        after = self.group()["savings"]
        self.assertIsNone(money.pop("saved_by_caching"))  # the price has no cache_read
        self.assertIsNone(after["money"].pop("saved_by_caching"))
        self.assertEqual({k: round(v, 9) for k, v in after["money"].items()}, {k: round(v, 9) for k, v in money.items()})


class OpenRouter(ProxyTest):
    def test_the_cost_that_the_api_reports_needs_no_price(self):
        self.big.cost = 0.001
        self.start()
        self.ask("abc", stream=True)  # OpenRouter sends the usage without stream_options
        self.take_over()
        for i in range(3000, 3300):
            self.answer(self.word(i))
        self.wait(lambda: self.group()["checked_error"]["calls"] > 0)
        found = self.group()["savings"]
        big = found["big_tokens"]["calls"]
        self.assertEqual(found["api_costs"], big)
        self.assertAlmostEqual(found["money"]["big"] + found["money"]["checks"], big * 0.001)
        self.assertAlmostEqual(found["money"]["avoided"], found["moved"] * 0.001)
        self.assertAlmostEqual(found["money"]["per_1000_before"], 1.0)
        self.assertTrue(found["says"].startswith("It saved about"), found["says"])
        self.assertEqual(self.status()["savings"]["moved"], found["moved"])
        self.stop()
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        self.assertEqual(db.execute("SELECT DISTINCT cost FROM calls WHERE served = 'big' AND status = 200").fetchall(), [(0.001,)])
        self.assertEqual(db.execute("SELECT DISTINCT checks.cost FROM checks JOIN calls ON calls.id = checks.call "
                                    "WHERE served = 'local'").fetchall(), [(0.001,)])


class BigModel(ProxyTest):
    def test_the_models_that_answered_are_counted_and_kept_after_a_restart(self):
        self.start()
        self.answer("alpha big-2")
        self.answer("beta big-3")
        self.answer("gamma")
        big = self.group()["big_model"]
        self.assertEqual(big["models"], {"big-2": 1, "big-3": 1, "big-1": 1})
        self.assertEqual((big["cut_off"], big["errors"], big["failed_checks"], big["failed_in_a_row"]), (0, {}, 0, 0))
        self.assertIsNone(big["note"])
        self.stop()
        self.start()
        self.assertEqual(self.group()["big_model"]["models"], {"big-2": 1, "big-3": 1, "big-1": 1})

    def test_answers_to_checks_count_too(self):
        self.start()
        self.take_over()
        before = self.group()["big_model"]["models"].get("big-3", 0)
        for i in range(3000, 3150):
            self.answer(self.word(i) + " big-3")
        self.wait(lambda: self.group()["checked_error"]["calls"] > 0)
        self.assertGreater(self.group()["big_model"]["models"].get("big-3", 0), before)

    def test_cut_off_replies_and_errors_are_counted_and_passed_on(self):
        self.start()
        status, _, body = self.ask("x cut")
        reply = json.loads(body)
        self.assertEqual((status, reply["choices"][0]["finish_reason"], reply["choices"][0]["message"]["content"]), (200, "length", "x"))
        status, headers, body = self.ask("x limited")
        self.assertEqual((status, headers["Retry-After"], headers["X-Trace"], body), (429, "7", "t1", b'{"error": {"message": "slow down"}}'))
        status, headers, body = self.ask("x quota")
        self.assertEqual((status, headers["Retry-After"], headers["X-Trace"], body), (402, "11", "t2", b'{"error": {"message": "plan used up"}}'))
        big = self.group()["big_model"]
        self.assertEqual((big["cut_off"], big["errors"]), (1, {"429": 1, "402": 1}))
        self.assertEqual(big["models"], {})

    def test_a_note_says_when_answers_are_cut_off(self):
        self.start(hot_after=1000)
        for i in range(50):
            self.ask(self.word(i) + (" cut" if i < 40 else ""))
        big = self.group()["big_model"]
        self.assertEqual(big["cut_off"], 40)
        self.assertEqual(big["note"], "40 of the last 50 answers were cut off. Raise max_tokens in your app.")

    def test_a_note_says_when_the_key_or_the_model_is_wrong_until_a_call_works(self):
        self.start()
        note = lambda: self.group()["big_model"]["note"]
        self.assertEqual(self.ask("x bad key")[0], 401)
        self.assertEqual(note(), "The big model refused the last call with error 401. Check your key.")
        self.ask("x no model")
        self.assertEqual(note(), "The big model refused the last 2 calls with error 404. Check the address and the name of the model.")
        self.ask("x limited")
        self.assertIsNone(note())
        self.ask("x bad key")
        self.answer("card")
        self.assertIsNone(note())

    def test_the_dashboard_says_what_is_wrong_until_a_call_of_any_prompt_works(self):
        self.start()
        refused = lambda: json.loads(self.http("GET", "/history")[2])["refused"]
        without_a_prompt = lambda text: self.http("POST", "/v1/chat/completions", json.dumps(dict(messages=[dict(role="user", content=text)])))
        self.assertIsNone(refused())
        self.ask("x no model")
        self.assertEqual(refused(), "The big model refused the last call with error 404. Check the address and the name of the model.")
        without_a_prompt("card")
        self.assertIsNone(refused())
        self.assertEqual(without_a_prompt("x bad key")[0], 401)
        self.assertEqual(refused(), "The big model refused the last call with error 401. Check your key.")

    def test_the_terminal_names_a_wrong_key_once_until_a_call_works(self):
        self.start()
        for text in ("x bad key", "x bad key", "card", "x bad key"):
            self.ask(text)
        self.process.terminate()
        printed, self.process = self.process.communicate(timeout=15)[0], None
        self.assertEqual(printed.count("promptjit: The big model refused the last call with error 401. Check your key."), 2)

    def test_calls_to_the_responses_api_are_counted_and_the_terminal_says_once_what_to_change(self):
        """The request is recorded from the Vercel AI SDK 7.1.20."""
        body = b'{"model": "gpt-4o-mini", "input": [{"role": "system", "content": "Sort the message into card, refund or delivery."}, ' \
               b'{"role": "user", "content": [{"type": "input_text", "text": "my card"}]}]}'
        self.start()
        self.assertIsNone(self.status()["other_format"])
        for _ in range(2):
            self.assertEqual(self.http("POST", "/v1/responses", body)[0], 200)
            self.assertEqual((self.big.seen[-1][0], self.big.seen[-1][2]), ("/inference/v1/responses", body))
        self.http("GET", "/v1/models")
        found = self.history()
        self.assertEqual((found["other_format"]["calls"], found["groups"], found["ungrouped_calls"]), (2, [], 0))
        self.assertIn("/v1/chat/completions", found["other_format"]["note"])
        self.assertEqual(self.http("POST", "/v1/responses", body.replace(b"my card", b"bad key"))[0], 401)
        self.assertIn("error 401. Check your key.", self.status()["refused"])
        self.process.terminate()
        printed, self.process = self.process.communicate(timeout=15)[0], None
        self.assertEqual(printed.count("promptjit: Your app calls /v1/responses."), 1)

    def test_a_client_that_hangs_up_leaves_no_traceback_and_a_bug_does(self):
        server = LocalServer(("127.0.0.1", 0), None)
        self.addCleanup(server.server_close)
        for error, shown in ((ConnectionResetError, False), (BrokenPipeError, False), (ValueError, True)):
            with contextlib.redirect_stderr(io.StringIO()) as err:
                try:
                    raise error("gone")
                except error:
                    server.handle_error(None, ("127.0.0.1", 1))
            self.assertEqual("Traceback" in err.getvalue(), shown)

    def test_a_big_model_that_fails_checks_is_not_hammered(self):
        self.start()
        self.take_over()
        for i in range(200):
            if self.group()["big_model"]["failed_in_a_row"] >= 3:
                break
            self.assertTrue(self.answer(self.word(3000 + i) + " limited")[1])
            time.sleep(0.02)
        self.wait(lambda: self.group()["big_model"]["failed_in_a_row"] >= 3)
        self.assertEqual(self.group()["phase"], "live")
        self.assertEqual(self.group()["big_model"]["note"], "The last 3 checks got no answer, so the small model serves without checks.")
        checks = len(self.big.seen)
        failures = self.group()["big_model"]["failed_checks"]
        for i in range(100):
            self.assertTrue(self.answer(self.word(4000 + i) + " limited")[1])
        self.wait(lambda: self.group()["big_model"]["failed_checks"] >= failures + 4)
        self.assertLess(len(self.big.seen) - checks, 15)
        checked = self.group()["checked_error"]["calls"]
        for i in range(100):
            self.assertTrue(self.answer(self.word(5000 + i))[1])
        self.wait(lambda: self.group()["big_model"]["failed_in_a_row"] == 0)
        self.assertGreater(self.group()["checked_error"]["calls"], checked)


class Unusable(ProxyTest):
    def test_big_answers_that_fail_the_check_are_shown_and_still_count_against_the_small_model(self):
        groups = [dict(name="sorting", match="Sort the", model="model", check=dict(allowed=["alpha"]))]
        self.start(hot_after=0, groups=groups)
        for i in range(60):
            self.assertEqual(json.loads(self.ask(f"alpha aloud {self.word(i)}")[2])["choices"][0]["message"]["content"], "alpha extra")
        self.wait(lambda: self.group()["shadow_progress"]["calls"] > 0 or self.group()["phase"] != "shadow")
        big = self.group()["big_model"]
        self.assertEqual((big["unusable"], big["models"], big["failed_checks"]), (60, {"big-1": 60}, 0))
        self.assertEqual(big["note"], "50 of the last 50 answers of the big model do not fit the check in your config. They count against the small model.")
        self.stop()
        self.start(hot_after=0, groups=groups)
        self.assertEqual(self.group()["big_model"]["unusable"], 60)

    def test_a_group_without_a_check_has_no_such_answers(self):
        self.start(hot_after=0)
        self.ask("alpha aloud x")
        self.assertEqual(self.group()["big_model"]["unusable"], 0)


class Thinking(ProxyTest):
    def test_a_leading_think_block_is_cut_from_the_logged_and_compared_answer(self):
        self.start(hot_after=0)
        status, _, body = self.ask("alpha think")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "<think>hmm secret</think>alpha")
        status, _, body = self.ask("beta think", stream=True)
        self.assertEqual(status, 200)
        chunks = [json.loads(line[6:]) for line in body.decode().split("\n") if line.startswith("data: {")]
        self.assertEqual("".join((c["choices"][0]["delta"].get("content") or "") for c in chunks if c["choices"]),
                         "<think>hmm secret</think>beta")
        self.wait(lambda: self.group()["shadow_progress"]["calls"] == 2)
        self.stop()
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        self.assertEqual(db.execute("SELECT answer FROM calls WHERE served = 'big' ORDER BY id").fetchall(), [("alpha",), ("beta",)])
        self.assertEqual(db.execute("SELECT small, big, wrong FROM checks ORDER BY rowid").fetchall(),
                         [("alpha", "alpha", 0), ("beta", "beta", 0)])
        db.close()

    def test_a_think_block_without_an_end_is_no_answer(self):
        self.start(hot_after=1000)
        status, _, body = self.ask("alpha unfinished")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "<think>hmm alpha")
        big = self.group()["big_model"]
        self.assertEqual((big["cut_off"], big["models"]), (1, {}))


class FixedHeaders(ProxyTest):
    def test_fixed_headers_reach_the_big_model_with_calls_and_checks(self):
        big = dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=1,
                   headers={"x-nexus-providers": "fireworks", "X-Other": "fixed"})
        self.start(big_model=big)
        body = json.dumps(dict(model="auto", messages=[dict(role="system", content=SYSTEM), dict(role="user", content="hi")]))
        self.http("POST", "/v1/chat/completions", body, {"x-nexus-providers": "app", "X-Other": "app", "X-App": "kept"})
        _, headers, _ = self.big.seen[-1]
        lowered = {k.lower(): v for k, v in headers.items()}
        self.assertEqual((lowered["x-nexus-providers"], lowered["x-other"], lowered["x-app"], lowered["authorization"]),
                         ("fireworks", "fixed", "kept", f"Bearer {KEY}"))
        self.take_over()
        self.big.seen.clear()
        for i in range(3000, 3150):
            self.answer(self.word(i))
        self.wait(lambda: self.group()["checked_error"]["calls"] > 0)
        self.assertTrue(self.big.seen)
        self.assertTrue(all({k.lower(): v for k, v in h.items()}["x-nexus-providers"] == "fireworks" for _, h, _ in self.big.seen))


class Training(ProxyTest):
    def start(self, model=None, after=300, **more):
        super().start(**self.settings(model, after), **more)

    def settings(self, model, after):
        base = os.path.join(self.folder.name, "base")
        os.makedirs(base, exist_ok=True)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            with open(os.path.join(base, name), "w") as f:
                f.write("{}")
        group = dict(name="sorting", match="Sort the", small_system="Short.", **(dict(model=model) if model else {}))
        return dict(groups=[group], train=dict(base="base", after=after, again_after=50, args=["--backend", "c"]))

    def send(self, start, stop, more=""):
        for i in range(start, stop):
            self.assertEqual(self.answer(self.word(i) + more)[0], self.word(i).split()[0])

    def shadowed(self, start, stop):
        """Sends calls and waits until each one was compared."""
        for i in range(start, stop):
            before = self.group()["shadow_progress"]["calls"]
            self.send(i, i + 1)
            self.wait(lambda: (g := self.group())["phase"] == "live" or g["shadow_progress"]["calls"] > before)

    def stays_unsure(self, i):
        """Sends unsure calls after a pause until all calls moved back. Returns the number of the next message."""
        end = i + 2000  # a call that comes while the small model is busy is not compared
        while self.group()["phase"] == "shadow":
            self.assertLess(i, end)
            self.send(i, i + 1, " unsure")
            i += 1
        return i

    def ends(self, state):
        self.wait(lambda: self.group()["training"]["state"] in ("swapped in", "refused", "failed", "stopped"), 30)
        training = self.group()["training"]
        self.assertEqual(training["state"], state, training)
        return training

    def command(self, *args):
        return self.cli("train", *args)

    def trained_on(self, model):
        with open(os.path.join(model, "model.safetensors")) as f:
            return [json.loads(line)["messages"] for line in f]

    def test_a_hot_group_trains_by_itself_and_only_has_to_confirm(self):
        self.start()
        self.send(0, 299)
        self.assertEqual(self.group()["training"]["state"], "collecting")
        self.assertEqual((self.group()["training"]["answers"], self.group()["training"]["need"]), (299, 300))
        self.send(299, 300)
        training = self.ends("swapped in")
        self.assertEqual((training["examples"], training["held_out"], training["loss"]), (150, dict(calls=150, wrong=0), 0.5))
        self.assertEqual((training["step"], training["steps"]), (10, 14))
        group = self.group()
        self.assertEqual((group["phase"], group["shadow_progress"]["step"], group["shadow_progress"]["need"]), ("shadow", "confirm", 150))

        chats = self.trained_on(group["model"])
        self.assertEqual(chats[0], [dict(role="system", content="Short."), dict(role="user", content="l please"), dict(role="assistant", content="l")])
        with open(os.path.join(group["model"], "seen.txt")) as f:
            seen = f.read()
        self.assertNotIn(KEY, seen)
        asked = [json.loads(line[line.index("{"):])["messages"] for line in seen.split("\n") if '"messages"' in line]
        self.assertEqual(asked[0][0], dict(role="system", content="Short."))
        self.assertEqual({m[1]["content"] for m in asked} & {c[1]["content"] for c in chats}, set())

        self.shadowed(0, 300)  # known from the training or the held-out calls, so they prove nothing
        self.assertEqual((self.group()["phase"], self.group()["shadow_progress"]["separate"]), ("shadow", 0))
        self.shadowed(300, 449)
        self.assertEqual((self.group()["phase"], self.group()["shadow_progress"]["separate"]), ("shadow", 149))
        self.shadowed(449, 450)
        self.assertEqual((self.group()["phase"], self.group()["takeover_proof"]["separate"]), ("live", 150))

    def test_old_logs_train_the_first_model_and_never_count_in_the_trial(self):
        path = os.path.join(self.folder.name, "old.jsonl")
        with open(path, "w") as f:
            for i in list(range(300)) + list(range(1000, 1010)):  # half of them name no model, so they get the one of the config
                ask = dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=self.word(i))], **({"model": "auto"} if i % 2 else {}))
                answer = self.word(i).split()[0] if i < 1000 else ""  # an empty answer is left out of the training
                f.write(json.dumps(dict(ask, response=dict(choices=[dict(message=dict(content=answer), finish_reason="stop")]))) + "\n")
        config = self.write_config(**self.settings(None, 2000))
        load = [sys.executable, "-m", "promptjit", config, "import", path]
        self.assertIn("Imported 310 answers into 1 prompt.", subprocess.run(load, cwd=os.path.dirname(HERE), capture_output=True, text=True).stdout)
        self.assertIn("Left out 310 copies", subprocess.run(load, cwd=os.path.dirname(HERE), capture_output=True, text=True).stdout)

        self.start(after=2000)
        self.assertEqual((self.group()["phase"], self.group()["training"]["answers"]), ("cold", 310))
        self.assertIn("queued", self.command().stdout)
        self.assertEqual(self.ends("swapped in")["held_out"], dict(calls=150, wrong=0))
        self.send(0, 6)  # the big model answers until the group is hot
        self.shadowed(6, 300)  # known from the old log, so they prove nothing
        self.shadowed(1000, 1010)  # not even when the training left them out
        self.assertEqual((self.group()["phase"], self.group()["shadow_progress"]["separate"]), ("shadow", 0))
        self.shadowed(300, 449)
        self.assertEqual((self.group()["phase"], self.group()["shadow_progress"]["separate"]), ("shadow", 149))
        self.shadowed(449, 450)
        self.assertEqual((self.group()["phase"], self.group()["takeover_proof"]["separate"]), ("live", 150))
        self.assertEqual(len(self.status()["groups"]), 1)  # the live calls joined the group of the old ones

    def records(self, start, stop):
        """Imports a spreadsheet of own records with the real command. Returns what it printed."""
        path = os.path.join(self.folder.name, "records.csv")
        with open(path, "w") as f:
            f.write("text,label\n" + "".join(f"{self.word(i)},{self.word(i).split()[0]}\n" for i in range(start, stop)))
        with open(os.path.join(self.folder.name, "system.txt"), "w") as f:
            f.write(SYSTEM + "\n")
        command = [sys.executable, "-m", "promptjit", os.path.join(self.folder.name, "config.json"), "import", path, "--question", "text",
                   "--answer", "label", "--system", os.path.join(self.folder.name, "system.txt")]
        done = subprocess.run(command, cwd=os.path.dirname(HERE), capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout

    def own(self, after=300):
        settings = self.settings(None, after)
        settings["train"]["learn_from"] = "own"
        return settings

    def questions(self, model):
        return {chat[1]["content"] for chat in self.trained_on(model)}

    def test_with_learn_from_own_no_answer_of_the_big_model_trains(self):
        self.write_config(**self.own())
        self.assertIn("Took 299 as your own records.", self.records(1000, 1299))
        ProxyTest.start(self, **self.own())
        self.send(0, 320)  # more than enough answers of the big model
        training = self.group()["training"]
        self.assertEqual((training["state"], training["answers"], training["need"], training["learn_from"]), ("collecting", 299, 300, "own"))
        self.assertIn("queued", self.command().stdout)
        self.assertIn("299 separate own records with a usable answer are too few", self.ends("failed")["error"])
        self.stop()
        self.assertIn("Took 11 as your own records.", self.records(1000, 1310))
        ProxyTest.start(self, **self.own())
        self.command()
        training = self.ends("swapped in")
        self.assertEqual((training["examples"], training["held_out"]), (160, dict(calls=150, wrong=0)))
        group, own = self.group(), {self.word(i) for i in range(1000, 1310)}
        self.assertLessEqual(self.questions(group["model"]), own)
        with open(os.path.join(group["model"], "seen.txt")) as f:  # the held-out ones are own records too
            asked = {json.loads(line[line.index("{"):])["messages"][-1]["content"] for line in f if '"messages"' in line}
        self.assertEqual((len(asked), asked | self.questions(group["model"])), (150, own))
        with open(os.path.join(group["model"], "report.md")) as f:
            report = f.read()
        self.assertIn("The training got 160 of your own records and no answer of the big model.", report)
        self.assertIn("0 of 150 differ from your records.", report)

        self.shadowed(1000, 1310)  # own records are no proof in the trial
        self.assertEqual((self.group()["phase"], self.group()["shadow_progress"]["separate"]), ("shadow", 0))
        self.shadowed(0, 150)
        self.assertEqual(self.group()["phase"], "live")
        i = 5000
        while self.group()["phase"] == "live":
            self.answer(self.word(i) + " unsure")
            i += 1
        i = self.stays_unsure(i)
        self.assertEqual(self.group()["phase"], "waiting")
        self.send(i, i + 60)  # the answers of the big model start no training after the move back
        training = self.group()["training"]
        self.assertEqual((training["state"], training["answers"], training["need"]), ("swapped in", 310, 360))
        self.stop()
        self.records(2000, 2050)
        ProxyTest.start(self, **self.own())
        self.answer(self.word(9000))
        self.wait(lambda: self.group()["model"] != group["model"], 30)
        self.assertLessEqual(self.questions(self.group()["model"]), own | {self.word(i) for i in range(2000, 2050)})

    def test_own_records_start_a_training_by_themselves(self):
        self.write_config(**self.own())
        self.records(1000, 1300)
        ProxyTest.start(self, **self.own())
        self.send(0, 6)
        self.ends("swapped in")

    def test_a_change_to_learn_from_own_forgets_how_many_answers_trained_before(self):
        self.start()
        self.send(0, 300)
        self.ends("swapped in")
        self.stop()
        ProxyTest.start(self, **self.own())
        self.assertEqual((self.group()["training"]["answers"], self.group()["training"]["need"]), (0, 300))

    def test_own_records_and_answers_of_the_big_model_train_together(self):
        self.write_config(**self.settings(None, 300))
        self.records(1000, 1100)
        self.start()
        self.send(0, 200)
        self.ends("swapped in")
        with open(os.path.join(self.group()["model"], "report.md")) as f:
            self.assertIn("150 answers from the log of this prompt and 50 of them were your own records", f.read())

    def test_a_group_that_was_made_private_does_not_train_on_its_old_calls(self):
        self.start()
        self.send(0, 3)
        self.stop()
        more = self.settings(None, 300)
        more["groups"][0]["private"] = True
        ProxyTest.start(self, **more)
        self.assertIn("this group is private", self.command("sorting").stderr)

    def test_the_training_gets_placeholders_and_no_personal_data(self):
        self.start()
        self.send(0, 300, f" {EMAIL}")
        self.ends("swapped in")
        chats = self.trained_on(self.group()["model"])
        self.assertEqual({chat[1]["content"].split(" ", 2)[2] for chat in chats}, {"[EMAIL_1]"})
        with open(os.path.join(self.group()["model"], "model.safetensors"), "rb") as f:
            self.assertNotIn(EMAIL.encode(), f.read())

    def test_a_restart_keeps_the_trained_model(self):
        self.start()
        self.send(0, 300)
        self.ends("swapped in")
        before = self.group()
        self.stop()
        self.start()
        after = self.group()
        self.assertEqual((after["model"], after["phase"], after["shadow_progress"]), (before["model"], "shadow", before["shadow_progress"]))
        self.assertEqual(after["training"]["answers"], 300)

    def test_a_swap_under_load_loses_no_call(self):
        self.start(model="model")
        self.take_over()
        self.send(2000, 2400)
        self.wait(lambda: self.group()["training"]["answers"] >= 300)
        self.assertEqual(list(self.status()["local_servers"]), [self.model])
        self.assertEqual(self.command("sorting").returncode, 0)
        with ThreadPoolExecutor(8) as pool:
            i = 3000
            while self.group()["training"]["state"] not in ("swapped in", "failed", "refused"):
                words = [self.word(j) for j in range(i, i + 40)]
                self.assertEqual([a for a, _ in pool.map(self.answer, words)], [w.split()[0] for w in words])
                i += 40
        self.ends("swapped in")
        group = self.group()
        self.assertNotEqual(group["model"], self.model)
        self.wait(lambda: list(self.status()["local_servers"]) == [group["model"]])

    def test_a_moved_back_group_trains_again_in_a_new_folder(self):
        self.start()
        self.send(0, 300)
        self.ends("swapped in")
        first = self.group()["model"]
        self.shadowed(300, 450)
        self.assertEqual(self.group()["phase"], "live")
        i = 5000
        while self.group()["phase"] == "live":
            self.answer(self.word(i) + " unsure")
            i += 1
        training = self.group()["training"]
        self.assertEqual(training["state"], "swapped in")
        self.assertIn(training["need"] - training["answers"], range(40, 50))  # 50 new messages since the pause
        i = self.stays_unsure(i)  # so all calls move back
        self.send(i, i + 1)  # the next answer of the big model starts the training
        self.assertIn("moved back: too many unsure calls", [m["reason"] for m in self.group()["moves"]])
        self.wait(lambda: self.group()["model"] != first, 30)
        self.assertTrue(os.path.isdir(first))

    def test_a_model_that_fails_the_held_out_calls_is_not_swapped_in(self):
        self.start(model="model", after=10000)
        self.take_over()
        self.send(2000, 2300)
        self.wait(lambda: self.group()["training"]["answers"] >= 200)
        for i in range(6000, 6400):  # unsure, so the big model answers. Then the new model says something else to the same calls
            if self.group()["phase"] != "live":
                break
            self.answer(self.word(i) + " differs")
        self.send(7000, 7300, " differs")
        self.assertIn("queued", self.command().stdout)
        training = self.ends("refused")
        self.assertGreater(training["held_out"]["wrong"], 100)
        self.assertEqual(self.group()["model"], self.model)
        self.assertEqual(list(self.status()["local_servers"]), [self.model])

    def test_a_held_out_call_that_kills_the_server_does_not_waste_the_training(self):
        self.start()
        self.send(0, 298)
        self.answer("x die")  # every other one of the 300 is held out, this one too
        self.answer("y")
        self.assertEqual(self.ends("swapped in")["held_out"], dict(calls=150, wrong=1))

    def test_a_failed_training_says_why_and_waits_for_the_user(self):
        self.start(after=10000)
        self.assertIn("there is no group yet", self.command().stderr)
        self.send(0, 20)
        self.assertRegex(self.command_error_with_two_groups(), r"2 groups fit, give one id of: \w+ \(20 calls, sorting\), \w+ \(1 call, ")
        self.assertRegex(self.command("bank messages").stderr, r'there is no group "bank messages", give one id or name of: \w+ \(sorting\), \w+\. ')
        self.assertIn("is queued", self.command("sorting").stdout)
        self.assertIn("too few", self.ends("failed")["error"])
        self.send(20, 320, " breaks")
        self.command("sorting")
        training = self.ends("failed")
        self.assertIn("out of memory", training["error"])
        self.assertIsNone(training["need"])
        self.process.terminate()
        printed, self.process = self.process.communicate(timeout=15)[0], None
        self.assertRegex(printed, r'(?s)the training of sorting failed.*too few.*train "sorting"\n.*the training of sorting failed.*out of memory')

    def test_a_frugl_without_token_probabilities_is_named_as_the_reason(self):
        self.start()
        self.send(0, 300, " old frugl")
        self.assertIn("use a newer one", self.ends("failed")["error"])
        self.assertEqual(self.group()["phase"], "waiting")

    def test_a_failed_export_and_a_crash_leave_no_files(self):
        left = [os.path.join(self.folder.name, "state", *p) for p in (("training",), ("models", "old.part"))]
        for folder in left:
            os.makedirs(folder)
        self.start()
        self.assertEqual([os.path.exists(f) for f in left], [False, False])
        self.send(0, 300, " full disk")
        self.assertIn("no space left", self.ends("failed")["error"])
        self.assertEqual(os.listdir(os.path.dirname(left[1])), [])
        self.assertFalse(os.path.exists(left[0]))

    def command_error_with_two_groups(self):
        request = dict(model="auto", messages=[dict(role="system", content="Classify it."), dict(role="user", content="a b")])
        self.http("POST", "/v1/chat/completions", json.dumps(request))
        return self.command().stderr

    def test_stopping_promptjit_stops_the_training(self):
        self.start()
        self.send(0, 300, " pause")
        self.wait(lambda: self.group()["training"]["step"] == 1)
        self.assertIn("runs already", self.command().stderr)
        with open(os.path.join(self.folder.name, "state", "frugl-training.pid")) as f:
            pid = int(f.readline())
        self.assertTrue(alive(pid))
        self.stop()
        self.assertFalse(alive(pid))
        self.start(after=10000)
        self.assertEqual(self.group()["training"]["state"], "stopped")


    def test_roll_back_to_the_model_that_served_before_and_to_the_big_model(self):
        self.start(model="model", after=10000)
        self.take_over()
        self.send(2000, 2300)
        self.wait(lambda: self.group()["training"]["answers"] >= 300)
        self.assertEqual(self.command("sorting").returncode, 0)
        self.ends("swapped in")
        trained = self.group()
        self.assertEqual((trained["version"], trained["phase"]), (2, "shadow"))
        self.assertIn("-v2-", os.path.basename(trained["model"]))

        self.assertIn("version 1 serves now", self.cli("rollback").stdout)
        group = self.group()
        self.assertEqual((group["version"], group["phase"], group["model"], group["takeover_proof"]["separate"]), (1, "live", self.model, 150))
        self.wait(self.small_runs)
        self.assertTrue(self.answer(self.word(9000))[1])
        self.assertIn("big model answers all calls", self.cli("rollback", "--to", "big").stdout)
        self.assertEqual(self.group()["phase"], "waiting")
        self.assertIn("version 2 never served", self.cli("rollback", "--to", "2").stderr)
        models = self.cli("models").stdout
        self.assertIn("the next model waits for approval", models)
        self.assertIn("version 2: replaced", models)
        self.assertIn("version 1: moved back", models)
        self.assertIn("version 1 serves now", self.cli("rollback", "--to", "1").stdout)
        self.assertEqual(self.group()["phase"], "live")

        with open(os.path.join(trained["model"], "report.json")) as f:
            report = json.load(f)
        with open(os.path.join(trained["model"], "model.safetensors"), "rb") as f:  # fake_frugl.py's model is its training set
            self.assertEqual(report["training"]["data_sha256"], hashlib.sha256(f.read()).hexdigest())
        self.assertEqual((report["status"], report["reason"]), ("replaced", "rolled back to version 1 by hand"))
        self.assertEqual(report["training"]["examples"], len(self.trained_on(trained["model"])))
        first = self.status()["groups"][0]["id"]
        with open(os.path.join(self.folder.name, "state", "reports", f"{first}-v1.json")) as f:
            served = json.load(f)["served"]
        self.assertEqual([(s["start_reason"], s["stop_reason"]) for s in served],
                         [("the upper bound of its error is under the limit", "version 2 is on trial"),
                          ("rolled back to version 1 by hand", "moved back to the big model by hand"), ("rolled back to version 1 by hand", None)])
        self.assertEqual(served[0]["checked"]["calls"], served[0]["checked"]["separate"])
        events = [(e["event"], e["version"], e.get("phase")) for e in self.audit() if e["event"] not in ("settings", "train")]
        self.assertEqual(events, [("switch", 1, "shadow"), ("switch", 1, "live"), ("trained", 2, None), ("switch", 2, "shadow"),
                                  ("rollback", 1, "live"), ("rollback", 1, "waiting"), ("rollback", 1, "live")])


class Control(ProxyTest):
    def until_pending(self):
        """Sends calls until the model passed its trial. Returns the number of the next call."""
        for i in range(1, 2000):
            self.assertFalse(self.answer(self.word(i))[1])
            if i % 20 == 0:
                before = self.group()["shadow_progress"]
                self.wait(lambda: (g := self.group())["phase"] != "shadow" or g["shadow_progress"]["calls"] % 5 == 0 or
                          g["shadow_progress"] != before)
                if self.group()["phase"] == "pending":
                    return i + 1
        self.fail(f"no trial passed: {self.status()}")

    def test_a_group_whose_model_folder_is_gone_still_gets_its_answers(self):
        self.start()
        shutil.rmtree(self.model)
        for i in range(8):
            self.assertEqual(self.answer(self.word(i)), (self.word(i).split()[0], False))
        self.assertEqual((self.group()["phase"], self.group()["model"], self.group()["version"]), ("waiting", None, None))

    def test_files_that_cannot_be_written_do_not_lose_a_call(self):
        state = os.path.join(self.folder.name, "state")
        os.mkdir(state)
        reports, audit = os.path.join(state, "reports"), os.path.join(state, "audit.jsonl")
        with open(reports, "w"):  # a file where the folder should be
            pass
        self.start()
        os.rename(audit, audit + ".away")
        for i in range(8):
            self.assertEqual(self.answer(self.word(i)), (self.word(i).split()[0], False))
        self.assertEqual(self.group()["phase"], "shadow")
        os.rename(audit + ".away", audit)
        os.remove(reports)
        self.answer(self.word(8))
        self.wait(lambda: len(self.audit()) > 1)  # the app gets its answer before the line is written
        self.assertEqual([e["event"] for e in self.audit()], ["settings", "switch"])
        self.assertEqual(os.listdir(state).count("reports"), 0)  # a report waits for the next change
        self.assertEqual(self.cli("rollback", "--to", "big").returncode, 0)
        self.assertEqual(sorted(os.listdir(reports)), [f"{self.group()['id']}-v1{end}" for end in (".json", ".md")])
        self.assertIn("The chain is whole", self.cli("audit", "verify").stdout)

    def test_reports_and_the_audit_log_hold_no_personal_data(self):
        self.start(groups=[dict(name=f"mail {EMAIL}", match="Sort the", model="model", small_system=f"Write to {EMAIL}.")])
        for i in range(6):
            self.answer(self.word(i))
        self.assertEqual(json.loads(self.http("GET", "/models")[2])["groups"][0]["name"], "mail [EMAIL_1]")
        self.stop()
        self.assertTrue(any("reports" in name for name in self.files()))
        for name, data in self.files().items():
            if not name.endswith("seen.txt"):  # the small model gets small_system as it is
                self.assertNotIn(EMAIL.encode(), data, name)

        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))  # an older promptjit kept the prompt as it was
        state = json.loads(db.execute("SELECT state FROM groups").fetchone()[0])
        start = "Sort the mail. " + "x" * 50
        state["fixed"] = f"{start} {EMAIL}"  # the cut after 80 characters is inside the address
        db.execute("UPDATE groups SET state = ?", (json.dumps(state),))
        db.commit()
        db.close()
        self.start(groups=[dict(match="Sort the", model="model")])
        self.assertEqual(self.cli("rollback", "--to", "big").returncode, 0)
        self.assertEqual(json.loads(self.http("GET", "/models")[2])["groups"][0]["name"], f"{start} [EMAIL_1]")
        for name, data in self.files().items():
            if "reports" in name or "audit" in name:
                self.assertNotIn(EMAIL[:8].encode(), data, name)

    def test_a_private_group_is_not_approved_or_rolled_back(self):
        self.start(args=["--approve", "manual"])
        self.until_pending()
        self.stop()
        self.start(args=["--approve", "manual"], groups=[dict(name="sorting", match="Sort the", model="model", private=True)])
        before = self.http("GET", "/models")[2]
        for command in (["approve"], ["rollback"], ["rollback", "--to", "1"], ["rollback", "--to", "big"]):
            self.assertIn("this group is private", self.cli(*command, "sorting").stderr)
        self.assertEqual(self.http("GET", "/models")[2], before)
        self.assertEqual(self.answer("a message"), ("a", False))
        self.assertEqual(self.audit()[-1]["event"], "settings")

    def test_a_change_by_hand_fails_whole_without_its_audit_line(self):
        self.start(args=["--approve", "manual"])
        self.until_pending()
        audit = os.path.join(self.folder.name, "state", "audit.jsonl")

        def fails(*command):
            before, lines = self.http("GET", "/models")[2], self.audit()
            os.rename(audit, audit + ".away")
            self.assertIn("the audit log cannot be written, so nothing changed", self.cli(*command).stderr)
            self.assertEqual(self.http("GET", "/models")[2], before)
            os.rename(audit + ".away", audit)
            self.assertEqual(self.audit(), lines)
            self.assertEqual(self.cli(*command).returncode, 0)
            self.assertNotEqual(self.http("GET", "/models")[2], before)
        fails("approve")
        self.assertTrue(self.answer("a after approve")[1])
        fails("rollback", "--to", "big")
        self.assertFalse(self.answer("a after rollback")[1])
        fails("rollback", "--to", "1")
        self.assertTrue(self.answer("a again")[1])
        self.assertEqual([e["event"] for e in self.audit()][-3:], ["approve", "rollback", "rollback"])
        self.assertIn("The chain is whole", self.cli("audit", "verify").stdout)

    def test_a_model_that_passed_waits_for_approval(self):
        self.start(args=["--approve", "manual"])
        i = self.until_pending()
        self.assertFalse(self.answer(self.word(i))[1])
        self.assertIn("version 1 of group", self.cli("approve", "sorting").stdout)
        self.assertTrue(self.answer(self.word(i + 1))[1])
        self.assertIn("no model waits for approval", self.cli("approve").stderr)
        audit = self.audit()
        self.assertEqual((audit[0]["event"], audit[0]["settings"]["approve"]), ("settings", "manual"))
        self.assertEqual([(e["event"], e["phase"]) for e in audit[1:]], [("switch", "shadow"), ("switch", "pending"), ("approve", "live")])

        report = os.path.join(self.folder.name, "state", "reports", f"{self.group()['id']}-v1")
        with open(report + ".json") as f:
            version = json.load(f)
        self.assertEqual((version["status"], version["source"], version["trial"]["limit"]), ("serving", "config", 0.05))
        self.assertLessEqual(version["trial"]["bound"], 0.05)
        self.assertFalse({"answers", "files"} & set(version))  # texts of the small model stay out of the report
        with open(report + ".md") as f:
            self.assertIn("Approved by hand", f.read())

        self.stop()
        self.start()
        self.assertEqual(self.audit()[-1]["changed"], ["approve"])
        self.assertEqual(self.audit()[-1]["settings"]["approve"], "auto")
        self.assertIn("The chain is whole", self.cli("audit", "verify").stdout)

        self.stop()
        self.start(limit=0.1)  # so the proof of the trial does not hold any more
        self.assertEqual(self.group()["phase"], "shadow")
        with open(report + ".json") as f:
            version = json.load(f)
        self.assertEqual((version["status"], version["served"][0]["stop"] is None), ("trial", False))
        self.assertIn("starts a new trial", self.cli("rollback", "--to", "1").stdout)
        self.assertIn("The chain is whole", self.cli("audit", "verify").stdout)

        path = os.path.join(self.folder.name, "state", "audit.jsonl")
        with open(path) as f:
            lines = f.readlines()
        lines[2] = lines[2].replace("pending", "live")
        with open(path, "w") as f:
            f.writelines(lines)
        checked = self.cli("audit", "verify")
        self.assertEqual(checked.returncode, 1)
        self.assertIn("line 4 does not follow", checked.stdout)


class Connections(unittest.TestCase):
    def test_many_apps_may_connect_at_the_same_moment(self):
        with LocalServer(("127.0.0.1", 0), BigHandler) as server:  # it accepts none yet
            for _ in range(100):  # macOS queues at most 128
                self.addCleanup(socket.create_connection(server.server_address, timeout=0.5).close)

    def test_the_certificates_are_read_once_and_checked(self):
        with mock.patch("ssl.create_default_context", wraps=ssl.create_default_context) as read, \
                mock.patch("ssl._create_default_https_context", side_effect=AssertionError("read for one call")), \
                mock.patch("http.client.HTTPSConnection.request") as request, mock.patch("http.client.HTTPSConnection.getresponse"):
            big = Big("https://api.example.com/v1", "key", 5)
            for _ in range(2):
                big.open("POST", "/chat/completions", b"{}", {})
        self.assertEqual((read.call_count, request.call_count), (1, 2))
        self.assertEqual((big.tls.verify_mode, big.tls.check_hostname), (ssl.CERT_REQUIRED, True))


class Answers(unittest.TestCase):
    def test_only_whole_answers_count(self):
        for end, wanted in (("stop", "ab"), ("eos", "ab"), ("length", None), ("content_filter", None), (None, None)):
            plain = dict(model="m", choices=[dict(message=dict(content="ab"), finish_reason=end)])
            self.assertEqual(answer_of(json.dumps(plain), False), (wanted, "m", None))
            parts = [dict(model="m", choices=[dict(delta=dict(content=c), finish_reason=e)]) for c, e in (("a", None), ("b", end))]
            stream = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
            self.assertEqual(answer_of(stream.encode(), True), (wanted, "m", None))

    def test_the_usage_is_read_even_from_a_cut_answer(self):
        usage = dict(prompt_tokens=5, completion_tokens=2)
        plain = dict(model="m", usage=usage, choices=[dict(message=dict(content="ab"), finish_reason="length")])
        self.assertEqual(answer_of(json.dumps(plain), False), (None, "m", usage))
        parts = [dict(model="m", choices=[dict(delta=dict(content="ab"), finish_reason="stop")]), dict(model="m", choices=[], usage=usage)]
        stream = "".join(f"data: {json.dumps(p)}\n\n" for p in parts) + "data: [DONE]\n\n"
        self.assertEqual(answer_of(stream.encode(), True), ("ab", "m", usage))


class Config(unittest.TestCase):
    def test_the_big_model_must_be_set(self):
        with self.assertRaisesRegex(ValueError, "big_model in the config needs model, key_env"):
            build(dict(big_model=dict(base_url="http://127.0.0.1:1/v1")), "")

    def test_a_missing_frugl_is_named_at_the_start(self):
        with tempfile.TemporaryDirectory() as folder:
            os.mkdir(os.path.join(folder, "model"))
            config = dict(state_dir="state", frugl="frugl/target/release/frugl", groups=[dict(match="a", model="model")],
                          big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None))
            with self.assertRaisesRegex(ValueError, "there is no program .*frugl/target/release/frugl"):
                build(config, folder)

    def test_a_port_that_is_taken_is_said_in_plain_words(self):
        with tempfile.TemporaryDirectory() as folder, LocalServer(("127.0.0.1", 0), BigHandler) as other:
            path = os.path.join(folder, "config.json")
            with open(path, "w") as f:
                json.dump(dict(port=other.server_port, state_dir="state", big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None)), f)
            done = subprocess.run([sys.executable, "-m", "promptjit", path], cwd=os.path.dirname(HERE), capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertIn(f'port {other.server_port} is taken by another program. Stop it or set "port" in {path} to another', done.stderr)

    def test_frugl_uses_the_gpu_of_this_computer(self):
        for platform, gpu in (("darwin", ["--backend", "metal"]), ("linux", ["--backend", "cuda"]), ("win32", [])):
            with mock.patch("sys.platform", platform):
                self.assertEqual(on_gpu(["--context", "1024"]), gpu + ["--context", "1024"])
                self.assertEqual(on_gpu(["--backend", "c"]), ["--backend", "c"])

    def test_the_address_of_the_example_is_refused(self):
        with open(os.path.join(os.path.dirname(HERE), "examples", "train.json")) as f:
            with self.assertRaisesRegex(ValueError, "base_url in the config is still the made-up one"):
                build(json.load(f), "")

    def test_a_missing_key_and_a_missing_nvcc_are_named_at_the_start(self):
        config = dict(big_model=dict(key_env="NO_SUCH_KEY"), train=dict(base="base"), frugl_args=["--backend", "cuda"])
        with mock.patch("shutil.which", return_value=None):
            key, nvcc = warnings_of(config)
            self.assertIn("NO_SUCH_KEY is not set", key)
            self.assertRegex(nvcc, "no nvcc.*A word model needs none")
            self.assertEqual(list(warnings_of(dict(big_model=dict(key_env=None), frugl_args=["--backend", "cuda"]))), [])
            self.assertEqual(list(warnings_of(dict(config, big_model=dict(key_env=None), train={}))), [])  # a word model needs no GPU
        with mock.patch("shutil.which", side_effect=lambda program, path=None: path and f"{path}/{program}"):
            self.assertIn('export PATH="$PATH:/usr/local/cuda/bin"', list(warnings_of(config))[1])
        with mock.patch("shutil.which", return_value="/usr/bin/nvcc"), mock.patch.dict(os.environ, NO_SUCH_KEY="x"):
            self.assertEqual(list(warnings_of(config)), [])

    def test_frugl_trains_only_where_it_can(self):
        config = dict(train=dict(base="base", after=2000, args=[], learn_from="own"))
        found = lambda *there: mock.patch("shutil.which", side_effect=lambda program, path=None: program in there and path is None)
        with mock.patch("sys.platform", "linux"), mock.patch("glob.glob", return_value=[]):
            with found("nvcc"):
                self.assertIn("no NVIDIA GPU", no_frugl(config))
                self.assertIsNone(no_frugl(dict(train={})))
                self.assertIsNone(no_frugl({}))
                self.assertIsNone(no_frugl(dict(train=dict(base="base", args=["--backend", "c"]))))
            with found("nvidia-smi"):
                self.assertIn("no nvcc", no_frugl(config))
            with found("nvidia-smi", "nvcc"):
                self.assertIsNone(no_frugl(config))
            with mock.patch("sys.platform", "darwin"), found():
                self.assertIsNone(no_frugl(config))
        self.assertEqual(words_only(config), dict(train=dict(learn_from="own")))

    @unittest.skipUnless(sys.platform == "linux" and no_frugl(dict(train=dict(base="b"))), "this computer has a GPU")
    def test_without_a_gpu_it_starts_with_a_word_model_and_says_so_once(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "config.json")
            base, lost = (os.path.join(folder, "state", "models", f"sorting-v{i}-20261201-101010") for i in (1, 2))
            for model in (base, lost):
                os.makedirs(model)
                os.utime(model, (0, 0))
            with open(path, "w") as f:  # neither frugl nor the weights of the base model are there
                json.dump(dict(port=0, state_dir="state", frugl="no-such-frugl", train=dict(base=base, after=2000), keep_days=1,
                               big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None)), f)
            process = subprocess.Popen([sys.executable, "-m", "promptjit", path], cwd=os.path.dirname(HERE), stdout=subprocess.PIPE, text=True)
            with process.stdout as out:
                self.assertIn("dashboard at", out.readline())
                process.terminate()
                rest = out.read()
            process.wait(15)
            self.assertEqual((os.path.isdir(base), os.path.isdir(lost)), (True, False))  # keep_days does not reach the base model
        self.assertEqual(rest.count("Note:"), 1, rest)
        self.assertIn("frugl trains nothing. A word model learns instead", rest)

    def test_a_base_model_that_is_not_all_there_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            config = dict(state_dir="state", frugl=sys.executable, big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None),
                          train=dict(base="."))
            with self.assertRaisesRegex(ValueError, 'no base model in .* Step 2 of "Let the tiny AI take over"'):
                build(config, folder)
            with open(os.path.join(folder, "tokenizer.json"), "w"):
                pass
            with self.assertRaisesRegex(ValueError, "has no weights. Download its model.safetensors"):
                build(config, folder)
        with open(os.path.join(os.path.dirname(HERE), "README.md")) as f:
            self.assertIn("\n### Let the tiny AI take over\n", f.read())

    def test_a_second_promptjit_in_the_same_folder_says_what_to_do(self):
        with tempfile.TemporaryDirectory() as folder:
            config = dict(state_dir="state", big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None))
            first = build(config, folder)
            try:
                with self.assertRaisesRegex(ValueError, 'another promptjit uses .*state. Stop it first or set "state_dir"'):
                    build(config, folder)
            finally:
                first.close()

    def test_an_address_without_v1_is_explained(self):
        with tempfile.TemporaryDirectory() as folder:
            proxy = build(dict(state_dir="state", big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None)), folder)
            server = serve(proxy, 0)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for method, path, why in (("POST", "/chat/completions", "ends with /v1"), ("GET", "/v1", "dashboard is at /"), ("GET", "/nothing", "/nothing")):
                    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
                    connection.request(method, path, "{}" if method == "POST" else None)
                    reply = connection.getresponse()
                    self.assertEqual(reply.status, 404)
                    self.assertTrue(json.loads(reply.read())["error"]["message"].endswith(why))
                    connection.close()
            finally:
                server.shutdown()
                server.server_close()
                proxy.close()

    def test_learn_from_must_be_all_or_own(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'learn_from must be "all" or "own"'):
                build(dict(state_dir="state", big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None), train=dict(learn_from="mine")), folder)

    def test_the_settings_for_frugl_need_a_base_model(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'after and args of train are for frugl and need "base"'):
                build(dict(state_dir="state", big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None), train=dict(after=500)), folder)

    def test_prices_must_be_numbers_and_have_no_default(self):
        with tempfile.TemporaryDirectory() as folder:
            big = dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None)
            for wrong, message in ((dict(big_model=dict(big, price=dict(input=3))), "needs \"input\" and \"output\""),
                                   (dict(big_model=dict(big, price=dict(input=3, output="15"))), "big_model.price.output must be a number"),
                                   (dict(big_model=big, local_cost_per_hour=-1), "local_cost_per_hour must be a number")):
                with self.assertRaisesRegex(ValueError, message):
                    build(dict(wrong, state_dir="state"), folder)
            proxy = build(dict(state_dir="state", big_model=big), folder)
            self.assertEqual((proxy.price, proxy.hourly), (None, None))
            proxy.close()
            proxy = build(dict(state_dir="state", big_model=dict(big, price=dict(input=3, output=15)), local_cost_per_hour=0.5), folder)
            self.assertEqual((proxy.price, proxy.hourly), (dict(input=3, output=15), 0.5))
            proxy.close()

    def test_private_and_no_hurry_must_be_true_or_false(self):
        with tempfile.TemporaryDirectory() as folder:
            for key in ("private", "no_hurry"):
                config = dict(state_dir="state", frugl=sys.executable, big_model=dict(base_url="http://127.0.0.1:1", model="m", key_env=None),
                              groups=[{"match": "x", key: "yes"}])
                with self.assertRaisesRegex(ValueError, f"{key} of a group must be true or false"):
                    build(config, folder)
            proxy = build(dict(config, groups=[dict(match="x", no_hurry=True)]), folder)
            self.assertEqual([s.no_hurry for s in proxy.settings], [True])
            proxy.close()

    def test_fixed_headers_refuse_authorization(self):
        with tempfile.TemporaryDirectory() as folder:
            big = dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None)
            for headers, message in (({"Authorization": "Bearer x"}, "must not hold Authorization"),
                                     ({"authorization": "Bearer x"}, "must not hold Authorization"),
                                     ({"x-a": 1}, "must be an object of header names"), (["x-a"], "must be an object of header names")):
                with self.assertRaisesRegex(ValueError, message):
                    build(dict(state_dir="state", big_model=dict(big, headers=headers)), folder)
            proxy = build(dict(state_dir="state", big_model=dict(big, headers={"x-nexus-providers": "fireworks"})), folder)
            self.assertEqual(proxy.big.headers, {"x-nexus-providers": "fireworks"})
            proxy.close()

    def test_the_nexus_example_loads_and_does_not_train(self):
        with open(os.path.join(os.path.dirname(HERE), "examples", "nexus.json")) as f:
            config = json.load(f)
        big = config["big_model"]
        self.assertEqual((big["base_url"], big["model"], big["key_env"], big["headers"]),
                         ("https://api.fireworks.ai/inference/v1", "auto", "FIREWORKS_API_KEY", {"x-nexus-providers": "fireworks"}))
        self.assertNotIn("train", config)
        self.assertNotIn("price", big)
        self.assertEqual(len(config["groups"]), 1)


class WhenToTrain(unittest.TestCase):
    def test_the_next_training_waits_for_new_messages(self):
        entry = Entry(Settings("all", "", 0.05, Guard(), None, None), SYSTEM, 0, None)
        self.assertEqual(entry.train_at(2000, 500), 2000)
        entry.training, entry.before_wait = dict(state="swapped in", messages=2100), 2700
        self.assertEqual(entry.train_at(2000, 500), 4200)  # its model was refused in the shadow phase
        entry.group.proof = dict(calls=150)
        self.assertEqual(entry.train_at(2000, 500), 3200)  # its model served and was moved back
        entry.training["state"] = "refused"
        self.assertEqual(entry.train_at(2000, 500), 4200)
        entry.training["state"] = "failed"
        self.assertIsNone(entry.train_at(2000, 500))


class FullDisk(unittest.TestCase):
    def test_the_app_gets_the_big_answer_when_the_log_fails(self):
        class Store:
            groups = imported_groups = latest_requests = totals = dict
            imported = staticmethod(lambda group=None: [])
            def call(self, *args, **more):
                raise sqlite3.OperationalError("disk is full")

        class Small:
            model = "m"
            version = staticmethod(lambda: "1")
            ask = staticmethod(lambda request, within: ("a", 0.0, None))
            start = staticmethod(lambda: None)

        class App:
            answered = 0

            @classmethod
            def forward(cls, method, path, body, request=None, noted=None):
                try:
                    noted(200, None, None, None)
                finally:  # the app gets its answer even when the call cannot be logged
                    cls.answered += 1

        proxy = Proxy(None, Store(), [], Settings("all", "", 0.05, Guard({"allowed": ["a"]}), "m", None),
                      lambda folder: Small(), hot_after=0)
        body = json.dumps(dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content="a")])).encode()
        for phase in ("shadow", "live"):
            with self.assertRaises(sqlite3.Error):  # raised after the app got its answer
                proxy.chat(body, {}, App)
            next(iter(proxy.entries.values())).group.go_live(0.5, 0.1)
        self.assertEqual(App.answered, 2)

        with tempfile.TemporaryDirectory() as folder:  # the audit log cannot be written when the group moves back
            Store.call = lambda *args, **more: 1
            Store.save = Store.point = lambda *args: None
            App.answer = None  # the small model must not answer
            proxy = Proxy(None, Store(), [], Settings("all", "", 0.05, Guard({"allowed": ["a"]}), "m", None),
                          lambda folder: Small(), hot_after=0, state_dir=folder)
            proxy.chat(body, {}, App)
            group = next(iter(proxy.entries.values())).group
            group.go_live(-1, 0.1)
            group.score = 100  # one more unsure call pauses it
            with mock.patch("os.fsync", side_effect=OSError("disk is full")):
                proxy.chat(body, {}, App)
            self.assertEqual((App.answered, group.phase), (4, "shadow"))
            proxy.chat(body, {}, App)  # the disk has room again
            with open(os.path.join(folder, "audit.jsonl")) as f:
                self.assertEqual([json.loads(line)["phase"] for line in f], ["shadow", "live", "shadow"])
            self.assertEqual(verify(os.path.join(folder, "audit.jsonl"))[2], [])

    def test_the_connection_stays_open_when_the_log_fails(self):
        class Store:
            groups = imported_groups = latest_requests = totals = dict
            imported = staticmethod(lambda group=None: [])
            def call(self, *args, **more):
                raise sqlite3.OperationalError("disk is full")

        big = LocalServer(("127.0.0.1", 0), BigHandler)
        big.daemon_threads, big.seen, big.cost = True, [], None
        proxy = Proxy(Big(f"http://127.0.0.1:{big.server_port}/v1", None, 5), Store(), [], Settings("all", "", 0.05, Guard({"allowed": ["a"]}), None, None),
                      None)
        server = serve(proxy, 0)
        for one in (big, server):
            threading.Thread(target=one.serve_forever, args=(0.01,), daemon=True).start()
            self.addCleanup(one.server_close)
            self.addCleanup(one.shutdown)
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
        self.addCleanup(connection.close)
        screen, full = io.StringIO(), mock.Mock(write=mock.Mock(side_effect=OSError("disk is full")))  # the screen can be a file on the same disk
        sock = None
        for out in (screen, full):
            with contextlib.redirect_stdout(out):
                for _ in range(3):
                    connection.request("POST", "/v1/chat/completions", json.dumps(dict(messages=[dict(role="system", content=SYSTEM),
                                                                                                 dict(role="user", content="a")])))
                    sock = sock or connection.sock
                    self.assertEqual(json.loads(connection.getresponse().read())["choices"][0]["message"]["content"], "a")
                time.sleep(0.1)
                self.assertIs(connection.sock, sock)
        full.write.assert_called()
        self.assertEqual(set(screen.getvalue().splitlines()), {"promptjit: a call was answered but not logged: disk is full"})


class OverTheDailySpend(unittest.TestCase):
    def test_a_skipped_check_is_no_result_and_new_answers_still_move_back(self):
        small = mock.Mock(model="m", version=lambda: "1", ask=lambda request, within: (request["messages"][-1]["content"].split()[0], 0.0, None))
        store = mock.Mock(groups=dict, imported_groups=dict, imported=lambda group=None: [])
        proxy = Proxy(None, store, [], Settings("all", "", 0.05, Guard({"allowed": ["a", "b", "c"]}), "m", None), lambda folder: small, hot_after=0)
        app = mock.Mock(forward=mock.Mock(side_effect=lambda method, path, body, request=None, noted=None: noted(502, None, None, None)))

        def ask(text):
            proxy.chat(json.dumps(dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)])).encode(), {}, app)
        ask("a")  # makes the group
        group = next(iter(proxy.entries.values())).group
        group.go_live(0.5, 0.1, {"a": 300, "b": 300})
        proxy.spend, proxy.rng = mock.Mock(over=lambda: True), mock.Mock(random=lambda: 0.0)  # it would check every answer
        for i in range(20):
            ask("ab"[i % 2])
        self.assertEqual((group.local, group.checks, group.checked, group.new_score), (20, [], 0, 0.0))
        for _ in range(3):  # each new answer counts once
            self.assertEqual(group.phase, "live")
            ask("c")
        self.assertEqual((group.phase, group.checks, group.checked), ("waiting", [], 0))
        self.assertIn("never gave in its trial", group.moves[-1][2])
        self.assertEqual(app.forward.call_count, 1)  # only the call that made the group


class UnsureCalls(unittest.TestCase):
    def test_the_engine_learns_whether_both_answers_were_the_same(self):
        small = mock.Mock(model="m", version=lambda: "1", ask=lambda request, within: ("a", 0.9, None))
        store = mock.Mock(groups=dict, imported_groups=dict, imported=lambda group=None: [])
        proxy = Proxy(None, store, [], Settings("all", "", 0.05, Guard({"allowed": ["a", "b"]}), "m", None), lambda folder: small, hot_after=0)
        replies = iter(["a", "a", "b", "a", None])  # the last call gets no answer
        app = mock.Mock(forward=lambda method, path, body, request=None, noted=None: noted(200, next(replies), "big", None))
        body = json.dumps(dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content="a")])).encode()
        proxy.chat(body, {}, app)  # makes the group
        proxy.shadows.shutdown(wait=True)
        group = next(iter(proxy.entries.values())).group
        group.go_live(0.5, 0.9)
        group.proved, group.live_calls = True, FIRST
        for _ in range(4):
            proxy.chat(body, {}, app)
        self.assertEqual((group.phase, group.passed, group.checked), ("live", [3, 1, 0.0], 0))


class WaitForTheSmallModel(unittest.TestCase):
    def test_a_call_may_wait_as_long_as_the_big_model_takes(self):
        for no_hurry in (False, True):
            asked = []  # the time that each call to the small model may take
            small = mock.Mock(model="m", version=lambda: "1", ask=lambda request, within: asked.append(within) or ("a", 0.0, None))
            store = mock.Mock(groups=dict, imported_groups=dict, imported=lambda group=None: [])
            proxy = Proxy(None, store, [], Settings("all", "", 0.05, Guard({"allowed": ["a"]}), "m", None, no_hurry=no_hurry),
                          lambda folder: small, hot_after=0)
            app = mock.Mock(forward=lambda method, path, body, request=None, noted=None: time.sleep(0.05) or noted(200, "a", "big", None))
            body = json.dumps(dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content="a")])).encode()
            for _ in range(3):
                proxy.chat(body, {}, app)
            proxy.shadows.shutdown(wait=True)
            next(iter(proxy.entries.values())).group.go_live(0.5, 0.1)
            proxy.rng = mock.Mock(random=lambda: 1.0)  # no check
            proxy.chat(body, {}, app)
            if no_hurry:
                self.assertEqual(asked, [None] * 4)
            else:
                self.assertEqual(asked[0], 0.0)  # the big model's time is not known yet
                self.assertTrue(0.05 <= asked[3] < 1, asked)


class Servers(unittest.TestCase):
    def test_the_servers_start_without_looking_up_a_host_name(self):
        with mock.patch("socket.getfqdn", side_effect=AssertionError("looked up a host name")):
            for server in (serve(None, 0), demo.serve(0)):
                server.server_close()
                self.assertEqual(server.server_name, "127.0.0.1")


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    unittest.main()
