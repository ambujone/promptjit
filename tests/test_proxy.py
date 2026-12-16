"""The whole proxy over real sockets, with a made-up big model and tests/fake_frugl.py as the local server."""
import http.client
import http.server
import json
import os
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from promptjit.__main__ import build
from promptjit.guard import Guard
from promptjit.proxy import Proxy, Settings

HERE = os.path.dirname(os.path.abspath(__file__))
KEY = "secret-key-123"
SYSTEM = "Sort the message."


class BigHandler(http.server.BaseHTTPRequestHandler):
    """Answers with the first word of the message. Other words choose what goes wrong."""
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
        text = request["messages"][-1]["content"]
        if "limited" in text:
            return self.send(429, b'{"error": {"message": "slow down"}}', Content_Type="application/json", Retry_After="7", X_Trace="t1")
        if "hang" in text:
            time.sleep(2)
        answer = text.split()[0]
        if not request.get("stream"):
            reply = dict(id="b1", object="chat.completion", model="big-1", extra={"kept": 1},
                         choices=[dict(index=0, message=dict(role="assistant", content=answer), finish_reason="stop")])
            return self.send(200, json.dumps(reply).encode(), Content_Type="application/json")
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        parts = [dict(delta=dict(content=c), index=0, finish_reason=None) for c in answer] + [dict(delta={}, index=0, finish_reason="stop")]
        for i, part in enumerate(parts):
            if "cut" in text and i == 2:
                self.close_connection = True
                return
            data = b"data: " + json.dumps(dict(model="big-1", choices=[part])).encode() + b"\n\n"
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
            if "gradual" in text:
                time.sleep(0.2)
        self.wfile.write(b"e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n")


class ProxyTest(unittest.TestCase):
    def setUp(self):
        self.big = http.server.ThreadingHTTPServer(("127.0.0.1", 0), BigHandler)
        self.big.daemon_threads = True
        self.big.seen = []
        threading.Thread(target=self.big.serve_forever, daemon=True).start()
        self.folder = tempfile.TemporaryDirectory()
        self.model = os.path.join(os.path.realpath(self.folder.name), "model")
        os.mkdir(self.model)
        self.write_model("1")
        self.process = None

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

    def start(self, wait=True, **more):
        config = dict(port=0, state_dir="state", hot_after=5, local_timeout=1, frugl=os.path.join(HERE, "fake_frugl.py"), frugl_args=[],
                      big_model=dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=1),
                      groups=[dict(name="sorting", match="Sort the", model="model")])
        path = os.path.join(self.folder.name, "config.json")
        with open(path, "w") as f:
            json.dump(dict(config, **more), f)
        self.process = subprocess.Popen([sys.executable, "-m", "promptjit", path], cwd=os.path.dirname(HERE), stdout=subprocess.PIPE,
                                        env=dict(os.environ, BIG_KEY=KEY), text=True)
        line = self.process.stdout.readline()
        self.port = int(line.split("127.0.0.1:")[1].split("/")[0])
        if wait:
            self.wait(self.small_runs)

    def small_runs(self):
        return self.status()["local_servers"][self.model]["running"]

    def stop(self, how=signal.SIGTERM):
        self.process.send_signal(how)
        self.process.wait(15)
        self.process.stdout.close()
        self.process = None

    def wait(self, true, seconds=15):
        end = time.time() + seconds
        while not true():
            self.assertLess(time.time(), end, "waited too long")
            time.sleep(0.02)

    def http(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            connection.request(method, path, body, dict({"Content-Type": "application/json"}, **(headers or {})))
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

    def group(self):
        return self.status()["groups"][0]

    def word(self, i):
        """A separate message for each number. Digits do not count, so it uses letters."""
        return "".join(chr(97 + int(c)) for c in str(i)) + " please"

    def take_over(self):
        """Sends calls until the small model takes over. Returns the number of calls."""
        for i in range(1, 2000):
            text, small = self.answer(self.word(i))
            self.assertEqual(text, self.word(i).split()[0])
            if small:
                return i
            if i % 20 == 0:  # let the shadow calls catch up
                before = self.group()["shadow_progress"]
                self.wait(lambda: self.group()["phase"] != "shadow" or self.group()["shadow_progress"]["calls"] % 5 == 0 or
                          self.group()["shadow_progress"] != before)
        self.fail(f"no takeover: {self.status()}")


class Passing(ProxyTest):
    def test_request_and_reply_are_unchanged(self):
        self.start()
        body = b'{"model":"auto",  "messages":[{"role":"system","content":"Other"},{"role":"user","content":"hi"}],"new_field":{"x":[1]}}'
        status, _, reply = self.http("POST", "/v1/chat/completions", body, {"Authorization": "Bearer app-key"})
        path, headers, sent = self.big.seen[0]
        self.assertEqual((status, path, sent), (200, "/inference/v1/chat/completions", body))
        self.assertEqual(headers["Authorization"], f"Bearer {KEY}")
        self.assertEqual(json.loads(reply)["extra"], {"kept": 1})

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

    def test_a_cut_stream_is_no_sample(self):
        self.start()
        for i in range(8):
            _, _, body = self.ask(self.word(i + 100) + " cut", stream=True)
            self.assertNotIn(b"[DONE]", body)
        self.assertEqual(self.answer("last")[0], "last")
        self.wait(lambda: (self.group()["shadow_progress"] or {}).get("calls") == 1)

    def test_models_bad_json_and_strangers(self):
        self.start()
        self.assertEqual(json.loads(self.http("GET", "/v1/models")[2])["data"][0]["id"], "big-1")
        self.assertEqual(self.http("GET", "/nothing")[0], 404)
        self.assertEqual(self.http("GET", "/status", headers={"Host": "evil.example"})[0], 403)
        self.assertEqual(self.http("POST", "/v1/chat/completions", b"{}", {"Origin": "https://evil.example"})[0], 403)


class Compiling(ProxyTest):
    def test_takeover_fallback_and_move_back(self):
        self.start()
        self.take_over()
        group = self.group()
        self.assertEqual([(m["phase"]) for m in group["moves"]], ["shadow", "live"])
        self.assertLessEqual(group["takeover_proof"]["bound"], 0.05)
        self.assertGreaterEqual(group["takeover_proof"]["separate"], 150)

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

    def test_status(self):
        self.start()
        self.take_over()
        self.answer("word unsure")
        status = self.status()
        group = status["groups"][0]
        self.assertEqual(set(group), {"id", "name", "phase", "limit", "calls", "local", "big", "unsure_share", "checked_error", "takeover_proof",
                                      "shadow_progress", "wrong_means", "model", "moves"})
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

    def test_the_local_server_dies_and_comes_back(self):
        self.start()
        self.take_over()
        self.assertEqual(self.answer("word die"), ("word", False))
        self.assertEqual(self.answer("next"), ("next", False))
        self.assertEqual(self.group()["phase"], "live")
        self.wait(self.small_runs)
        self.assertEqual(self.answer("again"), ("again", True))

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

    def test_a_crash_keeps_the_state_and_a_new_model_starts_over(self):
        self.start()
        self.take_over()
        before = self.group()
        self.stop(signal.SIGKILL)  # leaves the local server running
        with open(os.path.join(self.folder.name, "state", next(f for f in os.listdir(os.path.join(self.folder.name, "state")) if f.endswith(".pid")))) as f:
            leftover = int(f.read())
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
        names = [os.path.join(self.folder.name, "state", f) for f in os.listdir(os.path.join(self.folder.name, "state"))]
        for name in names + [os.path.join(self.model, "seen.txt")]:
            with open(name, "rb") as f:
                self.assertNotIn(KEY.encode(), f.read(), name)


class Config(unittest.TestCase):
    def test_the_big_model_must_be_set(self):
        with self.assertRaisesRegex(ValueError, "big_model in the config needs model, key_env"):
            build(dict(big_model=dict(base_url="http://127.0.0.1:1/v1")), "")


class FullDisk(unittest.TestCase):
    def test_the_app_gets_the_big_answer_when_the_log_fails(self):
        class Store:
            groups = dict
            def call(self, *args):
                raise sqlite3.OperationalError("disk is full")

        class Small:
            model = "m"
            version = staticmethod(lambda: "1")
            ask = staticmethod(lambda request: ("a", 0.0, None))

        class App:
            answered = 0

            @classmethod
            def forward(cls, *args):
                cls.answered += 1
                return 200, None, None

        proxy = Proxy(None, Store(), [], Settings("all", "", 0.05, Guard({"allowed": ["a"]}), Small(), None), hot_after=0)
        body = json.dumps(dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content="a")])).encode()
        for phase in ("shadow", "live"):
            with self.assertRaises(sqlite3.Error):  # raised after the app got its answer
                proxy.chat(body, {}, App)
            next(iter(proxy.entries.values())).group.go_live(0.5, 0.1)
        self.assertEqual(App.answered, 2)


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


if __name__ == "__main__":
    unittest.main()
