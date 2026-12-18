"""Sharing one promptjit with a team: team keys, --host and calls a minute."""
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from promptjit.__main__ import access_of, build
from promptjit.access import Access, Rate, digest, loopback, read_keys

from .test_proxy import HERE, KEY, ProxyTest

SEARCH, SUPPORT = "pj-search-0123456789abcdef", "pj-support-0123456789abcdef"
TEAMS = f"# team key\nsearch  {SEARCH}\n\nsupport {SUPPORT}\n"


def keys_from(text):
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "teams")
        with open(path, "w") as f:
            f.write(text)
        return read_keys(path)


class Keys(unittest.TestCase):
    def test_a_text_file_and_a_json_file_give_the_same_teams(self):
        self.assertEqual(keys_from(TEAMS), {digest(SEARCH): "search", digest(SUPPORT): "support"})
        self.assertEqual(keys_from(json.dumps(dict(search=SEARCH, support=SUPPORT))), keys_from(TEAMS))

    def test_only_the_digests_are_kept(self):
        self.assertNotIn(SEARCH, repr(keys_from(TEAMS)))

    def test_a_wrong_file_is_named_with_its_line(self):
        for text, message in ((f"search {SEARCH}\nsupport\n", "line 2 .* must be a team and its key"),
                              ("search short\n", "line 1 .* at least 16 characters"),
                              (f"search {SEARCH}\nsupport {SEARCH}\n", "line 2 .* is there twice"),
                              (f"search {SEARCH}\nsearch {SUPPORT}\n", "line 2 .* has a key already"),
                              ('{"search": 12345678901234567890}', "team 'search' .* at least 16 characters"),
                              ("{nope", "no JSON object"),
                              ("# nobody yet\n", "has no keys")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                keys_from(text)

    def test_a_key_is_found_only_as_a_bearer_key(self):
        access = Access(keys_from(TEAMS))
        self.assertEqual([access.team(h) for h in (f"Bearer {SEARCH}", f"bearer  {SUPPORT} ", f"Basic {SEARCH}", SEARCH, "Bearer ", None,
                                                   f"Bearer {SEARCH}x")],
                         ["search", "support", None, None, None, None, None])


class Limits(unittest.TestCase):
    def test_each_team_gets_its_own_calls_a_minute(self):
        now = [1000.0]
        rate = Rate(2, lambda: now[0])
        self.assertEqual([rate.wait("a"), rate.wait("a"), rate.wait("a"), rate.wait("b")], [0, 0, 60, 0])
        now[0] += 59.5
        self.assertEqual(rate.wait("a"), 1)
        now[0] += 0.5
        self.assertEqual([rate.wait("a"), rate.wait("a"), rate.wait("a")], [0, 0, 60])

    def test_loopback_addresses(self):
        self.assertEqual([loopback(h) for h in ("127.0.0.1", "127.0.0.2", "::1", "localhost", "0.0.0.0", "::", "10.0.0.5", "example.com")],
                         [True, True, True, True, False, False, False, False])


class Config(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write(TEAMS)

    def tearDown(self):
        self.folder.cleanup()

    def test_beyond_this_computer_needs_keys_or_no_auth(self):
        with self.assertRaisesRegex(ValueError, "--host 0.0.0.0 lets other computers in. Set team_keys .* Or add --no-auth"):
            access_of({}, self.folder.name, "0.0.0.0", False)
        self.assertEqual(access_of({}, self.folder.name, "0.0.0.0", True).local, False)
        self.assertEqual(access_of({}, self.folder.name, "127.0.0.1", False).local, True)
        keyed = access_of(dict(team_keys="teams.txt", calls_per_minute=5), self.folder.name, "0.0.0.0", False)
        self.assertEqual((sorted(keyed.keys.values()), keyed.rate.most), (["search", "support"], 5))
        with self.assertRaisesRegex(ValueError, "does not go with team_keys"):
            access_of(dict(team_keys="teams.txt"), self.folder.name, "0.0.0.0", True)
        for rate in (0, 1.5, "5"):
            with self.subTest(rate), self.assertRaisesRegex(ValueError, "calls_per_minute must be a whole number"):
                access_of(dict(calls_per_minute=rate), self.folder.name, "127.0.0.1", False)

    def test_team_keys_need_the_big_models_own_key(self):
        big = dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None)
        with self.assertRaisesRegex(ValueError, "team_keys needs the big model's key"):
            build(dict(state_dir="state", big_model=big, team_keys="teams.txt"), self.folder.name)

class Shared(ProxyTest):
    """promptjit with team keys, over real sockets."""

    def start(self, wait=False, **more):
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write(TEAMS)
        super().start(wait, **dict(dict(team_keys="teams.txt"), **more))

    def needs_key(self, method, path, body=None):
        """Asks without a key and with wrong ones, then with a right one. Returns (status, body) of that."""
        self.start()
        for key in (None, "pj-nobody-0123456789abcdef", SEARCH + "x"):
            self.key = key
            status, headers, reply = self.http(method, path, body)
            self.assertEqual((status, headers.get("WWW-Authenticate")), (401, "Bearer"), (key, reply))
            self.assertEqual(json.loads(reply)["error"]["code"], "invalid_api_key")
        status, _, reply = self.http(method, path, body, {"Authorization": f"Basic {SEARCH}"})
        self.assertEqual(status, 401)
        self.key = SEARCH
        status, _, reply = self.http(method, path, body)
        return status, reply

    def chat_body(self, text="hello there", system="Sort the message."):
        return json.dumps(dict(model="auto", messages=[dict(role="system", content=system), dict(role="user", content=text)]))

    def team_of_calls(self):
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        try:
            return db.execute("SELECT served, team FROM calls ORDER BY id").fetchall()
        finally:
            db.close()

    def test_the_page_needs_no_key_and_holds_no_data(self):
        self.start()
        status, headers, page = self.http("GET", "/")
        self.assertEqual((status, headers["Content-Type"]), (200, "text/html; charset=utf-8"))
        self.assertIn(b'id="login"', page)

    def test_status_needs_a_key(self):
        status, reply = self.needs_key("GET", "/status")
        self.assertEqual(status, 200)
        self.assertIn("groups", json.loads(reply))

    def test_history_needs_a_key(self):
        status, reply = self.needs_key("GET", "/history")
        self.assertEqual(status, 200)
        self.assertIn("groups", json.loads(reply))

    def test_train_needs_a_key(self):
        status, reply = self.needs_key("POST", "/train", b"{}")
        self.assertEqual((status, json.loads(reply)["error"]["message"]), (409, "the config has no train part"))

    def test_chat_needs_a_key_and_the_big_model_gets_its_own(self):
        status, reply = self.needs_key("POST", "/v1/chat/completions", self.chat_body())
        self.assertEqual((status, json.loads(reply)["choices"][0]["message"]["content"]), (200, "hello"))
        self.assertEqual([headers["Authorization"] for _, headers, _ in self.big.seen], [f"Bearer {KEY}"])
        self.key = SUPPORT
        self.assertEqual(self.http("POST", "/v1/chat/completions", self.chat_body("again"))[0], 200)
        self.stop()
        self.assertEqual(self.team_of_calls(), [("big", "search"), ("big", "support")])

    def test_other_calls_to_the_big_model_need_a_key(self):
        status, reply = self.needs_key("GET", "/v1/models")
        self.assertEqual((status, json.loads(reply)["data"][0]["id"]), (200, "big-1"))
        self.key = SEARCH
        self.assertEqual(self.http("POST", "/v1/responses", self.chat_body())[0], 200)
        self.assertEqual([(path, headers["Authorization"]) for path, headers, _ in self.big.seen], [("/inference/v1/responses", f"Bearer {KEY}")])

    def test_an_unknown_path_needs_a_key(self):
        status, _ = self.needs_key("GET", "/nothing")
        self.assertEqual(status, 404)

    def test_a_front_proxy_may_pass_on_its_own_host_name(self):
        self.start()
        self.key = SEARCH
        self.assertEqual(self.http("GET", "/status", headers={"Host": "promptjit.example.com"})[0], 200)

    def test_listening_beyond_this_computer_with_keys(self):
        self.start(args=["--host", "0.0.0.0"])
        self.assertEqual(self.http("GET", "/status", headers={"Host": "10.0.0.5:8400"})[0], 401)
        self.key = SEARCH
        self.assertEqual(self.http("GET", "/status", headers={"Host": "10.0.0.5:8400"})[0], 200)

    def test_listening_beyond_this_computer_without_keys(self):
        result = self.run_promptjit(dict(), "--host", "0.0.0.0")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--host 0.0.0.0 lets other computers in", result.stderr)
        ProxyTest.start(self, wait=False, args=["--host", "0.0.0.0", "--no-auth"])
        self.assertEqual(self.http("GET", "/status", headers={"Host": "10.0.0.5:8400"})[0], 200)
        self.assertEqual(self.http("GET", "/status", headers={"Host": "10.0.0.5:8400", "Origin": "http://10.0.0.5:8400"})[0], 200)
        self.assertEqual(self.http("POST", "/v1/chat/completions", self.chat_body(), {"Origin": "https://evil.example"})[0], 403)

    def test_team_keys_without_the_big_models_key_do_not_start(self):
        result = self.run_promptjit(dict(team_keys="teams.txt"), env=dict(BIG_KEY=""))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("team_keys needs the big model's key", result.stderr)

    def run_promptjit(self, config, *args, env=None, command=()):
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write(TEAMS)
        path = self.write_config(**config)
        return subprocess.run([sys.executable, "-m", "promptjit", path, *args, *command], cwd=os.path.dirname(HERE), capture_output=True,
                              text=True, timeout=30, env={**os.environ, "BIG_KEY": KEY, **(env or {})})

    def test_the_train_command_sends_the_key_from_the_environment(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.start(port=port)
        result = self.run_promptjit(dict(port=port), command=["train"], env=dict(PROMPTJIT_KEY=""))
        self.assertIn("needs a team key. Put one in the environment as PROMPTJIT_KEY", result.stderr)
        result = self.run_promptjit(dict(port=port), command=["train"], env=dict(PROMPTJIT_KEY=SUPPORT))
        self.assertIn("the config has no train part", result.stderr)

    def test_each_team_gets_its_calls_a_minute(self):
        self.start(calls_per_minute=2)
        self.key = SEARCH
        self.assertEqual([self.http("POST", "/v1/chat/completions", self.chat_body(f"word{i}"))[0] for i in range(2)], [200, 200])
        status, headers, reply = self.http("POST", "/v1/chat/completions", self.chat_body("word3"))
        self.assertEqual((status, json.loads(reply)["error"]["code"], json.loads(reply)["error"]["type"]), (429, "rate_limit_exceeded", "requests"))
        self.assertLessEqual(int(headers["Retry-After"]), 60)
        self.assertEqual(self.http("GET", "/status")[0], 200)  # the dashboard does not count
        self.key = SUPPORT
        self.assertEqual(self.http("POST", "/v1/chat/completions", self.chat_body("word4"))[0], 200)
        self.assertEqual(len(self.big.seen), 3)


if __name__ == "__main__":
    unittest.main()
