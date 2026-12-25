"""Sharing one promptjit with a team: team keys, --host, calls a minute and the big model's spend for each day."""
import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from promptjit.__main__ import access_of, build, import_logs
from promptjit.access import DAY, Access, Rate, Spend, digest, loopback, read_keys
from promptjit.big import read_key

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
        self.assertEqual(keys_from(TEAMS), ({digest(SEARCH): "search", digest(SUPPORT): "support"}, []))
        self.assertEqual(keys_from(json.dumps(dict(search=SEARCH, support=SUPPORT))), keys_from(TEAMS))

    def test_a_text_file_and_a_json_file_mark_the_same_admins(self):
        marked = keys_from(f"search {SEARCH}\nsupport  {SUPPORT}  admin\n")
        self.assertEqual(marked, ({digest(SEARCH): "search", digest(SUPPORT): "support"}, ["support"]))
        self.assertEqual(keys_from(json.dumps(dict(search=SEARCH, support=dict(key=SUPPORT, admin=True)))), marked)
        self.assertEqual(keys_from(json.dumps(dict(search=dict(key=SEARCH), support=dict(key=SUPPORT, admin=False)))), keys_from(TEAMS))

    def test_only_the_digests_are_kept(self):
        self.assertNotIn(SEARCH, repr(keys_from(TEAMS)))

    def test_a_wrong_file_is_named_with_its_line(self):
        for text, message in ((f"search {SEARCH}\nsupport\n", "line 2 .* must be a team and its key"),
                              (f"search {SEARCH} admn\n", "line 1 .* Only the word admin may follow"),
                              (f"search {SEARCH} admin too\n", "line 1 .* Only the word admin may follow"),
                              (json.dumps(dict(search=dict(key=SEARCH, admin="yes"))), "team 'search' .* true or false"),
                              (json.dumps(dict(search=dict(key=SEARCH, admn=True))), "team 'search' .* may hold only"),
                              (json.dumps(dict(search=dict(admin=True))), "team 'search' .* at least 16 characters"),
                              ("search short\n", "line 1 .* at least 16 characters"),
                              (f"search {SEARCH}\nsupport {SEARCH}\n", "line 2 .* is there twice"),
                              (f"search {SEARCH}\nsearch {SUPPORT}\n", "line 2 .* has a key already"),
                              ('{"search": 12345678901234567890}', "team 'search' .* at least 16 characters"),
                              ("{nope", "no JSON object"),
                              ("# nobody yet\n", "has no keys")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, message):
                keys_from(text)

    def test_a_key_is_found_only_as_a_bearer_key(self):
        access = Access(keys_from(TEAMS)[0])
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

    def test_the_spend_starts_again_each_day(self):
        now = [3 * DAY + 100]
        spend = Spend(1.0, 0.75, lambda: now[0])
        self.assertFalse(spend.over())
        spend.add(0.25)
        self.assertTrue(spend.over())
        self.assertEqual(spend.seconds_left(), DAY - 100)
        now[0] = 4 * DAY
        self.assertFalse(spend.over())
        self.assertEqual(Spend.start_of_today(4 * DAY + 5), 4 * DAY)

    def test_a_call_holds_its_dollars_until_its_cost_is_known(self):
        spend = Spend(1.0, 0.5)
        call = spend.hold(0.5)
        self.assertTrue(spend.over())  # a call at the same time sees them
        spend.add(0.25, call)
        spend.add(0.0, call)  # once only
        self.assertEqual((spend.over(), spend.spent, spend.held), (False, 0.75, {}))

    def test_a_key_that_no_header_can_hold_stops_the_start_and_is_not_shown(self):
        for key in ("secret-one\nsecret-two", "secret\u2013one"):
            with self.subTest(key), mock.patch.dict(os.environ, BIG_KEY=key), self.assertRaises(ValueError) as error:
                read_key("BIG_KEY", None)
            self.assertIn("in BIG_KEY holds a line break", str(error.exception))
            self.assertNotIn("secret", str(error.exception))
        with mock.patch.dict(os.environ, BIG_KEY=" good-key\n"):
            self.assertEqual(read_key("BIG_KEY", None), "good-key")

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

    def test_a_match_that_redaction_hides_stops_the_start_and_an_import(self):
        config = dict(state_dir="state", big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None),
                      groups=[dict(match="Questions go to hr@example.com", private=True)])
        log = os.path.join(self.folder.name, "calls.jsonl")
        with open(log, "w") as f:
            f.write('{"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}')
        for start in (lambda: build(config, self.folder.name).close(), lambda: import_logs(config, self.folder.name, [log])):
            with self.assertRaisesRegex(ValueError, "Use other words of the system prompt"):
                start()

    def test_team_keys_need_the_big_models_own_key_and_a_spend_cap_needs_a_price(self):
        big = dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None)
        for key_env, message in ((None, "goes on to the big model$"), ("NO_KEY_HERE", "NO_KEY_HERE is not set here. Run export NO_KEY_HERE=")):
            with self.subTest(key_env), self.assertRaisesRegex(ValueError, "team_keys needs the big model's key .*" + message):
                build(dict(state_dir="state", big_model=dict(big, key_env=key_env), team_keys="teams.txt"), self.folder.name)
        priced = dict(big, price=dict(input=1, output=1))
        for wrong, message in ((dict(spend_per_day=5), "spend_per_day needs big_model.price .* such as \"price\": {\"input\""),
                               (dict(spend_per_day=0, big_model=priced), "spend_per_day must be a number of dollars"),
                               (dict(spend_per_day="5", big_model=priced), "spend_per_day must be a number of dollars")):
            with self.subTest(wrong), self.assertRaisesRegex(ValueError, message):
                build(dict(dict(state_dir="state", big_model=big), **wrong), self.folder.name)


class Shared(ProxyTest):
    """promptjit with team keys, over real sockets."""
    teams = TEAMS

    def start(self, wait=False, **more):
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write(self.teams)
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

    def test_approve_rollback_and_models_need_a_key_and_the_audit_log_names_the_team(self):
        self.start()
        for method, path, body in (("POST", "/approve", "{}"), ("POST", "/rollback", '{"to": "big"}'), ("GET", "/models", None)):
            self.assertEqual(self.http(method, path, body)[0], 401)
        self.assertEqual([e["event"] for e in self.audit()], ["settings"])
        self.key = SUPPORT
        self.http("POST", "/v1/chat/completions", self.chat_body())
        self.assertEqual(self.http("GET", "/models")[0], 200)
        self.assertEqual(self.http("POST", "/approve", "{}")[0], 409)  # nothing waits yet
        self.assertEqual(self.http("POST", "/rollback", '{"to": "big"}')[0], 200)
        self.assertEqual((self.audit()[-1]["event"], self.audit()[-1]["team"]), ("rollback", "support"))
        self.assertTrue(json.loads(self.http("GET", "/models")[2])["groups"][0]["held"])

    def test_only_an_admin_may_train_approve_and_roll_back(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.teams = TEAMS.replace(SUPPORT, SUPPORT + " admin")
        self.start(port=port)
        self.key = SEARCH
        self.assertEqual(self.http("POST", "/v1/chat/completions", self.chat_body())[0], 200)
        for asked in ("train", "approve", "rollback"):
            status, _, reply = self.http("POST", "/" + asked, '{"to": "big"}')
            self.assertEqual((status, json.loads(reply)["error"]["code"]), (403, "admin_key_required"))
            self.assertIn("team search may not train, approve or roll back", json.loads(reply)["error"]["message"])
            self.assertEqual({k: self.audit()[-1][k] for k in ("event", "asked", "team")}, dict(event="refused", asked=asked, team="search"))
        groups = json.loads(self.http("GET", "/models")[2])["groups"]  # it may still read
        self.assertFalse(groups[0]["held"])
        self.assertEqual(self.audit()[0]["settings"]["admins"], ["support"])

        result = self.run_promptjit(dict(port=port), command=["rollback", "--to", "big"], env=dict(PROMPTJIT_KEY=SEARCH))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Put the key of such a team in the environment as PROMPTJIT_KEY", result.stderr)
        result = self.run_promptjit(dict(port=port), command=["rollback", "--to", "big"], env=dict(PROMPTJIT_KEY=SUPPORT))
        self.assertIn("the big model answers all calls", result.stdout)
        self.assertEqual((self.audit()[-1]["event"], self.audit()[-1]["team"]), ("rollback", "support"))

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

    def test_the_first_line_of_a_users_message_is_kept_only_once_it_repeats(self):
        def ask(text, system=()):
            body = dict(model="auto", messages=[*system, dict(role="user", content=text)])
            self.assertEqual(self.http("POST", "/v1/chat/completions", json.dumps(body))[0], 200)

        def names():
            groups = json.loads(self.http("GET", "/status")[2])["groups"]
            self.assertEqual({g["name"] for g in groups}, {g["name"] for g in json.loads(self.http("GET", "/models")[2])["groups"]})
            return {g["name"] for g in groups}
        self.start(groups=[])
        self.key = SEARCH
        ask("I am Ada Lovelace\nhello")
        ask("Dear Ada Lovelace:\nhello", [dict(role="system", content="Answer the mail.")])
        self.key = SUPPORT  # another team
        self.assertEqual(names(), {"no system prompt", "Answer the mail."})
        for i in range(12):
            ask(f"Sort this mail:\nhello {i}")
            ask("I am Ada Lovelace\nhello")  # a chat sends its first message with each call
        self.assertEqual(names(), {"no system prompt", "Answer the mail.", "Sort this mail:"})
        self.stop()
        path = self.write_config(groups=[])
        done = subprocess.run([sys.executable, "-m", "promptjit", path, "delete", "--before", "2099-01-01"], cwd=os.path.dirname(HERE),
                              capture_output=True, text=True)
        self.assertIn("Removed the text of 26 calls", done.stdout)
        with open(os.path.join(self.folder.name, "state", "calls.db"), "rb") as f:
            self.assertNotIn(b"Lovelace", f.read())
        self.start(groups=[])
        self.assertEqual(names(), {"no system prompt", "Answer the mail.", "Sort this mail:"})

    def test_the_first_line_that_an_older_promptjit_kept_is_not_shown_after_an_update(self):
        def ask(text):
            body = dict(model="auto", messages=[dict(role="system", content="Answer the mail."), dict(role="user", content=text)])
            self.assertEqual(self.http("POST", "/v1/chat/completions", json.dumps(body))[0], 200)

        def start(groups=()):
            self.start(groups=list(groups))
            return {g["name"] for g in json.loads(self.http("GET", "/status")[2])["groups"]}

        def as_before(text=True, phase="cold"):
            """Stops promptjit and leaves the log as an older one wrote it."""
            self.stop()
            db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
            for name, state in db.execute("SELECT id, state FROM groups").fetchall():
                state = dict(json.loads(state), fixed=line)
                state.pop("no_line", None)
                state["group"]["phase"] = phase
                db.execute("UPDATE groups SET state = ? WHERE id = ?", (json.dumps(state), name))
            if not text:
                db.execute("UPDATE calls SET request = NULL")
            db.commit()
            db.close()
        line = "Answer the mail.\nDear Ada Lovelace:"
        self.key = SEARCH
        start()
        ask("Dear Ada Lovelace:\nhello")
        as_before()
        self.assertEqual(start(), {"Answer the mail."})
        as_before(phase="waiting")
        self.assertEqual(start(), {"Answer the mail."})
        as_before(text=False)
        self.assertEqual(start(), {"no system prompt"})
        self.stop()
        start([dict(match="Dear Ada", name="letters")])  # a new match for the line still finds the group
        ask("Dear Ada Lovelace:\nhello again")
        self.assertEqual([(g["name"], g["calls"]) for g in json.loads(self.http("GET", "/status")[2])["groups"]], [("letters", 2)])

    def test_a_path_stays_under_the_address_of_the_big_model(self):
        self.start()
        self.key = SEARCH
        for path in ("/v1/../keys", "/v1/%2e%2E/keys", "/v1/files/..%2f../keys", "/v1/.."):
            self.assertEqual(self.http("GET", path)[0], 400, path)
        self.assertEqual(self.http("GET", "/v1/files/a..b?after=..")[0], 200)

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
            f.write(self.teams)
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

    def test_the_daily_spend_stops_the_big_model_and_lasts_over_a_restart(self):
        # Each call of the big model has 7 tokens in and 1 out, so it costs $0.008 at this price
        cap = dict(spend_per_day=0.01, big_model=dict(self.write_config_big(), price=dict(input=1000, output=1000)))
        self.start(**cap)
        self.key = SEARCH
        self.assertEqual([self.http("POST", "/v1/chat/completions", self.chat_body(f"word{i}"))[0] for i in range(2)], [200, 200])
        status, headers, reply = self.http("POST", "/v1/chat/completions", self.chat_body("word3"))
        error = json.loads(reply)["error"]
        self.assertEqual((status, error["type"], error["code"]), (429, "insufficient_quota", "daily_spend_limit"))
        self.assertIn("$0.01 for the big model today", error["message"])
        self.assertLessEqual(int(headers["Retry-After"]), DAY)
        self.assertEqual(self.http("POST", "/v1/responses", self.chat_body())[0], 429)
        self.assertEqual(self.http("GET", "/v1/models")[0], 200)  # lists cost nothing
        self.stop()
        self.start(**cap)
        self.assertEqual(self.http("POST", "/v1/chat/completions", self.chat_body("word4"))[0], 429)
        self.assertEqual(len(self.big.seen), 2)

    def test_calls_at_the_same_time_stop_at_the_daily_spend(self):
        # Each call holds the price of its prompt, $0.007, while the big model works on it and then costs $0.008
        self.start(spend_per_day=0.01, big_model=dict(self.write_config_big(), price=dict(input=1000, output=1000)))
        self.key = SEARCH
        with ThreadPoolExecutor(6) as pool:
            statuses = pool.map(lambda i: self.http("POST", "/v1/chat/completions", self.chat_body(f"word{i} slow"))[0], range(6))
        self.assertEqual(sorted(statuses), [200, 200, 429, 429, 429, 429])  # as many as one after the other
        self.assertEqual(len(self.big.seen), 2)

    def test_calls_that_only_the_big_model_answers_count_toward_the_daily_spend(self):
        self.start(spend_per_day=0.01, big_model=dict(self.write_config_big(), price=dict(input=1000, output=1000)))
        self.key = SEARCH
        body = json.dumps(dict(json.loads(self.chat_body("word")), n=2))  # several answers are not grouped
        self.assertEqual([self.http("POST", "/v1/chat/completions", body)[0] for _ in range(3)], [200, 200, 429])
        self.assertEqual(self.status()["ungrouped_calls"], 3)

    def write_config_big(self):
        return dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=1)

    def test_over_the_daily_spend_the_small_model_answers_where_it_is_sure(self):
        self.key = SEARCH
        self.start(wait=True)
        self.take_over()
        self.stop()
        self.start(wait=True, spend_per_day=0.01, big_model=dict(self.write_config_big(), price=dict(input=1000, output=1000)))
        before = len(self.big.seen)
        answers = [self.answer(self.word(i)) for i in range(3000, 3040)]
        self.assertEqual(answers, [(self.word(i).split()[0], True) for i in range(3000, 3040)])
        self.assertEqual(self.ask("word unsure")[0], 429)
        self.assertEqual(self.http("POST", "/v1/chat/completions", self.chat_body("word", system="Another prompt"))[0], 429)
        self.assertEqual(len(self.big.seen), before)  # no check of a local answer either
        self.stop()
        self.assertEqual({team for served, team in self.team_of_calls() if served == "local"}, {"search"})


if __name__ == "__main__":
    unittest.main()
