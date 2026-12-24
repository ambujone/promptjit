"""promptjit behind LiteLLM's proxy, as integrations/litellm/README.md sets it up.

The tests that need litellm are skipped when it is not installed. promptjit itself never needs it.
"""
import http.client
import importlib.util
import json
import os
import secrets
import socket
import subprocess
import sys
import time
import unittest

from promptjit.proxy import Handler
from tests.test_proxy import KEY, SYSTEM, ProxyTest

INTEGRATION = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "integrations", "litellm")
HAS_LITELLM = importlib.util.find_spec("litellm") is not None
HAS_PROXY = HAS_LITELLM and importlib.util.find_spec("fastapi") is not None
LITELLM_KEY = "key-that-litellm-sends"

# A callback that writes what LiteLLM's spend tracking reads for each call.
SPY = '''
import json
from litellm.integrations.custom_logger import CustomLogger

class Spy(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        logged = kwargs["standard_logging_object"]
        with open("spend.jsonl", "a") as f:
            f.write(json.dumps(dict(id=logged["id"], cost=logged["response_cost"], tags=logged["request_tags"])) + "\\n")

spy = Spy()
'''


class AnswerId(unittest.TestCase):
    def test_the_small_models_answers_have_the_id_that_the_callback_looks_for(self):
        sent = {}

        class App:
            def reply(self, status, value, headers=None):
                sent.update(value)

        Handler.answer(App(), {"model": "m"}, 7, "hi", None)
        self.assertEqual(sent["id"], "promptjit-7")


@unittest.skipUnless(HAS_LITELLM, "litellm is not installed")
class Spend(unittest.TestCase):
    def setUp(self):
        os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # no download of prices when litellm is imported
        sys.path.insert(0, INTEGRATION)
        self.addCleanup(sys.path.remove, INTEGRATION)
        import promptjit_litellm
        from litellm import ModelResponse
        self.mark, self.answer = promptjit_litellm.mark, ModelResponse

    def logged(self):
        return dict(response_cost=0.5, standard_logging_object=dict(response_cost=0.5, request_tags=["team-a"]))

    def test_the_small_models_answer_costs_nothing_and_has_the_tag(self):
        kwargs, _ = self.mark(self.logged(), self.answer(id="promptjit-3"))
        self.assertEqual((kwargs["response_cost"], kwargs["standard_logging_object"]["response_cost"]), (0, 0))
        self.assertEqual(kwargs["standard_logging_object"]["request_tags"], ["team-a", "promptjit"])
        kwargs, _ = self.mark(kwargs, {"id": "promptjit-3"})
        self.assertEqual(kwargs["standard_logging_object"]["request_tags"], ["team-a", "promptjit"])

    def test_the_big_models_answer_keeps_its_cost(self):
        for answer in (self.answer(id="chatcmpl-1"), {"id": None}, None):
            self.assertEqual(self.mark(self.logged(), answer)[0], self.logged())


@unittest.skipUnless(HAS_PROXY, "litellm's proxy is not installed")
class ThroughLiteLLM(ProxyTest):
    """The app talks to LiteLLM's proxy. Its first route goes through promptjit and the second one straight to the big model."""

    def setUp(self):
        super().setUp()
        self.litellm = None

    def tearDown(self):
        if self.litellm:
            self.litellm.terminate()
            self.litellm.wait(30)
            self.litellm.stdout.close()
        super().tearDown()

    def start_litellm(self, key=LITELLM_KEY):
        """key: what LiteLLM sends to promptjit. The direct route always has LITELLM_KEY."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.litellm_port = s.getsockname()[1]
        route = dict(model="openai/gpt-4o-mini", api_key=LITELLM_KEY)
        config = dict(model_list=[
            dict(model_name="gpt-4o-mini", litellm_params=dict(route, api_key=key, api_base=f"http://127.0.0.1:{self.port}/v1", order=1)),
            dict(model_name="gpt-4o-mini", litellm_params=dict(route, api_base=f"http://127.0.0.1:{self.big.server_port}/v1", order=2)),
        ], litellm_settings=dict(callbacks=["promptjit_litellm.spend", "spy.spy"]))
        folder = self.folder.name
        with open(os.path.join(folder, "litellm.yaml"), "w") as f:
            json.dump(config, f)  # JSON is YAML too
        with open(os.path.join(folder, "spy.py"), "w") as f:
            f.write(SPY)
        self.master_key = "sk-" + secrets.token_hex(32)
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([INTEGRATION, folder]), LITELLM_MASTER_KEY=self.master_key,
                   LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_TELEMETRY="False")
        command = [sys.executable, "-m", "litellm.proxy.proxy_cli", "--config", "litellm.yaml", "--port", str(self.litellm_port)]
        self.litellm = subprocess.Popen(command, cwd=folder, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        end = time.time() + 180
        while not self.up():
            if self.litellm.poll() is not None or time.time() > end:
                self.fail("LiteLLM's proxy did not start: " + self.litellm.stdout.read()[-3000:])
            time.sleep(0.5)

    def up(self):
        try:
            connection = http.client.HTTPConnection("127.0.0.1", self.litellm_port, timeout=2)
            connection.request("GET", "/health/liveliness")
            return connection.getresponse().status == 200
        except OSError:
            return False

    def ask(self, text, **more):
        """Sends the call to LiteLLM, as the app does."""
        request = dict(model="gpt-4o-mini", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)], **more)
        connection = http.client.HTTPConnection("127.0.0.1", self.litellm_port, timeout=30)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(request),
                               {"Content-Type": "application/json", "Authorization": f"Bearer {self.master_key}"})
            reply = connection.getresponse()
            return reply.status, dict(reply.headers), reply.read()
        finally:
            connection.close()

    def answer(self, text):
        """(answer, True if the small model gave it). LiteLLM puts its own model name in the reply but keeps the id."""
        status, _, body = self.ask(text)
        self.assertEqual(status, 200, body)
        reply = json.loads(body)
        return reply["choices"][0]["message"]["content"], reply["id"].startswith("promptjit-")

    def spend(self):
        """What the spy callback wrote for each logged call."""
        with open(os.path.join(self.folder.name, "spend.jsonl")) as f:
            return [json.loads(line) for line in f]

    def test_calls_move_to_the_small_model_and_back_to_the_big_one_when_promptjit_stops(self):
        self.start(big_model=dict(base_url=f"http://127.0.0.1:{self.big.server_port}/v1", model="auto", key_env=None, timeout=1))
        self.start_litellm()
        calls = self.take_over()
        self.assertEqual(self.keys_seen(), {f"Bearer {LITELLM_KEY}"})
        self.assertEqual(self.answer("mine"), ("mine", True))

        status, _, body = self.ask("streamed", stream=True)
        chunks = [json.loads(line[6:]) for line in body.decode().split("\n") if line.startswith("data: {")]
        self.assertEqual(status, 200)
        self.assertEqual("".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c["choices"]), "streamed")
        self.assertTrue(chunks[0]["id"].startswith("promptjit-"))

        self.wait(lambda: len(self.spend()) >= calls + 2)
        logged = self.spend()
        small = [c for c in logged if c["id"].startswith("promptjit-")]
        self.assertGreaterEqual(len(small), 3)
        self.assertTrue(all(c["cost"] == 0 and "promptjit" in c["tags"] for c in small))
        self.assertTrue(all(c["cost"] > 0 and "promptjit" not in c["tags"] for c in logged if c not in small))

        self.stop()
        seen = len(self.big.seen)
        self.assertEqual(self.answer("after"), ("after", False))
        self.assertEqual(self.ask("streamed again", stream=True)[0], 200)
        self.assertEqual(len(self.big.seen), seen + 2)

    def keys_seen(self):
        """The keys that reached the big model."""
        return {v for _, headers, _ in self.big.seen for k, v in headers.items() if k.lower() == "authorization"}

    def test_with_team_keys_litellm_sends_a_team_key(self):
        team_key = "team-key-" + secrets.token_hex(16)
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write(f"search {team_key}\n")
        self.start(wait=False, team_keys="teams.txt")
        self.start_litellm(team_key)
        self.assertEqual(self.answer("hello"), ("hello", False))
        self.assertEqual(self.keys_seen(), {f"Bearer {KEY}"})  # promptjit's own key, so the call did not take the direct route

    def test_without_the_team_key_calls_take_the_direct_route(self):
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write(f"search team-key-{secrets.token_hex(16)}\n")
        self.start(wait=False, team_keys="teams.txt")
        self.start_litellm()
        self.assertEqual(self.answer("hello"), ("hello", False))
        self.assertEqual(self.keys_seen(), {f"Bearer {LITELLM_KEY}"})
