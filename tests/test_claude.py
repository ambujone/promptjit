"""Calls to Claude with a cached prompt, against a made-up api.anthropic.com. Its replies have the form of the real ones of 2026-12-21."""
import http.client
import http.server
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

from promptjit import claude
from promptjit.__main__ import build
from promptjit.proxy import LocalServer, serve

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = "Sort the message into one word. " + "Some advice on hard cases. " * 60  # long enough for Claude Opus 5.5
FIXED, REST = 1600, 100  # the tokens of the system prompt and of the message
MARKED = {"type": "ephemeral"}
PRICE = dict(input=4, output=20, cache_read=0.2, cache_write=5)


class Claude(http.server.BaseHTTPRequestHandler):
    """Words in the message choose what goes wrong. The cache is a set of system prompts."""
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, status, value, **headers):
        data = value if isinstance(value, bytes) else json.dumps(value).encode()
        self.send_response(status)
        for name, text in dict(dict(Content_Type="application/json"), **headers).items():
            self.send_header(name.replace("_", "-"), text)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        request = json.loads(body)
        self.server.seen.append((self.path, dict(self.headers), request, body))
        text = request["messages"][-1]["content"]
        text = text if isinstance(text, str) else "".join(p["text"] for p in text)
        if self.path == "/v1/chat/completions":
            if "limited" in text:
                return self.send(429, dict(error=dict(message="slow down")))
            usage = dict(prompt_tokens=FIXED + REST, completion_tokens=10, total_tokens=FIXED + REST + 10)
            if request.get("stream"):
                chunks = [dict(id="msg_o", model=request["model"], choices=[dict(index=0, delta=d, finish_reason=e)])
                          for d, e in ((dict(role="assistant"), None), (dict(content=text.split()[0]), None), ({}, "stop"))]
                data = b"".join(b"data: " + json.dumps(c).encode() + b"\n\n" for c in chunks) + b"data: [DONE]\n\n"
                return self.send(200, data, Content_Type="text/event-stream")
            return self.send(200, dict(id="msg_o", object="chat.completion", model=request["model"], usage=usage, choices=[
                dict(index=0, message=dict(role="assistant", content=text.split()[0]), finish_reason="stop")]))
        if self.server.refuses or "odd" in text:
            return self.send(400, dict(type="error", error=dict(type="invalid_request_error", message="not like this")))
        if "limited" in text:
            return self.send(429, dict(type="error", error=dict(type="rate_limit_error", message="slow down")), retry_after="7", request_id="req_1")
        if "overloaded" in text:
            return self.send(529, dict(type="error", error=dict(type="overloaded_error", message="Overloaded")))
        if "page" in text:
            return self.send(502, b"<html>bad gateway</html>", Content_Type="text/html")
        if "nonsense" in text:
            return self.send(200, b"<html>hello</html>")
        end = "max_tokens" if "cut" in text else "refusal" if "refused" in text else "something new" if "new" in text else "end_turn"
        words = [] if end == "refusal" else [text.split()[0][:2], text.split()[0][2:]]
        usage = dict(input_tokens=FIXED + REST, cache_creation_input_tokens=0, cache_read_input_tokens=0, output_tokens=10)
        system = request["system"][0]["text"]
        if not self.server.short:
            kind = "cache_read_input_tokens" if system in self.server.cached else "cache_creation_input_tokens"
            usage.update({"input_tokens": REST, kind: FIXED})
            self.server.cached.add(system)
        head = dict(id="msg_n", type="message", role="assistant", model=request["model"])
        if not request.get("stream"):
            content = [dict(type="thinking", thinking="", signature="secret")] + [dict(type="text", text=w) for w in words]
            return self.send(200, dict(head, content=content, stop_reason=end, usage=usage), request_id="req_2")
        events = [dict(type="message_start", message=dict(head, content=[], stop_reason=None, usage=dict(usage, output_tokens=1))),
                  dict(type="content_block_start", index=0, content_block=dict(type="thinking", thinking="", signature="")), dict(type="ping"),
                  dict(type="content_block_delta", index=0, delta=dict(type="signature_delta", signature="secret")),
                  dict(type="content_block_stop", index=0)]
        events += [dict(type="content_block_delta", index=1, delta=dict(type="text_delta", text=w)) for w in words]
        if "breaks" in text:
            events.append(dict(type="error", error=dict(type="overloaded_error", message="Overloaded")))
        elif "vanishes" not in text:
            events += [dict(type="message_delta", delta=dict(stop_reason=end), usage=dict(output_tokens=10, input_tokens=None)), dict(type="message_stop")]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        data = b"".join(b"event: %s\ndata: %s   \n\n" % (e["type"].encode(), json.dumps(e).encode()) for e in events)
        for i in range(0, len(data), 37):  # the pieces of the network do not end where the lines do
            self.wfile.write(data[i:i + 37])
            self.wfile.flush()


def request(text="card lost", **more):
    return dict(dict(model="claude-opus-5-5", max_tokens=500, messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)]), **more)


class Translate(unittest.TestCase):
    def test_a_plain_call(self):
        self.assertEqual(claude.translate(request()), dict(model="claude-opus-5-5", max_tokens=500, messages=[dict(role="user", content="card lost")],
                                                           system=[dict(type="text", text=SYSTEM, cache_control=MARKED)]))

    def test_every_setting_that_has_a_twin(self):
        schema = dict(type="object", properties={}, additionalProperties=False)
        found = claude.translate(request(max_tokens=None, max_completion_tokens=9, stop="END", stream=True, stream_options=dict(include_usage=True),
                                         temperature=0, top_p=0.5, n=1, response_format=dict(type="json_schema", json_schema=dict(
                                             name="a", strict=True, schema=schema))))
        self.assertEqual({k: v for k, v in found.items() if k not in ("messages", "system", "model")},
                         dict(max_tokens=9, stop_sequences=["END"], stream=True, temperature=0, top_p=0.5,
                              output_config=dict(format=dict(type="json_schema", schema=schema))))
        self.assertEqual(claude.translate(request(stop=["a", "b"]))["stop_sequences"], ["a", "b"])

    def test_what_claude_ignores_in_the_openai_format_is_left_out(self):
        plain = claude.translate(request())
        self.assertEqual(claude.translate(request(user="u1", seed=7, metadata={}, reasoning_effort="high", presence_penalty=1, store=True, temperature=1.5,
                                                  logprobs=False, stop=None, stream=False)), plain)
        messages = [dict(m, name="jo", refusal=None, tool_calls=None) for m in request()["messages"]]
        self.assertEqual(claude.translate(request(messages=messages)), plain)

    def test_the_system_messages_are_joined_as_claude_joins_them(self):
        user, answer = dict(role="user", content=[dict(type="text", text="a"), dict(type="text", text="b")]), dict(role="assistant", content="c")
        found = claude.translate(request(messages=[dict(role="system", content="One."), user, answer, dict(role="developer", content=[
            dict(type="text", text="Two.")]), user]))
        self.assertEqual((found["system"][0]["text"], found["messages"]), ("One.\nTwo.", [user, answer, user]))

    def test_all_else_stays_as_the_app_sent_it(self):
        system, user = request()["messages"]
        part = dict(type="text", text=SYSTEM)
        for more in (dict(max_tokens=None), dict(max_completion_tokens=5), dict(n=2), dict(tools=[{}]), dict(thinking=dict(type="enabled", budget_tokens=2000)),
                     dict(cache_control=MARKED), dict(something_new=1), dict(parallel_tool_calls=True), dict(stream_options=dict(include_usage=True)),
                     dict(stream=True, stream_options=dict(other=1)), dict(temperature="0"), dict(response_format=dict(type="json_object")),
                     dict(response_format=dict(type="json_schema", json_schema=dict(name="a", schema={}))),
                     dict(messages=[user]), dict(messages=[dict(system, content=" "), user]),
                     dict(messages=[dict(system, content=[dict(part, cache_control=MARKED)]), user]),  # the app set its own mark
                     dict(messages=[system, dict(role="user", content=[dict(type="text", text="a", cache_control=MARKED)])]),
                     dict(messages=[dict(system, content=[part, part]), user]),
                     dict(messages=[system, dict(role="user", content=[dict(type="image_url", image_url={}, text="x")])]),
                     dict(messages=[system, user, dict(role="assistant", content="", tool_calls=[{}])])):
            self.assertIsNone(claude.translate(request(**more)), more)


class Pays(unittest.TestCase):
    def marks(self, times, answer=1):
        """Which calls that start at these times get a mark. Each one is answered `answer` seconds later."""
        cache, waiting, found = claude.Cache(), [], []
        for now in times:
            while waiting and waiting[0] + answer <= now:
                cache.answered("p", waiting.pop(0), False)
            found.append(cache.pays("p", now))
            waiting.append(now)
        return found

    def test_calls_that_come_often_are_marked_from_the_second_on(self):
        self.assertEqual(self.marks(range(0, 600, 60)), [False] + [True] * 9)

    def test_rare_calls_are_never_marked(self):
        self.assertFalse(any(self.marks(range(0, 6000, 301))))

    def test_calls_at_the_same_time_cannot_read_what_the_first_still_writes(self):
        self.assertFalse(any(self.marks([600 * i for i in range(5) for _ in range(10)])))

    def test_pairs_pay_and_one_read_for_many_writes_does_not(self):
        self.assertTrue(all(self.marks([t for i in range(10) for t in (600 * i, 600 * i + 20)])[1:]))
        self.assertFalse(self.marks([0, 600, 1200, 1800, 2400, 2420])[-1])  # one of six

    def test_a_prompt_that_changes_every_time_is_never_marked_and_the_oldest_are_forgotten(self):
        cache = claude.Cache()
        with mock.patch.object(claude, "PROMPTS", 3):
            for i in range(10):
                self.assertFalse(cache.pays(str(i), i))
                cache.answered(str(i), i, False)
        self.assertEqual(list(cache.prompts), ["7", "8", "9"])
        cache.answered("1", 1, False)  # an answer for a forgotten one
        self.assertFalse(cache.refused("1"))

    def test_the_shortest_prompt_depends_on_the_model(self):
        long = lambda model, size: claude.long_enough(dict(model=model, system=[dict(text="x" * size)]))
        for model, tokens in (("claude-opus-5-5", 512), ("claude-sonnet-5-5", 512), ("claude-sonnet-5", 1024), ("claude-opus-4-7", 2048),
                              ("claude-haiku-4-5-20251001", 4096), ("claude-next", 512)):
            self.assertEqual((long(model, 2 * tokens - 1), long(model, 2 * tokens)), (False, True), model)

    def test_another_model_or_format_is_another_prompt(self):
        key = lambda **more: claude.Cache.key(claude.translate(request(**more)))
        self.assertEqual(key(), key(max_tokens=9, temperature=0, stream=True))
        form = dict(type="json_schema", json_schema=dict(name="a", strict=True, schema={}))
        self.assertEqual(len({key(), key(model="claude-opus-5"), key(response_format=form)}), 3)


class Running(unittest.TestCase):
    """The proxy with the made-up Claude, in this process."""

    def setUp(self):
        self.claude = LocalServer(("127.0.0.1", 0), Claude)
        self.claude.daemon_threads = True
        self.claude.handle_error = lambda *_: None  # promptjit closes a refused call without reading why
        self.claude.seen, self.claude.cached, self.claude.refuses, self.claude.short = [], set(), False, False
        threading.Thread(target=self.claude.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.claude.server_close)
        self.addCleanup(self.claude.shutdown)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.proxy = None
        self.addCleanup(self.stop)

    def start(self, host="127.0.0.1", price=PRICE, **more):
        big = dict(base_url=f"http://127.0.0.1:{self.claude.server_port}/v1", model="claude-opus-5-5", key_env="CLAUDE_TEST_KEY", timeout=5)
        config = dict(big_model=dict(big, **({"price": price} if price else {})), state_dir="state", frugl=os.path.join(HERE, "fake_frugl.py"),
                      frugl_args=[], **more)
        with mock.patch.object(claude, "HOST", host), mock.patch.dict(os.environ, CLAUDE_TEST_KEY="test-key"):
            self.proxy = build(config, self.folder)
        self.server = serve(self.proxy, 0)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()

    def stop(self):
        if self.proxy:
            self.server.shutdown()
            self.server.server_close()
            self.proxy.close()
            self.proxy = None

    def ask(self, *args, headers=None, body=None, **more):
        """(status, headers, body)"""
        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        try:
            connection.request("POST", "/v1/chat/completions", body or json.dumps(request(*args, **more)), headers or {})
            reply = connection.getresponse()
            return reply.status, reply.headers, reply.read()
        finally:
            connection.close()

    def paths(self):
        return [path[len("/v1/"):] for path, _, _, _ in self.claude.seen]

    def group(self):
        """The one group. The proxy logs a call after the app has its answer, so this waits for it."""
        for _ in range(200):
            group = self.proxy.status()["groups"][0]
            if group["savings"]["big_tokens"]["calls"] + group["local"] + sum(group["big_model"]["errors"].values()) >= group["calls"]:
                break
            time.sleep(0.01)
        return group

    def warm(self):
        """Two calls: the first goes out as it is and the second writes the cache."""
        self.start()
        self.assertEqual([self.ask()[0] for _ in range(2)], [200, 200])
        self.group()
        del self.claude.seen[:]

    def test_the_second_call_writes_and_the_third_reads(self):
        self.start()
        first, second, third = (json.loads(self.ask("card lost", seed=1)[2]) for _ in range(3))
        self.assertEqual(self.paths(), ["chat/completions", "messages", "messages"])
        _, _, _, body = self.claude.seen[0]
        self.assertEqual(json.loads(body), request("card lost", seed=1))  # as the app sent it
        _, headers, sent, _ = self.claude.seen[1]
        self.assertEqual((headers["Authorization"], headers["anthropic-version"]), ("Bearer test-key", "2023-06-01"))
        self.assertEqual(sent, claude.translate(request()))
        self.assertEqual(first["choices"], second["choices"])
        self.assertEqual({k: third[k] for k in ("id", "object", "model")}, dict(id="msg_n", object="chat.completion", model="claude-opus-5-5"))
        self.assertNotIn("secret", json.dumps(third))
        self.assertEqual([r["usage"]["prompt_tokens"] for r in (first, second, third)], [FIXED + REST] * 3)
        self.assertEqual([r["usage"]["prompt_tokens_details"] for r in (second, third)],
                         [dict(cached_tokens=0, cache_write_tokens=FIXED), dict(cached_tokens=FIXED, cache_write_tokens=0)])
        found = self.group()["savings"]
        self.assertEqual((found["big_tokens"]["input"], found["big_tokens"]["cache_read"], found["big_tokens"]["cache_write"]),
                         (3 * (FIXED + REST), FIXED, FIXED))
        full = (3 * (FIXED + REST) * 4 + 30 * 20) / 1e6
        paid = ((FIXED + 3 * REST) * 4 + FIXED * 5 + FIXED * 0.2 + 30 * 20) / 1e6
        self.assertAlmostEqual(found["money"]["big"], paid)
        self.assertAlmostEqual(found["money"]["saved_by_caching"], full - paid)
        self.assertEqual(found["money"]["saved"], 0)  # the small model did nothing
        self.assertIn("Nothing saved yet. The big model answers all calls. Caching at the big model saved about", found["says"])
        self.assertAlmostEqual(self.proxy.status()["savings"]["money"]["saved_by_caching"], full - paid)
        self.assertAlmostEqual(self.proxy.store.spent_since(0, PRICE), paid)

        connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=10)
        connection.request("GET", "/metrics")
        metrics = connection.getresponse().read().decode()
        connection.close()
        self.assertRegex(metrics, r'promptjit_big_model_cached_tokens_total\{group="\w+",name="",kind="read"\} 1600\n')
        self.assertRegex(metrics, r'promptjit_saved_dollars\{group="\w+",name=""\} 0\.0\n')
        self.assertRegex(metrics, r'promptjit_saved_by_caching_dollars\{group="\w+",name=""\} 0\.0\d+\n')

    def test_a_stream(self):
        self.warm()
        for options in ({}, dict(stream_options=dict(include_usage=True))):
            status, headers, body = self.ask("card lost", stream=True, **options)
            self.assertEqual((status, headers["Content-Type"]), (200, "text/event-stream; charset=utf-8"))
            lines = [line[6:] for line in body.decode().split("\n") if line]
            self.assertEqual(lines.pop(), "[DONE]")
            chunks = [json.loads(line) for line in lines]
            self.assertEqual({(c["id"], c["object"], c["model"]) for c in chunks}, {("msg_n", "chat.completion.chunk", "claude-opus-5-5")})
            self.assertEqual([(c["choices"][0]["delta"], c["choices"][0]["finish_reason"]) for c in chunks],
                             [(dict(role="assistant"), None), (dict(content="ca"), None), (dict(content="rd"), None), ({}, "stop")])
            self.assertEqual([("usage" in c) for c in chunks], [False] * 3 + [bool(options)])
        self.assertEqual(chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"], FIXED)
        self.assertEqual(self.paths(), ["messages"] * 2)
        found = self.group()["savings"]["big_tokens"]
        self.assertEqual((found["cache_read"], found["guessed"], found["output"]), (2 * FIXED, 0, 40))  # counted without include_usage too

    def test_how_an_answer_ends(self):
        self.warm()
        for text, end, answer in (("card cut", "length", "card"), ("card refused", "content_filter", ""), ("card new", "length", "card")):
            choice = json.loads(self.ask(text)[2])["choices"][0]
            self.assertEqual((choice["finish_reason"], choice["message"]["content"]), (end, answer))
            self.assertIn(f'"finish_reason": "{end}"'.encode(), self.ask(text, stream=True)[2])
        self.assertEqual(self.group()["big_model"]["cut_off"], 6)  # none is an answer to learn from

    def test_a_limit_of_claude_reaches_the_app_in_openais_shape(self):
        self.warm()
        status, headers, body = self.ask("card limited")
        self.assertEqual((status, headers["Retry-After"], headers["X-Request-Id"]), (429, "7", "req_1"))
        self.assertEqual(json.loads(body)["error"], dict(message="slow down", type="rate_limit_error", param=None, code="rate_limit_error"))
        self.assertEqual(self.ask("card overloaded", stream=True)[0], 529)
        self.assertEqual(self.ask("card page")[::2], (502, b"<html>bad gateway</html>"))
        self.assertEqual(self.paths(), ["messages"] * 3)  # a second try would only add to the load
        self.assertEqual(self.group()["big_model"]["errors"], {"429": 1, "529": 1, "502": 1})

    def test_a_call_that_claude_refuses_in_its_own_format_goes_out_as_it_is(self):
        self.warm()
        status, _, body = self.ask("card odd")
        self.assertEqual((status, json.loads(body)["id"]), (200, "msg_o"))
        self.assertEqual(self.claude.seen[-1][2], request("card odd"))
        self.ask()
        self.assertEqual(self.paths(), ["messages", "chat/completions", "messages"])  # one odd call does not end the caching

    def test_a_reply_that_cannot_be_turned_into_openais_format_is_asked_for_again(self):
        self.warm()
        status, _, body = self.ask("card nonsense")
        self.assertEqual((status, json.loads(body)["id"]), (200, "msg_o"))
        self.ask()
        self.assertEqual(self.paths(), ["messages", "chat/completions", "messages"])

    def test_a_prompt_that_never_works_in_the_own_format_is_not_tried_again(self):
        self.claude.refuses = True
        self.start()
        with mock.patch("builtins.print") as said:
            self.assertEqual([self.ask()[0] for _ in range(4)], [200] * 4)
        self.assertEqual(self.paths(), ["chat/completions", "messages", "chat/completions", "chat/completions", "chat/completions"])
        said.assert_called_once()

    def test_a_prompt_too_short_for_the_cache_is_not_marked_again(self):
        self.claude.short = True
        self.start()
        for _ in range(4):
            self.assertEqual(self.ask()[0], 200)
        self.assertEqual(self.paths(), ["chat/completions", "messages", "chat/completions", "chat/completions"])

    def test_a_stream_that_breaks_has_no_end(self):
        self.warm()
        body = self.ask("card breaks", stream=True)[2]
        self.assertEqual(json.loads(body.decode().split("\n\n")[-2][6:])["error"]["type"], "overloaded_error")
        self.assertNotIn(b"[DONE]", body)
        self.assertNotIn(b"[DONE]", self.ask("card vanishes", stream=True)[2])
        self.assertEqual(self.group()["big_model"]["cut_off"], 2)

    def test_what_is_not_translated_goes_out_byte_for_byte(self):
        self.warm()
        tools = [dict(type="function", function=dict(name="f"))]
        marked = [dict(role="system", content=[dict(type="text", text=SYSTEM, cache_control=MARKED)]), dict(role="user", content="card")]
        bodies = [json.dumps(request(**more), indent=1).encode() for more in (dict(tools=tools), dict(messages=marked), dict(max_tokens=None))]
        for body in bodies:
            self.assertEqual(self.ask(body=body)[0], 200)
        self.ask(headers={"X-Promptjit-Private": "1"})
        self.assertEqual([(path, body) for path, _, _, body in self.claude.seen[:3]], [("/v1/chat/completions", b) for b in bodies])
        self.assertEqual(self.paths()[3], "chat/completions")

    def test_another_api_is_never_asked_in_anthropics_format(self):
        self.start(host="api.anthropic.com")
        for _ in range(4):
            self.ask()
        self.assertEqual(self.paths(), ["chat/completions"] * 4)
        self.assertNotIn("cach", self.group()["savings"]["says"].lower())

    def test_without_the_new_prices_the_tokens_count_at_the_price_of_today(self):
        self.start(price=dict(input=4, output=20))
        for _ in range(3):
            self.ask()
        found = self.group()["savings"]
        self.assertAlmostEqual(found["money"]["big"], (3 * (FIXED + REST) * 4 + 30 * 20) / 1e6)
        self.assertIsNone(found["money"]["saved_by_caching"])
        self.assertIn("Set cache_read in the price", found["says"])

    def test_the_small_model_saves_what_a_cached_call_costs_and_its_checks_read_the_cache(self):
        model = os.path.join(os.path.realpath(self.folder), "model")
        os.mkdir(model)
        with open(os.path.join(model, "model.safetensors"), "w") as f:
            f.write("1")
        self.start(groups=[dict(name="sorting", match="Sort the", model="model")], hot_after=1000)
        for _ in range(3):
            self.ask()
        self.group()
        with self.proxy.lock:
            entry, = self.proxy.entries.values()
            self.assertEqual(entry.cacheable, FIXED)
            entry.group.go_live(0.5, 0.1, reason="by hand in a test")
        while entry.local.port is None:
            time.sleep(0.05)
        with mock.patch.object(self.proxy.rng, "random", return_value=0.0):  # every local answer is checked
            self.assertTrue(json.loads(self.ask()[2])["model"].startswith("promptjit/"))
        self.proxy.checks.shutdown(wait=True)
        self.assertEqual(self.paths(), ["chat/completions"] + ["messages"] * 3)
        self.assertNotIn("stream", self.claude.seen[-1][2])
        found = self.proxy.status()["groups"][0]["savings"]
        read = (REST * 4 + FIXED * 0.2 + 10 * 20) / 1e6  # what a call costs that reads the cache
        self.assertAlmostEqual(found["money"]["checks"], read)
        self.assertAlmostEqual(found["money"]["avoided"], read)
        self.assertAlmostEqual(found["money"]["saved"], 0)
        self.assertAlmostEqual(found["money"]["saved_by_caching"], (2 * FIXED * 3.8 - FIXED) / 1e6)
        totals = self.proxy.store.totals(entry_name(self.proxy))
        self.assertEqual(totals, entry.costs)
        self.stop()
        self.start(groups=[dict(name="sorting", match="Sort the", model="model")], hot_after=1000)  # the same after a restart
        entry, = self.proxy.entries.values()
        self.assertEqual((entry.costs, entry.cacheable), (totals, FIXED))


def entry_name(proxy):
    name, = proxy.entries
    return name


if __name__ == "__main__":
    unittest.main()
