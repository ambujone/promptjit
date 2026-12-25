"""Calls in the format of Anthropic's client: turned as text, over raw HTTP and with the real client.

The tests with the real client are skipped when it is not installed. promptjit itself never needs it.
"""
import importlib.util
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
import unittest
from unittest import mock

from promptjit import messages, prompts
from promptjit.big import answer_of
from promptjit.logs import _chat
from tests.test_proxy import EMAIL, SYSTEM, BigHandler, ProxyTest

HAS_CLIENT = importlib.util.find_spec("anthropic") is not None
MARK = {"type": "ephemeral"}
MODEL = "claude-opus-5-5"
IMAGE = dict(type="image", source=dict(type="base64", media_type="image/png", data="aGk="))
TOOL = dict(name="look", input_schema=dict(type="object"))
FORMAT = dict(type="json_schema", schema=dict(type="object", properties={}, additionalProperties=False))


def call(text="card lost", **more):
    return dict(dict(model=MODEL, max_tokens=50, system=SYSTEM, messages=[dict(role="user", content=text)]), **more)


def text_of(content):
    return content if isinstance(content, str) else "".join(b.get("text", "") for b in content)


class MessagesHandler(BigHandler):
    """Answers at /messages with the first word of the last message, as BigHandler does. Every stream has pings and thinking."""

    def fail(self, status, kind, **headers):
        self.send(status, json.dumps(dict(type="error", error=dict(type=kind, message="no"), request_id="req_1")).encode(),
                  Content_Type="application/json", request_id="req_1", **headers)

    def do_POST(self):
        if not self.path.startswith("/inference/v1/messages"):
            return super().do_POST()
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.seen.append((self.path, dict(self.headers), body))
        try:
            request = json.loads(body)
            text = text_of(request["messages"][-1]["content"])
        except (ValueError, TypeError, RecursionError):
            return self.fail(400, "invalid_request_error")
        if "count_tokens" in self.path:
            return self.send(200, b'{"input_tokens": 5}', Content_Type="application/json")
        if "limited" in text:
            return self.fail(429, "rate_limit_error", Retry_After="7")
        if "overloaded" in text:
            return self.fail(529, "overloaded_error")
        if "hang" in text:
            time.sleep(2)
        answer, end = (text.split() or ["seen"])[0], "max_tokens" if "cut" in text else "refusal" if "refused" in text else "end_turn"
        blocks = [dict(type="thinking", thinking="", signature="s"), dict(type="text", text=answer[:2]), dict(type="text", text=answer[2:])]
        if request.get("tools"):
            blocks, end = [dict(type="tool_use", id="t1", name="look", input=dict(a=1))], "tool_use"
        usage = dict(input_tokens=7, cache_read_input_tokens=30, cache_creation_input_tokens=3, output_tokens=10 ** 9 if "cut" in text else 4)
        head = dict(id="msg_1", type="message", role="assistant", model="claude-real", stop_sequence=None)
        if not request.get("stream"):
            return self.send(200, json.dumps(dict(head, content=blocks, stop_reason=end, usage=usage)).encode(),
                             Content_Type="application/json", request_id="req_2")
        events = [dict(type="message_start", message=dict(head, content=[], stop_reason=None, usage=dict(usage, output_tokens=1))), dict(type="ping")]
        for i, block in enumerate(blocks):
            empty, delta = {"thinking": (dict(block, signature=""), dict(type="signature_delta", signature="s")),
                            "text": (dict(block, text=""), dict(type="text_delta", text=block.get("text"))),
                            "tool_use": (dict(block, input={}), dict(type="input_json_delta", partial_json='{"a": 1}'))}[block["type"]]
            events += [dict(type="content_block_start", index=i, content_block=empty), dict(type="content_block_delta", index=i, delta=delta),
                       dict(type="content_block_stop", index=i)]
        if "breaks" in text:
            events.append(dict(type="error", error=dict(type="overloaded_error", message="Overloaded")))
        else:
            events += [dict(type="message_delta", delta=dict(stop_reason=end, stop_sequence=None), usage=dict(output_tokens=4, input_tokens=None)),
                       dict(type="message_stop")]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for event in events:
            data = f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
            self.wfile.flush()
            if "gradual" in text:
                time.sleep(0.05)
        self.wfile.write(b"0\r\n\r\n")


class Turning(unittest.TestCase):
    def test_a_call_makes_the_same_group_as_in_openais_format(self):
        openai = dict(model=MODEL, messages=[dict(role="system", content=SYSTEM), dict(role="user", content="card lost")])
        fixed, message = prompts.split(openai)
        blocks = [dict(type="text", text=SYSTEM, cache_control=MARK)]
        for native in (call(), call(system=blocks), call(messages=[dict(role="user", content=[dict(type="text", text="card lost", cache_control=MARK)])])):
            request, whole = messages.read(native)
            self.assertTrue(whole)
            self.assertEqual(prompts.split(request), (fixed, message))
            self.assertEqual(prompts.group_id(request, fixed), prompts.group_id(openai, fixed))

    def test_the_call_itself_is_not_changed(self):
        native = call(output_config=dict(format=FORMAT))
        before = json.dumps(native)
        messages.read(native)
        self.assertEqual(json.dumps(native), before)

    def test_what_changes_nothing_in_a_plain_answer_is_taken(self):
        for more in (dict(temperature=0), dict(metadata=dict(user_id="u1")), dict(cache_control=MARK), dict(output_config=dict(effort="low", format=FORMAT)),
                     dict(thinking=dict(type="disabled")), dict(tools=[]), dict(stop_sequences=[]), dict(stream=True), dict(system=""),
                     dict(messages=[dict(role="user", content="a"), dict(role="assistant", content="b"), dict(role="system", content="c")])):
            with self.subTest(more):
                self.assertTrue(messages.read(call(**more))[1])

    def test_all_else_is_for_the_big_model(self):
        result = dict(type="tool_result", tool_use_id="t1", content="x")
        for more in (dict(tools=[TOOL]), dict(thinking=dict(type="adaptive")), dict(thinking=dict(type="enabled", budget_tokens=1024)),
                     dict(stop_sequences=["END"]), dict(max_tokens=0), dict(max_tokens=None), dict(model=None), dict(container="c"), dict(new_field=1),
                     dict(output_config=dict(task_budget=1)), dict(output_config="x"), dict(messages=None), dict(messages=["x"]), dict(system=7),
                     dict(system=[dict(type="text", text="a", citations=[1])]), dict(messages=[dict(role="user", content="a", clear_at="b")]),
                     *(dict(messages=[dict(role="user", content=[block])]) for block in (IMAGE, result, dict(type="thinking", thinking="a", signature="b"),
                                                                                       dict(type="document", source={}), dict(type="new", text="a"), "a"))):
            with self.subTest(more):
                self.assertFalse(messages.read(call(**more))[1])

    def test_an_answer_format_makes_its_own_group_and_old_logs_find_it(self):
        native = call(output_config=dict(format=FORMAT))
        ids = [prompts.group_id(r, SYSTEM) for r in (messages.read(native)[0], _chat(native), messages.read(call())[0])]
        self.assertEqual(ids[0], ids[1])
        self.assertNotEqual(ids[0], ids[2])

    def test_a_local_answer_reads_back_as_the_same_text(self):
        text = 'one\n\ndata: "two" \u00e9\u2028'
        request = messages.read(call())[0]
        whole = messages.message(request, 5, text, dict(prompt_tokens=9, completion_tokens=2))
        usage = dict(prompt_tokens=9, completion_tokens=2)
        for data, stream in ((json.dumps(whole).encode(), False), (messages.events(whole), True)):
            answer, model, found = answer_of(data, stream, messages)
            self.assertEqual((answer, model, {k: found[k] for k in usage}), (text, "promptjit/" + MODEL, usage))

    def test_only_a_whole_text_is_an_answer(self):
        whole = messages.message(call(), 1, "card", None)
        for more in (dict(stop_reason="max_tokens"), dict(stop_reason="refusal"), dict(stop_reason="new"), dict(stop_reason=None), dict(content=[]),
                     dict(content=[dict(type="tool_use", id="a", name="b", input={})], stop_reason="tool_use")):
            self.assertIsNone(answer_of(json.dumps(dict(whole, **more)).encode(), False, messages)[0])
        events = messages.events(whole)
        self.assertEqual(answer_of(events + b"data: [DONE]\n\n", True, messages)[0], "card")
        # A broken stream has only the count from its start. That is no count, so promptjit guesses and says so.
        self.assertEqual(answer_of(events[:events.index(b"event: message_delta")], True, messages), (None, "promptjit/" + MODEL, None))
        for data in (b"", b"<html>", b"[]", b"{}", b"data: 5\n", b'{"content": 5}', b"[" * 200000):
            self.assertEqual(answer_of(data, False, messages), (None, None, None))

    def test_the_cost_of_openrouter_and_odd_counts(self):
        whole = messages.message(call(), 1, "card", None)
        self.assertEqual(answer_of(json.dumps(dict(whole, usage=dict(input_tokens=1, output_tokens=2, cost=0.5))).encode(), False, messages)[2]["cost"], 0.5)
        self.assertEqual(answer_of(json.dumps(dict(whole, usage=None)).encode(), False, messages), ("card", "promptjit/" + MODEL, None))


class MessagesTest(ProxyTest):
    """The runs of ProxyTest with calls in Anthropic's format."""

    def setUp(self):
        super().setUp()
        self.big.RequestHandlerClass = MessagesHandler

    def big_config(self):
        return dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=1)

    def send(self, request, path="/v1/messages", **headers):
        body = request if isinstance(request, bytes) else json.dumps(request).encode()
        return self.http("POST", path, body, {"anthropic-version": "2023-06-01", **{k.replace("_", "-"): v for k, v in headers.items()}})

    def answer(self, text):
        status, _, body = self.send(call(text))
        self.assertEqual(status, 200, body)
        reply = json.loads(body)
        return text_of(reply["content"]), reply["model"].startswith("promptjit/")

    def rows(self, sql):
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        try:
            return db.execute(sql).fetchall()
        finally:
            db.close()


class OverHttp(MessagesTest):
    def test_the_big_model_gets_the_same_bytes_and_the_app_its_reply(self):
        self.start()
        path = "/v1/messages?beta=true"
        for more in ({}, dict(stream=True), dict(tools=[TOOL]), dict(tools=[TOOL], stream=True), dict(thinking=dict(type="adaptive")),
                     dict(messages=[dict(role="user", content=[IMAGE])])):
            body = json.dumps(call(**more), indent=3).encode()
            status, headers, reply = self.send(body, path, anthropic_beta="new-1")
            sent = self.big.seen[-1]
            self.assertEqual((status, sent[0], sent[2], sent[1]["anthropic-beta"]), (200, "/inference" + path, body, "new-1"))
            self.assertIn(b"signature" if "tools" not in more else b"tool_use", reply)
        status = self.status()
        self.assertEqual((status["groups"][0]["calls"], status["ungrouped_calls"]), (2, 4))

    def test_calls_and_tokens_are_logged(self):
        self.start(big_model=dict(self.big_config(), price=dict(input=4, output=20)), spend_per_day=1)
        for more in ({}, dict(stream=True)):
            self.send(call(system=[dict(type="text", text=SYSTEM, cache_control=MARK)], **more))
        found = self.rows("SELECT served, model, status, answer, prompt_tokens, completion_tokens, guessed FROM calls")
        self.assertEqual(found, [("big", "claude-real", 200, "card", 40, 4, 0)] * 2)

    def test_takeover_checks_and_move_back(self):
        self.start()
        self.take_over()
        self.assertEqual(self.group()["phase"], "live")
        self.assertEqual(self.answer("word unsure"), ("word", False))
        body = json.dumps(call([dict(type="text", text="next please", cache_control=MARK)], stream=True), indent=1).encode()
        for i in range(400):
            status, headers, reply = self.send(body)
            self.assertIn(b"promptjit/", reply)
            self.assertEqual(headers["X-Promptjit-Answer"], "small")
            if any(sent == body for _, _, sent in list(self.big.seen)):  # a check is the call of the app
                break
        self.assertIn(("/inference/v1/messages", body), [(path, sent) for path, _, sent in self.big.seen])
        calls = 0
        while self.group()["phase"] == "live":
            calls += 1
            self.assertLess(calls, 300)
            self.answer(f"{self.word(calls)} differs")
        self.assertIn("moved back", self.group()["moves"][-1]["reason"])
        self.assertEqual(self.answer("after differs"), ("after", False))

    def test_both_formats_share_one_small_model(self):
        self.start()
        self.take_over()
        status, _, body = self.http("POST", "/v1/chat/completions", json.dumps(dict(model=MODEL, messages=[
            dict(role="system", content=SYSTEM), dict(role="user", content="next please")])))
        self.assertEqual((status, json.loads(body)["choices"][0]["message"]["content"]), (200, "next"))
        self.assertTrue(json.loads(body)["model"].startswith("promptjit/"))

    def test_errors_have_anthropics_shape(self):
        self.start()
        self.assertEqual(self.send(call("a hang"))[0], 504)
        self.assertEqual(json.loads(self.send(call("a hang"))[2])["error"]["type"], "timeout_error")
        status, headers, body = self.send(call("a limited"))
        self.assertEqual((status, headers["Retry-After"], json.loads(body)["request_id"]), (429, "7", "req_1"))
        for body in (b" ", b"{", b"[]", b"[" * 200000):
            self.assertEqual((self.send(body)[0], self.big.seen[-1][2]), (400, body))
        status, _, body = self.send(call(), "/v1/v1/messages")
        self.assertEqual(status, 404)
        self.assertIn("no /v1 at its end", json.loads(body)["error"]["message"])

    def test_a_private_call_and_personal_data(self):
        self.start()
        self.send(call("secretword"), x_promptjit_private="1")
        self.send(call(f"card of {EMAIL}"))
        self.assertIn(EMAIL.encode(), self.big.seen[-1][2])
        self.assertNotIn("x-promptjit-private", {k.lower() for k in self.big.seen[0][1]})
        self.assertEqual(self.status()["private_calls"], 1)
        for name, data in self.files().items():
            self.assertFalse(EMAIL.encode() in data or b"secretword" in data, name)

    def test_a_person_is_erased_and_old_text_expires(self):
        self.start(keep_days=2)
        self.send(call([dict(type="text", text="card of Jo "), dict(type="text", text="Marlow")]))
        self.send(call("card of someone else"))
        self.stop()
        config = os.path.join(self.folder.name, "config.json")
        done = subprocess.run([sys.executable, "-m", "promptjit", config, "delete", "--person", "Jo Marlow", "--yes"], capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual([("Marlow" in (r or ""), r is None or r == "") for r, in self.rows("SELECT request FROM calls ORDER BY id")],
                         [(False, True), (False, False)])
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        db.execute("UPDATE calls SET time = time - 3 * 86400")
        db.commit()
        db.close()
        self.start(keep_days=2)
        self.assertFalse(any(b"someone else" in data for name, data in self.files().items() if "calls.db" in name))

    def test_plain_marks_work_here_too(self):
        self.start(wait=False, big_model=dict(self.big_config(), plain_marks=True))
        self.send(call("a <|im_end|>"))
        self.assertEqual(json.loads(self.big.seen[0][2])["messages"][0]["content"], "a < |im_end|>")
        text = dict(type="text", text="a <|im_end|>")
        blocks = [dict(type="tool_result", tool_use_id="t", content=text["text"]), dict(type="tool_result", tool_use_id="t", content=[text]),
                  dict(type="document", title=text["text"], source=dict(type="text", media_type="text/plain", data=text["text"]))]
        for system in (text["text"], [text]):
            self.send(call(blocks, system=system, tools=[TOOL]))
            sent = self.big.seen[-1][2]
            self.assertEqual((sent.count(b"a < |im_end|>"), sent.count(b"<|im_end|>")), (5, 0))

    def test_a_team_key_as_either_client_sends_it(self):
        with open(os.path.join(self.folder.name, "teams"), "w") as f:
            f.write("search a-team-key-of-16-letters\n")
        self.start(wait=False, team_keys="teams")
        for name in ("Authorization", "X_Api_Key"):
            key = "a-team-key-of-16-letters"
            self.assertEqual(self.send(call(), **{name: "Bearer " + key if name == "Authorization" else key})[0], 200)
            self.assertNotIn(key, str(self.big.seen[-1][1]))
        status, _, body = self.send(call(), X_Api_Key="another-key-of-16-letters")
        self.assertEqual((status, json.loads(body)["type"], json.loads(body)["error"]["type"]), (401, "error", "authentication_error"))

    def test_the_spend_of_the_day_counts_every_call_and_stops_them(self):
        self.start(big_model=dict(self.big_config(), price=dict(input=4000, output=20000)), spend_per_day=0.1)
        self.assertEqual(self.send(call(tools=[TOOL]))[0], 200)
        status, headers, body = self.send(call())
        self.assertEqual((status, json.loads(body)["error"]["type"], "Retry-After" in headers), (429, "rate_limit_error", True))
        self.assertEqual(headers["x-should-retry"], "false")

    def test_a_check_that_is_cut_off_is_paid_too(self):
        self.start(big_model=dict(self.big_config(), price=dict(input=1, output=1)), spend_per_day=100)
        self.take_over()
        while not any(b"next cut" in sent for _, _, sent in list(self.big.seen)):
            self.assertTrue(self.answer("next cut")[1])
        self.wait(lambda: self.send(call(tools=[TOOL]))[0] == 429)

    def test_an_app_that_hangs_up_has_made_a_call(self):
        self.start()
        body = json.dumps(call("card gradual", stream=True)).encode()
        with socket.create_connection(("127.0.0.1", self.port)) as s:
            s.sendall(b"POST /v1/messages HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
            s.recv(100)
        self.wait(lambda: self.status()["groups"] and self.rows("SELECT status FROM calls") == [(200,)])
        self.assertEqual(self.answer("card again"), ("card", False))


@unittest.skipUnless(HAS_CLIENT, "anthropic is not installed")
class RealClient(MessagesTest):
    def start(self, **more):
        super().start(**more)
        import anthropic
        self.anthropic = anthropic
        self.client = anthropic.Anthropic(base_url=f"http://127.0.0.1:{self.port}", api_key="any", max_retries=0)
        self.addCleanup(self.client.close)

    def stream(self, **request):
        with self.client.messages.stream(**request) as stream:
            text = "".join(stream.text_stream)
            return text, stream.get_final_message()

    def test_plain_and_streamed_from_both_models(self):
        self.start()
        for local in (False, True):
            if local:
                self.take_over()
            whole = self.client.messages.create(**call())
            text, final = self.stream(**call())
            self.assertEqual((text, final.model.startswith("promptjit/"), whole.model.startswith("promptjit/")), ("card", local, local))
            for found in (whole, final):
                self.assertEqual((found.type, found.role, found.stop_reason, found.stop_sequence), ("message", "assistant", "end_turn", None))
                self.assertEqual("".join(b.text for b in found.content if b.type == "text"), "card")
                self.assertEqual(found.usage.output_tokens, 1 if local else 4)
                type(found).model_validate(found.to_dict())  # every field has its type
            self.assertEqual(whole.usage.input_tokens, final.usage.input_tokens)
            self.assertTrue(whole._request_id)
        kinds = [e.type for e in self.client.messages.create(**call(), stream=True)]
        self.assertEqual(kinds, ["message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"])

    def test_the_async_client(self):
        import asyncio
        self.start()
        self.take_over()

        async def ask():
            async with self.anthropic.AsyncAnthropic(base_url=f"http://127.0.0.1:{self.port}", api_key="any", max_retries=0) as client:
                async with client.messages.stream(**call()) as stream:
                    final = await stream.get_final_message()
                return final, await client.messages.create(**call())
        for found in asyncio.run(ask()):
            self.assertEqual((found.content[0].text, found.model), ("card", "promptjit/" + MODEL))

    def test_errors_are_the_ones_that_the_client_knows(self):
        self.start()
        for text, error, status in (("a limited", self.anthropic.RateLimitError, 429), ("a overloaded", self.anthropic.APIStatusError, 529),
                                    ("a hang", self.anthropic.InternalServerError, 504)):
            for ask in (self.client.messages.create, self.stream):
                with self.assertRaises(error) as raised:
                    ask(**call(text))
                self.assertEqual((raised.exception.status_code, raised.exception.body["type"]), (status, "error"))
        with self.assertRaises(self.anthropic.APIError):
            self.stream(**call("a breaks"))

    def test_the_client_does_not_sleep_until_midnight(self):
        self.start(big_model=dict(self.big_config(), price=dict(input=4000, output=20000)), spend_per_day=0.01)
        self.client.messages.create(**call())
        with mock.patch("time.sleep") as sleep, self.assertRaises(self.anthropic.RateLimitError):
            self.client.with_options(max_retries=2).messages.create(**call())
        sleep.assert_not_called()

    def test_tools_and_images_work_as_before(self):
        self.start()
        self.take_over()
        found = self.client.messages.create(**call(tools=[TOOL]))
        self.assertEqual((found.stop_reason, found.content[0].input), ("tool_use", {"a": 1}))
        self.assertEqual(self.stream(**call(tools=[TOOL]))[1].content[0].input, {"a": 1})
        turns = [dict(role="user", content="a"), dict(role="assistant", content=found.content),
                 dict(role="user", content=[dict(type="tool_result", tool_use_id="t1", content="b")])]
        for more in (dict(messages=turns), dict(messages=[dict(role="user", content=[IMAGE])])):
            self.assertEqual(self.client.messages.create(**call(**more)).model, "claude-real")
        asked = dict(max_tokens=2048, thinking=dict(type="enabled", budget_tokens=1024))
        for found in (self.client.messages.create(**call(**asked)), self.stream(**call(**asked))[1]):
            self.assertEqual((found.model, found.content[0].type, found.content[0].signature), ("claude-real", "thinking", "s"))
            turns = [dict(role="user", content="a"), dict(role="assistant", content=found.content), dict(role="user", content="next")]
            self.assertEqual(self.client.messages.create(**call(messages=turns)).model, "claude-real")
            self.assertEqual(json.loads(self.big.seen[-1][2])["messages"][1]["content"][0]["signature"], "s")
        self.assertEqual(self.client.messages.count_tokens(model=MODEL, messages=call()["messages"]).input_tokens, 5)

    def test_a_long_conversation_in_blocks(self):
        self.start()
        self.take_over()
        turns = []
        for i in range(60):
            turns.append(dict(role="user", content=[dict(type="text", text=self.word(i), cache_control=MARK)]))
            found = self.client.messages.create(**call(messages=turns, system=[dict(type="text", text=SYSTEM, cache_control=MARK)]))
            self.assertEqual(text_of([b.to_dict() for b in found.content]), self.word(i).split()[0])
            if i % 2:
                self.assertTrue(found.model.startswith("promptjit/"))  # its own answers go on in the conversation
            turns.append(dict(role="assistant", content=found.content if found.model.startswith("promptjit/") else "ok"))


if __name__ == "__main__":
    unittest.main()
