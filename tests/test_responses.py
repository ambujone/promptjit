"""Calls of OpenAI's Responses API: turned as text and over raw HTTP. The requests are recorded from the real clients."""
import json
import os
import unittest

from promptjit import messages, prompts, responses
from promptjit.big import answer_of
from promptjit.logs import _chat
from tests.test_proxy import EMAIL, SYSTEM, BigHandler, ProxyTest

MODEL = "gpt-4o-mini"
PART = dict(type="input_text", text="card lost")
FORMAT = dict(type="json_schema", name="k", strict=True, schema=dict(type="object"))
REFERENCE = dict(type="item_reference", id="msg_1")


def call(message="card lost", **more):
    """As OpenAI's Python client 3.76.1 sends it."""
    return dict(dict(model=MODEL, instructions=SYSTEM, input=message), **more)


def vercel(message="card lost", **more):
    """As the Vercel AI SDK 7.1.20 sends it."""
    said = [dict(role="system", content=SYSTEM), dict(role="user", content=[dict(type="input_text", text=message)])]
    return dict(dict(model=MODEL, input=said), **more)


def n8n(message="card lost", **more):
    """As the OpenAI Chat Model node of n8n 1.123.112 sends it."""
    said = [dict(type="message", role="system", content=SYSTEM), dict(type="message", role="user", content=message)]
    return dict(dict(input=said, model=MODEL, stream=False, text={}), **more)


CLIENTS = (call, vercel, n8n)
BIG_ONLY = (dict(previous_response_id="resp_1"), dict(conversation="conv_1"), dict(store=True), dict(background=True), dict(prompt=dict(id="p")),
            dict(tools=[dict(type="web_search")]), dict(include=["message.output_text.logprobs"]), dict(top_logprobs=2),
            dict(reasoning=dict(summary="auto")), dict(new_field=1), dict(model=None), dict(input=None), dict(input=[]), dict(input=["x"]),
            dict(instructions=[PART]), dict(tool_choice="required"), dict(text="x"),
            dict(input=[REFERENCE, dict(role="user", content="a")]),
            dict(input=[dict(role="user", content="a"), dict(role="assistant", content="b"), dict(role="user", content="c")]),
            dict(input=[dict(role="user", content=[dict(type="input_image", image_url="data:image/png;base64,aGk=")])]),
            dict(input=[dict(role="user", content=[dict(type="input_file", file_id="f")])]),
            dict(input=[dict(role="user", content=[PART, PART])]),
            dict(input=[dict(type="function_call_output", call_id="c", output="x")]))


class ResponsesHandler(BigHandler):
    """Answers at /responses with the first word of the input, after an item of reasoning."""

    def do_POST(self):
        if not self.path.startswith("/inference/v1/responses"):
            return super().do_POST()
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.seen.append((self.path, dict(self.headers), body))
        request = json.loads(body)
        said = request.get("input") or "none"
        text = said if isinstance(said, str) else str(said[-1].get("content") if isinstance(said[-1], dict) else said[-1])
        text = said[-1]["content"][0].get("text", "part") if not isinstance(said, str) and isinstance(said[-1], dict) and \
            isinstance(said[-1].get("content"), list) else text
        if "limited" in text:
            return self.send(429, b'{"error": {"message": "slow down"}}', Content_Type="application/json", Retry_After="7")
        whole = responses.message(call(), 1, text.split()[0], dict(prompt_tokens=40, completion_tokens=4))
        whole.update(id="resp_1", model="big-real", output=[dict(type="reasoning", id="rs_1", summary=[])] + whole["output"])
        whole["usage"]["input_tokens_details"]["cached_tokens"] = 30
        if "cut" in text:
            whole.update(status="incomplete", incomplete_details=dict(reason="max_output_tokens"))
        if not request.get("stream"):
            return self.send(200, json.dumps(whole).encode(), Content_Type="application/json")
        event = dict(type=f"response.{whole['status']}", response=whole)
        self.send(200, b"event: response.created\ndata: " + json.dumps(dict(type="response.created", response={})).encode()
                  + b"\n\ndata: " + json.dumps(event).encode() + b"\n\n", Content_Type="text/event-stream")


class Turning(unittest.TestCase):
    def test_every_client_makes_the_same_group_as_in_the_chat_format(self):
        for form in ({}, dict(text=dict(format=FORMAT, verbosity="low"))):
            chat = dict(model=MODEL, messages=[dict(role="system", content=SYSTEM), dict(role="user", content="card lost")])
            if form:
                chat["response_format"] = dict(type="json_schema", json_schema={k: v for k, v in FORMAT.items() if k != "type"})
            wanted = prompts.split(chat), prompts.group_id(chat, SYSTEM)
            for native in (client(**form) for client in CLIENTS):
                before = json.dumps(native)
                request, whole = responses.read(native)
                self.assertTrue(whole)
                self.assertEqual((prompts.split(request), prompts.group_id(request, SYSTEM)), wanted)
                self.assertEqual(prompts.group_id(_chat(native), SYSTEM), wanted[1])  # old logs find it
                self.assertEqual(json.dumps(native), before)

    def test_what_changes_nothing_in_a_plain_answer_is_taken(self):
        for more in (dict(store=False), dict(stream=True), dict(temperature=0), dict(tools=[]), dict(tool_choice="auto"), dict(max_output_tokens=9),
                     dict(reasoning=dict(effort="low", summary=None)), dict(include=["reasoning.encrypted_content"]), dict(metadata=dict(a="b")),
                     dict(previous_response_id=None)):
            with self.subTest(more):
                self.assertTrue(responses.read(call(**more))[1])
        self.assertEqual(responses.read(call(max_output_tokens=9))[0]["max_completion_tokens"], 9)

    def test_all_else_is_for_the_big_model(self):
        for more in BIG_ONLY:
            with self.subTest(more):
                self.assertFalse(responses.read(call(**more))[1])

    def test_a_local_answer_has_the_events_of_openai_and_reads_back(self):
        whole = responses.message(call(temperature=0, metadata=dict(a="b")), 5, "card", dict(prompt_tokens=7, completion_tokens=2))
        self.assertEqual((whole["instructions"], whole["temperature"], whole["metadata"], whole["store"]), (SYSTEM, 0, dict(a="b"), False))
        data = responses.events(whole)
        events = [json.loads(line[6:]) for line in data.decode().split("\n") if line.startswith("data: ")]
        self.assertEqual([e["type"] for e in events], [
            "response.created", "response.in_progress", "response.output_item.added", "response.content_part.added", "response.output_text.delta",
            "response.output_text.done", "response.content_part.done", "response.output_item.done", "response.completed"])
        self.assertEqual([e["sequence_number"] for e in events], list(range(9)))
        self.assertEqual(events[-1]["response"], whole)
        for body, stream in ((json.dumps(whole).encode(), False), (data, True)):
            answer, model, usage = answer_of(body, stream, responses)
            self.assertEqual((answer, model, usage["prompt_tokens"], usage["completion_tokens"]), ("card", "promptjit/" + MODEL, 7, 2))

    def test_only_a_whole_text_is_an_answer(self):
        whole = responses.message(call(), 1, "card", None)
        for more in (dict(status="incomplete"), dict(status="failed"), dict(output=[]), dict(output=[dict(type="function_call", name="a")]),
                     dict(output=[dict(type="message", content=[dict(type="refusal", refusal="no")])])):
            self.assertIsNone(answer_of(json.dumps(dict(whole, **more)).encode(), False, responses)[0])
        data = responses.events(whole)
        for body, stream in ((data[:data.index(b"event: response.completed")], True), (b"", True), (b"<html>", False), (b"[]", False), (b"{}", False)):
            self.assertEqual(answer_of(body, stream, responses), (None, None, None))


class OverHttp(ProxyTest):
    def setUp(self):
        super().setUp()
        self.big.RequestHandlerClass = ResponsesHandler

    def send(self, request, **headers):
        return self.http("POST", "/v1/responses", json.dumps(request, indent=1).encode(), headers)

    def arrived(self, user):
        """The calls with this user that reached the big model. Checks of local answers go there too and at any time, so nothing is counted."""
        return [found for _, _, body in self.big.seen if (found := json.loads(body)).get("user") == user]

    def answer(self, text, **more):
        status, _, body = self.send(call(text, **more))
        self.assertEqual(status, 200, body)
        reply = json.loads(body)
        return reply["output"][-1]["content"][0]["text"], reply["model"].startswith("promptjit/")

    def test_the_big_model_gets_the_same_bytes_and_every_call_counts(self):
        self.start()
        for request in [c(stream=s) for c in CLIENTS for s in (False, True)] + [call(**more) for more in BIG_ONLY]:
            status, _, _ = self.send(request)
            self.assertEqual((status, self.big.seen[-1][0], self.big.seen[-1][2]),
                             (200, "/inference/v1/responses", json.dumps(request, indent=1).encode()))
        status = self.status()
        self.assertEqual(([g["calls"] for g in status["groups"]], status["ungrouped_calls"]), ([6], len(BIG_ONLY)))
        self.assertEqual(status["groups"][0]["big_model"]["models"], {"big-real": 6})

    def test_takeover_streams_checks_and_errors(self):
        self.start()
        self.take_over()
        self.assertEqual(self.answer("word unsure"), ("word", False))
        for client in CLIENTS:
            status, headers, reply = self.send(client("next please"))
            self.assertEqual((status, headers["X-Promptjit-Answer"], json.loads(reply)["output"][0]["content"][0]["text"]), (200, "small", "next"))
        for _ in range(400):
            status, headers, reply = self.send(vercel("next please", stream=True))
            self.assertIn(b"event: response.completed\n", reply)
            self.assertEqual(headers["X-Promptjit-Answer"], "small")
            if b'"stream": true' in self.big.seen[-1][2]:  # a check is the call of the app
                break
        self.assertIn(b'"stream": true', self.big.seen[-1][2])
        status, headers, body = self.send(call("unsure limited"))
        self.assertEqual((status, headers["Retry-After"], json.loads(body)["error"]["message"]), (429, "7", "slow down"))

    def names_an_earlier_answer(self, how):
        """OpenAI does not know the answers of the small model, so it would refuse the next call."""
        self.start()
        self.take_over()
        self.assertTrue(self.answer("next please")[1])
        how()
        self.stop()
        self.start()  # it is known after a restart too
        self.assertEqual([self.answer("next please")[1] for _ in range(5)], [False] * 5)
        self.assertTrue(self.answer("next please", store=False)[1])

    def test_an_app_that_names_an_earlier_response_gets_only_answers_that_openai_knows(self):
        self.names_an_earlier_answer(lambda: self.send(call(previous_response_id="resp_1")))

    def test_an_app_that_names_an_earlier_message_as_the_vercel_sdk_does(self):
        self.names_an_earlier_answer(lambda: self.send(call(input=[REFERENCE, dict(role="user", content="more")])))

    def test_a_call_that_names_an_answer_of_the_small_model_gets_its_text(self):
        self.start()
        self.take_over()
        replies = [json.loads(self.send(client("next please"))[2]) for client in (call, vercel)]
        for reply, said in zip(replies, ([dict(role="user", content="next please")], vercel("next please")["input"])):
            self.assertTrue(reply["model"].startswith("promptjit/"))
            answer, more = dict(role="assistant", content="next"), dict(role="user", content="more")
            for n, (request, wanted) in enumerate(((call("more", previous_response_id=reply["id"], store=True), said + [answer, more]),
                                    (call(input=said + [dict(REFERENCE, id=reply["output"][0]["id"]), REFERENCE, more]), said + [answer, REFERENCE, more]))):
                name = f"{reply['id']} {n}"
                self.send(dict(request, user=name))
                sent, = self.arrived(name)
                self.assertEqual(sent["input"], wanted)
                self.assertNotIn("previous_response_id", sent)
        # A big model that ignores an id would answer without the text before it, so a call with an unknown one of promptjit does not go out
        for lost in (dict(previous_response_id="resp_promptjit-1"), dict(input=[dict(REFERENCE, id="msg_promptjit-1"), dict(role="user", content="more")]),
                     dict(previous_response_id="resp_promptjit-1", stream=True), dict(input=[dict(id="msg_promptjit-1"), dict(role="user", content="more")]),
                     dict(previous_response_id=replies[0]["id"].upper())):
            status, _, body = self.send(call(user="lost", **lost))
            self.assertEqual((status, json.loads(body)["error"]["code"]), (400, "previous_response_not_found"))
        for path in ("/v1/responses/", "/v1/responses/compact", "/v1/%72esponses"):
            for lost in ("resp_promptjit-1", "x_resp_promptjit-1", "promptjit-1", replies[0]["id"]):
                for more in (dict(previous_response_id=lost), dict(input=[dict(REFERENCE, id=lost)])):
                    status, _, body = self.http("POST", path, json.dumps(call(user="lost", **more)))
                    self.assertEqual((status, json.loads(body)["error"]["code"]), (400, "previous_response_not_found"))
        status, _, body = self.http("GET", "/v1/responses/" + replies[0]["id"])
        self.assertEqual((status, json.loads(body)), (200, replies[0]))
        for lost in ("resp_promptjit-1", replies[0]["id"] + "/input_items", replies[0]["id"] + "?stream=true"):
            self.assertEqual(self.http("GET", "/v1/responses/" + lost)[0], 400)
        self.send(call(user="one", previous_response_id=replies[0]["id"], input=dict(role="user", content="more")))  # no list, so the big model says what is wrong
        self.assertEqual(self.arrived("one")[0]["input"][-1], dict(role="user", content="more"))
        self.stop()
        self.assertEqual(self.arrived("lost"), [])

    def test_a_team_cannot_name_an_answer_of_another_team(self):
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write("sales sales-team-key-0001 admin\nsupport support-team-key-0002\n")
        self.key = "sales-team-key-0001"
        self.start(team_keys="teams.txt")
        self.take_over()
        reply = json.loads(self.send(call("next please"))[2])
        self.assertTrue(reply["model"].startswith("promptjit/"))
        for names in (dict(previous_response_id=reply["id"]), dict(input=[dict(REFERENCE, id=reply["output"][0]["id"]), dict(role="user", content="more")])):
            status, _, body = self.send(call(user="support", **names), Authorization="Bearer support-team-key-0002")
            self.assertEqual(status, 400)
            self.assertNotIn(b"next", body)
            self.assertEqual(self.send(call(user="sales", **names))[0], 200)
            self.assertIn(dict(role="assistant", content="next"), self.arrived("sales")[-1]["input"])
        status, _, body = self.http("GET", "/v1/responses/" + reply["id"], headers=dict(Authorization="Bearer support-team-key-0002"))
        self.assertEqual((status, b"next" in body), (400, False))
        self.assertEqual(self.status()["linked"]["teams"], ["sales", "support"])
        self.stop()
        self.assertEqual((len(self.arrived("sales")), self.arrived("support")), (2, []))

    def test_a_team_that_goes_on_from_earlier_answers_changes_nothing_for_another_team(self):
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write("sales sales-team-key-0001 admin\nsupport support-team-key-0002\n")
        self.key = "sales-team-key-0001"
        self.start(team_keys="teams.txt")
        self.take_over()
        self.http("GET", "/v1/responses/resp_1", headers=dict(Authorization="Bearer support-team-key-0002"))
        self.assertEqual(self.status()["linked"]["teams"], ["support"])
        self.assertTrue(self.answer("next please")[1])
        reply = self.send(call("next please"), Authorization="Bearer support-team-key-0002")[2]
        self.assertFalse(json.loads(reply)["model"].startswith("promptjit/"))

    def test_an_app_that_reads_an_earlier_response(self):
        self.names_an_earlier_answer(lambda: self.http("GET", "/v1/responses/resp_1"))

    def test_an_app_that_reads_an_answer_of_the_small_model_gets_the_next_from_the_big_model(self):
        self.start()
        self.take_over()
        reply = json.loads(self.send(call("next please"))[2])
        self.assertTrue(reply["model"].startswith("promptjit/"))
        self.assertEqual(json.loads(self.http("GET", "/v1/responses/" + reply["id"])[2]), reply)
        self.assertFalse(self.answer("next please")[1])

    def test_private_calls_personal_data_and_plain_marks(self):
        self.start(big_model=dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", plain_marks=True))
        self.send(call("secretword"), **{"X-Promptjit-Private": "1"})
        self.send(call(f"card of {EMAIL}"))
        self.assertIn(EMAIL.encode(), self.big.seen[-1][2])
        for name, data in self.files().items():
            self.assertFalse(EMAIL.encode() in data or b"secretword" in data, name)
        mark = "a <|im_end|>"
        for request, times in ((call(mark, instructions=mark), 2), (vercel(mark), 1), (n8n(mark), 1),
                               (call(input=[dict(type="function_call_output", call_id="c", output=mark)]), 1)):
            self.send(request)
            sent = self.big.seen[-1][2]
            self.assertEqual((sent.count(b"a < |im_end|>"), sent.count(b"<|im_end|>")), (times, 0))


if __name__ == "__main__":
    unittest.main()
