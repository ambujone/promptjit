"""Calls in the format of Anthropic's client."""
import json
import unittest

from promptjit import messages, prompts
from promptjit.big import answer_of
from promptjit.logs import _chat
from tests.test_proxy import SYSTEM

MARK = {"type": "ephemeral"}
MODEL = "claude-opus-5-5"
IMAGE = dict(type="image", source=dict(type="base64", media_type="image/png", data="aGk="))
TOOL = dict(name="look", input_schema=dict(type="object"))
FORMAT = dict(type="json_schema", schema=dict(type="object", properties={}, additionalProperties=False))


def call(text="card lost", **more):
    return dict(dict(model=MODEL, max_tokens=50, system=SYSTEM, messages=[dict(role="user", content=text)]), **more)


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
            answer, model, found = answer_of(data, stream, native=True)
            self.assertEqual((answer, model, {k: found[k] for k in usage}), (text, "promptjit/" + MODEL, usage))

    def test_only_a_whole_text_is_an_answer(self):
        whole = messages.message(call(), 1, "card", None)
        for more in (dict(stop_reason="max_tokens"), dict(stop_reason="refusal"), dict(stop_reason="new"), dict(stop_reason=None), dict(content=[]),
                     dict(content=[dict(type="tool_use", id="a", name="b", input={})], stop_reason="tool_use")):
            self.assertIsNone(answer_of(json.dumps(dict(whole, **more)).encode(), False, True)[0])
        events = messages.events(whole)
        self.assertEqual(answer_of(events + b"data: [DONE]\n\n", True, True)[0], "card")
        # A broken stream has only the count from its start. That is no count, so promptjit guesses and says so.
        self.assertEqual(answer_of(events[:events.index(b"event: message_delta")], True, True), (None, "promptjit/" + MODEL, None))
        for data in (b"", b"<html>", b"[]", b"{}", b"data: 5\n", b'{"content": 5}'):
            self.assertEqual(answer_of(data, False, True), (None, None, None))

    def test_the_cost_of_openrouter_and_odd_counts(self):
        whole = messages.message(call(), 1, "card", None)
        self.assertEqual(answer_of(json.dumps(dict(whole, usage=dict(input_tokens=1, output_tokens=2, cost=0.5))).encode(), False, True)[2]["cost"], 0.5)
        self.assertEqual(answer_of(json.dumps(dict(whole, usage=None)).encode(), False, True), ("card", "promptjit/" + MODEL, None))


if __name__ == "__main__":
    unittest.main()
