"""Old logs: each kind of line."""
import gzip
import json
import os
import tempfile
import unittest

from promptjit.logs import read

SYSTEM = "Sort the message."


def chat(text, answer="a", **more):
    return dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text), dict(role="assistant", content=answer)], **more)


def completion(answer, end="stop", tokens=(10, 2)):
    return dict(model="big-1", choices=[dict(index=0, message=dict(role="assistant", content=answer), finish_reason=end)],
                usage=dict(prompt_tokens=tokens[0], completion_tokens=tokens[1]))


class Files(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.folder.cleanup()

    def write(self, name, lines, opener=open):
        path = os.path.join(self.folder.name, name)
        with opener(path, "wt") as f:
            f.write("".join(line if isinstance(line, str) else json.dumps(line) + "\n" for line in lines))
        return path

    def read(self, *paths):
        broken = []
        return list(read(paths, broken)), broken


class Reading(Files):
    def test_openai_chat_lines(self):
        request = dict(model="m", messages=chat("x")["messages"][:2])
        calls, broken = self.read(self.write("chat.jsonl", [
            chat("x", "a", model="m", usage=dict(prompt_tokens=7, completion_tokens=1)),
            dict(request, response=completion("b")),
            dict(request=request, response=completion("c", end="length")),
            dict(model="m", messages=request["messages"]),  # a request without its answer
        ]))
        self.assertEqual(broken, [])
        self.assertEqual([(c.request, c.answer, c.tokens) for c in calls],
                         [(request, "a", 8), (request, "b", 12), (request, None, 12), (request, None, None)])

    def test_openai_batch_files_in_any_order(self):
        inputs = [dict(custom_id=f"r{i}", method="POST", url="/v1/chat/completions", body=dict(model="m", messages=[dict(role="user", content=str(i))]))
                  for i in range(4)]
        outputs = [dict(id="b3", custom_id="r3", response=dict(status_code=500, body=dict(error="x")), error=None),
                   dict(id="b9", custom_id="r9", response=dict(status_code=200, body=completion("lost")), error=None),
                   dict(id="b1", custom_id="r1", response=dict(status_code=200, body=completion("one")), error=None),
                   dict(id="b0", custom_id="r0", response=dict(status_code=200, body=completion("zero")), error=None)]
        out = self.write("out.jsonl", outputs)
        calls, broken = self.read(out, self.write("in.jsonl", inputs))
        self.assertEqual([(c.request["messages"][0]["content"], c.answer) for c in calls], [("0", "zero"), ("1", "one"), ("2", None), ("3", None)])
        self.assertEqual(broken, [f"{out} line 2: a batch answer without its request. Give the batch input file too"])

    def test_litellm_payloads(self):
        payload = dict(id="x", call_type="acompletion", model="gpt-4o-mini", messages=chat("x")["messages"][:2], response=completion("a"),
                       response_cost=0.002, prompt_tokens=30, completion_tokens=2, status="success",
                       model_parameters=dict(temperature=0, response_format=dict(type="json_object")))
        calls, broken = self.read(self.write("litellm.jsonl", [payload, dict(payload, status="failure"), dict(standard_logging_object=payload)]))
        self.assertEqual(broken, [])
        self.assertEqual([(c.answer, c.tokens, c.cost) for c in calls], [("a", 32, 0.002), (None, 32, 0.002), ("a", 32, 0.002)])
        self.assertEqual(calls[0].request["response_format"], dict(type="json_object"))
        self.assertEqual(calls[0].request["model"], "gpt-4o-mini")

    def test_broken_lines_are_named_and_the_rest_is_read(self):
        path = self.write("calls.jsonl", [chat("x"), "not json\n", "\n", "[1, 2]\n", dict(hello="world"), chat("y")])
        calls, broken = self.read(path)
        self.assertEqual(len(calls), 2)
        self.assertEqual(broken, [f"{path} line 2: not JSON", f"{path} line 4: not a JSON object",
                                  f"{path} line 5: not a call of a kind promptjit knows"])

    def test_gzip(self):
        calls, _ = self.read(self.write("calls.jsonl.gz", [chat("x")], gzip.open))
        self.assertEqual(calls[0].answer, "a")


if __name__ == "__main__":
    unittest.main()
