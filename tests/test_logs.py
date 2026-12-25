"""Old logs: each kind of line, the check of them and their import."""
import collections
import contextlib
import gzip
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from unittest import mock

from promptjit import prompts
from promptjit.__main__ import check_logs, new
from promptjit.check import EXAMPLE, SAMPLE, check, files, grouped, load
from promptjit.forecast import LIMIT, forecast
from promptjit.logs import COPY, FILE, STEP, TWICE, Call, plain, read
from promptjit.store import Store

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYSTEM = "Sort the message."


def chat(text, answer="a", **more):
    return dict(messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text), dict(role="assistant", content=answer)], **more)


def completion(answer, end="stop", tokens=(10, 2)):
    return dict(model="big-1", choices=[dict(index=0, message=dict(role="assistant", content=answer), finish_reason=end)],
                usage=dict(prompt_tokens=tokens[0], completion_tokens=tokens[1]))


def word(i):
    """A separate message for each number. Digits do not count, so it spells them with letters."""
    return "".join(chr(107 + int(c)) for c in str(i)) + " please"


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
        broken, self.left = [], collections.Counter()
        return list(read(paths, broken, self.left)), broken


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
        self.assertEqual([(c.request, c.answer, c.usage and c.usage["prompt_tokens"]) for c in calls],
                         [(request, "a", 7), (request, "b", 10), (request, None, 10), (request, None, None)])

    def test_the_cost_that_openrouter_reports(self):
        byok = dict(prompt_tokens=7, completion_tokens=1, cost=0.0001, is_byok=True, cost_details=dict(upstream_inference_cost=0.002))
        request = dict(model="m", messages=chat("x")["messages"][:2])
        calls, _ = self.read(self.write("chat.jsonl", [
            dict(request, response=dict(completion("a"), usage=dict(prompt_tokens=7, completion_tokens=1, cost=0.003))),
            dict(request=request, response=dict(completion("a"), usage=byok)),
            chat("x", usage=dict(prompt_tokens=7, completion_tokens=1, cost=0.004)),
            chat("x", usage=dict(prompt_tokens=7, completion_tokens=1)),
        ]))
        self.assertEqual([c.cost for c in calls], [0.003, 0.0021, 0.004, None])

    def test_the_time_of_a_call(self):
        request, at = dict(model="m", messages=chat("x")["messages"][:2]), 1796119200.0
        row = dict(id="1", trace_id="t", type="GENERATION", input=request, output="a", start_time="2026-12-01 10:00:00.123000")
        lines = [dict(request=request, response=dict(completion("a"), created=int(at))), dict(chat("x"), timestamp="2026-12-01T10:00:00.123Z"),
                 dict(messages=request["messages"], response_cost=1, startTime=at), dict(chat("x"), time=at * 1000), row,
                 chat("x"), dict(chat("x"), time="soon"), dict(chat("x"), time=5)]
        self.assertEqual([self.read(self.write("calls.jsonl", [line]))[0][0].time for line in lines], [at] * 5 + [None] * 3)
        batch = self.write("in.jsonl", [dict(custom_id="1", body=request)])
        answers = self.write("out.jsonl", [dict(custom_id="1", response=dict(status_code=200, body=dict(completion("a"), created=int(at))))])
        self.assertEqual(self.read(batch, answers)[0][0].time, at)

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
        calls, broken = self.read(self.write("litellm.jsonl", [payload, dict(payload, id="y", status="failure"),
                                                                    dict(standard_logging_object=dict(payload, id="z"))]))
        self.assertEqual(broken, [])
        usage = dict(prompt_tokens=30, completion_tokens=2)
        self.assertEqual([(c.answer, c.usage, c.cost) for c in calls], [("a", usage, 0.002), (None, usage, 0.002), ("a", usage, 0.002)])
        self.assertEqual(calls[0].request["response_format"], dict(type="json_object"))
        self.assertEqual(calls[0].request["model"], "gpt-4o-mini")

    def test_anthropic_batches_and_calls(self):
        """https://platform.claude.com/docs/en/build-with-claude/batch-processing"""
        def message(text, end="end_turn"):
            return dict(id="msg", type="message", role="assistant", model="claude", content=[dict(type="text", text=text)], stop_reason=end,
                        stop_sequence=None, usage=dict(input_tokens=7, cache_read_input_tokens=20, cache_creation_input_tokens=3, output_tokens=2))
        asked = [dict(custom_id=f"r{i}", params=dict(model="claude", max_tokens=64, system=[dict(type="text", text=SYSTEM)],
                                                     messages=[dict(role="user", content=str(i))])) for i in range(4)]
        results = self.write("results.jsonl", [dict(custom_id="r2", result=dict(type="errored", error=dict(type="error"))),
                                               dict(custom_id="r1", result=dict(type="succeeded", message=message("cut", "max_tokens"))),
                                               dict(custom_id="r0", result=dict(type="succeeded", message=message("zero")))])
        usage = dict(prompt_tokens=30, completion_tokens=2)
        for name, lines in (("in.jsonl", asked), ("in.json", [json.dumps(dict(requests=asked), indent=2)]), ("one.json", [dict(requests=asked)])):
            calls, broken = self.read(self.write(name, lines), results)
            self.assertEqual(broken, [])
            self.assertEqual([(c.answer, c.usage) for c in calls], [("zero", usage), (None, usage), (None, None), (None, None)])
            self.assertEqual(prompts.split(calls[0].request), (SYSTEM, "0"))
        plain = dict(asked[0]["params"], system=SYSTEM)
        calls, broken = self.read(self.write("calls.jsonl", [dict(request=plain, response=message("a")), dict(plain, response=message("b")),
                                                             dict(request=dict(plain, tools=[{}]), response=message("c", "tool_use"))]))
        self.assertEqual((broken, [c.answer for c in calls]), ([], ["a", "b", None]))
        self.assertEqual([prompts.split(c.request) for c in calls], [(SYSTEM, "0"), (SYSTEM, "0"), None])

    def test_calls_of_the_responses_api(self):
        """https://developers.openai.com/api/docs/guides/batch"""
        def reply(text, status="completed"):
            return dict(id="resp", object="response", status=status, output=[dict(type="reasoning", summary=[]), dict(
                type="message", role="assistant", content=[dict(type="output_text", text=text)])], usage=dict(input_tokens=9, output_tokens=2))
        schema = dict(name="s", strict=True, schema=dict(type="object"))
        asked = [dict(model="m", instructions=SYSTEM, input="x", text=dict(format=dict(type="json_schema", **schema))),
                 dict(model="m", input=[dict(role="developer", content=SYSTEM), dict(role="user", content=[dict(type="input_text", text="y")])])]
        batch = [dict(custom_id=str(i), method="POST", url="/v1/responses", body=body) for i, body in enumerate(asked)]
        output = [dict(custom_id=str(i), response=dict(status_code=200, body=body), error=None) for i, body in enumerate([reply("a"), reply("b", "incomplete")])]
        calls, broken = self.read(self.write("in.jsonl", batch), self.write("out.jsonl", output))
        self.assertEqual(broken, [])
        self.assertEqual([(prompts.split(c.request), c.answer) for c in calls], [((SYSTEM, "x"), "a"), ((SYSTEM, "y"), None)])
        self.assertEqual(calls[0].usage, dict(prompt_tokens=9, completion_tokens=2))
        self.assertEqual(calls[0].request["response_format"], dict(type="json_schema", json_schema=schema))  # as a chat call has it
        embedding = dict(request=dict(model="e", input="x"), response=dict(data=[dict(embedding=[0.1])]))
        self.assertEqual(prompts.big_only(self.read(self.write("e.jsonl", [embedding]))[0][0].request), "not a chat")

    def test_langfuse_exports(self):
        """The rows are built as in langfuse/langfuse: observation-field-groups.ts and events-batch-export-format.ts"""
        messages, answer = chat("x")["messages"][:2], dict(role="assistant", content="a")
        bucket = dict(id="1", trace_id="t", type="GENERATION", start_time="2026-12-01 10:00:00.123000", level="DEFAULT", input=json.dumps(messages),
                      output=json.dumps(answer), provided_model_name="m", usage_details=dict(input=7, input_cached_tokens=3, output=2, total=12),
                      total_cost=0.01)
        table = dict(id="2", traceId="t", type="GENERATION", startTime="2026-12-02 10:00:00.123000", level="DEFAULT", input=dict(messages=messages),
                     output="b", providedModelName="m", usageDetails=dict(input=10, output=2, total=12), totalCost=0.02)
        path = self.write("langfuse.jsonl", [
            bucket, dict(bucket, id="0", type="SPAN", input=None), table, bucket,  # exports of a bucket overlap
            dict(table, id="3", output=dict(total=5)), dict(table, id="4", output=dict(answer, tool_calls=[{}])), dict(table, id="5", level="ERROR"),
            dict(table, id="6", input=None), dict(table, id="7", output='{"output":  [5]}', totalCost=None, usageDetails={})])
        calls, broken = self.read(path)
        self.assertEqual([c.answer for c in calls], ["a", "b", '{"total": 5}', None, None, '{"output":  [5]}'])
        self.assertEqual({prompts.split(c.request) for c in calls}, {(SYSTEM, "x"), None})
        self.assertEqual({c.request["model"] for c in calls}, {"m"})
        self.assertEqual([c.usage for c in calls], [dict(prompt_tokens=10, completion_tokens=2)] * 5 + [None])
        self.assertEqual([c.cost for c in calls], [0.01, 0.02, 0.02, 0.02, 0.02, None])
        self.assertEqual(broken, [f"{path} line 8: a call without its messages"])
        self.assertEqual(self.left, {STEP: 1, COPY: 1})

    def test_helicone_exports(self):
        """The rows are those of npx @helicone/export 1.0.0 with and without --include-body"""
        row = dict(response_id="r", request_created_at="2026-12-01 10:00:00.123", response_status=200, model="m", prompt_tokens=30, completion_tokens=2,
                   cost=0.002, request_body=dict(model="m", messages=chat("x")["messages"][:2]), response_body=completion("a"))
        bare = dict(helicone_message="fetching body from signed_url...")
        path = self.write("output.jsonl", [row, dict(row, request_body=bare, response_body=bare)])
        (call,), broken = self.read(path)
        self.assertEqual((prompts.split(call.request), call.answer, call.cost), ((SYSTEM, "x"), "a", 0.002))
        self.assertEqual(call.usage, dict(prompt_tokens=30, completion_tokens=2))
        self.assertEqual(broken, [f"{path} line 2: a call without its messages. Export from Helicone with --include-body"])

    def test_a_call_is_counted_once(self):
        """Exports overlap, a file is given twice and two tools log the same call. The replies have the same id."""
        messages = chat("x")["messages"][:2]
        reply = [dict(completion("a"), id=f"chatcmpl-Bf0a9Kq2Lw{i}", created=1700000000) for i in range(3)]
        own = self.write("own.jsonl", [dict(request=dict(messages=messages), response=r) for r in reply + reply[:1]])
        lite = [dict(id=r["id"], messages=messages, response=r, response_cost=0.1, startTime=1700000000.5) for r in reply]
        other = self.write("lite.jsonl", lite + [dict(lite[0], id="1_cache_hit", cache_hit=True, response_cost=0)])
        calls, _ = self.read(own, own, os.path.join(self.folder.name, ".", "own.jsonl"))
        self.assertEqual((len(calls), self.left), (3, {COPY: 1, FILE: 2}))
        shutil.copy(own, os.path.join(self.folder.name, "copy.jsonl"))
        calls, _ = self.read(own, os.path.join(self.folder.name, "copy.jsonl"))
        self.assertEqual((len(calls), self.left), (3, {COPY: 1, FILE: 1}))
        calls, _ = self.read(own, other)
        self.assertEqual((len(calls), self.left), (4, {COPY: 4}))  # an answer from the cache of LiteLLM is a call of its own
        calls, _ = self.read(self.write("a.jsonl", [dict(request=dict(messages=messages), response=dict(completion("a"), id="chatcmpl-7"))] * 2))
        self.assertEqual(len(calls), 2)  # Ollama has 1,000 ids for all its replies

    def test_two_tools_that_keep_no_id_of_the_reply(self):
        """The same message can come twice in truth. Then each tool has it twice and it counts twice."""
        messages, usage = chat("x")["messages"][:2], dict(input=7, output=2)
        def rows(n, answer="a"):
            return self.write(f"{n}{answer}.jsonl", [dict(id=f"{n}{answer}{i}", traceId="t", type="GENERATION", input=messages, output=answer, usageDetails=usage)
                                                     for i in range(n)])
        own = [dict(request=dict(messages=messages), response=completion("a", tokens=(7, 2)))] * 2
        for others, n in (([rows(1)], 2), ([rows(2)], 2), ([rows(3)], 3), ([rows(1, "b")], 3)):
            for paths in ([self.write("own.jsonl", own)] + others, others + [self.write("own.jsonl", own)]):
                calls, _ = self.read(*paths)
                self.assertEqual(len(calls), n)
                self.assertEqual(self.left[COPY], 2 + int(os.path.basename(others[0])[0]) - n)

    def test_two_layers_that_log_one_call(self):
        messages = chat("x")["messages"][:2]
        outer = dict(id="1", traceId="t", type="GENERATION", input=messages, output="a", parentObservationId=None)
        inner = dict(outer, id="2", parentObservationId="1")
        for rows, n in (([outer, inner], 1), ([inner, outer], 1), ([outer, dict(inner, output="b")], 2),
                        ([dict(outer, parentObservationId="0"), dict(inner, parentObservationId="0")], 2)):
            self.assertEqual(len(self.read(self.write("a.jsonl", rows))[0]), n, rows)

    def test_a_list_as_an_id_does_not_stop_the_reading(self):
        messages = chat("x")["messages"][:2]
        lite = dict(id=[1], response_cost=1, messages=messages, response=completion("a"))
        fuse = dict(id="1", traceId="t", type="GENERATION", input=messages, output="b", parentObservationId=[1])
        calls, broken = self.read(self.write("a.jsonl", [lite, lite, dict(lite, id=[2]), fuse]))
        self.assertEqual((len(calls), broken, self.left), (3, [], {COPY: 1}))
        helicone = [dict(request_body=dict(messages=messages), response_body=completion(str(i)), response_id=none) for i, none in enumerate(([], {}))]
        calls, broken = self.read(self.write("b.jsonl", helicone))
        self.assertEqual((len(calls), broken), (2, []))

    def test_two_batches_that_use_the_same_ids(self):
        def batch(name, *texts):
            ask = [dict(custom_id=f"r{i}", body=dict(model="m", messages=[dict(role="user", content=t)])) for i, t in enumerate(texts)]
            tell = [dict(custom_id=f"r{i}", response=dict(status_code=200, body=completion(t))) for i, t in enumerate(texts)]
            return self.write(name + "in.jsonl", ask), self.write(name + "out.jsonl", tell)
        calls, broken = self.read(*batch("a", "x", "y", "z"), *batch("b", "x", "other"))
        self.assertEqual(([c.answer for c in calls], broken, self.left), (["x", "z"], [], {COPY: 1, TWICE: 2}))

    def test_what_openrouter_keeps_of_a_call(self):
        """GenerationContentResponse in @openrouter/sdk"""
        kept = dict(data=dict(input=dict(messages=chat("x")["messages"][:2]), output=dict(completion="a", reasoning=None), error=None))
        (call,), broken = self.read(self.write("content.jsonl", [kept]))
        self.assertEqual((broken, prompts.split(call.request), call.answer), ([], (SYSTEM, "x"), "a"))

    def test_own_records_are_told_from_logs(self):
        for record, own in ((dict(question="x", choices=["a", "b"], answer="a"), True), (dict(input="x", output="a"), True), (completion("a"), True),
                            (dict(completion("a"), object="chat.completion"), False), (dict(request_body={}), False), (dict(data=[]), False),
                            (dict(id="1", trace_id="t", type="SPAN"), False)):
            self.assertEqual(plain(self.write("a.jsonl", [record])), own, record)

    def test_broken_lines_are_named_and_the_rest_is_read(self):
        path = self.write("calls.jsonl", [chat("x"), "not json\n", "\n", "[1, 2]\n", dict(hello="world"), chat("y")])
        calls, broken = self.read(path)
        self.assertEqual(len(calls), 2)
        self.assertEqual(broken, [f"{path} line 2: not JSON", f"{path} line 4: not a JSON object",
                                  f"{path} line 5: not a call of a kind promptjit knows"])

    def test_a_file_that_is_one_list_of_calls(self):
        for indent in (None, 2):
            path = self.write("calls.json", ["\n" + json.dumps([chat("x"), "no call", chat("y")], indent=indent)])
            calls, broken = self.read(path)
            self.assertEqual([c.request["messages"][1]["content"] for c in calls], ["x", "y"])
            self.assertEqual(broken, [f"{path} item 2: not a JSON object"])
        for name, lines in (("one.json", [json.dumps(chat("x"), indent=2)]), ("answer.json", [dict(data=[chat("x")])])):
            calls, broken = self.read(self.write(name, lines))
            self.assertEqual((broken, calls[0].answer), ([], "a"))
        calls, broken = self.read(self.write("calls.jsonl", ["[1, 2]\n", chat("x")]))  # lines whose first one is a list
        self.assertEqual((len(calls), len(broken)), (1, 2))

    def test_a_long_list_is_read_piece_by_piece(self):
        """As the table of Langfuse exports it: one line without spaces. Every size of a piece gives the same calls."""
        rows = [chat("x" * i, str(i)) for i in range(40)]
        text = json.dumps(rows, separators=(",", ":"))
        path, cut = self.write("calls.json", [text]), self.write("cut.json", [text[:-300]])
        for size in (1, 7, 100, 5000):
            with mock.patch("promptjit.logs.CHUNK", size):
                calls, broken = self.read(path)
                self.assertEqual(([c.answer for c in calls], broken), ([str(i) for i in range(40)], []))
                calls, broken = self.read(cut)
                self.assertEqual((len(calls), broken), (38, [f"{cut}: not JSON after item 38, so the rest of it is missing"]))

    def test_objects_that_follow_each_other_without_a_new_line(self):
        """LiteLLM writes one object into each file of a bucket and `cat` puts them on one line."""
        for text in ("".join(json.dumps(chat("x", str(i))) for i in range(3)), "\n".join(json.dumps(chat("x", str(i)), indent=2) for i in range(3))):
            calls, broken = self.read(self.write("calls.json", [text]))
            self.assertEqual(([c.answer for c in calls], broken), (["0", "1", "2"], []))

    def test_a_file_from_windows_starts_with_a_mark(self):
        for lines in ([chat("x"), chat("y")], [[chat("x"), chat("y")]]):
            calls, broken = self.read(self.write("calls.jsonl", ["\ufeff" + json.dumps(lines[0]) + "\n"] + lines[1:]))
            self.assertEqual(([c.answer for c in calls], broken), (["a", "a"], []))

    def test_gzip(self):
        calls, _ = self.read(self.write("calls.jsonl.gz", [chat("x")], gzip.open))
        self.assertEqual(calls[0].answer, "a")

    def test_a_gzip_file_that_broke_off_gives_the_calls_before_that(self):
        path = self.write("calls.jsonl.gz", [chat(random.Random(i).random()) for i in range(2000)], gzip.open)
        os.truncate(path, os.path.getsize(path) // 2)
        calls, broken = self.read(path)
        self.assertTrue(500 < len(calls) < 1500, len(calls))
        self.assertIn(f"{path}: the file is damaged or cut off, so the rest of it is missing", broken)


class Checking(Files):
    def report(self, lines, price=None, days=None, own=None):
        path = self.write("calls.jsonl", lines)
        printed, broken = [], []
        check(read([path], broken), broken, [path], price, printed.append, days, own=own)
        return printed

    def test_one_strange_line_does_not_stop_the_report(self):
        printed = self.report(["[" * 200000 + "\n", dict(chat("x"), model=["m"]), dict(chat("y"), model={}), chat("z")])
        self.assertIn("Read 3 calls from 1 file: a log of requests and replies.", printed)
        self.assertTrue(any(line.endswith("calls.jsonl line 1: not JSON") for line in printed), printed)

    def test_the_report(self):
        def litellm(text, **parameters):
            return dict(model="m", messages=chat(text)["messages"][:2], response=completion("a"), response_cost=0.01, status="success",
                        model_parameters=parameters)
        lines = ([litellm(word(i)) for i in range(400)] + [chat(word(i % 5) + " again", model="n") for i in range(60)] +
                 [litellm("x", tools=[{}])] * 30 + [dict(messages=[dict(role="user", content="hi")], response=completion("a"))] * 10)
        text = "\n".join(self.report(lines))
        self.assertIn("Read 500 calls from 1 file: 430 from LiteLLM and 70 from a log of requests and replies.", text)
        self.assertRegex(text, r"\n +400 +400 +0 +\$4.00 +by hand +m: Sort the message.\n")
        self.assertRegex(text, r"\n +60 +5 +0 +unknown +not yet +n: Sort the message.\n")  # another model, so another group
        self.assertIn("Only the big model can answer 40 calls (8%): 30 use tools and 10 have no fixed prompt.", text)
        self.assertIn("Prompts that could train hold 80% of the calls and 93% of the spend.", text)
        self.assertRegex(text, r"\n +100% +84% to 100% +0.0% +400 +\$4.00 +m: Sort the message.\n")  # every answer is the same
        self.assertIn("It is a forecast and no proof.", text)

    def test_a_log_without_system_prompts_says_what_to_change(self):
        alone = [dict(messages=chat("Sort this: " + word(i))["messages"][1:]) for i in range(3)]
        says = "Move the part that is the same in each call from the user message to a system message."
        self.assertIn(says, "\n".join(self.report(alone + [chat("x")])))
        self.assertNotIn(says, "\n".join(self.report(alone + [chat(word(i)) for i in range(3)])))

    def test_a_price_for_logs_without_costs(self):
        lines = [dict(chat(word(i), model="m"), usage=dict(prompt_tokens=1000, completion_tokens=100)) for i in range(300)]
        lines += [chat("y" * 400, model="m", tools=[{}])]  # no token counts, so about 100 are counted from the text
        text = "\n".join(self.report(lines, dict(input=2, output=10)))
        self.assertRegex(text, r"\n +300 +300 +330.0K +\$0.90 +by hand +Sort the message.\n")
        self.assertIn("Prompts that could train hold 100% of the calls and 100% of the spend.", text)  # 99.98%
        self.assertIn("  price                 yours for 301 calls: $2.00 in and $10.00 out for one million tokens\n", text)
        self.assertIn("1 call had no token counts in the log. Its tokens were counted from the text.", text)
        self.assertIn("Only the big model can answer 1 call (0%): 1 uses tools.", text)

    def test_a_model_without_a_list_price_is_named(self):
        usage = dict(prompt_tokens=1_000_000, completion_tokens=0)
        rows = [dict(chat("x", model=model), usage=usage) for model in ("llama-9", "llama-9", "my-model")]
        text = self.report(rows + [dict(chat("x", model="gpt-4o"), usage=dict(prompt_tokens=100_000, completion_tokens=0))])
        self.assertIn("  bill now              $0.25 for this log", text)  # of gpt-4o alone
        self.assertIn("  promptjit knows no list price for llama-9 (2 calls) and my-model (1 call) and does not guess one.", text)
        self.assertEqual(text[text.index(next(line for line in text if "no list price" in line)) + 1],
                         "  To add one give your own price for one million tokens in and out: --price llama-9 2.50 10")
        self.assertRegex("\n".join(text), r"\n +2 +1 +2.0M +unknown +not yet +llama-9: Sort")
        more = self.report(rows + [dict(chat("x", model="gpt-4o"), usage=dict(prompt_tokens=100_000, completion_tokens=0))],
                           own={"llama-9": dict(input=3, output=1), "my-model": dict(input=1, output=1)})
        self.assertIn("  bill now              $7.25 for this log", more)  # the others keep the list price
        self.assertIn("  price                 yours of llama-9 for 2 calls: $3.00 in and $1.00 out for one million tokens", more)
        self.assertIn("--price llama-9 3 1 --price my-model 1 1 --days 30 ", "".join(more))
        self.assertNotIn("knows no list price", "".join(more))
        self.assertNotIn("knows no list price", "".join(self.report(rows, price=dict(input=1, output=1))))

    def test_the_last_lines_say_what_moves_in_a_year(self):
        def calls(days, n=400, **more):
            return [dict(chat(word(i), model="m"), usage=dict(prompt_tokens=10, completion_tokens=2, cost=0.01), created=1766000000 + i * days * 86400 / (n - 1),
                         **more) for i in range(n)]
        def result(text):
            text = text[text.index("The result:") + 1:]
            return text[:text.index("")] if "" in text else text
        text = self.report(calls(20))
        self.assertEqual(result(text), [
            "  calls                 400 in 20 days",
            "  a tiny AI could take  400 (100%, range 84% to 100%)",
            "  bill now              $73.00 a year",  # $4 in 20 days
            "  bill then             $7.30 a year, 90% less, range 76% to 90%",
            "  price                 the cost in your log for 400 calls",
            "  The share is a forecast for the prompts tried above and all others count as zero. promptjit tests a tiny AI on new calls before it takes any.",
            "  The bill then still pays the big model for 10% of the moved calls to check the tiny AI. Your machine is not in it.",
            "  A year assumes that every day is like the 20 days in this log."])
        self.assertEqual([line.replace(self.folder.name + os.sep, "") for line in text[-2:]],
                         ["  python3 -m promptjit new ADDRESS m", "  python3 -m promptjit my-config.json import calls.jsonl"])
        broken = dict(chat("x", model="m"), usage=dict(prompt_tokens=10, completion_tokens=2, cost=0.01), created="1970-01-01T00:00:00")
        text = self.report(calls(20) + [broken])  # one broken time does not spread the log over 56 years
        self.assertIn("like the 20 days in this log.", result(text)[-1])
        text = self.report(calls(0.5) + [chat("x")])  # half a day says little about a year
        self.assertEqual(result(text)[2:4], ["  bill now              $4.00 for this log", "  bill then             $0.40 for this log, 90% less, range 76% to 90%"])
        self.assertEqual(result(text)[-1], "  The bill holds 400 of the 401 calls. For the other one no cost is known.")
        at = text.index("This log holds less than a day, so there is no sum for a year. Run it again with your number of days in place of 30:")
        self.assertRegex(text[at + 1], r"^  python3 -m promptjit check --days 30 \S+calls.jsonl$")
        text = self.report(calls(0.5, tools=[{}]), days=2)
        self.assertEqual(result(text), ["  calls                 400 in 2 days", "  a tiny AI could take  none that this check could find yet",
                                        "  bill now              $730 a year", "  price                 the cost in your log for 400 calls",
                                        "  A year assumes that every day is like the 2 days in this log."])

    def test_tokens_from_the_cache_are_named(self):
        openai = dict(prompt_tokens=1000, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=750))
        anthropic = dict(input_tokens=100, cache_creation_input_tokens=150, cache_read_input_tokens=750, output_tokens=2)
        responses = dict(input_tokens=1000, input_tokens_details=dict(cached_tokens=750), output_tokens=2)
        for usage in (openai, anthropic, responses):
            text = "\n".join(self.report([dict(chat(word(i)), usage=usage) for i in range(20)], dict(input=2, output=10), 30))
            self.assertIn("The big model read 75% of the tokens in from its cache", text)
        for usage in (dict(openai, cost=0.01), dict(openai, prompt_tokens_details=None)):  # such a cost has the discount
            self.assertNotIn("cache", "\n".join(self.report([dict(chat(word(i)), usage=usage) for i in range(20)], dict(input=2, output=10), 30)))

    def test_the_bill_is_the_sum_of_all_calls(self):
        """The bill of a mixed log, added up here call by call with exact fractions."""
        rng, lines, now, moved = random.Random(5), [], Fraction(0), Fraction(0)
        prices = {"gpt-4o-mini": ("0.15", "0.075", "0.60"), "gpt-4o": ("2.50", "1.25", "10")}
        for i in range(700):
            model, asked, said = "gpt-4o" if i % 7 == 0 else "gpt-4o-mini", rng.randint(500, 3000), rng.randint(1, 90)
            read = 256 * rng.randint(0, 1)
            cost = sum(n * Fraction(p) for n, p in zip((asked - read, read, said), prices[model])) / 10**6
            usage = dict(prompt_tokens=asked, completion_tokens=said, prompt_tokens_details=dict(cached_tokens=read))
            if i % 3 == 0:  # this log says what the call cost
                cost = Fraction(rng.randint(1, 900), 10**5)
                usage["cost"] = float(cost)
            now += cost
            moved += cost if model == "gpt-4o-mini" else 0  # the same answer to all 600 calls, so all could move. The others are too few
            lines.append(dict(chat(word(i), model=model + "-2024-07-18" * (i % 2)), usage=usage, created=1766000000 + i * 10 * 86400 / 699))
        with mock.patch("promptjit.prompts.group_id", lambda request, fixed: request["model"][:11]):  # both names of a model
            text = "\n".join(self.report(lines))
        a_year = Fraction(365, 10)
        less = moved * Fraction(9, 10)
        self.assertIn(f"  a tiny AI could take  600 (86%, range 72% to 86%)\n  bill now              ${float(now * a_year):,.2f} a year\n"
                      f"  bill then             ${float((now - less) * a_year):,.2f} a year, {float(100 * less / now):.0f}% less, "
                      f"range {float(84 * less / now):.0f}% to {float(100 * less / now):.0f}%\n", text)
        listed = sum(i % 3 > 0 and i % 7 > 0 for i in range(700))
        self.assertIn(f"list price of gpt-4o-mini for {listed} calls: $0.15 in, $0.075 from the cache and $0.60 out", text)

    def test_the_command_that_gives_the_year(self):
        def last(price=None, **more):
            text = self.report([dict(chat(word(i)), **{k: v(i) for k, v in more.items()}) for i in range(400)], price)
            self.assertNotIn(" a year\n", "\n".join(text))
            at = next(i for i, line in enumerate(text) if line.startswith("  python3 -m promptjit check"))
            return text[at - 1], text[at].replace(self.folder.name + os.sep, "").strip()
        days = dict(time=lambda i: 1766000000 + i * 3600)
        says, again = last()
        self.assertIn("in place of 2.50 and 10 and your number of days in place of 30:", says)
        self.assertEqual(again, "python3 -m promptjit check --price 2.50 10 --days 30 calls.jsonl")
        says, again = last(**days)
        self.assertNotIn("days", says)
        self.assertEqual(again, "python3 -m promptjit check --price 2.50 10 calls.jsonl")
        says, again = last(dict(input=250.0, output=0.4))
        self.assertIn("This log does not say how many days it holds, so there is no sum for a year.", says)
        self.assertEqual(again, "python3 -m promptjit check --price 250 0.4 --days 30 calls.jsonl")
        self.assertIn(" --price 2.50 10 --days 7 ", self.report([chat("x")], days=7)[-1])
        self.assertEqual(files(["a b.jsonl", "c.jsonl"]), '"a b.jsonl" c.jsonl')
        self.assertEqual(files([SAMPLE]), "--sample")

    def test_groups_as_the_proxy_does(self):
        calls, _ = self.read(self.write("calls.jsonl", [chat("Hi, I am Anna. Card 1"), chat("Hi, I am Bob. Card 2", model="m"), chat("Hi", tools=[{}])]))
        found = [(group, key) for _, _, group, _, key in grouped(calls, "m")]
        request = dict(model="m", messages=chat("Hi, I am Bob. Card 2")["messages"][:2])
        fixed, message = prompts.split(request)
        self.assertEqual(found, [(prompts.group_id(request, fixed), prompts.message_key(message))] * 2 + [(None, None)])


    def test_a_small_log_says_how_many_separate_messages_are_missing(self):
        text = "\n".join(self.report([chat(f"Order {i} is late") for i in range(30)] + [chat(word(i), model="n") for i in range(10)]))
        self.assertIn("The most separate messages of one prompt are 10 and a training needs 300. Near copies, such as the same text with other "
                      "numbers, count once.", text)
        self.assertIn('To train a tiny AI on "n: Sort the message." promptjit needs 290 more calls with new messages.', text)
        self.assertIn('To train a tiny AI on "Sort the message." promptjit needs 299 more calls with new messages.',
                      "\n".join(self.report([chat(word(1))])))
        enough = "\n".join(self.report([chat(word(i)) for i in range(300)]))
        self.assertNotIn("a training needs", enough)
        self.assertNotIn("more calls with new messages", enough)

    def test_a_name_in_the_system_prompt_is_the_reason_that_nothing_repeats(self):
        def by_name(calls):
            return [dict(messages=[dict(role="system", content=f"Sort the message. The customer is {word(i // 2)}."),
                                   dict(role="user", content=word(i)), dict(role="assistant", content="card")]) for i in range(calls)]
        text = "\n".join(self.report(by_name(30) + [chat(word(i)) for i in range(10)]))
        self.assertIn("30 calls of 40 came with a system prompt that is hardly ever used again.", text)
        self.assertIn("Move the part that changes to the user message.", text)
        self.assertNotIn("more calls with new messages", text)
        self.assertNotIn("hardly ever", "\n".join(self.report(by_name(30) + [chat(word(i)) for i in range(30)])))


class Forecast(unittest.TestCase):
    """What a word model makes of old answers."""
    KINDS = {"card": "my card is gone", "refund": "please send my money back", "login": "the password does not work"}

    def answers(self, n, wrong=lambda i: False):
        kinds = list(self.KINDS.items())
        return {str(i): (f"{word(i)} {kinds[i % 3][1]}", kinds[(i + wrong(i)) % 3][0]) for i in range(n)}

    def test_a_job_it_can_learn(self):
        found = forecast(self.answers(600))
        self.assertEqual((found["asked"], found["rate"]), (600, 0))  # each answer was kept aside once
        self.assertGreaterEqual(found["taken"], 575)

    def test_answers_that_nobody_can_learn_are_not_promised(self):
        rng = random.Random(3)
        rows = {str(i): (word(i), rng.choice("abc")) for i in range(1500)}
        self.assertLessEqual(forecast(rows)["taken"], 30)

    def test_part_of_the_work(self):
        """One kind of message has answers by chance, so the big model keeps those."""
        rng = random.Random(4)
        rows = {k: (text, rng.choice(["card", "stolen"]) if answer == "card" else answer) for k, (text, answer) in self.answers(1500).items()}
        found = forecast(rows)
        self.assertLessEqual(found["rate"], LIMIT)
        share = found["taken"] / found["asked"]
        self.assertAlmostEqual(share, 2 / 3, delta=0.08)
        self.assertTrue(0 <= found["low"] <= share <= found["high"] <= 1, found)
        self.assertEqual(forecast(dict(reversed(rows.items()))), found)  # the order of a log does not change it

    def test_the_messages_where_it_and_the_log_differ(self):
        rows = self.answers(600, wrong=lambda i: i % 60 == 0)  # ten answers of the log are wrong
        found = forecast(rows)
        self.assertTrue(found["differ"])
        for message, answer, guess in found["differ"]:
            self.assertIn(self.KINDS[guess], message)
            self.assertNotEqual(answer, guess)
        self.assertEqual(len(set(found["differ"])), len(found["differ"]))

    def test_only_a_person_at_a_terminal_sees_messages(self):
        rows = self.answers(600, wrong=lambda i: i % 60 == 0)
        calls = [Call(dict(messages=[dict(role="system", content="Sort."), dict(role="user", content=f"{text}\x1b[2J ada@example.com")]), answer, None, None)
                 for text, answer in rows.values()]
        for terminal in (True, False):
            with mock.patch("sys.stdout") as stdout:
                stdout.isatty.return_value = terminal
                out = []
                check(iter(calls), [], ["calls.jsonl"], out=out.append)
            text = "\n".join(out)
            self.assertEqual("Who is right here?" in text, terminal)
            self.assertEqual("[EMAIL_1]" in text, terminal)
            self.assertEqual("run this in a terminal" in text, not terminal)
            self.assertNotIn("ada@", text)
            self.assertNotIn("\x1b", text)

    def test_work_that_often_fails_its_trial_counts_less(self):
        """It is sure of a third of the messages and 2.5% of those are wrong. The proof for so few calls often fails."""
        rows = {str(i): (f"{'easy' if i % 3 == 0 else 'hard'} {i}", "card" if i % 3 or i % 120 else "refund") for i in range(5000)}
        with mock.patch("promptjit.forecast.Words") as words:
            words.return_value.answer = lambda text: ("card", 0.0) if text.startswith("easy") else ("login", 0.9)
            found = forecast(rows)
        self.assertLessEqual(found["taken"] / found["asked"], 0.2)  # it is sure of 0.33

    def test_a_rare_answer_that_it_misses_is_named(self):
        def says(rare):
            """One message in 100 is urgent. rare: whether its words show it."""
            out = []
            check(iter([Call(dict(model="m", messages=[dict(role="system", content="Urgent?"), dict(role="user", content=f"{word(i)} {text}")]), answer, None, None)
                        for i in range(5000) for text, answer in [("the brakes failed" if rare and i % 100 == 0 else "a letter", "no" if i % 100 else "yes")]]),
                  [], ["calls.jsonl"], out=out.append)
            return "\n".join(out)
        self.assertIn('"Urgent?": of the calls that it took it got 100% of those with the answer "yes" wrong.', says(False))
        self.assertNotIn("that it took", says(True))

    def test_when_it_cannot_tell(self):
        self.assertIsNone(forecast(self.answers(299)))
        self.assertIsNone(forecast({str(i): (word(i), "about " + word(i)) for i in range(600)}))


    def test_it_says_how_many_messages_many_labels_need(self):
        def says(answer, n=400):
            out = []
            check(iter([Call(dict(model="m", messages=[dict(role="system", content="Sort."), dict(role="user", content=word(i))]), answer(i), None, None)
                        for i in range(n)]), [], ["calls.jsonl"], out=out.append)
            return "\n".join(out)
        self.assertIn('"Sort." has 60 different labels in 400 messages. About 600 messages would do, 10 for each label.', says(lambda i: "kind " + word(i % 60)))
        free = says(lambda i: "about " + word(i))
        self.assertIn("cannot tell: ", free)
        self.assertNotIn("different labels", free)


class Command(Files):
    """What `check` tells someone who gave it something else than a log."""

    def fails(self, *args):
        done = subprocess.run([sys.executable, "-m", "promptjit", "check", *args], cwd=HERE, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        return done.stderr

    def test_no_call_could_be_read(self):
        for name, lines, why in (("a.jsonl", [], "nothing is in"), ("b.jsonl", ["hello\n"], "line 1: not JSON"), ("c.csv", ["text,label\n"], "not JSON")):
            says = self.fails(self.write(name, lines))
            self.assertIn(why, says)
            self.assertIn(f"one call as JSON on each line, such as {EXAMPLE}", says)
            self.assertEqual("check records.csv --question COLUMN" in says, name == "c.csv")
        self.assertIn("check records.csv --question COLUMN", self.fails(self.write("d.jsonl", [dict(text="x", label="a")])))

    def test_the_example_is_a_call_that_can_train(self):
        calls, _ = self.read(self.write("calls.jsonl", [EXAMPLE]))
        self.assertEqual((prompts.split(calls[0].request), calls[0].answer), (("Sort the message.", "I lost my card"), "card_lost"))

    def test_no_file_a_missing_one_and_a_folder(self):
        self.assertIn("give a file with old calls, such as: python3 -m promptjit check calls.jsonl", self.fails())
        self.assertEqual(self.fails("/no/calls.jsonl"), "promptjit: there is no file /no/calls.jsonl. Give the path of your own log. "
                                                        "Or try made-up calls: python3 -m promptjit check --sample\n")
        self.assertEqual(self.fails(self.folder.name), f"promptjit: {self.folder.name} is a folder. Give a file in it\n")

    def test_the_sample_can_train_and_is_called_made_up(self):
        done = subprocess.run([sys.executable, "-m", "promptjit", "check", "--sample"], cwd=HERE, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertTrue(done.stdout.startswith("You see here how much work a tiny AI could take from a shop. The calls are made up."), done.stdout)
        self.assertEqual(done.stdout.count("by hand  "), 2)
        self.assertIn('With "train": {} in the config a word model starts to train by itself at 300.', done.stdout)
        self.assertRegex(done.stdout, r"could take +range +wrong +tried on +prompt\n +\d+% +\d+% to \d+% ")
        self.assertIn("All of this was made-up data", done.stdout)
        self.assertRegex(done.stdout, r"\n  \d+ messages of 320: Is this product review")
        self.assertRegex(done.stdout, r"positive +negative +No doubt, the travel mug as a gift: a waste of money\.")
        self.assertNotIn(" import ", done.stdout)  # nobody should train on it
        self.assertIn("--sample takes no file", self.fails("--sample", "calls.jsonl"))

    def test_the_columns_of_records_are_asked_for(self):
        path = self.write("records.csv", ["text,label\n", "x,a\n"])
        for args in ((path, "--question", "text"), (path, "--question", "text", "--answer"), (path, path, "--question", "text", "--answer", "label"),
                     ("--sample", "--question", "text", "--answer", "label"), ("--question", "text", "--answer", "label")):
            self.assertIn("check records.csv --question text --answer label", self.fails(*args))
        self.assertIn('no column "kind". Its columns: text, label', self.fails(path, "--question", "text", "--answer", "kind"))

    def test_a_reader_that_stops_early_is_no_error(self):
        read_end, write_end = os.pipe()
        os.close(read_end)
        try:
            done = subprocess.run([sys.executable, "-m", "promptjit", "check", "--sample"], cwd=HERE, stdout=write_end, stderr=subprocess.PIPE, text=True)
        finally:
            os.close(write_end)
        self.assertEqual((done.returncode, done.stderr), (0, ""))

    def test_a_large_log_says_that_it_takes_long(self):
        path = self.write("calls.jsonl", [EXAMPLE])
        for size, said in ((os.path.getsize(path), True), (os.path.getsize(path) + 1, False)):
            with mock.patch("promptjit.__main__.LARGE", size), contextlib.redirect_stdout(io.StringIO()) as out:
                check_logs([path])
            self.assertEqual(out.getvalue().startswith("Reading 0 MB. This can take a minute.\nRead 1 call"), said)

    def test_a_first_config(self):
        def run(*args):
            return subprocess.run([sys.executable, "-m", "promptjit", *args], cwd=self.folder.name, capture_output=True, text=True,
                                  env=dict(os.environ, PYTHONPATH=HERE))
        self.assertIn("such as: python3 -m promptjit new https://", run("new", "gpt").stderr)
        done = run("new", "https://api.openai.com/v1/chat/completions", "gpt-x")
        self.assertIn("python3 -m promptjit my-config.json", done.stdout)
        with open(os.path.join(self.folder.name, "my-config.json")) as f:
            self.assertEqual(json.load(f)["big_model"], dict(base_url="https://api.openai.com/v1", model="gpt-x", key_env="BIG_MODEL_API_KEY"))
        self.assertIn("is here already", run("new", "https://api.openai.com/v1", "other").stderr)

    def test_a_first_config_in_a_folder_that_cannot_be_written(self):
        with mock.patch("builtins.open", side_effect=PermissionError), self.assertRaisesRegex(ValueError, "cannot be written in this folder"):
            new(["https://api.openai.com/v1", "gpt-x"])

    def test_an_import_says_how_to_train_on_the_answers(self):
        config = self.write("my-config.json", [json.dumps(dict(state_dir="state", big_model=dict(base_url="http://127.0.0.1:1/v1", model="m", key_env=None)))])
        done = subprocess.run([sys.executable, "-m", "promptjit", config, "import", self.write("calls.jsonl", [EXAMPLE])], cwd=HERE,
                              capture_output=True, text=True)
        self.assertIn("Imported 1 answer", done.stdout, done.stderr)
        self.assertIn('add "train": {}, after the first { of the config', done.stdout)

    def test_records_without_their_columns_name_them(self):
        config = self.write("config.json", [dict(state_dir="state")])
        for name, lines in (("records.csv", ["text,label\n", "x,a\n"]), ("records.jsonl", [dict(text="x", label="a")])):
            done = subprocess.run([sys.executable, "-m", "promptjit", config, "import", self.write(name, lines)], cwd=HERE, capture_output=True, text=True)
            self.assertIn("say which columns to learn from with --question COLUMN and --answer COLUMN", done.stderr)
            self.assertIn("has: text, label", done.stderr)

    def test_import_takes_the_first_config_when_none_is_named(self):
        def run(*args):
            return subprocess.run([sys.executable, "-m", "promptjit", *args], cwd=self.folder.name, capture_output=True, text=True,
                                  env=dict(os.environ, PYTHONPATH=HERE))
        self.write("records.jsonl", [dict(text=word(i), label="a") for i in range(3)])
        self.write("system.txt", [SYSTEM])
        asked = ("import", "records.jsonl", "--question", "text", "--answer", "label", "--system", "system.txt")
        self.assertIn("there is no file my-config.json. Go to its folder, name your config before the command or make one", run(*asked).stderr)
        self.write("my-config.json", [dict(state_dir="state", train={}, big_model=dict(model="m"))])
        done = run(*asked)
        self.assertIn("Took 3 as your own records.", done.stdout, done.stderr)
        self.assertIn("my-config.json train GROUP", done.stdout)
        self.assertIn("Took 0 as your own records.", run("my-config.json", *asked).stdout)

    def test_a_price_needs_two_numbers(self):
        self.assertIn("such as --price 2.50 10", self.fails("--price", "2.50", "calls.jsonl"))
        self.assertIn("such as --price 2.50 10", self.fails("calls.jsonl", "--price", "2.50"))
        self.assertIn("such as --price my-model 2.50 10", self.fails("--price", "my-model", "2.50"))

    def test_days_needs_a_number(self):
        for args in (["--days"], ["--days", "x", "calls.jsonl"], ["calls.jsonl", "--days", "0"]):
            self.assertIn("such as --days 30", self.fails(*args))
        done = subprocess.run([sys.executable, "-m", "promptjit", "check", "--price", "2.50", "10", "--sample", "--days", "30"], cwd=HERE,
                              capture_output=True, text=True)
        self.assertRegex(done.stdout, r"\n  bill now +\$1.39 a year\n  bill then +\$0.\d\d a year, \d\d% less, range \d+% to \d\d%\n", done.stderr)

    def test_the_price_may_come_after_the_file(self):
        path = self.write("calls.jsonl", [EXAMPLE + "\n"] * 2)
        before, after = (subprocess.run([sys.executable, "-m", "promptjit", "check", *args], cwd=HERE, capture_output=True, text=True).stdout
                         for args in (["--price", "2.50", "10", path], [path, "--price", "2.50", "10"]))
        self.assertIn("$2.50 in and $10.00 out for one million tokens", before)
        self.assertEqual(before, after)
        self.assertEqual(self.fails(path, "--prise", "1"), "promptjit: check does not know --prise\n")

    def test_help_is_no_error(self):
        for args in (["--help"], ["-h"], ["help"], ["check", "--help"], ["my-config.json", "import", "--help"]):
            done = subprocess.run([sys.executable, "-m", "promptjit", *args], cwd=HERE, capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stderr), (0, ""))
            self.assertIn("usage: python3 -m promptjit config.json", done.stdout)

    def test_no_command_shows_where_to_start(self):
        done = subprocess.run([sys.executable, "-m", "promptjit"], cwd=HERE, capture_output=True, text=True)
        self.assertEqual((done.returncode, done.stdout), (1, ""))
        self.assertTrue(done.stderr.startswith("You can move the work that repeats"), done.stderr)
        self.assertIn("python3 -m promptjit check --sample", done.stderr)
        self.assertTrue(done.stderr.endswith("All commands: python3 -m promptjit --help\n"), done.stderr)

    def test_the_version_is_that_of_the_package(self):
        done = subprocess.run([sys.executable, "-m", "promptjit", "--version"], cwd=HERE, capture_output=True, text=True)
        with open(os.path.join(HERE, "pyproject.toml")) as f:
            self.assertIn(f'\nversion = "{done.stdout.split()[1]}"\n', f.read())

    def test_a_mistyped_command_is_named(self):
        done = subprocess.run([sys.executable, "-m", "promptjit", "my-config.json", "trian"], cwd=HERE, capture_output=True, text=True)
        self.assertEqual(done.returncode, 1)
        self.assertTrue(done.stderr.startswith("promptjit: there is no command trian\nusage: "), done.stderr)


class Importing(Files):
    def load(self, lines, model="m"):
        path = self.write("calls.jsonl", lines)
        printed = []
        store = Store(os.path.join(self.folder.name, "state"))
        try:
            added = load(store, read([path], []), model, lambda fixed: "sorting", 2000, printed.append)
            rows = store.db.execute("SELECT served, note, model, prompt_tokens, completion_tokens, guessed, cost FROM calls").fetchall()
            return added, rows, printed
        finally:
            store.close()

    def test_a_second_import_adds_nothing(self):
        lines = [chat(word(i)) for i in range(300)] + [chat(word(0))]  # the same call twice
        added, rows, printed = self.load(lines)
        self.assertEqual((sum(added.values()), len(rows)), (300, 300))
        self.assertEqual({row[:3:2] for row in rows}, {("imported", "m")})
        self.assertEqual(len({row[1] for row in rows}), 300)
        self.assertIn("300 separate messages  can train: by hand  sorting", printed[-1])
        added, rows, printed = self.load(lines)
        self.assertEqual((sum(added.values()), len(rows)), (0, 300))
        self.assertIn("Left out 301 copies of calls that were imported already.", printed)

    def test_the_tokens_come_from_the_log_or_are_counted(self):
        _, rows, _ = self.load([dict(chat("x"), usage=dict(prompt_tokens=50, completion_tokens=5)), chat("y")])
        self.assertEqual([row[3:6] for row in rows], [(50, 5, 0), (5, 1, 1)])

    def test_the_cost_in_the_log_is_kept(self):
        litellm = dict(model="m", messages=chat("y")["messages"][:2], response=completion("a"), response_cost=0.01, status="success",
                       prompt_tokens=30, completion_tokens=2)
        _, rows, _ = self.load([dict(chat("x"), usage=dict(prompt_tokens=50, completion_tokens=5, cost=0.02)), litellm, chat("z")])
        self.assertEqual([row[6] for row in rows], [0.02, 0.01, None])

    def test_only_whole_answers_of_grouped_calls_are_imported(self):
        added, rows, printed = self.load([chat("x", tools=[{}]), dict(chat("y"), response=completion("a", end="length")), chat("z")])
        self.assertEqual(len(rows), 1)
        self.assertIn("Left out 1 call without a whole answer.", printed)
        self.assertIn("Left out 1 call that only the big model can answer: 1 uses tools.", printed)

    def test_imported_answers_come_before_live_ones(self):
        store = Store(os.path.join(self.folder.name, "state"))
        try:
            store.call("g", "live", "big", "m", 200, "{}", "a")
            store.call("g", "old", "imported", "m", 200, "{}", "b", "imported 1")
            self.assertEqual([key for key, _, _ in store.answers("g")], ["old", "live"])
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
