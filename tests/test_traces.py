"""Exports of traces: runs of LangSmith and spans and events of OpenTelemetry. The shapes are those that their libraries write."""
import collections
import csv
import json
import os
import tempfile
import unittest

from promptjit import traces
from promptjit.logs import BARE, COPY, STEP, plain, read

ID = "chatcmpl-Bf0a9Kq2LwZx7"
USAGE = dict(prompt_tokens=1200, completion_tokens=2)
ASKED = [dict(role="system", content="Sort the message."), dict(role="user", content="I lost my card")]


def langchain(kind, content, **more):
    return dict(lc=1, type="constructor", id=["langchain", "schema", "messages", kind], kwargs=dict(content=content, type=kind, **more))


def run(name, outputs, inputs=None, **more):
    return dict(dict(id=name, trace_id="t", run_type="llm", parent_run_id=None, start_time="2026-12-01T10:00:00", status="success", error=None,
                     extra=dict(metadata=dict(ls_model_name="gpt-4o-mini"), invocation_params={}), prompt_tokens=1200, completion_tokens=2,
                     total_cost="0.0001", inputs=inputs or dict(messages=[[langchain("system", "Sort the message."), langchain("human", "I lost my card")]]),
                     outputs=outputs), **more)


def generation(content="card", end="stop", **more):
    message = langchain("ai", content, usage_metadata=dict(input_tokens=1200, output_tokens=2, input_token_details=dict(cache_read=1024)), **more)
    return dict(generations=[[dict(text="card", generation_info=dict(finish_reason=end), message=message)]], llm_output=dict(id=ID))


def value(v):
    if isinstance(v, dict):
        return dict(kvlistValue=dict(values=attributes(v)))
    if isinstance(v, list):
        return dict(arrayValue=dict(values=[value(x) for x in v]))
    return dict(intValue=str(v)) if type(v) is int else dict(doubleValue=v) if type(v) is float else dict(stringValue=v)


def attributes(fields):
    return [dict(key=k, value=value(v)) for k, v in fields.items()]


def parts(role, *found, **more):
    return dict(role=role, parts=[dict(type="text", content=p) if isinstance(p, str) else p for p in found], **more)


def span(name="a", as_text=True, messages=True, parent=None, **more):
    fields = {"gen_ai.operation.name": "chat", "gen_ai.request.model": "gpt-4o-mini", "gen_ai.response.id": ID, "gen_ai.usage.input_tokens": 1200,
              "gen_ai.usage.output_tokens": 2, "gen_ai.usage.cache_read.input_tokens": 1024, "gen_ai.response.finish_reasons": ["stop"]}
    if messages:
        said = {"gen_ai.input.messages": [parts("system", "Sort the message."), parts("user", "I lost my card")],
                "gen_ai.output.messages": [parts("assistant", "card", finish_reason="stop")]}
        fields.update({k: json.dumps(v) if as_text else v for k, v in said.items()})
    fields.update(more)
    return dict(traceId="t", spanId=name, parentSpanId=parent or "", startTimeUnixNano="1796119200000000000",
                attributes=attributes({k: v for k, v in fields.items() if v is not None}), status={})


def spans(*found):
    return dict(resourceSpans=[dict(resource={}, scopeSpans=[dict(scope={}, spans=list(found))])])


def events(*found):
    found = [dict({k: v for k, v in s.items() if k != "startTimeUnixNano"}, eventName="gen_ai.client.inference.operation.details",
                  observedTimeUnixNano=s["startTimeUnixNano"]) for s in found]
    return dict(resourceLogs=[dict(scopeLogs=[dict(logRecords=found)])])


class Traces(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)

    def read(self, *records, name="a.jsonl"):
        path = os.path.join(self.folder.name, name)
        with open(path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
        self.broken, self.left = [], collections.Counter()
        return list(read([path], self.broken, self.left))

    def one(self, *records):
        calls = self.read(*records)
        self.assertEqual((len(calls), self.broken), (1, []))
        return calls[0]

    def whole(self, call, cost):
        self.assertEqual((call.request["model"], call.request["messages"]), ("gpt-4o-mini", ASKED))
        self.assertEqual((call.answer, call.usage, call.cost, call.time, call.reply), ("card", USAGE, cost, 1796119200, ID))

    def test_a_run_of_langchain(self):
        chain = run("c", dict(output="card"), dict(q="I lost my card"), run_type="chain")
        self.whole(self.one(chain, run("a", generation(), parent_run_id="c")), 0.0001)
        self.assertEqual(self.left, {STEP: 1})

    def test_a_run_of_the_client_of_openai(self):
        reply = dict(id=ID, object="chat.completion", choices=[dict(message=dict(role="assistant", content="card"), finish_reason="stop")])
        self.whole(self.one(run("a", reply, dict(model="gpt-4o-mini", messages=ASKED))), 0.0001)
        reply = dict(id=ID, output=[dict(type="message", content=[dict(type="output_text", text="card")])], status="completed")
        self.whole(self.one(run("a", reply, dict(model="gpt-4o-mini", instructions="Sort the message.", input="I lost my card"))), 0.0001)
        reply = dict(id=ID, role="assistant", content=[dict(type="text", text="card")], stop_reason="end_turn")
        self.whole(self.one(run("a", reply, dict(model="gpt-4o-mini", messages=ASKED))), 0.0001)

    def test_the_file_of_the_command_line_of_langsmith(self):
        record = run("a", generation())
        for name in ("id", "extra", "prompt_tokens", "completion_tokens", "total_cost"):
            del record[name]
        record.update(run_id="a", custom_metadata=dict(ls_model_name="gpt-4o-mini"), token_usage=USAGE, costs=dict(total_cost=0.0001))
        self.whole(self.one(record, record), 0.0001)
        self.assertEqual(self.left, {COPY: 1})
        self.assertEqual(self.read(dict(record, inputs=None, outputs=None)), [])
        self.assertIn("Export it from LangSmith with --full", self.broken[0])

    def test_answers_that_must_not_train(self):
        call = dict(name="find", args={}, id="1")
        for record in (run("a", generation(end="length")), run("a", None, error="timeout", status="error"), run("a", generation(tool_calls=[call])),
                       spans(span(**{"error.type": "timeout"})), spans(dict(span(), status=dict(code=2))),
                       spans(span(**{"gen_ai.response.finish_reasons": ["length"]})),
                       spans(span(**{"gen_ai.output.messages": json.dumps([parts("assistant", dict(type="tool_call", name="find"))])}))):
            self.assertIsNone(self.one(record).answer, record)

    def test_a_list_as_a_role_does_not_stop_the_reading(self):
        asked = json.dumps([parts(["user"], "hi")])
        for record in (run("a", generation(), dict(messages=[dict(role=["user"], content="hi")])), spans(span(**{"gen_ai.input.messages": asked}))):
            call = self.one(record)
            self.assertEqual((call.request["messages"][0]["content"], call.answer), ("hi", "card"))

    def test_a_span_and_an_event(self):
        agent = span("p", messages=False, **{"gen_ai.operation.name": "invoke_agent"})
        self.whole(self.one(spans(agent, span(parent="p")), spans(dict(span("x"), attributes=[]))), None)
        self.assertEqual(self.left, {STEP: 2})
        self.whole(self.one(events(span(as_text=False))), None)
        self.whole(self.one(spans(span(messages=False)), events(span(as_text=False))), None)  # the event has what the span leaves out
        self.assertEqual(self.left, {})
        self.whole(self.one(spans(span()), events(span(as_text=False))), None)
        self.assertEqual(self.left, {COPY: 1})
        self.assertEqual(self.read(spans(span(messages=False)), spans(span(messages=False))), [])
        self.assertEqual(self.left, {BARE: 1})

    def test_a_span_with_an_empty_list_of_messages(self):
        self.assertEqual(self.one(spans(span(**{"gen_ai.input.messages": "[]"}))).request["messages"], [])

    def test_a_span_of_openrouter(self):
        fields = {"gen_ai.prompt": json.dumps(dict(messages=ASKED)), "gen_ai.completion": json.dumps(dict(completion="card")), "gen_ai.usage.total_cost": 0.0002}
        self.whole(self.one(spans(span(messages=False, **fields))), 0.0002)

    def test_parts_that_only_the_big_model_can_take(self):
        image = json.dumps([parts("user", "What is this?", dict(type="blob", modality="image"))])
        self.assertIsInstance(self.one(spans(span(**{"gen_ai.input.messages": image}))).request["messages"][0]["content"], list)
        result = json.dumps([parts("tool", dict(type="tool_call_response", id="1", result="x"))])
        self.assertEqual(self.one(spans(span(**{"gen_ai.input.messages": result}))).request["messages"][0]["role"], "tool")
        system = json.dumps([dict(type="text", content="Sort.")])
        asked = json.dumps([parts("user", dict(type="reasoning", content="hm"), "x")])
        self.assertEqual(self.one(spans(span(**{"gen_ai.input.messages": asked, "gen_ai.system_instructions": system}))).request["messages"],
                         [dict(role="system", content="Sort."), dict(role="user", content="x")])

    def test_strange_lines_do_not_stop_the_reading(self):
        for record in (dict(resourceSpans=[1]), dict(resourceSpans=[dict(scopeSpans=[dict(spans=[1, {}])])]), dict(run_type="llm"),
                       run("a", dict(generations=[])), run("a", dict(generations=[[1]]), dict(messages=[[1, None]])), run("a", dict(messages=[1])),
                       spans(span(**{"gen_ai.input.messages": "[1", "gen_ai.output.messages": "[1]"})), spans(dict(span(), attributes=[1, dict(key="x")])),
                       spans(span(**{"gen_ai.input.messages": json.dumps([dict(role="user", parts=[1, None])])})), dict(spanId="x", eventName=1)):
            self.assertLessEqual(len(self.read(record)), 1, record)
        self.assertIsNone(traces.span_time(dict(startTimeUnixNano="x")))

    def test_the_csv_of_langfuse(self):
        path = os.path.join(self.folder.name, "a.csv")
        rows = [dict(id="s", traceId="t", type="SPAN", totalCost="0", input="", output=""),
                dict(id="g", traceId="t", type="GENERATION", startTime="2026-12-01 10:00:00.500000", providedModelName="gpt-4o-mini", totalCost="0.0001",
                     usageDetails=json.dumps(dict(input=176, input_cached_tokens=1024, output=2, total=1202)), input=json.dumps(ASKED), output="card, \"new\"\nline")]
        with open(path, "w", encoding="utf-8", newline="") as f:
            table = csv.DictWriter(f, list(rows[1]), quoting=csv.QUOTE_ALL)
            table.writeheader()
            table.writerows(rows)
        self.broken, left = [], collections.Counter()
        call, = read([path], self.broken, left)
        self.assertEqual((call.request["messages"], call.answer, call.usage, call.cost, left, self.broken),
                         (ASKED, "card, \"new\"\nline", USAGE, 0.0001, {STEP: 1}, []))
        self.assertFalse(plain(path))

    def test_files_that_say_what_to_export(self):
        for name, start, why in (("a.csv", '"id","request_body"\n"1","{}"\n', "the CSV of Helicone has no answers"), ("a.parquet", "PAR1\x15", "a Parquet file"),
                                 ("t.csv", '"id","timestamp","bookmarked"\n"1","2026-12-01","false"\n', "a trace. Export the observations")):
            path, broken = os.path.join(self.folder.name, name), []
            with open(path, "w", encoding="utf-8") as f:
                f.write(start)
            self.assertEqual(list(read([path], broken)), [])
            self.assertIn(why, broken[0])
            self.assertFalse(plain(path))


if __name__ == "__main__":
    unittest.main()
