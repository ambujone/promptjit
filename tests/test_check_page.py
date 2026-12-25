"""The check on the web page in docs/check/. It is a port to JavaScript, so it must say what the Python code says.

The tests need Node.js and are left out without it. For more logs than the usual 200: python3 -m tests.test_check_page 2000 SEED
"""
import collections
import csv
import gzip
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from promptjit import check, logs, records
from . import make_site
from .test_traces import ID, langchain, parts, run, span

FOLDER = os.path.join(make_site.DOCS, "check")
NODE = shutil.which("node")
RUN = """
const fs = require("fs"), check = require(process.argv[1])(JSON.parse(process.argv[2]));
(async () => {
  const found = [];
  for (const [paths, options] of JSON.parse(fs.readFileSync(0))) {
    try {
      found.push(await check(paths.map(path => new File([fs.readFileSync(path)], path)), options));
    } catch (error) {
      found.push({ error: error.message });
    }
  }
  console.log(JSON.stringify(found, (key, value) => value instanceof Set || value instanceof Map ? undefined : value));
})();
"""
LOGS = 200  # one in ten is large enough for a forecast
MODELS = ["gpt-4o-mini"] * 3 + ["openai/gpt-4o-2024-08-06", "our-model"]
WORDS = ("card lost Paris refund late İstanbul straße ΟΔΟΣ naïve ½ 東京 موقع 12 3.50 don't e-mail snake_case Anna. Ⅳ x² हिन्दी \u200b ok? Hello, "
         "delivery broken invoice login the my is was not again please thanks parcel charge twice account").split()
LABELS = ["card_lost", "refund", "Late delivery", "Straße", '{"kind": "login", "n": 1}', "ΟΔΟΣ", "是", "other."]
JUNK = [None, 0, 2, 1.5, True, "", "x", "assistant", [], ["x"], {}, {"content": "x"}, "\ud800"]


def message(r, label):
    words = [r.choice(WORDS) for _ in range(r.randint(2, 9))] + [f"{WORDS[label]}{WORDS[-label - 1]}"] * (r.random() < 0.98)
    r.shuffle(words)
    return r.choice(["", "", "Message:\n", " \n"]) + r.choice([" ", " ", "  ", "\n", "\u2003"]).join(words)


def answer(r, label):
    text = LABELS[label if r.random() < 0.99 else r.randrange(len(LABELS))]
    return r.choice([text, text, text + " ", text.replace("{", "{ "), text if text[0] == "{" else text.upper(), f"<think>so\n</think>\n{text}"])


def record(r, kind, number, prompt, model):
    """The lines of one call in one of the kinds of log that promptjit reads."""
    label = r.randrange(len(LABELS))
    system, user, said = dict(role=r.choice(["system", "developer"]), content=prompt), dict(role="user", content=message(r, label)), answer(r, label)
    if r.random() < 0.1:
        user["content"] = [dict(type="text", text=user["content"])]
    messages, end = [system, user], r.choice(["stop"] * 9 + ["length"])
    asked, wrote, read = r.choice([90, 1200, 1200.0, 150_000]), r.randint(1, 900), r.choice([0, 0, 64])
    cost, at = r.choice([{}, {}, dict(cost=r.random() / 100), dict(cost=0), dict(cost=float("nan"))]), 1796119200 + r.randrange(40 * 86400) * (number % 3)
    day = f"2026-12-{at % 28 + 1:02}T10:00:00.5Z"
    usage = dict(prompt_tokens=asked, completion_tokens=wrote, prompt_tokens_details=dict(cached_tokens=read), **cost)
    request = dict(model=model, messages=messages, **r.choice([{}] * 20 + [dict(n=2), dict(tools=[1]), dict(tools=[]), dict(logprobs=True), dict(plugins={}),
                                                                         dict(web_search_options={}), dict(modalities=["text"])]))
    reply = dict(id=f"chatcmpl-{number:012}", created=at, object="chat.completion", usage=usage, choices=[dict(message=dict(role="assistant", content=said), finish_reason=end)])
    claude = dict(system=prompt, messages=[user], model="claude-haiku-4.5", output_config=r.choice([None, dict(format=dict(type="json_schema"))]))
    claude_reply = dict(content=[dict(type="text", text=said)], stop_reason=r.choice(["end_turn", "max_tokens"]),
                        usage=dict(input_tokens=asked, output_tokens=wrote, cache_read_input_tokens=read, cache_creation_input_tokens=r.choice([None, 7])))
    responses = dict(model=model, instructions=prompt, input=r.choice([user["content"], [user]]),
                     text=dict(format=r.choice([dict(type="text"), dict(type="json_schema", name="x", schema={"b": 1, "a": 2}), dict(type="json_object")])))
    responses_reply = dict(output=[dict(type="reasoning"), dict(type="message", content=[dict(type="output_text", text=said)])], status="completed", created_at=at,
                           usage=dict(input_tokens=asked, output_tokens=wrote, input_tokens_details=dict(cached_tokens=read)))
    chain = dict(messages=[[langchain("system", prompt), langchain("human", user["content"])]])
    fields = {"gen_ai.request.model": model, "gen_ai.response.id": ID + str(number), "gen_ai.usage.output_tokens": wrote,
              "gen_ai.input.messages": json.dumps([parts("system", prompt), parts("user", message(r, label))]),
              "gen_ai.output.messages": json.dumps([parts("assistant", said, finish_reason=end)])}
    lines = {
        "chat": lambda: [dict(request, time=day, messages=messages + [dict(role="assistant", content=said)], **r.choice([{}, dict(usage=usage)]))],
        "response": lambda: [dict(request, response=reply)],
        "pair": lambda: [r.choice([dict(request=request, response=r.choice([reply, said])), dict(request=claude, response=claude_reply, timestamp=at * 1000),
                                   dict(request=responses, response=responses_reply)])],
        "batch": lambda: [dict(custom_id=str(number), body=request), dict(custom_id=str(number), response=dict(status_code=200, body=reply))],
        "claude batch": lambda: [dict(custom_id=str(number), params=claude), dict(custom_id=str(number), result=dict(type="succeeded", message=claude_reply))],
        "litellm": lambda: [dict(id=f"c{number}", messages=messages, response=reply, response_cost=r.choice([0.1, 0, None]), model=model, model_parameters=dict(n=1), status="success",
                                 prompt_tokens=asked, completion_tokens=wrote, startTime=at)],
        "langfuse": lambda: [dict(type="GENERATION", id=str(number), traceId="t", input=r.choice([messages, json.dumps(messages), request]), providedModelName=model,
                                  startTime=day, output=r.choice([said, dict(role="assistant", content=said), reply, dict(total=120.0, name="Zoë")]),
                                  usageDetails=dict(input=90, input_cached_tokens=read, output=wrote), totalCost=r.choice([None, 0, "0.01", 0.02])),
                             dict(type="SPAN", id="s", trace_id="t")],
        "helicone": lambda: [dict(request_body=request, response_body=reply, cost=r.choice([1, 0, None]), prompt_tokens=asked, completion_tokens=wrote,
                                  response_id=f"h{number}", request_created_at=day)],
        "openrouter": lambda: [dict(data=dict(input=dict(messages=messages, model=model), output=dict(completion=said)))],
        "langsmith": lambda: [run(str(number), r.choice([reply, dict(output=said), dict(generations=[[dict(text=said, generation_info=dict(finish_reason=end))]])]),
                                  r.choice([chain, dict(messages=messages, model=model)]), run_type=r.choice(["llm"] * 5 + ["chain"]), parent_run_id=str(number - 1),
                                  total_cost=r.choice([None, "0.001"]))],
        "opentelemetry": lambda: [dict(resourceSpans=[dict(scopeSpans=[dict(spans=[span(str(number), messages=r.random() < 0.9, parent=str(number - 1), **fields)])])])],
    }[kind]()
    return lines * (2 if r.random() < 0.03 else 1)


def damaged(r, value):
    """The same value with one part of it lost or something else."""
    if isinstance(value, (dict, list)) and value and r.random() < 0.8:
        key = r.choice(list(value) if isinstance(value, dict) else range(len(value)))
        value = dict(value) if isinstance(value, dict) else list(value)
        if r.random() < 0.15:
            del value[key]
        else:
            value[key] = damaged(r, value[key])
        return value
    return r.choice(JUNK)


def write_log(r, folder, number):
    kinds = r.sample(["chat", "response", "pair", "batch", "claude batch", "litellm", "langfuse", "helicone", "openrouter", "langsmith", "opentelemetry"], r.randint(1, 3))
    large, found = number % 10 == 0, []
    if large:
        kinds = kinds[:1]
    texts = ["Sort the message.", "Sort this from 2026-01-02:", "It is Thursday, December 24, 2026, 3:45 PM.\nWhich  topic?"][:1 if large else r.randint(1, 3)]
    for i in range(r.choice([700, 1000]) if large else r.choice([3, 40, 90])):
        found += record(r, r.choice(kinds), i, r.choice(texts), MODELS[0] if large else r.choice(MODELS))
    found = [damaged(r, line) if r.random() < 0.05 else line for line in found]
    r.shuffle(found)
    form = r.choice(["lines"] * 5 + ["list", "pretty", "data", "joined"])
    if form == "lines":
        text = "".join(r.choice(["", "", "", "", "\n", "no JSON\n"] if r.random() < 0.1 else [""]) + json.dumps(line, ensure_ascii=r.random() < 0.5) + "\n"
                       for line in found)
    elif form == "joined":
        text = "".join(json.dumps(line) for line in found) + r.choice(["", "", "x", "{"])
    else:
        text = json.dumps(dict(data=found) if form == "data" else found, indent=2 if form == "pretty" else None)
    data = text.replace("\n", r.choice(["\n", "\r\n", "\r"])).encode("utf-8", "replace")
    data = r.choice([data, b"\xef\xbb\xbf" + data, data.replace("ï".encode(), b"\xef")])
    path = os.path.join(folder, f"{number}.jsonl" + r.choice(["", ".gz"]))
    with (gzip.open if path.endswith(".gz") else open)(path, "wb") as f:
        f.write(data)
    options = r.choice([{}, {}, dict(days=r.choice([1, 30, 2.5])), dict(price=dict(input=2.5, output=10)), dict(own=[["our-model", dict(input=0.125, output=1)]])])
    return [[path] * r.choice([1, 1, 1, 2]), options]


def write_export(r, folder, number):
    """The observations of Langfuse as CSV."""
    rows = [{k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in line.items()} for i in range(40) for line in record(r, "langfuse", i, "Sort.\nNow", r.choice(MODELS)) if "input" in line]
    path = os.path.join(folder, f"{number}.csv")
    with open(path, "w", encoding=r.choice(["utf-8", "utf-8-sig"]), newline="") as f:
        table = csv.DictWriter(f, list(rows[0]), quoting=r.choice([csv.QUOTE_MINIMAL, csv.QUOTE_ALL]))
        table.writeheader()
        table.writerows(rows)
    return [[path], {}]


def write_table(r, folder, number):
    labels = [r.randrange(len(LABELS)) for _ in range(r.choice([420, 600, 1000]) if number % 20 == 3 else r.choice([5, 299]))]
    rows = [dict(id=i, text=message(r, n), label=answer(r, n)) for i, n in enumerate(labels)]
    for row in r.sample(rows, len(rows) // 20):
        row[r.choice(list(row))] = r.choice(["", "#N/A", " ", 12.50, True, "a,b;c"])
    out = io.StringIO()
    if r.random() < 0.3:
        for row in rows:
            out.write(json.dumps(damaged(r, row) if r.random() < 0.05 else row, ensure_ascii=False) + "\n")
    else:
        table = csv.DictWriter(out, ["id", "text", "label"], delimiter=r.choice(",;\t|"), quoting=r.choice([csv.QUOTE_MINIMAL, csv.QUOTE_ALL]),
                               lineterminator=r.choice(["\n", "\r\n", "\r"]))
        table.writeheader()
        for row in rows:
            table.writerow(row)
            out.write(r.choice(["", "\n", " , , ,more\n", 'x, "y" z,"\n']) if r.random() < 0.002 else "")
    data = out.getvalue().encode(r.choice(["utf-8", "utf-8-sig", "utf-16", "cp1252"]), "replace")
    path = os.path.join(folder, f"{number}.csv")
    with open(path, "wb") as f:
        f.write(data)
    return [[path], dict(question="text", answer="label")]


def python(case):
    """What the Python code says. Its tables come as rows and its text as lines."""
    (paths, options), lines, tables, broken, left, groups, reasons = case, [], [], [], collections.Counter(), {}, collections.Counter()
    try:
        with mock.patch.object(check, "table", lambda rows, out: tables.append(rows)):
            if "question" in options:
                left_out = collections.defaultdict(list)
                columns = options["question"], options["answer"]
                _, rows, _, _ = records.rows(paths[0], *columns, left_out)
                records.check(paths[0], *columns, out=lines.append)
                says = dict(all=int(re.search(r"have ([\d,]+) separate", lines[0])[1].replace(",", "")), read=rows,
                            broken=sorted(why for why, numbers in left_out.items() for _ in numbers))
            else:
                calls = list(logs.read(paths, broken, left))
                check.check(calls, broken, paths, options.get("price"), lines.append, options.get("days"), left, dict(options.get("own", ())))
                for call, _, group, fixed, key in check.grouped(calls):
                    if group:
                        g = groups.setdefault(group, [0, set(), fixed])
                        g[0] += 1
                        g[1].update([key] if call.answer is not None else [])
                    else:
                        reasons[fixed] += 1
                start = lines.index("The result:") + 1
                says = dict(all=len(calls), broken=sorted(broken), left=sorted(check.left_out(left)), reasons=sorted(reasons.values()),
                            groups=sorted([n, len(keys)] for n, keys, _ in groups.values()), result=lines[start:lines.index("", start) if "" in lines[start:] else None])
    except ValueError:
        return "error"
    except TypeError:  # a list where a tool has a name stops the Python code. The page reads on
        return "crash"
    found = [dict(zip(rows[0], row)) for rows in tables if rows[0][0] == "could take" for row in rows[1:]]
    says["forecasts"] = [[row[k] for k in ("could take", "range", "wrong", "tried on", "prompt")] + [row.get("moves", "") if row["range"] else ""] for row in found]
    says["missed"] = [line.split(" got ")[1].split(" wrong. ")[0] for line in lines if "of the calls that it took it got" in line]
    return says


def page(cases):
    """The same from the code of the page."""
    listed = json.loads(re.search(r"const LIST = (.+);\n", make_site.check_data())[1])
    done = subprocess.run([NODE, "-e", RUN, os.path.abspath(os.path.join(FOLDER, "check.js")), json.dumps(listed)], input=json.dumps(cases), stdout=subprocess.PIPE,
                          universal_newlines=True, encoding="utf-8", check=True)
    for found in json.loads(done.stdout):
        if "error" in found or found["kind"] == "columns":  # it asks for the columns of a file without calls
            yield "error"
            continue
        costed = bool(found.get("bill"))
        says = dict(all=found["all"], broken=sorted(found["broken"]), forecasts=[
            [p["take"], p["range"], p["wrong"], f"{p['asked']:,}", os.path.basename(p["name"]), p["moves"] if costed and p["range"] else ""] if p["take"] else
            ["cannot tell", "", "", "", os.path.basename(p["name"]), ""] for p in found["prompts"]], missed=[" and ".join(p["missed"]) for p in found["prompts"] if p.get("missed")])
        yield dict(says, read=found["read"]) if found["kind"] == "table" else dict(
            says, left=sorted(found["left"]), groups=sorted(g[:2] for g in found["groups"]), reasons=sorted(n for n, _ in found["big"]),
            result=[f"  {name:<22}{text}" for name, text in found["rows"]] + ["  " + note for note in found["notes"]])


def differences(count, seed):
    """Yields (what was written, what Python says, what the page says)."""
    with tempfile.TemporaryDirectory() as folder:
        cases = []
        for number in range(count):
            r = random.Random(f"{seed} {number}")
            cases.append((write_table if number % 4 == 3 else write_export if number % 20 == 1 else write_log)(r, folder, number))
        for case, found in zip(cases, page(cases)):
            yield case, python(case), found


def read(name):
    with open(os.path.join(FOLDER, name), encoding="utf-8") as f:
        return f.read()


class Files(unittest.TestCase):
    def test_the_sample_and_the_prices_are_current(self):
        """If this fails run python3 -m tests.make_site."""
        self.assertEqual(read("data.js"), make_site.check_data())

    def test_the_page_can_send_and_keep_nothing(self):
        page = read("index.html")
        self.assertIn("""content="default-src 'none'; script-src 'self' blob:; worker-src blob:; style-src 'unsafe-inline'; img-src data:; """
                      """base-uri 'none'; form-action 'none'">""", page)
        self.assertEqual(re.findall(r'src="([^"]+)"', page), ["check.js", "data.js", "page.js"])
        for word in ("fetch(", "XMLHttpRequest", "sendBeacon", "WebSocket", "Storage", "indexedDB", "cookie", "caches", "innerHTML", "location"):
            self.assertNotIn(word, page + read("check.js") + read("page.js"), word)


@unittest.skipUnless(NODE, "needs Node.js")
class Same(unittest.TestCase):
    def test_random_logs_give_the_numbers_of_python(self):
        kinds = collections.Counter()
        for case, expected, found in differences(LOGS, 0):
            if expected != "crash":
                self.assertEqual(expected, found, case)
            kinds[expected if isinstance(expected, str) else "forecast" if any(f[1] for f in expected["forecasts"]) else "none"] += 1
        self.assertGreater(kinds["forecast"], LOGS / 20)


if __name__ == "__main__":
    if sys.argv[1:]:
        kinds = collections.Counter()
        for case, expected, found in differences(int(sys.argv[1]), sys.argv[2]):
            kinds[expected if isinstance(expected, str) else "forecast" if any(f[1] for f in expected["forecasts"]) else "none"] += 1
            if expected != found and expected != "crash":
                kinds["different"] += 1
                both = isinstance(expected, dict) and isinstance(found, dict)
                for says in (case, {k: v for k, v in expected.items() if found[k] != v} if both else expected, {k: v for k, v in found.items() if expected[k] != v} if both else found):
                    print(says)
        print(dict(kinds))
    else:
        unittest.main()
