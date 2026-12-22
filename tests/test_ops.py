"""/healthz and /metrics of the running proxy. The metrics must parse as Prometheus text and agree with /status."""
import json
import math
import os
import re
import stat
import unittest

from promptjit.ops import Text
from tests.test_proxy import ProxyTest

NAME = r"[a-zA-Z_:][a-zA-Z0-9_:]*"
LABEL = r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:[^"\\\n]|\\["\\n])*)"'
SAMPLE = re.compile(rf"({NAME})(?:\{{((?:{LABEL},)*(?:{LABEL})?)\}})? (\S+)")
VALUE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[-+]?Inf|NaN"
KINDS = {"counter", "gauge", "histogram", "summary", "untyped"}


def parse(text):
    """{family: (type, [(name, labels, value)])} of Prometheus text format 0.0.4. Fails on anything else in it."""
    families, current = {}, None
    assert text.endswith("\n"), "the text must end with a line break"
    for line in text[:-1].split("\n"):
        if line.startswith("# HELP "):
            name = line.split(" ")[2]
            assert re.fullmatch(NAME, name), line
            assert name not in families, f"{name} comes twice"
            families[name], current = [None, []], name
        elif line.startswith("# TYPE "):
            _, _, name, kind = line.split(" ")
            assert name == current and families[name][0] is None and kind in KINDS, line
            families[name][0] = kind
        else:
            match = SAMPLE.fullmatch(line)
            assert match, f"not a sample: {line!r}"
            name, labels, value = match.group(1), match.group(2) or "", match.group(match.lastindex)
            assert re.fullmatch(VALUE, value), f"not a number: {line!r}"
            kind = families[current][0]
            allowed = {current} | ({current + s for s in ("_bucket", "_sum", "_count")} if kind == "histogram" else set())
            assert name in allowed, f"{name} is not in the family {current}"
            assert kind != "counter" or name.endswith("_total"), name
            pairs = re.findall(LABEL, labels)
            assert len({k for k, _ in pairs}) == len(pairs), f"a label comes twice: {line}"
            families[current][1].append((name, {k: v.replace('\\"', '"').replace("\\n", "\n").replace("\\\\", "\\") for k, v in pairs},
                                         float(value)))
    for name, (kind, samples) in families.items():
        if kind == "histogram":
            check_histogram(name, samples)
    return {name: tuple(found) for name, found in families.items()}


def check_histogram(name, samples):
    series = {}
    for sample, labels, value in samples:
        key = tuple(sorted((k, v) for k, v in labels.items() if k != "le"))
        series.setdefault(key, {})[sample[len(name):] + labels.get("le", "")] = value
    for found in series.values():
        buckets = sorted((float(k[len("_bucket"):]), v) for k, v in found.items() if k.startswith("_bucket"))
        assert buckets[-1][0] == math.inf, "the last bucket must be +Inf"
        assert all(a[1] <= b[1] for a, b in zip(buckets, buckets[1:])), "buckets must grow"
        assert buckets[-1][1] == found["_count"] and "_sum" in found


def values(families, metric, /, **labels):
    """{the other labels: value} of the samples of `metric` that have these labels."""
    family = metric if metric in families else metric.rsplit("_", 1)[0]
    return {tuple(sorted((k, v) for k, v in l.items() if k not in labels)): v for n, l, v in families[family][1]
            if n == metric and all(l.get(k) == v for k, v in labels.items())}


class Parser(unittest.TestCase):
    def test_the_parser_finds_mistakes(self):
        good = Text()
        good.family("a_total", "counter", "A count.")
        good.sample("a_total", 3, group='x"y\\z\nw')
        self.assertEqual(parse(good.text())["a_total"][1], [("a_total", {"group": 'x"y\\z\nw'}, 3.0)])
        for bad in ("# HELP a_total A.\n# TYPE a_total counter\na_total{group=\"x\"} three\n",
                    "# HELP a A.\n# TYPE a counter\na 1\n",
                    "# HELP a A.\n# TYPE a gauge\nb 1\n",
                    "# HELP a A.\n# TYPE a gauge\na{x=\"1\",x=\"2\"} 1\n",
                    "# HELP a A.\n# TYPE a histogram\na_bucket{le=\"1.0\"} 2\na_bucket{le=\"+Inf\"} 1\na_sum 1\na_count 1\n"):
            with self.assertRaises(AssertionError, msg=bad):
                parse(bad)


class Running(ProxyTest):
    def metrics(self):
        status, headers, body = self.http("GET", "/metrics")
        self.assertEqual((status, headers["Content-Type"]), (200, "text/plain; version=0.0.4; charset=utf-8"))
        return parse(body.decode())

    def test_metrics_parse_and_agree_with_the_status(self):
        self.start()
        empty = self.metrics()
        self.assertEqual(values(empty, "promptjit_ungrouped_calls_total"), {(): 0})
        self.assertEqual(empty["promptjit_calls_total"][1], [])
        self.take_over()
        # a call that came while the small model compared an earlier one may have gone to the big model
        busy = values(self.metrics(), "promptjit_calls_total", group=self.group()["id"], name="sorting").get((("route", "fallback"),), 0)
        self.answer("word unsure")
        self.ask("hello", tools=[{"type": "function", "function": {"name": "f"}}])
        self.ask("word unsure limited")  # the big model answers 429
        group = self.group()
        found = self.metrics()
        after = self.group()  # checks of local answers may end in between

        labels = dict(group=group["id"], name="sorting")
        calls = values(found, "promptjit_calls_total", **labels)
        self.assertEqual(calls[(("route", "small"),)], group["local"])
        self.assertEqual(calls[(("route", "fallback"),)], busy + 2)  # the unsure calls
        self.assertEqual(sum(calls.values()), group["calls"])
        self.assertEqual(values(found, "promptjit_ungrouped_calls_total"), {(): 1})
        self.assertEqual(values(found, "promptjit_big_model_errors_total", **labels), {(): 1})
        self.assertEqual(values(found, "promptjit_small_model_seconds_count", **labels), {(): group["local"]})
        self.assertGreater(values(found, "promptjit_small_model_seconds_sum", **labels)[()], 0)
        phases = values(found, "promptjit_phase", **labels)
        self.assertEqual({k[0][1]: v for k, v in phases.items()}, dict(cold=0, waiting=0, shadow=0, pending=0, live=1))
        self.assertEqual(values(found, "promptjit_error_limit", **labels), {(): 0.05})
        self.assertEqual(values(found, "promptjit_unsure_share", **labels), {(): group["unsure_share"]})
        self.assertEqual(values(found, "promptjit_moved_back_total", **labels), {(): 0})
        tokens = values(found, "promptjit_big_model_tokens_total", **labels)
        self.assertTrue(group["savings"]["big_tokens"]["input"] <= tokens[(("kind", "input"),)] <= after["savings"]["big_tokens"]["input"])
        self.assertEqual(found["promptjit_big_model_spend_dollars"][1], [])  # no price, so no money
        self.assertNotIn(b"Sort the", self.http("GET", "/metrics")[2])  # no prompt text

        # A second scrape counts only the new calls. A restart counts the whole log again.
        self.answer(self.word(5000))
        again = values(self.metrics(), "promptjit_calls_total", **labels)
        self.assertEqual(sum(again.values()), group["calls"] + 1)
        self.stop()
        self.start()
        self.assertEqual(values(self.metrics(), "promptjit_calls_total", **labels), again)

    def test_the_spend_needs_a_price(self):
        self.start(big_model=dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY",
                                  timeout=1, price=dict(input=2.0, output=8.0)))
        self.answer(self.word(1))
        self.wait(lambda: self.group()["savings"]["money"])  # the cost is noted after the answer went out
        group = self.group()
        found = self.metrics()
        labels = dict(group=group["id"], name="sorting")
        money = group["savings"]["money"]
        self.assertEqual(values(found, "promptjit_big_model_spend_dollars", **labels),
                         {(("kind", "answers"),): money["big"], (("kind", "checks"),): money["checks"]})
        self.assertEqual(values(found, "promptjit_saved_dollars", **labels), {(): money["saved"]})

    def test_health_says_when_the_state_folder_cannot_be_written(self):
        self.start()
        status, _, body = self.http("GET", "/healthz")
        self.assertEqual((status, json.loads(body)), (200, dict(ok=True, problem=None)))
        if os.geteuid() == 0:
            self.skipTest("root can write to any folder")
        folder = os.path.join(self.folder.name, "state")
        mode = os.stat(folder).st_mode
        os.chmod(folder, stat.S_IRUSR | stat.S_IXUSR)
        try:
            status, _, body = self.http("GET", "/healthz")
        finally:
            os.chmod(folder, mode)
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body), dict(ok=False, problem="the state folder cannot be written"))
        self.assertEqual(self.http("GET", "/healthz")[0], 200)

    def test_with_team_keys_only_the_health_needs_no_key(self):
        with open(os.path.join(self.folder.name, "teams.txt"), "w") as f:
            f.write("search search-team-key-1\n")
        self.start(wait=False, team_keys="teams.txt")
        status, _, body = self.http("GET", "/healthz")
        self.assertEqual((status, json.loads(body)), (200, dict(ok=True, problem=None)))
        self.assertEqual(self.http("GET", "/metrics")[0], 401)
        self.assertEqual(self.http("GET", "/metrics", headers={"Authorization": "Bearer wrong"})[0], 401)
        status, _, body = self.http("GET", "/metrics", headers={"Authorization": "Bearer search-team-key-1"})
        self.assertEqual(status, 200)
        parse(body.decode())


if __name__ == "__main__":
    unittest.main()
