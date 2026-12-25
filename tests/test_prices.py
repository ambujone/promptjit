"""The list prices that `check` uses for calls whose log has no cost."""
import collections
import time
import unittest
from unittest import mock

from promptjit import prices
from promptjit.check import OLD, price_lines, priced
from promptjit.logs import ANTHROPIC_BATCH, OPENAI_BATCH, Call


def call(model, tokens=(1_000, 100), cached=(0, 0), answer="a", **more):
    usage = dict(prompt_tokens=tokens[0], completion_tokens=tokens[1]) if tokens else None
    return Call(dict(model=model, messages=[dict(role="user", content="x" * 400)]), answer, usage, None, cached=cached, **more)


class Prices(unittest.TestCase):
    def test_the_names_in_logs(self):
        for model, name in (("gpt-4o", "gpt-4o"), ("openai/gpt-4o-mini-2024-07-18", "gpt-4o-mini"), ("claude-haiku-4-5-20251001", "claude-haiku-4-5"),
                            ("anthropic/claude-opus-5.6", "claude-opus-5-6"), ("gpt-4o-2024-05-13", None), ("gpt-4o-audio", None), ("azure/gpt-4o", None),
                            ("ft:gpt-4o-mini:shop", None), (None, None), (["gpt-4o"], None)):
            self.assertEqual(prices.name_of(model), name, model)

    def test_the_price_of_one_call(self):
        # 1,000 tokens in and 100 out by hand from the two price pages
        for one, dollars in ((call("gpt-4o"), 0.0025 + 0.001), (call("gpt-4o", cached=(800, 0)), 0.0005 + 0.001 + 0.001),
                             (call("claude-sonnet-4-6", cached=(500, 200)), 0.0009 + 0.00015 + 0.00075 + 0.0015),
                             (call("claude-sonnet-4-6", cached=(500, 200), kind=ANTHROPIC_BATCH), 0.00165),
                             (call("gpt-4o", cached=(800, 0), kind=OPENAI_BATCH), 0.00175),  # a batch of this model has no price for the cache
                             (call("gpt-5.1", cached=(800, 0), kind=OPENAI_BATCH), (0.00025 + 0.0001 + 0.001) / 2)):
            self.assertAlmostEqual(priced(one, None)[0], dollars, places=12, msg=one)

    def test_where_the_price_comes_from(self):
        yours = dict(input=1, output=2)
        self.assertEqual(priced(call("gpt-4o")._replace(cost=0.5), yours), (0.5, "log", False))
        self.assertEqual(priced(call("gpt-4o"), yours), (0.0012, "yours", False))
        self.assertEqual(priced(call("gpt-4o", None), None)[1:], ("gpt-4o", True))  # counted from the text
        for unknown in (call("llama"), call("gpt-4o", (100_001, 1)), call("gpt-4o", None, answer=None)):
            self.assertEqual(priced(unknown, None), (None, None, False), unknown)

    def test_old_prices_say_so(self):
        day = time.mktime(time.strptime(prices.DATE, "%Y-%m-%d"))
        for days, old in ((-1, False), (OLD, False), (OLD + 1, True)):
            with mock.patch("time.time", return_value=day + days * 24 * 3600):
                lines = price_lines(collections.Counter({"gpt-4o": 1}), None, {})
            self.assertEqual(f"{OLD + 1} days old" in lines[-1], old, days)


if __name__ == "__main__":
    unittest.main()
