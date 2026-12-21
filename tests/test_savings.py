import json
import os
import sqlite3
import tempfile
import unittest

from promptjit import savings
from promptjit.__main__ import price_of
from promptjit.store import Store

OLD = """
CREATE TABLE calls (id INTEGER PRIMARY KEY, time REAL, grp TEXT, key TEXT, served TEXT, model TEXT,
                    status INTEGER, request TEXT, answer TEXT, note TEXT);
CREATE TABLE checks (call INTEGER, time REAL, small TEXT, big TEXT, doubt REAL, wrong INTEGER);
CREATE TABLE groups (id TEXT PRIMARY KEY, state TEXT);
CREATE TABLE points (grp TEXT, phase TEXT, point TEXT);
"""

CACHED = dict(input=4, output=20, cache_read=0.2, cache_write=5)


def request(text):
    return json.dumps(dict(model="m", messages=[dict(role="system", content="Sort it."), dict(role="user", content=text)]))


class Cost(unittest.TestCase):
    def test_the_cost_that_openrouter_reports(self):
        self.assertEqual(savings.cost_of(dict(cost=0.002, is_byok=False, cost_details=dict(upstream_inference_cost=None))), 0.002)
        # Some replies without your own key name the same cost twice, so it is added only with your own key
        self.assertEqual(savings.cost_of(dict(cost=0.002, cost_details=dict(upstream_inference_cost=0.002))), 0.002)
        self.assertEqual(savings.cost_of(dict(cost=0.0001, is_byok=True, cost_details=dict(upstream_inference_cost=0.002))), 0.0021)
        self.assertEqual(savings.cost_of(dict(cost=0.0001, is_byok=True, cost_details=dict(upstream_inference_cost=None))), 0.0001)
        self.assertEqual(savings.cost_of(dict(cost=0)), 0)
        for usage in (None, {}, dict(prompt_tokens=3), dict(cost="0.1"), dict(cost=True), dict(cost=-1), dict(cost=float("nan"))):
            self.assertIsNone(savings.cost_of(usage))


class OldLog(unittest.TestCase):
    """A calls.db of promptjit before the token columns."""

    def test_an_old_log_opens_and_its_tokens_are_counted_from_the_text(self):
        with tempfile.TemporaryDirectory() as folder:
            state = os.path.join(folder, "state")
            os.mkdir(state)
            db = sqlite3.connect(os.path.join(state, "calls.db"))
            db.executescript(OLD)
            db.executemany("INSERT INTO calls VALUES (?, 0, 'g', 'k', ?, 'm', ?, ?, ?, NULL)", [
                (1, "big", 200, request("abcd"), "card_lost"),   # 12 characters, then 9
                (2, "big", 429, request("abcd"), None),          # an error costs nothing
                (3, "local", 200, request("abcdefgh"), "refund"),
                (4, "big", 200, request("x" * 400), None)])      # cut off: the prompt is counted
            db.execute("INSERT INTO checks VALUES (3, 0, 'refund', 'refund_now', 0.1, 1)")
            db.commit()
            db.close()

            store = Store(state)
            rows = store.db.execute("SELECT id, prompt_tokens, completion_tokens, guessed, local_seconds FROM calls ORDER BY id").fetchall()
            self.assertEqual(rows, [(1, 3, 3, 1, None), (2, None, None, None, None), (3, None, None, None, None), (4, 102, 0, 1, None)])
            self.assertEqual(store.db.execute("SELECT prompt_tokens, completion_tokens, guessed FROM checks").fetchall(), [(4, 3, 1)])
            self.assertEqual(store.totals("g"), dict(savings.EMPTY, big_calls=2, big_in=105, big_out=3, big_guessed=2, big_cost=0.0, big_costed=0,
                                                     big_rest_in=105, big_rest_out=3, local_calls=1, local_seconds=0, check_calls=1,
                                                     check_in=4, check_out=3, check_guessed=1, check_cost=0.0, check_costed=0,
                                                     check_rest_in=4, check_rest_out=3))
            new = store.call("g", "k", "big", "m", 200, request("y"), "z", tokens=(10, 2, 0), local_seconds=0.5)
            store.spent(new, 0.25)
            self.assertEqual(store.totals("g")["local_seconds"], 0.75)
            store.call("g", "k", "big", "m", 200, request("y"), "z", tokens=(10, 2, 0), cost=0.25)
            store.check(3, "a", "b", 0.1, 1, (5, 1, 0), 0.125)
            totals = store.totals("g")
            self.assertEqual([totals[k] for k in ("big_calls", "big_cost", "big_costed", "big_rest_in", "big_rest_out")], [4, 0.25, 1, 115, 5])
            self.assertEqual([totals[k] for k in ("check_calls", "check_cost", "check_costed", "check_rest_in")], [2, 0.125, 1, 4])
            store.close()

            store = Store(state)  # opens again without counting again
            self.assertEqual(store.totals("g")["big_in"], 125)
            store.close()

    def test_a_log_with_tokens_but_no_cost_gets_the_column(self):
        with tempfile.TemporaryDirectory() as folder:
            state = os.path.join(folder, "state")
            os.mkdir(state)
            db = sqlite3.connect(os.path.join(state, "calls.db"))
            db.executescript(OLD)
            for table, columns in (("calls", ("prompt_tokens INTEGER", "completion_tokens INTEGER", "guessed INTEGER", "local_seconds REAL")),
                                   ("checks", ("prompt_tokens INTEGER", "completion_tokens INTEGER", "guessed INTEGER"))):
                for column in columns:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN {column}")
            db.execute("INSERT INTO calls (id, grp, served, status, request, answer, prompt_tokens) VALUES (1, 'g', 'big', 200, ?, 'a', 9)",
                       (request("abcd"),))
            db.execute("INSERT INTO calls (id, grp, served, status, request, answer) VALUES (2, 'g', 'big', 200, ?, 'a')", (request("abcd"),))
            db.commit()
            db.close()
            store = Store(state)
            rows = store.db.execute("SELECT prompt_tokens, guessed, cost FROM calls ORDER BY id").fetchall()
            self.assertEqual(rows, [(9, None, None), (None, None, None)])  # nothing is counted again
            store.check(1, "a", "a", 0.1, 0, (3, 1, 0), 0.5)
            self.assertEqual(store.db.execute("SELECT cost FROM checks").fetchall(), [(0.5,)])
            store.close()



PRICE = dict(input=2.0, output=10.0)  # dollars for one million tokens, made up for the tests


def costs(**more):
    """Totals with no cost from the API unless one is given, so all tokens are priced."""
    found = dict(savings.EMPTY, **more)
    for p in ("big", "check"):
        if f"{p}_costed" not in more:
            found.update({f"{p}_rest_in": found[f"{p}_in"], f"{p}_rest_out": found[f"{p}_out"]})
    return found


class Estimate(unittest.TestCase):
    # 1,000 answers of the big model with 500 tokens in and 10 out: $0.0011 each
    BIG = dict(big_calls=1000, big_in=500_000, big_out=10_000)

    def test_without_a_price_it_says_what_to_set(self):
        found = savings.estimate(costs(**self.BIG, local_calls=300), 1300, (0, costs()), "live", 0, None, None)
        self.assertIsNone(found["money"])
        self.assertEqual((found["moved"], found["big_tokens"]["input"]), (300, 500_000))
        self.assertIn("Set the price of your big model", found["says"])

    def test_nothing_moved_and_no_cost(self):
        found = savings.estimate(costs(**self.BIG), 1000, (0, costs()), "waiting", 0, PRICE, 0)
        self.assertEqual(found["money"]["saved"], 0)
        self.assertEqual(found["says"], "Nothing saved yet. The big model answers all calls.")

    def test_a_trial_and_a_training_that_moved_nothing_are_a_loss(self):
        found = savings.estimate(costs(**self.BIG, local_seconds=1800), 1000, (0, costs()), "shadow", 1800, PRICE, 2.0)
        self.assertAlmostEqual(found["money"]["saved"], -2.0)
        self.assertEqual(found["says"], "Nothing saved yet. Trials and training cost about $2.00 so far.")

    def test_it_saves(self):
        # Then 1,000 live calls: 800 local, 80 of them checked, 200 to the big model, 0.1 hours of the machine at $1
        since = (1000, costs(**self.BIG))
        now = costs(big_calls=1200, big_in=600_000, big_out=12_000, check_calls=80, check_in=40_000, check_out=800,
                    local_calls=800, local_seconds=360)
        found = savings.estimate(now, 2000, since, "live", 0, PRICE, 1.0)
        money = found["money"]
        self.assertAlmostEqual(money["per_1000_before"], 1.1)
        self.assertAlmostEqual(money["avoided"], 0.88)
        self.assertAlmostEqual(money["checks"], 0.088)
        self.assertAlmostEqual(money["machine"], 0.1)
        self.assertAlmostEqual(money["saved"], 0.692)
        self.assertAlmostEqual(money["per_1000_now"], 0.22 + 0.088 + 0.1)
        self.assertEqual((money["calls_to_pay_back"], money["now_since"]), (0, 1000))
        self.assertEqual(found["says"], "It saved about $0.69 so far.")

    def test_it_loses_money_and_says_so(self):
        # The same calls with a machine that costs $20 an hour
        since = (1000, costs(**self.BIG))
        now = costs(big_calls=1200, big_in=600_000, big_out=12_000, check_calls=80, check_in=40_000, check_out=800,
                    local_calls=800, local_seconds=360)
        found = savings.estimate(now, 2000, since, "live", 600, PRICE, 20.0)
        self.assertAlmostEqual(found["money"]["saved"], 0.88 - 0.088 - (360 + 600) / 3600 * 20)
        self.assertGreater(found["money"]["per_1000_now"], found["money"]["per_1000_before"])
        self.assertIsNone(found["money"]["calls_to_pay_back"])
        self.assertEqual(found["says"], "It cost about $4.54 more than it saved so far. It loses money now: the checks and your machine "
                                        "cost more than the big model calls that it replaces.")

    def test_a_training_pays_back_at_the_current_rate(self):
        since = (1000, costs(**self.BIG))
        now = costs(big_calls=1200, big_in=600_000, big_out=12_000, check_calls=80, check_in=40_000, check_out=800, local_calls=800)
        found = savings.estimate(now, 2000, since, "live", 3600, PRICE, 1.0)  # an hour of training
        money = found["money"]
        rate = (money["per_1000_before"] - money["per_1000_now"]) / 1000
        self.assertAlmostEqual(money["saved"], 0.792 - 1.0)
        self.assertEqual(money["calls_to_pay_back"], -(-0.208 // rate))
        self.assertIn(f"pays back after about {money['calls_to_pay_back']:,} more calls", found["says"])

    def test_the_cost_now_waits_for_enough_calls(self):
        found = savings.estimate(costs(**self.BIG, local_calls=5), 1050, (1000, costs(**self.BIG)), "live", 0, PRICE, None)
        self.assertIsNone(found["money"]["per_1000_now"])
        self.assertTrue(found["says"].endswith("Your machine counts as free. Set local_cost_per_hour to count it."))

    def test_the_cost_from_the_api_needs_no_price(self):
        # OpenRouter says that each of the 1,000 calls cost $0.0011 and each of the 80 checks too
        now = costs(**self.BIG, big_cost=1.1, big_costed=1000, check_calls=80, check_in=40_000, check_out=800, check_cost=0.088,
                    check_costed=80, local_calls=800)
        found = savings.estimate(now, 2000, (0, costs()), "live", 0, None, 0)
        self.assertEqual(found["api_costs"], 1080)
        self.assertAlmostEqual(found["money"]["big"], 1.1)
        self.assertAlmostEqual(found["money"]["avoided"], 0.88)
        self.assertAlmostEqual(found["money"]["saved"], 0.792)
        self.assertEqual(found["says"], "It saved about $0.79 so far.")

    def test_a_call_without_a_cost_uses_the_price_or_else_the_average(self):
        # 500 calls with a cost of $0.002 each and 500 without, with 250,000 tokens in and 5,000 out
        now = costs(**self.BIG, big_cost=1.0, big_costed=500, big_rest_in=250_000, big_rest_out=5_000)
        self.assertAlmostEqual(savings.estimate(now, 1000, (0, costs()), "waiting", 0, PRICE, 0)["money"]["big"], 1.0 + 0.55)
        self.assertAlmostEqual(savings.estimate(now, 1000, (0, costs()), "waiting", 0, None, 0)["money"]["big"], 2.0)

    def test_the_total_adds_the_groups(self):
        a = savings.estimate(costs(**self.BIG, local_calls=100), 1100, (0, costs()), "live", 0, PRICE, 1.0)
        b = savings.estimate(costs(**self.BIG, local_seconds=3600), 1000, (0, costs()), "shadow", 0, PRICE, 1.0)
        found = savings.total([a, b], PRICE, 1.0)
        self.assertEqual((found["calls"], found["moved"]), (2100, 100))
        self.assertAlmostEqual(found["money"]["saved"], 0.11 - 1.0)
        self.assertEqual(found["says"], "It cost about $0.89 more than it saved so far.")


class CachedTokens(unittest.TestCase):
    def test_the_cached_tokens_of_a_usage(self):
        for usage, found in ((None, (0, 0)), ({}, (0, 0)), (dict(prompt_tokens=9, prompt_tokens_details=None), (0, 0)),
                             (dict(prompt_tokens=2000, prompt_tokens_details=dict(cached_tokens=1920)), (1920, 0)),  # OpenAI
                             (dict(prompt_tokens=2000, prompt_tokens_details=dict(cached_tokens=0, cache_write_tokens=1500)), (0, 1500)),  # OpenRouter
                             (dict(prompt_tokens=2000, cache_read_input_tokens=5, cache_creation_input_tokens=6), (5, 6)),  # LiteLLM
                             (dict(prompt_tokens=10, prompt_tokens_details=dict(cached_tokens=11)), (0, 0)),
                             (dict(prompt_tokens=10, prompt_tokens_details=dict(cached_tokens="3")), (0, 0)),
                             (dict(prompt_tokens=10, prompt_tokens_details=dict(cached_tokens=-3)), (0, 0))):
            self.assertEqual(savings.cached(usage), found, usage)

    def test_the_price(self):
        tokens, cached = (1_000_000, 100_000), (600_000, 200_000)
        self.assertAlmostEqual(savings.price_of(dict(input=4, output=20), tokens, cached), 6)
        self.assertAlmostEqual(savings.price_of(dict(input=4, output=20, cache_read=0.4), tokens, cached), 0.4 * 4 + 0.6 * 0.4 + 2)
        self.assertAlmostEqual(savings.price_of(CACHED, tokens, cached), 0.2 * 4 + 0.6 * 0.2 + 0.2 * 5 + 2)

    def test_the_price_in_the_config(self):
        self.assertEqual(price_of(dict(price=dict(input=1, output=2))), dict(input=1, output=2))
        self.assertEqual(price_of(dict(price=CACHED)), CACHED)
        for wrong in (dict(input=1), dict(input=1, output=2, cached=3), dict(CACHED, cache_read=-1), dict(CACHED, cache_write="5")):
            with self.assertRaises(ValueError):
                price_of(dict(price=wrong))

    def test_a_cost_that_the_api_reported_has_the_cache_in_it_already(self):
        costs = dict(savings.EMPTY)
        savings.add(costs, "big", (1000, 0, 0), 0.0012, (800, 0))
        found = savings.estimate(costs, 1, (0, dict(savings.EMPTY)), "cold", 0, dict(input=4, output=20, cache_read=0.4), 0)["money"]
        self.assertAlmostEqual(found["big"], 0.0012)
        self.assertAlmostEqual(found["saved_by_caching"], 800 * 3.6 / 1e6)

    def test_a_cold_cache_does_not_make_the_small_model_look_better(self):
        """The small model leaves one call an hour to the big one, which then never reads its cache. With all calls it would."""
        costs = dict(savings.EMPTY)
        savings.add(costs, "big", (1700, 10, 0))
        costs.update(local_calls=99, local_read=99 * 1600)
        found = savings.estimate(costs, 100, (0, dict(savings.EMPTY)), "live", 0, CACHED, 0)["money"]
        self.assertAlmostEqual(found["avoided"], 99 * (100 * 4 + 1600 * 0.2 + 10 * 20) / 1e6)
        self.assertEqual(found["saved_by_caching"], 0)

    def test_a_log_from_before_the_cache_was_counted(self):
        with tempfile.TemporaryDirectory() as folder:
            store = Store(folder)
            store.call("g", "k", "big", "m", 200, "{}", "a", tokens=(1000, 10, 0))
            local = store.call("g", "k", "local", "m", 200, "{}", "a", tokens=(5, 1, 0))
            store.check(local, "a", "a", 0.1, 0, (1000, 10, 0))
            store.close()
            db = sqlite3.connect(os.path.join(folder, "calls.db"))
            for table in ("calls", "checks"):
                names = [row[1] for row in db.execute(f"PRAGMA table_info({table})") if not row[1].startswith("cache_")]
                db.executescript(f"CREATE TABLE old AS SELECT {', '.join(names)} FROM {table}; DROP TABLE {table}; ALTER TABLE old RENAME TO {table};")
            db.commit()
            db.close()
            store = Store(folder)
            totals = store.totals("g")
            self.assertEqual({k: totals[k] for k in ("local_calls", "local_read", "big_in", "big_read", "check_rest_in", "check_rest_written")},
                             dict(local_calls=1, local_read=0, big_in=1000, big_read=0, check_rest_in=1000, check_rest_written=0))
            self.assertAlmostEqual(store.spent_since(0, CACHED), 2 * (4000 + 200) / 1e6)
            store.call("g", "k", "big", "m", 200, "{}", "a", tokens=(1000, 10, 0), cached=(800, 0))
            self.assertEqual(store.totals("g")["big_rest_read"], 800)
            store.close()


if __name__ == "__main__":
    unittest.main()
