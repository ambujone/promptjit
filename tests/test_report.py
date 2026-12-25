"""The page of `report`: its numbers against the raw calls, what it must not hold and the calls that are too old for it."""
import html
import json
import os
import re
import sqlite3
import tempfile
import time
import unittest

from promptjit import report
from promptjit.engine import Group
from promptjit.store import Store
from tests.test_proxy import KEY, SYSTEM, ProxyTest

DAY = 24 * 60 * 60
REQUEST = json.dumps(dict(messages=[dict(role="system", content="secret prompt"), dict(role="user", content="secret message")]))
PRICE = dict(input=1000.0, output=0.0)  # a call with 100 tokens in costs $0.10


def words(page):
    """What a reader sees."""
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", page.split("</head>")[1])).split())


class Pages(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder, self.said = folder.name, []

    def log(self, group, calls, fixed="secret prompt", phase="waiting", moves=(), **more):
        """calls: (days ago, "big" or "local", whether its check differed or None for no check)."""
        store, state = Store(self.folder), Group()
        state.phase, state.calls, state.moves = phase, len(calls), [list(m) for m in moves]
        vars(state).update(more)
        for i, (ago, served, wrong) in enumerate(calls):
            call = store.call(group, f"{group}{i}", served, "m", 200, REQUEST, "secret answer", tokens=(100, 1, 0), local_seconds=36)
            store.db.execute("UPDATE calls SET time = ? WHERE id = ?", (time.time() - ago * DAY, call))
            if wrong is not None:
                store.check(call, "secret small", "secret big", 0.1, wrong, (100, 1, 0))
        store.save(group, dict(fixed=fixed, group=vars(state), train_seconds=0))
        store.close()

    def page(self, name_of=lambda fixed: None, price=PRICE, hourly=None):
        return report.make(self.folder, name_of, price, hourly, self.said.append)

    def test_only_the_last_30_days_count(self):
        self.log("a", [(40, "big", None)] * 7 + [(2, "big", None)] * 2 + [(1, "local", False)] * 2 + [(1, "local", None)] * 6, phase="live",
                 moves=[(9, "live", "x", time.time() - 1.5 * DAY)], live_calls=8)
        text = words(self.page())
        self.assertIn("Saved at list price $0.60", text)  # 8 local answers less 2 checks
        self.assertIn("The big AI alone would have cost $1.00. The tiny AI did $0.80 of that work. Checks of its answers cost $0.20. The computer that it runs on is not", text)
        self.assertIn("80% It answered 8 of 10 calls.", text)
        self.assertIn("0 of 2 differed (0.0%).", text)
        self.assertIn("Calls came on 2 days.", text)

    def test_one_call_of_a_new_promptjit(self):
        self.log("a", [(0, "big", None)])
        text = words(self.page())
        self.assertIn("Nothing yet The big AI answered every call. That cost $0.10.", text)
        self.assertIn("0% It answered 0 of 1 call.", text)
        self.assertIn("That needs 300 different messages. This prompt has 1.", text)
        self.assertNotIn(" to 2", text.split("Calls came")[0])  # one date and no range

    def test_no_call_in_these_days_gives_no_page(self):
        with self.assertRaisesRegex(ValueError, "there is no log in"):
            self.page()
        self.log("a", [(31, "big", None)])
        with self.assertRaisesRegex(ValueError, "no call came in the last 30 days"):
            self.page()

    def test_two_prompts_and_a_move_back(self):
        moves = [(1, "live", "x", time.time() - 40 * DAY), (2, "waiting", "moved back", time.time() - 35 * DAY),
                 (3, "live", "x", time.time() - 9 * DAY), (4, "waiting", "moved back to the big model by hand", time.time() - DAY)]
        self.log("a", [(3, "big", None)] + [(3, "local", i == 0) for i in range(10)], fixed="mail", moves=moves)
        self.log("b", [(3, "big", None)] * 4 + [(3, "local", False)] * 5)
        text = words(self.page(lambda fixed: "<b>Mail</b>" if fixed == "mail" else None))
        self.assertIn("6.7% 1 of 15 checked answers differed from the big AI. The limit is 5%.", text)
        self.assertIn("<b>Mail</b> Over the limit 1 of 10 differed (10.0%). The mark in the bar is the limit of 5%. The big AI took all calls back on ", text)
        self.assertIn("Prompt 2 Under the limit so far 0 of 5 differed (0.0%).", text)
        self.assertNotIn("secret", text)
        self.assertEqual(sum("Prompt 1" in line for line in self.said), 1)

    def test_a_loss_and_no_price(self):
        self.log("a", [(1, "big", None), (1, "local", True)])
        self.assertIn("$0.20 lost", words(self.page(hourly=10.0)))  # 72 seconds of the machine
        self.assertIn("No price yet", words(self.page(price=None)))
        self.assertIn("Set the price of your big model", self.said[-2])


class Running(ProxyTest):
    def test_the_page_agrees_with_the_raw_calls_while_promptjit_runs(self):
        self.start(big_model=dict(base_url=f"http://127.0.0.1:{self.big.server_port}/inference/v1", model="auto", key_env="BIG_KEY", timeout=1, price=PRICE))
        self.take_over()
        for i in range(3000, 3040):
            self.answer(self.word(i))
        self.assertEqual(self.cli("rollback", "sorting", "--to", "big").returncode, 0)
        file = os.path.join(self.folder.name, "march.html")
        done = self.cli("report", file)
        self.assertEqual((done.returncode, done.stderr), (0, ""))
        self.assertIn(f"Wrote {file}.", done.stdout)
        with open(file, encoding="utf-8") as f:
            page = f.read()
        db = sqlite3.connect(os.path.join(self.folder.name, "state", "calls.db"))
        served = [row[0] for row in db.execute("SELECT served FROM calls")]
        prompts = [json.loads(row[0])["messages"][-1]["content"] for row in db.execute("SELECT request FROM calls")]
        models = {row[0] for row in db.execute("SELECT DISTINCT model FROM calls WHERE served = 'big'")}
        db.close()
        text = words(page)
        self.assertIn(f"It answered {served.count('local'):,} of {len(served):,} calls.", text)
        self.assertIn("sorting The big AI answers all of it now.", text)
        self.assertIn("The big AI took all calls back on", text)
        for secret in (KEY, SYSTEM, self.folder.name, prompts[0], prompts[-1], *models):
            self.assertNotIn(secret, page)
        self.assertEqual(set(re.findall(r"https?://[^\"' <]+", page)), {"https://github.com/ambujone/promptjit"})
        self.assertNotRegex(page, r"<script|<img|<link|url\(")

    def test_a_failed_report_leaves_no_page(self):
        self.start()
        file = os.path.join(self.folder.name, "report.html")
        done = self.cli("report", file)
        self.assertEqual((done.returncode, os.path.exists(file)), (1, False))
        self.assertIn("no call came in the last 30 days", done.stderr)
        self.answer(self.word(1))
        self.assertEqual(self.cli("report", file).returncode, 0)
        os.mkdir(os.path.join(self.folder.name, "folder.html"))
        for bad, why in (("folder.html", "cannot write"), ("missing/report.html", "cannot write"), ("config.json", "ends with .html")):
            done = self.cli("report", os.path.join(self.folder.name, bad))
            self.assertEqual(done.returncode, 1)
            self.assertIn(why, done.stderr)
        self.assertFalse([name for name in os.listdir(self.folder.name) if name.endswith(".part")])


if __name__ == "__main__":
    unittest.main()
