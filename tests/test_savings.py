import json
import os
import sqlite3
import tempfile
import unittest

from promptjit.store import Store

OLD = """
CREATE TABLE calls (id INTEGER PRIMARY KEY, time REAL, grp TEXT, key TEXT, served TEXT, model TEXT,
                    status INTEGER, request TEXT, answer TEXT, note TEXT);
CREATE TABLE checks (call INTEGER, time REAL, small TEXT, big TEXT, doubt REAL, wrong INTEGER);
CREATE TABLE groups (id TEXT PRIMARY KEY, state TEXT);
CREATE TABLE points (grp TEXT, phase TEXT, point TEXT);
"""


def request(text):
    return json.dumps(dict(model="m", messages=[dict(role="system", content="Sort it."), dict(role="user", content=text)]))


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
            self.assertEqual(store.totals("g"), dict(big_calls=2, big_in=105, big_out=3, big_guessed=2, local_calls=1, local_seconds=0,
                                                     check_calls=1, check_in=4, check_out=3, check_guessed=1))
            new = store.call("g", "k", "big", "m", 200, request("y"), "z", tokens=(10, 2, 0), local_seconds=0.5)
            store.spent(new, 0.25)
            self.assertEqual(store.totals("g")["local_seconds"], 0.75)
            store.close()

            store = Store(state)  # opens again without counting again
            self.assertEqual(store.totals("g")["big_in"], 115)
            store.close()


if __name__ == "__main__":
    unittest.main()
