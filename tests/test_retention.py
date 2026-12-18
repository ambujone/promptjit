"""Removing old text and whole groups from the log, and the delete command."""
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

from promptjit.audit import verify
from promptjit.store import Store

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = "Sort the message."
DAY = 24 * 3600


def request(text):
    return json.dumps(dict(model="auto", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)]))


class Retention(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.state = os.path.join(self.folder.name, "state")

    def tearDown(self):
        self.folder.cleanup()

    def log(self, group, text, age_days=0, served="big"):
        """Logs one call `age_days` ago with a check of it."""
        store = Store(self.state)
        call = store.call(group, text[:4], served, "m", 200, request(text), text + " answer", "imported mark" if served == "imported" else "a note",
                          (7, 1, 0), cost=0.01)
        store.check(call, text + " small", text + " big", 0.1, 0)
        store.db.execute("UPDATE calls SET time = time - ? WHERE id = ?", (age_days * DAY, call))
        store.save(group, dict(fixed=SYSTEM, trained=None))
        store.point(group, dict(phase="shadow"))
        store.close()

    def disk(self):
        data = b""
        for name in os.listdir(self.state):
            if os.path.isfile(os.path.join(self.state, name)):
                with open(os.path.join(self.state, name), "rb") as f:
                    data += f.read()
        return data

    def test_forget_removes_the_text_of_old_calls_and_keeps_their_numbers(self):
        self.log("g1", "oldmessage", 10)
        self.log("g1", "oldimported", 10, "imported")
        self.log("g1", "newmessage")
        store = Store(self.state)
        before = store.totals("g1")
        self.assertEqual(store.forget(time.time() - 5 * DAY), 2)
        self.assertEqual(store.forget(time.time() - 5 * DAY), 0)
        self.assertEqual(store.totals("g1"), before)
        self.assertEqual([r for _, r, _ in store.answers("g1")], [request("newmessage")])
        self.assertEqual((list(store.imported()), store.marks()), ([], {"imported mark"}))
        store.close()
        self.assertNotIn(b"oldmessage", self.disk())
        self.assertNotIn(b"oldimported", self.disk())
        self.assertIn(b"newmessage", self.disk())

    def test_delete_removes_whole_groups(self):
        self.log("g1", "firstone")
        self.log("g2", "secondone")
        store = Store(self.state)
        self.assertEqual(store.delete(["g1"]), 1)
        self.assertEqual((set(store.groups()), store.points("g1", 10), store.totals("g1")["big_calls"]), ({"g2"}, [], 0))
        self.assertEqual(store.delete(), 1)
        self.assertEqual(store.groups(), {})
        store.close()
        self.assertNotIn(b"firstone", self.disk())
        self.assertNotIn(b"secondone", self.disk())

    # The command

    def delete(self, *args):
        config = os.path.join(self.folder.name, "config.json")
        with open(config, "w") as f:
            json.dump(dict(state_dir="state", groups=[dict(name="sorting", match="Sort the")]), f)
        done = subprocess.run([sys.executable, "-m", "promptjit", config, "delete", *args], cwd=os.path.dirname(HERE),
                              capture_output=True, text=True)
        return done.stdout + done.stderr

    def model(self, name):
        path = os.path.join(self.state, "models", name)
        os.makedirs(path)
        return path

    def test_the_command_deletes_by_date_group_or_all(self):
        self.log("g1", "oldmessage", 10)
        self.log("g1", "newmessage")
        self.log("g2", "othergroup")
        kept, gone = self.model("other-20261201-101010"), self.model("sorting-20261201-101010")
        os.makedirs(os.path.join(self.state, "training"))
        old = time.strftime("%Y-%m-%d", time.localtime(time.time() - 5 * DAY))
        self.assertIn(f"Removed the text of 1 call from before {old}. Their counts stay.", self.delete("--before", old))
        self.assertNotIn(b"oldmessage", self.disk())
        self.assertIn("no group nothing, give one id or name of: g1, g2", self.delete("--group", "nothing"))

        store = Store(self.state)
        store.save("g2", dict(fixed="Other prompt.", trained=None))
        store.close()
        self.assertIn("Deleted 2 calls of 1 group and 1 trained model.", self.delete("--group", "sorting"))
        self.assertEqual((os.path.isdir(kept), os.path.isdir(gone), os.path.isdir(os.path.join(self.state, "training"))), (True, False, False))
        self.assertNotIn(b"newmessage", self.disk())
        self.assertIn(b"othergroup", self.disk())

        self.assertIn("Deleted 1 call of all groups and 1 trained model.", self.delete("--all"))
        self.assertEqual(os.listdir(os.path.join(self.state, "models")), [])
        self.assertNotIn(b"othergroup", self.disk())

    def test_the_command_deletes_every_version_and_its_report(self):
        self.log("g1", "message")
        self.log("g2", "message")
        own = os.path.join(self.folder.name, "own")  # a model folder from the config, which belongs to the user
        os.makedirs(own)
        gone = [self.model(name) for name in ("sorting-v1-20261201-101010", "sorting-v2-20261202-101010", "sorting-v3-20261203-101010.part",
                                              "renamed-v1-20261130-101010")]
        stay = [own] + [self.model(name) for name in ("sorting-v9-20261201-101010", "sorting-v8-v1-20261201-101010", "other-v1-20261201-101010")]
        reports = os.path.join(self.state, "reports")
        os.makedirs(reports)
        for name in ("g1-v1.json", "g1-v1.md", "g1-v4.md.part", "g2-v1.json"):
            open(os.path.join(reports, name), "w").close()
        store = Store(self.state)
        store.save("g1", dict(fixed=SYSTEM, trained=gone[1], versions=[dict(folder=f) for f in (own, gone[3], gone[0], gone[1])]))
        store.save("g2", dict(fixed="Other prompt.", trained=None, versions=[dict(folder=stay[1])]))
        store.close()
        self.assertIn("Deleted 1 call of 1 group and 4 trained models.", self.delete("--group", "sorting"))
        self.assertEqual(([f for f in gone if os.path.isdir(f)], [f for f in stay if not os.path.isdir(f)]), ([], []))
        self.assertEqual(os.listdir(reports), ["g2-v1.json"])

        self.assertIn("Deleted 1 call of all groups and 3 trained models.", self.delete("--all"))
        self.assertEqual((os.listdir(reports), os.path.isdir(own)), ([], True))
        path = os.path.join(self.state, "audit.jsonl")
        with open(path) as f:
            lines = [json.loads(line) for line in f]
        self.assertEqual([(e["event"], e["groups"], e["before"]) for e in lines], [("delete", ["g1"], None), ("delete", None, None)])
        self.assertEqual(verify(path)[2], [])

    def test_nothing_is_deleted_without_a_line_in_the_audit_log(self):
        self.log("g1", "message")
        model = self.model("sorting-v1-20261201-101010")
        os.mkdir(os.path.join(self.state, "audit.jsonl"))  # so it cannot be written
        self.assertIn("audit.jsonl", self.delete("--all"))
        self.assertTrue(os.path.isdir(model))
        self.assertIn(b"message", self.disk())

    def test_the_command_needs_clear_options_and_a_stopped_promptjit(self):
        self.log("g1", "message")
        for args in ((), ("--all", "--group"), ("--group",), ("--when", "x"), ("--before", "yesterday")):
            self.assertRegex(self.delete(*args), "usage|delete needs|--before needs")
        store = Store(self.state)
        try:
            self.assertIn("another promptjit uses", self.delete("--all"))
            self.assertIn("Stop it first and then delete", self.delete("--all"))
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
