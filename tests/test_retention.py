"""Removing old text and whole groups from the log, and the delete command."""
import contextlib
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from promptjit.audit import verify
from promptjit.engine import Group
from promptjit.store import Store
from promptjit.versions import add

HERE = os.path.dirname(os.path.abspath(__file__))
SYSTEM = "Sort the message."
DAY = 24 * 3600


def request(text):
    return json.dumps(dict(model="auto", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text)]))


class Retention(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.state = os.path.join(self.folder.name, "state")
        self.groups, self.config = [dict(name="sorting", match="Sort the")], {}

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

    @unittest.skipUnless(os.path.isdir("/proc/self/fd"), "only Linux names the open files")
    def test_the_log_is_written_anew_inside_its_folder(self):
        store = Store(self.state)
        store.db.executemany("INSERT INTO calls (request) VALUES (?)", [(request("x" * 4000),)] * 5000)
        stop, seen = threading.Event(), set()

        def look():
            while not stop.is_set():
                for name in os.listdir("/proc/self/fd"):
                    with contextlib.suppress(OSError):
                        seen.add(os.readlink("/proc/self/fd/" + name))
        thread = threading.Thread(target=look)
        thread.start()
        store.erase([], {})
        stop.set()
        thread.join()
        store.close()
        made = [path for path in seen if path.endswith("(deleted)")]  # SQLite removes the name of such a file at once
        self.assertTrue(made)
        self.assertEqual([path for path in made if not path.startswith(os.path.realpath(self.state))], [])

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

    def delete(self, *args, answer=""):
        config = os.path.join(self.folder.name, "config.json")
        with open(config, "w") as f:
            json.dump(dict(state_dir="state", groups=self.groups, **self.config), f)
        done = subprocess.run([sys.executable, "-m", "promptjit", config, "delete", *args], cwd=os.path.dirname(HERE),
                              input=answer, capture_output=True, text=True)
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

    # One person

    def everything(self):
        """The bytes of all files in the folder."""
        found = b""
        for root, _, files in os.walk(self.state):
            for name in files:
                with open(os.path.join(root, name), "rb") as f:
                    found += f.read()
        return found

    def state_of(self, group):
        store = Store(self.state)
        try:
            return store.groups()[group]
        finally:
            store.close()

    def learned(self, group, name, **more):
        """Gives a group a word model that was made now and serves."""
        folder = self.model(name)
        with open(os.path.join(folder, "words.jsonl"), "w") as f:
            f.write('[["bill"], [0]]\n["refund", 1, [0]]\n')
        engine = Group(hot_after=0)
        engine.arrive()
        engine.serve("id", 0.1, 0.1, {"bill": 9, "zoe quill": 1, **{str(i): 9 for i in range(100)}}, None, "a test")
        engine.checks = [["zoe ", True], ["0123456789ab", False]]
        versions = []
        add(versions, 1, folder, ["f"], "trained", None, answers={"zoe quill": 1}, live=[0.1, 0.1], status="serving")
        store = Store(self.state)
        store.save(group, dict(dict(fixed=SYSTEM, shapes=['{"Zoe Quill": "number"}', "line"], trained=folder, versions=versions,
                                    training=dict(state="swapped in", messages=300), word_training=None, before_wait=300, group=vars(engine)), **more))
        store.close()
        return folder

    def test_a_person_is_removed_from_every_file(self):
        self.log("g1", "Zoe Quill wants a refund")
        self.log("g1", "ZOE\nquill again")
        self.log("g1", "Zoe Quill from an old log", served="imported")
        self.log("g1", "somebody else")
        store = Store(self.state)
        before = store.totals("g1")
        for request_text, answer in ((request("no name"), '{"name": "Zoe\\u0020Quill"}'), (request('{"name": "Zo\\u0065 Quill"}'), "x")):
            store.call("g1", "0123456789ab", "big", "m", 200, request_text, answer, None, (7, 1, 0))
        checked = store.call("g1", "k", "local", "m", 200, request("no name here"), "x")
        store.check(checked, "x", "Zoe Quill", 0.1, 1)
        store.db.commit()
        store.close()
        folder = self.learned("g1", "sorting-v1-20261201-101010")
        said = self.delete("--person", " zoe  QUILL", "--yes")
        self.assertIn("Found 6 calls in 1 prompt.", said)
        self.assertIn("Removed the text of 6 calls and 1 tiny AI.", said)
        self.assertNotRegex(self.everything().lower(), b"zoe|quill|0123456789ab")
        self.assertIn(b"somebody else", self.everything())
        self.assertFalse(os.path.isdir(folder))
        state = self.state_of("g1")
        self.assertEqual((state["trained"], state["group"]["phase"], state["shapes"], state["before_wait"]), (None, "waiting", ["line"], 0))
        self.assertEqual((state["versions"][0]["status"], state["versions"][0]["answers"]), ("deleted", None))
        store = Store(self.state)
        self.assertEqual(store.totals("g1")["big_calls"], before["big_calls"] + 2)  # the counts stay
        store.close()
        path = os.path.join(self.state, "audit.jsonl")
        self.assertEqual(verify(path)[2], [])
        self.assertIn("Found 0 calls", self.delete("--person", "Zoe Quill", "--yes"))

    def test_a_person_is_removed_only_after_a_yes(self):
        self.log("g1", "Zoe Quill wants a refund")
        folder = self.learned("g1", "sorting-v1-20261201-101010")
        for answer in ("", "n\n", "\n"):
            said = self.delete("--person", "Zoe Quill", answer=answer)
            self.assertIn("Found 1 call in 1 prompt.", said)
            self.assertIn("Nothing was deleted.", said)
        self.assertIn(b"Zoe Quill wants", self.disk())
        self.assertTrue(os.path.isdir(folder))
        self.assertFalse(os.path.exists(os.path.join(self.state, "audit.jsonl")))
        self.assertIn("Removed the text of 1 call", self.delete("--person", "Zoe Quill", answer="y\n"))
        self.assertRegex(self.delete("--person", "  "), "--person needs")
        self.log("g1", "Zoe Quill")
        for short in ("Zo", " zo. ", "l"):
            self.assertIn("needs 3 characters or more", self.delete("--person", short, "--yes"))
        self.assertIn(b"Zoe Quill", self.disk())
        self.assertRegex(self.delete("--person", "x", "--group", "g1"), "delete needs")

    def test_a_model_that_cannot_have_learned_from_the_person_stays(self):
        self.log("g1", "somebody else", 2)
        folder = self.learned("g1", "sorting-v1-20261201-101010")
        store = Store(self.state)
        store.call("g1", "k", "local", "m", 200, request("Zoe Quill"), "a local answer is never learned from")
        store.db.commit()
        store.close()
        self.log("g2", "Zoe Quill")  # a call after the training. log() makes its own state for g2
        self.assertIn("Removed the text of 2 calls and 0 tiny AIs.", self.delete("--person", "Zoe Quill", "--yes"))
        self.assertTrue(os.path.isdir(folder))
        state = self.state_of("g1")
        self.assertEqual((state["trained"], state["group"]["phase"], "zoe quill" in state["group"]["answers"]), (folder, "live", False))

    def test_a_word_list_with_the_person_goes_also_when_the_call_is_gone(self):
        folder = self.learned("g1", "sorting-v1-20261201-101010")
        with open(os.path.join(folder, "words.jsonl"), "a") as f:
            f.write('["zoe quill", 1, [0]]\n')
        self.assertIn("Removed the text of 0 calls and 1 tiny AI.", self.delete("--person", "Zoe Quill", "--yes"))
        self.assertNotIn(b"zoe quill", self.everything())

    def test_a_system_prompt_with_the_person_goes_as_a_whole(self):
        self.log("g1", "one")
        self.prompt("g2", "You write for M\u00fcller.")
        self.prompt("g2", "You write for M\u00fcller.")
        said = self.delete("--person", "mu\u0308ller", "--yes")  # the same letter, written as two
        self.assertIn("1 system prompt holds it too. 2 calls with such a prompt will be deleted", said)
        store = Store(self.state)
        self.assertEqual((set(store.groups()), store.totals("g2")["big_calls"], store.totals("g1")["big_calls"]), ({"g1"}, 0, 1))
        store.close()

    def prompt(self, group, system):
        """One more call of a group with another system prompt."""
        store = Store(self.state)
        store.call(group, "k", "big", "m", 200, json.dumps(dict(messages=[dict(role="system", content=system), dict(role="user", content="x")])), "x")
        store.save(group, dict(fixed=system, trained=None))
        store.close()

    def test_a_number_in_a_system_prompt_takes_no_calls_of_others(self):
        for number in (7001, 7002, 7000):
            self.prompt("g1", f"You help customer {number}.")
        self.assertIn("Removed the text of 1 call", self.delete("--person", "7000", "--yes"))
        self.assertEqual(self.state_of("g1")["fixed"], "You help customer 7002.")
        self.assertNotIn(b"customer 7000", self.everything())
        self.assertIn(b"customer 7001", self.everything())

    def test_text_in_odd_places_is_found(self):
        store = Store(self.state)
        for more in (dict(metadata=dict(role="Zoe Quill")), dict(response_format=dict(role=dict(enum=["Zoe Quill"]))),
                     dict(messages=[dict(role="user", content=[dict(type="text", text="Zoe "), dict(type="text", text="Quill")])])):
            store.call("g1", "k", "big", "claude-zoe-quill", 200, json.dumps(dict(dict(messages=[]), model="Zoe Quill", max_tokens=5, **more)), "x")
        store.save("g1", dict(fixed=SYSTEM, trained=None, group=dict(answers={"zoe quill jr": 4})))
        store.close()
        store = Store(self.state)
        store.call("g1", "k", "big", "m", 200, json.dumps(dict(messages=[], max_tokens=1000, metadata=dict(customer=471123))), "x")
        store.call("g1", "k", "big", "m", 200, json.dumps(dict(messages=[], user=471123)), "x")
        store.close()
        self.assertIn("Found 3 calls", self.delete("--person", "Zoe Quill", "--yes"))
        self.assertIn("Found 0 calls", self.delete("--person", "max", "--yes"))
        self.assertIn("Found 0 calls", self.delete("--person", "1000", "--yes"))
        self.assertIn("Found 2 calls ", self.delete("--person", "471123", "--yes"))
        self.learned("g2", "other-v1-20261201-101010")
        self.delete("--person", "Zoe Quill Jr.", "--yes")
        self.assertNotIn("zoe quill jr", json.dumps(self.state_of("g1")))

    def test_the_words_of_a_longer_name_in_a_word_list_count(self):
        folder = self.learned("g1", "sorting-v1-20261201-101010")
        with open(os.path.join(folder, "words.jsonl"), "a") as f:
            f.write('["ann", 1, [0]]\n["ann quill", 1, [0]]\n["8 8", 1, [0]]\n')
        for name in ("Ann", "Zoe Ann Quill"):
            self.assertIn("1 tiny AI may have learned", self.delete("--person", name))
        for name in ("An Quill", "888", "Ann 88"):
            self.assertNotIn("tiny AI may have learned", self.delete("--person", name))

    def test_a_model_that_the_config_names_is_not_deleted_under_it(self):
        self.log("g1", "Zoe Quill")
        folder = self.learned("g1", "sorting-v1-20261201-101010")
        self.groups = [dict(name="sorting", match="Sort the"), dict(match="Other", model=folder)]
        said = self.delete("--person", "Zoe Quill", "--yes")
        self.assertRegex(said, "Take it out of the config and run this again. Nothing was deleted")
        self.assertIn(b"Zoe Quill", self.everything())
        self.assertTrue(os.path.isdir(folder))
        self.groups, self.config = self.groups[:1], dict(train=dict(base="state/models/sorting-v1-20261201-101010"))
        self.assertRegex(self.delete("--person", "Zoe Quill", "--yes"), "Take it out of the config and run this again. Nothing was deleted")
        self.assertIn(b"Zoe Quill", self.everything())
        self.assertTrue(os.path.isdir(folder))

    def test_a_folder_of_no_known_group_goes_and_that_of_another_group_stays(self):
        self.log("g1", "Zoe Quill")
        lost, other = self.model("before-v1-20261201-101010"), self.learned("g2", "other-v1-20261201-101010", fixed="Other")
        own = self.model("mybank")  # the user put it there and no group has used it yet
        self.assertIn("and 1 tiny AI.", self.delete("--person", "Zoe Quill", "--yes"))
        self.assertEqual([os.path.isdir(path) for path in (lost, other, own)], [False, True, True])
        with open(os.path.join(self.model("before-v2-20261201-101010"), "words.jsonl"), "w") as f:
            f.write('[["bill"], [0]]\n["zoe quill", 1, [0]]\n')
        self.assertIn("Removed the text of 0 calls and 1 tiny AI.", self.delete("--person", "Zoe Quill", "--yes"))

    def test_a_cut_off_list_goes_and_so_does_a_report_with_the_name(self):
        with open(os.path.join(self.model("before-v2-20261201-101010"), "words.jsonl"), "w") as f:
            f.write('[["bill"], [0]]\n["zoe quill", 1, [0]]\n["mo')
        os.makedirs(os.path.join(self.state, "reports"), exist_ok=True)
        report, other = (os.path.join(self.state, "reports", name) for name in ("g7-v1.md", "g8-v1.md"))
        for path, text in ((report, "Sort the mail of Zoe Quill."), (other, "Sort the mail.")):
            with open(path, "w") as f:
                f.write(text)
        Store(self.state).close()
        self.assertIn("and 1 tiny AI.", self.delete("--person", "Zoe Quill", "--yes"))
        self.assertEqual((os.listdir(os.path.join(self.state, "models")), os.path.exists(report), os.path.exists(other)), ([], False, True))

    def test_the_checks_of_deleted_calls_stay_separate_messages(self):
        store = Store(self.state)
        for key in ("0123456789ab", "ba9876543210"):
            store.call("g1", key, "big", "m", 200, request("Zoe Quill"), "x")
        store.save("g1", dict(fixed=SYSTEM, trained=None, group=dict(checks=[["0123456789ab", False], ["ba9876543210", True], ["ba9876543210", False]])))
        store.close()
        self.delete("--person", "Zoe Quill", "--yes")
        first, second, third = (key for key, _ in self.state_of("g1")["group"]["checks"])
        self.assertEqual((first == second, second == third, {first, second} & {"0123456789ab", "ba9876543210"}), (False, True, set()))

    def test_a_model_of_the_user_inside_the_folder_stays(self):
        self.log("g1", "Zoe Quill")
        own = self.model("mybank")
        store = Store(self.state)
        store.save("g1", dict(fixed=SYSTEM, trained=None, versions=[add([], 1, own, ["f"], "config", None)]))
        store.close()
        self.groups = [dict(name="mybank", match="Sort the", model=own)]
        self.assertIn("and 0 tiny AIs.", self.delete("--person", "Zoe Quill", "--yes"))
        self.assertTrue(os.path.isdir(own))

    def test_the_folder_had_another_path_before(self):
        folder = self.learned("g1", "renamed-v1-20261201-101010")
        store = Store(self.state)
        state = store.groups()["g1"]
        state["trained"] = state["versions"][0]["folder"] = "/elsewhere/models/renamed-v1-20261201-101010"
        store.save("g1", state)
        store.close()
        store = Store(self.state)
        store.call("g1", "k", "big", "m", 200, request("Zoe Quill"), "x")
        store.db.execute("UPDATE calls SET time = ?", (time.time() + 5,))
        store.db.commit()
        store.close()
        self.assertNotIn("tiny AI may have", self.delete("--person", "Zoe Quill"))  # the call came after the model
        store = Store(self.state)
        store.db.execute("UPDATE calls SET time = 5")
        store.db.commit()
        store.close()
        self.assertIn("and 1 tiny AI.", self.delete("--person", "Zoe Quill", "--yes"))
        self.assertEqual((os.path.isdir(folder), self.state_of("g1")["trained"], self.state_of("g1")["before_wait"]), (False, None, 0))

    def test_a_locked_log_loses_nothing(self):
        self.log("g1", "Zoe Quill")
        folder = self.learned("g1", "sorting-v1-20261201-101010")
        writer = sqlite3.connect(os.path.join(self.state, "calls.db"))
        writer.execute("BEGIN IMMEDIATE")
        with self.subTest("locked"):
            said = self.delete("--person", "Zoe Quill", "--yes")
            self.assertIn("promptjit: database is locked", said)
            self.assertNotIn("Traceback", said)
        writer.close()
        self.assertTrue(os.path.isdir(folder))
        self.assertIn("and 1 tiny AI.", self.delete("--person", "Zoe Quill", "--yes"))

    def test_a_program_that_reads_the_log_is_named_and_a_second_run_ends_it(self):
        self.log("g1", "Zoe Quill")
        reader = sqlite3.connect(os.path.join(self.state, "calls.db"))
        reader.execute("BEGIN")
        reader.execute("SELECT count(*) FROM calls").fetchone()
        said = self.delete("--person", "Zoe Quill", "--yes")
        reader.close()
        self.assertIn("run the same command again", said)
        self.assertNotIn("Removed", said)
        self.assertIn("Found 0 calls", self.delete("--person", "Zoe Quill", "--yes"))
        self.assertNotIn(b"Zoe Quill", self.everything())

    def test_a_value_that_was_never_stored_is_named(self):
        self.log("g1", "somebody else")
        self.assertIn("puts a placeholder in place", self.delete("--person", "zoe@example.com", "--yes"))


if __name__ == "__main__":
    unittest.main()
