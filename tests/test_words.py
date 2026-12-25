"""Word models: the first small model of a group, made and used without frugl."""
import contextlib
import io
import json
import math
import os
import random
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from promptjit import prompts
from promptjit.__main__ import build
from promptjit.forecast import Words
from promptjit.guard import Guard
from promptjit.local import LocalError
from promptjit.proxy import Entry, Proxy, Settings
from promptjit.store import Store
from promptjit.train import TrainError
from promptjit.words import CUTS, FILE, LOST, PROVES, WordModel, WordTrainer, cut_of, lines, pairs_of, rare_of, wait_for_rare
from . import test_proxy
from .measure_orders import Run
from .test_proxy import EMAIL, HERE, KEY, SYSTEM, ProxyTest

KINDS = ("refund", "card", "transfer")


def chat(text, answer):
    return [dict(role="system", content=SYSTEM), dict(role="user", content=text), dict(role="assistant", content=answer)]


class Labels(unittest.TestCase):
    def test_free_text_json_and_a_single_answer_get_no_word_model(self):
        for name, answer in (("free text", lambda i: f"Dear customer {i}, your card is on its way."), ("JSON", lambda i: '{"kind": "refund"}'),
                             ("several lines", lambda i: f"{KINDS[i % 3]}\nbecause"), ("one answer", lambda i: "refund"),
                             ("long", lambda i: KINDS[i % 3] * 20), ("labels and some text", lambda i: KINDS[i % 3] if i % 10 else f"I cannot say {i}"),
                             ("numbers", lambda i: str(i))):
            with self.subTest(name), self.assertRaisesRegex(TrainError, "no labels"):
                pairs_of([chat(f"text {i}", answer(i)) for i in range(300)])

    def test_too_few_answers_for_many_labels_say_how_many_are_needed(self):
        some = [chat(f"text {i}", f"label {chr(97 + i % 26)}{chr(97 + i % 3)}") for i in range(780)]  # 78 labels, ten times each
        self.assertEqual(len(pairs_of(some)), 780)
        with self.assertRaisesRegex(TrainError, "gave 78 different labels .* It had 500 to learn from and needs about 780$"):
            pairs_of(some[:500])

    def test_the_spellings_of_a_label_are_one(self):
        found = pairs_of([chat(f"text {i}", ("Refund", "refund.", "Refund", "card")[i % 4]) for i in range(300)] + [chat("odd", "a\nb")])
        self.assertEqual((len(found), {answer for _, answer in found}, found[1]), (300, {"Refund", "card"}, ("text 1", "Refund")))


class Model(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        rng = random.Random(0)
        self.pairs = [(f"{KINDS[i % 3]} {rng.choice(('today', 'now', 'é'))} {i}", KINDS[i % 3]) for i in range(300)]

    def read(self, folder):
        model = WordModel(folder)
        model._read()
        return model

    def test_the_file_is_json_and_gives_the_same_answers(self):
        words = Words(self.pairs)
        with open(os.path.join(self.folder, FILE), "w") as f:
            f.write("\n".join(lines(words)) + "\n")
        with open(os.path.join(self.folder, FILE)) as f:
            self.assertEqual(json.loads(f.readline())[0], sorted(KINDS))
        model = self.read(self.folder)
        for text in ("refund now", "my card", "é", "nothing known"):
            answer, doubt, usage = model.ask(dict(messages=chat(text, "")[:2]))
            self.assertEqual(answer, words.answer(text)[0])
            self.assertAlmostEqual(doubt, words.answer(text)[1], 3)
            self.assertEqual(usage["total_tokens"], usage["prompt_tokens"] + usage["completion_tokens"])

    def test_a_broken_file_gives_no_answer(self):
        with open(os.path.join(self.folder, FILE), "w") as f:
            f.write('[["a", "b"], [0, 0]]\n["word", 1.0, [0.')
        model = self.read(self.folder)
        self.assertIsNone(model.port)
        with self.assertRaisesRegex(LocalError, "cannot be read"):
            model.ask(dict(messages=chat("a", "")[:2]))

    def test_the_trainer_hides_the_key_and_names_a_failure(self):
        chats = [chat(*pair) for pair in self.pairs]
        with mock.patch.dict(os.environ, BIG_KEY=KEY):
            trainer = WordTrainer(self.folder, ["BIG_KEY"])
        self.assertNotIn(KEY, trainer.env.values())
        made = trainer.train(chats, "sorting-v1", lambda **now: None)
        self.assertEqual((made["examples"], made["left_out"], os.listdir(made["folder"])), (300, 0, [FILE]))
        self.assertEqual(os.stat(os.path.join(made["folder"], FILE)).st_mode & 0o777, 0o600)
        self.assertEqual(self.read(made["folder"]).ask(dict(messages=chat("a card", "")[:2]))[0], "card")
        with open(os.path.join(made["folder"], FILE)) as f:
            self.assertEqual(len(json.loads(next(f))), 2)  # nothing about rare answers, so version 0.4.0 can read it too
        with mock.patch("sys.executable", "/usr/bin/false"), self.assertRaisesRegex(TrainError, "exit code 1"):
            trainer.train(chats, "sorting-v2", lambda **now: None)
        trainer.stop()
        with self.assertRaisesRegex(TrainError, "promptjit stopped"):
            trainer.train(chats, "sorting-v2", lambda **now: None)
        self.assertEqual(len(os.listdir(trainer.models)), 1)


class Rare(unittest.TestCase):
    """An answer that comes seldom. The word model looks right without it."""

    def pairs(self, rare, calls=600):
        """Every third rare message has only words of the common one."""
        rng = random.Random(1)
        words = [f"w{i}" for i in range(40)]
        return [(" ".join(rng.sample(words, 6)) + (" stolen" if i < rare and i % 3 else ""), "fraud" if i < rare else "ok")
                for i in rng.sample(range(calls), calls)]

    def model(self, pairs):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        with open(os.path.join(folder.name, FILE), "w") as f:
            f.write("\n".join(lines(Words(pairs), rare_of(pairs))) + "\n")
        model = WordModel(folder.name)
        model._read()
        return model

    def test_it_finds_the_rare_answers_and_how_many_it_misses(self):
        rare = rare_of(self.pairs(60))
        self.assertEqual((list(rare), rare["fraud"][0]), (["fraud"], 60))
        self.assertGreaterEqual(rare["fraud"][1], 20)
        self.assertEqual(rare_of([(f"a {i}", KINDS[i % 3]) for i in range(300)]), {})

    def test_the_cut_lets_no_more_through_than_it_promises(self):
        missed = [(0.1, i / 100) for i in range(1, 21)]
        for came in (PROVES, 79, 100, 200):
            cut, guessed = cut_of(came, 0.01, missed, 1)
            self.assertFalse(guessed)
            self.assertLessEqual(sum(chance < cut for _, chance in missed), LOST * (came + 1))
        self.assertEqual(cut_of(PROVES, 0.01, missed, 0.05), (math.inf, False))  # the big model gets those anyway
        self.assertEqual(cut_of(PROVES - 1, 0.01, [], 1)[1], True)  # too few to promise anything, so a guess counts too

    def test_a_common_guess_that_could_be_a_rare_one_is_named(self):
        pairs, asked = self.pairs(60), 0
        model = self.model(pairs)
        model.protect(1)
        self.assertTrue(os.path.isfile(os.path.join(model.model, CUTS)))
        for text, right in random.Random(2).sample(pairs, 300):
            request = dict(messages=[dict(role="user", content=text)])
            if right == "fraud" and model.ask(request)[0] == "ok":
                asked += 1
                self.assertTrue(model.could_be_rare(request), text)
        self.assertGreater(asked, 3)

    def test_after_a_restart_the_cuts_hold_only_up_to_their_threshold(self):
        model, request = self.model([(f"card w{i}", "ok") for i in range(300)]), dict(messages=[dict(role="user", content="card w1")])
        doubt = model.ask(request)[1]
        for threshold, stays in ((doubt, False), (doubt - 0.001, True)):
            model.protect(threshold)
            again = WordModel(model.model)
            again._read()
            self.assertEqual(again.could_be_rare(request), stays)

    def test_a_model_that_knows_nothing_of_rare_answers_gives_none(self):
        model, request = self.model(self.pairs(60)), dict(messages=[dict(role="user", content="w1 w2")])
        model.words.rare = None  # as a training without keep_rare makes it
        self.assertTrue(model.could_be_rare(request))
        self.assertEqual(model.rare_says(), [])

    def test_the_sentence_says_what_it_does(self):
        model = self.model(self.pairs(60))
        seen, missed = model.words.rare["fraud"][:2]
        self.assertEqual(model.rare_says(), [f"fraud: {seen} seen, {missed} missed, so calls that look like one stay with the big AI. A few can still slip through."])
        self.assertIn("too few to promise", self.model(self.pairs(20)).rare_says()[0])

    def test_a_training_waits_for_enough_rare_ones_but_not_for_ever(self):
        def chats(calls):
            return [chat(text, answer) for text, answer in self.pairs(20, calls)]
        with self.assertRaisesRegex(TrainError, f"fraud came 20 times so far. A tiny AI waits for {PROVES}"):
            wait_for_rare(chats(600))
        wait_for_rare(chats(1000))


class WhenToTrain(unittest.TestCase):
    def entry(self, phase="waiting", **words):
        entry = Entry(Settings("all", "", 0.05, Guard(), None, None), SYSTEM, 0, None)
        entry.group.phase, entry.local = phase, mock.Mock(spec=WordModel)
        entry.word_training.update(words)
        return entry

    def test_the_next_word_model_waits_for_new_messages(self):
        entry = self.entry()
        self.assertEqual(entry.train_at(2000, 500, words=True), 300)
        entry.word_training.update(state="refused", messages=300)  # on the held-out messages
        self.assertEqual(entry.train_at(2000, 500, words=True), 600)
        entry.word_training.update(state="swapped in", messages=600)
        entry.before_wait, entry.group.proof = 1500, dict(calls=150)
        self.assertEqual(entry.train_at(2000, 500, words=True), 2000)  # its model served and was moved back
        entry.word_training.update(state="refused", messages=2000)  # and the one after it was refused
        self.assertEqual(entry.train_at(2000, 500, words=True), 4000)

    def test_a_word_model_that_serves_holds_up_no_training_with_frugl(self):
        entry = self.entry("live", state="swapped in", messages=300)
        entry.before_wait, entry.group.proof = 1900, dict(calls=150)
        self.assertEqual(entry.train_at(2000, 500), 2000)
        entry.training.update(state="swapped in", messages=2000)
        self.assertEqual(entry.train_at(2000, 500), 4000)

    def test_a_word_model_comes_before_frugl_and_none_replaces_one_that_serves(self):
        store = mock.Mock(groups=dict, imported_groups=dict, imported=lambda group=None: [])
        proxy = Proxy(None, store, [], Settings("all", "", 0.05, Guard(), None, None), None, trainer=mock.Mock(), word_trainer=mock.Mock())

        def queued(phase, answers, **words):
            entry = self.entry(phase, **words)
            entry.answered = set(range(answers))
            with mock.patch.object(proxy, "_queue") as queue:
                proxy._answered("g", entry, "new")
            return [call[1] for call in queue.call_args_list]
        self.assertEqual(queued("waiting", 298), [])
        self.assertEqual(queued("waiting", 299), [dict(words=True, then_frugl=False)])
        self.assertEqual(queued("waiting", 1999), [dict(words=True, then_frugl=True)])
        self.assertEqual(queued("waiting", 5000, state="training"), [])
        self.assertEqual(queued("live", 1998, state="swapped in", messages=300), [])
        self.assertEqual([queued(phase, 1999, state="swapped in", messages=300) for phase in ("shadow", "pending", "live")], [[{}]] * 3)
        proxy.close()


class ManyOldAnswers(unittest.TestCase):
    def test_when_no_threshold_is_strict_enough_the_usual_one_goes_on_trial(self):
        rows = [(f"{KINDS[i % 3]} {ProxyTest.word(self, i)}", KINDS[i % 3]) for i in range(2060)]
        with tempfile.TemporaryDirectory() as folder, mock.patch("promptjit.proxy.SURE_AIM", -1), mock.patch("sys.argv", ["", "config.json"]):
            run = Run(folder, SYSTEM, 1, rows[:2000])
            for row in rows[2000:]:
                run.send(*row)
            self.assertEqual(run.entry.group.phase, "shadow")
            self.assertEqual(run.entry.versions[0]["training"]["held_out"], dict(calls=200, wrong=0))
            run.proxy.close()


class Copy(unittest.TestCase):
    def test_a_copy_of_the_log_serves_the_same_model_and_leaves_its_report_alone(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch("sys.argv", ["", "config.json"]):
            run = Run(folder, SYSTEM, 1, [])
            for i in range(460):
                run.send(f"{KINDS[i % 3]} {ProxyTest.word(self, i)}", KINDS[i % 3])
            report = os.path.join(run.entry.trained, "report.json")
            copy = os.path.join(folder, "copy")
            os.makedirs(os.path.join(copy, "state"))
            with contextlib.closing(sqlite3.connect(os.path.join(folder, "state", "calls.db"))) as a, \
                    contextlib.closing(sqlite3.connect(os.path.join(copy, "state", "calls.db"))) as b:
                a.backup(b)
            second = Run(copy, SYSTEM, 1, [])
            entry, = second.proxy.entries.values()
            self.assertEqual((entry.group.phase, entry.trained), ("live", run.entry.trained))
            for proxy, status in ((second.proxy, "serving"), (run.proxy, "moved back")):
                proxy.rollback(None, "big")
                with open(report) as f:
                    self.assertEqual(json.load(f)["status"], status)
                proxy.close()


def old_id(request, fixed):
    """The id of a group up to version 0.3.9."""
    return prompts._hash(json.dumps([re.sub(r"\d+", "0", fixed), request.get("model"), request.get("response_format")], sort_keys=True))


class Upgrade(unittest.TestCase):
    """A state folder of a version with other group ids."""
    TODAY, TOMORROW = "Today is Thursday, December 24, 2026. Sort.", "Today is Friday, December 25, 2026. Sort."

    def old(self, folder):
        """Marks the log as one of the older version."""
        with contextlib.closing(sqlite3.connect(os.path.join(folder, "state", "calls.db"))) as db:
            db.execute("PRAGMA user_version = 0")

    def test_a_small_model_and_its_answers_go_on(self):
        with tempfile.TemporaryDirectory() as folder, mock.patch("sys.argv", ["", "config.json"]):
            with mock.patch.object(prompts, "group_id", old_id):
                run = Run(folder, self.TODAY, 1, [])
                for i in range(460):
                    run.send(f"{KINDS[i % 3]} {ProxyTest.word(self, i)}", KINDS[i % 3])
                run.proxy.close()
            self.old(folder)
            again = Run(folder, self.TOMORROW, 1, [])
            (name, entry), = again.proxy.entries.items()
            while entry.local.words is None:  # it is read in the background and the big model answers until then
                time.sleep(0.005)
            again.send("card nqqn please", "card")
            self.assertEqual((entry.group.phase, entry.trained, entry.group.calls, again.local), ("live", run.entry.trained, 461, 1))
            self.assertNotEqual(name, *run.proxy.entries)
            again.proxy.close()

    def test_of_a_group_for_each_day_the_one_that_serves_goes_on(self):
        with tempfile.TemporaryDirectory() as folder:
            def request(text):
                return dict(model="m", messages=[dict(role="system", content=text), dict(role="user", content="hi")])
            state, new = os.path.join(folder, "state"), prompts.group_id(request(self.TODAY), self.TODAY)
            store = Store(state)
            for name, text, phase, calls in (("a", self.TODAY, "live", 9), ("b", self.TOMORROW, "waiting", 99), (new, "Today is 0, 0 0, 0. Sort.", "cold", 5)):
                for served in ("big", "imported"):
                    store.call(name, "k", served, "m", 200, json.dumps(request(text)), "x")
                store.save(name, dict(fixed=text, group=dict(phase=phase, calls=calls, model="w")))
            store.close()
            self.old(folder)
            for _ in range(2):  # the second start changes nothing
                store = Store(state)
                self.assertEqual({name: s["group"]["phase"] for name, s in store.groups().items()}, {new: "live", "a": "cold", "b": "waiting"})
                self.assertEqual(sorted(store.db.execute("SELECT grp, served, count(*) FROM calls GROUP BY grp, served")),
                                 sorted([(new, "big", 1), ("a", "big", 1), ("b", "big", 1), (new, "imported", 3)]))
                store.close()


class Expiry(unittest.TestCase):
    """keep_days with a clock of its own."""

    def setUp(self):
        self.now, self.sent, folder = time.time(), 0, tempfile.TemporaryDirectory()
        self.folder = folder.name
        for each in (mock.patch("time.time", lambda: self.now), mock.patch("sys.argv", ["", "config.json"]),
                     mock.patch("tests.measure_orders.build", lambda config, where: build(dict(config, keep_days=4), where))):
            each.start()
            self.addCleanup(each.stop)
        self.run_ = Run(self.folder, SYSTEM, 1, [])
        self.addCleanup(folder.cleanup)
        self.addCleanup(lambda: self.run_.proxy.close())

    def send(self, n, extra=""):
        for _ in range(n):
            self.now += 1
            self.sent += 1
            self.run_.send(f"{KINDS[self.sent % 3]} {ProxyTest.word(self, self.sent)}{extra}", KINDS[self.sent % 3])
        return self.run_.entry

    def models(self):
        return sorted(os.listdir(os.path.join(self.folder, "state", "models")))

    def later(self, days):
        self.now += days * 86400
        self.run_.proxy._forget()

    def test_a_model_goes_when_its_oldest_call_expires_and_the_next_one_lasts(self):
        entry = self.send(460, " oldword")
        self.assertEqual((entry.group.phase, len(self.models())), ("live", 1))
        self.later(3.9)
        self.assertEqual((entry.group.phase, len(self.models())), ("live", 1))
        self.later(0.2)
        self.assertEqual((entry.group.phase, entry.trained, entry.local, self.models()), ("waiting", None, None, []))
        self.assertEqual((entry.versions[0]["status"], entry.group.moves[-1][2]), ("deleted", "it learned from a call older than keep_days"))
        self.assertEqual(entry.word_training, dict(state="collecting"))
        with open(os.path.join(self.folder, "state", "calls.db"), "rb") as f:
            self.assertNotIn(b"oldword", f.read())
        local = self.run_.local
        self.assertEqual(self.send(299).group.phase, "waiting")
        self.assertEqual(self.run_.local, local)  # the big model answered all of them
        self.later(1.9)
        self.assertEqual(self.send(160).group.phase, "live")
        self.later(1.9)
        self.assertEqual(entry.group.phase, "live")

    def test_a_refusal_counts_no_messages_that_expired(self):
        entry = self.send(200)
        entry.word_training.update(state="refused", messages=600, ended=self.now)
        self.later(1.9)
        self.assertEqual(entry.train_at(2000, 500, words=True), 1200)
        self.later(0.2)
        self.assertEqual(entry.train_at(2000, 500, words=True), 300)

    def test_a_moved_state_folder_keeps_its_model_until_its_calls_expire(self):
        self.send(460)
        model, = self.models()
        os.utime(os.path.join(self.folder, "state", "models", model), (self.now, self.now))
        self.run_.proxy.close()
        moved = os.path.join(self.folder, "moved")
        os.mkdir(moved)
        os.rename(os.path.join(self.folder, "state"), os.path.join(moved, "state"))
        self.folder = moved
        self.now += 2.5 * 86400
        self.run_ = Run(moved, SYSTEM, 1, [])
        self.assertEqual(self.models(), [model])
        self.later(2)
        self.assertEqual(self.models(), [])

    def test_a_model_that_no_version_names_goes_too_and_a_failed_training_stays_so(self):
        entry = self.send(460)
        models = os.path.join(self.folder, "state", "models")
        kept = [os.path.join(models, "mybank")]
        lost = [os.path.join(models, "sorting-v9-20261201-101010" + end) for end in ("", ".part")]
        for path in kept + lost:
            os.makedirs(path)
            os.utime(path, (self.now, self.now))
        os.symlink("nowhere", os.path.join(models, "sorting-v8-20261201-101010"))
        entry.training = dict(state="failed", error="no compiler")
        self.later(1.9)
        self.assertEqual(len(self.models()), 5)
        self.later(0.2)
        self.assertEqual((len(self.models()), entry.group.phase), (3, "live"))
        self.later(2)
        self.assertEqual((self.models(), entry.training["error"]), (["mybank", "sorting-v8-20261201-101010"], "no compiler"))
        with open(os.path.join(self.folder, "state", "audit.jsonl")) as f:
            line = json.loads(f.readlines()[-1])
        self.assertEqual((line["version"], line["phase"], line["reason"]), (1, "waiting", "it learned from a call older than keep_days"))
        with self.assertRaisesRegex(ValueError, "the folder of version 1 is gone"):
            self.run_.proxy.rollback(None, 1)

    def test_the_base_model_of_the_config_does_not_expire(self):
        self.send(460)
        models = os.path.join(self.folder, "state", "models")
        lost = os.path.join(models, "sorting-v9-20261201-101010")
        for path in (os.path.join(models, self.models()[0]), lost):
            with self.subTest(path):
                os.makedirs(path, exist_ok=True)
                os.utime(path, (self.now, self.now))
                self.run_.proxy.close()
                with mock.patch("tests.measure_orders.build", lambda config, where: build(dict(config, keep_days=4), where, base=os.path.realpath(path))):
                    self.run_ = Run(self.folder, SYSTEM, 1, [])
                self.later(5)
                self.assertEqual(self.models(), [os.path.basename(path)])

    def test_a_folder_that_cannot_be_deleted_is_named_each_day_until_it_is_gone(self):
        self.send(460)
        folder = os.path.join(self.folder, "state", "models", self.models()[0])
        for days in (4.1, 1):
            with mock.patch("os.rmdir", side_effect=PermissionError(13, "Permission denied")), mock.patch("sys.stdout", io.StringIO()) as out:
                self.later(days)
            line, = (line for line in out.getvalue().splitlines() if "cannot be deleted" in line)
            self.assertIn(f"the model in {folder} has expired but cannot be deleted. Delete this folder yourself: Permission denied", line)
        with mock.patch("sys.stdout", io.StringIO()) as out:
            self.later(1)
        self.assertEqual((self.models(), "deleted" in out.getvalue()), ([], False))

    def test_a_training_leaves_out_the_calls_that_expire_first(self):
        self.send(200)
        self.later(2.1)
        entry = self.send(299)
        self.assertEqual((entry.group.phase, len(entry.answered)), ("waiting", 299))
        self.send(1)
        self.assertGreater(entry.versions[0]["training"]["oldest_call"], self.now - 2 * 86400)

    def test_a_start_does_the_same_also_for_a_model_that_does_not_say_how_old_its_calls_are(self):
        entry = self.send(460)
        del entry.versions[0]["training"]["oldest_call"]
        with self.run_.proxy.lock:
            self.run_.proxy._save(next(iter(self.run_.proxy.entries)), entry)
        self.run_.proxy.close()
        self.now += 4.1 * 86400
        self.run_ = Run(self.folder, SYSTEM, 1, [])
        self.assertEqual(([e.group.phase for e in self.run_.proxy.entries.values()], self.models()), (["waiting"], []))
        self.assertEqual(self.send(301).versions[-1]["version"], 2)


class Sorting(ProxyTest):
    """A proxy with a word model. The big model answers with the first word of a message, which is one of KINDS here."""

    def start(self, train=None, **more):
        self.model = self.folder.name  # no model folder from the config
        settings = dict(groups=[dict(name="sorting", match="Sort the")], frugl="no-frugl-here", train=train or {})
        super().start(**dict(settings, **more))

    def message(self, i):
        return f"{KINDS[i % 3]} {self.word(i)}"

    def send(self, start, stop, message=None):
        """Sends the messages and returns how many the small model answered. Each trial call is compared before the next one."""
        small = 0
        for i in range(start, stop):
            groups = self.status()["groups"]
            progress = groups and (groups[0]["shadow_progress"] or {}).get("calls")
            text, local = self.answer((message or self.message)(i))
            self.assertEqual(text, (message or self.message)(i).split()[0])
            small += local
            if groups and progress is not None:
                self.wait(lambda: (g := self.group())["phase"] != "shadow" or g["shadow_progress"]["calls"] > progress)
        return small

    def ends(self, state="swapped in"):
        self.wait(lambda: self.group()["training"]["state"] in ("swapped in", "refused", "failed"), 30)
        self.assertEqual(self.group()["training"]["state"], state, self.group()["training"])

    def serve(self, **more):
        """Starts promptjit and sends calls until a word model serves."""
        self.start(**more)
        self.send(0, 300)
        self.ends()
        self.send(300, 450)


class WithoutFrugl(Sorting):
    def test_it_trains_and_serves_without_frugl(self):
        self.start()
        self.send(0, 299)
        training = self.group()["training"]
        self.assertEqual((training["state"], training["kind"], training["answers"], training["need"]), ("collecting", "words", 299, 300))
        self.send(299, 300, lambda i: f"refund for {EMAIL} please")
        self.ends()
        group = self.group()
        self.assertEqual((group["phase"], group["model_kind"], group["training"]["held_out"]), ("shadow", "words", dict(calls=150, wrong=0)))
        self.assertEqual(self.send(0, 300), 0)  # known from the training or the held-out calls, so they prove nothing
        self.assertEqual(self.group()["shadow_progress"]["separate"], 1)  # 299, which the first round left out
        self.send(300, 449)
        self.assertEqual((self.group()["phase"], self.group()["takeover_proof"]["separate"]), ("live", 150))
        self.assertGreater(self.send(500, 530), 25)

        with open(os.path.join(group["model"], FILE)) as f:
            text = f.read()
        self.assertIn("refund", text)
        self.assertNotIn("example", text)
        with open(os.path.join(group["model"], "report.md")) as f:
            self.assertIn("a word model that promptjit made", f.read())
        self.stop()
        self.start()
        self.assertGreater(self.send(530, 560), 25)
        self.assertIn("version 1: serving", self.cli("models").stdout)

        self.stop()
        with open(os.path.join(group["model"], FILE), "w") as f:
            f.write("[")
        self.start(wait=False)
        self.assertEqual([self.answer(self.message(i)) for i in range(3)], [(kind, False) for kind in KINDS])
        self.assertIn("cannot be read", self.status()["local_servers"][group["model"]]["last_line"])
        self.stop()
        deleted = subprocess.run([sys.executable, "-m", "promptjit", os.path.join(self.folder.name, "config.json"), "delete", "--group", "sorting"],
                                 cwd=os.path.dirname(HERE), capture_output=True, text=True).stdout
        self.assertIn("1 trained model", deleted)
        self.assertFalse(os.path.exists(group["model"]))

    def test_without_train_a_model_that_serves_goes_on_and_the_start_says_how_to_stop_it(self):
        self.serve()
        self.stop()
        ProxyTest.start(self, groups=[dict(name="sorting", match="Sort the")])
        note = self.process.stdout.readline()
        group = self.group()["id"]
        self.assertIn('still answers calls of "sorting"', note)
        self.assertTrue(note.endswith(f"config.json rollback {group} --to big\n"), note)
        self.assertGreater(self.send(500, 530), 25)
        self.assertIn("the big model answers all calls", self.cli("rollback", group, "--to", "big").stdout)
        self.assertEqual(self.send(530, 560), 0)

    def test_without_train_a_paused_model_stays_paused_and_the_start_says_how_to_use_it(self):
        self.serve()
        i = self.pause()
        self.stop()
        ProxyTest.start(self, groups=[dict(name="sorting", match="Sort the")])
        note = self.process.stdout.readline()
        group = self.group()["id"]
        self.assertIn('the small model for "sorting" is paused and stays so', note)
        self.assertTrue(note.endswith(f"config.json rollback {group} --to 1\n"), note)
        checks = lambda: test_proxy.Privacy.logged(self, "SELECT count(*) FROM checks")
        compared = checks()
        self.assertEqual([self.answer(self.message(n))[1] for n in range(i, i + 200)], [False] * 200)  # none is compared, so send() would wait
        self.assertEqual(self.group()["phase"], "shadow")
        self.assertEqual(checks(), compared)  # the small model is not even asked
        self.assertEqual(self.cli("rollback", group, "--to", "1").returncode, 0)
        self.assertGreater(self.send(500, 530), 25)

    def test_with_train_a_pause_goes_on_after_a_restart(self):
        self.serve()
        i = self.pause()
        self.stop()
        self.start(wait=False)
        self.send(i, i + 180)
        self.assertEqual(self.group()["phase"], "live")

    def pause(self):
        """Sends unsure calls until the small model is paused. Returns the number of the next message."""
        i = 1000
        while self.group()["phase"] == "live":
            self.assertLess(i, 1100)
            self.send(i, i + 1, lambda i: f"visa {self.word(i)}")
            i += 1
        self.assertEqual(self.group()["phase"], "shadow")
        return i

    def test_a_new_topic_goes_back_and_a_new_model_learns_it(self):
        self.serve(train=dict(again_after=250))
        first = self.group()["model"]
        i = self.pause()
        self.assertIn("paused: too many unsure calls", self.group()["moves"][-1]["reason"])
        self.assertEqual(self.send(i, i + 150, lambda i: f"visa {self.word(i)}"), 0)  # compared with the big model
        i += 150
        self.assertEqual(self.group()["moves"][-1]["reason"], "moved back: too many unsure calls")
        training = self.group()["training"]
        self.assertIn(training["need"] - training["answers"], range(98, 101))  # the messages of the pause count
        self.send(i, i + 110, lambda i: f"visa {self.word(i)}")
        self.wait(lambda: self.group()["model"] != first, 30)
        self.wait(self.small_runs)
        self.send(2000, 2400, lambda i: f"{(*KINDS, 'visa')[i % 4]} {self.word(i)}")
        self.assertEqual(self.group()["phase"], "live")
        self.assertTrue(self.answer(f"visa {self.word(3000)}")[1])

    def test_a_few_unsure_calls_pause_and_the_same_model_goes_on(self):
        self.serve()
        before, versions = self.group(), self.cli("models").stdout
        self.pause()
        self.assertEqual((self.group()["phase"], self.group()["moves"][-1]["reason"][:7]), ("shadow", "paused:"))
        self.assertEqual(self.send(2000, 2100), 0)  # the big model answers while they are compared
        self.send(2100, 2180)
        after = self.group()
        self.assertEqual((after["phase"], after["model"], after["training"]["state"]), ("live", before["model"], before["training"]["state"]))
        self.assertEqual(self.cli("models").stdout.count("version"), versions.count("version"))
        self.assertGreater(self.send(2200, 2230), 25)

    def test_a_pause_that_a_person_ends_is_a_move_back_by_hand(self):
        self.serve()
        self.pause()
        self.assertEqual(self.cli("rollback", self.group()["id"], "--to", "big").returncode, 0)
        self.assertEqual((self.group()["phase"], self.group()["moves"][-1]["reason"]), ("waiting", "moved back to the big model by hand"))
        self.assertEqual(self.send(2000, 2020), 0)

    def test_free_text_is_refused_and_the_big_model_goes_on(self):
        self.start()
        self.send(0, 301, self.word)  # each answer is another one
        self.ends("refused")
        group = self.group()
        self.assertEqual((group["phase"], group["model"], group["training"]["need"]), ("waiting", None, 600))
        self.assertIn("no labels", group["training"]["error"])
        self.assertEqual(json.loads(self.http("GET", "/models")[2])["groups"][0]["versions"], [])

    def test_a_word_model_waits_for_approval(self):
        self.serve(args=["--approve", "manual"])
        self.assertEqual((self.group()["phase"], self.send(450, 460)), ("pending", 0))
        self.assertEqual(self.cli("approve").returncode, 0)
        self.assertGreater(self.send(460, 480), 15)

    def kept(self):
        """{path: bytes} of every file that promptjit wrote."""
        found = {}
        for root, _, names in os.walk(os.path.join(self.folder.name, "state")):
            for path in (os.path.join(root, name) for name in names):
                with open(path, "rb") as f:
                    found[path] = f.read()
        return found

    def test_a_model_that_learned_from_a_deleted_person_goes_and_a_new_one_learns(self):
        name = lambda i: f"{self.message(i)}{' for zoe quill' if i in (3, 6, 9) else ''}"
        self.start()
        self.send(0, 310, name)
        self.ends()
        self.send(310, 460)
        self.assertEqual(self.group()["phase"], "live")
        self.stop()
        self.assertIn(b"zoe", b"".join(self.kept().values()))
        self.assertIn("Removed the text of 3 calls and 1 tiny AI.", self.cli("delete", "--person", "Zoe Quill", "--yes").stdout)
        for path, data in self.kept().items():
            self.assertNotIn(b"zoe", data.lower(), path)
        self.start()
        self.assertEqual((self.group()["phase"], self.group()["model"]), ("waiting", None))
        self.assertEqual(self.send(460, 461), 0)  # the big model answers and enough messages are left
        self.ends()
        self.send(461, 615)
        self.assertEqual((self.group()["phase"], self.group()["version"]), ("live", 2))
        self.assertIn("no earlier version served", self.cli("rollback").stderr)  # version 1 is deleted
        self.stop()
        for path, data in self.kept().items():
            self.assertNotIn(b"zoe", data.lower(), path)

    def import_old(self, answer):
        """2,000 old calls of the app with these answers."""
        self.start()
        self.stop()
        path = os.path.join(self.folder.name, "old.jsonl")
        with open(path, "w") as f:
            for i in range(5000, 7000):
                f.write(json.dumps(dict(model="auto", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=self.message(i)),
                                                                dict(role="assistant", content=answer(i))])) + "\n")
        self.assertIn("Imported 2,000 answers into 1 prompt.", self.cli("import", path).stdout)
        self.start()

    def test_many_old_answers_give_a_first_move_after_a_trial_on_new_calls(self):
        self.import_old(lambda i: KINDS[i % 3])
        self.assertEqual(self.send(0, 6), 0)  # it is hot now and learns
        self.ends()
        self.assertEqual(self.group()["training"]["held_out"], dict(calls=200, wrong=0))
        self.assertEqual(self.send(5000, 5020), 0)  # old messages prove nothing
        self.assertEqual((self.group()["phase"], self.group()["shadow_progress"]["separate"]), ("shadow", 0))
        self.assertEqual(self.send(6, 155), 0)
        self.assertEqual(self.group()["phase"], "shadow")
        self.send(155, 156)
        self.assertEqual((self.group()["phase"], self.group()["takeover_proof"]["separate"]), ("live", 150))
        self.assertGreater(self.send(200, 230), 25)

    def test_old_answers_that_do_not_follow_the_text_give_no_move(self):
        rng = random.Random(1)
        self.import_old(lambda i: rng.choice(KINDS))
        self.send(0, 6)
        self.ends("refused")
        self.assertEqual((self.group()["phase"], self.send(6, 60)), ("waiting", 0))

    def test_own_records_alone_train_it(self):
        self.start(train=dict(learn_from="own"))
        self.send(0, 6)
        self.stop()
        path = os.path.join(self.folder.name, "records.csv")
        with open(path, "w") as f:
            f.write("text,label\n" + "".join(f"{self.message(i)},{'fee' if i % 3 == 0 else KINDS[i % 3]}\n" for i in range(1000, 1310)))
        done = subprocess.run([sys.executable, "-m", "promptjit", os.path.join(self.folder.name, "config.json"), "import", path, "--question", "text",
                               "--answer", "label"], cwd=os.path.dirname(HERE), capture_output=True, text=True)
        self.assertIn("once it has 300 separate messages", done.stdout, done.stderr)
        self.start(train=dict(learn_from="own"))
        self.answer(self.message(6))
        self.ends()
        with open(os.path.join(self.group()["model"], FILE)) as f:
            self.assertEqual(json.loads(f.readline())[0], ["card", "fee", "transfer"])


class KeepRare(unittest.TestCase):
    """keep_rare through the whole proxy. One of twelve messages is a fraud and some of them hardly show it."""

    def run_with(self, keep_rare):
        rng, folder = random.Random(5), tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        run = Run(folder.name, SYSTEM, 1, [])
        self.addCleanup(run.proxy.close)
        run.proxy.default.keep_rare = keep_rare
        common, odd, lost = [f"w{chr(97 + i)}{chr(97 + j)}" for i in range(9) for j in range(9)], ["stolen", "gone", "strange", "denied"], 0
        for i in range(2500):
            fraud = i % 12 == 0
            words = rng.sample(common, 7) + (rng.sample(odd, 1 + (rng.random() < 0.6)) if fraud or rng.random() < 0.03 else [])
            run.send(" ".join(words), "fraud" if fraud else "ok")
            lost += fraud and run.big.local and run.big.differs
        return run, lost

    def test_fewer_rare_ones_are_lost_and_the_status_and_the_report_say_so(self):
        (plain, lost), (kept, kept_lost) = self.run_with(False), self.run_with(True)
        self.assertGreater(lost, 5)
        self.assertLessEqual(kept_lost, lost / 3)
        self.assertGreater(kept.local, 0.5 * plain.local)
        group = kept.proxy.status()["groups"][0]
        self.assertRegex(group["rare"][0], r"^fraud: \d+ seen, \d+ missed.*stay with the big AI")
        with open(os.path.join(group["model"], "report.md")) as f:
            self.assertIn("stay with the big AI", f.read())
        self.assertEqual(plain.proxy.status()["groups"][0]["rare"], [])

    def test_only_a_word_model_that_can_tell_answers(self):
        settings = Settings("all", "", 0.05, Guard({"allowed": ["ok"]}), "m", None, keep_rare=True)
        frugl = mock.Mock(ask=lambda request, within: ("ok", 0.0, {}))
        request = dict(messages=[dict(role="user", content="hello")])
        self.assertEqual(Proxy._ask_small(settings, frugl, request, [])[1], math.inf)
        settings.keep_rare = False
        self.assertEqual(Proxy._ask_small(settings, frugl, request, [])[1], 0.0)

    def test_a_model_folder_in_the_group_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            config = dict(state_dir="state", frugl=sys.executable, big_model=dict(base_url="http://127.0.0.1:9/v1", model="big", key_env=None),
                          groups=[dict(match="x", keep_rare=True, model=".")])
            with self.assertRaisesRegex(ValueError, "keep_rare works only with the word models"):
                build(config, folder)


class ThenFrugl(Sorting):
    """The same with a base model in the config."""

    def test_frugl_takes_over_from_a_word_model(self):
        settings = test_proxy.Training.settings(self, None, 470)
        super().start(**dict(settings, frugl=os.path.join(HERE, "fake_frugl.py")))
        self.send(0, 300)
        self.wait(lambda: self.group()["model_kind"] == "words", 30)
        self.send(300, 450)
        group = self.group()
        self.assertEqual((group["phase"], group["training"]["kind"], group["training"]["state"]), ("live", "frugl", "collecting"))
        i = 450
        while self.group()["training"]["state"] == "collecting":  # only checks and unsure calls count while the word model serves
            self.send(i, i + 1)
            i += 1
        self.wait(lambda: self.group()["model_kind"] == "frugl", 30)
        self.wait(self.small_runs)
        self.send(i, i + 150)
        self.assertEqual((self.group()["phase"], self.group()["version"]), ("live", 2))
        self.assertTrue(self.answer(self.message(8000))[1])

        self.assertIn("version 1 serves now", self.cli("rollback").stdout)
        self.wait(self.small_runs)
        self.send(5000, 5060)
        self.assertEqual((self.group()["model_kind"], self.group()["phase"]), ("words", "live"))  # what the user chose stays


if __name__ == "__main__":
    unittest.main()
