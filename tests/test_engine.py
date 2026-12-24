import json
import math
import os
import random
import tempfile
import unittest

from promptjit.engine import AIM, BURST, CHECK_RATE, FEW, FIRST, PAUSE_CALLS, PICK, PROVED_RATE, SURE_AIM, Group, Tally, too_many, upper_bound
from promptjit.replay import play, read


def shadowing():
    group = Group(0.05, hot_after=0)
    group.new_model("m")
    group.arrive()
    return group


def serving(unsure=0.1):
    group = shadowing()
    group.go_live(0.5, unsure)
    return group


class Always:
    """A random source that always draws the same number."""
    def __init__(self, value):
        self.value = value

    def random(self):
        return self.value


CHECK, SKIP = Always(0.0), Always(0.99)


class Bounds(unittest.TestCase):
    def test_known_values(self):
        self.assertLessEqual(upper_bound(0, 59, 0.05), 0.05)
        self.assertGreater(upper_bound(0, 58, 0.05), 0.05)
        self.assertLessEqual(upper_bound(3, 153, 0.05), 0.05)
        self.assertGreater(upper_bound(3, 152, 0.05), 0.05)
        self.assertEqual(upper_bound(0, 0, 0.05), 1.0)

    def test_copies_are_one_proof(self):
        self.assertGreater(Tally([["a", False]] * 500).bound(), 0.9)

    def test_a_common_wrong_message_cannot_hide(self):
        tally = Tally([["a", True]] * 50 + [[f"m{i}", False] for i in range(50)])
        self.assertEqual((tally.calls, tally.separate, tally.rate), (100, 51, 0.5))

    def test_messages_that_picked_the_threshold_are_no_new_proof(self):
        self.assertEqual(Tally([["a", False], ["b", False]], {"a"}).separate, 1)


class Shadow(unittest.TestCase):
    def test_cold_then_waiting_without_a_model(self):
        group = Group(0.05, hot_after=2)
        self.assertEqual([group.arrive() for _ in range(3)], ["cold", "cold", "waiting"])
        group.new_model("m")
        self.assertEqual(group.arrive(), "shadow")

    def test_the_threshold_is_proven_on_other_calls(self):
        group = shadowing()
        for i in range(150):
            group.shadow(group.epoch, f"a{i}", 0.1, False)
        self.assertEqual((group.phase, group.samples), ("shadow", []))
        for i in range(150):
            group.shadow(group.epoch, f"b{i}", 0.1, False)
        self.assertEqual((group.phase, group.proof["separate"]), ("live", 150))

    def test_a_lower_aim_picks_a_stricter_threshold(self):
        held_out = [(f"a{i}", i / 400, i in (150, 160, 170, 250, 300, 350, 399)) for i in range(400)]
        kept = []
        for aim in (AIM, SURE_AIM):
            group = shadowing()
            group.new_model("m", held_out, aim=aim)
            self.assertEqual((group.phase, group.tests), ("shadow", 0))  # it still has to pass the whole trial
            wrong = [w for _, d, w in held_out if d <= group.threshold]
            self.assertLessEqual(sum(wrong) / len(wrong), 0.05 * aim)
            kept.append(len(wrong))
        self.assertLess(kept[1], kept[0])

    def test_held_out_calls_pick_the_threshold_and_are_no_proof(self):
        held_out = [(f"a{i}", 0.1 if i < 140 else 0.9, i >= 140) for i in range(150)]
        group = serving()
        group.new_model("trained", held_out, ["t1", "t2"])
        self.assertEqual((group.phase, group.threshold, group.report()["shadow_progress"]["step"]), ("shadow", 0.1, "confirm"))
        for i in range(149):
            group.shadow(group.epoch, f"b{i}", 0.1, False)
        for key in [key for key, _, _ in held_out] + ["t1", "t2"]:
            group.shadow(group.epoch, key, 0.1, False)
        self.assertEqual(group.phase, "shadow")
        group.shadow(group.epoch, "b149", 0.1, False)
        self.assertEqual((group.phase, group.proof["separate"]), ("live", 150))

    def test_a_model_that_fails_on_held_out_calls_is_refused(self):
        group = shadowing()
        self.assertIsNone(group.pick([(f"a{i}", 0.1, i % 10 == 0) for i in range(150)]))
        group.new_model("trained", [(f"a{i}", 0.1, i % 10 == 0) for i in range(150)])
        self.assertEqual(group.phase, "waiting")
        self.assertIn("refused", group.moves[-1][2])

    def test_copies_do_not_bring_the_test_closer(self):
        group = shadowing()
        for _ in range(5000):
            group.shadow(group.epoch, "same", 0.1, False)
        self.assertEqual((group.phase, group.threshold, len(group.samples)), ("shadow", None, 3000))

    def test_failed_guards_are_never_sure(self):
        group = shadowing()
        for i in range(150):
            group.shadow(group.epoch, f"a{i}", math.inf, False)
        self.assertEqual(group.phase, "waiting")

    def test_results_of_an_earlier_phase_are_ignored(self):
        group = shadowing()
        group.shadow(group.epoch - 1, "a", 0.1, False)
        self.assertEqual(group.samples, [])


class Live(unittest.TestCase):
    def test_unsure_calls_go_to_the_big_model(self):
        group = serving()
        self.assertEqual(group.live(group.epoch, 0.6, SKIP), "big")
        self.assertEqual(group.live(group.epoch, 0.4, SKIP), "local")
        self.assertEqual(group.live(group.epoch, 0.4, CHECK), "check")

    def paused(self, **more):
        group, calls = serving(**more), 0
        while group.phase == "live":
            calls += 1
            self.assertEqual(group.live(group.epoch, 9, SKIP), "big")
        self.assertEqual((group.phase, group.moves[-1][2].split(":")[0]), ("shadow", "paused"))
        return group, calls

    def compare(self, group, unsure, wrong=0, name="n"):
        """150 new messages after a pause. The first ones are unsure and the last ones are wrong."""
        for i in range(150):
            self.assertEqual((group.phase, group.live(group.epoch, 0.1, SKIP)), ("shadow", "big"))
            group.shadow(group.epoch, f"{name}{i}", 9 if i < unsure else 0.1, i >= 150 - wrong)

    def test_too_many_unsure_calls_pause_at_once_and_unchanged_messages_go_on(self):
        group, calls = self.paused()
        self.assertEqual(calls, 8)
        group.shadow(group.epoch, "a", 0.1, False)
        self.assertEqual(group.report()["shadow_progress"], dict(step="confirm", separate=1, need=150, calls=1))
        group.samples = []
        self.compare(group, unsure=15)
        self.assertEqual((group.phase, group.threshold, group.paused), ("live", 0.5, False))

    def test_after_a_pause_more_unsure_calls_or_wrong_answers_move_back(self):
        for unsure, wrong, reason in ((40, 0, "too many unsure calls"), (15, 7, "wrong too often")):
            group, _ = self.paused()
            self.compare(group, unsure, wrong)
            self.assertEqual(group.phase, "waiting")
            self.assertRegex(group.moves[-1][2], f"^moved back: .*{reason}|^moved back: {reason}")

    def test_a_flood_of_the_same_messages_cannot_keep_it_paused(self):
        for doubt, wrong, phase, reason in ((0.1, 0, "live", "nothing changed"), (9, 0, "waiting", "moved back: too many unsure calls"),
                                            (0.1, 31, "waiting", "moved back: wrong too often")):
            group, _ = self.paused()
            for i in range(PAUSE_CALLS):
                self.assertEqual(group.phase, "shadow")
                group.shadow(group.epoch, f"copy {i % 3}", doubt, i < wrong)
            self.assertEqual(group.phase, phase)
            self.assertIn(reason, group.moves[-1][2])

    def test_a_kept_pause_ends_only_by_hand_or_when_it_may_go_on(self):
        group, _ = self.paused()
        group.keep_paused(True)
        group = Group.load(json.loads(json.dumps(vars(group))))
        group.keep_paused(True)
        for i in range(PAUSE_CALLS):
            group.shadow(group.epoch, f"m{i}", 0.1, False)
        self.assertEqual((group.phase, [m[2].split(":")[0] for m in group.moves[-2:]]), ("shadow", ["paused", "kept paused"]))
        by_hand = Group.load(json.loads(json.dumps(vars(group))))
        by_hand.serve("m", 0.5, 0.1, {}, None, "by hand")
        self.assertEqual((by_hand.phase, by_hand.kept), ("live", False))
        group.keep_paused(False)
        self.compare(group, unsure=15)
        self.assertEqual(group.phase, "live")
        group.keep_paused(True)
        self.assertEqual((group.phase, group.kept), ("live", False))  # there is no pause to keep

    def test_a_slow_change_cannot_raise_the_normal_share(self):
        group, first = self.paused(unsure=0.3)
        for name, unsure, phase in (("a", 60, "live"), ("b", 63, "live"), ("c", 70, "waiting")):
            self.compare(group, unsure, name=name)
            self.assertEqual((group.phase, group.unsure), (phase, 0.3))
            calls = 0
            while group.phase == "live":
                calls += 1
                group.live(group.epoch, 9, SKIP)
            self.assertEqual(calls, first if phase == "live" else 0)  # the alarm comes as fast as after the trial

    def test_the_checks_before_a_pause_still_count_after_it(self):
        group = serving()
        for i in range(4):
            group.check(group.epoch, f"w{i}", True)
        while group.phase == "live":
            group.live(group.epoch, 9, SKIP)
        self.compare(group, unsure=15)
        self.assertEqual(group.phase, "live")
        group.check(group.epoch, "w", True)
        self.assertEqual(group.phase, "waiting")

    def test_a_wrong_check_starts_a_few_more_and_five_move_back(self):
        group = serving()
        group.check(group.epoch, "a", True)
        answers = [group.live(group.epoch, 0.1, SKIP) for _ in range(FEW + 1)]
        self.assertEqual(answers, ["check"] * FEW + ["local"])
        for i in range(4):
            self.assertEqual(group.phase, "live")
            group.check(group.epoch, f"b{i}", True)
        self.assertEqual(group.phase, "waiting")
        self.assertEqual(group.live(group.epoch, 0.1, SKIP), "big")

    def test_two_wrong_checks_close_together_start_a_long_burst(self):
        for between, checks in ((4, BURST), (5, FEW)):
            group = serving()
            group.check(group.epoch, "a", True)
            for i in range(between):
                group.live(group.epoch, 0.1, SKIP)
                group.check(group.epoch, f"b{i}", False)
            group.check(group.epoch, "c", True)
            answers = [group.live(group.epoch, 0.1, SKIP) for _ in range(checks + 1)]
            self.assertEqual(answers, ["check"] * checks + ["local"])

    def test_the_alarm_fits_the_limit(self):
        self.assertEqual([too_many(limit) for limit in (0.01, 0.05, 0.10, 0.20)], [3, 5, 7, 10])
        group = serving()
        group.limit = 0.10
        for i in range(7):
            self.assertEqual(group.phase, "live")
            group.check(group.epoch, f"a{i}", True)
        self.assertIn("7 wrong in the last 20 checks", group.moves[-1][2])

    def test_fewer_checks_once_they_prove_the_error(self):
        between = Always((PROVED_RATE + CHECK_RATE) / 2)
        for wrong, how in ((0, "local"), (4, "check")):  # 4 of 100 are under the limit but do not prove it
            group = serving()
            for i in range(100):
                self.assertEqual(group.live(group.epoch, 0.1, between), "check")
                group.check(group.epoch, f"a{i}", i % 25 == 24 and wrong > 0)
            group.burst = 0
            self.assertEqual((group.phase, group.live(group.epoch, 0.1, between)), ("live", how))

    def test_proved_checks_are_spread_evenly(self):
        group, rng = serving(), random.Random(1)
        group.proved, group.live_calls = True, FIRST
        calls = [group.live(group.epoch, 0.1, rng) for _ in range(20000)]
        at = [i for i, where in enumerate(calls) if where == "check"]
        gaps = [b - a for a, b in zip(at, at[1:])]
        self.assertAlmostEqual(len(at) / len(calls), PROVED_RATE, delta=0.001)
        self.assertEqual((min(gaps), max(gaps)), (17, 50))  # by pure chance some of them are over 100

    def test_calls_that_come_in_a_cycle_cannot_hide_between_the_checks(self):
        wrong = []
        for seed in range(100):
            group, rng, call = serving(), random.Random(seed), seed
            group.proved, group.live_calls = True, FIRST
            while group.phase == "live":
                call += 1
                if group.live(group.epoch, 0.1, rng) == "check":
                    group.check(group.epoch, f"m{call}", call % 34 < 7)  # 34 is near the usual gap
            wrong.append((call - seed) * 7 / 34)
        self.assertLess(sum(wrong) / len(wrong), 120)  # 70 by pure chance and over 300 when the gaps are nearly the same

    def test_the_first_calls_are_checked_by_chance_even_when_the_error_is_proved(self):
        group = serving()
        group.proved = True
        for call in range(FIRST):
            rng = Always(PROVED_RATE + 0.001 if call % 40 else 0.0)
            self.assertEqual(group.live(group.epoch, 0.1, rng), "local" if call % 40 else "check")

    def test_unsure_calls_that_differ_more_than_usual_start_a_few_checks(self):
        group = serving()
        for proved, calls, checks in ((False, FIRST + 1, 0), (True, FIRST, 0), (True, FIRST + 1, FEW)):
            group.proved, group.live_calls = proved, calls
            for i in range(PICK):
                group.passed_on(group.epoch, i % 3 == 0)
            for _ in range(13):  # 7 / log(1.8) = 11.9, as odds of 1 to 2 become 3 to 2
                self.assertEqual(group.burst, 0)
                group.passed_on(group.epoch - 1, True)  # a late result does not count
                group.passed_on(group.epoch, True)
                if group.burst:
                    break
            self.assertEqual((group.burst, group.phase), (checks, "live"))
        self.assertEqual(group.passed, [0, 0, 0.0])  # it learns the usual share again, so one lasting change is one alarm
        group.burst = 0
        for _ in range(1000):  # answers that always differ, such as free text, are no alarm
            group.passed_on(group.epoch, True)
        self.assertEqual((group.burst, group.phase, group.checked), (0, "live", 0))

    def test_a_checked_error_over_the_limit_moves_back(self):
        group = serving()
        for i in range(100):
            self.assertEqual(group.phase, "live")
            group.check(group.epoch, f"a{i}", i % 15 == 0)
        self.assertIn("over the limit", group.moves[-1][2])

    def test_a_failed_check_waits_before_the_next_one(self):
        group = serving()
        for wait in (1, 2, 4, 8, 16, 32, 60, 60):
            group.check_failed(group.epoch)
            self.assertEqual([group.live(group.epoch, 0.1, CHECK) for _ in range(wait)], ["local"] * wait)
            self.assertEqual(group.live(group.epoch, 0.1, CHECK), "check")
        group.check(group.epoch, "a", False)
        self.assertEqual([group.live(group.epoch, 0.1, SKIP) for _ in range(2)], ["local", "local"])
        self.assertEqual(group.live(group.epoch, 0.1, CHECK), "check")

    def test_a_failed_check_keeps_the_checks_after_a_wrong_answer(self):
        group = serving()
        group.check(group.epoch, "a", True)
        self.assertEqual(group.live(group.epoch, 0.1, SKIP), "check")
        group.check_failed(group.epoch)
        taken = [group.live(group.epoch, 0.1, SKIP) for _ in range(30)]
        self.assertEqual(taken.count("check"), FEW)

    def test_a_new_model_starts_over(self):
        group = serving()
        group.new_model("better")
        self.assertEqual((group.phase, group.threshold, group.proof), ("shadow", None, None))
        group.new_model(None)
        self.assertEqual(group.phase, "waiting")


class NewAnswers(unittest.TestCase):
    """The second CUSUM: answers that the small model never gave in its trial."""

    def test_the_trial_counts_the_answers_after_the_threshold_is_picked(self):
        group = shadowing()
        for i in range(150):
            group.shadow(group.epoch, f"a{i}", 0.1, False, "picked")
        for i in range(150):
            group.shadow(group.epoch, f"b{i}", 0.1, False, "ab"[i % 2])
        self.assertEqual((group.phase, group.answers), ("live", {"a": 75, "b": 75}))
        self.assertLess(group.new, 0.05)

    def test_answers_it_never_gave_move_back(self):
        group, calls = serving(), 0
        group.go_live(0.5, 0.1, {"a": 300, "b": 300})
        for _ in range(1000):
            self.assertEqual(group.live(group.epoch, 0.1, SKIP, "ab"[calls % 2]), "local")
            calls += 1
        while group.phase == "live":
            calls += 1
            group.live(group.epoch, 0.1, SKIP, "c")
        self.assertEqual(calls, 1003)
        self.assertEqual(group.moves[-1][2], "moved back: too many answers that it never gave in its trial")

    def test_long_or_unknown_answers_are_not_watched(self):
        group = serving()
        group.go_live(0.5, 0.1, {"a": 300, "b": 300})
        for _ in range(100):
            group.live(group.epoch, 0.1, SKIP)
        self.assertEqual(group.phase, "live")

    def test_free_text_turns_the_watch_off(self):
        group = serving()
        group.go_live(0.5, 0.1, {f"answer {i}": 1 for i in range(300)})
        self.assertEqual((group.new, group.answers), (None, {}))
        for i in range(100):
            group.live(group.epoch, 0.1, SKIP, f"new answer {i}")
        self.assertEqual(group.phase, "live")

    def test_a_replay_reads_the_small_answers_as_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "calls.jsonl")
            with open(path, "w") as f:
                f.write('{"key": "a", "doubt": 0.1, "wrong": false, "small": " Card_lost."}\n{"key": "b", "doubt": null, "wrong": true}\n')
            self.assertEqual(read(path), {"calls": [("a", 0.1, False, "card_lost"), ("b", math.inf, True, None)]})

    def test_a_group_saved_before_the_watch_loads_with_it_off(self):
        state = vars(serving())
        for name in ("answers", "new", "new_score"):
            del state[name]
        group = Group.load(json.loads(json.dumps(state)))
        self.assertIsNone(group.new)
        self.assertEqual(group.live(group.epoch, 0.1, SKIP, "c"), "local")


class Approval(unittest.TestCase):
    def passed(self):
        group = shadowing()
        group.approval = True
        for i in range(300):
            group.shadow(group.epoch, f"a{i}", 0.1, False, "ab"[i % 2])
        return group

    def test_a_model_that_passes_waits_until_a_person_approves_it(self):
        group = self.passed()
        self.assertEqual((group.phase, group.arrive(), group.proof["separate"]), ("pending", "pending", 150))
        self.assertEqual(group.live(group.epoch, 0.0, CHECK), "big")
        group = Group.load(json.loads(json.dumps(vars(group))))
        group.approve()
        self.assertEqual((group.phase, group.threshold, group.pending, group.moves[-1][2]), ("live", 0.1, None, "approved by hand"))
        self.assertEqual(group.live(group.epoch, 0.0, SKIP), "local")
        self.assertEqual(group.answers, {"a": 75, "b": 75})  # so the watch on new answers is on
        self.assertIsNotNone(group.new)

    def test_only_a_waiting_model_can_be_approved(self):
        with self.assertRaisesRegex(ValueError, "The group is shadow"):
            shadowing().approve()

    def test_an_earlier_model_serves_at_once_with_its_own_numbers(self):
        group = self.passed()
        group.stop("moved back by hand")
        self.assertEqual(group.phase, "waiting")
        group.serve("old", 0.3, 0.2, {"a": 300}, dict(calls=150), "rolled back")
        self.assertEqual((group.phase, group.model, group.threshold, group.unsure, group.proof), ("live", "old", 0.3, 0.2, dict(calls=150)))
        self.assertEqual(group.answers, {"a": 300})


class SaveAndLoad(unittest.TestCase):
    def test_a_saved_group_decides_the_same(self):
        rows = [(f"m{i % 900}", random.Random(i).random() ** 4, i % 70 == 0) for i in range(3000)]
        whole, saved = Group(), Group()
        whole.new_model("m"), saved.new_model("m")
        rng_a, rng_b = random.Random(1), random.Random(1)
        play(whole, rows, rng_a)
        for start in range(0, 3000, 100):
            if saved.phase == "waiting" and saved.calls > 100:
                break
            play(saved, rows[start:start + 100], rng_b)
            saved = Group.load(json.loads(json.dumps(vars(saved))))
        self.assertGreater(whole.local, 100)
        self.assertEqual(json.dumps(vars(whole)), json.dumps(vars(saved)))

    def test_the_report_has_the_error_and_its_bound(self):
        group = serving()
        self.assertIsNone(group.report()["checked_error"])
        group.live(group.epoch, 0.1, CHECK)
        group.check(group.epoch, "a", False)
        error = group.report()["checked_error"]
        self.assertEqual((error["wrong"], error["calls"], round(error["bound"], 2)), (0, 1, 0.95))


if __name__ == "__main__":
    unittest.main()
