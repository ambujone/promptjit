"""How often the rules do their job, over 200 random runs each."""
import unittest

from . import models as m

SEEDS = range(200)


class BadModels(unittest.TestCase):
    def test_always_the_same_label_never_takes_over(self):
        self.assertEqual([s for s in SEEDS if m.takes_over(m.always_same, s).phase == "live"], [])

    def test_two_swapped_common_labels_never_take_over(self):
        self.assertEqual([s for s in SEEDS if m.takes_over(m.swaps(0, 1), s).phase == "live"], [])

    def test_a_model_that_turns_bad_is_moved_back_within_100_calls(self):
        self.assertEqual([s for s in SEEDS if m.turns_bad(m.always_same, s)[0] > 100], [])

    def test_a_model_just_over_the_limit_rarely_takes_over(self):
        """The promise is 5% of models at most. 18 of 200 is three standard deviations above that."""
        live = sum(m.takes_over(m.sure_but_wrong(0.051), s).phase == "live" for s in SEEDS)
        self.assertLessEqual(live, 18)


class GoodModel(unittest.TestCase):
    def test_takes_over_and_stays(self):
        self.assertGreaterEqual(sum(m.takes_over(m.good, s).phase == "live" for s in SEEDS), 160)
        self.assertLessEqual(sum(m.unchanged(m.good, s) is not None for s in SEEDS), 18)


class RecordedAnswers(unittest.TestCase):
    """The answers of a real 0.6B model, see make_recorded.py."""

    @classmethod
    def setUpClass(cls):
        cls.data = m.recorded()
        starts = [(s, *m.recorded_start(cls.data["home"], s)) for s in SEEDS]
        cls.live = [(s, group, rest) for s, group, _, rest in starts if group.phase == "live"]

    def test_the_error_on_unused_calls_is_under_the_limit(self):
        over = 0
        for _, group, rest in self.live:
            kept = [wrong for _, doubt, wrong in rest if doubt <= group.threshold]
            over += sum(kept) > 0.05 * len(kept)
        self.assertLessEqual(over, 0.05 * len(SEEDS))

    def test_new_kinds_of_question_are_noticed_within_100_calls(self):
        calls = [m.recorded_change(group, rest, self.data["new"], 1, s)[0] for s, group, rest in self.live]
        self.assertGreaterEqual(sum(c <= 100 for c in calls), 0.95 * len(calls))


if __name__ == "__main__":
    unittest.main()
