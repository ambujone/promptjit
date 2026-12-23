import unittest
from unittest import mock

from promptjit.train import TrainError, held_of, recipe, split, with_budget

from .fake_frugl import NEW

PROGRAM = NEW.format(4, 96)


def row(key, text, answer="a"):
    return key, dict(messages=[dict(role="user", content=text)]), answer


class Split(unittest.TestCase):
    def test_near_copies_are_on_one_side_and_the_latest_new_messages_are_held_out(self):
        rows = [row(f"k{i}", f"message {i}") for i in range(1000)] + [row(f"k{i}", f"message {i} again") for i in range(0, 1000, 7)]
        train, held_out = split(rows)
        self.assertEqual(len(train) + len(held_out), len(rows))
        sides = [{k for k, _, _ in side} for side in (train, held_out)]
        self.assertEqual(sides[0] & sides[1], set())
        self.assertEqual(sides[1], {f"k{i}" for i in range(700, 1000, 2)})

    def test_the_latest_answer_to_the_same_text_counts(self):
        rows = [row("k0", "same", "old")] + [row(f"k{i}", f"m{i}") for i in range(1, 400)] + [row("k0", "same", "new")]
        train, _ = split(rows)
        self.assertEqual([a for k, _, a in train if k == "k0"], ["new"])

    def test_many_imported_messages_hold_out_more(self):
        self.assertEqual([held_of(n) for n in (0, 300, 1500, 2500, 4000, 50000)], [150, 150, 150, 250, 400, 400])
        rows = [row(f"k{i}", f"m{i}") for i in range(4050)]
        train, held_out = split(rows, held=held_of(4000))
        self.assertEqual((len(train), held_out), (3650, rows[-800::2]))

    def test_too_few_messages(self):
        with self.assertRaisesRegex(TrainError, "299 separate"):
            split([row(f"k{i}", f"m{i}") for i in range(299)] * 5)


class Recipe(unittest.TestCase):
    def test_the_settings_are_in_the_program(self):
        text = recipe(PROGRAM, 561)
        for part in ("lr = 2e-4", "b2: f32 = 0.999", "steps     561;", "accumulate 8;", "clip_grad_norm 1.0;", "t < 17", "p = p - rate *"):
            self.assertIn(part, text)
        self.assertNotIn("val", text)

    def test_another_kind_of_program_is_refused(self):
        with self.assertRaisesRegex(TrainError, "another kind"):
            recipe(PROGRAM.replace("lr = 1e-3", "lr = 5e-4"), 100)


class Budget(unittest.TestCase):
    def test_half_the_memory_on_the_gpu_of_a_mac(self):
        sizes = {"SC_PHYS_PAGES": 2 ** 20, "SC_PAGE_SIZE": 2 ** 14}  # 16 GiB
        with mock.patch("os.sysconf", sizes.get):
            self.assertEqual(with_budget(["--backend", "metal"]), ["--backend", "metal", "--budget", "8GiB"])
            self.assertEqual(with_budget(["--backend", "metal", "--budget", "12GiB"]), ["--backend", "metal", "--budget", "12GiB"])
            for args in (["--backend", "cuda"], ["--backend", "c"], []):
                self.assertEqual(with_budget(args), args)


if __name__ == "__main__":
    unittest.main()
