"""The skill in skills/ that tells a coding agent how to check old logs. It must match what check does."""
import os
import re
import tempfile
import unittest

from promptjit import check
from promptjit.logs import read
from promptjit.train import AFTER, LATEST

NAME = "find-repeated-llm-calls"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Skill(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(os.path.join(ROOT, "skills", NAME, "SKILL.md"), encoding="utf-8") as f:
            _, head, cls.body = f.read().split("---\n", 2)
        cls.head = dict(line.split(": ", 1) for line in head.splitlines())

    def test_the_head_follows_the_format_of_skills(self):
        """https://agentskills.io/specification"""
        self.assertEqual(self.head["name"], NAME)
        self.assertLessEqual(len(self.head["description"]), 1024)
        self.assertLessEqual(len(self.head["compatibility"]), 500)
        for value in self.head.values():
            self.assertNotIn(": ", value)  # YAML would read a second key

    def test_the_numbers_and_words_are_those_of_check(self):
        self.assertIn(f"`{check.can_train(AFTER)}`: {AFTER:,} or more", self.body)
        self.assertIn(f"`{check.can_train(LATEST)}`: {LATEST} to {AFTER - 1:,}", self.body)
        self.assertIn(f"`{check.can_train(LATEST - 1)}`: fewer", self.body)

    def test_the_commands_are_those_of_promptjit(self):
        commands = re.findall(r"^python3 -m promptjit (.*)$", self.body, re.M)
        self.assertEqual(commands, ["check /full/path/calls.jsonl | cat", "check --price IN OUT /full/path/calls.jsonl | cat"])

    def test_the_example_line_is_a_whole_call(self):
        line = re.search(r"^```json\n(.*?)```$", self.body, re.S | re.M).group(1)
        with tempfile.TemporaryDirectory() as folder:
            path, broken = os.path.join(folder, "calls.jsonl"), []
            with open(path, "w", encoding="utf-8") as f:
                f.write(line)
            (call, request, group, fixed, key), = check.grouped(read([path], broken))
        self.assertEqual((broken, fixed, call.answer), ([], "the fixed prompt", "the answer"))
        self.assertEqual(call.usage, dict(prompt_tokens=60, completion_tokens=4))


if __name__ == "__main__":
    unittest.main()
