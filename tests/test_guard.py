import os
import tempfile
import unittest

from promptjit.guard import Guard, label, same, shape
from promptjit.prompts import big_only, group_id, message_key, split
from promptjit.redact import Redactor


def ask(*messages, **more):
    return dict(messages=[dict(role=r, content=c) for r, c in messages], **more)


class Checks(unittest.TestCase):
    def test_label(self):
        self.assertEqual(label(" Card_lost. "), "card_lost")
        self.assertEqual(label('{"b": 1, "a": "x"}'), label('{"a":"x","b":1}'))
        self.assertIsNone(label("a long answer " * 10))
        hidden = Redactor().start()
        hidden.text("amy@y.org")
        self.assertEqual(label("bob@x.io", hidden), "[email]")  # [EMAIL_2] in this call
        self.assertEqual(label("[EMAIL_1]"), "[email]")  # from the log

    def test_allowed(self):
        guard = Guard({"allowed": ["card_lost", "refund"]})
        self.assertTrue(guard.ok([], " Card_lost. ", []))
        self.assertFalse(guard.ok([], "card_lost refund", []))

    def test_schema(self):
        guard = Guard({"schema": {"type": "object", "required": ["kind"], "additionalProperties": False, "properties": {
            "kind": {"enum": ["a", "b"]}, "n": {"type": ["integer", "null"]}, "tags": {"type": "array", "items": {"type": "string"}}}}})
        for answer, fits in (('{"kind": "a", "n": 2, "tags": ["x"]}', True), ('{"kind": "a", "n": null}', True), ('{"kind": "c"}', False),
                             ('{"n": 1}', False), ('{"kind": "a", "n": true}', False), ('{"kind": "a", "n": 1.5}', False),
                             ('{"kind": "a", "x": 1}', False), ('{"kind": "a", "tags": [1]}', False), ("[]", False), ("not json", False)):
            self.assertEqual(guard.ok([], answer, []), fits, answer)

    def test_a_schema_word_it_does_not_check_stops_the_start(self):
        with self.assertRaisesRegex(ValueError, "pattern"):
            Guard({"schema": {"type": "object", "properties": {"a": {"type": "string", "pattern": "x"}}}})

    def test_python(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "checks.py")
            with open(path, "w") as f:
                f.write("def check(messages, answer):\n    return int(answer) > 0\ndef same(messages, a, b):\n    return a[0] == b[0]\n")
            guard = Guard({"python": path})
        self.assertTrue(guard.ok([], "5", []))
        self.assertFalse(guard.ok([], "0", []))
        self.assertTrue(guard.same([], "12", "19"))
        stderr, os.sys.stderr = os.sys.stderr, open(os.devnull, "w")
        try:
            self.assertFalse(guard.ok([], "a check that raises is a no", []))
        finally:
            os.sys.stderr.close()
            os.sys.stderr = stderr

    def test_default_wants_a_shape_the_big_model_used(self):
        shapes = [shape('{"a": 1, "b": "x"}')]
        self.assertTrue(Guard().ok([], '{"b": "y", "a": 2.5}', shapes))
        self.assertFalse(Guard().ok([], '{"a": 1}', shapes))
        self.assertFalse(Guard().ok([], "some text", shapes))
        self.assertFalse(Guard().ok([], "  ", [shape("")]))

    def test_a_shape_holds_no_personal_data(self):
        shapes = [shape('{"bob@x.io": 3, "n": 1}', Redactor().start())]
        self.assertEqual(shapes, ['{"[EMAIL]": "number", "n": "number"}'])
        hidden = Redactor().start()
        hidden.text("from amy@y.org and bob@x.io")  # bob is [EMAIL_2] in this call
        self.assertTrue(Guard().ok([], '{"n": 2, "bob@x.io": 5}', shapes, hidden))
        self.assertFalse(Guard().ok([], '{"n": 2, "bob": 5}', shapes, hidden))
        self.assertTrue(Guard().ok([], '{"[EMAIL_1]": 3, "n": 1}', shapes))  # a logged answer
        self.assertTrue(Guard().ok([], '{"[EMAIL_1]": [PHONE_1], "n": 1}', shapes))  # its number was a long one
        self.assertEqual(shape('{"b": 1, "a": "x"}', hidden), '{"a": "str", "b": "number"}')

    def test_same(self):
        self.assertTrue(same('{"a": 1, "b": 2}', '{"b":2,"a":1}'))
        self.assertTrue(same("Card_Lost\n", "card_lost?"))
        self.assertFalse(same("card_lost", "card_stolen"))


class Prompts(unittest.TestCase):
    def test_groups_by_system_prompt(self):
        a = ask(("system", "Sort this. Today is 2026-12-16."), ("user", "one"), model="m")
        b = ask(("system", "Sort this. Today is 2026-12-17."), ("user", "two\nlines"), model="m")
        self.assertEqual(split(b), ("Sort this. Today is 2026-12-17.", "two\nlines"))
        self.assertEqual(group_id(a, split(a)[0]), group_id(b, split(b)[0]))
        b["model"] = "other"
        self.assertNotEqual(group_id(a, split(a)[0]), group_id(b, split(b)[0]))

    def test_a_date_in_words_is_like_a_number(self):
        def group(text):
            return group_id({}, f"Sort this. {text} Be short.")
        for a, b in (("Today is Thursday, December 24, 2026.", "Today is Friday, January 1, 2027."), ("It is Thu Dec 24 09:30:00 2026.", "It is Sat May 2 19:05:11 2026."),
                     ("Now: Dec 24, 2026, 9:30 AM", "Now: Jan 3, 2027, 11:05 PM"), ("It is the 1st of May 2026.", "It is the 22nd of June 2026."),
                     ("Date: 24-Dec-2026", "Date: 3-Jan-2027"), ("On December 24, 2026 at 3:45 PM", "On May 1, 2027 at 9:05 a.m"), ("Today is Thursday, 2026-12-24.", "Today is Monday, 2026-12-28.")):
            with self.subTest(a):
                self.assertEqual(group(a), group(b))
        for a, b in (("Closed on Monday.", "Closed on Sunday."), ("You may refund.", "You march on."), ("Pick 1, 2 or 3.", "Pick 1 or 2."), ("Ada", "Bo"),
                     ("You are the 1st line.", "You are the 2nd line."), ("Open until 5 am.", "Open until 5 pm.")):
            with self.subTest(a):
                self.assertNotEqual(group(a), group(b))

    def test_a_template_line_in_the_user_message(self):
        self.assertEqual(split(ask(("user", "Sort this message:\nhello"))), ("Sort this message:", "hello"))
        self.assertIsNone(split(ask(("user", "hello"))))

    def test_calls_only_the_big_model_can_answer(self):
        system = ("system", "s")
        for request, reason in ((ask(system, ("user", "x"), tools=[{}]), "tools"),
                                (ask(system, ("user", "x"), ("tool", "42")), "tools"),
                                (ask(system, ("user", "x"), web_search_options={}), "tools"),
                                (ask(system, ("user", "x"), plugins=[dict(id="web")]), "tools"),
                                (ask(system, ("user", "x"), model="gpt-4o-mini-search-preview-2025-03-11"), "tools"),
                                (ask(system, ("user", "x"), model="openai/gpt-4o:online"), "tools"),
                                (ask(system, ("user", "x"), n=2), "several answers"),
                                (ask(system, ("user", "x"), logprobs=True), "token probabilities"),
                                (ask(system, ("user", [{"type": "image_url", "image_url": {}}])), "images or audio"),
                                (ask(("user", "hello")), "no fixed prompt"),
                                ({"messages": "x"}, "not a chat")):
            self.assertIsNone(split(request))
            self.assertEqual(big_only(request), reason)
        request = ask(system, ("user", [{"type": "text", "text": "x"}]))
        self.assertEqual((split(request), big_only(request)), (("s", "x"), None))

    def test_near_identical_messages(self):
        key = message_key("Hi, I am Anna Smith. Where is card 1234?")
        self.assertEqual(key, message_key("hi I am Bob Jones. Where is card 77!!"))
        self.assertNotEqual(key, message_key("Hi, I am Anna Smith. Where is my refund?"))
        self.assertNotEqual(message_key("123"), message_key("456"))


if __name__ == "__main__":
    unittest.main()
