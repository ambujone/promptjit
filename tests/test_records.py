"""The user's own records from a CSV file: how messy files are read and which group the rows go to."""
import collections
import json
import os
import sqlite3
import time
import unittest

from promptjit import prompts
from promptjit.guard import Guard
from promptjit.records import check, load, rows
from promptjit.redact import Redactor
from promptjit.store import Store

from .test_logs import Files, word

SYSTEM = "Sort the message."


class Reading(Files):
    def rows(self, data, question="text", answer="label"):
        path = os.path.join(self.folder.name, "records.csv")
        with open(path, "wb") as f:
            f.write(data)
        left_out = collections.defaultdict(list)
        found, read, sure, _ = rows(path, question, answer, left_out)
        return {q: a for q, a, _ in found}, read, sure, dict(left_out)

    def test_what_a_spreadsheet_program_writes(self):
        table = 'text;label\r\n"My ""old"" card,\r\nplease";lost\r\nGeb\u00fchr;fee\r\n'
        wanted = {'My "old" card,\nplease': "lost", "Geb\u00fchr": "fee"}
        for data in (table.encode("utf-8-sig"), table.encode("cp1252"), table.replace(";", "\t").encode("utf-16"), table.replace(";", ",").replace(
                "card,", "card").encode()):
            found, read, sure, left_out = self.rows(data)
            self.assertEqual({q.replace("card,", "card"): a for q, a in found.items()}, {q.replace("card,", "card"): a for q, a in wanted.items()})
            self.assertEqual((read, left_out), (2, {}))
        self.assertEqual([self.rows(table.encode(e))[2] for e in ("utf-8", "cp1252")], [True, False])

    def test_a_comma_in_the_header_does_not_hide_the_columns(self):
        self.assertEqual(self.rows(b"text, in full;label\nhello, you;a\n", "text, in full")[0], {"hello, you": "a"})

    def test_rows_that_cannot_be_used_are_named_with_their_number(self):
        found, read, _, left_out = self.rows(b"\ntext,label,,\nfine,a,,\n,,,\nno answer,,,\n,b,,\none, two,b,,x\nwrong,#N/A,,\nfine,c,,\nshort\n")
        self.assertEqual((found, read), ({"fine": "c"}, 8))
        self.assertEqual(sorted(left_out.items(), key=lambda item: item[1]), [
            ("empty", [4]), ("no answer", [5, 10]), ("no question", [6]),
            ("more cells than the header has columns", [7]), ("an error of the spreadsheet such as #N/A", [8])])

    def test_a_file_that_cannot_be_read_says_what_to_do(self):
        for data, says in ((b"text,kind\na,b\n", 'no column "label". Its columns: text, kind'), (b"", "the file is empty"),
                           (b"text,label,label\na,b,c\n", "more than one column \"label\""), (b"PK\x03\x04\0\0", "pick CSV UTF-8"),
                           (b"text,label\nfine,a\n\"open,b\nc,d\n", "line 3: the quotes around a cell do not match"),
                           ("text,label\n".encode("utf-16-le"), "no text file")):
            with self.assertRaisesRegex(ValueError, says):
                self.rows(data)

    def test_several_columns_make_one_question_and_an_answer_in_json(self):
        data = b'shop,text,total,day\n"The ""Hut""",tea,12.50,Mon\n,milk,3,Tue\nX,bread,,Wed\n'
        found, _, _, left_out = self.rows(data, "Shop: {shop}\n{text}", '{"total": {total}, "day": "{day} {shop}"}')
        self.assertEqual({q: json.loads(a) for q, a in found.items()},
                         {'Shop: The "Hut"\ntea': dict(total=12.5, day='Mon The "Hut"'), "Shop: \nmilk": dict(total=3, day="Tue ")})
        self.assertEqual(left_out, {"an answer that is not JSON": [4]})

    def test_a_jsonl_file_of_plain_objects(self):
        data = ('\ufeff{"text": " My \u2028 card,\\r\\nplease ", "label": "lost", "id": 7}\r\n\n{"label": true, "text": 12.50}\n'
                '{"text": "half \\ud83d", "label": 3}').encode()
        found, read, sure, left_out = self.rows(data)
        self.assertEqual((found, read, sure, left_out), ({"My \u2028 card,\nplease": "lost", "12.50": "true", "half ?": "3"}, 3, True, {}))
        found = self.rows(b'{"shop": "The \\"Hut\\"", "total": 12.50}\n{"shop": "X"}\n', "Shop: {shop}", '{"shop": "{shop}", "total": {total}}')
        self.assertEqual((found[0], found[3]), ({'Shop: The "Hut"': '{"shop": "The \\"Hut\\"", "total": 12.50}'}, {"an answer that is not JSON": [2]}))

    def test_lines_that_cannot_be_used_are_named_with_their_number(self):
        found, read, _, left_out = self.rows(b'{"text": "x", "label": "a", "more": []}\n\n{"text": "y"\n["y", "b"]\n{"text": "y", "label": ["b"]}\n'
                                             b'{"label": "b"}\n{"text": "y", "label": null}\n{"text": "y", "label": NaN}\n')
        self.assertEqual((found, read), ({"x": "a"}, 7))
        self.assertEqual(left_out, {"not one whole JSON object on one line": [3, 4], "a list or an object where a text belongs": [5],
                                    "no question": [6], "no answer": [7, 8]})

    def test_a_json_file_of_another_kind_says_what_to_do(self):
        for data, says in ((b'\n{\n"text": "a"\n}\n', "records.csv line 2: this is not one whole JSON object. Write each record on one line"),
                           (b'[\n {"text": "a", "label": "b"}]', "one JSON list. Write each object on a line of its own"),
                           (b'{"text": "a", "kind": "b"}', 'no column "label". Its columns: text, kind$'),
                           (b'{"messages": []}', "messages. Calls with messages are imported without --question")):
            with self.assertRaisesRegex(ValueError, says):
                self.rows(data)


class Checking(Files):
    """How much of the records a tiny AI could answer, before anything is set up."""
    KINDS = [("card", "my card is gone"), ("refund", "please send my money back"), ("login", "the password does not work")]

    def report(self, table):
        printed = []
        check(self.write("records.csv", ["text,label\n"] + [f"{text},{answer}\n" for text, answer in table]), "text", "label", printed.append)
        return printed

    def test_a_job_it_can_learn(self):
        table = [(f"{word(i)} {self.KINDS[i % 3][1]}", self.KINDS[i % 3][0]) for i in range(600)]
        printed = self.report(table + [("no answer", ""), (table[0][0], "refund")])  # the last answer to a question counts
        self.assertIn("Read 602 rows", printed[0])
        self.assertIn("600 separate questions", printed[0])
        self.assertEqual(printed[1], "Left out 1 row: no answer (row 602).")
        self.assertEqual(printed[2], "The most common answer is refund with 34% of them.")
        self.assertRegex("\n".join(printed), r"could take  wrong  tried on  prompt\n +(9\d|100)% +\d\.\d% +120  records\.csv")

    def test_too_few_rows_and_answers_that_are_no_labels(self):
        self.assertEqual(self.report([(word(i), "a") for i in range(299)])[-1], "The forecast needs 300 separate questions with an answer, so 1 more.")
        self.assertIn("cannot tell", "\n".join(self.report([(word(i), "about " + word(i)) for i in range(300)])))


class Loading(Files):
    def setUp(self):
        super().setUp()
        self.store = Store(os.path.join(self.folder.name, "state"))
        self.printed = []

    def tearDown(self):
        self.store.close()
        super().tearDown()

    def load(self, table, question="text", answer="label", system=None, group=None, check=None, private=False, own=True):
        path = self.write("records.csv", ["text,label\n"] + [f"{q},{a}\n" for q, a in table])
        self.printed = []
        return load(self.store, path, question, answer, system, group, "m", Redactor(),
                    lambda fixed: ("sorting" if "Sort" in fixed else None, Guard(check), private), own, 2000, self.printed.append)

    def app(self, text, answer="a", system=SYSTEM, served="big", **more):
        """One call of the app in the log."""
        messages = [dict(role="system", content=system)] * bool(system) + [dict(role="user", content=text)]
        request = Redactor().start().request(dict(model="m", temperature=0, messages=messages, **more))
        fixed, message = prompts.split(request)
        group = prompts.group_id(request, fixed)
        self.store.call(group, prompts.message_key(message), served, "m", 200, json.dumps(request), answer)
        return group

    def own(self, group):
        return [(json.loads(request), answer) for _, request, answer in self.store.answers(group, own=True)]

    def test_the_rows_join_the_group_of_the_app_and_count_as_own(self):
        group = self.app("hello", response_format=dict(type="text"))
        self.assertEqual(self.load([(word(i), "a") for i in range(300)]), 300)
        requests = self.own(group)
        self.assertEqual(len(requests), 300)
        self.assertEqual(requests[0][0].keys(), {"model", "response_format", "messages"})
        self.assertNotEqual([r["messages"][1]["content"] for r, _ in requests], [word(i) for i in range(300)])  # not in the order of the file
        self.assertEqual({row[0] for row in self.store.answers(group)} - {row[0] for row in self.store.answers(group, own=True)},
                         {prompts.message_key("hello")})
        self.assertIn("300 separate messages  can train: by hand  sorting", self.printed[-1])
        self.assertIn("  your app sends: hello", self.printed)

    def test_the_lines_of_a_jsonl_file_join_the_group_too(self):
        group = self.app("hello")
        path = self.write("records.jsonl", [dict(text="x", label="a"), "\n", dict(text="y"), dict(text="z", label=2)])
        self.printed = []
        added = load(self.store, path, "text", "label", None, None, "m", Redactor(), lambda fixed: (None, Guard(None), False), True, 2000,
                     self.printed.append)
        self.assertEqual((added, sorted((r["messages"][1]["content"], a) for r, a in self.own(group))), (2, [("x", "a"), ("z", "2")]))
        self.assertEqual(self.printed[:3], [f"Read 3 lines from {path}. Took 2 as your own records.", "Left out 1 line: no answer (line 3).",
                                            "Correct them in the file and import it again. No row is taken twice."])

    def test_the_last_answer_to_a_question_counts(self):
        group = self.app("hello")
        table = [("x", "a"), ("ask jo@example.com", "a"), ("x", "b"), ("ask al@example.com", "b")]  # the last two are the same once they are redacted
        self.assertEqual((self.load(table), self.load(table)), (2, 0))
        self.assertEqual({r["messages"][1]["content"]: a for r, a in self.own(group)}, {"x": "b", "ask [EMAIL_1]": "b"})
        self.assertIn("Left out 2 rows: a question that comes again further down, where the last answer counts (rows 2, 3).", self.printed)

    def test_a_second_import_takes_only_what_changed(self):
        group = self.app("hello")
        self.load([("x", "a"), ("y", "b")])
        self.assertEqual(self.load([("x", "a"), ("y", "c"), ("z", "d")]), 2)
        self.assertIn("Left out 1 row that you imported before.", self.printed)
        self.assertEqual({r["messages"][1]["content"]: a for r, a in self.own(group)}, dict(x="a", y="c", z="d"))
        self.store.forget(time.time() + 1)  # as keep_days does. The rows are gone and may come again
        self.app("hello")
        self.assertEqual(self.load([("x", "a")]), 1)

    def test_rows_in_another_shape_than_the_calls_are_refused(self):
        for i in range(12):
            group = self.app(f"Message: {word(i)}\nLanguage: English")
        with self.assertRaisesRegex(ValueError, r"(?s)nothing was imported.*sends: Message: .*\\nLanguage: English\n  a row becomes:  k please"):
            self.load([(word(i), "a") for i in range(20)])
        self.assertEqual(self.own(group), [])
        self.assertEqual(self.load([(word(i), "a") for i in range(20)], r"Message: {text}\nLanguage: English"), 20)
        self.assertEqual(self.own(group)[0][0]["messages"][1]["content"].split("\n")[1], "Language: English")

    def test_words_that_the_app_does_not_send_are_refused(self):
        self.app("hello")
        with self.assertRaisesRegex(ValueError, "do not look like the calls"):
            self.load([(word(i), "a") for i in range(20)], "Message: {text}")

    def test_a_prompt_in_the_first_line_of_the_message(self):
        group = self.app("Sort this one:\nhello", system=None)
        with self.assertRaisesRegex(ValueError, "do not look like the calls"):
            self.load([("x", "a")])
        self.load([("x", "a")], "Sort this one:\n{text}")
        self.assertEqual(len(self.own(group)), 1)

    def test_a_row_that_would_be_another_prompt_is_left_out(self):
        group = self.app("hello")
        self.load([('"Hi:\nmore"', "a"), ("x", "a")])
        self.assertEqual(len(self.own(group)), 1)
        self.assertIn("ends with a colon (row 2)", "\n".join(self.printed))

    def test_a_whole_conversation_is_refused(self):
        for text in "xy":
            request = dict(model="m", messages=[dict(role="system", content=SYSTEM), dict(role="user", content=text), dict(role="assistant", content=text),
                                                dict(role="user", content="more")])
            self.store.call(prompts.group_id(request, SYSTEM), text, "big", "m", 200, json.dumps(request), "a")
        with self.assertRaisesRegex(ValueError, "more than one changing message"):
            self.load([("x", "a")])

    def test_several_prompts_in_the_log_need_a_group(self):
        groups = [self.app("hello"), self.app("hello", system="Say it in French.")]
        with self.assertRaisesRegex(ValueError, "2 of the prompts in the log fit.*--group"):
            self.load([("x", "a")])
        self.load([("x", "a")], group="sorting")
        self.load([("x", "b")], group=groups[1])
        self.assertEqual([self.own(g)[0][1] for g in groups], ["a", "b"])

    def test_a_system_prompt_for_an_empty_log(self):
        with self.assertRaisesRegex(ValueError, "the log has no call of your app yet"):
            self.load([("x", "a")])
        self.load([("x", "a")], system=SYSTEM)
        self.assertIn("could not compare them", "\n".join(self.printed))
        group = self.app("hello")
        self.assertEqual(len(self.own(group)), 1)  # the app's call has the same id
        with self.assertRaisesRegex(ValueError, "none with this system prompt"):
            self.load([("x", "a")], system="Sort all messages.")

    def test_personal_data_is_hidden_as_in_a_call(self):
        group = self.app("hello", system=SYSTEM + " Write to help@example.com")
        self.load([("ask jo@example.com", "jo@example.com")])
        request, answer = self.own(group)[0]
        self.assertEqual([m["content"] for m in request["messages"]] + [answer], [SYSTEM + " Write to [EMAIL_1]", "ask [EMAIL_2]", "[EMAIL_2]"])

    def test_answers_that_do_not_fit(self):
        self.app("hello", "card_lost")
        self.load([(word(i), "Card lost") for i in range(20)])
        self.assertIn("the big model answers in another way, such as card_lost", "\n".join(self.printed))
        self.load([("x", "card_lost"), ("y", "lost")], check=dict(allowed=["card_lost"]))
        self.assertIn("Left out 1 row: an answer that fails the check in your config (row 3).", self.printed)
        self.assertNotIn("Note:", "\n".join(self.printed))
        with self.assertRaisesRegex(ValueError, "private"):
            self.load([("x", "a")], private=True)

    def test_a_log_of_an_older_promptjit_has_no_own_records(self):
        group = self.app("hello")
        self.store.close()
        path = os.path.join(self.folder.name, "state", "calls.db")
        db = sqlite3.connect(path)
        db.executescript("CREATE TABLE old AS SELECT * FROM calls; DROP TABLE calls;")
        columns = [row[1] for row in db.execute("PRAGMA table_info(old)") if row[1] != "origin"]
        db.executescript(f"CREATE TABLE calls AS SELECT {', '.join(columns)} FROM old; UPDATE calls SET served = 'imported'; DROP TABLE old;")
        db.close()
        self.store = Store(os.path.join(self.folder.name, "state"))
        self.assertEqual((len(list(self.store.answers(group))), self.own(group)), (1, []))


if __name__ == "__main__":
    unittest.main()
