import os
import tempfile
import time
import unittest

from promptjit.redact import Redactor, read_patterns


class Redact(unittest.TestCase):
    def redacted(self, text, redactor=None):
        return (redactor or Redactor()).start().text(text)

    def test_each_kind_gets_its_placeholder(self):
        for text, kept in [("mail john.doe+x@mail.example.co.uk now", "mail [EMAIL_1] now"),
                           ("call +1 (555) 123-4567.", "call [PHONE_1]."),
                           ("call 07700 900123", "call [PHONE_1]"),
                           ("card 4111 1111 1111 1111 lost", "card [CARD_1] lost"),
                           ("card 4111-1111-1111-1111", "card [CARD_1]"),
                           ("to DE89 3704 0044 0532 0130 00 please", "to [IBAN_1] please"),
                           ("to NL91ABNA0417164300", "to [IBAN_1]"),
                           ("BE68 5390 0754 7034 SENT", "[IBAN_1] SENT"),
                           ("+1 555 123 4567 4111 1111 1111 1111 DE89 3704 0044 0532 0130 00", "[PHONE_1] [CARD_1] [IBAN_1]")]:
            self.assertEqual(self.redacted(text), kept)

    def test_numbers_that_are_no_personal_data_stay(self):
        for text in ["on 2026-12-18 at 10:30", "12/18/2026", "paid $1,250.00 and 100 euros", "card ending 4242",
                     "card 4111111111111112", "list 1 2 3 4 5 6 7 8 9 10", "server 192.168.100.200",
                     "order 12345678", "pi is 3.14159265358", "call 555.123.4567", "I was charged twice for 1 transaction"]:
            self.assertEqual(self.redacted(text), text)
        self.assertNotIn("[IBAN", self.redacted("DE00 3704 0044 0532 0130 00 has a wrong check"))

    def test_dates_and_times_are_no_phone_numbers(self):
        for text in ["2026-12-18 14:46:23", "2026-12-18 14", "2026-12-18 14 46 23", "2026-12-18-14-46-23", "2026-12-18T14:46:23.123+07:00",
                     "18-12-2026 14:30", "12-18-2026 2:30 pm", "12 18 2026 14:30", "18 12 2026 14:30", "18/12/2026 14:30", "18.12.2026 14:30",
                     "2026-12-01 2026-12-18", "2026-12-01 - 2026-12-18", "2026-12-01-2026-12-18", "01-12-2026 18-12-2026", "01 12 2026 18 12 2026",
                     "2026-12-01 10:00 2026-12-18 12:00", "2026-12 2027-01", "20261218 14:46", "20261218 144623", "20261218144623",
                     "Dec 18 14:46:23 2026 +0700", "December 18, 2026 14:30", "18 Dec 2026 14:30", "14:46:23 +0700", "from 14:30 to 15:30",
                     "14:30 15:30 16:30", "[2026-12-18 14:46:23,123]", "2024 2025 2026"]:
            self.assertEqual(self.redacted(text), text)

    def test_numbers_next_to_a_date_are_still_found(self):
        for date in ["2026-12-18", "2026-12-18 14:46:23", "2026-12-18 14:46:23 +0700", "18-12-2026 14:30", "12 18 2026 14:30", "12 18 2026",
                     "18/12/2026", "18 Dec 2026", "20261218", "2026-12-01 2026-12-18", "14:46:23", "14:30", "9:30"]:
            for phone in ["555 123 4567", "555-123-4567", "+1 555 123 4567", "(555) 123-4567", "01 23 45 67 89", "5551234567", "+49 30 1234567"]:
                self.assertEqual(self.redacted(f"{date} {phone}"), f"{date} [PHONE_1]")
                self.assertEqual(self.redacted(f"{phone} {date}"), f"[PHONE_1] {date}")
        self.assertEqual(self.redacted("2026-12-18 14:46 4111 1111 1111 1111 2026-12-19"), "2026-12-18 14:46 [CARD_1] 2026-12-19")

    def test_a_phone_number_that_holds_a_date_is_still_one(self):
        for phone in ["030 12 10 2012", "+49 30 12-10-2012", "(555) 12-10-2012", "01 12 18 26 05", "+1 201 110 1234"]:
            self.assertEqual(self.redacted(phone), "[PHONE_1]")

    def test_one_value_has_one_placeholder_in_a_call(self):
        redaction = Redactor().start()
        self.assertEqual(redaction.text("a@b.com, c@d.org"), "[EMAIL_1], [EMAIL_2]")
        self.assertEqual(redaction.text("from c@d.org"), "from [EMAIL_2]")
        self.assertEqual(Redactor().start().text("c@d.org"), "[EMAIL_1]")

    def test_the_values_come_back_in_the_answer(self):
        redaction = Redactor().start()
        kept = redaction.request(dict(model="m", messages=[dict(role="user", content=[dict(type="text", text="I am a@b.com")])]))
        self.assertEqual(kept["messages"][0]["content"][0]["text"], "I am [EMAIL_1]")
        self.assertEqual(redaction.restore('{"email": "[EMAIL_1]", "other": "[EMAIL_7]"}'), '{"email": "a@b.com", "other": "[EMAIL_7]"}')

    def test_long_texts_with_many_numbers_take_little_time(self):
        for text in ("1 " * 100000, "AB12 " * 40000, "1234 " * 40000, "DE89 3704 " * 20000, "1-" * 100000, "a." * 100000,
                     "2026-12-18 14:46:23 " * 10000, "12 18 2026 " * 18000, "1:" * 100000, "Dec " * 50000):
            started = time.process_time()
            self.redacted(text)
            self.assertLess(time.process_time() - started, 2, text[:10])  # under 0.5 on a Mac that does nothing else

    def test_own_patterns_come_first(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "patterns.txt")
            with open(path, "w") as f:
                f.write("# our account numbers\nACCOUNT ACC-\\d{9}\n\n")
            redactor = Redactor(read_patterns(path))
            self.assertEqual(self.redacted("ACC-123456789 of a@b.com", redactor), "[ACCOUNT_1] of [EMAIL_1]")
            self.assertEqual(self.redacted("ACC-123456789", Redactor(read_patterns(path), built_in=False)), "[ACCOUNT_1]")
            self.assertEqual(self.redacted("a@b.com", Redactor([], built_in=False)), "a@b.com")
            for line in ("account ACC", "ACCOUNT", "ACCOUNT ACC-(\\d", "ACCOUNT \\d*"):
                with open(path, "w") as f:
                    f.write(line + "\n")
                with self.assertRaisesRegex(ValueError, "line 1"):
                    read_patterns(path)


if __name__ == "__main__":
    unittest.main()
