import json
import os
import tempfile
import unittest
from unittest import mock

from promptjit.audit import Audit, digest, verify


class Chain(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.folder.name, "audit.jsonl")
        audit = Audit(self.path)
        for i in range(3):
            audit.write("switch", call=i)
        Audit(self.path).write("approve", by="ops")  # a new start goes on with the same chain

    def tearDown(self):
        self.folder.cleanup()

    def lines(self):
        with open(self.path) as f:
            return f.readlines()

    def rewrite(self, lines):
        with open(self.path, "w") as f:
            f.writelines(lines)

    def test_a_whole_chain(self):
        lines = self.lines()
        self.assertEqual(verify(self.path), (4, digest(lines[-1].rstrip("\n")), []))
        self.assertEqual(json.loads(lines[1])["prev"], digest(lines[0].rstrip("\n")))
        self.assertEqual(oct(os.stat(self.path).st_mode & 0o777), "0o600")

    def test_a_changed_line(self):
        lines = self.lines()
        lines[1] = lines[1].replace('"call": 1', '"call": 9')
        self.rewrite(lines)
        self.assertEqual(verify(self.path)[2], ["line 3 does not follow the line before it: that line was changed or lines were removed or added there"])

    def test_a_removed_line(self):
        self.rewrite(self.lines()[:1] + self.lines()[2:])
        self.assertIn("line 2 does not follow", verify(self.path)[2][0])

    def test_a_line_that_is_not_json(self):
        self.rewrite(self.lines() + ["hello\n"])
        self.assertEqual(verify(self.path)[2], ["line 5 is not a line of the audit log"])

    def test_a_line_that_a_crash_cut_does_not_spoil_the_next_one(self):
        with open(self.path, "a") as f:
            f.write('{"time": 1')
        Audit(self.path).write("switch", call=4)
        self.assertEqual(verify(self.path)[2], ["line 5 is not a line of the audit log"])

    def test_a_full_disk_leaves_no_half_line(self):
        audit, before = Audit(self.path), self.lines()
        with mock.patch("os.fsync", side_effect=OSError("no space left")), self.assertRaises(OSError):
            audit.write("switch", call=4)
        self.assertEqual(self.lines(), before)
        audit.write("switch", call=5)
        self.assertEqual(verify(self.path)[2], [])

    def test_the_end_needs_a_hash_kept_elsewhere(self):
        kept = verify(self.path)[1]
        self.rewrite(self.lines()[:-1])
        self.assertEqual(verify(self.path)[2], [])
        self.assertIn("no line has the hash", verify(self.path, kept)[2][0])
        self.assertEqual(verify(self.path, digest(self.lines()[0].rstrip("\n")))[2], [])


if __name__ == "__main__":
    unittest.main()
