"""The web page in docs/. Its recorded results must be those of the rules as they are now."""
import json
import os
import re
import unittest

from . import make_site, models


def read(name):
    with open(os.path.join(make_site.DOCS, name), encoding="utf-8") as f:
        return f.read()


class Files(unittest.TestCase):
    """If one of these fails run python3 -m tests.make_site."""

    @classmethod
    def setUpClass(cls):
        cls.text = read("run.js")
        cls.recorded, cls.limits = (json.loads(found) for found in re.findall(r"^const \w+ = (.*?);$", cls.text, re.S | re.M))

    def test_the_recorded_run_is_current(self):
        self.assertEqual(self.text, make_site.run_file(self.limits))

    def test_the_other_limits_are_current(self):
        """Two of them, because all take 20 seconds."""
        home = models.recorded()["home"]
        self.assertEqual([r["limit"] for r in self.limits], list(make_site.LIMITS))
        for row in self.limits:
            if row["limit"] in (5, 12):
                self.assertEqual(row, make_site.at_limit(row["limit"], home))

    def test_the_dashboard_is_current(self):
        files = make_site.dashboard_files()
        self.assertEqual(read("dashboard/index.html"), files["index.html"])
        self.assertEqual(json.loads(read("dashboard/history.json")), json.loads(files["history.json"]))


if __name__ == "__main__":
    unittest.main()
