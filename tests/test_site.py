"""The web page in docs/. Its recorded results must be those of the rules as they are now."""
import json
import os
import re
import unittest
from collections import Counter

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

    def test_the_text_of_the_page_has_the_numbers_of_the_run(self):
        run, page = self.recorded, read("index.html")
        def counts(start, end):
            return Counter(run["calls"][start - run["before"]:end - run["before"]])
        for trial, sure, differ in ((counts(run["before"], run["takeover"]), 1043, 34), (counts(run["trial"], run["again"]), 799, 21)):
            self.assertEqual((sum(trial.values()), trial["a"] + trial["x"], trial["x"]), (1200, sure, differ))
        served = counts(run["takeover"], run["change"] - 1), counts(run["again"], run["end"])
        self.assertEqual([(c["s"] + c["c"] + c["w"], sum(c.values())) for c in served], [(259, 300), (177, 272)])
        self.assertEqual(run["back"] - run["change"] + 1, 29)
        for text in ("1,043 of 1,200", "34 of those", "259 of the next 300", "29 messages after", "177 of 272"):
            self.assertIn(text, page)


class Readme(unittest.TestCase):
    def test_its_links_work_on_pypi_too(self):
        """PyPI shows the README as the page of the package. A link to a file beside it leads nowhere there."""
        with open(os.path.join(make_site.DOCS, "..", "README.md"), encoding="utf-8") as f:
            readme = f.read()
        self.assertEqual(re.findall(r'\]\((?!https://|#)[^)]*\)|src="(?!https://)[^"]*"', readme), [])
        for path in re.findall(r"ambujone/promptjit/(?:(?:blob|tree)/)?main/([^)#\"\s]+)", readme):
            self.assertTrue(os.path.exists(os.path.join(make_site.DOCS, "..", path)), path)


class Page(unittest.TestCase):
    def test_it_loads_nothing_from_elsewhere(self):
        page = read("index.html")
        loaded = re.findall(r'(?:src|srcset)="([^"]+)"', page) + re.findall(r'<link rel="(?!canonical)[^>]*href="([^"]+)"', page)
        self.assertEqual(sorted(loaded), ["favicon.svg", "planet.js", "run.js"])
        for word in ("innerHTML", "@import", "url(", "fetch("):
            self.assertNotIn(word, page)

    def test_the_top_says_what_it_costs(self):
        page = read("index.html")
        free = page.index("promptjit is free and open source.</b> You can read it, change it and keep it. You still pay your AI company")
        self.assertLess(page.index("<h1>Build a tiny AI that you <b>own</b></h1>"), free)
        self.assertLess(free, page.index('<p class="cta">'))

    def test_the_questions_for_search_engines_are_those_on_the_page(self):
        page = read("index.html")
        faq = next(d for d in map(json.loads, re.findall(r'<script type="application/ld\+json">(.*?)</script>', page, re.S)) if d["@type"] == "FAQPage")
        shown = re.findall(r"<summary>(.*?)</summary>\n<p>(.*?)</p>", page)
        self.assertEqual([(q["name"], q["acceptedAnswer"]["text"]) for q in faq["mainEntity"]], shown)


if __name__ == "__main__":
    unittest.main()
