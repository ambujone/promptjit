"""The Hugging Face Space in spaces/demo/. It must be the page in docs/ as it is now and must run without other sites."""
import os
import re
import unittest

from . import make_space


def read(name):
    with open(os.path.join(make_space.SPACE, name), encoding="utf-8") as f:
        return f.read()


class Space(unittest.TestCase):
    def test_its_files_are_current(self):
        """If this fails run python3 -m tests.make_space."""
        for name, text in make_space.space_files().items():
            self.assertEqual(read(name), text, name)

    def test_it_loads_only_its_own_files(self):
        page = read("index.html")
        loaded = re.findall(r'src="([^"]+)"', page) + re.findall(r'<link [^>]*href="([^"]+)"', page)
        self.assertEqual(sorted(loaded), sorted(make_space.COPIES))
        for word in ("innerHTML", "@import", "url(", "fetch("):
            self.assertNotIn(word, page)

    def test_every_id_that_the_script_asks_for_is_on_the_page(self):
        page = read("index.html")
        asked = set(re.findall(r'\$\("([\w-]+)"\)', page))
        self.assertIn("kept", asked)
        self.assertEqual(asked - set(re.findall(r'id="([\w-]+)"', page)), set())

    def test_one_button_leads_to_github(self):
        page = read("index.html")
        self.assertEqual(re.findall(r'<a class="button[^>]*href="([^"]+)"', page), ["https://github.com/ambujone/promptjit"])
        for link in re.findall(r"<a [^>]*>", page):  # the frame of Hugging Face cannot show GitHub
            self.assertIn('target="_blank"', link)

    def test_the_card_is_one_that_hugging_face_takes(self):
        head = read("README.md").split("---\n")[1]
        self.assertIn("\nsdk: static\n", head)
        self.assertLessEqual(len(re.search(r"^short_description: (.*)$", head, re.M).group(1)), 60)


if __name__ == "__main__":
    unittest.main()
