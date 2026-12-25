"""Writes the recorded results that the web page in docs/ shows. Run it after a change of the rules, the demo or the dashboard.

    python3 -m tests.make_site

docs/run.js               the recorded run, one letter for each call, and what other error limits do
docs/dashboard/           the dashboard itself with the history of the same run
docs/check/data.js        the made-up calls of `promptjit check --sample` and the list prices

Everything comes from the real engine. tests/test_site.py fails when a file is old.
"""
import json
import os

from promptjit import check, demo, prices
from promptjit.proxy import PAGE
from . import models

DOCS = os.path.join(os.path.dirname(__file__), os.pardir, "docs")
LIMITS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)  # percent
ORDERS = 200  # as in tests/measure.py


def letter(phase, call, group, answered):
    """What happened to one call. The page colors it by this letter."""
    if phase == "shadow":
        doubt = call["doubt"]
        if doubt is None or doubt > group.threshold:
            return "u"                         # trial: the small model is unsure
        return "x" if call["wrong"] else "a"   # trial: it is sure and its answer differs or agrees
    if not answered:
        return "b"                             # the big model answered
    if "key" not in call:
        return "s"                             # the small model answered
    return "w" if call["wrong"] else "c"       # the same, and compared: it differs or agrees


def run():
    """The recorded run from the first trial on. Before it the big model answered every call."""
    letters, local = [], 0

    def watch(phase, call, group):
        nonlocal local
        letters.append(letter(phase, call, group, group.local > local))
        local = group.local

    group = demo.play(watch=watch)["groups"][0]
    moves = {m["phase"] + str(i): m["call"] for i, m in enumerate(group["moves"])}
    first = moves["shadow1"]
    assert set(letters[:first]) == {"b"}
    return dict(before=first, calls="".join(letters[first:]), takeover=moves["live2"], change=group["notes"][0]["call"],
                back=moves["waiting3"], trial=moves["shadow4"], again=moves["live5"], end=group["calls"])


def at_limit(percent, home):
    """The takeover with another limit, as in "Try the rules without a model" in the README.

    Returns in how many random orders the small model takes over. For these it gives the share of the unused
    calls that it would answer and the share of those answers that differ from the big model's (medians).
    """
    kept, differ = [], []
    for seed in range(ORDERS):
        group, _, rest = models.recorded_start(home, seed, limit=percent / 100)
        if group.phase == "live":
            sure = [wrong for _, doubt, wrong in rest if doubt <= group.threshold]
            kept.append(len(sure) / len(rest))
            differ.append(sum(sure) / len(sure))
    middle = len(kept) // 2
    return dict(limit=percent, takes_over=len(kept), kept=round(sorted(kept)[middle], 4), differ=round(sorted(differ)[middle], 4))


def run_file(limits):
    return ("// Made by tests/make_site.py from the recorded answers. Do not edit.\nconst RUN = " + json.dumps(run()) +
            ";\nconst LIMITS = " + json.dumps(limits) + ";\n").replace("}, {", "},\n  {")


def rounded(value):
    """The last digits of a float can differ between computers."""
    if isinstance(value, dict):
        return {k: rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [rounded(v) for v in value]
    return round(value, 5) if isinstance(value, float) else value


SITE = "https://ambujone.github.io/promptjit/"
TITLE = "Watch a tiny AI take over the work"
DESCRIPTION = ("You see who answers each message, how much work the tiny AI does and its error against your limit. "
               "In this recorded run it answered 259 of 300 bank messages after it took over.")
HEAD = f"""<title>{TITLE} | promptjit</title>
<link rel="canonical" href="{SITE}dashboard/">
<meta name="description" content="{DESCRIPTION}">
<meta property="og:type" content="website">
<meta property="og:url" content="{SITE}dashboard/">
<meta property="og:title" content="{TITLE}">
<meta property="og:description" content="{DESCRIPTION}">
<meta property="og:image" content="{SITE}og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="Save 55% of the AI bill. Own the tiny AI. Rent the big one only for the hard work. A small glowing sun next to a huge blue planet.">
<meta name="twitter:card" content="summary_large_image">"""
NOSCRIPT = f"""  </header>
  <noscript><p>You can watch a tiny AI take over the work here once JavaScript is on. <a href="https://github.com/ambujone/promptjit/blob/main/docs/results.md#result-of-a-real-run">The table on GitHub</a> has the same run.</p></noscript>"""


def dashboard_files():
    """The dashboard asks for history. A web server without Python needs the ending to send the right type.

    The copy on the web also gets the tags that search engines and link previews read.
    """
    with open(PAGE, encoding="utf-8") as f:
        page = f.read()
    for old in ('fetch("history"', "<title>promptjit</title>", "  </header>"):
        assert page.count(old) == 1, old
    page = page.replace('fetch("history"', 'fetch("history.json"')
    page = page.replace("<title>promptjit</title>", HEAD).replace("  </header>", NOSCRIPT)
    return {"index.html": page,
            "history.json": json.dumps(rounded(demo.play()), separators=(",", ":")) + "\n"}


def check_data():
    """A script and no data file, because the page may ask for nothing once it is loaded."""
    with open(check.SAMPLE, encoding="utf-8") as f:
        sample = f.read()
    listed = dict(date=prices.DATE, long=prices.LONG, write=prices.WRITE, prices=prices.PRICES)
    listed["not"] = prices.NOT
    return "// Made by tests/make_site.py from promptjit/sample.jsonl and promptjit/prices.py. Do not edit.\n" \
        f"const SAMPLE = {json.dumps(sample)};\nconst LIST = {json.dumps(listed)};\n"


def main():
    home = models.recorded()["home"]
    files = {"run.js": run_file([at_limit(percent, home) for percent in LIMITS])}
    files.update({"dashboard/" + name: text for name, text in dashboard_files().items()})
    files["check/data.js"] = check_data()
    os.makedirs(os.path.join(DOCS, "dashboard"), exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(DOCS, name), "w", encoding="utf-8") as f:
            f.write(text)
        print(f"docs/{name}: {len(text.encode()):,} bytes")


if __name__ == "__main__":
    main()
