"""Writes the Hugging Face Space in spaces/demo/ from the web page in docs/. Run it after a change of the page.

    python3 -m tests.make_space

It takes the recording, the sliders for the bill, the planet and the look from the page as they are. The text around
them is here. tests/test_space.py fails when a file is old.
"""
import os
import re

from . import make_site

SPACE = os.path.join(make_site.DOCS, os.pardir, "spaces", "demo")
COPIES = ("favicon.svg", "planet.js", "run.js")

HEAD = """<!DOCTYPE html>
<!-- Made by tests/make_space.py from docs/index.html. Do not edit. -->
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>86% of the work moved to a tiny AI</title>
<meta name="description" content="Press play and watch a tiny AI take over the easy work. Then see what you could be losing every year.">
<meta name="theme-color" content="#04060d">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
"""
STYLE = """
  /* Only here: the first screen has the number and the recording. */
  .hero .wrap { padding-bottom: 150px; }
  .hero::after { background: linear-gradient(#0f0f1100, var(--bg)); }
  .brand { display: flex; align-items: center; gap: 8px; margin: 0; padding: 14px 0 4px; font-size: 20px; font-weight: 800; letter-spacing: -0.02em; }
  .brand svg { width: 26px; height: 26px; }
  h1 { display: flex; align-items: center; gap: 20px; font-size: clamp(26px, 4vw, 44px); line-height: 1.02; }
  h1 b { flex: none; font-size: clamp(88px, 11vw, 136px); margin: 0 0 0 -0.045em; }
  h1 span { max-width: 9em; }
  .hero .lede { margin: 6px 0 0; max-width: none; }
  main > #demo { position: relative; margin-top: -132px; padding: 0; }
  @media (max-width: 760px) {
    h1 { gap: 10px; }
    .hero .lede { font-size: 16px; }
    .bar { padding: 8px 16px; font-size: 14px; }
    .told > div { order: 0; }
  }
</style>
</head>
<body>
"""
TOP = """<header class="hero">
<canvas id="sky" aria-hidden="true"></canvas>
<div class="wrap">
<p class="brand">%s promptjit</p>
<h1><b>86%%</b> <span>of the work moved to a tiny AI</span></h1>
<p class="lede">Each square is one message from a bank customer. The tiny AI answered 259 of 300 after it took over.</p>
</div>
</header>

<main class="wrap">
<section id="demo" aria-label="The recording">
"""
AFTER_DEMO = """</section>

<section id="bill" aria-labelledby="bill-title">
<h2 id="bill-title">What do you lose without it?</h2>
<p class="sub">You pay the big AI for work that a tiny one could do. Move the two sliders to your numbers.</p>
"""
END = """</section>

<section class="last" aria-labelledby="last-title">
<h2 id="last-title">Own the tiny AI.</h2>
<p class="sub">Rent the big one only for the hard work. promptjit is free and open source. You still pay your AI company for the calls that the tiny AI does not take.</p>
<p class="cta"><a class="button primary" href="https://github.com/ambujone/promptjit">Get promptjit free</a></p>
</section>

<footer>
<p>Recorded on 2026-12-16. <a href="https://github.com/ambujone/promptjit/blob/main/docs/results.md">How each test ran</a>.
  The messages are from <a href="https://github.com/PolyAI-LDN/task-specific-datasets">Banking77</a> (CC BY 4.0). These are examples on public data and not customers.</p>
</footer>
</main>
<script src="planet.js"></script>
<script src="run.js"></script>
<script>
{
"""


def docs(name):
    with open(os.path.join(make_site.DOCS, name), encoding="utf-8") as f:
        return f.read()


def cut(text, start, end):
    """The text from start up to end. Both must be there once, so that a change of the page cannot go unseen."""
    assert text.count(start) == 1, start
    at = text.index(start)
    assert text.count(end, at) == 1, end
    return text[at:text.index(end, at)]


def space_files():
    page = docs("index.html")
    logo = re.search(r'<a class="brand"[^>]*>(<svg.*?</svg>)', page).group(1)
    bill = cut(page, "const BILLS = ", '$("copy").onclick')
    bill = bill.replace(cut(bill, "  const note = ", '  $("own").style.width'), "")  # the message for the developer
    html = "".join([
        HEAD, cut(page, "<style>", "</style>").rstrip("\n"), "\n", STYLE, TOP % logo,
        cut(page, '<div class="stage" id="stage">', '<p class="muted">Recorded on '), AFTER_DEMO,
        cut(page, '<div class="stage bill">', '<div class="stage ask"'), END,
        cut(page, "const $ = id", '$("go").onclick'), "show();\n\n", bill, "bill();\n\n",
        cut(page, "// The sun is the tiny AI", "</script>\n</body>"), "</script>\n</body>\n</html>\n"])
    assert html.count("[w - 62, 118]") == 1
    html = html.replace("[w - 62, 118]", "[w - 46, 30]")  # on a phone the sun stays above the number
    # Hugging Face shows the page in a frame and GitHub does not open in one.
    html = html.replace('href="https://', 'target="_blank" rel="noopener" href="https://')
    return {"index.html": html, **{name: docs(name) for name in COPIES}}


def main():
    for name, text in space_files().items():
        with open(os.path.join(SPACE, name), "w", encoding="utf-8") as f:
            f.write(text)
        print(f"spaces/demo/{name}: {len(text.encode()):,} bytes")


if __name__ == "__main__":
    main()
