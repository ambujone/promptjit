"""python3 -m promptjit config.json report [FILE.html]: one HTML page on the last 30 days, for somebody who has never heard of promptjit.

It reads the state folder, also while promptjit runs, and changes nothing there. The page needs no server and loads nothing. It holds
counts, dollars and the names of the groups from the config. It holds no prompt, no answer and no key, so a group without a name is
"Prompt 1". The money is counted as on the dashboard but from the calls of these days alone.
"""
import concurrent.futures
import html
import json
import os
import string
import time

from . import prompts, savings
from .check import TRIED, count, price_text, share
from .engine import Tally
from .forecast import LEAST, MOST, forecast
from .store import Store

PAGE = os.path.join(os.path.dirname(__file__), "report.html")
DAYS = 30
SHOWN = 8  # prompts with a row of their own in the list of checks, the busiest first


def make(folder, name_of, price, hourly, out):
    """Returns the page. name_of: fixed part of a prompt -> its name in the config, or None. out: tells the user what is not on the page."""
    now = time.time()
    today = time.localtime(now)
    since = time.mktime((today.tm_year, today.tm_mon, today.tm_mday - DAYS + 1, 0, 0, 0, 0, 0, -1))
    store = Store.reading(folder)
    try:
        first, days, groups = read(store, since, name_of, price, hourly)
        older = store.db.execute("SELECT 1 FROM calls WHERE time < ? AND served IN ('big', 'local') LIMIT 1", (since,)).fetchone()
        if not groups:
            raise ValueError(f"no call came in the last {DAYS} days, so there is nothing to show")
        idle = sorted((g for g in groups if g["phase"] != "live"), key=lambda g: (-(g["money"] or {}).get("big", 0), -g["calls"]))[:TRIED]
        for g in idle:
            g["answers"] = answers(store, g["id"], since)
    finally:
        store.close()
    if any(len(g["answers"]) >= LEAST for g in idle):
        out("Trying how much a tiny AI could take next. This can take a minute.")
        with concurrent.futures.ProcessPoolExecutor(TRIED) as pool:
            for g, found in zip(idle, pool.map(forecast, [g["answers"] for g in idle])):
                g["forecast"] = found
    if any(g["money"] is None for g in groups):
        out(savings.SET_PRICE)
    if any(g["unnamed"] for g in groups):
        out('"Prompt 1" is a prompt without a name. Name it in groups of your config to show the name.')
    return page(groups, idle, since if older else first, now, days, price, hourly)


def read(store, since, name_of, price, hourly):
    """(time of the first call, days with calls, the groups with calls since then and the busiest first)"""
    first, days, calls = store.days(since)
    totals, states, checks = store.totals(since), store.groups(), {}
    for group, key, wrong in store.checked(since):
        checks.setdefault(group, []).append((key, wrong))
    groups = []
    for number, (name, (n, local)) in enumerate(sorted(calls.items(), key=lambda c: -c[1][0]), 1):
        state = states[name]
        group, called = state["group"], name_of(state["fixed"])
        saved = savings.estimate(totals[name], n, (0, savings.EMPTY), group["phase"], state["train_seconds"], price, hourly)
        moves = [(before[1], move) for before, move in zip(group["moves"], group["moves"][1:])]
        groups.append(dict(id=name, name=called or f"Prompt {number}", unnamed=not called, calls=n, local=local, phase=group["phase"], limit=group["limit"],
                           tally=Tally(checks.get(name, [])), savings=saved, money=saved["money"], answers={}, forecast=None,
                           back=[m[3] for before, m in moves if before == "live" and m[1] != "live" and m[3] >= since],
                           now=(group["calls"] - group["moves"][-1][0], group["live_calls"] - group["live_unsure"], group["moves"][-1][3]) if group["phase"] == "live" else None))
    return first, days, groups


def answers(store, group, since):
    """{key: (message, answer)} of the latest answers of the big model, as forecast() takes them."""
    found = {}
    for key, request, answer in store.answers(group, since=since):
        if request is not None:
            found.pop(key, None)
            found[key] = request, answer
            if len(found) > MOST:
                del found[next(iter(found))]
    return {key: (prompts.split(json.loads(request))[1], answer) for key, (request, answer) in found.items()}


def date(seconds):
    t = time.localtime(seconds)
    return f"{t.tm_mday} {time.strftime('%B %Y', t)}"


def percent(x):
    return f"{100 * x:.1f}%"


def page(groups, idle, first, now, days, price, hourly):
    calls, local = sum(g["calls"] for g in groups), sum(g["local"] for g in groups)
    money, money_more = money_of(groups, price, hourly)
    error, error_more, rows = errors_of([g for g in groups if g["local"]])
    start, end = date(first), date(now)
    start = start[:-5] if start != end and start[-4:] == end[-4:] else start  # the year once
    with open(PAGE, encoding="utf-8") as f:
        return string.Template(f.read()).substitute(
            when=start if start == end else f"{start} to {end}", days=f"Calls came on {count(days, 'day')}.",
            saved="Saved at list price" if price and not any(g["savings"]["api_costs"] for g in groups) else "Saved", money=money, money_more=money_more, share=share(local, calls), width=f"{100 * local / calls:.1f}",
            share_more=f"It answered {local:,} of {count(calls, 'call')}. The big AI answered the rest.",
            error=error, error_more=error_more, rows=rows, next="".join(f"<li>{line}</li>" for line in next_of(groups, idle)), notes=notes_of(groups, price))


def money_of(groups, price, hourly):
    """(the money as the headline, the sum behind it)"""
    found = savings.total([g["savings"] for g in groups], price, hourly)["money"]
    if not found:
        return "No price yet", "The price of the big AI is not set, so this page shows no money."
    saved, alone = found["saved"], found["avoided"] + found["big"]
    if not any(g["local"] for g in groups):
        head = "Nothing yet"
        text = f"The big AI answered every call. That cost {savings.dollars(found['big'])}."
        return head, text + (f" Trials and training cost {savings.dollars(-saved)}." if saved <= -0.005 else "")
    text = (f"The big AI alone would have cost {savings.dollars(alone)}. The tiny AI did {savings.dollars(found['avoided'])} of that work. "
            f"Checks of its answers cost {savings.dollars(found['checks'])}")
    text += f" and its computer {savings.dollars(found['machine'])}." if hourly is not None else ". The computer that it runs on is not counted."
    if saved < 0:
        return f"{savings.dollars(-saved)} lost", text
    return savings.dollars(saved), text + (f" So the bill fell by {share(saved, alone)}." if alone else "")


def errors_of(groups):
    """(the headline, a sentence, the rows of the prompts) for the groups whose calls the tiny AI answered."""
    n, wrong = sum(g["tally"].calls for g in groups), sum(g["tally"].wrong for g in groups)
    if len(groups) == 1:
        return percent(wrong / n) if n else "No checks yet", "", row(groups[0])
    if not n:
        return "No checks yet", "No answer of the tiny AI was compared with the big AI yet." if groups else "The tiny AI gave no answers yet.", ""
    limits = sorted({g["limit"] for g in groups})
    text = f"{wrong:,} of {count(n, 'checked answer')} differed from the big AI. " + (
        f"The limit is {100 * limits[0]:g}%." if len(limits) == 1 else "Each prompt has a limit of its own.")
    rows = "".join(row(g) for g in groups[:SHOWN])
    if groups[SHOWN:]:
        rows += f"<p class=\"soft\">{count(len(groups) - SHOWN, 'more prompt')} with fewer calls.</p>"
    return percent(wrong / n), text, rows


def row(g):
    """One prompt: how often the tiny AI differed next to the limit, which is in the middle of the bar."""
    tally = g["tally"]
    if not tally.calls:
        verdict, text = "No checks yet", f"The tiny AI answered {count(g['local'], 'call')}."
    else:
        plain = percent(tally.wrong / tally.calls)
        verdict = "Over the limit" if tally.rate > g["limit"] else "Under the limit" if tally.bound() <= g["limit"] else "Under the limit so far"
        text = f"{tally.wrong:,} of {tally.calls:,} differed ({plain})"
        text += f", or {percent(tally.rate)} when near copies count once." if percent(tally.rate) != plain else "."
        if verdict == "Under the limit so far":
            text += f" With these checks it could be up to {percent(tally.bound())}."
    text += f" The mark in the bar is the limit of {100 * g['limit']:g}%."
    if g["back"]:
        text += f" The big AI took all calls back {'on' if len(g['back']) == 1 else count(len(g['back']), 'time') + ', the last on'} {date(g['back'][-1])}."
    width = min(100, 50 * tally.rate / g["limit"])
    return (f"<div class=\"row\"><p><b>{html.escape(g['name'])}</b> <span>{verdict}</span></p><div class=\"meter error\"><i style=\"width:{width:.1f}%\"></i><u></u></div>"
            f"<p class=\"soft\">{text}</p></div>")


def next_of(groups, idle):
    """What the tiny AI does now and what it could take next, one sentence or two for each prompt."""
    lines = []
    for g in [g for g in groups if g["phase"] == "live"][:TRIED]:
        after, sure, took = g["now"]
        lines.append(f"<b>{html.escape(g['name'])}</b> The tiny AI is at work. Since {date(took)} it answered {share(sure, after)} of {count(after, 'call')}. "
                     "The big AI keeps those that it is unsure about." if after else
                     f"<b>{html.escape(g['name'])}</b> The tiny AI just took over.")
    states = dict(shadow="A tiny AI is on trial now.", pending="A tiny AI passed its trial and waits for a yes.")
    for g in idle:
        found, big = g["forecast"], g["money"] and g["money"]["big"]
        text = f"The big AI answers all of it now. {states.get(g['phase'], '')}".strip()
        if found and found["taken"]:
            part = found["taken"] / found["asked"]
            low, high = (f"{found[end]:.0%}" for end in ("low", "high"))
            apart = "" if low == high else f", with a range from {low} to {high}"
            text += f" In a quick try on old answers a tiny AI could take {share(found['taken'], found['asked'])} of the calls{apart}. " + (
                f"{percent(found['rate'])} of its answers differed from the big AI." if found["rate"] else "None of its answers differed from the big AI.")
            text += f" That is {savings.dollars(part * big)} of the {savings.dollars(big)} that the big AI cost here." if big else ""
        elif found:
            text += " A quick try on old answers found nothing that a tiny AI could take yet."
        elif len(g["answers"]) < LEAST:
            text += f" It is too early to say what a tiny AI could take. That needs {LEAST} different messages. This prompt has {len(g['answers']):,}."
        else:
            text += " A quick try cannot tell what a tiny AI could take, because too few answers come again."
        lines.append(f"<b>{html.escape(g['name'])}</b> {text}")
    return lines


def notes_of(groups, price):
    """How the money was counted."""
    tokens = [g["savings"]["big_tokens"] for g in groups]
    paid, costed, guessed = sum(t["calls"] for t in tokens), sum(g["savings"]["api_costs"] for g in groups), sum(t["guessed"] for t in tokens)
    notes = []
    if price and costed < paid:
        notes.append(f"The money is an estimate at the list price of {price_text(price['input'])} for one million tokens in and {price_text(price['output'])} out.")
    if costed:
        notes.append(f"The big AI reported the cost of {costed:,} of {count(paid, 'call')}.")
    if guessed:
        notes.append(f"The tokens of {count(guessed, 'call')} were counted from the length of the text.")
    missing = sum(g["local"] for g in groups if g["money"] is None)
    if missing and any(g["money"] for g in groups):
        notes.append(f"{count(missing, 'answer')} of the tiny AI are not in the money because no call to the big AI shows their cost.")
    return " ".join(notes)
