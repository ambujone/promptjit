"""Old calls of the big model: which prompts repeat and their answers as the first training data.

    python3 -m promptjit check FILE...               shows it and changes nothing
    python3 -m promptjit config.json import FILE...  keeps the answers for training

Calls are grouped as the proxy groups them. See logs.py for the kinds of file.
"""
import collections
import hashlib
import json
import os
import shlex
import sys
import time

from . import COMMAND, prices, prompts, savings
from .engine import CHECK_RATE
from .forecast import LIMIT, MOST, REPEATS, answers_needed, forecasts
from .logs import ANTHROPIC_BATCH, OPENAI_BATCH, plain
from .redact import Redactor
from .train import AFTER, LATEST

SAMPLE = os.path.join(os.path.dirname(__file__), "sample.jsonl")  # made-up calls of a made-up shop
DAY = 24 * 60 * 60
OLD = 60  # days after which `check` calls its list prices old
SHOWN = 15  # prompts in the table
TRIED = 3   # the busiest prompts that get a forecast
DIFFER = 3  # messages of each prompt that are shown with both answers
EXAMPLE = ('{"messages": [{"role": "system", "content": "Sort the message."}, {"role": "user", "content": "I lost my card"}, '
           '{"role": "assistant", "content": "card_lost"}]}')
WHY = {"tools": ("uses tools", "use tools"), "several answers": ("asks for several answers", "ask for several answers"),
       "token probabilities": ("asks for token probabilities", "ask for token probabilities"),
       "images or audio": ("sends images or audio", "send images or audio"), "no fixed prompt": ("has no fixed prompt", "have no fixed prompt"),
       "not a chat": ("is not a chat with the roles system, user and assistant", "are not chats with the roles system, user and assistant")}


def grouped(calls, model=None):
    """Yields (call, request, group, fixed, key) for each call, or (call, request, None, reason, None) for one that only the big
    model can answer. model: the one the proxy adds to a request without one."""
    for call in calls:
        request = call.request if model is None or "model" in call.request else dict(call.request, model=model)
        parts = prompts.split(request)
        if parts is None:
            yield call, request, None, prompts.big_only(request), None
        else:
            yield call, request, prompts.group_id(request, parts[0]), parts[0], prompts.message_key(parts[1])


def can_train(separate, after=AFTER):
    """yes: training starts by itself. by hand: enough for a training the user starts. not yet: too few."""
    return "yes" if separate >= after else "by hand" if separate >= LATEST else "not yet"


def count(n, one, many=None):
    return f"{n:,} {one if n == 1 else many or one + 's'}"


def kinds_text(kinds):
    """': Langfuse' or ': 80 from Langfuse and 20 from LiteLLM'"""
    parts = [f"{n:,} from {kind}" for kind, n in kinds.most_common()] if len(kinds) > 1 else [kind for kind in kinds if kind]
    return ": " + joined(parts) if parts else ""


def left_out(left):
    return [count(n, *words) for words, n in left.most_common()]


def joined(parts):
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]


def share(part, whole):
    return f"{100 * part / whole:.0f}%" if whole else "0%"


def why_big(reasons):
    """'80 use tools and 3 have no fixed prompt'"""
    return joined([f"{n:,} {WHY[reason][n != 1]}" for reason, n in reasons.most_common()])


def priced(call, price, own={}):
    """(dollars, the price, guessed) of one call. The price is "log" for the cost in the log, "yours" for the price that the user gave for all
    models, ("yours", model) for the one of this model or the name of the model in the list prices. own: {model: price} of the user.

    A call without token counts is counted from its text and is guessed. One that has no answer either probably failed and has no price.
    """
    messages, name = call.request.get("messages"), prices.name_of(call.request.get("model"))
    if call.cost is not None:
        return call.cost, "log", False
    source, model = "yours", call.request.get("model")
    if isinstance(model, str) and model in own:
        price, source = own[model], ("yours", model)
    if not price and not name or call.usage is None and call.answer is None or \
            not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return None, None, False
    *tokens, guessed = savings.tokens(call.usage, messages, call.answer)
    if price:
        return savings.price_of(price, tokens), source, bool(guessed)
    cost = prices.cost(name, tokens, call.cached, call.kind in (OPENAI_BATCH, ANTHROPIC_BATCH))
    return cost, name if cost is not None else None, bool(guessed) and cost is not None


def check(calls, broken, paths, price=None, out=print, days=None, left=None, own=None):
    """Prints which prompts in old calls repeat and if they have enough answers to train.

    price: {"input", "output"} dollars for one million tokens, for calls whose log has no cost. Or None for the list price.
    own: {model: such a price} for the calls of single models.
    days: the days that the log holds, or None to take them from the times in it.
    left: what the reading of the calls left out, as logs.read() counts it.
    It is an error when no call could be read.
    """
    own = own or {}
    groups, reasons, total = {}, collections.Counter(), dict(calls=0, tokens=0, cost=0.0)
    with_tokens = with_cost = False
    guessed, first, last, timed, used = 0, None, None, 0, collections.Counter()  # used: the calls of each price
    tokens_in = cached = 0  # of the calls that count at the price
    kinds, unlisted = collections.Counter(), collections.Counter()  # unlisted: the calls of each model without a list price
    for call, request, group, fixed, key in grouped(calls):
        tokens = sum(call.usage.values()) if call.usage else 0
        cost, source, guess = priced(call, price, own)
        total["calls"] += 1
        kinds[call.kind] += 1
        total["tokens"] += tokens
        total["cost"] += cost or 0
        with_tokens |= call.usage is not None
        with_cost |= cost is not None
        guessed += guess
        used[source] += 1
        if source is None and not price and isinstance(model := call.request.get("model"), str) and model and not prices.name_of(model):
            unlisted[" ".join(model.split())[:60]] += 1
        if (source == "yours" or isinstance(source, tuple)) and call.usage:
            tokens_in += call.usage["prompt_tokens"]
            cached += call.cached[0]
        if call.time is not None:
            first, last, timed = min(call.time, first or call.time), max(call.time, last or call.time), timed + 1
        if group is None:
            reasons[fixed] += 1
            continue
        model = request.get("model")
        g = groups.setdefault(group, dict(fixed=fixed, model=model if isinstance(model, str) else None, calls=0, keys=set(), tokens=0, cost=0.0, known=False, missing=0,
                                          answered=0.0, answers={}))
        g["calls"] += 1
        g["tokens"] += tokens
        g["cost"] += cost or 0
        g["known"] |= cost is not None
        if call.answer is None:
            g["missing"] += 1
        else:
            g["answered"] += cost or 0
            g["keys"].add(key)
            g["answers"].pop(key, None)  # the latest answer counts and goes last
            g["answers"][key] = (prompts.split(request)[1], call.answer)
            if len(g["answers"]) > MOST:
                del g["answers"][next(iter(g["answers"]))]

    if not total["calls"]:
        if left and not broken:
            raise ValueError(f"these files hold no call that counts, only {joined(left_out(left))}.")
        why = broken[0] if broken else "nothing is in " + " ".join(paths)
        says = (f"no call could be read ({why}). check wants one call as JSON on each line, "
                f"such as {EXAMPLE}")
        if any(plain(path) for path in paths):
            says += (f"\nFor a file of your own records there is: {COMMAND} check records.csv "
                     "--question COLUMN --answer COLUMN")
        raise ValueError(says)
    if paths == [SAMPLE]:
        out("You see here how much work a tiny AI could take from a shop. The calls are made up. Your own calls give your own numbers.")
    out(f"Read {count(total['calls'], 'call')} from {count(len(paths), 'file')}{kinds_text(kinds)}.")
    if left:
        out("Left out on purpose:")
        for line in left_out(left):
            out(f"  {line}")
    if broken:
        out(f"{count(len(broken), 'line')} could not be read:")
        for line in broken[:5]:
            out(f"  {line}")
        if len(broken) > 5:
            out(f"  and {len(broken) - 5:,} more")

    ranked = sorted(groups.values(), key=lambda g: (-g["calls"], -len(g["keys"])))
    repeat = [g for g in ranked if g["calls"] > 1]
    models = len({g["model"] for g in ranked}) > 1
    if repeat:
        out("")
        out("Prompts that repeat with the busiest first. Messages that differ only in numbers or names count once.")
        head = ["calls", "messages"] + ["tokens"] * with_tokens + ["spend"] * with_cost + ["can train", "prompt"]
        rows = []
        for g in repeat[:SHOWN]:
            rows.append([f"{g['calls']:,}", f"{len(g['keys']):,}"] + [short(g["tokens"])] * with_tokens +
                        [savings.dollars(g["cost"]) if g["known"] else "unknown"] * with_cost + [can_train(len(g["keys"])), name(g, models)])
        table([head] + rows, out)
        rest = repeat[SHOWN:]
        if rest:
            out(f"  and {count(len(rest), 'more prompt')} with {count(sum(g['calls'] for g in rest), 'call')}")
        out(f"can train: yes means {AFTER:,} or more separate messages with an answer. Training then starts by itself.")
        out(f"by hand means {LATEST} to {AFTER - 1:,}. That is enough for a training that you start. not yet means fewer.")
        out(f'With "train": {{}} in the config a word model starts to train by itself at {LATEST}. It fits short answers such as labels.')
    once = len(ranked) - len(repeat)
    if once:
        out(f"{count(once, 'prompt')} came only once.")
    missing = sum(g["missing"] for g in ranked)
    if missing:
        out(f"{count(missing, 'call')} in these prompts {'has' if missing == 1 else 'have'} no whole answer in the log. "
            "The answer was cut off, it called a tool or the call failed.")
    if reasons:
        n = sum(reasons.values())
        out(f"Only the big model can answer {count(n, 'call')} ({share(n, total['calls'])}): {why_big(reasons)}.")
        if 2 * reasons["no fixed prompt"] > total["calls"]:
            out("promptjit finds repeated work by the system prompt. "
                "Move the part that is the same in each call from the user message to a system message.")

    ready = [g for g in ranked if can_train(len(g["keys"])) != "not yet"]
    line = f"Prompts that could train hold {share(sum(g['calls'] for g in ready), total['calls'])} of the calls"
    if with_cost:
        line += f" and {share(sum(g['cost'] for g in ready), total['cost'])} of the spend"
    elif with_tokens:
        line += f" and {share(sum(g['tokens'] for g in ready), total['tokens'])} of the tokens"
    out("")
    out(line + ".")
    if repeat and not ready:
        out(f"The most separate messages of one prompt are {max(len(g['keys']) for g in ranked):,} and a training needs {LATEST}. "
            "Near copies, such as the same text with other numbers, count once.")
    changing = prompts.changing([g["calls"] for g in ranked])
    if changing:
        out(f"{count(changing, 'call')} of {total['calls']:,} came with a system prompt that is hardly ever used again. {prompts.CHANGING}")
    if ranked and not ready and not changing:
        most = max(ranked, key=lambda g: len(g["keys"]))
        out(f'To train a tiny AI on "{name(most, models)}" promptjit needs {LATEST - len(most["keys"]):,} more calls with new messages. Another number or name makes no new one.')
    if guessed:
        out(f"{count(guessed, 'call')} had no token counts in the log. {'Its' if guessed == 1 else 'Their'} tokens were counted from the text.")
    moved = saved = (0.0, 0.0, 0.0)
    if ready:
        moved, saved = show_forecast(ready[:TRIED], models, with_cost, out, made_up=paths == [SAMPLE])
    asked, unknown = days, "This log does not say how many days it holds"
    if days is None and timed >= 0.9 * total["calls"]:
        days = (last - first) / DAY
        if days < 1:
            days, unknown = None, "This log holds less than a day"
    again = f"{COMMAND} check " + (f"--price {price['input']:g} {price['output']:g} " if price else "" if with_cost else "--price 2.50 10 ") + \
        "".join(f"--price {shlex.quote(model)} {p['input']:g} {p['output']:g} " for model, p in own.items()) + \
        (f"--days {asked:g} " if asked else "" if days else "--days 30 ") + files(paths)
    out("")
    show_result(total["calls"], moved, total["cost"] if with_cost else None, saved, days, used, price, own, out)
    if unlisted:
        names = [f"{model} ({count(n, 'call')})" for model, n in unlisted.most_common(TRIED)]
        more = [count(len(unlisted) - TRIED, "more model")] if len(unlisted) > TRIED else []
        out(f"  promptjit knows no list price for {joined(names + more)} and does not guess one.")
        out(f"  To add {'it' if len(unlisted) == 1 else 'one'} give your own price for one million tokens in and out: --price {shlex.quote(next(iter(unlisted)))} 2.50 10")
    if with_cost:
        if tokens_in and cached / tokens_in >= 0.01:
            out(f"  The big model read {share(cached, tokens_in)} of the tokens in from its cache, which costs less. "
                "They count at the full price here, so you pay less than this.")
        if not days:
            out("")
            out(f"{unknown}, so there is no sum for a year. Run it again with your number of days in place of 30:")
            out(f"  {again}")
    elif price is None and paths != [SAMPLE]:
        out("")
        out("This log does not say what the calls cost. To see what you pay in a year and what could move, run it again with")
        out("the price of your big model in dollars for one million tokens in and out in place of 2.50 and 10" +
            ("" if days else " and your number of days in place of 30") + ":")
        out(f"  {again}")
    if paths == [SAMPLE]:
        out("")
        out(f"All of this was made-up data. To see your own calls: {COMMAND} check calls.jsonl")
    elif ready:
        out("")
        out("Next put promptjit in front of your app and train on these answers. The big model answers every call until a tiny AI has passed its test:")
        out(f"  {COMMAND} new {address_of(ready[0]['model'])}")
        out(f"  {COMMAND} my-config.json import {files(paths)}")


def address_of(model):
    """The address and the name of the big model as `new` takes them. Capitals stand for what the log does not say."""
    model = model or "MODEL"
    start = "https://openrouter.ai/api" if "/" in model else "https://api.anthropic.com" if model.startswith("claude") else \
        "https://api.openai.com" if model.startswith("gpt-") else None
    return f"{start}/v1 {model}" if start else f"ADDRESS {model}"


def files(paths):
    """The files as the user types them again."""
    return "--sample" if paths == [SAMPLE] else " ".join(f'"{path}"' if " " in path else path for path in paths)


def show_result(calls, moved, paid, saved, days, used, price, own, out):
    """Prints the figures that someone who pays the bill wants to see.

    moved and saved: the calls that a tiny AI could take and their dollars, each as (mean, low, high). paid: the dollars of all calls or None if no cost is known.
    days: the days that the log holds or None. used: how many calls had which price, as priced() names it. price and own: those that the user gave.
    """
    def money(value):
        value = value * 365 / days if days else value
        return (savings.dollars(value) if value < 100 else f"${value:,.0f}") + (" a year" if days else " for this log")
    time = "day" if days and days < 1.5 else f"{days:,.0f} days" if days else ""
    rows = [("calls", f"{calls:,}" + (f" in {time.replace('day', '1 day') if time == 'day' else time}" if days else "")),
            ("a tiny AI could take", f"{moved[0]:,.0f} ({share(moved[0], calls)}{spread(moved, calls)})" if moved[0] else "none that this check could find yet")]
    if paid is not None:
        rows.append(("bill now", money(paid)))
        less = [part * (1 - CHECK_RATE) for part in saved]
        if less[0]:
            rows.append(("bill then", f"{money(paid - less[0])}, {share(less[0], paid)} less{spread(less, paid)}"))
        rows += [("price" if i == 0 else "", text) for i, text in enumerate(price_lines(used, price, own))]
    out("The result:")
    for name, text in rows:
        out(f"  {name:<22}{text}")
    if moved[0]:
        out("  The share is a forecast for the prompts tried above and all others count as zero. promptjit tests a tiny AI on new calls before it takes any.")
    if paid is not None and saved[0]:
        out(f"  The bill then still pays the big model for {CHECK_RATE:.0%} of the moved calls to check the tiny AI. Your machine is not in it.")
    if paid is not None and days:
        out(f"  A year assumes that every day is like the {time} in this log.")
    if paid is not None and used[None]:
        out(f"  The bill holds {calls - used[None]:,} of the {count(calls, 'call')}. For the {'other one' if used[None] == 1 else f'other {used[None]:,}'} no cost is known.")


def price_lines(used, price, own):
    """Where the dollars come from, one text for each price that was used."""
    listed = [(name, n) for name, n in used.most_common() if name not in ("log", "yours", None) and not isinstance(name, tuple)]
    lines = [f"the cost in your log for {count(used['log'], 'call')}"] * bool(used["log"])
    if used["yours"]:
        lines.append(f"yours for {count(used['yours'], 'call')}: {price_text(price['input'])} in and {price_text(price['output'])} out for one million tokens")
    for source, n in used.items():
        if isinstance(source, tuple):
            asked, said = (price_text(own[source[1]][part]) for part in ("input", "output"))
            lines.append(f"yours of {' '.join(source[1].split())[:60]} for {count(n, 'call')}: {asked} in and {said} out for one million tokens")
    for name, n in listed[:SHOWN]:
        asked, said, read = (price_text(x) for x in prices.PRICES[name])
        lines.append(f"list price of {name} for {count(n, 'call')}: {asked} in, {read} from the cache and {said} out for one million tokens")
    if len(listed) > SHOWN:
        lines.append(f"list price of {count(len(listed) - SHOWN, 'more model')} for {count(sum(n for _, n in listed[SHOWN:]), 'call')}")
    if listed:
        lines.append(f"The list prices are of {prices.DATE}. Calls that came in a batch count half.")
        age = (time.time() - time.mktime(time.strptime(prices.DATE, "%Y-%m-%d"))) / DAY
        if age > OLD:
            lines.append(f"They are {age:,.0f} days old. Update promptjit or give the price of today with --price")
    return lines


def show_forecast(groups, models, with_cost, out, made_up=False):
    """Prints how much of the busiest prompts a tiny AI could take, tried on old answers that it had not seen.

    Returns the calls and the dollars that they cost, each as (mean, low, high)."""
    out("")
    out("How much of it could a tiny AI take? Trying it on your old answers. This can take a minute or two.")
    found = forecasts([g["answers"] for g in groups])
    rows, saved = [["could take", "range", "wrong", "tried on"] + ["moves"] * with_cost + ["prompt"]], [[0.0] * 3, [0.0] * 3]
    for g, f in zip(groups, found):
        part = f["taken"] / f["asked"] if f else 0
        for total, whole in zip(saved, (g["calls"] - g["missing"], g["answered"])):
            for i, x in enumerate((part, f["low"], f["high"]) if f else ()):
                total[i] += x * whole
        rows.append([share(f["taken"], f["asked"]) if f else "cannot tell", f"{f['low']:.0%} to {f['high']:.0%}" if part else "", f"{100 * f['rate']:.1f}%" if part else "", f"{f['asked']:,}" if f else ""] +
                    [("" if not f else savings.dollars(part * g["answered"]) if g["known"] else "unknown")] * with_cost + [name(g, models)])
    table(rows, out)
    if any(found):
        out(f"could take: the mean of many trials played on your old answers. A trial must prove that at most {LIMIT:.0%} are wrong and one that "
            "fails takes 0%.")
        out("range: on public jobs the share that a word model then took was inside this range in 3 of 4 runs.")
        if with_cost:
            out("moves: what those calls cost you in this log.")
        out("wrong: how often its answer was not the one in your log, in the trials that it passed.")
        show_differ([(f"{count(len(f['differ']), 'message')} of {f['asked']:,}: {name(g, models)}", f["differ"])
                     for g, f in zip(groups, found) if f and f["differ"]], made_up, out)
    for g, f in zip(groups, found):
        if f and f["missed"]:
            missed = " and ".join(f'{part:.0%} of those with the answer "{answer[:60]}"' for answer, part in f["missed"][:3])
            out(f'"{name(g, models)}": of the calls that it took it got {missed} wrong. The error of all calls hides that. If these calls matter put '
                '"keep_rare": true in the group of this prompt. Then the big model gets the calls that look like one.')
    if not all(found):
        out("cannot tell: too few of its answers come again. This forecast works for short answers that repeat, such as labels.")
    for g, f in zip(groups, found):
        needed = None if f else answers_needed([answer.strip().lower() for _, answer in g["answers"].values()])
        if needed:
            out(f'"{name(g, models)}" has {needed[0]:,} different labels in {len(g["answers"]):,} messages. '
                f"About {needed[1]:,} messages would do, {REPEATS} for each label.")
    out("A simple word model learned this on your computer. It is a forecast and no proof. "
        "promptjit tests a tiny AI on new calls and the big model answers every call until it passes.")
    return saved


def spread(parts, whole):
    """The range of a forecast in percent, or nothing when it is a single number. parts: (mean, low, high)."""
    low, high = (share(part, whole) for part in parts[1:])
    return "" if low == high else f", range {low} to {high}"


def show_differ(rows, made_up, out):
    """Prints messages with both answers. rows: (title, differ of the forecast).

    They are texts of customers, so only a terminal gets them and no file or pipe."""
    if not rows:
        return
    if not made_up and not sys.stdout.isatty():
        return out("To see messages where the two answers differ run this in a terminal. They are left out of files and pipes.")
    out("")
    out(f"Who is right here? The tiny AI was sure and your log says something else. Each message counts once, also when only one trial was sure of it. The surest first, at most {DIFFER} for each prompt:")
    for title, differ in rows:
        out(f"  {title}")
        table([["  in your log", "tiny AI", "message"]] +
              [[line(answer, 30), line(guess, 30), line(message, 100)] for message, answer, guess in differ[:DIFFER]], out)
    out("")


def line(text, width):
    """A text of a call for the terminal: redacted, on one line and with no control characters."""
    text = " ".join("".join(c if c.isprintable() else " " for c in Redactor().start().text(text)).split())
    return text if len(text) <= width else text[:width] + "..."


def name(group, models):
    """The start of a prompt for a table. models: say the model too."""
    text = " ".join(group["fixed"].split())
    return (f"{group['model']}: " if models else "") + (text[:60] + "..." if len(text) > 60 else text)


def table(rows, out):
    """The last column to the left and the others to the right."""
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    for row in rows:
        out("  " + "  ".join([c.rjust(w) for c, w in zip(row[:-1], widths)] + [row[-1]]))


def price_text(dollars):
    return f"${dollars:.2f}" if round(dollars, 2) == dollars else f"${dollars:g}"


def short(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.1f}K" if n >= 1e4 else f"{n:,}"


def load(store, calls, model, name_of, after, out=print, own=False, left=None):
    """Adds the answers in old calls to the store as imported calls. A call that is there already is left out.

    They count as training data. They never count as proof in the trial, which uses new calls only.
    name_of: fixed part -> the name of its group in the config, or None. after: separate messages that start a training.
    own: only the user's own records train, and these are none.
    left: what the reading of the calls left out, as logs.read() counts it.
    """
    marks, added, copies, missing, reasons = store.marks(), collections.Counter(), 0, 0, collections.Counter()
    fixed_of, kinds = {}, collections.Counter()
    for call, request, group, fixed, key in grouped(calls, model):
        kinds[call.kind] += 1
        if group is None:
            reasons[fixed] += 1
            continue
        if call.answer is None:
            missing += 1
            continue
        text = json.dumps(request, sort_keys=True)
        mark = "imported " + hashlib.sha256(json.dumps([text, call.answer]).encode()).hexdigest()[:16]
        if mark in marks:
            copies += 1
            continue
        marks.add(mark)
        tokens = savings.tokens(call.usage, request["messages"], call.answer)
        store.call(group, key, "imported", request.get("model"), 200, text, call.answer, mark, tokens, cost=call.cost)
        added[group] += 1
        fixed_of.setdefault(group, fixed)

    out(f"Read {count(sum(kinds.values()), 'call')}{kinds_text(kinds)}.")
    out(f"Imported {count(sum(added.values()), 'answer')} into {count(len(added), 'prompt')}.")
    for line in left_out(left) if left else ():
        out(f"Left out {line}.")
    if copies:
        out(f"Left out {count(copies, 'copy', 'copies')} of calls that were imported already.")
    if missing:
        out(f"Left out {count(missing, 'call')} without a whole answer.")
    if reasons:
        out(f"Left out {count(sum(reasons.values()), 'call')} that only the big model can answer: {why_big(reasons)}.")
    for group, n in added.most_common():
        separate = len({key for key, _, _ in store.answers(group, own)})
        name = name_of(fixed_of[group]) or " ".join(fixed_of[group].split())[:60]
        out(f"  {group}  {count(separate, 'separate message')}  can train: {can_train(separate, after)}  {name}")
    return added
