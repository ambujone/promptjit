"""Old calls of the big model: which prompts repeat and their answers as the first training data.

    python3 -m promptjit check FILE...               shows it and changes nothing
    python3 -m promptjit config.json import FILE...  keeps the answers for training

Calls are grouped as the proxy groups them. See logs.py for the kinds of file.
"""
import collections
import concurrent.futures
import hashlib
import json
import os
import sys

from . import COMMAND, prompts, savings
from .forecast import LIMIT, MOST, REPEATS, answers_needed, forecast
from .logs import plain
from .redact import Redactor
from .train import AFTER, LATEST

SHEETS = (".csv", ".tsv", ".xls", ".xlsx")
SAMPLE = os.path.join(os.path.dirname(__file__), "sample.jsonl")  # made-up calls of a made-up shop
DAY = 24 * 60 * 60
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


def priced(call, price):
    """(dollars, guessed) of one call. The cost in the log comes first, then its tokens at the price.

    A call without token counts is counted from its text and is guessed.
    """
    messages = call.request.get("messages")
    if call.cost is not None or price is None or not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return call.cost, False
    tokens = savings.tokens(call.usage, messages, call.answer)
    return (tokens[0] * price["input"] + tokens[1] * price["output"]) / 1e6, bool(tokens[2])


def check(calls, broken, paths, price=None, out=print, days=None, left=None):
    """Prints which prompts in old calls repeat and if they have enough answers to train.

    price: {"input", "output"} dollars for one million tokens, for calls whose log has no cost. Or None.
    days: the days that the log holds, or None to take them from the times in it.
    left: what the reading of the calls left out, as logs.read() counts it.
    It is an error when no call could be read.
    """
    groups, reasons, total = {}, collections.Counter(), dict(calls=0, tokens=0, cost=0.0)
    with_tokens = with_cost = False
    guessed, uncosted, times = 0, 0, []
    tokens_in = cached = 0  # of the calls that count at the price
    kinds, unknown_reply = collections.Counter(), 0
    for call, request, group, fixed, key in grouped(calls):
        tokens = sum(call.usage.values()) if call.usage else 0
        cost, guess = priced(call, price)
        total["calls"] += 1
        kinds[call.kind] += 1
        unknown_reply += call.reply is None
        total["tokens"] += tokens
        total["cost"] += cost or 0
        with_tokens |= call.usage is not None
        with_cost |= cost is not None
        guessed += guess
        uncosted += cost is None
        if price and call.cost is None and call.usage:
            tokens_in += call.usage["prompt_tokens"]
            cached += call.cached
        if call.time is not None:
            times.append(call.time)
        if group is None:
            reasons[fixed] += 1
            continue
        model = request.get("model")
        g = groups.setdefault(group, dict(fixed=fixed, model=model if isinstance(model, str) else None, calls=0, keys=set(), tokens=0, cost=0.0, missing=0,
                                          answers={}))
        g["calls"] += 1
        g["tokens"] += tokens
        g["cost"] += cost or 0
        if call.answer is None:
            g["missing"] += 1
        else:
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
        if any(path.lower().endswith(SHEETS) for path in paths):
            says += "\nIs it an export of Langfuse or Helicone? Export it as JSONL."
        if any(path.lower().endswith(SHEETS) or plain(path) for path in paths):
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
    if len(kinds) > 1 and unknown_reply:
        out(f"{count(unknown_reply, 'call')} came without the id of the reply. If two of these tools logged the same call it counts twice, so check "
            "one tool at a time.")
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
        out("Prompts that repeat with the busiest first. A message counts once with its near copies.")
        head = ["calls", "messages"] + ["tokens"] * with_tokens + ["spend"] * with_cost + ["can train", "prompt"]
        rows = []
        for g in repeat[:SHOWN]:
            rows.append([f"{g['calls']:,}", f"{len(g['keys']):,}"] + [short(g["tokens"])] * with_tokens +
                        [savings.dollars(g["cost"])] * with_cost + [can_train(len(g["keys"])), name(g, models)])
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
            "The answer was cut off or the call failed.")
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
        out(f'To train a tiny AI on "{name(most, models)}" promptjit needs {LATEST - len(most["keys"]):,} more calls with new messages.')
    if price is not None:
        out(f"Where the log has no cost the spend is an estimate at {price_text(price['input'])} for one million tokens in "
            f"and {price_text(price['output'])} out.")
    if guessed:
        out(f"{count(guessed, 'call')} had no token counts in the log. {'Its' if guessed == 1 else 'Their'} tokens were counted from the text.")
    saved = 0.0
    if ready:
        saved = show_forecast(ready[:TRIED], models, with_cost, out, made_up=paths == [SAMPLE])
        if paths == [SAMPLE]:
            out(f"All of this was made-up data. To see your own calls: {COMMAND} check calls.jsonl")
        else:
            out(f"To train on these answers: {COMMAND} my-config.json import " + files(paths))
    asked, unknown = days, "This log does not say how many days it holds"
    if days is None and len(times) >= 0.9 * total["calls"]:
        days = (max(times) - min(times)) / DAY
        if days < 1:
            days, unknown = None, "This log holds less than a day"
    again = f"{COMMAND} check " + (f"--price {price['input']:g} {price['output']:g} " if price else "" if with_cost else "--price 2.50 10 ") + \
        (f"--days {asked:g} " if asked else "" if days else "--days 30 ") + files(paths)
    if total["cost"] >= 0.005:
        show_money(total["cost"], saved, days, uncosted, out)
        if tokens_in and cached / tokens_in >= 0.01:
            out(f"  The big model read {share(cached, tokens_in)} of the tokens in from its cache, which costs less. "
                "They count at the full price here, so you pay less than this.")
        if not days:
            out(f"{unknown}, so there is no sum for a year. Run it again with your number of days in place of 30:")
            out(f"  {again}")
    elif not with_cost and price is None:
        out("")
        out("This log does not say what the calls cost. To see what you pay in a year and what could move, run it again with")
        out("the price of your big model in dollars for one million tokens in and out in place of 2.50 and 10" +
            ("" if days else " and your number of days in place of 30") + ":")
        out(f"  {again}")


def files(paths):
    """The files as the user types them again."""
    return "--sample" if paths == [SAMPLE] else " ".join(f'"{path}"' if " " in path else path for path in paths)


def show_money(paid, saved, days, uncosted, out):
    """Prints what the calls cost now and what could move. For a year if it is known how many days the log holds."""
    times, moves = 365 / days if days else 1, saved >= 0.005
    paid, saved = (savings.dollars(x) if x < 100 else f"${x:,.0f}" for x in (paid * times, saved * times))
    could = f"About {saved} of that could move to a tiny AI of your own." if moves else "This check found nothing that could move yet."
    out("")
    out((f"You pay about {paid} a year now. " if days else f"You paid about {paid} for the calls in this log. ") + could)
    if days:
        out(f"  It assumes that every day of the year is like the {f'{days:,.0f} days' if days >= 1.5 else 'day'} in this log.")
    if moves:
        out("  Not taken off: your machine and the checks, which send about one in ten of the moved calls to the big model too.")
    if uncosted:
        out(f"  {count(uncosted, 'call')} had no cost and {'is' if uncosted == 1 else 'are'} not counted.")


def show_forecast(groups, models, with_cost, out, made_up=False):
    """Prints how much of the busiest prompts a tiny AI could take, tried on old answers that it had not seen.

    Returns the dollars that they cost."""
    out("")
    out("How much of it could a tiny AI take? Trying it on your old answers. This can take a minute.")
    with concurrent.futures.ProcessPoolExecutor(TRIED) as pool:
        found = list(pool.map(forecast, [g["answers"] for g in groups]))
    rows, saved = [["could take", "wrong", "tried on"] + ["spend"] * with_cost + ["prompt"]], 0.0
    for g, f in zip(groups, found):
        part = f["taken"] / f["asked"] if f else 0
        saved += part * g["cost"]
        rows.append([share(f["taken"], f["asked"]) if f else "cannot tell", f"{100 * f['rate']:.1f}%" if part else "", f"{f['asked']:,}" if f else ""] +
                    [savings.dollars(part * g["cost"]) if f else ""] * with_cost + [name(g, models)])
    table(rows, out)
    if any(found):
        out(f"could take: the share that it was sure about, with at most {LIMIT:.0%} wrong as the goal. The big model answers the rest.")
        out("wrong: how often its answer was not the one in your log.")
        show_differ([(f"{len(f['differ']):,} of {f['taken']:,} differ: {name(g, models)}", f["differ"])
                     for g, f in zip(groups, found) if f and f["differ"]], made_up, out)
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


def show_differ(rows, made_up, out):
    """Prints messages with both answers. rows: (title, differ of the forecast).

    They are texts of customers, so only a terminal gets them and no file or pipe."""
    if not rows:
        return
    if not made_up and not sys.stdout.isatty():
        return out("To see messages where the two answers differ run this in a terminal. They are left out of files and pipes.")
    out("")
    out(f"Who is right here? The tiny AI was sure and your log says something else. The surest first, at most {DIFFER} for each prompt:")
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
