"""The user's own records from a spreadsheet saved as CSV or from a JSONL file of plain objects, as training data.

    python3 -m promptjit config.json import records.csv --question COLUMN --answer COLUMN

Each row becomes a call as the app sends it, so that the small model learns the same kind of text that it gets later. The
prompt and the model come from the app's calls in the log, or from --system when there are none yet.
"""
import collections
import csv
import io
import json
import os
import random
import re
import sys

from . import prompts
from .check import can_train, count, share, show_forecast
from .forecast import LEAST
from .guard import label, shape

SEPARATORS = ",;\t|"
COLUMN = re.compile(r"\{([^{}]+)\}")
CELL_ERRORS = {"#N/A", "#REF!", "#VALUE!", "#NAME?", "#DIV/0!", "#NULL!", "#NUM!"}  # what a formula that failed leaves in a cell
AGAIN = "a question that comes again further down, where the last answer counts"
SAMPLE = 200  # calls of the app that the rows are compared with
ENOUGH = 10   # separate messages that show the text around each question of the app


def read(path):
    """(the text of a file, whether its letters are sure). Excel writes UTF-8, UTF-16 or the old Windows letters."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((b"PK\x03\x04", b"\xd0\xcf\x11\xe0")):
        raise ValueError(f"{path} is a spreadsheet and not CSV. Open it, choose Save As and pick CSV UTF-8")
    sure = True
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", "replace")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text, sure = data.decode("cp1252", "replace"), False
    if "\0" in text:
        raise ValueError(f"{path} is no text file. Save your spreadsheet as CSV UTF-8")
    return text, sure


def reader(text, separator, strict=False):
    csv.field_size_limit(sys.maxsize)
    return csv.reader(io.StringIO(text, newline=""), delimiter=separator, skipinitialspace=True, strict=strict)


def header(text, separator):
    """The names of the columns, from the first row that is not empty."""
    return next(([" ".join(c.split()) for c in row] for row in reader(text, separator) if any(c.strip() for c in row)), [])


def used(template, names):
    """The columns that a --question or --answer names: itself or each {column} in it."""
    return [template] if template in names or not COLUMN.search(template) else COLUMN.findall(template)


def objects(text):
    """[(line number, the object or None if the line is none)] of a JSONL file. Numbers stay as they are written, such as 12.50."""
    found = []
    for number, line in enumerate(text.split("\n"), 1):
        if line.strip():
            try:
                value = json.loads(line, parse_int=str, parse_float=str, parse_constant=lambda _: None)
            except (ValueError, RecursionError):
                value = None
            found.append((number, value if isinstance(value, dict) else None))
    return found


def cell(value):
    """The text of a value in a JSONL file, or None for a list or an object."""
    if value is None or isinstance(value, bool):
        return "" if value is None else json.dumps(value)
    # Half of an emoji, which JSON can hold, cannot be stored
    return value.encode("utf-8", "replace").decode().replace("\r\n", "\n").strip() if isinstance(value, str) else None


def columns(path, *templates):
    """(text, sure, separator, names) of a CSV file. The separator is the one that gives the wanted columns, or else the most.

    A file that starts with { is JSONL. It has its objects() as the text, None as the separator and the names of all its fields.
    """
    text, sure = read(path)
    if text.lstrip().startswith("{"):
        lines = objects(text)
        names = list(dict.fromkeys(name for _, value in lines for name in value or ()))
        if not names:
            raise ValueError(f"{path} line {lines[0][0]}: this is not one whole JSON object. Write each record on one line, such as "
                             '{"text": "I lost my card", "label": "card_lost"}')
        return lines, sure, None, names
    if re.match(r"\s*\[\s*\{", text):
        raise ValueError(f"{path} is one JSON list. Write each object on a line of its own, without the brackets and the commas around them")

    def fit(separator):
        names = header(text, separator)
        return sum(c in names for t in templates for c in used(t, names)), len(names)
    separator = max(SEPARATORS, key=fit)
    return text, sure, separator, header(text, separator)


def is_json(template):
    return template.lstrip().startswith("{") and not COLUMN.match(template.lstrip())


def fill(template, cells):
    """The text of one row. In a template that is JSON the cells are written as JSON strings need it."""
    if template in cells:
        return cells[template]
    if not any(cells[c] for c in COLUMN.findall(template)):
        return ""
    put = (lambda text: json.dumps(text, ensure_ascii=False)[1:-1]) if is_json(template) else str
    return COLUMN.sub(lambda m: put(cells[m[1]]), template)


def table(path, text, separator, names):
    """Yields (row number, {column: text}, why the row cannot be used or None) of a CSV file. The numbers are those of the spreadsheet."""
    number, begun, lines = 0, False, reader(text, separator, strict=True)
    while True:
        line = lines.line_num + 1
        try:
            row = next(lines, None)
        except csv.Error:
            raise ValueError(f"{path} line {line}: the quotes around a cell do not match, so the rows after it cannot be told apart. "
                             "Correct that line or save the spreadsheet as CSV again. Nothing was imported") from None
        if row is None:
            return
        number += 1
        texts = [c.replace("\r\n", "\n").strip() for c in row]
        if begun:
            why = "empty" if not any(texts) else "more cells than the header has columns" if any(texts[len(names):]) else None
            yield number, dict(zip(names, texts + [""] * (len(names) - len(texts)))), why
        begun = begun or any(texts)


def fields(lines, names, wanted):
    """The same for the objects() of a JSONL file, with the numbers of its lines. A field that an object does not have is empty."""
    for number, value in lines:
        cells = {name: cell((value or {}).get(name)) for name in names}
        yield number, cells, ("not one whole JSON object on one line" if value is None else
                              "a list or an object where a text belongs" if any(cells[c] is None for c in wanted) else None)


def rows(path, question, answer, left_out):
    """([(question, answer, number)], rows read, whether the letters are sure, "row" or "line" for what the numbers count).

    Adds the numbers of the rows without both to left_out: {why: [number]}.
    """
    text, sure, separator, names = columns(path, question, answer)
    wanted = used(question, names) + used(answer, names)
    for column in wanted:
        if names.count(column) != 1:
            there = ", ".join(n for n in names if n) or "none, the file is empty"
            raise ValueError(f'{path} has {"no column" if column not in names else "more than one column"} "{column}". Its columns: {there}'
                             + (". Calls with messages are imported without --question and --answer" if "messages" in names else ""))
    found, read_rows = [], 0
    for number, cells, why in fields(text, names, wanted) if separator is None else table(path, text, separator, names):
        read_rows += 1
        asked, said = ("", "") if why else (fill(question, cells), fill(answer, cells))
        why = (why or "no question" if not asked else "no answer" if not said else
               "an error of the spreadsheet such as #N/A" if CELL_ERRORS & {cells[c] for c in wanted} else
               "an answer that is not JSON" if is_json(answer) and not parses(said) else None)
        if why:
            left_out[why].append(number)
        else:
            found.append((asked, said, number))
    return found, read_rows, sure, "row" if separator else "line"


def parses(text):
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def app_group(store, wanted, name_of):
    """The id of the group in the log that the rows belong to. wanted: its name or id, or None when there is just one."""
    names = {}
    for group, calls in store.app_groups().items():
        fixed = prompts.split(json.loads(store.app_calls(group, 1)[0][0]))[0]
        names[group] = name_of(fixed) or " ".join(fixed.split())[:60], calls
    if not names:
        raise ValueError("the log has no call of your app yet, so promptjit does not know the prompt that goes with these rows. "
                         "Send one call of your app through promptjit and stop it again. Or put the system prompt of your app in a file "
                         "and add --system FILE")
    fits = [group for group, (name, _) in names.items() if wanted in (None, group, name)]
    if len(fits) != 1:
        raise ValueError(f"{len(fits) or 'none'} of the prompts in the log {'fit' if fits else 'fits'}. Say which one these rows belong to "
                         "with --group ID:" + "".join(f"\n  {group}  {count(calls, 'call')}  {name}" for group, (name, calls) in names.items()))
    return fits[0]


def around(texts):
    """The words that all these messages of the app start with and end with. Both are "" when too few messages can show it."""
    texts = list(dict.fromkeys(texts))
    if len(texts) < ENOUGH:
        return "", ""
    start = re.sub(r"\w*\Z", "", os.path.commonprefix(texts))
    end = re.sub(r"\A\w*", "", os.path.commonprefix([t[::-1] for t in texts])[::-1])
    return tuple(part if re.search(r"\w\w", part) else "" for part in (start, end))


def written(template):
    """The words before the first and after the last column of a --question."""
    parts = COLUMN.split(template)
    return (parts[0], parts[-1]) if len(parts) > 1 else ("", "")


def most_have(texts, start, end):
    """Whether most of these messages start and end like this."""
    return 2 * sum(t.startswith(start) and t.endswith(end) for t in texts) >= len(texts)


def short(text):
    text = text.replace("\n", "\\n")
    return text if len(text) <= 160 else f"{text[:100]} ... {text[-50:]}"


def unlike(own, big, guard):
    """An answer of the big model that shows that it writes in another way than the records, or None."""
    if hasattr(guard.user, "same"):  # the user decides what counts as the same
        return None
    shapes, labels = {shape(a) for a in own}, {label(a) for a in own}
    if big and not shapes & {shape(a) for a in big}:
        return big[0]
    strange = [a for a in big if label(a) not in labels]
    return strange[0] if 5 * len(labels) <= len(own) and 2 * len(strange) > len(big) else None


def say_left_out(left_out, unit, out):
    for why, numbers in left_out.items():
        named, more = unit if len(numbers) == 1 else unit + "s", f" and {len(numbers) - 5:,} more" if len(numbers) > 5 else ""
        out(f"Left out {count(len(numbers), unit)}: {why} ({named} {', '.join(map(str, sorted(numbers)[:5]))}{more}).")


def check(path, question, answer, out=print):
    """Prints how much of the user's own records a tiny AI could answer. It needs no config and keeps nothing."""
    question, answer, left_out = question.replace("\\n", "\n"), answer.replace("\\n", "\n"), collections.defaultdict(list)
    found, read_rows, _, unit = rows(path, question, answer, left_out)
    answers = {}
    for asked, said, _ in found:
        key = prompts.message_key(asked)
        answers.pop(key, None)  # the latest answer counts and goes last, as in a log
        answers[key] = asked, said
    out(f"Read {count(read_rows, unit)} from {path}. They have {count(len(answers), 'separate question')}. Near copies count once.")
    say_left_out(left_out, unit, out)
    if len(answers) < LEAST:
        out(f"The forecast needs {LEAST} separate questions with an answer, so {LEAST - len(answers):,} more.")
        return
    common, n = collections.Counter(said for _, said in answers.values()).most_common(1)[0]
    out(f"The most common answer is {short(common)} with {share(n, len(answers))} of them.")
    show_forecast([dict(answers=answers, fixed=os.path.basename(path), calls=len(answers), missing=0, answered=0, known=False)], False, False, out)


def load(store, path, question, answer, system, wanted, model, redactor, settings_of, own, after, out=print):
    """Adds the rows of a CSV or JSONL file to the store as answers of the user's own. Returns how many are new.

    system: the system prompt when the log has no call of the app yet, for the big model `model`. wanted: the group in the log.
    settings_of: fixed part -> (the name of its group in the config or None, its guard, whether it is private).
    own: only own records train. after: separate messages that start a training.
    """
    question, answer, left_out = question.replace("\\n", "\n"), answer.replace("\\n", "\n"), collections.defaultdict(list)
    found, read_rows, sure, unit = rows(path, question, answer, left_out)
    if system is None:
        group = app_group(store, wanted, lambda fixed: settings_of(fixed)[0])
        base = json.loads(store.app_calls(group, 1)[0][0])
        if base["messages"][-1]["role"] != "user":
            raise ValueError("the calls of your app do not end with a question, so a row cannot stand for one")
        base = dict({k: base[k] for k in ("model", "response_format") if k in base}, messages=base["messages"][:-1])
    else:
        group, base = None, dict(model=model, messages=[dict(role="system", content=system)])

    calls = []
    for asked, said, number in found:
        hidden = redactor.start()  # as the proxy does it with a call
        if system is None:
            hidden.after(json.dumps(base["messages"]))
        request = hidden.request(dict(base, messages=base["messages"] + [dict(role="user", content=asked)]))
        fixed, message = prompts.split(request) or ("", "")
        calls.append((prompts.group_id(request, fixed), fixed, message, request, hidden.text(said), number))
    group = group or calls and collections.Counter(c[0] for c in calls).most_common(1)[0][0]
    sent = [(json.loads(request)["messages"], said) for request, said in store.app_calls(group, SAMPLE)] if calls else []
    if calls and system is not None and not sent and store.app_groups():
        raise ValueError("the log has calls of your app but none with this system prompt and this model. Send one call of this work "
                         "through promptjit and leave out --system. Then the prompt comes from that call")
    if len({re.sub(r"\d+", "0", json.dumps(prompts.plain(messages[:-1]))) for messages, _ in sent}) > 1:
        raise ValueError("your app sends more than one changing message in a call, such as a whole conversation. A row holds one question, "
                         "so it would not look like a call of your app")
    questions, asks = [prompts.text_of(c[3]["messages"][-1]) for c in calls], [prompts.text_of(messages[-1]) for messages, _ in sent]
    inside = [c for c in calls if c[0] == group]
    if calls and (not inside or not most_have(questions, *around(asks)) or not most_have(asks, *written(question))):
        raise ValueError("the rows do not look like the calls of your app, so nothing was imported\n"
                         f"  your app sends: {short(asks[0])}\n  a row becomes:  {short(questions[0])}\n"
                         'Write the question as your app does, such as --question "Message: {text}" with the name of the column in the '
                         "brackets and \\n for a new line")

    fixed = inside[0][1] if inside else ""
    name, guard, private = settings_of(fixed)
    if private:
        raise ValueError("this group is private in your config, so promptjit keeps no records for it")
    last = {c[2]: c[5] for c in inside}
    for call in calls:
        if call[0] != group:
            left_out["a first line that promptjit takes for a part of the prompt, because it ends with a colon"].append(call[5])
        elif guard.misfit(call[3]["messages"], call[4]):
            left_out["an answer that fails the check in your config"].append(call[5])
        elif last[call[2]] != call[5]:
            left_out[AGAIN].append(call[5])
    bad = {number for numbers in left_out.values() for number in numbers}
    good = [c for c in inside if c[5] not in bad]
    known = {prompts.split(json.loads(request))[1]: said for _, request, said in store.answers(group, own=True)} if good else {}
    new = [c for c in good if known.get(c[2]) != c[4]]
    random.Random(0).shuffle(new)  # a sorted spreadsheet would hold out the last kinds only
    for _, _, message, request, said, _ in new:
        store.call(group, prompts.message_key(message), "imported", None, 200, json.dumps(request, sort_keys=True), said, origin="own")

    out(f"Read {count(read_rows, unit)} from {path}. Took {len(new):,} as your own records.")
    if len(good) > len(new):
        out(f"Left out {count(len(good) - len(new), unit)} that you imported before.")
    say_left_out(left_out, unit, out)
    if set(left_out) - {AGAIN, "empty"}:
        out("Correct them in the file and import it again. No row is taken twice.")
    if not sure:
        out("The file is not UTF-8 and was read with the letters of Windows. If letters such as é look wrong below save it as "
            f"{'CSV ' if unit == 'row' else ''}UTF-8.")
    if not good:
        return 0
    out("Compare a row with a call of your app. The small model learns from the rows, so both must look the same:")
    if asks:
        out(f"  your app sends: {short(asks[0])}")
    out(f"  a row becomes:  {short(prompts.text_of(good[0][3]['messages'][-1]))}")
    out(f"  its answer:     {short(good[0][4])}")
    if not asks:
        out("The log has no call of your app with this prompt yet, so promptjit could not compare them. Run this command again once it "
            "has some. It takes no row twice.")
    strange = unlike([c[4] for c in good], [said for _, said in sent if said], guard)
    if strange is not None:
        out(f"Note: the big model answers in another way, such as {short(strange)}. In the trial such answers count as wrong, "
            "so the small model could not pass it. Write the answers in the file as the big model does.")
    separate = len({key for key, _, _ in store.answers(group, own)})
    out(f"  {group}  {count(separate, 'separate message')}  can train: {can_train(separate, after)}  {name or ' '.join(fixed.split())[:60]}")
    return len(new)
