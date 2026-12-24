"""Finds the calls that hold the name, the address or the number of one person."""
import json
import os
import re
import unicodedata

from . import prompts
from .redact import FIELDS
from .words import FILE

ESCAPE = re.compile(r"\\(?:u([0-9a-fA-F]{4})|(.))", re.S)
ROLES = (*prompts.ROLES, "tool", "function")
NESTED = 4  # JSON inside JSON is escaped once more each time


def plain(text):
    """The text without case, line breaks and the different ways to write one letter."""
    fold = lambda t: unicodedata.normalize("NFKC", t).replace("\u2019", "'").casefold()
    return " ".join(fold(fold(text)).split())


def unescaped(text):
    """The text with one level of the escapes of JSON removed."""
    found = ESCAPE.sub(lambda m: chr(int(m[1], 16)) if m[1] else {"n": "\n", "r": "\n", "t": "\t"}.get(m[2], m[2]), text)
    return found.encode("utf-16", "surrogatepass").decode("utf-16", "replace")  # two escapes can be one letter


def holder(person):
    """A function that tells whether a text holds the person, also when the text is escaped as in JSON."""
    wanted = plain(person).strip(" .,;:!?")  # promptjit keeps a short answer without its last dot
    if not wanted:
        raise ValueError("--person needs a name, an email address or a number")
    if len(wanted) < 3:
        raise ValueError(f"--person needs 3 characters or more. \"{wanted}\" is inside too many other words. Nothing was deleted")

    def holds(text):
        for _ in range(NESTED):
            if text and wanted in plain(text):
                return True
            if not text or "\\" not in text:
                return False
            text = unescaped(text)
        return False
    return holds


def listed(path, person, holds):
    """Whether the list of a word model holds the person: two words of the name next to each other, or its only word.

    Numbers are looked for in the answers only, since the words of the list have single digits.
    """
    words = re.findall(r"[^\W\d_]+|\d", plain(person))
    pairs = set(words if len(words) == 1 else map(" ".join, zip(words, words[1:]))) if not re.search(r"\d", person) else set()
    if not os.path.isfile(os.path.join(path, FILE)):
        return False
    with open(os.path.join(path, FILE), encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    try:
        answers, *found = (json.loads(line)[0] for line in lines)
    except (ValueError, LookupError, TypeError):  # it was cut off, so no word model could serve with it
        return any(holds(line) or not pairs.isdisjoint(re.findall(r'"([^"]*)"', plain(line))) for line in lines)
    return any(map(holds, [*answers, *found])) or not pairs.isdisjoint(map(plain, found))


def text_of(request):
    """All text of a logged request, one string or number to a line. Without the model and the settings, which are no text of a person."""
    def strings(value):
        if isinstance(value, str):
            yield value
        elif type(value) in (int, float):
            yield str(value)
        elif isinstance(value, dict):
            for k, v in value.items():
                if k not in FIELDS:
                    yield k
                if k != "role" or v not in ROLES:
                    yield from strings(v)
        elif isinstance(value, list):
            for v in value:
                yield from strings(v)
    request = json.loads(request)
    whole = [prompts.text_of(m) or "" for m in request.get("messages", [])]  # a name can go over two parts of a message
    return "\n".join(whole + [s for k, v in request.items() if k == "user" or k != "model" and isinstance(v, (str, list, dict)) for s in strings(v)])


def scrub(state, holds):
    """Takes the answers and the field names that hold the person out of the state of a group. Returns whether there were any."""
    group, before = state.get("group", {}), json.dumps(state)
    clean = lambda answers: {k: n for k, n in answers.items() if not holds(k)}
    state["shapes"] = [s for s in state.get("shapes", []) if not holds(s)]
    for part in [group] + state.get("versions", []):
        if part.get("answers"):
            part["answers"] = clean(part["answers"])
    if group.get("pending"):
        group["pending"][2] = clean(group["pending"][2])
    return json.dumps(state) != before
