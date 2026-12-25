"""Splits a chat request into its fixed part, which names its group, and its changing message."""
import hashlib
import json
import re

# With any of these the request needs more than one plain text answer, so only the big model gets it.
TOOLS = {"tools", "functions", "web_search_options", "plugins"}  # OpenAI and OpenRouter search the web with the last two
SEARCHES = re.compile(r"-search-(preview|api)|:online$")  # models that search the web without being asked, of OpenAI and OpenRouter
BIG_ONLY = (*sorted(TOOLS), "logprobs", "top_logprobs", "audio", "modalities")
ROLES = ("system", "developer", "user", "assistant")
FEW = 5  # a group with fewer calls is one whose prompt probably changes with each customer or document
CHANGING = ("A name or a document in the system prompt makes it a new prompt each time and no tiny AI can learn it. "
            "Move the part that changes to the user message.")

# The names in a date such as "Thursday, December 24, 2026, 3:45 PM". Every number is a 0 when this looks at a prompt
NAME = re.compile(r"\b(?:(?:mon|tues|wednes|thurs|fri|satur|sun)day|mon|tues?|wed|thu(?:rs?)?|fri|sat|sun|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|"
                  r"apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b", re.I)
DAY = r"0(?:st|nd|rd|th)?\b"
DATE = re.compile(rf"(?:\b{DAY}|{NAME.pattern})(?:[\s.,/-]{{1,2}}(?:the |of )?(?:{DAY}|{NAME.pattern}))+", re.I)
CLOCK = re.compile(r"\b(0:0(?::0)?) ?[ap]\.?m\b", re.I)


def text_of(message):
    """The text of a message, or None when it holds anything but text."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(p, dict) and isinstance(p.get("text"), str) for p in content):
        return "".join(p["text"] for p in content)
    return None


def plain(messages):
    """The messages with their text as plain strings and "developer" as "system". split() accepted them before."""
    return [dict(role="system" if m["role"] == "developer" else m["role"], content=text_of(m)) for m in messages]


def split(request):
    """Returns (fixed, message), or None for a request that only the big model can answer.

    The fixed part is the system prompt. A template in the user message counts too: its first line
    when that line ends with a colon, or any first line of a longer message without a system prompt.
    """
    parts = _parts(request)
    return parts if isinstance(parts, tuple) else None


def system_of(request):
    """The system prompt alone, without the line of the user's message that split() may add. For a request that split() took."""
    return "\n".join(text_of(m) for m in request["messages"] if m["role"] in ("system", "developer")).strip()


def big_only(request):
    """Why only the big model can answer a request, in a few words, or None when split() takes it."""
    parts = _parts(request)
    return None if isinstance(parts, tuple) else parts


def _parts(request):
    """(fixed, message) as split() returns it, or the reason why there is none."""
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
        return "not a chat"
    texts, big = [text_of(m) for m in messages], [k for k in BIG_ONLY if request.get(k) or request.get(k) == {}]  # {} turns the search on
    if isinstance(request.get("model"), str) and SEARCHES.search(request["model"]):
        big.append("plugins")
    if request.get("n") not in (None, 1) or big or None in texts or any(m.get("role") not in ROLES for m in messages):
        return _reason(request, messages, texts, big)
    system = [t for m, t in zip(messages, texts) if m["role"] in ("system", "developer")]
    rest = [t for m, t in zip(messages, texts) if m["role"] not in ("system", "developer")]
    first, line, more = rest[0].partition("\n") if rest else ("", "", "")
    if line and more.strip() and (first.rstrip().endswith(":") or not system):
        system.append(first)
        rest[0] = more
    fixed = "\n".join(system).strip()
    return (fixed, "\n".join(rest)) if fixed else "no fixed prompt"


def _reason(request, messages, texts, big):
    if TOOLS & set(big) or any(m.get("role") in ("tool", "function") or m.get("tool_calls") for m in messages):
        return "tools"
    if request.get("n") not in (None, 1):
        return "several answers"
    if big and set(big) <= {"logprobs", "top_logprobs"}:
        return "token probabilities"
    return "images or audio" if big or None in texts else "not a chat"


def group_id(request, fixed):
    """Calls with the same fixed part, model and answer format are one group. Numbers and dates may differ.

    A change here gives groups a new id, so raise IDS in store.py with it. Else an upgrade loses their small models.
    """
    parts = [CLOCK.sub(r"\1", DATE.sub(_undated, re.sub(r"\d+", "0", fixed))), request.get("model"), request.get("response_format")]
    return _hash(json.dumps(parts, sort_keys=True))


def _undated(date):
    """A date with no names. "1, 2 or 3", "Monday, Tuesday" and "the 1st line" are none and stay."""
    text = date.group()
    return re.sub(DAY, "0", NAME.sub("0", text), flags=re.I) if "0" in text and NAME.search(text) else text


def changing(sizes):
    """How many calls sit in groups too small to learn from, when that is most of the calls. Else 0.

    sizes: the calls of each group. A name or a document in the system prompt does this: it makes a new group each time.
    """
    few = sum(n for n in sizes if n < FEW)
    return few if few >= 20 and 2 * few > sum(sizes) else 0


def message_key(message):
    """The same key for messages that match without case, numbers, names and punctuation.

    A name is guessed: a capitalized word that does not start a sentence.
    """
    text = re.sub(r"(?<=\s)(?<!\n)(?<![.!?:]\s)[A-Z][a-z]+\b", " ", message.strip())
    return _hash(" ".join(re.findall(r"[^\W\d_]+", text.lower())) or message)


def _hash(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:12]
