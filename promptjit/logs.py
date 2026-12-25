"""Reads old calls of the big model from log files, one JSON object per line.

These kinds of line are read, in any mix:
  OpenAI chat         {"messages": [..., {"role": "assistant", "content": "the answer"}]}
                      or {"messages": [...], "response": {a chat completion}} or {"request": {...}, "response": {...}}
  OpenAI batch        the input file {"custom_id", "method", "url", "body"} and the output file
                      {"custom_id", "response": {"status_code", "body"}}, matched on custom_id
  Anthropic batch     the input file {"custom_id", "params"} and the results {"custom_id", "result": {"type", "message"}}
  LiteLLM             the standard logging payload {"messages", "response", "response_cost", "model", ...}
  Langfuse            observations of the type GENERATION, from an export of its table or to a bucket
  Helicone            the rows that npx @helicone/export --include-body writes, with "request_body" and "response_body"
  OpenRouter          its stored prompt and answer of a call {"data": {"input": {"messages"}, "output": {"completion"}}}
Requests and replies may also be in the format of OpenAI's Responses API or of Anthropic's Messages API.
A file that is one JSON list of such objects is read too, as is {"data": [...]} or {"requests": [...]}.
The cost of a call is the one that LiteLLM, Langfuse or Helicone counted or the usage.cost that OpenRouter puts in each reply.
A file that ends with .gz is read as gzip.
"""
import collections
import datetime
import gzip
import json
import re
import time
import zlib

from . import messages
from .big import answer_of, cut_think
from .claude import ENDS
from .prompts import text_of
from .savings import cached, cost_of

# request: the call as the app sent it. answer: the whole text answer or None.
# usage: {"prompt_tokens", "completion_tokens"} and cost: dollars. time: seconds since 1970. Each is None if the log has none.
# cached: how many of the prompt tokens the big model read from its cache.
Call = collections.namedtuple("Call", "request answer usage cost time cached", defaults=[None, 0])
CHUNK = 1 << 20  # characters read at once of a file that is one long list
OLDEST = 1577836800  # 2020-01-01: no log of these APIs is older, so an older time is a broken one
TIMES = ("startTime", "start_time", "request_created_at", "created_at", "created", "timestamp", "time")  # their names in the logs


def read(paths, broken):
    """Yields the calls in the files, in the order of their lines. Adds "file line N: why" to `broken` for each line it cannot read.

    The calls of a batch come last, in the order of its input file.
    """
    batch, answers, seen, steps = {}, {}, set(), 0
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8-sig", errors="replace") as f:  # Windows tools put a mark at the start
            for where, record in _until_cut(_records(f, path, broken), path, broken):
                if not isinstance(record, dict):
                    broken.append(f"{where}: not a JSON object")
                elif isinstance(record.get("custom_id"), str) and ("body" in record or "params" in record):
                    batch.setdefault(record["custom_id"], record)
                elif isinstance(record.get("custom_id"), str) and {"response", "error", "result"} & set(record):
                    answers[record["custom_id"]] = (record, where)
                elif _of_langfuse(record) and (record["type"] != "GENERATION" or record["id"] in seen):  # its exports to a bucket overlap
                    steps += record["type"] != "GENERATION"
                else:
                    if _of_langfuse(record):
                        seen.add(record["id"])
                    call = _call(record.get("standard_logging_object", record))
                    if call is None:
                        broken.append(f"{where}: {_why(record) or 'not a call of a kind promptjit knows'}")
                    else:
                        found = [record.get("standard_logging_object"), record, record.get("request"), record.get("response")]
                        yield call._replace(time=next((t for t in map(_time, found) if t is not None), None))
    for custom_id, record in batch.items():
        found = answers.pop(custom_id, ({}, None))[0]
        response, result = found.get("response"), found.get("result")
        if isinstance(result, dict):  # Anthropic
            body = result.get("message")
        else:
            body = response.get("body") if isinstance(response, dict) and response.get("status_code") == 200 else None
        call = _pair(record.get("body", record.get("params")), body)
        yield call._replace(time=_time(body))
    if steps:
        broken.append(f"steps of Langfuse that are no calls of a model: {steps:,}")
    for _, where in answers.values():
        broken.append(f"{where}: a batch answer without its request. Give the batch input file too")


def plain(path):
    """Whether the first line of a file is a JSON object that is no call, such as {"text": "I lost my card", "label": "card_lost"}."""
    with open(path, "rb") as f:
        first = next((line for line in f if line.strip()), b"")
    try:
        record = json.loads(first.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        return False
    return isinstance(record, dict) and not {"messages", "custom_id"} & set(record) and _inside(record) is None and \
        _why(record) is None and _call(record.get("standard_logging_object", record)) is None


def _until_cut(records, path, broken):
    """The records of a .gz file up to the place where a download or a copy of it broke off."""
    try:
        yield from records
    except (EOFError, zlib.error):
        broken.append(f"{path}: the file is damaged or cut off, so the rest of it is missing")


def _records(f, path, broken):
    """Yields (where it is, the JSON value) of each line, or of each value in a file that is one list or has no value on a line of its own."""
    head = _part(f, CHUNK).lstrip()
    f.seek(0)
    if head.startswith("[") or re.match(r"\{\s*\n", head) or _joined(head):
        number = 0
        try:
            for number, record in enumerate(_values(f), 1):
                for item in _inside(record) or [record]:
                    yield f"{path} item {number}", item
            return
        except (ValueError, RecursionError):
            if number:
                broken.append(f"{path}: not JSON after item {number:,}, so the rest of it is missing")
                return
            f.seek(0)  # lines, and the first one is no JSON
    for number, line in enumerate(f, 1):
        if line.strip():
            try:
                record = json.loads(line)
            except (ValueError, RecursionError):
                broken.append(f"{path} line {number}: not JSON")
                continue
            for item in _inside(record) or [record]:
                yield f"{path} line {number}", item


def _part(f, size):
    """The next characters of a file. Of a .gz file that broke off those before the break come first and the error comes at the next call."""
    parts = []
    try:
        while size > 0:
            parts.append(f.read(min(size, 1 << 13)))
            size = size - len(parts[-1]) if parts[-1] else 0
    except (EOFError, zlib.error):
        if not any(parts):
            raise
    return "".join(parts)


def _joined(head):
    """Whether another object follows the first one on its line. `cat` does this to files that do not end with a new line."""
    try:
        return head[json.JSONDecoder().raw_decode(head)[1]:].lstrip(" ").startswith("{")
    except (ValueError, RecursionError):
        return False


def _values(f):
    """Yields the items of a JSON list, or the values that follow each other, and never holds the whole file."""
    decode, text, at, more = json.JSONDecoder().raw_decode, "", 0, True
    skip, end = re.compile(r"[\s,]*"), re.compile(r"\s*\[")
    while more:
        part = _part(f, max(CHUNK, len(text) - at))  # twice as much for a value that did not fit
        text, at, more = text[at:] + part, 0, bool(part)
        if end is not None and text.strip():
            opened = end.match(text)
            at, end = opened.end() if opened else 0, None
        while end is None:
            at = skip.match(text, at).end()
            if at == len(text):
                break
            if text[at] == "]":  # the end of the list. Lines may follow it
                at += 1
                continue
            try:
                value, stop = decode(text, at)
            except ValueError:
                if more:
                    break
                raise
            if stop == len(text) and more:  # the rest of a number may follow
                break
            at = stop
            yield value


def _inside(record):
    """The list in an answer of an API {"data": [...]} or in the body of a new Anthropic batch {"requests": [...]}, or None."""
    lists = [record.get(k) for k in ("data", "requests")] if isinstance(record, dict) and "messages" not in record else []
    return next((x for x in lists if isinstance(x, list)), None)


def _of_langfuse(record):
    return isinstance(record.get("type"), str) and ("trace_id" in record or "traceId" in record) and isinstance(record.get("id"), str)


def _why(record):
    """Why a line of a known tool holds no call that can be read, or None."""
    if _of_langfuse(record):
        return "a call without its messages"
    if "request_body" in record:
        return "a call without its messages. Export from Helicone with --include-body"
    if record.get("object") in ("chat.completion", "response"):
        return "a reply without its request"
    return None


def _call(record):
    """The call in one line that is not part of a batch, or None."""
    if not isinstance(record, dict):
        return None
    if "response_cost" in record and "messages" in record:  # LiteLLM
        parameters = record.get("model_parameters") if isinstance(record.get("model_parameters"), dict) else {}
        request = _chat(dict(parameters, model=record.get("model"), messages=record["messages"]))
        cost = _dollars(record["response_cost"])
        answer = _answer(record.get("response")) if record.get("status", "success") == "success" else None
        return Call(request, answer, _usage(dict(usage=record)), cost)  # its token counts are at the top
    if _of_langfuse(record):
        return _generation(record)
    if "request_body" in record:  # Helicone
        body = record["request_body"]
        if not isinstance(body, dict) or not {"messages", "input"} & set(body):
            return None
        return _pair(body, record.get("response_body"))._replace(usage=_usage(dict(usage=record)), cost=_dollars(record.get("cost")))
    data = record.get("data")
    if isinstance(data, dict) and isinstance(data.get("input"), dict) and isinstance(data.get("output"), dict):  # OpenRouter
        return Call(_chat(data["input"]), _text(data["output"].get("completion")), None, None)
    if isinstance(record.get("request"), dict):
        return _pair(record["request"], record.get("response"))
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    request = _chat({k: v for k, v in record.items() if k not in ("response", "usage")})
    messages = request["messages"]
    if "response" in record:
        return _pair(request, record["response"])
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant":
        return Call(request, None, _usage(record), _cost(record), cached=_cached(record))
    answer = last.get("content") if isinstance(last.get("content"), str) and not last.get("tool_calls") else None
    return Call(dict(request, messages=messages[:-1]), answer, _usage(record), _cost(record), cached=_cached(record))


def _generation(record):
    """A call in Langfuse. Its exports write the names of the fields as total_cost or as totalCost and what the app sent as text or as JSON."""
    def field(name):
        return record.get(name, record.get(re.sub("_(.)", lambda m: m[1].upper(), name)))
    asked = _json(record.get("input"))
    if isinstance(asked, dict) and isinstance(asked.get("messages"), list):
        request = asked
    elif isinstance(asked, (list, str)) and asked:
        request = dict(messages=asked if isinstance(asked, list) else [dict(role="user", content=asked)])
    else:
        return None
    counts, usage = field("usage_details"), None
    if isinstance(counts, dict):  # such as input, input_cached_tokens and output. Langfuse adds them up in the same way
        counts = {k: v for k, v in counts.items() if type(v) is int}
        usage = _usage(dict(usage={f"{to}_tokens": sum(v for k, v in counts.items() if name in k) or None
                                   for to, name in (("prompt", "input"), ("completion", "output"))}))
    model = field("provided_model_name") or record.get("model") or request.get("model")
    answer = _text(record.get("output")) if record.get("level") != "ERROR" else None
    return Call(_chat(dict(request, model=model)), answer, usage, _dollars(field("total_cost")))


def _json(value):
    """The list or object that a text holds, or the value as it is."""
    try:
        found = json.loads(value) if isinstance(value, str) else value
    except (ValueError, RecursionError):
        return value
    return found if isinstance(found, (list, dict)) else value


def _text(output):
    """The answer in what a tool kept of a reply: a text, a message or the whole reply. None if there is none or it calls a tool."""
    found = _json(output)
    if isinstance(found, dict) and ("choices" in found or _completion(found) is not found):
        return _answer(found)
    if isinstance(found, dict) and found.get("role") == "assistant":
        output = None if found.get("tool_calls") else text_of(found)
    elif isinstance(output, dict):  # an answer in JSON that the tool parsed
        output = json.dumps(output, ensure_ascii=False)
    return cut_think(output) or None if isinstance(output, str) else None


def _pair(request, response):
    return Call(_chat(request, response) if isinstance(request, dict) else {}, _answer(response), _usage(response), _cost(response),
                cached=_cached(response))


def _chat(request, response=None):
    """A request in OpenAI's chat format.

    Anthropic has the system prompt beside the messages. The Responses API has "instructions" and "input", as embeddings have, so
    a reply without "output" says that it was no chat.
    """
    request = dict(request)
    if "input" in request and "messages" not in request and (not isinstance(response, dict) or "output" in response):
        said, form = request.pop("input"), request.pop("text", None)
        request["messages"] = [dict(role="user", content=said)] if isinstance(said, str) else said
        form = form.get("format") if isinstance(form, dict) else None
        if isinstance(form, dict) and form.get("type") == "json_schema":
            request["response_format"] = dict(type="json_schema", json_schema={k: v for k, v in form.items() if k != "type"})
        elif isinstance(form, dict) and form.get("type") != "text":
            request["response_format"] = form
    for name in ("system", "instructions"):
        if request.get(name) and isinstance(request.get("messages"), list):
            request["messages"] = [dict(role="system", content=request.pop(name))] + request["messages"]
    if form := messages.form_of(request):
        request["response_format"] = form  # as in a call of Anthropic's client, so that both make one group
    return request


def _completion(reply):
    """A reply of Anthropic or of the Responses API as a chat completion. Any other comes back as it is."""
    if isinstance(reply.get("content"), list) and "stop_reason" in reply:
        parts, end = reply["content"], ENDS.get(str(reply["stop_reason"]), "length")
    elif isinstance(reply.get("output"), list) and "status" in reply:
        said = [item for item in reply["output"] if isinstance(item, dict) and item.get("type") == "message"]
        parts = [p for item in said if isinstance(item.get("content"), list) for p in item["content"]]
        end = "stop" if reply.get("status") == "completed" else "length"
    else:
        return reply
    text = "".join(str(p.get("text")) for p in parts if isinstance(p, dict) and p.get("type") in ("text", "output_text"))
    return dict(choices=[dict(message=dict(role="assistant", content=text or None), finish_reason=end)])


def _answer(response):
    """The whole text answer of a reply, or None."""
    answer = answer_of(json.dumps(_completion(response)), False)[0] if isinstance(response, dict) else None
    return answer if isinstance(answer, str) else None


def _time(record):
    """When a call started, in seconds since 1970, from the first field that holds a time. A time zone is not looked at.
    None if there is none or it is before 2020 or after tomorrow, so that one broken time cannot spread the log over years."""
    for value in (record.get(name) for name in TIMES) if isinstance(record, dict) else ():
        try:
            if isinstance(value, str):  # such as 2026-12-01T10:00:00.123Z
                at = datetime.datetime.fromisoformat(value[:19]).replace(tzinfo=datetime.timezone.utc).timestamp()
            elif type(value) in (int, float) and 1e9 < value < 1e13:
                at = value / 1000 if value > 1e11 else value
            else:
                continue
        except ValueError:
            continue
        return at if OLDEST <= at <= time.time() + 86400 else None
    return None


def _dollars(value):
    return value if type(value) in (int, float) and 0 <= value < float("inf") else None


def _cost(response):
    """The dollars in the usage of a reply, as OpenRouter reports them, or None."""
    return cost_of(response.get("usage")) if isinstance(response, dict) else None


def _counts(response):
    """The usage of a reply with the names of OpenAI's chat format, or None."""
    usage = response.get("usage") if isinstance(response, dict) else None
    if not isinstance(usage, dict) or "input_tokens" not in usage:
        return usage if isinstance(usage, dict) else None
    # Anthropic leaves the tokens of its cache out of input_tokens. The Responses API does not and has no such fields
    parts = [usage["input_tokens"]] + [usage.get(k) or 0 for k in ("cache_read_input_tokens", "cache_creation_input_tokens")]
    return dict(usage, prompt_tokens=sum(parts) if all(type(n) is int for n in parts) else None, completion_tokens=usage.get("output_tokens"),
                prompt_tokens_details=usage.get("input_tokens_details"))


def _usage(response):
    """The prompt and completion tokens in the usage of a reply, or None."""
    usage = _counts(response) or {}
    tokens = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")}
    return tokens if all(type(n) is int and n >= 0 for n in tokens.values()) else None


def _cached(response):
    return cached(_counts(response))[0]
