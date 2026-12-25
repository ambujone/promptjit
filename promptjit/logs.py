"""Reads old calls of the big model from log files, one JSON object per line.

These kinds of line are read, in any mix:
  OpenAI chat         {"messages": [..., {"role": "assistant", "content": "the answer"}]}
                      or {"messages": [...], "response": {a chat completion}} or {"request": {...}, "response": {...}}
  OpenAI batch        the input file {"custom_id", "method", "url", "body"} and the output file
                      {"custom_id", "response": {"status_code", "body"}}, matched on custom_id
  Anthropic batch     the input file {"custom_id", "params"} and the results {"custom_id", "result": {"type", "message"}}
  LiteLLM             the standard logging payload {"messages", "response", "response_cost", "model", ...}
  Langfuse            observations of the type GENERATION, from an export of its table or to a bucket, as JSONL, JSON or CSV
  LangSmith           runs of the type llm, from `langsmith run export --full` or its API
  OpenTelemetry       spans and events with the names of its GenAI conventions, as a collector writes them to a file. traces.py reads them
  Helicone            the rows that npx @helicone/export --include-body writes, with "request_body" and "response_body"
  OpenRouter          its stored prompt and answer of a call {"data": {"input": {"messages"}, "output": {"completion"}}}
Requests and replies may also be in the format of OpenAI's Responses API or of Anthropic's Messages API.
A file that is one JSON list of such objects is read too, as is {"data": [...]} or {"requests": [...]}.
The cost of a call is the one that LiteLLM, Langfuse or Helicone counted or the usage.cost that OpenRouter puts in each reply.
A file that ends with .gz is read as gzip.
"""
import collections
import csv
import datetime
import gzip
import hashlib
import json
import os
import re
import time
import zlib

from . import messages, traces
from .big import answer_of, cut_think
from .claude import ENDS
from .prompts import text_of
from .savings import cached, cost_of

# request: the call as the app sent it. answer: the whole text answer or None.
# usage: {"prompt_tokens", "completion_tokens"} and cost: dollars. time: seconds since 1970. Each is None if the log has none.
# cached: (read, written), the prompt tokens that came from the cache of the big model and that went into it. reply: the id that the big model gave its reply.
# kind: the name of what wrote the log.
Call = collections.namedtuple("Call", "request answer usage cost time cached reply kind", defaults=[None, (0, 0), None, ""])
OWN, LANGFUSE, LITELLM, HELICONE, OPENROUTER = "a log of requests and replies", "Langfuse", "LiteLLM", "Helicone", "OpenRouter"
LANGSMITH, OPENTELEMETRY = "LangSmith", "OpenTelemetry"
OPENAI_BATCH, ANTHROPIC_BATCH = "an OpenAI batch", "an Anthropic batch"
COPY = "copy of a call that was read already", "copies of calls that were read already"
FILE = "file that was given twice", "files that were given twice"
STEP = "step of a trace that is no call of a chat model", "steps of a trace that are no calls of a chat model"
BARE = tuple(f"{calls} without messages. OpenTelemetry leaves them out until your app starts with "
             "OTEL_INSTRUMENTATION_GENAI_CAPTURE_MESSAGE_CONTENT=span_only" for calls in ("call", "calls"))
TWICE = tuple(f"{calls} of a batch whose custom_id came again with other content. Check one batch at a time" for calls in ("call", "calls"))
UNIQUE = 16  # characters of an id that no other reply has. Ollama counts chatcmpl-0 to chatcmpl-999
CHUNK = 1 << 20  # characters read at once of a file that is one long list
SHEETS = (".csv", ".tsv", ".xls", ".xlsx")
csv.field_size_limit(2**31 - 1)  # a cell holds a whole conversation
COLUMNS = {"traceId", "trace_id", "run_type", "request_body", "messages", "bookmarked"}  # one of them names an export that has calls or traces
OLDEST = 1577836800  # 2020-01-01: no log of these APIs is older, so an older time is a broken one
TIMES = ("startTime", "start_time", "request_created_at", "created_at", "created", "timestamp", "time")  # their names in the logs


def read(paths, broken, left=None):
    """Yields the calls in the files, in the order of their lines. Adds "file line N: why" to `broken` for each line it cannot read.

    left: a Counter that gets what is left out on purpose, by (the words for one, the words for more).
    A call is counted once, also when two exports overlap, two tools logged it or two layers of one trace did.
    The calls of a batch come last, in the order of its input file.
    """
    left = collections.Counter() if left is None else left
    batch, answers, twice, seen, files, bare = {}, {}, collections.Counter(), set(), set(), set()
    alike = collections.defaultdict(collections.Counter)  # for each tool how often it logged the same text, answer and tokens

    def new(kind, call, own=None, around=None):
        """Whether the call was not read before. own and around: the ids of its step and of the step around it."""
        ids = [hash((kind, own))] if own else []
        # A framework and the client below it both log a call. One is the step around the other and their answers are the same
        same = ids + [hash(call.reply)] * bool(call.reply) + [hash((kind, own, "around", call.answer)), hash((kind, around, call.answer))]
        if not seen.isdisjoint(same):
            left[COPY] += 1
            return False
        seen.update(ids + [hash(call.reply)] * bool(call.reply))
        if own:
            seen.add(hash((kind, own, call.answer)))
        if around:
            seen.add(hash((kind, around, "around", call.answer)))
        # Not every tool keeps the id of a reply. Of the calls that look the same in two tools those of one tool count
        same = hash(_text_and_tokens(call))
        alike[kind][same] += 1
        if any(alike[kind][same] <= other[same] for name, other in alike.items() if name != kind):
            left[COPY] += 1
            return False
        return True

    for path in paths:
        if (same := _same(path) if len(paths) > 1 else path) in files:
            left[FILE] += 1
            continue
        files.add(same)
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8-sig", errors="replace") as f:  # Windows tools put a mark at the start
            for where, record in _until_cut(_records(f, path, broken), path, broken):
                if not isinstance(record, dict):
                    broken.append(f"{where}: not a JSON object")
                    continue
                custom_id = record.get("custom_id")
                if isinstance(custom_id, str) and {"body", "params", "response", "error", "result"} & set(record):
                    asked = "body" in record or "params" in record
                    held, text = batch if asked else answers, json.dumps(record)  # as text it takes a small part of the memory
                    if custom_id not in held:
                        held[custom_id] = text, where
                    elif held[custom_id][0] != text:
                        twice[custom_id] += asked
                    elif asked:
                        left[COPY] += 1
                    continue
                if isinstance(record.get("standard_logging_object"), dict):
                    record = record["standard_logging_object"]
                kind = _kind(record)
                step = kind == LANGFUSE and record["type"] != "GENERATION" or kind == LANGSMITH and record["run_type"] != "llm"
                call = None if step else _call(record)
                if step or call is None and kind == OPENTELEMETRY:
                    left[STEP] += 1
                elif call is not None and call.request is None:  # an event may bring its messages
                    bare.add((hash((kind, _ids(kind, record)[0])), hash(call.reply) if call.reply else None))
                elif call is None:
                    broken.append(f"{where}: {_why(record) or 'not a call of a kind promptjit knows'}")
                elif new(kind, call, *_ids(kind, record)):
                    if call.cost == 0 and call.usage and any(call.usage.values()) and kind != OWN and record.get("cache_hit") is not True:
                        call = call._replace(cost=None)  # these tools write 0 for a model whose price they do not know
                    found = [record, record.get("request"), record.get("response")]
                    yield call._replace(kind=kind, time=next((t for t in map(_time, found) if t is not None), None))
    missing = sum(seen.isdisjoint(ids) for ids in bare)
    if missing:
        left[BARE] += missing
    for custom_id, (text, _) in batch.items():
        record, found = json.loads(text), json.loads(answers.pop(custom_id, ("{}", None))[0])
        if custom_id in twice:
            left[TWICE] += 1 + twice[custom_id]
            continue
        response, result = found.get("response"), found.get("result")
        if isinstance(result, dict):  # Anthropic
            body = result.get("message")
        else:
            body = response.get("body") if isinstance(response, dict) and response.get("status_code") == 200 else None
        call = _pair(record.get("body", record.get("params")), body)
        kind = OPENAI_BATCH if "body" in record else ANTHROPIC_BATCH
        if new(kind, call):
            yield call._replace(kind=kind, time=_time(body))
    for _, where in answers.values():
        broken.append(f"{where}: a batch answer without its request. Give the batch input file too")


def _same(path):
    """A hash of what a file holds. A copy under another name has the same one."""
    found = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(CHUNK):
            found.update(part)
    return found.digest()


def plain(path):
    """Whether a file is a table of the user's own or its first line is an object that is no call, such as {"text": "I lost my card"}."""
    with open(path, "rb") as f:
        head = f.read(CHUNK).decode("utf-8-sig", "ignore").lstrip()
    if path.lower().endswith(SHEETS):
        return not _columns(head)
    try:
        record = json.loads(head.split("\n", 1)[0])
    except (ValueError, RecursionError):
        return False
    return isinstance(record, dict) and not {"messages", "custom_id", "standard_logging_object"} & set(record) and _inside(record) is None and \
        _why(record) is None and _kind(record) == OWN and _call(record) is None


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
    if head.startswith("PAR1"):
        broken.append(f"{path}: a Parquet file. Choose JSONL in Langfuse. For LangSmith run: langsmith run export calls.jsonl --project NAME "
                      "--run-type llm --full")
        return
    if _columns(head):
        yield from _rows(f, path, broken)
        return
    if head.startswith("[") or re.match(r"\{\s*\n", head) or _joined(head):
        number = 0
        try:
            for number, record in enumerate(_values(f), 1):
                for item in _items(record):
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
            for item in _items(record):
                yield f"{path} line {number}", item


def _columns(head):
    """Whether a file starts with the names of the columns of an export that promptjit knows."""
    try:
        return head[:1] not in ("[", "{") and not COLUMNS.isdisjoint(next(csv.reader(head.split("\n", 1)[:1]), []))
    except csv.Error:
        return False


def _rows(f, path, broken):
    """Yields (where it is, the row) of a CSV export. Its cells hold lists and objects as JSON."""
    rows = csv.DictReader(f)
    try:
        for row in rows:
            if "request_body" in row:
                broken.append(f"{path}: the CSV of Helicone has no answers. Export it as JSONL")
                return
            yield f"{path} line {rows.line_num}", {k: v if k in ("input", "output") else _json(v) for k, v in row.items() if k and v not in ("", None)}
    except csv.Error as e:
        broken.append(f"{path} line {rows.line_num}: no CSV ({e}), so the rest of it is missing")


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
    """The list in an answer of an API {"data": [...]}, in the body of a new Anthropic batch {"requests": [...]} or in a line of
    OpenTelemetry, or None."""
    lists = [record.get(k) for k in ("data", "requests")] if isinstance(record, dict) and "messages" not in record else []
    return next((x for x in lists if isinstance(x, list)), None) if any(isinstance(x, list) for x in lists) else \
        traces.spans(record) if isinstance(record, dict) else None


def _items(record):
    items = _inside(record)
    return [record] if items is None else items


def _text_and_tokens(call):
    messages = call.request.get("messages")
    texts = tuple(text_of(m) for m in messages if isinstance(m, dict)) if isinstance(messages, list) else None
    return texts, call.answer, tuple((call.usage or {}).values())


def _kind(record):
    """The name of what wrote a line that is not part of a batch."""
    data = record.get("data")
    return LANGFUSE if _of_langfuse(record) else LANGSMITH if "run_type" in record else OPENTELEMETRY if traces.is_span(record) else LITELLM if "response_cost" in record and "messages" in record else \
        HELICONE if "request_body" in record else OPENROUTER if isinstance(data, dict) and isinstance(data.get("input"), dict) else OWN


def _ids(kind, record):
    """(the id of a call in its tool, the id of the step around it). Each is None if the tool has none."""
    if kind == LANGFUSE:
        return record["id"], record.get("parentObservationId") or record.get("parent_observation_id")
    if kind == LANGSMITH:
        return record.get("id") or record.get("run_id"), record.get("parent_run_id")
    if kind == OPENTELEMETRY:
        return (record.get("traceId"), record["spanId"]), (record.get("traceId"), record["parentSpanId"]) if record.get("parentSpanId") else None
    if kind == LITELLM and record.get("id"):  # Ollama gives short ids again
        return (record["id"], record.get("startTime")), None
    return record.get("response_id") if kind == HELICONE else None, None


def _reply(response):
    """The id of a reply that no other has, or None."""
    name = response.get("id") if isinstance(response, dict) else None
    return name if isinstance(name, str) and len(name) >= UNIQUE else None


def _of_langfuse(record):
    return isinstance(record.get("type"), str) and ("trace_id" in record or "traceId" in record) and isinstance(record.get("id"), str)


def _why(record):
    """Why a line of a known tool holds no call that can be read, or None."""
    if _of_langfuse(record):
        return "a call without its messages"
    if "bookmarked" in record:
        return "a trace. Export the observations of Langfuse in place of the traces"
    if "run_type" in record:
        return "a call without its messages. Export it from LangSmith with --full"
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
        reply = _reply(record.get("response")) if record.get("cache_hit") is not True else None  # its own cache gives a reply again
        return Call(request, answer, _usage(dict(usage=record)), cost, cached=_cached(record.get("response")), reply=reply)  # its token counts are at the top
    if _of_langfuse(record):
        return _generation(record)
    if "run_type" in record or traces.is_span(record):
        found = traces.run(record) if "run_type" in record else traces.span(record)
        if found is None or found[0] is None and "run_type" in record:
            return None
        request, response, name = found
        call = _pair(request, response)
        return call._replace(request=request and call.request, reply=_reply(dict(id=name)))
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
    counts, usage, from_cache = _json(field("usage_details")), None, (0, 0)
    if isinstance(counts, dict):  # such as input, input_cached_tokens and output. Langfuse adds them up in the same way
        counts = {k: v for k, v in counts.items() if type(v) is int}
        usage = _usage(dict(usage={f"{to}_tokens": sum(v for k, v in counts.items() if name in k) or None
                                   for to, name in (("prompt", "input"), ("completion", "output"))}))
        from_cache = tuple(sum(v for k, v in counts.items() if "input" in k and re.search(name, k)) for name in ("cached|cache_read", "cache_creation"))
    said = _json(record.get("output"))
    if isinstance(said, dict) and said.get("tool_calls") and not request.get("tools"):
        request = dict(request, tools=said["tool_calls"])  # the request does not hold them
    model = field("provided_model_name") or record.get("model") or request.get("model")
    answer = _text(record.get("output")) if record.get("level") != "ERROR" else None
    return Call(_chat(dict(request, model=model)), answer, usage, _dollars(field("total_cost")), cached=from_cache)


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
    if isinstance(response, str):  # the text of the answer alone
        return Call(_chat(request) if isinstance(request, dict) else {}, cut_think(response) or None, None, None)
    return Call(_chat(request, response) if isinstance(request, dict) else {}, _answer(response), _usage(response), _cost(response),
                cached=_cached(response), reply=_reply(response))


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
    if isinstance(record, dict) and traces.is_span(record):
        record = dict(time=traces.span_time(record))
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
    if isinstance(value, str):  # in a CSV file
        try:
            value = float(value)
        except ValueError:
            return None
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
    return cached(_counts(response))
