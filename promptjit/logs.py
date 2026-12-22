"""Reads old calls of the big model from log files, one JSON object per line.

These kinds of line are read, in any mix:
  OpenAI chat         {"messages": [..., {"role": "assistant", "content": "the answer"}]}
                      or {"messages": [...], "response": {a chat completion}} or {"request": {...}, "response": {...}}
  OpenAI batch        the input file {"custom_id", "method", "url", "body"} and the output file
                      {"custom_id", "response": {"status_code", "body"}}, matched on custom_id
  LiteLLM             the standard logging payload {"messages", "response", "response_cost", "model", ...}
A file that is one JSON list of such objects is read too.
The cost of a call is LiteLLM's response_cost or the usage.cost that OpenRouter puts in each reply.
A file that ends with .gz is read as gzip.
"""
import collections
import gzip
import json

from .big import answer_of
from .savings import cost_of

# request: the call as the app sent it. answer: the whole text answer or None.
# usage: {"prompt_tokens", "completion_tokens"} and cost: dollars. Each is None if the log has none.
Call = collections.namedtuple("Call", "request answer usage cost")


def read(paths, broken):
    """Yields the calls in the files, in the order of their lines. Adds "file line N: why" to `broken` for each line it cannot read.

    The calls of a batch come last, in the order of its input file.
    """
    batch, answers = {}, {}
    for path in paths:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="replace") as f:
            for where, record in _records(f, path, broken):
                if not isinstance(record, dict):
                    broken.append(f"{where}: not a JSON object")
                elif isinstance(record.get("custom_id"), str) and "body" in record:
                    batch.setdefault(record["custom_id"], record)
                elif isinstance(record.get("custom_id"), str) and ("response" in record or "error" in record):
                    answers[record["custom_id"]] = (record, where)
                else:
                    call = _call(record.get("standard_logging_object", record))
                    if call is None:
                        broken.append(f"{where}: not a call of a kind promptjit knows")
                    else:
                        yield call
    for custom_id, record in batch.items():
        response = answers.pop(custom_id, ({}, None))[0].get("response")
        body = response.get("body") if isinstance(response, dict) and response.get("status_code") == 200 else None
        yield Call(record["body"] if isinstance(record["body"], dict) else {}, _answer(body), _usage(body), _cost(body))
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
    return isinstance(record, dict) and not {"messages", "custom_id"} & set(record) and _call(record.get("standard_logging_object", record)) is None


def _records(f, path, broken):
    """Yields (where it is, the JSON value) of each line, or of each item when the whole file is one list."""
    start = f.read(1)
    while start.isspace():
        start = f.read(1)
    f.seek(0)
    if start == "[":
        try:
            whole = json.load(f)
        except ValueError:  # lines, and the first one is a list
            whole = None
            f.seek(0)
        if whole is not None:
            for number, record in enumerate(whole, 1):
                yield f"{path} item {number}", record
            return
    for number, line in enumerate(f, 1):
        if line.strip():
            try:
                yield f"{path} line {number}", json.loads(line)
            except ValueError:
                broken.append(f"{path} line {number}: not JSON")


def _call(record):
    """The call in one line that is not part of a batch, or None."""
    if not isinstance(record, dict):
        return None
    if "response_cost" in record and "messages" in record:  # LiteLLM
        parameters = record.get("model_parameters") if isinstance(record.get("model_parameters"), dict) else {}
        request = dict(parameters, model=record.get("model"), messages=record["messages"])
        cost = record["response_cost"] if isinstance(record["response_cost"], (int, float)) else None
        answer = _answer(record.get("response")) if record.get("status", "success") == "success" else None
        return Call(request, answer, _usage(dict(usage=record)), cost)  # its token counts are at the top
    if isinstance(record.get("request"), dict):
        return Call(record["request"], _answer(record.get("response")), _usage(record.get("response")), _cost(record.get("response")))
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    request = {k: v for k, v in record.items() if k not in ("response", "usage")}
    if "response" in record:
        return Call(request, _answer(record["response"]), _usage(record["response"]), _cost(record["response"]))
    last = messages[-1]
    if not isinstance(last, dict) or last.get("role") != "assistant":
        return Call(request, None, _usage(record), _cost(record))
    answer = last.get("content") if isinstance(last.get("content"), str) and not last.get("tool_calls") else None
    return Call(dict(request, messages=messages[:-1]), answer, _usage(record), _cost(record))


def _answer(response):
    """The whole text answer of a chat completion, or None."""
    answer = answer_of(json.dumps(response), False)[0] if isinstance(response, dict) else None
    return answer if isinstance(answer, str) else None


def _cost(response):
    """The dollars in the usage of a reply, as OpenRouter reports them, or None."""
    return cost_of(response.get("usage")) if isinstance(response, dict) else None


def _usage(response):
    """The prompt and completion tokens in the usage of a reply, or None."""
    usage = response.get("usage") if isinstance(response, dict) else None
    tokens = {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens")} if isinstance(usage, dict) else {}
    return tokens if tokens and all(type(n) is int and n >= 0 for n in tokens.values()) else None
