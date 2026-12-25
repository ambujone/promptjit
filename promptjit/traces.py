"""Runs of LangSmith and spans or events of OpenTelemetry as a request and its reply in the names of OpenAI's chat format.

LangSmith:      https://docs.langchain.com/langsmith/run-data-format
OpenTelemetry:  https://github.com/open-telemetry/semantic-conventions-genai, in the JSON that a collector writes to a file
logs.py reads what comes out as it reads any other log.
"""
import json

CALLS = ("chat", "text_completion", "generate_content")  # the operations of OpenTelemetry that ask a model for text
ROLES = {"human": "user", "ai": "assistant", "model": "assistant"}
ENDED = {"end_turn": "stop", "stop_sequence": "stop", "STOP": "stop"}
PARAMETERS = ("model", "tools", "functions", "response_format", "n", "logprobs", "top_logprobs", "modalities")  # that decide who can answer


def run(record):
    """(request, response, the id of the reply) of a run of LangSmith of the type llm. The request is None if it holds no messages."""
    def of(value):
        return value if isinstance(value, dict) else {}
    asked, said, extra = of(record.get("inputs")), of(record.get("outputs")), of(record.get("extra"))
    known, about = of(extra.get("invocation_params")), of(extra.get("metadata")) or of(record.get("custom_metadata"))
    request = dict({k: known[k] for k in PARAMETERS if known.get(k) is not None}, **asked)
    request["model"] = asked.get("model") or known.get("model") or about.get("ls_model_name")
    messages = asked.get("messages") or asked.get("prompts")
    if isinstance(messages, list) and messages:
        first = messages[0]
        request["messages"] = [_message(m) for m in (first if isinstance(first, list) else messages[:1] if "prompts" in asked else messages)]
        request.pop("prompts", None)
    elif "input" not in asked:
        request = None

    reply, name = dict(said), said.get("id") or of(said.get("llm_output")).get("id")
    counted = of(said.get("usage_metadata")) or of(about.get("usage_metadata"))
    if isinstance(said.get("generations"), list):
        first = said["generations"][0] if said["generations"] else None
        first = of(first[0] if isinstance(first, list) and first else first)
        inside = of(of(first.get("message")).get("kwargs"))
        message, about_reply = _message(first.get("message") or first.get("text")), of(inside.get("response_metadata"))
        end = of(first.get("generation_info")).get("finish_reason") or about_reply.get("finish_reason") or about_reply.get("stop_reason")
        reply, name = _reply(message, end), name or about_reply.get("id")
        counted = of(inside.get("usage_metadata")) or counted
    elif not {"choices", "stop_reason", "status"} & set(said):  # a function of the app that calls a model by itself
        last = said["messages"][-1] if isinstance(said.get("messages"), list) and said["messages"] else said if "role" in said else said.get("output")
        reply = _reply(_message(last), None)
    _with_tools(request, reply)
    if record.get("error") or record.get("status") == "error":
        reply = {}
    tokens, details = of(record.get("token_usage")) or record, of(counted.get("input_token_details"))
    cost = record.get("total_cost") if record.get("total_cost") is not None else of(record.get("costs")).get("total_cost")
    reply["usage"] = _usage(tokens.get("prompt_tokens") or counted.get("input_tokens"), tokens.get("completion_tokens") or counted.get("output_tokens"),
                            details.get("cache_read"), details.get("cache_creation"), cost)
    return request, reply, name


def spans(record):
    """The spans and the events in one line of OpenTelemetry, or None if it is no such line."""
    for top, middle, last in (("resourceSpans", "scopeSpans", "spans"), ("resourceLogs", "scopeLogs", "logRecords")):
        if isinstance(record.get(top), list):
            try:
                return [span for one in record[top] for scope in one.get(middle) or [] for span in scope.get(last) or []]
            except (AttributeError, TypeError):
                return None
    return None


def is_span(record):
    return "spanId" in record and ("startTimeUnixNano" in record or "eventName" in record or "observedTimeUnixNano" in record)


def span(record):
    """(request, response, the id of the reply) of a span or an event, or None if it is no call of a chat model.

    The request is None if the messages are not in it. OpenTelemetry leaves them out until the app asks for them.
    """
    found = _fields(record.get("attributes"))
    messages, prompt = _json(found.get("gen_ai.input.messages")), _json(found.get("gen_ai.prompt"))
    if found.get("gen_ai.operation.name", "chat" if messages or prompt else None) not in CALLS:
        return None
    request = {}
    if isinstance(prompt, dict):  # OpenRouter
        request = prompt
    elif isinstance(prompt or messages, list):
        request = dict(messages=[_message(m) for m in messages or prompt or []])
    elif isinstance(prompt, str) and prompt:
        request = dict(messages=[dict(role="user", content=prompt)])
    system = _json(found.get("gen_ai.system_instructions"))
    if system and isinstance(request.get("messages"), list):
        request["messages"] = [_message(dict(role="system", parts=system))] + request["messages"]
    if request:
        request = dict(request, model=found.get("gen_ai.request.model") or found.get("gen_ai.response.model"))
        if found.get("gen_ai.tool.definitions"):
            request["tools"] = found["gen_ai.tool.definitions"]

    said, ends = _json(found.get("gen_ai.output.messages")), found.get("gen_ai.response.finish_reasons")
    end = ends[0] if isinstance(ends, list) and ends else ends
    if isinstance(said, list) and said:
        end = end or (said[0].get("finish_reason") if isinstance(said[0], dict) else None)
        message = _message(said[0])
    else:
        said = _json(found.get("gen_ai.completion"))
        message = dict(said, content=said.get("completion", said.get("content"))) if isinstance(said, dict) else _message(said)
    status = record.get("status")
    failed = "error.type" in found or isinstance(status, dict) and status.get("code") in (2, "STATUS_CODE_ERROR")
    response = {} if failed else _reply(message, end)
    _with_tools(request, response)
    tokens = [next((found[f"gen_ai.usage.{name}"] for name in names if f"gen_ai.usage.{name}" in found), None) for names in (
        ("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"), ("cache_read.input_tokens",),
        ("cache_write.input_tokens", "cache_creation.input_tokens"))]
    response["usage"] = _usage(*tokens, found.get("gen_ai.usage.total_cost", found.get("gen_ai.cost.total_cost")))
    return request or None, response, found.get("gen_ai.response.id")


def span_time(record):
    """When a span or an event began in seconds since 1970, or None."""
    for name in ("startTimeUnixNano", "timeUnixNano", "observedTimeUnixNano"):
        if str(record.get(name)).isdigit() and int(record[name]):
            return int(record[name]) / 1e9
    return None


def _role(name):
    return ROLES.get(name, name) if isinstance(name, str) else name  # a broken line may hold a list


def _message(message):
    """A message of LangChain or of OpenTelemetry in the names of OpenAI."""
    if isinstance(message, str):
        return dict(role="user", content=message)
    if not isinstance(message, dict):
        return dict(role="user", content=None)
    if isinstance(message.get("parts"), list):
        return _parts(message)
    inside = message.get("kwargs") or message.get("data")
    if not isinstance(inside, dict):
        inside = message
    role = message.get("role") or inside.get("role") or inside.get("type") or message.get("type")
    return dict(role=_role(role), content=inside.get("content"), **{k: inside[k] for k in ("tool_calls",) if inside.get(k)})


def _parts(message):
    texts, tools, role = [], [], message.get("role")
    for part in message["parts"]:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind == "text":
            texts.append(dict(type="text", text=part.get("content")))
        elif kind == "tool_call":
            tools.append(part)
        elif kind == "tool_call_response":
            role = "tool"
        elif kind != "reasoning":
            texts.append(dict(type=kind))  # an image, a file or a sound
    content = "".join(t["text"] for t in texts) if all(isinstance(t.get("text"), str) for t in texts) else texts
    return dict(role=_role(role), content=content, **(dict(tool_calls=tools) if tools else {}))


def _reply(message, end):
    content = message.get("content")
    if isinstance(content, list):  # LangChain keeps the parts of Claude's replies
        content = "".join(p if isinstance(p, str) else str(p.get("text") or "") for p in content if isinstance(p, (str, dict))) or None
    return dict(choices=[dict(message=dict(message, content=None if message.get("tool_calls") else content), finish_reason=ENDED.get(end, end or "stop"))])


def _with_tools(request, reply):
    """Marks a request whose answer calls a tool as one that had tools. Many traces do not hold them."""
    try:
        called = reply["choices"][0]["message"].get("tool_calls")
    except (KeyError, IndexError, TypeError, AttributeError):
        return
    if request and called and not request.get("tools"):
        request["tools"] = called


def _usage(prompt, completion, read, written, cost):
    try:
        cost = float(cost)  # LangSmith writes it as a text
    except (TypeError, ValueError):
        cost = None
    return dict(prompt_tokens=prompt, completion_tokens=completion, prompt_tokens_details=dict(cached_tokens=read, cache_write_tokens=written), cost=cost)


def _fields(attributes):
    """The attributes of a span as a dict."""
    return {a["key"]: _value(a.get("value")) for a in attributes if isinstance(a, dict) and isinstance(a.get("key"), str)} \
        if isinstance(attributes, list) else {}


def _value(value):
    """{"intValue": "12"} as 12. JSON has 64 bit numbers as texts."""
    kind, inside = next(iter(value.items())) if isinstance(value, dict) and value else (None, None)
    if kind == "arrayValue":
        return [_value(v) for v in inside.get("values") or []] if isinstance(inside, dict) else None
    if kind == "kvlistValue":
        return _fields(inside.get("values")) if isinstance(inside, dict) else None
    return int(inside) if kind == "intValue" and str(inside).lstrip("-").isdigit() else inside


def _json(value):
    try:
        return json.loads(value) if isinstance(value, str) and value[:1] in ("[", "{") else value
    except (ValueError, RecursionError):
        return value
