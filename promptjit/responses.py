"""Calls of OpenAI's Responses API. They are read in OpenAI's chat format, as messages.py does it for Anthropic's client.

A call with a system prompt and one text that wants a text back can go to the small model. Every other call goes to the big model.

The format: https://platform.openai.com/docs/api-reference/responses/create
Its streams: https://platform.openai.com/docs/api-reference/responses-streaming
"""
import json
import secrets
import time

from . import savings

PATH = "/v1/responses"
# An answer in plain text has the same form with any value of these. A field that is not here may ask for more, so the big model answers
KNOWN = {"model", "input", "instructions", "stream", "stream_options", "temperature", "top_p", "max_output_tokens", "metadata", "user",
         "safety_identifier", "prompt_cache_key", "prompt_cache_retention", "service_tier", "truncation", "text", "reasoning", "include",
         "parallel_tool_calls", "tool_choice"}


def read(call):
    """(the call in OpenAI's chat format, whether a plain text is a whole answer to it)."""
    return chat(call), _plain(call)


def chat(call):
    """The call in OpenAI's chat format. The parts of its input stay as they are."""
    request = {k: v for k, v in call.items() if k not in ("input", "text", "instructions", "max_output_tokens")}
    said, form = call.get("input"), call.get("text")
    request["messages"] = [dict(role="user", content=said)] if isinstance(said, str) else said
    if call.get("instructions") and isinstance(request["messages"], list):
        request["messages"] = [dict(role="system", content=call["instructions"])] + request["messages"]
    if call.get("max_output_tokens"):
        request["max_completion_tokens"] = call["max_output_tokens"]
    form = form.get("format") if isinstance(form, dict) else None
    if isinstance(form, dict) and form.get("type") == "json_schema":
        request["response_format"] = dict(type="json_schema", json_schema={k: v for k, v in form.items() if k != "type"})
    elif isinstance(form, dict) and form.get("type") != "text":
        request["response_format"] = form
    return request


def _plain(call):
    asked = {k: v for k, v in call.items() if v}
    said, text, reasoning = asked.get("input"), asked.get("text", {}), asked.get("reasoning", {})
    items = said if isinstance(said, list) else [dict(role="user", content=said)]
    return (set(asked) <= KNOWN and isinstance(asked.get("model"), str) and isinstance(asked.get("instructions", ""), str)
            and isinstance(text, dict) and set(text) <= {"format", "verbosity"}
            and isinstance(reasoning, dict) and {k for k, v in reasoning.items() if v} <= {"effort"}
            and asked.get("include", []) in ([], ["reasoning.encrypted_content"]) and asked.get("tool_choice", "auto") in ("auto", "none")
            and all(isinstance(m, dict) and set(m) - {"type"} == {"role", "content"} and m.get("type", "message") == "message"
                    and m["role"] in ("system", "developer", "user") and _text(m["content"]) for m in items)
            and sum(m["role"] == "user" for m in items) == 1)


def _text(content):
    """Whether a content is one text."""
    return isinstance(content, str) or isinstance(content, list) and len(content) == 1 and isinstance(content[0], dict) \
        and set(content[0]) == {"type", "text"} and content[0]["type"] == "input_text"


def stored(call):
    """Whether OpenAI keeps the answer to a call, so that a later call can name it. It does unless the call says no."""
    return call.get("store") is not False


def goes_on(call):
    """Whether a call names an earlier answer that OpenAI keeps."""
    said = call.get("input")
    return bool(call.get("previous_response_id") or call.get("conversation") or isinstance(said, list) and any(_refers(item) for item in said))


def _refers(item):
    """Whether an item of the input stands for an earlier one. Its type may be left out."""
    return isinstance(item, dict) and (item.get("type") == "item_reference" or bool(item.get("id")) and not set(item) - {"id", "type"} and not item.get("type"))


def named(path, body):
    """Whether a call to another address of the API, such as /v1/responses/compact, names an answer of the small model. Only PATH knows those."""
    if OWN in path[len(PATH):].lower():
        return True
    try:
        call = json.loads(body)
        told(call if isinstance(call, dict) else {}, lambda end: None)
    except LookupError:
        return True
    except (ValueError, RecursionError):  # no JSON, so the big model says what is wrong
        pass
    return False


OWN = "promptjit-"  # starts the end of each id that message() gives
LOST = ("promptjit does not know this answer of the tiny AI. It keeps the last answers in memory until it stops. "
        "Send the text of the conversation in input")


def told(call, known):
    """The call with the text of each answer of the small model in place of its id, which OpenAI does not know. known(end of an id)
    returns (the call, the answer) or None. A call that names no such answer comes back as it is.

    A LookupError for an answer of the small model that is not known. A big model that ignores the id would answer without the text before it.
    """
    def items(said):
        return [dict(role="user", content=said)] if isinstance(said, str) else said if isinstance(said, list) else [] if said is None else [said]

    def find(name):
        if not isinstance(name, str) or OWN not in name.lower():
            return None
        if found := known(name.split("_", 1)[-1]):
            return found
        raise LookupError(LOST)

    said = items(call.get("input"))
    new = [dict(role="assistant", content=found[1]) if _refers(item) and (found := find(item.get("id"))) else item for item in said]
    if earlier := find(call.get("previous_response_id")):
        call = {k: v for k, v in call.items() if k != "previous_response_id"}
        new = items(earlier[0]["input"]) + [dict(role="assistant", content=earlier[1])] + new
    return call if new == said else dict(call, input=new)


def choices(reply):
    """The text of a reply as the choices of a chat completion."""
    said = [item for item in reply["output"] if isinstance(item, dict) and item.get("type") == "message"]
    parts = [p for item in said if isinstance(item.get("content"), list) for p in item["content"]]
    text = "".join(str(p.get("text")) for p in parts if isinstance(p, dict) and p.get("type") == "output_text")
    return [dict(message=dict(role="assistant", content=text or None), finish_reason="stop" if reply.get("status") == "completed" else "length")]


def completion(data, stream):
    """The body of a reply as a chat completion of OpenAI. An error if it is none."""
    if stream:  # its last event holds the whole reply
        events = [json.loads(line[5:]) for line in data.split(b"\n") if line.startswith(b"data:") and line[5:].strip() != b"[DONE]"]
        found = [e["response"] for e in events if e["type"] in ("response.completed", "response.incomplete", "response.failed")][-1]
    else:
        found = json.loads(data)
    usage = found.get("usage")
    if usage:
        usage = dict(usage, prompt_tokens=usage.get("input_tokens"), completion_tokens=usage.get("output_tokens"),
                     prompt_tokens_details=usage.get("input_tokens_details"))
    return dict(model=found.get("model"), choices=choices(found), usage=usage)


def message(call, number, text, usage):
    """A local answer as a response. It repeats the settings of the call, as OpenAI does."""
    read, written, _ = savings.tokens(usage, chat(call)["messages"], text)
    end = f"{OWN}{number}-{secrets.token_hex(8)}"  # nobody can guess the id of an answer that told() gives out
    now, same = int(time.time()), {k: call.get(k) for k in ("instructions", "max_output_tokens", "prompt_cache_key", "safety_identifier", "user")}
    part = dict(type="output_text", annotations=[], logprobs=[], text=text)
    return dict(same, id="resp_" + end, object="response", created_at=now, status="completed", background=False, completed_at=now,
                error=None, incomplete_details=None, max_tool_calls=None, model="promptjit/" + call["model"],
                output=[dict(id="msg_" + end, type="message", status="completed", content=[part], role="assistant")],
                parallel_tool_calls=call.get("parallel_tool_calls") is not False, previous_response_id=None,
                reasoning=dict(dict(effort=None, summary=None), **call.get("reasoning") or {}), service_tier="default", store=False,
                temperature=1.0 if call.get("temperature") is None else call["temperature"],
                text=dict(dict(format=dict(type="text"), verbosity="medium"), **call.get("text") or {}),
                tool_choice=call.get("tool_choice") or "auto", tools=[], top_logprobs=0, top_p=1.0 if call.get("top_p") is None else call["top_p"],
                truncation=call.get("truncation") or "disabled", metadata=call.get("metadata") or {},
                usage=dict(input_tokens=read, input_tokens_details=dict(cached_tokens=0, cache_write_tokens=0), output_tokens=written,
                           output_tokens_details=dict(reasoning_tokens=0), total_tokens=read + written))


def events(whole):
    """The same response as a stream."""
    item = whole["output"][0]
    part, begun = item["content"][0], dict(whole, status="in_progress", completed_at=None, output=[], usage=None)
    at = dict(item_id=item["id"], output_index=0, content_index=0)
    found = [dict(type="response.created", response=begun),
             dict(type="response.in_progress", response=begun),
             dict(type="response.output_item.added", output_index=0, item=dict(item, status="in_progress", content=[])),
             dict(type="response.content_part.added", **at, part=dict(part, text="")),
             dict(type="response.output_text.delta", **at, delta=part["text"], logprobs=[]),
             dict(type="response.output_text.done", **at, text=part["text"], logprobs=[]),
             dict(type="response.content_part.done", **at, part=part),
             dict(type="response.output_item.done", output_index=0, item=item),
             dict(type="response.completed", response=whole)]
    return b"".join(b"event: %s\ndata: %s\n\n" % (e["type"].encode(), json.dumps(dict(e, sequence_number=i)).encode()) for i, e in enumerate(found))
