"""Calls of Anthropic's client. They are read in the form of OpenAI's chat format, which the rest of promptjit works with.

Only this reading is new. The big model gets the bytes that the app sent. An answer of the small model goes out as a message of
Anthropic's API. A call for more than plain text, such as one with tools, images or thinking, always goes to the big model.

The format: https://platform.claude.com/docs/en/api/messages/create
Its streams: https://platform.claude.com/docs/en/build-with-claude/streaming
Its errors: https://platform.claude.com/docs/en/api/errors
"""
import json

from . import savings
from .claude import ENDS, usage_of

PATH = "/v1/messages"
# An answer in plain text has the same form with any value of these. A field that is not here may ask for more, so the big model answers
KNOWN = {"model", "messages", "system", "max_tokens", "stream", "temperature", "top_p", "top_k", "metadata", "service_tier", "speed",
         "inference_geo", "cache_control", "output_config", "fallbacks"}
ERRORS = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 429: "rate_limit_error", 504: "timeout_error"}


def read(call):
    """(the call in OpenAI's chat format, whether a plain text is a whole answer to it)."""
    request = {k: v for k, v in call.items() if k != "system"}
    if call.get("system") and isinstance(call.get("messages"), list):
        request["messages"] = [dict(role="system", content=call["system"])] + call["messages"]
    if form := form_of(call):
        request["response_format"] = form
    return request, _plain(call)


def form_of(call):
    """The format that a call wants its answer in, or None."""
    config = call.get("output_config")
    return config.get("format") if isinstance(config, dict) else None


def _plain(call):
    asked = {k: v for k, v in call.items() if v and (k, v) != ("thinking", {"type": "disabled"})}
    config, most, system = asked.get("output_config", {}), asked.get("max_tokens"), asked.get("system", "")
    return (set(asked) <= KNOWN and isinstance(config, dict) and set(config) <= {"effort", "format"} and isinstance(asked.get("model"), str)
            and type(most) is int and most > 0 and _text(system) and isinstance(asked.get("messages"), list)
            and all(isinstance(m, dict) and set(m) == {"role", "content"} and _text(m["content"]) for m in asked["messages"]))


def _text(content):
    """Whether a content is a text or blocks of text. The mark of a cache changes nothing in an answer."""
    return isinstance(content, str) or isinstance(content, list) and all(
        isinstance(b, dict) and b.get("type") == "text" and {k for k, v in b.items() if v} <= {"type", "text", "cache_control"} for b in content)


def completion(data, stream):
    """The body of a reply as a chat completion of OpenAI. An error if it is none."""
    found = _joined(data) if stream else json.loads(data)
    text, usage = "".join(b["text"] for b in found["content"] if b["type"] == "text"), found.get("usage") or {}
    if all(type(usage.get(k)) is int for k in ("input_tokens", "output_tokens")):
        usage = dict(usage, **usage_of(usage))  # OpenRouter adds its cost
    choice = dict(message=dict(content=text or None), finish_reason=ENDS.get(found.get("stop_reason"), "length"))
    broken = stream and not found.get("stop_reason")  # its count is the one from the start
    return dict(model=found.get("model"), choices=[choice], usage=None if broken else usage or None)


def _joined(data):
    """The message that the events of a stream make, with its text in one block."""
    found, text = dict(usage={}), []
    for line in data.split(b"\n"):
        if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
            continue
        event = json.loads(line[5:])
        if event["type"] == "message_start":
            found = dict(event["message"], usage=dict(event["message"].get("usage") or {}))
        elif event["type"] == "content_block_delta":
            text.append(event["delta"].get("text") or "")
        elif event["type"] == "message_delta":
            found["stop_reason"] = event["delta"].get("stop_reason")
            found["usage"].update({k: v for k, v in (event.get("usage") or {}).items() if v is not None})  # the counts so far, not more ones
    return dict(found, content=[dict(type="text", text="".join(text))])


def message(request, call, text, usage):
    """A local answer as a message."""
    read, written, _ = savings.tokens(usage, request["messages"], text)
    return dict(id=f"promptjit-{call}", type="message", role="assistant", model="promptjit/" + request["model"],
                content=[dict(type="text", text=text)], stop_reason="end_turn", stop_sequence=None,
                usage=dict(input_tokens=read, cache_creation_input_tokens=0, cache_read_input_tokens=0, output_tokens=written))


def events(whole):
    """The same message as a stream."""
    ends = {k: whole[k] for k in ("stop_reason", "stop_sequence")}
    found = [dict(type="message_start", message=dict(whole, content=[], stop_reason=None, usage=dict(whole["usage"], output_tokens=0))),
             dict(type="content_block_start", index=0, content_block=dict(type="text", text="")),
             dict(type="content_block_delta", index=0, delta=dict(type="text_delta", text=whole["content"][0]["text"])),
             dict(type="content_block_stop", index=0),
             dict(type="message_delta", delta=ends, usage=dict(output_tokens=whole["usage"]["output_tokens"])),
             dict(type="message_stop")]
    return b"".join(b"event: %s\ndata: %s\n\n" % (e["type"].encode(), json.dumps(e).encode()) for e in found)


def error(status, text):
    """An error of promptjit in the shape of Anthropic's."""
    return dict(type="error", error=dict(type=ERRORS.get(status, "api_error" if status >= 500 else "invalid_request_error"), message=text))
