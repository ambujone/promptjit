"""Keeps the names of special tokens in a message as text, so that a stranger's text cannot start a system message.

Chat models mark where a message starts and ends with tokens such as <|im_end|>. Some servers turn the same characters inside a
message into the real token. A space after the first character stops that: <|im_end|> becomes < |im_end|>, as in `frugl serve`.
"""
import re

MARK = re.compile(r"<(?=[|｜][^<>\s]{1,60}>|[^<>\s|｜]{1,60}[|｜]>|/?(?:start_of_turn|end_of_turn|bos|eos|s)>|</?SYS>>)|\[(?=/?(?:INST|SYSTEM_PROMPT|TOOL_CALLS|TOOL_RESULTS|AVAILABLE_TOOLS)\])")

INSIDE = {"text", "content", "source", "title", "context"}  # the parts of a content that hold text


def _text(value):
    return MARK.sub(lambda m: m.group() + " ", value)


def _marked(content):
    """A content as _text() makes it. In Anthropic's format the result of a tool and a document hold their text one level deeper."""
    if isinstance(content, str):
        return _text(content)
    if isinstance(content, list):
        return [_marked(part) if isinstance(part, dict) else part for part in content]
    if isinstance(content, dict):
        return {k: _marked(v) if k in INSIDE or (k, content.get("type")) == ("data", "text") else v for k, v in content.items()}
    return content


def plain(request):
    """The request with no special token in the text of its messages. The replies of the assistant stay as they are.

    Returns the same object when there is nothing to change, so the call can go on byte for byte.
    """
    where = "messages" if "messages" in request else "input"  # the Responses API has an input
    messages, changed = request.get(where), False
    for name in ("system", "instructions", *(["input"] if isinstance(messages, str) else [])):  # these are no messages
        if (text := _marked(request.get(name))) != request.get(name):
            request = dict(request, **{name: text})
    if not isinstance(messages, list):
        return request
    new = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") != "assistant":
            for name in ("content", "output"):  # the result of a tool is an output in the Responses API
                if (found := _marked(message.get(name))) != message.get(name):
                    message, changed = dict(message, **{name: found}), True
        new.append(message)
    return dict(request, **{where: new}) if changed else request
