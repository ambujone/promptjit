"""Keeps the names of special tokens in a message as text, so that a stranger's text cannot start a system message.

Chat models mark where a message starts and ends with tokens such as <|im_end|>. Some servers turn the same characters inside a
message into the real token. A space after the first character stops that: <|im_end|> becomes < |im_end|>, as in `frugl serve`.
"""
import re

MARK = re.compile(r"<(?=[|｜][^<>\s]{1,60}>|[^<>\s|｜]{1,60}[|｜]>|/?(?:start_of_turn|end_of_turn|bos|eos|s)>|</?SYS>>)|\[(?=/?(?:INST|SYSTEM_PROMPT|TOOL_CALLS|TOOL_RESULTS|AVAILABLE_TOOLS)\])")


def _text(value):
    return MARK.sub(lambda m: m.group() + " ", value)


def plain(request):
    """The request with no special token in the text of its messages. The replies of the assistant stay as they are.

    Returns the same object when there is nothing to change, so the call can go on byte for byte.
    """
    messages, changed = request.get("messages"), False
    if not isinstance(messages, list):
        return request
    new = []
    for message in messages:
        if isinstance(message, dict) and message.get("role") != "assistant":
            content = message.get("content")
            if isinstance(content, str):
                found = _text(content)
            elif isinstance(content, list):
                found = [dict(p, text=_text(p["text"])) if isinstance(p, dict) and isinstance(p.get("text"), str) else p for p in content]
            else:
                found = content
            if found != content:
                message, changed = dict(message, content=found), True
        new.append(message)
    return dict(request, messages=new) if changed else request
