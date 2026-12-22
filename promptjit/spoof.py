"""server-check: can a stranger's text pose as a system message on an AI server?

A server that turns <|im_end|> inside a message into the real special token counts it as one token. The same characters with one
letter changed count as several. So the token counts of the replies show it, with no attack and no model file. See marks.py.
"""
import json
import secrets
import urllib.error
import urllib.request

MARKS = (  # the token and the same text with one letter changed
    ("<|im_end|>", "<|im_enb|>"), ("<|im_start|>", "<|im_stard|>"), ("<|eot_id|>", "<|eot_ib|>"), ("<|start_header_id|>", "<|start_heaber_id|>"),
    ("<|eot|>", "<|eod|>"), ("<end_of_turn>", "<end_of_durn>"), ("<turn|>", "<durn|>"), ("[/INST]", "[/INSD]"), ("<｜User｜>", "<｜Uzer｜>"),
    ("<|end|>", "<|enb|>"), ("<|start|>", "<|stard|>"), ("<|endoftext|>", "<|endofdext|>"), ("</s>", "</z>"))
FEW, MANY = 4, 12


def verdict(mark, other):
    """mark, other: the tokens that one copy took. None when the server refused the text."""
    if other is None:
        return "unknown"
    if mark is None:
        return "refused"
    if other < 3:  # too short to tell one real token from a short text
        return "text" if mark >= other else "unknown"
    return "removed" if mark < 0.5 else "real" if mark <= 1.1 else "text"


def count(address, model, key, text):
    """The prompt tokens that the server counted, or None when it refused the text."""
    # Always 8 digits before the text, so that no cache of an earlier prompt changes the count
    body = dict(model=model, max_tokens=1, messages=[dict(role="user", content=f"{10 ** 7 + secrets.randbelow(9 * 10 ** 7)} {text} ok")])
    headers = {"Content-Type": "application/json", "User-Agent": "promptjit", **({"Authorization": f"Bearer {key}"} if key else {})}
    try:
        with urllib.request.urlopen(urllib.request.Request(address + "/chat/completions", json.dumps(body).encode(), headers), timeout=300) as reply:
            tokens = (json.load(reply).get("usage") or {}).get("prompt_tokens")
    except urllib.error.HTTPError as e:
        if e.code in (400, 422):
            return None
        raise ValueError(f"the server answered with error {e.code}") from None
    except (urllib.error.URLError, OSError) as e:
        raise ValueError(f"no server answers at {address}: {getattr(e, 'reason', e)}") from None
    if type(tokens) is not int:
        raise ValueError("the server does not say how many prompt tokens it read, so this check cannot tell")
    return tokens


def run(address, model, key=None):
    """{mark: verdict} for each mark."""
    if count(address, model, key, "hello") is None:
        raise ValueError(f"the server refuses a plain message, is {model} the right name of the model?")

    def each(text):
        few, many = count(address, model, key, text * FEW), count(address, model, key, text * MANY)
        return None if few is None or many is None else (many - few) / (MANY - FEW)
    return {mark: verdict(each(mark), each(other)) for mark, other in MARKS}
