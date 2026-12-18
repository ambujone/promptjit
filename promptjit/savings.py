"""The tokens of each call, counted from the model's usage or from the text when the reply has none."""
import math

from . import prompts

CHARS = 4  # characters for each token, about, in English text


def guess(messages, answer):
    """(prompt, completion) tokens counted from the text."""
    text = sum(len(prompts.text_of(m) or "") for m in messages)
    return math.ceil(text / CHARS), math.ceil(len(answer or "") / CHARS)


def tokens(usage, messages, answer):
    """(prompt, completion, guessed) from a reply's usage, or counted from the text when it has none."""
    try:
        counts = usage["prompt_tokens"], usage["completion_tokens"]
        if all(type(n) is int and n >= 0 for n in counts):
            return (*counts, 0)
    except (TypeError, KeyError):
        pass
    return (*guess(messages, answer), 1)
