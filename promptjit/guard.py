"""The check that every local answer must pass, and the comparison with the big model's answer."""
import importlib.util
import json
import re
import traceback

from .redact import PLACEHOLDER

TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None),
         "integer": int, "number": (int, float)}
UNQUOTED = re.compile(r'("(?:[^"\\]|\\.)*"?)|' + PLACEHOLDER.pattern, re.S)  # group 1 is a string, where a placeholder stays
NOTES = {"$schema", "$id", "title", "description", "default", "examples"}  # schema words that check nothing
LABEL_LENGTH = 64  # longest answer that counts as a label


def _parse(text):
    """The JSON object or list in an answer, or None."""
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, (dict, list)) else None


def _plain(text):
    return " ".join(text.split()).rstrip(".?! ").casefold()


def same(small, big):
    """Equal as JSON, or equal as text without case, extra spaces and a closing mark."""
    a, b = _parse(small), _parse(big)
    return _plain(small) == _plain(big) if a is None or b is None else a == b


def unnumbered(text):
    """The text with [EMAIL] for [EMAIL_1], so that the shapes of two calls can be compared."""
    return PLACEHOLDER.sub(lambda m: m[0].rpartition("_")[0] + "]", text)


def label(answer, redaction=None):
    """A short answer as a label for the watch on new answers, or None for a long one.

    Long free text is rarely the same twice, so a new long answer says nothing about a new kind of message.
    Labels are kept on the disk, so personal data becomes a placeholder without its number. redaction: as in shape().
    """
    answer = unnumbered(redaction.text(answer) if redaction else answer)
    value = _parse(answer)
    text = _plain(answer) if value is None else json.dumps(value, sort_keys=True)
    return text if len(text) <= LABEL_LENGTH else None


def shape(text, redaction=None):
    """What an answer looks like: the keys and types of its JSON, one line of text or several lines.

    Shapes are kept on the disk, so personal data in a key becomes a placeholder without its number, such as [EMAIL].
    redaction: that of the call. None for a logged answer, which is redacted already. A placeholder that stands there for a
    number without quotes counts as a number.
    """
    def of(value):
        if isinstance(value, dict):
            parts = [(unnumbered(redaction.text(k) if redaction else k), of(v)) for k, v in value.items()]
            return dict(sorted(parts, key=lambda part: (part[0], json.dumps(part[1]))))
        if isinstance(value, list):
            return [of(value[0])] if value else []
        return "number" if type(value) in (int, float) else type(value).__name__
    value = _parse(text)
    if value is None and redaction is None:
        value = _parse(UNQUOTED.sub(lambda m: m[1] or "0", text))
    if value is not None:
        return json.dumps(of(value))
    return "empty" if not text.strip() else "lines" if "\n" in text.strip() else "line"


def check_schema(schema, at="schema"):
    """Stops at the start for a schema word that the guard would otherwise ignore."""
    known = {"type", "enum", "required", "properties", "additionalProperties", "items"}
    unknown = set(schema) - known - NOTES
    if unknown:
        raise ValueError(f"{at}: promptjit does not check {', '.join(sorted(unknown))}")
    types = schema.get("type", [])
    if not set([types] if isinstance(types, str) else types) <= set(TYPES):
        raise ValueError(f"{at}: unknown type {types}")
    if not isinstance(schema.get("additionalProperties", True), bool):
        raise ValueError(f"{at}: additionalProperties must be true or false")
    for name, part in schema.get("properties", {}).items():
        check_schema(part, f"{at}.{name}")
    if "items" in schema:
        check_schema(schema["items"], f"{at}.items")


def fits(value, schema):
    types = schema.get("type")
    if types is not None:
        def is_a(name):
            if isinstance(value, bool) and name != "boolean":
                return False
            return isinstance(value, TYPES[name]) or name == "integer" and isinstance(value, float) and value.is_integer()
        if not any(is_a(t) for t in ([types] if isinstance(types, str) else types)):
            return False
    if "enum" in schema and value not in schema["enum"]:
        return False
    if isinstance(value, dict):
        known = schema.get("properties", {})
        if not set(schema.get("required", ())) <= set(value):
            return False
        if schema.get("additionalProperties") is False and not set(value) <= set(known):
            return False
        return all(fits(v, known[k]) for k, v in value.items() if k in known)
    if isinstance(value, list) and "items" in schema:
        return all(fits(v, schema["items"]) for v in value)
    return True


class Guard:
    """settings: {"schema": {...}}, {"allowed": [...]}, {"python": "checks.py"} or nothing.

    The Python file may define check(messages, answer), which says if an answer may be used, and
    same(messages, small, big), which says if two answers count as the same.
    """

    def __init__(self, settings=None):
        settings = settings or {}
        if len(settings) > 1 or not set(settings) <= {"schema", "allowed", "python"}:
            raise ValueError("check must have one of schema, allowed or python")
        self.schema, self.allowed, self.user = settings.get("schema"), None, None
        if self.schema is not None:
            check_schema(self.schema)
        if "allowed" in settings:
            self.allowed = {_plain(a) for a in settings["allowed"]}
        if "python" in settings:
            spec = importlib.util.spec_from_file_location("promptjit_user_check", settings["python"])
            self.user = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(self.user)
            if not (hasattr(self.user, "check") or hasattr(self.user, "same")):
                raise ValueError(f"{settings['python']} defines neither check nor same")

    @property
    def wrong_means(self):
        return "your same() function says no" if hasattr(self.user, "same") else "different from the big model"

    def ok(self, messages, answer, shapes, redaction=None):
        """shapes: the shapes of the big model's answers so far, for the default check. redaction: as in shape()."""
        if not answer.strip():
            return False
        if self.schema is not None:
            try:
                return fits(json.loads(answer), self.schema)
            except ValueError:
                return False
        if self.allowed is not None:
            return _plain(answer) in self.allowed
        if hasattr(self.user, "check"):
            return self._ask_user(self.user.check, messages, answer)
        return shape(answer, redaction) in shapes

    def misfit(self, messages, answer):
        """Whether an answer of the big model fails the check of the config. The learned shapes are no such check."""
        own = self.schema is not None or self.allowed is not None or hasattr(self.user, "check")
        return own and not self.ok(messages, answer, ())

    def same(self, messages, small, big):
        if hasattr(self.user, "same"):
            return self._ask_user(self.user.same, messages, small, big)
        return same(small, big)

    @staticmethod
    def _ask_user(function, *args):
        """A user function that fails counts as a no, so the call goes to the big model."""
        try:
            return bool(function(*args))
        except Exception:
            traceback.print_exc()
            return False
