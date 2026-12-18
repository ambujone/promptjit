"""Takes personal data out of the text that promptjit keeps: emails, phone numbers, card numbers, IBANs and the user's own patterns.

Each value becomes a placeholder such as [EMAIL_1]. The same value gets the same placeholder within one call. The small model
learns and answers with the placeholders, and its answer gets the values of its call back before the app sees it.
"""
import re

PLACEHOLDER = re.compile(r"\[[A-Z][A-Z0-9_]*_\d+\]")
NAME = re.compile(r"[A-Z][A-Z0-9_]*")


def luhn(digits):
    """True for a number whose last digit is the Luhn check digit of the rest, as on payment cards."""
    total = sum(d if i % 2 == 0 else (2 * d - 9 if d > 4 else 2 * d) for i, d in enumerate(map(int, reversed(digits))))
    return total % 10 == 0


def iban(text):
    """True for an IBAN with a right check number."""
    text = text.replace(" ", "")
    moved = text[4:] + text[:4]
    return 15 <= len(text) <= 34 and int("".join(str(int(c, 36)) for c in moved)) % 97 == 1


def digits(text):
    return re.sub(r"\D", "", text)


class Numbers:
    """Numbers written in parts, such as 4111 1111 1111 1111. A run of parts can hold several numbers or none.

    test() says if a stretch of whole parts is one number. The longest from the left that passes is replaced. A stretch has at
    most `longest` characters.
    """

    def __init__(self, run, part, test, longest):
        self.run, self.part, self.test, self.longest = re.compile(run), re.compile(part), test, longest

    def sub(self, replace, text):
        return self.run.sub(lambda m: self._stretches(replace, m.group()), text)

    def _stretches(self, replace, run):
        parts, out, done, i = list(self.part.finditer(run)), [], 0, 0
        while i < len(parts):
            start, end = parts[i].start(), i
            while end < len(parts) and parts[end].end() - start <= self.longest:
                end += 1
            found = next((j for j in range(end - 1, i - 1, -1) if self.test(run[start:parts[j].end()])), None)
            if found is None:
                i += 1
                continue
            out += [run[done:start], replace(run[start:parts[found].end()])]
            done, i = parts[found].end(), found + 1
        return "".join(out) + run[done:]


CARD = re.compile(r"\d{13,19}|\d{4}(?:[ -]\d{4}){2,3}(?:[ -]\d{1,4})?|\d{4}[ -]\d{6}[ -]\d{4,5}")  # as cards print them
# (name, rule). The user's patterns come first, then these in this order.
BUILT_IN = (
    ("EMAIL", re.compile(r"(?<![\w.%+-])[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    ("IBAN", Numbers(r"\b[A-Z]{2}\d{2}[A-Z0-9]*(?: [A-Z0-9]+)*\b", r"[A-Z0-9]+", lambda t: re.match(r"[A-Z]{2}\d{2}", t) and iban(t), 42)),
    ("CARD", Numbers(r"(?<![\w.+-])\d+(?:[ -]\d+)*(?![\w-]|\.\d)", r"\d+", lambda t: CARD.fullmatch(t) and luhn(digits(t)), 30)),
    # 9 to 15 digits with spaces, hyphens or brackets between them. Dates have 8 and IP addresses use dots.
    # Only the first part or one in brackets may be a single digit, as in +1 or (0).
    ("PHONE", Numbers(r"(?<![\w.+-])\+?\(?\d+\)?(?:(?:[ -]|(?<=\)))\(?\d+\)?)*(?![\w-]|\.\d)", r"\+?\(?\d+\)?",
                      lambda t: 9 <= len(digits(t)) <= 15 and all(len(p) > 1 for p in re.findall(r"(?<![(\d])\d+", t)[1:]), 25)),
)


def read_patterns(path):
    """The user's patterns from a file: one NAME and its regular expression on each line. Lines that start with # are notes."""
    patterns = []
    with open(path) as f:
        for number, line in enumerate(f, 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            name, *rest = line.split(None, 1)
            if not NAME.fullmatch(name) or not rest:
                raise ValueError(f"{path} line {number}: write a NAME in capitals, a space and the pattern")
            try:
                pattern = re.compile(rest[0].strip())
            except re.error as e:
                raise ValueError(f"{path} line {number}: {e}") from None
            if pattern.search(""):
                raise ValueError(f"{path} line {number}: the pattern fits an empty text")
            patterns.append((name, pattern))
    return patterns


class Redactor:
    """The rules for all calls. start() gives the redaction of one call."""

    def __init__(self, patterns=(), built_in=True):
        self.rules = list(patterns) + (list(BUILT_IN) if built_in else [])

    def start(self):
        return Redaction(self.rules)


class Redaction:
    """The placeholders of one call and the values that they stand for."""

    def __init__(self, rules):
        self.rules, self.values, self.placeholders, self.counts = rules, {}, {}, {}

    def text(self, text):
        """The text with each value replaced by its placeholder. None stays None."""
        if not text or not self.rules:
            return text
        for name, rule in self.rules:
            keep = lambda value, name=name: self._placeholder(name, value)
            text = rule.sub(keep, text) if isinstance(rule, Numbers) else rule.sub(lambda m: keep(m.group()), text)
        return text

    def _placeholder(self, name, value):
        if value not in self.placeholders:
            self.counts[name] = self.counts.get(name, 0) + 1
            self.placeholders[value] = f"[{name}_{self.counts[name]}]"
            self.values[self.placeholders[value]] = value
        return self.placeholders[value]

    def request(self, value):
        """A copy of a request with every string in it redacted. Keys stay."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {k: self.request(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.request(v) for v in value]
        return value

    def restore(self, text):
        """The text with the values of this call put back in place of their placeholders."""
        if not self.values or text is None:
            return text
        return PLACEHOLDER.sub(lambda m: self.values.get(m.group(), m.group()), text)
