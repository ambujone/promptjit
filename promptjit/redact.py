"""Takes personal data out of the text that promptjit keeps: emails, phone numbers, card numbers, IBANs and the user's own patterns.

Each value becomes a placeholder such as [EMAIL_1]. The same value gets the same placeholder within one call. The small model
learns and answers with the placeholders, and its answer gets the values of its call back before the app sees it.
"""
import bisect
import re

from . import dates

PLACEHOLDER = re.compile(r"\[[A-Z][A-Z0-9_]*_\d+\]")
NAME = re.compile(r"[A-Z][A-Z0-9_]*")


LETTERS = {ord(c): str(i) for i, c in enumerate("ABCDEFGHIJKLMNOPQRSTUVWXYZ", 10)}
IBAN_START = re.compile(r"[A-Z]{2}\d{2}")
FOUR = 10 ** 6 % 97  # moves digits left by those of two letters and two digits
DOUBLED = str.maketrans("0123456789", "0246813579")  # each digit times two, with the digits of the result added


def luhn(digits):
    """True for a number whose last digit is the Luhn check digit of the rest, as on payment cards."""
    return sum(map(int, digits[-1::-2] + digits[-2::-2].translate(DOUBLED))) % 10 == 0


SHORTEST = 9  # digits of a phone number. Cards and IBANs have more


class Numbers:
    """Numbers written in parts, such as 4111 1111 1111 1111. A run of parts can hold several numbers or none.

    last(parts, i) returns the last part of the longest number that starts with part i, or None. A part is (start, end, text).
    With `read` it has read(text) in place of the text. Parts of a date or a time belong to no number when `dates` is true.
    """

    def __init__(self, run, part, last, read=str, dates=False):
        self.run, self.part, self.last, self.read, self.dates = re.compile(run), re.compile(part), last, read, dates

    def sub(self, replace, text):
        out, done, found, starts = [], 0, None, None
        for run in self.run.finditer(text):
            if run.end() - run.start() < SHORTEST:
                continue
            parts = [(*m.span(), self.read(m[0])) for m in self.part.finditer(text, *run.span())]
            if all(self.last(parts, i) is None for i in range(len(parts))):
                continue
            stretches = [parts]
            if self.dates:
                if found is None:  # only now, since most texts hold no number to compare with
                    found = dates.spans(text)
                    starts = [start for start, _, _ in found]
                first = max(bisect.bisect_right(starts, run.start()) - 1, 0)
                stretches = without_dates(parts, found[first:bisect.bisect_left(starts, run.end())])
            for stretch in stretches:
                i = 0
                while i < len(stretch):
                    last = self.last(stretch, i)
                    if last is not None:
                        start, end = stretch[i][0], stretch[last][1]
                        out += [text[done:start], replace(text[start:end])]
                        done, i = end, last
                    i += 1
        return "".join(out) + text[done:]


def without_dates(parts, found):
    """The stretches of parts between the dates and times in `found`, which are those of dates.spans() near the parts."""
    groups, k = [], 0  # [the date or None, its parts]
    for part in parts:
        while k < len(found) and found[k][1] <= part[0]:
            k += 1
        date = found[k] if k < len(found) and found[k][0] < part[1] else None
        if groups and groups[-1][0] == date:
            groups[-1][1].append(part)
        else:
            groups.append([date, [part]])
    stretches, joined = [], False  # joined: the last part before was no date
    for i, (date, group) in enumerate(groups):
        if date is not None:
            before, after = ([] if not 0 <= j < len(groups) or groups[j][0] else groups[j][1] for j in (i - 1, i + 1))
            rest = [sum(len(p[2].strip("+()")) for p in side) for side in (before, after)]
            # Too few digits for a number of their own next to it: then it is part of a phone number, as in +49 30 12-10-2012
            if date[2]:
                is_date = not (0 < rest[0] < SHORTEST and any(c in p[2] for p in before for c in "+("))
            else:
                is_date = not any(0 < n < SHORTEST for n in rest)
            if is_date:
                joined = False
                continue
        if joined:
            stretches[-1] += group
        else:
            stretches.append(list(group))
        joined = True
    return stretches


def last_of_phone(parts, i):
    """9 to 15 digits in at most 25 characters. Only the first part or one in brackets may be a single digit, as in +1 or (0)."""
    start, count, plain, years, last = parts[i][0], 0, False, True, None
    for j in range(i, len(parts)):
        _, end, text = parts[j]
        n = len(text.strip("+()"))
        count += n
        if count > 15 or end - start > 25 or plain and n == 1 and "(" not in text:
            break
        plain = plain or "(" not in text
        years = years and n == 4 and text[:2] in ("19", "20")
        if count >= SHORTEST and not years:  # 2024 2025 2026 is no phone number
            last = j
    return last


def last_of_card(parts, i):
    """Digits in the groups that cards use, such as 4-4-4-4 or 4-6-5, with a right check digit."""
    first = parts[i][2]
    if len(first) != 4:
        return i if 13 <= len(first) <= 19 and luhn(first) else None
    groups = [p[2] for p in parts[i:i + 5]]
    sizes = [len(g) for g in groups]
    fits = [n for n in (5, 4) if len(sizes) >= n and sizes[:n - 1] == [4] * (n - 1) and sizes[n - 1] <= 4]
    fits += [3] if sizes[:3] in ([4, 4, 4], [4, 6, 4], [4, 6, 5]) else []
    return next((i + n - 1 for n in fits if luhn("".join(groups[:n]))), None)


def iban_part(text):
    """(length, the first four as a number, the rest as a number, the factor that moves digits left by the rest) of a part.

    Letters count as 10 to 35. Only a part that can start an IBAN has the first four apart, the others have None there.
    """
    starts = IBAN_START.match(text)
    number = (text[4:34] if starts else text[:34]).translate(LETTERS)  # none is longer than 34
    return len(text), int(text[:4].translate(LETTERS)) if starts else None, int(number or 0) % 97, pow(10, len(number), 97)


def last_of_iban(parts, i):
    """15 to 34 letters and digits. With the first four moved to the end the number must leave 1 when divided by 97."""
    start, _, (_, first, _, _) = parts[i]
    if first is None:
        return None
    count, rest, last = 0, 0, None
    for j in range(i, len(parts)):
        _, end, (length, again, number, factor) = parts[j]
        if j > i and again is not None:  # it looks like a start too, but here its first four come before the rest
            number, factor = (again * factor + number) % 97, factor * FOUR % 97
        count += length
        if count > 34 or end - start > 42:
            break
        rest = (rest * factor + number) % 97
        if count >= 15 and (rest * FOUR + first) % 97 == 1:
            last = j
    return last


# (name, rule). The user's patterns come first, then these in this order.
BUILT_IN = (
    ("EMAIL", re.compile(r"(?<![\w.%+-])[\w.%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")),
    ("IBAN", Numbers(r"\b[A-Z]{2}\d{2}[A-Z0-9]*(?: [A-Z0-9]+)*\b", r"[A-Z0-9]+", last_of_iban, iban_part)),
    ("CARD", Numbers(r"(?<![\w.+-])\d+(?:[ -]\d+)*(?![\w-]|\.\d)", r"\d+", last_of_card, dates=True)),
    # The parts are split by spaces, hyphens or brackets. IP addresses use dots.
    ("PHONE", Numbers(r"(?<![\w.+-])\+?\(?\d+\)?(?:(?:[ -]|(?<=\)))\(?\d+\)?)*(?![\w-]|\.\d)", r"\+?\(?\d+\)?", last_of_phone,
                      dates=True)),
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


FIELDS = {"model", "messages", "role", "content", "type", "text"}  # promptjit reads these, so a pattern must not rename them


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

    def after(self, text):
        """New values get the numbers after those of the placeholders that this text holds already."""
        for found in PLACEHOLDER.findall(text):
            name, _, number = found[1:-1].rpartition("_")
            self.counts[name] = max(self.counts.get(name, 0), int(number))

    def request(self, value):
        """A copy of a request with every string in it redacted, also the names of fields that the API does not define."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {k if k in FIELDS else self.text(k): v if k == "role" else self.request(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.request(v) for v in value]
        return value

    def restore(self, text):
        """The text with the values of this call put back in place of their placeholders."""
        if not self.values or text is None:
            return text
        return PLACEHOLDER.sub(lambda m: self.values.get(m.group(), m.group()), text)
