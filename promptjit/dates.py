"""Finds dates and times in a text, so that their numbers are not taken for part of a phone or card number."""
import re

YEAR, MONTH, DAY = r"(?:19|20)\d\d", r"(?:0?[1-9]|1[0-2])", r"(?:0?[1-9]|[12]\d|3[01])"
MM, DD = r"(?:0[1-9]|1[0-2])", r"(?:0[1-9]|[12]\d|3[01])"
HOUR, SIXTY = r"(?:[01]\d|2[0-3])", r"[0-5]\d"
NAME = r"(?i:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[A-Za-z]{0,6}\.?"
DAY_NAME = DAY + r"(?:st|nd|rd|th)?"
# +0700 after a time. No phone number starts with +0. One such as +1200 can, so no more digits may follow it
OFFSET = rf"(?: ?[+-](?:0\d:?{SIXTY}|1[0-4]:?(?:00|30|45)(?![ -]?\d))(?!\d))?"
SECONDS = rf":{SIXTY}(?:[.,]\d+)?"
CLOCK = rf"(?:\d{{2,3}}:{SIXTY}(?:{SECONDS})?|\d:{SIXTY}{SECONDS}){OFFSET}"


def either(*kinds):
    return "(?:" + "|".join(kinds) + ")"


def split_by(separators, *orders):
    """The orders of day, month and year, with the same separator in both places."""
    return either(*(sep.join(order) for sep in separators for order in orders))


ORDERS = ((YEAR, MONTH, DAY), (DAY, MONTH, YEAR), (MONTH, DAY, YEAR))
SHORT = ((DAY, MONTH, r"\d\d"), (MONTH, DAY, r"\d\d"), (r"\d\d", MM, DD))
# 14 30 or 143005 after a date, when no other number follows
REST = rf"(?:[ T-]{HOUR}(?:[ -]?{SIXTY}){{1,2}}(?![ -]?\d))?"
# These are dates wherever they stand
SURE = either(split_by(("-", "/", r"\."), *ORDERS) + REST, split_by("/", *SHORT), rf"{NAME} {DAY_NAME},? {YEAR}", rf"{DAY_NAME} {NAME},? {YEAR}",
              rf"{NAME} {DAY_NAME} {CLOCK} {YEAR}{OFFSET}")
# These can be part of a phone number too, such as the end of 030 12 10 2012
LOOSE = either(rf"{split_by(' ', *ORDERS)}(?! {YEAR}\b(?! {MM} {DD}))(?!-){REST}",
               rf"{YEAR}{MM}{DD}(?:[ T-]?{HOUR}{SIXTY}{SIXTY}(?:\d{{3}})?(?![ -]?\d))?",
               split_by("-", *SHORT), rf"{YEAR}-{MM}", rf"{MM}-{YEAR}", rf"{NAME},? {YEAR}") + r"(?!:\d)"
END = r"(?=T\d|(?!\w|[/.-]\d))"
DATES = re.compile(rf"(?<![\w.+/-])(?:(?P<sure>{SURE}(?:-{SURE})?)|(?P<loose>{LOOSE}(?:-{LOOSE})?)){END}(?P<then>(?=(?:T|,? ){CLOCK}))?"
                   rf"|(?<![\d:.])(?:(?P<clock>{CLOCK})|\d:{SIXTY})(?!\d|:\d)")


def spans(text):
    """(start, end, sure) of each date and time in the text, the first one first."""
    return [(*m.span(), bool(m["sure"] or m["clock"] or m["then"] is not None)) for m in DATES.finditer(text)]
