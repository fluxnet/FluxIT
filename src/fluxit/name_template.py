"""The file-name template grammar: how a ``file_name_template`` reads a time
from a raw file's name.

One grammar, in one place. Every reader of the tokens -- onboarding placing
files (:func:`fluxit.timeline.extract_timestamp_from_filename`), the metadata
gate, the scrape comparing two templates, identify inferring one from names --
goes through this module, and a UI shows :data:`TOKENS` and
:data:`TOKEN_MEANINGS` rather than keeping a list of its own.

A template is a file name with its time written as tokens. Each token reads
exactly as many digits as it has letters. Every other character is fixed
text and matches only itself, so a template ending ``.dat`` does not read a
name ending ``.csv`` -- except :data:`WILDCARD`, ``?``, which matches any one
character. A template therefore has the name's length, extension included.
Tokens are matched longest first at every position, so ``yyyy`` is never
``yy`` twice and ``ddd`` never ``dd`` and a literal ``d``.

A template carries a year (``yyyy`` or ``yy``), a date (``mm`` and ``dd``,
or ``ddd``), ``HH`` and ``MM``, each once. Seconds are not read: a name's
seconds are fixed text, or ``??`` where they vary.
"""
# A name's time is a logger clock's, with no zone: the datetimes are naive.
# ruff: noqa: DTZ001
from __future__ import annotations

import calendar
from collections.abc import Sequence
from datetime import datetime, timedelta

#: The grammar's tokens, longest first: the order a template is read in.
TOKENS: tuple[str, ...] = ("yyyy", "ddd", "yy", "mm", "dd", "HH", "MM")

#: What each token reads, in plain words, for anything that shows the grammar.
TOKEN_MEANINGS: dict[str, str] = {
    "yyyy": "year, four digits",
    "yy": "year, two digits: 69-99 are 1969-1999, 00-68 are 2000-2068",
    "mm": "month, 01-12",
    "dd": "day of the month, 01-31",
    "ddd": "day of the year, 001-366 (001 is 1 January)",
    "HH": "hour, 00-23",
    "MM": "minute, 00-59",
}

#: The one wildcard: a ``?`` in a template matches any one character of a
#: name. It can never be a character of a Windows file name, so it never
#: stands for itself, and EddyPro's ``file_prototype`` uses it alike.
WILDCARD = "?"

#: What :data:`WILDCARD` matches, in plain words, beside :data:`TOKEN_MEANINGS`.
WILDCARD_MEANING = ("any one character (every other character that is not a "
                    "token must match the name exactly)")

#: A two-digit year at or above this is in the 1900s, below it in the 2000s
#: (Python's ``%y``, POSIX's rule).
TWO_DIGIT_YEAR_PIVOT = 69


def parts(template: str) -> tuple[str, ...]:
    """The template as the grammar reads it: its tokens and the fixed text
    between them, in order (``"yyyyddd_HHMM.dat"`` is
    ``("yyyy", "ddd", "_", "HH", "MM", ".dat")``). A part is a token when it
    is in :data:`TOKENS`; fixed text never is, since a run of it stops where
    a token starts."""
    out: list[str] = []
    i = 0
    while i < len(template):
        token = next((t for t in TOKENS if template.startswith(t, i)), None)
        if token:
            out.append(token)
            i += len(token)
            continue
        j = i
        while j < len(template) and not any(template.startswith(t, j) for t in TOKENS):
            j += 1
        out.append(template[i:j])
        i = j
    return tuple(out)


def compose(segments: Sequence[tuple[str, bool]]) -> str:
    """A template from its pieces in order, each ``(text, is_token)``, that
    :func:`parts` reads back as those tokens.

    A name's own letters can spell a token -- ``eddypro`` holds ``dd``,
    ``Hamm`` holds ``mm``, a ``y`` before a ``yyyy`` makes it read one place
    early -- and fixed text holding one is a template that reads the wrong
    digits or a token twice. Wherever :func:`parts` would find a token that is
    not one of the pieces' own, at its own place, the fixed characters it
    covers are written as :data:`WILDCARD`: ``e??ypro``, ``Ha??``.
    """
    chars: list[str] = []
    fixed: list[bool] = []
    own: dict[int, str] = {}
    for text, is_token in segments:
        if is_token:
            own[len(chars)] = text
        chars.extend(text)
        fixed.extend([not is_token] * len(text))
    i = 0
    while i < len(chars):
        text = "".join(chars)
        token = next((t for t in TOKENS if text.startswith(t, i)), None)
        if token is None:
            i += 1
        elif own.get(i) == token:
            i += len(token)
        else:
            covered = [k for k in range(i, i + len(token)) if fixed[k]]
            for k in covered:
                chars[k] = WILDCARD
            if not covered:
                # tokens against tokens: nothing fixed to mask; the template
                # is left for the reader to refuse
                i += 1
    return "".join(chars)


def problem(template: str) -> str:
    """Why the grammar cannot read a time with ``template``, or ``""``."""
    tokens = [p for p in parts(template) if p in TOKENS]
    twice = sorted({t for t in tokens if tokens.count(t) > 1}, key=TOKENS.index)
    if twice:
        return f"the token(s) {' '.join(twice)} appear more than once"
    have = set(tokens)
    if {"yyyy", "yy"} <= have:
        return "it carries both yyyy and yy: one year only"
    if "ddd" in have and have & {"mm", "dd"}:
        return ("it carries ddd (day of the year) with mm or dd: a date is "
                "either mm and dd, or ddd")
    missing = []
    if not have & {"yyyy", "yy"}:
        missing.append("yyyy or yy")
    if "ddd" not in have:
        missing += [t for t in ("mm", "dd") if t not in have]
    missing += [t for t in ("HH", "MM") if t not in have]
    if missing:
        return (f"it lacks {', '.join(missing)}: a template needs a year "
                "(yyyy or yy), a date (mm and dd, or ddd), HH and MM")
    return ""


def full_year(digits: str) -> int:
    """A year from its ``yyyy`` or ``yy`` digits."""
    year = int(digits)
    if len(digits) == 2:
        year += 1900 if year >= TWO_DIGIT_YEAR_PIVOT else 2000
    return year


def stamp(year: str, hour: str, minute: str, *, month: str | None = None,
          day: str | None = None, day_of_year: str | None = None) -> datetime:
    """The naive time the digits of a stamp say; ``ValueError`` when there is
    none (month 13, 30 February, day 366 of a common year)."""
    y = full_year(year)
    if day_of_year is not None:
        doy = int(day_of_year)
        last = 366 if calendar.isleap(y) else 365
        if not 1 <= doy <= last:
            raise ValueError(f"day of the year {day_of_year} is not in 001-{last:03d} of {y}")
        date = datetime(y, 1, 1) + timedelta(days=doy - 1)
        return datetime(date.year, date.month, date.day, int(hour), int(minute))
    return datetime(y, int(month), int(day), int(hour), int(minute))


def _fixed_text_matches(text: str, fixed: str) -> bool:
    return all(f in (WILDCARD, c) for c, f in zip(text, fixed, strict=True))


def mismatch(filename: str, template: str) -> str:
    """Why ``filename`` is not a name ``template`` reads, or ``""`` when it
    is: another length, fixed text that differs, or a token over characters
    that are not its digits. Says nothing of the template itself
    (:func:`problem`) nor of whether its digits are a time (:func:`read`)."""
    if len(filename) != len(template):
        return (f"the name has {len(filename)} characters, the template "
                f"{len(template)}")
    i = 0
    for p in parts(template):
        text = filename[i:i + len(p)]
        if p in TOKENS:
            if not (text.isascii() and text.isdigit()):
                return f"{p} falls on {text!r}, not {len(p)} digits"
        elif not _fixed_text_matches(text, p):
            return (f"the template's fixed text {p!r} is {text!r} in the name "
                    f"({WILDCARD} matches any one character)")
        i += len(p)
    return ""


def read(filename: str, template: str) -> datetime:
    """The naive time ``template`` reads from ``filename``.

    ``ValueError`` when the template is not one the grammar reads, when the
    name does not match it (:func:`mismatch`: another length, fixed text that
    differs, a token over non-digits), or when its digits are no time.
    """
    why = problem(template)
    if why:
        raise ValueError(f"file_name_template {template!r} cannot be read: {why}.")
    off = mismatch(filename, template)
    if off:
        raise ValueError(f"Filename '{filename}' does not match template "
                         f"'{template}': {off}.")
    fields: dict[str, str] = {}
    i = 0
    for p in parts(template):
        if p in TOKENS:
            fields[p] = filename[i:i + len(p)]
        i += len(p)
    return stamp(fields.get("yyyy") or fields["yy"], fields["HH"], fields["MM"],
                 month=fields.get("mm"), day=fields.get("dd"),
                 day_of_year=fields.get("ddd"))
