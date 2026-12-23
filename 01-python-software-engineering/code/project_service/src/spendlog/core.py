"""The rules of Spendlog: entries, amounts and sums. Not run yet as part of this package.

One entry per line: date, category, amount and, if you like, a note.

    2026-03-08,food,21.30,"bread, milk"

Amounts are whole cents everywhere in the program. They are text only in files and reports.
Python 3.12 or newer, standard library only.
"""

import csv
import io
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path


class BadLine(ValueError):
    """A line that is not a valid entry."""


@dataclass(frozen=True)
class Entry:
    """One purchase."""

    day: date
    category: str  # lower case, not empty
    cents: int  # greater than zero
    note: str = ""


def parse_amount(text: str) -> int:
    """Turn "12.50" into 1250. Raise ValueError if the text is not an amount above zero."""
    whole, dot, part = text.strip().partition(".")
    digits = whole + part
    if not (digits.isascii() and digits.isdigit() and whole):
        raise ValueError(f"not an amount: {text!r}")
    if dot and len(part) not in (1, 2):
        raise ValueError(f"an amount needs one or two digits after the point: {text!r}")
    cents = int(whole) * 100 + int(part.ljust(2, "0"))
    if cents == 0:
        raise ValueError(f"an amount must be above zero: {text!r}")
    return cents


def format_cents(cents: int) -> str:
    """Turn 1250 into "12.50". Cents must be zero or more."""
    if cents < 0:
        raise ValueError(f"cents must be zero or more: {cents}")
    return f"{cents // 100}.{cents % 100:02d}"


def parse_line(line: str) -> Entry:
    """Turn one CSV line into an Entry. Raise BadLine if anything in it is wrong."""
    try:
        fields = next(csv.reader([line], strict=True))
    except csv.Error as error:
        raise BadLine(f"not a CSV line: {error}") from error
    if len(fields) not in (3, 4):
        raise BadLine(f"expected 3 or 4 fields, got {len(fields)}")

    day_text = fields[0].strip()
    try:
        day = date.fromisoformat(day_text)
        cents = parse_amount(fields[2])
    except ValueError as error:
        raise BadLine(str(error)) from error
    if day.isoformat() != day_text:  # fromisoformat also accepts forms such as 20260301
        raise BadLine(f"a date must look like 2026-03-01: {day_text!r}")

    category = fields[1].strip().lower()
    if not category:
        raise BadLine("the category is empty")
    return Entry(day, category, cents, fields[3] if len(fields) == 4 else "")


def read_entries(path: Path) -> Iterator[Entry]:
    """Yield the entries of a file one at a time. Blank lines are skipped."""
    with open(path, encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                entry = parse_line(line)
            except BadLine as error:
                raise BadLine(f"{path}, line {number}: {error}") from error
            yield entry


def append_entry(path: Path, entry: Entry) -> None:
    """Add one entry to the end of the file. Refuse an entry that could not be read back."""
    row = [entry.day.isoformat(), entry.category, format_cents(entry.cents), entry.note]
    buffer = io.StringIO()
    csv.writer(buffer, lineterminator="\n").writerow(row)
    line = buffer.getvalue()
    if line.count("\n") != 1 or "\r" in line:
        raise ValueError("an entry must fit on one line")
    if parse_line(line) != entry:
        raise ValueError(f"this entry would change when read back: {entry}")

    data = line.encode("utf-8")
    with open(path, "a+b") as file:
        if file.seek(0, io.SEEK_END) > 0:
            file.seek(-1, io.SEEK_END)
            if file.read(1) != b"\n":  # the last line was typed by hand, without Enter
                data = b"\n" + data
        file.write(data)


def totals(entries: Iterable[Entry]) -> dict[str, int]:
    """Add up the cents per category, in the order the categories were first seen."""
    result: dict[str, int] = {}
    for entry in entries:
        result[entry.category] = result.get(entry.category, 0) + entry.cents
    return result


def in_month(entries: Iterable[Entry], month: str) -> Iterator[Entry]:
    """Yield only the entries of one month, written as "2026-03"."""
    return (entry for entry in entries if entry.day.isoformat()[:7] == month)


def largest_first(summary: dict[str, int]) -> list[tuple[str, int]]:
    """Sort (category, cents) pairs: largest amount first, equal amounts by name."""
    return sorted(summary.items(), key=lambda pair: (-pair[1], pair[0]))


def over_limits(summary: dict[str, int], limits: dict[str, int]) -> dict[str, int]:
    """Return category -> cents above its limit. Spending exactly the limit is allowed."""
    return {
        category: spent - limits[category]
        for category, spent in largest_first(summary)
        if category in limits and spent > limits[category]
    }


def page(
    entries: Iterable[Entry],
    after: int,
    limit: int,
    category: str | None = None,
    month: str | None = None,
) -> tuple[list[Entry], int | None]:
    """Return up to `limit` matching entries behind position `after`, and the next cursor.

    A position is the place in the file, counted from 1 before filtering. Entries are only ever
    added at the end, so a position never changes. The cursor is None on the last page.
    """
    found: list[Entry] = []
    last = after
    for position, entry in enumerate(entries, start=1):
        if position <= after:
            continue
        if category is not None and entry.category != category:
            continue
        if month is not None and entry.day.isoformat()[:7] != month:
            continue
        if len(found) == limit:
            return found, last
        found.append(entry)
        last = position
    return found, None
