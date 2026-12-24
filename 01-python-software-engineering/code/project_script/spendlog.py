"""Spendlog, the script (project 1.9). Run on Python 3.12, on macOS.

    uv run code/project_script/spendlog.py spending.csv
    uv run code/project_script/spendlog.py spending.csv --month 2026-03

An entry is a tuple: (day, category, cents, note). Amounts are whole cents.
Python 3.12 or newer, standard library only.
"""

import argparse
import csv
import sys
from datetime import date


class BadLine(ValueError):
    """A line that is not a valid entry."""


def parse_amount(text):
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


def format_cents(cents):
    """Turn 1250 into "12.50"."""
    return f"{cents // 100}.{cents % 100:02d}"


def parse_line(line):
    """Turn one CSV line into an entry. Raise BadLine if anything in it is wrong."""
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
    return day, category, cents, fields[3] if len(fields) == 4 else ""


def read_entries(path):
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


def in_month(entries, month):
    """Yield only the entries of one month, written as "2026-03"."""
    for entry in entries:
        if entry[0].isoformat()[:7] == month:
            yield entry


def totals(entries):
    """Add up the cents per category."""
    result = {}
    for _day, category, cents, _note in entries:
        result[category] = result.get(category, 0) + cents
    return result


def largest_first(summary):
    """Sort (category, cents) pairs: largest amount first, equal amounts by name."""
    return sorted(summary.items(), key=lambda pair: (-pair[1], pair[0]))


def report(summary):
    """Return the report as one text."""
    rows = largest_first(summary) + [("total", sum(summary.values()))]
    return "\n".join(f"{name:<10}{format_cents(cents):>8}" for name, cents in rows)


def month_text(text):
    """Check the value of --month. argparse shows the message to the user."""
    try:
        date.fromisoformat(text + "-01")
    except ValueError:
        raise argparse.ArgumentTypeError(f"a month must look like 2026-03: {text!r}") from None
    return text


def main(argv=None):
    """Run the program. Return 0 if it worked and 1 if the file could not be used."""
    parser = argparse.ArgumentParser(description="Add up spending per category.")
    parser.add_argument("file", help="a CSV file: date,category,amount,note")
    parser.add_argument("--month", type=month_text, help="only this month, for example 2026-03")
    args = parser.parse_args(argv)

    try:
        entries = read_entries(args.file)
        if args.month:
            entries = in_month(entries, args.month)
        summary = totals(entries)  # the file is really read here
    except (BadLine, OSError, UnicodeDecodeError) as error:
        print(f"spendlog: {error}", file=sys.stderr)
        return 1

    print(report(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
