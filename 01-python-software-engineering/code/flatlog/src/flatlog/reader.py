"""Read the shared file and refuse what cannot be right."""

import csv
from collections.abc import Iterator, Sequence
from datetime import date
from pathlib import Path

from flatlog.model import Purchase


class BadLine(ValueError):
    """A line that is not a valid purchase."""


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


def parse_row(row: list[str]) -> Purchase:
    """Turn the fields of one line into a Purchase. Raise ValueError if one is wrong."""
    if len(row) != 5:
        raise ValueError(f"expected 5 fields, got {len(row)}")
    day, category, amount, note, payer = (field.strip() for field in row)
    if not category:
        raise ValueError("the category is empty")
    return Purchase(date.fromisoformat(day), category.lower(), parse_amount(amount), note, payer)


def read_purchases(path: Path, people: Sequence[str]) -> Iterator[Purchase]:
    """Yield the purchases of a file one at a time. Blank lines are skipped.

    Raises:
        BadLine: If a line is wrong or names somebody who is not in people.
            The message holds the file and the line number.
    """
    with open(path, encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                purchase = parse_row(next(csv.reader([line], strict=True)))
                if purchase.payer not in people:
                    raise ValueError(f"nobody with this name in --people: {purchase.payer!r}")
            except (ValueError, csv.Error) as error:
                raise BadLine(f"{path}, line {number}: {error}") from error
            yield purchase
