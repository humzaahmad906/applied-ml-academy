"""Lab for lesson 1.8. This script has not been run yet. It compares reading a file whole and lazily.

Usage: uv run code/files_lab.py           (builds its own files in a temporary folder)
"""

import csv
import json
import os
import tempfile
import time
import tracemalloc
from datetime import date
from pathlib import Path


class BadLine(ValueError):
    """A line that is not a valid entry."""


def parse_amount(text):
    """Turn "12.50" into 1250 cents, without a float."""
    whole, dot, part = text.strip().partition(".")
    digits_only = whole.isascii() and whole.isdecimal()
    part_ok = not dot or (part.isascii() and part.isdecimal() and len(part) <= 2)
    if not digits_only or not part_ok:
        raise ValueError(f"not an amount: {text!r}")
    cents = int(whole) * 100 + int(part.ljust(2, "0"))
    if cents == 0:
        raise ValueError("amount must be more than zero")
    return cents


def parse_row(row):
    """Turn a list of 3 or 4 texts into (day, category, cents, note)."""
    if len(row) not in (3, 4):
        raise ValueError(f"expected 3 or 4 fields, got {len(row)}")
    day = date.fromisoformat(row[0].strip())
    category = row[1].strip().lower()
    if not category:
        raise ValueError("the category is empty")
    note = row[3] if len(row) == 4 else ""
    return day, category, parse_amount(row[2]), note


def read_entries(path):
    """Yield one entry at a time. The file stays open while the caller is reading."""
    with open(path, encoding="utf-8", newline="") as file:
        rows = csv.reader(file)
        for row in rows:
            if not row:
                continue
            try:
                entry = parse_row(row)
            except ValueError as error:
                raise BadLine(f"{path}, line {rows.line_num}: {error}") from error
            yield entry


def only_month(entries, month):
    """Pass on the entries of one month, written like "2026-03"."""
    for entry in entries:
        if entry[0].isoformat().startswith(month):
            yield entry


def totals(entries):
    """Add up cents per category."""
    result = {}
    for _, category, cents, _ in entries:
        result[category] = result.get(category, 0) + cents
    return result


def append_entry(path, entry):
    """Add one entry at the end of the file."""
    day, category, cents, note = entry
    amount = f"{cents // 100}.{cents % 100:02d}"
    with open(path, "a", encoding="utf-8", newline="") as file:
        csv.writer(file, lineterminator="\n").writerow([day.isoformat(), category, amount, note])


def save_json(path, data):
    """Write data as JSON so that a reader sees the old file or the new one, never half."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    temporary.replace(path)


def write_example(path, lines):
    """Write a file with the given number of valid lines."""
    categories = ["food", "transport", "home", "fun"]
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        for i in range(lines):
            cents = 100 + (i * 37) % 900
            amount = f"{cents // 100}.{cents % 100:02d}"
            writer.writerow([f"2026-{i % 12 + 1:02d}-{i % 28 + 1:02d}", categories[i % 4], amount, f"item {i}"])


def with_list(path):
    entries = list(read_entries(path))
    return totals(entries)


def with_generator(path):
    return totals(read_entries(path))


def with_sorting(path):
    by_amount = sorted(read_entries(path), key=lambda entry: entry[2])
    return totals(by_amount)


def measure(function, path):
    """Return (result, peak memory in bytes, seconds). Time is taken in a separate call."""
    tracemalloc.start()
    result = function(path)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    start = time.perf_counter()
    function(path)
    return result, peak, time.perf_counter() - start


def main():
    ways = [with_list, with_generator, with_sorting]
    with tempfile.TemporaryDirectory() as folder:
        for lines in (50_000, 100_000, 200_000):
            path = Path(folder) / f"spending_{lines}.csv"
            write_example(path, lines)
            print(f"\n{lines} lines, {path.stat().st_size} bytes on disk")
            answers = []
            for way in ways:
                answer, peak, seconds = measure(way, path)
                answers.append(answer)
                print(f"  {way.__name__:<16} peak {peak:>12} bytes   {seconds:.3f} s")
            if any(answer != answers[0] for answer in answers):
                raise RuntimeError("the ways do not agree, so the comparison means nothing")


if __name__ == "__main__":
    main()
