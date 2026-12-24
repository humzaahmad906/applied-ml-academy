"""Lab for lesson 1.7. This script has not been run yet. Five small programs, one bug in each.

Usage: uv run code/broken_shop.py 1        (any number from 1 to 5)
"""

import sys

LINES = [
    "2026-03-01,food,12.50,groceries",
    "2026-03-02,transport,3.00,bus",
    "2026-03-02,food,4.80,lunch",
    "2026-03-05,home,64.00,electricity",
    '2026-03-08,food,21.30,"bread, milk"',
    "2026-03-09,transport,3.00,bus",
    "2026-03-14,fun,15.00,cinema",
    "2026-03-20,food,6.40,lunch",
]


class BadLine(ValueError):
    """A line that is not a valid entry."""


def parse_amount(text):
    """Turn "12.50" into 1250 cents. This function is correct for the lab."""
    whole, _, part = text.partition(".")
    return int(whole) * 100 + int(part.ljust(2, "0"))


def split_line(line):
    """Cut at the first three commas only, so a comma in the note survives."""
    return line.split(",", 3)


# ---- Bug 1 ----
def money_left(lines, limits):
    """Start from a limit per category and take away what was spent."""
    left = dict(limits)
    for line in lines:
        _, category, amount, _ = split_line(line)
        left[category] = left[category] - parse_amount(amount)
    return left


def bug_1():
    limits = {"food": 6000, "transport": 1000, "home": 7000, "fun": 2000}
    print(money_left(LINES + ["2026-03-21,Food,2.00,coffee"], limits))


# ---- Bug 2 ----
def largest_entry(entries):
    """Return the entry with the largest amount."""
    best = entries[0]
    for entry in entries:
        if entry[1] > best[1]:
            best = entry


def largest_report(lines):
    entries = []
    for line in lines:
        _, category, amount, _ = split_line(line)
        entries.append((category, parse_amount(amount)))
    winner = largest_entry(entries)
    return f"largest: {winner[0]}, {winner[1]} cents"


def bug_2():
    print(largest_report(LINES))


# ---- Bug 3 ----
def longest_gap(days):
    """Return the largest difference between two neighbouring days."""
    longest = 0
    for i in range(len(days)):
        gap = days[i + 1] - days[i]
        if gap > longest:
            longest = gap
    return longest


def bug_3():
    days = [int(line[8:10]) for line in LINES]
    print("longest gap in days:", longest_gap(days))


# ---- Bug 4 ----
def make_long_list():
    """Build 1,000 lines. One is bad. Do not read this function before you find it."""
    lines = []
    for i in range(1000):
        cents = 100 + (i * 37) % 900
        amount = f"{cents // 100}.{cents % 100:02d}"
        if i == 282:
            amount = ""
        lines.append(f"2026-04-{i % 30 + 1:02d},food,{amount},item")
    return lines


def total_cents(lines):
    total = 0
    for line in lines:
        total = total + parse_amount(split_line(line)[2])
    return total


def bug_4():
    print("total in cents:", total_cents(make_long_list()))


# ---- Bug 5 ----
def total_without_repeats(lines):
    """Add all amounts, but skip a line that was pasted in twice."""
    seen = set()
    total = 0
    for line in lines:
        _, category, amount, note = split_line(line)
        key = (category, amount, note)
        if key in seen:
            continue
        seen.add(key)
        total = total + parse_amount(amount)
    return total


def bug_5():
    print("total in cents:", total_without_repeats(LINES), "and by hand: 13000")


# ---- Tools from the lesson ----
def first_failing(items, works):
    """Return the position of the first item that makes works(items[:n]) false."""
    if works(items):
        raise ValueError("nothing fails, so there is nothing to find")
    low, high = 0, len(items)
    while high - low > 1:
        middle = (low + high) // 2
        if works(items[:middle]):
            low = middle
        else:
            high = middle
    return high - 1


def adds_up(lines):
    """Say whether a list of lines can be added without a ValueError."""
    try:
        total_cents(lines)
    except ValueError:
        return False
    return True


def parse_entry(line, number):
    """Turn one line into (day, category, cents), or raise BadLine with the line number."""
    parts = split_line(line)
    if len(parts) < 3:
        raise BadLine(f"line {number}: expected at least 3 fields, got {len(parts)}: {line!r}")
    try:
        cents = parse_amount(parts[2])
    except ValueError as error:
        raise BadLine(f"line {number}: bad amount {parts[2]!r}") from error
    return parts[0], parts[1].strip().lower(), cents


if __name__ == "__main__":
    programs = {"1": bug_1, "2": bug_2, "3": bug_3, "4": bug_4, "5": bug_5}
    if len(sys.argv) != 2 or sys.argv[1] not in programs:
        sys.exit("usage: uv run broken_shop.py NUMBER   (1 to 5)")
    programs[sys.argv[1]]()
