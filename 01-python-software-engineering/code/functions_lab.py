"""Lesson 1.6: functions and modules. Not formally run yet, only tried on this toy data.

Run it from the course folder:  uv run code/functions_lab.py
Standard library only.
"""
import copy

LINES = [
    "2026-03-01,food,12.50,groceries",
    "2026-03-02,transport,3.00,bus",
    "2026-03-02,food,4.80,lunch",
    "2026-03-05,home,64.00,electricity",
    '2026-03-08,Food,21.30,"bread, milk"',
    "2026-03-09,transport,3.00,bus",
    "2026-03-14,fun,15.00,cinema",
    "2026-03-20,food,6.40,lunch",
]


# ---------- The program from lesson 1.5, cut into functions ----------
def parse_amount(text):
    """Turn "12.50" into 1250. It does not refuse bad text yet."""
    whole, _, part = text.strip().partition(".")
    return int(whole) * 100 + int(part.ljust(2, "0"))


def format_cents(cents):
    """Turn 1250 into "12.50"."""
    return f"{cents // 100}.{cents % 100:02d}"


def parse_line(line):
    """Turn one line with four fields into (day, category, cents, note)."""
    day, category, amount, note = line.split(",", 3)
    return day, category.strip().lower(), parse_amount(amount), note


def totals(entries):
    """Add up the cents for each category."""
    result = {}
    for _, category, cents, _ in entries:
        result[category] = result.get(category, 0) + cents
    return result


def report(entries, *, width=10):
    """Return the report as text, largest total first."""
    by_category = totals(entries)
    rows = []
    for category in sorted(by_category, key=by_category.get, reverse=True):
        rows.append(f"{category:<{width}}{format_cents(by_category[category]):>8}")
    return "\n".join(rows)


# ---------- The shared default ----------
def add_item_broken(item, basket=[]):
    basket.append(item)
    return basket


def add_item(item, basket=None):
    if basket is None:
        basket = []
    basket.append(item)
    return basket


# ---------- The experiment: does a function behave? ----------
def totals_that_empties_its_input(entries):
    result = {}
    while entries:
        _, category, cents, _ = entries.pop()
        result[category] = result.get(category, 0) + cents
    return result


remembered = {}


def totals_that_remembers(entries):
    for _, category, cents, _ in entries:
        remembered[category] = remembered.get(category, 0) + cents
    return dict(remembered)


def check(function, argument):
    """Call the function twice. Return (same answer, argument unchanged)."""
    before = copy.deepcopy(argument)
    first = copy.deepcopy(function(argument))
    unchanged = argument == before
    second = function(copy.deepcopy(before))
    return first == second, unchanged


def main():
    entries = [parse_line(line) for line in LINES]

    print("1. the report")
    print(report(entries))

    print("2. the shared default")
    print("broken:", add_item_broken("apple"))
    print("broken:", add_item_broken("bread"))
    print("the default is now:", add_item_broken.__defaults__)
    print("fixed:", add_item("apple"))
    print("fixed:", add_item("bread"))

    print("3. same answer twice, argument unchanged")
    for function in [totals, totals_that_empties_its_input, totals_that_remembers]:
        same, unchanged = check(function, copy.deepcopy(entries))
        print(f"{function.__name__:<32}{same!s:<8}{unchanged}")


if __name__ == "__main__":
    main()
