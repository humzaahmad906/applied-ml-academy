"""Sums and the one-page form for lesson 5.35, from a request to a design.

What was tried on 24 December 2026: every command below, from start to end. All prices, times and
shares are invented examples. Nothing here trains a model. Needs only Python.
The Final Project (lesson 5.46) imports check_design.

    python code/request_lab.py hand                 checks the sums of the lesson
    python code/request_lab.py table --target 30    the needed score for each share answered alone
    python code/request_lab.py routes               a drawn route, a search or learning
    python code/request_lab.py design               writes an empty form to runs/design.md
    python code/request_lab.py check                says what is still missing in runs/design.md
"""
import argparse
import math
import re
from pathlib import Path

ITEMS, SECONDS, REPAIR = 200, 15, 5          # items a day, seconds by hand, minutes per wrong shelf

# The ten headings of the form, each with a hint for the reader. (number needed, heading, hint)
FORM = [
    (False, "Request and decision", "The sentence you were sent. Then: who does what with the answer, and when?"),
    (True, "Numbers", "How many a day, how long by hand, how good are people today, what must be saved?"),
    (True, "Cost of each mistake", "One line for each kind of mistake, with a price in minutes or money."),
    (False, "Do we need a model", "The cheapest thing that could work, and the test that it fails."),
    (False, "What the camera or the agent gets", "Size of the smallest thing in pixels, or what the agent sees and may do."),
    (False, "Data: cheap, dear, test", "Where each part comes from, how much, and how the test is kept apart."),
    (False, "Choice, runner-up and what would change my mind", "One choice, one runner-up, one fact that would swap them."),
    (True, "Test and pass mark", "Which data, which score, which limit, in numbers, written before the first run."),
    (False, "When it does not know", "What happens on 'not sure', on silence and on a broken camera or a stuck cart."),
    (False, "First two weeks and the way out", "What you learn first, who can stop it, and what work looks like without it."),
]
HEADINGS = [heading for _, heading, _ in FORM]


# ---------- 1. From cost to a needed score ----------
def minutes_per_day(items, alone, wrong, seconds, minutes_per_mistake):
    """Work that is left. `alone` is the share answered without a person, `wrong` the share
    of those that is wrong. The rest is named by hand."""
    return items * (1 - alone) * seconds / 60 + items * alone * wrong * minutes_per_mistake


def allowed_wrong(items, alone, target, seconds, minutes_per_mistake):
    """The largest share of mistakes, among the items answered alone, that still saves `target`
    minutes a day. None if the questions alone already use up the time."""
    left = items * seconds / 60 - target - items * (1 - alone) * seconds / 60
    if left < -1e-9 or alone <= 0:
        return None
    return min(1.0, max(0.0, left) / minutes_per_mistake / (items * alone))


def alarm_worth(cost_missed, cost_false):
    """The precision above which following an alarm pays. `cost_missed` is what a right alarm saves."""
    return cost_false / (cost_missed + cost_false)


# ---------- 2. Labels, test size, noise ----------
def label_hours(pictures, seconds, second_label=0.0):
    """Hours of labelling, when a share `second_label` of the pictures is labelled twice."""
    return pictures * (1 + second_label) * seconds / 3600


def test_size(limit, expected, z=1.96):
    """Independent test items for which `expected` plus its 95% margin just reaches `limit`."""
    if expected >= limit:
        raise ValueError("a system at or above the limit cannot pass, however large the test")
    return math.ceil(expected * (1 - expected) * (z / (limit - expected)) ** 2)


def noise_of_gain(spread, seeds):
    """Standard error of the difference of two means, each over `seeds` runs with this spread."""
    return spread * math.sqrt(2 / seeds)


# ---------- 3. The cart ----------
# name, days to build, days for each change of the floor, wins when. The days are invented.
CART = [
    ("drawn routes", 0.5, 0.5, "few goals, and the floor hardly ever changes"),
    ("search on a map", 5, 0.1, "the rules are known, the map changes often"),
    ("learning in a simulator", 40, 0.0, "nobody can write the rules down, and trying is cheap"),
]


def route_or_learn(options, changes=0):
    """Rows (days in the first year, name, wins when), the cheapest first."""
    return sorted((build + changes * each, name, wins) for name, build, each, wins in options)


# ---------- 4. The form ----------
def empty_form():
    parts = [f"## {i}. {heading}\n\n<!-- {hint} -->\n" for i, (_, heading, hint) in enumerate(FORM, 1)]
    return "# Design: \n\nDate:\n\n" + "\n".join(parts)


def sections(text):
    """The text under each of the ten headings. Hints in <!-- --> do not count as text.

    A heading may be `## 2. Numbers`, `## Numbers` or `**Numbers.** text`. Case does not matter.
    """
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    names = "|".join(re.escape(h) for h in sorted(HEADINGS, key=len, reverse=True))
    marks = list(re.finditer(rf"^(?:#+[ \t]*|\*\*)(?:\d+\.[ \t]*)?({names})[.:?]?(?:\*\*|[ \t]*$)",
                             text, flags=re.I | re.M))
    ends = [m.start() for m in marks[1:]] + [len(text)]
    return {m[1].lower(): text[m.end():end].strip() for m, end in zip(marks, ends)}


def check_design(text, min_words=5):
    """A list of problems. An empty list means: ten headings, all filled, numbers where needed.

    It cannot tell whether the page is any good.
    """
    found, problems = sections(text), []
    for number, heading, _ in FORM:
        body = found.get(heading.lower())
        if body is None:
            problems.append(f"missing heading: {heading}")
        elif len(body.split()) < min_words:
            problems.append(f"not filled in: {heading}")
        elif number and not re.search(r"\d", body):
            problems.append(f"no number in: {heading}")
    return problems


# ---------- commands ----------
def hand():
    near = lambda a, b, tol=0.005: abs(a - b) < tol
    assert minutes_per_day(ITEMS, 0, 0, SECONDS, REPAIR) == 50
    wrong = allowed_wrong(ITEMS, 0.9, 30, SECONDS, REPAIR)
    assert near(wrong, 3 / 180, 1e-9) and near(100 * (1 - wrong), 98.3, 0.05)
    assert near(minutes_per_day(ITEMS, 0.9, wrong, SECONDS, REPAIR), 20)
    assert allowed_wrong(ITEMS, 0.5, 30, SECONDS, REPAIR) is None
    assert near(ITEMS * 2 / 60 + 10 * SECONDS / 60, 9.17)                        # the scanner
    assert near(alarm_worth(20, 1), 1 / 21) and near(alarm_worth(50, 2), 0.0385, 1e-4)
    assert 4 * 20 - 196 * 1 == -116 and 3 * 20 - 12 * 1 == 48
    assert near(label_hours(2000, 10), 5.56) and near(label_hours(2000, 10, 0.1), 6.11)
    assert test_size(1 / 60, 0.01) == 856
    assert near(noise_of_gain(0.9, 3), 0.735) and near(1.2 / noise_of_gain(0.9, 3), 1.63)
    assert near(allowed_wrong(ITEMS, 0.95, 40, SECONDS, REPAIR), 1.5 / 190, 1e-9)       # exercise 2
    assert near(allowed_wrong(3000, 0.9, 450, SECONDS, REPAIR), 45 / 2700, 1e-9)        # exercise 5
    assert route_or_learn(CART, 0)[0][1] == "drawn routes"
    assert route_or_learn(CART, 11)[0][1] == "drawn routes"
    assert route_or_learn(CART, 12)[0][1] == "search on a map"

    assert len(check_design("")) == 10
    assert all(p.startswith("not filled in") for p in check_design(empty_form()))
    filled = "\n".join(f"## {i}. {h}\n\nfive words and 1 number\n" for i, h in enumerate(HEADINGS, 1))
    assert check_design(filled) == []
    assert check_design(filled.replace("1 number", "a number")) == [
        "no number in: Numbers", "no number in: Cost of each mistake", "no number in: Test and pass mark"]
    assert check_design("\n".join(f"**{h}.** five words and 1 number" for h in HEADINGS)) == []
    print("All sums of the lesson hold.")


def table(target, items, seconds, minutes_per_mistake):
    print(f"To save {target:g} of {items * seconds / 60:g} minutes a day:")
    print("answered alone   mistakes allowed   right on those")
    for percent in (50, 60, 70, 80, 90, 95, 100):
        wrong = allowed_wrong(items, percent / 100, target, seconds, minutes_per_mistake)
        if wrong is None:
            print(f"{percent:13}%   not possible: the questions take too long")
        else:
            print(f"{percent:13}%   {wrong * items * percent / 100:16.1f}   {1 - wrong:14.1%}")


def main():
    parser = argparse.ArgumentParser(description="From a request to a one-page design")
    parser.add_argument("command", choices=["hand", "table", "routes", "design", "check"])
    parser.add_argument("--target", type=float, default=30, help="minutes to save each day")
    parser.add_argument("--items", type=int, default=ITEMS)
    parser.add_argument("--seconds", type=float, default=SECONDS, help="to name one item by hand")
    parser.add_argument("--repair", type=float, default=REPAIR, help="minutes for one mistake")
    parser.add_argument("--changes", type=int, default=0, help="changes of the floor in a year")
    parser.add_argument("--file", type=Path, default=Path("runs/design.md"))
    args = parser.parse_args()
    if args.command == "hand":
        hand()
    elif args.command == "table":
        table(args.target, args.items, args.seconds, args.repair)
    elif args.command == "routes":
        for days, name, wins in route_or_learn(CART, args.changes):
            print(f"{days:6.1f} days  {name:24} wins when {wins}")
    elif args.command == "design":
        if args.file.exists():
            parser.error(f"{args.file} exists already. Rename it, or use the command check")
        args.file.parent.mkdir(parents=True, exist_ok=True)
        args.file.write_text(empty_form(), encoding="utf-8")
        print(f"Wrote {args.file}")
    else:
        if not args.file.exists():
            parser.error(f"there is no {args.file}. Start with the command design")
        problems = check_design(args.file.read_text(encoding="utf-8"))
        print("\n".join(problems) or "Ten headings, all filled. Now let a person read it.")


if __name__ == "__main__":
    main()
