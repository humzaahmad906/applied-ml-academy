"""The path of a request, and the sums of lesson 9.1. Checked on toy input only: it contacts no server and no cloud.

    python code/path_lab.py                        check the sums, compare two ways to search
    python code/path_lab.py fault --seed 3         one of the eight places is broken: which one?
    python code/path_lab.py fault --seed 3 --ask 4       is everything all right up to place 4?
    python code/path_lab.py fault --seed 3 --answer 6    say that it is place 6
"""

import argparse
import math
import random

PLACES = [
    ("name", "Does the name lead to the right address?", "9.4"),
    ("route", "Is there a way to that address?", "9.4, 9.13"),
    ("firewall", "May this port be reached?", "9.4"),
    ("port", "Does a program listen there?", "9.4, 9.7"),
    ("program", "Does it still run?", "9.2, 9.3"),
    ("model", "Is the model loaded?", "9.7"),
    ("data", "May the program read what it needs?", "9.2, 9.10"),
    ("answer", "Is the answer the right one?", "9.8"),
]


def up_share(hours_on, hours=168):
    """Share of the time that something is on. A week has 168 hours."""
    return hours_on / hours


def allowed_down(target, hours=720):
    """Minutes without service that a promise allows. 30 days have 720 hours."""
    return (1 - target) * hours * 60


def forgotten(price_per_hour, hours=720):
    """What a machine costs if nobody switches it off for 30 days."""
    return price_per_hour * hours


def works_up_to(place, broken):
    """Is everything all right from place 1 up to and including this place?"""
    return place < broken


def one_by_one(broken, last=len(PLACES)):
    """The questions asked when you start at place 1 and go on. The last place needs no question."""
    asked = []
    for place in range(1, last):
        asked.append(place)
        if not works_up_to(place, broken):
            break
    return asked


def halving(broken, last=len(PLACES)):
    """The questions asked when each one cuts the places that are left in half."""
    low, high = 1, last
    asked = []
    while low < high:
        middle = (low + high) // 2
        asked.append(middle)
        if works_up_to(middle, broken):
            low = middle + 1
        else:
            high = middle
    return asked


def average_questions(search, last=len(PLACES)):
    """Average over all places, if each one is equally likely to be broken."""
    return sum(len(search(broken, last)) for broken in range(1, last + 1)) / last


def check_sums():
    """The sums of the lesson and its exercises. A wrong one stops the script."""
    assert round(100 * up_share(9 * 5), 1) == 26.8
    assert round(100 * up_share(12 * 5), 1) == 35.7
    assert math.isclose(allowed_down(0.99), 7.2 * 60)
    assert math.isclose(allowed_down(0.999), 43.2)
    assert math.isclose(allowed_down(0.995), 3.6 * 60)
    assert round(forgotten(0.8048), 2) == 579.46
    assert average_questions(one_by_one) == 35 / 8
    assert average_questions(halving) == 3
    assert halving(6) == [4, 6, 5]
    assert average_questions(one_by_one, 16) == 135 / 16
    assert average_questions(halving, 16) == 4


def compare():
    check_sums()
    print("All sums of the lesson are right.\n")
    print("broken place     one by one                 by halves")
    for broken, (name, _, _) in enumerate(PLACES, start=1):
        print(f"{broken} {name:<14} {str(one_by_one(broken)):<26} {halving(broken)}")
    print(f"average          {average_questions(one_by_one):<26.2f} {average_questions(halving):.2f}")


def fault(seed, ask=None, answer=None):
    """Return the line to print. The same seed always breaks the same place."""
    broken = random.Random(seed).randint(1, len(PLACES))
    if answer is not None:
        if answer == broken:
            name, question, lesson = PLACES[broken - 1]
            return f"Right. Place {broken}, {name}: {question} (lesson {lesson})"
        return "Wrong. Ask again."
    if ask is not None:
        reply = "yes" if works_up_to(ask, broken) else "no"
        return f"Is everything all right up to place {ask}, {PLACES[ask - 1][0]}? {reply}"
    return "The clinic writes: we get no useful answer. Ask with --ask 1 to 8, and count your questions."


def main():
    parser = argparse.ArgumentParser(description="The path of a request (lesson 9.1).")
    commands = parser.add_subparsers(dest="command")
    find = commands.add_parser("fault", help="find the broken place")
    find.add_argument("--seed", type=int, required=True, help="any whole number, one fault for each")
    numbers = range(1, len(PLACES) + 1)
    group = find.add_mutually_exclusive_group()
    group.add_argument("--ask", type=int, choices=numbers, help="is everything all right up to this place?")
    group.add_argument("--answer", type=int, choices=numbers, help="the place that you think is broken")
    args = parser.parse_args()
    if args.command == "fault":
        print(fault(args.seed, args.ask, args.answer))
    else:
        compare()


if __name__ == "__main__":
    main()
