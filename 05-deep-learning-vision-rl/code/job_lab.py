"""Lab for lesson 5.1. Run on 24 December 2026; the lesson quotes no results.

When does a program that names clothes save time, and how long does the cart
need on a slippery floor? Plain Python, no packages, no training.

    python code/job_lab.py                            check the sums, then your table
    python code/job_lab.py --items 500 --minutes 2    the table for another shop
    python code/job_lab.py hand                       only check the sums
"""

import argparse
import math
import random


# ---------- 1. Minutes per day ----------
def minutes_by_hand(items, seconds):
    """A person names every item, and makes no mistake."""
    return items * seconds / 60


def minutes_with_camera(items, right, minutes_per_mistake):
    """The program names every item. Only its mistakes cost time."""
    return items * (1 - right) * minutes_per_mistake


def break_even(items, seconds, minutes_per_mistake):
    """The share that must be right before the program saves any time."""
    mistakes = minutes_by_hand(items, seconds) / minutes_per_mistake
    return max(0.0, 1 - mistakes / items)


def minutes_with_questions(items, alone, right_alone, seconds, minutes_per_mistake):
    """The program answers a share of the items alone and asks about the rest."""
    answered = items * alone
    return (minutes_with_camera(answered, right_alone, minutes_per_mistake)
            + minutes_by_hand(items - answered, seconds))


# ---------- 2. The floor under every score ----------
def always_the_same(counts):
    """The best share that is possible without looking at the picture."""
    return max(counts) / sum(counts)


# ---------- 3. The cart ----------
def average_moves(moves, slip, trips, seed):
    """Play many trips. A try fails with chance slip, and the cart stays in place."""
    rng = random.Random(seed)
    tries = 0
    for _ in range(trips):
        left = moves
        while left > 0:
            tries += 1
            if rng.random() >= slip:
                left -= 1
    return tries / trips


# ---------- 4. The commands ----------
def check_sums():
    """The sums of the lesson and of its exercises."""
    def same(a, b):
        assert math.isclose(a, b, abs_tol=1e-9), (a, b)

    same(minutes_by_hand(200, 15), 50)
    same(minutes_with_camera(200, 0.90, 5), 100)
    same(break_even(200, 15, 5), 0.95)
    same(minutes_with_questions(200, 0.80, 0.98, 15, 5), 26)
    same(always_the_same([60] + [20] * 7), 0.30)
    same(minutes_by_hand(500, 15), 125)
    same(break_even(500, 15, 2), 0.875)
    same(minutes_with_questions(200, 0.90, 0.95, 15, 5), 50)
    same(always_the_same([120, 50, 30]), 0.60)
    assert abs(average_moves(8, 0.2, 10_000, seed=0) - 8 / (1 - 0.2)) < 0.1
    print("The sums of the lesson are right.")


def show_table(a):
    rows = [
        ("a person names every item", minutes_by_hand(a.items, a.seconds)),
        ("the program names every item", minutes_with_camera(a.items, a.right, a.minutes)),
        ("the program may ask", minutes_with_questions(
            a.items, a.alone, a.right_alone, a.seconds, a.minutes)),
    ]
    print(f"\n{a.items} items a day, {a.seconds:g} seconds to name one, "
          f"{a.minutes:g} minutes for each mistake")
    for name, minutes in rows:
        print(f"  {name:<32}{minutes:8.1f} minutes a day")
    print(f"  {'must be right to save time':<32}"
          f"{break_even(a.items, a.seconds, a.minutes):8.1%} of all items")
    print(f"\nThe cart: {a.moves} moves, slip {a.slip:g}")
    print(f"  {'average of 10,000 trips':<32}{average_moves(a.moves, a.slip, 10_000, seed=0):8.2f} tries")
    print(f"  {'moves / (1 - slip)':<32}{a.moves / (1 - a.slip):8.2f} tries")


def share(text):
    value = float(text)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError("write a share between 0 and 1, such as 0.9")
    return value


def above_zero(text):
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("write a number above 0")
    return value


def main():
    parser = argparse.ArgumentParser(description="Does the program save time?")
    parser.add_argument("command", nargs="?", choices=["table", "hand"], default="table")
    parser.add_argument("--items", type=int, default=200, help="items on one day")
    parser.add_argument("--seconds", type=above_zero, default=15, help="to name one item")
    parser.add_argument("--minutes", type=above_zero, default=5, help="lost by one mistake")
    parser.add_argument("--right", type=share, default=0.90, help="share right, all items")
    parser.add_argument("--alone", type=share, default=0.80, help="share answered alone")
    parser.add_argument("--right-alone", type=share, default=0.98, help="share right of those")
    parser.add_argument("--moves", type=int, default=8, help="moves to the shelf")
    parser.add_argument("--slip", type=share, default=0.2, help="chance that a try fails")
    args = parser.parse_args()
    if args.items < 1 or args.moves < 1 or args.slip >= 1:
        parser.error("items and moves must be 1 or more, and slip below 1")
    check_sums()
    if args.command == "table":
        show_table(args)


if __name__ == "__main__":
    main()
