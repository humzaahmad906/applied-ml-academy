"""Lesson 1.4: decisions and loops. Not formally run yet, only tried on this toy data.

Run it from the course folder:  uv run code/loops_lab.py
Standard library only.
"""
import random

# The eight shared purchases, in cents, and the day of March for each one.
AMOUNTS = [1250, 300, 480, 6400, 2130, 300, 1500, 640]
DAYS = [1, 2, 2, 5, 8, 9, 14, 20]
DAYS_IN_MARCH = 31


def band(cents):
    """Small is under 500, medium is under 2000, everything else is large."""
    if cents < 500:
        return "small"
    elif cents < 2000:
        return "medium"
    else:
        return "large"


def running_total(amounts):
    total = 0
    for amount in amounts:
        total = total + amount
        # True here: total is the sum of every amount visited so far.
    return total


def largest(amounts):
    best = amounts[0]
    for amount in amounts:
        if amount > best:
            best = amount
        # True here: best is the largest amount visited so far.
    return best


def quiet_run_by_day(days, last_day):
    """Longest run of days without spending. Walks through every day."""
    run = 0
    longest = 0
    for day in range(1, last_day + 1):
        if day in days:
            run = 0
        else:
            run = run + 1
        if run > longest:
            longest = run
        # True here: run counts the quiet days that end at this day,
        # and longest is the best run seen up to this day.
    return longest


def quiet_run_by_gap(days, last_day):
    """The same answer from the gaps. The days must be in order."""
    previous = 0
    longest = 0
    for day in days:
        gap = day - previous - 1
        if gap > longest:
            longest = gap
        previous = day
    last_gap = last_day - previous
    if last_gap > longest:
        longest = last_gap
    return longest


def weeks_to_save(target, per_week):
    """How many weeks until the savings reach the target."""
    if per_week <= 0:
        raise ValueError("per_week must be above zero, or the loop never ends")
    saved = 0
    weeks = 0
    while saved < target:
        saved = saved + per_week
        weeks = weeks + 1
    return weeks


def trace_total(amounts):
    """Print one line for each pass, to compare with the table in the lesson."""
    total = 0
    print(f"before the loop: total={total}")
    for number, amount in enumerate(amounts, start=1):
        total = total + amount
        print(f"after pass {number}: amount={amount} total={total}")


def compare_on_random_data(rounds=1000, seed=4):
    """Check each loop against a second way to get the same answer."""
    rng = random.Random(seed)
    differences = 0
    for _ in range(rounds):
        amounts = []
        for _ in range(rng.randint(1, 12)):
            amounts.append(rng.randint(-5000, 5000))
        if running_total(amounts) != sum(amounts):
            differences = differences + 1
            print("total differs for", amounts)
        if largest(amounts) != max(amounts):
            differences = differences + 1
            print("largest differs for", amounts)

        last_day = rng.randint(28, 31)
        days = []
        for _ in range(rng.randint(0, 12)):
            days.append(rng.randint(1, last_day))
        days.sort()
        if quiet_run_by_day(days, last_day) != quiet_run_by_gap(days, last_day):
            differences = differences + 1
            print("quiet run differs for", days, "last day", last_day)
    return differences


if __name__ == "__main__":
    print("bands at the edges")
    for cents in [499, 500, 1999, 2000]:
        print(cents, band(cents))

    print("trace of three amounts")
    trace_total([1250, 300, 480])

    print("all eight purchases")
    print("total", running_total(AMOUNTS))
    print("largest", largest(AMOUNTS))
    print("longest quiet run, day by day", quiet_run_by_day(DAYS, DAYS_IN_MARCH))
    print("longest quiet run, by gaps", quiet_run_by_gap(DAYS, DAYS_IN_MARCH))
    print("weeks to save 13000 at 2500 a week", weeks_to_save(13000, 2500))

    print("differences found on random data", compare_on_random_data())
