"""Sums for lesson 11.26. Tried once to see that it works, and checked against the hand sums of the lesson.

    python code/build_or_buy_case.py        plain Python, needs code/breakeven_lab.py next to it

Every amount is an example value for a made-up labelling tool. Change them to your own.
"""
from breakeven_lab import cumulative, payback_month

MONTHS = 36
PERSON = 20_000                   # dollars for one person and month, everything included
SAVING = 30 * 8 * 48 * 40 / 12    # 30 reviewers save 8 hours a week, 48 weeks, at 40 dollars an hour


def build(people=3, months=6, upkeep=1.5, machines=4_000):
    """Cost of each month: first the team that builds, then upkeep and machines."""
    return [people * PERSON if m < months else upkeep * PERSON + machines for m in range(MONTHS)]


def buy(fee=250_000, owner=0.25, later=1.0):
    """Cost of each month: the yearly fee spread evenly, and an owner. `later` multiplies the fee after year 1."""
    return [fee / 12 * (1 if m < 12 else later) + owner * PERSON for m in range(MONTHS)]


CONNECT = 80_000                  # paid once, at the start, if we buy


def build_total(**changes):
    return sum(build(**changes))


def buy_total(**changes):
    return CONNECT + sum(buy(**changes))


def saved(live_after):
    """Reviewer time saved in three years, if the tool is live after this many months."""
    return SAVING * (MONTHS - live_after)


def equal_upkeep(target, **changes):
    """People needed for upkeep at which building costs the same as `target`."""
    none = build_total(upkeep=0, **changes)
    one = build_total(upkeep=1, **changes)
    return (target - none) / (one - none)


def main():
    print("Three-year cost, dollars")
    for name, total in {
        "build": build_total(),
        "build, 6 months late": build_total(months=12),
        "build, half a person for upkeep": build_total(upkeep=0.5),
        "run open source, 1.5 people for upkeep": build_total(people=2, months=3),
        "run open source, half a person": build_total(people=2, months=3, upkeep=0.5),
        "buy": buy_total(),
        "buy, fee 30% higher after year 1": buy_total(later=1.3),
        "buy, fee doubled after year 1": buy_total(later=2.0),
    }.items():
        print(f"  {name:<40} {total:>12,.0f}")

    print("\nTime saved minus cost. Doing nothing is 0")
    print(f"  build, live after 6 months   {saved(6) - build_total():>12,.0f}")
    print(f"  buy, live after 2 months     {saved(2) - buy_total():>12,.0f}")

    print(f"\nBuilding costs the same as buying with {equal_upkeep(buy_total()):.2f} people for upkeep")
    print("Month after which building stays cheaper, for each number of people:")
    for upkeep in (0.25, 0.5, 0.75, 1.0, 1.5):
        month = payback_month(cumulative(0, build(upkeep=upkeep)), cumulative(CONNECT, buy()))
        print(f"  {upkeep:<5} {month}")

    print("\nCheaper choice over three years. Down: people for upkeep. Across: fee rise after year 1")
    rises = (0, 0.25, 0.5, 0.75, 1.0)
    print("       " + "".join(f"{rise:>8.0%}" for rise in rises))
    for upkeep in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
        row = ["build" if build_total(upkeep=upkeep) < buy_total(later=1 + rise) else "buy" for rise in rises]
        print(f"  {upkeep:<5}" + "".join(f"{choice:>8}" for choice in row))


if __name__ == "__main__":
    main()
