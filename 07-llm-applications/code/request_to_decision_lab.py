"""Sums for lesson 7.28: what is each option worth in a day, and which guess decides?

The `check` command was run and proves the hand sums of the lesson. There is no experiment here, only arithmetic.

python code/request_to_decision_lab.py check
python code/request_to_decision_lab.py table --messages 300 --wrong 8
python code/request_to_decision_lab.py turn wrong_cost

Plain Python, no packages. Every value below is an example for a made-up shop. Put in your own.
"""
import argparse
import math

# ---------- Your numbers. Money is in pounds ----------
SHOP = {"messages": 300, "wage": 20, "wrong_cost": 8}      # a day, an hour, for each extra wrong answer
DAY_OF_WORK = 400                                          # what one day of building costs

# share: part of all messages that the option touches. minutes_saved: for each of those messages.
# wrong_rate: extra wrong answers, compared with today. call: price of the model for one message.
OPTIONS = {
    "nothing": {"share": 0.0, "minutes_saved": 0.0, "wrong_rate": 0.0, "call": 0.0, "build_days": 0},
    "fixed": {"share": 0.3, "minutes_saved": 3.0, "wrong_rate": 0.01, "call": 0.0, "build_days": 2},
    "draft": {"share": 1.0, "minutes_saved": 1.25, "wrong_rate": 0.01, "call": 0.004, "build_days": 15},
    "alone": {"share": 1.0, "minutes_saved": 3.0, "wrong_rate": 0.08, "call": 0.004, "build_days": 40},
}
HIGHEST = {"messages": 10_000, "wage": 200, "wrong_cost": 200, "share": 1, "wrong_rate": 1, "minutes_saved": 60}


def draft_minutes(good, today=3.0, send=1.0, repair=3.5):
    """Minutes saved for each message, if a share `good` of the drafts can be sent as they are."""
    return today - (good * send + (1 - good) * repair)


def day_value(option, messages=SHOP["messages"], wage=SHOP["wage"], wrong_cost=SHOP["wrong_cost"]):
    """What is left over each day: time saved, minus extra wrong answers, minus calls."""
    touched = messages * option["share"]
    saved = touched * option["minutes_saved"] / 60 * wage
    return saved - touched * option["wrong_rate"] * wrong_cost - touched * option["call"]


def build_cost(option):
    return option["build_days"] * DAY_OF_WORK


def payback(option_a, option_b, **shop):
    """Days until b has earned back what it costs more than a. Infinite if b does not bring more a day."""
    more = day_value(option_b, **shop) - day_value(option_a, **shop)
    extra = build_cost(option_b) - build_cost(option_a)
    if extra <= 0:
        return 0.0 if more >= 0 else math.inf
    return extra / more if more > 0 else math.inf


def turning_point(option_a, option_b, field):
    """The value of `field` at which a and b leave the same each day, or None if there is none.

    A field of SHOP changes for both options. A field of an option changes for b only.
    """
    def gap(x):
        if field in SHOP:
            return day_value(option_b, **{field: x}) - day_value(option_a, **{field: x})
        return day_value({**option_b, field: x}) - day_value(option_a)

    low, high = 0.0, float(HIGHEST[field])
    if gap(low) * gap(high) >= 0:          # no change of sign strictly between the two ends
        return None
    for _ in range(100):                   # halve the interval, keep the half where the sign changes
        middle = (low + high) / 2
        if gap(low) * gap(middle) <= 0:
            high = middle
        else:
            low = middle
    return (low + high) / 2


def table(options, **shop):
    """One row for each option. The last column compares it with the option before it."""
    print(f"{'option':<10}{'left a day':>12}{'to build':>10}{'days, against the option before':>34}")
    before = None
    for name, option in options.items():
        days = "" if before is None else payback(before, option, **shop)
        days = "never" if days == math.inf else days if days == "" else f"{days:.0f}"
        print(f"{name:<10}{day_value(option, **shop):>12.2f}{build_cost(option):>10,.0f}{days:>34}")
        before = option


def turn(field):
    names = [n for n in OPTIONS if n != "nothing"]
    where = "for both options" if field in SHOP else "for the second option"
    print(f"Value of {field} ({where}) at which two options leave the same each day")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            x = turning_point(OPTIONS[a], OPTIONS[b], field)
            print(f"{a} and {b}: " + ("no such value" if x is None else f"{x:.3f}"))


def check():
    near = lambda x, y, d=0.005: abs(x - y) <= d
    nothing, fixed, draft, alone = OPTIONS.values()
    # sections 1 and 4
    assert 300 * 3 / 60 * 20 == 300
    assert near(day_value(nothing), 0)
    assert near(day_value(fixed), 82.80) and near(day_value(draft), 99.80) and near(day_value(alone), 106.80)
    assert near(draft_minutes(0.7), 1.25)
    assert [build_cost(o) for o in OPTIONS.values()] == [0, 800, 6000, 16000]
    assert round(payback(nothing, fixed)) == 10 and round(payback(fixed, draft)) == 306
    assert round(payback(draft, alone)) == 1429
    # a draft for the 210 messages that are left after the fixed replies: 120 good, 90 to repair
    rest = {**draft, "share": 0.7, "minutes_saved": draft_minutes(120 / 210)}
    assert near(210 * rest["minutes_saved"], 195) and near(day_value(rest), 47.36)
    assert round(payback(nothing, rest)) == 127
    alone_rest = {**alone, "share": 0.7, "wrong_rate": 24 / 210}
    assert near(day_value(alone_rest), 17.16) and round(payback(nothing, alone_rest)) == 932
    # section 5
    assert near(day_value(alone, wrong_cost=2), 250.80) and near(day_value(draft, wrong_cost=2), 117.80)
    assert near(day_value(fixed, wrong_cost=2), 88.20) and round(payback(fixed, alone, wrong_cost=2)) == 93
    assert near(payback(fixed, draft, messages=600), payback(fixed, draft) / 2)
    assert near(turning_point(draft, alone, "wrong_cost"), 175 / 21)
    assert near(turning_point(draft, alone, "wage"), 19.20)
    assert near(turning_point(draft, alone, "wrong_rate"), 199 / 2400)
    assert turning_point(draft, alone, "messages") is None
    low = {"share": 0.2, "minutes_saved": 1, "wrong_rate": 0.03, "call": 0, "build_days": 2}
    assert near(day_value(low), 5.60) and round(payback(nothing, low)) == 143
    assert near(day_value({**fixed, "share": 0.4}), 110.40)
    for good, left, days in ((0.4, 17.36, 346), (0.5, 34.86, 172), (0.6, 52.36, 115), (0.7, 69.86, 86)):
        some = {**rest, "minutes_saved": draft_minutes(good)}
        assert near(day_value(some), left) and round(payback(nothing, some)) == days
        assert near(175 * good - 52.64, left)
    assert near((50 + 52.64) / 175, 0.587, 0.001)
    # section 6: the 95% range of 60 in 100, and section 7: how many right in a row
    z2 = 1.96 ** 2
    mid, half = (0.6 + z2 / 200) / (1 + z2 / 100), 1.96 * math.sqrt(0.24 / 100 + z2 / 40_000) / (1 + z2 / 100)
    assert (round(mid - half, 2), round(mid + half, 2)) == (0.50, 0.69)
    assert 31 / (31 + z2) > 8 / 9 > 30 / (30 + z2)
    # exercises
    assert near(day_value(fixed, messages=60), 16.56) and near(day_value(draft, messages=60), 19.96)
    assert round(payback(fixed, draft, messages=60)) == 1529
    assert near(day_value(alone, wage=30) - day_value(draft, wage=30), 94.50)
    assert round(payback(draft, alone, wage=30)) == 106
    print("All sums of the lesson hold.")


def main():
    parser = argparse.ArgumentParser(description="What is each option worth in a day?")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    show = commands.add_parser("table")
    show.add_argument("--messages", type=float, default=SHOP["messages"])
    show.add_argument("--wage", type=float, default=SHOP["wage"])
    show.add_argument("--wrong", type=float, default=SHOP["wrong_cost"], help="cost of one wrong answer")
    commands.add_parser("turn").add_argument("field", choices=list(HIGHEST))
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "table":
        table(OPTIONS, messages=args.messages, wage=args.wage, wrong_cost=args.wrong)
    else:
        turn(args.field)


if __name__ == "__main__":
    main()
