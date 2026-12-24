"""A year of one model in money, and who still reads its files. Only sums, no shop data. Tried on 24 December 2026.

    python code/model_cost_lab.py hand                        every sum of the lesson, checked
    python code/model_cost_lab.py year --margin 20 --uncalled 10      the same year with your values
    python code/model_cost_lab.py readers                     looks for the readers of a file in three toy scripts

All prices, hours and rates are examples.
"""
import argparse
import math
import tempfile
from pathlib import Path

WEEKS = 52
LIST = 100                                              # names on the list each Monday
HOUR, CALLER = 40, 20                                   # pounds for an hour of the data team, and of the account team
MINUTES = 5                                             # for one call
CARE = {"checks and questions": 12 * 2, "retrains": 4 * 4, "incidents": 3 * 8}      # hours a year
CARE_OF_TRAINED_MODEL = (4 * 4 + 1 * 8) * HOUR          # retrains, and one incident that only a trained model has


def yearly_cost(lines):
    """`lines` is name: (units, price of a unit). Returns the pounds of each line, and the sum."""
    pounds = {name: units * price for name, (units, price) in lines.items()}
    return pounds, sum(pounds.values())


def cost_lines(calls):
    return {"computing for the list": (WEEKS, 0.20), "looking after it": (sum(CARE.values()), HOUR),
            "making the calls": (calls * MINUTES / 60, CALLER)}


def effect_range(uncalled, called, weeks, p_uncalled=0.20, p_called=0.35):
    """Difference in the share that came back, with a 95% range. `uncalled` and `called` are numbers per week.

    It treats every call as a separate customer. The same customer can be on many lists, so real ranges are wider.
    """
    effect = p_called - p_uncalled
    error = math.sqrt(p_uncalled * (1 - p_uncalled) / (uncalled * weeks) + p_called * (1 - p_called) / (called * weeks))
    return effect, effect - 1.96 * error, effect + 1.96 * error


def value_of_calls(calls, effect, margin):
    return calls * effect * margin


def value_of_model(points, effect, anyway, margin, calls=90 * WEEKS):
    """What better names are worth. `points` is how many more of 100 names would NOT have come back by themselves.

    A call to a customer who comes back anyway changes nothing, so the whole effect comes from the share 1 - anyway.
    """
    return calls * points / 100 * effect / (1 - anyway) * margin


def verdict(low, high, cost):
    if low > cost:
        return "keep"
    if high < cost:
        return "stop"
    return "make it cheaper or measure longer, until a fixed date"


def readers(folder, name):
    """Scripts in `folder` that contain `name`. It cannot see a name that a script puts together from parts."""
    return sorted(p.name for p in Path(folder).glob("*.py") if name in p.read_text(encoding="utf-8"))


TOY_SCRIPTS = {
    "make_call_sheet.py": 'rows = open("data/weekly/chances/2011-05-02.csv")\n',
    "dashboard.py": 'FOLDER = "data/weekly/chances"\n',
    "spend_model.py": 'kind = "chan" + "ces"\nrows = open(f"data/weekly/{kind}/{monday}.csv")\n',
}


def show_readers():
    with tempfile.TemporaryDirectory() as folder:
        for name, text in TOY_SCRIPTS.items():
            (Path(folder) / name).write_text(text, encoding="utf-8")
        found = readers(folder, "chances")
    print("three scripts read the file:", ", ".join(sorted(TOY_SCRIPTS)))
    print("the search finds:", ", ".join(found))
    return found


def year(margin, uncalled):
    called = LIST - uncalled
    calls = called * WEEKS
    pounds, cost = yearly_cost(cost_lines(calls))
    for name, value in pounds.items():
        print(f"{name:<26} £{value:>8,.0f}")
    print(f"{'together':<26} £{cost:>8,.0f}\n")
    effect, low, high = effect_range(uncalled, called, WEEKS)
    values = [value_of_calls(calls, e, margin) for e in (effect, low, high)]
    print(f"the calls bring            £{values[0]:,.0f}, from £{values[1]:,.0f} to £{values[2]:,.0f}")
    print(f"verdict on the calls:      {verdict(values[1], values[2], cost)}")
    gain = [value_of_model(p, effect, 0.20, margin, calls) for p in (3, 1, 5)]
    print(f"the model adds             £{gain[0]:,.0f}, from £{gain[1]:,.0f} to £{gain[2]:,.0f}, for £{CARE_OF_TRAINED_MODEL} of care")
    print(f"verdict on the model:      {verdict(gain[1], gain[2], CARE_OF_TRAINED_MODEL)}")
    return cost, values, gain


def hand():
    cost, values, gain = year(20, 10)
    assert (round(cost), [round(v) for v in values]) == (10370, [14040, 10577, 17503])
    assert all(math.isclose(g, e) for g, e in zip(gain, (526.5, 175.5, 877.5))) and CARE_OF_TRAINED_MODEL == 960
    assert verdict(values[1], values[2], cost) == "keep" and verdict(gain[1], gain[2], 960) == "stop"
    assert round(cost / (4680 * 0.15), 2) == 14.77
    fifty = [value_of_model(p, 0.15, 0.20, 50) for p in (3, 1, 5)]
    assert [round(g) for g in fifty] == [1316, 439, 2194]
    assert verdict(fifty[1], fifty[2], 960).startswith("make it cheaper")
    assert math.isclose(520 * 0.15 * 20, 1560)                                  # what the uncalled group costs
    assert 2 * 8760 * 0.05 == 876 and round(cost + 876 + 100 * HOUR) == 15246   # the same list as a service
    assert [round(value_of_calls(4680, e, 20)) for e in (0.08, 0.04, 0.12)] == [7488, 3744, 11232]
    per_call = CALLER * MINUTES / 60
    assert round(per_call, 2) == 1.67 and math.ceil(2570 / (0.15 * 20 - per_call)) == 1928
    better = 960 / 20 / (0.15 / 0.80)
    assert round(better) == 256 and round(better / 4680 * 100, 1) == 5.5
    print("\nall sums of the lesson agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["hand", "year", "readers"])
    parser.add_argument("--margin", type=float, default=20, help="pounds that one returning customer is worth")
    parser.add_argument("--uncalled", type=int, default=10, help="names of the 100 that get no call, 1 to 99")
    args = parser.parse_args()
    if not 1 <= args.uncalled <= 99:
        parser.error("--uncalled must be between 1 and 99")
    if args.command == "hand":
        hand()
    elif args.command == "year":
        year(args.margin, args.uncalled)
    else:
        show_readers()


if __name__ == "__main__":
    main()
