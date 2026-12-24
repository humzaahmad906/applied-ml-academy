"""Four answers to one vague wish, lesson 8.26. The sums and checks were tried once. No model is used, and every input is an invented example.

python code/agent_design_lab.py                               # the lesson's sums: 100 claims a month
python code/agent_design_lab.py --claims 1000                 # ten times as many
python code/agent_design_lab.py --claims 100 --wrong C 0.10   # change one guess: option C is wrong on 10%

Copy OPTIONS and ACTS and put in your own numbers. The form for the finished design is code/agent_design.md.
"""
import argparse
import copy
import math

from repeats_lab import wilson

DAY = 8 * 60                                               # minutes in one day of building
SHARES = {"clear": 0.60, "missing": 0.25, "disputed": 0.15}

# saves: minutes saved on one claim of each kind. wrong: share that goes out wrong, of the kinds in wrong_on.
OPTIONS = {
    "leave it": {"saves": {"clear": 0, "missing": 0, "disputed": 0}, "wrong": 0.0, "wrong_on": (),
                 "repair": 60, "upkeep": 0, "days": 0},
    "A": {"saves": {"clear": 8, "missing": 8, "disputed": 8}, "wrong": 0.0, "wrong_on": (),
          "repair": 60, "upkeep": 0, "days": 2},
    "B": {"saves": {"clear": 16, "missing": 6, "disputed": 6}, "wrong": 0.03, "wrong_on": ("clear", "missing", "disputed"),
          "repair": 60, "upkeep": 180, "days": 10},
    "C": {"saves": {"clear": 20, "missing": 15, "disputed": 0}, "wrong": 0.05, "wrong_on": ("clear", "missing"),
          "repair": 60, "upkeep": 480, "days": 30},
}
NAMES = {"leave it": "leave it", "A": "a better form", "B": "a flow, a person sends", "C": "an agent"}


# ---------- 1. The sums ----------
def month(option, claims):
    """Minutes in one month: saved by the work, lost to wrong answers, spent on upkeep, and what is left."""
    gross = sum(claims * SHARES[kind] * minutes for kind, minutes in option["saves"].items())
    wrong = claims * sum(SHARES[kind] for kind in option["wrong_on"]) * option["wrong"] * option["repair"]
    return {"gross": gross, "wrong": wrong, "upkeep": option["upkeep"], "net": gross - wrong - option["upkeep"]}


def per_claim(option):
    """What one more claim is worth. Upkeep is left out, because it does not grow with the claims."""
    row = month(option, 1)
    return row["gross"] - row["wrong"]


def crossing(a, b):
    """Claims a month from which b leaves more than a, or None if it never does. Days of building are not in it."""
    gain = per_claim(b) - per_claim(a)
    return (b["upkeep"] - a["upkeep"]) / gain if gain > 0 else None


def months_to_pay_back(a, b, claims):
    """Months until the extra days of building b, compared with a, have come back. None if they never do."""
    gain = month(b, claims)["net"] - month(a, claims)["net"]
    return (b["days"] - a["days"]) * DAY / gain if gain > 0 else None


def wrong_limit(a, b, claims):
    """The share of wrong answers at which b leaves only as much as a."""
    clean = {**b, "wrong": 0.0}
    spare = month(clean, claims)["net"] - month(a, claims)["net"]
    at_risk = claims * sum(SHARES[kind] for kind in b["wrong_on"])
    return spare / (at_risk * b["repair"])


# ---------- 2. The freedom of one act ----------
STEPS = ("not at all", "show", "draft", "act after a yes", "act and report", "act")
SMALL, LARGE = 20, 200                                     # setting: what the shop loses without a word, and what it never risks

ACTS = {
    "write a claim into the list":    {"undo": "easy",   "worst": 1,    "noticed": "at once"},
    "ask for a missing photo":        {"undo": "easy",   "worst": 2,    "noticed": "later"},
    "keep up to 100 of a deposit":    {"undo": "costly", "worst": 100,  "noticed": "at once"},
    "block a customer":               {"undo": "costly", "worst": 500,  "noticed": "nobody"},
    "send a reminder":                {"undo": "easy",   "worst": 2,    "noticed": "later"},
    "delete a photo":                 {"undo": "never",  "worst": 20,   "noticed": "nobody"},
    "change the price list":          {"undo": "easy",   "worst": 1000, "noticed": "later"},
    "offer 10% off":                  {"undo": "never",  "worst": 14,   "noticed": "later"},
}


def freedom(act):
    """(highest step allowed, reason). It is a ceiling: start lower and climb with evidence."""
    if act["undo"] not in ("easy", "costly", "never") or act["noticed"] not in ("at once", "later", "nobody"):
        raise ValueError(f"unknown value in {act}")
    if act["worst"] > LARGE:
        return "not at all", f"one mistake can cost {act['worst']}, more than the {LARGE} that the shop would risk"
    if act["undo"] == "never":
        return "act after a yes", "it cannot be undone"
    if act["worst"] > SMALL:
        return "act after a yes", f"one mistake can cost {act['worst']}, more than {SMALL}"
    if act["noticed"] == "nobody":
        return "act after a yes", "nobody would notice a mistake"
    if act["undo"] == "costly" or act["noticed"] == "later":
        return "act and report", "small, but somebody has to look at it afterwards"
    return "act", "small, easy to undo, and noticed at once"


# ---------- 3. The mark of a trial ----------
def pass_mark(answers, line):
    """The most wrong answers with which the upper end of the Wilson range stays below the line. -1 if even 0 is too many."""
    mark = -1
    while mark + 1 < answers and wilson(mark + 1, answers)[1] < line:
        mark += 1
    return mark


def chance_to_pass(answers, mark, truth):
    """How often a system with this true share of wrong answers passes, if the answers are independent."""
    return sum(math.comb(answers, k) * truth ** k * (1 - truth) ** (answers - k) for k in range(mark + 1))


# ---------- 4. Checks and output ----------
def close(value, expected, digits=1):
    return round(value, digits) == expected


def checks():
    """Every sum in the lesson that is done by hand."""
    a, b, c = OPTIONS["A"], OPTIONS["B"], OPTIONS["C"]
    net = lambda claims: [round(month(o, claims)["net"]) for o in (a, b, c)]
    assert net(100) == [800, 840, 840] and net(1000) == [8000, 10020, 12720] and net(50) == [400, 330, 180]
    assert close(month(c, 100)["wrong"], 255) and close(month(b, 100)["gross"], 1200)
    assert close(months_to_pay_back(a, b, 100), 96) and close(months_to_pay_back(a, b, 1000), 1.9)
    assert close(months_to_pay_back(b, c, 1000), 3.6) and months_to_pay_back(b, c, 50) is None
    assert [math.ceil(crossing(*pair)) for pair in ((a, b), (a, c))] == [82, 93] and close(crossing(b, c), 100)
    assert round(month({**c, "wrong": 0.10}, 100)["net"]) == 585
    assert close(wrong_limit(a, c, 100), 0.058, 3) and close(wrong_limit(a, b, 1000), 0.064, 3)
    assert close(wrong_limit(b, c, 1000), 0.103, 3)
    steps = {name: freedom(act)[0] for name, act in ACTS.items()}
    assert steps["ask for a missing photo"] == steps["send a reminder"] == "act and report"
    assert steps["keep up to 100 of a deposit"] == steps["delete a photo"] == steps["offer 10% off"] == "act after a yes"
    assert steps["block a customer"] == steps["change the price list"] == "not at all"
    assert steps["write a claim into the list"] == "act"
    assert pass_mark(500, 0.064) == 21 and pass_mark(100, 0.064) == 1 and pass_mark(10, 0.064) == -1
    assert close(chance_to_pass(500, 21, 0.03), 0.95, 2) and close(chance_to_pass(100, 1, 0.03), 0.19, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--claims", type=int, default=100, help="claims in one month")
    parser.add_argument("--wrong", nargs=2, action="append", default=[], metavar=("OPTION", "SHARE"),
                        help="another share of wrong answers for B or C, for example: --wrong C 0.10")
    args = parser.parse_args()
    if args.claims < 1:
        parser.error("--claims must be at least 1")
    checks()
    options = copy.deepcopy(OPTIONS)
    for name, share in args.wrong:
        if name not in ("B", "C"):
            parser.error("--wrong takes B or C. The form does not answer anybody, so it has no wrong answers here")
        try:
            options[name]["wrong"] = float(share)
        except ValueError:
            parser.error(f"--wrong needs a number such as 0.10, got {share!r}")
        if not 0 <= options[name]["wrong"] <= 1:
            parser.error("a share lies between 0 and 1")

    print(f"{args.claims} claims a month. Minutes in one month:\n")
    print(f"{'option':34}{'saved':>8}{'wrong':>8}{'upkeep':>8}{'left':>8}{'days to build':>15}")
    for name, option in options.items():
        row = month(option, args.claims)
        label = name if name == NAMES[name] else f"{name}: {NAMES[name]}"
        print(f"{label:34}{row['gross']:8.0f}{row['wrong']:8.0f}{row['upkeep']:8.0f}{row['net']:8.0f}{option['days']:15}")

    print("\nThe larger option against the smaller one:")
    for small, large in (("A", "B"), ("A", "C"), ("B", "C")):
        a, b = options[small], options[large]
        start, back = crossing(a, b), months_to_pay_back(a, b, args.claims)
        print(f"  {large} against {small}: "
              + (f"leaves more above {start:.1f} claims a month" if start is not None else "never leaves more")
              + (f", extra days back in {back:.1f} months" if back is not None else ", extra days never come back here")
              + f", level at {max(0, wrong_limit(a, b, args.claims)):.1%} wrong")

    print("\nThe highest freedom for each act:")
    for name, act in ACTS.items():
        step, reason = freedom(act)
        print(f"  {name:30}{step:18}{reason}")

    print("\nA trial with a line at 6.4% wrong, for a system that is truly wrong on 3%:")
    for answers in (100, 250, 500):
        mark = pass_mark(answers, 0.064)
        print(f"  {answers} answers: at most {mark} wrong. It passes with chance {chance_to_pass(answers, mark, 0.03):.0%}")


if __name__ == "__main__":
    main()
