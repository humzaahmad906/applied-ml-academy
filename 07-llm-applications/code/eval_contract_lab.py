"""Checks for lesson 7.28: do two people agree, what does an average hide, may two scores be compared?

The `check` command was run and proves the hand sums of the lesson. No model was used, and all counts are examples.

python code/eval_contract_lab.py check
python code/eval_contract_lab.py contract code/eval_contract.json --on 2026-12-24
python code/eval_contract_lab.py compare

Needs numpy. Uses `wilson` and `kappa` from testing_lab.py.
"""
import argparse
import datetime
import json
import math

import numpy as np

from testing_lab import kappa, mcnemar, wilson

FEW = 60               # below this many questions, a group says little
KAPPA_LOW = 0.6        # our limits, not laws of nature
KAPPA_DAYS = 180

# The two reports of the opening. Everything here is made up.
COUNTER = {"system": "counter assistant", "score": 0.86, "contract": "counter", "version": 3,
           "set_id": "counter-final-2026-12", "rules": ["amount", "deposit-back", "in-the-pages", "says-no"],
           "judge": "a person", "judge_prompt": None, "questions": 300}
WEBSITE = {"system": "website assistant", "score": 0.91, "contract": "website", "version": 1,
           "set_id": "web-chat-spring", "rules": ["amount", "in-the-pages"],
           "judge": "model J", "judge_prompt": "v2", "questions": 120}


# ---------- 1. Do two people read the rule in the same way? ----------
def agreement(first, second):
    """Marks of two people for the same answers (1 = yes, 0 = no), and the rows that they should read together."""
    a, b = np.asarray(first, int), np.asarray(second, int)
    luck = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return {"agree": float(np.mean(a == b)), "luck": float(luck),
            "kappa": float(kappa(a, b)) if luck < 1 else math.nan,       # nan: both gave one single mark throughout
            "read": np.flatnonzero(a != b).tolist()}


def marks(both_yes, both_no, only_first, only_second):
    """Two lists of marks with these counts, to try `agreement` on a table."""
    first = [1] * both_yes + [0] * both_no + [1] * only_first + [0] * only_second
    second = [1] * both_yes + [0] * both_no + [0] * only_first + [1] * only_second
    return first, second


# ---------- 2. What does the average hide? ----------
def by_group(rows):
    """rows: (group, right) for each question. Right, count and 95% range for each group."""
    found = {}
    for group, right in rows:
        good, n = found.get(group, (0, 0))
        found[group] = (good + bool(right), n + 1)
    return {group: {"right": good, "count": n, "range": wilson(good, n),
                    "warning": f"only {n} questions" if n < FEW else ""}
            for group, (good, n) in found.items()}


def needed(rate, half_width, z=1.96):
    """Questions needed to know a pass rate near `rate` to within `half_width`, rounded up."""
    return math.ceil(z * z * rate * (1 - rate) / half_width ** 2)


# ---------- 3. The contract ----------
def check_contract(contract, today=None):
    """Everything that is missing or wrong, as a list of sentences. An empty list means: use it."""
    today, wrong = today or datetime.date.today(), []
    for key in ("name", "version", "decision", "owner", "questions", "rules", "judge", "pass_mark",
                "looks_allowed", "looks_used", "next_check"):
        if contract.get(key) in (None, "", [], {}):
            wrong.append(f"missing: {key}")
    questions = contract.get("questions") or {}
    for key in ("source", "set_id", "final_seen_by", "groups"):
        if not questions.get(key):
            wrong.append(f"missing: questions.{key}")
    least = questions.get("min_per_group", FEW)
    for group, n in (questions.get("groups") or {}).items():
        if n < least:
            wrong.append(f"group '{group}' has {n} questions, and needs {least}")
    judged_by_model = False
    for rule in contract.get("rules") or []:
        name = f"rule '{rule.get('id', '?')}'"
        wrong += [f"{name} has no {key}" for key in ("question", "passes", "fails", "judged_by") if not rule.get(key)]
        if rule.get("judged_by") != "model":
            continue
        judged_by_model = True
        if rule.get("kappa") is None or not rule.get("kappa_date"):
            wrong.append(f"{name} is judged by a model that was never checked against people")
            continue
        if rule["kappa"] < KAPPA_LOW:
            wrong.append(f"{name} has a kappa of {rule['kappa']}, below {KAPPA_LOW}")
        age = (today - datetime.date.fromisoformat(rule["kappa_date"])).days
        if age > KAPPA_DAYS:
            wrong.append(f"{name} was last checked against people {age} days ago")
    judge = contract.get("judge") or {}
    if judged_by_model:
        wrong += [f"missing: judge.{key}" for key in ("model", "prompt_version") if not judge.get(key)]
    if contract.get("looks_used", 0) > contract.get("looks_allowed", 0):
        wrong.append("the final questions were used more often than allowed")
    if contract.get("next_check") and datetime.date.fromisoformat(contract["next_check"]) < today:
        wrong.append("the date of the next check has passed")
    return wrong


def same_ruler(report_a, report_b):
    """Reasons why these two scores may not be compared. An empty list means: they may."""
    names = {"contract": "different contracts", "version": "different versions of the contract",
             "set_id": "different questions", "rules": "different rules", "judge": "different judges",
             "judge_prompt": "different prompts for the judge", "questions": "a different number of questions"}
    return [f"{text}: {report_a[key]} / {report_b[key]}" for key, text in names.items()
            if report_a[key] != report_b[key]]


# ---------- 4. The judge is part of the ruler ----------
def reported(true_rate, passes_good, fails_bad):
    """The score that a judge reports, if it passes this share of good answers and fails this share of bad ones."""
    return true_rate * passes_good + (1 - true_rate) * (1 - fails_bad)


def check():
    near = lambda x, y, d=0.005: abs(x - y) <= d
    # section 2: before and after the repair of the rule, and exercise 1
    for counts, agree, luck, k in (((70, 10, 12, 8), 0.80, 0.679, 0.38), ((74, 20, 4, 2), 0.94, 0.646, 0.83),
                                   ((60, 20, 12, 8), 0.80, 0.579, 0.52)):
        result = agreement(*marks(*counts))
        assert near(result["agree"], agree) and near(result["luck"], luck, 0.0006) and near(result["kappa"], k)
        assert len(result["read"]) == counts[2] + counts[3]
    assert math.isnan(agreement([1, 1], [1, 1])["kappa"])
    # section 3
    rows = lambda easy, hard: [("easy", i < easy) for i in range(150)] + [("late returns", i < hard) for i in range(50)]
    before, after = by_group(rows(135, 30)), by_group(rows(147, 23))
    assert near((135 + 30) / 200, 0.825) and near((147 + 23) / 200, 0.85)
    assert before["late returns"]["right"] / 50 == 0.60 and after["late returns"]["right"] / 50 == 0.46
    assert after["late returns"]["warning"] and not after["easy"]["warning"]
    assert near(mcnemar(2, 9), 0.065, 0.001) and near(mcnemar(1, 8), 0.039, 0.001)
    assert needed(0.8, 0.10) == 62 and needed(0.9, 0.05) == 139
    assert [round(x, 2) for x in wilson(16, 20)] == [0.58, 0.92]
    # section 5: one product, two judges
    assert near(reported(0.88, 0.95, 0.80), 0.86) and near(reported(0.88, 0.98, 0.60), 0.91)
    assert near((0.86 + 0.80 - 1) / (0.95 + 0.80 - 1), 0.88)
    # section 6: the pass mark, and a contract with faults
    assert wilson(254, 300)[0] >= 0.80 > wilson(253, 300)[0]
    good = {"name": "x", "version": 1, "decision": "ship?", "owner": "a", "judge": {"model": "m", "prompt_version": "1"},
            "questions": {"source": "logs", "set_id": "s1", "final_seen_by": "a", "groups": {"easy": 80}},
            "rules": [{"id": "r", "question": "q", "passes": "p", "fails": "f", "judged_by": "model",
                       "kappa": 0.7, "kappa_date": "2026-12-01"}],
            "pass_mark": {"low_end_overall": 0.8}, "looks_allowed": 4, "looks_used": 0, "next_check": "2027-03-01"}
    day = datetime.date(2026, 12, 24)
    assert check_contract(good, day) == []
    for change in ({"owner": ""}, {"looks_used": 5}, {"judge": {"model": "m"}}, {"next_check": "2026-12-01"},
                   {"questions": {**good["questions"], "groups": {"easy": 80, "late": 20}}},
                   {"rules": [{**good["rules"][0], "kappa": 0.5}]},
                   {"rules": [{**good["rules"][0], "kappa_date": "2026-01-01"}]}):
        assert len(check_contract({**good, **change}, day)) == 1, change
    # the opening
    assert same_ruler(COUNTER, COUNTER) == [] and len(same_ruler(COUNTER, WEBSITE)) == 7
    print("All sums of the lesson hold.")


def main():
    parser = argparse.ArgumentParser(description="An evaluation that several teams can use")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("compare")
    one = commands.add_parser("contract")
    one.add_argument("file")
    one.add_argument("--on", type=datetime.date.fromisoformat, default=None, help="the day of the check, 2026-12-24")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "compare":
        reasons = same_ruler(COUNTER, WEBSITE)
        for report in (COUNTER, WEBSITE):
            print(f"{report['system']}: {report['score']:.0%} on {report['questions']} questions")
        print("Do not compare them:" if reasons else "Same ruler. Now compare question by question.")
        print("\n".join(f"  {reason}" for reason in reasons))
    else:
        with open(args.file) as file:
            wrong = check_contract(json.load(file), args.on)
        print("\n".join(wrong) if wrong else "The contract is complete.")
        raise SystemExit(1 if wrong else 0)              # a pipeline stops on any exit code but 0


if __name__ == "__main__":
    main()
