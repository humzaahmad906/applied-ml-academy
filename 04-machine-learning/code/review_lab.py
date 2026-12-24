"""Lesson 4.40: reviewing the work of others. The sums were checked and each command was tried on 24 December 2026.

Five short reports with their numbers. All of them are invented. Read a report
first, write down your findings, and only then look at the sums.

python code/review_lab.py report 1     # the report, without a hint
python code/review_lab.py check 1      # the sums, and what they mean
python code/review_lab.py check        # every hand sum of the lesson

Do not read this file before you have done report 5: the answers are at the end of it.
"""
import math
import sys

from scipy import stats

from ab_traps_lab import srm_pvalue          # the check of group sizes from lesson 4.30

REPORTS = {
    1: """New product page, A/B test
Planned half and half. Two full weeks, end date fixed before the start.
  Group A (old page): 10,240 people, 5.0% bought.
  Group B (new page):  9,760 people, 5.7% bought.
The difference is significant, p = 0.03. We recommend a launch.""",
    2: """Which orders will be returned?
9% of the orders in the test data are returned.
Our model reaches 91% accuracy on orders that it has never seen.
We recommend using it in the warehouse from Monday.""",
    3: """Finding false payment claims
Test data: 2,000 rows, 5% of them are false claims.
The model flags 500 rows, and 40% of the flagged rows are false claims.
We recommend sending the flagged rows to the claims team.""",
    4: """Which hotel guests will cancel?
Bookings of three years. Each guest has about four bookings.
Random split, 80% for training and 20% for the test. AUC 0.93.
Guests who use our app cancel less often than the others.
We recommend the model, and a campaign that brings all guests to the app.""",
    5: """Who will cancel the monthly box, and does a reminder mail help?      page 1 of 2

DECISION. On 1 September the desk phones the 1,000 customers with the highest
score. The reminder mail goes to all customers if its test is won.

DATA. 40,000 customers who had a box on 1 September, one row for each customer.
Label: cancelled between 1 September and 30 November. 10% did.
The table was exported on 1 December. Its 14 columns are the state of each
account on that day, for example: city, months as a customer, boxes paused,
open invoices, days since the last login.

MODEL. Boosting. 32,000 customers for training, 8,000 for the test, by chance.
  AUC 0.94, accuracy 93.5%.
  Of the 1,000 highest scores in the test, 64% cancelled.
Figure 1 (a pie chart) shows the importance of the 14 columns. The largest is
"days since the last login".
                                                                       page 2 of 2
THE REMINDER MAIL. Test, planned half and half, four full weeks.
  Without the mail: 10,050 people. With the mail: 9,950 people.
The plan named one deciding number: the share who still have a box at the end.
  Without 90.0%, with 90.3%, p = 0.48.
We also looked at nine other numbers. Eight show no difference. Visits to the
website rose, p = 0.03.

RECOMMENDATION. Use the model for the calls. The mail works (p = 0.03), so we
recommend a launch for all customers.

(Scores are given with two decimals on page 1 and rates with one on page 2.)""",
}


# ---------- the pencil ----------
def group_check(a, b):
    """Two groups, planned half and half: how often does a fair coin give a split this uneven?"""
    return srm_pvalue([a, b], [0.5, 0.5])


def rate_test(n_a, rate_a, n_b, rate_b):
    """Two-sided p-value for two rates, with the pooled rate as in lesson 4.29."""
    pooled = (n_a * rate_a + n_b * rate_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    return float(2 * stats.norm.sf(abs(rate_b - rate_a) / se))


def possible(rows, base, flagged, precision):
    """Can these four numbers come from the same rows?"""
    yes = rows * base
    hits = flagged * precision
    fits = hits <= yes and flagged - hits <= rows - yes
    return {"yes in the data": yes, "hits claimed": hits, "recall": hits / yes,
            "times better than chance": precision / base, "possible": fits}


def constant_accuracy(base):
    """Accuracy of the rule that gives everybody the more common answer."""
    return max(base, 1 - base)


def relatives_in_training(rows_per_guest, train_share):
    """Random split: chance that a test row has at least one row of the same guest in training."""
    return 1 - (1 - train_share) ** (rows_per_guest - 1)


def false_find(tried):
    """Chance of at least one p < 0.05 among independent numbers when nothing works."""
    return 1 - 0.95**tried


# ---------- commands ----------
def check_1():
    print(f"The p-value is right: {rate_test(10_240, 0.050, 9_760, 0.057):.3f}")
    print(f"A fair coin gives groups this uneven with chance {group_check(10_240, 9_760):.4f}")
    print("BLOCKS. The groups are broken, so the p-value has no meaning. Who is missing from B?")


def check_2():
    print(f"Saying 'no return' to every order: {constant_accuracy(0.09):.0%} accuracy")
    print("BLOCKS. As written, the model is no better than a rule that needs no model.")


def check_3():
    for key, value in possible(2_000, 0.05, 500, 0.40).items():
        print(f"{key}: {value}")
    print("BLOCKS. More hits than there are. At least one number comes from other rows.")


def check_4():
    print(f"Test bookings whose guest is also in training: {relatives_in_training(4, 0.8):.1%}")
    print("BLOCKS. The score may be a memory of guests. Split by time and score again.")
    print("BLOCKS the campaign. Guests chose the app themselves, so this is a comparison, not a cause.")


def check_5():
    print("SUMS")
    print(f"  group sizes: a fair coin does this with chance {group_check(10_050, 9_950):.2f}, fine")
    print(f"  the deciding number: p = {rate_test(10_050, 0.900, 9_950, 0.903):.2f}, as reported")
    print(f"  one of ten numbers below 0.05 when nothing works: {false_find(10):.0%}")
    fit = possible(8_000, 0.10, 1_000, 0.64)
    print(f"  calls: {fit['hits claimed']:.0f} of {fit['yes in the data']:.0f} found, possible")
    print(f"  accuracy of 'nobody cancels': {constant_accuracy(0.10):.0%}")
    print(MODEL_REVIEW)


def check():
    def near(value, target, tolerance):
        assert abs(value - target) <= tolerance, (value, target)

    near(rate_test(10_240, 0.050, 9_760, 0.057), 0.028, 0.0005)
    near(group_check(10_240, 9_760), 0.0007, 0.00005)
    near(constant_accuracy(0.09), 0.91, 1e-9)
    assert not possible(2_000, 0.05, 500, 0.40)["possible"]
    near(relatives_in_training(4, 0.8), 0.992, 1e-9)
    near(group_check(5_050, 4_950), 0.32, 0.005)
    exercise = possible(3_000, 0.10, 400, 0.30)
    assert exercise["possible"]
    near(exercise["recall"], 0.40, 1e-9)
    near(false_find(10), 0.40, 0.005)
    # Report 5 must be free of faults that were not planned.
    near(rate_test(10_050, 0.900, 9_950, 0.903), 0.48, 0.005)
    hits, flagged, yes = 640, 1_000, 800
    near(1 - (flagged - hits + yes - hits) / 8_000, 0.935, 1e-9)
    print("All hand sums of the lesson agree with the code.")


# ---------- answers to report 5: do not read before you have your own ----------
MODEL_REVIEW = """
ONE REVIEW OF REPORT 5
Decision needed: the calls and the mail. My answer today: not yet for both.

BLOCKS, 1. The 14 columns show each account on 1 December, and the desk phones on
  1 September. A customer who cancelled in October has not logged in since, so
  "days since the last login" may simply say who left. Could you build the columns
  as they were on 1 September and score again? If the score stays, I was wrong.
BLOCKS, 2. The plan named one deciding number, and it did not move: 90.0% to 90.3%,
  p = 0.48. The p = 0.03 belongs to one of ten numbers. With ten independent ones
  that happens in 40% of cases when nothing works. Can the recommendation say
  "not shown"? If visits matter, they can be the deciding number of a new test.
SHOULD FIX. Accuracy 93.5% needs its neighbour: "nobody cancels" has 90%. The calls
  need one too: what does a simple rule find in 1,000 calls, such as "paused twice"?
TASTE. I would show the importances as bars. Ignore this if you like the pie.
TASTE. The same number of decimals everywhere.

CHECKED AND FINE. One row for each customer, so no relatives across the split. Group
  sizes. The p-value of the deciding number. The hits are possible: 640 of 800.
A QUESTION FOR LATER. The score says who cancels, not whom a call would keep (4.35).
"""


def main():
    words = sys.argv[1:]
    checks = {1: check_1, 2: check_2, 3: check_3, 4: check_4, 5: check_5}
    if words == ["check"]:
        check()
    elif len(words) == 2 and words[0] in ("report", "check") and words[1] in map(str, REPORTS):
        number = int(words[1])
        print(REPORTS[number]) if words[0] == "report" else checks[number]()
    else:
        sys.exit("Use: python code/review_lab.py report N | check N | check     (N from 1 to 5)")


if __name__ == "__main__":
    main()
