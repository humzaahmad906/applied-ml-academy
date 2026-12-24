"""Lesson 4.32: the number that decides. The hand sums were checked and the simulation was tried once on 24 December 2026.

The simulated years are invented: we choose the true effect of every change, so
we can compare what the tests claimed with what the changes really did.

python code/metrics_lab.py check      # every hand sum of the lesson
python code/metrics_lab.py            # 200 tests in each of two worlds
python code/metrics_lab.py holdout    # the same worlds, with a group held back
"""
import math
import sys

import numpy as np
from scipy import stats

SEED = 4
LIMIT = 1.96                          # launch when the result is above this many standard errors
USERS, VALUE, SD = 1_000_000, 20.0, 30.0       # the shop: customers, euros in half a year, spread
SHARE = 0.05                          # held back from all changes

# Eight old tests: change in the fast number, change in the slow one (example numbers).
FAST = [2.0, 1.5, 1.0, 0.5, -0.5, -1.0, 3.0, -0.4]
SLOW = [1.0, 0.8, -0.2, 0.4, -0.6, -0.3, 1.2, 0.1]

# Name: true effect in percent of a change that works, share of changes that work.
WORLDS = {
    "every change brings 0.5": (0.5, 1.0),
    "half bring 1.0, half bring nothing": (1.0, 0.5),
}


# ---------- 1. Can a number decide? ----------
def people_per_group(sd, effect):
    """People in each group for 5% false alarms and 80% power. 15.7 is 2 x 7.849 from lesson 4.28."""
    return 15.7 * sd**2 / effect**2


def proxy_check(fast, slow):
    """Does the fast number point where the slow one goes? One entry per past test."""
    fast, slow = np.asarray(fast, dtype=float), np.asarray(slow, dtype=float)
    same = int(np.sum(np.sign(fast) == np.sign(slow)))
    return {
        "tests": len(fast),
        "same direction": same,
        "earned": float(slow[fast > 0].sum()),
        "best possible": float(slow[slow > 0].sum()),
        "chance by luck": float(stats.binom.sf(same - 1, len(fast), 0.5)),
    }


# ---------- 2. The offline score ----------
def auc_by_pairs(y, order):
    """Share of (yes, no) pairs in the right order. order lists the rows, best first."""
    ranked = np.asarray(y)[np.asarray(order)]
    yes, no = np.flatnonzero(ranked == 1), np.flatnonzero(ranked == 0)
    return float(np.mean(yes[:, None] < no[None, :]))


def top_hits(y, order, k):
    """How many of the first k rows are a yes?"""
    return int(np.asarray(y)[np.asarray(order)[:k]].sum())


# ---------- 3. A year of tests ----------
def launch_year(true_effect, noise, tests, seed=SEED, works=1.0):
    """One year. Returns the true effects, the results shown, and which changes were launched."""
    rng = np.random.default_rng(seed)
    true = np.where(np.arange(tests) < round(works * tests), true_effect, 0.0)
    shown = true + rng.normal(0, noise, tests)
    return true, shown, shown > LIMIT * noise


def claimed_and_true(true, shown, launched):
    """Add up the launched changes twice: as the tests showed them, and as they are."""
    count = int(launched.sum())
    return {
        "launched": count,
        "claimed sum": float(shown[launched].sum()),
        "true sum": float(true[launched].sum()),
        "claimed mean": float(shown[launched].mean()) if count else math.nan,
        "true mean": float(true[launched].mean()) if count else math.nan,
        "launched, does nothing": int(np.sum(launched & (true == 0))),
    }


def mean_of_winners(true_effect, noise):
    """The result that a launched change shows on average, without a simulation."""
    gap = LIMIT - true_effect / noise
    return true_effect + noise * stats.norm.pdf(gap) / stats.norm.sf(gap)


def shrink(shown, noise, mean, spread):
    """Pull one result towards the mean of all past changes. spread: SD of the true effects."""
    weight = spread**2 / (spread**2 + noise**2)
    return mean + weight * (shown - mean)


def holdout_range(users, share, sd):
    """Half the width of the 95% range, in the unit of sd, when a share gets no change."""
    return LIMIT * sd * math.sqrt(1 / (share * users) + 1 / ((1 - share) * users))


# ---------- commands ----------
def check():
    def near(value, target, tolerance):
        assert abs(value - target) <= tolerance, (value, target)

    near(people_per_group(1.5, 0.01), 353_250, 1)
    near(people_per_group(math.sqrt(0.24), 0.01), 37_680, 1)
    near(people_per_group(30, 0.60), 39_250, 1)

    result = proxy_check(FAST, SLOW)
    assert result["same direction"] == 6
    near(result["earned"], 3.2, 1e-9)
    near(result["best possible"], 3.5, 1e-9)
    near(result["chance by luck"], 0.145, 0.0005)

    order = np.arange(10)
    a = [0, 0, 1, 1, 1, 0, 0, 0, 0, 0]           # the three "yes" at places 3, 4 and 5
    b = [1, 1, 0, 0, 0, 0, 0, 0, 0, 1]           # at places 1, 2 and 10
    near(auc_by_pairs(a, order), 15 / 21, 1e-9)
    near(auc_by_pairs(b, order), 14 / 21, 1e-9)
    assert (top_hits(a, order, 2), top_hits(b, order, 2)) == (0, 2)

    near(1 - 0.95**5, 0.226, 0.0005)
    near(mean_of_winners(0.5, 1), 2.4, 0.05)
    near(mean_of_winners(1.0, 1), 2.5, 0.05)
    near(shrink(2.4, 1.0, 0.5, 0.5), 0.88, 1e-9)
    near(holdout_range(USERS, 0.05, SD), 0.27, 0.005)
    near(holdout_range(USERS, 0.01, SD), 0.59, 0.005)
    print("All hand sums of the lesson agree with the code.")


def show_years(tests=200):
    for name, (effect, works) in WORLDS.items():
        true, shown, launched = launch_year(effect, 1.0, tests, works=works)
        print(f"\n{tests} tests, {name}. All numbers in percent.")
        for key, value in claimed_and_true(true, shown, launched).items():
            print(f"  {key:<24}{value:>8.2f}" if isinstance(value, float) else f"  {key:<24}{value:>8}")


def show_holdout(tests=200):
    half = 100 * holdout_range(USERS, SHARE, SD) / VALUE
    rng = np.random.default_rng(SEED + 1)
    print(f"{SHARE:.0%} of {USERS:,} people held back. Range: plus or minus {half:.2f}%.")
    for name, (effect, works) in WORLDS.items():
        true, shown, launched = launch_year(effect, 1.0, tests, works=works)
        sums = claimed_and_true(true, shown, launched)
        seen = sums["true sum"] + rng.normal(0, half / LIMIT)
        print(f"\n{name}")
        print(f"  sum of the wins         {sums['claimed sum']:>8.2f}")
        print(f"  the group held back     {seen:>8.2f}   range {seen - half:.2f} to {seen + half:.2f}")
        print(f"  the truth               {sums['true sum']:>8.2f}")


def main():
    commands = {"check": check, "year": show_years, "holdout": show_holdout}
    command = sys.argv[1] if len(sys.argv) > 1 else "year"
    if command not in commands:
        sys.exit("Use: python code/metrics_lab.py [check | holdout]")
    commands[command]()


if __name__ == "__main__":
    main()
