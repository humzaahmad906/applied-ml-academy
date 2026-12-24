"""Run on 24 December 2026: all checks passed. Permutation tests from scratch, and three ways to fool yourself (lesson 2.15).

python code/tests_lab.py
"""
import itertools
import math

import numpy as np
from scipy import stats


def sign_flip_test(diff, rounds=10_000, seed=0):
    """Two-sided p-value for paired differences. Exact up to 15 pairs, random flips above that."""
    diff = np.asarray(diff, float)
    n = len(diff)
    slack = 1e-9 * np.abs(diff).sum()          # equal totals must count as equal despite rounding
    seen = abs(diff.sum()) - slack
    if n <= 15:
        signs = np.array(list(itertools.product((1, -1), repeat=n)))
        return float(np.mean(np.abs(signs @ diff) >= seen))
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, rounds, 1000):       # in blocks, to keep memory small
        size = min(1000, rounds - start)
        signs = rng.choice((-1.0, 1.0), size=(size, n))
        count += int(np.sum(np.abs(signs @ diff) >= seen))
    return (count + 1) / (rounds + 1)


def two_group_test(a, b, rounds=10_000, seed=0):
    """Two-sided p-value for the gap between two separate groups. Exact if there are few splits."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pool, k = np.concatenate([a, b]), len(a)
    n, total = len(pool), pool.sum()

    def gap(sum_a):
        return abs((total - sum_a) / (n - k) - sum_a / k)

    seen = gap(a.sum()) - 1e-9 * np.abs(pool).sum()
    if math.comb(n, k) <= 20_000:
        gaps = [gap(pool[list(rows)].sum()) for rows in itertools.combinations(range(n), k)]
        return float(np.mean(np.array(gaps) >= seen))
    rng = np.random.default_rng(seed)
    count = sum(gap(rng.permutation(pool)[:k].sum()) >= seen for _ in range(rounds))
    return (int(count) + 1) / (rounds + 1)


def mean_gap(a, b, axis):
    return np.mean(b, axis=axis) - np.mean(a, axis=axis)


def check_hand_sums():
    assert np.isclose(two_group_test([1, 2, 3], [4, 5, 6]), 2 / 20)
    assert np.isclose(sign_flip_test([2, 1, 3, -1, 2]), 6 / 32)
    assert np.isclose(sign_flip_test([1, 1, 1, 1, 1]), 2 / 32)
    assert np.isclose(sign_flip_test([1, 1, 0, 2, 1]), 4 / 32)
    library = stats.permutation_test(
        (np.array([2, 1, 3, -1, 2]),), np.mean, permutation_type="samples", n_resamples=np.inf)
    assert np.isclose(library.pvalue, 6 / 32)
    library = stats.permutation_test(([1, 2, 3], [4, 5, 6]), mean_gap, n_resamples=np.inf)
    assert np.isclose(library.pvalue, 2 / 20)


def false_alarms(repeats=1000):
    """Part 1. No real gain, one honest test on 12 pairs."""
    rng = np.random.default_rng(1)
    return np.mean([sign_flip_test(rng.normal(size=12)) <= 0.05 for _ in range(repeats)])


def false_alarms_with_peeking(repeats=1000, looks=(20, 40, 60, 80, 100)):
    """Part 2. No real gain, but we test after every 20 pairs and stop at the first p <= 0.05."""
    rng = np.random.default_rng(2)
    alarms = 0
    for r in range(repeats):
        diff = rng.normal(size=max(looks))
        alarms += any(sign_flip_test(diff[:n], rounds=999, seed=r) <= 0.05 for n in looks)
    return alarms / repeats


def false_alarms_with_many_ideas(limit, repeats=300, ideas=20):
    """Part 3. Twenty useless ideas, 10 pairs each. Did at least one pass the limit?"""
    rng = np.random.default_rng(3)
    return np.mean([
        any(sign_flip_test(rng.normal(size=10)) <= limit for _ in range(ideas))
        for _ in range(repeats)])


def main():
    check_hand_sums()
    print("Every number below is a share of false alarms: there is never a real gain.")
    print(f"Part 1. one test:                    {false_alarms():.3f}")
    print(f"Part 2. five looks, stop when happy: {false_alarms_with_peeking():.3f}")
    print(f"Part 3. twenty ideas at 0.05:        {false_alarms_with_many_ideas(0.05):.3f}")
    print(f"        twenty ideas at 0.05 / 20:   {false_alarms_with_many_ideas(0.05 / 20):.3f}")


if __name__ == "__main__":
    main()
