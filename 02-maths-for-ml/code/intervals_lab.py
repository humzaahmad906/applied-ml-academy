"""Run on 24 December 2026: all checks passed. Ranges around a score: Wilson, t and bootstrap, with their coverage (lesson 2.14).

python code/intervals_lab.py
"""
import math

import numpy as np
from scipy import stats


def simple(good, n, z=1.96):
    """The usual 95% range for a pass rate. Shown because it fails, not because you should use it."""
    p = good / n
    half = z * math.sqrt(p * (1 - p) / n)
    return p - half, p + half


def wilson(good, n, z=1.96):
    """95% range for a pass rate, from solving (p_hat - p)^2 = z^2 p (1 - p) / n for p."""
    p, c = good / n, z * z / n
    middle = (p + c / 2) / (1 + c)
    half = z * math.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return middle - half, middle + half


def t_range(values):
    """95% range for a mean when the spread is estimated from the same few values."""
    values = np.asarray(values, float)
    n = len(values)
    half = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / math.sqrt(n)
    return float(values.mean() - half), float(values.mean() + half)


def bootstrap(values, statistic=np.mean, rounds=10_000, seed=0):
    """95% percentile range. Draws whole rows of `values`, so a row must be one independent unit."""
    values = np.asarray(values)
    n = len(values)
    rng = np.random.default_rng(seed)
    results = [statistic(values[rng.integers(0, n, n)]) for _ in range(rounds)]
    low, high = np.percentile(results, [2.5, 97.5])
    return float(low), float(high)


def coverage(interval, n, p):
    """Exact chance that interval(good, n) contains the true rate p."""
    total = 0.0
    for good in range(n + 1):
        low, high = interval(good, n)
        if low <= p <= high:
            total += math.comb(n, good) * p**good * (1 - p) ** (n - good)
    return total


def check_hand_sums():
    assert np.allclose(simple(45, 50), (0.817, 0.983), atol=5e-4)
    assert np.allclose(wilson(45, 50), (0.786, 0.957), atol=5e-4)
    assert np.allclose(wilson(50, 50), (50 / (50 + 1.96**2), 1.0))
    assert np.allclose(t_range([2, 4, 4, 5, 10]), (1.28, 8.72), atol=0.01)
    assert np.isclose(coverage(simple, 20, 0.95), 0.639, atol=5e-4)
    a, b = np.array([2, 4, 6, 8, 10]), np.array([3, 5, 6, 10, 11])
    assert np.allclose(t_range(b - a), (0.12, 1.88), atol=0.01)
    # The same Wilson range from a library, with z = 1.95996... instead of 1.96.
    library = stats.binomtest(45, 50).proportion_ci(method="wilson")
    assert np.allclose(wilson(45, 50), (library.low, library.high), atol=1e-4)


def share_that_hit(make_data, make_range, truth, repeats=400):
    """Draw new data many times and count how often the range contains the known truth."""
    hits = 0
    for r in range(repeats):
        low, high = make_range(make_data(np.random.default_rng(1000 + r)), r)
        hits += low <= truth <= high
    return hits / repeats


def people_table(rng, people=40, photos=10):
    """One row per person. Photos of one person share a personal offset; the true mean is 0."""
    return rng.normal(size=(people, 1)) + rng.normal(size=(people, photos))


def main():
    check_hand_sums()

    print("Part 1. Exact coverage of a 95% range for a pass rate")
    print("    n  true rate   simple   Wilson")
    for n in (10, 20, 50, 200, 1000):
        for p in (0.5, 0.8, 0.95, 0.99):
            print(f"{n:>5}  {p:>9}  {coverage(simple, n, p):>7.3f}  {coverage(wilson, n, p):>7.3f}")

    print("\nPart 2. Ranges for the mean of skewed data (true mean 1)")
    methods = {
        "t": lambda x, r: t_range(x),
        "bootstrap": lambda x, r: bootstrap(x, rounds=1000, seed=r),
    }
    for n in (5, 20, 100):
        for name, method in methods.items():
            hit = share_that_hit(lambda rng: rng.exponential(size=n), method, truth=1.0)
            print(f"n={n:<4} {name:<10} hit the truth {hit:.3f}")

    print("\nPart 3. 40 people with 10 photos each (true mean 0)")
    by_photo = lambda table, r: bootstrap(table.ravel(), rounds=1000, seed=r)
    by_person = lambda table, r: bootstrap(table, rounds=1000, seed=r)
    print(f"draw photos: {share_that_hit(people_table, by_photo, truth=0.0):.3f}")
    print(f"draw people: {share_that_hit(people_table, by_person, truth=0.0):.3f}")


if __name__ == "__main__":
    main()
