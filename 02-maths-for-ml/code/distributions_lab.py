"""Lesson 2.10 lab: common distributions, sampling, and choosing a capacity. Run on 24 December 2026: all checks passed.

Run from the course folder:  python code/distributions_lab.py
Needs NumPy and SciPy.
"""

import math

import numpy as np
from scipy import stats

SECONDS_PER_MINUTE = 60
MINUTES_PER_DAY = 1440


def binomial_pmf(k, n, p):
    """Chance of exactly k successes in n independent tries."""
    return math.comb(n, k) * p**k * (1 - p) ** (n - k)


def poisson_pmf(k, rate):
    """Chance of exactly k arrivals. Built in logs, so a large k! cannot overflow."""
    return math.exp(k * math.log(rate) - rate - math.lgamma(k + 1))


def poisson_tail(capacity, rate):
    """Chance of more than `capacity` arrivals."""
    return 1 - sum(poisson_pmf(k, rate) for k in range(capacity + 1))


def normal_pdf(x, mean=0.0, sd=1.0):
    z = (x - mean) / sd
    return math.exp(-0.5 * z * z) / (sd * math.sqrt(2 * math.pi))


def pick_category(probabilities, u):
    """Turn uniform numbers u in [0, 1) into category numbers."""
    cumulative = np.cumsum(probabilities)
    cumulative = cumulative / cumulative[-1]
    return np.searchsorted(cumulative, u, side="right")


def waiting_time(rate, u):
    """Turn uniform numbers u in [0, 1) into gaps between arrivals."""
    return -np.log1p(-u) / rate


def check_hand_sums():
    """Every number worked by hand in the lesson. Silent if they agree."""
    assert np.isclose(binomial_pmf(3, 10, 0.3), 0.2668, atol=5e-5)
    assert np.isclose(poisson_pmf(0, 2), 0.1353, atol=5e-5)
    assert np.isclose(poisson_tail(2, 2), 0.3233, atol=5e-5)
    assert np.isclose(poisson_tail(5, 2), 0.0166, atol=5e-5)
    assert np.isclose(0.8 * poisson_tail(5, 1) + 0.2 * poisson_tail(5, 6), 0.1113, atol=5e-5)
    assert np.isclose(stats.norm.cdf(0, loc=100, scale=80), 0.1056, atol=5e-5)
    assert np.isclose(waiting_time(2, 0.5), 0.3466, atol=5e-5)

    probabilities = [0.5, 0.2, 0.2, 0.1]
    assert pick_category(probabilities, 0.62) == 1
    assert pick_category([0.5, 0.25, 0.25], 0.5) == 1
    assert pick_category([0.0, 1.0], 0.0) == 1
    print("Hand sums agree with the code.")


def check_against_scipy():
    for k in range(11):
        assert np.isclose(binomial_pmf(k, 10, 0.3), stats.binom.pmf(k, 10, 0.3))
        assert np.isclose(poisson_pmf(k, 2), stats.poisson.pmf(k, 2))
    for x in (-3.0, 0.0, 0.7, 40.0):
        assert np.isclose(normal_pdf(x, 5, 20), stats.norm.pdf(x, loc=5, scale=20))
    assert np.isclose(stats.uniform.pdf(0.3, loc=0, scale=0.5), 2)
    print("Formulas agree with scipy.stats.")


def check_samplers(rng, n=100_000):
    """Compare shares in a sample with the probabilities we asked for."""
    probabilities = np.array([0.5, 0.2, 0.2, 0.1])
    picks = pick_category(probabilities, rng.random(n))
    print("asked for:", probabilities)
    print("sampled:  ", np.bincount(picks, minlength=4) / n)

    # Lay gaps end to end, then count the arrivals that fall in each second.
    arrivals = np.cumsum(waiting_time(2, rng.random(n)))
    seconds = int(arrivals[-1])
    counts = np.bincount(arrivals[arrivals < seconds].astype(int), minlength=seconds)
    print("arrivals per second: formula, sampled")
    for k in range(7):
        print(f"{k}: {poisson_pmf(k, 2):.4f}, {(counts == k).mean():.4f}")


def one_day(rng, bursty):
    """Requests in each second of a day. Both kinds average 2 a second."""
    if bursty:
        rates = rng.choice([1.0, 6.0], size=MINUTES_PER_DAY, p=[0.8, 0.2])
    else:
        rates = np.full(MINUTES_PER_DAY, 2.0)
    return rng.poisson(np.repeat(rates, SECONDS_PER_MINUTE))


def capacity_experiment(rng, repeats=200, target=0.01):
    """Choose a capacity on day 1. Measure the overload on day 2."""
    print("traffic, rule: mean capacity, mean overload, middle 95% of overload")
    for bursty in (False, True):
        results = {"poisson": [], "observed": []}
        for _ in range(repeats):
            day_1, day_2 = one_day(rng, bursty), one_day(rng, bursty)
            chosen = {
                "poisson": stats.poisson.ppf(1 - target, day_1.mean()),
                "observed": np.quantile(day_1, 1 - target, method="inverted_cdf"),
            }
            for rule, capacity in chosen.items():
                results[rule].append((capacity, (day_2 > capacity).mean()))
        for rule, rows in results.items():
            capacity, overload = np.array(rows).T
            low, high = np.percentile(overload, [2.5, 97.5])
            print(f"{'bursty' if bursty else 'steady'}, {rule}: {capacity.mean():.2f}, "
                  f"{overload.mean():.4f}, {low:.4f} to {high:.4f}")


if __name__ == "__main__":
    generator = np.random.default_rng(18)
    check_hand_sums()
    check_against_scipy()
    check_samplers(generator)
    capacity_experiment(generator)
