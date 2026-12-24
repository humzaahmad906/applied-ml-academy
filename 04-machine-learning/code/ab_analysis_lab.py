"""Lesson 4.29: read an A/B test. Written for the lesson, not run yet.

Builds the range for two rates, the Welch range for two means and CUPED from
scratch, checks them against SciPy and statsmodels, then repeats many simulated
tests with a known effect to see how often each range contains the truth.

    python code/ab_analysis_lab.py
    python code/ab_analysis_lab.py --rounds 4000 --people 1000
"""
import argparse
import math

import numpy as np
from scipy import stats
from statsmodels.stats.proportion import confint_proportions_2indep, proportions_ztest

Z95 = 1.959964


def diff_in_rates(x_a, n_a, x_b, n_b):
    """B minus A with a 95% range. x is the number of successes, n of people."""
    p_a, p_b = x_a / n_a, x_b / n_b
    se = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    diff = p_b - p_a
    return diff, diff - Z95 * se, diff + Z95 * se


def rates_pvalue(x_a, n_a, x_b, n_b):
    """Two-sided p-value. The standard error is pooled: it assumes equal rates."""
    pooled = (x_a + x_b) / (n_a + n_b)
    se = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (x_b / n_b - x_a / n_a) / se
    return float(2 * stats.norm.sf(abs(z)))


def diff_in_means(a, b):
    """B minus A with a 95% Welch range. One value per person."""
    v_a, v_b = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    se = math.sqrt(v_a + v_b)
    df = (v_a + v_b) ** 2 / (v_a**2 / (len(a) - 1) + v_b**2 / (len(b) - 1))
    half = float(stats.t.ppf(0.975, df)) * se
    diff = float(np.mean(b) - np.mean(a))
    return diff, diff - half, diff + half


def cuped(y, x):
    """Remove the part of y that x predicts. x must come from before the test.

    Pass both arms together, so that both get the same theta and the same mean.
    """
    centred = x - np.mean(x)
    theta = np.sum(centred * (y - np.mean(y))) / np.sum(centred**2)
    return y - theta * centred


def make_test(rng, n, effect, r, leak=0.0):
    """n people per arm. The outcome has SD 8 and correlation r with x."""
    treated = np.repeat([0, 1], n)
    x = rng.normal(20, 8, 2 * n)
    noise = rng.normal(0, 8, 2 * n)
    y = 20 + r * (x - 20) + math.sqrt(1 - r**2) * noise + effect * treated
    return treated, x + leak * treated, y


def summarise(ranges, truth):
    """Mean estimate, coverage and mean width of many (estimate, low, high)."""
    est, low, high = np.array(ranges).T
    covered = np.mean((low <= truth) & (truth <= high))
    return est.mean(), covered, np.mean(high - low)


def show(name, ranges, truth):
    mean, covered, width = summarise(ranges, truth)
    print(f"{name:<34}{mean:>10.3f}{covered:>10.3f}{width:>10.3f}")


def check_against_libraries(rng):
    print("ours, then the library, on the same input")
    print("rates range", diff_in_rates(500, 5000, 540, 5000)[1:])
    print("  statsmodels", confint_proportions_2indep(540, 5000, 500, 5000, method="wald"))
    print("rates p-value", rates_pvalue(500, 5000, 540, 5000))
    print("  statsmodels", proportions_ztest([540, 500], [5000, 5000])[1])
    a, b = rng.normal(20, 8, 300), rng.normal(21, 12, 200)
    print("means range", diff_in_means(a, b)[1:])
    result = stats.ttest_ind(b, a, equal_var=False)
    print("  SciPy", tuple(result.confidence_interval(0.95)))


def coverage_lab(rng, rounds, n, effect):
    print(f"\n{rounds} tests, {n} people per arm, true effect {effect}")
    print(f"{'method':<34}{'estimate':>10}{'coverage':>10}{'width':>10}")
    for r in (0.3, 0.8):
        raw, adjusted = [], []
        for _ in range(rounds):
            treated, x, y = make_test(rng, n, effect, r)
            raw.append(diff_in_means(y[treated == 0], y[treated == 1]))
            y2 = cuped(y, x)
            adjusted.append(diff_in_means(y2[treated == 0], y2[treated == 1]))
        show(f"raw outcome, r = {r}", raw, effect)
        show(f"CUPED, r = {r}", adjusted, effect)
    broken = []
    for _ in range(rounds):
        treated, x, y = make_test(rng, n, effect, 0.8, leak=effect)
        y2 = cuped(y, x)
        broken.append(diff_in_means(y2[treated == 0], y2[treated == 1]))
    show("CUPED, x changed by treatment", broken, effect)


def heavy_tail_lab(rng, rounds):
    """Both arms come from the same skewed distribution, so the truth is 0."""
    print("\nheavy tails, true difference 0")
    print(f"{'people in A and B':<34}{'estimate':>10}{'coverage':>10}{'width':>10}")
    for n_a, n_b in ((500, 500), (900, 100), (45000, 5000)):
        ranges = [
            diff_in_means(rng.lognormal(0, 2, n_a), rng.lognormal(0, 2, n_b))
            for _ in range(rounds)
        ]
        show(f"{n_a} and {n_b}", ranges, 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=2000)
    parser.add_argument("--people", type=int, default=1000, help="per arm")
    parser.add_argument("--effect", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    check_against_libraries(rng)
    coverage_lab(rng, args.rounds, args.people, args.effect)
    heavy_tail_lab(rng, args.rounds)


if __name__ == "__main__":
    main()
