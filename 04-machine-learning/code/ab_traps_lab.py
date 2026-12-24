"""Lesson 4.30: how A/B tests go wrong. Written for the lesson, not run yet.

Three simulations: looking at a test many times, testing many numbers at once,
and losing people from one group. In each one we choose the truth ourselves.

    python code/ab_traps_lab.py
    python code/ab_traps_lab.py --rounds 50000
"""
import argparse
import math

import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests

from ab_analysis_lab import diff_in_rates

# Limits that keep 5% over five equally spaced looks. Section 2 of the lesson.
POCOCK_5 = np.full(5, 2.413)
OBRIEN_FLEMING_5 = 2.040 / np.sqrt(np.arange(1, 6) / 5)


def srm_pvalue(counts, shares):
    """Chi-square check of the split. shares are the planned ones, adding to 1."""
    counts = np.asarray(counts, dtype=float)
    expected = counts.sum() * np.asarray(shares, dtype=float)
    chi2 = np.sum((counts - expected) ** 2 / expected)
    return float(stats.chi2.sf(chi2, len(counts) - 1))


def bh_keep(pvalues, q=0.05):
    """Benjamini-Hochberg: keep every p-value up to the last one under its limit."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    under = p[order] <= q * np.arange(1, len(p) + 1) / len(p)
    keep = np.zeros(len(p), dtype=bool)
    if under.any():
        keep[order[: np.flatnonzero(under)[-1] + 1]] = True
    return keep


def exact_false_alarm(limits):
    """Chance that |z| passes its limit at any look, when there is no effect."""
    limits = np.asarray(limits, dtype=float)
    looks = np.arange(1, len(limits) + 1)
    corr = np.sqrt(np.minimum.outer(looks, looks) / np.maximum.outer(looks, looks))
    normal = stats.multivariate_normal(np.zeros(len(limits)), corr)
    return float(1 - normal.cdf(limits, lower_limit=-limits))


def simulate_looks(rng, rounds, looks, final_z=0.0):
    """z-scores at each look, one row per test. final_z is the mean z at the end.

    Each block of new people adds one normal number. This is a shortcut for
    generating the people one by one, and holds when the blocks are large.
    """
    blocks = rng.normal(final_z / math.sqrt(looks), 1, (rounds, looks))
    return np.cumsum(blocks, axis=1) / np.sqrt(np.arange(1, looks + 1))


def stop_at_limit(z, limits):
    """For each test: did it pass a limit, and at which look did it stop?"""
    passed = np.abs(z) >= limits
    won = passed.any(axis=1)
    stop = np.where(won, passed.argmax(axis=1), z.shape[1] - 1)
    return won, stop


def peeking_lab(rng, rounds):
    planned_z = stats.norm.ppf(0.975) + stats.norm.ppf(0.8)  # 80% power, one look
    rows = []
    for looks in (1, 5, 20):
        rows.append((f"{looks} looks, always 1.96", np.full(looks, 1.960)))
        limit = stats.norm.ppf(1 - 0.05 / looks / 2)
        rows.append((f"{looks} looks, Bonferroni", np.full(looks, limit)))
    rows.append(("5 looks, Pocock", POCOCK_5))
    rows.append(("5 looks, O'Brien-Fleming", OBRIEN_FLEMING_5))

    print("PEEKING")
    print("alarms: wins with no effect. found: wins with the planned effect.")
    print("people: average share of the planned people used, with the effect.")
    print("claimed: average estimate among the wins, divided by the true effect.")
    print(f"{'rule':<28}{'alarms':>9}{'found':>9}{'people':>9}{'claimed':>9}")
    for name, limits in rows:
        looks = len(limits)
        alarms, _ = stop_at_limit(simulate_looks(rng, rounds, looks), limits)
        z = simulate_looks(rng, rounds, looks, planned_z)
        won, stop = stop_at_limit(z, limits)
        share = (stop + 1) / looks
        z_stop = z[np.arange(rounds), stop]
        claimed = z_stop / np.sqrt(share) / planned_z
        print(f"{name:<28}{alarms.mean():>9.3f}{won.mean():>9.3f}"
              f"{share.mean():>9.3f}{claimed[won].mean():>9.3f}")


def many_metrics_lab(rng, rounds, metrics=20, real=4, real_z=3.0):
    """Some metrics truly moved, the others did not. Metrics are independent."""
    moved = np.arange(metrics) < real
    rules = {
        "p < 0.05": lambda p: p < 0.05,
        "Bonferroni": lambda p: p < 0.05 / metrics,
        "Benjamini-Hochberg": bh_keep,
    }
    totals = {name: np.zeros(3) for name in rules}
    for _ in range(rounds):
        p = 2 * stats.norm.sf(np.abs(rng.normal(real_z * moved, 1)))
        for name, rule in rules.items():
            keep = rule(p)
            false = np.sum(keep & ~moved)
            totals[name] += (false > 0, false / max(keep.sum(), 1), keep[moved].mean())

    print(f"\nMANY METRICS: {metrics} of them, {real} truly moved")
    print(f"{'rule':<28}{'any false':>11}{'false share':>13}{'found':>9}")
    for name, total in totals.items():
        any_false, false_share, found = total / rounds
        print(f"{name:<28}{any_false:>11.3f}{false_share:>13.3f}{found:>9.3f}")


def missing_people_lab(rng, rounds, n=50_000, rate=0.10):
    """No true effect, but B loses some of the people who did not buy."""
    print("\nMISSING PEOPLE: no true effect")
    print(f"{'non-buyers lost in B':<28}{'fake wins':>11}{'SRM found':>11}")
    for lost in (0.0, 0.01, 0.02, 0.05):
        wins = alarms = 0
        for _ in range(rounds):
            x_a, x_b = rng.binomial(n, rate, 2)
            n_b = x_b + rng.binomial(n - x_b, 1 - lost)
            wins += diff_in_rates(x_a, n, x_b, n_b)[1] > 0
            alarms += srm_pvalue([n, n_b], [0.5, 0.5]) < 0.001
        print(f"{lost:<28}{wins / rounds:>11.3f}{alarms / rounds:>11.3f}")


def check_against_libraries():
    print("ours, then the library, on the same input")
    print("split", srm_pvalue([51200, 48800], [0.5, 0.5]))
    print("  SciPy", stats.chisquare([51200, 48800], [50000, 50000]).pvalue)
    p = [0.001, 0.008, 0.02, 0.04, 0.06, 0.3]
    print("keep", bh_keep(p))
    print("  statsmodels", multipletests(p, alpha=0.05, method="fdr_bh")[0])
    print("exact false alarms, five looks")
    for name, limits in (("always 1.96", np.full(5, 1.960)), ("Pocock", POCOCK_5),
                         ("O'Brien-Fleming", OBRIEN_FLEMING_5)):
        print(f"  {name}: {exact_false_alarm(limits):.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    check_against_libraries()
    print()
    peeking_lab(rng, args.rounds)
    many_metrics_lab(rng, min(args.rounds, 5000))
    missing_people_lab(rng, min(args.rounds, 5000))


if __name__ == "__main__":
    main()
