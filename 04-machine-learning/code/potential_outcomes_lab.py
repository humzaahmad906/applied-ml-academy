"""Self-chosen treatment against a coin flip, on made-up people. This script has not been run yet."""
from itertools import combinations

import numpy as np
import statsmodels.api as sm

SEED = 0


# ---------- 1. The estimate everybody computes ----------
def difference(y, treated):
    """Mean outcome of the treated minus mean outcome of the others."""
    treated = np.asarray(treated, dtype=bool)
    return y[treated].mean() - y[~treated].mean()


def observe(y0, y1, treated):
    """The one outcome per person that a real data set would hold."""
    return np.where(treated, y1, y0)


def coin_flip(n, rng):
    """Treat exactly half of n people, every choice of half equally likely."""
    treated = np.zeros(n, dtype=bool)
    treated[rng.permutation(n)[: n // 2]] = True
    return treated


# ---------- 2. The four-person example, all six assignments ----------
def all_assignments(y0, y1, n_treated):
    """The estimate from every possible way to treat n_treated people."""
    estimates = []
    for chosen in combinations(range(len(y0)), n_treated):
        treated = np.zeros(len(y0), dtype=bool)
        treated[list(chosen)] = True
        estimates.append(difference(observe(y0, y1, treated), treated))
    return np.array(estimates)


# ---------- 3. A made-up population where both outcomes are known ----------
def make_people(n, rng):
    """Engagement (0 to 1) raises the outcome, and also the size of the effect."""
    engagement = rng.random(n)
    y0 = 2 + 6 * engagement + rng.normal(0, 1, n)
    y1 = y0 + 0.5 + engagement
    return engagement, y0, y1


def choose_for_themselves(engagement, strength, rng):
    """strength 0: a fair coin for everybody. Larger: engaged people opt in more."""
    chance = 1 / (1 + np.exp(-strength * (engagement - 0.5)))
    return rng.random(len(engagement)) < chance


def describe(name, errors):
    low, high = np.percentile(errors, [2.5, 97.5])
    print(f"  {name:<28} mean error {np.mean(errors):+.3f}   middle 95% {low:+.3f} to {high:+.3f}")


def lab_self_selection(rng, n=2000, rounds=500):
    print("\nLab 1. Error of each estimate as self-selection grows")
    for strength in (0, 2, 4, 8):
        chosen_errors, coin_errors, largest_gap = [], [], 0.0
        for _ in range(rounds):
            engagement, y0, y1 = make_people(n, rng)
            truth = (y1 - y0).mean()

            chosen = choose_for_themselves(engagement, strength, rng)
            naive = difference(observe(y0, y1, chosen), chosen)
            effect_on_takers = (y1 - y0)[chosen].mean()
            bias = y0[chosen].mean() - y0[~chosen].mean()
            largest_gap = max(largest_gap, abs(naive - effect_on_takers - bias))

            coin = coin_flip(n, rng)
            chosen_errors.append(naive - truth)
            coin_errors.append(difference(observe(y0, y1, coin), coin) - truth)
        print(f" strength {strength}")
        describe("people choose", chosen_errors)
        describe("coin flip", coin_errors)
        print(f"  largest gap between naive and (effect on takers + bias): {largest_gap:.1e}")


def lab_size(rng, rounds=2000):
    print("\nLab 2. Error of a coin-flip test as it grows")
    for n in (4, 16, 64, 256, 1024):
        errors = []
        for _ in range(rounds):
            _, y0, y1 = make_people(n, rng)
            coin = coin_flip(n, rng)
            errors.append(difference(observe(y0, y1, coin), coin) - (y1 - y0).mean())
        describe(f"{n} people", errors)


def lab_skipping(rng, n=2000, rounds=500):
    print("\nLab 3. People with engagement under 0.4 ignore the offer")
    as_assigned, as_used = [], []
    for _ in range(rounds):
        engagement, y0, y1 = make_people(n, rng)
        would_use = engagement >= 0.4
        offered = coin_flip(n, rng)
        used = offered & would_use
        y = observe(y0, y1, used)
        effect_of_offer = np.where(would_use, y1 - y0, 0).mean()
        effect_on_users = (y1 - y0)[would_use].mean()
        as_assigned.append(difference(y, offered) - effect_of_offer)
        as_used.append(difference(y, used) - effect_on_users)
    describe("offered vs not offered", as_assigned)
    describe("used vs did not use", as_used)


def regression_check(rng):
    """A regression on a 0/1 column gives the difference in means as its slope."""
    _, y0, y1 = make_people(2000, rng)
    coin = coin_flip(2000, rng)
    y = observe(y0, y1, coin)
    slope = sm.OLS(y, sm.add_constant(coin.astype(float))).fit().params[1]
    print("\nOur difference and the regression slope:", difference(y, coin), slope)


if __name__ == "__main__":
    without = np.array([8.0, 7.0, 3.0, 2.0])
    with_treatment = np.array([9.0, 8.0, 4.0, 3.0])
    six = all_assignments(without, with_treatment, 2)
    print("Six assignments:", six, "mean", six.mean(), "spread", six.std())

    generator = np.random.default_rng(SEED)
    regression_check(generator)
    lab_self_selection(generator)
    lab_size(generator)
    lab_skipping(generator)
