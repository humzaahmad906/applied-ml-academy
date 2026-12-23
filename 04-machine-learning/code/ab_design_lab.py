"""Plan an A/B test, then check the plan on simulated tests. This script has not been run yet."""
import hashlib
import math

import numpy as np
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import power_proportions_2indep, proportion_effectsize

SEED = 0
RUNS = 10_000


# ---------- 1. Planning ----------
def sample_size(p_a, p_b, alpha=0.05, power=0.8):
    """People PER ARM to tell rate p_a from rate p_b, two-sided, equal arms."""
    if p_a == p_b:
        raise ValueError("p_a and p_b must differ: no test can find an effect of zero")
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    variance = p_a * (1 - p_a) + p_b * (1 - p_b)
    return math.ceil((z_alpha + z_power) ** 2 * variance / (p_b - p_a) ** 2)


def power_of(p_a, p_b, n, alpha=0.05):
    """Chance of a significant result with n people per arm."""
    se = math.sqrt((p_a * (1 - p_a) + p_b * (1 - p_b)) / n)
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    shift = (p_b - p_a) / se
    return float(stats.norm.cdf(shift - z_alpha) + stats.norm.cdf(-shift - z_alpha))


def smallest_lift(p_a, n, alpha=0.05, power=0.8):
    """Smallest rise above p_a that n people per arm can find, by halving the search range."""
    low, high = 0.0, 1 - p_a
    for _ in range(60):
        middle = (low + high) / 2
        if power_of(p_a, p_a + middle, n, alpha) < power:
            low = middle
        else:
            high = middle
    return high


def assign(unit_id, experiment, share_b=0.5):
    """The same unit in the same experiment always gets the same arm."""
    digest = hashlib.sha256(f"{experiment}:{unit_id}".encode()).hexdigest()
    position = int(digest[:12], 16) / 16**12       # a number from 0 up to 1
    return "B" if position < share_b else "A"


# ---------- 2. Simulated tests ----------
def simulate(p_a, p_b, n, rng, runs=RUNS):
    """Differences (B minus A) and whether each simulated test was significant at 5%."""
    rate_a = rng.binomial(n, p_a, runs) / n
    rate_b = rng.binomial(n, p_b, runs) / n
    se = np.sqrt((rate_a * (1 - rate_a) + rate_b * (1 - rate_b)) / n)
    diff = rate_b - rate_a
    return diff, np.abs(diff) > 1.96 * se


def share_with_noise(hits):
    share = hits.mean()
    return f"{share:.3f} +/- {1.96 * math.sqrt(share * (1 - share) / len(hits)):.3f}"


def simulate_teams(p, rho, team_size, teams, rng, runs=2000):
    """No real effect, but people in one team resemble each other. Two ways to analyse it."""
    total = 1 / rho - 1                            # beta(a, b) with a + b = total gives this rho
    shape = (runs, teams)
    rates_a = rng.binomial(team_size, rng.beta(p * total, (1 - p) * total, shape)) / team_size
    rates_b = rng.binomial(team_size, rng.beta(p * total, (1 - p) * total, shape)) / team_size

    people = teams * team_size
    mean_a, mean_b = rates_a.mean(axis=1), rates_b.mean(axis=1)
    se = np.sqrt((mean_a * (1 - mean_a) + mean_b * (1 - mean_b)) / people)
    as_people = np.abs(mean_b - mean_a) > 1.96 * se
    as_teams = stats.ttest_ind(rates_b, rates_a, axis=1, equal_var=False).pvalue < 0.05
    return as_people, as_teams


if __name__ == "__main__":
    p_a, p_b = 0.10, 0.11
    planned = sample_size(p_a, p_b)
    short = 5_000                                  # what two weeks of traffic would give

    print("People per arm, by hand formula:", planned)
    effect = proportion_effectsize(p_b, p_a)
    print("People per arm, statsmodels:", NormalIndPower().solve_power(
        effect_size=effect, alpha=0.05, power=0.8, ratio=1.0, alternative="two-sided"))
    print("Power of the short test, ours:", power_of(p_a, p_b, short))
    print("Power of the short test, statsmodels:", power_proportions_2indep(
        p_b - p_a, p_a, short, return_results=False))
    print("Smallest lift the short test can find:", smallest_lift(p_a, short))

    rng = np.random.default_rng(SEED)
    print("\nLab 1. No effect: share of false alarms")
    for n in (short, planned):
        _, hit = simulate(p_a, p_a, n, rng)
        print(f"  {n} per arm: {share_with_noise(hit)}")

    print("\nLab 2. A real lift of 1 point: share of tests that find it")
    for n in (short, planned):
        diff, hit = simulate(p_a, p_b, n, rng)
        print(f"  {n} per arm: {share_with_noise(hit)}"
              f"   mean lift, all tests {100 * diff.mean():.2f} points"
              f"   mean lift, significant tests only {100 * diff[hit].mean():.2f} points")

    print("\nLab 3. No effect, whole teams assigned: share of false alarms")
    for rho in (0.001, 0.05, 0.2):
        as_people, as_teams = simulate_teams(p_a, rho, team_size=20, teams=200, rng=rng)
        print(f"  rho {rho}: counted as people {share_with_noise(as_people)}"
              f"   counted as teams {share_with_noise(as_teams)}")
