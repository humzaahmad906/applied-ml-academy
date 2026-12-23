"""Lab for lesson 2.20. It has not been run yet, so check it as you go.

Part 1 checks the sums worked by hand in the lesson. A wrong sum stops the script.
Part 2 draws many samples from four populations and looks at their means.
Part 3 draws rows in groups and compares two standard errors. NumPy only.

    python code/sampling_lab.py
"""
import numpy as np

REPEATS = 5000


def standard_error(sd, n):
    return sd / np.sqrt(n)


def effective_size(n, group_size, rho):
    """How many independent rows are n rows in equal groups worth?"""
    return n / (1 + (group_size - 1) * rho)


def group_standard_error(values, groups):
    """Standard error of the mean of the group means (equal group sizes)."""
    means = np.array([values[groups == g].mean() for g in np.unique(groups)])
    return means.std(ddof=1) / np.sqrt(len(means))


def skewness(x):
    z = (x - x.mean()) / x.std()
    return np.mean(z ** 3)


def check_hand_sums():
    sd = np.sqrt(0.8 * 0.2)
    for n, expected in [(100, 0.04), (400, 0.02), (10_000, 0.004)]:
        assert np.isclose(standard_error(sd, n), expected)

    # Two examples at p = 0.8: the mean is 0, 0.5 or 1.
    means, probs = np.array([0, 0.5, 1]), np.array([0.04, 0.32, 0.64])
    assert np.isclose(means @ probs, 0.8)
    assert np.isclose((means - 0.8) ** 2 @ probs, 0.16 / 2)

    assert np.isclose(0.99 ** 30, 0.740, atol=5e-4)
    rare_skew = (1 - 2 * 0.01) / np.sqrt(0.01 * 0.99)
    assert np.isclose(rare_skew, 9.85, atol=5e-3)
    assert np.isclose(rare_skew / np.sqrt(30), 1.80, atol=5e-3)

    assert np.isclose(effective_size(1000, 10, 0.5), 181.8, atol=0.05)

    passed = np.array([1] * 10 + [1, 0, 0, 0, 0] * 2)
    people = np.repeat(np.arange(4), 5)
    assert np.isclose(passed.mean(), 0.6)
    assert np.isclose(group_standard_error(passed, people), 0.231, atol=5e-4)


def populations(rng):
    """name -> (sampler, true mean, true sd, skewness of one value)"""
    p = 0.01
    rare_sd = np.sqrt(p * (1 - p))
    return {
        "flat (uniform 0 to 1)":
            (lambda size: rng.random(size), 0.5, np.sqrt(1 / 12), 0.0),
        "skewed (exponential)":
            (lambda size: rng.exponential(1.0, size), 1.0, 1.0, 2.0),
        "rare event (1 in 100)":
            (lambda size: rng.random(size) < p, p, rare_sd, (1 - 2 * p) / rare_sd),
    }


def sample_means_lab(rng):
    for name, (draw, mean, sd, skew) in populations(rng).items():
        print(f"\n{name}")
        print("     n   sd of means  sd/sqrt(n)   skew  skew/sqrt(n)  within 1.96 SE")
        for n in (1, 10, 30, 100, 1000):
            means = draw((REPEATS, n)).mean(axis=1)
            se = standard_error(sd, n)
            inside = np.mean(np.abs(means - mean) <= 1.96 * se)
            print(f"{n:6d}   {means.std():11.4f}  {se:10.4f}  {skewness(means):5.2f}"
                  f"  {skew / np.sqrt(n):12.2f}  {inside:14.3f}")

    print("\nCauchy: width of the middle half of the sample means")
    for n in (1, 10, 30, 100, 1000):
        means = rng.standard_cauchy((REPEATS, n)).mean(axis=1)
        low, high = np.percentile(means, [25, 75])
        print(f"{n:6d}   {high - low:.3f}")


def groups_lab(rng):
    """100 people with 10 photos each. Correlation inside a person is 0.5.

    Each person gets their own pass rate from Beta(0.8, 0.2). Its mean is 0.8,
    and two photos of one person have correlation 1 / (0.8 + 0.2 + 1) = 0.5.
    """
    people, photos = 100, 10
    rates = rng.beta(0.8, 0.2, (REPEATS, people, 1))
    passed = rng.random((REPEATS, people, photos)) < rates

    score = passed.mean(axis=(1, 2))
    row_se = np.sqrt(score * (1 - score) / (people * photos))
    person_means = passed.mean(axis=2)
    group_se = person_means.std(axis=1, ddof=1) / np.sqrt(people)

    print("\n1,000 photos of 100 people, true rate 0.8")
    print(f"  real spread of the score       {score.std():.4f}")
    print(f"  formula with the real size     "
          f"{standard_error(0.4, effective_size(1000, photos, 0.5)):.4f}")
    for name, se in [("rows", row_se), ("people", group_se)]:
        inside = np.mean(np.abs(score - 0.8) <= 1.96 * se)
        print(f"  counting {name:7s} average SE {se.mean():.4f},"
              f" range holds the truth {inside:.3f} of the time")


def main():
    check_hand_sums()
    print("Hand sums agree with the lesson.")
    rng = np.random.default_rng(0)
    sample_means_lab(rng)
    groups_lab(rng)


if __name__ == "__main__":
    main()
