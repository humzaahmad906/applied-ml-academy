"""Lesson 2.13: maximum likelihood by grid, by formula and by gradient. Run on 24 December 2026: all checks passed."""
import numpy as np
from scipy import stats

TIMES = np.array([1.0, 2.0, 9.0])


# ---------- 1. Log-likelihoods ----------
def bernoulli_log_likelihood(p, passes, n):
    """Log-chance of one particular order of passes and fails. p must be inside (0, 1)."""
    return passes * np.log(p) + (n - passes) * np.log(1 - p)


def gaussian_log_likelihood(x, mu, sigma):
    return np.sum(-0.5 * np.log(2 * np.pi * sigma**2) - (x - mu) ** 2 / (2 * sigma**2))


def laplace_log_likelihood(x, mu, b):
    return np.sum(-np.log(2 * b) - np.abs(x - mu) / b)


# ---------- 2. Three ways to the top ----------
def grid_best(log_likelihood, candidates):
    """Try every candidate and keep the one with the highest log-likelihood."""
    values = np.array([log_likelihood(c) for c in candidates])
    return candidates[np.argmax(values)]


def sigmoid(s):
    return 1 / (1 + np.exp(-s))


def ascend(passes, n, lr=1.0, steps=200, prior=0):
    """Climb the average log-likelihood in the score s, where p = sigmoid(s).

    prior adds that many imagined passes and the same number of imagined fails.
    """
    passes, n = passes + prior, n + 2 * prior
    s = 0.0
    for _ in range(steps):
        s += lr * (passes / n - sigmoid(s))
    return sigmoid(s)


# ---------- 3. Check the sums in the lesson ----------
def check_hand_sums():
    assert np.isclose(bernoulli_log_likelihood(0.7, 7, 10), -6.109, atol=5e-4)
    assert np.isclose(bernoulli_log_likelihood(0.5, 7, 10), -6.931, atol=5e-4)
    grid = np.linspace(0.01, 0.99, 99)
    assert np.isclose(grid_best(lambda p: bernoulli_log_likelihood(p, 7, 10), grid), 0.7)
    assert np.isclose(ascend(7, 10), 0.7)
    assert np.isclose(ascend(3, 3, steps=2000, prior=1), 0.8)

    centres = np.linspace(0, 10, 1001)
    by_square = grid_best(lambda m: gaussian_log_likelihood(TIMES, m, 1.0), centres)
    by_distance = grid_best(lambda m: laplace_log_likelihood(TIMES, m, 1.0), centres)
    assert np.isclose(by_square, 4.0) and np.isclose(by_distance, 2.0)

    assert np.isclose(gaussian_log_likelihood(TIMES, 4, np.sqrt(38 / 3)), -8.065, atol=5e-4)
    assert np.isclose(laplace_log_likelihood(TIMES, 2, 8 / 3), -8.022, atol=5e-4)
    print("hand sums agree")


def check_with_scipy():
    mu, sigma = stats.norm.fit(TIMES)
    assert np.allclose([mu, sigma**2], [4, 38 / 3])
    centre, b = stats.laplace.fit(TIMES)
    assert np.allclose([centre, b], [2, 8 / 3])
    ours = gaussian_log_likelihood(TIMES, mu, sigma)
    assert np.isclose(ours, stats.norm.logpdf(TIMES, loc=mu, scale=sigma).sum())
    print("scipy agrees")


# ---------- 4. What goes wrong ----------
def show_underflow():
    chances = np.full(1100, 0.5)
    print("product of 1100 halves:", np.prod(chances))
    print("sum of their logs:     ", np.sum(np.log(chances)))


def show_runaway_score():
    print("\nthree passes out of three: p after climbing, without and with a prior")
    for steps in (10, 100, 1000, 10_000):
        print(f"{steps:>6} steps  {ascend(3, 3, steps=steps):.6f}  "
              f"{ascend(3, 3, steps=steps, prior=1):.6f}")


def show_low_variance(rng, repeats=20_000):
    print("\naverage variance estimate when the truth is 1")
    for n in (2, 5, 20, 100):
        x = rng.normal(size=(repeats, n))
        print(f"n={n:>3}  divide by n: {x.var(axis=1).mean():.3f}  "
              f"by n-1: {x.var(axis=1, ddof=1).mean():.3f}  theory for n: {(n - 1) / n:.3f}")


# ---------- 5. Lab: does the right noise story pay? ----------
def draw(name, rng, shape):
    """Return samples and the true mean of the population they come from."""
    if name == "normal":
        return rng.normal(size=shape), 0.0
    if name == "laplace":
        return rng.laplace(size=shape), 0.0
    if name == "outliers":
        spread = np.where(rng.random(shape) < 0.1, 10.0, 1.0)
        return rng.normal(size=shape) * spread, 0.0
    if name == "skewed":
        return rng.exponential(size=shape), 1.0
    raise ValueError(name)


def noise_lab(seed=0, repeats=5000):
    rng = np.random.default_rng(seed)
    print("\nsquared error of the mean and the median as guesses for the true mean")
    print("noise       n     mean   median   median minus mean, with 95% range")
    for name in ("normal", "laplace", "outliers", "skewed"):
        for n in (5, 25, 101):
            x, truth = draw(name, rng, (repeats, n))
            mean_error = (x.mean(axis=1) - truth) ** 2
            median_error = (np.median(x, axis=1) - truth) ** 2
            gap = median_error - mean_error
            half = 1.96 * gap.std(ddof=1) / np.sqrt(repeats)
            print(f"{name:<9} {n:>3}  {mean_error.mean():.4f}   {median_error.mean():.4f}   "
                  f"{gap.mean():+.4f}  ({gap.mean() - half:+.4f} to {gap.mean() + half:+.4f})")


def main():
    check_hand_sums()
    check_with_scipy()
    show_underflow()
    show_runaway_score()
    show_low_variance(np.random.default_rng(1))
    noise_lab()


if __name__ == "__main__":
    main()
