"""Lesson 4.36: Bayesian models.

What was tried: the hand checks, and the whole lab once on its made-up data, on a CPU. The numbers are not
quoted in the lesson. `with_pymc` was not run, because PyMC was not installed.

python code/bayes_lab.py check      # only the sums of the lesson
python code/bayes_lab.py            # checks, then the lab (needs numpy, scipy and scikit-learn)
python code/bayes_lab.py pymc       # the shop model in PyMC 6, on four shops
"""
import sys

import numpy as np
from scipy import stats
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.special import betaln

SEED = 0


# ---------- 1. One rate: the belief stays a Beta ----------
def update(alpha, beta, yes, no):
    return alpha + yes, beta + no


def credible(alpha, beta, mass=0.95):
    tail = (1 - mass) / 2
    return stats.beta(alpha, beta).ppf([tail, 1 - tail])


# ---------- 2. Many groups ----------
def beta_from_spread(mean, spread, n):
    """Match a Beta to equal-sized groups: mean and variance of their observed rates."""
    between = (spread - mean * (1 - mean) / n) / (1 - 1 / n)
    if between <= 0:
        raise ValueError("the rates differ no more than luck explains: pool everything")
    strength = mean * (1 - mean) / between - 1
    return mean * strength, (1 - mean) * strength


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def shop_log_posterior(point, yes, n):
    """point = (log-odds of the mean rate, log of the strength). Each shop's own rate is integrated out."""
    m, log_s = point
    if abs(m) > 20 or abs(log_s) > 20:
        return -np.inf
    s = np.exp(log_s)
    alpha, beta = sigmoid(m) * s, sigmoid(-m) * s
    prior = -0.5 * (m + 1.5) ** 2 - 0.5 * (log_s - 3) ** 2            # Normal(-1.5, 1) and Normal(3, 1)
    return prior + np.sum(betaln(alpha + yes, beta + n - yes) - betaln(alpha, beta))


# ---------- 3. Metropolis, and how to check it ----------
def metropolis(log_density, start, steps, width, rng):
    """Random walk. Returns the visited points and the share of accepted proposals."""
    here = np.atleast_1d(np.asarray(start, float))
    height = log_density(here)
    path, accepted = np.empty((steps, len(here))), 0
    for i in range(steps):
        there = here + rng.normal(0, width, len(here))
        new_height = log_density(there)
        if np.log(1 - rng.random()) < new_height - height:             # 1 - u is never 0
            here, height, accepted = there, new_height, accepted + 1
        path[i] = here                                                 # a refusal counts the old point again
    return path, accepted / steps


def r_hat(chains):
    """chains: (number of chains, steps). The plain version, without splitting or ranks."""
    n = chains.shape[1]
    within = chains.var(axis=1, ddof=1).mean()
    between = chains.mean(axis=1).var(ddof=1)
    return float(np.sqrt(((n - 1) / n * within + between) / within))


def effective_size(chains):
    """Number of independent draws that would be worth as much."""
    m, n = chains.shape
    centred = chains - chains.mean(axis=1, keepdims=True)
    within = chains.var(axis=1, ddof=1).mean()
    total = (n - 1) / n * within + chains.mean(axis=1).var(ddof=1)
    rho_sum = 0.0
    for lag in range(1, n):
        covariance = np.mean(np.sum(centred[:, lag:] * centred[:, :-lag], axis=1) / n)
        rho = 1 - (within - covariance) / total
        if rho <= 0:
            break
        rho_sum += rho
    return float(m * n / (1 + 2 * rho_sum))


# ---------- 4. A belief about a whole curve ----------
def rbf(a, b, length=1.0, height=1.0):
    return height ** 2 * np.exp(-0.5 * ((np.asarray(a)[:, None] - np.asarray(b)[None, :]) / length) ** 2)


def gaussian_process(x, y, x_new, length=1.0, height=1.0, noise=1e-6):
    """Mean and standard deviation of the curve at x_new. `noise` is a variance."""
    K = rbf(x, x, length, height) + noise * np.eye(len(x))
    cross = rbf(x, x_new, length, height)
    factor = cho_factor(K, lower=True)
    mean = cross.T @ cho_solve(factor, np.asarray(y, float))
    part = solve_triangular(factor[0], cross, lower=True)
    return mean, np.sqrt(np.maximum(height ** 2 - np.sum(part ** 2, axis=0), 0))


# ---------- 5. The sums of the lesson ----------
def check():
    a, b = update(2, 8, 3, 2)
    belief = stats.beta(a, b)
    assert (a, b) == (5, 10) and np.isclose(belief.mean(), 1 / 3) and np.isclose(belief.std(), 0.118, atol=5e-4)
    assert np.allclose(credible(5, 10), [0.128, 0.581], atol=5e-4) and np.isclose(belief.sf(0.25), 0.742, atol=5e-4)
    assert np.isclose(belief.expect(lambda p: p ** 2), 0.125)
    assert np.isclose(credible(51, 1)[0], 0.930, atol=5e-4)
    assert np.allclose(beta_from_spread(0.2, 0.012, 20), [7.4, 29.6])
    for yes, n, answer in [(2, 2, 0.241), (0, 5, 0.176), (8, 20, 0.270), (120, 400, 0.292)]:
        assert np.isclose((yes + 7.4) / (n + 37), answer, atol=5e-4)
    chances = [stats.beta(yes + 7.4, n - yes + 29.6).sf(0.35) for yes, n in [(2, 2), (0, 5), (8, 20), (120, 400)]]
    assert np.allclose(chances, [0.0637, 0.0051, 0.0918, 0.0045], atol=1e-4)
    ratio = (0.4 / 0.3) ** 4 * (0.6 / 0.7) ** 9
    assert np.isclose(ratio, 0.789, atol=5e-4)
    assert np.isclose(r_hat(np.array([[1, 2, 3], [5, 6, 7.0]])), 2.94, atol=0.005)
    mean, sd = gaussian_process([0], [2], [1])
    assert np.allclose([mean[0], sd[0] ** 2], [1.213, 0.632], atol=5e-4)
    mean, sd = gaussian_process([0, 2], [2, 0], [1])
    assert np.allclose([mean[0], sd[0] ** 2], [1.068, 0.352], atol=5e-4)

    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF
    x, y, grid = np.array([0, 1, 2.5, 4]), np.array([1, 0, 2, 1.5]), np.linspace(-1, 6, 30)
    library = GaussianProcessRegressor(RBF(1.0), alpha=0.1, optimizer=None).fit(x[:, None], y)
    assert np.allclose(library.predict(grid[:, None], return_std=True), gaussian_process(x, y, grid, noise=0.1))
    print("the sums of the lesson hold")


# ---------- 6. The lab ----------
def part_1():
    print("\nPART 1. Does a 95% credible range hold the truth in 95% of cases? 20 customers a shop")
    rng = np.random.default_rng(SEED)
    truth = rng.beta(7.4, 29.6, 20_000)
    yes = rng.binomial(20, truth)
    priors = {"the right one": (7.4, 29.6), "flat": (1, 1), "sure and wrong": (74, 74)}
    for name, (a, b) in priors.items():
        low, high = stats.beta(a + yes, b + 20 - yes).ppf([[0.025], [0.975]])
        error = np.mean(((a + yes) / (a + b + 20) - truth) ** 2) ** 0.5
        print(f"  prior {name:15s} holds the truth {np.mean((low <= truth) & (truth <= high)):.3f}   "
              f"mean width {np.mean(high - low):.3f}   typical error {error:.4f}")


def four_chains(log_density, starts, steps, width, warm_up=0.5, seed=SEED):
    runs = [metropolis(log_density, s, steps, width, np.random.default_rng([seed, i])) for i, s in enumerate(starts)]
    paths = np.stack([path[int(warm_up * steps):] for path, _ in runs])
    return paths, float(np.mean([share for _, share in runs]))


def part_2():
    print("\nPART 2. Three step widths on a belief we know: Beta(5, 10), mean 0.3333, sd 0.1179")

    def log_density(point):
        p = point[0]
        return 4 * np.log(p) + 9 * np.log(1 - p) if 0 < p < 1 else -np.inf

    for width in (0.003, 0.25, 10):
        paths, share = four_chains(log_density, [0.05, 0.35, 0.65, 0.95], 5000, width)
        draws = paths[:, :, 0]
        print(f"  width {width:<6} accepted {share:.2f}   mean {draws.mean():.4f}   sd {draws.std():.4f}   "
              f"R-hat {r_hat(draws):.3f}   effective size {effective_size(draws):.0f} of {draws.size}")


SHOP_STARTS = [(-3, 1), (-3, 5), (0, 1), (0, 5)]


def part_3(worlds=20, shops=60):
    print(f"\nPART 3. {shops} shops of 2 to 400 customers, {worlds} worlds. Error against the true rates")
    rng = np.random.default_rng(SEED)
    errors, worst_r, least_size = [], 0, np.inf
    for world in range(worlds):
        truth = rng.beta(7.4, 29.6, shops)
        n = np.round(np.exp(rng.uniform(np.log(2), np.log(400), shops))).astype(int)
        yes = rng.binomial(n, truth)
        paths, _ = four_chains(lambda point: shop_log_posterior(point, yes, n), SHOP_STARTS, 12000, 0.35, seed=world)
        for k in range(2):
            worst_r = max(worst_r, r_hat(paths[:, :, k]))
            least_size = min(least_size, effective_size(paths[:, :, k]))
        m, s = paths[:, :, 0].ravel(), np.exp(paths[:, :, 1].ravel())
        partial = np.mean((yes[:, None] + sigmoid(m) * s) / (n[:, None] + s), axis=1)
        small = n < 20
        guesses = {"own rate only": yes / n, "one rate for all": np.full(shops, yes.sum() / n.sum()),
                   "partial": partial}
        errors.append([[np.mean((g - truth)[rows] ** 2) for rows in (small, ~small)] for g in guesses.values()])
    print(f"  sampler: largest R-hat {worst_r:.3f}, smallest effective size {least_size:.0f}")
    errors = np.array(errors)
    for i, name in enumerate(guesses):
        small, large = np.sqrt(errors[:, i].mean(axis=0))
        print(f"  {name:17s} small shops {small:.4f}   large shops {large:.4f}")
    for i, name in [(0, "own rate only"), (1, "one rate for all")]:
        gap = errors[:, 2].mean(axis=1) - errors[:, i].mean(axis=1)
        half = 2.093 * gap.std(ddof=1) / np.sqrt(worlds)               # t for 20 worlds
        print(f"  partial minus {name}: squared error {gap.mean():+.5f} ({gap.mean() - half:+.5f} "
              f"to {gap.mean() + half:+.5f})")


def part_4():
    print("\nPART 4. A curve from few measurements. The next point goes where the belief is widest")

    def world(x):
        return np.sin(x) + 0.3 * x

    grid = np.linspace(0, 10, 201)
    for length in (0.2, 1.5, 20):
        x = np.array([1.0, 2.0])
        for _ in range(6):
            _, sd = gaussian_process(x, world(x), grid, length, 2.0, 1e-4)
            x = np.append(x, grid[np.argmax(sd)])
        mean, sd = gaussian_process(x, world(x), grid, length, 2.0, 1e-4)
        inside = np.mean(np.abs(mean - world(grid)) <= 1.96 * sd + 1e-9)
        error = np.sqrt(np.mean((mean - world(grid)) ** 2))
        print(f"  length {length:<4} asked at {np.round(x[2:], 1).tolist()}   error {error:.3f}   "
              f"truth inside the 95% band {inside:.2f}")


# ---------- 7. The tool at work (not run here) ----------
def with_pymc(yes, n):
    try:
        import arviz as az
        import pymc as pm
    except ImportError:
        raise SystemExit("This part needs PyMC: https://www.pymc.io/projects/docs/en/stable/installation.html")
    with pm.Model():
        mean = pm.Deterministic("mean", pm.math.sigmoid(pm.Normal("m", -1.5, 1)))
        strength = pm.Deterministic("strength", pm.math.exp(pm.Normal("log_s", 3, 1)))
        rate = pm.Beta("rate", alpha=mean * strength, beta=(1 - mean) * strength, shape=len(n))
        pm.Binomial("bought", n=n, p=rate, observed=yes)
        idata = pm.sample(chains=4, random_seed=SEED)
    print(az.summary(idata, var_names=["mean", "strength", "rate"], ci_prob=0.95))
    return idata


if __name__ == "__main__":
    if sys.argv[1:] == ["pymc"]:
        with_pymc(np.array([2, 0, 8, 120]), np.array([2, 5, 20, 400]))
    else:
        check()
        if sys.argv[1:] != ["check"]:
            part_1()
            part_2()
            part_3()
            part_4()
