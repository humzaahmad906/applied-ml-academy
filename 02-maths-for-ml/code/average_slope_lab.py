"""The slope of an average over random draws, found in three ways. Run once on a CPU, in seconds.

Lesson 2.29. Needs numpy.
python code/average_slope_lab.py          # hand sums first, then the three parts of the lab
python code/average_slope_lab.py check    # only the hand sums
"""
import sys

import numpy as np

M, S, AIM = 1.0, 1.0, 3.0
EXACT = 2 * (M - AIM)                                 # slope of (m - 3)^2 + s^2 for m


def f(x):
    return (x - AIM) ** 2


def df(x):
    return 2 * (x - AIM)


# --- three ways to a slope for m, where x = m + s z ----------------------------------
# Each returns one value per draw. Their mean is the estimate.

def nudge(f, m, s, z_plus, z_minus, h):
    return (f(m + h + s * z_plus) - f(m - h + s * z_minus)) / (2 * h)


def pathwise(df, m, s, z):
    return df(m + s * z)


def score(f, m, s, z, baseline=0.0):
    return (f(m + s * z) - baseline) * z / s          # (x - m) / s^2 is z / s


def spread_of(estimator, repeats, n, rng):
    """How much the mean of n draws differs from one repeat to the next."""
    return np.std([np.mean(estimator(rng, n)) for _ in range(repeats)], ddof=1)


ESTIMATORS = {
    "nudge, fresh noise": lambda rng, n: nudge(f, M, S, rng.standard_normal(n), rng.standard_normal(n), 0.01),
    "nudge, same noise": lambda rng, n: nudge(f, M, S, *[rng.standard_normal(n)] * 2, 0.01),
    "way A": lambda rng, n: pathwise(df, M, S, rng.standard_normal(n)),
    "way B": lambda rng, n: score(f, M, S, rng.standard_normal(n)),
    "way B, minus 5": lambda rng, n: score(f, M, S, rng.standard_normal(n), 5.0),
    "way B, minus 7": lambda rng, n: score(f, M, S, rng.standard_normal(n), 7.0),
}


# --- the sums from the text -----------------------------------------------------------

def normal_mean(coefficients):
    """Exact E[c0 + c1 z + c2 z^2 + ...] for standard normal z: moments 1, 0, 1, 0, 3, 0, 15."""
    moments = [1, 0, 1, 0, 3, 0, 15]
    return sum(c * k for c, k in zip(coefficients, moments, strict=False))


def normal_variance(coefficients):
    return normal_mean(np.convolve(coefficients, coefficients)) - normal_mean(coefficients) ** 2


def check():
    # polynomials in z at m = 1, s = 1: f = (z - 2)^2 = 4 - 4z + z^2
    cost = [4, -4, 1]
    assert normal_mean(cost) == 5 and normal_variance(cost) == 18
    assert np.isclose(np.sqrt(2 * 18 / 100) / 0.02, 30)
    assert normal_mean([-4, 2]) == EXACT and normal_variance([-4, 2]) == 4          # way A
    for baseline, variance in ((0, 87), (5, 42), (7, 38)):                          # way B
        g = [0, 4 - baseline, -4, 1]
        assert normal_mean(g) == EXACT and normal_variance(g) == variance
    assert np.allclose(np.sqrt(np.array([4, 87, 42]) / 100), [0.2, 0.933, 0.648], atol=1e-3)
    assert normal_mean(np.convolve([0, 0, 1], cost)) == 7                           # E[z^2 f], the best constant

    # noise that is only +1 or -1
    two = np.array([1.0, -1.0])
    assert np.allclose(pathwise(df, M, S, two), [-2, -6])
    assert np.allclose(df(M + S * two) * two, [-2, 6])
    assert np.allclose(score(f, M, S, two), [1, -9])

    # the log of an average, and a tangent at 2.5
    assert np.isclose(np.log(2.5), 0.916, atol=1e-3) and np.isclose(np.log([1, 4]).mean(), 0.693, atol=1e-3)
    for x in (1, 4):
        assert np.log(x) < np.log(2.5) + (x - 2.5) / 2.5

    # batches of two from {1, 4}: averages 1, 2.5, 2.5, 4
    assert np.isclose(np.log([1, 2.5, 2.5, 4]).mean(), 0.805, atol=1e-3)

    # exercises
    assert pathwise(lambda x: 2 * x, 2, 1, 1.0) == 6 and score(lambda x: x**2, 2, 1, 1.0) == 9
    p = 0.3
    assert np.isclose(p * 5 / p - (1 - p) * 2 / (1 - p), 3)
    assert np.isclose(100 * 87 / 4, 2175)

    # each way against the exact slope, within four standard errors
    rng = np.random.default_rng(0)
    for name, estimator in ESTIMATORS.items():
        draws = estimator(rng, 100_000)
        assert abs(draws.mean() - EXACT) < 4 * draws.std() / np.sqrt(len(draws)), name
    print("The sums of the lesson agree with the code.")


# --- the lab ----------------------------------------------------------------------------

def noise_lab(rng):
    print("\n(a) Spread of the estimate over 1,000 repeats. The slope itself is -4")
    print(f"{'':22}" + "".join(f"{'n = ' + str(n):>12}" for n in (10, 100, 1000)))
    for name, estimator in ESTIMATORS.items():
        print(f"  {name:20}" + "".join(f"{spread_of(estimator, 1000, n, rng):12.3f}" for n in (10, 100, 1000)))


def dimensions_lab(rng):
    print("\n(b) f adds up (x_j - 3)^2 over d entries. Spread of the slope for entry 1, from 100 draws")
    print("       d       way A       way B   way B minus the average of f")
    for d in (1, 10, 100):
        def x_and_z(n, d=d):
            z = rng.standard_normal((n, d))
            return M + S * z, z
        average = d * ((M - AIM) ** 2 + S**2)

        def way_a(_, n):
            return df(x_and_z(n)[0][:, 0])

        def way_b(_, n, baseline=0.0):
            x, z = x_and_z(n)
            return (f(x).sum(axis=1) - baseline) * z[:, 0] / S

        centred = lambda _, n: way_b(_, n, average)
        print(f"  {d:6d}" + "".join(f"{spread_of(way, 1000, 100, rng):12.3f}" for way in (way_a, way_b, centred)))


def traps_lab(rng):
    def line(name, exact, a, b):
        cells = [f"{v.mean():8.3f} ({v.std() / np.sqrt(len(v)):.3f})" for v in (a, b)]
        print(f"  {name:28}{exact:8.3f}   {cells[0]}   {cells[1]}")

    n = 100_000
    print("\n(c) Mean of 100,000 draws (standard error)")
    print(f"  {'case':28}{'exact':>8}   {'way A':>16}   {'way B':>16}")
    z = rng.standard_normal(n)
    height = np.exp(-(AIM - M) ** 2 / 2) / np.sqrt(2 * np.pi)      # density of x at the edge 3
    line("step: did it land above 3?", height,
         pathwise(np.zeros_like, M, S, z), score(lambda x: (x > AIM) * 1.0, M, S, z))
    theta, u = 2.0, rng.random(n)
    line("uniform from 0 to theta = 2", 0.5, u, theta * u * (-1 / theta))


if __name__ == "__main__":
    check()
    if sys.argv[1:] != ["check"]:
        rng = np.random.default_rng(1)
        noise_lab(rng)
        dimensions_lab(rng)
        traps_lab(rng)
