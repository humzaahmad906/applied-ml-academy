"""Lab for lesson 2.19. It has not been run yet, so check it as you go.

Part 1 checks the sums worked by hand in the lesson. A wrong sum stops the script.
Part 2 fits simple curves to many noisy training sets and asks when averaging
two models helps. It needs NumPy only.

    python code/variance_lab.py
"""
from itertools import product

import numpy as np


def expectation(values, probs):
    return np.sum(values * probs)


def variance(values, probs):
    mean = expectation(values, probs)
    return expectation((values - mean) ** 2, probs)


def covariance(x, y, ddof=0):
    """ddof=0 divides by n, ddof=1 divides by n - 1."""
    return np.sum((x - x.mean()) * (y - y.mean())) / (len(x) - ddof)


def correlation(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    return dx @ dy / np.sqrt((dx @ dx) * (dy @ dy))


def variance_of_average(var_a, var_b, rho):
    cov = rho * np.sqrt(var_a * var_b)
    return (var_a + var_b + 2 * cov) / 4


def check_hand_sums():
    faces, sixth = np.arange(1, 7), np.full(6, 1 / 6)
    assert np.isclose(expectation(faces, sixth), 3.5)
    assert np.isclose(variance(faces, sixth), 35 / 12)
    assert np.isclose(expectation(np.abs(faces - 3.5), sixth), 1.5)

    x, y = np.array([1.0, 2, 3, 4]), np.array([2.0, 4, 5, 9])
    assert np.isclose(covariance(x, y), 2.75)
    assert np.isclose(correlation(x, y), 0.965, atol=5e-4)
    assert np.isclose(covariance(x, y, ddof=1), np.cov(x, y)[0, 1])
    assert np.isclose(correlation(x, y), np.corrcoef(x, y)[0, 1])

    for rho, expected in [(0, 2), (0.5, 3), (1, 4)]:
        assert np.isclose(variance_of_average(4, 4, rho), expected)
    assert np.isclose(variance_of_average(4, 16, 0), 5)

    pairs = np.array(list(product([0, 2], repeat=2)))
    assert np.isclose(pairs.var(axis=1, ddof=0).mean(), 0.5)
    assert np.isclose(pairs.var(axis=1, ddof=1).mean(), 1.0)

    u = np.array([-2.0, -1, 0, 1, 2])
    assert np.isclose(correlation(u, u ** 2), 0)


# ---- part 2: many training sets, two models, one average ----

def true_curve(x):
    return np.sin(2 * np.pi * x)


def predictions(Y, x, x0, degree):
    """Fit one polynomial per row of Y and return its prediction at x0.

    Least squares gives weights = pinv(X) @ y, so the prediction at x0
    is a fixed row of numbers times y.
    """
    X = np.vander(x, degree + 1)
    row = np.vander([x0], degree + 1)[0] @ np.linalg.pinv(X)
    return Y @ row


def predicted_mse(err_a, err_b):
    """Squared error of the average, from bias, variance and correlation."""
    bias = (err_a.mean() + err_b.mean()) / 2
    var = variance_of_average(err_a.var(), err_b.var(), correlation(err_a, err_b))
    return bias ** 2 + var


def mean_and_margin(values):
    return values.mean(), 1.96 * values.std(ddof=1) / np.sqrt(len(values))


def compare(name, err_a, err_b):
    half = len(err_a) // 2
    a1, b1, a2, b2 = err_a[:half], err_b[:half], err_a[half:], err_b[half:]

    # Everything on this side uses the first half of the training sets.
    forecast = predicted_mse(a1, b1)
    best = a2 if np.mean(a1 ** 2) <= np.mean(b1 ** 2) else b2

    # Everything on this side uses the second half.
    average = (a2 + b2) / 2
    seen, seen_margin = mean_and_margin(average ** 2)
    gain, gain_margin = mean_and_margin(best ** 2 - average ** 2)

    print(f"\n{name}")
    print(f"  correlation of errors       {correlation(a1, b1):.3f}")
    print(f"  bias of each model          {a1.mean():.3f}, {b1.mean():.3f}")
    print(f"  variance of each model      {a1.var():.4f}, {b1.var():.4f}")
    print(f"  average, error predicted    {forecast:.4f}")
    print(f"  average, error seen         {seen:.4f} +/- {seen_margin:.4f}")
    print(f"  gain over best single model {gain:.4f} +/- {gain_margin:.4f}")


def main():
    check_hand_sums()
    print("Hand sums agree with the lesson.")

    rng = np.random.default_rng(0)
    x, x0, noise, repeats = np.linspace(0, 1, 20), 0.35, 0.3, 4000
    sets_a = true_curve(x) + rng.normal(0, noise, (repeats, len(x)))
    sets_b = true_curve(x) + rng.normal(0, noise, (repeats, len(x)))

    def errors(Y, degree):
        return predictions(Y, x, x0, degree) - true_curve(x0)

    compare("1. The same model twice (degree 9, same data)",
            errors(sets_a, 9), errors(sets_a, 9))
    compare("2. Two models, same data (degree 5 and degree 9)",
            errors(sets_a, 5), errors(sets_a, 9))
    compare("3. One recipe, separate data (degree 9 twice)",
            errors(sets_a, 9), errors(sets_b, 9))
    compare("4. Too simple, separate data (straight line twice)",
            errors(sets_a, 1), errors(sets_b, 1))


if __name__ == "__main__":
    main()
