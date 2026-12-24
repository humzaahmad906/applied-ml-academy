"""Lab for lesson 2.18, Least squares. Run once on a CPU without errors.

Usage: python code/least_squares_lab.py
Needs: numpy
"""

import numpy as np


def line_columns(x):
    """A column of ones and a column with x, so that X @ [a, b] = a + b * x."""
    x = np.asarray(x, dtype=float)
    return np.column_stack([np.ones(len(x)), x])


def fit_normal(X, y):
    """Solve X^T X w = X^T y. Needs independent columns."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def gram_schmidt(X):
    """Split X into Q, with perpendicular columns of length 1, and a triangle R."""
    X = np.asarray(X, dtype=float)
    k = X.shape[1]
    Q, R = X.copy(), np.zeros((k, k))
    for j in range(k):
        R[j, j] = np.linalg.norm(Q[:, j])
        Q[:, j] /= R[j, j]
        for later in range(j + 1, k):               # clean the columns still to come
            R[j, later] = Q[:, j] @ Q[:, later]
            Q[:, later] -= R[j, later] * Q[:, j]
    return Q, R


def fit_qr(X, y):
    """Solve R w = Q^T y from the last row up."""
    Q, R = gram_schmidt(X)
    target = Q.T @ y
    w = np.zeros(len(target))
    for i in reversed(range(len(w))):
        w[i] = (target[i] - R[i, i + 1:] @ w[i + 1:]) / R[i, i]
    return w


def check_hand_sums():
    X, y = line_columns([0, 1, 2]), np.array([1.0, 2.0, 4.0])
    assert np.allclose(X.T @ X, [[3, 3], [3, 5]])
    assert np.allclose(X.T @ y, [7, 10])

    w = fit_normal(X, y)
    left = y - X @ w
    assert np.allclose(w, [5 / 6, 3 / 2])
    assert np.allclose(left, [1 / 6, -1 / 3, 1 / 6])
    assert np.allclose(X.T @ left, 0)
    assert np.isclose(left @ left, 1 / 6)

    Q, R = gram_schmidt(X)
    assert np.allclose(Q @ R, X)
    assert np.allclose(R, [[3 ** 0.5, 3 ** 0.5], [0, 2 ** 0.5]])
    assert np.allclose(Q.T @ y, [7 / 3 ** 0.5, 3 / 2 ** 0.5])
    assert np.allclose(fit_qr(X, y), w)
    assert np.allclose(np.linalg.lstsq(X, y)[0], w)

    wild = np.array([1.0, 2.0, 10.0])
    assert np.allclose(fit_normal(X, wild), [-1 / 6, 9 / 2])
    assert np.allclose(wild - X @ fit_normal(X, wild), [7 / 6, -7 / 3, 7 / 6])

    twice = np.column_stack([X, X.sum(axis=1)])     # third column = first + second
    assert np.allclose(np.linalg.lstsq(twice, y)[0], [1 / 18, 13 / 18, 7 / 9])

    e = 1e-8
    thin = np.array([[1.0, 1.0], [e, 0.0], [0.0, e]])
    assert np.linalg.matrix_rank(thin) == 2
    assert np.array_equal(thin.T @ thin, np.ones((2, 2)))   # e squared has vanished
    print("hand sums agree")


def powers(x, degree):
    """Columns 1, x, x^2, ... up to x^degree."""
    return np.column_stack([x ** p for p in range(degree + 1)])


def weight_error(fit, X, true_w):
    """Relative error of the fitted weights, when y is computed from true_w."""
    try:
        w = fit(X, X @ true_w)
    except np.linalg.LinAlgError:                   # the solver met an exact zero pivot
        return np.inf
    return np.linalg.norm(w - true_w) / np.linalg.norm(true_w)


def polynomial_experiment(low, high, rows=50, repeats=20, seed=0):
    """There is no noise, so every error here comes from the arithmetic."""
    rng = np.random.default_rng(seed)
    x = np.linspace(low, high, rows)
    methods = {"normal": fit_normal,
               "lstsq": lambda X, y: np.linalg.lstsq(X, y)[0]}
    print(f"\nx from {low} to {high}. Each method: middle error [smallest, largest]")
    print(f"{'power':>5} {'cond X':>9} {'cond XtX':>9}" + "".join(f"{m:>32}" for m in methods))
    for degree in [1, 2, 4, 6, 8, 10, 12, 14]:
        X = powers(x, degree)
        planted = rng.normal(size=(repeats, degree + 1))
        line = f"{degree:5d} {np.linalg.cond(X):9.1e} {np.linalg.cond(X.T @ X):9.1e}"
        for fit in methods.values():
            errors = [weight_error(fit, X, w) for w in planted]
            line += f"{np.median(errors):12.1e} [{min(errors):.1e}, {max(errors):.1e}]"
        print(line)


if __name__ == "__main__":
    check_hand_sums()
    polynomial_experiment(0, 1)
    polynomial_experiment(-1, 1)
