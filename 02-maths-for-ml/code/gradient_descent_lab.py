"""Run on 24 December 2026: all checks passed. Gradient descent, the 2 / curvature limit, and feature scaling.

python code/gradient_descent_lab.py          # hand checks first, then the lab
python code/gradient_descent_lab.py check    # only the hand checks

uv pip install numpy
"""
import sys

import numpy as np

SEED = 0


# --- the method ---------------------------------------------------------------

def descend(grad, start, lr, steps):
    """Every point visited, the start included: shape (steps + 1, number of weights)."""
    w = np.atleast_1d(np.array(start, dtype=float))
    path = [w]
    for _ in range(steps):
        w = w - lr * grad(w)                    # a new array, so old points stay as they were
        path.append(w)
    return np.array(path)


def least_squares(X, y):
    """Loss and gradient functions for half the mean squared error."""
    n = len(y)

    def loss(w):
        return 0.5 * np.sum((X @ w - y) ** 2) / n

    def grad(w):
        return X.T @ (X @ w - y) / n

    return loss, grad


def curvatures(X):
    """Eigenvalues of the Hessian X^T X / n, smallest first."""
    return np.linalg.eigvalsh(X.T @ X / len(X))


def best_rate(low, high):
    return 2 / (low + high)


def steps_to_shrink(factor, times):
    """Whole steps until an error multiplied by `factor` each step is `times` smaller."""
    size = abs(factor)
    if size >= 1:
        return np.inf
    if size == 0:
        return 1
    return int(np.ceil(np.log(times) / -np.log(size)))


# --- the examples from the text -----------------------------------------------

def check():
    # one weight: (x - 4)^2
    path = descend(lambda x: 2 * (x - 4), 0.0, 0.1, 30)[:, 0]
    assert np.allclose(path[:4], [0, 0.8, 1.44, 1.952])
    assert np.isclose(path[30], 3.995, atol=1e-3)
    error = descend(lambda x: 2 * (x - 4), 0.0, 1.1, 5)[:, 0] - 4
    assert np.allclose(error[1:] / error[:-1], -1.2)

    # the four deliveries
    X = np.array([[1, 10], [-1, 10], [1, -10], [-1, -10]], dtype=float)
    y = np.array([13, -3, 3, -13], dtype=float)
    _, grad = least_squares(X, y)
    assert np.allclose(grad(np.zeros(2)), [-8, -50])
    assert np.allclose(curvatures(X), [1, 100])
    assert np.allclose(descend(grad, [0, 0], 0.1, 2), [[0, 0], [0.8, 5], [1.52, -40]])
    assert np.allclose(descend(grad, [0, 0], 0.01, 1)[1], [0.08, 0.5])

    # the same data after dividing column two by 10: one step is enough
    scale = np.array([1, 10])
    _, grad = least_squares(X / scale, y)
    w = descend(grad, [0, 0], 1.0, 1)[1]
    assert np.allclose(w, [8, 5])
    assert np.allclose(w / scale, np.linalg.lstsq(X, y)[0])

    # a tilted bowl: the diagonal hides the largest curvature
    H = np.array([[3, 1], [1, 3]], dtype=float)
    assert np.allclose(np.linalg.eigvalsh(H), [2, 4])
    assert np.allclose(descend(lambda w: H @ w, [1, 1], 0.6, 2), [[1, 1], [-1.4, -1.4], [1.96, 1.96]])

    # how many steps for an error 1000 times smaller
    assert steps_to_shrink(9 / 11, 1000) == 35
    assert steps_to_shrink(99 / 101, 1000) == 346
    assert steps_to_shrink(0.99, 1000) == 688

    # an uncentred column beside a column of ones
    low, high = np.linalg.eigvalsh(np.array([[1, 10], [10, 101]], dtype=float))
    assert np.isclose(low, 0.0098, atol=1e-4) and np.isclose(high, 101.99, atol=1e-2)

    # two valleys: 3x^4 - 4x^3 - 12x^2
    def slope(x):
        return 12 * x * (x - 2) * (x + 1)

    assert np.isclose(descend(slope, -0.5, 0.01, 500)[-1, 0], -1)
    assert np.isclose(descend(slope, 0.5, 0.01, 500)[-1, 0], 2)
    print("Hand examples agree with the code.")


# --- the lab --------------------------------------------------------------------

def make_data(n=200):
    """Three features with very different spreads, a known rule, and noise in y."""
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(n, 3)) * np.array([1.0, 10.0, 0.1])
    y = X @ np.array([2.0, -0.3, 15.0]) + rng.normal(size=n)
    return X, y


def try_rates(name, X, y, steps=200):
    loss, grad = least_squares(X, y)
    exact = np.linalg.lstsq(X, y)[0]
    low, high = curvatures(X)[[0, -1]]
    limit = 2 / high
    print(f"\n{name}: curvatures from {low:.4g} to {high:.4g}, "
          f"ratio {high / low:.4g}, limit {limit:.4g}")
    print(f"{'rate':>14} {'rate value':>11} {'extra loss':>12} {'distance':>10}")
    rates = {"0.50 x limit": 0.5 * limit, "0.99 x limit": 0.99 * limit,
             "1.00 x limit": limit, "1.01 x limit": 1.01 * limit,
             "1.10 x limit": 1.1 * limit, "best on paper": best_rate(low, high)}
    for label, lr in rates.items():
        w = descend(grad, np.zeros(X.shape[1]), lr, steps)[-1]
        distance = np.linalg.norm(w - exact) / np.linalg.norm(exact)
        print(f"{label:>14} {lr:11.4g} {loss(w) - loss(exact):12.3g} {distance:10.3g}")
    predicted = steps_to_shrink((high - low) / (high + low), 1000)
    print(f"paper says {predicted} steps at the best rate for an error 1000 times smaller")


def lab():
    X, y = make_data()
    try_rates("raw features", X, y)
    centred, target = X - X.mean(axis=0), y - y.mean()
    try_rates("centred only", centred, target)
    try_rates("centred and scaled", centred / X.std(axis=0), target)


if __name__ == "__main__":
    check()
    if sys.argv[1:] != ["check"]:
        lab()
