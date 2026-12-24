"""Lesson 2.7, gradients. Run on 24 December 2026: all checks passed.

Usage: python code/gradients_lab.py
Needs only NumPy. Importing this file runs nothing.
"""
import numpy as np


def numeric_gradient(f, w, h=1e-5):
    """Central differences, one entry of w at a time. Returns an array shaped like w."""
    w = np.array(w, dtype=np.float64)          # a copy, so the caller's w is untouched
    grad = np.zeros_like(w)
    for i in np.ndindex(w.shape):
        old = w[i]
        w[i] = old + h
        up = f(w)
        w[i] = old - h
        down = f(w)
        w[i] = old                             # put it back before the next entry
        grad[i] = (up - down) / (2 * h)
    return grad


def mse(w, X, y):
    r = X @ w - y
    return np.mean(r**2)


def mse_gradient_loops(w, X, y):
    """The derivation, line by line: for each weight, add error times input."""
    n, d = X.shape
    grad = np.zeros(d)
    for k in range(d):
        for i in range(n):
            r_i = sum(X[i, j] * w[j] for j in range(d)) - y[i]
            grad[k] += 2 / n * r_i * X[i, k]
    return grad


def mse_gradient(w, X, y):
    return 2 / len(y) * X.T @ (X @ w - y)


def slope_along(grad, direction):
    """Slope in a direction. The direction is scaled to length 1 first."""
    u = np.asarray(direction, dtype=np.float64)
    return grad @ (u / np.linalg.norm(u))


def direction_check(f, grad, w, rng, h=1e-5):
    """Compare f's slope along one random direction with grad . u. Two calls of f."""
    u = rng.normal(size=w.shape)
    u /= np.linalg.norm(u)
    measured = (f(w + h * u) - f(w - h * u)) / (2 * h)
    return measured, np.sum(grad * u)


def best_step(f, w, direction, here, s=1.0):
    """Lowest point of f along a line, when f is a parabola there. Two calls of f."""
    up, down = f(w + s * direction), f(w - s * direction)
    bend = up - 2 * here + down
    return s * (down - up) / (2 * bend)


def one_at_a_time(f, w, budget):
    """Move one weight at a time to its best value. Stops after `budget` calls of f."""
    w = w.copy()
    here, calls, k = f(w), 1, 0
    while calls + 3 <= budget:
        axis = np.zeros_like(w)
        axis[k % len(w)] = 1.0
        w += best_step(f, w, axis, here) * axis
        here = f(w)
        calls += 3
        k += 1
    return here


def along_gradient(f, grad, w, budget):
    """Move all weights together against the gradient, to the best point on that line."""
    w = w.copy()
    here, calls = f(w), 1
    while calls + 5 <= budget:                 # a gradient is counted as two calls of f
        g = grad(w)
        length = np.linalg.norm(g)
        if length < 1e-12:
            break
        down = -g / length
        w += best_step(f, w, down, here) * down
        here = f(w)
        calls += 5
    return here


def check_hand_examples():
    # f = 3x^2 + xy at (1, 2)
    f = lambda p: 3 * p[0]**2 + p[0] * p[1]
    g = np.array([8.0, 1.0])
    p = np.array([1.0, 2.0])
    assert np.allclose(numeric_gradient(f, p), g)
    assert np.isclose(np.linalg.norm(g), 8.062, atol=5e-4)
    assert np.isclose(slope_along(g, [3, 4]), 5.6)
    assert np.isclose(slope_along(g, [-1, 8]), 0)

    # two rows, two weights
    X = np.array([[1.0, 2.0], [3.0, 1.0]])
    y = np.array([5.0, 5.0])
    w = np.array([1.0, 1.0])
    g = mse_gradient(w, X, y)
    assert np.isclose(mse(w, X, y), 2.5)
    assert np.allclose(g, [-5, -5])
    assert np.allclose(mse_gradient_loops(w, X, y), g)
    assert np.allclose(numeric_gradient(lambda v: mse(v, X, y), w), g)
    assert np.isclose(mse(w - 0.1 * g, X, y), 0.625)
    assert np.isclose(mse(w - 0.2 * g, X, y), 5)
    assert np.allclose(mse_gradient(np.array([1.0, 2.0]), X, y), 0)

    # the same model with its first column in smaller units
    X10 = X * np.array([10.0, 1.0])
    w10 = w / np.array([10.0, 1.0])
    g10 = mse_gradient(w10, X10, y)
    assert np.isclose(mse(w10, X10, y), 2.5)
    assert np.allclose(g10, [-50, -5])
    print("The hand examples agree with the code.")


def make_data(d, seed, n=1000):
    rng = np.random.default_rng(seed)
    shared = rng.normal(size=(n, 1))
    X = rng.normal(size=(n, d)) + shared       # the shared part links the columns
    y = X @ rng.normal(size=d) + rng.normal(size=n)
    return X, y


def main():
    check_hand_examples()

    X, y = make_data(d=20, seed=0)
    rng = np.random.default_rng(1)
    w = rng.normal(size=20)
    f = lambda v: mse(v, X, y)
    g = mse_gradient(w, X, y)
    print("largest gap, formula against differences:",
          np.max(np.abs(g - numeric_gradient(f, w))))
    print("slope along a random direction, measured and from the formula:",
          direction_check(f, g, w, rng))

    slopes = [slope_along(g, rng.normal(size=20)) for _ in range(10_000)]
    print("steepest of 10,000 random directions, and the gradient's length:",
          max(slopes), np.linalg.norm(g))

    print("\nloss above the best possible, after the same number of loss calls")
    print("weights  calls  seed  one at a time  along the gradient")
    for d in (2, 20, 200):
        for budget in (61, 301):
            for seed in range(5):
                X, y = make_data(d, seed)
                best = mse(np.linalg.lstsq(X, y, rcond=None)[0], X, y)
                f = lambda v: mse(v, X, y)
                start = np.zeros(d)
                a = one_at_a_time(f, start, budget) - best
                b = along_gradient(f, lambda v: mse_gradient(v, X, y), start, budget) - best
                print(f"{d:7d}  {budget:5d}  {seed:4d}  {a:13.3e}  {b:18.3e}")


if __name__ == "__main__":
    main()
