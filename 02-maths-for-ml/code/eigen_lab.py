"""This script has not been run yet as a whole. Lesson 2.19: eigenvalues and power iteration.

Usage: python code/eigen_lab.py
Needs: numpy
"""
import math

import numpy as np


# ---------- 1. Power iteration ----------
def checked(A, start):
    """A as floats, and the start vector scaled to length 1."""
    v = np.asarray(start, dtype=float)
    length = np.linalg.norm(v)
    if length == 0:
        raise ValueError("the start vector must not be zero")
    return np.asarray(A, dtype=float), v / length


def power_iteration(A, start, tol=1e-10, max_steps=10_000):
    """Return (value, unit vector, steps). A must be symmetric."""
    A, v = checked(A, start)          # floats, and v scaled to length 1
    for step in range(max_steps + 1):
        moved = A @ v
        value = v @ moved
        leftover = np.linalg.norm(moved - value * v)
        if leftover <= tol * max(1.0, abs(value)):
            return value, v, step
        v = moved / np.linalg.norm(moved)
    raise RuntimeError(f"no answer after {max_steps} steps, leftover {leftover:.2e}")


def top_two(A, start):
    """The two eigenvalues of largest size, for a symmetric A."""
    first, v1, _ = power_iteration(A, start)
    smaller = A - first * np.outer(v1, v1)
    second, v2, _ = power_iteration(smaller, start)
    return (first, v1), (second, v2)


# ---------- 2. The hand examples ----------
def check_hand_examples():
    A = np.array([[2.0, 1.0], [1.0, 2.0]])
    x = np.array([1.0, 0.0])
    for expected in ([2, 1], [5, 4], [14, 13]):
        x = A @ x
        assert np.allclose(x, expected)

    (first, v1), (second, v2) = top_two(A, [1.0, 0.0])
    assert np.isclose(first, 3) and np.isclose(second, 1)
    assert np.isclose(abs(v1 @ np.array([1, 1])), math.sqrt(2))
    assert np.isclose(v1 @ v2, 0)
    # eigh sorts from smallest to largest
    assert np.allclose(np.linalg.eigh(A).eigenvalues, [second, first])

    growing = np.array([[0.8, 0.3], [0.3, 0.8]])
    fifty = np.linalg.matrix_power(growing, 50) @ np.array([1.0, 0.0])
    assert np.allclose(fifty, 0.5 * 1.1**50)

    # Exercise 2: weekly movement between two plans
    move = np.array([[0.9, 0.5], [0.1, 0.5]])
    assert np.allclose(np.sort(np.linalg.eig(move).eigenvalues), [0.4, 1.0])
    assert np.allclose(move @ np.array([5 / 6, 1 / 6]), [5 / 6, 1 / 6])
    print("Hand examples agree.")


# ---------- 3. The lab: predict the number of steps ----------
def matrix_with(values, rng):
    """A symmetric matrix with the eigenvalues we choose, in random directions."""
    n = len(values)
    Q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return (Q * values) @ Q.T, Q


def steps_to_shrink(A, Q, factor=1000):
    """Steps until the unwanted part is `factor` times smaller than at the start."""
    x = Q.sum(axis=1)                    # the same amount of every eigenvector
    x = x / np.linalg.norm(x)

    def tilt(vector):
        parts = Q.T @ vector
        return np.linalg.norm(parts[1:]) / abs(parts[0])

    start = tilt(x)
    for step in range(1, 100_000):
        x = A @ x
        x = x / np.linalg.norm(x)
        if tilt(x) <= start / factor:
            return step
    raise RuntimeError("did not shrink far enough")


def lab(seeds=20):
    print("second/first | predicted steps | counted: lowest, median, highest")
    for ratio in (0.5, 0.9, 0.99):
        predicted = math.log(1000) / math.log(1 / ratio)
        for label, rest in (("alone", [0.1] * 4), ("crowded", [ratio] * 4)):
            values = np.array([1.0, ratio, *rest])
            counts = []
            for seed in range(seeds):
                rng = np.random.default_rng(seed)
                counts.append(steps_to_shrink(*matrix_with(values, rng)))
            print(f"{ratio:12.2f} | {predicted:15.1f} | {label:8s}"
                  f"{min(counts):6d} {np.median(counts):8.1f} {max(counts):6d}")


if __name__ == "__main__":
    check_hand_examples()
    lab()
