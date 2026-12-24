"""Lesson 2.23. This script has not been run yet.

Softmax, a cross-entropy that does not break on large scores, and the gradient
p - y, checked by hand sums, by small nudges and by SciPy.

    python code/softmax_lab.py
"""
import numpy as np
from scipy.special import log_softmax


def softmax(Z):
    """Z has shape (n, K). Returns chances of the same shape; each row adds to 1."""
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def log_sum_exp(Z):
    """ln(sum of e^z) for each row, without forming a huge number. Shape (n,)."""
    top = Z.max(axis=1, keepdims=True)
    return top[:, 0] + np.log(np.exp(Z - top).sum(axis=1))


def cross_entropy(Z, y):
    """Mean loss in nats. y holds whole-number labels, shape (n,)."""
    right = Z[np.arange(len(y)), y]
    return float(np.mean(log_sum_exp(Z) - right))


def score_gradient(Z, y):
    """Gradient of the mean loss with respect to Z, shape (n, K)."""
    G = softmax(Z)
    G[np.arange(len(y)), y] -= 1
    return G / len(y)


def naive_cross_entropy(Z, y):
    """The formula typed in as written. It breaks on large scores."""
    P = np.exp(Z) / np.exp(Z).sum(axis=1, keepdims=True)
    return float(np.mean(-np.log(P[np.arange(len(y)), y])))


def squared_error_gradient(Z, y):
    """Gradient of the mean of half |p - y|^2 with respect to Z."""
    P = softmax(Z)
    D = P.copy()
    D[np.arange(len(y)), y] -= 1
    # J @ d for each row, with J = diag(p) - p p^T, without building J
    return P * (D - (P * D).sum(axis=1, keepdims=True)) / len(y)


def nudge_gradient(f, Z, h=1e-5):
    """Central differences, one score at a time."""
    G = np.zeros_like(Z)
    for i in np.ndindex(Z.shape):
        up, down = Z.copy(), Z.copy()
        up[i] += h
        down[i] -= h
        G[i] = (f(up) - f(down)) / (2 * h)
    return G


def check_hand_sums():
    Z, y = np.array([[2.0, 1.0, 0.0]]), np.array([1])
    p = softmax(Z)[0]
    assert np.allclose(p, [0.665, 0.245, 0.090], atol=5e-4)
    assert np.isclose(cross_entropy(Z, y), 1.408, atol=5e-4)
    assert np.allclose(score_gradient(Z, y), [[0.665, -0.755, 0.090]], atol=5e-4)
    jacobian = np.diag(p) - np.outer(p, p)
    table = [[0.223, -0.163, -0.060], [-0.163, 0.185, -0.022], [-0.060, -0.022, 0.082]]
    assert np.allclose(jacobian, table, atol=6e-4)
    assert np.allclose(softmax(Z / 2), [[0.506, 0.307, 0.186]], atol=6e-4)
    # adding 998 to every score must change nothing
    assert np.isclose(cross_entropy(Z + 998, y), cross_entropy(Z, y))


def check_with_nudges_and_scipy():
    rng = np.random.default_rng(0)
    Z, y = rng.normal(0, 3, (6, 4)), rng.integers(0, 4, 6)
    nudged = nudge_gradient(lambda S: cross_entropy(S, y), Z)
    assert np.allclose(score_gradient(Z, y), nudged, atol=1e-8)

    def half_squares(S):
        return 0.5 * np.mean(np.sum((softmax(S) - np.eye(4)[y]) ** 2, axis=1))

    nudged = nudge_gradient(half_squares, Z)
    assert np.allclose(squared_error_gradient(Z, y), nudged, atol=1e-8)
    for scale in (1, 100, 10_000):
        reference = -log_softmax(Z * scale, axis=1)[np.arange(6), y].mean()
        assert np.isclose(cross_entropy(Z * scale, y), reference)


def large_scores():
    print("gap between two scores | naive loss | stable loss")
    y = np.array([1])
    for gap in (1, 10, 100, 700, 800, 1000):
        Z = np.array([[float(gap), 0.0]])
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            naive = naive_cross_entropy(Z, y)
        print(f"{gap:6d} | {naive} | {cross_entropy(Z, y)}")


def recover_from_a_bad_start(steps=200, lr=1.0):
    print("chance of the right class while descending on the scores themselves")
    y = np.array([0])
    A = np.array([[0.0, 10.0, 0.0]])
    B = A.copy()
    print("step | cross-entropy | squared error")
    for step in range(steps + 1):
        if step in (0, 1, 5, 10, 20, 50, 100, 200):
            print(f"{step:4d} | {softmax(A)[0, 0]:.6f} | {softmax(B)[0, 0]:.6f}")
        A = A - lr * score_gradient(A, y)
        B = B - lr * squared_error_gradient(B, y)


def main():
    check_hand_sums()
    check_with_nudges_and_scipy()
    print("all checks passed")
    large_scores()
    recover_from_a_bad_start()


if __name__ == "__main__":
    main()
