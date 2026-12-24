"""The bell curve in many dimensions: draw it, measure it, condition it, fuse two of them. Run once on a CPU, in seconds.

Lesson 2.28. Needs numpy and scipy.
python code/gaussian_lab.py          # hand sums first, then the three parts of the lab
python code/gaussian_lab.py check    # only the hand sums
"""
import sys

import numpy as np
from scipy import stats

MEAN = np.zeros(2)
COV = np.array([[1.0, 0.6], [0.6, 1.0]])
NOT_A_COVARIANCE = np.array([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]])


def draw(mean, cov, n, rng):
    """n rows from N(mean, cov), shape (n, d)."""
    A = np.linalg.cholesky(cov)                    # A @ A.T == cov, A is lower triangular
    z = rng.standard_normal((n, len(mean)))        # one row of plain noise per draw
    return mean + z @ A.T                          # A @ z for every row


def squared_distance(x, mean, cov):
    """Squared Mahalanobis distance of each row of x (n, d) from the mean -> (n,)."""
    gap = np.atleast_2d(x) - mean
    return np.sum(gap * np.linalg.solve(cov, gap.T).T, axis=1)


def log_density(x, mean, cov):
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        raise ValueError("the covariance has no positive determinant, so there is no density")
    return -0.5 * (squared_distance(x, mean, cov) + logdet + len(mean) * np.log(2 * np.pi))


def condition(mean, cov, known, values):
    """Mean and covariance of the other columns, once columns `known` have these `values`."""
    known = np.asarray(known)
    rest = np.setdiff1d(np.arange(len(mean)), known)
    C_kk, C_rk = cov[np.ix_(known, known)], cov[np.ix_(rest, known)]
    weights = np.linalg.solve(C_kk, C_rk.T).T      # (rest, known): the slopes of a least squares line
    new_mean = mean[rest] + weights @ (np.asarray(values) - mean[known])
    return new_mean, cov[np.ix_(rest, rest)] - weights @ C_rk.T


def fuse(mean1, var1, mean2, var2):
    """Multiply two bells about the same unknown: precisions add."""
    p1, p2 = 1 / var1, 1 / var2
    return (mean1 * p1 + mean2 * p2) / (p1 + p2), 1 / (p1 + p2)


# --- the sums from the text --------------------------------------------------------

def check():
    points = np.array([[2.0, 2.0], [2.0, -2.0]])
    A = np.array([[1, 0], [0.6, 0.8]])
    assert np.allclose(A @ A.T, COV) and np.allclose(np.linalg.cholesky(COV), A)
    assert np.isclose(np.linalg.det(COV), 0.64) and np.isclose(np.linalg.det(A), 0.8)
    assert np.allclose(np.linalg.inv(COV), np.array([[1, -0.6], [-0.6, 1]]) / 0.64)

    assert np.allclose(np.sum(points**2, axis=1), 8)                    # one bell per column
    assert np.allclose(np.linalg.solve(A, points.T).T, [[2, 1], [2, -4]])
    assert np.allclose(squared_distance(points, MEAN, COV), [5, 20])
    logs = log_density(points, MEAN, COV)
    assert np.isclose(np.exp(logs[0] - logs[1]), 1808, atol=0.1)
    assert np.allclose(logs, stats.multivariate_normal(MEAN, COV).logpdf(points))

    beyond = np.exp(-np.array([5, 20]) / 2)                             # chance of an even larger distance
    assert np.allclose(beyond, stats.chi2(2).sf([5, 20])) and np.isclose(beyond[0], 0.082, atol=1e-3)
    assert np.isclose(1 / beyond[1], 22026, atol=1)

    values, vectors = np.linalg.eigh(COV)
    assert np.allclose(values, [0.4, 1.6])
    assert np.allclose(np.abs(vectors), np.sqrt(0.5))
    assert np.allclose([8 / 1.6, 8 / 0.4], [5, 20])
    assert np.isclose(np.hypot(3, 4), 5)                                # spread of 3 z1 + 4 z2

    m, c = condition(MEAN, COV, [0], [2.0])
    assert np.allclose(m, 1.2) and np.allclose(c, 0.64)
    assert np.allclose(fuse(20, 4, 23, 1), [22.4, 0.8])

    # a table that looks like a covariance and is not one
    v = np.array([1, -1, 1])
    assert np.isclose(v @ NOT_A_COVARIANCE @ v, -2.4)
    assert np.isclose(np.linalg.det(NOT_A_COVARIANCE), -2.888)
    assert np.isclose(np.linalg.eigvalsh(NOT_A_COVARIANCE)[0], -0.8)

    # exercises
    m, c = condition(MEAN, np.array([[1, 0.8], [0.8, 1]]), [0], [1.5])
    assert np.allclose(m, 1.2) and np.allclose(c, 0.36)
    assert np.allclose(fuse(10, 1, 16, 2), [12, 2 / 3])
    assert np.isclose(np.sqrt(5), 2.236, atol=1e-3)
    C = np.array([[4.0, 2.0], [2.0, 5.0]])
    assert np.allclose(np.linalg.cholesky(C), [[2, 0], [1, 2]])
    m, c = condition(np.array([1.0, 3.0]), C, [0], [3.0])
    assert np.allclose(m, 4) and np.allclose(c, 4)

    # more than two columns: our functions against scipy, and chain rule p(all) = p(known) p(rest | known)
    rng = np.random.default_rng(1)
    B = rng.normal(size=(4, 4))
    cov, mean, x = B @ B.T + np.eye(4), rng.normal(size=4), rng.normal(size=4)
    whole = log_density(x, mean, cov)
    assert np.allclose(whole, stats.multivariate_normal(mean, cov).logpdf(x))
    m, c = condition(mean, cov, [1, 3], x[[1, 3]])
    first = log_density(x[[1, 3]], mean[[1, 3]], cov[np.ix_([1, 3], [1, 3])])
    assert np.allclose(whole, first + log_density(x[[0, 2]], m, c))
    print("The sums of the lesson agree with the code.")


# --- the lab -----------------------------------------------------------------------

def slice_lab(rng):
    x, y = draw(MEAN, COV, 200_000, rng).T
    print("\n(a) Rows with x close to 2. The formula says: mean 1.2, variance 0.64")
    print("  width     rows   mean of y (standard error)   variance of y")
    for width in (0.01, 0.1, 1.0):
        near = y[np.abs(x - 2) < width]
        error = near.std(ddof=1) / np.sqrt(len(near))
        print(f"  {width:5.2f} {len(near):8d}   {near.mean():.3f} ({error:.3f})"
              f"                {near.var(ddof=1):.3f}")


def length_lab(rng):
    print("\n(b) Length of a standard normal vector, 10,000 draws")
    print("  columns   root of columns   5% to 95% of the lengths")
    for d in (2, 10, 100, 1000):
        lengths = np.linalg.norm(rng.standard_normal((10_000, d)), axis=1)
        low, high = np.percentile(lengths, [5, 95])
        print(f"  {d:7d} {np.sqrt(d):17.2f}   {low:.2f} to {high:.2f}")


def few_rows_lab(rng):
    print("\n(c) A covariance of 20 columns, estimated from n rows. The truth: every eigenvalue is 1")
    print("  rows   rank   smallest   largest   after adding 0.1 to the diagonal")
    for n in (10, 21, 100, 10_000):
        C = np.cov(rng.standard_normal((n, 20)), rowvar=False)
        values = np.linalg.eigvalsh(C)
        fixed = np.linalg.eigvalsh(C + 0.1 * np.eye(20))
        print(f"  {n:5d} {np.linalg.matrix_rank(C):5d} {values[0]:10.4f} {values[-1]:9.2f}"
              f"   {fixed[0]:.4f} to {fixed[-1]:.2f}")


if __name__ == "__main__":
    check()
    if sys.argv[1:] != ["check"]:
        rng = np.random.default_rng(0)
        slice_lab(rng)
        length_lab(rng)
        few_rows_lab(rng)
