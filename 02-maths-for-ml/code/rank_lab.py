"""Lab for lesson 2.17, Rank. Run once on a CPU without errors.

Usage: python code/rank_lab.py
Needs: numpy (2.0 or newer)
"""

import numpy as np

FLATS = np.array([[1.0, 2.0, 3.0],     # indoor, outdoor, total
                  [2.0, 4.0, 6.0],
                  [1.0, 0.0, 1.0]])


def row_reduce(A, tol=None):
    """Return the reduced form of A and the list of its pivot columns."""
    R = np.array(A, dtype=float)
    m, n = R.shape
    if tol is None:
        tol = 1e-12 * np.abs(R).max()
    pivots = []
    row = 0
    for col in range(n):
        if row == m:
            break
        best = row + int(np.argmax(np.abs(R[row:, col])))
        if abs(R[best, col]) <= tol:
            R[row:, col] = 0.0                      # call it zero, no pivot here
            continue
        R[[row, best]] = R[[best, row]]             # swap the largest entry up
        R[row] /= R[row, col]
        for other in range(m):
            if other != row:
                R[other] -= R[other, col] * R[row]
        pivots.append(col)
        row += 1
    return R, pivots


def null_directions(A, tol=None):
    """One column per free column of A. Each column n satisfies A @ n = 0."""
    R, pivots = row_reduce(A, tol)
    n = R.shape[1]
    free = [c for c in range(n) if c not in pivots]
    N = np.zeros((n, len(free)))
    for k, c in enumerate(free):
        N[c, k] = 1.0
        for row, p in enumerate(pivots):
            N[p, k] = -R[row, c]
    return N


def factor_cr(A, tol=None):
    """Split A into its pivot columns C and the nonzero rows of its reduced form."""
    A = np.asarray(A, dtype=float)
    R, pivots = row_reduce(A, tol)
    return A[:, pivots], R[:len(pivots)]


def count_solutions(A, b, tol=None):
    """Say whether A w = b has none, one or many solutions."""
    A = np.asarray(A, dtype=float)
    _, pivots = row_reduce(np.column_stack([A, b]), tol)
    n = A.shape[1]
    if n in pivots:                                 # the b column got a pivot
        return "none"
    return "one" if len(pivots) == n else "many"


def check_hand_sums():
    R, pivots = row_reduce(FLATS)
    assert pivots == [0, 1]
    assert np.allclose(R, [[1, 0, 1], [0, 1, 1], [0, 0, 0]])
    C, small_r = factor_cr(FLATS)
    assert np.allclose(C, [[1, 2], [2, 4], [1, 0]])
    assert np.allclose(C @ small_r, FLATS)
    assert np.allclose(null_directions(FLATS)[:, 0], [-1, -1, 1])

    a, b = np.array([2.0, 1.0, 0.0]), np.array([0.0, -1.0, 2.0])
    assert np.allclose(FLATS @ a, [4, 8, 2])
    assert np.allclose(FLATS @ b, [4, 8, 2])

    assert count_solutions(FLATS, [4, 8, 2]) == "many"
    assert count_solutions(FLATS, [4, 9, 2]) == "none"
    assert count_solutions([[1, 1], [1, 1.001]], [2, 2.001]) == "one"

    near = np.array([[1.0, 1.0], [1.0, 1.001]])
    assert np.allclose(np.linalg.solve(near, [2, 2.001]), [1, 1])
    assert np.allclose(np.linalg.solve(near, [2, 2.002]), [0, 2])
    assert np.isclose(np.linalg.cond(near), 4002, atol=0.5)
    print("hand sums agree")


def check_against_numpy(seed=0):
    """Matrices built with a known rank, so there is a right answer."""
    rng = np.random.default_rng(seed)
    for rank in range(1, 6):
        A = rng.normal(size=(8, rank)) @ rng.normal(size=(rank, 6))
        _, pivots = row_reduce(A)
        assert len(pivots) == rank == np.linalg.matrix_rank(A)
        assert np.allclose(A @ null_directions(A), 0)
    print("planted ranks agree")


def nudge_experiment(seed=0, rounds=1000, size=1e-6):
    """Change b by one part in a million and see how far the solution moves."""
    rng = np.random.default_rng(seed)
    print(f"\n{'gap':>8} {'condition':>12} {'middle':>12} {'worst':>12}")
    for gap in [1.0, 1e-1, 1e-2, 1e-3, 1e-6, 1e-9]:
        A = np.array([[1.0, 1.0], [1.0, 1.0 + gap]])
        b = A @ np.ones(2)
        w = np.linalg.solve(A, b)
        nudges = rng.normal(size=(rounds, 2))
        nudges *= size * np.linalg.norm(b) / np.linalg.norm(nudges, axis=1, keepdims=True)
        moved = np.linalg.solve(A, (b + nudges).T).T
        growth = np.linalg.norm(moved - w, axis=1) / np.linalg.norm(w) / size
        print(f"{gap:8.0e} {np.linalg.cond(A):12.3g} "
              f"{np.median(growth):12.3g} {growth.max():12.3g}")


def tolerance_experiment(seed=0, rows=200):
    """Third column = first + second + noise. Who still calls the rank 2?"""
    rng = np.random.default_rng(seed)
    base = rng.uniform(1, 10, size=(rows, 2))
    noise = rng.normal(size=rows)
    print(f"\n{'noise':>8} {'ours':>6} {'numpy':>6} {'numpy, rtol=0.01':>18} {'condition':>12}")
    for size in [0.0, 1e-15, 1e-12, 1e-6, 1e-3, 1e-1, 1.0]:
        A = np.column_stack([base, base.sum(axis=1) + size * noise])
        print(f"{size:8.0e} {len(row_reduce(A)[1]):6d} {np.linalg.matrix_rank(A):6d} "
              f"{np.linalg.matrix_rank(A, rtol=0.01):18d} {np.linalg.cond(A):12.3g}")


if __name__ == "__main__":
    check_hand_sums()
    check_against_numpy()
    nudge_experiment()
    tolerance_experiment()
