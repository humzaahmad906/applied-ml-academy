"""Lab for lesson 2.4, batches, shapes and einsum. Run on 24 December 2026: all checks passed.

    python code/batches_lab.py

First it checks the sums worked by hand in the lesson. Then it plants shape bugs
on purpose and sorts them by how they show up: an error, a wrong shape, or
nothing at all. Last, it counts and times two orders of the same product.
"""
import itertools
import time

import numpy as np

SIZE = 1000                                       # for the timing at the end


def einsum2(spec, A, B):
    """np.einsum for two inputs, as one loop over every combination of letters."""
    inputs, out = spec.replace(" ", "").split("->")
    a, b = inputs.split(",")
    size = {}
    for letters, array in ((a, A), (b, B)):
        if len(letters) != array.ndim:
            raise ValueError(f"'{letters}' does not fit shape {array.shape}")
        for letter, length in zip(letters, array.shape):
            if size.setdefault(letter, length) != length:
                raise ValueError(f"'{letter}' has two lengths: {size[letter]} and {length}")

    result = np.zeros([size[letter] for letter in out])
    for values in itertools.product(*(range(n) for n in size.values())):
        at = dict(zip(size, values))              # for example {'n': 0, 'd': 1, 'k': 1}
        result[tuple(at[c] for c in out)] += (A[tuple(at[c] for c in a)]
                                              * B[tuple(at[c] for c in b)])
    return result


def cost(left, right):
    """Multiplications needed for a product of two 2-D shapes."""
    if left[1] != right[0]:
        raise ValueError(f"inner sizes differ: {left} and {right}")
    return left[0] * left[1] * right[1]


def check_hand_sums():
    X = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, 1.0]])
    W = np.array([[2.0, 1.0], [0.0, 3.0]])
    right = np.array([[4.0, 6.0], [1.0, 3.0], [7.0, 3.0]])
    assert np.allclose(W @ X[0], [4, 6])
    assert np.allclose((X @ W)[0], [2, 7])        # the bug: runs, and is wrong
    assert np.allclose(X @ W.T, right)
    assert np.allclose(einsum2("nd,kd->nk", X, W), right)
    assert np.allclose(X @ W.T + np.array([1.0, -1.0]), [[5, 5], [2, 2], [8, 2]])
    assert np.allclose(np.einsum("nd,kd", X, W), right.T)   # no arrow: axes are k, n

    assert np.allclose(X.T @ X, [[10, 5], [5, 6]])
    assert np.allclose(X @ X.T, [[5, 2, 5], [2, 1, 1], [5, 1, 10]])

    words = np.array([[[1.0, 2.0], [3.0, 4.0]]])
    weights = np.array([[0.25, 0.75]])
    assert np.allclose(einsum2("ntd,nt->nd", words, weights), [[2.5, 3.5]])

    y = np.array([1.0, 2.0, 3.0])
    assert np.isclose(np.mean((y - y[:, None]) ** 2), 12 / 9)

    n = 1000
    assert cost((n, n), (n, n)) + cost((n, n), (n, 1)) == 1_001_000_000
    assert cost((n, n), (n, 1)) * 2 == 2_000_000
    assert cost((10, 1000), (1000, 5)) + cost((10, 5), (5, 1000)) == 100_000
    assert cost((1000, 5), (5, 1000)) + cost((10, 1000), (1000, 1000)) == 15_000_000


def check_einsum(rng):
    """Every letter gets its own length, so a mixed-up axis cannot hide."""
    length = {"n": 3, "m": 6, "d": 4, "k": 2, "t": 5, "i": 7, "j": 8, "q": 9}
    for spec in ["nd,kd->nk", "nd,nd->n", "nd,md->nm", "ni,nj->ij",
                 "ntd,nd->nt", "ntd,nt->nd", "nqd,ntd->nqt", "nd,nd->"]:
        a, b = spec.split("->")[0].split(",")
        A = rng.normal(size=[length[c] for c in a])
        B = rng.normal(size=[length[c] for c in b])
        assert np.allclose(einsum2(spec, A, B), np.einsum(spec, A, B)), spec


def planted_bugs(n, t, d, k, rng):
    """(job, correct answer, function with the bug) for the given lengths."""
    X, W = rng.normal(size=(n, d)), rng.normal(size=(k, d))
    A, v = rng.normal(size=(n, t, d)), rng.normal(size=(n, d))
    y, pred = rng.normal(size=n), rng.normal(size=(n, 1))
    P = rng.uniform(0.1, 1, size=(n, d))          # positive, so no row sum is near 0
    return [
        ("layer, no transpose", X @ W.T, lambda: X @ W),
        ("compare examples", X @ X.T, lambda: X.T @ X),
        ("matrix per example", np.einsum("ntd,nd->nt", A, v), lambda: A @ v),
        ("squared error", np.mean((y - pred[:, 0]) ** 2), lambda: np.mean((y - pred) ** 2)),
        ("rows add to 1", P / P.sum(axis=1, keepdims=True), lambda: P / P.sum(axis=0)),
    ]


def verdict(correct, buggy):
    try:
        result = buggy()
    except ValueError:
        return "error"
    if np.shape(result) != np.shape(correct):
        return "wrong shape"
    return "right answer" if np.allclose(result, correct) else "right shape, wrong values"


def bug_lab(seed=0):
    same = planted_bugs(4, 4, 4, 4, np.random.default_rng(seed))
    different = planted_bugs(6, 5, 4, 3, np.random.default_rng(seed))
    print(f"\n{'planted bug':<22}{'all lengths equal':<28}all lengths different")
    for (job, right_a, bug_a), (_, right_b, bug_b) in zip(same, different):
        print(f"{job:<22}{verdict(right_a, bug_a):<28}{verdict(right_b, bug_b)}")


def order_lab(rng, n=SIZE, repeats=5):
    A, B, x = rng.normal(size=(n, n)), rng.normal(size=(n, n)), rng.normal(size=n)
    assert np.allclose((A @ B) @ x, A @ (B @ x))

    def best_time(f):
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            f()
            times.append(time.perf_counter() - start)
        return min(times)

    square, vector = (n, n), (n, 1)
    print(f"\nTwo {n} x {n} matrices and one vector")
    print(f"  (AB)x  {cost(square, square) + cost(square, vector):>15,} multiplications"
          f"  {best_time(lambda: (A @ B) @ x):.2e} s")
    print(f"  A(Bx)  {2 * cost(square, vector):>15,} multiplications"
          f"  {best_time(lambda: A @ (B @ x)):.2e} s")


if __name__ == "__main__":
    generator = np.random.default_rng(0)
    check_hand_sums()
    check_einsum(generator)
    print("All hand sums agree with the code, and einsum2 agrees with np.einsum.")
    bug_lab()
    order_lab(generator)
