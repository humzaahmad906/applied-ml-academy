"""This script has not been run yet as a whole. Lesson 2.25: SVD from scratch and the best small copy.

Usage: python code/svd_lab.py
Needs: numpy

Lesson 2.27 imports truncate and rebuild.
"""
import math

import numpy as np


# ---------- 1. SVD from the eigenvectors of A^T A ----------
def svd_from_eigh(A):
    """Return U (m, r), s (r,), Vt (r, n), largest first. For learning, not for work."""
    A = np.asarray(A, dtype=float)
    values, V = np.linalg.eigh(A.T @ A)          # smallest first
    values, V = values[::-1], V[:, ::-1]         # now largest first
    cutoff = values[0] * max(A.shape) * np.finfo(float).eps
    keep = values > cutoff                       # drop zeros and rounding noise
    s = np.sqrt(values[keep])
    V = V[:, keep]
    U = (A @ V) / s                              # each column divided by its own s
    return U, s, V.T


# ---------- 2. The best small copy ----------
def truncate(A, k):
    """The k largest parts of A: U (m, k), s (k,), Vt (k, n), largest first."""
    if not 1 <= k <= min(A.shape):
        raise ValueError(f"k must be from 1 to {min(A.shape)}")
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k], s[:k], Vt[:k]


def rebuild(U, s, Vt):
    """The (m, n) matrix that the parts describe."""
    return (U * s) @ Vt


def squared_error(A, B):
    return float(np.sum((A - B) ** 2))


# ---------- 3. The hand examples ----------
def check_hand_examples():
    A = np.array([[3.0, 0.0], [4.0, 5.0]])
    U, s, Vt = svd_from_eigh(A)
    assert np.allclose(s**2, [45, 5])
    assert np.allclose(np.abs(Vt[0]), 1 / math.sqrt(2))
    assert np.allclose(np.abs(U[:, 0]), np.array([1, 3]) / math.sqrt(10))
    assert np.allclose(rebuild(U, s, Vt), A)
    assert np.allclose(s, np.linalg.svd(A, compute_uv=False))

    copy = rebuild(*truncate(A, 1))
    assert np.allclose(copy, [[1.5, 1.5], [4.5, 4.5]])
    assert np.isclose(squared_error(A, copy), 5)

    # A missing rating stored as 0 pulls the copy far away from 2
    zero_filled = np.array([[2.0, 4.0], [1.0, 0.0], [3.0, 6.0]])
    assert np.isclose(rebuild(*truncate(zero_filled, 1))[1, 1], 0.404, atol=5e-4)

    # Small values are lost in A^T A
    e = 1e-9
    thin = np.array([[1.0, 1.0], [e, 0.0], [0.0, e]])
    assert len(svd_from_eigh(thin)[1]) == 1
    assert np.isclose(np.linalg.svd(thin, compute_uv=False)[1], e, atol=1e-12)
    print("Hand examples agree.")


# ---------- 4. The lab: two hidden tastes plus noise ----------
def planted(rng, noise, m=200, n=50):
    """A clean rank 2 table, and the same table with noise added."""
    clean = rng.normal(size=(m, 2)) @ rng.normal(size=(2, n))
    return clean, clean + noise * rng.normal(size=(m, n))


def copy_from_columns(A, k):
    """Keep the k largest columns; rebuild the others as their best mixtures."""
    largest = np.argsort(-np.sum(A**2, axis=0))[:k]
    C = A[:, largest]
    mix = np.linalg.lstsq(C, A, rcond=None)[0]
    return C @ mix


def choose_k(A, rng, rounds=20):
    """Count the singular values above those of shuffled tables."""
    limit = max(
        np.linalg.svd(rng.permuted(A, axis=0), compute_uv=False)[0] for _ in range(rounds)
    )
    return int(np.sum(np.linalg.svd(A, compute_uv=False) > limit))


def lab(seeds=20, ranks=(1, 2, 3, 5, 10, 50)):
    for noise in (0.5, 2.0, 8.0):
        to_seen = {k: [] for k in ranks}
        to_clean = {k: [] for k in ranks}
        columns = {k: [] for k in ranks}
        untouched, chosen = [], []
        for seed in range(seeds):
            rng = np.random.default_rng(seed)
            clean, seen = planted(rng, noise)
            untouched.append(np.mean((seen - clean) ** 2))
            chosen.append(choose_k(seen, rng))
            for k in ranks:
                copy = rebuild(*truncate(seen, k))
                to_seen[k].append(np.mean((copy - seen) ** 2))
                to_clean[k].append(np.mean((copy - clean) ** 2))
                columns[k].append(np.mean((copy_from_columns(seen, k) - seen) ** 2))
        print(f"\nNoise {noise}. Mean squared error of the noisy table itself: {np.mean(untouched):.3f}")
        print("  k | SVD to noisy | columns to noisy | SVD to clean: mean (lowest to highest)")
        for k in ranks:
            c = to_clean[k]
            print(f"{k:3d} | {np.mean(to_seen[k]):12.3f} | {np.mean(columns[k]):16.3f} | "
                  f"{np.mean(c):.3f} ({min(c):.3f} to {max(c):.3f})")
        print("k chosen by shuffling, one per seed:", chosen)


if __name__ == "__main__":
    check_hand_examples()
    lab()
