"""How far can you trust a test score? Measured on real search results.

python code/testing_lab.py path/to/cranfield-trec-dataset
"""
import math
import sys
from pathlib import Path

import numpy as np

from bm25_lab import BM25, load, ndcg_at_k
from embeddings_lab import Vectorizer, unit

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "cranfield-trec-dataset")


def wilson(good, n, z=1.96):
    """95% range for a pass rate. Works for small n and for rates near 0 or 1."""
    p = good / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


def kappa(a, b):
    """Agreement between two graders, after removing what luck alone would give."""
    a, b = np.asarray(a), np.asarray(b)
    agree = np.mean(a == b)
    luck = np.mean(a) * np.mean(b) + np.mean(1 - a) * np.mean(1 - b)
    return (agree - luck) / (1 - luck)


def mcnemar(only_a, only_b):
    """Exact p-value: if A and B were equally good, how odd is a split this uneven?"""
    n, low = only_a + only_b, min(only_a, only_b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(low + 1)) / 2 ** n)


def rankings():
    docs, queries, relevant = load(DATA)
    ids = np.array(list(docs))
    row = {d: i for i, d in enumerate(ids.tolist())}
    bm25 = BM25(docs)
    vec = Vectorizer(bm25)
    X, Q = vec(list(docs.values())), vec(list(queries.values()))
    W = np.linalg.svd(X, full_matrices=False)[2][:128].T
    S = unit(Q @ W) @ unit(X @ W).T
    B = np.zeros_like(S)
    for i, t in enumerate(queries.values()):
        for d, s in bm25.search(t, len(ids)):
            B[i, row[d]] = s

    def ndcg(sims):
        return np.array([ndcg_at_k(ids[np.argsort(-sims[i], kind="stable")[:10]].tolist(), relevant[q])
                         for i, q in enumerate(queries)])
    return B, S, ndcg


def main():
    B, S, ndcg = rankings()
    a, b = ndcg(B), ndcg(S)
    n = len(a)
    rng = np.random.default_rng(0)

    print("--- 1. The same system, tested on different sets of questions (BM25)")
    for size in (10, 25, 50, 100):
        means = [a[rng.choice(n, size, replace=False)].mean() for _ in range(5000)]
        lo, hi = np.percentile(means, [2.5, 97.5])
        print(f"{size:>3} questions: score lands between {lo:.3f} and {hi:.3f}")

    print("\n--- 2. Range for a pass rate of 80%")
    for size in (10, 20, 50, 100, 200, 500, 1000):
        lo, hi = wilson(0.8 * size, size)
        print(f"{size:>4} examples: {lo:.0%} to {hi:.0%}")
    print("20 out of 20 passed: true rate is between {:.0%} and {:.0%}".format(*wilson(20, 20)))

    print("\n--- 3. Is LSA better than BM25? Paired against unpaired")
    d = b - a
    paired = d.std(ddof=1) / math.sqrt(n)
    unpaired = math.sqrt(a.var(ddof=1) / n + b.var(ddof=1) / n)
    print(f"gain {d.mean():+.3f}; half-width of range: paired {1.96 * paired:.3f}, unpaired {1.96 * unpaired:.3f}")
    print(f"scores move together: correlation {np.corrcoef(a, b)[0, 1]:.2f}; "
          f"unpaired needs {(unpaired / paired) ** 2:.1f}x the questions")

    print("\n--- 4. How often would a smaller test have found the gain?")
    for size in (10, 25, 50, 100, 150, 225):
        hit = wrong = 0
        for _ in range(2000):
            s = d[rng.integers(0, n, size)]
            se = s.std(ddof=1) / math.sqrt(size)
            hit += s.mean() - 1.96 * se > 0
            wrong += s.mean() < 0
        print(f"{size:>3} questions: clear win {hit / 2000:4.0%} of the time; LSA looks worse {wrong / 2000:4.0%}")

    print("\n--- 5. Try many changes that do nothing, keep the best")
    base = a[rng.permutation(n)]
    dev, test = np.arange(n) < 50, np.arange(n) >= 50
    order = rng.permutation(n)
    gains_dev, gains_test = [], []
    noise = B[B > 0].std() * 0.15
    variants = np.array([ndcg(B + rng.normal(0, noise, B.shape) * (B > 0))[order] - a[order] for _ in range(200)])
    print(f"average change over 200 random variants: {variants.mean():+.3f}")
    for tries in (1, 5, 20, 100):
        g1, g2 = [], []
        for _ in range(500):
            pick = rng.choice(200, tries, replace=False)
            best = pick[np.argmax(variants[pick][:, dev].mean(axis=1))]
            g1.append(variants[best, dev].mean())
            g2.append(variants[best, test].mean())
        print(f"best of {tries:>3}: on the 50 you looked at {np.mean(g1):+.3f}, on the other {test.sum()} {np.mean(g2):+.3f}")

    print("\n--- 6. Pass or fail: 'something relevant in the top 10'")
    pa, pb = a > 0, b > 0
    print(f"BM25 {pa.mean():.1%}, LSA {pb.mean():.1%}; only BM25 {np.sum(pa & ~pb)}, only LSA {np.sum(pb & ~pa)}; "
          f"p = {mcnemar(np.sum(pa & ~pb), np.sum(pb & ~pa)):.2f}")
    print(f"example: 12 fixed, 3 broken: p = {mcnemar(3, 12):.3f}; 6 fixed, 2 broken: p = {mcnemar(2, 6):.2f}")

    print("\n--- 7. A judge that makes mistakes (simulated)")
    human = np.r_[np.ones(80, int), np.zeros(20, int)]
    lazy = np.ones(100, int)
    okay = np.r_[np.ones(74, int), np.zeros(6, int), np.ones(6, int), np.zeros(14, int)]
    for name, j in (("always says pass", lazy), ("makes 12 mistakes", okay)):
        print(f"judge that {name}: agreement {np.mean(j == human):.0%}, kappa {kappa(human, j):.2f}")
    catch, clear = 74 / 80, 14 / 20
    print(f"passes good answers {catch:.1%}, fails bad answers {clear:.0%}")
    for true in (0.60, 0.80, 0.95):
        seen = true * catch + (1 - true) * (1 - clear)
        fixed = (seen + clear - 1) / (catch + clear - 1)
        print(f"true pass rate {true:.0%}: judge reports {seen:.1%}, corrected {fixed:.1%}")


if __name__ == "__main__":
    main()
