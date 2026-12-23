"""Embeddings from scratch in NumPy, on the same 225 questions as lesson 7.4."""
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from bm25_lab import BM25, bootstrap_diff, evaluate, load, mrr_at_k, ndcg_at_k, recall_at_k, tokenize

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "cranfield-trec-dataset")


# ---------- 1. Text -> long sparse vector ----------
class Vectorizer:
    """One slot per word. The value is (1 + ln count) x IDF, then length 1."""
    def __init__(self, bm25, min_docs=2):
        words = sorted(w for w, p in bm25.postings.items() if len(p) >= min_docs)
        self.slot = {w: i for i, w in enumerate(words)}
        self.idf = np.array([bm25.idf(w) for w in words], dtype=np.float32)

    def __call__(self, texts):
        out = np.zeros((len(texts), len(self.slot)), dtype=np.float32)
        for row, text in enumerate(texts):
            for word, count in Counter(tokenize(text)).items():
                if word in self.slot:
                    out[row, self.slot[word]] = (1 + np.log(count)) * self.idf[self.slot[word]]
        return unit(out)


def unit(x):
    """Scale every row to length 1, so a dot product is a cosine."""
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


# ---------- 2. The contrastive loss and its gradient ----------
def info_nce(W, A, B, tau=0.05, same=None):
    """A[i] should match B[i]. Rows of B past len(A) are extra (hard) negatives.
    same[i, j] = True marks a B[j] that is ALSO right for A[i], so we do not push it away."""
    n = len(A)
    u, v = A @ W, B @ W
    nu, nv = np.linalg.norm(u, axis=1, keepdims=True) + 1e-9, np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
    u, v = u / nu, v / nv
    s = u @ v.T / tau
    if same is not None:
        s = np.where(same, -1e9, s)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(n), np.arange(n)] + 1e-12).mean()

    g = p.copy()
    g[np.arange(n), np.arange(n)] -= 1            # p - y
    g /= n * tau
    gu, gv = g @ v, g.T @ u
    gu = (gu - (gu * u).sum(1, keepdims=True) * u) / nu   # back through "scale to length 1"
    gv = (gv - (gv * v).sum(1, keepdims=True) * v) / nv
    return loss, A.T @ gu + B.T @ gv


def train(W, batches, lr):
    """Adam, written out."""
    W, m, v = W.copy(), np.zeros_like(W), np.zeros_like(W)
    losses = []
    for t, batch in enumerate(batches, start=1):
        loss, g = info_nce(W, *batch)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        W -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        losses.append(loss)
    return W, losses


# ---------- 3. Scoring ----------
def score_rows(sims, ids, queries, relevant):
    rows = []
    for i, qid in enumerate(queries):
        ranked = ids[np.argsort(-sims[i], kind="stable")].tolist()
        rel = relevant[qid]
        rows.append((recall_at_k(ranked, rel), mrr_at_k(ranked, rel), ndcg_at_k(ranked, rel),
                     recall_at_k(ranked, rel, 100)))
    return np.array(rows)


def show(name, rows):
    r, m, n, r100 = rows.mean(axis=0)
    print(f"{name:<44} recall@10 {r:.3f}  MRR@10 {m:.3f}  nDCG@10 {n:.3f}  recall@100 {r100:.3f}")


def compare(name, old, new):
    d, lo, hi = bootstrap_diff(old[:, 2], new[:, 2])
    print(f"   {name}: nDCG@10 {d:+.3f}  (95% interval {lo:+.3f} to {hi:+.3f})")


def main():
    docs, queries, relevant = load(DATA)
    ids, texts, qtexts = np.array(list(docs)), list(docs.values()), list(queries.values())
    row_of = {d: i for i, d in enumerate(ids.tolist())}
    qids = list(queries)
    bm25 = BM25(docs)
    vec = Vectorizer(bm25)
    X, Q = vec(texts), vec(qtexts)
    print(f"{len(vec.slot)} words, so each text starts as {len(vec.slot)} numbers\n")

    def test(W):
        return score_rows(unit(Q @ W) @ unit(X @ W).T, ids, queries, relevant)

    # baseline
    ranked = np.zeros((len(qids), len(ids)))
    for i, t in enumerate(qtexts):
        for d, s in bm25.search(t, len(ids)):
            ranked[i, row_of[d]] = s
    base = score_rows(ranked, ids, queries, relevant)
    show("BM25", base)
    show("sparse vectors, cosine", score_rows(Q @ X.T, ids, queries, relevant))

    print("\n--- LSA: squeeze the word table with SVD")
    Vt = np.linalg.svd(X, full_matrices=False)[2]
    for dim in (32, 64, 128, 256, 512):
        show(f"LSA, {dim} numbers", test(Vt[:dim].T))
    W_lsa = Vt[:128].T.astype(np.float32)
    lsa = test(W_lsa)
    compare("LSA 128 against BM25", base, lsa)

    print("\n--- Check the gradient against a brute-force slope")
    rng = np.random.default_rng(0)
    W = rng.normal(0, 0.1, (40, 5))
    A, B = rng.random((6, 40)), rng.random((9, 40))
    _, g = info_nce(W, A, B)
    worst = 0
    for _ in range(50):
        i, j, eps = rng.integers(40), rng.integers(5), 1e-5
        up, down = W.copy(), W.copy()
        up[i, j] += eps
        down[i, j] -= eps
        slope = (info_nce(up, A, B)[0] - info_nce(down, A, B)[0]) / (2 * eps)
        worst = max(worst, abs(slope - g[i, j]) / (abs(slope) + 1e-6))
    print(f"largest relative gap over 50 weights: {worst:.1e}")

    print("\n--- Contrastive training on (title, body) pairs. No labels used.")
    pairs = [p for t in texts if len(p := re.split(r"\s\.\s+", t, maxsplit=1)) == 2
             and len(tokenize(p[1])) > 10]
    A, B = vec([p[0] for p in pairs]), vec([p[1] for p in pairs])
    print(f"{len(pairs)} pairs")

    def pair_batches(epochs, size, seed=0):
        rng = np.random.default_rng(seed)
        for _ in range(epochs):
            order = rng.permutation(len(A))
            for i in range(0, len(order) - size + 1, size):
                yield A[order[i:i + size]], B[order[i:i + size]]

    W_rand = np.random.default_rng(0).normal(0, 0.1, (len(vec.slot), 128)).astype(np.float32)
    show("random start, untrained", test(W_rand))
    W1, loss = train(W_rand, pair_batches(5, 128), lr=0.01)
    scratch = test(W1)
    show("random start, trained", scratch)
    print(f"   loss {loss[0]:.2f} -> {loss[-1]:.2f}")
    W2, loss = train(W_lsa, pair_batches(5, 64), lr=0.0003)
    tuned = test(W2)
    show("LSA start, trained", tuned)
    compare("against LSA", lsa, tuned)

    print("\n--- Fine-tune on real questions, tested on questions it never saw")

    def cross_validate(fold, hard, epochs=8, size=64, lr=0.001):
        sims = np.zeros((len(qids), len(ids)))
        for f in range(5):
            seen = np.flatnonzero(fold != f)
            right = np.zeros((len(qids), len(ids)), bool)
            for i in seen:
                right[i, [row_of[d] for d in relevant[qids[i]]]] = True
            qi, di = np.nonzero(right)
            traps = {i: [r for r in np.argsort(-ranked[i], kind="stable")[:30] if not right[i, r]][:15]
                     for i in seen}
            rng = np.random.default_rng(0)

            def batches():
                for _ in range(epochs):
                    order = rng.permutation(len(qi))
                    for s in range(0, len(order) - size + 1, size):
                        b = order[s:s + size]
                        cols = di[b]
                        if hard:
                            cols = np.r_[cols, [traps[i][rng.integers(len(traps[i]))] for i in qi[b]]]
                        same = right[np.ix_(qi[b], cols)]
                        same[np.arange(size), np.arange(size)] = False
                        yield Q[qi[b]], X[cols], 0.05, same

            W, _ = train(W_lsa, batches(), lr)
            held_out = fold == f
            sims[held_out] = unit(Q[held_out] @ W) @ unit(X @ W).T
        return score_rows(sims, ids, queries, relevant)

    shuffled = np.random.default_rng(0).permutation(len(qids)) % 5
    blocks = np.arange(len(qids)) * 5 // len(qids)       # neighbours stay together
    show("random split, random negatives", cross_validate(shuffled, False))
    show("random split, hard negatives", cross_validate(shuffled, True))
    show("block split, random negatives", a := cross_validate(blocks, False))
    show("block split, hard negatives", b := cross_validate(blocks, True))
    compare("hard against random negatives (block)", a, b)
    compare("hard (block) against LSA", lsa, b)
    compare("hard (block) against BM25", base, b)

    print("\n--- Question 35, 'acoustic wave propagation in reacting gases'")
    sims = unit(Q @ W_lsa) @ unit(X @ W_lsa).T
    for name, s in (("BM25", ranked[34]), ("LSA", sims[34])):
        order = ids[np.argsort(-s, kind="stable")].tolist()
        print(f"{name}: relevant papers at ranks", sorted(order.index(d) + 1 for d in relevant[35]))

    lost = (base[:, 0] == 0) & (lsa[:, 0] > 0)
    hurt = (base[:, 0] > 0) & (lsa[:, 0] == 0)
    print(f"nothing in top 10: BM25 {np.sum(base[:, 0] == 0)}, LSA {np.sum(lsa[:, 0] == 0)}; "
          f"LSA rescues {lost.sum()}, LSA loses {hurt.sum()}")
    return locals()


if __name__ == "__main__":
    main()
