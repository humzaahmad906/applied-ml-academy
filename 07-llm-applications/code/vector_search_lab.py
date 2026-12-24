"""Fast vector search from scratch: exact, IVF, PQ and HNSW.

python code/vector_search_lab.py path/to/cranfield-trec-dataset
uv pip install faiss-cpu     (only for the speed test at the end)
"""
import heapq
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

from bm25_lab import BM25, load, tokenize
from embeddings_lab import Vectorizer, unit

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "cranfield-trec-dataset")


def sentence_vectors():
    """Every sentence in Cranfield as a 128-number LSA vector, plus the 225 questions."""
    docs, queries, _ = load(DATA)
    vec = Vectorizer(BM25(docs))
    W = np.linalg.svd(vec(list(docs.values())), full_matrices=False)[2][:128].T
    sents, seen = [], set()
    for text in docs.values():
        for s in re.split(r"\s\.\s+", text):
            s = " ".join(s.split())
            if len(tokenize(s)) >= 5 and s not in seen:
                seen.add(s)
                sents.append(s)
    X, Q = unit(vec(sents) @ W), unit(vec(list(queries.values())) @ W)
    keep = np.linalg.norm(X, axis=1) > 0.5
    return X[keep].astype(np.float32), Q.astype(np.float32)


def exact(X, Q, k=10):
    return np.argsort(-(Q @ X.T), axis=1, kind="stable")[:, :k]


def recall(found, truth):
    return np.mean([len(set(f) & set(t)) / len(t) for f, t in zip(found, truth.tolist())])


# ---------- IVF ----------
def kmeans(X, k, rounds=15, seed=0):
    rng = np.random.default_rng(seed)
    C = X[rng.choice(len(X), k, replace=False)].copy()
    for _ in range(rounds):
        owner = nearest(X, C)
        for c in range(k):
            members = X[owner == c]
            C[c] = members.mean(axis=0) if len(members) else X[rng.integers(len(X))]
    return C


def nearest(X, C):
    """Index of the closest centre. |x-c|^2 = |x|^2 - 2x.c + |c|^2, and |x|^2 is the same for all c."""
    return np.argmin((C * C).sum(1) - 2 * X @ C.T, axis=1)


class IVF:
    def __init__(self, X, cells):
        self.X, self.C = X, kmeans(X, cells)
        owner = nearest(X, self.C)
        self.lists = [np.flatnonzero(owner == c) for c in range(cells)]

    def search(self, q, k, probes):
        near = np.argsort((self.C * self.C).sum(1) - 2 * self.C @ q)[:probes]
        ids = np.concatenate([self.lists[c] for c in near])
        order = np.argsort(-(self.X[ids] @ q))[:k]
        return ids[order].tolist(), len(ids) + len(self.C)


# ---------- PQ ----------
class PQ:
    def __init__(self, X, parts):
        self.parts, self.w = parts, X.shape[1] // parts
        self.books = [kmeans(X[:, i * self.w:(i + 1) * self.w], 256) for i in range(parts)]
        self.codes = np.stack([nearest(X[:, i * self.w:(i + 1) * self.w], b)
                               for i, b in enumerate(self.books)], axis=1).astype(np.uint8)

    def scores(self, q):
        """Dot product with 256 centres per part, once. Then every document is just table lookups."""
        table = np.stack([b @ q[i * self.w:(i + 1) * self.w] for i, b in enumerate(self.books)])
        return table[np.arange(self.parts), self.codes].sum(axis=1)


# ---------- HNSW ----------
class HNSW:
    def __init__(self, dim, M=16, ef_build=100, seed=0, diverse=True):
        self.M, self.ef_build, self.diverse = M, ef_build, diverse
        self.rng = np.random.default_rng(seed)
        self.X = np.empty((0, dim), dtype=np.float32)
        self.links = []            # links[node][level] = list of neighbours
        self.start = None
        self.compared = 0          # how many vectors we have looked at

    def dist(self, q, ids):
        self.compared += len(ids)
        return 1 - self.X[ids] @ q

    def search_level(self, q, starts, ef, level):
        """Best-first walk. Keep the ef best nodes seen; stop when the next one to visit is worse than all."""
        seen = set(starts)
        d = self.dist(q, starts)
        to_visit = [(float(x), n) for x, n in zip(d, starts)]
        heapq.heapify(to_visit)
        best = [(-x, n) for x, n in to_visit]
        heapq.heapify(best)
        while to_visit:
            x, node = heapq.heappop(to_visit)
            if x > -best[0][0] and len(best) >= ef:
                break
            new = [n for n in self.links[node][level] if n not in seen]
            if not new:
                continue
            seen.update(new)
            for x, n in zip(self.dist(q, new).tolist(), new):
                if len(best) < ef or x < -best[0][0]:
                    heapq.heappush(to_visit, (x, n))
                    heapq.heappush(best, (-x, n))
                    if len(best) > ef:
                        heapq.heappop(best)
        return sorted((-x, n) for x, n in best)

    def choose(self, found, m):
        """Take a neighbour only if it is closer to us than to any neighbour already taken."""
        if not self.diverse:
            return [n for _, n in found[:m]]
        taken = []
        for d, n in found:
            if len(taken) == m:
                break
            if not taken or np.all(1 - self.X[taken] @ self.X[n] > d):
                taken.append(n)
        return taken

    def build(self, X):
        self.X = X
        for i in range(len(X)):
            top = int(-math.log(1 - self.rng.random()) / math.log(self.M))
            self.links.append([[] for _ in range(top + 1)])
            if self.start is None:
                self.start = i
                continue
            q, near = X[i], [self.start]
            start_top = len(self.links[self.start]) - 1
            for level in range(start_top, top, -1):
                near = [self.search_level(q, near, 1, level)[0][1]]
            for level in range(min(top, start_top), -1, -1):
                found = self.search_level(q, near, self.ef_build, level)
                self.links[i][level] = self.choose(found, self.M)
                cap = 2 * self.M if level == 0 else self.M
                for n in self.links[i][level]:
                    self.links[n][level].append(i)
                    if len(self.links[n][level]) > cap:
                        mine = self.links[n][level]
                        ranked = sorted(zip((1 - X[mine] @ X[n]).tolist(), mine))
                        self.links[n][level] = self.choose(ranked, cap)
                near = [n for _, n in found]
            if top > start_top:
                self.start = i
        return self

    def search(self, q, k, ef):
        near = [self.start]
        for level in range(len(self.links[self.start]) - 1, 0, -1):
            near = [self.search_level(q, near, 1, level)[0][1]]
        return [n for _, n in self.search_level(q, near, max(ef, k), 0)[:k]]


def run_hnsw(index, Q, truth, ef):
    index.compared = 0
    found = [index.search(q, 10, ef) for q in Q]
    return recall(found, truth), index.compared / len(Q)


def main():
    X, Q = sentence_vectors()
    n = len(X)
    truth = exact(X, Q)
    print(f"{n} sentences, {X.shape[1]} numbers each, {len(Q)} questions\n")

    print("--- IVF: split into 100 cells, open the nearest few")
    ivf = IVF(X, 100)
    sizes = [len(x) for x in ivf.lists]
    print(f"cell sizes: smallest {min(sizes)}, middle {int(np.median(sizes))}, largest {max(sizes)}")
    for probes in (1, 2, 5, 10, 20, 50, 100):
        out = [ivf.search(q, 10, probes) for q in Q]
        print(f"probes {probes:>3}: recall {recall([o[0] for o in out], truth):.3f}, "
              f"compared {np.mean([o[1] for o in out]) / n:6.1%} of vectors")

    print("\n--- PQ: replace each vector by a few bytes")
    for parts in (8, 16, 32):
        pq = PQ(X, parts)
        S = np.stack([pq.scores(q) for q in Q])
        order = np.argsort(-S, axis=1)
        line = f"{parts:>2} bytes ({128 * 4 // parts}x smaller): recall {recall(order[:, :10].tolist(), truth):.3f}"
        for keep in (50, 100):
            again = [c[np.argsort(-(X[c] @ q))[:10]].tolist() for c, q in zip(order[:, :keep], Q)]
            line += f", re-check top {keep}: {recall(again, truth):.3f}"
        print(line)

    print("\n--- HNSW")
    t = time.perf_counter()
    hnsw = HNSW(128).build(X)
    print(f"built in {time.perf_counter() - t:.0f} s")
    print("nodes per level:", [sum(len(l) > lev for l in hnsw.links) for lev in range(len(hnsw.links[hnsw.start]))])
    for ef in (10, 20, 50, 100, 200):
        r, c = run_hnsw(hnsw, Q, truth, ef)
        print(f"ef {ef:>3}: recall {r:.3f}, compared {c:6.0f} vectors ({c / n:.1%})")
    for M in (4, 8, 32):
        r, c = run_hnsw(HNSW(128, M=M).build(X), Q, truth, 50)
        print(f"M {M:>2}, ef 50: recall {r:.3f}, compared {c:.0f}")
    r, c = run_hnsw(HNSW(128, diverse=False).build(X), Q, truth, 50)
    print(f"M 16, ef 50, always take the closest links: recall {r:.3f}, compared {c:.0f}")

    print("\n--- Same size, but pure random vectors")
    rng = np.random.default_rng(0)
    R, RQ = unit(rng.normal(size=X.shape)).astype(np.float32), unit(rng.normal(size=Q.shape)).astype(np.float32)
    rt = exact(R, RQ)
    rh = HNSW(128).build(R)
    for ef in (50, 200):
        r, c = run_hnsw(rh, RQ, rt, ef)
        print(f"ef {ef}: recall {r:.3f}, compared {c / n:.1%}")
    for name, A, B in (("sentences", X, Q), ("random", R, RQ)):
        s = np.sort(B @ A.T, axis=1)
        print(f"{name}: best match {s[:, -1].mean():.2f}, 100th {s[:, -100].mean():.2f}, middle {np.median(s):.2f}")

    print("\n--- Filters: keep only some sentences, search first and filter after")
    for share in (0.5, 0.1, 0.01):
        ok = rng.random(n) < share
        got = [sum(ok[hnsw.search(q, 100, 100)]) for q in Q]
        print(f"filter keeps {share:.0%}: top 100 leaves {np.mean(got):.1f} results, "
              f"{np.mean(np.array(got) < 10):.0%} of questions get fewer than 10")

    print("\n--- Our HNSW against FAISS, same settings")
    import faiss
    faiss.omp_set_num_threads(1)
    f = faiss.IndexHNSWFlat(128, 16, faiss.METRIC_INNER_PRODUCT)
    f.hnsw.efConstruction = 100
    f.add(X)
    for ef in (10, 50, 200):
        f.hnsw.efSearch = ef
        print(f"FAISS ef {ef}: recall {recall(f.search(Q, 10)[1].tolist(), truth):.3f}")

    print("\n--- Speed as the collection grows (FAISS, one thread, made-up clustered vectors)")
    centres = rng.normal(size=(2000, 128))

    def fake(m):
        return unit(centres[rng.integers(2000, size=m)] + rng.normal(size=(m, 128)) * 0.7).astype(np.float32)
    big, bq = fake(400_000), fake(200)
    for m in (10_000, 50_000, 200_000, 400_000):
        flat = faiss.IndexFlatIP(128)
        flat.add(big[:m])
        t = time.perf_counter()
        for q in bq:
            T = flat.search(q[None], 10)
        ms = (time.perf_counter() - t) / len(bq) * 1e3
        T = flat.search(bq, 10)[1]
        h = faiss.IndexHNSWFlat(128, 16, faiss.METRIC_INNER_PRODUCT)
        h.hnsw.efConstruction = 100
        faiss.omp_set_num_threads(2)
        t = time.perf_counter()
        h.add(big[:m])
        b = time.perf_counter() - t
        faiss.omp_set_num_threads(1)
        h.hnsw.efSearch = 100
        t = time.perf_counter()
        F = [h.search(q[None], 10)[1][0].tolist() for q in bq]
        hm = (time.perf_counter() - t) / len(bq) * 1e3
        print(f"{m:>7}: exact {ms:6.2f} ms, HNSW {hm:5.2f} ms, recall {recall(F, T):.3f}, build {b:.0f} s", flush=True)


if __name__ == "__main__":
    main()
