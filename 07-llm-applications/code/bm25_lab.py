"""Keyword search from scratch, measured on the Cranfield collection."""
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "cranfield-trec-dataset")


# ---------- 1. Load ----------
def load(data):
    raw = (data / "cran.all.1400.xml").read_text()
    docs = {}
    for block in re.findall(r"<doc>(.*?)</doc>", raw, re.S):
        doc_id = int(re.search(r"<docno>(.*?)</docno>", block, re.S).group(1))
        docs[doc_id] = re.search(r"<text>(.*?)</text>", block, re.S).group(1).strip()

    raw = (data / "cran.qry.xml").read_text()
    titles = re.findall(r"<title>(.*?)</title>", raw, re.S)
    # The answer file numbers queries 1..225 by position, NOT by <num>.
    queries = {i: " ".join(t.split()) for i, t in enumerate(titles, start=1)}

    relevant = defaultdict(set)
    for line in (data / "cranqrel.trec.txt").read_text().splitlines():
        qid, _, doc_id, label = line.split()
        if int(label) > 0:
            relevant[int(qid)].add(int(doc_id))
    return docs, queries, dict(relevant)


# ---------- 2. Tokenize ----------
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# ---------- 3. BM25 with an inverted index ----------
class BM25:
    def __init__(self, docs, k1=1.2, b=0.75, tokenizer=tokenize):
        self.k1, self.b, self.tokenizer = k1, b, tokenizer
        self.postings = defaultdict(list)          # term -> [(doc_id, count), ...]
        self.length = {}
        for doc_id, text in docs.items():
            tokens = tokenizer(text)
            self.length[doc_id] = len(tokens)
            for term, count in Counter(tokens).items():
                self.postings[term].append((doc_id, count))
        self.n = len(docs)
        self.avg_len = sum(self.length.values()) / self.n

    def idf(self, term):
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def search(self, query, k=10):
        scores = defaultdict(float)
        for term in self.tokenizer(query):
            idf = self.idf(term)
            for doc_id, tf in self.postings.get(term, ()):
                norm = 1 - self.b + self.b * self.length[doc_id] / self.avg_len
                scores[doc_id] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


# ---------- 4. Two weaker scorers, for comparison ----------
class CountOverlap(BM25):
    """Add up how many times each query word appears. Nothing else."""
    def search(self, query, k=10):
        scores = defaultdict(float)
        for term in self.tokenizer(query):
            for doc_id, tf in self.postings.get(term, ()):
                scores[doc_id] += tf
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


class CountTimesIDF(BM25):
    """Same counts, but rare words weigh more."""
    def search(self, query, k=10):
        scores = defaultdict(float)
        for term in self.tokenizer(query):
            idf = self.idf(term)
            for doc_id, tf in self.postings.get(term, ()):
                scores[doc_id] += tf * idf
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))[:k]


# ---------- 5. Metrics ----------
def recall_at_k(ranked, rel, k=10):
    return len(set(ranked[:k]) & rel) / len(rel)


def mrr_at_k(ranked, rel, k=10):
    for position, doc_id in enumerate(ranked[:k], start=1):
        if doc_id in rel:
            return 1 / position
    return 0.0


def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(1 / math.log2(p + 1) for p, d in enumerate(ranked[:k], start=1) if d in rel)
    best = sum(1 / math.log2(p + 1) for p in range(1, min(len(rel), k) + 1))
    return dcg / best


def evaluate(engine, queries, relevant, k=10):
    rows = []
    for qid, text in queries.items():
        ranked = [d for d, _ in engine.search(text, k)]
        rel = relevant[qid]
        rows.append((recall_at_k(ranked, rel, k), mrr_at_k(ranked, rel, k), ndcg_at_k(ranked, rel, k)))
    return np.array(rows)


def show(name, rows):
    r, m, n = rows.mean(axis=0)
    print(f"{name:<34} recall@10 {r:.3f}   MRR@10 {m:.3f}   nDCG@10 {n:.3f}")


def bootstrap_diff(a, b, rounds=10_000, seed=0):
    """95% interval for the mean of (b - a), resampling queries."""
    diff = b - a
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), (rounds, len(diff)))].mean(axis=1)
    return diff.mean(), *np.percentile(means, [2.5, 97.5])


if __name__ == "__main__":
    docs, queries, relevant = load(DATA)
    print(f"{len(docs)} docs, {len(queries)} queries, "
          f"{np.mean([len(v) for v in relevant.values()]):.1f} relevant docs per query")
    bm25 = BM25(docs)
    print(f"{len(bm25.postings)} different terms, average length {bm25.avg_len:.0f} tokens\n")

    count, tfidf = CountOverlap(docs), CountTimesIDF(docs)
    results = {}
    for name, engine in [("count overlap", count), ("count x IDF", tfidf), ("BM25", bm25)]:
        results[name] = evaluate(engine, queries, relevant)
        show(name, results[name])

    print("\nTurn one part of BM25 off at a time")
    show("BM25, no length fix (b=0)", evaluate(BM25(docs, b=0), queries, relevant))
    show("BM25, full length fix (b=1)", evaluate(BM25(docs, b=1), queries, relevant))
    show("BM25, no saturation (k1=1000)", evaluate(BM25(docs, k1=1000), queries, relevant))
    show("BM25, seen or not seen (k1=0)", evaluate(BM25(docs, k1=0), queries, relevant))

    from nltk.stem import PorterStemmer
    stem = PorterStemmer().stem
    stemmed = BM25(docs, tokenizer=lambda t: [stem(w) for w in tokenize(t)])
    results["stemmed"] = evaluate(stemmed, queries, relevant)
    print()
    show("BM25 + stemming", results["stemmed"])
    d, lo, hi = bootstrap_diff(results["BM25"][:, 2], results["stemmed"][:, 2])
    print(f"stemming changes nDCG@10 by {d:+.3f}  (95% interval {lo:+.3f} to {hi:+.3f})")

    print("\nTune on odd queries, report on even queries (stemmed)")
    tok = stemmed.tokenizer
    odd = {q: t for q, t in queries.items() if q % 2}
    even = {q: t for q, t in queries.items() if q % 2 == 0}
    best = None
    for k1 in (0.6, 0.9, 1.2, 1.6, 2.0, 3.0):
        for b in (0.3, 0.5, 0.75, 0.9):
            stemmed.k1, stemmed.b = k1, b
            score = evaluate(stemmed, odd, relevant)[:, 2].mean()
            if best is None or score > best[0]:
                best = (score, k1, b)
    print(f"best on odd queries: k1={best[1]}, b={best[2]}, nDCG@10 {best[0]:.3f}")
    stemmed.k1, stemmed.b = 1.2, 0.75
    base = evaluate(stemmed, even, relevant)
    show("  even queries, defaults", base)
    stemmed.k1, stemmed.b = best[1], best[2]
    tuned = evaluate(stemmed, even, relevant)
    show("  even queries, tuned", tuned)
    d, lo, hi = bootstrap_diff(base[:, 2], tuned[:, 2])
    print(f"  tuning changes nDCG@10 by {d:+.3f}  (95% interval {lo:+.3f} to {hi:+.3f})")
