"""Not run yet. Rank fusion and a cross-encoder reranker on the 225 Cranfield questions.

uv pip install numpy sentence-transformers
python code/hybrid_lab.py path/to/cranfield-trec-dataset

Two small models are downloaded the first time. Works on cuda, mps and cpu.
"""
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from bm25_lab import BM25, load, mrr_at_k, ndcg_at_k, recall_at_k
from embeddings_lab import Vectorizer, compare, show, unit

EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER = "cross-encoder/ms-marco-MiniLM-L6-v2"
POOL = 100                                  # how many results each search hands to the fusion
DEPTHS = (20, 50, 100)                      # how many fused results the reranker reads
WEIGHTS = [w / 10 for w in range(11)]       # settings tried for weighted fusion
BLOCKS = 5


# ---------- 1. Fusion ----------
def rrf(rankings, k=60):
    """Each ranking is a list of ids, best first. Returns one list of ids, best first.
    On a tie, the id seen first wins, so the order of the rankings matters only for ties."""
    scores = {}
    for ranking in rankings:
        for place, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + place)
    return sorted(scores, key=scores.get, reverse=True)


def rescale(hits):
    """[(id, score), ...] -> {id: score between 0 and 1}"""
    if not hits:
        return {}
    values = [s for _, s in hits]
    low, high = min(values), max(values)
    return {d: (s - low) / (high - low) if high > low else 1.0 for d, s in hits}


def weighted(first, second, w):
    """w x first + (1 - w) x second, after rescaling. An id missing from a list gets 0 there."""
    a, b = rescale(first), rescale(second)
    scores = {d: w * a.get(d, 0.0) + (1 - w) * b.get(d, 0.0) for d in [*a, *b]}
    return sorted(scores, key=scores.get, reverse=True)


# ---------- 2. Reranking ----------
@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANKER, max_length=512)


def rerank(question, passages):
    """Indexes into passages, best first."""
    if not passages:
        return []
    scores = reranker().predict([(question, p) for p in passages], show_progress_bar=False)
    return np.argsort(-np.asarray(scores), kind="stable").tolist()


# ---------- 3. Three searches with the same shape: text in, [(id, score), ...] out ----------
def vector_search(ids, doc_vectors, embed):
    def search(text):
        sims = doc_vectors @ embed(text)
        top = np.argsort(-sims, kind="stable")[:POOL]
        return [(int(ids[i]), float(sims[i])) for i in top]
    return search


def build_searches(docs):
    ids, texts = np.array(list(docs)), list(docs.values())
    bm25 = BM25(docs)

    vec = Vectorizer(bm25)
    X = vec(texts)
    W = np.linalg.svd(X, full_matrices=False)[2][:128].T
    lsa = vector_search(ids, unit(X @ W), lambda text: unit(vec([text]) @ W)[0])

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDER)

    def encode(batch):
        return model.encode(batch, normalize_embeddings=True, show_progress_bar=False)

    lengths = [len(x) for x in model.tokenizer(texts, truncation=False)["input_ids"]]
    print(f"{sum(n > model.max_seq_length for n in lengths)} of {len(texts)} papers are longer than "
          f"{model.max_seq_length} tokens and get cut by the embedder")
    minilm = vector_search(ids, encode(texts), lambda text: encode([text])[0])
    return {"BM25": lambda text: bm25.search(text, POOL), "LSA": lsa, "MiniLM": minilm}


# ---------- 4. Measuring ----------
def measure(rankings, qids, relevant):
    """One row per question: recall@10, MRR@10, nDCG@10, recall@100."""
    return np.array([(recall_at_k(r, relevant[q]), mrr_at_k(r, relevant[q]),
                      ndcg_at_k(r, relevant[q]), recall_at_k(r, relevant[q], 100))
                     for q, r in zip(qids, rankings)])


def timed(function, inputs):
    """Run one input at a time. Returns the results and the milliseconds for each."""
    function(inputs[0])                     # warm-up: the first call is always slower
    results, ms = [], []
    for x in inputs:
        start = time.perf_counter()
        results.append(function(x))
        ms.append(1000 * (time.perf_counter() - start))
    return results, np.array(ms)


def show_time(name, ms):
    print(f"   {name:<41} median {np.median(ms):8.2f} ms   95th percentile {np.percentile(ms, 95):8.2f} ms")


def held_out_weight(first, second, qids, relevant):
    """For each block of questions, pick the weight on the other blocks. Neighbours stay together."""
    block = np.arange(len(qids)) * BLOCKS // len(qids)
    rankings = {w: [weighted(a, b, w) for a, b in zip(first, second)] for w in WEIGHTS}
    ndcg = {w: measure(r, qids, relevant)[:, 2] for w, r in rankings.items()}
    picked = [max(WEIGHTS, key=lambda w: ndcg[w][block != b].mean()) for b in range(BLOCKS)]
    return [rankings[picked[b]][i] for i, b in enumerate(block)], picked


def main():
    docs, queries, relevant = load(Path(sys.argv[1] if len(sys.argv) > 1 else "cranfield-trec-dataset"))
    qids, questions = list(queries), list(queries.values())

    print("--- 1. Each search alone")
    hits, ids_only, rows, ms = {}, {}, {}, {}
    for name, search in build_searches(docs).items():
        hits[name], ms[name] = timed(search, questions)
        ids_only[name] = [[d for d, _ in h] for h in hits[name]]
        rows[name] = measure(ids_only[name], qids, relevant)
        show(name, rows[name])
        show_time("one question", ms[name])
    print("check: lesson 7.7 has nDCG@10 0.349 for BM25 and 0.403 for LSA")

    print("\n--- 2. Fusion of pairs")
    fused = {}
    for a, b in (("BM25", "LSA"), ("BM25", "MiniLM"), ("LSA", "MiniLM")):
        name = f"RRF {a} + {b}"
        fused[name], took = timed(rrf, list(zip(ids_only[a], ids_only[b])))
        rows[name] = measure(fused[name], qids, relevant)
        show(name, rows[name])
        show_time("the fusion step alone", took)
        for part in (a, b):
            compare(f"against {part}", rows[part], rows[name])
        lists, picked = held_out_weight(hits[a], hits[b], qids, relevant)
        w_rows = measure(lists, qids, relevant)
        show(f"weighted {a} + {b}, weight held out", w_rows)
        print(f"   weight on {a}, picked for each block: {picked}")
        compare("weighted against RRF", rows[name], w_rows)

    # Fixed before the run: the shortlist comes from BM25 + MiniLM with RRF, k = 60.
    base = "RRF BM25 + MiniLM"
    print(f"\n--- 3. Rerank the top of: {base}")
    show("no reranking", rows[base])
    for depth in DEPTHS:
        short = [r[:depth] for r in fused[base]]
        orders, took = timed(lambda x: rerank(x[0], [docs[d] for d in x[1]]), list(zip(questions, short)))
        final = [[s[i] for i in order] for s, order in zip(short, orders)]
        new = measure(final, qids, relevant)
        show(f"reranked top {depth}", new)
        show_time("the reranking step alone", took)
        compare("against no reranking", rows[base], new)
        # The best any reranker could do: put every relevant paper in the shortlist first.
        perfect = [sorted(s, key=lambda d: d not in relevant[q]) for q, s in zip(qids, short)]
        inside = np.mean([len(set(s) & relevant[q]) / len(relevant[q]) for q, s in zip(qids, short)])
        print(f"   relevant papers in the shortlist {inside:.3f}, "
              f"so nDCG@10 can reach at most {measure(perfect, qids, relevant)[:, 2].mean():.3f}")

    print(f"\n--- 4. Relevant papers that never entered the top {DEPTHS[-1]}")
    missed = [relevant[q] - set(r[:DEPTHS[-1]]) for q, r in zip(qids, fused[base])]
    print(f"{sum(bool(m) for m in missed)} of {len(qids)} questions lose at least one relevant paper; "
          f"{sum(m == relevant[q] for q, m in zip(qids, missed))} lose all of them")
    worst = max(range(len(qids)), key=lambda i: len(missed[i]) / len(relevant[qids[i]]))
    print(f"question {qids[worst]}: {questions[worst]}")
    for d in sorted(missed[worst])[:3]:
        print(f"   [missed {d}] {' '.join(docs[d].split())[:200]}")


if __name__ == "__main__":
    main()
