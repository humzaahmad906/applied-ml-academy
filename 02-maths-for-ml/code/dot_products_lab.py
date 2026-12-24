"""Lesson 2.2 lab. Run on 24 December 2026: all checks passed.

It checks the hand examples, then compares distance, dot product and cosine
as ways to find texts on the same topic. The word counts are generated.

Run it yourself: python code/dot_products_lab.py
"""

import numpy as np


def cosine(a, b):
    """Cosine of the angle between two vectors that are not zero."""
    lengths = np.linalg.norm(a) * np.linalg.norm(b)
    if lengths == 0:
        raise ValueError("a zero vector has no direction, so no angle")
    return float(a @ b / lengths)


def project(a, b):
    """The point nearest to a on the line through 0 and b."""
    if not np.any(b):
        raise ValueError("a zero vector does not define a line")
    return (a @ b) / (b @ b) * b


def cosine_search(query, docs, k=10):
    """Best k rows of docs (n, d) for query (d,), and their cosines.

    Rows of zeros have no direction, so they are never returned.
    """
    query_length = np.linalg.norm(query)
    if query_length == 0:
        raise ValueError("the query is a zero vector")
    lengths = np.linalg.norm(docs, axis=1)
    usable = np.flatnonzero(lengths > 0)
    scores = docs[usable] @ query / (lengths[usable] * query_length)
    order = np.argsort(-scores, kind="stable")[:k]
    return usable[order], scores[order]


def check_hand_examples():
    query = np.array([2.0, 1.0, 0.0])
    long_same = np.array([6.0, 3.0, 0.0])
    other = np.array([2.0, 0.0, 2.0])
    assert np.isclose(np.linalg.norm(query - long_same), 4.472, atol=1e-3)
    assert np.isclose(np.linalg.norm(query - other), 2.236, atol=1e-3)
    assert np.isclose(cosine(query, long_same), 1.0)
    assert np.isclose(cosine(query, other), 0.632, atol=1e-3)

    a, b = np.array([3.0, 4.0]), np.array([2.0, 1.0])
    shadow = project(a, b)
    assert np.allclose(shadow, [4, 2])
    assert np.allclose(a - shadow, [-1, 2])
    assert np.isclose((a - shadow) @ b, 0)

    u, v = query / np.linalg.norm(query), other / np.linalg.norm(other)
    assert np.isclose(np.sum((u - v) ** 2), 2 - 2 * cosine(query, other))

    docs = np.array([other, np.zeros(3), long_same])
    assert cosine_search(query, docs)[0].tolist() == [2, 0]
    print("hand examples agree with the lesson")


def make_texts(topics, lengths, rng):
    """One text per length: a random topic, then words drawn from that topic."""
    labels = rng.integers(0, len(topics), len(lengths))
    counts = [rng.multinomial(n, topics[t]) for n, t in zip(lengths, labels, strict=True)]
    return np.array(counts, dtype=float), labels


def top_by_method(query, docs):
    """Row of the best document under each of the three rules."""
    return {
        "distance": int(np.argmin(np.linalg.norm(docs - query, axis=1))),
        "dot product": int(np.argmax(docs @ query)),
        "cosine": int(cosine_search(query, docs, k=1)[0][0]),
    }


def middle_95(values, rng, rounds=10_000):
    """Bootstrap range for a mean (explained in lesson 2.14)."""
    n = len(values)
    means = [values[rng.integers(0, n, n)].mean() for _ in range(rounds)]
    return np.percentile(means, [2.5, 97.5])


def compare(name, topics, doc_lengths, rng, n_queries=300):
    docs, doc_labels = make_texts(topics, doc_lengths, rng)
    queries, query_labels = make_texts(topics, np.full(n_queries, 10), rng)
    best = [top_by_method(q, docs) for q in queries]
    right = {
        method: (doc_labels[[row[method] for row in best]] == query_labels).astype(float)
        for method in best[0]
    }
    print(name)
    for method, hits in right.items():
        print(f"  {method}: right topic in first place {hits.mean():.1%}")
    for method in ("distance", "dot product"):
        low, high = middle_95(right["cosine"] - right[method], np.random.default_rng(1))
        print(f"  cosine minus {method}, 95% range: {low:+.1%} to {high:+.1%}")


def main():
    check_hand_examples()
    rng = np.random.default_rng(0)
    topics = rng.dirichlet(np.full(40, 0.5), size=5)     # 5 topics, 40 words
    compare("all documents have 100 words", topics, np.full(400, 100), rng)
    mixed = np.exp(rng.uniform(np.log(10), np.log(2000), 400)).astype(int)
    compare("documents have 10 to 2,000 words", topics, mixed, rng)


if __name__ == "__main__":
    main()
