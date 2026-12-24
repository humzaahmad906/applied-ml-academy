"""Searching pages as pictures, with made-up pages. All three parts run on a CPU in seconds. For lesson 7-NEW-3.

python code/page_search_lab.py hand       # the two pages from the lesson
python code/page_search_lab.py size       # bytes per page and for a library of 20,000 pages
python code/page_search_lab.py compare    # one vector, MaxSim, and MaxSim after pooling

uv pip install numpy
"""
import argparse

import numpy as np

from bm25_lab import bootstrap_diff
from rag_tools_lab import maxsim, unit

VOCABULARY, NUMBERS = 200, 32          # different words in the made-up library, and numbers in one vector
NOISE = 0.5                            # length of the random part added to every vector, against 1 for the word


# ---------- 1. Pages ----------
def noisy(vectors, rng):
    """Add a random part of length about NOISE to each row, then make the rows length 1 again."""
    return unit(vectors + rng.normal(size=vectors.shape) * NOISE / np.sqrt(vectors.shape[1]))


def make_pages(n, patches, words, seed):
    """n pages of (patches, NUMBERS). Each page shows `words` different words, one patch each. The rest is background.
    Returns the pages, the word numbers on each page, and the clean vector of every word."""
    if words > patches:
        raise ValueError("a page cannot show more words than it has patches")
    rng = np.random.default_rng(seed)
    clean = unit(rng.normal(size=(VOCABULARY + 1, NUMBERS)))         # the last row is the background
    pages, contents = [], []
    for _ in range(n):
        shown = rng.choice(VOCABULARY, size=words, replace=False)
        kinds = np.full(patches, VOCABULARY)
        kinds[rng.choice(patches, size=words, replace=False)] = shown
        pages.append(noisy(clean[kinds], rng))
        contents.append(shown)
    return pages, contents, clean[:VOCABULARY]


def make_questions(contents, clean, n, words, seed):
    """Each question asks for a few words that stand together on exactly one page. Returns questions and pages."""
    rng = np.random.default_rng(seed)
    sets = [set(c.tolist()) for c in contents]
    questions, truths = [], []
    for _ in range(100 * n):
        page = int(rng.integers(len(contents)))
        asked = rng.choice(contents[page], size=words, replace=False)
        if sum(set(asked.tolist()) <= s for s in sets) == 1:         # otherwise two pages would be right
            questions.append(noisy(clean[asked], rng))
            truths.append(page)
        if len(questions) == n:
            return questions, truths
    raise ValueError("too few questions with one right page: use more words per question")


# ---------- 2. Three ways to store a page ----------
def one_vector(page):
    return unit(page.mean(axis=0))


def pool(page, factor):
    """Join the two most similar groups of patches, again and again, until 1/factor of the vectors is left."""
    sums, target = [v for v in page], max(1, len(page) // factor)
    while len(sums) > target:
        means = unit(np.stack(sums))
        likeness = np.einsum("ik,jk->ij", means, means)              # every cosine between two groups
        np.fill_diagonal(likeness, -np.inf)
        i, j = sorted(np.unravel_index(likeness.argmax(), likeness.shape))
        sums[i] = sums[i] + sums.pop(j)                              # a sum points the same way as the mean
    return unit(np.stack(sums))


def page_bytes(vectors, numbers, bytes_each):
    return vectors * numbers * bytes_each


# ---------- 3. Search ----------
def best_patches(question, page):
    """For each question token, the number of the patch that matches best. Mark these on the page."""
    return (question @ page.T).argmax(axis=1).tolist()


def rank_pages(question, pages):
    scores = np.array([maxsim(question, p) for p in pages])
    return np.argsort(-scores, kind="stable").tolist()


def hit_rate(rank, truths):
    """1 for each question whose right page comes first, else 0. The mean is the hit rate."""
    return np.array([float(r[0] == t) for r, t in zip(rank, truths, strict=True)])


# ---------- Parts ----------
def hand():
    question = np.array([[1, 0], [0, 1]], dtype=float)               # "torque", "M8"
    pages = {"A": np.array([[1, 0], [0, 1], [0, 0], [0, 0]], dtype=float),
             "B": np.array([[0.6, 0.8], [0, 0], [0, 0], [0.8, 0.6]])}
    for name, page in pages.items():
        print(f"page {name}: MaxSim {maxsim(question, page):.1f}, best patches {best_patches(question, page)}")


def size(library=20_000):
    rows = [("one vector of 384 numbers", 1, 384, 4), ("ColPali", 1030, 128, 2),
            ("ColPali patches pooled by 3", 1024 // 3 + 6, 128, 2), ("1,792 vectors of 2,048 numbers", 1792, 2048, 2)]
    for name, vectors, numbers, each in rows:
        b = page_bytes(vectors, numbers, each)
        print(f"{name:32} {b:>10,} bytes per page {b * library / 1e9:8.2f} GB for {library:,} pages")


def compare(args):
    pages, contents, clean = make_pages(args.pages, args.patches, args.words, args.seed)
    questions, truths = make_questions(contents, clean, args.questions, 3, args.seed + 1)
    stored = {"MaxSim, all patches": pages, "one vector": [one_vector(p)[None] for p in pages]}
    for factor in (2, 3, 6):
        stored[f"MaxSim, pooled by {factor}"] = [pool(p, factor) for p in pages]
    base = None
    for name, library in stored.items():
        asked = [one_vector(q)[None] for q in questions] if name == "one vector" else questions
        hits = hit_rate([rank_pages(q, library) for q in asked], truths)
        line = f"{name:22} {len(library[0]):3} vectors   right page first {hits.mean():.3f}"
        if base is None:
            base = hits
        else:
            line += "   against all patches {:+.3f} ({:+.3f} to {:+.3f})".format(*bootstrap_diff(base, hits))
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["hand", "size", "compare"])
    ap.add_argument("--pages", type=int, default=200)
    ap.add_argument("--patches", type=int, default=64)
    ap.add_argument("--words", type=int, default=10, help="words shown on each page")
    ap.add_argument("--questions", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.part == "compare":
        compare(args)
    else:
        {"hand": hand, "size": size}[args.part]()


if __name__ == "__main__":
    main()
