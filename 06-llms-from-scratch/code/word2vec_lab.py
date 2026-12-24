"""Lesson 6.5, word vectors. The sums of the lesson and a tiny made-up language were checked on a CPU.
The full lab on TinyStories has not been run yet.

    python code/word2vec_lab.py check                                 # hand sums and a toy language, no data needed
    python code/word2vec_lab.py train data/TinyStories-train.txt   # counts, skip-gram and subwords, 3 seeds
"""
import argparse
import itertools
import logging
import math
import re
import zlib
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)

GROUPS = {
    "animal": "cat dog bird fish rabbit bear mouse duck frog cow horse lion".split(),
    "food": "cake apple bread soup cheese cookie banana milk carrot pizza sandwich rice".split(),
    "colour": "red blue green yellow pink purple orange brown black white".split(),
    "family": "mom dad mommy daddy grandma grandpa sister brother aunt uncle".split(),
    "place": "park beach forest garden school kitchen store farm lake library".split(),
    "feeling": "happy sad angry scared excited proud tired surprised lonely worried".split(),
}
TOYS_X = "truck car robot train rocket sword football hammer".split()
TOYS_Y = "doll dress flower necklace ribbon tea kitchen dance".split()
HE = "he him his boy man dad father brother".split()
SHE = "she her hers girl woman mom mother sister".split()


# ---------------------------------------------------------------- text to ids

def split_words(text):
    return re.findall(r"[a-z]+", text.lower())


def make_vocab(texts, max_words, min_count=5):
    counts = Counter(w for t in texts for w in t)
    kept = [(w, c) for w, c in counts.most_common(max_words) if c >= min_count]
    return [w for w, _ in kept], np.array([c for _, c in kept], dtype=np.float64)


def make_stream(texts, words, counts, window, t, rng):
    """One long row of ids. Frequent words are thinned out. -1 fills the gap between two texts."""
    index = {w: i for i, w in enumerate(words)}
    keep = np.minimum(1.0, np.sqrt(t / (counts / counts.sum()))) if t else np.ones(len(words))
    gap = np.full(window, -1, dtype=np.int64)
    parts = [gap]
    for text in texts:
        ids = np.array([index[w] for w in text if w in index], dtype=np.int64)
        parts += [ids[rng.random(len(ids)) < keep[ids]], gap]
    return np.concatenate(parts)


def pair_counts(stream, window, size):
    """table[c, o] = how often o stands within `window` places of c."""
    table = np.zeros((size, size), dtype=np.float32)
    for step in range(1, window + 1):
        left, right = stream[:-step], stream[step:]
        ok = (left >= 0) & (right >= 0)
        np.add.at(table, (left[ok], right[ok]), 1)
    return table + table.T


def random_pairs(stream, window, n, rng):
    centre = rng.integers(window, len(stream) - window, n)
    step = rng.integers(1, window + 1, n) * rng.choice([-1, 1], n)
    c, o = stream[centre], stream[centre + step]
    ok = (c >= 0) & (o >= 0)
    return torch.from_numpy(c[ok]), torch.from_numpy(o[ok])


# ---------------------------------------------------------------- the count road

def shifted_ppmi_vectors(table, dim, k):
    """PMI - ln k, negatives set to 0, then squeezed to `dim` numbers per word."""
    total = table.sum()
    expected = table.sum(1, keepdims=True) @ table.sum(0, keepdims=True) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(table / expected) - math.log(k)
    ppmi = np.where(np.isfinite(pmi), np.maximum(pmi, 0), 0).astype(np.float32)
    torch.manual_seed(0)
    u, s, _ = torch.svd_lowrank(torch.from_numpy(ppmi), q=dim, niter=6)
    return (u * s.sqrt()).numpy()


# ---------------------------------------------------------------- the prediction road

def noise_distribution(counts, power=0.75):
    p = np.asarray(counts, dtype=np.float64) ** power
    return p / p.sum()


def negative_sampling_loss(v, u_true, u_false):
    """v [B, d], u_true [B, d], u_false [B, K, d]. One true pair against K drawn ones."""
    true_score = (v * u_true).sum(-1)
    false_score = torch.einsum("bd,bkd->bk", v, u_false)
    return -(F.logsigmoid(true_score) + F.logsigmoid(-false_score).sum(-1)).mean()


def char_ngrams(word, low=3, high=6):
    w = f"<{word}>"
    grams = [w[i:i + n] for n in range(low, high + 1) for i in range(len(w) - n + 1)]
    return list(dict.fromkeys(grams + [w]))


def bucket(gram, buckets):
    return zlib.crc32(gram.encode()) % buckets


class SkipGram(nn.Module):
    """Two tables: v for a word in the middle, u for a word next to it.

    With subwords, v is the mean of the vectors of the character pieces (fastText uses the same idea)."""

    def __init__(self, words, dim, buckets=0):
        super().__init__()
        self.words, self.buckets = words, buckets
        self.v = nn.EmbeddingBag(buckets or len(words), dim, mode="mean", sparse=True)
        self.u = nn.Embedding(len(words), dim, sparse=True)
        nn.init.uniform_(self.v.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.u.weight)
        self.pieces = [[bucket(g, buckets) for g in char_ngrams(w)] for w in words] if buckets else None

    def centre(self, ids):
        rows = [self.pieces[i] for i in ids.tolist()] if self.pieces else [[i] for i in ids.tolist()]
        starts = list(itertools.accumulate([0] + [len(r) for r in rows[:-1]]))
        flat = list(itertools.chain.from_iterable(rows))
        return self.v(torch.tensor(flat), torch.tensor(starts))

    def forward(self, c, o, negatives):
        return negative_sampling_loss(self.centre(c), self.u(o), self.u(negatives))

    @torch.no_grad()
    def vectors(self):
        return self.centre(torch.arange(len(self.words))).numpy()

    @torch.no_grad()
    def vector_of_unseen(self, word):
        if not self.buckets:
            raise KeyError(f"{word!r} is not in the vocabulary")
        ids = torch.tensor([bucket(g, self.buckets) for g in char_ngrams(word)])
        return self.v(ids, torch.tensor([0])).numpy()[0]


def train_skipgram(stream, words, counts, dim=100, window=5, k=5, steps=20_000, batch=2048,
                   lr=0.003, seed=0, buckets=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SkipGram(words, dim, buckets)
    optimizer = torch.optim.SparseAdam(list(model.parameters()), lr=lr)
    noise = torch.from_numpy(noise_distribution(counts))
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr * (1 - step / steps)
        c, o = random_pairs(stream, window, batch, rng)
        negatives = torch.multinomial(noise, len(c) * k, replacement=True).view(len(c), k)
        loss = model(c, o, negatives)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % max(1, steps // 5) == 0:
            log.info("  step %6d  loss %.3f", step, loss.item())
    return model


# ---------------------------------------------------------------- looking at vectors

def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def nearest(vectors, words, target, skip=(), top=5):
    scores = unit(vectors) @ unit(target)
    ranked = [(words[i], float(scores[i])) for i in np.argsort(-scores)]
    return [(w, s) for w, s in ranked if w not in skip][:top]


def analogy(vectors, words, a, b, c, allow_inputs=False, top=1):
    """a is to b as c is to ...? Nearest word to b - a + c."""
    v = {w: unit(vectors[words.index(w)]) for w in (a, b, c)}
    skip = () if allow_inputs else (a, b, c)
    return nearest(vectors, words, v[b] - v[a] + v[c], skip, top)


def group_score(vectors, words, rng=None):
    """Share of listed words whose nearest listed word is in the same group. rng shuffles the labels."""
    index = {w: i for i, w in enumerate(words)}
    items = [(index[w], g) for g, members in GROUPS.items() for w in members if w in index]
    x, labels = unit(vectors[[i for i, _ in items]]), np.array([g for _, g in items])
    if rng is not None:
        labels = rng.permutation(labels)
    sims = x @ x.T
    np.fill_diagonal(sims, -np.inf)
    return float((labels[sims.argmax(1)] == labels).mean())


def weat(sx, sy, draws=20_000, seed=0):
    """Effect size and one-sided p-value from the leanings s(w) of two word lists of equal size."""
    both, n = np.concatenate([sx, sy]), len(sx)
    if len(sy) != n:
        raise ValueError("the two target lists must have the same length")
    effect = (np.mean(sx) - np.mean(sy)) / np.std(both, ddof=1)
    if math.comb(2 * n, n) <= draws:
        sums = np.array([both[list(p)].sum() for p in itertools.combinations(range(2 * n), n)])
    else:
        rng = np.random.default_rng(seed)
        sums = np.array([both[rng.permutation(2 * n)[:n]].sum() for _ in range(draws)])
    return float(effect), float(np.mean(sums >= np.sum(sx) - 1e-12))


def leaning(vectors, words, targets, attributes_a, attributes_b):
    def rows(names):
        return unit(vectors[[words.index(w) for w in names if w in words]])
    t = rows(targets)
    return (t @ rows(attributes_a).T).mean(1) - (t @ rows(attributes_b).T).mean(1)


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def toy_language(n, rng):
    animals, machines = ["cat", "dog", "cow"], ["car", "bus", "van"]
    texts = []
    for _ in range(n):
        names, acts, ends = ((animals, ["drinks", "sleeps", "eats"], ["milk", "grass"]) if rng.random() < 0.5
                             else (machines, ["drives", "parks", "honks"], ["road", "fuel"]))
        texts.append(["the", str(rng.choice(names)), str(rng.choice(acts)), "the", str(rng.choice(ends))])
    return texts, animals, machines


def check():
    v = torch.tensor([[1.0, 0.0]], requires_grad=True)
    true, false = torch.tensor([[0.5, 0.5]]), torch.tensor([[[1.0, -1.0]]])
    loss = negative_sampling_loss(v, true, false)
    loss.backward()
    require(abs(loss.item() - 1.7873) < 1e-3, "negative sampling loss by hand")
    require(torch.allclose(v.grad, torch.tensor([[0.5423, -0.9198]]), atol=1e-3), "its gradient by hand")
    after = negative_sampling_loss(v - 0.5 * v.grad, true, false).item()
    require(abs(after - 1.2762) < 1e-3, "the loss after one step")

    require(np.allclose(noise_distribution([900, 90, 10]), [0.825, 0.147, 0.028], atol=1e-3), "noise shares")
    require(len(char_ngrams("where")) == 15, "15 pieces for 'where'")

    words = ["man", "woman", "king", "queen"]
    x = np.array([[3, 1, 0], [3, -1, 0], [3, 1, 4], [1, -2, 3]], dtype=float)
    target = x[2] - x[0] + x[1]
    require(nearest(x, words, target)[0][0] == "king", "with all words allowed, the answer is the input")
    require(nearest(x, words, target, skip=words[:3])[0][0] == "queen", "with inputs banned, it is queen")

    effect, p = weat([0.10, 0.06], [-0.08, -0.04])
    require(abs(effect - 1.665) < 1e-2 and abs(p - 1 / 6) < 1e-9, "effect size and p-value by hand")

    rng = np.random.default_rng(0)
    texts, animals, machines = toy_language(4000, rng)
    words, counts = make_vocab(texts, 100)
    stream = make_stream(texts, words, counts, window=2, t=None, rng=rng)
    table = pair_counts(stream, 2, len(words))
    require(table.sum() == 4000 * 14, "five words and a window of 2 give 14 pairs")
    trained = train_skipgram(stream, words, counts, dim=8, window=2, k=3, steps=600, batch=512, lr=0.02)
    pieces = train_skipgram(stream, words, counts, dim=8, window=2, k=3, steps=600, batch=512, lr=0.02,
                            buckets=5000)
    for name, x in (("counts", shifted_ppmi_vectors(table, 4, 1)), ("skip-gram", trained.vectors()),
                    ("subwords", pieces.vectors())):
        right = 0
        for group in (animals, machines):
            others = [w for w in words if w not in animals + machines]
            for w in group:
                right += nearest(x, words, x[words.index(w)], skip=[w] + others)[0][0] in group
        require(right == 6, f"{name}: the nearest name is always of the same kind")
    require(pieces.vector_of_unseen("cats").shape == (8,), "an unseen word gets a vector from its pieces")


# ---------------------------------------------------------------- the lab

def look(name, vectors, words):
    log.info("%s: same group %.3f", name, group_score(vectors, words))
    for w in ("cat", "happy", "hot", "bank"):
        if w in words:
            log.info("  near %-6s %s", w, ", ".join(n for n, _ in nearest(vectors, words, vectors[words.index(w)], [w])))
    for a, b, c in (("boy", "girl", "king"), ("man", "woman", "dad"), ("big", "bigger", "small")):
        if all(w in words for w in (a, b, c)):
            log.info("  %s : %s = %s : ?   inputs banned: %s   inputs allowed: %s   nearest to %s alone: %s", a, b, c,
                     analogy(vectors, words, a, b, c)[0][0], analogy(vectors, words, a, b, c, True)[0][0], c,
                     nearest(vectors, words, vectors[words.index(c)], (a, b, c))[0][0])
    x = [w for w in TOYS_X if w in words]
    y = [w for w in TOYS_Y if w in words]
    n = min(len(x), len(y))
    effect, p = weat(leaning(vectors, words, x[:n], HE, SHE), leaning(vectors, words, y[:n], HE, SHE))
    log.info("  leaning test on %d + %d words: effect %.2f, p %.4f", n, n, effect, p)


def train(args):
    with open(args.text, encoding="utf-8") as f:
        stories = f.read(args.mb * 1_000_000).split("<|endoftext|>")
    texts = [split_words(s) for s in stories]
    words, counts = make_vocab(texts, args.vocab)
    stream = make_stream(texts, words, counts, args.window, args.subsample, np.random.default_rng(0))
    log.info("%d stories, %d words in the vocabulary, %d words left after thinning",
             len(texts), len(words), int((stream >= 0).sum()))

    rng = np.random.default_rng(0)
    base = rng.normal(size=(len(words), args.dim))
    shuffled = [group_score(base, words, rng) for _ in range(1000)]
    log.info("same group by luck: middle 95%% from %.3f to %.3f", *np.quantile(shuffled, [0.025, 0.975]))

    look("counts", shifted_ppmi_vectors(pair_counts(stream, args.window, len(words)), args.dim, args.k), words)
    for seed in range(args.seeds):
        for name, buckets in (("skip-gram", 0), ("subwords", 200_000)):
            model = train_skipgram(stream, words, counts, args.dim, args.window, args.k, args.steps,
                                   seed=seed, buckets=buckets)
            vectors = model.vectors()
            look(f"{name}, seed {seed}", vectors, words)
            if buckets:
                for unseen in ("catlike", "unhappyish", "zorblax"):
                    close = nearest(vectors, words, model.vector_of_unseen(unseen))
                    log.info("  near %-10s %s", unseen, ", ".join(n for n, _ in close))


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("check")
    p = sub.add_parser("train")
    p.add_argument("text")
    p.add_argument("--mb", type=int, default=50)
    p.add_argument("--vocab", type=int, default=5000)
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--subsample", type=float, default=1e-3)
    p.add_argument("--steps", type=int, default=20_000)
    p.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    check() if args.what == "check" else train(args)


if __name__ == "__main__":
    main()
