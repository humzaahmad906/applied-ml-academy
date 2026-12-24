"""Lesson 6.2: count-based language models. The full lab has not been run yet.

Usage, from the course folder:
    python code/bigram_lab.py data/TinyStories-train.txt data/TinyStories-valid.txt
    python code/bigram_lab.py TRAIN VALID --tokenizer data/tokenizer.json   (after lesson 6.3)

Other lessons import bigram_perplexity.
"""
import argparse
import math

import numpy as np

END = "<|endoftext|>"
ALPHAS = (10.0, 1.0, 0.1, 0.01, 0.001)


def bigram_counts(ids, vocab_size):
    """Table of shape [V, V]: how often token b came right after token a."""
    ids = np.asarray(ids, dtype=np.int64)
    pair_codes = ids[:-1] * vocab_size + ids[1:]
    counts = np.bincount(pair_codes, minlength=vocab_size * vocab_size)
    return counts.reshape(vocab_size, vocab_size)


def bigram_nll(counts, ids, alpha):
    """Surprise, in nats, of every token in ids except the first."""
    ids = np.asarray(ids, dtype=np.int64)
    left, right = ids[:-1], ids[1:]
    vocab_size = counts.shape[0]
    row_totals = counts.sum(axis=1)
    top = counts[left, right] + alpha
    bottom = row_totals[left] + alpha * vocab_size
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.log(top / bottom)


def bigram_perplexity(train_ids: list[int], val_ids: list[int], vocab_size: int,
                      alpha: float = 1.0) -> float:
    """Fit an add-alpha bigram on train_ids and return its perplexity on val_ids."""
    counts = bigram_counts(train_ids, vocab_size)
    return math.exp(bigram_nll(counts, val_ids, alpha).mean())


def unigram_nll(train_ids, ids, vocab_size, alpha=1.0):
    """The same measure for a model that ignores the previous token."""
    counts = np.bincount(np.asarray(train_ids), minlength=vocab_size) + alpha
    return -np.log(counts / counts.sum())[np.asarray(ids)[1:]]


def sample_bigram(counts, start_id, n_tokens, alpha, seed=0):
    """Write n_tokens tokens, each drawn from the row of the one before."""
    rng = np.random.default_rng(seed)
    out = [start_id]
    for _ in range(n_tokens):
        row = counts[out[-1]] + alpha
        out.append(int(rng.choice(len(row), p=row / row.sum())))
    return out


def story_range(nll, story_lengths, n_draws=1000, seed=0):
    """Middle 95% of perplexity when whole stories are redrawn with replacement."""
    edges = np.concatenate([[0], np.cumsum(story_lengths)])
    sums = np.array([nll[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])
    lengths = np.asarray(story_lengths)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        pick = rng.integers(0, len(sums), len(sums))
        draws.append(math.exp(sums[pick].sum() / lengths[pick].sum()))
    return np.percentile(draws, [2.5, 97.5])


def read_stories(path, max_bytes=None):
    """Read a file and cut it into stories. A cut-off last story is dropped."""
    with open(path, "rb") as f:
        data = f.read() if max_bytes is None else f.read(max_bytes)
    stories = data.decode("utf-8", errors="ignore").split(END)
    if max_bytes is not None and len(stories) > 1:
        stories = stories[:-1]
    return [s.strip() for s in stories if s.strip()]


def make_encoder(tokenizer_path):
    """Return (encode one story, vocabulary size, id of the end marker, decode)."""
    if tokenizer_path is None:
        # Bytes 0 to 255, plus one extra id for the end of a story.
        return (lambda s: list(s.encode("utf-8")), 257, 256,
                lambda ids: bytes(i for i in ids if i < 256).decode("utf-8", errors="replace"))
    from tokenizer_lab import decode, encode, load
    vocab, merges = load(tokenizer_path)
    end_id = next(i for i, b in vocab.items() if b == END.encode())
    return (lambda s: encode(s, vocab, merges, [END]), len(vocab), end_id,
            lambda ids: decode(ids, vocab))


def to_stream(stories, encode_one, end_id):
    """One long list: marker, story, marker, story, ..., marker. Also story lengths."""
    ids, lengths = [end_id], []
    for story in stories:
        piece = encode_one(story) + [end_id]
        ids.extend(piece)
        lengths.append(len(piece))
    return ids, lengths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("valid")
    parser.add_argument("--tokenizer")
    parser.add_argument("--train-mb", type=int, default=50)
    args = parser.parse_args()

    encode_one, vocab_size, end_id, decode_ids = make_encoder(args.tokenizer)
    stories = read_stories(args.train, args.train_mb * 1_000_000)
    cut = int(0.95 * len(stories))
    fit_ids, _ = to_stream(stories[:cut], encode_one, end_id)
    dev_ids, _ = to_stream(stories[cut:], encode_one, end_id)
    val_ids, val_lengths = to_stream(read_stories(args.valid), encode_one, end_id)
    print(f"vocabulary {vocab_size}, train tokens {len(fit_ids):,}, "
          f"validation tokens {len(val_ids):,}")

    counts = bigram_counts(fit_ids, vocab_size)
    dev = {a: math.exp(bigram_nll(counts, dev_ids, a).mean()) for a in ALPHAS}
    for a, value in dev.items():
        print(f"alpha {a:<6} perplexity on the tuning stories {value:.3f}")
    best = min(dev, key=dev.get)

    unseen = np.mean(counts[np.array(val_ids[:-1]), np.array(val_ids[1:])] == 0)
    print(f"share of validation pairs never seen in training: {unseen:.5f}")

    rows = {
        "uniform": np.full(len(val_ids) - 1, math.log(vocab_size)),
        "unigram": unigram_nll(fit_ids, val_ids, vocab_size),
        "bigram, alpha 1": bigram_nll(counts, val_ids, 1.0),
        f"bigram, alpha {best}": bigram_nll(counts, val_ids, best),
    }
    for name, nll in rows.items():
        low, high = story_range(nll, val_lengths)
        print(f"{name:22} perplexity {math.exp(nll.mean()):9.3f}  range {low:.3f} to {high:.3f}")

    print(decode_ids(sample_bigram(counts, end_id, 200, best)[1:]))


if __name__ == "__main__":
    main()
