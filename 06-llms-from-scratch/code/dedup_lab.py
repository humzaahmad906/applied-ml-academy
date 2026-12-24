"""Lesson 6.22: data for pretraining. The lab in this file has not been run yet; only `check` was tried.

From the code/ folder:
    python code/dedup_lab.py check                    # hand sums and toy inputs
    python code/dedup_lab.py run                      # planted near-copies in TinyStories, two (b, r) settings
    python code/dedup_lab.py rules                    # how many stories each Gopher rule would drop
"""
import argparse
import hashlib
import logging
import math
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

END = "<|endoftext|>"
WORD = re.compile(r"[a-z0-9']+")
PRIME = (1 << 31) - 1          # hashes live below this, so a * x stays inside 64 bits
SETTINGS = [(20, 5), (14, 8)]  # (bands, rows); the second is FineWeb's


# ---------------------------------------------------------------- near-duplicates

def shingles(text, n=5):
    """The set of word n-grams. A text shorter than n words is one shingle."""
    words = WORD.findall(text.lower())
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def make_hashers(num_hashes, seed=0):
    """num_hashes random functions h(x) = (a x + b) mod p, one row per function."""
    rng = np.random.default_rng(seed)
    a = rng.integers(1, PRIME, size=num_hashes, dtype=np.uint64)
    b = rng.integers(0, PRIME, size=num_hashes, dtype=np.uint64)
    return a, b


def base_hash(shingle):
    """A fixed 64-bit hash of a string, reduced below the prime. Python's hash() changes per run."""
    return int.from_bytes(hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "little") % PRIME


def minhash(shingle_set, hashers):
    """The signature: for each hash function, the smallest value over the set."""
    a, b = hashers
    x = np.fromiter((base_hash(s) for s in shingle_set), dtype=np.uint64, count=len(shingle_set))
    return ((a[:, None] * x[None, :] + b[:, None]) % PRIME).min(axis=1)


def candidate_probability(s, bands, rows):
    """Chance that two documents with Jaccard s agree on all rows of at least one band."""
    return 1 - (1 - s ** rows) ** bands


def threshold(bands, rows):
    """Roughly where the S-curve is steepest."""
    return (1 / bands) ** (1 / rows)


def lsh_candidates(signatures, bands, rows):
    """Pairs (i, j), i < j, that share a whole band. signatures: [n_docs, >= bands * rows]."""
    pairs = set()
    for band in range(bands):
        buckets = defaultdict(list)
        for doc, row in enumerate(signatures[:, band * rows:(band + 1) * rows]):
            buckets[row.tobytes()].append(doc)
        for docs in buckets.values():
            pairs.update((docs[i], docs[j]) for i in range(len(docs)) for j in range(i + 1, len(docs)))
    return pairs


def clusters(n, pairs):
    """Union-find: documents joined by any chain of pairs end up in one cluster."""
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in pairs:
        parent[root(i)] = root(j)
    groups = defaultdict(list)
    for i in range(n):
        groups[root(i)].append(i)
    return list(groups.values())


def exact_key(text):
    """Exact duplicates after folding case and spaces."""
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- filters

STOP_WORDS = {"the", "be", "to", "of", "and", "that", "have", "with"}
BULLETS = ("*", "-", "•", "‣", "◦")


def gopher_rules(text):
    """The names of the Gopher quality rules (Rae et al. 2021, appendix A) that this text breaks."""
    words = text.split()
    lines = [line for line in text.splitlines() if line.strip()] or [text]
    failed = []
    if not 50 <= len(words) <= 100_000:
        failed.append("word count")
    if words and not 3 <= sum(len(w) for w in words) / len(words) <= 10:
        failed.append("mean word length")
    if words and (text.count("#") / len(words) > 0.1
                  or (text.count("...") + text.count("…")) / len(words) > 0.1):
        failed.append("symbols")
    if sum(line.lstrip().startswith(BULLETS) for line in lines) / len(lines) > 0.9:
        failed.append("bullets")
    if sum(line.rstrip().endswith(("...", "…")) for line in lines) / len(lines) > 0.3:
        failed.append("ellipsis lines")
    if words and sum(any(c.isalpha() for c in w) for w in words) / len(words) < 0.8:
        failed.append("alphabetic words")
    if len(STOP_WORDS & {w.lower().strip(".,!?;:\"'") for w in words}) < 2:
        failed.append("stop words")
    return failed


EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")


def mask_pii(text):
    """Replace e-mail and IPv4 addresses with placeholders. Returns (text, count)."""
    text, n_email = EMAIL.subn("<EMAIL>", text)
    text, n_ip = IPV4.subn("<IP>", text)
    return text, n_email + n_ip


def contaminated(doc, test_ngrams, n=13):
    """True if the document shares any word n-gram with the test set (the GPT-3 rule)."""
    words = WORD.findall(doc.lower())
    return any(" ".join(words[i:i + n]) in test_ngrams for i in range(len(words) - n + 1))


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise AssertionError(name)
    log.info("ok   %s", name)


def check():
    require(round(candidate_probability(0.8, 20, 5), 4) == 0.9996, "b 20, r 5: s 0.8 -> 0.9996")
    require(round(candidate_probability(0.5, 20, 5), 4) == 0.4701, "s 0.5 -> 0.4701")
    require(round(candidate_probability(0.3, 20, 5), 4) == 0.0475, "s 0.3 -> 0.0475")
    require(round(threshold(20, 5), 3) == 0.549, "threshold 0.549")
    require(round(threshold(14, 8), 3) == 0.719, "FineWeb's 14 x 8: threshold 0.719")

    a, b = set("abcd"), set("bcde")
    require(jaccard(a, b) == 0.6, "toy Jaccard 3/5")
    require(shingles("the cat sat on the mat", n=5) == {"the cat sat on the", "cat sat on the mat"},
            "two 5-grams from six words")

    # The MinHash estimate of a known Jaccard, with many hashes.
    x = {f"w{i}" for i in range(300)}
    y = {f"w{i}" for i in range(100, 400)}                      # 200 shared of 400: J = 0.5
    hashers = make_hashers(4000, seed=1)
    estimate = float(np.mean(minhash(x, hashers) == minhash(y, hashers)))
    require(abs(estimate - 0.5) < 4 * math.sqrt(0.25 / 4000), "MinHash agreement estimates J = 0.5")

    hashers = make_hashers(100)
    sig = np.stack([minhash(s, hashers) for s in (x, x, {"other"})])
    require((0, 1) in lsh_candidates(sig, 20, 5), "identical sets are always candidates")
    require(sorted(map(sorted, clusters(4, {(0, 1), (1, 2)}))) == [[0, 1, 2], [3]], "clusters join chains")

    require(mask_pii("mail ann@example.com from 192.168.0.1")[1] == 2, "one e-mail and one IP masked")
    require(mask_pii("version 1.2.3 and 300.1.1.1")[1] == 0, "a version number is not an IP")
    story = " ".join(["Tom and the dog went to the park with a ball."] * 6)
    require(gopher_rules(story) == [], "a plain story passes every rule")
    require("word count" in gopher_rules("Tom ran home."), "a ten-word text fails the word count")
    test = {" ".join(f"t{i}" for i in range(13))}
    require(contaminated("x " + " ".join(f"t{i}" for i in range(13)), test), "a shared 13-gram is caught")
    log.info("all checks passed")


# ---------------------------------------------------------------- the lab

def read_stories(path, limit):
    stories, current = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if END in line:
                text = "".join(current).strip()
                if text:
                    stories.append(text)
                    if len(stories) == limit:
                        break
                current = []
            else:
                current.append(line)
    return stories


def mutate(text, rate, vocabulary, rng):
    """Replace a share of the words with random words from the corpus."""
    words = text.split()
    for i in rng.sample(range(len(words)), k=round(rate * len(words))):
        words[i] = rng.choice(vocabulary)
    return " ".join(words)


def run(args):
    rng = random.Random(args.seed)
    stories = read_stories(args.train, args.stories)
    vocabulary = sorted({w for s in stories[:2000] for w in s.split()})
    originals = rng.sample(range(len(stories)), args.planted)
    planted = {}                                                 # copy index -> original index
    for k, i in enumerate(originals):
        rate = args.rates[k % len(args.rates)]
        planted[len(stories)] = i
        stories.append(mutate(stories[i], rate, vocabulary, rng))
    log.info("%d stories, %d of them planted copies", len(stories), len(planted))

    exact = defaultdict(list)
    for i, s in enumerate(stories):
        exact[exact_key(s)].append(i)
    log.info("exact duplicate groups: %d", sum(len(v) > 1 for v in exact.values()))

    sets = [shingles(s) for s in stories]
    hashers = make_hashers(max(b * r for b, r in SETTINGS), seed=args.seed)
    signatures = np.stack([minhash(s, hashers) for s in sets])
    truth = {c: jaccard(sets[c], sets[o]) for c, o in planted.items()}

    for bands, rows in SETTINGS:
        pairs = lsh_candidates(signatures, bands, rows)
        log.info("b %d, r %d (threshold %.3f): %d candidate pairs to check",
                 bands, rows, threshold(bands, rows), len(pairs))
        caught = {c for c, o in planted.items() if (min(c, o), max(c, o)) in pairs}
        for low in np.arange(0.0, 1.0, 0.1):
            in_bin = [c for c, s in truth.items() if low <= s < low + 0.1 or (low >= 0.9 and s == 1.0)]
            if not in_bin:
                continue
            mean_s = float(np.mean([truth[c] for c in in_bin]))
            share = sum(c in caught for c in in_bin) / len(in_bin)
            log.info("  planted J %.1f-%.1f: %4d pairs, caught %.3f, theory %.3f at mean J %.3f",
                     low, low + 0.1, len(in_bin), share, candidate_probability(mean_s, bands, rows), mean_s)
        planted_pairs = {(min(c, o), max(c, o)) for c, o in planted.items()}
        natural = [jaccard(sets[i], sets[j]) for i, j in pairs - planted_pairs]
        if natural:
            above = sum(s >= threshold(bands, rows) for s in natural)
            log.info("  other candidates: %d, of which %d really are above the threshold", len(natural), above)
        groups = clusters(len(stories), [p for p in pairs if jaccard(sets[p[0]], sets[p[1]]) >= args.keep_below])
        log.info("  after checking pairs at J >= %.2f: %d stories would be removed",
                 args.keep_below, sum(len(g) - 1 for g in groups))


def rules(args):
    stories = read_stories(args.train, args.stories)
    counts = defaultdict(int)
    for s in stories:
        for name in gopher_rules(s):
            counts[name] += 1
    log.info("%d stories; dropped by each rule: %s", len(stories), dict(counts))


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    for name in ("run", "rules"):
        p = sub.add_parser(name)
        p.add_argument("--train", default="data/TinyStories-train.txt")
        p.add_argument("--stories", type=int, default=20_000)
        p.add_argument("--seed", type=int, default=0)
    r = sub.choices["run"]
    r.add_argument("--planted", type=int, default=1_000)
    r.add_argument("--rates", type=float, nargs="+", default=[0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3])
    r.add_argument("--keep-below", type=float, default=0.7)
    args = parser.parse_args()
    {"check": lambda _: check(), "run": run, "rules": rules}[args.command](args)


if __name__ == "__main__":
    main()
