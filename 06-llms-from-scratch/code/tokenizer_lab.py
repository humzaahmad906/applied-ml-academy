"""Lesson 6.2: a byte-level BPE tokenizer. The full lab has not been run yet.

Usage, from the code/ folder (pip install regex):
    python tokenizer_lab.py ../data/TinyStories-train.txt ../data/TinyStories-valid.txt

Other lessons import train_bpe, encode, decode, save and load.
Ids: 0 to 255 are the bytes, then one id per merge in order, then the special tokens.
"""
import argparse
import inspect
import json
from collections import Counter, defaultdict

import regex

END = "<|endoftext|>"
# GPT-2's rule for cutting text into chunks before any merging.
PATTERN = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")

# Article 1 of the Universal Declaration of Human Rights: one meaning, four languages.
SAMPLES = {
    "English": "All human beings are born free and equal in dignity and rights. They are "
               "endowed with reason and conscience and should act towards one another in a "
               "spirit of brotherhood.",
    "Spanish": "Todos los seres humanos nacen libres e iguales en dignidad y derechos y, "
               "dotados como están de razón y conciencia, deben comportarse fraternalmente "
               "los unos con los otros.",
    "Russian": "Все люди рождаются свободными и равными в своем достоинстве и правах. Они "
               "наделены разумом и совестью и должны поступать в отношении друг друга в духе "
               "братства.",
    "Hindi": "सभी मनुष्यों को गौरव और अधिकारों के मामले में जन्मजात स्वतन्त्रता और समानता प्राप्त है । "
             "उन्हें बुद्धि और अन्तरात्मा की देन प्राप्त है और परस्पर उन्हें भाईचारे के भाव से बर्ताव करना चाहिए ।",
}


def split_special(text, special_tokens):
    """Cut the text so that each special token stands alone. Longest name first."""
    if not special_tokens:
        return [text]
    names = sorted(special_tokens, key=len, reverse=True)
    return regex.split("(" + "|".join(regex.escape(n) for n in names) + ")", text)


def merge_ids(ids, pair, new_id):
    """Replace every occurrence of pair in ids, left to right."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train_bpe(text: str, vocab_size: int,
              special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[int, int]]]:
    """Learn merges until the vocabulary, special tokens included, has vocab_size entries."""
    if vocab_size < 256 + len(special_tokens):
        raise ValueError("vocab_size must hold 256 bytes and the special tokens")
    chunk_counts = Counter()
    for part in split_special(text, special_tokens):
        if part not in special_tokens:
            chunk_counts.update(m.group() for m in PATTERN.finditer(part))
    words = [list(chunk.encode("utf-8")) for chunk in chunk_counts]
    freqs = list(chunk_counts.values())

    pair_counts = Counter()
    where = defaultdict(set)                       # pair -> numbers of the words that hold it
    for w, (ids, freq) in enumerate(zip(words, freqs)):
        for pair in zip(ids, ids[1:]):
            pair_counts[pair] += freq
            where[pair].add(w)

    vocab = {i: bytes([i]) for i in range(256)}
    merges = []
    for _ in range(vocab_size - 256 - len(special_tokens)):
        if not pair_counts:
            break
        best = max(pair_counts, key=lambda p: (pair_counts[p], vocab[p[0]], vocab[p[1]]))
        new_id = 256 + len(merges)
        merges.append(best)
        vocab[new_id] = vocab[best[0]] + vocab[best[1]]
        for w in where.pop(best):
            old = words[w]
            new = merge_ids(old, best, new_id)
            if len(new) == len(old):               # a stale entry: the pair is gone already
                continue
            for pair in zip(old, old[1:]):
                pair_counts[pair] -= freqs[w]
                if pair_counts[pair] == 0:
                    del pair_counts[pair]
            for pair in zip(new, new[1:]):
                pair_counts[pair] += freqs[w]
                where[pair].add(w)
            words[w] = new

    for name in special_tokens:
        vocab[len(vocab)] = name.encode("utf-8")
    return vocab, merges


def encode_chunk(chunk, rank):
    """Apply the earliest learned merge that fits, again and again."""
    ids = list(chunk.encode("utf-8"))
    while len(ids) > 1:
        pair = min(zip(ids, ids[1:]), key=lambda p: rank.get(p, float("inf")))
        if pair not in rank:
            break
        ids = merge_ids(ids, pair, 256 + rank[pair])
    return ids


def encode(text: str, vocab: dict[int, bytes], merges: list[tuple[int, int]],
           special_tokens: list[str]) -> list[int]:
    rank = {pair: i for i, pair in enumerate(merges)}
    first_special = 256 + len(merges)
    special_ids = {vocab[i].decode("utf-8"): i for i in range(first_special, len(vocab))}
    cache, out = {}, []
    for part in split_special(text, special_tokens):
        if part in special_tokens:
            out.append(special_ids[part])
            continue
        for match in PATTERN.finditer(part):
            chunk = match.group()
            if chunk not in cache:
                cache[chunk] = encode_chunk(chunk, rank)
            out.extend(cache[chunk])
    return out


def decode(ids: list[int], vocab: dict[int, bytes]) -> str:
    return b"".join(vocab[int(i)] for i in ids).decode("utf-8", errors="replace")


def save(path, vocab, merges):
    data = {"vocab": {str(i): b.hex() for i, b in vocab.items()}, "merges": merges}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f)


def load(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    vocab = {int(i): bytes.fromhex(b) for i, b in data["vocab"].items()}
    return vocab, [tuple(pair) for pair in data["merges"]]


def report(name, text, vocab, merges):
    """Bytes per token (higher is better) and tokens per word (lower is better)."""
    ids = encode(text, vocab, merges, [END])
    n_bytes, n_words = len(text.encode("utf-8")), len(text.split())
    print(f"{name:22} bytes {n_bytes:>10,}  tokens {len(ids):>10,}  "
          f"bytes/token {n_bytes / len(ids):6.2f}  tokens/word {len(ids) / n_words:6.2f}")
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("valid")
    parser.add_argument("--train-mb", type=int, default=100)
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--out", default="../data/tokenizer.json")
    args = parser.parse_args()

    with open(args.train, "rb") as f:
        train_text = f.read(args.train_mb * 1_000_000).decode("utf-8", errors="ignore")
    vocab, merges = train_bpe(train_text, args.vocab_size, [END])
    save(args.out, vocab, merges)
    print("first merges:", [vocab[256 + i] for i in range(10)])
    print("longest tokens:", sorted(vocab.values(), key=len, reverse=True)[:10])

    with open(args.valid, "rb") as f:
        valid_text = f.read().decode("utf-8")
    ids = report("validation stories", valid_text, vocab, merges)
    if decode(ids, vocab) != valid_text:
        raise AssertionError("the validation file did not survive encode and decode")
    print("round trip on the validation file: exact")

    report("Python code", inspect.getsource(argparse), vocab, merges)
    for name, sample in SAMPLES.items():
        report(name, sample, vocab, merges)

    used = len(set(ids))
    print(f"tokens of the vocabulary used on validation: {used} of {len(vocab)}")


if __name__ == "__main__":
    main()
