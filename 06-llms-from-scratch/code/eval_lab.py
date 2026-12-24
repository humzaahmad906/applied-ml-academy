"""Not run on real data or a trained model yet: only the hand sums and toy inputs were tried.

Lesson 6.20, evaluating a base model.

    python code/eval_lab.py maths
    python code/eval_lab.py bpb     --a A_gpt2:0 --b E_gqa:0 --tokenizer TOK --valid TinyStories-valid.txt
    python code/eval_lab.py overlap --train TinyStories-train.txt --valid TinyStories-valid.txt
    python code/eval_lab.py endings --a A_gpt2:0 --tokenizer TOK --valid TinyStories-valid.txt

A model is either RUNG:SEED, for the checkpoints of the projects in lessons 6.13 and 6.19,
or the path of a file written by save_model in train_lab.py.
"""
import argparse
import math
import re
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

END = "<|endoftext|>"
WORD = re.compile(r"[a-z0-9']+")


# ---------------------------------------------------------------- bits per byte

def context_length(model):
    cfg = getattr(model, "cfg", None) or getattr(model, "config", None)
    return getattr(cfg, "ctx", 256)


@torch.no_grad()
def token_nll(model, ids, device=None, batch_size=16):
    """Surprise in nats of every token after the first one. Returns len(ids) - 1 values."""
    ids = torch.as_tensor(ids, dtype=torch.long).flatten()
    if len(ids) < 2:
        return torch.zeros(0)
    if device is not None:
        model = model.to(device)
    first = next(model.parameters(), None)
    where = first.device if first is not None else torch.device("cpu")
    was_training = model.training
    model.eval()

    ctx = context_length(model)
    inputs, targets = ids[:-1], ids[1:]
    whole = len(inputs) // ctx * ctx
    batches = list(zip(inputs[:whole].view(-1, ctx).split(batch_size),
                       targets[:whole].view(-1, ctx).split(batch_size))) if whole else []
    if whole < len(inputs):                       # the shorter piece at the end
        batches.append((inputs[whole:][None], targets[whole:][None]))

    out = []
    for x, y in batches:
        logits, _ = model(x.to(where))
        nll = F.cross_entropy(logits.float().flatten(0, 1), y.to(where).flatten(),
                              reduction="none")
        out.append(nll.cpu())
    model.train(was_training)
    return torch.cat(out)


def bits_per_byte(model, ids, n_bytes, device=None):
    """Sum of the surprise in nats, divided by (bytes of text x ln 2)."""
    return token_nll(model, ids, device).double().sum().item() / (n_bytes * math.log(2))


def paired_bootstrap(nats_a, nats_b, n_bytes, rounds=10_000, seed=0):
    """Bits per byte of A minus B, with a 95% range. Whole stories are redrawn."""
    a, b, size = (np.asarray(v, dtype=float) for v in (nats_a, nats_b, n_bytes))
    rng = np.random.default_rng(seed)
    gains = []
    for _ in range(rounds):
        pick = rng.integers(0, len(size), len(size))
        gains.append((a[pick].sum() - b[pick].sum()) / (size[pick].sum() * math.log(2)))
    low, high = np.percentile(gains, [2.5, 97.5])
    return (a.sum() - b.sum()) / (size.sum() * math.log(2)), low, high


# ---------------------------------------------------------------------- overlap

def ngrams(text, n):
    """All runs of n words, one after the other. Case and punctuation are ignored."""
    window = deque(maxlen=n)
    for match in WORD.finditer(text.lower()):
        window.append(match.group())
        if len(window) == n:
            yield tuple(window)


def seen_ngrams(train_stories, wanted, n):
    """Which n-grams of the set `wanted` appear in the training stories?"""
    seen = set()
    for story in train_stories:
        seen.update(gram for gram in ngrams(story, n) if gram in wanted)
    return seen


def ngram_overlap(train_text, test_text, n=13):
    """Share of the different n-grams of the test text that also appear in the training text."""
    wanted = {gram for story in test_text.split(END) for gram in ngrams(story, n)}
    if not wanted:
        return 0.0
    return len(seen_ngrams(train_text.split(END), wanted, n)) / len(wanted)


def read_stories(path, limit=None):
    """Read one story at a time, so a large file never sits in memory."""
    story, count = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if END not in line:
                story.append(line)
                continue
            before, _, after = line.partition(END)
            text = ("".join(story) + before).strip()
            story = [after]
            if text:
                yield text
                count += 1
                if count == limit:
                    return
    text = "".join(story).strip()
    if text:
        yield text


# -------------------------------------------------------------- multiple choice

def option_scores(nats, n_tokens, n_bytes, nats_alone):
    """Four ways to turn the surprise of an option into a score. Higher is better."""
    return {
        "sum": -nats,
        "per token": -nats / n_tokens,
        "per byte": -nats / n_bytes,
        "against no context": nats_alone - nats,
    }


def option_nats(model, context, option, device=None):
    """Surprise of the option's tokens after the context."""
    room = context_length(model) + 1 - len(option)
    if room < 1:
        raise ValueError("the option is longer than the context")
    return token_nll(model, context[-room:] + option, device)[-len(option):].sum().item()


def split_ending(story):
    """Cut a story into everything before the last sentence, and the last sentence."""
    sentences = re.split(r"(?<=[.!?])\s+", story.strip())
    if len(sentences) < 4:
        return None
    return " ".join(sentences[:-1]), " " + sentences[-1]


def ending_items(stories, options=4, seed=0):
    """The real ending against endings taken from other stories."""
    rng = np.random.default_rng(seed)
    pairs = [p for p in map(split_ending, stories) if p]
    items = []
    for i, (context, ending) in enumerate(pairs):
        others = sorted({e for j, (_, e) in enumerate(pairs) if j != i and e != ending})
        wrong = [others[j] for j in rng.choice(len(others), options - 1, replace=False)]
        right = int(rng.integers(options))
        items.append((context, wrong[:right] + [ending] + wrong[right:], right))
    return items


# -------------------------------------------------------------------- commands

def load_model(spec, device):
    if Path(spec).exists():
        from train_lab import load_model as load_file
        return load_file(spec, device)
    from block_lab import TinyLM
    from project_modern_model.modern_model import RUNGS, checkpoint
    rung, seed = spec.split(":")
    model = TinyLM(RUNGS[rung][0])
    model.load_state_dict(torch.load(checkpoint(rung, int(seed)), map_location="cpu",
                                     weights_only=True))
    return model.to(device).eval()


def load_encoder(path):
    from tokenizer_lab import encode, load
    vocab, merges = load(path)
    return lambda text: encode(text, vocab, merges, [END])


def maths():
    for name, nats, size in (("A", 2.0, 4), ("B", 1.6, 3)):
        print(f"{name}: {nats / (size * math.log(2)):.3f} bits per byte, "
              f"perplexity {math.exp(nats):.2f}")
    options = {"short": (6.0, 2, 8, 7.0), "long": (9.0, 6, 27, 16.0)}
    for name, numbers in options.items():
        print(name, {k: round(v, 3) for k, v in option_scores(*numbers).items()})


def bpb(args, device):
    encode = load_encoder(args.tokenizer)
    stories = list(read_stories(args.valid, args.stories))
    stories = ["\n" + s for s in stories]          # the file has a line break after each marker
    ids = [encode(END + s) for s in stories]
    sizes = [len(s.encode("utf-8")) for s in stories]
    nats = {}
    for name, path in (("A", args.a), ("B", args.b)):
        model = load_model(path, device)
        nats[name] = [token_nll(model, x).double().sum().item() for x in ids]
        print(f"{name}: {sum(nats[name]) / (sum(sizes) * math.log(2)):.4f} bits per byte")
    gain, low, high = paired_bootstrap(nats["A"], nats["B"], sizes)
    print(f"A minus B: {gain:+.4f}, 95% range {low:+.4f} to {high:+.4f}")


def overlap(args):
    stories = list(read_stories(args.valid, args.stories))
    grams = [set(ngrams(s, args.n)) for s in stories]
    wanted = set().union(*grams)
    seen = seen_ngrams(read_stories(args.train, args.train_stories), wanted, args.n)
    print(f"{args.n}-grams of validation found in training: {len(seen) / len(wanted):.2%}")
    shares = [(len(g & seen) / len(g), s) for g, s in zip(grams, stories) if g]
    for limit in (0.0, 0.5, 0.9):
        hit = sum(share > limit for share, _ in shares)
        print(f"stories with more than {limit:.0%} of their {args.n}-grams found: "
              f"{hit} of {len(shares)}")
    for share, story in sorted(shares, reverse=True)[:5]:
        print(f"\n[{share:.0%}] {story[:300]}")


def endings(args, device):
    encode = load_encoder(args.tokenizer)
    model = load_model(args.a, device)
    items = ending_items(read_stories(args.valid, args.stories))
    start = encode(END + "\n")
    hits = {}
    for context, options, right in items:
        rows = []
        for text in options:
            option = encode(text)
            rows.append(option_scores(
                option_nats(model, start + encode(context), option), len(option),
                len(text.encode("utf-8")), option_nats(model, start, option)))
        for rule in rows[0]:
            best = max(range(len(rows)), key=lambda i: rows[i][rule])
            hits.setdefault(rule, []).append(best == right)
    for rule, h in hits.items():
        print(f"{rule:20s} {sum(h)} of {len(h)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["maths", "bpb", "overlap", "endings"])
    for name in ("a", "b", "tokenizer", "train", "valid"):
        parser.add_argument(f"--{name}")
    parser.add_argument("--stories", type=int, default=1000)
    parser.add_argument("--train-stories", type=int, default=None)
    parser.add_argument("--n", type=int, default=13)
    args = parser.parse_args()
    device = ("cuda" if torch.cuda.is_available()
              else "mps" if torch.backends.mps.is_available() else "cpu")
    if args.command == "maths":
        maths()
    elif args.command == "bpb":
        bpb(args, device)
    elif args.command == "overlap":
        overlap(args)
    else:
        endings(args, device)


if __name__ == "__main__":
    main()
