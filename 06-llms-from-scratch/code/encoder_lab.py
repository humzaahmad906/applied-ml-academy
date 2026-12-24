"""Lesson 6.23, encoders. The hand sums and the toy lab were tried on a CPU, and the fine-tuning code
only on a tiny random model with made-up sentences. The two labs on real data have not been run yet.

    python code/encoder_lab.py check      # hand sums, masking, padding and alignment tests, no data needed
    python code/encoder_lab.py toy        # the same small network with and without a causal mask
    python code/encoder_lab.py tags       # downloads WNUT 17 and an encoder: dictionary against encoder
    python code/encoder_lab.py labels     # downloads Banking77 and an encoder: TF-IDF against encoder
"""
import argparse
import logging
import math
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from block_lab import GeluFFN, LayerNorm

log = logging.getLogger(__name__)
IGNORE = -100


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


# ---------------------------------------------------------------- masked language modelling

def mask_tokens(ids, mask_id, vocab_size, special, generator, share=0.15):
    """Return (inputs, targets). Targets are -100 wherever nothing was chosen."""
    chosen = torch.rand(ids.shape, generator=generator) < share
    chosen &= ~torch.isin(ids, torch.tensor(sorted(special)))
    targets = ids.masked_fill(~chosen, IGNORE)
    dice = torch.rand(ids.shape, generator=generator)
    inputs = ids.masked_fill(chosen & (dice < 0.8), mask_id)
    swap = chosen & (dice >= 0.8) & (dice < 0.9)
    random_ids = torch.randint(0, vocab_size, ids.shape, generator=generator)
    return torch.where(swap, random_ids, inputs), targets


# ---------------------------------------------------------------- a small encoder

class EncoderBlock(nn.Module):
    """The block of lesson 6.8. The only change is who may look at whom."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.attn_norm, self.ffn_norm = LayerNorm(d), LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.ffn = GeluFFN(d, 4 * d)

    def forward(self, x, allowed):
        B, T, d = x.shape
        q, k, v = self.qkv(self.attn_norm(x)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, d))
        return x + self.ffn(self.ffn_norm(x))


class Tagger(nn.Module):
    def __init__(self, vocab_size, n_labels, d=64, heads=4, layers=2, ctx=64, causal=False):
        super().__init__()
        self.causal = causal
        self.embed, self.pos = nn.Embedding(vocab_size, d), nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList(EncoderBlock(d, heads) for _ in range(layers))
        self.norm, self.head = LayerNorm(d), nn.Linear(d, n_labels)

    def forward(self, ids, real):
        """ids [B, T], real [B, T] is True for tokens and False for padding."""
        T = ids.shape[1]
        allowed = real[:, None, None, :].expand(-1, 1, T, T)          # nobody may look at padding
        if self.causal:
            allowed = allowed & torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()
        x = self.embed(ids) + self.pos(torch.arange(T, device=ids.device))
        for block in self.blocks:
            x = block(x, allowed)
        return self.head(self.norm(x))


def mean_pool(states, real):
    """Average over real tokens only. states [B, T, d], real [B, T]."""
    weight = real[..., None].to(states.dtype)
    return (states * weight).sum(1) / weight.sum(1)


# ---------------------------------------------------------------- entities

def bio_spans(tags):
    """{(start, end, type)}, end not included. A stray I- opens an entity, like seqeval's default."""
    spans, start, kind = set(), None, None
    for i, tag in enumerate(list(tags) + ["O"]):
        inside = tag.startswith("I-") and kind == tag[2:]
        if not inside:
            if kind is not None:
                spans.add((start, i, kind))
            start, kind = (i, tag[2:]) if tag != "O" else (None, None)
    return spans


def span_counts(gold, pred):
    """One row per sentence: right, predicted, real."""
    rows = [(len(bio_spans(g) & bio_spans(p)), len(bio_spans(p)), len(bio_spans(g)))
            for g, p in zip(gold, pred, strict=True)]
    return np.array(rows)


def f1_from_counts(rows):
    right, predicted, real = rows.sum(0)
    return 2 * right / (predicted + real) if predicted + real else 0.0


def align_labels(word_labels, word_ids):
    """The label goes to the first piece of each word. All else is ignored by the loss."""
    labels, previous = [], None
    for w in word_ids:
        labels.append(IGNORE if w is None or w == previous else word_labels[w])
        previous = w
    return labels


def words_from_pieces(piece_labels, word_ids, n_words, outside):
    """Read the first piece of each word. Words that were cut off get `outside`, so they count as missed."""
    out, previous = [outside] * n_words, None
    for label, w in zip(piece_labels, word_ids):
        if w is not None and w != previous:
            out[w] = label
        previous = w
    return out


# ---------------------------------------------------------------- BLEU and ROUGE

def ngrams(words, n):
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def corpus_bleu(candidates, references, max_n=4):
    """One reference per candidate, plain spaces as word borders, no smoothing."""
    precisions = []
    for n in range(1, max_n + 1):
        hits = sum(sum((ngrams(c.split(), n) & ngrams(r.split(), n)).values())
                   for c, r in zip(candidates, references, strict=True))
        total = sum(sum(ngrams(c.split(), n).values()) for c in candidates)
        precisions.append(hits / total if total else 0.0)
    if min(precisions) == 0:
        return 0.0
    c_len, r_len = sum(len(c.split()) for c in candidates), sum(len(r.split()) for r in references)
    penalty = 1.0 if c_len > r_len else math.exp(1 - r_len / c_len)
    return penalty * math.exp(sum(math.log(p) for p in precisions) / max_n)


def rouge_n(candidate, reference, n):
    """Recall: which share of the reference's n-grams came back."""
    ref = ngrams(reference.split(), n)
    return sum((ngrams(candidate.split(), n) & ref).values()) / sum(ref.values())


def rouge_l(candidate, reference):
    """(precision, recall) from the longest common subsequence."""
    a, b = candidate.split(), reference.split()
    table = np.zeros((len(a) + 1, len(b) + 1), dtype=int)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            table[i + 1, j + 1] = table[i, j] + 1 if x == y else max(table[i, j + 1], table[i + 1, j])
    return table[-1, -1] / len(a), table[-1, -1] / len(b)


# ---------------------------------------------------------------- the toy lab

NAMES = "jordan georgia paris florence sydney austin charlotte chelsea".split()
SURNAMES = "miller hernandez okonkwo schmidt".split()
OPENINGS = ["", "today", "last year", "they say that"]
PERSON_ENDS = ["called me", "has two sons", "is eating lunch", "forgot the keys"]
PLACE_ENDS = ["exports oil", "has two rivers", "is north of here", "raised its taxes"]
TAGS = ["O", "B-PER", "I-PER", "B-LOC"]


def toy_sentence(rng):
    words = str(rng.choice(OPENINGS)).split()
    tags = ["O"] * len(words)
    words.append(str(rng.choice(NAMES)))
    if rng.random() < 0.5:
        tags.append("B-PER")
        if rng.random() < 0.3:
            words.append(str(rng.choice(SURNAMES)))
            tags.append("I-PER")
        end = str(rng.choice(PERSON_ENDS)).split()
    else:
        tags.append("B-LOC")
        end = str(rng.choice(PLACE_ENDS)).split()
    return words + end, tags + ["O"] * len(end)


def cut(word, size=4):
    """A stand-in for a real tokenizer: pieces of four letters, ## inside a word."""
    return [("##" if i else "") + word[i:i + size] for i in range(0, len(word), size)]


def encode_toy(sentences, vocab):
    rows = []
    for words, tags in sentences:
        pieces = [(p, w) for w, word in enumerate(words) for p in cut(word)]
        word_ids = [w for _, w in pieces]
        rows.append((torch.tensor([vocab[p] for p, _ in pieces]), word_ids,
                     torch.tensor(align_labels([TAGS.index(t) for t in tags], word_ids))))
    ids = nn.utils.rnn.pad_sequence([r[0] for r in rows], batch_first=True, padding_value=0)
    labels = nn.utils.rnn.pad_sequence([r[2] for r in rows], batch_first=True, padding_value=IGNORE)
    return ids, ids != 0, labels, [r[1] for r in rows]


def toy(steps=300, seeds=3):
    everything = NAMES + SURNAMES + " ".join(OPENINGS + PERSON_ENDS + PLACE_ENDS).split()
    vocab = {p: i + 1 for i, p in enumerate(sorted({p for w in everything for p in cut(w)}))}
    test = [toy_sentence(np.random.default_rng(10_000 + i)) for i in range(500)]
    ids, real, _, word_ids = encode_toy(test, vocab)
    for causal in (False, True):
        for seed in range(seeds):
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = Tagger(len(vocab) + 1, len(TAGS), causal=causal)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for _ in range(steps):
                x, r, y, _ = encode_toy([toy_sentence(rng) for _ in range(64)], vocab)
                loss = F.cross_entropy(model(x, r).flatten(0, 1), y.flatten(), ignore_index=IGNORE)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                best = model(ids, real).argmax(-1).tolist()
            pred = [[TAGS[i] for i in words_from_pieces(b, w, len(t), 0)]
                    for b, w, (_, t) in zip(best, word_ids, test)]
            gold = [t for _, t in test]
            same = np.mean([p == g for ps, gs in zip(pred, gold) for p, g in zip(ps, gs)])
            log.info("%-10s seed %d  entity F1 %.3f  word accuracy %.3f", "left only" if causal else "both sides",
                     seed, f1_from_counts(span_counts(gold, pred)), same)


# ---------------------------------------------------------------- fine-tuning a pretrained encoder

def fine_tune(model, rows, collate, epochs, batch_size, lr, seed, device):
    """rows is a list of {"input_ids", "attention_mask", "labels"}. Warm up for 10%, then go down to 0."""
    model.to(device).train()
    order = np.random.default_rng(seed)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    plain = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01},
                                   {"params": plain, "weight_decay": 0.0}], lr=lr)
    total = epochs * math.ceil(len(rows) / batch_size)
    warmup = max(1, total // 10)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warmup, max(0.0, (total - s) / max(1, total - warmup))))
    step = 0
    for _ in range(epochs):
        shuffled = order.permutation(len(rows))
        for start in range(0, len(rows), batch_size):
            batch = collate([rows[i] for i in shuffled[start:start + batch_size]])
            loss = model(**{k: v.to(device) for k, v in batch.items()}).loss
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            step += 1
            if step % max(1, total // 5) == 0:
                log.info("  step %d of %d  loss %.3f", step, total, loss.item())
    return model.eval()


@torch.no_grad()
def predict(model, rows, collate, batch_size, device):
    """The best label for each row, or for each token of each row."""
    out = []
    for start in range(0, len(rows), batch_size):
        batch = collate(rows[start:start + batch_size])
        out += model(**{k: v.to(device) for k, v in batch.items()}).logits.argmax(-1).tolist()
    return out


def with_spaces(sentences, tokenizer):
    """Byte-level tokenizers read " Berlin" and "Berlin" as different text. Give them the space back."""
    if tokenizer.tokenize(" a") == tokenizer.tokenize("a"):
        return sentences
    return [[" " + w for w in words] for words in sentences]


def tag_rows(sentences, labels, tokenizer, max_length):
    encoded = tokenizer(with_spaces(sentences, tokenizer), is_split_into_words=True, truncation=True, max_length=max_length)
    word_ids = [encoded.word_ids(i) for i in range(len(sentences))]
    rows = [{"input_ids": encoded["input_ids"][i], "attention_mask": encoded["attention_mask"][i],
             "labels": align_labels(labels[i], word_ids[i])} for i in range(len(sentences))]
    return rows, word_ids


def dictionary_tagger(sentences, tags):
    """Remember every entity of the training set. At test time, tag the longest match."""
    known = {}
    for words, row in zip(sentences, tags):
        for start, end, kind in bio_spans(row):
            known.setdefault(tuple(w.lower() for w in words[start:end]), Counter())[kind] += 1
    longest = max(map(len, known), default=0)

    def tag(words):
        out, i = ["O"] * len(words), 0
        while i < len(words):
            for n in range(min(longest, len(words) - i), 0, -1):
                kinds = known.get(tuple(w.lower() for w in words[i:i + n]))
                if kinds:
                    kind = kinds.most_common(1)[0][0]
                    out[i:i + n] = [f"B-{kind}"] + [f"I-{kind}"] * (n - 1)
                    i += n
                    break
            else:
                i += 1
        return out
    return tag


def paired_range(a, b, score, draws=2000, seed=0):
    """Draw test rows with replacement, the same rows for both. Middle 95% of score(a) - score(b)."""
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(draws):
        pick = rng.integers(0, len(a), len(a))
        gaps.append(score(a[pick]) - score(b[pick]))
    return np.quantile(gaps, [0.025, 0.975])


def tags_lab(args):
    from datasets import load_dataset
    from transformers import AutoModelForTokenClassification, AutoTokenizer, DataCollatorForTokenClassification
    data, device = load_dataset("flaitenberger/wnut_17"), pick_device()
    names = data["train"].features["ner_tags"].feature.names
    part = {s: ([list(r["tokens"]) for r in data[s]], [list(r["ner_tags"]) for r in data[s]])
            for s in ("train", "validation", args.score_on)}
    words, truth = part[args.score_on]
    gold = [[names[i] for i in row] for row in truth]

    lookup = dictionary_tagger(part["train"][0], [[names[i] for i in r] for r in part["train"][1]])
    base = span_counts(gold, [lookup(w) for w in words])
    log.info("dictionary                 F1 %.3f", f1_from_counts(base))

    name = args.model or "google-bert/bert-base-cased"
    tokenizer = AutoTokenizer.from_pretrained(name)
    log.info("pieces: %s", tokenizer(with_spaces(words[:1], tokenizer)[0], is_split_into_words=True).tokens())
    collate = DataCollatorForTokenClassification(tokenizer)
    rows, _ = tag_rows(*part["train"], tokenizer, args.max_length)
    test_rows, word_ids = tag_rows(words, truth, tokenizer, args.max_length)
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        model = AutoModelForTokenClassification.from_pretrained(name, num_labels=len(names))
        fine_tune(model, rows, collate, args.epochs, args.batch_size, args.lr, seed, device)
        best = predict(model, test_rows, collate, 64, device)
        pred = [[names[i] for i in words_from_pieces(b, w, len(g), names.index("O"))]
                for b, w, g in zip(best, word_ids, gold)]
        mine = span_counts(gold, pred)
        log.info("%s seed %d  F1 %.3f  gain over dictionary %.3f to %.3f", name, seed, f1_from_counts(mine),
                 *paired_range(mine, base, f1_from_counts))


def labels_lab(args):
    from datasets import load_dataset
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import make_pipeline
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
    data, device = load_dataset("PolyAI/banking77"), pick_device()
    fit_x, dev_x, fit_y, dev_y = train_test_split(list(data["train"]["text"]), list(data["train"]["label"]),
                                                  test_size=0.1, random_state=0, stratify=data["train"]["label"])
    if args.per_class:
        rng, keep = np.random.default_rng(0), []
        for label in sorted(set(fit_y)):
            keep += list(rng.permutation([i for i, y in enumerate(fit_y) if y == label])[:args.per_class])
        fit_x, fit_y = [fit_x[i] for i in keep], [fit_y[i] for i in keep]
    test_x, test_y = (dev_x, dev_y) if args.score_on == "validation" else (
        list(data["test"]["text"]), list(data["test"]["label"]))

    simple = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                           LogisticRegression(C=10, max_iter=2000)).fit(fit_x, fit_y)
    base = (simple.predict(test_x) == np.array(test_y)).astype(float)
    log.info("TF-IDF + logistic regression  accuracy %.3f on %d messages", base.mean(), len(test_y))

    name = args.model or "answerdotai/ModernBERT-base"
    tokenizer = AutoTokenizer.from_pretrained(name)

    def rows_of(texts, labels):
        enc = tokenizer(texts, truncation=True, max_length=args.max_length)
        return [{"input_ids": i, "attention_mask": m, "labels": y}
                for i, m, y in zip(enc["input_ids"], enc["attention_mask"], labels)]
    rows, test_rows, collate = rows_of(fit_x, fit_y), rows_of(test_x, test_y), DataCollatorWithPadding(tokenizer)
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=77)
        fine_tune(model, rows, collate, args.epochs, args.batch_size, args.lr, seed, device)
        mine = (np.array(predict(model, test_rows, collate, 64, device)) == np.array(test_y)).astype(float)
        log.info("%s seed %d  accuracy %.3f  gain over TF-IDF %.3f to %.3f", name, seed, mine.mean(),
                 *paired_range(mine, base, np.mean))


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


@torch.no_grad()
def check():
    ids = torch.randint(5, 1000, (200, 512), generator=torch.Generator().manual_seed(0))
    ids[:, 0] = 1
    x, y = mask_tokens(ids, 4, 1000, {0, 1, 2, 3, 4}, torch.Generator().manual_seed(1))
    chosen = y != IGNORE
    require(abs(chosen.float().mean().item() - 0.15) < 0.005, "about 15% of the tokens are chosen")
    require(abs((x[chosen] == 4).float().mean().item() - 0.8) < 0.02, "about 80% of those become [MASK]")
    require(bool((x[~chosen] == ids[~chosen]).all()) and not chosen[:, 0].any(), "the rest is untouched")
    require(bool((y[chosen] == ids[chosen]).all()), "targets are the original tokens")

    torch.manual_seed(0)
    ids, real = torch.randint(1, 50, (1, 10)), torch.ones(1, 10, dtype=torch.bool)
    changed = ids.clone()
    changed[0, 7] = (ids[0, 7] % 49) + 1
    for causal in (False, True):
        model = Tagger(50, 3, causal=causal).eval()
        moved = not torch.allclose(model(ids, real)[:, :7], model(changed, real)[:, :7], atol=1e-6)
        require(moved != causal, f"a later token changes earlier outputs: {moved} (causal={causal})")
    model = Tagger(50, 3).eval()
    longer = torch.cat((ids, torch.zeros(1, 6, dtype=torch.long)), 1)
    require(torch.allclose(model(longer, longer != 0)[:, :10], model(ids, real), atol=1e-5), "padding changes nothing")
    states = torch.tensor([[[2.0], [4.0], [0.0], [0.0]]])
    require(mean_pool(states, torch.tensor([[True, True, False, False]])).item() == 3.0, "mean over real tokens")

    word_ids = [None, 0, 1, 1, 2, 3, 3, 3, None]
    require(align_labels([1, 2, 0, 3], word_ids) == [-100, 1, 2, -100, 0, 3, -100, -100, -100], "labels on first pieces")
    require(words_from_pieces([9, 1, 2, 9, 0, 3, 9, 9, 9], word_ids, 5, 0) == [1, 2, 0, 3, 0], "and back to words")
    gold = "B-PER I-PER O B-ORG I-ORG O B-LOC O B-LOC O B-LOC O".split()
    pred = "B-PER I-PER O B-ORG O O B-LOC O B-LOC O O O".split()
    rows = span_counts([gold], [pred])
    require(rows.tolist() == [[3, 4, 5]] and abs(f1_from_counts(rows) - 2 / 3) < 1e-9, "entity F1 by hand")
    require(bio_spans(["B-LOC", "B-LOC"]) == {(0, 1, "LOC"), (1, 2, "LOC")}, "two places next to each other")

    ref = "the cat sat on the mat"
    require(abs(corpus_bleu(["the cat sat on a mat"], [ref]) - 0.5373) < 1e-3, "BLEU by hand")
    require(abs(corpus_bleu(["the cat sat on"], [ref]) - 0.6065) < 1e-3, "BLEU of the short sentence")
    require(corpus_bleu(["a cat was sitting on the rug"], [ref]) == 0, "BLEU of the paraphrase")
    require(abs(rouge_n("the cat sat on a mat", ref, 1) - 5 / 6) < 1e-9, "ROUGE-1 by hand")
    require(abs(rouge_n("the cat sat on a mat", ref, 2) - 3 / 5) < 1e-9, "ROUGE-2 by hand")
    require(rouge_l("the gunman kill police", "police killed the gunman") == (0.5, 0.5), "ROUGE-L of the paper's example")


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="what", required=True)
    sub.add_parser("check")
    sub.add_parser("toy")
    for name in ("tags", "labels"):
        p = sub.add_parser(name)
        p.add_argument("--model")
        p.add_argument("--score-on", choices=["validation", "test"], default="validation")
        p.add_argument("--epochs", type=int, default=3)
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--lr", type=float, default=5e-5)
        p.add_argument("--max-length", type=int, default=128)
        p.add_argument("--seeds", type=int, default=3)
        p.add_argument("--per-class", type=int, default=0, help="labels only: training examples per class, 0 for all")
    args = parser.parse_args()
    if args.what in ("tags", "labels"):
        try:
            import datasets  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as err:
            raise SystemExit("This lab needs: uv pip install transformers datasets scikit-learn") from err
    {"check": check, "toy": toy}.get(args.what, lambda: (tags_lab if args.what == "tags" else labels_lab)(args))()


if __name__ == "__main__":
    main()
