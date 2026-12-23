"""Lesson 6.3: next-token models trained by gradient descent. The full lab has not been run yet.

Usage, from the code/ folder, after lesson 6.2 has written ../data/tokenizer.json:
    python neural_bigram_lab.py ../data/TinyStories-train.txt ../data/TinyStories-valid.txt
"""
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from bigram_lab import bigram_perplexity, make_encoder, read_stories, to_stream


class TableLM(nn.Module):
    """One row of V logits per token: the count table, but learned."""
    context = 1

    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.zeros_(self.table.weight)

    def forward(self, x):                          # x: [B, 1]
        return self.table(x[:, -1])                # [B, V]


class DirectTiedLM(nn.Module):
    """Look up a vector and compare it with every vector of the same table."""
    context = 1

    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, x):
        return self.embed(x[:, -1]) @ self.embed.weight.T


class WindowLM(nn.Module):
    """Join the vectors of the last `context` tokens, mix them, score all tokens."""

    def __init__(self, vocab_size, d_model, context, hidden):
        super().__init__()
        self.context = context
        self.embed = nn.Embedding(vocab_size, d_model)
        self.up = nn.Linear(context * d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, x):                          # x: [B, context]
        joined = self.embed(x).flatten(1)          # [B, context * d]
        h = self.down(F.gelu(self.up(joined)))     # [B, d]
        return h @ self.embed.weight.T             # [B, V]


def windows(ids, positions, context):
    """Inputs of shape [B, context] and the token that follows each one."""
    offsets = torch.arange(-context, 0)
    return ids[positions[:, None] + offsets], ids[positions]


@torch.no_grad()
def perplexity(model, ids, device, batch_size=4096):
    model.eval()
    total, first = 0.0, model.context
    for start in range(first, len(ids), batch_size):
        positions = torch.arange(start, min(start + batch_size, len(ids)))
        x, y = windows(ids, positions, model.context)
        total += F.cross_entropy(model(x.to(device)), y.to(device), reduction="sum").item()
    model.train()
    return math.exp(total / (len(ids) - first))


def fit(model, train_ids, dev_ids, steps, batch_size, lr, device, seed=0, checks=10):
    """Train on random positions. Return [(step, perplexity on dev_ids), ...]."""
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    history = [(0, perplexity(model, dev_ids, device))]
    for step in range(1, steps + 1):
        for group in optimizer.param_groups:
            group["lr"] = lr * (1 - (step - 1) / steps)
        positions = torch.randint(model.context, len(train_ids), (batch_size,),
                                  generator=generator)
        x, y = windows(train_ids, positions, model.context)
        loss = F.cross_entropy(model(x.to(device)), y.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % max(1, steps // checks) == 0:
            history.append((step, perplexity(model, dev_ids, device)))
    return history


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("train")
    parser.add_argument("valid")
    parser.add_argument("--tokenizer", default="../data/tokenizer.json")
    parser.add_argument("--train-mb", type=int, default=50)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    device = pick_device()

    encode_one, vocab_size, end_id, _ = make_encoder(args.tokenizer)
    stories = read_stories(args.train, args.train_mb * 1_000_000)
    cut = int(0.95 * len(stories))
    fit_list, _ = to_stream(stories[:cut], encode_one, end_id)
    dev_list, _ = to_stream(stories[cut:], encode_one, end_id)
    val_list, _ = to_stream(read_stories(args.valid), encode_one, end_id)
    fit_ids, dev_ids, val_ids = (torch.tensor(x) for x in (fit_list, dev_list, val_list))

    print(f"uniform guess: loss {math.log(vocab_size):.4f}")
    for alpha in (1.0, 0.1, 0.01, 0.001):
        print(f"counts, alpha {alpha:<6} dev {bigram_perplexity(fit_list, dev_list, vocab_size, alpha):8.3f}"
              f"  validation {bigram_perplexity(fit_list, val_list, vocab_size, alpha):8.3f}")

    builders = {
        "learned table": (lambda: TableLM(vocab_size), 0.05),
        "tied, nothing between": (lambda: DirectTiedLM(vocab_size, 256), 0.003),
        "window of 1": (lambda: WindowLM(vocab_size, 256, 1, 1024), 0.001),
        "window of 4": (lambda: WindowLM(vocab_size, 256, 4, 1024), 0.001),
    }
    for name, (build, lr) in builders.items():
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model = build()
            n_params = sum(p.numel() for p in model.parameters())
            history = fit(model, fit_ids, dev_ids, args.steps, args.batch_size, lr, device, seed)
            print(f"{name}, seed {seed}, {n_params:,} parameters")
            print("  dev:", "  ".join(f"{step}: {value:.2f}" for step, value in history))
            print(f"  start loss {math.log(history[0][1]):.3f}, "
                  f"validation perplexity {perplexity(model, val_ids, device):.3f}")


if __name__ == "__main__":
    main()
