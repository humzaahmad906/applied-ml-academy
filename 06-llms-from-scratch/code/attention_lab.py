"""Attention by hand (lesson 6.6). The training part of this lab has not been run yet.

python code/attention_lab.py checks    # the hand example, and tests against PyTorch
python code/attention_lab.py lookup    # averaging against attention on a small lookup task
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

# The three-token example from the lesson: one row per token.
Q = K = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
V = np.array([[1.0, 0.0], [0.0, 2.0], [3.0, 1.0]])


# ---------- 1. NumPy ----------
def softmax_np(scores):
    """Softmax along each row. Subtracting the row maximum keeps exp from overflowing."""
    e = np.exp(scores - scores.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def attention_np(q, k, v, causal=True):
    """q, k: [T, d]; v: [T, d_v]. Returns (outputs [T, d_v], weights [T, T])."""
    scores = q @ k.T / math.sqrt(q.shape[-1])
    if causal:
        future = np.triu(np.ones(scores.shape, dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
    weights = softmax_np(scores)
    return weights @ v, weights


# ---------- 2. PyTorch, with any number of leading batch dimensions ----------
def attention(q, k, v, causal=True, scale=True):
    """q, k: [..., T, d]; v: [..., T, d_v]. Returns (outputs, weights)."""
    scores = q @ k.transpose(-2, -1)
    if scale:
        scores = scores / math.sqrt(q.shape[-1])
    if causal:
        T = scores.shape[-1]
        future = torch.ones(T, T, dtype=torch.bool, device=scores.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


# ---------- 3. Tests ----------
def check_hand_example():
    out, w = attention_np(Q, K, V)
    np.testing.assert_allclose(w[1], [0.3302, 0.6698, 0.0], atol=1e-4)
    np.testing.assert_allclose(w[2], [0.2483, 0.2483, 0.5035], atol=1e-4)
    np.testing.assert_allclose(out, [[1, 0], [0.3302, 1.3395], [1.7587, 1.0]], atol=1e-4)


def check_against_pytorch():
    torch.manual_seed(0)
    q, k, v = (torch.randn(4, 16, 32, dtype=torch.float64) for _ in range(3))
    ours, _ = attention(q, k, v)
    theirs = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.testing.assert_close(ours, theirs)
    allowed = torch.ones(16, 16, dtype=torch.bool).tril()      # True = may attend
    torch.testing.assert_close(ours, F.scaled_dot_product_attention(q, k, v, attn_mask=allowed))


def check_no_leak():
    """Changing the last token must not change any earlier output."""
    torch.manual_seed(1)
    x = torch.randn(10, 32)
    changed = x.clone()
    changed[-1] += 5.0
    before, _ = attention(x, x, x)
    after, _ = attention(changed, changed, changed)
    torch.testing.assert_close(before[:-1], after[:-1])
    assert not torch.allclose(before[-1], after[-1])


def check_order_is_ignored():
    """Shuffling the past must not change the last output. This is the flaw lesson 6.7 repairs."""
    torch.manual_seed(2)
    x = torch.randn(10, 32, dtype=torch.float64)
    order = torch.cat([torch.randperm(9), torch.tensor([9])])
    a, _ = attention(x, x, x)
    b, _ = attention(x[order], x[order], x[order])
    torch.testing.assert_close(a[-1], b[-1])


def dot_product_variance(d, samples=20_000, seed=0):
    """Variance of q.k for random q and k with mean 0 and variance 1."""
    g = torch.Generator().manual_seed(seed)
    q, k = torch.randn(samples, d, generator=g), torch.randn(samples, d, generator=g)
    return (q * k).sum(-1).var().item()


# ---------- 4. The lookup task ----------
N_NAMES, N_VALUES, N_PAIRS = 16, 8, 8


def make_batch(batch, gen):
    """Each row: N_PAIRS tokens (name, value) with different names, then one token that asks for a name."""
    names = torch.rand(batch, N_NAMES, generator=gen).argsort(-1)[:, :N_PAIRS]
    values = torch.randint(N_VALUES, (batch, N_PAIRS), generator=gen)
    asked = torch.randint(N_PAIRS, (batch, 1), generator=gen)
    answer = values.gather(1, asked).squeeze(1)
    names = torch.cat([names, names.gather(1, asked)], dim=1)
    blank = torch.full((batch, 1), N_VALUES)
    return names, torch.cat([values, blank], dim=1), answer


class Reader(nn.Module):
    """Reads the past with equal weights ('average') or with one attention head."""
    def __init__(self, kind, d):
        super().__init__()
        self.kind = kind
        self.name = nn.Embedding(N_NAMES, d)
        self.value = nn.Embedding(N_VALUES + 1, d)
        self.wq, self.wk, self.wv = (nn.Linear(d, d, bias=False) for _ in range(3))
        self.out = nn.Linear(d, N_VALUES)

    def forward(self, names, values):
        x = self.name(names) + self.value(values)              # [B, T, d]
        if self.kind == "average":
            read = self.wv(x).mean(dim=1)
        else:
            y, _ = attention(self.wq(x), self.wk(x), self.wv(x), scale=self.kind == "scaled")
            read = y[:, -1]                                    # only the asking token answers
        return self.out(read)


def commonest_value_score(names, values, answer):
    """Accuracy of always answering the value seen most often in the row."""
    counts = F.one_hot(values[:, :-1], N_VALUES).sum(1)
    return (counts.argmax(-1) == answer).float().mean().item()


def run_lookup(kind, d, seed, steps, lr):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    model = Reader(kind, d)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        names, values, answer = make_batch(256, gen)
        loss = F.cross_entropy(model(names, values), answer)
        opt.zero_grad()
        loss.backward()
        opt.step()
    test = make_batch(5000, torch.Generator().manual_seed(99))  # the same test rows for every run
    with torch.no_grad():
        return (model(*test[:2]).argmax(-1) == test[2]).float().mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["checks", "lookup"])
    p.add_argument("--dims", type=int, nargs="+", default=[32, 512])
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()

    if args.part == "checks":
        for check in (check_hand_example, check_against_pytorch, check_no_leak, check_order_is_ignored):
            check()
            print("passed:", check.__name__)
        for d in (8, 32, 128, 512):
            print(f"d = {d}: variance of q.k is {dot_product_variance(d):.1f}")
        return

    test = make_batch(5000, torch.Generator().manual_seed(99))
    print(f"guess at random: {1 / N_VALUES:.3f}")
    print(f"commonest value: {commonest_value_score(*test):.3f}")
    for d in args.dims:
        for kind in ("average", "unscaled", "scaled"):
            scores = [run_lookup(kind, d, s, args.steps, args.lr) for s in range(args.seeds)]
            print(f"d = {d}, {kind}: " + " ".join(f"{s:.3f}" for s in scores))


if __name__ == "__main__":
    main()
