"""Many heads, RoPE and long context (lesson 6.7). The training part of this lab has not been run yet.

python code/rope_lab.py checks      # the hand example and the tests
python code/rope_lab.py lookback    # no positions, learned positions and RoPE on a small task
"""
import argparse
import math

import torch
import torch.nn.functional as F
from torch import nn


# ---------- 1. RoPE ----------
def rope_freqs(d_head, theta=10_000.0, method="plain", s=1.0, train_len=256, alpha=1.0, beta=32.0):
    """Turn per position, in radians, for each of the d_head / 2 pairs.

    s is how many times longer the context should become. method: 'plain', 'pi', 'ntk' or 'yarn'.
    """
    pair = torch.arange(d_head // 2, dtype=torch.float32)
    if method == "ntk":
        theta = theta * s ** (d_head / (d_head - 2))
    freqs = theta ** (-2 * pair / d_head)
    if method == "pi":
        return freqs / s
    if method == "yarn":
        turns = train_len * freqs / (2 * math.pi)              # full turns within the training length
        keep = ((turns - alpha) / (beta - alpha)).clamp(0, 1)  # 1 = leave alone, 0 = slow down by s
        return (1 - keep) * freqs / s + keep * freqs
    return freqs


def rope(x, positions, freqs, factor=1.0):
    """Rotate the pairs (0,1), (2,3), ... of x: [..., T, d_head] by position x freq."""
    angle = positions[:, None].float() * freqs                 # [T, d_head / 2]
    cos, sin = angle.cos() * factor, angle.sin() * factor
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack([a * cos - b * sin, a * sin + b * cos], dim=-1).flatten(-2)


# ---------- 2. Many heads ----------
class MultiHead(nn.Module):
    def __init__(self, d, n_heads, freqs=None):
        super().__init__()
        assert d % n_heads == 0
        self.h, self.d_head = n_heads, d // n_heads
        self.wq, self.wk, self.wv, self.wo = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.freqs, self.factor = freqs, 1.0                   # freqs=None means no RoPE

    def split(self, x):
        """[B, T, d] -> [B, h, T, d_head]"""
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_head).transpose(1, 2)

    def forward(self, x, start_pos=0):
        B, T, d = x.shape
        q, k, v = self.split(self.wq(x)), self.split(self.wk(x)), self.split(self.wv(x))
        if self.freqs is not None:
            pos = torch.arange(start_pos, start_pos + T, device=x.device)
            freqs = self.freqs.to(x.device)
            q, k = rope(q, pos, freqs, self.factor), rope(k, pos, freqs, self.factor)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.wo(y.transpose(1, 2).reshape(B, T, d))


# ---------- 3. Tests ----------
def check_hand_example():
    q, k = torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 1.0]])
    freqs = torch.tensor([math.pi / 6])
    for i, j, expected in [(2, 1, 0.5), (5, 4, 0.5), (2, 2, 0.0), (1, 2, -0.5)]:
        score = (rope(q, torch.tensor([i]), freqs) * rope(k, torch.tensor([j]), freqs)).sum().item()
        assert abs(score - expected) < 1e-6, (i, j, score)


def check_shift():
    """Moving every position by the same amount must leave all scores unchanged."""
    torch.manual_seed(0)
    q, k = torch.randn(2, 12, 32, dtype=torch.float64)
    freqs, pos = rope_freqs(32).double(), torch.arange(12)
    near = rope(q, pos, freqs) @ rope(k, pos, freqs).T
    far = rope(q, pos + 1000, freqs) @ rope(k, pos + 1000, freqs).T
    torch.testing.assert_close(near, far)
    assert not torch.allclose(near, q @ k.T)                   # the rotation does something


def check_length_kept():
    torch.manual_seed(1)
    x = torch.randn(12, 32)
    torch.testing.assert_close(rope(x, torch.arange(12), rope_freqs(32)).norm(dim=-1), x.norm(dim=-1))


def check_heads():
    """The reshaped version must equal a plain loop over the heads."""
    torch.manual_seed(2)
    layer, x = MultiHead(32, 4), torch.randn(3, 10, 32)
    heads = []
    for n in range(4):
        part = slice(8 * n, 8 * n + 8)
        q, k, v = layer.wq(x)[..., part], layer.wk(x)[..., part], layer.wv(x)[..., part]
        heads.append(F.scaled_dot_product_attention(q, k, v, is_causal=True))
    torch.testing.assert_close(layer(x), layer.wo(torch.cat(heads, dim=-1)), atol=1e-5, rtol=1e-5)


# ---------- 4. The look-back task ----------
VOCAB, BACK, D, HEADS, TRAIN_LEN, TEST_LEN = 32, 3, 64, 4, 64, 256


class LookBack(nn.Module):
    """One attention layer that must repeat the token seen BACK steps ago."""
    def __init__(self, positions):
        super().__init__()
        self.tok = nn.Embedding(VOCAB, D)
        self.pos = nn.Embedding(TEST_LEN, D) if positions == "learned" else None
        freqs = rope_freqs(D // HEADS) if positions == "rope" else None
        self.att = MultiHead(D, HEADS, freqs)
        self.out = nn.Linear(D, VOCAB)

    def forward(self, ids):
        x = self.tok(ids)
        if self.pos is not None:
            x = x + self.pos(torch.arange(ids.shape[1], device=ids.device))
        return self.out(self.att(x))


def train_lookback(positions, seed, steps, lr):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    model = LookBack(positions)
    opt = torch.optim.Adam(model.parameters(), lr=lr)          # no weight decay: unused rows stay as they are
    for _ in range(steps):
        ids = torch.randint(VOCAB, (64, TRAIN_LEN), generator=gen)
        loss = F.cross_entropy(model(ids)[:, BACK:].flatten(0, 1), ids[:, :-BACK].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def score_lookback(model):
    """Accuracy at positions inside the training length, and beyond it, on the same test texts."""
    ids = torch.randint(VOCAB, (200, TEST_LEN), generator=torch.Generator().manual_seed(99))
    right = (model(ids)[:, BACK:].argmax(-1) == ids[:, :-BACK]).float()
    cut = TRAIN_LEN - BACK
    return right[:, :cut].mean().item(), right[:, cut:].mean().item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=["checks", "lookback"])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seeds", type=int, default=3)
    args = p.parse_args()

    if args.part == "checks":
        for check in (check_hand_example, check_shift, check_length_kept, check_heads):
            check()
            print("passed:", check.__name__)
        return

    print(f"guess at random: {1 / VOCAB:.3f}")
    print("model, seed: accuracy inside the training length, accuracy beyond it")
    s = TEST_LEN / TRAIN_LEN
    for positions in ("none", "learned", "rope"):
        for seed in range(args.seeds):
            model = train_lookback(positions, seed, args.steps, args.lr)
            print(f"{positions}, {seed}: %.3f, %.3f" % score_lookback(model))
            if positions != "rope":
                continue
            for method in ("pi", "ntk", "yarn"):               # same weights, slower rotation, no fine-tuning
                model.att.freqs = rope_freqs(D // HEADS, method=method, s=s, train_len=TRAIN_LEN)
                model.att.factor = 0.1 * math.log(s) + 1 if method == "yarn" else 1.0
                print(f"  {method}, {seed}: %.3f, %.3f" % score_lookback(model))


if __name__ == "__main__":
    main()
