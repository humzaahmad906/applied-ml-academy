"""Lesson 6.35: linear attention, linear recurrences and hybrids. The experiment in this file has not been run yet.

python code/linear_attention_lab.py check   # the hand sums, and every method computed in two ways
python code/linear_attention_lab.py speed   # time per new token as the context grows
python code/linear_attention_lab.py copy    # copy a string of growing length: softmax, linear, hybrid
"""
import argparse
import logging
import math
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from block_lab import RMSNorm, SwiGLU

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- attention, two kinds

def phi(x):
    """A feature map with only positive outputs."""
    return F.elu(x) + 1


def softmax_attention(q, k, v):
    T = q.shape[-2]
    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    hidden = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    return scores.masked_fill(hidden, float("-inf")).softmax(dim=-1) @ v


def linear_attention_slow(q, k, v):
    """Every query against every key. Work grows with T squared."""
    weights = (phi(q) @ phi(k).transpose(-1, -2)).tril()
    return weights @ v / weights.sum(dim=-1, keepdim=True)


def linear_attention(q, k, v):
    """The same result from running sums. Work grows with T. q, k, v: [..., T, d]."""
    fq, fk = phi(q), phi(k)
    S = (fk.unsqueeze(-1) * v.unsqueeze(-2)).cumsum(dim=-3)            # [..., T, d, d]
    z = fk.cumsum(dim=-2)                                              # [..., T, d]
    top = (fq.unsqueeze(-2) @ S).squeeze(-2)
    return top / (fq * z).sum(dim=-1, keepdim=True)


def linear_attention_step(q, k, v, S, z):
    """One new token. q, k, v: [..., d]. S and z keep their size forever."""
    fq, fk = phi(q), phi(k)
    S = S + fk.unsqueeze(-1) * v.unsqueeze(-2)
    z = z + fk
    out = (fq.unsqueeze(-2) @ S).squeeze(-2) / (fq * z).sum(dim=-1, keepdim=True)
    return out, S, z


# ---------------------------------------------------------------- a linear recurrence, three ways

def recurrence(a, u):
    """h_t = a_t h_{t-1} + u_t, one step after another. a and u: [T]."""
    h, out = torch.zeros(()), []
    for t in range(len(u)):
        h = a[t] * h + u[t]
        out.append(h)
    return torch.stack(out)


def convolution(a, u):
    """The same when a is one fixed number: h_t is a sum over the past with weights a^0, a^1, a^2, ..."""
    kernel = a ** torch.arange(len(u))
    return torch.stack([(kernel[:t + 1].flip(0) * u[:t + 1]).sum() for t in range(len(u))])


def join(first, second):
    """Two steps (a1, u1) then (a2, u2) act like one step."""
    a1, u1 = first
    a2, u2 = second
    return a2 * a1, a2 * u1 + u2


def parallel_scan(a, u):
    """The same for any a_t, in about log2(T) rounds. In each round all joins could run at the same time."""
    pairs, gap = [(a[t], u[t]) for t in range(len(u))], 1
    while gap < len(pairs):
        pairs = [pairs[t] if t < gap else join(pairs[t - gap], pairs[t]) for t in range(len(pairs))]
        gap *= 2
    return torch.stack([h for _, h in pairs])


def delta_write(S, k, v):
    """Replace what is stored under key k (length 1) by v, instead of adding to it."""
    return S + torch.outer(k, v - k @ S)


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def check():
    k, v = torch.tensor([1.0, 2.0]), torch.tensor([10.0, 40.0])
    require((k @ v / k.sum()).item() == 30, "hand example with phi(x) = x gives 30")
    require(abs((k.softmax(0) @ v).item() - 31.93) < 0.01, "softmax gives 31.93 for query 1")
    require(abs(((10 * k).softmax(0) @ v).item() - 40) < 0.01, "softmax gives 40 for query 10")

    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 4, 50, 16, dtype=torch.float64) for _ in range(3))
    slow = linear_attention_slow(q, k, v)
    require(torch.allclose(linear_attention(q, k, v), slow), "running sums equal the full matrix")
    S, z, outs = q.new_zeros(2, 4, 16, 16), q.new_zeros(2, 4, 16), []
    for t in range(50):
        out, S, z = linear_attention_step(q[..., t, :], k[..., t, :], v[..., t, :], S, z)
        outs.append(out)
    require(torch.allclose(torch.stack(outs, dim=-2), slow), "one token at a time equals the full matrix")

    u, half = torch.tensor([1.0, 0.0, 0.0, 2.0]), torch.full((4,), 0.5)
    want = torch.tensor([1.0, 0.5, 0.25, 2.125])
    for name, got in (("recurrence", recurrence(half, u)), ("convolution", convolution(0.5, u)),
                      ("parallel scan", parallel_scan(half, u))):
        require(torch.allclose(got, want), f"{name} gives the hand example")
    a, u = torch.rand(37), torch.randn(37)
    require(torch.allclose(parallel_scan(a, u), recurrence(a, u), atol=1e-5), "scan with a changing a_t")

    k1, k2 = torch.tensor([1.0, 0.0]), torch.tensor([0.6, 0.8])
    S = delta_write(torch.zeros(2, 1), k1, torch.tensor([10.0]))
    S = delta_write(S, k2, torch.tensor([50.0]))
    require(abs((k2 @ S).item() - 50) < 1e-4, "the last delta write reads back exactly")
    require(abs((k1 @ S).item() - 36.4) < 1e-4, "and it damaged the first one: 36.4 instead of 10")

    for kind in KINDS:
        model = CopyModel(kind, 20).eval()
        ids = torch.randint(0, SYMBOLS, (2, 20))
        changed = ids.clone()
        changed[:, 12:] = torch.randint(0, SYMBOLS, (2, 8))
        require(torch.allclose(model(ids)[:, :12], model(changed)[:, :12], atol=1e-4), f"{kind}: no look ahead")


# ---------------------------------------------------------------- speed

@torch.no_grad()
def speed(heads=8, d_head=32, repeats=50):
    """Time to process ONE new token when `past` tokens came before. One layer, the shape of our model."""
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, heads, d_head) for _ in range(3))
    for past in (256, 1024, 4096, 16384, 65536):
        K, V = torch.randn(1, heads, past, d_head), torch.randn(1, heads, past, d_head)
        S, z = torch.randn(1, heads, d_head, d_head), torch.rand(1, heads, d_head) + 1
        times = {}
        for name in ("softmax", "linear"):
            start = time.perf_counter()
            for _ in range(repeats):
                if name == "softmax":
                    scores = q.unsqueeze(-2) @ K.transpose(-1, -2) / math.sqrt(d_head)
                    scores.softmax(dim=-1) @ V
                else:
                    linear_attention_step(q, k, v, S, z)
            times[name] = (time.perf_counter() - start) / repeats * 1e6
        log.info("past %6d  softmax %9.1f us  linear %9.1f us  values kept: %d and %d", past,
                 times["softmax"], times["linear"], K.numel() + V.numel(), S.numel() + z.numel())


# ---------------------------------------------------------------- the copy task

SYMBOLS, SEP = 16, 16
KINDS = {"softmax": ("softmax", "softmax"), "linear": ("linear", "linear"), "hybrid": ("linear", "softmax")}


def copy_batch(batch, n, gen):
    """n random symbols, a separator, then the same symbols again. Labels only on the second half."""
    s = torch.randint(0, SYMBOLS, (batch, n), generator=gen)
    ids = torch.cat((s, torch.full((batch, 1), SEP), s[:, :-1]), dim=1)
    labels = torch.cat((torch.full((batch, n), -100), s), dim=1)
    return ids, labels


class Mixer(nn.Module):
    def __init__(self, kind, d, heads):
        super().__init__()
        self.attend, self.heads = {"softmax": softmax_attention, "linear": linear_attention}[kind], heads
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        return self.out(self.attend(q, k, v).transpose(1, 2).reshape(B, T, d))


class CopyModel(nn.Module):
    def __init__(self, kind, ctx, d=64, heads=4):
        super().__init__()
        self.embed, self.pos = nn.Embedding(SYMBOLS + 1, d), nn.Embedding(ctx, d)
        self.layers = nn.ModuleList(
            nn.ModuleList((RMSNorm(d), Mixer(k, d, heads), RMSNorm(d), SwiGLU(d, 2 * d))) for k in KINDS[kind])
        self.norm, self.head = RMSNorm(d), nn.Linear(d, SYMBOLS, bias=False)

    def forward(self, ids):
        x = self.embed(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for norm1, mixer, norm2, ffn in self.layers:
            x = x + mixer(norm1(x))
            x = x + ffn(norm2(x))
        return self.head(self.norm(x))


def copy(lengths, heads, steps, lr, seeds, device):
    for n in lengths:
        for kind in KINDS:
            scores = []
            for seed in range(seeds):
                torch.manual_seed(seed)
                model = CopyModel(kind, 2 * n, heads=heads).to(device)
                gen = torch.Generator().manual_seed(1000 + seed)
                opt = torch.optim.AdamW(model.parameters(), lr=lr)
                for step in range(steps):
                    for group in opt.param_groups:                     # warm up, then fall to zero
                        group["lr"] = lr * min((step + 1) / 100, 1 - step / steps)
                    ids, labels = (t.to(device) for t in copy_batch(64, n, gen))
                    loss = F.cross_entropy(model(ids).flatten(0, 1), labels.flatten())
                    opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                ids, labels = (t.to(device) for t in copy_batch(256, n, torch.Generator().manual_seed(999_999)))
                with torch.no_grad():
                    right = model(ids).argmax(-1) == labels
                scores.append(right[:, n:].float().mean().item())
            log.info("length %3d  %-8s share copied, per seed: %s", n, kind, "  ".join(f"{s:.3f}" for s in scores))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["check", "speed", "copy"])
    parser.add_argument("--lengths", type=int, nargs="+", default=[8, 16, 32, 64, 128])
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.what == "check":
        check()
    elif args.what == "speed":
        speed()
    else:
        copy(args.lengths, args.heads, args.steps, args.lr, args.seeds, args.device)
