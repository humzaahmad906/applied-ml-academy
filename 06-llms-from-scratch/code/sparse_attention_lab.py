"""Lesson 6.37: sparse attention and new residual paths. "check", "cost" and "depth" were tried on a laptop CPU.

"select" was tried only as a short toy run on one seed, to see that it works. Its full setting has not been run yet.

python code/sparse_attention_lab.py check    # the hand sums, and every shortcut against the slow way
python code/sparse_attention_lab.py cost     # cache and attention work of three published models at any context
python code/sparse_attention_lab.py depth    # what a deep stack of mixing matrices does to the residual streams
python code/sparse_attention_lab.py select   # same number of keys, four ways to choose them
"""
import argparse
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from block_lab import RMSNorm, SwiGLU
from linear_attention_lab import SYMBOLS, copy_batch

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- attention on chosen keys

def causal(T, device=None):
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def masked_weights(scores, allowed):
    """Softmax over the allowed keys only. scores: [B, H, T, S], allowed: [T, S] or [B, 1, T, S]."""
    return scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)


def top_k_mask(index_scores, k, allowed):
    """True for the k best allowed keys of each query. index_scores: [B, T, S]."""
    hidden = index_scores.masked_fill(~allowed, float("-inf"))
    best = hidden.topk(min(k, hidden.shape[-1]), dim=-1).indices
    return torch.zeros_like(hidden, dtype=torch.bool).scatter_(-1, best, True) & allowed


def gather_attention(q, k, v, best):
    """What a real kernel does: fetch the chosen rows, never touch the others. q, k, v: [T, d], best: [T, K]."""
    scores = (q.unsqueeze(1) * k[best]).sum(-1) / math.sqrt(q.shape[-1])
    return (scores.softmax(dim=-1).unsqueeze(-1) * v[best]).sum(1)


class Indexer(nn.Module):
    """A cheap score for every (query, key) pair: few heads, small vectors, no softmax."""

    def __init__(self, d, heads=2, d_index=8):
        super().__init__()
        self.heads = heads
        self.q, self.k = nn.Linear(d, heads * d_index, bias=False), nn.Linear(d, d_index, bias=False)
        self.w = nn.Linear(d, heads, bias=False)

    def forward(self, x):
        q = self.q(x).unflatten(-1, (self.heads, -1))                          # [B, T, H, d_index]
        match = torch.einsum("bthd,bsd->bths", q, self.k(x)).relu()
        return (self.w(x).unsqueeze(-1) * match).sum(dim=2)                    # [B, T, S]


def indexer_loss(index_scores, weights, allowed):
    """KL(p || softmax(index)), p = the attention weights averaged over the heads. weights: [B, H, T, S]."""
    p = weights.mean(dim=1).detach()
    log_q = index_scores.masked_fill(~allowed, float("-inf")).log_softmax(dim=-1)
    terms = p * (p.clamp_min(1e-12).log() - log_q)
    return terms.masked_fill(~allowed, 0.0).sum(-1).mean()


# ---------------------------------------------------------------- compressed blocks

def compress(c, z, m):
    """Every m rows become one: a weighted average with its own weights in every channel. c, z: [T, d]."""
    full = len(c) // m * m                                                     # an unfinished block waits
    c, z = c[:full].view(-1, m, c.shape[-1]), z[:full].view(-1, m, z.shape[-1])
    return (z.softmax(dim=1) * c).sum(dim=1)


def visible_blocks(T, m):
    """Token t may read block s only if all m tokens of the block are at positions up to t."""
    t = torch.arange(T).unsqueeze(1)
    return torch.arange(T // m).unsqueeze(0) < (t + 1) // m


# ---------------------------------------------------------------- residual streams

def sinkhorn(raw, steps=20):
    """exp, then divide columns and rows by their sums, again and again."""
    m = raw.exp()
    for _ in range(steps):
        m = m / m.sum(dim=-2, keepdim=True)
        m = m / m.sum(dim=-1, keepdim=True)
    return m


def hyper_step(X, A, B, C, layer):
    """X: [n, d] streams. The layer sees one mixed vector; its output is written back to all streams."""
    return B @ X + C.unsqueeze(1) * layer(A @ X)


def depth(layers, spread, n=4, trials=200):
    """Multiply `layers` random mixing matrices, all close to the identity, with and without the constraint."""
    torch.manual_seed(0)
    differ = torch.eye(n, dtype=torch.float64) - 1 / n                         # removes the mean over streams
    for name in ("free", "sinkhorn"):
        gain, kept = [], []
        for _ in range(trials):
            total = torch.eye(n, dtype=torch.float64)
            for _ in range(layers):
                noise = spread * torch.randn(n, n, dtype=torch.float64)
                if name == "free":
                    step = torch.eye(n, dtype=torch.float64) + noise
                else:
                    step = sinkhorn(5.0 * torch.eye(n, dtype=torch.float64) + noise)
                total = step @ total
            gain.append(total.abs().sum(-1).max())
            kept.append(torch.linalg.matrix_norm(differ @ total @ differ, 2))
        gain, kept = torch.stack(gain), torch.stack(kept)
        log.info("%-9s largest row sum: median %.3g, worst %.3g   difference between streams kept: median %.3g",
                 name, gain.median(), gain.max(), kept.median())


# ---------------------------------------------------------------- the published models, by arithmetic

def published(tokens):
    """Per model: cache bytes per token, and multiply-adds of attention for one new token at this context.
    Sizes from the papers and configs (checked 23 December 2026). Scale factors of the formats are left out."""
    index = 64 * 128                                                           # one key against all index heads
    v32_key, v4_key = 128 * (576 + 512), 128 * (512 + 512)                     # score plus value, all heads
    v32_bytes = 61 * (512 + 64 * 2 + 128)
    v4_entry = 448 + 64 * 2
    v4_bytes = 30 * (v4_entry + 64) / 4 + 31 * v4_entry / 128
    return {
        "V3.2, all keys": (61 * (512 + 64 * 2), 61 * tokens * v32_key),
        "V3.2, top 2,048": (v32_bytes, 61 * (tokens * index + min(tokens, 2048) * v32_key)),
        "V4-Pro": (v4_bytes, 30 * (tokens / 4 * index + (min(tokens / 4, 1024) + 128) * v4_key)
                   + 31 * (tokens / 128 + 128) * v4_key),
    }


def cost(contexts):
    for tokens in contexts:
        for name, (size, work) in published(tokens).items():
            log.info("%9d tokens  %-16s cache %8.1f bytes per token, %7.2f GB   attention %8.1f billion multiply-adds",
                     tokens, name, size, size * tokens / 1e9, work / 1e9)


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def close(a, b, tol=1e-3):
    return abs(float(a) - b) < tol


def check():
    p, v = torch.tensor([0.02, 0.60, 0.03, 0.05, 0.28, 0.02]), torch.tensor([10.0, 20, 30, 40, 50, 60])
    require(close(p @ v, 30.3), "all six keys give 30.3")
    keep = torch.tensor([1, 4])
    require(close(p[keep] @ v[keep] / p[keep].sum(), 26 / 0.88), "the two best give 29.55")
    keep = torch.tensor([4, 5])
    require(close(p[keep] @ v[keep] / p[keep].sum(), 15.2 / 0.30), "the last two give 50.67")
    target, guess = torch.tensor([0.5, 0.25, 0.25]), torch.zeros(3)
    allowed = torch.ones(1, 3, dtype=torch.bool)
    require(close(indexer_loss(guess.view(1, 1, 3), target.view(1, 1, 1, 3), allowed), 0.0589), "KL of 0.0589")

    torch.manual_seed(0)
    T, d = 20, 8
    q, k, v = (torch.randn(T, d, dtype=torch.float64) for _ in range(3))
    scores, look = q @ k.T / math.sqrt(d), causal(T)
    chosen = top_k_mask(scores.unsqueeze(0), 5, look)
    masked = masked_weights(scores[None, None], chosen.unsqueeze(1))[0, 0] @ v
    best = scores.masked_fill(~look, float("-inf")).topk(5, dim=-1).indices
    require(torch.allclose(gather_attention(q, k, v, best)[5:], masked[5:]), "fetching k rows equals masking the rest")
    full = top_k_mask(scores.unsqueeze(0), T, look)
    require(bool((full[0] == look).all()), "k as large as the context gives back full attention")

    one = compress(torch.tensor([[10.0], [40.0]]), torch.tensor([[0.0], [math.log(3)]]), 2)
    require(close(one, 32.5), "a block of two becomes 32.5")
    c, z = torch.randn(23, 4), torch.randn(23, 4)
    changed = c.clone()
    changed[13:] += 1
    before, after = compress(c, z, 4), compress(changed, z, 4)
    seen = visible_blocks(23, 4)[12]
    require(before.shape[0] == 5 and torch.equal(before[seen], after[seen]), "blocks seen by token 12 ignore token 13")

    m = sinkhorn(torch.tensor([[1.0, 3.0], [1.0, 1.0]]).log(), steps=1)
    require(torch.allclose(m, torch.tensor([[0.4, 0.6], [2 / 3, 1 / 3]])), "one round of Sinkhorn by hand")
    m = sinkhorn(torch.tensor([[1.0, 3.0], [1.0, 1.0]]).log())
    require(close(m[0, 0], 0.3660) and close(m[1, 1], 0.3660), "after 20 rounds: 0.366 on the diagonal")
    mats = [sinkhorn(torch.randn(4, 4, dtype=torch.float64), 500) for _ in range(50)]
    total = torch.linalg.multi_dot(mats)
    ones = torch.ones(4, dtype=torch.float64)
    require(torch.allclose(total @ ones, ones) and torch.allclose(ones @ total, ones), "a product keeps both sums at 1")
    require(all(torch.linalg.matrix_norm(x, 2) <= 1 + 1e-9 for x in mats), "and never makes a vector longer")

    X = torch.tensor([[1.0], [3.0]])
    out = hyper_step(X, torch.tensor([0.5, 0.5]), torch.tensor([[0.9, 0.1], [0.1, 0.9]]), torch.tensor([1.0, 0.5]),
                     lambda x: 10 * x)
    require(torch.allclose(out, torch.tensor([[21.2], [12.8]])), "one hyper-connection step: 21.2 and 12.8")
    x = torch.randn(1, 5)
    same = hyper_step(x, torch.ones(1), torch.ones(1, 1), torch.ones(1), torch.tanh)
    require(torch.allclose(same, x + torch.tanh(x)), "one stream is the ordinary residual connection")

    L = 2 ** 20
    table = published(L)
    require(table["V3.2, top 2,048"][0] == 46848 and close(table["V4-Pro"][0], 4939.5), "bytes per token")
    require(close(table["V3.2, top 2,048"][1] / 1e9, 541.4, 0.1), "V3.2: 541.4 billion multiply-adds")
    require(close(table["V4-Pro"][1] / 1e9, 102.8, 0.1), "V4-Pro: 102.8 billion multiply-adds")


# ---------------------------------------------------------------- four ways to choose k keys

class SparseMixer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.index = Indexer(d)

    def forward(self, x, rule="all", k=0):
        B, T, d = x.shape
        q, key, v = self.qkv(x).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        scores, look = q @ key.transpose(-1, -2) / math.sqrt(q.shape[-1]), causal(T, x.device)
        index_scores = self.index(x.detach())                                  # its loss never reaches the model
        if rule == "all":
            allowed = look
        elif rule == "window":
            allowed = look & ~look.tril(-k)
        else:
            by = {"exact": masked_weights(scores, look).mean(1).detach(), "indexer": index_scores.detach()}[rule]
            allowed = top_k_mask(by, k, look).unsqueeze(1)
        weights = masked_weights(scores, allowed)
        inside = allowed.squeeze(1) if allowed.dim() == 4 else allowed
        self.loss = indexer_loss(index_scores, weights, inside)
        return self.out((weights @ v).transpose(1, 2).reshape(B, T, d))


class SparseModel(nn.Module):
    def __init__(self, ctx, d=64, heads=4, layers=2):
        super().__init__()
        self.embed, self.pos = nn.Embedding(SYMBOLS + 1, d), nn.Embedding(ctx, d)
        self.layers = nn.ModuleList(
            nn.ModuleList((RMSNorm(d), SparseMixer(d, heads), RMSNorm(d), SwiGLU(d, 2 * d))) for _ in range(layers))
        self.norm, self.head = RMSNorm(d), nn.Linear(d, SYMBOLS, bias=False)

    def forward(self, ids, rule="all", k=0):
        x = self.embed(ids) + self.pos(torch.arange(ids.shape[1], device=ids.device))
        for norm1, mixer, norm2, ffn in self.layers:
            x = x + mixer(norm1(x), rule, k)
            x = x + ffn(norm2(x))
        return self.head(self.norm(x)), sum(layer[1].loss for layer in self.layers)


def count_batch(batch, n, gen):
    """2n random symbols. Label in the second half: how many symbols below 4 came so far (15 means 15 or more)."""
    ids = torch.randint(0, SYMBOLS, (batch, 2 * n), generator=gen)
    labels = (ids < 4).cumsum(dim=1).clamp(max=15)
    labels[:, :n] = -100
    return ids, labels


TASKS = {"copy": copy_batch, "count": count_batch}


def fit(model, params, steps, lr, task, n, gen, device, use_lm, use_index, rule="all", k=0):
    opt = torch.optim.AdamW(params, lr=lr)
    for step in range(steps):
        for group in opt.param_groups:                                         # warm up, then fall to zero
            group["lr"] = lr * min((step + 1) / 100, 1 - step / steps)
        ids, labels = (t.to(device) for t in TASKS[task](64, n, gen))
        logits, index_loss = model(ids, rule, k)
        loss = use_lm * F.cross_entropy(logits.flatten(0, 1), labels.flatten()) + use_index * index_loss
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()


@torch.no_grad()
def share_right(model, task, n, device, rule="all", k=0):
    ids, labels = (t.to(device) for t in TASKS[task](256, n, torch.Generator().manual_seed(999_999)))
    return (model(ids, rule, k)[0].argmax(-1) == labels)[:, n:].float().mean().item()


def select(task, n, budgets, steps, joint, lr, seeds, device):
    for seed in range(seeds):
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(1000 + seed)
        model = SparseModel(2 * n).to(device)
        index = [p for name, p in model.named_parameters() if ".index." in name]
        rest = [p for name, p in model.named_parameters() if ".index." not in name]
        fit(model, rest, steps, lr, task, n, gen, device, 1.0, 0.0)                  # 1. full attention
        fit(model, index, steps, lr, task, n, gen, device, 0.0, 1.0)                 # 2. only the indexer
        log.info("seed %d  all %d keys: %.3f", seed, 2 * n, share_right(model, task, n, device))
        dense = {name: t.clone() for name, t in model.state_dict().items()}
        for k in budgets:
            line = "  ".join(f"{rule} {share_right(model, task, n, device, rule, k):.3f}"
                             for rule in ("window", "exact", "indexer"))
            if joint:                                                          # 3. train on with the sparse choice
                fit(model, index + rest, joint, lr / 10, task, n, gen, device, 1.0, 1.0, "indexer", k)
                line += f"  indexer, trained on {share_right(model, task, n, device, 'indexer', k):.3f}"
                model.load_state_dict(dense)
            log.info("seed %d  k = %3d  %s", seed, k, line)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["check", "cost", "depth", "select"])
    parser.add_argument("--context", type=int, nargs="+", default=[4096, 131072, 1048576])
    parser.add_argument("--layers", type=int, default=122)
    parser.add_argument("--spread", type=float, default=0.1)
    parser.add_argument("--task", choices=list(TASKS), default="copy")
    parser.add_argument("--length", type=int, default=32)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 2, 4, 8, 16])
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--joint", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.what == "check":
        check()
    elif args.what == "cost":
        cost(args.context)
    elif args.what == "depth":
        depth(args.layers, args.spread)
    else:
        select(args.task, args.length, args.k, args.steps, args.joint, args.lr, args.seeds, args.device)
