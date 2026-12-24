"""Lesson 6.17: smaller attention. The two experiments in this file have not been run yet.

python code/gqa_lab.py check                     # hand sums, GQA against SDPA, MLA absorbed against plain, windows
python code/gqa_lab.py convert                   # project 1 models: mean-pool key-value heads, loss before and after
python code/gqa_lab.py convert --uptrain 100     # the same, then a short extra training for every model, control included
python code/gqa_lab.py window                    # project 1 models: loss with a sliding window added after training

The experiments read the three models and val.npy saved by project 1 (lesson 6.13).
Nothing here is imported by other lessons.
"""
import argparse
import logging
import math
import sys
import types
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from block_lab import Config, TinyLM, count_params  # noqa: E402

log = logging.getLogger(__name__)
PROJECT = HERE / "project_story_model"


# ---------- 1. Paper sums ----------
def cache_values_per_token(n_layers, kind, n_kv_heads=None, d_head=None, d_latent=None, d_rope=None):
    """Numbers kept per token: 'kv' for MHA, GQA and MQA, 'mla' for a latent plus a shared RoPE key."""
    if kind == "kv":
        return 2 * n_layers * n_kv_heads * d_head
    if kind == "mla":
        return n_layers * (d_latent + d_rope)
    raise ValueError(kind)


def window_reach(n_layers, window):
    """How far back the last layer can see, when each query sees itself and window - 1 earlier keys."""
    return n_layers * (window - 1)


# ---------- 2. Grouped-query attention ----------
def gqa_attention(q, k, v, causal=True):
    """q: [B, Hq, T, d]; k, v: [B, Hkv, T, d]. Query head h uses key-value head h // (Hq // Hkv).

    The groups are a view, so no key or value is copied.
    """
    b, hq, t, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    qg = q.view(b, hkv, group, t, d)                                   # heads kv*group .. kv*group + group - 1
    scores = qg @ k.unsqueeze(2).transpose(-2, -1) / math.sqrt(d)      # [B, Hkv, group, T, T]
    if causal:
        future = torch.ones(t, k.shape[2], dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    out = scores.softmax(dim=-1) @ v.unsqueeze(2)                      # [B, Hkv, group, T, d]
    return out.reshape(b, hq, t, d)


def mean_pool_kv(weight, n_heads, n_kv_heads, d_head):
    """Turn a [n_heads * d_head, d_model] key or value projection into [n_kv_heads * d_head, d_model]
    by averaging the heads of each group, the conversion of the GQA paper."""
    d_model = weight.shape[1]
    grouped = weight.view(n_kv_heads, n_heads // n_kv_heads, d_head, d_model)
    return grouped.mean(dim=1).reshape(n_kv_heads * d_head, d_model)


# ---------- 3. Multi-head latent attention, a small version ----------
def rope_pairs(x, positions, theta=10000.0):
    """Turn each neighbouring pair of the last dimension of x [..., T, d] by position x speed."""
    d = x.shape[-1]
    speed = theta ** (-torch.arange(0, d, 2, dtype=x.dtype) / d)
    angle = positions[:, None].to(x.dtype) * speed                     # [T, d / 2]
    cos, sin = angle.cos(), angle.sin()
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


def make_mla_weights(d_model, n_heads, d_head, d_latent, d_rope, generator):
    def w(rows, cols):
        return torch.randn(rows, cols, generator=generator, dtype=torch.float64) / math.sqrt(cols)
    return {
        "down_kv": w(d_latent, d_model),            # h -> latent c, the only per-head-free thing cached
        "up_k": w(n_heads * d_head, d_latent),      # latent -> keys of every head
        "up_v": w(n_heads * d_head, d_latent),      # latent -> values of every head
        "q": w(n_heads * d_head, d_model),
        "q_rope": w(n_heads * d_rope, d_model),     # the part of each query that carries position
        "k_rope": w(d_rope, d_model),               # one RoPE key shared by all heads, also cached
        "out": w(d_model, n_heads * d_head),
    }


def mla_cache(h, p):
    """What MLA keeps per token: the latent [T, d_latent] and the shared RoPE key [T, d_rope]."""
    positions = torch.arange(h.shape[0])
    return h @ p["down_kv"].T, rope_pairs(h @ p["k_rope"].T, positions)


def mla_queries(h, p, n_heads, d_head, d_rope):
    t = h.shape[0]
    positions = torch.arange(t)
    q_content = (h @ p["q"].T).view(t, n_heads, d_head).transpose(0, 1)                 # [H, T, d_head]
    q_rope = rope_pairs((h @ p["q_rope"].T).view(t, n_heads, d_rope).transpose(0, 1), positions)
    return q_content, q_rope


def causal_softmax(scores):
    t = scores.shape[-1]
    future = torch.ones(t, t, dtype=torch.bool).triu(1)
    return scores.masked_fill(future, float("-inf")).softmax(dim=-1)


def mla_plain(h, p, n_heads, d_head, d_rope):
    """Rebuild every head's keys and values from the latent, then ordinary attention."""
    t = h.shape[0]
    latent, k_rope = mla_cache(h, p)
    k = (latent @ p["up_k"].T).view(t, n_heads, d_head).transpose(0, 1)                 # [H, T, d_head]
    v = (latent @ p["up_v"].T).view(t, n_heads, d_head).transpose(0, 1)
    q_content, q_rope = mla_queries(h, p, n_heads, d_head, d_rope)
    scores = (q_content @ k.transpose(-2, -1) + q_rope @ k_rope.T) / math.sqrt(d_head + d_rope)
    out = causal_softmax(scores) @ v                                                     # [H, T, d_head]
    return out.transpose(0, 1).reshape(t, -1) @ p["out"].T


def mla_absorbed(h, p, n_heads, d_head, d_rope):
    """Never build keys or values. Move up_k into the query and up_v after the weighted sum."""
    t = h.shape[0]
    latent, k_rope = mla_cache(h, p)
    up_k = p["up_k"].view(n_heads, d_head, -1)                         # [H, d_head, d_latent]
    up_v = p["up_v"].view(n_heads, d_head, -1)
    q_content, q_rope = mla_queries(h, p, n_heads, d_head, d_rope)
    q_latent = q_content @ up_k                                        # [H, T, d_latent]
    scores = (q_latent @ latent.T + q_rope @ k_rope.T) / math.sqrt(d_head + d_rope)
    mixed = causal_softmax(scores) @ latent                            # [H, T, d_latent]
    out = mixed @ up_v.transpose(-2, -1)                               # [H, T, d_head]
    return out.transpose(0, 1).reshape(t, -1) @ p["out"].T


# ---------- 4. Sliding windows ----------
def window_mask(t, window):
    """True where query i may attend key j: i - window < j <= i."""
    i = torch.arange(t)[:, None]
    j = torch.arange(t)[None, :]
    return (j <= i) & (j > i - window)


class RollingCache:
    """Keeps the keys of the last `window` positions in slot position % window."""

    def __init__(self, window):
        self.window = window
        self.slots = [None] * window

    def add(self, position, key):
        self.slots[position % self.window] = (position, key)

    def positions(self):
        return sorted(p for p, _ in (s for s in self.slots if s is not None))


def require(ok, name):
    if not ok:
        raise AssertionError(name)
    log.info("ok  %s", name)


def check():
    # hand sums from the lesson
    require(cache_values_per_token(6, "kv", 8, 32) * 2 == 6144, "our model: 6,144 bytes per token")
    require(cache_values_per_token(6, "kv", 2, 32) * 2 == 1536, "with 2 key-value heads: 1,536")
    require(cache_values_per_token(6, "kv", 1, 32) * 2 == 768, "with 1: 768")
    modern = Config(norm="rms", ffn="swiglu", pos="rope")
    require(count_params(modern)["total"] == 5_868_800, "modern model")
    require(count_params(replace(modern, n_kv_heads=2))["total"] == 5_278_976, "GQA-2")
    require(count_params(replace(modern, n_kv_heads=2, d_ff=832))["total"] == 5_868_800, "GQA-2, d_ff 832")
    require(count_params(replace(modern, n_kv_heads=1, d_ff=853))["total"] == 5_867_264, "MQA, d_ff 853")
    mha = cache_values_per_token(1, "kv", 128, 128)
    mla = cache_values_per_token(1, "mla", d_latent=512, d_rope=64)
    require(mha == 32_768 and mla == 576 and round(mha / mla, 1) == 56.9, "DeepSeek-V3 layer: 32,768 against 576")
    require(window_reach(6, 64) == 378, "reach of 6 layers with a window of 64")

    # GQA three ways
    torch.manual_seed(0)
    q = torch.randn(2, 8, 11, 16, dtype=torch.float64)
    k, v = torch.randn(2, 2, 11, 16, dtype=torch.float64), torch.randn(2, 2, 11, 16, dtype=torch.float64)
    copied = F.scaled_dot_product_attention(q, k.repeat_interleave(4, 1), v.repeat_interleave(4, 1), is_causal=True)
    require(torch.allclose(gqa_attention(q, k, v), copied), "grouped view equals copied heads")
    require(torch.allclose(F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True), copied),
            "SDPA enable_gqa equals copied heads")

    # mean pooling keeps the shape the model expects, and with groups of one it changes nothing
    w = torch.randn(8 * 32, 256)
    require(mean_pool_kv(w, 8, 2, 32).shape == (64, 256), "pooled shape")
    require(torch.equal(mean_pool_kv(w, 8, 8, 32), w), "pooling with groups of one is the identity")

    # MLA: absorbed equals plain
    g = torch.Generator().manual_seed(0)
    p = make_mla_weights(d_model=64, n_heads=4, d_head=16, d_latent=24, d_rope=8, generator=g)
    h = torch.randn(9, 64, generator=g, dtype=torch.float64)
    require(torch.allclose(mla_plain(h, p, 4, 16, 8), mla_absorbed(h, p, 4, 16, 8)), "MLA absorbed equals plain")
    latent, k_rope = mla_cache(h, p)
    require(latent.shape[1] + k_rope.shape[1] == 32, "MLA caches 24 + 8 numbers per token")

    # windows: reach through stacked layers, and the rolling buffer
    t, window, layers = 40, 4, 3
    m = window_mask(t, window).double()
    seen = torch.linalg.matrix_power(m, layers) > 0                    # who can reach whom after 3 layers
    require(int(seen[-1].sum()) == window_reach(layers, window) + 1, "reach through stacked windows")
    cache = RollingCache(window)
    for pos in range(10):
        cache.add(pos, None)
    require(cache.positions() == [6, 7, 8, 9], "rolling cache keeps the last window")


# ---------- 5. Experiments on the project 1 models ----------
def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_project_model(seed, device):
    model = TinyLM(Config())                                           # project 1 uses the default config
    model.load_state_dict(torch.load(PROJECT / "results" / f"seed{seed}.pt", map_location="cpu"))
    return model.to(device).eval()


def to_gqa(model, n_kv_heads):
    """A copy of an MHA TinyLM with n_kv_heads, its key and value projections mean-pooled."""
    cfg = replace(model.cfg, n_kv_heads=n_kv_heads)
    new = TinyLM(cfg)
    state = {}
    for name, value in model.state_dict().items():
        if name.endswith(("attn.k.weight", "attn.v.weight")):
            value = mean_pool_kv(value, cfg.n_heads, n_kv_heads, cfg.d_head)
        state[name] = value
    new.load_state_dict(state)
    return new.to(next(model.parameters()).device).eval()


def load_val():
    return torch.from_numpy(np.load(PROJECT / "data" / "val.npy").astype(np.int64))


def val_loss(model, val_ids):
    from train_lab import evaluate
    return evaluate(model, val_ids, batch_size=32, max_windows=len(val_ids))


def convert(seeds, groups, uptrain):
    device = pick_device()
    val_ids = load_val()
    train_ids = torch.from_numpy(np.load(PROJECT / "data" / "train.npy").astype(np.int64)) if uptrain else None
    for seed in seeds:
        base = load_project_model(seed, device)
        for n_kv in groups:
            model = to_gqa(base, n_kv)
            before = val_loss(model, val_ids)
            line = f"seed {seed}  kv heads {n_kv}  cache {cache_values_per_token(6, 'kv', n_kv, 32) * 2:5d} B/token" \
                   f"  loss right after pooling {before:.4f}"
            if uptrain:
                from train_lab import train
                model.train()
                # n_kv = 8 is the control: the same extra steps with nothing pooled
                train(model, train_ids, val_ids, steps=uptrain, batch_size=32, lr=3e-4, warmup=10,
                      seed=seed, device=device, eval_every=uptrain)
                line += f"  after {uptrain} more steps {val_loss(model.eval(), val_ids):.4f}"
            log.info(line)


def windowed_forward(self, x, rope=None, past=None, window=None):
    """Attention.forward of block_lab with a band mask. Only for scoring whole windows, without a cache."""
    b, t, _ = x.shape
    q = self.q(x).view(b, t, -1, self.cfg.d_head).transpose(1, 2)
    k = self.k(x).view(b, t, -1, self.cfg.d_head).transpose(1, 2)
    v = self.v(x).view(b, t, -1, self.cfg.d_head).transpose(1, 2)
    if rope is not None:
        from block_lab import rotate
        q, k = rotate(q, *rope), rotate(k, *rope)
    repeat = self.cfg.n_heads // self.cfg.n_kv_heads
    if repeat > 1:
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(t, window).to(x.device))
    return self.out(y.transpose(1, 2).reshape(b, t, -1)), (k, v)


def window_lab(seeds, windows):
    device = pick_device()
    val_ids = load_val()
    for seed in seeds:
        model = load_project_model(seed, device)
        for w in windows:
            for block in model.blocks:
                block.attn.forward = types.MethodType(
                    lambda self, x, rope=None, past=None, w=w: windowed_forward(self, x, rope, past, w), block.attn)
            log.info("seed %d  window %4d  reach %5d  loss %.4f", seed, w, window_reach(6, w), val_loss(model, val_ids))


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "convert", "window"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--groups", type=int, nargs="+", default=[8, 4, 2, 1])
    parser.add_argument("--uptrain", type=int, default=0, help="extra training steps after pooling (0 = none)")
    parser.add_argument("--windows", type=int, nargs="+", default=[256, 128, 64, 32, 16, 8])
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "convert":
        convert(args.seeds, args.groups, args.uptrain)
    else:
        window_lab(args.seeds, args.windows)


if __name__ == "__main__":
    main()
