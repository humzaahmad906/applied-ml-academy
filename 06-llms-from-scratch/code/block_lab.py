"""Lesson 6.8: the transformer block. The experiment in this file has not been run yet.

python code/block_lab.py check    # hand sums, parameter counts, causality, cache, and a comparison with Llama
python code/block_lab.py signal   # gradient size at each depth, before any training
python code/block_lab.py          # the ablation: train five versions of a stack on a toy task

Other lessons import Config, TinyLM and count_params from here.
"""
import argparse
import logging
import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

log = logging.getLogger(__name__)


@dataclass
class Config:
    vocab_size: int = 4096
    n_layers: int = 6
    d_model: int = 256
    n_heads: int = 8
    n_kv_heads: int = 8
    ctx: int = 256
    d_ff: int | None = None          # None: 4d for GELU, 8/3 d rounded up to a multiple of 64 for SwiGLU
    norm: str = "layer"              # "layer" or "rms"
    ffn: str = "gelu"                # "gelu" or "swiglu"
    pos: str = "learned"             # "learned" or "rope"
    rope_theta: float = 10000.0
    fused_attention: bool = False
    tie: bool = True

    def __post_init__(self):
        if self.norm not in ("layer", "rms"):
            raise ValueError(f"unknown norm {self.norm!r}")
        if self.ffn not in ("gelu", "swiglu"):
            raise ValueError(f"unknown ffn {self.ffn!r}")
        if self.pos not in ("learned", "rope"):
            raise ValueError(f"unknown pos {self.pos!r}")
        if self.d_model % self.n_heads or self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must divide d_model, and n_kv_heads must divide n_heads")

    @property
    def d_head(self):
        return self.d_model // self.n_heads

    @property
    def ffn_width(self):
        if self.d_ff is not None:
            return self.d_ff
        if self.ffn == "gelu":
            return 4 * self.d_model
        return 64 * math.ceil(8 * self.d_model / (3 * 64))


class LayerNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        y = x.float()
        y = y - y.mean(dim=-1, keepdim=True)
        y = y / torch.sqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.gain * y).to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        y = x.float()                                             # square and average in 32 bits
        y = y / torch.sqrt(y.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (self.gain * y).to(x.dtype)


class GeluFFN(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.up = nn.Linear(d, width, bias=False)
        self.down = nn.Linear(width, d, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x)))


class SwiGLU(nn.Module):
    def __init__(self, d, width):
        super().__init__()
        self.gate = nn.Linear(d, width, bias=False)
        self.up = nn.Linear(d, width, bias=False)
        self.down = nn.Linear(width, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def rope_tables(d_head, ctx, theta):
    speed = theta ** (-torch.arange(0, d_head, 2).float() / d_head)
    angle = torch.arange(ctx).float()[:, None] * speed            # [ctx, d_head / 2]
    return angle.cos(), angle.sin()


def rotate(x, cos, sin):
    """Turn each neighbouring pair of x [B, heads, T, d_head] by the angle of its position (lesson 6.7)."""
    a, b = x[..., 0::2].float(), x[..., 1::2].float()
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.k = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, bias=False)
        self.v = nn.Linear(cfg.d_model, cfg.n_kv_heads * cfg.d_head, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x, rope=None, past=None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, -1, self.cfg.d_head).transpose(1, 2)      # [B, heads, T, d_head]
        k = self.k(x).view(B, T, -1, self.cfg.d_head).transpose(1, 2)
        v = self.v(x).view(B, T, -1, self.cfg.d_head).transpose(1, 2)
        if rope is not None:
            q, k = rotate(q, *rope), rotate(k, *rope)
        if past is not None:
            k, v = torch.cat((past[0], k), dim=2), torch.cat((past[1], v), dim=2)
        present = (k, v)

        repeat = self.cfg.n_heads // self.cfg.n_kv_heads
        if repeat > 1:                                                      # GQA, lesson 6.17
            k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)

        total = k.shape[2]
        # row i may look at every cached token, and at new tokens up to itself
        allowed = torch.ones(T, total, dtype=torch.bool, device=x.device).tril(total - T)
        if self.cfg.fused_attention:
            if total == T:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        else:
            scores = q @ k.transpose(-1, -2) / math.sqrt(self.cfg.d_head)
            weights = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
            y = weights @ v
        return self.out(y.transpose(1, 2).reshape(B, T, -1)), present


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        norm = RMSNorm if cfg.norm == "rms" else LayerNorm
        ffn = SwiGLU if cfg.ffn == "swiglu" else GeluFFN
        self.attn_norm = norm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn_norm = norm(cfg.d_model)
        self.ffn = ffn(cfg.d_model, cfg.ffn_width)

    def forward(self, x, rope=None, past=None):
        moved, present = self.attn(self.attn_norm(x), rope, past)
        x = x + moved
        x = x + self.ffn(self.ffn_norm(x))
        return x, present


class TinyLM(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        if cfg.pos == "learned":
            self.pos = nn.Embedding(cfg.ctx, cfg.d_model)
        else:
            cos, sin = rope_tables(cfg.d_head, cfg.ctx, cfg.rope_theta)
            self.register_buffer("cos", cos, persistent=False)             # fixed, so not saved
            self.register_buffer("sin", sin, persistent=False)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.final_norm = (RMSNorm if cfg.norm == "rms" else LayerNorm)(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self._init_weights()
        if cfg.tie:
            self.head.weight = self.embed.weight

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for block in self.blocks:                                           # the two layers that write
            for writer in (block.attn.out, block.ffn.down):
                nn.init.normal_(writer.weight, std=0.02 / math.sqrt(2 * self.cfg.n_layers))

    def forward(self, ids, cache=None, start_pos=0):
        """ids [B, T] -> (logits [B, T, V], cache). cache=[] starts a cache, None keeps none."""
        end = start_pos + ids.shape[1]
        if end > self.cfg.ctx:
            raise ValueError(f"position {end} is past the context of {self.cfg.ctx}")
        if cache and cache[0][0].shape[2] != start_pos:
            raise ValueError("start_pos must equal the number of cached tokens")
        x, rope = self.embed(ids), None
        if self.cfg.pos == "learned":
            x = x + self.pos(torch.arange(start_pos, end, device=ids.device))
        else:
            rope = (self.cos[start_pos:end], self.sin[start_pos:end])
        new_cache = None if cache is None else []
        for i, block in enumerate(self.blocks):
            x, present = block(x, rope, cache[i] if cache else None)
            if new_cache is not None:
                new_cache.append(present)
        return self.head(self.final_norm(x)), new_cache


def count_params(cfg):
    """Count from the formula, without building the model."""
    d, kv = cfg.d_model, cfg.n_kv_heads * cfg.d_head
    embedding = cfg.vocab_size * d * (1 if cfg.tie else 2)
    if cfg.pos == "learned":
        embedding += cfg.ctx * d
    attention = cfg.n_layers * (2 * d * d + 2 * d * kv)                     # q and out, k and v
    ffn = cfg.n_layers * (3 if cfg.ffn == "swiglu" else 2) * d * cfg.ffn_width
    norms = (2 * cfg.n_layers + 1) * d
    return {"embedding": embedding, "attention": attention, "ffn": ffn, "norms": norms,
            "total": embedding + attention + ffn + norms}


# ---------------------------------------------------------------- checks

GPT2_STYLE = Config()
MODERN = Config(norm="rms", ffn="swiglu", pos="rope")


def to_llama(model):
    """Copy a modern TinyLM into the Llama class of transformers. Needs transformers."""
    from transformers import LlamaConfig, LlamaForCausalLM
    c = model.cfg
    llama = LlamaForCausalLM(LlamaConfig(
        vocab_size=c.vocab_size, hidden_size=c.d_model, intermediate_size=c.ffn_width,
        num_hidden_layers=c.n_layers, num_attention_heads=c.n_heads, num_key_value_heads=c.n_kv_heads,
        max_position_embeddings=c.ctx, rms_norm_eps=1e-5, tie_word_embeddings=c.tie))

    def reorder(weight, heads):
        # we rotate neighbours (0,1), (2,3); Llama in transformers rotates (0, half), (1, half + 1)
        return weight.view(heads, c.d_head // 2, 2, -1).transpose(1, 2).reshape(weight.shape)

    state = {"model.embed_tokens.weight": model.embed.weight, "model.norm.weight": model.final_norm.gain,
             "lm_head.weight": model.head.weight}
    for i, b in enumerate(model.blocks):
        p = f"model.layers.{i}."
        state |= {p + "self_attn.q_proj.weight": reorder(b.attn.q.weight, c.n_heads),
                  p + "self_attn.k_proj.weight": reorder(b.attn.k.weight, c.n_kv_heads),
                  p + "self_attn.v_proj.weight": b.attn.v.weight,
                  p + "self_attn.o_proj.weight": b.attn.out.weight,
                  p + "mlp.gate_proj.weight": b.ffn.gate.weight,
                  p + "mlp.up_proj.weight": b.ffn.up.weight,
                  p + "mlp.down_proj.weight": b.ffn.down.weight,
                  p + "input_layernorm.weight": b.attn_norm.gain,
                  p + "post_attention_layernorm.weight": b.ffn_norm.gain}
    llama.load_state_dict(state)                                            # strict: every name must match
    return llama.eval()


def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


@torch.no_grad()
def check():
    torch.manual_seed(0)
    got = RMSNorm(2)(torch.tensor([3.0, 4.0]))
    require(torch.allclose(got, torch.tensor([0.8485, 1.1314]), atol=1e-4), "RMSNorm of [3, 4]")
    got = LayerNorm(2)(torch.tensor([3.0, 4.0]))
    require(torch.allclose(got, torch.tensor([-1.0, 1.0]), atol=1e-4), "LayerNorm of [3, 4]")

    require(count_params(GPT2_STYLE)["total"] == 5_836_032, "GPT-2 style count")
    require(count_params(MODERN)["total"] == 5_868_800, "modern count")
    require(count_params(replace(MODERN, n_kv_heads=2))["total"] == 5_278_976, "modern count, 2 KV heads")

    ids = torch.randint(0, 4096, (2, 40))
    for cfg in (GPT2_STYLE, MODERN, replace(MODERN, n_kv_heads=2), replace(MODERN, tie=False)):
        model = TinyLM(cfg).eval()
        require(count_params(cfg)["total"] == sum(p.numel() for p in model.parameters()),
                f"formula equals module: {cfg.norm}, {cfg.pos}, kv {cfg.n_kv_heads}, tie {cfg.tie}")
        full, _ = model(ids)

        changed = ids.clone()
        changed[:, 25:] = torch.randint(0, 4096, (2, 15))
        require(torch.allclose(model(changed)[0][:, :25], full[:, :25], atol=1e-5), "no look into the future")

        first, cache = model(ids[:, :30], cache=[])
        rest, cache = model(ids[:, 30:37], cache=cache, start_pos=30)
        last = [first, rest]
        for t in range(37, 40):
            step, cache = model(ids[:, t:t + 1], cache=cache, start_pos=t)
            last.append(step)
        require(torch.allclose(torch.cat(last, dim=1), full, atol=1e-5), "cached equals uncached")

        fused = TinyLM(replace(cfg, fused_attention=True)).eval()
        fused.load_state_dict(model.state_dict())
        require(torch.allclose(fused(ids)[0], full, atol=1e-5), "fused equals hand-written")

        loss = F.cross_entropy(full[:, :-1].flatten(0, 1), ids[:, 1:].flatten()).item()
        require(abs(loss - math.log(4096)) < 0.3, "starting loss is near ln 4096")

    model = TinyLM(replace(MODERN, n_kv_heads=2)).eval()
    try:
        llama = to_llama(model)
    except ImportError:
        log.info("skipped: transformers is not installed, so no comparison with Llama")
        return
    require(torch.allclose(llama(ids).logits, model(ids)[0], atol=1e-4), "same logits as Llama in transformers")


# ---------------------------------------------------------------- the experiment

KINDS = ("pre", "post", "no residual", "no ffn", "no norm")


def run_stack(model, ids, kind, states=None):
    """The same layers wired in different ways. Collects the input of every block in `states`."""
    T = ids.shape[1]
    x, rope = model.embed(ids), (model.cos[:T], model.sin[:T])
    for b in model.blocks:
        if states is not None:
            x.retain_grad()
            states.append(x)
        if kind == "pre":
            x = x + b.attn(b.attn_norm(x), rope)[0]
            x = x + b.ffn(b.ffn_norm(x))
        elif kind == "post":
            x = b.attn_norm(x + b.attn(x, rope)[0])
            x = b.ffn_norm(x + b.ffn(x))
        elif kind == "no residual":
            x = b.attn(b.attn_norm(x), rope)[0]
            x = b.ffn(b.ffn_norm(x))
        elif kind == "no ffn":
            x = x + b.attn(b.attn_norm(x), rope)[0]
        elif kind == "no norm":
            x = x + b.attn(x, rope)[0]
            x = x + b.ffn(x)
        else:
            raise ValueError(f"unknown kind {kind!r}")
    return model.head(model.final_norm(x))


def xor_batch(n, length, generator):
    """Random bits. The label at position t is bit t XOR bit t-1. Position 0 has no label."""
    ids = torch.randint(0, 2, (n, length), generator=generator)
    labels = torch.full_like(ids, -100)
    labels[:, 1:] = ids[:, 1:] ^ ids[:, :-1]
    return ids, labels


def small_config(layers):
    return Config(vocab_size=2, n_layers=layers, d_model=64, n_heads=4, n_kv_heads=4, ctx=32,
                  norm="rms", ffn="swiglu", pos="rope", tie=False)


def signal(layers=12):
    for kind in KINDS:
        torch.manual_seed(0)
        model, states = TinyLM(small_config(layers)), []
        ids, labels = xor_batch(64, 32, torch.Generator().manual_seed(1))
        F.cross_entropy(run_stack(model, ids, kind, states).flatten(0, 1), labels.flatten()).backward()
        size = "  ".join(f"{s.grad.norm().item():.1e}" for s in states)
        log.info("%-12s gradient at the input of block 1 to %d: %s", kind, layers, size)


def train_one(kind, layers, seed, steps, lr):
    torch.manual_seed(seed)
    model = TinyLM(small_config(layers))
    draw = torch.Generator().manual_seed(1000 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(steps):
        ids, labels = xor_batch(64, 32, draw)
        loss = F.cross_entropy(run_stack(model, ids, kind).flatten(0, 1), labels.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    ids, labels = xor_batch(512, 32, torch.Generator().manual_seed(999_999))   # same test set for all
    with torch.no_grad():
        guess = run_stack(model, ids, kind).argmax(-1)
    return (guess == labels)[:, 1:].float().mean().item()


def ablation(steps, lr, seeds):
    for layers in (2, 12):
        for kind in KINDS:
            scores = [train_one(kind, layers, s, steps, lr) for s in range(seeds)]
            log.info("%2d layers, %-12s accuracy per seed: %s", layers, kind,
                     "  ".join(f"{s:.3f}" for s in scores))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", default="ablation", choices=["check", "signal", "ablation"])
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if args.what == "check":
        check()
    elif args.what == "signal":
        signal()
    else:
        ablation(args.steps, args.lr, args.seeds)
