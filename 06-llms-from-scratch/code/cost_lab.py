"""Lesson 6.9: counting the cost. The measurements in this file have not been run yet.

python code/cost_lab.py check                    # the hand sums of the lesson, and FLOPs counted by PyTorch
python code/cost_lab.py price --tokens 300e6     # the bill for a run, on paper
python code/cost_lab.py measure --peak 989.5e12  # time a few training steps, then work out speed, MFU and hours
"""
import argparse
import logging
import time
from dataclasses import replace

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from block_lab import Config, TinyLM, count_params

log = logging.getLogger(__name__)

MODERN = Config(norm="rms", ffn="swiglu", pos="rope")


def matmul_flops(m, n, p):
    """[m, n] @ [n, p]: m * p outputs, each n multiplies and n adds."""
    return 2 * m * n * p


def matmul_params(cfg):
    """Weights that take part in a matrix product. The tied head counts; the lookup and norms do not."""
    c = count_params(cfg)
    head = cfg.vocab_size * cfg.d_model
    return c["attention"] + c["ffn"] + head


def flops_per_token(cfg, ctx=None):
    """Forward and training FLOPs for one token, when every row of the batch has ctx tokens."""
    ctx = ctx or cfg.ctx
    n = matmul_params(cfg)
    attention = 4 * cfg.n_layers * ctx * cfg.d_model        # scores 2*ctx*d and weights times values 2*ctx*d
    forward = 2 * n + attention
    return {"matmul_params": n, "weights": 2 * n, "attention": attention,
            "forward": forward, "train": 3 * forward, "six_n": 6 * n}


BYTES_PER_PARAM = {
    "fp32 adam": 4 + 4 + 4 + 4,                  # weights, gradients, two averages
    "zero paper": 2 + 2 + 4 + 4 + 4,             # 16-bit weights and gradients, 32-bit copy and averages
    "bf16 copy, fp32 grads": 2 + 4 + 4 + 4 + 4,  # 16-bit working copy, 32-bit everything else
}


def model_state_bytes(cfg, layout="fp32 adam"):
    return count_params(cfg)["total"] * BYTES_PER_PARAM[layout]


def activation_values_per_token(cfg, ctx=None):
    """Values one block keeps for the backward pass, per token. An estimate: the main tensors only."""
    ctx = ctx or cfg.ctx
    d, f = cfg.d_model, cfg.ffn_width
    kv = cfg.n_kv_heads * cfg.d_head
    saved = (2 * d            # attention norm: its input, and its output (the input of q, k and v)
             + d + 2 * kv     # q, k and v, needed for the gradient of the scores
             + cfg.n_heads * ctx   # attention weights after the softmax
             + d              # input of the output layer
             + 2 * d)         # FFN norm: its input and output
    saved += 4 * f if cfg.ffn == "swiglu" else 2 * f   # gate, its SiLU, up, product; or up and its GELU
    return saved


def activation_bytes(cfg, batch, ctx=None, bytes_per_value=2, checkpoint=False):
    ctx = ctx or cfg.ctx
    tokens = batch * ctx
    per_block = activation_values_per_token(cfg, ctx) * tokens * bytes_per_value
    if checkpoint:   # keep each block's input; redo one block at a time in the backward pass
        return cfg.n_layers * cfg.d_model * tokens * bytes_per_value + per_block
    return cfg.n_layers * per_block


def logits_bytes(cfg, batch, ctx=None):
    ctx = ctx or cfg.ctx
    return batch * ctx * cfg.vocab_size * (2 + 4)        # 16-bit scores and a 32-bit copy for the loss


def crossover_context(d, d_ff, ffn="swiglu"):
    """Context at which attention FLOPs per layer equal the weight FLOPs per layer (no head)."""
    weights = 2 * (4 * d * d + (3 if ffn == "swiglu" else 2) * d * d_ff)
    return weights / (4 * d)


def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def check():
    f = flops_per_token(MODERN)
    require(f["matmul_params"] == 5_865_472, "matmul parameters")
    require(f["weights"] == 11_730_944 and f["attention"] == 1_572_864, "2N and attention per token")
    require(f["forward"] == 13_303_808 and f["train"] == 39_911_424, "forward and training per token")
    require(model_state_bytes(MODERN) == 93_900_800, "fp32 Adam state")
    require(activation_values_per_token(MODERN) == 6_912, "values kept per token per block")

    d, layers, ff, ctx = 1600, 48, 4288, 1024
    require(abs(8 * ctx * d * d - 2.097e10) < 1e8, "GPT-2 XL shape: projections per layer")
    require(abs(6 * ctx * d * ff - 4.215e10) < 1e8, "GPT-2 XL shape: FFN per layer")
    require(abs(4 * ctx * ctx * d - 6.71e9) < 1e7, "GPT-2 XL shape: scores per layer")
    forward = layers * (8 * ctx * d * d + 6 * ctx * d * ff + 4 * ctx * ctx * d) + 2 * ctx * d * 50_257
    require(abs(forward - 3.52e12) < 1e10, "GPT-2 XL shape: forward for one row")
    require(round(crossover_context(d, ff)) == 9_632, "GPT-2 XL shape: crossover context")

    # PyTorch counts the products itself. With a full row it should match the formula exactly.
    torch.manual_seed(0)
    for cfg in (MODERN, Config()):
        model = TinyLM(cfg)
        ids = torch.randint(0, cfg.vocab_size, (1, cfg.ctx))
        with FlopCounterMode(display=False) as counter:
            model(ids)
        expected = flops_per_token(cfg)["forward"] * cfg.ctx
        require(counter.get_total_flops() == expected, f"FlopCounterMode forward, norm={cfg.norm}")
        with FlopCounterMode(display=False) as counter:
            logits, _ = model(ids)
            F.cross_entropy(logits[0, :-1], ids[0, 1:]).backward()
        ratio = counter.get_total_flops() / expected
        log.info("forward plus backward, counted by PyTorch, is %.3f forwards", ratio)


def price(cfg, tokens, batch, peak, mfu):
    f = flops_per_token(cfg)
    total = f["train"] * tokens
    log.info("parameters %s, matmul parameters %s", f"{count_params(cfg)['total']:,}", f"{f['matmul_params']:,}")
    log.info("per token: forward %.4g, training %.4g FLOPs; whole run %.4g FLOPs (6ND alone %.4g)",
             f["forward"], f["train"], total, f["six_n"] * tokens)
    for layout in BYTES_PER_PARAM:
        log.info("model state, %s: %.1f MB", layout, model_state_bytes(cfg, layout) / 1e6)
    for ckpt in (False, True):
        log.info("activations, batch %d, checkpointing %s: %.1f MB", batch, ckpt,
                 activation_bytes(cfg, batch, checkpoint=ckpt) / 1e6)
    log.info("scores for the loss: %.1f MB", logits_bytes(cfg, batch) / 1e6)
    log.info("hours at peak %.4g FLOP/s and MFU %.2f: %.3f", peak, mfu, total / (peak * mfu) / 3600)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def measure(cfg, batch, steps, peak, tokens):
    torch.manual_seed(0)
    device = pick_device()
    model = TinyLM(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, cfg.vocab_size, (batch, cfg.ctx + 1), device=device)

    def step():
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            logits, _ = model(ids[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1).float(), ids[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    def wait():
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()

    for _ in range(3):              # the first steps pay for setup, so they are not timed
        step()
    wait()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for _ in range(steps):
        step()
    wait()
    seconds = time.perf_counter() - start
    rate = steps * batch * cfg.ctx / seconds
    achieved = rate * flops_per_token(cfg)["train"]
    log.info("device %s: %.0f tokens per second, %.4g FLOP/s", device, rate, achieved)
    log.info("MFU against a peak of %.4g: %.4f", peak, achieved / peak)
    log.info("hours for %.3g tokens at this speed: %.2f", tokens, tokens / rate / 3600)
    if device == "cuda":
        sum_ = model_state_bytes(cfg) + activation_bytes(cfg, batch) + logits_bytes(cfg, batch)
        log.info("peak memory measured %.1f MB, our sum %.1f MB",
                 torch.cuda.max_memory_allocated() / 1e6, sum_ / 1e6)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["check", "price", "measure"])
    parser.add_argument("--gpt2-style", action="store_true", help="price the GPT-2 style model instead")
    parser.add_argument("--layers", type=int)
    parser.add_argument("--d-model", type=int)
    parser.add_argument("--ctx", type=int)
    parser.add_argument("--tokens", type=float, default=300e6)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--peak", type=float, default=989.5e12, help="peak FLOP/s of your chip, dense")
    parser.add_argument("--mfu", type=float, default=0.3, help="an assumed MFU, for price only")
    args = parser.parse_args()
    cfg = Config() if args.gpt2_style else MODERN
    changes = {k: v for k, v in (("n_layers", args.layers), ("d_model", args.d_model), ("ctx", args.ctx)) if v}
    cfg = replace(cfg, **changes)
    if args.what == "check":
        check()
    elif args.what == "price":
        price(cfg, args.tokens, args.batch, args.peak, args.mfu)
    else:
        measure(cfg, args.batch, args.steps, args.peak, args.tokens)
