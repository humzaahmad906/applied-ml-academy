"""Not run yet: no rung of the ladder has been trained or timed with this script.

Project 2 of course 6: change the story model of project 1 one step at a time, and keep only what earns its place.
It reuses the token files and the three seeds of project 1 as rung A. From code/project_modern_model/:

python code/project_modern_model/modern_model.py check                        # parameters of every rung, within 1% of rung A
python code/project_modern_model/modern_model.py speed                        # tokens per second, memory and cache bytes of every rung
python code/project_modern_model/modern_model.py train --rung B_rmsnorm --seed 0    # every rung from B to E with seeds 0, 1, 2; F and G with seed 0
python code/project_modern_model/modern_model.py score                        # validation loss of every run, and each rung against the one before
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from block_lab import TinyLM, count_params  # noqa: E402
from kv_cache_lab import kv_bytes_per_token  # noqa: E402
from project_story_model.story_model import (BATCH, CTX, LR, RESULTS as STORY_RESULTS, SEEDS, STEPS, VOCAB,  # noqa: E402
                                             WARMUP, gpt2_config, load_ids, pick_device, sync, val_loss)
from train_lab import train  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"
MAX_PARAM_CHANGE = 0.01          # every rung within 1% of rung A's total, fixed before the first run

# Each rung changes one idea from the rung above it. d_ff is set by hand where a change would move the count.
A = gpt2_config()
RUNGS = {
    "A_gpt2": (A, False),
    "B_rmsnorm": (replace(A, norm="rms"), False),
    "C_rope": (replace(A, norm="rms", pos="rope", d_ff=1048), False),           # the 65,536 position weights go back into the FFN
    "D_swiglu": (replace(A, norm="rms", pos="rope", ffn="swiglu", d_ff=704), False),
    "E_gqa": (replace(A, norm="rms", pos="rope", ffn="swiglu", n_kv_heads=2, d_ff=832), False),   # the K, V weights saved go to the FFN
    "F_fused": (replace(A, norm="rms", pos="rope", ffn="swiglu", n_kv_heads=2, d_ff=832, fused_attention=True), False),
    "G_compile": (replace(A, norm="rms", pos="rope", ffn="swiglu", n_kv_heads=2, d_ff=832, fused_attention=True), True),
}
ORDER = list(RUNGS)
SAME_MATHS = {"F_fused", "G_compile"}    # these change speed, not what is computed: one seed is enough unless it lands outside E


def build(name, device):
    cfg, compiled = RUNGS[name]
    model = TinyLM(cfg).to(device)
    return (torch.compile(model) if compiled else model), cfg


def step_check(_):
    base = count_params(A)["total"]
    for name in ORDER:
        cfg, _ = RUNGS[name]
        total = count_params(cfg)["total"]
        real = sum(p.numel() for p in TinyLM(cfg).parameters())
        change = total / base - 1
        ok = abs(change) <= MAX_PARAM_CHANGE and total == real
        print(f"{name:<10} {total:>10,} ({change:+.2%})  module {real:,}  {'ok' if ok else 'FAILS THE RULE'}")


def peak_memory(device):
    if device == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    if device == "mps":
        return torch.mps.driver_allocated_memory() / 1e6       # held by the driver now, not a true peak
    return None


def step_speed(args, warm=5, steps=20):
    """Full training steps on random ids. The warm-up steps are not timed: they include compiling."""
    device, out = pick_device(), {}
    for name in ORDER:
        torch.manual_seed(0)
        if device == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        model, cfg = build(name, device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR)
        x = torch.randint(0, VOCAB, (BATCH, CTX + 1), device=device)
        for i in range(warm + steps):
            if i == warm:
                sync(device)
                start = time.perf_counter()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):     # as train() does
                logits, _ = model(x[:, :-1])
            F.cross_entropy(logits.float().reshape(-1, VOCAB), x[:, 1:].reshape(-1)).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        sync(device)
        speed = steps * BATCH * CTX / (time.perf_counter() - start)
        cache = kv_bytes_per_token(cfg.n_layers, cfg.n_kv_heads, cfg.d_model // cfg.n_heads, 2)
        out[name] = {"tokens_per_s": speed, "memory_mb": peak_memory(device), "kv_bytes_per_token": cache}
        mem = "not measured" if out[name]["memory_mb"] is None else f"{out[name]['memory_mb']:.0f} MB"
        print(f"{name:<10} {speed:>9,.0f} tokens/s   memory {mem}   cache {cache:,} bytes per token", flush=True)
        del model, opt
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"speed_{device}.json").write_text(json.dumps(out, indent=1))


def step_train(args):
    if args.rung == "A_gpt2":
        raise SystemExit("rung A is project 1: its three checkpoints are reused")
    device = pick_device()
    torch.manual_seed(args.seed)
    model, _ = build(args.rung, device)
    tr, va = torch.from_numpy(load_ids("train")), torch.from_numpy(load_ids("val"))
    history = train(model, tr, va, steps=STEPS, batch_size=BATCH, lr=LR, warmup=WARMUP,
                    seed=args.seed, device=device, eval_every=250)
    RESULTS.mkdir(exist_ok=True)
    plain = getattr(model, "_orig_mod", model)          # a compiled model keeps the real module here
    torch.save(plain.state_dict(), RESULTS / f"{args.rung}_seed{args.seed}.pt")
    (RESULTS / f"{args.rung}_seed{args.seed}.json").write_text(json.dumps(history))
    print(f"{args.rung} seed {args.seed}: {history['tokens_seen']:,} tokens in {history['seconds']:.0f} s")


def checkpoint(name, seed):
    return STORY_RESULTS / f"seed{seed}.pt" if name == "A_gpt2" else RESULTS / f"{name}_seed{seed}.pt"


def verdict(old, new):
    """Clear only if every new loss is below every old one. With 3 against 3 and no real change,
    each of the 20 ways to split six losses is equally likely, so this happens by luck 1 time in 20."""
    if len(old) < 3 or len(new) < 3:
        return "needs three seeds on both sides"
    if max(new) < min(old):
        return "clear gain"
    if min(new) > max(old):
        return "clear loss"
    return "inside the noise"


def step_score(_):
    device, va = pick_device(), load_ids("val")
    losses = {}
    for name in ORDER:
        cfg, _ = RUNGS[name]
        for seed in SEEDS:
            path = checkpoint(name, seed)
            if path.exists():
                model = TinyLM(cfg).to(device)
                model.load_state_dict(torch.load(path, map_location=device))
                losses.setdefault(name, []).append(val_loss(model, va, device))
    for prev, name in zip(ORDER, ORDER[1:]):
        if name not in losses:
            continue
        new = losses[name]
        line = f"{name:<10} mean {np.mean(new):.4f}  spread {max(new) - min(new):.4f}  n={len(new)}"
        if prev in losses:
            old = losses[prev]
            line += f"  change {np.mean(new) - np.mean(old):+.4f}  {verdict(old, new)}"
        if name in SAME_MATHS and "E_gqa" in losses and not min(losses["E_gqa"]) <= new[0] <= max(losses["E_gqa"]):
            line += "  OUTSIDE the seed range of E_gqa: train all seeds and look for a bug"
        print(line)
    if "A_gpt2" in losses:
        print(f"A_gpt2     mean {np.mean(losses['A_gpt2']):.4f}  spread {np.ptp(losses['A_gpt2']):.4f}")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "score.json").write_text(json.dumps(losses, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["check", "speed", "train", "score"])
    ap.add_argument("--rung", choices=ORDER, default="B_rmsnorm")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"check": step_check, "speed": step_speed, "train": step_train, "score": step_score}[a.step](a)
