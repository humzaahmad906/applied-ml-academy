"""Lesson 6.16: find the slow part. On 24 December 2026 every command was tried once on a laptop CPU
(PyTorch 2.11). The GPU path (--device cuda) has not been run.

python code/profile_lab.py check                  # hand sums, equal losses, labels, the regression rule
python code/profile_lab.py speed                  # expected time of a step next to the measured time
python code/profile_lab.py profile --kind none    # the profile of a healthy step
python code/profile_lab.py mystery --seed 1       # the profile of a step with one hidden slowdown
python code/profile_lab.py answer --seed 1        # what was hidden
python code/profile_lab.py decode                 # writing one token at a time
python code/profile_lab.py regression             # save a baseline, or compare with the saved one

The profiled model is small on purpose: 2 layers, width 128, 4 heads, 512 tokens, 2 rows of 1,024 tokens.
"""
import argparse
import copy
import json
import logging
import platform
import random
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from block_lab import Attention, Config, TinyLM, rotate
from cost_lab import flops_per_token, matmul_flops
from kv_cache_lab import generate
from tokenizer_lab import encode, train_bpe

log = logging.getLogger(__name__)

KINDS = ("none", "mask", "item", "tokenise", "attention", "copy")
LABELS = ("data", "forward", "backward", "optimizer")
WAITING = "aten::_local_scalar_dense"          # what .item() starts: read one number, and wait for it
LAB = Config(vocab_size=512, n_layers=2, d_model=128, n_heads=4, n_kv_heads=4, ctx=1024, fused_attention=True)
LAB_BATCH = 2
STORY = ("Once upon a time there was a small boat that wanted to see the sea. Every morning it asked the river, "
         "and every morning the river said: wait for the rain. One day the rain came, and the boat was gone. ")


# ---------------------------------------------------------------- the clock

def wait_for(device):
    """A GPU call returns before the work is done. Wait, then read the clock."""
    if device == "cuda":
        torch.cuda.synchronize()


def time_steps(step, n=20, warmup=3, device="cpu"):
    """Seconds of n single steps, after untimed ones."""
    for _ in range(warmup):
        step()
    seconds = []
    for _ in range(n):
        wait_for(device)
        started = time.perf_counter()
        step()
        wait_for(device)
        seconds.append(time.perf_counter() - started)
    return seconds


@torch.no_grad()
def matmul_speed(n=1024, repeats=10, device="cpu"):
    """FLOP/s of one n x n product: the middle of `repeats` timings."""
    a, b = torch.randn(n, n, device=device), torch.randn(n, n, device=device)
    return matmul_flops(n, n, n) / statistics.median(time_steps(lambda: a @ b, repeats, device=device))


def expected_step_seconds(cfg, batch, speed):
    return flops_per_token(cfg)["train"] * batch * cfg.ctx / speed


# ---------------------------------------------------------------- a training step, healthy or not

class LoopMaskAttention(Attention):
    """Planted slowdown: the causal mask is filled in row by row, in Python, at every call."""

    def forward(self, x, rope=None, past=None):
        if past is not None:
            raise ValueError("this slow version is for training only")
        B, T, _ = x.shape
        q, k, v = (f(x).view(B, T, -1, self.cfg.d_head).transpose(1, 2) for f in (self.q, self.k, self.v))
        if rope is not None:
            q, k = rotate(q, *rope), rotate(k, *rope)
        repeat = self.cfg.n_heads // self.cfg.n_kv_heads
        k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
        allowed = torch.zeros(T, T, dtype=torch.bool, device=x.device)
        for row in range(T):
            allowed[row, :row + 1] = True
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=allowed)
        return self.out(y.transpose(1, 2).reshape(B, T, -1)), (k, v)


def lab_text(tokens, seed):
    """Made-up words, almost all different, so that encoding is real work. One token is at least one byte."""
    draw = random.Random(seed)
    parts, size = [], 0
    while size < 12 * tokens:
        parts.append("".join(draw.choice("bdklmnprst") + draw.choice("aeiou") for _ in range(draw.randint(2, 5))))
        size += len(parts[-1]) + 1
    return " ".join(parts)


def make_step(model, kind="none", batch=8, device="cpu", seed=0):
    """A function that runs one training step on a copy of the model and returns the loss as a tensor.

    Every kind computes the same numbers. Only the way to them differs.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}, choose from {KINDS}")
    model = copy.deepcopy(model).to(device).train()
    model.cfg = replace(model.cfg, fused_attention=kind != "attention")
    for block in model.blocks:
        if kind == "mask":
            slow = LoopMaskAttention(model.cfg).to(device)
            slow.load_state_dict(block.attn.state_dict())
            block.attn = slow
        block.attn.cfg = model.cfg

    ctx, need = model.cfg.ctx, batch * (model.cfg.ctx + 1)
    text = lab_text(need, seed)
    tokenizer = train_bpe(STORY * 3, min(model.cfg.vocab_size, 400), [])
    ids = encode(text, *tokenizer, [])[:need]
    if len(ids) < need:
        raise ValueError("the toy text is too short for this batch")
    saved = torch.tensor(ids, device=device).view(batch, ctx + 1)
    dataset = saved.flatten().tolist() * (1_000_000 // need + 1)      # a "token file" held as a Python list
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)

    def step():
        with record_function("data"):
            if kind == "tokenise":
                rows = torch.tensor(encode(text, *tokenizer, [])[:need], device=device).view(batch, ctx + 1)
            elif kind == "copy":
                rows = torch.tensor(dataset, device=device)[:need].view(batch, ctx + 1)
            else:
                rows = saved
        total = torch.zeros((), device=device)
        for piece in rows.chunk(batch):                       # one row at a time: gradient accumulation
            with record_function("forward"):
                logits, _ = model(piece[:, :-1])
                loss = F.cross_entropy(logits.flatten(0, 1).float(), piece[:, 1:].flatten()) / batch
            with record_function("backward"):
                loss.backward()
            if kind == "item":                                # logs far too much, and waits for each number
                log.debug("loss of this piece: %f", loss.item())
                for name, p in model.named_parameters():
                    log.debug("gradient size of %s: %f", name, p.grad.norm().item())
            total += loss.detach()
        with record_function("optimizer"):
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        return total

    return step


# ---------------------------------------------------------------- the profiler

def profile_step(step, active=3, device="cpu"):
    """Skip one step, warm up for one, record `active` steps."""
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    with profile(activities=activities, schedule=schedule(wait=1, warmup=1, active=active, repeat=1),
                 acc_events=True) as prof:
        for _ in range(2 + active):
            step()
            prof.step()
    return prof


def top_ops(prof, n=10):
    """(name, self ms, total ms, calls) of the n names with the most self time, over all recorded steps."""
    rows = [(e.key, e.self_cpu_time_total / 1000, e.cpu_time_total / 1000, e.count)
            for e in prof.key_averages() if not e.key.startswith("ProfilerStep")]
    return sorted(rows, key=lambda r: -r[1])[:n]


def summary(prof, active=3):
    """The numbers to look at first: share of each label, operators per step, waiting calls per step."""
    rows = {name: (own, total, calls) for name, own, total, calls in top_ops(prof, n=None)}
    whole = sum(rows[k][1] for k in LABELS if k in rows)
    return {"share": {k: rows[k][1] / whole for k in LABELS if k in rows},
            "operators": sum(calls for name, (_, _, calls) in rows.items() if name.startswith("aten::")) / active,
            "waiting": rows[WAITING][2] / active if WAITING in rows else 0}


def report(prof, active=3):
    s = summary(prof, active)
    log.info("share of the labelled time: %s", ", ".join(f"{k} {v:.0%}" for k, v in s["share"].items()))
    log.info("operators started per step: %.0f", s["operators"])
    log.info("waiting calls per step (%s): %.0f", WAITING, s["waiting"])
    log.info("%-58s %10s %10s %8s", "name, over all recorded steps", "self ms", "total ms", "calls")
    for name, own, total, calls in top_ops(prof):
        log.info("%-58s %10.2f %10.2f %8d", name[:58], own, total, calls)


def lab_model(seed=0):
    torch.manual_seed(seed)
    return TinyLM(LAB)


def run_profile(kind, trace, device="cpu"):
    prof = profile_step(make_step(lab_model(), kind, LAB_BATCH, device), device=device)
    report(prof)
    Path(trace).parent.mkdir(parents=True, exist_ok=True)
    prof.export_chrome_trace(str(trace))
    log.info("timeline written to %s, open it at https://ui.perfetto.dev", trace)
    if device == "cuda":
        log.info("%s", prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))


def hidden_kind(seed):
    return random.Random(6).sample(KINDS[1:], 5)[seed % 5]            # seeds 0 to 4 give each kind once


def mystery(seed, device="cpu"):
    run_profile(hidden_kind(seed), "runs/mystery_trace.json", device)
    log.info("compare with `profile --kind none`, write down your answer, then run `answer --seed %d`", seed)


def answer(seed):
    log.info("seed %d hides: %s", seed, hidden_kind(seed))


# ---------------------------------------------------------------- prefill and decode

def decode_profile(model, prompt_len=32, new=64):
    """Time and count the prompt pass, and the passes that write one token each."""
    prompt = torch.randint(0, model.cfg.vocab_size, (prompt_len,), generator=torch.Generator().manual_seed(0)).tolist()

    def seconds(count):
        return statistics.median(time_steps(lambda: generate(model, prompt, count, temperature=0), 5, warmup=1))

    def operators(count):
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            generate(model, prompt, count, temperature=0)
        return summary(prof, active=1)["operators"], prof

    prefill, whole = seconds(1), seconds(new)
    ops_first, _ = operators(1)
    ops_all, prof = operators(new)
    return {"prefill_ms_per_token": 1000 * prefill / prompt_len,
            "decode_ms_per_token": 1000 * (whole - prefill) / (new - 1),
            "prefill_ops_per_token": ops_first / prompt_len,
            "decode_ops_per_token": (ops_all - ops_first) / (new - 1),
            "prof": prof}


# ---------------------------------------------------------------- a test that keeps it fast

def middle_and_spread(seconds):
    """The middle time, and the distance between the slow and the fast quarter."""
    low, middle, high = statistics.quantiles(seconds, n=4)
    return middle, high - low


def is_slower(new_middle, middle, spread, tolerance=0.05):
    """Slower by more than the tolerance AND by more than three spreads of the baseline."""
    return new_middle - middle > max(tolerance * middle, 3 * spread)


def regression(step, baseline="runs/perf_baseline.json", tolerance=0.05, device="cpu"):
    """True if the step is as fast as the baseline. The first call writes the baseline."""
    middle, spread = middle_and_spread(time_steps(step, 20, device=device))
    setup = {"torch": torch.__version__, "threads": torch.get_num_threads(), "machine": platform.platform(),
             "device": device}
    path = Path(baseline)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"middle": middle, "spread": spread, "setup": setup}, indent=1))
        log.info("no baseline yet: saved %.2f ms, spread %.2f ms, in %s", 1000 * middle, 1000 * spread, path)
        return True
    old = json.loads(path.read_text())
    if old["setup"] != setup:
        raise SystemExit(f"{path} was made on another set-up. Delete it and make a new one on the old code.")
    slower = is_slower(middle, old["middle"], old["spread"], tolerance)
    log.info("%s: %.2f ms now, %.2f ms in the baseline, allowed %.2f ms more", "SLOWER" if slower else "ok",
             1000 * middle, 1000 * old["middle"], 1000 * max(tolerance * old["middle"], 3 * old["spread"]))
    return not slower


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def check():
    course = Config()
    require(flops_per_token(course)["train"] == 39_321_600, "training FLOPs per token, GPT-2 style")
    require(abs(expected_step_seconds(course, 8, 1e11) - 0.805) < 1e-3, "opening example: 0.805 s expected")
    require(abs(expected_step_seconds(course, 16, 1e11) - 1.611) < 1e-3, "exercise 1: 1.61 s")
    require(matmul_flops(1024, 1024, 1024) == 2_147_483_648, "one 1,024 x 1,024 product")
    require(abs(1 / (0.43 + 0.57 / 2) - 1.40) < 0.005 and abs(1 / (0.4 + 0.3) - 1.43) < 0.005, "Amdahl sums")

    small = replace(LAB, ctx=128)
    for cfg in (small, replace(small, norm="rms", ffn="swiglu", pos="rope", n_kv_heads=2)):
        torch.manual_seed(0)
        model = TinyLM(cfg)
        losses = {}
        for kind in KINDS:
            step = make_step(model, kind, 4)
            losses[kind] = [step().item() for _ in range(3)]
        for kind in KINDS[1:]:
            gap = max(abs(a - b) for a, b in zip(losses[kind], losses["none"]))
            require(gap < 1e-4, f"{kind}: the same three losses as none, {cfg.pos}")

    prof = profile_step(make_step(model, "none", 4))
    names = {name for name, *_ in top_ops(prof, n=None)}
    require(set(LABELS) <= names, "the four labels are in the profile")
    waits = [summary(profile_step(make_step(model, k, 4)))["waiting"] for k in ("none", "item")]
    tensors = len(list(model.parameters()))
    require(waits[1] - waits[0] == 4 * (1 + tensors), "item: one more wait per piece for the loss and each gradient")

    require(not is_slower(104, 100, 0.1) and is_slower(106, 100, 0.1), "rule: 5% decides on a quiet machine")
    require(not is_slower(108, 100, 3) and is_slower(110, 100, 3), "rule: three spreads decide on a noisy one")
    middle, spread = middle_and_spread(time_steps(make_step(model, "none", 4)))
    require(not is_slower(middle, middle, spread), "a baseline passes against itself")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "baseline.json"
        regression(make_step(model, "none", 4), path)
        require(not regression(make_step(model, "copy", 4), path), "a planted slowdown fails the test")


# ---------------------------------------------------------------- commands

def speed(device):
    rate = matmul_speed(device=device)
    log.info("one 1,024 x 1,024 product runs at %.3g FLOP/s", rate)
    torch.manual_seed(0)
    course = Config(fused_attention=True)
    for name, model, batch in (("lab model", lab_model(), LAB_BATCH), ("GPT-2 style model", TinyLM(course), 8)):
        expected = expected_step_seconds(model.cfg, batch, rate)
        measured = statistics.median(time_steps(make_step(model, "none", batch, device), 5, 2, device))
        log.info("%s, %d rows of %d: expected %.3f s, measured %.3f s, ratio %.2f", name, batch, model.cfg.ctx,
                 expected, measured, measured / expected)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["check", "speed", "profile", "mystery", "answer", "decode", "regression"])
    parser.add_argument("--kind", choices=KINDS, default="none")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    if args.what == "check":
        check()
    elif args.what == "speed":
        speed(args.device)
    elif args.what == "profile":
        run_profile(args.kind, "runs/trace.json", args.device)
    elif args.what == "mystery":
        mystery(args.seed, args.device)
    elif args.what == "answer":
        answer(args.seed)
    elif args.what == "decode":
        torch.manual_seed(0)
        result = decode_profile(TinyLM(Config(fused_attention=True)).to(args.device))
        prof = result.pop("prof")
        for name, value in result.items():
            log.info("%-24s %.3f", name, value)
        for name, own, total, calls in top_ops(prof):
            log.info("%-58s %10.2f %10.2f %8d", name[:58], own, total, calls)
    elif not regression(make_step(lab_model(), args.kind, LAB_BATCH, args.device), device=args.device):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
