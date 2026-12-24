"""Not run yet: no size search, model, draft or quantised copy has been made with this script.

The final project of course 6: the best story model you can train for the FLOP budget of project 1.
It uses the tokenizer, the validation ids and the three checkpoints of project 1. From the course folder:

python code/final_project/final_project.py data PATH/TO/TinyStories     # more training tokens with the same tokenizer, and a new held-out part
python code/final_project/final_project.py search                       # IsoFLOP: 3 sizes at C/16 and C/4 (C/8 and C/2 on the small route), on held-out training tokens
python code/final_project/final_project.py train --seed 0               # the chosen size at the full budget C; then seeds 1 and 2
python code/final_project/final_project.py score                        # bits per byte against project 1: pass mark 1
python code/final_project/final_project.py quantise                     # weight-only int8 and int4 copies: pass mark 2
python code/final_project/final_project.py draft                        # train the 2-layer draft model
python code/final_project/final_project.py speculate                    # greedy speculative output must equal the target's: pass mark 3
python code/final_project/final_project.py overlap                      # 13-gram overlap of the validation text with training text
python code/final_project/final_project.py samples                      # project 1 and final samples, shuffled, for blind reading
python code/final_project/final_project.py cost                         # the cost sheet, by formula
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from block_lab import Config, TinyLM, count_params  # noqa: E402
from eval_lab import bits_per_byte, ngram_overlap  # noqa: E402
from kv_cache_lab import generate, kv_bytes_per_token  # noqa: E402
from project_story_model.story_model import (BATCH, CTX, DATA as STORY_DATA, HELD_OUT, LR, PROMPTS, SEEDS,  # noqa: E402
                                             SPECIAL, TRAIN_TOKENS, VOCAB, encode_until, load_model, pick_device,
                                             val_loss)
from quant_lab import quantize_model  # noqa: E402
from scaling_lab import isoflop_minimum  # noqa: E402
from speculative_lab import speculative_generate  # noqa: E402
from tokenizer_lab import decode, encode, load  # noqa: E402
from train_lab import train  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA, RESULTS = HERE / "data", HERE / "results"

# ---------- settings, fixed before the first run ----------
STEPS_1 = TRAIN_TOKENS // (BATCH * CTX)            # project 1: 2,000 steps
WIDTHS = (128, 192, 256)                          # the size grid: 6 layers, d_head 32
# IsoFLOP budgets as shares of C. On the small route of project 1 (500 steps), C is a quarter as large,
# so the search takes larger shares and no search run is shorter than about 70 steps (lesson 6.41, section 5).
SEARCH_SHARES = (1 / 16, 1 / 4) if STEPS_1 >= 2000 else (1 / 8, 1 / 2)
FALLBACK_WIDTH = 256                              # the project 2 size, used if the search cannot decide
QUANT_TOLERANCE = 0.01                            # int8 copy: bits per byte at most 1% above the full model
QUANTS = ((8, 64), (4, 64), (4, 128))             # (bits, group size); the first one is the pass mark
SPEC_K, SPEC_NEW = 4, 200
DRAFT_SHARE = 1 / 16
OVERLAP_CHARS = 20_000_000                        # training text used for the overlap check
SCALE_BYTES = 2                                   # one fp16 scale per group, for the size sums


def modern(width, n_layers=6):
    """The rungs you kept in project 2. Change these four values to match your report."""
    return Config(vocab_size=VOCAB, n_layers=n_layers, d_model=width, n_heads=width // 32, n_kv_heads=2, ctx=CTX,
                  norm="rms", ffn="swiglu", pos="rope", fused_attention=True, tie=True)


DRAFT = modern(128, n_layers=2)


def flop_params(cfg):
    """Weights in matrix multiplies, the tied head included. The N of 6ND."""
    c = count_params(cfg)
    return c["attention"] + c["ffn"] + cfg.vocab_size * cfg.d_model


def budget():
    """C: the 6ND cost of one project 1 run."""
    return 6 * flop_params(Config(vocab_size=VOCAB, ctx=CTX, norm="layer", ffn="gelu", pos="learned")) * TRAIN_TOKENS


def steps_for(cfg, flops):
    return max(1, round(flops / (6 * flop_params(cfg)) / (BATCH * CTX)))


def ids(name):
    return np.load(DATA / f"{name}.npy").astype(np.int64)


def save_json(name, obj):
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(obj, indent=1))


def read_json(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


def fit(cfg, flops, seed, path):
    device = pick_device()
    torch.manual_seed(seed)
    model = TinyLM(cfg).to(device)
    steps = steps_for(cfg, flops)
    history = train(model, torch.from_numpy(ids("train")), torch.from_numpy(ids("held_out")), steps=steps,
                    batch_size=BATCH, lr=LR, warmup=min(100, steps // 10), seed=seed, device=device,
                    eval_every=max(steps // 8, 1))
    RESULTS.mkdir(exist_ok=True)
    torch.save(model.state_dict(), path)
    return model.eval(), history


def load_cfg(cfg, path, device):
    model = TinyLM(cfg).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()


def chosen():
    return modern(read_json("search")["width"])


# ---------- 1. data ----------
def step_data(folder):
    """Enough tokens for the smallest model of the grid at the full budget, then a held-out part."""
    vocab, merges = load(STORY_DATA / "tokenizer.json")
    need = max(steps_for(modern(w), budget()) for w in WIDTHS) * BATCH * CTX
    got = encode_until(Path(folder) / "TinyStories-train.txt", vocab, merges, need + HELD_OUT)
    DATA.mkdir(exist_ok=True)
    np.save(DATA / "train.npy", got[:need])
    np.save(DATA / "held_out.npy", got[need:])
    print(f"{need:,} training tokens and {HELD_OUT:,} held out; validation stays in {STORY_DATA / 'val.npy'}")


# ---------- 2. choose the size ----------
def step_search(_):
    C, device, held = budget(), pick_device(), ids("held_out")
    minima = []
    for share in SEARCH_SHARES:
        sizes, losses = [], []
        for w in WIDTHS:
            cfg = modern(w)
            model, _ = fit(cfg, share * C, 0, RESULTS / f"search_{share:.4f}_{w}.pt")
            sizes.append(flop_params(cfg))
            losses.append(val_loss(model, held, device))           # held-out training tokens, never validation
            print(f"C x {share:.4f}: width {w}, N {sizes[-1]:,}, {steps_for(cfg, share * C)} steps, "
                  f"held-out loss {losses[-1]:.4f}", flush=True)
        try:
            n_min = isoflop_minimum(sizes, losses)
        except ValueError as problem:                              # no bowl: use the fallback width below
            print(f"  {problem}")
            n_min = float("nan")
        inside = min(sizes) < n_min < max(sizes)
        print(f"  bottom of the bowl at N = {n_min:,.0f}" + ("" if inside else "  NOT INSIDE THE GRID"))
        minima.append((share * C, n_min, inside))
    (c1, n1, ok1), (c2, n2, ok2) = minima
    a = math.log(n2 / n1) / math.log(c2 / c1) if n1 > 0 and n2 > 0 else float("nan")
    usable = ok1 and ok2 and 0 < a < 1
    n_pred = n2 * (C / c2) ** a if usable else float("nan")
    width = (min(WIDTHS, key=lambda w: abs(math.log(flop_params(modern(w)) / n_pred))) if usable
             else FALLBACK_WIDTH)
    print(f"exponent a = {a:.3f}; predicted N at C = {n_pred:,.0f}; chosen width {width}"
          + ("" if usable else " (fallback: the search could not decide)"))
    save_json("search", {"minima": minima, "a": a, "n_pred": n_pred, "width": width, "usable": usable})


# ---------- 3. train and score ----------
def step_train(args):
    cfg = chosen()
    _, history = fit(cfg, budget(), args.seed, RESULTS / f"final_seed{args.seed}.pt")
    save_json(f"final_seed{args.seed}", history)
    print(f"seed {args.seed}: {history['tokens_seen']:,} tokens in {history['seconds']:.0f} s")


def val_ids_and_bytes():
    """The validation ids of project 1, and the UTF-8 bytes of the tokens that are predicted."""
    vocab, _ = load(STORY_DATA / "tokenizer.json")
    va = np.load(STORY_DATA / "val.npy").astype(np.int64)
    return torch.from_numpy(va), sum(len(vocab[int(i)]) for i in va[1:])


def bpb(model, va, n_bytes, device):
    return bits_per_byte(model, va.to(device), n_bytes, device=device)


def step_score(_):
    device, (va, n_bytes) = pick_device(), val_ids_and_bytes()
    old = [bpb(load_model(s, device), va, n_bytes, device) for s in SEEDS]
    new = [bpb(load_cfg(chosen(), RESULTS / f"final_seed{s}.pt", device), va, n_bytes, device) for s in SEEDS]
    for name, v in (("project 1", old), ("final", new)):
        print(f"{name:<10} " + "  ".join(f"{x:.4f}" for x in v) + f"   mean {np.mean(v):.4f}, spread {np.ptp(v):.4f}")
    passed = max(new) < min(old)            # by luck 1 time in 20 if nothing changed (project 2, section 4)
    print("PASS 1" if passed else "FAIL 1", "(every final seed below every project 1 seed)")
    save_json("score", {"project1": old, "final": new, "pass": passed})


# ---------- 4. quantise ----------
@torch.no_grad()
def step_quantise(_):
    device, (va, n_bytes) = pick_device(), val_ids_and_bytes()
    full = load_cfg(chosen(), RESULTS / "final_seed0.pt", device)
    base = bpb(full, va, n_bytes, device)
    x = va[: 8 * CTX].reshape(8, CTX).to(device)                    # a fixed batch for the logit check
    ref, _ = full(x)
    out = {"full": base}
    for bits, group in QUANTS:
        q = quantize_model(full, bits, group).eval()
        logits, _ = q(x)
        b, diff = bpb(q, va, n_bytes, device), (logits.float() - ref.float()).abs().max().item()
        ok = b <= base * (1 + QUANT_TOLERANCE)
        print(f"int{bits} group {group}: {b:.4f} bits per byte ({b / base - 1:+.2%}), max logit diff {diff:.4f}"
              f"  {'within' if ok else 'OUTSIDE'} tolerance")
        out[f"int{bits}_g{group}"] = {"bpb": b, "max_logit_diff": diff, "ok": ok}
    first = f"int{QUANTS[0][0]}_g{QUANTS[0][1]}"
    print("PASS 2" if out[first]["ok"] else "FAIL 2", f"({first} within {QUANT_TOLERANCE:.0%})")
    save_json("quantise", out)


# ---------- 5. the draft and speculative decoding ----------
def step_draft(_):
    _, history = fit(DRAFT, DRAFT_SHARE * budget(), 0, RESULTS / "draft.pt")
    print(f"draft: {count_params(DRAFT)['total']:,} parameters, {history['tokens_seen']:,} tokens")


def step_speculate(_):
    device = pick_device()
    vocab, merges = load(STORY_DATA / "tokenizer.json")
    target = load_cfg(chosen(), RESULTS / "final_seed0.pt", device)
    draft = load_cfg(DRAFT, RESULTS / "draft.pt", device)
    equal, proposed, accepted, calls, made = True, 0, 0, 0, 0
    for p in PROMPTS:
        prompt = encode(p, vocab, merges, SPECIAL)
        plain = generate(target, prompt, SPEC_NEW, use_cache=True, seed=0, temperature=0.0)
        fast, stats = speculative_generate(target, draft, prompt, k=SPEC_K, max_new=SPEC_NEW, temperature=0.0, seed=0)
        same = fast == plain
        equal &= same
        proposed, accepted, calls, made = (proposed + stats["proposed"], accepted + stats["accepted"],
                                           calls + stats["target_calls"], made + len(fast))
        print(f"{p[:30]:<30} equal {same}  accepted {stats['accepted']}/{stats['proposed']}  target calls {stats['target_calls']}")
    alpha = accepted / proposed if proposed else float("nan")
    expected = (1 - alpha ** (SPEC_K + 1)) / (1 - alpha) if alpha < 1 else SPEC_K + 1
    print(f"acceptance {alpha:.3f}; tokens per target call {made / calls:.3f}, formula {expected:.3f}")
    print("PASS 3" if equal else "FAIL 3", "(greedy speculative output equals the target's on every prompt)")
    save_json("speculate", {"equal": equal, "alpha": alpha, "per_call": made / calls, "formula": expected})


# ---------- 6. overlap and samples ----------
def step_overlap(args):
    vocab, _ = load(STORY_DATA / "tokenizer.json")
    va, _ = val_ids_and_bytes()
    with open(Path(args.folder) / "TinyStories-train.txt", encoding="utf-8") as f:
        train_text = f.read(OVERLAP_CHARS)
    share = ngram_overlap(train_text, decode(va.tolist(), vocab), n=13)
    print(f"share of validation 13-grams found in the first {OVERLAP_CHARS:,} training characters: {share:.4f}")
    save_json("overlap", {"chars": OVERLAP_CHARS, "share": share})


def step_samples(_):
    """Two models, same prompts and seed, order shuffled. Read and mark before you open the key."""
    device = pick_device()
    vocab, merges = load(STORY_DATA / "tokenizer.json")
    models = {"project 1": load_model(0, device), "final": load_cfg(chosen(), RESULTS / "final_seed0.pt", device)}
    rng, lines, key = random.Random(0), ["# Blind samples: mark each one before you open key.json\n"], {}
    for i, p in enumerate(PROMPTS):
        prompt = encode(p, vocab, merges, SPECIAL)
        names = list(models)
        rng.shuffle(names)
        lines.append(f"## Prompt {i + 1}: {p}\n")
        for label, name in zip("XY", names):
            new = generate(models[name], prompt, 150, use_cache=True, seed=0, temperature=0.8, top_k=50)
            lines.append(f"**{label}:** {decode(prompt + new, vocab)}\n")
            key[f"{i + 1}{label}"] = name
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "samples_blind.md").write_text("\n".join(lines), encoding="utf-8")
    save_json("key", key)
    print("wrote samples_blind.md; mark grammar, characters kept, and ending for each before reading key.json")


# ---------- 7. the cost sheet ----------
def step_cost(args):
    C, cfg = budget(), chosen()
    rows = [("size search", sum(s * C for s in SEARCH_SHARES) * len(WIDTHS)),
            ("draft", DRAFT_SHARE * C), ("final, three seeds", len(SEEDS) * C)]
    for name, f in rows + [("total", sum(f for _, f in rows)), ("project 1, three seeds", len(SEEDS) * C)]:
        hours = f"   {f / args.flops / 3600:.2f} h at {args.flops:.2e} FLOP/s" if args.flops else ""
        print(f"{name:<24} {f:.3e} FLOPs{hours}")
    c = count_params(cfg)
    linear = c["attention"] + c["ffn"]
    print(f"chosen model: {c['total']:,} parameters, {linear:,} in the blocks' linear layers")
    print(f"training state, fp32 with AdamW: {16 * c['total'] / 1e6:.1f} MB")
    for bits, group in ((16, None), *QUANTS):
        per = bits / 8 + (SCALE_BYTES / group if group else 0)
        print(f"block weights at {bits} bits{f', group {group}' if group else ''}: {linear * per / 1e6:.2f} MB"
              f" (+ embedding at 16 bits: {c['embedding'] * 2 / 1e6:.2f} MB)")
    kv = kv_bytes_per_token(cfg.n_layers, cfg.n_kv_heads, cfg.d_model // cfg.n_heads, 2)
    print(f"KV cache: {kv:,} bytes per token, {kv * CTX:,} at full context")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["data", "search", "train", "score", "quantise", "draft", "speculate",
                                     "overlap", "samples", "cost"])
    ap.add_argument("folder", nargs="?", help="folder with the TinyStories files (data and overlap)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--flops", type=float, default=None, help="your measured FLOP/s, for hours in the cost sheet")
    a = ap.parse_args()
    if a.step == "data":
        step_data(a.folder)
    else:
        {"search": step_search, "train": step_train, "score": step_score, "quantise": step_quantise,
         "draft": step_draft, "speculate": step_speculate, "overlap": step_overlap, "samples": step_samples,
         "cost": step_cost}[a.step](a)
