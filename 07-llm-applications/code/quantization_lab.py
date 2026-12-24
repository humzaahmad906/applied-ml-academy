"""4-bit quantization and memory sums. This script has not been run yet, so lesson 7.32 quotes no results from it.

python code/quantization_lab.py check     our NF4 values and blocks, against hand sums and bitsandbytes (seconds)
python code/quantization_lab.py sums      the memory sums of the lesson (no model needed)
python code/quantization_lab.py errors    rounding error on the real weights of a small model
python code/quantization_lab.py loss      the loss of that model before and after rounding, on the 7.13 test rows
python code/quantization_lab.py memory    the memory sum against measured memory (needs a GPU or an Apple chip)
python code/quantization_lab.py           all of the above
"""
import gc
import sys
from statistics import NormalDist

import numpy as np
import torch

from bm25_lab import bootstrap_diff
from lora_lab import add_lora, linear_layers, load_model
from sft_data_lab import MODEL, device, encode, get_tokenizer, load_rows, to_messages

BLOCK = 64


# ---------- 1. The 16 values ----------
def nf4_values(offset=0.9677083):
    """8 values above zero, zero, and 7 below, at even steps of probability under a bell curve."""
    q = NormalDist().inv_cdf
    top = q(offset)
    above = [q(offset + (0.5 - offset) * i / 8) / top for i in range(8)]
    below = [-q(offset + (0.5 - offset) * i / 7) / top for i in range(7)]
    return torch.tensor(sorted(above + [0.0] + below), dtype=torch.float32)


def even_values():
    return torch.linspace(-1, 1, 16)


# ---------- 2. Quantize in blocks ----------
def quantize(w, values, block=BLOCK):
    """Each block keeps one scale (its largest absolute value) and a 4-bit code per weight."""
    flat = w.detach().float().cpu().flatten()
    fill = -len(flat) % block
    blocks = torch.cat([flat, torch.zeros(fill)]).view(-1, block)
    scale = blocks.abs().amax(dim=1, keepdim=True)
    ratio = blocks / scale.clamp(min=1e-12)
    borders = (values[1:] + values[:-1]) / 2                 # halfway between neighbours
    codes = torch.bucketize(ratio, borders).to(torch.uint8)
    return codes, scale


def dequantize(codes, scale, values, shape):
    return (values[codes.long()] * scale).flatten()[:shape.numel()].view(shape)


def pack(codes):
    """Two codes in every byte. This is where the memory is really saved."""
    c = codes.flatten()
    return (c[0::2] << 4) | c[1::2]


def unpack(packed):
    return torch.stack([packed >> 4, packed & 15], dim=1).flatten()


def round_trip(w, values, block=BLOCK):
    codes, scale = quantize(w, values, block)
    return dequantize(codes, scale, values, w.shape)


def bits_per_weight(block, double=False):
    """4 bits for the code, plus the share of a 32-bit scale. Double: 8-bit scales, one 32-bit scale per 256."""
    return 4 + (8 / block + 32 / (block * 256) if double else 32 / block)


def check():
    values = nf4_values()
    expected = torch.tensor([-1.0, -0.6961928, -0.5250731, -0.3949175, -0.2844414, -0.1847734, -0.0910500, 0.0,
                             0.0795803, 0.1609302, 0.2461123, 0.3379152, 0.4407098, 0.5626170, 0.7229568, 1.0])
    assert torch.allclose(values, expected, atol=1e-6)       # the table in bitsandbytes/functional.py
    w = torch.tensor([0.40, -0.06, 0.02, -0.11])
    assert torch.allclose(round_trip(w, values, 4), torch.tensor([0.4, -0.0739, 0.0318, -0.1138]), atol=1e-4)
    assert torch.allclose(round_trip(w, even_values(), 4), torch.tensor([0.4, -0.08, 0.0267, -0.1333]), atol=1e-4)
    w = torch.tensor([4.0, -0.06, 0.02, -0.11])
    assert torch.equal(round_trip(w, values, 4), torch.tensor([4.0, 0.0, 0.0, 0.0]))
    codes = torch.randint(0, 16, (64,), dtype=torch.uint8)
    assert torch.equal(unpack(pack(codes)), codes) and pack(codes).numel() == 32
    print("by hand: NF4 values, both examples and packing agree")

    try:
        import bitsandbytes.functional as bnb
    except ImportError:
        print("bitsandbytes is not installed, so the comparison with it was skipped")
        return
    torch.manual_seed(0)
    w = torch.randn(128, 96) * 0.05
    q, state = bnb.quantize_4bit(w.to(device()), blocksize=BLOCK, compress_statistics=False, quant_type="nf4")
    theirs = bnb.dequantize_4bit(q, state).float().cpu()
    same = ((round_trip(w, values) - theirs).abs() < 1e-6).float().mean().item()
    assert same > 0.999, f"only {same:.2%} of the weights agree with bitsandbytes"
    print(f"bitsandbytes: {same:.2%} of the weights are identical")


# ---------- 3. The memory sum ----------
SMALL = dict(name=MODEL, total=134_515_008, hidden=576, inner=1536, kv=192, blocks=30, vocab=49_152)
LARGE = dict(name="Qwen/Qwen2.5-7B-Instruct", total=7_615_616_512, hidden=3584, inner=18_944, kv=512, blocks=28,
             vocab=152_064)


def memory_sum(m, tokens, rank=0, frozen_bytes=2.0, linear_bits=None, value_bytes=2, checkpointing=False,
               full_scores=True):
    """Bytes for each part of one training step. rank 0 means that every weight is trained."""
    h, i, kv, n = m["hidden"], m["inner"], m["kv"], m["blocks"]
    linear = n * (2 * h * h + 2 * h * kv + 3 * h * i)
    adapter = rank * n * (2 * (h + h) + 2 * (h + kv) + 3 * (h + i))
    trained = adapter if rank else m["total"]
    if not rank:
        weights = m["total"] * 4
    elif linear_bits:
        weights = linear * linear_bits / 8 + (m["total"] - linear) * frozen_bytes
    else:
        weights = m["total"] * frozen_bytes
    one_block = 6 * h + 2 * kv + 4 * i                        # values kept per token, see the lesson
    kept = n * h if checkpointing else n * one_block
    return {"weights": weights + (adapter * 4 if rank else 0), "gradients": trained * 4, "optimizer": trained * 8,
            "activations": kept * value_bytes * tokens,
            "one block again": one_block * value_bytes * tokens if checkpointing else 0,
            "scores": m["vocab"] * (value_bytes + (4 if value_bytes < 4 else 0)) * tokens if full_scores else 0}


def peak(parts):
    """The scores and the recomputed block are never in memory at the same moment."""
    fixed = sum(parts[k] for k in ("weights", "gradients", "optimizer", "activations"))
    return fixed + max(parts["scores"], parts["one block again"])


def sums():
    tokens = 4 * 1024
    nf4 = bits_per_weight(BLOCK, double=True)
    print(f"bits per weight: {bits_per_weight(BLOCK)}, with double quantization {nf4:.3f}")
    print(f"--- {LARGE['name']}, 4 rows of 1,024 tokens, GB")
    for name, setting in (("full, 32 bit", dict(value_bytes=4)),
                          ("LoRA, 16-bit base", dict(rank=16)),
                          ("LoRA, 4-bit base", dict(rank=16, linear_bits=nf4)),
                          ("  and checkpointing", dict(rank=16, linear_bits=nf4, checkpointing=True)),
                          ("  and scores in pieces", dict(rank=16, linear_bits=nf4, checkpointing=True, full_scores=False))):
        parts = memory_sum(LARGE, tokens, **setting)
        print(f"{name:<24} " + "  ".join(f"{k} {v / 1e9:.2f}" for k, v in parts.items()) + f"  peak {peak(parts) / 1e9:.2f}")


# ---------- 4. The error on real weights ----------
def errors():
    model = load_model().cpu()
    names = linear_layers(model)
    print(f"--- {MODEL}: {len(names)} matrices. Error = size of the rounding error / size of the weights")
    for block in (64, 1024, None):
        got = {}
        for kind, values in (("even", even_values()), ("nf4", nf4_values())):
            got[kind] = np.array([((round_trip(w, values, block or w.numel()) - w).norm() / w.norm()).item()
                                  for w in (model.get_submodule(n).weight.detach() for n in names)])
        d, lo, hi = bootstrap_diff(got["even"], got["nf4"])
        print(f"block {block or 'whole matrix'}: even {np.mean(got['even']):.4f}, nf4 {np.mean(got['nf4']):.4f}, "
              f"difference {d:+.4f} ({lo:+.4f} to {hi:+.4f}, over matrices), "
              f"nf4 better in {np.sum(got['nf4'] < got['even'])} of {len(names)}")


def row_losses(model, items):
    out = []
    model.eval()
    with torch.no_grad():
        for ids, labels in items:
            x, y = (torch.tensor([v], device=device()) for v in (ids, labels))
            out.append(model(input_ids=x, labels=y).loss.item())
    return np.array(out)


def loss():
    """Does the rounding error matter to the model? Loss on the answers of the 300 test rows."""
    _, _, test = load_rows()
    tok = get_tokenizer()
    items = [(e["input_ids"], e["labels"]) for e in (encode(to_messages(r), tok) for r in test)]
    model = load_model()
    before = row_losses(model, items)
    old = {n: model.get_submodule(n).weight.detach().cpu().clone() for n in linear_layers(model)}
    print(f"--- Loss on {len(items)} test answers. 32 bit: {before.mean():.3f}")
    for kind, values in (("even", even_values()), ("nf4", nf4_values())):
        for block in (64, None):
            with torch.no_grad():
                for n, w in old.items():
                    model.get_submodule(n).weight.copy_(round_trip(w, values, block or w.numel()))
            after = row_losses(model, items)
            d, lo, hi = bootstrap_diff(before, after)
            print(f"{kind}, block {block or 'whole matrix'}: {after.mean():.3f}, change {d:+.3f} ({lo:+.3f} to {hi:+.3f})")


# ---------- 5. Measured memory ----------
def allocated():
    return torch.cuda.memory_allocated() if device() == "cuda" else torch.mps.current_allocated_memory()


def clear():
    gc.collect()
    torch.cuda.empty_cache() if device() == "cuda" else torch.mps.empty_cache()


def load_4bit():
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                bnb_4bit_compute_dtype=torch.float32)
    return AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=config, dtype=torch.float32,
                                                device_map={"": device()})


def one_step(name, make, checkpointing, setting, rows=8, length=256):
    """Memory at four moments of one training step, above what was in use before the model was loaded."""
    clear()
    base = allocated()
    model = make()
    if checkpointing:                                         # the method was renamed in newer transformers versions
        name_now = "activation_checkpointing_enable"
        getattr(model, name_now if hasattr(model, name_now) else "gradient_checkpointing_enable")({"use_reentrant": False})
    model.train()
    marks = {"loaded": allocated() - base}
    torch.manual_seed(0)
    x = torch.randint(3, 40_000, (rows, length), device=device())    # memory depends on the shape, not the words
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    if device() == "cuda":
        torch.cuda.reset_peak_memory_stats()
    value = model(input_ids=x, labels=x, use_cache=False).loss
    marks["after forward"] = allocated() - base
    value.backward()
    marks["after backward"] = allocated() - base
    opt.step()
    marks["after update"] = allocated() - base
    if device() == "cuda":
        marks["peak"] = torch.cuda.max_memory_allocated() - base
    parts = memory_sum(SMALL, rows * length, value_bytes=4, frozen_bytes=4, checkpointing=checkpointing, **setting)
    sums_ = {"loaded": parts["weights"],
             "after forward": parts["weights"] + parts["activations"] + parts["scores"],
             "after update": parts["weights"] + parts["gradients"] + parts["optimizer"], "peak": peak(parts)}
    print(f"--- {name}")
    for k, v in marks.items():
        guess = f"sum {sums_[k] / 1e6:>7.0f} MB" if k in sums_ else ""
        print(f"{k:<15} measured {v / 1e6:>7.0f} MB   {guess}")


def memory():
    if device() == "cpu":
        print("memory: skipped, there is no GPU or Apple chip here")
        return
    lora = lambda: add_lora(load_model(), 16, 16)
    one_step("full fine-tune, 32 bit", load_model, False, {})
    one_step("LoRA, 32-bit base", lora, False, dict(rank=16))
    one_step("LoRA, 32-bit base, checkpointing", lora, True, dict(rank=16))
    try:
        import bitsandbytes  # noqa: F401
    except ImportError:
        print("bitsandbytes is not installed, so the 4-bit run was skipped")
        return
    one_step("LoRA, 4-bit base, checkpointing", lambda: add_lora(load_4bit(), 16, 16), True,
             dict(rank=16, linear_bits=bits_per_weight(BLOCK, double=True)))


def main():
    steps = {"check": check, "sums": sums, "errors": errors, "loss": loss, "memory": memory}
    for name in sys.argv[1:] or steps:
        steps[name]()


if __name__ == "__main__":
    main()
