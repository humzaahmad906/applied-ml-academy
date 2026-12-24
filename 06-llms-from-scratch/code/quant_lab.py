"""Lesson 6.28: quantised inference. The lab in this file has not been run on a trained model yet.

    python quant_lab.py check
    python quant_lab.py sizes
    python quant_lab.py lab --model MODEL.pt --tokenizer ../data/tokenizer.json \
        --train ../data/TinyStories-train.txt --valid ../data/TinyStories-valid.txt

MODEL.pt is a file written by save_model in train_lab.py (lesson 6.10).

Other lessons import quantize_weight, dequantize_weight and quantize_model from here.
"""
import argparse
import copy
import logging
import math

import torch
import torch.nn as nn

log = logging.getLogger(__name__)
END = "<|endoftext|>"


# ------------------------------------------------------------ weight-only quantisation

def fit_group(width, group_size):
    """The largest group that cuts a row into equal parts and is not above group_size."""
    limit = min(width, group_size)
    group = next(g for g in range(limit, 0, -1) if width % g == 0)
    if 2 * group < limit:
        raise ValueError(f"no group near {group_size} divides a row of {width}")
    return group


def absmax_scale(groups, bits):
    top = 2 ** (bits - 1) - 1                                     # 127 for 8 bits, 7 for 4 bits
    return groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / top


def quantize_weight(w, bits=8, group_size=64):
    """w [..., width] -> codes [..., width] in int8, scales [..., width / group]."""
    if not 2 <= bits <= 8:
        raise ValueError("bits must be between 2 and 8")
    w = w.detach().float()
    groups = w.unflatten(-1, (-1, fit_group(w.shape[-1], group_size)))
    scale = absmax_scale(groups, bits)
    codes = torch.round(groups / scale).to(torch.int8)
    return codes.flatten(-2), scale.squeeze(-1)


def dequantize_weight(q, scale):
    group = q.shape[-1] // scale.shape[-1]
    return (q.unflatten(-1, (-1, group)) * scale.unsqueeze(-1)).flatten(-2)


def fake_quantize(w, bits=4, group_size=64):
    """Rounded value going forward, gradient as if nothing was rounded (straight-through)."""
    rounded = dequantize_weight(*quantize_weight(w, bits, group_size))
    return w + (rounded - w).detach()


class QuantLinear(nn.Module):
    """A linear layer that stores codes and scales, and rebuilds its weight on every call."""

    def __init__(self, codes, scale, bias=None):
        super().__init__()
        self.register_buffer("codes", codes)
        self.register_buffer("scale", scale)
        self.register_buffer("bias", None if bias is None else bias.detach().clone())

    def forward(self, x):
        weight = dequantize_weight(self.codes, self.scale).to(x.dtype)
        return nn.functional.linear(x, weight, self.bias)


def linear_layers(model):
    """Every nn.Linear, except an output head that shares its table with an embedding."""
    tables = {id(m.weight) for m in model.modules() if isinstance(m, nn.Embedding)}
    return {name: m for name, m in model.named_modules()
            if isinstance(m, nn.Linear) and id(m.weight) not in tables}


def swap_linear(model, make):
    """Copy the model, and replace each linear layer by make(name, layer) -> (codes, scale)."""
    model = copy.deepcopy(model)
    for name, layer in linear_layers(model).items():
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, QuantLinear(*make(name, layer), layer.bias))
    return model


def quantize_model(model, bits, group_size):
    return swap_linear(model, lambda name, layer: quantize_weight(layer.weight, bits, group_size))


# ------------------------------------------------------------------------------ GPTQ

def repair_rows(H):
    """Upper U with U^T U = inverse of H. Row i, divided by U[i, i], says how errors in i spread."""
    half = torch.linalg.solve_triangular(torch.linalg.cholesky(H), torch.eye(len(H), dtype=H.dtype), upper=False)
    return torch.linalg.cholesky(half.T @ half, upper=True)


def gptq_weight(w, H, bits=4, group_size=64, damp=0.01):
    """Round column by column, and let the columns still to come repair each error.

    w [out, width], H [width, width] = sum of x x^T over the inputs of this layer.
    """
    w, H = w.detach().cpu().double().clone(), H.cpu().double().clone()
    width = w.shape[1]
    group = fit_group(width, group_size)
    H += damp * H.diagonal().mean() * torch.eye(width, dtype=H.dtype)
    U = repair_rows(H)
    codes, scales = torch.zeros_like(w), []
    for i in range(width):
        if i % group == 0:                                        # scale from the repaired weights
            scales.append(absmax_scale(w[:, i:i + group], bits))
            top = 2 ** (bits - 1) - 1
        codes[:, i] = torch.round(w[:, i] / scales[-1][:, 0]).clamp(-top, top)
        error = w[:, i] - codes[:, i] * scales[-1][:, 0]
        w[:, i:] -= torch.outer(error / U[i, i], U[i, i:])
    return codes.to(torch.int8), torch.cat(scales, dim=1).float()


@torch.no_grad()
def collect_H(model, batches):
    """Run calibration text through the model, and sum x x^T for the input of each linear layer."""
    sums, hooks = {}, []

    def watch(name):
        def hook(layer, args):
            x = args[0].float().flatten(0, -2)
            sums[name] = sums.get(name, 0) + x.T @ x
        return hook

    for name, layer in linear_layers(model).items():
        hooks.append(layer.register_forward_pre_hook(watch(name)))
    try:
        for ids in batches:
            model(ids)
    finally:
        for hook in hooks:
            hook.remove()
    return sums


def gptq_model(model, batches, bits, group_size):
    sums = collect_H(model, batches)

    def make(name, layer):
        codes, scale = gptq_weight(layer.weight, sums[name], bits, group_size)
        where = layer.weight.device
        return codes.to(where), scale.to(where)

    return swap_linear(model, make)


# -------------------------------------------------------------------------- the lab

def stored_bytes(model, bits, scale_bytes=2, float_bytes=2):
    """Size if codes are packed, and scales and the other weights are kept in 16 bits."""
    packed = sum(m.codes.numel() * bits / 8 + m.scale.numel() * scale_bytes
                 for m in model.modules() if isinstance(m, QuantLinear))
    return packed + sum(p.numel() for p in model.parameters()) * float_bytes


@torch.no_grad()
def max_logit_gap(a, b, ids):
    return (a(ids)[0].float() - b(ids)[0].float()).abs().max().item()


def lab(args):
    from eval_lab import load_encoder, paired_bootstrap, read_stories, token_nll
    from train_lab import load_model
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model, encode = load_model(args.model, device), load_encoder(args.tokenizer)
    ctx = model.cfg.ctx

    train = [t for s in read_stories(args.train, args.calibration) for t in encode(END + "\n" + s)]
    rows = torch.tensor(train[:len(train) // ctx * ctx], device=device).view(-1, ctx)
    calibration = rows.split(16)

    stories = ["\n" + s for s in read_stories(args.valid, args.stories)]
    ids = [encode(END + s) for s in stories]
    sizes = [len(s.encode("utf-8")) for s in stories]
    fixed = torch.tensor([t for story in ids for t in story][:ctx], device=device)[None]

    def nats(m):
        return [token_nll(m, x).double().sum().item() for x in ids]

    base = nats(model)
    log.info("float model: %.4f bits per byte", sum(base) / (sum(sizes) * math.log(2)))
    runs = [(f"plain, {bits} bits, group {group}", bits, quantize_model(model, bits, group))
            for bits, group in ((8, 64), (8, 128), (4, 64), (4, 128), (4, 10_000))]
    runs += [(f"GPTQ, 4 bits, group {group}", 4, gptq_model(model, calibration, 4, group))
             for group in (64, 128)]
    for name, bits, small in runs:
        gain, low, high = paired_bootstrap(nats(small), base, sizes)
        log.info("%-28s %.2f MB, extra bits per byte %+.4f (%+.4f to %+.4f), largest logit gap %.3f",
                 name, stored_bytes(small, bits) / 1e6, gain, low, high, max_logit_gap(model, small, fixed))


# -------------------------------------------------------------------------- checks

def sizes():
    from block_lab import Config, TinyLM
    model = TinyLM(Config(norm="rms", ffn="swiglu", pos="rope"))
    log.info("16-bit floats: %d bytes", 2 * sum(p.numel() for p in model.parameters()))
    for bits, group in ((8, 64), (4, 64), (4, 128)):
        small = quantize_model(model, bits, group)
        log.info("%d bits, group %d: %d bytes", bits, group, stored_bytes(small, bits))


def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def loss_of(new, old, H):
    d = (new - old).double()
    return torch.einsum("oi,ij,oj->", d, H.double(), d).item()


def check():
    from block_lab import Config, TinyLM
    codes, _ = quantize_weight(torch.tensor([0.1, -0.2, 0.15, 10.0]))
    require(codes.tolist() == [1, -3, 2, 127], "one outlier ruins its group")
    codes, _ = quantize_weight(torch.tensor([0.1, -0.2, 0.15]))
    require(codes[0] in (63, 64) and codes[1:].tolist() == [-127, 95], "the same group without it")

    torch.manual_seed(0)
    w = torch.randn(32, 704)
    for bits in (4, 8):
        for group in (64, 128):
            q, s = quantize_weight(w, bits, group)
            step = s.repeat_interleave(w.shape[1] // s.shape[1], dim=1)
            require(bool(((dequantize_weight(q, s) - w).abs() <= step / 2 + 1e-6).all()),
                    f"error within half a step: {bits} bits, group {group}")

    # the two-weight example of section 5, with a step of 1
    H = torch.tensor([[1.0, 0.8], [0.8, 1.0]])
    old = torch.tensor([[1.4, 0.3]])
    require(abs(loss_of(torch.tensor([[1.0, 0.0]]), old, H) - 0.442) < 1e-6, "loss of plain rounding")
    require(abs(loss_of(torch.tensor([[1.0, 1.0]]), old, H) - 0.202) < 1e-6, "loss after the repair")

    # two steps of quantisation-aware training from the same point, section 7
    w, seen = old.clone(), []
    for _ in range(2):
        w = w - 0.1 * 2 * (torch.round(w) - old) @ H
        seen.append(torch.round(w).tolist()[0])
    require(seen == [[2, 0], [1, 0]], "training with rounding reaches (2, 0) and jumps back")
    w = torch.randn(4, 64, requires_grad=True)
    fake_quantize(w).sum().backward()
    require(torch.equal(w.grad, torch.ones(4, 64)), "the gradient ignores the rounding")

    # the Cholesky shortcut must repair exactly like solving for the remaining weights
    x = torch.randn(500, 12).double() @ torch.randn(12, 12).double()
    H, w = x.T @ x, torch.randn(1, 12).double()
    U = repair_rows(H)
    for i in (0, 5, 10):
        direct = -torch.linalg.solve(H[i + 1:, i + 1:], H[i + 1:, i])
        require(torch.allclose(direct, U[i, i + 1:] / U[i, i]), f"repair rule at column {i}")

    x = torch.randn(2000, 64) @ torch.randn(64, 64)               # inputs that move together
    H, w = x.T @ x, torch.randn(16, 64)
    plain = loss_of(dequantize_weight(*quantize_weight(w, 4, 64)), w, H)
    repaired = loss_of(dequantize_weight(*gptq_weight(w, H, 4, 64)), w, H)
    require(repaired < plain, "GPTQ lowers the output error on inputs that move together")

    model = TinyLM(Config(norm="rms", ffn="swiglu", pos="rope")).eval()
    before = copy.deepcopy(model.state_dict())
    small = quantize_model(model, 8, 64)
    require(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()), "original untouched")
    require(sum(isinstance(m, QuantLinear) for m in small.modules()) == 42, "7 layers in each of 6 blocks")
    ids = torch.randint(0, 4096, (2, 64))
    small = gptq_model(model, [ids], 4, 64)
    require(small(ids)[0].shape == (2, 64, 4096), "the quantised model runs")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "sizes", "lab"])
    parser.add_argument("--model")
    parser.add_argument("--tokenizer", default="../data/tokenizer.json")
    parser.add_argument("--train", default="../data/TinyStories-train.txt")
    parser.add_argument("--valid", default="../data/TinyStories-valid.txt")
    parser.add_argument("--stories", type=int, default=1000)
    parser.add_argument("--calibration", type=int, default=500, help="training stories for GPTQ")
    args = parser.parse_args()
    if args.command == "check":
        check()
    elif args.command == "sizes":
        sizes()
    elif args.model is None:
        parser.error("lab needs --model")
    else:
        lab(args)
