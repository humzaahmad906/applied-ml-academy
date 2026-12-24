"""Lesson 6.34: mixture of experts. The experiment in this file has not been run yet.

python code/moe_lab.py check                    # hand sums, and the layer against simpler versions of itself
python code/moe_lab.py --data-dir data       # dense against MoE with three ways of balancing, three seeds
"""
import argparse
import logging
import math
import time
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from block_lab import Config, SwiGLU, TinyLM

log = logging.getLogger(__name__)


# ---------------------------------------------------------------- the losses that keep the load even

def balance_loss(probs, chosen, n_experts):
    """E * sum_i f_i P_i. f: share of all k*T assignments, P: average router probability. Uniform gives 1."""
    f = torch.bincount(chosen.flatten(), minlength=n_experts).float() / chosen.numel()
    P = probs.mean(dim=0)
    return n_experts * (f * P).sum()


def z_loss(logits):
    """Mean of (log sum exp of the router logits) squared. Keeps the logits small."""
    return logits.logsumexp(dim=-1).pow(2).mean()


# ---------------------------------------------------------------- the layer

class MoE(nn.Module):
    """Drop-in for the feed-forward part of a block. Token-choice top-k routing.

    capacity_factor=None means no expert ever drops a token.
    balance="loss" adds balance_loss; balance="bias" uses the loss-free bias of DeepSeek; None uses nothing.
    After each forward pass, self.stats holds the losses and the number of tokens each expert received.
    """

    def __init__(self, d, n_experts=8, top_k=2, width=352, n_shared=0, capacity_factor=None,
                 balance="loss", bias_speed=1e-3):
        super().__init__()
        self.n_experts, self.top_k, self.capacity_factor = n_experts, top_k, capacity_factor
        self.balance, self.bias_speed = balance, bias_speed
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList(SwiGLU(d, width) for _ in range(n_experts))
        self.shared = nn.ModuleList(SwiGLU(d, width) for _ in range(n_shared))
        self.register_buffer("bias", torch.zeros(n_experts))          # used only to choose, never to weigh
        self.stats = {}

    def route(self, x):
        logits = self.router(x).float()
        probs = logits.softmax(dim=-1)
        choose_by = probs + self.bias if self.balance == "bias" else probs
        chosen = choose_by.topk(self.top_k, dim=-1).indices                      # [N, k]
        weights = probs.gather(-1, chosen)
        weights = weights / weights.sum(dim=-1, keepdim=True)                     # the k weights add to 1
        return logits, probs, chosen, weights

    def forward(self, x):
        shape = x.shape
        x = x.reshape(-1, shape[-1])
        logits, probs, chosen, weights = self.route(x)
        out = torch.zeros_like(x)
        load = torch.zeros(self.n_experts, dtype=torch.long, device=x.device)
        capacity = None
        if self.capacity_factor is not None:
            capacity = math.ceil(self.capacity_factor * x.shape[0] * self.top_k / self.n_experts)
        for e, expert in enumerate(self.experts):
            token, slot = (chosen == e).nonzero(as_tuple=True)                    # in token order
            load[e] = len(token)
            if capacity is not None:
                token, slot = token[:capacity], slot[:capacity]                   # later tokens are dropped
            if len(token):
                out.index_add_(0, token, weights[token, slot, None].to(x.dtype) * expert(x[token]))
        for expert in self.shared:
            out = out + expert(x)
        dropped = (load - capacity).clamp(min=0).sum() if capacity is not None else load.new_zeros(())
        self.stats = {"balance": balance_loss(probs, chosen, self.n_experts), "z": z_loss(logits),
                      "load": load.detach(), "dropped": dropped.detach()}
        if self.training and self.balance == "bias":
            with torch.no_grad():                                   # down if overloaded, up if underloaded
                self.bias += self.bias_speed * torch.sign(load.float().mean() - load.float())
        return out.reshape(shape)


def moe_model(cfg, **moe):
    """A TinyLM whose feed-forward parts are MoE layers."""
    model = TinyLM(cfg)
    for block in model.blocks:
        block.ffn = MoE(cfg.d_model, **moe)
    for block in model.blocks:                                       # the scaled start of lesson 6.8
        for expert in list(block.ffn.experts) + list(block.ffn.shared):
            nn.init.normal_(expert.down.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
    return model


def moe_layers(model):
    return [m for m in model.modules() if isinstance(m, MoE)]


def count_moe(cfg, n_experts, top_k, width, n_shared=0):
    """(total, active) parameters, from the formula."""
    d, kv = cfg.d_model, cfg.n_kv_heads * cfg.d_head
    rest = cfg.vocab_size * d + cfg.n_layers * (2 * d * d + 2 * d * kv) + (2 * cfg.n_layers + 1) * d
    expert = 3 * d * width
    router = d * n_experts
    total = rest + cfg.n_layers * (router + (n_experts + n_shared) * expert)
    active = rest + cfg.n_layers * (router + (top_k + n_shared) * expert)
    return total, active


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


@torch.no_grad()
def check():
    probs = torch.tensor([[0.5, 0.25, 0.25, 0.0]] * 4)
    chosen = torch.tensor([[0], [0], [1], [2]])
    require(abs(balance_loss(probs, chosen, 4).item() - 1.5) < 1e-6, "balance loss of the hand example is 1.5")
    uniform = torch.full((4, 4), 0.25)
    require(abs(balance_loss(uniform, torch.arange(4)[:, None], 4).item() - 1.0) < 1e-6, "uniform gives 1.0")
    require(abs(z_loss(torch.tensor([[2.0, 1.0, 0.0, 0.0]])).item() - 6.2191) < 1e-3, "z loss of [2, 1, 0, 0]")

    logits = torch.randn(10, 8)
    top = logits.topk(2, dim=-1)
    one = top.values.softmax(dim=-1)                                  # Mixtral: keep two, then softmax
    two = logits.softmax(dim=-1).gather(-1, top.indices)             # softmax over all, then renormalise
    require(torch.allclose(one, two / two.sum(dim=-1, keepdim=True), atol=1e-6), "two orders give the same weights")

    torch.manual_seed(0)
    x = torch.randn(3, 5, 16)
    layer = MoE(16, n_experts=1, top_k=1, width=24).eval()
    require(torch.allclose(layer(x), layer.experts[0](x), atol=1e-6), "one expert equals a dense SwiGLU")

    layer = MoE(16, n_experts=4, top_k=2, width=24).eval()
    _, _, chosen, weights = layer.route(x.reshape(-1, 16))
    slow = torch.stack([sum(w * layer.experts[e](t) for e, w in zip(c.tolist(), ws))
                        for t, c, ws in zip(x.reshape(-1, 16), chosen, weights)])
    require(torch.allclose(layer(x).reshape(-1, 16), slow, atol=1e-5), "equals a loop over tokens")

    layer = MoE(16, n_experts=4, top_k=1, width=24, capacity_factor=1.0).eval()
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.router.weight[0, 0], layer.router.weight[1, 0] = 10.0, -10.0     # sign of x[0] picks expert 0 or 1
    x = torch.randn(1, 8, 16)
    x[0, :, 0] = torch.tensor([1.0, 1, 1, 1, -1, 1, 1, -1])
    out = layer(x)
    require(layer.stats["load"].tolist() == [6, 2, 0, 0], "eight tokens: six to expert 0, two to expert 1")
    require(layer.stats["dropped"].item() == 4, "capacity is 2, so expert 0 drops four")
    require(torch.equal(out[0, 5:7], torch.zeros(2, 16)) and out[0, 7].abs().sum() > 0, "dropped tokens get zeros")

    cfg = Config(norm="rms", ffn="swiglu", pos="rope")
    for n_experts, top_k, n_shared in ((8, 2, 0), (8, 1, 1)):
        model = moe_model(cfg, n_experts=n_experts, top_k=top_k, width=352, n_shared=n_shared)
        total, active = count_moe(cfg, n_experts, top_k, 352, n_shared)
        require(sum(p.numel() for p in model.parameters()) == total, f"total count, {n_experts} routed and {n_shared} shared")
        require(active == 5_868_800 + 6 * 8 * 256, f"active count is the dense model plus the routers: {active:,}")

    ids = torch.randint(0, 4096, (2, 40))
    model.eval()
    changed = ids.clone()
    changed[:, 25:] = torch.randint(0, 4096, (2, 15))
    require(torch.allclose(model(ids)[0][:, :25], model(changed)[0][:, :25], atol=1e-5), "no look into the future")

    layer = MoE(16, n_experts=4, top_k=1, width=8, balance="bias").train()
    layer(torch.randn(64, 16))
    load = layer.stats["load"].float()
    require(torch.equal(torch.sign(layer.bias), torch.sign(load.mean() - load)), "bias moves against the load")


# ---------------------------------------------------------------- the experiment

def train_moe(model, train_ids, val_ids, steps, batch_size, lr, alpha, z_coef, seed, device):
    """The loop of lesson 6.10 with the router losses added. Returns validation loss and load per layer."""
    from train_lab import evaluate, lr_at, make_optimizer, random_batch
    model.to(device).train()
    optimizer = make_optimizer(model, lr)
    generator = torch.Generator().manual_seed(seed)
    layers = moe_layers(model)
    load = torch.zeros(len(layers), layers[0].n_experts, dtype=torch.long) if layers else None
    started = time.perf_counter()
    for step in range(1, steps + 1):
        x, y = random_batch(train_ids, model.cfg.ctx, batch_size, generator)
        x, y = x.to(device), y.to(device)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, lr, 100, steps, lr / 10)
        logits, _ = model(x)
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        for layer in layers:
            loss = loss + alpha * layer.stats["balance"] + z_coef * layer.stats["z"]
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step > steps - 100:                                         # load over the last 100 steps
            for i, layer in enumerate(layers):
                load[i] += layer.stats["load"].cpu()
    return evaluate(model, val_ids, batch_size), load, time.perf_counter() - started


def experiment(args):
    from train_lab import load_ids, load_tokenizer
    vocab, _ = load_tokenizer(args.data_dir)
    train_ids = load_ids(args.data_dir, "train", args.train_mb)
    val_ids = load_ids(args.data_dir, "valid", 5)
    cfg = Config(vocab_size=len(vocab), norm="rms", ffn="swiglu", pos="rope")
    moe = dict(n_experts=8, top_k=2, width=352)
    runs = {                                                           # name: (build, alpha)
        "dense": (lambda: TinyLM(cfg), 0.0),
        "dense, 4x wider": (lambda: TinyLM(replace(cfg, d_ff=4 * 704)), 0.0),
        "moe, no balancing": (lambda: moe_model(cfg, balance=None, **moe), 0.0),
        "moe, loss 0.01": (lambda: moe_model(cfg, balance="loss", **moe), 0.01),
        "moe, bias": (lambda: moe_model(cfg, balance="bias", **moe), 0.0),
    }
    for name, (build, alpha) in runs.items():
        for seed in range(args.seeds):
            torch.manual_seed(seed)
            model = build()
            val, load, seconds = train_moe(model, train_ids, val_ids, args.steps, args.batch_size, args.lr,
                                           alpha, args.z, seed, args.device)
            log.info("%-18s seed %d  parameters %s  validation loss %.4f  seconds %.0f", name, seed,
                     f"{sum(p.numel() for p in model.parameters()):,}", val, seconds)
            if load is not None:
                for i, row in enumerate(load):
                    share = row.float() / row.sum()
                    bars = "  ".join(f"{s:.2f}" for s in share.tolist())
                    log.info("    layer %d  share of tokens per expert: %s  (even is %.3f)", i, bars, 1 / len(row))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", default="experiment", choices=["check", "experiment"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-mb", type=int, default=50)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--z", type=float, default=0.0, help="weight of the router z-loss, for example 0.001")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.what == "check":
        check()
    else:
        experiment(args)
