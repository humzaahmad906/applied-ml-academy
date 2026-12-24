"""Lesson 6.24: data parallelism by hand and with DDP. This lab has not been run yet.

python code/ddp_lab.py paper                          # the sums of the lesson, one process
torchrun --nproc_per_node=2 code/ddp_lab.py           # the comparison, two CPU processes

It uses random tokens, because it tests whether three ways of training agree, not whether a model is good.
"""
import argparse
import logging

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel

from block_lab import Config, TinyLM

log = logging.getLogger(__name__)
CFG = Config(vocab_size=64, n_layers=2, d_model=32, n_heads=4, n_kv_heads=4, ctx=32,
             norm="rms", ffn="swiglu", pos="rope", fused_attention=True)


# ---------------------------------------------------------------- sums on paper

def ring_all_reduce(ranks):
    """All-reduce (sum) over plain lists. ranks[r] is the list of rank r.

    Every list has one number per rank here, so a "chunk" is one number.
    Returns the final lists and how many numbers each rank sent.
    """
    W = len(ranks)
    if any(len(r) != W for r in ranks):
        raise ValueError("this toy version needs one number per rank")
    data, sent = [list(r) for r in ranks], 0
    for step in range(W - 1):                         # reduce-scatter: add while passing on
        moving = [(r, (r - step) % W, data[r][(r - step) % W]) for r in range(W)]
        for r, chunk, value in moving:
            data[(r + 1) % W][chunk] += value
        sent += 1
    for step in range(W - 1):                         # all-gather: copy while passing on
        moving = [(r, (r + 1 - step) % W, data[r][(r + 1 - step) % W]) for r in range(W)]
        for r, chunk, value in moving:
            data[(r + 1) % W][chunk] = value
        sent += 1
    return data, sent


def state_gb(params, world, stage):
    """Memory per GPU for the training state with 2 + 2 + 12 bytes a parameter. stage 0 is plain DDP."""
    weights, grads, optim = 2 * params, 2 * params, 12 * params
    if stage >= 1:
        optim /= world
    if stage >= 2:
        grads /= world
    if stage >= 3:
        weights /= world
    return (weights + grads + optim) / 1e9


def bubble(stages, micro_batches):
    """Share of time that a pipeline stage stands idle."""
    return (stages - 1) / (micro_batches + stages - 1)


def paper():
    final, sent = ring_all_reduce([[1, 2, 3], [10, 20, 30], [100, 200, 300]])
    log.info("ring: %s, chunks sent by each rank: %d", final, sent)
    for stage in range(4):
        log.info("1B parameters, 8 GPUs, stage %d: %.2f GB", stage, state_gb(1e9, 8, stage))
    log.info("bubble, 4 stages and 8 micro-batches: %.3f", bubble(4, 8))


# ---------------------------------------------------------------- the comparison

def global_batch(step, size, ctx=32, vocab=64):
    """The whole batch of a step. It depends only on the step, so every rank can build the same one."""
    draw = torch.Generator().manual_seed(1000 + step)
    return torch.randint(0, vocab, (size, ctx + 1), generator=draw)


def loss_of(model, ids):
    logits, _ = model(ids[:, :-1])
    return F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())


def average_gradients(model):
    """Data parallelism by hand: after backward, replace each gradient by the average over ranks."""
    for p in model.parameters():
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad /= dist.get_world_size()


def train_steps(kind, steps, batch, lr=0.1):
    """Return the gradients of the first step and the weights after `steps` updates."""
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(0)                              # same start on every rank
    model = TinyLM(CFG)
    net = DistributedDataParallel(model) if kind == "ddp" else model
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    first = None
    for step in range(max(steps, 1)):
        ids = global_batch(step, batch)
        if kind != "single":
            ids = ids[rank::world]                    # this rank's share
        opt.zero_grad()
        loss_of(net, ids).backward()
        if kind == "by hand":
            average_gradients(model)
        if first is None:
            first = torch.cat([p.grad.flatten().clone() for p in model.parameters()])
        if steps:
            opt.step()
    return first, torch.cat([p.detach().flatten() for p in model.parameters()])


def spread_over_ranks(flat):
    """Largest difference between any two ranks, over all numbers in `flat`."""
    high, low = flat.clone(), flat.clone()
    dist.all_reduce(high, op=dist.ReduceOp.MAX)
    dist.all_reduce(low, op=dist.ReduceOp.MIN)
    return (high - low).max().item()


def compare(steps, batch):
    if batch % dist.get_world_size():
        raise ValueError("the batch must divide evenly over the ranks")
    base_grad, base_weights = train_steps("single", steps, batch)
    for kind in ("by hand", "ddp"):
        grad, weights = train_steps(kind, steps, batch)
        spread = spread_over_ranks(weights)
        if dist.get_rank() == 0:
            log.info("%-8s gradient vs one process %.1e | weights vs one process %.1e | between ranks %.1e",
                     kind, (grad - base_grad).abs().max().item(),
                     (weights - base_weights).abs().max().item(), spread)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", default="compare", choices=["compare", "paper"])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=16, help="size of the whole batch, over all ranks")
    args = parser.parse_args()
    if args.what == "paper":
        paper()
    else:
        dist.init_process_group("gloo")               # torchrun set the addresses and the rank
        try:
            compare(args.steps, args.batch)
        finally:
            dist.destroy_process_group()
