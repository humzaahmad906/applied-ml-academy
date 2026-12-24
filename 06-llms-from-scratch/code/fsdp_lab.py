"""Lesson 6.24: shard a model with FSDP2, save it in pieces, reload it elsewhere. This lab has not been run yet.

torchrun --nproc_per_node=2 code/fsdp_lab.py save     # train, save, train on, write the reference
torchrun --nproc_per_node=4 code/fsdp_lab.py resume   # another number of processes, same checkpoint
python code/fsdp_lab.py export                        # one process, plain model, one file

It uses random tokens, because it tests whether a reload is exact, not whether a model is good.
"""
import argparse
import logging
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions, get_model_state_dict, get_optimizer_state_dict,
    set_model_state_dict, set_optimizer_state_dict)
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from block_lab import TinyLM
from ddp_lab import CFG, global_batch, loss_of

log = logging.getLogger(__name__)
PROBE = 999_999                                       # a batch that training never uses


def sharded_model(seed):
    """Build the model, shard it bottom-up, and only then make the optimiser."""
    torch.manual_seed(seed)
    model = TinyLM(CFG)
    mesh = init_device_mesh("cpu", (dist.get_world_size(),))
    for block in model.blocks:
        fully_shard(block, mesh=mesh)
    fully_shard(model, mesh=mesh)                     # the rest: embedding, final norm, head
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3)


def train(model, opt, start, steps, batch):
    rank, world = dist.get_rank(), dist.get_world_size()
    for step in range(start, start + steps):
        loss_of(model, global_batch(step, batch)[rank::world]).backward()
        opt.step()
        opt.zero_grad()


@torch.no_grad()
def probe_logits(model):
    return model(global_batch(PROBE, 4)[:, :-1])[0]


def save(model, opt, step, folder):
    """Every rank calls this. Each one writes its own shards."""
    dcp.save({"model": get_model_state_dict(model), "optim": get_optimizer_state_dict(model, opt),
              "step": step}, checkpoint_id=folder)


def load(model, opt, folder):
    """Every rank calls this. The state must exist first: DCP fills it in place."""
    state = {"model": get_model_state_dict(model), "optim": get_optimizer_state_dict(model, opt), "step": 0}
    dcp.load(state, checkpoint_id=folder)
    set_model_state_dict(model, state["model"])
    set_optimizer_state_dict(model, opt, state["optim"])
    return state["step"]


def full_weights(model):
    """All weights gathered on rank 0, in CPU memory. The other ranks get an empty dict."""
    return get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))


def export(folder, target):
    """One process, no process group: read the shards into a plain model and write a single file."""
    model = TinyLM(CFG)
    state = {"model": model.state_dict()}
    dcp.load(state, checkpoint_id=folder)
    model.load_state_dict(state["model"])             # strict: every name must match
    torch.save(model.state_dict(), target)
    return model


def report(name, got, want):
    log.info("%s: largest difference %.1e", name, (got - want).abs().max().item())


def main(args):
    folder, reference = args.out / "sharded", args.out / "reference.pt"
    if args.what == "export":
        saved = torch.load(reference, weights_only=True)
        report("logits after export", probe_logits(export(folder, args.out / "model.pt")), saved["at_save"])
        return

    dist.init_process_group("gloo")
    try:
        first = dist.get_rank() == 0
        if args.batch % dist.get_world_size():
            raise ValueError("the batch must divide evenly over the ranks")
        # resume starts from other weights on purpose, so a load that does nothing cannot pass
        model, opt = sharded_model(seed=0 if args.what == "save" else 1)
        if args.what == "save":
            args.out.mkdir(parents=True, exist_ok=True)
            train(model, opt, 0, args.steps, args.batch)
            at_save = probe_logits(model)
            save(model, opt, args.steps, folder)
            train(model, opt, args.steps, args.steps, args.batch)
            at_end = probe_logits(model)
            if first:
                torch.save({"at_save": at_save, "at_end": at_end}, reference)
        else:
            saved = torch.load(reference, weights_only=True)
            before = probe_logits(model)
            step = load(model, opt, folder)
            after = probe_logits(model)
            train(model, opt, step, args.steps, args.batch)
            end = probe_logits(model)
            if first:
                report("logits before the load", before, saved["at_save"])
                report("logits after the load", after, saved["at_save"])
                report("logits after training on", end, saved["at_end"])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=["save", "resume", "export"])
    parser.add_argument("--steps", type=int, default=20, help="updates before the save, and again after it")
    parser.add_argument("--batch", type=int, default=16, help="size of the whole batch, over all ranks")
    parser.add_argument("--out", type=Path, default=Path("runs/fsdp"))
    main(parser.parse_args())
