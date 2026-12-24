"""Lesson 6.37: when a long run goes wrong. All commands were run on a laptop CPU on 24 December 2026.

    python code/long_run_lab.py check                          # hand sums, an exact replay, the sign of every fault
    python code/long_run_lab.py calm --window 50 --k 6         # how often does the alarm ring when nothing is wrong?
    python code/long_run_lab.py mystery --seed 1               # a run with one hidden fault
    python code/long_run_lab.py mystery --seed 1 --around 200  # the log near one step
    python code/long_run_lab.py replay --seed 1 --from 150     # the same batches again, from a checkpoint
    python code/long_run_lab.py answer --seed 1

The model is tiny and the data is made up, so nothing is downloaded. The faults are planted.
The final project imports logged_train, make_fault, replay, robust_alarm and FAULTS from here.
"""
import argparse
import csv
import logging
import math
import random
from bisect import bisect
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from block_lab import Config, TinyLM, rotate
from train_lab import lr_at, make_optimizer, next_token_loss, random_batch

log = logging.getLogger(__name__)

FAULTS = ("bad_batch", "bit_flip", "lr_restart", "lost_moments", "data_repeat")
COLUMNS = ("step", "loss", "grad_norm", "grad_norm_embed", "update_ratio", "max_attn_logit", "lr", "batch_index")
STEPS = 400
OUT = Path("runs/long_run")


# ---------------------------------------------------------------- data and model

def markov_ids(n_tokens, vocab=256, seed=0):
    """Tokens from a random chain: the next one depends only on the last one. A model can learn that."""
    rng = np.random.default_rng(seed)
    cumulative = [row.cumsum().tolist() for row in rng.dirichlet(np.full(vocab, 0.05), size=vocab)]
    ids, now = [], 0
    for u in rng.random(n_tokens).tolist():
        now = min(bisect(cumulative[now], u), vocab - 1)
        ids.append(now)
    return torch.tensor(ids, dtype=torch.int32)


def tiny_config():
    return Config(vocab_size=256, n_layers=2, d_model=64, n_heads=4, n_kv_heads=4, ctx=64,
                  norm="rms", ffn="swiglu", pos="rope")


# ---------------------------------------------------------------- faults

@dataclass(frozen=True)
class Fault:
    name: str
    step: int


def make_fault(name, step):
    """bad_batch     three batches, from this one on, are long repeats of one short pattern
    bit_flip      just before this step, one weight of block 0 is multiplied by 1,000
    lr_restart    the job is restarted before this step, and the schedule begins again with its warm-up
    lost_moments  the job is restarted before this step, and AdamW begins with empty averages
    data_repeat   the job is restarted before this step, and the data begins again at batch 1"""
    if name not in FAULTS:
        raise ValueError(f"unknown fault {name!r}, choose from {FAULTS}")
    return Fault(name, step)


def repeats(x, vocab):
    """A batch of the same shape in which one pattern of three tokens repeats from start to end."""
    pattern = torch.randint(0, vocab, (3,), generator=torch.Generator().manual_seed(7))
    B, T = x.shape
    windows = pattern[torch.arange(T + 1) % 3].expand(B, -1)
    return windows[:, :-1], windows[:, 1:]


@torch.no_grad()
def flip(model):
    """What a broken chip might do: the largest weight that writes from the first attention layer grows 1,000 times."""
    weight = model.blocks[0].attn.out.weight.view(-1)
    weight[weight.abs().argmax()] *= 1000


# ---------------------------------------------------------------- the training loop, with a log

@torch.no_grad()
def max_attention_logit(model, ids):
    """The largest attention score before the softmax, over all blocks, heads and allowed pairs."""
    cfg, T, largest = model.cfg, ids.shape[1], []
    allowed = torch.ones(T, T, dtype=torch.bool, device=ids.device).tril()

    def hook_for(attn):
        def hook(_module, _inputs, x):
            q = attn.q(x).view(len(x), T, -1, cfg.d_head).transpose(1, 2)
            k = attn.k(x).view(len(x), T, -1, cfg.d_head).transpose(1, 2)
            if cfg.pos == "rope":
                q, k = (rotate(z, model.cos[:T], model.sin[:T]) for z in (q, k))
            k = k.repeat_interleave(cfg.n_heads // cfg.n_kv_heads, dim=1)
            scores = q @ k.transpose(-1, -2) / math.sqrt(cfg.d_head)
            largest.append(scores.masked_fill(~allowed, float("-inf")).max().item())
        return hook

    hooks = [block.attn_norm.register_forward_hook(hook_for(block.attn)) for block in model.blocks]
    try:
        model(ids)
    finally:
        for hook in hooks:
            hook.remove()
    return max(largest)


def logged_train(model, ids, steps, lr=3e-3, batch_size=16, seed=0, checkpoint_every=50, fault=None,
                 warmup=20, start=None):
    """Train for `steps` more steps on the device of the model. Returns (log, checkpoints).

    log:          one dict per step, with the keys in COLUMNS. All values are from before the update of
                  that step, except update_ratio, which is the size of the update over the size of the weights.
    checkpoints:  step -> everything that is needed to go on, kept in memory. 0 is the start.
    start:        a checkpoint to go on from. Settings, schedule and data position then come from the
                  checkpoint, and lr, batch_size, seed and warmup are ignored.
    """
    device = next(model.parameters()).device
    vocab, ctx = model.cfg.vocab_size, model.cfg.ctx
    generator = torch.Generator()
    if start is None:
        start = {"step": 0, "schedule_step": 0, "batch_index": 0, "bad_batches": (), "model": None,
                 "optimizer": None, "generator": generator.manual_seed(seed).get_state(),
                 "lr": lr, "warmup": warmup, "total": steps, "batch_size": batch_size, "seed": seed}
    s = dict(start)
    optimizer = make_optimizer(model, s["lr"])
    if s["model"] is not None:
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(deepcopy(s["optimizer"]))          # the loader may keep the tensors it gets
    generator.set_state(s["generator"])
    if fault and fault.name == "bad_batch":                          # part of the data, so a replay meets it too
        s["bad_batches"] = tuple(range(fault.step, fault.step + 3))

    def save():
        return {**s, "model": deepcopy(model.state_dict()), "optimizer": deepcopy(optimizer.state_dict()),
                "generator": generator.get_state()}

    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    rows, checkpoints = [], {s["step"]: save()}
    for step in range(s["step"] + 1, s["step"] + steps + 1):
        if fault and step == fault.step:
            if fault.name == "bit_flip":
                flip(model)
            elif fault.name == "lr_restart":
                s["schedule_step"] = 0
            elif fault.name == "lost_moments":
                optimizer = make_optimizer(model, s["lr"])
            elif fault.name == "data_repeat":
                generator.manual_seed(s["seed"])
                s["batch_index"] = 0

        s["step"], s["schedule_step"], s["batch_index"] = step, s["schedule_step"] + 1, s["batch_index"] + 1
        x, y = random_batch(ids, ctx, s["batch_size"], generator)
        if s["batch_index"] in s["bad_batches"]:
            x, y = repeats(x, vocab)
        x, y = x.to(device), y.to(device)
        rate = lr_at(s["schedule_step"], s["lr"], s["warmup"], s["total"], s["lr"] / 10)
        for group in optimizer.param_groups:
            group["lr"] = rate

        top_logit = max_attention_logit(model, x[:2])                # two texts are enough, and cheap
        optimizer.zero_grad(set_to_none=True)
        loss = next_token_loss(model, x, y)
        loss.backward()
        embed_norm = model.embed.weight.grad.norm().item()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
        before = [p.detach().clone() for p in params]
        optimizer.step()
        moved = math.sqrt(sum((p.detach() - b).pow(2).sum().item() for p, b in zip(params, before)))
        size = math.sqrt(sum(b.pow(2).sum().item() for b in before))

        rows.append(dict(zip(COLUMNS, (step, loss.item(), norm, embed_norm, moved / size, top_logit, rate,
                                       s["batch_index"]))))
        if step % checkpoint_every == 0:
            checkpoints[step] = save()
    return rows, checkpoints


def replay(cfg, checkpoint, ids, steps):
    """Go on from a checkpoint, on the batches that came next in the logged run. Returns the new log."""
    device = checkpoint["model"]["embed.weight"].device
    return logged_train(TinyLM(cfg).to(device), ids, steps, start=checkpoint)[0]


def first_difference(old, new, rel=0.0):
    """The first step at which two logs disagree on the loss. rel=0: exactly equal, which a CPU can do."""
    logged = {row["step"]: row["loss"] for row in old}
    for row in new:
        a, b = logged.get(row["step"]), row["loss"]
        if a is not None and abs(a - b) > rel * abs(a):
            return row["step"]
    return None


# ---------------------------------------------------------------- alarms

def spike_score(series, window=100, k=7):
    """Percentage of values at least k standard deviations from the mean of the `window` values before them.
    Values without a full window before them are not scored."""
    x = np.asarray(series, dtype=float)
    hits = [abs(x[i] - x[i - window:i].mean()) >= k * x[i - window:i].std() for i in range(window, len(x))]
    return 100 * float(np.mean(hits)) if hits else 0.0


def robust_alarm(series, window=50, k=6, first_step=1):
    """Steps at which a value lies far above the median of the `window` values before it.

    far: k times 1.4826 * MAD, and never less than k times 1% of the median, so that a very calm series
    does not ring for nothing. After it rings, the alarm is silent until 10 values in a row are normal."""
    x, fired, quiet_for = np.asarray(series, dtype=float), [], 10
    for i in range(window, len(x)):
        past = x[i - window:i]
        middle = np.median(past)
        spread = max(1.4826 * np.median(np.abs(past - middle)), 0.01 * abs(middle))
        if not math.isfinite(x[i]) or x[i] > middle + k * spread:
            if quiet_for >= 10:
                fired.append(first_step + i)
            quiet_for = 0
        else:
            quiet_for += 1
    return fired


# ---------------------------------------------------------------- the mystery

def hidden_fault(seed):
    """Seeds 0 to 4 hold each fault once, in a mixed order. So do 5 to 9, and so on."""
    order = random.Random(1000 + seed // 5).sample(FAULTS, len(FAULTS))
    return make_fault(order[seed % 5], random.Random(seed).randint(150, 300))


def run(fault=None, seed=0, steps=STEPS):
    torch.manual_seed(seed)
    cfg, ids = tiny_config(), markov_ids(200_000)
    return (cfg, ids, *logged_train(TinyLM(cfg), ids, steps, seed=seed, fault=fault))


def mystery(seed):
    """(cfg, ids, log, checkpoints) of a run with one hidden fault."""
    return run(hidden_fault(seed), seed)


def answer(seed):
    fault = hidden_fault(seed)
    return {"cause": fault.name, "first_bad_step": fault.step}


# ---------------------------------------------------------------- checks

def require(ok, name):
    if not ok:
        raise SystemExit(f"FAILED: {name}")
    log.info("ok: %s", name)


def check():
    calm_part = [2.31, 2.33, 2.30, 2.32, 2.34]
    require(robust_alarm(calm_part + [2.36, 3.95, 3.10], window=5) == [7], "by hand: one ring, at value 7")
    require(robust_alarm(calm_part + [2.40], window=5) == [], "by hand: the limit is 2.459, so 2.40 is quiet")
    require(abs(spike_score(calm_part + [2.36, 3.95, 3.10], window=5) - 100 / 3) < 1e-9, "spike score by hand: 1 of 3")
    require(abs(spike_score([3, 5, 3, 5, 4, 5, 4, 20, 4, 19, 5, 4], window=5) - 100 / 7) < 1e-9, "exercise 1: 1 of 7")

    steps, bad = 160, 110
    cfg, ids, calm, saved = run(steps=steps)
    require(first_difference(calm, replay(cfg, saved[100], ids, 60)) is None, "a replay repeats the logged losses exactly")
    row, logs = bad - 1, {}
    for name in FAULTS:
        _, _, logs[name], saved = run(make_fault(name, bad), steps=steps)
        require(first_difference(calm, logs[name]) >= bad, f"{name}: nothing differs before the fault")
        same = first_difference(logs[name], replay(cfg, saved[100], ids, 40)) is None
        require(same == (name == "bad_batch"), f"{name}: the replay " + ("meets it again" if same else "does not repeat it"))

    def rings(name, column):
        return robust_alarm([r[column] for r in logs[name]])

    require(rings("bad_batch", "loss") == rings("bad_batch", "grad_norm") == [bad], "bad_batch: loss and gradient norm ring")
    require(rings("bit_flip", "grad_norm") == [bad], "bit_flip: the gradient norm rings")
    require(logs["bit_flip"][row + 9]["grad_norm"] > 3 * logs["bad_batch"][row + 9]["grad_norm"],
            "bit_flip: the gradient norm stays high, after bad_batch it comes back")
    require(logs["lr_restart"][row]["lr"] < 0.5 * logs["lr_restart"][row - 1]["lr"], "lr_restart: the lr column falls")
    require(logs["lost_moments"][row]["update_ratio"] > 2 * logs["lost_moments"][row - 1]["update_ratio"],
            "lost_moments: the update ratio jumps")
    require(logs["data_repeat"][row]["batch_index"] == 1, "data_repeat: the batch index begins again")
    for name in ("lr_restart", "lost_moments", "data_repeat"):
        require(rings(name, "loss") == [], f"{name}: the loss alarm stays silent")
    log.info("all checks passed")


# ---------------------------------------------------------------- commands

def show(rows):
    log.info(" ".join(f"{c:>15}" for c in COLUMNS))
    for r in rows:
        log.info(" ".join(f"{r[c]:>15.5g}" for c in COLUMNS))


def show_alarms(rows, window, k):
    for column in COLUMNS[1:6]:
        fired = robust_alarm([r[column] for r in rows], window, k, first_step=rows[0]["step"])
        log.info("alarm on %-16s rings at steps %s", column, fired or "none")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "calm", "mystery", "replay", "answer"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from", type=int, dest="from_step", default=0, help="replay from the last checkpoint up to here")
    parser.add_argument("--around", type=int, help="mystery: show the steps around this one")
    parser.add_argument("--window", type=int, default=50)
    parser.add_argument("--k", type=float, default=6)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.command == "check":
        check()
    elif args.command == "answer":
        log.info("%s", answer(args.seed))
    elif args.command == "calm":
        _, _, rows, _ = run(seed=args.seed)
        show(rows[::20])
        show_alarms(rows, args.window, args.k)
    else:
        cfg, ids, rows, checkpoints = mystery(args.seed)
        if args.command == "replay":
            begin = max((s for s in checkpoints if s <= args.from_step), default=0)
            again = replay(cfg, checkpoints[begin], ids, min(100, STEPS - begin))
            log.info("replay from the checkpoint at step %d\n%8s %12s %12s", begin, "step", "logged loss", "replayed")
            for old, new in zip(rows[begin:], again):
                log.info("%8d %12.5f %12.5f%s", new["step"], old["loss"], new["loss"],
                         "" if old["loss"] == new["loss"] else "   differs")
            log.info("first step that differs: %s", first_difference(rows, again))
            return
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"mystery_{args.seed}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        around = args.around
        show(rows[::20] if around is None else rows[max(0, around - 11):around + 10])
        show_alarms(rows, args.window, args.k)
        log.info("every step is in %s, checkpoints at %s", path, sorted(checkpoints))


if __name__ == "__main__":
    main()
