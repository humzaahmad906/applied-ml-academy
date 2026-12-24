"""Lesson 5.20: where the time goes, 16-bit training and torch.compile. Not run yet.

    python code/speed_lab.py --quick     # small subset, to see what your machine supports
    python code/speed_lab.py             # the full lab

A variant that your device does not support is skipped with a message.
Needs: torch, torchvision, numpy, and the files of lessons 5.6, 5.9 and 5.19
"""

import argparse
import statistics
import time

import torch
from torch import nn

from residual_lab import SmallResNet
from training_lab import evaluate, fashion_loaders, pick_device, set_seed

# name: (16-bit type or None, compile?)
VARIANTS = {
    "float32": (None, False),
    "bfloat16": (torch.bfloat16, False),
    "float16": (torch.float16, False),
    "compiled": (None, True),
    "bfloat16 compiled": (torch.bfloat16, True),
}


# ---------- a timer that waits for the device ----------

def sync(device):
    """Wait until the device has finished everything it was given."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def step_times(step, batches, device):
    """Seconds for each call of step(inputs, targets), measured with sync."""
    times = []
    for inputs, targets in batches:
        sync(device)
        start = time.perf_counter()
        step(inputs, targets)
        sync(device)
        times.append(time.perf_counter() - start)
    return times


def loader_share(loader, step, device):
    """Share of the epoch that is spent waiting for the next batch."""
    waiting = 0.0
    sync(device)
    begin = mark = time.perf_counter()
    for inputs, targets in loader:
        waiting += time.perf_counter() - mark
        step(inputs.to(device), targets.to(device))
        sync(device)
        mark = time.perf_counter()
    return waiting / (time.perf_counter() - begin)


# ---------- one training step for every variant ----------

def make_step(model, optimizer, loss_fn, device, dtype=None, clip=None):
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)

    def step(inputs, targets):
        optimizer.zero_grad()
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            loss = loss_fn(model(inputs), targets)
        scaler.scale(loss).backward()                # outside autocast
        if clip is not None:
            scaler.unscale_(optimizer)               # back to real size before measuring the norm
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        scaler.step(optimizer)                       # skips the update if a gradient is inf or NaN
        scaler.update()                              # shrinks the scale after a skipped step

    return step


def build(seed, device, compiled):
    set_seed(seed)
    model = SmallResNet(width=32).to(device)
    if compiled:
        torch.compiler.reset()                       # forget earlier compiled code: an honest first step
        model.compile()                              # in place, so the names in state_dict stay the same
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3)


def try_variant(name, device, batch):
    """None if the variant works here, or the reason why not."""
    dtype, compiled = VARIANTS[name]
    if dtype is not None and not torch.amp.is_autocast_available(device.type):
        return f"no autocast on {device.type}"
    if dtype == torch.bfloat16 and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        return "this GPU has no bfloat16"
    try:
        model, optimizer = build(0, device, compiled)
        make_step(model, optimizer, nn.CrossEntropyLoss(), device, dtype, clip=1.0)(*batch)
        sync(device)
    except Exception as error:                       # backends fail in many ways; we report and go on
        return f"{type(error).__name__}: {str(error)[:200]}"
    return None


# ---------- parity ----------

def largest_difference(model, images, device, dtype, compiled):
    """Same weights, same images: float32 without compile against the variant."""
    twin = SmallResNet(width=32).to(device)
    twin.load_state_dict(model.state_dict())
    if compiled:
        twin.compile()
    model.eval()
    twin.eval()
    with torch.no_grad():
        reference = model(images)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            other = twin(images)
    changed = (reference.argmax(1) != other.argmax(1)).float().mean().item()
    return (reference - other.float()).abs().max().item(), changed


# ---------- the lab ----------

def to_device(loader, device):
    """All full batches, already on the device, so that loading cannot blur the timing."""
    return [(x.to(device), y.to(device)) for x, y in loader if len(y) == loader.batch_size]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--root", default="data")
    args = parser.parse_args()
    limit, epochs, seeds = (2560, 1, [0]) if args.quick else (None, 5, [0, 1, 2])
    warm = 5 if args.quick else 50                   # steps left out of the timing

    device = pick_device()
    print("device:", device, "| torch", torch.__version__)
    train, val, _ = fashion_loaders(root=args.root, limit=limit)
    batches = to_device(train, device)
    loss_fn = nn.CrossEntropyLoss()

    model, optimizer = build(0, device, compiled=False)
    step = make_step(model, optimizer, loss_fn, device)
    step(*batches[0])
    share = loader_share(train, step, device)
    print(f"share of an epoch spent waiting for data: {share:.3f}")

    reference = None
    for name, (dtype, compiled) in VARIANTS.items():
        reason = try_variant(name, device, batches[0])
        if reason:
            print(f"{name}: skipped, {reason}")
            continue
        scores, medians = [], []
        for seed in seeds:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            model, optimizer = build(seed, device, compiled)
            step = make_step(model, optimizer, loss_fn, device, dtype, clip=1.0)
            times = []
            for epoch in range(epochs):
                order = torch.randperm(len(batches), generator=torch.Generator().manual_seed(epoch)).tolist()
                times += step_times(step, [batches[i] for i in order], device)
            medians.append(statistics.median(times[warm:]))
            peak = torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else None
            plain, _ = build(seed, device, compiled=False)
            plain.load_state_dict(model.state_dict())      # score every variant in float32
            scores.append(evaluate(plain, val, loss_fn, device)[1])
            if name == "float32" and seed == seeds[0]:
                reference = plain
        gap, changed = largest_difference(reference, batches[0][0], device, dtype, compiled)
        memory = f"{peak:.0f} MB peak" if peak is not None else "peak memory not available"
        print(f"{name}: first step {1000 * times[0]:.1f} ms, median step per seed "
              f"{[round(1000 * m, 2) for m in medians]} ms, {memory}, "
              f"val accuracy {[round(s, 4) for s in scores]}, "
              f"largest output difference {gap:.2e}, changed answers {changed:.4f}")


if __name__ == "__main__":
    main()
