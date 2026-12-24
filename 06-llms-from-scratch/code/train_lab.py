"""Lesson 6.10, the training loop. This script has not been run as a whole yet.

    python code/train_lab.py check                # small tests, no data needed
    python code/train_lab.py --data-dir data      # model against bigram, three seeds
"""
import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

END = "<|endoftext|>"
VAL_WINDOWS = 128


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def lr_at(step: int, max_lr: float, warmup: int, total: int, min_lr: float) -> float:
    """Straight line up to max_lr, then half a cosine down to min_lr."""
    if step < warmup:
        return max_lr * step / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))


def random_batch(ids, ctx, batch_size, generator):
    """batch_size windows of ctx + 1 tokens, cut into inputs and shifted targets."""
    starts = torch.randint(0, len(ids) - ctx, (batch_size,), generator=generator)
    windows = torch.stack([ids[s:s + ctx + 1] for s in starts.tolist()]).long()
    return windows[:, :-1], windows[:, 1:]


def next_token_loss(model, x, y, reduction="mean"):
    device = x.device.type
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        logits, _ = model(x)
    # The loss is computed in float32, also when the model ran in bf16.
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction=reduction)


def backward_in_pieces(model, x, y, pieces=1):
    """Same gradient as one large batch, with only 1/pieces of it in memory."""
    total = 0.0
    for px, py in zip(x.chunk(pieces), y.chunk(pieces)):
        loss = next_token_loss(model, px, py, reduction="sum") / y.numel()
        loss.backward()
        total = total + loss.detach()
    return total


@torch.no_grad()
def evaluate(model, ids, batch_size=32, max_windows=VAL_WINDOWS):
    """Mean loss over back-to-back windows: every token is predicted exactly once."""
    ctx, device = model.cfg.ctx, next(model.parameters()).device
    count = min(max_windows, (len(ids) - 1) // ctx)
    if count < 1:
        raise ValueError(f"need at least {ctx + 1} validation tokens")
    was_training = model.training
    model.eval()
    total = 0.0
    for first in range(0, count, batch_size):
        rows = range(first, min(first + batch_size, count))
        windows = torch.stack([ids[r * ctx:r * ctx + ctx + 1] for r in rows]).long().to(device)
        total += next_token_loss(model, windows[:, :-1], windows[:, 1:], "sum").item()
    model.train(was_training)
    return total / (count * ctx)


def make_optimizer(model, lr, weight_decay=0.1):
    """Decay the matrices. Leave norms and other vectors alone."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def train(model, train_ids, val_ids, steps, batch_size, lr, warmup,
          seed=0, device=None, eval_every=100):
    device = device or pick_device()
    model.to(device).train()
    ctx = model.cfg.ctx
    optimizer = make_optimizer(model, lr)
    generator = torch.Generator().manual_seed(seed)      # decides the batches only

    train_loss, seconds = [], 0.0
    val_loss = [(0, evaluate(model, val_ids, batch_size))]
    recent = torch.zeros((), device=device)
    since, started = 0, time.perf_counter()

    for step in range(1, steps + 1):
        x, y = random_batch(train_ids, ctx, batch_size, generator)
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, lr, warmup, steps, lr / 10)

        optimizer.zero_grad(set_to_none=True)
        recent += backward_in_pieces(model, x.to(device), y.to(device))
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        since += 1

        if step % eval_every == 0 or step == steps:
            train_loss.append((step, recent.item() / since))   # .item() waits for the GPU
            seconds += time.perf_counter() - started
            val_loss.append((step, evaluate(model, val_ids, batch_size)))
            recent, since = torch.zeros((), device=device), 0
            started = time.perf_counter()

    return {"train_loss": train_loss, "val_loss": val_loss,
            "tokens_seen": steps * batch_size * ctx, "seconds": seconds}


# ---------------------------------------------------------------- data and saving

def read_stories(path, megabytes):
    """The first megabytes of a file, cut at the last complete story."""
    with open(path, "rb") as f:
        text = f.read(int(megabytes * 1e6)).decode("utf-8", errors="ignore")
    cut = text.rfind(END)
    return text[:cut + len(END)] if cut >= 0 else text


def load_tokenizer(data_dir, vocab_size=4096):
    """The tokenizer of lesson 6.3. If it is not there, train one on 10 MB."""
    import tokenizer_lab
    path = Path(data_dir) / "tokenizer.json"
    if not path.exists():
        sample = read_stories(Path(data_dir) / "TinyStories-train.txt", 10)
        tokenizer_lab.save(path, *tokenizer_lab.train_bpe(sample, vocab_size, [END]))
    return tokenizer_lab.load(path)


def load_ids(data_dir, name, megabytes):
    """Token ids of the "train" or "valid" file. Slow once, then read from disk."""
    import tokenizer_lab
    vocab, merges = load_tokenizer(data_dir)
    saved = Path(data_dir) / f"{name}_{megabytes}mb.npy"
    made_with = Path(data_dir) / "tokenizer.json"
    if not saved.exists() or saved.stat().st_mtime < made_with.stat().st_mtime:
        text = read_stories(Path(data_dir) / f"TinyStories-{name}.txt", megabytes)
        ids = tokenizer_lab.encode(text, vocab, merges, [END])
        np.save(saved, np.array(ids, dtype=np.uint16))           # 4,096 ids fit in 2 bytes
    return torch.from_numpy(np.load(saved).astype(np.int32))


def save_model(path, model):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": vars(model.cfg), "weights": model.state_dict()}, path)


def load_model(path, device="cpu"):
    from block_lab import Config, TinyLM
    saved = torch.load(path, map_location=device, weights_only=True)
    model = TinyLM(Config(**saved["config"]))
    model.load_state_dict(saved["weights"])
    return model.to(device).eval()


# ---------------------------------------------------------------- checks and lab

def check():
    from block_lab import Config, TinyLM
    for step, expected in ((0, 0.0), (100, 1e-3), (1000, 5.87e-4), (2000, 1e-4)):
        assert abs(lr_at(step, 1e-3, 100, 2000, 1e-4) - expected) < 1e-6

    ids = torch.arange(50)
    x, y = random_batch(ids, 8, 4, torch.Generator().manual_seed(0))
    assert torch.equal(y, x + 1), "targets must be the inputs moved by one"

    torch.manual_seed(0)
    model = TinyLM(Config(vocab_size=64, n_layers=2, d_model=32, n_heads=4, n_kv_heads=4, ctx=16))
    ids = torch.randint(0, 64, (2000,))
    x, y = random_batch(ids, 16, 8, torch.Generator().manual_seed(0))

    changed = x.clone()
    changed[:, 10] = (changed[:, 10] + 1) % 64
    before, after = model(x)[0], model(changed)[0]
    assert torch.allclose(before[:, :10], after[:, :10], atol=1e-5), "the model sees the future"
    assert not torch.allclose(before[:, 10:], after[:, 10:], atol=1e-5)

    grads = []
    for pieces in (1, 4):
        model.zero_grad()
        backward_in_pieces(model, x, y, pieces)
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters()]))
    assert torch.allclose(grads[0], grads[1], atol=1e-5), "accumulation changed the gradient"
    print("all checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", choices=["check", "lab"], default="lab")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--train-mb", type=int, default=50)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "check":
        return check()

    from bigram_lab import ALPHAS, bigram_perplexity
    from block_lab import Config, TinyLM
    vocab, _ = load_tokenizer(args.data_dir)
    train_ids = load_ids(args.data_dir, "train", args.train_mb)
    val_ids = load_ids(args.data_dir, "valid", 5)
    print(f"{len(train_ids):,} training tokens, "
          f"{args.steps * args.batch_size * 256 / len(train_ids):.2f} passes")

    windows = min(1024, (len(val_ids) - 1) // 256)
    same = val_ids[:windows * 256 + 1].tolist()        # the tokens the model is scored on
    ids, cut = train_ids.tolist(), int(0.95 * len(train_ids))
    alpha = min(ALPHAS, key=lambda a: bigram_perplexity(ids[:cut], ids[cut:], len(vocab), a))
    print(f"bigram loss {math.log(bigram_perplexity(ids, same, len(vocab), alpha)):.3f}, alpha {alpha}")

    finals = []
    for seed in range(args.seeds):
        torch.manual_seed(seed)                        # decides the first weights
        model = TinyLM(Config(vocab_size=len(vocab)))
        log = train(model, train_ids, val_ids, args.steps, args.batch_size, args.lr,
                    warmup=100, seed=seed)
        for (step, fit), (_, held) in zip(log["train_loss"], log["val_loss"][1:]):
            print(f"seed {seed} step {step:5d} train {fit:.3f} val {held:.3f}")
        finals.append(evaluate(model, val_ids, args.batch_size, windows))
        print(f"seed {seed}: start {log['val_loss'][0][1]:.3f}, final {finals[-1]:.3f}, "
              f"{log['tokens_seen'] / log['seconds']:,.0f} tokens per second")
        save_model(f"runs/gpt2_style_seed{seed}.pt", model)
    print(f"final loss, lowest and highest of {len(finals)} seeds: "
          f"{min(finals):.3f} to {max(finals):.3f}")


if __name__ == "__main__":
    main()
