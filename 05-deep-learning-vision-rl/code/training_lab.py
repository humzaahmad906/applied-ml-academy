"""Lesson 5.6: a module, a data loader and a training loop. Not run yet.

Other lessons import the functions in this file. Importing it downloads
nothing and trains nothing.

    python code/training_lab.py --quick     # small subset, to see that it works
    python code/training_lab.py             # the full lab

Needs: torch, torchvision, numpy
"""

import argparse
import copy
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


# ---------- setup ----------

def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (torch.manual_seed covers every device)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------- a layer from scratch ----------

class Linear(nn.Module):
    """The same job as nn.Linear: (B, n_in) -> (B, n_out)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        spread = 1 / math.sqrt(n_in)
        self.weight = nn.Parameter(torch.empty(n_out, n_in).uniform_(-spread, spread))
        self.bias = nn.Parameter(torch.empty(n_out).uniform_(-spread, spread))

    def forward(self, x):
        return x @ self.weight.T + self.bias


def linear_model():
    return nn.Sequential(nn.Flatten(), Linear(784, 10))


def mlp_model(hidden=256):
    return nn.Sequential(nn.Flatten(), Linear(784, hidden), nn.ReLU(), Linear(hidden, 10))


# ---------- data ----------

def fashion_loaders(batch_size=128, val_size=5000, seed=0, root="data",
                    limit=None) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Fashion-MNIST as (train, validation, test) loaders.

    Images are (B, 1, 28, 28) float32 from 0 to 1, labels (B,) int64.
    `limit` shrinks the training part only.
    """
    from torchvision.datasets import FashionMNIST   # here, so that importing this file stays cheap

    def tensors(train):
        data = FashionMNIST(root, train=train, download=True)
        return data.data.unsqueeze(1).float() / 255, data.targets.long()

    images, labels = tensors(train=True)
    order = torch.randperm(len(images), generator=torch.Generator().manual_seed(seed))
    val_ids, train_ids = order[:val_size], order[val_size:]
    if limit is not None:
        train_ids = train_ids[:limit]

    train = DataLoader(TensorDataset(images[train_ids], labels[train_ids]), batch_size=batch_size,
                       shuffle=True, generator=torch.Generator().manual_seed(seed))
    val = DataLoader(TensorDataset(images[val_ids], labels[val_ids]), batch_size=batch_size)
    test = DataLoader(TensorDataset(*tensors(train=False)), batch_size=batch_size)
    return train, val, test


# ---------- score ----------

def accuracy(outputs, targets) -> float:
    return (outputs.argmax(dim=1) == targets).float().mean().item()


def evaluate(model, loader, loss_fn, device, score_fn=accuracy) -> tuple[float, float]:
    """Mean loss and mean score over the loader, weighted by batch size."""
    was_training = model.training
    model.eval()
    loss_sum = score_sum = 0.0
    seen = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            size = len(targets)
            loss_sum += loss_fn(outputs, targets).item() * size
            score_sum += score_fn(outputs, targets) * size
            seen += size
    model.train(was_training)
    return loss_sum / seen, score_sum / seen


# ---------- train ----------

def fit(model, train_loader, val_loader, loss_fn, optimizer, epochs, device,
        scheduler=None, clip=None, score_fn=accuracy) -> dict:
    """Train, then load the weights of the epoch with the lowest validation loss."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    model.to(device)
    history = {"train_loss": [], "val_loss": [], "val_score": [], "best_epoch": 0}
    best_loss, best_state = float("inf"), None

    for epoch in range(epochs):
        model.train()
        loss_sum, seen = 0.0, 0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(inputs), targets)
            loss.backward()
            if clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()                     # once per batch
            loss_sum += loss.item() * len(targets)
            seen += len(targets)

        val_loss, val_score = evaluate(model, val_loader, loss_fn, device, score_fn)
        history["train_loss"].append(loss_sum / seen)
        history["val_loss"].append(val_loss)
        history["val_score"].append(val_score)
        if val_loss < best_loss:
            best_loss, history["best_epoch"] = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:                       # None when every validation loss was NaN
        model.load_state_dict(best_state)
    return history


# ---------- checkpoints ----------

def save_checkpoint(path, model, optimizer=None, extra=None) -> None:
    """`extra` may hold only plain numbers, strings, lists and dicts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(),
             "optimizer": optimizer.state_dict() if optimizer is not None else None,
             "extra": extra or {}}
    partial = path.with_name(path.name + ".partial")
    torch.save(state, partial)
    os.replace(partial, path)                        # a crash while saving cannot ruin the old file


def load_checkpoint(path, model, optimizer=None) -> dict:
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])            # strict: a missing or extra name is an error
    if optimizer is not None:
        if state["optimizer"] is None:
            raise ValueError(f"{path} holds no optimizer state")
        optimizer.load_state_dict(state["optimizer"])
    return state["extra"]


# ---------- the lab ----------

def train_once(build, lr, seed, args, device):
    set_seed(seed)
    train, val, _ = fashion_loaders(seed=0, root=args.root, limit=args.limit)
    train.generator.manual_seed(seed)                # same split for all, own batch order per seed
    model = build()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    history = fit(model, train, val, nn.CrossEntropyLoss(), optimizer, args.epochs, device)
    return model, optimizer, history


def hits(model, loader, device):
    """One 0 or 1 per image, in loader order."""
    model.eval()
    with torch.no_grad():
        return np.concatenate([(model(x.to(device)).argmax(1).cpu() == y).numpy() for x, y in loader])


def paired_range(a, b, rounds=2000, seed=0):
    """Middle 95% of the mean of b - a, resampling images."""
    diff = b.astype(float) - a.astype(float)
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(rounds)]
    return diff.mean(), *np.percentile(means, [2.5, 97.5])


def check_linear():
    ours, theirs = Linear(5, 3), nn.Linear(5, 3)
    theirs.load_state_dict(ours.state_dict())        # works because the names and shapes agree
    x = torch.randn(4, 5)
    assert torch.allclose(ours(x), theirs(x), atol=1e-6)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--root", default="data")
    args = parser.parse_args()
    args.limit, args.epochs, seeds = (2000, 2, [0, 1]) if args.quick else (None, 10, [0, 1, 2])

    check_linear()
    device = pick_device()
    print("device:", device)
    _, val, test = fashion_loaders(seed=0, root=args.root, limit=args.limit)

    test_hits = {}
    for name, build in [("linear", linear_model), ("mlp", mlp_model)]:
        # the same three rates for both models, chosen on validation loss
        trials = {lr: min(train_once(build, lr, 0, args, device)[2]["val_loss"])
                  for lr in (0.003, 0.01, 0.03)}
        lr = min(trials, key=trials.get)
        print(name, "validation loss per rate:", trials, "chosen:", lr)

        per_seed = []
        for seed in seeds:
            model, optimizer, history = train_once(build, lr, seed, args, device)
            best = history["best_epoch"]
            print(f"{name} seed {seed}: best epoch {best}, train loss {history['train_loss'][best]:.4f}, "
                  f"val loss {history['val_loss'][best]:.4f}, val accuracy {history['val_score'][best]:.4f}")
            per_seed.append(hits(model, test, device))
        test_hits[name] = np.mean(per_seed, axis=0)  # share of seeds that got each image right
        print(f"{name}: test accuracy per seed", [round(float(h.mean()), 4) for h in per_seed])

    gain, low, high = paired_range(test_hits["linear"], test_hits["mlp"])
    print(f"mlp minus linear on test: {gain:.4f}, 95% range {low:.4f} to {high:.4f}")

    # save, load into a fresh model, and compare the validation loss (last model: an MLP)
    loss_fn = nn.CrossEntropyLoss()
    path = Path("runs") / "mlp.pt"
    save_checkpoint(path, model, optimizer, extra={"lr": lr, "best_epoch": best})
    fresh = mlp_model().to(device)
    extra = load_checkpoint(path, fresh)
    before, _ = evaluate(model, val, loss_fn, device)
    after, _ = evaluate(fresh, val, loss_fn, device)
    print("extra:", extra, "| validation loss before and after loading:", before, after)


if __name__ == "__main__":
    main()
