"""Lesson 5.25: a small vision transformer against a CNN. Only --check has been run (25 December 2026).

    python code/vit_lab.py --check            # hand sums and two proofs, no data, no training
    python code/vit_lab.py --corners          # the two-corner task, data drawn by the script
    python code/vit_lab.py --quick            # Fashion-MNIST, one small size, one seed
    python code/vit_lab.py                    # Fashion-MNIST at 1,000, 10,000 and all images

Needs torch and numpy, and torchvision for Fashion-MNIST (downloaded once to data/).
"""
import argparse
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from cnn_lab import SmallCNN
from residual_lab import SmallResNet
from training_lab import fashion_loaders, fit, pick_device, set_seed


# ---------- the parts ----------

def cut_patches(images, patch):
    """(B, C, H, W) -> (B, number of patches, C * patch * patch), row by row."""
    b, c, h, w = images.shape
    x = images.reshape(b, c, h // patch, patch, w // patch, patch)
    return x.permute(0, 2, 4, 1, 3, 5).reshape(b, -1, c * patch * patch)


def attention(query, key, value):
    """One attention head. Shapes (..., tokens, size). Returns output and weights."""
    scores = query @ key.transpose(-2, -1) / math.sqrt(key.shape[-1])
    weights = scores.softmax(dim=-1)
    return weights @ value, weights


class Block(nn.Module):
    """Tokens exchange information (attention), then each token thinks alone (MLP)."""

    def __init__(self, dim, heads, mlp_ratio=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, mlp_ratio * dim), nn.GELU(),
                                 nn.Linear(mlp_ratio * dim, dim))

    def forward(self, x):
        y = self.norm1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    """(B, C, image_size, image_size) -> (B, num_classes)."""

    def __init__(self, image_size=28, patch=4, in_channels=1, num_classes=10,
                 dim=64, depth=4, heads=4, positions=True):
        super().__init__()
        if image_size % patch:
            raise ValueError(f"image_size {image_size} is not divisible by patch {patch}")
        n_tokens = (image_size // patch) ** 2
        self.embed = nn.Conv2d(in_channels, dim, kernel_size=patch, stride=patch)
        self.positions = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02) if positions else None
        self.blocks = nn.Sequential(*[Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, images):
        x = self.embed(images).flatten(2).transpose(1, 2)   # (B, tokens, dim)
        if self.positions is not None:
            x = x + self.positions
        x = self.norm(self.blocks(x))
        return self.head(x.mean(dim=1))


def resize_positions(positions, new_side):
    """Stretch (1, side * side, dim) learned positions to a new grid."""
    _, n, dim = positions.shape
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError(f"{n} positions do not form a square grid")
    grid = positions.reshape(1, side, side, dim).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=(new_side, new_side), mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(1, new_side * new_side, dim)


# ---------- the two-corner task ----------

def corner_data(n_backgrounds, seed):
    """Marks in the top-left and bottom-right corner. Label 1 if they are equally bright.

    Every noisy background appears four times, once with each pair of marks.
    """
    generator = torch.Generator().manual_seed(seed)
    noise = 0.2 * torch.rand(n_backgrounds, 1, 28, 28, generator=generator)
    images, labels = [], []
    for first in (0.5, 1.0):
        for second in (0.5, 1.0):
            x = noise.clone()
            x[:, :, :4, :4] = first
            x[:, :, -4:, -4:] = second
            images.append(x)
            labels.append(torch.full((n_backgrounds,), int(first == second)))
    return torch.cat(images), torch.cat(labels)


# ---------- training and scoring ----------

def warmup_cosine(optimizer, total_steps, warmup_share=0.05):
    """Climb in a straight line, then fall along half a cosine. One step per batch."""
    warmup = max(1, int(total_steps * warmup_share))

    def factor(step):
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train_one(build, train, val, lr, epochs, seed, device):
    set_seed(seed)
    if train.generator is not None:
        train.generator.manual_seed(seed)                   # own batch order for each seed
    model = build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    scheduler = warmup_cosine(optimizer, epochs * len(train))
    history = fit(model, train, val, nn.CrossEntropyLoss(), optimizer, epochs, device,
                  scheduler=scheduler, clip=1.0)
    return model, history


@torch.no_grad()
def hits(model, loader, device):
    """1 for each image that is classified correctly, 0 for the others."""
    model.to(device).eval()
    return np.concatenate([(model(x.to(device)).argmax(1).cpu() == y).numpy()
                           for x, y in loader]).astype(float)


def bootstrap_mean(values, n_rounds=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = [values[rng.integers(0, len(values), len(values))].mean() for _ in range(n_rounds)]
    return np.percentile(means, [2.5, 97.5])


def tune_and_train(build, train, val, rates, epochs, seeds, device):
    """Choose the rate by validation loss with one spare seed, then train the real seeds."""
    trials = {lr: min(train_one(build, train, val, lr, epochs, 100, device)[1]["val_loss"])
              for lr in rates}
    lr = min(trials, key=trials.get)
    runs = [train_one(build, train, val, lr, epochs, seed, device) for seed in seeds]
    return lr, runs


# ---------- labs ----------

def corner_lab(device):
    def loader(n, seed, shuffle=False):
        return DataLoader(TensorDataset(*corner_data(n, seed)), batch_size=64, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(0) if shuffle else None)

    train, val, test = loader(500, 1, shuffle=True), loader(250, 2), loader(250, 3)
    models = {
        "SmallCNN": lambda: SmallCNN(num_classes=2),
        "SmallResNet": lambda: SmallResNet(num_classes=2, width=16),
        "ViT": lambda: ViT(num_classes=2),
        "ViT, 1 block": lambda: ViT(num_classes=2, depth=1),
    }
    for name, build in models.items():
        lr, runs = tune_and_train(build, train, val, (3e-4, 1e-3, 3e-3), 20, (0, 1, 2), device)
        scores = [round(hits(model, test, device).mean(), 3) for model, _ in runs]
        print(f"{name:14s} rate {lr}  test accuracy per seed {scores}")


def fashion_lab(device, quick=False):
    # (training images, epochs). Small sets get more epochs, the same for every model.
    plan, rates, seeds = [(1000, 60), (10_000, 30), (None, 12)], (3e-4, 1e-3, 3e-3), (0, 1, 2)
    if quick:
        plan, rates, seeds = [(1000, 3)], (1e-3,), (0,)
    models = {
        "CNN": lambda: SmallResNet(width=16),
        "ViT": lambda: ViT(),
        "ViT no positions": lambda: ViT(positions=False),
    }
    for name, build in models.items():
        print(name, "weights:", sum(p.numel() for p in build().parameters()))
    for limit, epochs in plan:
        train, val, test = fashion_loaders(limit=limit)
        print(f"\n{len(train.dataset)} training images, {epochs} epochs")
        right = {}
        for name, build in models.items():
            lr, runs = tune_and_train(build, train, val, rates, epochs, seeds, device)
            rows = [hits(model, test, device) for model, _ in runs]
            right[name] = np.mean(rows, axis=0)
            train_loss = [round(h["train_loss"][h["best_epoch"]], 3) for _, h in runs]
            print(f"{name:17s} rate {lr}  test accuracy per seed "
                  f"{[round(row.mean(), 4) for row in rows]}  train loss {train_loss}")
        for other in ("CNN", "ViT no positions"):
            gain = right["ViT"] - right[other]
            low, high = bootstrap_mean(gain)
            print(f"ViT minus {other}: {gain.mean():+.4f} ({low:+.4f} to {high:+.4f})")


@torch.no_grad()
def check():
    """The hand sums and the two proofs of the lesson, as assertions."""
    query = torch.tensor([[1.0, 0.0]])
    key = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    value = torch.tensor([[10.0, 0.0], [0.0, 10.0], [5.0, 5.0]])
    out, weights = attention(query, key, value)
    assert torch.allclose(weights, torch.tensor([[0.401, 0.198, 0.401]]), atol=1e-3)
    assert torch.allclose(out, torch.tensor([[6.017, 3.983]]), atol=1e-3)

    # A strided convolution is "cut into patches, then one shared linear layer".
    set_seed(0)
    images = torch.rand(2, 3, 32, 32)
    conv = nn.Conv2d(3, 8, 4, stride=4)
    by_hand = cut_patches(images, 4) @ conv.weight.flatten(1).T + conv.bias
    assert by_hand.shape == (2, 64, 8)
    assert torch.allclose(conv(images).flatten(2).transpose(1, 2), by_hand, atol=1e-5)

    # Without positions, shuffling the patches changes nothing. With positions it does.
    images = torch.rand(2, 1, 28, 28)
    order = torch.randperm(49)
    shuffled = cut_patches(images, 4)[:, order]
    shuffled = shuffled.reshape(2, 7, 7, 4, 4).permute(0, 1, 3, 2, 4).reshape(2, 1, 28, 28)
    for positions in (False, True):
        model = ViT(positions=positions).eval()
        same = torch.allclose(model(images), model(shuffled), atol=1e-4)
        assert same == (not positions)

    # The two-corner proof: for SmallCNN the four outputs of one background are tied.
    images, _ = corner_data(5, seed=0)
    dim_dim, dim_bright, bright_dim, bright_bright = SmallCNN(num_classes=2)(images).chunk(4)
    assert torch.allclose(dim_dim + bright_bright, dim_bright + bright_dim, atol=1e-5)

    assert resize_positions(torch.rand(1, 49, 64), 14).shape == (1, 196, 64)
    print("all checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="hand sums and proofs only")
    parser.add_argument("--corners", action="store_true", help="the two-corner task")
    parser.add_argument("--quick", action="store_true", help="one small size, one seed")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.corners:
        corner_lab(pick_device())
    else:
        fashion_lab(pick_device(), args.quick)
