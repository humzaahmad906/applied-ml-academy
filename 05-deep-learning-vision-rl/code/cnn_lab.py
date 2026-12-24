"""A small CNN against an MLP. The full lab has not been run yet.

Run: python code/cnn_lab.py            (downloads Fashion-MNIST once)
     python code/cnn_lab.py --quick    (one small training set, two epochs, one seed)

Importing this file needs only torch and numpy, and downloads nothing.
"""
import argparse

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ---------- 1. The model ----------
class SmallCNN(nn.Module):
    """(B, C, H, W) -> (B, num_classes)."""

    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x):
        maps = self.features(x)                         # (B, 64, H/4, W/4)
        return self.head(maps.mean(dim=(2, 3)))         # average each map, then vote


def mlp(hidden):
    return nn.Sequential(nn.Flatten(), nn.Linear(784, hidden), nn.ReLU(),
                         nn.Linear(hidden, 10))


# ---------- 2. Two calculators ----------
def count_parameters(model):
    return sum(p.numel() for p in model.parameters())


def receptive_field(layers):
    """layers: (kernel, stride) pairs, first layer first. Returns (field, jump) after each."""
    field, jump, rows = 1, 1, []
    for kernel, stride in layers:
        field += (kernel - 1) * jump                    # reach grows by the old jump
        jump *= stride                                  # then neighbours move apart
        rows.append((field, jump))
    return rows


def measured_field(model, size=64):
    """Which input pixels can change one cell in the middle of the output map?"""
    x = torch.rand(1, 1, size, size, requires_grad=True)
    maps = model(x)
    middle = maps.shape[-1] // 2
    maps[0, :, middle, middle].sum().backward()
    rows = x.grad[0, 0].abs().sum(dim=1).nonzero()
    return int(rows.max() - rows.min()) + 1


# ---------- 3. Scoring ----------
def shift_right(images, pixels):
    """Move the picture right. Zeros come in on the left, the right edge is lost."""
    if pixels == 0:
        return images
    return F.pad(images, (pixels, 0))[..., :-pixels]


@torch.no_grad()
def correct_per_image(model, loader, device, shift=0):
    """1.0 for each image the model gets right, else 0.0, in loader order."""
    model.eval()
    parts = []
    for images, labels in loader:
        guesses = model(shift_right(images, shift).to(device)).argmax(1).cpu()
        parts.append((guesses == labels).float())
    return torch.cat(parts).numpy()


def paired_range(a, b, rounds=2000, seed=0):
    """Mean of a - b over the same images, with a 95% bootstrap range."""
    rng = np.random.default_rng(seed)
    gap = a - b
    means = [gap[rng.integers(0, len(gap), len(gap))].mean() for _ in range(rounds)]
    low, high = np.percentile(means, [2.5, 97.5])
    return float(gap.mean()), float(low), float(high)


# ---------- 4. The lab ----------
MODELS = {"cnn": SmallCNN, "mlp-24": lambda: mlp(24), "mlp-128": lambda: mlp(128)}
RATES = (3e-4, 1e-3, 3e-3)
EPOCHS = {1000: 60, 5000: 30, 55000: 10}                # small sets need more passes
SHIFTS = (0, 1, 2, 3, 4)


def train_once(name, size, rate, seed, epochs, device):
    from training_lab import fashion_loaders, fit, set_seed
    set_seed(seed)
    train, val, test = fashion_loaders(seed=0, limit=size)   # same images for every arm
    train.generator.manual_seed(seed)                   # same split, own batch order per seed
    model = MODELS[name]()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    history = fit(model, train, val, nn.CrossEntropyLoss(), optimizer, epochs, device)
    return model, history, test


def main():
    from training_lab import pick_device
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    device = pick_device()
    sizes = (1000,) if args.quick else tuple(EPOCHS)
    seeds = (1,) if args.quick else (1, 2, 3)

    for name, make in MODELS.items():
        print(name, "parameters:", count_parameters(make()))
    print("field, jump:", receptive_field([(3, 1), (2, 2), (3, 1), (2, 2)]))

    for size in sizes:
        epochs = 2 if args.quick else EPOCHS[size]
        right = {}                                      # (name, shift) -> (seeds, images)
        for name in MODELS:
            # Choose the rate on validation loss, with a seed that is not reported.
            losses = {rate: min(train_once(name, size, rate, 0, epochs, device)[1]["val_loss"])
                      for rate in RATES}
            rate = min(losses, key=losses.get)
            for seed in seeds:
                model, history, test = train_once(name, size, rate, seed, epochs, device)
                print(f"{size} images, {name}, rate {rate}, seed {seed}, "
                      f"best epoch {history['best_epoch'] + 1} of {epochs}")
                for shift in SHIFTS:
                    right.setdefault((name, shift), []).append(
                        correct_per_image(model, test, device, shift))
        for shift in SHIFTS:
            scores = {name: np.stack(right[name, shift]) for name in MODELS}
            for name, rows in scores.items():
                print(f"  shift {shift} {name:8s} accuracy per seed:", rows.mean(1).round(4))
            for rival in ("mlp-24", "mlp-128"):
                gap = paired_range(scores["cnn"].mean(0), scores[rival].mean(0))
                print(f"  shift {shift} cnn minus {rival}: %.4f [%.4f, %.4f]" % gap)


if __name__ == "__main__":
    main()
