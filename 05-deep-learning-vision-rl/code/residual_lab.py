"""Plain and residual networks at three depths. The full lab has not been run yet.

Run: python code/residual_lab.py            (downloads Fashion-MNIST once; 30 training runs)
     python code/residual_lab.py --quick    (two depths, one rate, one seed, two epochs)

Importing this file needs only torch and numpy, and downloads nothing.
"""
import argparse
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from cnn_lab import correct_per_image, count_parameters, paired_range


# ---------- 1. The block ----------
class Block(nn.Module):
    """Two 3x3 convolutions. With residual=True the input is added to the result."""

    def __init__(self, c_in, c_out, stride, residual):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(c_out)
        self.stride, self.extra, self.residual = stride, c_out - c_in, residual

    def shortcut(self, x):
        """Match the new size without weights: skip pixels, add channels of zeros."""
        x = x[:, :, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, 0, self.extra))

    def forward(self, x):
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.residual:
            skip = self.shortcut(x)
            assert skip.shape == out.shape, (skip.shape, out.shape)
            out = out + skip
        return F.relu(out)


# ---------- 2. The network ----------
class SmallResNet(nn.Module):
    """(B, C, H, W) -> (B, num_classes). Depth is 2 * sum(blocks) + 2."""

    def __init__(self, in_channels=1, num_classes=10, width=32, blocks=(2, 2, 2),
                 residual=True):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU())
        layers, c_in = [], width
        for stage, count in enumerate(blocks):
            c_out = width * 2 ** stage
            for i in range(count):
                stride = 2 if stage > 0 and i == 0 else 1   # halve once per new stage
                layers.append(Block(c_in, c_out, stride, residual))
                c_in = c_out
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(c_in, num_classes)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        maps = self.blocks(self.stem(x))
        return self.head(maps.mean(dim=(2, 3)))


# ---------- 3. What reaches each block ----------
def gradient_sizes(model, images, labels):
    """Gradient norm of the first convolution in every block, for one batch."""
    model.train()
    model.zero_grad()
    F.cross_entropy(model(images), labels).backward()
    sizes = [block.conv1.weight.grad.norm().item() for block in model.blocks]
    model.zero_grad()
    return sizes


# ---------- 4. The lab ----------
DEPTHS = {8: (1, 1, 1), 20: (3, 3, 3), 44: (7, 7, 7)}
RATES = (0.03, 0.1)


def train_once(depth, residual, rate, seed, epochs, device):
    from training_lab import fashion_loaders, fit, set_seed
    set_seed(seed)
    train, val, test = fashion_loaders(seed=0, limit=10_000)
    train.generator.manual_seed(seed)                   # same split, own batch order per seed
    model = SmallResNet(width=16, blocks=DEPTHS[depth], residual=residual).to(device)
    images, labels = next(iter(train))
    start = gradient_sizes(model, images.to(device), labels.to(device))
    optimizer = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9, weight_decay=1e-4)
    steps, warm = epochs * len(train), len(train)       # one epoch of warm-up, then cosine
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(
        (s + 1) / warm, 0.5 * (1 + math.cos(math.pi * max(0, s - warm) / max(1, steps - warm)))))
    history = fit(model, train, val, nn.CrossEntropyLoss(), optimizer, epochs, device,
                  scheduler=scheduler)
    return model, history, test, start


def main():
    from training_lab import pick_device
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    device = pick_device()
    depths = (8, 20) if args.quick else tuple(DEPTHS)
    rates = RATES[:1] if args.quick else RATES
    seeds = (1,) if args.quick else (1, 2, 3)
    epochs = 2 if args.quick else 20

    right = {}
    for depth in depths:
        for residual in (False, True):
            name = f"{'residual' if residual else 'plain'}-{depth}"
            print(name, "parameters:", count_parameters(
                SmallResNet(width=16, blocks=DEPTHS[depth], residual=residual)))
            # The question is how well each can be trained, so choose on training loss.
            losses = {rate: train_once(depth, residual, rate, 0, epochs, device)[1]
                      ["train_loss"][-1] for rate in rates}
            # A run that blew up ends in NaN. Count it as infinitely bad.
            rate = min(losses, key=lambda r: np.nan_to_num(losses[r], nan=np.inf))
            for seed in seeds:
                model, history, test, start = train_once(
                    depth, residual, rate, seed, epochs, device)
                right.setdefault(name, []).append(correct_per_image(model, test, device))
                print(f"  rate {rate} seed {seed}: last training loss "
                      f"{history['train_loss'][-1]:.4f}, lowest validation loss "
                      f"{min(history['val_loss']):.4f}, test accuracy {right[name][-1].mean():.4f}")
                print("  gradient at the start, first and last block:",
                      f"{start[0]:.2e} {start[-1]:.2e}")
    for depth in depths:
        a, b = (np.stack(right[f"{kind}-{depth}"]).mean(0) for kind in ("residual", "plain"))
        print(f"depth {depth}, residual minus plain, test: %.4f [%.4f, %.4f]" % paired_range(a, b))


if __name__ == "__main__":
    main()
