"""Not run yet. Lesson 5.10: scratch, frozen or fine-tuned ResNet-18 on 37 pet breeds.

    python code/transfer_lab.py --check     # parameter counts, frozen layers, the weights' own transforms
    python code/transfer_lab.py --quick     # a few steps, to see that everything is connected
    python code/transfer_lab.py             # the whole lab
    python code/transfer_lab.py --picture 12   # a picture that channel 12 likes, next to one from random weights

Needs: torch, torchvision, numpy, pillow. The first run downloads the Oxford-IIIT Pet photos
(about 800 MB) to data/ and the ResNet-18 weights to the PyTorch cache.
Importing this file downloads nothing. picture_for_channel was tried with random weights and a few steps only.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import v2

from training_lab import fit, pick_device, set_seed

WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
N_BREEDS = 37
MODES = ("scratch", "frozen", "tuned")
RATES = {"scratch": (3e-4, 1e-3, 3e-3), "frozen": (1e-3, 3e-3, 1e-2), "tuned": (3e-4, 1e-3, 3e-3)}
BACKBONE_FACTOR = 0.1                                   # tuned: the backbone learns ten times slower than the head


# ---------- 1. Data ----------
def pet_items(root="data", split="trainval"):
    """Photo names and breed numbers (0 to 36) of one official split. Downloads once."""
    from torchvision.datasets import OxfordIIITPet

    OxfordIIITPet(root, split=split, download=True)
    text = (Path(root) / "oxford-iiit-pet" / "annotations" / f"{split}.txt").read_text()
    rows = [line.split() for line in text.splitlines() if line.strip()]
    return [row[0] for row in rows], np.array([int(row[1]) - 1 for row in rows])


def breed_split(labels, val_per_breed=20, seed=0):
    """Lists of train and validation positions, one list per breed, in a fixed random order."""
    rng = np.random.default_rng(seed)
    train, val = [], []
    for breed in range(N_BREEDS):
        mine = rng.permutation(np.flatnonzero(labels == breed))
        val.append(mine[:val_per_breed])
        train.append(mine[val_per_breed:])
    return train, val


def take(per_breed, count=None):
    """The first `count` photos of every breed. A larger count contains the smaller ones."""
    return np.concatenate([mine[:count] for mine in per_breed])


def photo_transform(train, size=224):
    """PIL image -> (3, size, size) float32 from 0 to 1. The model does the normalisation."""
    if train:
        steps = [v2.RandomResizedCrop(size, scale=(0.5, 1.0)), v2.RandomHorizontalFlip(),
                 v2.ColorJitter(brightness=0.2, contrast=0.2)]
    else:
        steps = [v2.Resize(round(size * 256 / 224)), v2.CenterCrop(size)]
    return v2.Compose([*steps, v2.PILToTensor(), v2.ToDtype(torch.float32, scale=True)])


class BreedPhotos(Dataset):
    def __init__(self, names, labels, train, root="data", size=224):
        self.names, self.labels = list(names), [int(x) for x in labels]
        self.folder = Path(root) / "oxford-iiit-pet" / "images"
        self.transform = photo_transform(train, size)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        photo = Image.open(self.folder / f"{self.names[i]}.jpg").convert("RGB")
        return self.transform(photo), self.labels[i]


def step_loader(data, batch_size, steps, seed):
    """A loader whose 'epoch' is always `steps` batches, however small the data set is."""
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(data, replacement=True, num_samples=batch_size * steps, generator=generator)
    return DataLoader(data, batch_size=batch_size, sampler=sampler, num_workers=4, generator=generator)


# ---------- 2. Model ----------
class BreedNet(nn.Module):
    """ResNet-18 with a new last layer. Input: (B, 3, H, W) from 0 to 1. Output: (B, num_classes)."""

    def __init__(self, mode="tuned", num_classes=N_BREEDS):
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        net = resnet18(weights=None if mode == "scratch" else WEIGHTS)
        self.mode = mode
        self.backbone = nn.Sequential(*list(net.children())[:-2])       # drops the pooling and the old head
        self.head = nn.Linear(net.fc.in_features, num_classes)
        own = WEIGHTS.transforms()                                      # holds the mean and spread used in training
        self.register_buffer("mean", torch.tensor(own.mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(own.std).view(1, 3, 1, 1))
        if mode == "frozen":
            self.backbone.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.mode == "frozen":
            self.backbone.eval()                                        # BatchNorm must not move either
        return self

    def features(self, images):
        return self.backbone((images - self.mean) / self.std)           # (B, 512, H/32, W/32)

    def classify(self, maps):
        return self.head(maps.mean(dim=(2, 3)))

    def forward(self, images):
        return self.classify(self.features(images))


def parameter_groups(model, lr):
    """What the optimiser may change, and how fast."""
    head = {"params": list(model.head.parameters()), "lr": lr}
    if model.mode == "frozen":
        return [head]
    factor = BACKBONE_FACTOR if model.mode == "tuned" else 1.0
    return [{"params": list(model.backbone.parameters()), "lr": lr * factor}, head]


# ---------- 3. Train and score ----------
def train_one(mode, lr, seed, data, val_loader, args, device):
    set_seed(seed)
    loader = step_loader(data, args.batch_size, args.steps, seed)
    model = BreedNet(mode).to(device)
    optimizer = torch.optim.AdamW(parameter_groups(model, lr), weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.rounds * args.steps)
    history = fit(model, loader, val_loader, nn.CrossEntropyLoss(), optimizer, args.rounds, device,
                  scheduler=schedule)
    return model, min(history["val_loss"])


@torch.no_grad()
def hits(model, loader, device):
    """1 for every photo the model gets right, 0 for the others."""
    model.eval()
    return np.concatenate([(model(x.to(device)).argmax(1).cpu() == y).numpy() for x, y in loader]).astype(float)


def mean_range(values):
    """Mean of one number per photo, with its 95% range (lesson 7.5)."""
    values = np.asarray(values, dtype=float)
    half = 1.96 * values.std(ddof=1) / math.sqrt(len(values))
    return float(values.mean()), float(values.mean() - half), float(values.mean() + half)


# ---------- 4. Checks ----------
def check(root):
    model = BreedNet("frozen")
    print("backbone weights:", sum(p.numel() for p in model.backbone.parameters()))
    print("new head weights:", sum(p.numel() for p in model.head.parameters()))

    # a training step in frozen mode must leave the backbone alone, buffers included
    before = {k: v.clone() for k, v in model.backbone.state_dict().items()}
    model.train()
    optimizer = torch.optim.AdamW(parameter_groups(model, 0.01))
    nn.functional.cross_entropy(model(torch.rand(4, 3, 64, 64)), torch.arange(4)).backward()
    optimizer.step()
    assert all(torch.equal(before[k], v) for k, v in model.backbone.state_dict().items())
    print("frozen backbone did not move")

    # our transform plus the model's normalisation must equal the transform that belongs to the weights
    names, _ = pet_items(root)
    photo = Image.open(Path(root) / "oxford-iiit-pet" / "images" / f"{names[0]}.jpg").convert("RGB")
    ours = (photo_transform(train=False)(photo) - model.mean[0]) / model.std[0]
    print("largest difference from the weights' own transform:",
          (ours - WEIGHTS.transforms()(photo)).abs().max().item())


# ---------- 5. A picture that one channel likes ----------
def picture_for_channel(model, channel, blocks=7, steps=200, lr=0.02, size=224, seed=0):
    """Change a grey picture until one feature map is as active as possible. Returns (3, size, size), 0 to 1."""
    model.eval()
    part = model.backbone[:blocks]                                      # 7: up to the third of four block groups
    generator = torch.Generator().manual_seed(seed)
    image = (0.5 + 0.05 * torch.randn(1, 3, size, size, generator=generator)).clamp(0, 1).requires_grad_(True)
    optimizer = torch.optim.Adam([image], lr=lr)
    for _ in range(steps):
        shift = torch.randint(-8, 9, (2,), generator=generator).tolist()
        moved = image.roll(shift, dims=(2, 3))
        maps = part((moved - model.mean) / model.std)
        loss = -maps[0, channel].mean()
        image.grad, = torch.autograd.grad(loss, image)
        optimizer.step()
        with torch.no_grad():
            image.clamp_(0, 1)
    return image.detach()[0]


def save_pictures(channel):
    set_seed(0)
    pictures = [picture_for_channel(BreedNet(mode), channel) for mode in ("frozen", "scratch")]
    out = Path("runs") / f"channel_{channel}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    pixels = (torch.cat(pictures, dim=2).permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
    Image.fromarray(pixels).save(out)
    print("wrote", out, "(left: ImageNet weights, right: random weights)")


# ---------- 6. The lab ----------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--picture", type=int, metavar="CHANNEL", help="0 to 255")
    parser.add_argument("--root", default="data")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.check:
        return check(args.root)
    if args.picture is not None:
        return save_pictures(args.picture)
    args.steps, args.rounds = (5, 2) if args.quick else (100, 10)       # every run: steps x rounds updates
    seeds = [0] if args.quick else [0, 1, 2]
    sizes = [5] if args.quick else [5, 20, None]
    device = pick_device()
    print("device:", device)

    names, labels = pet_items(args.root)
    names = np.array(names)
    train_ids, val_ids = breed_split(labels, seed=0)
    val_ids = take(val_ids, 2 if args.quick else None)

    def plain_loader(names, labels):
        return DataLoader(BreedPhotos(names, labels, False, args.root), batch_size=64, num_workers=4)

    val_loader = plain_loader(names[val_ids], labels[val_ids])
    if args.quick:
        test_loader = val_loader                                        # the test photos stay closed
    else:
        test_names, test_labels = pet_items(args.root, "test")
        test_loader = plain_loader(test_names, test_labels)

    results, correct = {}, {}
    for size in sizes:
        ids = take(train_ids, size)
        data = BreedPhotos(names[ids], labels[ids], True, args.root)
        key = "all" if size is None else str(size)
        for mode in MODES:
            rates = RATES[mode][:1] if args.quick else RATES[mode]
            runs = {lr: train_one(mode, lr, seeds[0], data, val_loader, args, device) for lr in rates}
            best = min(runs, key=lambda lr: runs[lr][1])                # validation only
            print(f"{key} per breed, {mode}: validation loss", {lr: round(loss, 4) for lr, (_, loss) in runs.items()},
                  "chosen:", best)
            models = [runs[best][0]]
            models += [train_one(mode, best, seed, data, val_loader, args, device)[0] for seed in seeds[1:]]
            per_seed = np.array([hits(model, test_loader, device) for model in models])
            correct[key, mode] = per_seed
            results[f"{key} {mode}"] = {"lr": best, "per_seed": per_seed.mean(1).tolist(),
                                        "accuracy": mean_range(per_seed.mean(0))}

    for key in ("all" if s is None else str(s) for s in sizes):
        for a, b in (("scratch", "frozen"), ("frozen", "tuned")):
            gain = correct[key, b] - correct[key, a]
            results[f"{key} {b} minus {a}"] = {"per_seed": gain.mean(1).tolist(), "gain": mean_range(gain.mean(0))}
    for name, row in results.items():
        print(name, row)
    out = Path("runs") / ("transfer_quick.json" if args.quick else "transfer.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
