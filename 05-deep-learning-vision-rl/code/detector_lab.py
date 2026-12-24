"""Lab for lesson 5.23. No model has been trained with this script yet.

A one-stage detector on pictures of shapes that the script draws itself.

    python code/detector_lab.py --ceiling          what a perfect network could score
    python code/detector_lab.py                    plain against focal loss
    python code/detector_lab.py --small            the same with smaller shapes
    python code/detector_lab.py --photo dog.jpg    a pretrained detector on your photo
    python code/detector_lab.py --photo dog.jpg --words "a photo of a dog"    the same, with classes given as text

Importing this file runs nothing. --photo downloads weights the first time. --words also needs transformers.
"""
import argparse
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from boxes_lab import collect, mean_ap, nms
from training_lab import fit, pick_device, set_seed

IMAGE, STRIDE = 64, 8
GRID = IMAGE // STRIDE
CLASSES = ("box", "ellipse", "triangle")
C = len(CLASSES)


# ---------------------------------------------------------------- pictures

def shape_mask(kind, x, y, w, h):
    """Which pixels of the picture lie inside the shape. Pixel centres are at +0.5."""
    rows, cols = np.mgrid[0:IMAGE, 0:IMAGE] + 0.5
    across, down = (cols - x) / w, (rows - y) / h             # 0 to 1 inside the box
    inside = (across > 0) & (across < 1) & (down > 0) & (down < 1)
    if kind == 1:
        inside &= (2 * across - 1) ** 2 + (2 * down - 1) ** 2 < 1
    elif kind == 2:
        inside &= np.abs(2 * across - 1) < down               # tip at the top
    return inside


def new_colour(rng, used):
    """A random colour that is not close to one already in the picture."""
    while True:
        colour = rng.random(3)
        if all(np.abs(colour - u).max() > 0.35 for u in used):
            return colour


def draw_pictures(n, seed, smallest=10, largest=28):
    """n pictures (n, 3, 64, 64) from 0 to 1, and a list of dicts with boxes and labels.

    Largest shape first, so a small one can lie on a large one. No shape may cover more
    than 40% of the box of an earlier one. Two centres in one grid cell are allowed.
    """
    rng = np.random.default_rng(seed)
    images = np.empty((n, 3, IMAGE, IMAGE), dtype=np.float32)
    truths = []
    for i in range(n):
        colours = [rng.random(3)]
        picture = np.ones((3, IMAGE, IMAGE)) * colours[0][:, None, None]
        sizes = rng.integers(smallest, largest + 1, size=(rng.integers(1, 4), 2))
        boxes, labels = [], []
        for w, h in sorted(sizes.tolist(), key=lambda s: -s[0] * s[1]):
            x, y = rng.integers(0, IMAGE - w + 1), rng.integers(0, IMAGE - h + 1)
            covered = [max(0, min(x + w, b[2]) - max(x, b[0])) * max(0, min(y + h, b[3]) - max(y, b[1]))
                       / ((b[2] - b[0]) * (b[3] - b[1])) for b in boxes]
            if any(c > 0.4 for c in covered):
                continue
            kind = int(rng.integers(C))
            colours.append(new_colour(rng, colours))
            picture[:, shape_mask(kind, x, y, w, h)] = colours[-1][:, None]
            boxes.append([x, y, x + w, y + h])
            labels.append(kind)
        images[i] = np.clip(picture + rng.normal(0, 0.05, picture.shape), 0, 1)
        truths.append({"boxes": torch.tensor(np.array(boxes), dtype=torch.float32),
                       "labels": torch.tensor(labels, dtype=torch.int64)})
    return torch.from_numpy(images), truths


# ---------------------------------------------------------------- boxes to grid and back

def encode(truth):
    """One picture's boxes as a target grid (C + 5, GRID, GRID).

    Channels: C class marks, then dx, dy, log(w / stride), log(h / stride), then 1 where
    a cell owns an object. A cell can own one object: the smallest wins.
    """
    target = torch.zeros(C + 5, GRID, GRID)
    boxes, labels = truth["boxes"], truth["labels"]
    size = boxes[:, 2:] - boxes[:, :2]
    centre = (boxes[:, :2] + boxes[:, 2:]) / 2 / STRIDE        # in cells, not pixels
    for i in size.prod(dim=1).argsort(descending=True):        # smallest last, so it stays
        col, row = centre[i].floor().long().clamp(max=GRID - 1).tolist()
        target[:, row, col] = 0.0
        target[labels[i], row, col] = 1.0
        target[C:C + 2, row, col] = centre[i] - torch.tensor([col, row])
        target[C + 2:C + 4, row, col] = (size[i] / STRIDE).log()
        target[C + 4, row, col] = 1.0
    return target


def grid_to_boxes(values):
    """(B, 4, GRID, GRID) of dx, dy, log w, log h to boxes in pixels (B, GRID, GRID, 4)."""
    rows, cols = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    corner = torch.stack([cols, rows]).to(values)
    centre = (corner + values[:, :2]) * STRIDE
    size = values[:, 2:].clamp(max=4).exp() * STRIDE           # the clamp stops exp overflow
    return torch.cat([centre - size / 2, centre + size / 2], dim=1).permute(0, 2, 3, 1)


@torch.no_grad()
def decode(outputs, score_threshold=0.01, iou_threshold=0.5, most=100):
    """Network output (B, C + 4, GRID, GRID) to one dict per picture: boxes, scores, labels."""
    outputs = outputs.float().cpu()
    scores = outputs[:, :C].sigmoid()
    boxes = grid_to_boxes(outputs[:, C:]).clamp(0, IMAGE)
    found = []
    for s, b in zip(scores, boxes, strict=True):
        labels, rows, cols = (s > score_threshold).nonzero(as_tuple=True)
        one = {"boxes": b[rows, cols], "scores": s[labels, rows, cols], "labels": labels}
        keep = []
        for c in range(C):
            mine = (labels == c).nonzero()[:, 0]
            keep.append(mine[nms(one["boxes"][mine], one["scores"][mine], iou_threshold)])
        keep = torch.cat(keep)
        keep = keep[one["scores"][keep].argsort(descending=True, stable=True)][:most]
        found.append({k: v[keep] for k, v in one.items()})
    return found


# ---------------------------------------------------------------- network and loss

class GridDetector(nn.Module):
    """(B, 3, 64, 64) to (B, C + 4, 8, 8)."""

    def __init__(self, width=32, prior=0.01):
        super().__init__()
        layers, channels = [], 3
        for out, pool in ((width, True), (2 * width, True), (4 * width, True), (4 * width, False)):
            for _ in range(2):
                layers += [nn.Conv2d(channels, out, 3, padding=1, bias=False),
                           nn.BatchNorm2d(out), nn.ReLU()]
                channels = out
            if pool:
                layers.append(nn.MaxPool2d(2))
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv2d(channels, C + 4, 1)
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[:C] = -math.log((1 - prior) / prior)

    def forward(self, x):
        return self.head(self.body(x))


def focal_loss(logits, targets, gamma):
    """Per entry. gamma=0 is plain binary cross-entropy."""
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    wrong = torch.sigmoid(logits * (1 - 2 * targets))          # 1 - p_t
    return wrong ** gamma * loss


def detection_loss(gamma, box_weight=1.0):
    def loss_fn(outputs, targets):
        owned = targets[:, C + 4:]                             # (B, 1, GRID, GRID)
        n_objects = owned.sum().clamp(min=1)
        classes = focal_loss(outputs[:, :C], targets[:, :C], gamma).sum()
        boxes = ((outputs[:, C:] - targets[:, C:C + 4]).abs() * owned).sum()
        return (classes + box_weight * boxes) / n_objects
    return loss_fn


def class_right(outputs, targets):
    """Share of the owned cells whose highest class is the right one. Only for the log."""
    owned = targets[:, C + 4] == 1
    right = outputs[:, :C].argmax(dim=1) == targets[:, :C].argmax(dim=1)
    return float(right[owned].float().mean())


# ---------------------------------------------------------------- the experiment

def make_split(n, seed, sizes):
    images, truths = draw_pictures(n, seed, *sizes)
    return images, truths, torch.stack([encode(t) for t in truths])


def train_one(train, val, gamma, lr, seed, epochs, device):
    set_seed(seed)
    train_loader = DataLoader(TensorDataset(train[0], train[2]), batch_size=64, shuffle=True)
    val_loader = DataLoader(TensorDataset(val[0], val[2]), batch_size=256)
    model = GridDetector()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    fit(model, train_loader, val_loader, detection_loss(gamma), optimizer, epochs, device,
        score_fn=class_right)
    return model


@torch.no_grad()
def predict(model, images, device):
    model.eval()
    return decode(torch.cat([model(part.to(device)).cpu() for part in images.split(256)]))


def average_box(train_truths, n_images):
    """Baseline that never looks: one mean box per class, scored by how common the class is."""
    boxes = torch.cat([t["boxes"] for t in train_truths])
    labels = torch.cat([t["labels"] for t in train_truths])
    one = {"boxes": torch.stack([boxes[labels == c].mean(dim=0) for c in range(C)]),
           "scores": torch.bincount(labels, minlength=C) / len(labels),
           "labels": torch.arange(C)}
    return [one] * n_images


def perfect_outputs(targets):
    """What a network would give if it copied its targets exactly."""
    return torch.cat([(2 * targets[:, :C] - 1) * 20, targets[:, C:C + 4]], dim=1)


def show(name, records):
    table = mean_ap(records)
    per_class = "  ".join(f"{n} {v:.3f}" for n, v in zip(CLASSES, np.nanmean(table, axis=1), strict=True))
    print(f"{name:14s} AP50 {np.nanmean(table[:, 0]):.3f}  AP50-95 {np.nanmean(table):.3f}  ({per_class})")


def paired_range(runs_a, runs_b, draws=500, seed=0):
    """95% range of the gain of b over a in AP50-95. Same pictures drawn for every run."""
    rng = np.random.default_rng(seed)
    n = len(runs_a[0])
    gains = []
    for _ in range(draws):
        picks = rng.integers(0, n, size=n)
        a, b = (np.mean([np.nanmean(mean_ap(r, picks)) for r in runs]) for runs in (runs_a, runs_b))
        gains.append(b - a)
    return np.percentile(gains, [2.5, 97.5])


def ceiling(test):
    n_objects = sum(len(t["labels"]) for t in test[1])
    print(f"objects: {n_objects}   lost to a shared cell: {n_objects - int(test[2][:, C + 4].sum())}")
    show("perfect", collect(decode(perfect_outputs(test[2])), test[1], C))


def experiment(sizes, epochs):
    device = pick_device()
    train, val, test = (make_split(n, seed, sizes) for n, seed in ((4000, 1), (500, 2), (1000, 3)))
    ceiling(test)
    show("average box", collect(average_box(train[1], len(test[1])), test[1], C))
    runs = {}
    for name, gamma in (("plain", 0.0), ("focal", 2.0)):
        val_ap = {}
        for lr in (3e-4, 1e-3, 3e-3):                          # the same three tries for both
            model = train_one(train, val, gamma, lr, 0, epochs, device)
            val_ap[lr] = np.nanmean(mean_ap(collect(predict(model, val[0], device), val[1], C)))
        best = max(val_ap, key=val_ap.get)
        print(f"{name}: validation AP50-95 per rate {val_ap}, using {best}")
        runs[name] = []
        for seed in (1, 2, 3):
            model = train_one(train, val, gamma, best, seed, epochs, device)
            runs[name].append(collect(predict(model, test[0], device), test[1], C))
            show(f"{name} seed {seed}", runs[name][-1])
    low, high = paired_range(runs["plain"], runs["focal"])
    print(f"focal minus plain, AP50-95, 95% range over test pictures: {low:+.3f} to {high:+.3f}")


def pretrained(path, score_threshold=0.5):
    from torchvision.io import ImageReadMode, decode_image, write_png
    from torchvision.models.detection import FCOS_ResNet50_FPN_Weights, fcos_resnet50_fpn
    from torchvision.utils import draw_bounding_boxes
    weights = FCOS_ResNet50_FPN_Weights.DEFAULT
    model = fcos_resnet50_fpn(weights=weights).eval()
    image = decode_image(path, mode=ImageReadMode.RGB)
    with torch.no_grad():
        found = model([weights.transforms()(image)])[0]        # a list in, a list out
    keep = found["scores"] >= score_threshold
    names = [f"{weights.meta['categories'][i]} {s:.2f}"
             for i, s in zip(found["labels"][keep].tolist(), found["scores"][keep].tolist(), strict=True)]
    write_png(draw_bounding_boxes(image, found["boxes"][keep], labels=names, width=3), "detections.png")
    print("\n".join(names) or "nothing above the threshold")


def find_words(path, words, score_threshold=0.1):
    """Open-vocabulary detection: the classes are the given texts."""
    try:
        from transformers import pipeline
    except ImportError:
        raise SystemExit("--words needs the package transformers")
    from PIL import Image, ImageDraw
    detector = pipeline("zero-shot-object-detection", model="google/owlv2-base-patch16-ensemble")
    image = Image.open(path).convert("RGB")
    found = detector(image, candidate_labels=words, threshold=score_threshold)
    draw = ImageDraw.Draw(image)
    for item in found:
        corner = item["box"]["xmin"], item["box"]["ymin"]
        name = f"{item['label']} {item['score']:.2f}"
        draw.rectangle((*corner, item["box"]["xmax"], item["box"]["ymax"]), outline="red", width=3)
        draw.text(corner, name, fill="red")
        print(name)
    if not found:
        print("nothing above the threshold")
    image.save("detections.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ceiling", action="store_true")
    parser.add_argument("--small", action="store_true", help="shapes of 6 to 12 pixels")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--photo")
    parser.add_argument("--words", nargs="+", help="with --photo: look for these texts")
    args = parser.parse_args()
    sizes = (6, 12) if args.small else (10, 28)
    if args.words and not args.photo:
        parser.error("--words needs --photo")
    if args.words:
        find_words(args.photo, args.words)
    elif args.photo:
        pretrained(args.photo)
    elif args.ceiling:
        ceiling(make_split(1000, 3, sizes))
    else:
        experiment(sizes, args.epochs)
