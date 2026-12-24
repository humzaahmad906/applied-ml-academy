"""Lesson 5.36: learn from pictures without labels, then test what was learned.

Tried on a CPU: --check, --collapse, and the pretraining, probe and fine-tuning
functions on a few small random pictures. The Fashion-MNIST lab (--quick and the
full lab) has not been run yet.

    python code/self_supervised_lab.py --check      # hand sums of the lesson, no training
    python code/self_supervised_lab.py --collapse   # four ways to train on drawn shapes
    python code/self_supervised_lab.py --quick      # Fashion-MNIST, a short trial
    python code/self_supervised_lab.py              # Fashion-MNIST, the full lab

Needs torch, numpy and scikit-learn, and torchvision for Fashion-MNIST
(downloaded once to data/).
"""
import argparse
import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from residual_lab import SmallResNet
from training_lab import fashion_loaders, fit, hits, paired_range, pick_device, set_seed


# ---------- losses and rules ----------

def nt_xent(z1, z2, tau=0.5):
    """SimCLR loss. z1[i] and z2[i] come from two views of picture i."""
    n = len(z1)
    z = F.normalize(torch.cat([z1, z2]), dim=1)            # 2n vectors of length 1
    scores = z @ z.T / tau                                 # every view against every view
    scores = scores.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    partner = (torch.arange(2 * n, device=z.device) + n) % (2 * n)
    return F.cross_entropy(scores, partner)


def pull(p, target):
    """2 - 2 cos: the squared distance between the two vectors at length 1."""
    return 2 - 2 * F.cosine_similarity(p, target, dim=1).mean()


@torch.no_grad()
def move_slowly(slow, fast, m):
    """slow = m * slow + (1 - m) * fast, for every weight."""
    for s, f in zip(slow.parameters(), fast.parameters()):
        s.mul_(m).add_(f, alpha=1 - m)
    for s, f in zip(slow.buffers(), fast.buffers()):
        s.copy_(f)                                         # BatchNorm statistics


def teacher_shares(scores, centre, tau):
    """DINO's teacher: subtract the usual score of each output, then sharpen."""
    return ((scores - centre) / tau).softmax(dim=-1)


def random_masking(tokens, hidden_share=0.75):
    """(B, N, D) -> the visible tokens, and a (B, N) mask that is True where hidden."""
    b, n, d = tokens.shape
    keep = int(n * (1 - hidden_share))
    visible = torch.rand(b, n, device=tokens.device).argsort(dim=1)[:, :keep]
    mask = torch.ones(b, n, dtype=torch.bool, device=tokens.device)
    mask.scatter_(1, visible, False)
    return tokens.gather(1, visible[:, :, None].expand(-1, -1, d)), mask


# ---------- alarms ----------

def spread(z):
    """About 1 when unit vectors fill the space evenly, 0 when they are all the same."""
    z = F.normalize(z, dim=1)
    return (z.std(dim=0).mean() * math.sqrt(z.shape[1])).item()


def used_directions(z):
    """How many directions carry the variation (exp of the entropy of the shares)."""
    values = torch.linalg.svdvals((z - z.mean(dim=0)).double().cpu()) ** 2
    if values.sum() < 1e-12:
        return 0.0
    share = values / values.sum()
    return torch.exp(-(share * share.clamp(min=1e-12).log()).sum()).item()


# ---------- views ----------

def random_view(images, smallest=0.3):
    """Another crop, mirror image, contrast and noise for every picture in the batch."""
    b, device = len(images), images.device
    side = torch.empty(b, device=device).uniform_(smallest, 1).sqrt()     # share of the area
    mirror = torch.where(torch.rand(b, device=device) < 0.5, -1.0, 1.0)
    shift = (2 * torch.rand(b, 2, device=device) - 1) * (1 - side)[:, None]
    theta = torch.zeros(b, 2, 3, device=device)
    theta[:, 0, 0], theta[:, 1, 1], theta[:, :, 2] = side * mirror, side, shift
    view = F.grid_sample(images, F.affine_grid(theta, images.shape, align_corners=False),
                         align_corners=False)
    contrast = torch.empty(b, 1, 1, 1, device=device).uniform_(0.5, 1.5)
    return view * contrast + 0.05 * torch.randn_like(view)


def rotated(images):
    """Each picture turned by 0, 90, 180 or 270 degrees, and which one it was."""
    turns = torch.randint(0, 4, (len(images),), device=images.device)
    out = images.clone()
    for k in range(1, 4):
        out[turns == k] = torch.rot90(images[turns == k], k, dims=(2, 3))
    return out, turns


# ---------- pretraining ----------

def make_encoder(width=16):
    encoder = SmallResNet(width=width)
    encoder.head = nn.Identity()                           # out: 4 * width features
    return encoder


def mlp_head(n_in, n_out, hidden=128):
    return nn.Sequential(nn.Linear(n_in, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
                         nn.Linear(hidden, n_out))


def pretrain(method, images, epochs, seed, device, width=16, batch=256, lr=1e-3, tau=0.5, m=0.99):
    """method: 'simclr', 'rotation', 'byol' or 'pull only'. Labels are never passed in."""
    set_seed(seed)
    encoder, d = make_encoder(width).to(device), 4 * width
    head = mlp_head(d, 4 if method == "rotation" else 64).to(device)
    predictor = mlp_head(64, 64).to(device)
    online = nn.Sequential(encoder, head)
    slow = copy.deepcopy(online).requires_grad_(False)
    params = list(online.parameters()) + (list(predictor.parameters()) if method == "byol" else [])
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    loader = DataLoader(TensorDataset(images), batch_size=batch, shuffle=True, drop_last=True,
                        generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for (x,) in loader:
            x = x.to(device)
            if method == "rotation":
                turned, answer = rotated(x)
                loss = F.cross_entropy(online(turned), answer)
            else:
                a, b = random_view(x), random_view(x)
                za, zb = online(a), online(b)
                if method == "simclr":
                    loss = nt_xent(za, zb, tau)
                elif method == "pull only":
                    loss = pull(za, zb)
                elif method == "byol":
                    with torch.no_grad():
                        ta, tb = slow(a), slow(b)
                    loss = (pull(predictor(za), tb) + pull(predictor(zb), ta)) / 2
                else:
                    raise ValueError(method)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            if method == "byol":
                move_slowly(slow, online, m)
    return encoder, head


@torch.no_grad()
def features(model, images, device, batch=512):
    model.to(device).eval()
    return torch.cat([model(x.to(device)).cpu() for x in images.split(batch)])


# ---------- the tests of what was learned ----------

def linear_probe(train_x, train_y, test_x, test_y, seed=0):
    """One linear layer on frozen features. C is chosen inside the labelled pictures."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def build(c):
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))

    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    rates = (0.001, 0.01, 0.1, 1.0)
    best = max(rates, key=lambda c: cross_val_score(build(c), train_x, train_y, cv=folds).mean())
    return (build(best).fit(train_x, train_y).predict(test_x) == test_y).astype(float)


def few_labels(labels, per_class, seed):
    """Positions of `per_class` pictures of every class."""
    generator = torch.Generator().manual_seed(seed)
    picks = []
    for c in labels.unique():
        ids = (labels == c).nonzero()[:, 0]
        picks.append(ids[torch.randperm(len(ids), generator=generator)[:per_class]])
    return torch.cat(picks)


def train_with_labels(encoder, images, labels, test, seed, device, epochs):
    """Tune a copy of the encoder and a new last layer. One fifth of the labels choose the rate."""
    held = few_labels(labels, max(1, len(labels) // 50), seed)
    mask = torch.ones(len(labels), dtype=torch.bool)
    mask[held] = False
    val = DataLoader(TensorDataset(images[held], labels[held]), batch_size=256)
    best_loss, best_model = float("inf"), None
    for lr in (3e-4, 1e-3, 3e-3):
        set_seed(seed)
        model = copy.deepcopy(encoder)
        n_features = model.blocks[-1].conv2.out_channels
        model.head = nn.Linear(n_features, 10)
        train = DataLoader(TensorDataset(images[mask], labels[mask]), batch_size=64, shuffle=True,
                           generator=torch.Generator().manual_seed(seed))
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
        history = fit(model, train, val, nn.CrossEntropyLoss(), optimizer, epochs, device)
        if min(history["val_loss"]) < best_loss:
            best_loss, best_model = min(history["val_loss"]), model
    return hits(best_model, test, device).astype(float)


# ---------- labs ----------

def drawn_shapes(n, seed):
    """28 x 28 pictures of four shapes at a random place, size and brightness."""
    rng = np.random.default_rng(seed)
    images, labels = np.zeros((n, 1, 28, 28), dtype=np.float32), rng.integers(0, 4, n)
    rows, cols = np.mgrid[:28, :28]
    for i, kind in enumerate(labels):
        r, (cy, cx) = rng.integers(5, 9), rng.integers(9, 19, 2)
        dy, dx = np.abs(rows - cy), np.abs(cols - cx)
        inside = [dy ** 2 + dx ** 2 <= r ** 2,                             # disc
                  np.maximum(dy, dx) <= r,                                 # square
                  ((dy <= 1) | (dx <= 1)) & (np.maximum(dy, dx) <= r),     # plus
                  (np.abs(dy - dx) <= 1) & (np.maximum(dy, dx) <= r)][kind]  # cross
        images[i, 0][inside] = rng.uniform(0.5, 1.0)
    images += 0.1 * rng.random(images.shape, dtype=np.float32)
    return torch.from_numpy(images), torch.from_numpy(labels)


def collapse_lab(device, epochs=8):
    images, _ = drawn_shapes(2000, seed=0)                 # the labels are thrown away
    train_x, train_y = drawn_shapes(200, seed=1)
    test_x, test_y = drawn_shapes(1000, seed=2)
    print("method       spread  directions  probe accuracy")
    for method in ("untrained", "pull only", "byol", "simclr"):
        encoder, head = pretrain(method if method != "untrained" else "simclr", images,
                                 0 if method == "untrained" else epochs, 0, device, width=8, batch=128)
        z = features(nn.Sequential(encoder, head), test_x, device)
        right = linear_probe(features(encoder, train_x, device).numpy(), train_y.numpy(),
                             features(encoder, test_x, device).numpy(), test_y.numpy())
        print(f"{method:12s} {spread(z):6.3f}  {used_directions(z):10.1f}  {right.mean():.3f}")


def fashion_lab(device, quick=False):
    epochs, tune_epochs, seeds = (1, 3, (0,)) if quick else (40, 60, (0, 1, 2))
    train, _, test = fashion_loaders(limit=2000 if quick else None)
    images, labels = train.dataset.tensors
    test_images, test_labels = test.dataset.tensors
    budgets = (10,) if quick else (10, 100)                # labels for each class
    rows = {}
    for seed in seeds:
        encoders = {"untrained": pretrain("simclr", images, 0, seed, device)[0]}
        for method in ("rotation", "simclr"):
            encoders[method], head = pretrain(method, images, epochs, seed, device)
            print(f"seed {seed} {method}: spread of the features "
                  f"{spread(features(encoders[method], test_images, device)):.3f}")
        for per_class in budgets:
            ids = few_labels(labels, per_class, seed)
            for name, encoder in encoders.items():
                right = linear_probe(features(encoder, images[ids], device).numpy(), labels[ids].numpy(),
                                     features(encoder, test_images, device).numpy(), test_labels.numpy())
                rows.setdefault((per_class, f"probe, {name}"), []).append(right)
            for name, start in (("labels only", "untrained"), ("tuned from simclr", "simclr")):
                right = train_with_labels(encoders[start].cpu(), images[ids], labels[ids], test,
                                          seed, device, tune_epochs)
                rows.setdefault((per_class, name), []).append(right)
    for (per_class, name), right in rows.items():
        print(f"{per_class:4d} labels per class  {name:18s} accuracy per seed "
              f"{[round(float(r.mean()), 4) for r in right]}")
    for per_class in budgets:
        for a, b in (("probe, untrained", "probe, simclr"), ("probe, rotation", "probe, simclr"),
                     ("labels only", "tuned from simclr")):
            gain, low, high = paired_range(np.mean(rows[per_class, a], axis=0),
                                           np.mean(rows[per_class, b], axis=0))
            print(f"{per_class:4d} per class: {b} minus {a}: {gain:+.4f} ({low:+.4f} to {high:+.4f})")


def check():
    """The hand sums of the lesson."""
    stripes, moved, grey = np.array([1, 0, 1, 0]), np.array([0, 1, 0, 1]), np.full(4, 0.5)
    assert ((stripes - moved) ** 2).sum() == 4 and ((stripes - grey) ** 2).sum() == 1

    # four views: a1, b1 from the first batch of views, a2, b2 from the second
    z1 = torch.tensor([[1.0, 0.0], [0.6, 0.8]])
    z2 = torch.tensor([[0.8, 0.6], [0.0, 1.0]])
    assert abs(nt_xent(z1, z2, tau=0.5).item() - 0.871) < 1e-3
    same = torch.ones(2, 2)
    assert abs(nt_xent(same, same).item() - math.log(3)) < 1e-6
    assert pull(same, same).abs() < 1e-6 and spread(same) < 1e-6

    fast, slow = nn.Linear(1, 1, bias=False), nn.Linear(1, 1, bias=False)
    nn.init.constant_(fast.weight, 1.0), nn.init.constant_(slow.weight, 0.0)
    for _ in range(256):
        move_slowly(slow, fast, 0.999)
    assert abs(1 - slow.weight.item() - 0.774) < 1e-3

    scores = torch.tensor([[3.0, 1.0], [3.0, 2.0]])
    centre = scores.mean(dim=0)
    both = teacher_shares(scores, centre, 0.1)
    assert abs(both[0, 0].item() - 0.993) < 1e-3 and abs(both[1, 0].item() - 0.007) < 1e-3
    assert (teacher_shares(scores, torch.zeros(2), 0.1)[:, 0] > 0.9999).all()
    assert abs(teacher_shares(scores, centre, 1.0)[0, 0].item() - 0.622) < 1e-3

    visible, mask = random_masking(torch.rand(2, 196, 8))
    assert visible.shape == (2, 49, 8) and (mask.sum(dim=1) == 147).all()

    set_seed(0)
    z = torch.randn(5000, 64)
    assert abs(spread(z) - 1) < 0.02 and used_directions(z) > 60
    assert used_directions(z[:, :1] * torch.ones(1, 64)) < 1.01
    x = torch.rand(8, 1, 28, 28)
    assert random_view(x).shape == x.shape and rotated(x)[0].shape == x.shape
    print("all checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="hand sums only")
    parser.add_argument("--collapse", action="store_true", help="four trainings on drawn shapes")
    parser.add_argument("--quick", action="store_true", help="a short Fashion-MNIST trial")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.collapse:
        collapse_lab(pick_device())
    else:
        fashion_lab(pick_device(), args.quick)
