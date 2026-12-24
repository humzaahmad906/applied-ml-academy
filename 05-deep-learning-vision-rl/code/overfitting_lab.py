"""Lab for lesson 5.7. Only --check has been run (25 December 2026).

Dropout and early stopping from scratch, then a comparison: four remedies on
1,000 Fashion-MNIST images against simply having 4,000 images.

    python code/overfitting_lab.py --check           hand sums, needs no data
    python code/overfitting_lab.py --random-labels   can the network memorise noise?
    python code/overfitting_lab.py --quick           one seed and few epochs, to see that it works
    python code/overfitting_lab.py                   the full comparison

Needs torch, torchvision and numpy. Uses training_lab.py from lesson 5.6.
"""

import argparse
import copy
import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from training_lab import evaluate, fashion_loaders, pick_device, set_seed


class Dropout(nn.Module):
    """Inverted dropout. `drop` is the share of values set to zero."""

    def __init__(self, drop):
        super().__init__()
        self.drop = drop

    def forward(self, x):
        if not self.training or self.drop == 0:
            return x
        keep = 1 - self.drop
        mask = torch.rand_like(x) < keep
        return x * mask / keep


class EarlyStopping:
    """Call update once per epoch. It returns True when it is time to stop."""

    def __init__(self, patience):
        self.patience = patience
        self.best_loss, self.best_epoch, self.epoch = float("inf"), 0, 0
        self.best_state = None

    def update(self, val_loss, model=None):
        self.epoch += 1                                  # epochs count from 1 here
        if val_loss < self.best_loss:
            self.best_loss, self.best_epoch = val_loss, self.epoch
            if model is not None:
                self.best_state = copy.deepcopy(model.state_dict())
        return self.epoch - self.best_epoch >= self.patience


def make_mlp(width=512, drop=0.0):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, width), nn.ReLU(), Dropout(drop),
        nn.Linear(width, width), nn.ReLU(), Dropout(drop),
        nn.Linear(width, 10),
    )


def train(model, train_loader, val_loader, device, epochs, decay=0.0, patience=None):
    """Keeps the last weights, unless patience is given: then the best ones."""
    model.to(device)
    loss_fn = nn.CrossEntropyLoss()
    weights = [p for p in model.parameters() if p.ndim >= 2]
    biases = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": weights, "weight_decay": decay},
                                   {"params": biases, "weight_decay": 0.0}], lr=1e-3)
    stopper = EarlyStopping(patience) if patience else None
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss_fn(model(x.to(device)), y.to(device)).backward()
            optimizer.step()
        if stopper and stopper.update(evaluate(model, val_loader, loss_fn, device)[0], model):
            break
    if stopper and stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    return model


# Each remedy gets three settings. "nothing" and "4x data" have nothing to tune.
REMEDIES = {
    "nothing": [{}],
    "weight decay": [{"decay": 0.3}, {"decay": 1.0}, {"decay": 3.0}],
    "dropout": [{"drop": 0.2}, {"drop": 0.4}, {"drop": 0.6}],
    "early stopping": [{"patience": 3}, {"patience": 10}, {"patience": 20}],
    "smaller network": [{"width": 32}, {"width": 64}, {"width": 128}],
    "4x data": [{"limit": 4000}],
}


def run(setting, seed, epochs, device):
    """The seed picks the images, the starting weights and the batch order."""
    train_loader, val_loader, test_loader = fashion_loaders(
        batch_size=100, val_size=1000, seed=seed, limit=setting.get("limit", 1000))
    set_seed(seed)
    model = make_mlp(setting.get("width", 512), setting.get("drop", 0.0))
    train(model, train_loader, val_loader, device, epochs,
          setting.get("decay", 0.0), setting.get("patience"))
    return model, train_loader, val_loader, test_loader


def compare(device, epochs, tune_seeds, final_seeds):
    loss_fn = nn.CrossEntropyLoss()
    accuracy, spread = {}, len(final_seeds) > 1
    for name, settings in REMEDIES.items():
        best = settings[0]
        if len(settings) > 1:
            means = []
            for setting in settings:
                scores = []
                for seed in tune_seeds:
                    model, _, val_loader, _ = run(setting, seed, epochs, device)
                    scores.append(evaluate(model, val_loader, loss_fn, device)[1])
                means.append(np.mean(scores))
            best = settings[int(np.argmax(means))]
        rows = []
        for seed in final_seeds:
            model, train_loader, _, test_loader = run(best, seed, epochs, device)
            train_loss, _ = evaluate(model, train_loader, loss_fn, device)   # dropout is off here
            rows.append((train_loss, *evaluate(model, test_loader, loss_fn, device)))
        train_loss, test_loss, _ = np.mean(rows, axis=0)
        accuracy[name] = np.array(rows)[:, 2]
        line = (f"{name:16s} {str(best):18s} train loss {train_loss:.3f}  test loss {test_loss:.3f}"
                f"  test accuracy {accuracy[name].mean():.4f}")
        if spread and name != "nothing":
            gain = accuracy[name] - accuracy["nothing"]
            half = 2.262 * gain.std(ddof=1) / math.sqrt(len(gain))           # t for 10 seeds
            line += f"  gain {gain.mean():+.4f} [{gain.mean() - half:+.4f}, {gain.mean() + half:+.4f}]"
        print(line)


def random_labels(device, epochs):
    train_loader, val_loader, test_loader = fashion_loaders(
        batch_size=100, val_size=1000, seed=0, limit=1000)
    set_seed(0)
    images, labels = train_loader.dataset[:]
    shuffled = TensorDataset(images, labels[torch.randperm(len(labels))])
    noisy = DataLoader(shuffled, batch_size=100, shuffle=True)
    model = train(make_mlp(), noisy, val_loader, device, epochs)
    loss_fn = nn.CrossEntropyLoss()
    print("accuracy on the shuffled training labels:", evaluate(model, noisy, loss_fn, device)[1])
    print("accuracy on the real test labels:", evaluate(model, test_loader, loss_fn, device)[1])


def check():
    # the hand example: keep 0.5, mask (1, 0, 1, 0)
    x, mask = torch.tensor([4.0, 6.0, 2.0, 8.0]), torch.tensor([1.0, 0.0, 1.0, 0.0])
    assert torch.equal(x * mask / 0.5, torch.tensor([8.0, 0.0, 4.0, 0.0]))

    # our layer: right values, right share, right average, and silent in eval mode
    set_seed(0)
    layer, ones = Dropout(0.2), torch.ones(200_000)
    out = layer(ones)
    assert torch.allclose(out.unique(), torch.tensor([0.0, 1.25]))
    assert abs((out == 0).float().mean().item() - 0.2) < 0.01
    assert abs(out.mean().item() - 1) < 0.01
    assert torch.equal(layer.eval()(ones), ones)
    assert torch.allclose(nn.Dropout(0.2)(ones).unique(), out.unique())      # same meaning of 0.2

    # dropout on two equal inputs prefers shared weights: average squared error 1 against 0.5
    masks = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]) / 0.5
    for w, expected in [((1.0, 0.0), 1.0), ((0.5, 0.5), 0.5)]:
        assert math.isclose(((masks @ torch.tensor(w) - 1) ** 2).mean().item(), expected)

    stopper = EarlyStopping(patience=3)
    stops = [stopper.update(v) for v in (0.60, 0.50, 0.45, 0.47, 0.46, 0.48)]
    assert stops == [False] * 5 + [True] and stopper.best_epoch == 3

    # decay 1 against stopping after 10 steps of size 0.1, for three curvatures
    h = np.array([10, 1, 0.1])
    assert np.allclose(h / (h + 1), [0.909, 0.5, 0.091], atol=1e-3)
    assert np.allclose(1 - (1 - 0.1 * h) ** 10, [1, 0.651, 0.096], atol=1e-3)
    assert sum(p.numel() for p in make_mlp().parameters()) == 669_706
    print("all checks passed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--random-labels", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.check:
        check()
    elif args.random_labels:
        random_labels(pick_device(), epochs=100)
    elif args.quick:
        compare(pick_device(), epochs=3, tune_seeds=[0], final_seeds=[100])
    else:
        compare(pick_device(), epochs=100, tune_seeds=range(3), final_seeds=range(100, 110))
