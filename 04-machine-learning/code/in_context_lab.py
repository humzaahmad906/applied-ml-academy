"""Lesson NEW-1. It has not been run yet: a tiny network that learns to solve tables, not one table.

Only `check` has been tried, with a network that was not trained. The training has not been run.

Usage, from the course folder (needs numpy, scikit-learn and torch, no GPU):
  python code/in_context_lab.py check           the hand sum, and two tests of the design
  python code/in_context_lab.py                 train on lines, then new tables with lines and with rings
  python code/in_context_lab.py --train both    train on lines and rings
"""
import argparse

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.neighbors import KNeighborsClassifier
from torch import nn

from cross_validation_lab import paired_range

KNOWN, NEW = 64, 32             # rows with a label and rows without one, in every table
WORLDS = {"lines": ["lines"], "rings": ["rings"], "both": ["lines", "rings"]}


# ---------- 1. The vote of section 3 ----------
def vote(ages, bought, new, width=5.0):
    """Chance of a "yes": every known row votes with its label, and near rows count more."""
    score = -np.abs(np.asarray(ages, dtype=float) - new) / width
    weight = np.exp(score)
    return float((weight / weight.sum()) @ np.asarray(bought))


# ---------- 2. The prior: where the artificial tables come from ----------
def make_task(rng, world, rows=KNOWN + NEW):
    """One artificial table with two columns. Every call draws a new rule, and 10% of the labels are wrong."""
    x = rng.normal(size=(rows, 2))
    if world == "lines":
        y = x @ rng.normal(size=2) + rng.normal(0, 0.5) > 0
    elif world == "rings":
        centre, radius = rng.normal(0, 0.3, size=2), rng.uniform(0.8, 1.5)
        y = np.linalg.norm(x - centre, axis=1) < radius
    else:
        raise ValueError(f"unknown world: {world}")
    flipped = rng.random(rows) < 0.1
    return x, (y ^ flipped).astype(int)


def as_tensors(x, y):
    return torch.tensor(np.asarray(x), dtype=torch.float32), torch.tensor(np.asarray(y), dtype=torch.long)


# ---------- 3. The network: rows as tokens, as in the first TabPFN ----------
class Layer(nn.Module):
    """Every row looks at the known rows, then a feed-forward part. Both have a shortcut and a norm."""
    def __init__(self, width, heads=4):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.forward_part = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, rows, n_known):
        h = self.norm1(rows)
        known = h[:, :n_known]                                 # nobody can look at a new row
        rows = rows + self.attention(h, known, known, need_weights=False)[0]
        return rows + self.forward_part(self.norm2(rows))


class TinyPFN(nn.Module):
    def __init__(self, columns=2, width=64, layers=2):
        super().__init__()
        self.cells = nn.Linear(columns, width)
        self.label = nn.Embedding(2, width)
        self.no_label = nn.Parameter(torch.zeros(width))
        self.layers = nn.ModuleList(Layer(width) for _ in range(layers))
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, x_known, y_known, x_new):
        """Shapes (tables, known, columns), (tables, known), (tables, new, columns). Returns (tables, new)."""
        known = self.cells(x_known) + self.label(y_known)
        rows = torch.cat([known, self.cells(x_new) + self.no_label], dim=1)
        n_known = x_known.shape[1]
        for layer in self.layers:
            rows = layer(rows, n_known)
        return self.head(rows[:, n_known:]).squeeze(-1)        # one number per new row, before the sigmoid


# ---------- 4. Training: a fresh set of tables in every step ----------
def train(model, world, steps=1000, batch=32, seed=0):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    for step in range(steps):
        names = rng.choice(WORLDS[world], size=batch)
        tables = [make_task(rng, name) for name in names]
        x, y = as_tensors(np.stack([t[0] for t in tables]), np.stack([t[1] for t in tables]))
        score = model(x[:, :KNOWN], y[:, :KNOWN], x[:, KNOWN:])
        loss = nn.functional.binary_cross_entropy_with_logits(score, y[:, KNOWN:].float())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (step + 1) % 200 == 0:
            print(f"step {step + 1:5d}   log loss on this step's tables {loss.item():.3f}")
    return model


# ---------- 5. The comparison on tables that nobody has seen ----------
def predict(model, x_known, y_known, x_new):
    """Chance of label 1 for each new row of one table. Nothing is trained here."""
    x, y = as_tensors(x_known, y_known)
    with torch.no_grad():
        score = model(x[None], y[None], as_tensors(x_new, [])[0][None])[0]
    return torch.sigmoid(score).numpy().astype(float)


def compare(model, world, tasks=200, seed=1_000_000):
    """The training used seed 0, so these tables are new. Every method gets the same known rows."""
    rng = np.random.default_rng(seed)
    losses, hits = {}, {}
    for _ in range(tasks):
        x, y = make_task(rng, world)
        while len(set(y[:KNOWN])) < 2:                         # logistic regression needs both labels
            x, y = make_task(rng, world)
        known, new = (x[:KNOWN], y[:KNOWN]), x[KNOWN:]
        chances = {
            "base rate": np.full(NEW, known[1].mean()),
            "logistic regression": LogisticRegression().fit(*known).predict_proba(new)[:, 1],
            "5 nearest": KNeighborsClassifier(5).fit(*known).predict_proba(new)[:, 1],
            "tiny PFN": predict(model, *known, new),
        }
        for name, p in chances.items():
            p = np.clip(p, 0.01, 0.99)
            losses.setdefault(name, []).append(log_loss(y[KNOWN:], p, labels=[0, 1]))
            hits.setdefault(name, []).append(((p > 0.5) == y[KNOWN:]).mean())
    print(f"\n{tasks} new tables with {world}")
    print(f"{'method':<22}{'log loss':>9}{'right':>8}   log loss of tiny PFN minus this, 95% range")
    for name in losses:
        line = f"{name:<22}{np.mean(losses[name]):9.3f}{np.mean(hits[name]):8.1%}"
        if name != "tiny PFN":
            mean, low, high = paired_range(losses[name], losses["tiny PFN"])
            line += f"   {mean:+.3f}  ({low:+.3f} to {high:+.3f})"
        print(line)


# ---------- 6. Tests ----------
def test_order(model):
    """The order of the known rows does not matter, and new rows do not see each other."""
    rng = np.random.default_rng(5)
    x, y = make_task(rng, "lines")
    x_known, y_known, x_new = x[:KNOWN], y[:KNOWN], x[KNOWN:]
    answers = predict(model, x_known, y_known, x_new)
    order = rng.permutation(KNOWN)
    assert np.allclose(answers, predict(model, x_known[order], y_known[order], x_new), atol=1e-5)
    assert np.allclose(answers[:1], predict(model, x_known, y_known, x_new[:1]), atol=1e-5)
    assert not np.allclose(answers, predict(model, x_known, 1 - y_known, x_new), atol=1e-5)   # labels do matter
    print("same answers in any order, and alone or among 32")


def check():
    ages, bought = np.array([20, 25, 30, 35, 40, 45]), np.array([0, 0, 1, 1, 0, 1])
    assert round(vote(ages, bought, 33), 3) == 0.715
    assert round(vote(ages, bought, 44), 3) == 0.685
    nearest = np.argsort(np.abs(ages - 33))[:3]
    assert abs(bought[nearest].mean() - 2 / 3) < 1e-12
    print("the hand sums agree")
    torch.manual_seed(0)
    test_order(TinyPFN().eval())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("what", nargs="?", choices=["check"])
    parser.add_argument("--train", choices=list(WORLDS), default="lines")
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    if args.what == "check":
        check()
    else:
        torch.manual_seed(0)
        network = train(TinyPFN(), args.train, steps=args.steps).eval()
        test_order(network)
        for name in ("lines", "rings"):
            compare(network, name)
