"""A classifier for many classes, with matrix backpropagation. All commands were run on 25 December 2026.

    python code/softmax_lab.py hand      the sums from the lesson
    python code/softmax_lab.py check     our slopes against nudging and against PyTorch
    python code/softmax_lab.py spiral    linear model against network on a three-arm spiral
"""
import sys

import numpy as np


# ---------- 1. Softmax and the loss ----------
def log_softmax(logits):
    """logits (N, K). Subtracting the largest logit of each row keeps exp() in range."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def softmax(logits):
    return np.exp(log_softmax(logits))


def cross_entropy(logits, y):
    """Mean loss. y holds class numbers, shape (N,)."""
    if y.shape != (len(logits),):
        raise ValueError(f"y must have shape ({len(logits)},), not {y.shape}")
    return -log_softmax(logits)[np.arange(len(y)), y].mean()


# ---------- 2. The network ----------
def init_layers(sizes, seed=0):
    """sizes (2, 64, 3) gives two layers. sizes (2, 3) gives a plain linear classifier."""
    rng = np.random.default_rng(seed)
    return [(rng.normal(scale=np.sqrt(2 / a), size=(a, b)), np.zeros(b))
            for a, b in zip(sizes[:-1], sizes[1:])]


def forward(layers, x):
    """x (N, D). Returns the logits and the input of every layer, which backward needs."""
    inputs = []
    for i, (w, b) in enumerate(layers):
        inputs.append(x)
        x = x @ w + b
        if i < len(layers) - 1:
            x = np.maximum(0, x)
    return x, inputs


def backward(layers, logits, inputs, y):
    """Slopes of the mean loss, as a list of (dw, db) in the order of the layers."""
    g = softmax(logits)
    g[np.arange(len(y)), y] -= 1            # probability minus one-hot
    g /= len(y)
    grads = []
    for i in reversed(range(len(layers))):
        w, _ = layers[i]
        grads.append((inputs[i].T @ g, g.sum(axis=0)))
        if i > 0:
            g = (g @ w.T) * (inputs[i] > 0)
    return grads[::-1]


def train(layers, x, y, rate, steps=5000):
    for _ in range(steps):
        logits, inputs = forward(layers, x)
        grads = backward(layers, logits, inputs, y)
        layers = [(w - rate * dw, b - rate * db)
                  for (w, b), (dw, db) in zip(layers, grads)]
    return layers


# ---------- 3. The check ----------
def largest_gradient_error(layers, x, y, size=1e-5):
    """Compare every slope with a central difference. Returns the largest relative error."""
    logits, inputs = forward(layers, x)
    worst = 0.0
    for params, grads in zip(layers, backward(layers, logits, inputs, y)):
        for p, g in zip(params, grads):
            for index in np.ndindex(p.shape):
                old = p[index]
                p[index] = old + size
                up = cross_entropy(forward(layers, x)[0], y)
                p[index] = old - size
                down = cross_entropy(forward(layers, x)[0], y)
                p[index] = old
                nudged = (up - down) / (2 * size)
                worst = max(worst, abs(nudged - g[index]) / max(abs(nudged) + abs(g[index]), 1e-8))
    return worst


# ---------- 4. Data ----------
def make_spiral(per_arm, seed, arms=3, noise=0.2):
    """Points on curled arms. Returns x (arms * per_arm, 2) and y with the arm number."""
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(arms), per_arm)
    radius = rng.uniform(0.05, 1.0, size=len(y))
    angle = 2 * np.pi * y / arms + 4 * radius + rng.normal(scale=noise, size=len(y))
    return np.stack([radius * np.cos(angle), radius * np.sin(angle)], axis=1), y


# ---------- 5. The labs ----------
def lab_hand():
    h = np.array([[1.0, 2.0], [0.0, 1.0]])
    w = np.array([[2.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    y = np.array([0, 2])
    logits = h @ w
    print("probabilities\n", softmax(logits).round(4))
    print("loss", round(cross_entropy(logits, y), 4))
    dw, db = backward([(w, np.zeros(3))], logits, [h], y)[0]
    print("slopes for w\n", dw.round(4), "\nslopes for b", db.round(4))
    print("logits of 1000:", softmax(np.array([[1000.0, 999.0, 998.0]])).round(4))
    print("softmax twice, loss of the first row:",
          round(cross_entropy(softmax(logits[:1]), y[:1]), 4))


def lab_check():
    import torch
    from torch import nn

    x, y = make_spiral(10, seed=0)
    layers = init_layers((2, 16, 3), seed=0)
    print("largest relative error against nudging:", largest_gradient_error(layers, x, y))

    net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3)).double()
    linears = [net[0], net[2]]
    with torch.no_grad():
        for linear, (w, b) in zip(linears, layers):
            linear.weight.copy_(torch.tensor(w.T))      # PyTorch stores (out, in)
            linear.bias.copy_(torch.tensor(b))
    loss = nn.CrossEntropyLoss()(net(torch.tensor(x)), torch.tensor(y))
    loss.backward()
    logits, inputs = forward(layers, x)
    print("loss, ours and PyTorch:", cross_entropy(logits, y), loss.item())
    for i, (linear, (dw, db)) in enumerate(zip(linears, backward(layers, logits, inputs, y))):
        gap = max(np.abs(linear.weight.grad.numpy().T - dw).max(),
                  np.abs(linear.bias.grad.numpy() - db).max())
        print(f"layer {i + 1}: largest difference in a slope {gap:.1e}")


def accuracy(layers, x, y):
    return (forward(layers, x)[0].argmax(axis=1) == y).mean()


def lab_spiral(rates=(0.03, 0.1, 0.3, 1.0)):
    for seed in range(5):
        x, y = make_spiral(100, seed=seed)
        val_x, val_y = make_spiral(100, seed=100 + seed)
        test_x, test_y = make_spiral(300, seed=200 + seed)
        right = {}
        for name, sizes in (("linear", (2, 3)), ("network", (2, 64, 3))):
            # Same number of tries for both. The rate is chosen on validation loss.
            tried = [(rate, train(init_layers(sizes, seed), x, y, rate)) for rate in rates]
            rate, best = min(tried, key=lambda t: cross_entropy(forward(t[1], val_x)[0], val_y))
            right[name] = forward(best, test_x)[0].argmax(axis=1) == test_y
            print(f"seed {seed} {name:8s} rate {rate}: train {accuracy(best, x, y):.3f}, "
                  f"test {right[name].mean():.3f}")
        gain = right["network"].astype(float) - right["linear"]
        picks = np.random.default_rng(seed).integers(len(gain), size=(10_000, len(gain)))
        low, high = np.percentile(gain[picks].mean(axis=1), [2.5, 97.5])
        majority = np.bincount(test_y).max() / len(test_y)
        print(f"seed {seed} majority {majority:.3f}, network minus linear {gain.mean():+.3f} "
              f"({low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    labs = {"hand": lab_hand, "check": lab_check, "spiral": lab_spiral}
    if len(sys.argv) != 2 or sys.argv[1] not in labs:
        sys.exit(__doc__)
    labs[sys.argv[1]]()
