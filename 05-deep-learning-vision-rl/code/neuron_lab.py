"""One neuron and what a hidden layer adds. All commands were run on 25 December 2026.

    python code/neuron_lab.py hand       the sums from the lesson, checked in PyTorch
    python code/neuron_lab.py neuron     one neuron on AND clouds and on XOR clouds
    python code/neuron_lab.py starts     a hidden layer on XOR, from many random starts
"""
import math
import sys

import numpy as np

CORNERS = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR = np.array([0, 1, 1, 0], dtype=float)
AND = np.array([0, 0, 0, 1], dtype=float)


# ---------- 1. Activations and their slopes ----------
def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def sigmoid_slope(z):
    return sigmoid(z) * (1 - sigmoid(z))


def relu(z):
    return np.maximum(0, z)


def relu_slope(z):
    return (np.asarray(z) > 0).astype(float)


def normal_cdf(z):
    return 0.5 * (1 + np.vectorize(math.erf)(np.asarray(z) / math.sqrt(2)))


def gelu(z):
    return z * normal_cdf(z)


def gelu_slope(z):
    return normal_cdf(z) + z * np.exp(-np.square(z) / 2) / math.sqrt(2 * math.pi)


# ---------- 2. One neuron ----------
def loss_from_logit(z, y):
    """Cross-entropy for a yes/no label, written so that a large z does not overflow."""
    return np.logaddexp(0, z) - y * z


def neuron_gradient(x, y, w, b):
    """x (N, D), y (N,), w (D,), b number. Returns the mean slopes for w and b."""
    error = sigmoid(x @ w + b) - y
    return x.T @ error / len(x), error.mean()


def train_neuron(x, y, rate=0.5, steps=3000, seed=0):
    rng = np.random.default_rng(seed)
    w, b = rng.normal(size=x.shape[1]), 0.0
    for _ in range(steps):
        dw, db = neuron_gradient(x, y, w, b)
        w, b = w - rate * dw, b - rate * db
    return w, b


# ---------- 3. A hidden layer ----------
def xor_by_hand(x):
    """The two-unit network built with a pencil in the lesson."""
    h1 = relu(x[:, 0] + x[:, 1])
    h2 = relu(x[:, 0] + x[:, 1] - 1)
    return h1 - 2 * h2


def network(params, x, hidden):
    """params (S, 4*hidden + 1) holds S separate networks. Returns logits (S, N)."""
    w = params[:, :2 * hidden].reshape(-1, hidden, 2)
    b = params[:, 2 * hidden:3 * hidden]
    v = params[:, 3 * hidden:4 * hidden]
    c = params[:, -1]
    h = relu(np.einsum("shd,nd->snh", w, x) + b[:, None, :])
    return np.einsum("snh,sh->sn", h, v) + c[:, None]


def nudge_gradient(loss, params, size=1e-5):
    """Slope of every parameter by nudging it up and down. Slow on purpose: see lesson 5.3."""
    grad = np.zeros_like(params)
    for i in range(params.shape[1]):
        up, down = params.copy(), params.copy()
        up[:, i] += size
        down[:, i] -= size
        grad[:, i] = (loss(up) - loss(down)) / (2 * size)
    return grad


def train_networks(hidden, rate, starts, seed, steps=3000):
    """Train `starts` networks side by side on the four XOR corners."""
    def loss(params):
        return loss_from_logit(network(params, CORNERS, hidden), XOR).mean(axis=1)

    params = np.random.default_rng(seed).normal(size=(starts, 4 * hidden + 1))
    for _ in range(steps):
        params -= rate * nudge_gradient(loss, params)
    logits = network(params, CORNERS, hidden)
    solved = ((logits > 0) == (XOR > 0.5)).all(axis=1)
    return params, solved


def live_units(params, hidden):
    """How many hidden units are switched on for at least one of the four corners."""
    w = params[:, :2 * hidden].reshape(-1, hidden, 2)
    z = np.einsum("shd,nd->snh", w, CORNERS) + params[:, None, 2 * hidden:3 * hidden]
    return (z > 0).any(axis=1).sum(axis=1)


# ---------- 4. The lab ----------
def clouds(labels, per_corner, spread, seed):
    rng = np.random.default_rng(seed)
    x = np.repeat(CORNERS, per_corner, axis=0)
    return x + rng.normal(scale=spread, size=x.shape), np.repeat(labels, per_corner)


def wilson(hits, n, z=1.96):
    """95% range for a share (lesson 7.5)."""
    share = hits / n
    middle = share + z * z / (2 * n)
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n))
    return (middle - half) / (1 + z * z / n), (middle + half) / (1 + z * z / n)


def lab_hand():
    import torch
    from torch import nn

    print("network by hand on the four corners:", xor_by_hand(CORNERS))

    x, target = torch.tensor([2.0, 1.0]), torch.tensor(0.0)
    w = torch.tensor([1.0, -1.0], requires_grad=True)
    b = torch.tensor(0.0, requires_grad=True)
    loss = nn.BCEWithLogitsLoss()(w @ x + b, target)
    loss.backward()
    print("one step: loss", loss.item(), "slopes", w.grad.tolist(), b.grad.item())
    dw, db = neuron_gradient(np.array([[2.0, 1.0]]), np.array([0.0]), np.array([1.0, -1.0]), 0.0)
    print("our slopes:", dw, db)

    net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
    with torch.no_grad():
        net[0].weight.copy_(torch.tensor([[1.0, 1.0], [1.0, 1.0]]))
        net[0].bias.copy_(torch.tensor([0.0, -1.0]))
        net[2].weight.copy_(torch.tensor([[1.0, -2.0]]))
        net[2].bias.zero_()
        print("the same network in PyTorch:",
              net(torch.tensor(CORNERS, dtype=torch.float32)).squeeze(1).tolist())

    z = torch.linspace(-3, 3, 13, dtype=torch.float64)
    gap = (nn.GELU()(z) - torch.tensor(gelu(z.numpy()))).abs().max().item()
    print("largest gap between our GELU and PyTorch's:", gap)


def lab_neuron():
    for name, labels in (("AND", AND), ("XOR", XOR)):
        for seed in range(5):
            x, y = clouds(labels, 100, 0.15, seed)
            test_x, test_y = clouds(labels, 100, 0.15, 1000 + seed)
            w, b = train_neuron(x, y, seed=seed)
            hits = int((((test_x @ w + b) > 0) == (test_y > 0.5)).sum())
            low, high = wilson(hits, len(test_y))
            majority = max(test_y.mean(), 1 - test_y.mean())
            print(f"{name} seed {seed}: accuracy {hits / len(test_y):.3f} "
                  f"({low:.3f} to {high:.3f}), majority {majority:.3f}, w {w.round(2)}, b {b:.2f}")


def lab_starts():
    for hidden in (1, 2, 4, 8):
        # Pick the learning rate on one set of starts, report on another.
        rate = max((0.1, 0.5, 1.0), key=lambda r: train_networks(hidden, r, 50, seed=1)[1].sum())
        params, solved = train_networks(hidden, rate, 200, seed=2)
        low, high = wilson(int(solved.sum()), len(solved))
        few = live_units(params, hidden) < 2
        print(f"{hidden} hidden units, rate {rate}: solved {solved.mean():.3f} "
              f"({low:.3f} to {high:.3f}); failed {int((~solved).sum())}, "
              f"of those with fewer than 2 live units {int((few & ~solved).sum())}")


if __name__ == "__main__":
    labs = {"hand": lab_hand, "neuron": lab_neuron, "starts": lab_starts}
    if len(sys.argv) != 2 or sys.argv[1] not in labs:
        sys.exit(__doc__)
    labs[sys.argv[1]]()
