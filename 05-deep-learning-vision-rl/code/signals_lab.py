"""Signals and starting weights, for lesson 5.16. Only `check` has been run,
on 25 December 2026. The lesson quotes no results.

python code/signals_lab.py check     the hand sums, and our spreads against torch.nn.init (seconds, no data)
python code/signals_lab.py sizes     signal and gradient sizes through 30 layers, in NumPy (seconds, no data)
python code/signals_lab.py           check, sizes, then a 20-layer network trained from three starts.
                                Downloads Fashion-MNIST through lesson 5.6's training_lab.py.
"""
import math
import sys

import numpy as np
import torch
from torch import nn

WIDTH = 100
DEPTH = 20                       # linear layers in the trained network, the output layer included
STARTS = ("small", "default", "he")
RATES = (0.003, 0.01, 0.03, 0.1)  # the same four tries for every start
SEEDS = (1, 2, 3, 4, 5)          # seed 0 is used only to choose the rate


# ---------- 1. The rules ----------
def he_std(fan_in):
    """Spread that keeps the mean square through a linear layer followed by ReLU."""
    return math.sqrt(2 / fan_in)


def xavier_std(fan_in, fan_out):
    """Compromise between the forward and the backward rule, for a layer with slope near 1."""
    return math.sqrt(2 / (fan_in + fan_out))


def rms(a):
    return float(np.sqrt(np.mean(np.square(a))))


# ---------- 2. Sizes through a deep network, in NumPy ----------
def signal_sizes(std, depth=30, width=WIDTH, relu=True, batch=256, seed=0):
    """Forward sizes of h, backward sizes of the slope at z, and weight-gradient sizes. One number per layer."""
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, std, (width, width)) for _ in range(depth)]
    h, inputs, masks, forward = rng.normal(size=(batch, width)), [], [], []
    for W in weights:
        inputs.append(h)
        z = h @ W
        mask = (z > 0) if relu else np.ones_like(z)
        h = z * mask
        masks.append(mask)
        forward.append(rms(h))
    slope = rng.normal(size=h.shape)               # a made-up slope of the loss at the last output, size about 1
    backward, weight_grad = [], []
    for W, x, mask in zip(reversed(weights), reversed(inputs), reversed(masks)):
        slope = slope * mask                       # back through ReLU: now the slope at z
        backward.append(rms(slope))
        weight_grad.append(rms(x.T @ slope / batch))
        slope = slope @ W.T                        # back through the matrix
    return forward, backward[::-1], weight_grad[::-1]


def print_sizes():
    settings = [("linear, spread 0.01", 0.01, False), ("ReLU, spread 0.01", 0.01, True),
                ("ReLU, Xavier", xavier_std(WIDTH, WIDTH), True), ("ReLU, He", he_std(WIDTH), True),
                ("ReLU, spread 0.2", 0.2, True)]
    for name, std, relu in settings:
        forward, backward, grad = signal_sizes(std, relu=relu)
        print(f"\n{name}\n{'layer':>5} {'signal':>10} {'slope':>10} {'weight grad':>12}")
        for i in (0, 9, 19, 29):
            print(f"{i + 1:>5} {forward[i]:>10.2e} {backward[i]:>10.2e} {grad[i]:>12.2e}")


# ---------- 3. The network, with a choice of start ----------
def deep_mlp(start, depth=DEPTH, width=WIDTH):
    """784 pixels in, 10 logits out, `depth` linear layers with ReLU between them."""
    sizes = [784] + [width] * (depth - 1) + [10]
    layers = [nn.Flatten()]
    for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        linear, last = nn.Linear(n_in, n_out), i == depth - 1
        if start == "small":
            nn.init.normal_(linear.weight, std=0.01)
            nn.init.zeros_(linear.bias)
        elif start == "he":                        # no ReLU follows the last layer, so its gain is 1
            nn.init.kaiming_normal_(linear.weight, nonlinearity="linear" if last else "relu")
            nn.init.zeros_(linear.bias)
        elif start != "default":                   # "default" keeps what nn.Linear chose
            raise ValueError(f"unknown start: {start}")
        layers += [linear] if last else [linear, nn.ReLU()]
    return nn.Sequential(*layers)


def probe(model, images, labels):
    """For each linear layer: size of its output, how much that output differs between images, size of its gradient."""
    outputs, hooks = [], []
    linears = [m for m in model if isinstance(m, nn.Linear)]
    for layer in linears:
        hooks.append(layer.register_forward_hook(lambda module, args, out: outputs.append(out.detach())))
    model.zero_grad()
    nn.functional.cross_entropy(model(images), labels).backward()
    for hook in hooks:
        hook.remove()
    rows = []
    for layer, out in zip(linears, outputs):
        rows.append((out.square().mean().sqrt().item(),
                     out.std(dim=0, correction=0).mean().item(),
                     layer.weight.grad.square().mean().sqrt().item()))
    model.zero_grad()
    return rows


# ---------- 4. Checks and training ----------
def check():
    # Section 5: He at width 100 is a variance of 0.02
    assert math.isclose(he_std(100), 0.1414, abs_tol=1e-4)
    torch.manual_seed(0)
    w = torch.empty(1000, 500)                     # shape (out, in): fan_in is 500
    assert abs(nn.init.kaiming_normal_(w, nonlinearity="relu").std().item() / he_std(500) - 1) < 0.01
    assert abs(nn.init.xavier_normal_(w).std().item() / xavier_std(500, 1000) - 1) < 0.01
    default = nn.Linear(500, 1000).weight.std().item()
    assert abs(default / math.sqrt(1 / (3 * 500)) - 1) < 0.01

    # Section 2: two equal hidden units stay equal after a step
    w, v = torch.tensor([0.5, 0.5], requires_grad=True), torch.tensor([1.0, 1.0], requires_grad=True)
    ((torch.relu(w * 2) @ v - 4) ** 2).backward()
    assert torch.allclose(w.grad, torch.tensor([-8.0, -8.0])) and torch.allclose(v.grad, torch.tensor([-4.0, -4.0]))
    print("all checks passed")


def train_all():
    from training_lab import evaluate, fashion_loaders, fit, pick_device, set_seed
    device, loss_fn = pick_device(), nn.CrossEntropyLoss()

    def run(start, rate, seed):
        set_seed(seed)
        train, val, test = fashion_loaders(seed=0)          # the same split for every run
        train.generator.manual_seed(seed)                   # but its own order of batches
        model = deep_mlp(start)
        images, labels = next(iter(val))
        rows = probe(model, images, labels)
        optimizer = torch.optim.SGD(model.parameters(), lr=rate)
        history = fit(model, train, val, loss_fn, optimizer, epochs=5, device=device)
        return model, test, rows, history

    for start in STARTS:
        best_rate, best_loss = None, math.inf
        for rate in RATES:
            history = run(start, rate, seed=0)[3]
            loss = min((x for x in history["val_loss"] if math.isfinite(x)), default=math.inf)
            print(f"{start:>8} rate {rate:<6} lowest validation loss {loss:.4f}")
            if best_rate is None or loss < best_loss:
                best_rate, best_loss = rate, loss
        scores = []
        for seed in SEEDS:
            model, test, rows, history = run(start, best_rate, seed)
            scores.append(evaluate(model, test, loss_fn, device)[1])
            if seed == SEEDS[0]:
                print(f"\n{start}, before training\n{'layer':>5} {'signal':>10} {'between':>10} {'weight grad':>12}")
                for i, (size, between, grad) in enumerate(rows, start=1):
                    print(f"{i:>5} {size:>10.2e} {between:>10.2e} {grad:>12.2e}")
                print("training loss per epoch:", [round(x, 4) for x in history["train_loss"]])
        print(f"{start:>8} rate {best_rate}, test accuracy per seed:", [round(s, 4) for s in scores], "\n")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command not in ("check", "sizes", "all"):
        sys.exit(__doc__)
    if command in ("check", "all"):
        check()
    if command in ("sizes", "all"):
        print_sizes()
    if command == "all":
        train_all()
