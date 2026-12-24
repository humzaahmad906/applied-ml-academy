"""Normalisation layers from scratch, for lesson 5.17. Only `check` has been run,
on 25 December 2026. The lesson quotes no results.

python code/norms_lab.py check     the hand sums, and our three layers against torch.nn (seconds, no data)
python code/norms_lab.py           check, then four networks at batch sizes 2, 16 and 128.
                              Downloads Fashion-MNIST through lesson 5.6's training_lab.py.
"""
import copy
import math
import sys

import torch
from torch import nn

KINDS = ("none", "batch", "layer", "rms")
BATCHES = (2, 16, 128)
RATES = (0.003, 0.01, 0.03, 0.1)     # the same four tries for every kind and batch size
SEEDS = (1, 2, 3, 4, 5)              # seed 0 is used only to choose the rate
IMAGES = 10_000
EPOCHS = 3


# ---------- 1. The layers ----------
class BatchNorm(nn.Module):
    """(B, C) or (B, C, H, W). One mean and one variance per feature or channel."""
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(num_features))             # learned scale
        self.bias = nn.Parameter(torch.zeros(num_features))              # learned shift
        self.register_buffer("running_mean", torch.zeros(num_features))  # saved, but not trained
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        axes = (0,) if x.dim() == 2 else (0, 2, 3)                       # everything except the channels
        shape = (1, -1) if x.dim() == 2 else (1, -1, 1, 1)
        if self.training:
            n = x.numel() // x.shape[1]                                  # how many values go into each mean
            if n < 2:
                raise ValueError("BatchNorm needs more than one value per channel in training mode")
            mean = x.mean(axes)
            var = x.var(axes, correction=0)
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)             # old + momentum * (new - old)
                self.running_var.lerp_(var * n / (n - 1), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        x = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
        return x * self.weight.view(shape) + self.bias.view(shape)


class LayerNorm(nn.Module):
    """(..., C). Each row uses its own mean and variance, in both modes."""
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))
        self.bias = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, correction=0, keepdim=True)
        return (x - mean) / torch.sqrt(var + self.eps) * self.weight + self.bias


class RMSNorm(nn.Module):
    """(..., C). Divide each row by its root mean square. No mean, no shift."""
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return x / torch.sqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


# ---------- 2. A frozen backbone ----------
def freeze_batchnorm(model):
    """Stop training the BatchNorm layers AND stop their running averages. Call it after every model.train()."""
    for module in model.modules():
        if isinstance(module, (BatchNorm, nn.modules.batchnorm._BatchNorm)):
            module.eval()
            module.requires_grad_(False)


# ---------- 3. Checks ----------
def close(a, b, tol=1e-3):
    b = torch.as_tensor(b)
    assert torch.allclose(a, b, atol=tol), (a, b)


def check():
    rows = torch.tensor([[1.0, 10.0], [3.0, 20.0]])
    batchnorm = BatchNorm(2)
    close(batchnorm(rows), [[-1.0, -1.0], [1.0, 1.0]])
    close(LayerNorm(2)(rows), [[-1.0, 1.0], [-1.0, 1.0]])
    close(batchnorm.running_mean, [0.2, 1.5])
    close(batchnorm.running_var, [1.1, 5.9])
    batchnorm.eval()
    close(batchnorm(rows[:1]), [[0.763, 3.499]])

    row = torch.tensor([1.0, 2.0, 3.0, 6.0])
    close(LayerNorm(4)(row), [-1.069, -0.535, 0.0, 1.604])
    close(RMSNorm(4)(row), [0.283, 0.566, 0.849, 1.697])

    # The same image in two batches: training mode gives two answers, evaluation mode gives one
    layer = BatchNorm(1)
    first, second = layer(torch.tensor([[3.0], [1.0]]))[0], layer(torch.tensor([[3.0], [5.0]]))[0]
    close(first, [1.0])
    close(second, [-1.0])
    layer.eval()
    close(layer(torch.tensor([[3.0], [1.0]]))[0], layer(torch.tensor([[3.0], [5.0]]))[0].detach(), 0)

    # Against PyTorch: three training steps, then evaluation mode, for flat input and for images
    torch.manual_seed(0)
    for ours, theirs, shape in [(BatchNorm(6), nn.BatchNorm1d(6), (8, 6)),
                                (BatchNorm(6), nn.BatchNorm2d(6), (8, 6, 5, 5)),
                                (LayerNorm(6), nn.LayerNorm(6), (8, 6)),
                                (RMSNorm(6), nn.RMSNorm(6, eps=1e-5), (8, 6))]:
        for _ in range(3):
            x = torch.randn(shape) * 3 + 2
            a, b = x.clone().requires_grad_(), x.clone().requires_grad_()
            out_a, out_b = ours(a), theirs(b)
            close(out_a, out_b, 1e-5)
            pull = torch.randn(shape)                    # any slope at the output, to compare the way back
            out_a.backward(pull)
            out_b.backward(pull)
            close(a.grad, b.grad, 1e-5)
        ours.eval(), theirs.eval()
        close(ours(x), theirs(x), 1e-5)

    # A frozen BatchNorm keeps its running averages
    model = nn.Sequential(nn.Linear(6, 6), BatchNorm(6)).train()
    freeze_batchnorm(model)
    before = model[1].running_mean.clone()
    model(torch.randn(8, 6))
    close(model[1].running_mean, before, 0)
    print("all checks passed")


# ---------- 4. The experiment ----------
def mlp(kind, width=128, hidden=4):
    make = {"batch": BatchNorm, "layer": LayerNorm, "rms": RMSNorm}
    layers, n_in = [nn.Flatten()], 784
    for _ in range(hidden):
        layers.append(nn.Linear(n_in, width))            # the bias is kept, so all four networks have it
        if kind != "none":
            layers.append(make[kind](width))
        layers.append(nn.ReLU())
        n_in = width
    return nn.Sequential(*layers, nn.Linear(n_in, 10))


@torch.no_grad()
def accuracy_in_training_mode(model, loader, device):
    """What you would get if you forgot eval(). Works on a copy, because the running averages move."""
    model = copy.deepcopy(model).train()
    right = seen = 0
    for images, labels in loader:
        right += (model(images.to(device)).argmax(1).cpu() == labels).sum().item()
        seen += len(labels)
    return right / seen


def experiment():
    from training_lab import evaluate, fashion_loaders, fit, pick_device, set_seed
    device, loss_fn = pick_device(), nn.CrossEntropyLoss()

    def run(kind, batch_size, rate, seed):
        set_seed(seed)
        train, val, test = fashion_loaders(batch_size=batch_size, seed=0, limit=IMAGES)   # one split for all
        train.generator.manual_seed(seed)                                                 # own batch order
        model = mlp(kind)
        optimizer = torch.optim.SGD(model.parameters(), lr=rate)
        history = fit(model, train, val, loss_fn, optimizer, epochs=EPOCHS, device=device)
        return model, test, min((x for x in history["val_loss"] if math.isfinite(x)), default=math.inf)

    for batch_size in BATCHES:
        print(f"\nbatch size {batch_size}")
        for kind in KINDS:
            losses = {rate: run(kind, batch_size, rate, seed=0)[2] for rate in RATES}
            rate = min(losses, key=losses.get)
            scores, forgotten = [], []
            for seed in SEEDS:
                model, test, _ = run(kind, batch_size, rate, seed)
                scores.append(round(evaluate(model, test, loss_fn, device)[1], 4))
                if kind == "batch":
                    forgotten.append(round(accuracy_in_training_mode(model, test, device), 4))
            print(f"{kind:>6} rate {rate:<6} test accuracy per seed {scores}")
            if forgotten:
                print(f"{'':>6} the same networks without eval() {forgotten}")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command not in ("check", "all"):
        sys.exit(__doc__)
    check()
    if command == "all":
        experiment()
