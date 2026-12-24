"""Finding faults in a training run, for lesson 5.18. Only `check` has been run,
on 25 December 2026. The lesson quotes no results.

python code/broken_training_lab.py check        the hand sums, and our clip against PyTorch's (seconds, no data)
python code/broken_training_lab.py              a healthy run and five faults, each with the same checks and its curves
python code/broken_training_lab.py mystery 7    the same report for one run, without saying which fault it has
python code/broken_training_lab.py reveal 7     the answer
The runs download Fashion-MNIST through lesson 5.6's training_lab.py.
"""
import copy
import math
import random
import sys

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FAULTS = ("healthy", "high rate", "shuffled labels", "uncleared gradients", "double softmax", "no eval mode")
RATE = 0.1
EPOCHS = 5
IMAGES = 10_000


# ---------- 1. Gradient size and clipping ----------
def gradient_norm(parameters):
    """Length of all gradients together, as if they were one long list."""
    return math.sqrt(sum(p.grad.square().sum().item() for p in parameters if p.grad is not None))


def clip(parameters, max_norm):
    """Scale all gradients by one number, so that their joint length is at most max_norm. Returns the old length."""
    parameters = list(parameters)
    norm = gradient_norm(parameters)
    if not math.isfinite(norm):
        raise FloatingPointError(f"gradient norm is {norm}")      # scaling cannot repair this
    if norm > max_norm:
        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(max_norm / norm)
    return norm


# ---------- 2. The parts of a run ----------
def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Dropout(0.3),
                         nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, 10))


def double_softmax(outputs, labels):
    return F.cross_entropy(outputs.softmax(dim=1), labels)        # the fault: cross_entropy applies softmax itself


def settings(fault):
    """Learning rate, loss, whether gradients are cleared, whether scoring uses evaluation mode."""
    return {"rate": RATE * 50 if fault == "high rate" else RATE,
            "loss_fn": double_softmax if fault == "double softmax" else F.cross_entropy,
            "clear": fault != "uncleared gradients",
            "eval_mode": fault != "no eval mode"}


def train_step(model, images, labels, optimizer, loss_fn, clear=True):
    """One update. Returns the loss before it and the length of the gradient. Does not change the mode."""
    if clear:
        optimizer.zero_grad()
    loss = loss_fn(model(images), labels)
    loss.backward()
    norm = gradient_norm(model.parameters())
    optimizer.step()
    return loss.item(), norm


@torch.no_grad()
def predict(model, images, eval_mode=True):
    was_training = model.training
    model.train(not eval_mode)
    outputs = model(images)
    model.train(was_training)
    return outputs


# ---------- 3. The checks ----------
def label_signal(images, labels, classes=10, rounds=20):
    """How far apart are the average images of the classes, compared with random labels? About 1 means no relation."""
    flat = images.flatten(1)
    generator = torch.Generator().manual_seed(0)

    def spread(y):
        means = torch.stack([flat[y == c].mean(0) for c in range(classes) if (y == c).any()])
        return means.var(0, correction=0).mean().item()

    by_luck = [spread(labels[torch.randperm(len(labels), generator=generator)]) for _ in range(rounds)]
    return spread(labels) / (sum(by_luck) / rounds)


def fit_one_batch(model, images, labels, rate, loss_fn, clear, steps=300):
    """Losses while the model studies one batch. Evaluation mode, so that dropout cannot get in the way."""
    model = copy.deepcopy(model).eval()
    optimizer = torch.optim.SGD(model.parameters(), lr=rate)
    return [train_step(model, images, labels, optimizer, loss_fn, clear)[0] for _ in range(steps)]


def drop_ratio(model, images, labels, rate, loss_fn):
    """Real fall of the loss in one step of plain descent, divided by the fall that the gradient promises."""
    model = copy.deepcopy(model).eval()
    model.zero_grad()
    optimizer = torch.optim.SGD(model.parameters(), lr=rate)
    before, norm = train_step(model, images, labels, optimizer, loss_fn)
    after = loss_fn(model(images), labels).item()
    return (before - after) / (rate * norm ** 2)


def gradient_growth(model, images, labels, loss_fn, clear):
    """The same batch twice with rate 0. The gradient must have the same length both times."""
    model = copy.deepcopy(model).eval()
    model.zero_grad()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    first, second = (train_step(model, images, labels, optimizer, loss_fn, clear)[1] for _ in range(2))
    return second / first


def disagreement(model, images, eval_mode):
    """Largest change in any output when the same images are scored whole, and again in two halves."""
    model = copy.deepcopy(model)
    half = len(images) // 2
    whole = predict(model, images, eval_mode)
    halves = torch.cat([predict(model, images[:half], eval_mode), predict(model, images[half:], eval_mode)])
    return (whole - halves).abs().max().item()


def layer_table(model, images, labels, rate, loss_fn):
    """For each weight matrix: size of the weights, size of the gradient, and update size over weight size."""
    model = copy.deepcopy(model).eval()
    model.zero_grad()
    old = {name: p.detach().clone() for name, p in model.named_parameters()}
    train_step(model, images, labels, torch.optim.SGD(model.parameters(), lr=rate), loss_fn)
    rows = []
    for name, p in model.named_parameters():
        if p.dim() > 1:
            size = old[name].square().mean().sqrt().item()
            update = (p.detach() - old[name]).square().mean().sqrt().item()
            rows.append((name, size, p.grad.square().mean().sqrt().item(), update / size))
    return rows


def first_bad_layer(model, images):
    """Name of the first layer whose output holds inf or NaN, or None."""
    bad, hooks = [], []
    for name, layer in model.named_modules():
        if not list(layer.children()):                            # only layers that hold no other layers
            hooks.append(layer.register_forward_hook(
                lambda module, args, out, name=name: None if out.isfinite().all() else bad.append(name)))
    with torch.no_grad():
        model(images)
    for hook in hooks:
        hook.remove()
    return bad[0] if bad else None


# ---------- 4. One run with its report ----------
def gather(loader):
    images, labels = zip(*loader)
    return torch.cat(images), torch.cat(labels)


def report(fault, seed=0):
    from training_lab import evaluate, fashion_loaders, pick_device, set_seed
    device, s = pick_device(), settings(fault)
    train, val, _ = fashion_loaders(seed=0, limit=IMAGES)         # the test images are not needed here
    images, labels = gather(train)
    if fault == "shuffled labels":
        labels = labels[torch.randperm(len(labels), generator=torch.Generator().manual_seed(seed))]
    set_seed(seed)
    loader = DataLoader(TensorDataset(images, labels), batch_size=128, shuffle=True)
    model = mlp().to(device)
    x, y = images[:32].to(device), labels[:32].to(device)
    checked = s["rate"], s["loss_fn"]

    print(f"batch: shape {tuple(x.shape)}, type {x.dtype}, from {x.min().item():.2f} to {x.max().item():.2f}, "
          f"labels {y[:10].tolist()}")
    print(f"label signal          {label_signal(images, labels):.2f}")
    print(f"starting loss         {s['loss_fn'](predict(model, x), y).item():.3f}   (ln 10 = {math.log(10):.3f})")
    losses = fit_one_batch(model, x, y, *checked, s["clear"])
    print(f"one batch, 300 steps  lowest {min(losses):.4f}, highest {max(losses):.4f}, last {losses[-1]:.4f}")
    print(f"drop ratio            {drop_ratio(model, x, y, *checked):.3f}, and "
          f"{drop_ratio(model, x, y, s['rate'] / 100, s['loss_fn']):.3f} at a hundredth of the rate")
    print(f"gradient growth       {gradient_growth(model, x, y, s['loss_fn'], s['clear']):.3f}")
    print(f"disagreement          {disagreement(model, x, s['eval_mode']):.6f}")
    for name, size, grad, ratio in layer_table(model, x, y, *checked):
        print(f"  {name:<10} weights {size:.4f}  gradient {grad:.2e}  update/weights {ratio:.2e}")

    optimizer = torch.optim.SGD(model.parameters(), lr=s["rate"])
    for epoch in range(EPOCHS):
        model.train()
        steps = [train_step(model, a.to(device), b.to(device), optimizer, s["loss_fn"], s["clear"]) for a, b in loader]
        train_loss = sum(loss for loss, _ in steps) / len(steps)
        val_images, val_labels = gather(val)
        outputs = predict(model, val_images.to(device), s["eval_mode"]).cpu()
        val_loss = s["loss_fn"](outputs, val_labels).item()
        val_score = (outputs.argmax(1) == val_labels).float().mean().item()
        print(f"epoch {epoch}: train loss {train_loss:.4f}, validation loss {val_loss:.4f}, accuracy {val_score:.4f}, "
              f"largest gradient norm {max(norm for _, norm in steps):.3g}")
    return evaluate(model, val, F.cross_entropy, device)          # scored correctly, whatever the fault


# ---------- 5. Checks of the lesson's sums ----------
def check():
    # Clipping (3, 4, 12) to 6.5, as two parameters that share one norm
    a, b = nn.Parameter(torch.zeros(2)), nn.Parameter(torch.zeros(1))
    a.grad, b.grad = torch.tensor([3.0, 4.0]), torch.tensor([12.0])
    assert clip([a, b], 6.5) == 13.0
    assert torch.allclose(a.grad, torch.tensor([1.5, 2.0])) and torch.allclose(b.grad, torch.tensor([6.0]))

    # Our clip against PyTorch's, once when it must act and once when it must not
    torch.manual_seed(0)
    x, y = torch.rand(16, 1, 28, 28), torch.randint(0, 10, (16,))
    ours = mlp().eval()
    F.cross_entropy(ours(x), y).backward()
    theirs = copy.deepcopy(ours)
    for p, q in zip(ours.parameters(), theirs.parameters()):
        q.grad = p.grad.clone()
    for max_norm in (0.1, 1000.0):
        assert math.isclose(clip(ours.parameters(), max_norm),
                            nn.utils.clip_grad_norm_(theirs.parameters(), max_norm).item(), rel_tol=1e-4)
        assert all(torch.allclose(p.grad, q.grad, rtol=1e-3) for p, q in zip(ours.parameters(), theirs.parameters()))

    # Two softmaxes: the loss lives between these two values
    perfect, worst = torch.zeros(1, 10), torch.zeros(1, 10)
    perfect[0, 3], worst[0, 4] = 1000.0, 1000.0
    label = torch.tensor([3])
    assert math.isclose(double_softmax(perfect, label).item(), math.log(1 + 9 / math.e), abs_tol=1e-4)
    assert math.isclose(double_softmax(worst, label).item(), math.log(math.e + 9), abs_tol=1e-4)

    # Two of the checks on a network with made-up data
    model = mlp()
    assert math.isclose(gradient_growth(model, x, y, F.cross_entropy, clear=True), 1.0, rel_tol=1e-4)
    assert math.isclose(gradient_growth(model, x, y, F.cross_entropy, clear=False), 2.0, rel_tol=1e-4)
    assert disagreement(model, x, eval_mode=True) < 1e-4 < disagreement(model, x, eval_mode=False)

    # A bad number in layer 4 is found there and not earlier
    assert first_bad_layer(model, x) is None
    with torch.no_grad():
        model[4].bias[0] = math.inf
    assert first_bad_layer(model, x) == "4"

    # Section 2: a home-made cross-entropy that breaks, and the safe one
    logits = torch.tensor([[110.0, 0.0]], requires_grad=True)
    (-torch.log(torch.softmax(logits, 1)[0, 1])).backward()
    assert logits.grad.isnan().any()
    assert math.isclose(F.cross_entropy(logits, torch.tensor([1])).item(), 110.0)
    print("all checks passed")


def mystery(number):
    return random.Random(number).choice(FAULTS)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "all"
    if command == "check":
        check()
    elif command in ("mystery", "reveal") and len(sys.argv) == 3 and sys.argv[2].isdigit():
        fault = mystery(int(sys.argv[2]))
        print(fault) if command == "reveal" else report(fault, seed=int(sys.argv[2]))
    elif command == "all":
        check()
        for fault in FAULTS:
            print(f"\n===== {fault} =====")
            loss, score = report(fault)
            print(f"scored correctly at the end: loss {loss:.4f}, accuracy {score:.4f}")
    else:
        sys.exit(__doc__)
