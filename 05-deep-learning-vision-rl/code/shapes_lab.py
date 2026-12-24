"""Lesson 5.5: shapes, strides and six broken functions. `check` and `trace` were run on 25 December 2026.

    python code/shapes_lab.py check      # every broken function next to its repair
    python code/shapes_lab.py quiz       # predict shapes, then see which kind you miss
    python code/shapes_lab.py trace      # the shape after every layer of a small model

Needs: torch. Downloads nothing.
"""

import argparse
from collections import Counter

import torch
from torch import nn


# ---------- a shape check you can read ----------

def expect(tensor, spec, **known):
    """Check a shape such as "B 1 28 28". Numbers must match. A name stands for
    any size, but the same size everywhere. Returns the names with their sizes."""
    names = spec.split()
    shape = tuple(tensor.shape)
    problem = f"expected ({', '.join(names)}) with {known}, got {shape}"
    if len(names) != len(shape):
        raise ValueError(f"{problem}: {len(names)} axes expected, {len(shape)} found")
    sizes = dict(known)
    for axis, (name, size) in enumerate(zip(names, shape)):
        wanted = int(name) if name.isdigit() else sizes.setdefault(name, size)
        if wanted != size:
            raise ValueError(f"{problem}: axis {axis} should be {wanted}")
    return sizes


# ---------- strides ----------

def can_merge(tensor, axis):
    """Can `view` join this axis with the next one, without copying?"""
    return tensor.stride(axis) == tensor.stride(axis + 1) * tensor.size(axis + 1)


# ---------- six broken functions and their repairs ----------

def mse_broken(pred, target):                    # pred (B, 1), target (B,)
    return ((pred - target) ** 2).mean()


def mse_fixed(pred, target):
    sizes = expect(pred, "B 1")
    expect(target, "B", **sizes)
    return ((pred.squeeze(1) - target) ** 2).mean()


def classify_broken(images, weight):             # images (B, 1, 28, 28), weight (784, 10)
    return images @ weight


def classify_fixed(images, weight):
    expect(images, "B 1 28 28")
    return images.flatten(start_dim=1) @ weight


def columns_broken(x):                           # (R, C) -> all of column 0, then column 1, ...
    return x.T.view(-1)


def columns_fixed(x):
    return x.T.reshape(-1)


def channels_first_broken(photo):                # (H, W, 3) -> (3, H, W)
    height, width, channels = photo.shape
    return photo.reshape(channels, height, width)


def channels_first_fixed(photo):
    expect(photo, "H W 3")
    return photo.permute(2, 0, 1)


def row_shares_broken(x):                        # (R, C), every row should add up to 1
    return x / x.sum(dim=1)


def row_shares_fixed(x):
    return x / x.sum(dim=1, keepdim=True)


def picked_broken(logp, labels):                 # (B, C) and (B,) -> (B,)
    return logp[:, labels]


def picked_fixed(logp, labels):
    sizes = expect(logp, "B C")
    expect(labels, "B", **sizes)
    return logp.gather(1, labels.unsqueeze(1)).squeeze(1)


def check():
    torch.manual_seed(0)
    values = torch.tensor([1.0, 2.0, 3.0])
    square = torch.tensor([[1.0, 3.0], [1.0, 1.0]])
    logp = torch.log_softmax(torch.randn(4, 3), dim=1)
    labels = torch.tensor([2, 0, 1, 1])
    cases = [
        ("squared error", mse_broken, mse_fixed, (values.unsqueeze(1), values)),
        ("flatten", classify_broken, classify_fixed, (torch.randn(32, 1, 28, 28), torch.randn(784, 10))),
        ("column order", columns_broken, columns_fixed, (torch.arange(6).reshape(2, 3),)),
        ("channels first", channels_first_broken, channels_first_fixed, (torch.arange(12).reshape(2, 2, 3),)),
        ("row shares", row_shares_broken, row_shares_fixed, (square,)),
        ("pick a column", picked_broken, picked_fixed, (logp, labels)),
    ]
    for name, broken, fixed, args in cases:
        print(f"\n== {name}: inputs {[tuple(a.shape) for a in args]}")
        for label, function in (("broken", broken), ("fixed", fixed)):
            try:
                out = function(*args)
                shown = out.tolist() if out.numel() <= 12 else "(too long to show)"
                print(f"{label:>7}: shape {tuple(out.shape)} {shown}")
            except (RuntimeError, IndexError, ValueError) as error:
                print(f"{label:>7}: {type(error).__name__}: {error}")


# ---------- the quiz ----------

QUIZ = [   # kind, code as shown, function
    ("broadcast", "zeros(8, 1) + zeros(8)", lambda: torch.zeros(8, 1) + torch.zeros(8)),
    ("broadcast", "zeros(8, 3, 32, 32) - zeros(3, 1, 1)", lambda: torch.zeros(8, 3, 32, 32) - torch.zeros(3, 1, 1)),
    ("broadcast", "zeros(8, 3) + zeros(8)", lambda: torch.zeros(8, 3) + torch.zeros(8)),
    ("reduce", "zeros(8, 3, 32, 32).mean(dim=(2, 3))", lambda: torch.zeros(8, 3, 32, 32).mean(dim=(2, 3))),
    ("reduce", "zeros(8, 10).argmax(dim=1)", lambda: torch.zeros(8, 10).argmax(dim=1)),
    ("reduce", "zeros(8, 10).sum(dim=1, keepdim=True)", lambda: torch.zeros(8, 10).sum(dim=1, keepdim=True)),
    ("index", "zeros(8, 10)[:, 0]", lambda: torch.zeros(8, 10)[:, 0]),
    ("index", "zeros(8, 10)[:, 0:1]", lambda: torch.zeros(8, 10)[:, 0:1]),
    ("index", "zeros(8, 10)[:, zeros(8).long()]", lambda: torch.zeros(8, 10)[:, torch.zeros(8).long()]),
    ("product", "zeros(8, 5, 4) @ zeros(4, 6)", lambda: torch.zeros(8, 5, 4) @ torch.zeros(4, 6)),
    ("product", "zeros(8, 5, 4) @ zeros(8, 4)", lambda: torch.zeros(8, 5, 4) @ torch.zeros(8, 4)),
    ("product", "zeros(8, 5, 4) @ zeros(8, 4, 1)", lambda: torch.zeros(8, 5, 4) @ torch.zeros(8, 4, 1)),
    ("rearrange", "zeros(8, 32, 32, 3).permute(0, 3, 1, 2)", lambda: torch.zeros(8, 32, 32, 3).permute(0, 3, 1, 2)),
    ("rearrange", "zeros(8, 3, 32, 32).flatten(start_dim=1)", lambda: torch.zeros(8, 3, 32, 32).flatten(start_dim=1)),
    ("rearrange", "zeros(8, 6).view(8, 2, -1)", lambda: torch.zeros(8, 6).view(8, 2, -1)),
]


def true_answer(function):
    try:
        return " ".join(str(size) for size in function().shape)
    except (RuntimeError, IndexError):
        return "error"


def quiz():
    print("Type the shape as numbers with spaces, such as 8 3, or the word error.")
    missed = Counter()
    for kind, code, function in QUIZ:
        answer = input(f"\n{code}\n> ").strip().lower().strip("()").replace(",", " ")
        truth = true_answer(function)
        if " ".join(answer.split()) == truth:
            print("right")
        else:
            missed[kind] += 1
            print("no, it is:", truth)
    print("\nmissed per kind:", dict(missed) or "none")


# ---------- shapes inside a model ----------

def trace(model, x):
    """The output shape of every layer that has no layers inside it."""
    rows = []

    def make_hook(name):
        def hook(module, inputs, output):
            rows.append((name, type(module).__name__, tuple(output.shape)))
        return hook

    handles = [layer.register_forward_hook(make_hook(name))
               for name, layer in model.named_modules() if not list(layer.children())]
    try:
        with torch.no_grad():
            model(x)
    finally:                                     # also after an error: show how far it got
        for handle in handles:
            handle.remove()
        for name, kind, shape in rows:
            print(f"{name:<6} {kind:<10} {shape}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["check", "quiz", "trace"])
    part = parser.parse_args().part
    if part == "check":
        check()
    elif part == "quiz":
        quiz()
    else:
        model = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                              nn.Flatten(), nn.Linear(8 * 14 * 14, 10))
        trace(model, torch.zeros(4, 1, 28, 28))


if __name__ == "__main__":
    main()
