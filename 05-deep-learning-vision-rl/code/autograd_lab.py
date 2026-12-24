"""A gradient engine from scratch, and how to check it. All commands were run on 25 December 2026.

    python code/autograd_lab.py hand      the sums from the lesson, checked in PyTorch
    python code/autograd_lab.py nudge     error of a nudged slope against the size of the nudge
    python code/autograd_lab.py cost      time for all slopes: one backward pass or many nudges
"""
import math
import random
import sys
import time

import numpy as np


# ---------- 1. The engine ----------
class Value:
    """A number that remembers how it was made."""

    def __init__(self, data, parents=()):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents          # ((parent, local slope), ...)

    def __add__(self, other):
        other = as_value(other)
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        other = as_value(other)
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def __pow__(self, k):               # k is a plain number
        return Value(self.data ** k, ((self, k * self.data ** (k - 1)),))

    def relu(self):
        return Value(max(0.0, self.data), ((self, 1.0 if self.data > 0 else 0.0),))

    def exp(self):
        out = math.exp(self.data)
        return Value(out, ((self, out),))

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -as_value(other)

    def __rsub__(self, other):
        return as_value(other) - self

    __radd__ = __add__
    __rmul__ = __mul__

    def backward(self):
        order = inputs_first(self)
        for node in order:
            if node.parents:            # leaves keep their old slope, results do not
                node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            for parent, slope in node.parents:
                parent.grad += slope * node.grad


def as_value(x):
    return x if isinstance(x, Value) else Value(x)


def inputs_first(root):
    """Every node that `root` depends on, each one after all of its own parents."""
    order, seen, stack = [], set(), [(root, False)]
    while stack:
        node, parents_done = stack.pop()
        if parents_done:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            stack.extend((parent, False) for parent, _ in node.parents)
    return order


# ---------- 2. The check ----------
def engine_gradient(f, xs):
    leaves = [Value(x) for x in xs]
    f(*leaves).backward()
    return [leaf.grad for leaf in leaves]


def nudged_gradient(f, xs, size=1e-5):
    """Central difference: two runs of f for each input."""
    grads = []
    for i in range(len(xs)):
        up, down = list(xs), list(xs)
        up[i] += size
        down[i] -= size
        rise = f(*map(Value, up)).data - f(*map(Value, down)).data
        grads.append(rise / (2 * size))
    return grads


def relative_error(a, b):
    return abs(a - b) / max(abs(a) + abs(b), 1e-12)


# ---------- 3. The two sums from the lesson ----------
def small_sum(a, b):
    return a * b + a


def small_network(w1, b1, w2, b2, x=2.0, y=4.0):
    h = (w1 * x + b1).relu()
    o = w2 * h + b2
    return (o - y) ** 2


def lab_hand():
    import torch

    for f, xs in ((small_sum, [2.0, 3.0]), (small_network, [0.5, 1.0, 3.0, -1.0])):
        leaves = [torch.tensor(x, dtype=torch.float64, requires_grad=True) for x in xs]
        out = f(*leaves)
        out.backward()
        print(f.__name__, "value", f(*map(Value, xs)).data)
        print("  engine ", engine_gradient(f, xs))
        print("  nudged ", nudged_gradient(f, xs))
        print("  PyTorch", [leaf.grad.item() for leaf in leaves])

    a, b = Value(2.0), Value(3.0)
    for _ in range(2):
        small_sum(a, b).backward()
    print("two passes without clearing:", a.grad, b.grad)


# ---------- 4. How big should the nudge be? ----------
def lab_nudge():
    """f(x) = x^2 e^x at 50 random points, where the true slope is (x^2 + 2x) e^x."""
    points = np.random.default_rng(0).uniform(0.5, 2.0, size=50)
    print("size      one-sided 64   central 64     central 32")
    for power in range(1, 13):
        size = 10.0 ** -power
        row = []
        for kind, dtype in (("one-sided", np.float64), ("central", np.float64),
                            ("central", np.float32)):
            x, h = points.astype(dtype), dtype(size)
            f = lambda t: t * t * np.exp(t)
            if kind == "central":
                slope = (f(x + h) - f(x - h)) / (2 * h)
            else:
                slope = (f(x + h) - f(x)) / h
            true = (points ** 2 + 2 * points) * np.exp(points)
            row.append(np.median(np.abs(slope - true) / true))
        print(f"1e-{power:02d}  " + "   ".join(f"{v:12.2e}" for v in row))


# ---------- 5. What does each method cost? ----------
def network_loss(params, inputs, hidden):
    """One hidden ReLU layer, one output, squared error against 1."""
    width = len(inputs)
    out = Value(0.0)
    for j in range(hidden):
        unit = params[j * (width + 2): (j + 1) * (width + 2)]
        score = unit[width]
        for w, x in zip(unit[:width], inputs):
            score = score + w * x
        out = out + unit[width + 1] * score.relu()
    return (out - 1.0) ** 2


def lab_cost():
    rng = random.Random(0)
    inputs = [rng.gauss(0, 1) for _ in range(8)]
    for hidden in (2, 4, 8, 16, 32):
        xs = [rng.gauss(0, 0.5) for _ in range(hidden * (len(inputs) + 2))]
        f = lambda *params: network_loss(params, inputs, hidden)

        start = time.perf_counter()
        f(*map(Value, xs))
        forward = time.perf_counter() - start

        start = time.perf_counter()
        exact = engine_gradient(f, xs)
        engine = time.perf_counter() - start

        start = time.perf_counter()
        nudged = nudged_gradient(f, xs)
        nudging = time.perf_counter() - start

        worst = max(relative_error(a, b) for a, b in zip(exact, nudged))
        print(f"{len(xs)} parameters: engine {engine / forward:.1f} forward passes, "
              f"nudging {nudging / forward:.1f}, largest relative error {worst:.1e}")


if __name__ == "__main__":
    labs = {"hand": lab_hand, "nudge": lab_nudge, "cost": lab_cost}
    if len(sys.argv) != 2 or sys.argv[1] not in labs:
        sys.exit(__doc__)
    labs[sys.argv[1]]()
