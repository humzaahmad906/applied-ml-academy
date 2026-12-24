"""This script has not been run yet. Only its small functions were tried on toy inputs.

Lesson 1.12: shapes, shares and distances.

    uv run --with numpy code/broadcasting_lab.py loss
    uv run --with numpy code/broadcasting_lab.py rule
    uv run --with numpy code/broadcasting_lab.py shares
    uv run --with numpy code/broadcasting_lab.py memory
"""
import itertools
import sys
import time
import tracemalloc

import numpy as np

SEED = 7
CATEGORIES = ["food", "transport", "home", "fun"]
# (day in March, category, cents): the eight lines of the course
SPENDING = [
    (1, "food", 1250), (2, "transport", 300), (2, "food", 480), (5, "home", 6400),
    (8, "food", 2130), (9, "transport", 300), (14, "fun", 1500), (20, "food", 640),
]


# ---------- 1. The loss that lies ----------
def loose_mse(predictions, targets):
    return ((predictions - targets) ** 2).mean()


def strict_mse(predictions, targets):
    if predictions.shape != targets.shape:
        raise ValueError(f"shapes differ: {predictions.shape} and {targets.shape}")
    return ((predictions - targets) ** 2).mean()


def show_loss():
    predictions = np.array([[1.0], [2.0], [3.0]])
    targets = np.array([1.0, 2.0, 4.0])
    print("shape of the difference:", (predictions - targets).shape)
    print("loose:", loose_mse(predictions, targets))
    print("strict, after reshape:", strict_mse(predictions.reshape(-1), targets))


# ---------- 2. The rule ----------
def broadcast_shape(a, b):
    """The shape of a combined with b, or ValueError when they do not fit."""
    axes = max(len(a), len(b))
    a = (1,) * (axes - len(a)) + tuple(a)
    b = (1,) * (axes - len(b)) + tuple(b)
    result = []
    for x, y in zip(a, b):
        if x == y or y == 1:
            result.append(x)
        elif x == 1:
            result.append(y)
        else:
            raise ValueError(f"sizes {x} and {y} do not fit")
    return tuple(result)


def shape_or_none(function, a, b):
    try:
        return function(a, b)
    except ValueError:
        return None


def check_rule():
    """Compare with NumPy on every pair of shapes with up to 3 axes and sizes 0 to 3."""
    shapes = [s for axes in range(4) for s in itertools.product(range(4), repeat=axes)]
    pairs = list(itertools.product(shapes, repeat=2))
    different = [
        (a, b) for a, b in pairs
        if shape_or_none(broadcast_shape, a, b) != shape_or_none(np.broadcast_shapes, a, b)
    ]
    print("pairs checked:", len(pairs), " different answers:", len(different), different[:5])


# ---------- 3. Category by week ----------
def week_table(spending, categories=CATEGORIES, weeks=4):
    """Rows are categories, columns are weeks. Days 1 to 7 are week 0."""
    table = np.zeros((len(categories), weeks), dtype=np.int64)
    rows = np.array([categories.index(category) for _, category, _ in spending])
    columns = np.array([(day - 1) // 7 for day, _, _ in spending])
    cents = np.array([amount for _, _, amount in spending])
    np.add.at(table, (rows, columns), cents)
    return table


def shares(table, axis):
    """Divide by the total along one axis. Where the total is zero, the share is nan."""
    totals = table.sum(axis=axis, keepdims=True)
    empty = np.full(table.shape, np.nan)
    return np.divide(table, totals, out=empty, where=totals != 0)


def show_shares():
    np.set_printoptions(precision=3, suppress=True)
    table = week_table(SPENDING)
    print("cents, rows are", CATEGORIES)
    print(table)
    print("share of each week:")
    print(shares(table, axis=0))
    print("share of each category:")
    print(shares(table, axis=1))
    print("share of each category, without keepdims:")
    print(table / table.sum(axis=1))
    food = shares(table, axis=0)[0]
    print("food, mean over weeks with spending:", np.nanmean(food))
    print("food, empty week counted as zero:", np.nan_to_num(food).mean())
    print("food, share of all money:", table[0].sum() / table.sum())


# ---------- 4. All pairs of distances ----------
def distances(a, b):
    """a is (m, d), b is (n, d), the result is (m, n)."""
    difference = a[:, None, :] - b[None, :, :]
    return np.sqrt((difference ** 2).sum(axis=2))


def distances_in_chunks(a, b, rows=100):
    result = np.empty((len(a), len(b)))
    for start in range(0, len(a), rows):
        stop = start + rows
        result[start:stop] = distances(a[start:stop], b)
    return result


def measure(function, *arguments):
    """Return the result, the peak memory in megabytes, and the seconds."""
    start = time.perf_counter()
    function(*arguments)
    seconds = time.perf_counter() - start
    tracemalloc.start()
    result = function(*arguments)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return result, peak / 1e6, seconds


def show_memory():
    rng = np.random.default_rng(SEED)
    a = rng.normal(size=(1_000, 20))
    b = rng.normal(size=(1_000, 20))
    whole, peak, seconds = measure(distances, a, b)
    print(f"all at once     peak {peak:8.1f} MB  {seconds:.4f} s")
    for rows in (500, 100, 10, 1):
        part, peak, seconds = measure(distances_in_chunks, a, b, rows)
        assert np.allclose(whole, part)
        print(f"{rows:>4} rows a time  peak {peak:8.1f} MB  {seconds:.4f} s")


if __name__ == "__main__":
    parts = {"loss": show_loss, "rule": check_rule, "shares": show_shares, "memory": show_memory}
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    if choice not in parts:
        sys.exit("Choose one of: loss, rule, shares, memory")
    parts[choice]()
