"""This script has not been run yet. Only its small functions were tried on toy inputs.

Lesson 1.11: find the slow part, then compare lists and arrays.

    uv run --with numpy code/numpy_speed_lab.py profile
    uv run --with numpy code/numpy_speed_lab.py lab
    uv run --with numpy code/numpy_speed_lab.py arrays
"""
import cProfile
import pstats
import random
import sys
import timeit

import numpy as np

SEED = 7
SIZES = [10, 100, 1_000, 10_000, 100_000, 1_000_000]


# ---------- 1. A slow report ----------
def make_rows(n, seed=SEED):
    """Return n pairs of text: an amount such as "12.50", and a note."""
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        amount = f"{rng.randint(0, 99)}.{rng.randint(1, 99):02d}"
        rows.append((amount, f"note {rng.randint(1, 1_000_000)}"))
    return rows


def parse_cents(text):
    whole, _, part = text.partition(".")
    return int(whole) * 100 + int(part)


def total_cents(rows):
    total = 0
    for amount, _ in rows:
        total += parse_cents(amount)
    return total


def count_repeats(rows):
    """How many notes were already used by an earlier row? Slow version."""
    earlier = []
    repeats = 0
    for _, note in rows:
        if note in earlier:
            repeats += 1
        else:
            earlier.append(note)
    return repeats


def count_repeats_fast(rows):
    """The same answer with a set."""
    earlier = set()
    repeats = 0
    for _, note in rows:
        if note in earlier:
            repeats += 1
        else:
            earlier.add(note)
    return repeats


def report(rows, repeat_counter):
    return total_cents(rows), repeat_counter(rows)


def show_profiles():
    rows = make_rows(4_000)
    assert count_repeats(rows) == count_repeats_fast(rows)
    for counter in (count_repeats, count_repeats_fast):
        print(f"\n=== report with {counter.__name__} ===")
        with cProfile.Profile() as profile:
            report(rows, counter)
        pstats.Stats(profile).sort_stats("tottime").print_stats(6)


# ---------- 2. Loop, built-in, array ----------
def loop_total(values):
    total = 0
    for value in values:
        total += value
    return total


def best_seconds(function, argument, rounds=5):
    """Fastest of several timings, in seconds for one call."""
    timer = timeit.Timer(lambda: function(argument))
    calls, _ = timer.autorange()
    return min(timer.repeat(repeat=rounds, number=calls)) / calls


def compare_speeds():
    rng = np.random.default_rng(SEED)
    print("nanoseconds per item, fastest of five rounds")
    print(f"{'items':>10}{'loop':>10}{'sum()':>10}{'convert':>10}{'np.sum':>10}{'loop on array':>16}")
    for n in SIZES:
        array = rng.integers(1, 10_000, size=n)
        values = array.tolist()
        assert loop_total(values) == sum(values) == int(np.sum(array)) == int(loop_total(array))
        seconds = [
            best_seconds(loop_total, values),
            best_seconds(sum, values),
            best_seconds(np.array, values),
            best_seconds(np.sum, array),
            best_seconds(loop_total, array),
        ]
        cells = [f"{s / n * 1e9:.2f}" for s in seconds]
        print(f"{n:>10,}{cells[0]:>10}{cells[1]:>10}{cells[2]:>10}{cells[3]:>10}{cells[4]:>16}")


# ---------- 3. Inside an array ----------
def byte_offset(index, strides):
    """Where an element starts, counted in bytes from the first element."""
    return sum(i * step for i, step in zip(index, strides))


def category_totals(categories, cents):
    """Return the category names in alphabetical order, and the cents spent on each."""
    names, codes = np.unique(categories, return_inverse=True)
    totals = np.zeros(len(names), dtype=np.int64)
    for code in range(len(names)):
        totals[code] = cents[codes == code].sum()
    return names, totals


def show_arrays():
    table = np.array([[10, 20, 30], [40, 50, 60]], dtype=np.int64)
    print("bytes:", table.nbytes, " strides:", table.strides)
    print("offset of [1, 2]:", byte_offset((1, 2), table.strides))
    print("transposed strides:", table.T.strides, " shares memory:", np.shares_memory(table, table.T))

    small = np.array([100], dtype=np.int8)
    print("int8, 100 + 100:", small + small)

    part = table[0, :2]
    part[0] = 999
    print("the original after a change through a slice:")
    print(table)

    categories = np.array(["food", "transport", "food", "home", "food", "transport", "fun", "food"])
    cents = np.array([1250, 300, 480, 6400, 2130, 300, 1500, 640])
    names, totals = category_totals(categories, cents)
    for name, total in zip(names, totals):
        print(f"{name:<10}{total:>8}")


if __name__ == "__main__":
    parts = {"profile": show_profiles, "lab": compare_speeds, "arrays": show_arrays}
    choice = sys.argv[1] if len(sys.argv) > 1 else ""
    if choice not in parts:
        sys.exit("Choose one of: profile, lab, arrays")
    parts[choice]()
