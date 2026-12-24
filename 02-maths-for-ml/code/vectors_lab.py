"""Lesson 2.1 lab. Run on 24 December 2026: all checks passed.

It checks the hand examples, then asks how the choice of units changes
which flat counts as "nearest". The flats are generated, not real.

Run it yourself: python code/vectors_lab.py
"""

import math

import numpy as np


def l1(v):
    """Sum of the absolute values: the length along a street grid."""
    return sum(abs(x) for x in v)


def l2(v):
    """Square root of the sum of squares: the straight-line length."""
    return math.sqrt(sum(x * x for x in v))


def nearest_loops(query, points, k=1):
    """Row numbers of the k nearest points, written with plain loops."""
    found = []
    for i, point in enumerate(points):
        difference = [q - p for q, p in zip(query, point, strict=True)]
        found.append((l2(difference), i))
    return [i for _, i in sorted(found)[:k]]


def nearest(query, points, k=1):
    """The same search in NumPy. query is (d,), points is (n, d)."""
    distances = np.linalg.norm(points - query, axis=1)
    return np.argsort(distances, kind="stable")[:k]


def column_spread(points):
    """Standard deviation of each column, refusing columns that never change."""
    spread = points.std(axis=0)
    if np.any(spread == 0):
        raise ValueError("a column has the same value in every row: drop it")
    return spread


def check_hand_examples():
    query = np.array([70.0, 3.0])
    flats = np.array([[74.0, 3.0], [71.0, 1.0]])

    raw = [l2(query - flat) for flat in flats]
    assert np.allclose(raw, [4.0, math.sqrt(5)])
    assert nearest_loops(query, flats) == [1]

    scale = np.array([20.0, 1.0])
    scaled = [l2((query - flat) / scale) for flat in flats]
    assert np.allclose(scaled, [0.2, 2.000625], atol=1e-6)
    assert nearest_loops(query / scale, flats / scale) == [0]

    assert np.allclose(1 * np.array([2, 1]) + 2 * np.array([1, 3]), [4, 7])
    assert np.isclose(l2([1, 2, 2]), 3)
    assert l1([3, -4]) == 7

    assert np.allclose(
        column_spread(np.array([[50.0, 1.0], [70.0, 3.0], [90.0, 5.0]])),
        [16.33, 1.633],
        atol=0.01,
    )
    print("hand examples agree with the lesson")


def make_flats(n, rng):
    """Columns: area in square metres, rooms, metres to the station.

    Prices follow a rule we choose, so we know what "similar" should mean.
    """
    area = rng.uniform(30, 150, n)
    rooms = np.clip(np.round(area / 25 + rng.normal(0, 1, n)), 1, 7)
    station = rng.uniform(100, 3000, n)
    price = 3 * area + 20 * rooms - 0.02 * station + rng.normal(0, 10, n)
    return np.column_stack([area, rooms, station]), price


def price_gaps(known, known_price, new, new_price, scale):
    """Nearest known flat for each new flat, and how far off its price is."""
    match = np.array([nearest(q, known / scale)[0] for q in new / scale])
    return match, np.abs(known_price[match] - new_price)


def middle_95(values, rng, rounds=10_000):
    """Bootstrap range for a mean (explained in lesson 2.14)."""
    n = len(values)
    means = [values[rng.integers(0, n, n)].mean() for _ in range(rounds)]
    return np.percentile(means, [2.5, 97.5])


def main():
    check_hand_examples()

    rng = np.random.default_rng(0)
    known, known_price = make_flats(300, rng)
    new, new_price = make_flats(200, rng)

    for query in new[:20]:
        assert nearest_loops(query, known, k=5) == nearest(query, known, k=5).tolist()

    scales = {
        "raw, station in metres": np.array([1.0, 1.0, 1.0]),
        "raw, station in kilometres": np.array([1.0, 1.0, 1000.0]),
        "divided by the spread": column_spread(known),
        "true price rule (not available in real life)": 1 / np.array([3, 20, 0.02]),
    }
    base_match, base_gap = price_gaps(
        known, known_price, new, new_price, scales["raw, station in metres"]
    )
    for name, scale in scales.items():
        match, gap = price_gaps(known, known_price, new, new_price, scale)
        low, high = middle_95(base_gap - gap, np.random.default_rng(1))
        print(name)
        print(f"  neighbours that changed: {np.mean(match != base_match):.0%}")
        print(f"  mean price gap: {gap.mean():.1f} thousand")
        print(f"  improvement over metres, 95% range: {low:+.1f} to {high:+.1f}")


if __name__ == "__main__":
    main()
