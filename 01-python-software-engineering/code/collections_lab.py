"""Lesson 1.5: lists, dicts and sets. Not formally run yet, only tried on this toy data.

Run it from the course folder:  uv run code/collections_lab.py
Standard library only.
"""
import copy
import random
from collections import Counter, defaultdict

# The eight shared purchases as (day, category, cents, note).
PURCHASES = [
    ("2026-03-01", "food", 1250, "groceries"),
    ("2026-03-02", "transport", 300, "bus"),
    ("2026-03-02", "food", 480, "lunch"),
    ("2026-03-05", "home", 6400, "electricity"),
    ("2026-03-08", "food", 2130, "bread, milk"),
    ("2026-03-09", "transport", 300, "bus"),
    ("2026-03-14", "fun", 1500, "cinema"),
    ("2026-03-20", "food", 640, "lunch"),
]

# The made-up hashes from the example in the lesson.
TOY_HASHES = {"food": 13, "home": 21, "fun": 6, "rent": 5}


def toy_hash(key):
    return TOY_HASHES[key]


def new_table(size=8):
    """An empty table: a list of slots, each one None or a (key, value) pair."""
    return [None] * size


def find_slot(table, key, hash_function=hash):
    """Return (slot, looks). The slot holds the key, or is free for it.

    The table must have at least one free slot, or the loop would never end.
    """
    slot = hash_function(key) % len(table)
    looks = 1
    while table[slot] is not None and table[slot][0] != key:
        slot = (slot + 1) % len(table)
        looks = looks + 1
    return slot, looks


def put(table, key, value, hash_function=hash):
    slot, _ = find_slot(table, key, hash_function)
    table[slot] = (key, value)


def get(table, key, default=None, hash_function=hash):
    slot, _ = find_slot(table, key, hash_function)
    if table[slot] is None:
        return default
    return table[slot][1]


def totals(purchases):
    """Category -> cents, with a plain dict."""
    result = {}
    for _, category, cents, _ in purchases:
        result[category] = result.get(category, 0) + cents
    return result


def totals_with_defaultdict(purchases):
    result = defaultdict(int)
    for _, category, cents, _ in purchases:
        result[category] += cents
    return dict(result)


def duplicates_by_pairs(items):
    """Compare every pair. Returns (has a duplicate, number of comparisons)."""
    comparisons = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            comparisons = comparisons + 1
            if items[i] == items[j]:
                return True, comparisons
    return False, comparisons


def duplicates_by_set(items):
    """Ask a set. Returns (has a duplicate, number of lookups)."""
    seen = set()
    lookups = 0
    for item in items:
        lookups = lookups + 1
        if item in seen:
            return True, lookups
        seen.add(item)
    return False, lookups


def average_looks(size, filled, rounds, rng):
    """Fill a table with random whole numbers, then look up missing keys."""
    looks_in_all = 0
    for _ in range(rounds):
        keys = rng.sample(range(10_000_000), filled + 1)
        missing = keys.pop()
        table = new_table(size)
        for key in keys:
            put(table, key, True)
        _, looks = find_slot(table, missing)
        looks_in_all = looks_in_all + looks
    return looks_in_all / rounds


if __name__ == "__main__":
    print("1. the toy table from the lesson")
    table = new_table()
    for category in ["food", "home", "fun"]:
        put(table, category, True, toy_hash)
    for slot, content in enumerate(table):
        print(slot, content)

    print("2. totals")
    result = totals(PURCHASES)
    print(result)
    print("defaultdict agrees:", totals_with_defaultdict(PURCHASES) == result)
    for category in sorted(result, key=result.get, reverse=True):
        print(f"{category:<10}{result[category]:>8}")
    print("purchases in each category:", Counter(p[1] for p in PURCHASES))

    print("3. shallow and deep copies")
    weeks = [[1250, 300], [6400]]
    shallow = weeks.copy()
    deep = copy.deepcopy(weeks)
    weeks[0].append(99)
    print("original", weeks)
    print("shallow", shallow)
    print("deep", deep)

    print("4. looking for a duplicate when there is none")
    for n in [10, 100, 1000]:
        items = list(range(n))
        print(n, duplicates_by_pairs(items), duplicates_by_set(items))

    print("5. average slots looked at for a missing key, 1024 slots")
    rng = random.Random(5)
    for share in [0.25, 0.5, 0.67, 0.8, 0.9, 0.95]:
        looks = average_looks(1024, int(1024 * share), 100, rng)
        print(f"{share:.2f} full: {looks:.1f}")
