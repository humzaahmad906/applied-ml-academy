"""Lesson 1.25: counting steps. Tried on the toy data below and on small random lists.

Run it from the course folder:  uv run code/big_o_lab.py
Standard library only. It counts steps and does not measure seconds.
"""
import random

AMOUNTS = [1250, 300, 480, 6400, 2130, 300, 1500, 640]


# Two purchases that add up to a payment. Each returns (pair or None, steps).

def pair_by_trying_all(amounts, payment):
    steps = 0
    for i in range(len(amounts)):
        for j in range(i + 1, len(amounts)):
            steps += 1
            if amounts[i] + amounts[j] == payment:
                return (amounts[i], amounts[j]), steps
    return None, steps


def pair_by_lookup(amounts, payment):
    seen = set()
    steps = 0
    for amount in amounts:
        steps += 1
        if payment - amount in seen:
            return (payment - amount, amount), steps
        seen.add(amount)
    return None, steps


def pair_in_sorted(ordered, payment):
    """`ordered` must go from small to large."""
    left = 0
    right = len(ordered) - 1
    steps = 0
    while left < right:
        steps += 1
        total = ordered[left] + ordered[right]
        if total == payment:
            return (ordered[left], ordered[right]), steps
        if total < payment:
            left += 1
        else:
            right -= 1
    return None, steps


# Sorting by merging.

def merge(a, b):
    """Join two sorted lists. Returns (sorted list, items placed)."""
    result = []
    i = j = 0
    while i < len(a) and j < len(b):
        if a[i] <= b[j]:
            result.append(a[i])
            i += 1
        else:
            result.append(b[j])
            j += 1
    result.extend(a[i:])
    result.extend(b[j:])
    return result, len(result)


def merge_sort(items):
    """Merge runs of 1, then of 2, then of 4. Returns (sorted list, items placed)."""
    runs = [[item] for item in items]
    steps = 0
    while len(runs) > 1:
        merged = []
        for start in range(0, len(runs), 2):
            pair = runs[start:start + 2]
            if len(pair) == 1:
                merged.append(pair[0])
            else:
                run, placed = merge(pair[0], pair[1])
                merged.append(run)
                steps += placed
        runs = merged
    return (runs[0] if runs else []), steps


def halvings(n):
    steps = 0
    while n > 1:
        n = n // 2
        steps += 1
    return steps


# Growing a row of slots.

def double(slots):
    return max(1, slots * 2)


def one_more(slots):
    return slots + 1


def moves_while_appending(n, new_size):
    """Append n items and count how many old items had to be moved."""
    slots = 0
    moves = 0
    for used in range(n):
        if used == slots:
            moves += used
            slots = new_size(slots)
    return moves


# A hash table with buckets.

class HashTable:
    """Every pair is in bucket hash(key) % (number of buckets), and each key is there once."""

    def __init__(self, hash_function=hash):
        self._hash = hash_function
        self._buckets = [[] for _ in range(4)]
        self._count = 0
        self.moves = 0

    def __len__(self):
        return self._count

    def _bucket(self, key):
        return self._buckets[self._hash(key) % len(self._buckets)]

    def put(self, key, value):
        bucket = self._bucket(key)
        for position, (old_key, _) in enumerate(bucket):
            if old_key == key:
                bucket[position] = (key, value)
                return
        bucket.append((key, value))
        self._count += 1
        if self._count > len(self._buckets):
            self._grow()

    def get(self, key, default=None):
        for old_key, value in self._bucket(key):
            if old_key == key:
                return value
        return default

    def remove(self, key):
        bucket = self._bucket(key)
        for position, (old_key, _) in enumerate(bucket):
            if old_key == key:
                bucket.pop(position)
                self._count -= 1
                return
        raise KeyError(key)

    def _grow(self):
        old = self._buckets
        self._buckets = [[] for _ in range(2 * len(old))]
        for bucket in old:
            for key, value in bucket:
                self._bucket(key).append((key, value))
                self.moves += 1

    def layout(self):
        return [[key for key, _ in bucket] for bucket in self._buckets]


def same_hash(key):
    """The worst hash function there is."""
    return 0


# Windows.

def best_sum_in_a_row(amounts, k):
    """The largest sum of k neighbours. Needs 1 <= k <= len(amounts)."""
    window = sum(amounts[:k])
    best = window
    for i in range(k, len(amounts)):
        window += amounts[i] - amounts[i - k]
        best = max(best, window)
    return best


def longest_run_within(amounts, limit):
    """The most neighbours with a sum of at most `limit`. No amount may be negative."""
    left = 0
    total = 0
    best = 0
    for right, amount in enumerate(amounts):
        total += amount
        while total > limit:
            total -= amounts[left]
            left += 1
        best = max(best, right - left + 1)
    return best


def longest_run_slowly(amounts, limit):
    best = 0
    for start in range(len(amounts)):
        for end in range(start + 1, len(amounts) + 1):
            if sum(amounts[start:end]) <= limit:
                best = max(best, end - start)
    return best


def disagreements(rounds, rng):
    """Compare the quick ways with the plain ways on small random lists."""
    count = 0
    for _ in range(rounds):
        amounts = [rng.randint(1, 30) for _ in range(rng.randint(0, 12))]
        target = rng.randint(1, 60)
        plain = pair_by_trying_all(amounts, target)[0] is not None
        by_lookup = pair_by_lookup(amounts, target)[0] is not None
        by_pointers = pair_in_sorted(sorted(amounts), target)[0] is not None
        runs_agree = longest_run_within(amounts, target) == longest_run_slowly(amounts, target)
        sorts_agree = merge_sort(amounts)[0] == sorted(amounts)
        if not (plain == by_lookup == by_pointers and runs_agree and sorts_agree):
            count += 1
            print("they differ:", amounts, target)
    return count


def growth_table(sizes):
    """Print the steps of four jobs. The target -1 is never found, which is the worst case."""
    jobs = [
        ("halving", halvings),
        ("lookup", lambda n: pair_by_lookup(list(range(n)), -1)[1]),
        ("merge sort", lambda n: merge_sort(list(range(n)))[1]),
        ("all pairs", lambda n: pair_by_trying_all(list(range(n)), -1)[1]),
    ]
    for name, job in jobs:
        before = None
        for n in sizes:
            steps = job(n)
            ratio = "" if before is None else f"  ratio {steps / before:.2f}"
            print(f"{name:<12}{n:>6}{steps:>12}{ratio}")
            before = steps


if __name__ == "__main__":
    print("1. which two purchases make 2140?")
    print(pair_by_trying_all(AMOUNTS, 2140))
    print(pair_by_lookup(AMOUNTS, 2140))
    print(pair_in_sorted(sorted(AMOUNTS), 2140))

    print("2. steps when the size doubles")
    growth_table([256, 512, 1024, 2048])

    print("3. items moved during n appends: doubling, and one more slot each time")
    for n in [17, 1000, 2000]:
        print(n, moves_while_appending(n, double), moves_while_appending(n, one_more))

    print("4. the hash table before and after it grows")
    table = HashTable()
    for amount in [1250, 300, 480, 6400]:
        table.put(amount, True)
    print(table.layout())
    table.put(2130, True)
    print(table.layout())

    print("5. longest bucket with 1000 keys: Python's hash, then one hash for all")
    for hash_function in [hash, same_hash]:
        table = HashTable(hash_function)
        for number in range(1000):
            table.put(f"key {number}", number)
        print(max(len(bucket) for bucket in table.layout()), "moves while growing:", table.moves)

    print("6. windows")
    print(best_sum_in_a_row(AMOUNTS, 3), longest_run_within(AMOUNTS, 3000))

    print("7. random lists on which two ways disagree:", disagreements(1000, random.Random(5)))
