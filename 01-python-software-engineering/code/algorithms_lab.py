"""Lesson 1.26: searching, stacks, heaps, trees, graphs and one table of answers.

Tried on the toy data below and on small random lists, never on large data.
Run it from the course folder:  uv run code/algorithms_lab.py
Standard library only.
"""
import bisect
import heapq
import random
from collections import deque
from dataclasses import dataclass, field

DAYS = [1, 2, 2, 5, 8, 9, 14, 20]
AMOUNTS = [1250, 300, 480, 6400, 2130, 300, 1500, 640]
STOPS = {
    "home": ["school", "market"],
    "school": ["home", "station"],
    "market": ["home", "bank"],
    "bank": ["market", "station"],
    "station": ["school", "bank"],
}


# Binary search.

def first_at_least(items, target):
    """The first position whose item is >= target, or len(items)."""
    low = 0
    high = len(items)
    while low < high:
        middle = (low + high) // 2
        if items[middle] < target:
            low = middle + 1
        else:
            high = middle
    return low


def broken_search(items, target, mistake):
    """first_at_least with one planted mistake. Returns None if it does not stop."""
    low = 0
    high = len(items) - 1 if mistake == "high starts at the last item" else len(items)
    for _ in range(100):
        if low >= high:
            return low
        middle = (low + high) // 2
        if items[middle] < target:
            low = middle if mistake == "low = middle" else middle + 1
        else:
            high = middle - 1 if mistake == "high = middle - 1" else middle
    return None


def first_failure(mistake, longest=4):
    """The shortest sorted list on which the broken search gives a wrong answer."""
    for size in range(longest + 1):
        items = list(range(1, size + 1))
        for target in range(1, size + 2):
            right = first_at_least(items, target)
            answer = broken_search(items, target, mistake)
            if answer != right:
                return items, target, answer, right
    return None


# Stack.

def closes_properly(text):
    """Is every bracket closed by the right one? Brackets inside quotes count too."""
    partner = {")": "(", "]": "[", "}": "{"}
    waiting = []
    for character in text:
        if character in "([{":
            waiting.append(character)
        elif character in partner:
            if not waiting or waiting.pop() != partner[character]:
                return False
    return not waiting


# Heap.

def push(heap, item):
    heap.append(item)
    child = len(heap) - 1
    while child > 0:
        parent = (child - 1) // 2
        if heap[parent] <= heap[child]:
            break
        heap[parent], heap[child] = heap[child], heap[parent]
        child = parent


def pop(heap):
    """Take out the smallest item. The heap must not be empty."""
    smallest = heap[0]
    last = heap.pop()
    if heap:
        heap[0] = last
        parent = 0
        while True:
            child = 2 * parent + 1
            if child >= len(heap):
                break
            if child + 1 < len(heap) and heap[child + 1] < heap[child]:
                child += 1
            if heap[parent] <= heap[child]:
                break
            heap[parent], heap[child] = heap[child], heap[parent]
            parent = child
    return smallest


def largest_k(items, k):
    heap = []
    for item in items:
        heapq.heappush(heap, item)
        if len(heap) > k:
            heapq.heappop(heap)
    return sorted(heap, reverse=True)


# Recursion on a tree.

@dataclass
class Category:
    name: str
    cents: int = 0
    parts: list["Category"] = field(default_factory=list)


def total(category):
    result = category.cents
    for part in category.parts:
        result += total(part)
    return result


def example_tree():
    food = Category("food", parts=[Category("groceries", 3380), Category("lunch", 1120)])
    others = [Category("home", 6400), Category("transport", 600), Category("fun", 1500)]
    return Category("all", parts=[food, *others])


# Graphs.

def find_path(graph, start, goal, breadth_first=True):
    came_from = {start: None}
    waiting = deque([start])
    while waiting:
        place = waiting.popleft() if breadth_first else waiting.pop()
        if place == goal:
            path = []
            while place is not None:
                path.append(place)
                place = came_from[place]
            return path[::-1]
        for neighbour in graph[place]:
            if neighbour not in came_from:
                came_from[neighbour] = place
                waiting.append(neighbour)
    return None


# A table of answers.

def fewest_coins_slow(amount, coins):
    """Returns (fewest coins or None, number of calls)."""
    if amount == 0:
        return 0, 1
    best = None
    calls = 1
    for coin in coins:
        if coin <= amount:
            rest, more = fewest_coins_slow(amount - coin, coins)
            calls += more
            if rest is not None and (best is None or rest + 1 < best):
                best = rest + 1
    return best, calls


def fewest_coins(amount, coins):
    """fewest[a] is the fewest coins that make a, or None if nothing makes it."""
    fewest = [0]
    for a in range(1, amount + 1):
        options = [fewest[a - c] for c in coins if c <= a and fewest[a - c] is not None]
        fewest.append(1 + min(options) if options else None)
    return fewest


# The interview example.

def most_frequent(names, k):
    counts = {}
    for name in names:
        counts[name] = counts.get(name, 0) + 1
    heap = []
    for name, count in counts.items():
        heapq.heappush(heap, (count, name))
        if len(heap) > k:
            heapq.heappop(heap)
    return [name for count, name in sorted(heap, reverse=True)]


def disagreements(rounds, rng):
    """Compare our functions with Python's own on small random lists."""
    count = 0
    for _ in range(rounds):
        items = [rng.randint(0, 9) for _ in range(rng.randint(0, 9))]
        ordered = sorted(items)
        target = rng.randint(-1, 10)
        k = rng.randint(0, 9)
        search_agrees = first_at_least(ordered, target) == bisect.bisect_left(ordered, target)
        heap = []
        for item in items:
            push(heap, item)
        heap_agrees = [pop(heap) for _ in items] == ordered
        top_agrees = largest_k(items, k) == ordered[::-1][:k]
        coins = rng.sample(range(1, 7), 3)
        amount = rng.randint(0, 12)
        coins_agree = fewest_coins(amount, coins)[amount] == fewest_coins_slow(amount, coins)[0]
        if not (search_agrees and heap_agrees and top_agrees and coins_agree):
            count += 1
            print("they differ:", items, target, k, coins, amount)
    return count


if __name__ == "__main__":
    print("1. binary search")
    for day in [2, 8, 25]:
        print("first purchase on or after day", day, "is at position", first_at_least(DAYS, day))
    print("purchases on days 8 to 14:", first_at_least(DAYS, 15) - first_at_least(DAYS, 8))

    print("2. three planted mistakes: list, target, answer, right answer")
    for mistake in ["low = middle", "high = middle - 1", "high starts at the last item"]:
        print(f"{mistake:<30}", first_failure(mistake))

    print("3. brackets")
    for text in ['{"a": [1, 2]}', '{"a": [1, 2}', '{"a": [1, 2]', '{"note": "a ("}']:
        print(f"{text:<18}", closes_properly(text))

    print("4. heap")
    heap = [300, 1250, 480, 6400]
    push(heap, 200)
    print(heap)
    print(pop(heap), heap)
    print("three largest:", largest_k(AMOUNTS, 3))

    print("5. tree total:", total(example_tree()))

    print("6. from home to station")
    print("queue:", find_path(STOPS, "home", "station"))
    print("stack:", find_path(STOPS, "home", "station", breadth_first=False))

    print("7. fewest coins from 1, 3 and 4")
    print("table:", fewest_coins(6, [1, 3, 4]))
    for amount in [6, 12, 18, 24]:
        print(amount, "calls without a table:", fewest_coins_slow(amount, [1, 3, 4])[1])

    print("8. most frequent:", most_frequent(["ana", "ben", "ana", "cem", "ben", "ana"], 2))

    print("9. random cases on which two ways disagree:", disagreements(1000, random.Random(5)))
