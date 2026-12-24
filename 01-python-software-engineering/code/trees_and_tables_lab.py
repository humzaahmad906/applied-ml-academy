"""Lesson 1.27: linked lists, search trees, tries, tables of answers and two graph methods.

Tried on the toy data below and on small random cases, never on large data.
Run it from the course folder:  uv run code/trees_and_tables_lab.py
Standard library only.
"""
import bisect
import graphlib
import heapq
import itertools
import random
from dataclasses import dataclass

AMOUNTS = [1250, 300, 480, 6400, 2130, 300, 1500, 640]
FILES = [(4, 7), (3, 5), (3, 5)]          # (size, value)
MINUTES = {
    "home": {"school": 4, "market": 5},
    "school": {"home": 4, "station": 20},
    "market": {"home": 5, "bank": 3},
    "bank": {"market": 3, "station": 6},
    "station": {"school": 20, "bank": 6},
}
NEEDS = {
    "report": ["totals", "chart"],
    "chart": ["totals"],
    "totals": ["clean"],
    "clean": ["load"],
    "load": [],
}


# Linked list.

@dataclass
class Node:
    value: int
    next: "Node | None" = None


def chain(values):
    first = None
    for value in reversed(values):
        first = Node(value, first)
    return first


def values_of(node):
    result = []
    while node is not None:
        result.append(node.value)
        node = node.next
    return result


def reverse(first):
    done = None
    while first is not None:
        rest = first.next
        first.next = done
        done = first
        first = rest
    return done


def has_circle(first):
    slow = fast = first
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False


# Search tree.

@dataclass
class Tree:
    key: int
    left: "Tree | None" = None
    right: "Tree | None" = None


def insert(tree, key):
    """Add a key and return the root. A key that is there already changes nothing."""
    if tree is None:
        return Tree(key)
    if key < tree.key:
        tree.left = insert(tree.left, key)
    elif key > tree.key:
        tree.right = insert(tree.right, key)
    return tree


def in_order(tree):
    if tree is None:
        return []
    return in_order(tree.left) + [tree.key] + in_order(tree.right)


def height(tree):
    if tree is None:
        return 0
    return 1 + max(height(tree.left), height(tree.right))


def build(keys):
    tree = None
    for key in keys:
        tree = insert(tree, key)
    return tree


# Trie.

END = "end"          # longer than one letter, so it can never be mixed up with a letter


def add_word(trie, word):
    for letter in word:
        trie = trie.setdefault(letter, {})
    trie[END] = True


def words_with(trie, prefix):
    for letter in prefix:
        if letter not in trie:
            return []
        trie = trie[letter]
    found = []
    waiting = [(prefix, trie)]
    while waiting:
        word, branch = waiting.pop()
        for letter, below in branch.items():
            if letter == END:
                found.append(word)
            else:
                waiting.append((word + letter, below))
    return sorted(found)


# Next larger item.

def next_larger(items):
    answer = [None] * len(items)
    waiting = []
    for position, item in enumerate(items):
        while waiting and items[waiting[-1]] < item:
            answer[waiting.pop()] = item
        waiting.append(position)
    return answer


# Tables of answers.

def best_value(files, room):
    best = [0] * (room + 1)
    for size, value in files:
        for r in range(room, size - 1, -1):
            best[r] = max(best[r], best[r - size] + value)
    return best[room]


def best_value_wrong(files, room):
    """The same with the inner loop going up: a file may be packed twice."""
    best = [0] * (room + 1)
    for size, value in files:
        for r in range(size, room + 1):
            best[r] = max(best[r], best[r - size] + value)
    return best[room]


def edit_table(a, b):
    """table[i][j]: fewest edits that turn the first i letters of a into the first j of b."""
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i == 0 or j == 0:
                table[i][j] = i + j
            else:
                change = 0 if a[i - 1] == b[j - 1] else 1
                table[i][j] = min(
                    table[i - 1][j] + 1,
                    table[i][j - 1] + 1,
                    table[i - 1][j - 1] + change,
                )
    return table


def longest_rising(items):
    """longest[i]: the longest rising selection that ends with items[i]."""
    longest = []
    for i, item in enumerate(items):
        before = [longest[j] for j in range(i) if items[j] < item]
        longest.append(1 + max(before, default=0))
    return max(longest, default=0)


def longest_rising_quick(items):
    ends = []
    for item in items:
        position = bisect.bisect_left(ends, item)
        if position == len(ends):
            ends.append(item)
        else:
            ends[position] = item
    return len(ends)


# Graphs.

def shortest_times(graph, start):
    times = {start: 0}
    heap = [(0, start)]
    while heap:
        time, place = heapq.heappop(heap)
        if time > times[place]:
            continue
        for neighbour, minutes in graph[place].items():
            new_time = time + minutes
            if neighbour not in times or new_time < times[neighbour]:
                times[neighbour] = new_time
                heapq.heappush(heap, (new_time, neighbour))
    return times


def work_order(needs):
    missing = {task: len(before) for task, before in needs.items()}
    allows = {task: [] for task in needs}
    for task, before in needs.items():
        for other in before:
            allows[other].append(task)
    ready = [task for task, count in missing.items() if count == 0]
    order = []
    while ready:
        task = ready.pop()
        order.append(task)
        for later in allows[task]:
            missing[later] -= 1
            if missing[later] == 0:
                ready.append(later)
    if len(order) < len(needs):
        raise ValueError("some tasks need each other in a circle")
    return order


# Slow and simple versions, to compare with.

def selections(items):
    for size in range(len(items) + 1):
        yield from itertools.combinations(items, size)


def best_value_slow(files, room):
    return max(sum(v for _, v in s) for s in selections(files) if sum(z for z, _ in s) <= room)


def longest_rising_slow(items):
    return max(len(s) for s in selections(items) if all(x < y for x, y in zip(s, s[1:])))


def edits_slow(a, b):
    if not a or not b:
        return len(a) + len(b)
    if a[-1] == b[-1]:
        return edits_slow(a[:-1], b[:-1])
    return 1 + min(edits_slow(a[:-1], b), edits_slow(a, b[:-1]), edits_slow(a[:-1], b[:-1]))


def times_slow(graph, start):
    """Try every connection again and again until nothing improves."""
    times = {start: 0}
    changed = True
    while changed:
        changed = False
        for place in list(times):
            for neighbour, minutes in graph[place].items():
                if times[place] + minutes < times.get(neighbour, float("inf")):
                    times[neighbour] = times[place] + minutes
                    changed = True
    return times


def order_is_right(needs):
    """Compare with graphlib: both must see a circle, or our order must be allowed."""
    try:
        order = work_order(needs)
    except ValueError:
        order = None
    try:
        list(graphlib.TopologicalSorter(needs).static_order())
    except graphlib.CycleError:
        return order is None
    if order is None:
        return False
    return all(order.index(b) < order.index(task) for task in needs for b in needs[task])


def disagreements(rounds, rng):
    count = 0
    for _ in range(rounds):
        items = [rng.randint(0, 9) for _ in range(rng.randint(0, 8))]
        files = [(rng.randint(1, 6), rng.randint(1, 9)) for _ in range(rng.randint(0, 6))]
        room = rng.randint(0, 12)
        a = "".join(rng.choice("ab") for _ in range(rng.randint(0, 5)))
        b = "".join(rng.choice("ab") for _ in range(rng.randint(0, 5)))
        graph = {p: {q: rng.randint(0, 9) for q in range(5) if q != p and rng.random() < 0.4} for p in range(5)}
        needs = {p: [q for q in range(5) if q != p and rng.random() < 0.2] for p in range(5)}
        larger = [next((y for y in items[i + 1:] if y > x), None) for i, x in enumerate(items)]
        checks = [
            values_of(reverse(chain(items))) == items[::-1],
            in_order(build(items)) == sorted(set(items)),
            next_larger(items) == larger,
            best_value(files, room) == best_value_slow(files, room),
            edit_table(a, b)[-1][-1] == edits_slow(a, b),
            longest_rising(items) == longest_rising_quick(items) == longest_rising_slow(items),
            shortest_times(graph, 0) == times_slow(graph, 0),
            order_is_right(needs),
        ]
        if not all(checks):
            count += 1
            print("they differ:", checks, items, files, room, a, b, graph, needs)
    return count


if __name__ == "__main__":
    rng = random.Random(5)

    print("1. reversed chain:", values_of(reverse(chain([300, 480, 640]))))

    print("2. height of a search tree: keys in order, keys shuffled")
    for n in [100, 200, 400]:
        keys = list(range(n))
        in_a_row = height(build(keys))
        rng.shuffle(keys)
        print(n, in_a_row, height(build(keys)))

    print("3. words that start with 'car'")
    trie = {}
    for word in ["car", "card", "care", "dog"]:
        add_word(trie, word)
    print(words_with(trie, "car"))

    print("4. next larger purchase:", next_larger(AMOUNTS))

    print("5. best value for 6 GB: right loop, wrong loop")
    print(best_value(FILES, 6), best_value_wrong(FILES, 6))
    print("one file of 3 GB:", best_value([(3, 5)], 6), best_value_wrong([(3, 5)], 6))

    print("6. edits from rnet to rent")
    for row in edit_table("rnet", "rent"):
        print(row)

    print("7. longest rising selection:", longest_rising(AMOUNTS), longest_rising_quick(AMOUNTS))

    print("8. minutes from home:", shortest_times(MINUTES, "home"))
    print("9. order of work:", work_order(NEEDS))
    print("10. random cases on which two ways disagree:", disagreements(1000, rng))
