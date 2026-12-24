# 1.27 Linked Lists, Trees and Dynamic Programming

Lesson 1.26 gave you the tools you will use most. This one goes a step further, to structures made of small linked objects and to larger tables of answers. You will rarely write them yourself at work, because libraries have them. But you will meet them inside those libraries, and in interviews.

By the end you will be able to:

- reverse a linked list, and say when a linked list beats a Python list
- explain what "balanced" means for a search tree, and what goes wrong without it
- build a table of answers for a packing problem and for the distance between two words
- write Dijkstra's algorithm and a topological order

**You need:** [1.25](25-big-o-and-hash-tables.md) and [1.26](26-search-stacks-heaps-graphs.md). **Time:** about 4 hours with the lab. You can split it after section 4, or skip it now and come back.

The code is in [`code/trees_and_tables_lab.py`](../code/trees_and_tables_lab.py).

## 1. Linked lists: no moving

Taking an item out of the front or the middle of a Python list moves all the later ones. That is the price of keeping the references side by side.

A **linked list** gives up "side by side". Each item sits in its own small object, a **node**, which also knows the next one:

```python
@dataclass
class Node:
    value: int
    next: "Node | None" = None

first = Node(300, Node(480, Node(640)))
```

To take out 480, let 300 point to 640. One change, however long the list is.

| | Python list | Linked list |
|---|---|---|
| read item number i | O(1) | O(i), step by step |
| add or remove at the front | O(n) | O(1) |
| remove an item in the middle, if you hold the node before it | O(n) | O(1) |
| memory | one reference per item | a whole node per item |

The third row has a condition. Finding that node is O(n) again, so a linked list wins only if something else leads you to it. The classic case is a cache that throws out what was not used for the longest time. A dict leads from the key to its node, and the linked list keeps the order of use. Each use unhooks one node and hooks it in at the other end, in O(1). For that, each node must also know the one before it.

In Python you already own one: `deque` is a [linked list of blocks](https://github.com/python/cpython/blob/main/Modules/_collectionsmodule.c) with 64 places each. The blocks are a compromise, since neighbours in one block are quick to read.

### Reversing one

This is a common interview question, because it shows whether you can keep track of references:

```python
def reverse(first):
    done = None
    while first is not None:
        rest = first.next
        first.next = done
        done = first
        first = rest
    return done
```

The invariant: **`done` is the reversed part, `first` is the part still to do.**

| After pass | `done` | `first` |
|---|---|---|
| start | nothing | 300 → 480 → 640 |
| 1 | 300 | 480 → 640 |
| 2 | 480 → 300 | 640 |
| 3 | 640 → 480 → 300 | nothing |

The line `rest = first.next` must come first. After `first.next = done`, nothing would point to the rest, and it would be lost.

## 2. Search trees: sorted, and quick to change

A sorted list finds things in O(log n), but adding an item moves the others. A dict adds quickly, but has no order. Can we have both?

A **binary search tree** gives each node up to two children and one rule: **everything on the left is smaller, everything on the right is larger.** Add the keys 8, 3, 10, 1, 6:

- 8 becomes the root. 3 is smaller, so it goes left. 10 goes right.
- 1 is smaller than 8 and than 3: left, left.
- 6 is smaller than 8 but larger than 3: left, right.

To find 6, compare with 8, 3 and 6. Each look drops a whole side, as in binary search.

```python
def insert(tree, key):
    if tree is None:
        return Tree(key)
    if key < tree.key:
        tree.left = insert(tree.left, key)
    elif key > tree.key:
        tree.right = insert(tree.right, key)
    return tree
```

(`Tree` is a dataclass with `key`, `left` and `right`.) Walk through it as "left side, own key, right side", and the keys come out in order: 1, 3, 6, 8, 10.

### What balance is for

Now add the same keys in sorted order. Each one is larger than all before, so it always goes right:

![The same five keys in a bushy tree and in a chain](../images/two-trees.svg)

A search costs one look per level. With a million keys, a bushy tree needs about 20 levels, a chain a million. And sorted input is not a rare accident. Dates and running numbers arrive that way.

A **balanced** tree repairs itself after each change. The basic move is a **rotation**. The chain 1 → 2 → 3 becomes a tree with 2 on top, 1 on the left and 3 on the right. The rule still holds, and one level is gone. Balanced trees with names such as "red-black" differ in when they rotate. All of them promise O(log n) levels.

Python's standard library has no such tree. For data that changes little, use a sorted list with `bisect`. Databases use a wider kind with hundreds of keys per node, the B-tree of lesson [3.25](../../03-data-engineering/intermediate/25-b-tree-indexes.md).

## 3. Tries: words that share their beginning

You type "car" and want all words that start with it. A dict of words cannot help, since it only finds whole keys.

A **trie** is a tree with one letter per step. The words car, card, care and dog share what they have in common:

```text
c ─ a ─ r (word) ─ d (word)
                 └ e (word)
d ─ o ─ g (word)
```

That is 8 nodes for 14 letters. Walk along c, a, r, and everything below is an answer. In Python, nested dicts are enough:

```python
END = "end"

def add_word(trie, word):
    for letter in word:
        trie = trie.setdefault(letter, {})
    trie[END] = True
```

`setdefault` returns the dict for this letter and makes it first if it is missing. The mark at the end matters. Without it, nobody could tell that "car" is a word and "ca" is not.

Reaching a prefix costs one step per letter, no matter how many words there are. But a dict for every node costs a lot of memory. For a fixed list of words, sort it and use `bisect_left` with the prefix: all matches stand side by side.

## 4. A stack that finds the next larger one

For each purchase, what is the next larger one after it? Looking ahead from every purchase is O(n²).

Turn it round. Keep the purchases that are **still waiting** for an answer on a stack. When a new amount comes, it answers all waiting ones that are smaller:

| New | It answers | Still waiting |
|---|---|---|
| 1250 | | 1250 |
| 300 | | 1250, 300 |
| 480 | 300 | 1250, 480 |
| 6400 | 480, 1250 | 6400 |
| 2130 | | 6400, 2130 |
| 300 | | 6400, 2130, 300 |
| 1500 | 300 | 6400, 2130, 1500 |
| 640 | | 6400, 2130, 1500, 640 |

The waiting amounts never rise from bottom to top, because a larger one would have removed the smaller ones below it. So we only need to look at the top, and stop at the first that is not smaller.

```python
def next_larger(items):
    answer = [None] * len(items)
    waiting = []
    for position, item in enumerate(items):
        while waiting and items[waiting[-1]] < item:
            answer[waiting.pop()] = item
        waiting.append(position)
    return answer
```

The stack holds positions, so that we know where to write the answer. Each position goes on once and comes off at most once, so this is O(n), by the same argument as the sliding window.

## 5. Dynamic programming: what fits in the bag?

The recipe from lesson 1.26: say what an entry means, write the rule, fill in the first entries, choose the order. Here are three larger cases.

A disk has 6 GB free. Which files do you keep? File A has 4 GB and a value of 7. B and C have 3 GB and a value of 5 each.

Taking the most valuable first gives A, and then nothing else fits: 7. Value per GB also picks A first (1.75 against 1.67). But B and C together give **10**. This is the **knapsack** problem. Trying every selection means $2^n$ of them, since each file is in or out.

**Entry:** `best[r]` is the largest value that fits into `r` GB, using the files seen so far.
**Rule:** for each new file, either leave it out, or put it in and fill the rest as well as possible:

$$
\text{best}(r) = \max(\text{best}(r),\ \text{best}(r - \text{size}) + \text{value})
$$

| Room | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| no files | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| after A | 0 | 0 | 0 | 0 | 7 | 7 | 7 |
| after B | 0 | 0 | 0 | 5 | 7 | 7 | 7 |
| after C | 0 | 0 | 0 | 5 | 7 | 7 | **10** |

The last cell: without C it is 7. With C, 3 GB remain, and the row above says 5 for them. 5 + 5 = 10.

```python
def best_value(files, room):
    best = [0] * (room + 1)
    for size, value in files:
        for r in range(room, size - 1, -1):
            best[r] = max(best[r], best[r - size] + value)
    return best[room]
```

**Why does the inner loop go down?** We keep one row and write over it. `best[r - size]` must still be the value *without* the new file. Going up, it would already include it. With B alone, `best[3]` becomes 5, and then `best[6]` becomes 5 + 5 = 10: the same file packed twice.

The cost is files × room, O(nR). Careful: R is a number, not an amount of data. Count the room in bytes in place of GB, and the table has billions of entries.

## 6. How far apart are two words?

Somebody types the category `rnet`. Did they mean `rent`? The **edit distance** (or Levenshtein distance) is the smallest number of edits that turn one word into the other. An edit adds a letter, removes one or changes one.

**Entry:** `table[i][j]` is the distance between the first `i` letters of one word and the first `j` of the other.
**First entries:** to get from nothing to `j` letters, add `j`. To get from `i` letters to nothing, remove `i`.
**Rule:** look at the last letters. Take the smallest of three:

- the cell above, plus 1 (remove the letter)
- the cell on the left, plus 1 (add a letter)
- the cell diagonally above, plus 0 if the letters are equal, or plus 1 (change it)

| | | r | e | n | t |
|---|---|---|---|---|---|
| | 0 | 1 | 2 | 3 | 4 |
| **r** | 1 | 0 | 1 | 2 | 3 |
| **n** | 2 | 1 | 1 | 1 | 2 |
| **e** | 3 | 2 | 1 | 2 | 2 |
| **t** | 4 | 3 | 2 | 2 | **2** |

Take the cell in row **n** and column n. Diagonally above is 1, and the letters are equal, so 1 + 0 = 1. Above and left give 2 + 1 = 3 and 1 + 1 = 2. The smallest is 1.

The answer is 2: change n to e, and e to n. Swapping two neighbours is one slip of the finger, but two edits here.

```python
def edit_table(a, b):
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
```

The first `i` letters end with `a[i - 1]`, because positions start at 0. Mixing up those two is the usual mistake here. For words of $m$ and $n$ letters the work is O(mn). To suggest a category, compute the distance to each known one and offer the nearest if it is close enough. The same table, with words in place of letters, measures speech recognition in lesson [7.24](../../07-llm-applications/intermediate/24-speech.md).

Python's `difflib.get_close_matches("rnet", names)` does this job too. It uses [another measure of likeness](https://docs.python.org/3/library/difflib.html), so do not expect the same ranking.

## 7. The longest rising selection

From our purchases, cross out as few as you can, so that the rest rises: 1250, 300, 480, 6400, 2130, 300, 1500, 640.

**Entry:** `longest[i]` is the length of the best rising selection that **ends with** item `i`. Those last words are the trick. Without them, you could not tell whether the next item may follow.
**Rule:** 1 + the largest `longest[j]` of all earlier, smaller items.

| Item | 1250 | 300 | 480 | 6400 | 2130 | 300 | 1500 | 640 |
|---|---|---|---|---|---|---|---|---|
| `longest` | 1 | 1 | 2 | 3 | 3 | 1 | 3 | 3 |

The answer is the largest entry, 3, for example 300, 480, 6400. Each item looks back at all earlier ones: O(n²).

With binary search it becomes O(n log n). Keep a list `ends`, where position $k$ holds the smallest item that can end a rising selection of length $k + 1$. A small end is easier to continue.

```python
def longest_rising_quick(items):
    ends = []
    for item in items:
        position = bisect.bisect_left(ends, item)
        if position == len(ends):
            ends.append(item)
        else:
            ends[position] = item
    return len(ends)
```

After 1250, 300 and 480, `ends` is `[300, 480]`: the 300 has replaced the 1250. Then 6400 makes it longer, 2130 replaces 6400, and so on. Only the *length* of `ends` is the answer. Its items need not form a selection that exists in this order.

## 8. Dijkstra: roads that take time

Breadth-first search counts rides. Now each road has minutes:

```python
MINUTES = {
    "home": {"school": 4, "market": 5},
    "school": {"home": 4, "station": 20},
    "market": {"home": 5, "bank": 3},
    "bank": {"market": 3, "station": 6},
    "station": {"school": 20, "bank": 6},
}
```

Always continue with the place that is nearest so far. A heap gives it to us:

```python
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
```

| Taken from the heap | New or better times |
|---|---|
| home, 0 | school 4, market 5 |
| school, 4 | station 24 |
| market, 5 | bank 8 |
| bank, 8 | station 14, better than 24 |
| station, 14 | |
| station, 24 | out of date, skipped |

The way with more rides is ten minutes quicker. The old entry for the station stays in the heap, because finding and removing it would be slow. The line with `continue` throws it away when it comes out.

**Why is a place finished when it is taken out?** Every other entry in the heap is at least as far away. A detour through one of them can only add minutes. That is also where it breaks. If a road could have a negative length, a detour might be shorter, and a circle with a negative sum would make the loop run forever.

With $V$ places and $E$ roads the heap receives at most one entry per road and direction, so the cost is about $O((V + E) \log V)$.

## 9. What comes first?

A report needs totals and a chart, the chart needs totals, the totals need clean data, and cleaning needs loading. For each task, count what is still missing. A task with 0 is ready. Do it, and lower the count of everything that waited for it.

```python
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
```

At the start, only `load` has count 0. It frees `clean`, which frees `totals`. That lowers the chart to 0 and the report from 2 to 1. After the chart, the report is ready. Order: load, clean, totals, chart, report.

If two tasks need each other, neither count ever reaches 0. The last check finds this. Each task and each "needs" is handled once: $O(V + E)$.

At work, use [`graphlib.TopologicalSorter`](https://docs.python.org/3/library/graphlib.html). It takes the same kind of dict and can also tell you which tasks may run at the same time.

## 10. Lab

> Run it yourself: `uv run trees_and_tables_lab.py` in the `code` folder

- **Part 2** builds search trees from 100, 200 and 400 keys, once in order and once shuffled, and prints the height. See which height doubles with the data. The other one depends on the shuffle, so change the seed and look again.
- **Part 5** packs a single 3 GB file into 6 GB with the right loop and with the wrong one.
- **Part 10** compares every method with a slow and simple one, or with `graphlib`, on 1,000 small random cases. It should count zero. Then break something: in `next_larger`, change `<` to `<=`, or let the loop in `best_value` go up. Does the check see it?

## Exercises

**1. Write.** A damaged linked list may lead back into itself, so a loop over it never ends. Find out whether it does, with O(1) extra memory. Hint: two walkers, one twice as fast.

**2. By hand.** Add 5, 2, 7, 6, 9 to an empty search tree. Which keys do you compare with to find 6? In which order should you add 1 to 7 to get only three levels?

**3. By hand.** Fill in the edit table from `hme` to `home`.

**4. Choose.** Which idea fits? (a) The cheapest flight with any number of stops. (b) For each day, the number of days until a warmer one. (c) Spending exactly 50 euros on a wish list with the greatest joy.

<details>
<summary>Answers</summary>

**1.**

```python
def has_circle(first):
    slow = fast = first
    while fast is not None and fast.next is not None:
        slow = slow.next
        fast = fast.next.next
        if slow is fast:
            return True
    return False
```

Without a circle, the fast one reaches the end. Inside a circle, the gap between them shrinks by one on each pass, so they must meet. A set of visited nodes also works, but needs O(n) memory.

**2.** 5, 7, 6. For three levels, add the middle first: 4, then 2 and 6, then 1, 3, 5, 7.

**3.** The rows, starting with the empty word: 0 1 2 3 4 / 1 0 1 2 3 / 2 1 1 1 2 / 3 2 2 2 1. The distance is 1: add the o.

**4.** (a) Dijkstra, with prices as lengths. (b) The stack of section 4. Store positions, and subtract them. (c) Knapsack with room 50, but "exactly" changes the first entries: only `best[0]` is 0, and all others start as "impossible".
</details>

## Check yourself

<details>
<summary>Why is a search tree not always quick?</summary>

A search costs one look per level. Without balancing, sorted input makes a chain with n levels.
</details>

## Summary

- A linked list changes in O(1) where you hold the node, and pays with slow access and more memory.
- A search tree keeps order and changes quickly, but only if it stays balanced.
- A trie finds all words with a given beginning.
- For a table of answers, the hard part is one sentence: what does an entry mean?
- Dijkstra is breadth-first search with a heap. It needs lengths that are not negative.
- A topological order takes what is ready, again and again. If tasks are left over, there is a circle.

**Next: [1.28 How a Request Travels](28-how-a-request-travels.md).** You can now choose a method with fewer steps. So far, each user of Spendlog needs a copy of the program and the file. Next we let them ask over the network.

## Further reading

- [`graphlib`](https://docs.python.org/3/library/graphlib.html). A short page with an example for tasks that run in parallel.
- [The source of `deque`](https://github.com/python/cpython/blob/main/Modules/_collectionsmodule.c). The comment near the top explains why it is a linked list, and why each link holds 64 items.
