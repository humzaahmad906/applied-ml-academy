# 1.26 Searching, Stacks, Heaps and Graphs

Lesson 1.25 taught you to count steps. Now you get tools that keep the count low. Each keeps some order in the data and answers one kind of question quickly. Coding interviews ask about them too, so the lesson ends with how to talk through such a problem.

By the end you will be able to:

- write a binary search, and find the mistake in a wrong one
- choose between a stack, a queue and a heap
- walk through a tree with a function that calls itself
- find the shortest path in a network, and say why it is the shortest
- turn a hopelessly slow recursion into a small table

**You need:** [1.6](../beginner/06-functions-and-modules.md) (functions and the call stack), [1.10](../beginner/10-classes-and-types.md) and [1.25](25-big-o-and-hash-tables.md). **Time:** about 4 hours with the lab. You can split it after section 4.

The code is in [`code/algorithms_lab.py`](../code/algorithms_lab.py).

## 1. Binary search: halve what is left

Our purchases were made on days 1, 2, 2, 5, 8, 9, 14 and 20. How many fall on days 8 to 14?

Looking at every purchase is O(n). A set does not help, because "from 8 to 14" is not one key. But the days are sorted. If the middle day is too early, everything before it is too early as well. One look removes half of the list.

We look for **the first position whose day is at least the target**:

```python
def first_at_least(items, target):
    low = 0
    high = len(items)
    while low < high:
        middle = (low + high) // 2
        if items[middle] < target:
            low = middle + 1
        else:
            high = middle
    return low
```

The invariant: **everything before `low` is too small, and everything from `high` on is large enough.** At the start both parts are empty, so it is true, and each pass keeps it true. When `low` meets `high`, nothing is left between them, so `low` is the border.

**By hand**, for target 8. Positions run from 0 to 7:

| `low` | `high` | `middle` | Day there | Then |
|---|---|---|---|---|
| 0 | 8 | 4 | 8 | large enough, `high = 4` |
| 0 | 4 | 2 | 2 | too small, `low = 3` |
| 3 | 4 | 3 | 5 | too small, `low = 4` |

The answer is 4. For target 15 it is 7. So the purchases on days 8 to 14 are at positions 4, 5 and 6, and their number is 7 − 4 = **3**.

For ten million sorted items, halving takes at most 24 looks, because $2^{24}$ is about 16.8 million.

### Three famous mistakes

| Mistake | What goes wrong |
|---|---|
| `low = middle` | With `low` 3 and `high` 4, `middle` is 3. If that day is too small, `low` stays 3. The loop never ends |
| `high = middle - 1` | `middle` may be the answer itself. For target 8, the first look finds it at position 4 and throws it away. The result is 3 |
| `high = len(items) - 1` at the start | For target 25 every day is too small, and the right answer is 8. This version can never say more than 7 |

The cure for all three is the invariant. `low = middle + 1` is right because `middle` was too small, so it belongs to the part before `low`. `high = middle` is right because `middle` was large enough, so it belongs to the part from `high` on. **Decide what `low` and `high` mean, then let that decide every `+ 1`.**

The function returns a position even when the target is missing. To ask "is 6 there?", check `position < len(days) and days[position] == 6`.

### At work: `bisect`

```python
import bisect

bisect.bisect_left(days, 8)        # the first position with a day >= 8
bisect.bisect_right(days, 8)       # the first position with a day > 8
```

For records, pass `key=`, as with `sorted`. With `bisect_left` and `bisect_right`, the value you search for is then the key itself, not a whole record. `bisect.insort` puts an item into its place, but [the documentation warns](https://docs.python.org/3/library/bisect.html) that the insertion itself is O(n), because the later items must move.

Use binary search for ranges and for "the nearest one". For one exact key, a dict is simpler. If the data is not sorted, you get no error, just a wrong answer.

## 2. Stack: the last one in comes out first

You load a JSON file and it seems to be cut off. Are its brackets closed properly? Counting them is not enough: `[ { ] }` has one closing bracket for each opening one and is still wrong. A closing bracket must match **the most recent one that is still open**.

A **stack** is a pile. You add on top and take from the top. A Python list does this with `append` and `pop`, both O(1) at the end of the list:

```python
def closes_properly(text):
    partner = {")": "(", "]": "[", "}": "{"}
    waiting = []
    for character in text:
        if character in "([{":
            waiting.append(character)
        elif character in partner:
            if not waiting or waiting.pop() != partner[character]:
                return False
    return not waiting
```

For `[{]}`: after two characters `waiting` holds `[` and `{`. Then `]` takes `{` from the top, but its partner is `[`. The answer is `False`.

The last line is easy to forget. For `[{}` every closing bracket fits, but one `[` is still waiting, so the text is cut off.

This function is too simple for real JSON, because a bracket inside quotes counts too: `{"note": "a ("}` is correct JSON and fails here. Use `json.loads` at work. But the idea remains: a stack holds what you still have to finish, like the call stack of lesson 1.6.

## 3. Queue: the first one in comes out first

Jobs that wait for a printer should be served in the order in which they came. With a list you would write `jobs.pop(0)`. Lesson 1.25 showed the price: all other items move, every time. For $n$ jobs that is O(n²).

A **deque**, a "double-ended queue", is quick [at both ends](https://docs.python.org/3/library/collections.html#collections.deque):

```python
from collections import deque

jobs = deque(["report", "invoice"])
jobs.append("letter")
first = jobs.popleft()
```

With `deque(maxlen=100)` it keeps the last 100 items and drops older ones by itself, which is handy for "the latest log lines".

## 4. Heap: the smallest is always on top

Which are the three largest purchases? Sorting everything is O(n log n) and needs all items in memory.

Keep a small group of three. When a new amount comes, compare it with **the smallest in the group**. If the new one is larger, it takes that place. We start with 1250, 300 and 480.

- 6400 is larger than 300: now 1250, 480, 6400.
- 2130 is larger than 480: now 1250, 2130, 6400.
- 300 is not larger than 1250, so nothing changes.
- 1500 is: now 1500, 2130, 6400. The last amount, 640, changes nothing.

So we need the smallest item, over and over, while items come and go. A sorted list could do it, but each insertion moves items. A **heap** is less strict. It keeps only one rule: **no item is larger than its two children.** The children of position $i$ are at $2i + 1$ and $2i + 2$, so a plain list is enough. Take `[300, 1250, 480, 6400]`. 300 has the children 1250 and 480. 1250 has the child 6400. The list is not sorted, but the smallest item must be first.

**Add 200.** Put it at the end, at position 4. Its parent is at $(4 - 1) // 2 = 1$, which holds 1250. That is larger, so they swap. The next parent, at position 0, is 300. They swap again. Result: `[200, 300, 480, 6400, 1250]`.

**Take the smallest.** Remove 200 and put the last item, 1250, in its place. It is larger than its children 300 and 480, so it swaps with the smaller one, 300. Now its only child is 6400, and the rule holds: `[300, 1250, 480, 6400]`.

Each swap moves one level up or down. A level has twice as many places as the one above it, so $n$ items make about $\log_2 n$ levels. Adding and taking are O(log n), and *looking* at the smallest is O(1). Our version of both is in the script, as `push` and `pop`.

### At work: `heapq`

```python
import heapq

def largest_k(items, k):
    heap = []
    for item in items:
        heapq.heappush(heap, item)
        if len(heap) > k:
            heapq.heappop(heap)
    return sorted(heap, reverse=True)
```

The heap never holds more than $k + 1$ items. So the work is O(n log k) and the memory O(k), even if `items` is a generator over a huge file.

Ready-made: `heapq.nlargest(3, amounts)`. If $k$ is close to $n$, [just sort](https://docs.python.org/3/library/heapq.html). Since Python 3.14 there are also functions for a heap with the largest item on top, such as `heappush_max`.

**A trap.** Heaps often hold pairs such as `(priority, task)`. When two priorities are equal, Python compares the tasks. If those are dicts, you get a `TypeError`, and only on the day of the first tie. Put a running number in between: `(priority, number, task)`.

## 5. Trees and functions that call themselves

Categories can have parts, and parts can have parts:

```text
all
├── food
│   ├── groceries   3380
│   └── lunch       1120
├── home            6400
├── transport        600
└── fun             1500
```

This shape is a **tree**: one root, and every other item has exactly one parent. Folders look like this too. How do you add it up when you do not know how deep it goes? A loop inside a loop handles two levels and no more.

But *the total of a category is its own cents plus the totals of its parts.* The sentence uses itself, and so may the function:

```python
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
```

(`"Category"` is in quotes because, before Python 3.14, the class does not exist yet when Python reads that line.)

This is **recursion**. Follow it: `total(all)` waits for `total(food)`, which waits for `total(groceries)`. That one has no parts, so it returns 3380 at once. Then lunch gives 1120, and food returns 4500. With 6400, 600 and 1500 the root returns 13000.

It works because each call has its own frame, with its own `result`. Two things must be true of any recursion:

1. **There is a case that ends without a further call.** Here it is a category without parts.
2. **Every call gets closer to it.** Here each part is lower in the tree.

To check a recursive function, check the ending case. Then ask: *if the inner calls are right, is this one right?*

Each item is visited once, so time is O(n). Memory is one waiting frame per level. Python limits the depth and stops with a `RecursionError`. For very deep data, use a loop with your own stack.

## 6. Graphs: queue or stack?

In a bus network, a stop may be reached in several ways, and roads lead in circles. Things with connections of any kind are a **graph**. A dict stores it well: each place with its neighbours.

```python
STOPS = {
    "home": ["school", "market"],
    "school": ["home", "station"],
    "market": ["home", "bank"],
    "bank": ["market", "station"],
    "station": ["school", "bank"],
}
```

*What is the route from home to the station with the fewest rides?* A tree walk would never end, because home leads to school and school leads home. So remember every place that you have found, and from where:

```python
def find_path(graph, start, goal):
    came_from = {start: None}
    waiting = deque([start])
    while waiting:
        place = waiting.popleft()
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
```

| Visit | Newly found | Waiting afterwards |
|---|---|---|
| home | school, market | school, market |
| school | station | market, station |
| market | bank | station, bank |
| station | the goal | |

Going back through `came_from`: station, school, home. Two rides.

**Why is this the shortest?** The queue serves places in the order in which they were found. First come all places one ride away, then all that are two rides away, and so on, in rings. So a place is always found by a shortest route. This is **breadth-first search**.

Now write `waiting.pop()` in place of `popleft()`. The queue becomes a stack. The place found last is visited first, so the search follows one road to its end before it tries another. This is **depth-first search**.

![The same network searched with a queue and with a stack](../images/queue-and-stack.svg)

It finds the station through the market and the bank: three rides. It is a path, but not the shortest. Depth-first search suits other questions: which places are connected, does something depend on itself?

Both visit each place once and look at each connection at most twice, once from each end. With $V$ places and $E$ connections that is $O(V + E)$.

### Two relatives

**Roads of different length.** Rings count rides, not minutes. If connections have a length, always continue with the place that is nearest *so far*. "The smallest, over and over" is the job of a heap. With a heap in place of the queue you have **Dijkstra's algorithm**. Lesson [1.27](27-linked-lists-trees-and-dynamic-programming.md) writes it.

**What must be done first?** If "train the model" needs "clean the data", you want an order in which nothing comes before what it needs. That is a **topological order**. It exists only if there is no circle. Lesson 1.27 builds it, and Python has it ready in [`graphlib`](https://docs.python.org/3/library/graphlib.html).

## 7. Do not solve the same thing twice

You have coins of 1, 3 and 4 cents. What is the fewest coins that make 6?

Taking the largest coin first gives 4 + 1 + 1, three coins. But 3 + 3 needs only two. What looks best now is not always best in the end.

The last coin was a 1, a 3 or a 4. Before it, we had made 5, 3 or 2 cents, and surely in the best way. So:

$$
\text{fewest}(6) = 1 + \min(\text{fewest}(5),\ \text{fewest}(3),\ \text{fewest}(2))
$$

You can write this as a recursion, and it is correct. But `fewest(5)` asks for `fewest(4)`, `fewest(2)` and `fewest(1)`, and `fewest(2)` was already asked above. Every branch works out the same small amounts again. For 6 cents there are 24 calls, although only seven different questions exist: 0 to 6. The number of calls grows exponentially, like $O(c^n)$ for some $c$ above 1.

So answer each question once, the small ones first, and write the answers down:

| Amount | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Fewest | 0 | 1 | 2 | 1 | 1 | 2 | **2** |

The last entry looks back at 5, 3 and 2 and finds 2, 1 and 2. The smallest is 1, and one more coin makes 2.

```python
def fewest_coins(amount, coins):
    fewest = [0]
    for a in range(1, amount + 1):
        options = [fewest[a - c] for c in coins if c <= a and fewest[a - c] is not None]
        fewest.append(1 + min(options) if options else None)
    return fewest
```

`None` marks an amount that cannot be made, such as 1 with coins of 3 and 5. The work is amounts × coins.

This is **dynamic programming**: a table of answers. It fits when a problem splits into smaller ones of the same kind *and* the small ones repeat. The recipe: say in one sentence what an entry means, write the rule, fill in the first entry, choose an order in which everything needed is ready. Lesson 1.27 uses it on three larger problems.

You can also keep the recursion and put `@cache` from `functools` above it, which stores each answer in a dict. The arguments must then be hashable, and the depth limit still applies.

## 8. Talking through a problem in an interview

The interviewer wants to see how you work, so think aloud. Here is a good order, on this question: *"Given a long list of customer names, one for each visit, return the k most frequent."*

1. **Ask.** "Does the list fit in memory? How many different customers are there? What if two have the same count? Can k be larger than the number of customers?" Say: "I assume that any order is fine for ties."
2. **Do a small example.** ana, ben, ana, cem, ben, ana with k = 2 gives ana, ben.
3. **Say the plain way and its cost.** "For each customer, count through the list. With n visits and m customers that is O(nm)."
4. **Improve it before you type.** "The counting repeats. A dict counts in one pass, O(n). Then I need the top k, so a heap of size k, O(m log k)."
5. **Write it**, and say what each part is for.

```python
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
```

6. **Test it aloud.** Trace the small example, then the edges: an empty list, k = 0, k too large. With k = 0 each push is followed by a pop, so the heap stays empty.
7. **Finish.** "O(n + m log k) time, O(m) memory. At work I would write `Counter(names).most_common(k)`."

If you are stuck, say where, and take hints. A plain solution that works beats a clever one that is half done. Companies differ on whether you may use an AI assistant in the interview, so ask beforehand and keep to the answer.

These words in a question often point to a tool:

| You hear | Think of |
|---|---|
| "sorted", "first day after" | binary search, two pointers |
| "most recent open", "undo" | stack |
| "top k", "next most urgent" | heap |
| "fewest steps", "connected", "depends on" | graph search |
| "fewest", "how many ways", and choices that repeat | a table of answers |

## 9. Lab

> Run it yourself: `uv run algorithms_lab.py` in the `code` folder

- **Part 2** plants the three mistakes of section 1 and prints the shortest list on which each one fails. `None` as the answer means that the search did not stop. Find the reason by hand for each.
- **Part 6** prints both routes. Then swap "school" and "market" in the first line of `STOPS` and predict which route changes.
- **Part 7** counts the calls of the coin recursion for 6, 12, 18 and 24 cents. In lesson 1.25, a quadratic method gave a factor of 4 when the size doubled. Compare that with the step from 12 to 24.
- **Part 9** compares our functions with `bisect`, `sorted` and each other on 1,000 random cases. It should count zero disagreements. Plant a mistake in `push` and see whether the check notices.

## Exercises

**1. By hand.** Trace `first_at_least` on our days for target 2. Which of the two 2s does it find?

**2. Repair.** This should take jobs in the order of their priority, smallest number first. What is wrong?

```python
heap = []
for priority, job in [(2, {"name": "mail"}), (2, {"name": "report"}), (1, {"name": "backup"})]:
    heapq.heappush(heap, (priority, job))
```

**3. Write.** Write `depth(category)`: how many levels does a category tree have? A single category has 1.

**4. Predict.** What does `find_path` return if start and goal are the same place? And if no road leads to the goal? Why does the loop end in that case?

**5. Choose.** Which tool? (a) The newest 50 messages of a chat. (b) The price that was valid on a given date, from a sorted list of price changes. (c) All packages that must be installed before a given one.

<details>
<summary>Answers</summary>

**1.** `low` 0, `high` 8, `middle` 4: day 8, so `high = 4`. `middle` 2: day 2 is not too small, so `high = 2`. `middle` 1: day 2, so `high = 1`. `middle` 0: day 1 is too small, so `low = 1`. The answer is 1, the **first** of the two.

**2.** Two jobs have priority 2. When Python compares them, it goes on to the dicts, and those have no order: `TypeError`. Add a running number: `for number, (priority, job) in enumerate(...)`, and push `(priority, number, job)`. Equal priorities then come out in the order in which they were added.

**3.**

```python
def depth(category):
    return 1 + max((depth(part) for part in category.parts), default=0)
```

A category without parts gives 1 + 0. For our tree: groceries 1, food 2, all 3.

**4.** A path with that one place, because the goal is checked before anything else. Without a road, `None`. Each place enters `waiting` at most once, so after at most $V$ visits it is empty.

**5.** (a) `deque(maxlen=50)`. (b) Binary search: `bisect_right` on the dates, then one position to the left. If the result is 0, there was no price yet. (c) A search through the graph of "needs", with a stack or a queue. For the order of installation, a topological order.
</details>

## Check yourself

<details>
<summary>Why does breadth-first search find the shortest path, and depth-first search not?</summary>

The queue visits places ring by ring, so the first way to reach a place has the fewest steps. A stack follows one road as far as it goes.
</details>

## Summary

- Binary search halves sorted data. Decide what `low` and `high` mean, and every `+ 1` follows.
- A stack gives you the newest item, a queue the oldest, a heap the smallest.
- For the largest k, keep a heap of k items. It works on data that never fits in memory.
- A recursive function needs an ending case, and every call must come closer to it.
- Queue: rings, shortest path. Stack: one road to its end. Remember what you have found.
- If a recursion asks the same small questions again and again, fill in a table.

**Next: [1.27 Linked Lists, Trees and Dynamic Programming](27-linked-lists-trees-and-dynamic-programming.md).** Structures made of linked objects, larger tables of answers, and the two graph methods in code.

## Further reading

- [`heapq`](https://docs.python.org/3/library/heapq.html). The section on priority queues shows how to change or remove a waiting task.
- [Nearly all binary searches are broken](https://research.google/blog/extra-extra-read-all-about-it-nearly-all-binary-searches-and-mergesorts-are-broken/), by Joshua Bloch. The sum `low + high` became too large for its number type in Java's own library, and nobody noticed for about nine years.
