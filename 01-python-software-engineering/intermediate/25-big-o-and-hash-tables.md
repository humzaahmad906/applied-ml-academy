# 1.25 How Work Grows: Big-O and Hash Tables

A program can be correct, quick on your test data, and useless on the real data. By counting steps on paper you can see that before it happens. We will use the same counting to build a hash table that grows, and to replace slow loops with quick ones.

By the end you will be able to:

- count the steps of a loop and describe their growth with Big-O
- explain why `append` is cheap although it sometimes moves the whole list
- build a hash table that deals with collisions and grows
- use two pointers and a sliding window in place of a loop inside a loop
- find the hidden loop in ordinary Python code

**You need:** [1.4](../beginner/04-decisions-and-loops.md) (loops and invariants), [1.5](../beginner/05-collections.md) (lists, dicts and sets) and [1.10](../beginner/10-classes-and-types.md) (classes). **Time:** about 3 hours with the lab.

The code is in [`code/big_o_lab.py`](../code/big_o_lab.py).

## 1. The problem

Here are the eight Spendlog purchases again, in cents: 1250, 300, 480, 6400, 2130, 300, 1500, 640.

The bank shows one payment of 2140 cents. You remember that it covered two purchases. Which two? The direct way is to try every pair:

```python
def pair_by_trying_all(amounts, payment):
    for i in range(len(amounts)):
        for j in range(i + 1, len(amounts)):
            if amounts[i] + amounts[j] == payment:
                return amounts[i], amounts[j]
    return None
```

The first purchase meets 7 others, the second 6 new ones, and so on: 7 + 6 + 5 + 4 + 3 + 2 + 1 = 28 pairs. The answer, 1500 + 640, is the very last one. Nobody notices 28 steps.

A shop runs the same function on 100,000 purchases. That is 100,000 × 99,999 / 2 = 4,999,950,000 pairs. As an example, suppose a computer tries 10 million pairs per second. Then one search takes about 500 seconds. The data grew 12,500 times, the work about 179 million times.

A computer ten times faster still needs 50 seconds, and only until the data grows again. We need another method, and a way to compare methods without waiting for them.

## 2. Counting steps

Seconds depend on the computer. Steps do not. So we write the number of steps as a formula in $n$, the size of the input. A **step** is any piece of work whose cost does not depend on $n$: an addition, a comparison, reading `amounts[i]`. Look at two functions:

- **The sum of all amounts** visits each item once: $n$ steps.
- **All pairs** makes $\frac{n(n-1)}{2} = \frac{n^2}{2} - \frac{n}{2}$ steps.

What happens when the data doubles from 1,000 to 2,000? The sum goes from 1,000 to 2,000 steps, a factor of 2. The pairs go from 499,500 to 1,999,000, a factor of about 4.

These factors would be the same if each step cost three times as much. And the part $n/2$ hardly matters: for $n$ = 1,000 it is 500 out of half a million. So we keep only the part that grows fastest, and drop the number in front of it. The sum is $O(n)$, read "order n". The pairs are $O(n^2)$, "order n squared". This is **Big-O notation**.

Exactly: the steps are $O(f(n))$ if there is a fixed number $c$ so that, from some size on, the count never goes above $c \times f(n)$. For the pairs, $c = \frac{1}{2}$ is enough.

### Why may we drop the constant?

Take method A with $100n$ steps and method B with $n^2/2$ steps. For $n = 50$, B is better: 1,250 steps against 5,000. They meet at $n = 200$, where both need 20,000. For $n$ = 100,000, A needs 10 million and B needs 5 billion.

The constant decides where the lines cross, not who wins in the end. So Big-O **says nothing about small inputs**. It also does not say which case you mean. `pair_by_trying_all` may be lucky and find the answer in its first pair. People usually quote the worst case, because it is a promise. For hash tables they quote the average, and section 6 shows what that hides.

## 3. The five sizes you will meet

| Name | Example | Steps for $n$ = 1,000 | Steps for $n$ = 1,000,000 |
|---|---|---|---|
| O(1), constant | read `amounts[7]` | 1 | 1 |
| O(log n), logarithmic | halve until one is left | about 10 | about 20 |
| O(n), linear | add up all items | 1,000 | 1,000,000 |
| O(n log n) | sort | about 10,000 | about 20,000,000 |
| O(n²), quadratic | try all pairs | about 1,000,000 | about 1,000,000,000,000 |

The table drops the constants, as Big-O does. All pairs of 1,000 items are exactly 499,500, which is half of the million.

O(1) does not mean "one step". It means that the number of steps does not grow with $n$.

### Where a logarithm comes from

How often can you halve 1,000 before you reach 1? In whole numbers: 500, 250, 125, 62, 31, 15, 7, 3, 1. That is 9 times. The exact answer is written $\log_2 1000$, about 9.97. **The logarithm with base 2 counts the halvings.** Doubling the data adds just one halving. Lesson [1.26](26-search-stacks-heaps-graphs.md) builds a search on it.

### Where n log n comes from

Two sorted lists are easy to join: look at the front of both, take the smaller, repeat. Each item is placed once. So start with eight lists of one item, which are sorted already, and join them in pairs:

| Round | Sorted pieces | Items placed |
|---|---|---|
| start | 1250 / 300 / 480 / 6400 / 2130 / 300 / 1500 / 640 | |
| 1 | 300 1250 / 480 6400 / 300 2130 / 640 1500 | 8 |
| 2 | 300 480 1250 6400 / 300 640 1500 2130 | 8 |
| 3 | 300 300 480 640 1250 1500 2130 6400 | 8 |

Three rounds of 8 items make 24 steps. In general there are about $\log_2 n$ rounds of $n$ steps, which gives $O(n \log n)$. This is **merge sort**. Python's own `sorted` also joins sorted pieces, and it makes use of pieces that are already in order in your data. [Its worst case is O(n log n), and data that is already in order needs only O(n) comparisons](https://docs.python.org/3/builtins/time-complexity.html).

### Four rules for reading code

1. **One after the other: add.** Two separate loops over the data make $2n$ steps, which is $O(n)$.
2. **One inside the other: multiply.** A loop of $n$ around a loop of $n$ gives $O(n^2)$.
3. **Two different sizes keep two letters.** Checking $n$ purchases against $m$ budgets, one by one, is $O(nm)$. If there are always four budgets, that is $O(n)$.
4. **A call costs what is inside it.** `max(amounts)` is one word and $n$ steps.

## 4. `append`: usually cheap, sometimes not

A list keeps spare room at the end. When that is used up, all items move to a larger row, which costs $n$ steps. Why may we still call `append` O(1)?

**One extra slot each time.** Suppose the list grew by a single slot whenever it was full. Then every `append` would move everything. For 17 items that is 0 + 1 + 2 + ... + 16 = 136 moves, and for $n$ items $n(n-1)/2$.

**Double the room each time.** The row has 1, 2, 4, 8, 16 and then 32 slots. Items move only when a row is full: 1 + 2 + 4 + 8 + 16 = 31 moves for 17 items.

All the earlier moves together (15) are less than the last one (16), and the last one moves fewer than $n$ items. So the total is **less than $2n$ moves for $n$ appends**, or less than 2 for each.

This is **amortised** cost: a rare, expensive event, shared among all the cheap ones. It is a promise about the total, not about each call.

Python does not double. According to [its source code](https://github.com/python/cpython/blob/main/Objects/listobject.c), a list grows by about one eighth. The argument still works, because the room is multiplied.

The end of a list is the only cheap place. `amounts.insert(0, x)` and `amounts.pop(0)` move every other item, every time.

## 5. Memory grows too

Count memory in the same way: the *extra* room that the method needs, beyond its input. A running total needs one number, which is O(1) memory. A set of everything seen so far may hold all $n$ items, which is O(n). Often you can buy time with memory.

### The payment in one pass

If one purchase is 640 cents, the other must be 2140 − 640 = 1500. So just ask whether that amount has come by already:

```python
def pair_by_lookup(amounts, payment):
    seen = set()
    for amount in amounts:
        if payment - amount in seen:
            return payment - amount, amount
        seen.add(amount)
    return None
```

For the first seven amounts the answer is no. For 1500 we need 640, which comes later. At 640 we need 1500, and that is in the set. So 8 steps in place of 28. For the shop, 100,000 in place of 5 billion. The price is a set with up to 100,000 amounts.

The order inside the loop matters: ask first, then add. If you add first, a payment of 600 could be "found" as one purchase of 300 with itself.

All of this rests on the claim that `in seen` is O(1). When is that true?

## 6. A hash table that grows

Lesson 1.5 built a table where each slot holds one pair. After a collision, the pair goes to the next free slot. Python's dict is closer to that design. The other common one is simpler: each slot holds a small list, called a **bucket**, for all pairs that belong there.

The bucket of a key is `hash(key) % number_of_buckets`. For small positive whole numbers, Python's hash is the number itself, so you can check this by hand. Take four buckets and use the first purchases as keys.

- 1250 % 4 = 2 and 2130 % 4 = 2: a collision
- 300 % 4 = 0, 480 % 4 = 0 and 6400 % 4 = 0: three in one bucket

To look for 6400, go to bucket 0 and compare with 300, 480 and 6400. With four buckets and 100,000 keys, each would hold 25,000 on average, and we would be back at searching through a list. So the table must grow. Our rule: when there are more pairs than buckets, double the buckets. The fifth key breaks the limit of four, so we go to eight.

![Five keys in four buckets, and again in eight buckets](../images/growing-table.svg)

You cannot simply add four empty buckets, because the remainder changes: 300 % 8 = 4. If 300 stayed in bucket 0, a search would look in bucket 4 and say "not here". **Every pair has to be placed again.** The other four happen to keep their numbers.

### In code

```python
class HashTable:
    """Every pair is in bucket hash(key) % (number of buckets), and each key is there once."""

    def __init__(self, hash_function=hash):
        self._hash = hash_function
        self._buckets = [[] for _ in range(4)]
        self._count = 0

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

    def _grow(self):
        old = self._buckets
        self._buckets = [[] for _ in range(2 * len(old))]
        for bucket in old:
            for key, value in bucket:
                self._bucket(key).append((key, value))
```

The first line of the class is its invariant, as in lesson 1.10. `put` looks through the bucket first, so a key is replaced and never stored twice. `_grow` sends every pair through `_bucket` again, now with the new length.

### What does a lookup cost?

Say there are $n$ pairs in $b$ buckets. If the hash spreads the keys evenly, a bucket holds $n/b$ pairs on average. This ratio is called the **load**. Our rule keeps it at 1 or below, for any $n$. So a lookup looks at about one pair on average, and that is O(1).

Growing moves everything, but the buckets double, so the sum of section 4 applies again: about $2n$ moves at most for $n$ keys. `put` is O(1), amortised.

### When the claim fails

Look at the picture again. All amounts are even numbers, so with 4 or 8 buckets the odd buckets can never be used. The hash did not spread the keys.

In the extreme case all keys share one bucket. Then every lookup is a search through a list, O(n). An attacker can cause this on purpose, by sending a web service many names that share one hash. That is why Python [mixes a random value into the hashes of text](https://docs.python.org/3/reference/datamodel.html#object.__hash__) each time it starts.

So the full sentence is: **a lookup is O(1) on average with a good hash, and O(n) in the worst case.** The [official table of costs](https://docs.python.org/3/builtins/time-complexity.html) (checked 23 December 2026) says the same about dicts and sets.

## 7. Two pointers and a sliding window

If the amounts are already sorted, the payment can be found without a set. Put one finger on the smallest and one on the largest:

```python
def pair_in_sorted(ordered, payment):
    left = 0
    right = len(ordered) - 1
    while left < right:
        total = ordered[left] + ordered[right]
        if total == payment:
            return ordered[left], ordered[right]
        if total < payment:
            left += 1
        else:
            right -= 1
    return None
```

The sorted amounts are 300, 300, 480, 640, 1250, 1500, 2130, 6400. Start with 300 + 6400 = 6700. That is too much, so the right finger moves: 300 + 2130 = 2430, still too much, then 300 + 1500 = 1800. Too little, so the left finger moves: again 300 (there are two), then 480 + 1500 = 1980, then 640 + 1500 = 2140. Found after 6 sums.

Why can this not miss a pair? At the start, 300 is the smallest amount left, and even with it, 6400 is too much. So 6400 fits with nobody and can go. When the sum is too small, the left amount already had its largest partner, so it can go too. Each step removes one of $n$ amounts: O(n) time and O(1) extra memory. But if you must sort first, that costs O(n log n), and the set is better.

### A sliding window

*What is the largest total of $k$ purchases in a row?* Adding up each window from the start is $O(nk)$. But neighbouring windows share almost everything. With $k$ = 3, the first window is 1250 + 300 + 480 = 2030. For the next one, add 6400 and take away 1250: 7180. That is two steps per move, whatever $k$ is.

A window can also change its length. *What is the longest run of purchases that stays within 3000 cents?*

```python
def longest_run_within(amounts, limit):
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
```

The first three amounts fit: 2030, length 3. Then 6400 makes 8430, and all four must go. After 2130 and 300 the total is 2430. The next 1500 makes 3930, so 2130 is dropped and 1800 is left. Finally 640 makes 2440, length 3 again. The longest run is 3.

This is a loop inside a loop, and still not quadratic. Count the passes of the inner loop **in total**: `left` only moves forward, so the `while` runs at most $n$ times in the whole call. With $n$ steps on the right, that is $O(n)$.

**Where it breaks.** Dropping from the left is only right if it makes the total smaller. With refunds it may not. Take a limit of 3000 and the amounts 2900, 200, −500. All three make 2600, so the answer is 3. But the window drops 2900 as soon as it sees 200.

## 8. Slow loops in real Python

In real code the inner loop is seldom written as `for`. It hides inside a call. This report shows the balance after each purchase:

```python
def balances(amounts):
    result = []
    for i in range(len(amounts)):
        result.append(sum(amounts[:i + 1]))
    return result
```

One loop, so O(n)? The slice copies up to $n$ items and `sum` reads them all, so the work is 1 + 2 + ... + $n$ again. Keep a running `total` instead, add each amount to it, and append that. Now it is O(n).

The usual suspects are harmless once and expensive **inside a loop**:

| Inside a loop | Its cost each time | Instead |
|---|---|---|
| `x in some_list` | O(n) | make a set once, before the loop |
| `some_list.pop(0)`, `insert(0, x)` | O(n) | a `deque`, in lesson 1.26 |
| `max(items)`, `sum(items)`, `sorted(items)` | O(n), or O(n log n) | keep a running value, or sort once |
| `items[1:]` | O(n), it copies | move a position |
| `text += piece` | O(length so far) | collect the pieces, then `"".join(pieces)` |

Text cannot change, so each `+=` builds a new one. The [documentation](https://docs.python.org/3/library/stdtypes.html#common-sequence-operations) calls the total cost quadratic and recommends `join`.

## 9. Lab: double it and look at the factor

The script runs four jobs at 256, 512, 1024 and 2048 items, counts the steps in the worst case and prints the factor between neighbours.

> Run it yourself: `uv run big_o_lab.py` in the `code` folder

Write down your prediction for part 2 first. Then read the factors:

| Factor when $n$ doubles | Likely growth |
|---|---|
| close to 1, and the count rises by a fixed amount | O(log n) |
| 2 | O(n) |
| a little over 2, and slowly falling towards it | O(n log n) |
| 4 | O(n²) |

The other parts check the sums of this lesson. Part 5 fills a table with 1,000 keys twice, once with Python's hash and once with a function that returns 0 for every key: compare the longest buckets. Part 7 compares the quick methods with the plain ones on 1,000 random lists. The number should be zero. If it is not, trace the shortest list by hand.

Then change `rng.randint(1, 30)` to `rng.randint(-5, 30)`, so that some amounts are negative. Which method can now fail, and why? Section 7 has the reason.

Lesson [1.11](../beginner/11-numpy-arrays.md) measures seconds in the same way. Those factors are less clean, because the machine has other work too.

## 10. Where this goes wrong

- **Repairing what is small.** Four categories in a list are fine. Ask what $n$ is and how large it may become.
- **Forgetting the constant.** First choose the right growth, then make each step cheap, as in lesson 1.11.
- **Quoting an average as a promise.** Now and then one `append` is slow. For a program that must always answer within a fixed time, that may be too late.

## Exercises

**1. Count.** Give the growth of each, in the worst case. `n` is `len(items)`.

```python
for a in items:              # (a)
    print(a)
for b in items:
    print(b)

for a in items:              # (b)
    for b in items[:10]:
        print(a, b)

while n > 1:                 # (c)
    n = n // 3

for a in items:              # (d)
    print(a, max(items))
```

**2. By hand.** Use 7 buckets in place of 8 for the keys 1250, 300, 480, 6400 and 2130. Which buckets are used? What has improved, and what has not?

**3. Repair.** What does this cost? Make it O(n + m).

```python
def unpaid(invoices, payments):          # n invoices, m payments
    return [i for i in invoices if i not in payments]
```

**4. Explain.** A colleague makes the hash table grow by 100 buckets each time, "to save memory". What does filling it with $n$ keys cost now?

<details>
<summary>Answers</summary>

**1.** (a) O(n): two loops, one after the other. (b) O(n): the inner loop never does more than 10 passes. (c) O(log n): dividing by 3 is as good as halving, and the difference is only a constant factor. (d) O(n²): `max` reads all items on each pass.

**2.** 1250 % 7 = 4, 300 % 7 = 6, 480 % 7 = 4, 6400 % 7 = 2 and 2130 % 7 = 2. Buckets 2, 4 and 6 are used. Now an even key may land in an odd bucket: 1500 % 7 = 2, but 640 % 7 = 3. So the pattern "all even" does no harm any more. There are still two collisions here.

**3.** For each invoice, `in` reads up to $m$ payments, so it is O(nm). Add `paid = set(payments)` before, and ask `if i not in paid`. That is $m$ steps to build the set and $n$ lookups. Do not write `set(payments)` inside the condition, or it is built $n$ times.

**4.** The table grows after each 100 new keys, and each time all keys move. That is about 100 + 200 + 300 + ... + n, which is $\frac{n^2}{200}$ and a little more. The 200 is only a constant, so filling the table is O(n²).
</details>

## Check yourself

<details>
<summary>Why must a hash table place every key again when it grows?</summary>

The place is the hash modulo the number of buckets. With a new number the remainder changes, and a search would look in the wrong bucket.
</details>

## Summary

- Count steps, keep the part that grows fastest, drop the constant. Say whether you mean the worst case or the average.
- Doubling the data tells you the growth: factor 2 for O(n), factor 4 for O(n²).
- Room that is multiplied makes `append` cheap on average. Room that grows by a fixed amount does not.
- A hash table is O(1) on average because it spreads its keys and grows with them. A bad hash makes it a list.
- A set, two pointers or a sliding window can often replace the inner loop. Each has a condition: memory, sorted data, or amounts that are not negative.
- In Python, the inner loop often hides in one short call, such as `in`, `sum` or a slice.

**Next: [1.26 Searching, Stacks, Heaps and Graphs](26-search-stacks-heaps-graphs.md).** You will halve your way to an answer, always have the smallest item at hand, and find the shortest path through a network.

## Further reading

- [Time complexity of operations on built-in types](https://docs.python.org/3/builtins/time-complexity.html). The official table for lists, dicts, sets and text.
- [How are lists implemented in CPython?](https://docs.python.org/3/faq/design.html#how-are-lists-implemented-in-cpython) A short answer from the design FAQ.
