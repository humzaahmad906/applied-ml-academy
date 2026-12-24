# 1.5 Lists, Dicts and Sets

One purchase is a number. A month of purchases is a **collection**, and Python gives you four kinds to hold it: list, tuple, dict and set. Choosing the right one often turns a hard program into an easy one, and a slow one into a fast one.

To choose well you need to know what each one looks like in memory. We will build a small dict by hand to see it.

By the end you will be able to:

- choose between a list, a tuple, a dict and a set, and give the reason
- explain how a dict finds a key without looking through all of them
- add up totals for categories you do not know in advance
- predict when a copy is really a copy

**You need:** [1.2 Names, objects and numbers](02-names-and-objects.md) and [1.4 Decisions and loops](04-decisions-and-loops.md). **Time:** about 2 hours.

The finished code is in [`code/collections_lab.py`](../code/collections_lab.py).

## 1. The problem

We want one total for each category. With what we have so far, that means one name for each:

```python
if category == "food":
    food_total += cents
elif category == "transport":
    transport_total += cents
elif category == "home":
    home_total += cents
```

This works until somebody goes to the cinema and writes `fun`. No question in the chain is true, so nothing happens. The three totals are 4500, 600 and 6400, together 11500. The purchases add up to 13000. The 1500 for the cinema has disappeared **without an error**.

The program must not have the categories written into it. It should find them in the data. That needs a collection that answers "what is the total for this category?", for any category. We will get there through the simpler kinds.

## 2. Lists: a row of labels

In 1.2 a name was a label on an object. A list is a row of such labels, without names, numbered from 0. The list does not contain the objects. It holds **references**, which say where each object is.

```python
amounts = [1250, 300, 480]
amounts[0]          # the first item
amounts[-1]         # the last item
amounts[0:2]        # a new list with items 0 and 1
amounts.append(6400)
```

In memory, the references stand side by side, all the same size. This explains what is quick and what is slow:

- **Reading `amounts[700]` is quick.** Python works out the place from the number: start, plus 700 steps. A long list is no slower than a short one.
- **`append` is quick.** Python keeps some spare room at the end. When that is used up, it makes a larger row and moves the references over, but this happens rarely.
- **`insert(0, x)` is slow on a long list.** Every reference has to move one place.
- **`x in amounts` is slow on a long list.** Python has nothing to go by, so it compares the items one after another.

### Sorting, and a trap

`sorted(amounts)` gives a new list in order. `amounts.sort()` puts the list itself in order and gives back `None`. So this line destroys your data:

```python
amounts = amounts.sort()
```

The list is sorted, and then the label `amounts` is moved to `None`. Python's designers did this [on purpose](https://docs.python.org/3/faq/design.html#why-doesn-t-list-sort-return-the-sorted-list), so that nobody sorts the original while believing it is a copy.

## 3. Tuples: a record that stays as it is

A **tuple** is written with commas, usually inside round brackets. It cannot be changed after it is made.

```python
purchase = ("2026-03-01", "food", 1250, "groceries")
day, category, cents, note = purchase
```

The second line is called **unpacking**. Each name gets one part. If the numbers do not match, Python stops with an error, which is what you want.

Use a list for many things of the same kind, where the number can change. Use a tuple for one thing with a fixed set of parts, where the position has a meaning. So a month is a list of tuples.

For a tuple with one part, the comma matters: `(5,)` is a tuple, `(5)` is the number 5.

## 4. Dicts: how to find something without searching

A **dict** stores pairs: a **key** and its **value**.

```python
totals = {"food": 4500, "home": 6400}
totals["food"]            # the value for this key
totals["fun"] = 1500      # add a pair, or replace the value
"rent" in totals          # is this key there?
```

You could build this from a list of pairs and look through it each time. With 10,000 keys, a missing key would cost 10,000 comparisons. A dict usually needs only a few, however large it is.

### The idea

Think of a cloakroom with numbered hooks. If your hook number could be worked out from your name, nobody would need to search. A dict does this with a **hash function**, which turns a key into a whole number. The same key always gives the same number while the program runs. The remainder after dividing by the number of slots gives the slot.

### By hand

Take 8 slots and these made-up hashes: food 13, home 21, fun 6. We add the keys in that order.

- **food:** 13 % 8 = 5. Slot 5 is free, so food goes there.
- **home:** 21 % 8 = 5. Slot 5 is taken. This is a **collision**. We try the next slot, and 6 is free.
- **fun:** 6 % 8 = 6. Slot 6 now belongs to home, so fun goes to 7.

| Slot | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| Key | | | | | | food | home | fun |

To find `fun`, do the same again. Start at slot 6. It holds home, which is not equal to fun, so go on to 7. Found, after two looks.

To find `rent`, with hash 5, look at slots 5, 6 and 7, then go round to 0. Slot 0 is **empty**, so we can stop. If rent were in the table, it would have been put there or earlier. An empty slot is what lets a dict say "not here" without checking everything.

Python's own dict follows the same plan, but does not try the slots in this simple order. It uses more of the hash to jump around, so that crowded areas break up. The [source code](https://github.com/python/cpython/blob/main/Objects/dictobject.c) explains it in long comments.

### In code (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The table is a list. A free slot holds `None`, and a used one holds a pair.

```python
def find_slot(table, key, hash_function=hash):
    slot = hash_function(key) % len(table)
    looks = 1
    while table[slot] is not None and table[slot][0] != key:
        slot = (slot + 1) % len(table)
        looks = looks + 1
    return slot, looks
```

(`def` gives this block a name, so that we can use it for both storing and finding. That is the subject of [lesson 1.6](06-functions-and-modules.md). `hash` is Python's own hash function.)

The loop ends for one of two reasons: we found the key, or we found a free slot. If the table were completely full and the key missing, it would never end. So a dict must always keep some slots free. Python's dict moves to a larger table when it is two thirds full, according to the comments in its source. That costs memory, and it is the price of quick answers.

### Why a key must not change

Suppose a list could be a key. You store something under `[1, 2]`, in the slot that its hash gives. Then somebody appends 3. The hash of the new content points to another slot, so a search looks in the wrong place. The pair is still in the table, and nobody can find it.

So Python refuses. Lists, dicts and sets cannot be keys, and you get a `TypeError` with the word "unhashable". Text, numbers and tuples of those are fine. That is a second good use for tuples: `(2026, 3)` works well as a key for a month.

### Working with a dict

`totals["rent"]` stops with a `KeyError` if the key is missing. `totals.get("rent", 0)` gives 0 instead. Use square brackets when a missing key is a mistake, and `get` when it is normal.

A `for` loop over a dict gives the keys. For both parts, use `for category, cents in totals.items():`. The pairs come in the order in which the keys were first added, and Python promises this.

## 5. Sets: is it there?

A **set** works like a dict without values. Its items are found through their hashes, so each can be in it only once, and `x in s` is quick.

```python
seen = {"food", "home"}
seen.add("food")            # already there, so nothing changes
march = {"food", "fun"}
seen & march                # in both
seen | march                # in at least one
march - seen                # in march but not in seen
```

An empty set is `set()`, because `{}` is an empty dict.

### Counting the work

Does a list of 1,000 items contain a duplicate? The direct way compares every pair. The first item meets 999 others, the second meets 998 new ones, and so on:

$$
999 + 998 + \dots + 1 = \frac{1000 \times 999}{2} = 499{,}500
$$

With a set, go through the list once. For each item, ask if the set already has it, then add it. That is **1,000 lookups**. With ten times more items, the pairs grow about a hundred times and the lookups ten times.

A lookup in a set costs more than one simple comparison, because the hash must be worked out first. For five items the pairs may well be as good. The set wins because of how the work *grows*.

### The trap: order

A set does not remember the order in which you added things. For text it is worse: Python mixes a [random number into the hash](https://docs.python.org/3/reference/datamodel.html#object.__hash__) each time it starts, so the order can change **from one run to the next**. A report built by looping over a set may look different tomorrow with the same data. Write `sorted(seen)` when the order will be seen by anyone.

To remove duplicates and keep the order, use `list(dict.fromkeys(items))`. A dict has unique keys *and* remembers the order.

## 6. How to choose

Ask what you will do with the collection most often:

| You want to | Use | Because |
|---|---|---|
| keep things in order, go through all of them | list | positions are cheap and duplicates are kept |
| hold the parts of one record | tuple | it cannot change, and can be a key |
| look something up by a label | dict | the hash leads to the value |
| ask "have I seen this?" | set | the hash leads to the item |

If you write `if x in some_list` inside a loop, stop and think. It is a loop inside a loop. Making a set once, before the loop, is often the whole repair.

## 7. Build it: totals for any category

The invariant from 1.4 becomes: "`totals` holds, for each category seen so far, the sum of its amounts so far".

```python
totals = {}
for day, category, cents, note in purchases:
    totals[category] = totals.get(category, 0) + cents
```

Read the last line from the right. Get the total so far, or 0 for a new category. Add the amount. Store the result under the same key. The first five purchases:

| Purchase | Total before | Stored |
|---|---|---|
| food 1250 | 0 (new) | food 1250 |
| transport 300 | 0 (new) | transport 300 |
| food 480 | 1250 | food 1730 |
| home 6400 | 0 (new) | home 6400 |
| food 2130 | 1730 | food 3860 |

After the last three we have food 4500, transport 600, home 6400 and fun 1500. Together 13000. The cinema is back, and no category name appears in the program.

**Check that nothing is lost.** The sum of the totals must equal the sum of all the amounts. One line, `sum(totals.values()) == sum_of_amounts`, would have caught the mistake in section 1.

### Largest first

```python
for category in sorted(totals, key=totals.get, reverse=True):
    print(f"{category:<10}{totals[category]:>8}")
```

`sorted` goes through the keys. `key=` tells it what to compare: for each category it asks `totals.get(category)`, and sorts by that. The word "key" has a second meaning here, which has nothing to do with dict keys. When two totals are equal, `sorted` leaves them in the order they had.

### Two ready-made tools

The module `collections` has two special dicts for this work:

```python
from collections import Counter, defaultdict

totals = defaultdict(int)
for day, category, cents, note in purchases:
    totals[category] += cents

how_many = Counter(["food", "transport", "food"])
```

`defaultdict(int)` creates a missing value by calling `int()`, which gives 0. With `defaultdict(list)` you can collect the purchases of each category. It has one catch: **only looking** at `totals["rnet"]` adds that key, spelling mistake and all. `Counter` counts how often each item appears, and `how_many.most_common(3)` gives the three most frequent.

## 8. Comprehensions

You have now written this shape several times: start with an empty list, loop, maybe ask a question, append. Python has a short form:

```python
large = [cents for cents in amounts if cents >= 1000]
```

Read it as: "`cents`, for each `cents` in `amounts`, if it is at least 1000". It means the same as:

```python
large = []
for cents in amounts:
    if cents >= 1000:
        large.append(cents)
```

With curly brackets you get a set or a dict: `{p[1] for p in purchases}` is the set of categories, and `{c: cents / 100 for c, cents in totals.items()}` is a new dict.

A comprehension is for building one collection. If it needs two conditions and two loops, or if you only want the side effect of a `print`, use a normal loop.

## 9. When is a copy a copy?

`b = a` never copies. It puts a second label on the same object. For a new list, write `a.copy()` or `a[:]`. But look closely at what is copied:

```python
weeks = [[1250, 300], [6400]]
shallow = weeks.copy()
weeks[0].append(99)
```

`weeks` holds references to two inner lists. `copy` makes a new outer row and fills it with **the same references**. So `shallow[0]` is the same object as `weeks[0]`, and the 99 shows up in both. This is a **shallow copy**.

`copy.deepcopy(weeks)`, from the module `copy`, copies the inner lists too, and anything inside those. This is a **deep copy**.

![A shallow copy shares the inner lists with the original, a deep copy does not](../images/shallow-and-deep-copy.svg)

A shallow copy is enough when the items cannot change, as with numbers, text and simple tuples. A deep copy is safe, but it walks through everything, so do not use it out of fear. Often it is better not to change the data at all, and to build a new list.

### The same mistake in disguise

You want a table with 2 rows and 3 columns, all zero:

```python
grid = [[0] * 3] * 2
grid[0][1] = 7
```

`[0] * 3` is fine, because a 0 cannot change. But the outer `* 2` repeats the **reference** to one inner list. There is only one row, seen twice, so both rows now show the 7. Make a new row on each pass: `grid = [[0] * 3 for _ in range(2)]`. The name `_` is the usual way to say "I do not need this value".

## 10. The experiment

> Run it yourself: `uv run code/collections_lab.py`

Parts 1 to 3 repeat the examples of this lesson, so check them against your own work. Then come two experiments.

**Part 4: duplicates.** It counts the comparisons and the lookups for 10, 100 and 1,000 items without a duplicate. This is the worst case, because neither method can stop early. Check the last row against section 5, then look at how each number changes when the list is ten times longer. We count steps and not seconds, because steps are the same on every computer. Lesson [1.11](11-numpy-arrays.md) shows how to measure time properly.

**Part 5: a crowded table (optional).** This part belongs to "In code" in section 4. It fills our own table of 1,024 slots to different levels with random keys (fixed seed 5), then counts how many slots we look at for a missing key, on average over 100 tables. Read the numbers from top to bottom:

- If they stay low at first and then climb steeply, you can see why Python makes the table larger before it is full.
- If two levels near the top come out in an unexpected order, that is chance. A few long rows of used slots decide the average. Raise the number of tables from 100 to 1,000 and look again.

When does a hash table not help? When you need all items in order, when you want everything below a limit, or when there are only a handful. Then a list is simpler and just as good.

## 11. Where it breaks

- **`KeyError`** means that the key is not there. Print `repr(key)`: a space at the end or a capital letter makes a different key, so `"Food"` and `"food"` get separate totals.
- **Changing the size of a dict or set during a loop over it** usually stops with a `RuntimeError`. Loop over `list(totals)` instead.
- **`1` and `1.0` and `True` are the same key**, because they are equal and have equal hashes.

## Exercises

**1. Predict.** What do `a`, `b` and `c` hold at the end? Then run it.

```python
a = [3, 1, 2]
b = a
c = sorted(a)
b.append(0)
a.sort()
```

<details>
<summary>Answer</summary>

`a` and `b` are two labels on one list. It gets a 0 and is then sorted, so both show `[0, 1, 2, 3]`. `c` was made before the 0 was added and is a separate list: `[1, 2, 3]`.
</details>

**2. By hand.** Add `rent` (hash 5) to the table in section 4. Where does it go, and how many looks does it take? Now a program empties slot 6 by setting it to `None`. Which searches go wrong?

<details>
<summary>Answer</summary>

Slots 5, 6 and 7 are taken, so rent goes to slot 0, after four looks. With slot 6 empty, a search for fun starts there, sees a free slot and says "not here". A search for rent looks at 5, then stops at 6 in the same way. Both are still in the table. So a real dict leaves a special mark in a slot whose key was deleted. The mark means "go on searching".
</details>

**3. Change.** Change the totals loop so that it stores the largest single purchase in each category.

<details>
<summary>Answer</summary>

```python
largest = {}
for day, category, cents, note in purchases:
    if category not in largest or cents > largest[category]:
        largest[category] = cents
```

The result is food 2130, transport 300, home 6400 and fun 1500. The first half of the condition handles a new category, and short-circuiting makes sure that `largest[category]` is only read when it exists.
</details>

**4. Fix.** This should group the notes by category, but every category ends up with all the notes. Why?

```python
notes = dict.fromkeys(["food", "transport", "home", "fun"], [])
for day, category, cents, note in purchases:
    notes[category].append(note)
```

<details>
<summary>Answer</summary>

`fromkeys` uses the same value object for every key. There is one list with four keys pointing to it, just like the grid in section 9. Use `notes = defaultdict(list)`, which makes a new list for each new key and also removes the fixed list of categories.
</details>

**5. Write.** Given two lists of categories, one for February and one for March, find the categories that are new in March. Keep the order in which they first appear, without repeats.

<details>
<summary>Answer</summary>

```python
old = set(february)
new = [c for c in dict.fromkeys(march) if c not in old]
```

The set makes each question quick. `dict.fromkeys` removes repeats and keeps the order. `set(march) - set(february)` finds the same categories but loses the order.
</details>

**6. Explain.** A program keeps 50,000 customer numbers in a list. For each of 20,000 orders it asks `if number in customers`. Estimate the comparisons when most orders have an unknown number. What would you change?

<details>
<summary>Answer</summary>

An unknown number is compared with all 50,000. For 20,000 orders that is up to 50,000 × 20,000 = 1,000,000,000 comparisons. Write `customers = set(customers)` once before the loop. Then it takes 50,000 steps to build the set and 20,000 lookups. Do not build the set inside the loop, or you pay for it 20,000 times.
</details>

## Check yourself

<details>
<summary>Why can a dict say that a key is missing without looking at every key?</summary>

The hash says where the key would be. If the search meets an empty slot first, the key was never stored.
</details>

<details>
<summary>Why can a list not be a dict key?</summary>

It can change. Its hash would change with it, and the search would look in the wrong slot.
</details>

<details>
<summary>You copy a list of lists with <code>.copy()</code> and change one number inside. Does the original change?</summary>

Yes, if you change an inner list, because both outer lists refer to the same inner ones. Use `copy.deepcopy`, or build new inner lists.
</details>

## Summary

- A list is a row of references. Positions are quick, searching is not.
- A dict turns the key into a slot number. That makes it quick, and it is why keys must not change.
- A set answers "is it there?" and forgets the order.
- `totals.get(category, 0) + cents` adds up categories you did not know about.
- A shallow copy shares the inner objects. A deep copy does not.

**Next: [1.6 Functions and Modules](06-functions-and-modules.md).** We have good pieces of code now. We will give them names, so that each one is written and repaired in one place.

## Further reading

- [How are dictionaries implemented?](https://docs.python.org/3/faq/design.html#how-are-dictionaries-implemented-in-cpython) and the questions around it, from the Python design FAQ.
- [`collections`](https://docs.python.org/3/library/collections.html). `Counter`, `defaultdict` and a few more.
- [`copy`](https://docs.python.org/3/library/copy.html). Shallow and deep copies, and how `deepcopy` deals with objects that contain themselves.
