# 1.4 Decisions and Loops

So far, our programs do each line once, from top to bottom. To treat a small purchase differently from a large one, or to add up eight hundred of them, a program must be able to **choose** and to **repeat**.

The hard part is being sure that a loop is right, so most of this lesson is about following a loop by hand and saying what is true after each pass.

By the end you will be able to:

- write conditions that say what you mean, and put them in the right order
- follow any small loop with a trace table
- say what stays true after each pass, and use it to find mistakes
- recognise the common loop mistakes

**You need:** [1.2 Names, objects and numbers](02-names-and-objects.md) and [1.3 Text](03-text.md). **Time:** about 2 hours with the exercises.

The finished code is in [`code/loops_lab.py`](code/loops_lab.py).

## 1. The problem

Here are our eight purchases again, in whole cents: 1250, 300, 480, 6400, 2130, 300, 1500 and 640.

We want to know how much goes on small purchases, the ones under 500 cents. So far we need one name and one block for each amount:

```python
small_total = 0

if amount_1 < 500:
    small_total = small_total + amount_1
if amount_2 < 500:
    small_total = small_total + amount_2
# ... blocks 3, 4 and 5 ...
if amount_6 < 500:
    small_total = small_total + amount_5
# ... blocks 7 and 8 ...
```

Look at block 6. It asks about `amount_6` but adds `amount_5`.

The right answer is 300 + 480 + 300 = 1080. The broken program adds 300, 480 and then 2130, which gives 2910. Python does not complain, because the program is legal.

Next week there are nine purchases, and somebody has to edit the program too. A loop cures both problems: the block is written once, and it works for any number of purchases. We need conditions first.

## 2. Questions with two answers

A **comparison** is a question that Python answers with `True` or `False`. Those two values have their own type, `bool`.

| You write | It asks |
|---|---|
| `a == b`, `a != b` | are they equal? are they different? |
| `a < b`, `a > b` | is `a` smaller? is it larger? |
| `a <= b`, `a >= b` | the same, but equal also counts |
| `a in b` | is `a` somewhere inside `b`? |

One equals sign gives a name to an object. Two ask a question. You can chain comparisons as you do on paper: `500 <= cents < 2000`.

### Joining questions

`and` needs both sides to be true. `or` needs at least one. `not` turns the answer around.

Python reads from the left and stops as soon as it knows the answer. This is called **short-circuiting**:

```python
if count != 0 and total / count > 1000:
    print("the average purchase is large")
```

When `count` is 0, the left side is false, so the whole thing must be false and the division never happens. Swap the two halves and an empty week stops the program with an error.

### When something that is not a bool is used as a question

You may write `if note:` where `note` is text. It means "if the note is not empty". These count as false: `False`, `None`, zero, and anything empty, such as `""` or `[]`. Nearly everything else counts as true. Be careful with numbers:

```python
if limit:
    print("a limit is set")
```

Somebody sets the limit to 0, meaning "spend nothing", and the program behaves as if there were no limit. To ask "is there a value?", write `if limit is not None:`.

### The trap: `or` does not work like English

"If the category is food or home" is good English. Word for word, it is legal Python and wrong:

```python
if category == "food" or "home":
```

Comparisons are worked out before `or`, so Python reads it as two separate questions:

```python
if (category == "food") or ("home"):
```

The right side is text that is not empty, so it counts as true. **This condition is true for every category.** Write one of these instead:

```python
if category == "food" or category == "home":
if category in ("food", "home"):
```

## 3. Choosing with `if`

We want to put each purchase in a band: small, medium or large.

```python
if cents < 500:
    band = "small"
elif cents < 2000:
    band = "medium"
else:
    band = "large"
```

The spaces at the start of a line are part of the language. Lines that are pushed in by the same amount form a **block**, and the block belongs to the line with the colon above it. Use four spaces.

`elif` is short for "else if". Python asks the questions from the top. The **first** one that is true wins, its block runs, and the rest are skipped without being asked.

So the second question need not repeat the lower limit. If Python reaches it, the first question was false, and `cents` is already known to be 500 or more.

### Test the edges by hand

Small is under 500, medium is under 2000. Mistakes hide at the borders, so check both sides of each one:

| `cents` | `cents < 500`? | `cents < 2000`? | Band |
|---|---|---|---|
| 499 | yes | not asked | small |
| 500 | no | yes | medium |
| 1999 | no | yes | medium |
| 2000 | no | no | large |

If you had written `<= 500`, only the second row would change. A test with 300 and 1250 would never notice.

### Order matters

Now swap the first two:

```python
if cents < 2000:
    band = "medium"
elif cents < 500:
    band = "small"
else:
    band = "large"
```

Follow 300 through it. The first question is true, so the band is "medium". Only numbers of 2000 or more reach the second question, and none of those is under 500. **Its block can never run.** When you write a chain, put the narrowest question first.

A similar mistake is to keep the right order but write `if` instead of `elif`. Then 300 becomes "small", the second question is asked as well, and the band changes to "medium". Use `elif` when exactly one block should run.

## 4. Repeating with `for`

A `for` loop takes the items of a collection one at a time. In 1.2 you met a list, which is a row of objects written in square brackets. [Lesson 1.5](05-collections.md) looks at lists properly.

```python
amounts = [1250, 300, 480]

total = 0
for amount in amounts:
    total = total + amount
print(total)
```

Python puts the label `amount` on the first object in the list and runs the block. Then it moves the label to the next object and runs the block again. When there are no items left, it goes on with the first line that is not pushed in.

### The trace table

A **trace table** has one row for each pass and one column for each name.

| | `amount` | `total` after the pass |
|---|---|---|
| before the loop | none yet | 0 |
| pass 1 | 1250 | 0 + 1250 = 1250 |
| pass 2 | 300 | 1250 + 300 = 1550 |
| pass 3 | 480 | 1550 + 480 = 2030 |

Two small changes break this loop, and the table shows both:

- **`total = 0` inside the loop.** Every pass starts again from zero, so the final value is 480, the last amount alone.
- **`print(total)` pushed in.** It now belongs to the block, so it runs three times.

### What stays true

Look at the last column again. This sentence is true after every pass:

> `total` is the sum of all the amounts visited so far.

A sentence like that is called a **loop invariant**: something that does not change while everything else does. It gives you a way to be sure about a loop without trying every possible list. You check three things:

1. **It is true before the first pass.** No amounts have been visited, and the sum of nothing is 0. That is why `total` starts at 0.
2. **Each pass keeps it true.** If `total` held the sum of the first two amounts, then adding the third makes it the sum of the first three.
3. **At the end it says what you wanted.** All the amounts have been visited, so `total` is the sum of all of them.

This works for three amounts or three million, and for an empty list, where the loop runs zero times and the answer is 0. When you write a loop, write its invariant first. The starting value and the body follow from it.

## 5. The largest amount, and a bad starting value

Try the method on a new question: which purchase is the largest? The invariant is "`best` is the largest amount visited so far". A common first try:

```python
best = 0
for amount in amounts:
    if amount > best:
        best = amount
```

It works on our data. But check step 1. Before the first pass, is 0 the largest amount visited so far? No. It is a value we made up.

Suppose a week had two refunds, −500 and −200. Neither is above 0, so `best` stays at 0, an amount that is not in the list. The honest starting value is the first item:

```python
best = amounts[0]
```

The price is that an empty list has no first item, so Python stops with an error. That is fair: "the largest of nothing" has no answer.

## 6. Counting: `range`, `enumerate`, `zip`

Sometimes you need numbers and not items. `range(5)` gives 0, 1, 2, 3, 4. `range(1, 5)` gives 1, 2, 3, 4. The start is included, the end is not.

This is useful: `range(a, b)` has exactly `b - a` numbers, and `range(0, 5)` and `range(5, 9)` fit together with no gap and no repeat.

It is also the source of the most common loop mistake, the **off-by-one**. March has 31 days. `range(31)` starts at day 0, which does not exist, and `range(1, 31)` leaves out the 31st. You need `range(1, 32)`. When the last day has a name, write `range(1, last_day + 1)`, which says why the one is there.

When you want the item *and* its number, do not count by hand. Use `enumerate`:

```python
for number, amount in enumerate(amounts, start=1):
    print(f"purchase {number}: {amount} cents")
```

Each pass gives a pair, and the two names before `in` take one part each.

When you want to walk through two lists together, use `zip`:

```python
for day, amount in zip(days, amounts, strict=True):
    print(day, amount)
```

Without `strict=True`, `zip` stops when the shorter list ends and says nothing. If one day is missing from `days`, the last purchase quietly disappears from your report. With `strict=True`, Python stops with an error instead.

## 7. Repeating with `while`

`for` is right when there is a collection to walk through. Sometimes you do not know how many passes you need. You save 2500 cents a week. How many weeks until you have 13000?

```python
saved = 0
weeks = 0
while saved < 13000:
    saved = saved + 2500
    weeks = weeks + 1
```

Python asks the question. If it is true, it runs the block and asks again. By hand, `saved` goes 2500, 5000, 7500, 10000, 12500, 15000. After five weeks we have 12500, which is not enough, so there is a sixth pass. The answer is 6.

### Will it stop?

A `for` loop over a list ends when the list ends. A `while` loop ends only if something in the block makes the question false. If not, it runs **forever**. Press Ctrl+C in the terminal to stop it.

To be sure that a `while` loop ends, find a number that gets closer to the finish on every pass and cannot step over it. Here it is the money still missing, which shrinks by 2500 each time. Now change the question a little:

```python
while saved != 13000:
```

`saved` goes from 12500 to 15000. It is never equal to 13000, so the loop never ends. Use `<` or `>=` when you count towards a limit, not `!=`. If the weekly amount can be zero, check that before the loop, because then the distance never shrinks.

### Leaving early

`break` leaves the loop at once. `continue` skips the rest of this pass and starts the next one.

```python
first_large = None
for amount in amounts:
    if amount >= 2000:
        first_large = amount
        break
```

Without the first line, a list with no large purchase would leave the name undefined, and the next line that used it would fail.

## 8. A real question: the longest quiet run

What is the longest run of days in March without spending? The purchases were made on days 1, 2, 2, 5, 8, 9, 14 and 20.

**Way 1: walk through the days.** Keep two numbers. `run` is the length of the quiet run that ends today. `longest` is the best run up to today.

```python
run = 0
longest = 0
for day in range(1, 32):
    if day in days:
        run = 0
    else:
        run = run + 1
    if run > longest:
        longest = run
```

Trace the first five days:

| `day` | Spending? | `run` | `longest` |
|---|---|---|---|
| 1 | yes | 0 | 0 |
| 2 | yes | 0 | 0 |
| 3 | no | 1 | 1 |
| 4 | no | 2 | 2 |
| 5 | yes | 0 | 2 |

**Way 2: look at the gaps.** Between a purchase on day 9 and one on day 14, the quiet days are 10, 11, 12 and 13. That is 14 − 9 − 1 = 4. Without the −1 you would count one of the two spending days.

| From, to | 1, 2 | 2, 2 | 2, 5 | 5, 8 | 8, 9 | 9, 14 | 14, 20 |
|---|---|---|---|---|---|---|---|
| Quiet days | 0 | −1 | 2 | 2 | 0 | 4 | 5 |

Two purchases on the same day give −1. It does no harm, because `longest` starts at 0.

The table says 5. **Way 1 gives 11.** Who is right?

Way 1 is. After day 20 come 31 − 20 = 11 quiet days. No later purchase closes that gap, so a loop over the purchases never sees it. We must handle it after the loop:

```python
last_gap = last_day - previous
if last_gap > longest:
    longest = last_gap
```

There is no −1 this time, because day 31 itself is quiet and must be counted.

**When a loop works on pieces between separators, the last piece has no separator after it.** Always ask what happens to the last one.

## 9. Do not change a list while you walk through it

We want to remove the small purchases. `remove` takes the first equal item out of a list, so this seems fine:

```python
amounts = [300, 300, 1250, 480]
for amount in amounts:
    if amount < 500:
        amounts.remove(amount)
```

A `for` loop over a list remembers only a **position**. Watch what happens to it:

| Pass | Position | Item there | Action | List afterwards |
|---|---|---|---|---|
| 1 | 0 | 300 | remove | [300, 1250, 480] |
| 2 | 1 | 1250 | keep | [300, 1250, 480] |
| 3 | 2 | 480 | remove | [300, 1250] |

One 300 survived. When the first was removed, everything moved one place to the left, and the second 300 slid into position 0, which the loop had already visited.

Build a new list and leave the old one alone:

```python
kept = []
for amount in amounts:
    if amount >= 500:
        kept.append(amount)
```

Its invariant is clear: `kept` holds every amount of 500 or more visited so far.

## 10. What people use at work

You will rarely write the loops for a sum or a maximum yourself. Python has `sum`, `max` and `min`, and also `any` and `all`, which ask whether at least one item, or every item, counts as true. Use them, because the name tells the reader what you want. `max([])` stops with an error, for the reason we found in section 5. Write `max(amounts, default=0)` if 0 is the right answer for an empty list.

Write your own loop when it has to remember something special, like `run` and `longest`. A loop inside a loop multiplies the work: 1,000 items against 1,000 items is a million passes. Lesson 1.5 shows how to avoid many of these.

For a simple choice between two values, one line is enough: `label = "small" if cents < 500 else "large"`.

## 11. The experiment: two ways must agree

How do you check a loop when you do not know the answer? Solve the problem **twice, in different ways**, and compare. The script makes 1,000 random lists of amounts, some of them negative, and compares our loops with `sum` and `max`. It does the same for the quiet run, with 1,000 random months.

The script puts each loop inside a **function**, a block of code with a name. [Lesson 1.6](06-functions-and-modules.md) explains functions, and the `if __name__ == "__main__":` line near the end.

> Run it yourself: `python loops_lab.py` in the `code` folder

First compare the printed trace with the table in section 4. Then look at the last line, which counts the differences.

- **Zero** means that the two ways agreed on every random case. That is good evidence, not proof: both could share one misunderstanding, for example about whether day 31 counts.
- **Any other count** comes with the inputs that caused it. Trace the shortest one by hand.

Now break it on purpose. Change `last_day + 1` to `last_day` in `quiet_run_by_day` and run it again. Then undo that, and start `best` at 0 in `largest`. The second mistake shows only when every amount in a list is negative. With positive amounts alone, the check would pass and the mistake would stay. **A comparison can only find mistakes that its data can show.**

When a loop puzzles you, do the same as the trace in the script: print the names at the end of each pass and compare with your own table. The first row that differs is where the mistake is.

## Exercises

**1. Predict.** Make a trace table, then run it. What do `a` and `b` hold at the end?

```python
a = 0
b = 1
for n in range(2, 5):
    a = a + n
    b = b * n
```

<details>
<summary>Answer</summary>

`n` takes 2, 3 and 4. `a` goes 0, 2, 5, 9. `b` goes 1, 2, 6, 24. So `a` is 9 and `b` is 24. A sum starts at 0 and a product at 1, because those change nothing.
</details>

**2. Change.** Change the total loop so that it adds up the small purchases (under 500) and also counts them. What are both results for our eight amounts?

<details>
<summary>Answer</summary>

```python
small_total = 0
small_count = 0
for amount in amounts:
    if amount < 500:
        small_total = small_total + amount
        small_count = small_count + 1
```

The small amounts are 300, 480 and 300. The total is 1080 and the count is 3.
</details>

**3. Fix.** This should print "check" for any purchase in the categories fun or home of at least 2000 cents. Find two mistakes.

```python
if category == "fun" or "home" and cents > 2000:
    print("check")
```

<details>
<summary>Answer</summary>

First, `"home"` stands alone and always counts as true. Second, "at least 2000" includes 2000, so it must be `>=`.

`and` is also worked out before `or`, so writing out both comparisons is not enough without brackets. `in` avoids that:

```python
if category in ("fun", "home") and cents >= 2000:
    print("check")
```
</details>

**4. Write.** Find the second largest amount in a list with at least two items, in one loop and without sorting. If the largest appears twice, the second largest is the same number. Write the invariant first.

<details>
<summary>Answer</summary>

Invariant: `best` and `second` are the two largest amounts visited so far, with `best` at least as large as `second`.

```python
best = amounts[0]
second = amounts[1]
if second > best:
    best, second = second, best

for amount in amounts[2:]:
    if amount > best:
        second = best
        best = amount
    elif amount > second:
        second = amount
```

`amounts[2:]` is the list without its first two items. A new best pushes the old best into second place. If you set `best` first, the old value is lost. For our data, `best` is 6400 and `second` is 2130.
</details>

**5. Explain.** A colleague cuts purchases into groups of three and stores each group when it is full. With 8 purchases, two are missing from the report. Explain why, and repair it.

```python
groups = []
group = []
for amount in amounts:
    group.append(amount)
    if len(group) == 3:
        groups.append(group)
        group = []
```

<details>
<summary>Answer</summary>

The last group holds two purchases and never reaches three, so it is never stored. It is the unfinished last piece from section 8. Add this after the loop:

```python
if group:
    groups.append(group)
```

With 9 purchases the last group is empty, and the `if` keeps it out.
</details>

## Check yourself

<details>
<summary>What is a loop invariant, and which three things do you check?</summary>

A sentence that is true after every pass. Check that it is true before the first pass, that each pass keeps it true, and that at the end it says what you wanted.
</details>

<details>
<summary>Your report is missing its last purchase, and there was no error. Name two suspects from this lesson.</summary>

A `range` that ends one too early, and a `zip` without `strict=True` where the other list is shorter.
</details>

## Summary

- The first true question in an `if` chain wins. Put the narrow ones first and test both sides of every border.
- `x == "a" or "b"` is always true. Use `in`.
- In a `while` loop, something must move towards the end on every pass.
- A trace table shows what a loop does. An invariant tells you why it is right.
- Check the start, the end and the empty case.
- Do not change a list while you walk through it. Build a new one.

**Next: [1.5 Lists, dicts and sets](05-collections.md).** We want one total for each category, without knowing the categories in advance.

## Further reading

- [Python tutorial, chapter 4](https://docs.python.org/3/tutorial/controlflow.html). The official introduction to `if`, `for` and `range`, with the advice about changing a collection during a loop.
- [Truth value testing](https://docs.python.org/3/library/stdtypes.html#truth-value-testing). The full list of what counts as false.
