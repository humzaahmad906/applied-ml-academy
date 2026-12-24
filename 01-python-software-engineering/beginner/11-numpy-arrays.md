# 1.11 NumPy Arrays and Speed

A program is slow. Somebody says "use NumPy", and an afternoon goes into rewriting a loop that took almost no time. The slow line was somewhere else.

So first you will learn to find the slow part. Then comes the tool for when it really is arithmetic on many numbers: the **NumPy array**. NumPy is a library, code written by other people, and most machine learning work in Python stands on it.

By the end you will be able to:

- find the slow function with a profiler, and work out what fixing it can gain
- say what a list and an array look like in memory, and why that changes the speed
- work out by hand where an element sits in memory
- tell a view from a copy, and spot integers that wrap round
- replace a loop with whole-array operations, and say when that does not help

**You need:** lessons [1.5](05-collections.md) (lists, dicts and sets), [1.6](06-functions-and-modules.md) (functions) and [1.10](10-classes-and-types.md) (classes). **Time:** about 3 hours with the lab.

**Is this lesson for you?** Courses 2 to 6 stand on it. If you only want to write software, read sections 1 and 2, on measuring, and then go to lesson [1.13](13-the-shell.md). Nothing later in this course needs the rest.

The code is in [`code/numpy_speed_lab.py`](../code/numpy_speed_lab.py). NumPy does not come with Python. For now, let `uv` fetch it for one run, from the course folder:

```bash
uv run --with numpy code/numpy_speed_lab.py arrays
```

Lesson [1.18](18-packages-and-environments.md) shows how a project records its packages properly.

## 1. "This is slow"

Here is a small report. Each row has an amount, as text, and a note. The function `total_cents` cuts each amount apart, turns it into whole cents and adds it up. A second function counts the notes that were used before:

```python
def count_repeats(rows):
    earlier = []
    repeats = 0
    for _, note in rows:
        if note in earlier:
            repeats += 1
        else:
            earlier.append(note)
    return repeats
```

Where would you start? `total_cents` looks busy, and `count_repeats` has one innocent `if`. Now count the work for 4,000 rows. `total_cents` parses 4,000 amounts. But `note in earlier` walks through a list. If no note repeats, row 2 is compared with 1 note, row 3 with 2, and the last row with 3,999. That adds up to

$$
0 + 1 + 2 + \dots + 3999 = \frac{4000 \times 3999}{2} = 7{,}998{,}000
$$

comparisons. Suspect the innocent `if`. But that is still a guess, so measure.

## 2. Measure first

### A stopwatch for one piece: `timeit`

Timing a short piece of code once tells you little, because the computer is also busy with other programs. The `timeit` module repeats the work many times and divides:

```python
def best_seconds(function, argument, rounds=5):
    timer = timeit.Timer(lambda: function(argument))
    calls, _ = timer.autorange()
    return min(timer.repeat(repeat=rounds, number=calls)) / calls
```

`lambda:` makes a small function without a name, so that the timer has something to call. `autorange` finds how many calls make a round long enough to time. Then we run five rounds and keep the **fastest**.

Why not the average? Your code cannot run faster than the machine allows, but anything else on the computer can make it slower. The [Python documentation](https://docs.python.org/3/library/timeit.html) (checked 23 December 2026) gives the same advice.

### A map of the whole program: `cProfile`

A **profiler** tells you which piece to look at. It watches a whole run and writes down each function call.

```python
with cProfile.Profile() as profile:
    report(rows, count_repeats)
pstats.Stats(profile).sort_stats("tottime").print_stats(6)
```

Each line is one function. Three columns matter:

| Column | Meaning |
|---|---|
| `ncalls` | how many times it was called |
| `tottime` | time inside the function itself, without the functions it calls |
| `cumtime` | time from entering to leaving, with everything it calls |

Use `tottime` to find where the work happens, and `cumtime` to find which big step is expensive. `report` itself does almost nothing, so its `tottime` is small, but its `cumtime` covers the whole run.

> Run it yourself: `uv run --with numpy code/numpy_speed_lab.py profile`

The script profiles the report twice: with the list, and with a set in its place. If `count_repeats` leads the first table, the count above was right. Then see which function leads the second. If the numbers disagree with the reasoning, believe the numbers.

The repair needs no NumPy. A set finds a note by its hash, so 4,000 rows need about 4,000 lookups. **Look for a better method before a faster tool.**

For any script of your own, use `python -m cProfile -s tottime your_script.py`. From Python 3.15 the same profiler is also called `profiling.tracing`, and [the old name still works](https://docs.python.org/3/library/profiling.tracing.html).

One warning: the profiler adds a cost to every function call, so programs with many tiny calls look worse than they are. Choose a target with the profile, then measure the gain with `timeit`.

### Which line, and a program that is already running (optional)

> Optional, go deeper. You can skip this now and come back before lesson 1.38.

`cProfile` stops at the function. If the guilty function has 40 lines, a **line profiler** goes further. Mark the function and run the script with a switch ([line_profiler](https://github.com/pyutils/line_profiler), checked 23 December 2026):

```python
from line_profiler import profile

@profile
def count_repeats(rows):
    ...
```

```bash
LINE_PROFILE=1 uv run --with line_profiler your_script.py
```

(`LINE_PROFILE=1` in front sets an environment variable, a named text that the program can read, for this one command.) At the end you get a report with the time spent on each line. Mark only the one or two functions that `cProfile` named, because timing each line makes them slower. Take the import and the mark out again afterwards. Without `--with line_profiler`, the import fails.

Both tools must be there when the program starts. Now think of a job that has been running for six hours and seems to be stuck. Starting it again would lose the work and perhaps the problem. For this there are **sampling profilers**. They stand outside, look at the program's call stack many times a second, and count what they see. Nothing in the program changes.

**By hand.** Say the profiler looks 100 times a second for 10 seconds, so 1,000 times. It finds `parse` on the stack 300 times. Then `parse` took about 300/1000 = 30% of the time, about 3 seconds. A function that was seen twice took *perhaps* 0.02 seconds. Do not trust such small counts. You also learn no number of calls: 300 sightings may be one long call or a million short ones.

[py-spy](https://github.com/benfred/py-spy) does this, and `uvx` runs such a tool without installing it in your project. `12345` stands for the process id, the number of the running program. `ps aux | grep python` lists the running Python programs, with this number in the second column:

```bash
uvx py-spy dump --pid 12345                    # one look: where is it now?
uvx py-spy top --pid 12345                     # a live table
uvx py-spy record -o profile.svg --pid 12345   # a picture of the whole time
```

Start with `dump`. If the same line is there each time, the program is stuck or busy at that line. The picture is a **flame graph**: each box is a function, stacked next to the one that called it, and its width is its share of the looks. Look for wide boxes, not for high stacks.

Reading another program's memory needs permission. On a Mac you must run it as administrator, and on Linux usually too: `sudo env "PATH=$PATH" uvx py-spy dump --pid 12345`. (The middle part lets the administrator find `uvx`.) Python 3.15 brings its own sampling profiler, [`profiling.sampling`](https://docs.python.org/3/library/profiling.sampling.html), with the commands `attach` and `dump`. It must run on the same Python version as the program it watches.

### What can a fix gain?

Take a program that needs 10 seconds: 8 in part A and 2 in part B.

- **Make A four times faster.** A now needs $8/4 = 2$ seconds. The total is $2 + 2 = 4$ seconds.
- **Remove B completely.** The total is 8 seconds.

If a share $p$ of the time becomes $s$ times faster:

$$
T_{\text{new}} = T_{\text{old}}\left((1 - p) + \frac{p}{s}\right)
$$

Check it: $10 \times (0.2 + 0.8/4) = 4$. Even if part A became free, 2 seconds would remain, so the program can become at most $10/2 = 5$ times faster. This is **Amdahl's law**. Work out that limit *before* you start. After each fix, profile again, because the largest part may now be a different one.

## 3. Why a loop over numbers costs so much

Say the profiler does point at a loop that adds up numbers. What does the machine do?

![A list of references to number objects, and an array with the numbers side by side](../images/list-and-array.svg)

**A list does not hold numbers.** It holds references, and each one leads to an object somewhere else in memory. Every Python object starts with a header: [a count of the references to it, and a pointer to its type](https://docs.python.org/3/c-api/structures.html). The value comes after that. So for each step of `total += value`, Python must follow the reference, look at the types of both objects, find the code that adds them, make a new object for the result, and update the reference counts. Only one of those jobs is the addition. The rest is the price of a list that may hold anything.

**An array holds the numbers themselves**, side by side in one block, all of the same type. The type is written once, for the whole array. NumPy checks it once and hands the block to compiled code, machine instructions prepared in advance, which steps through the numbers without asking what they are.

There is a second gain. The processor fetches memory in small blocks, not single numbers. When the next number is right beside the last one, it is often there already. Behind a reference, it may be anywhere.

**Memory by hand.** Take a million different whole numbers on an ordinary 64-bit computer. As an array of 8-byte integers they need $1{,}000{,}000 \times 8$ bytes = 8 MB, plus a small label. As a list, the references alone need 8 MB. Then each number object needs at least two header fields of 8 bytes, before its value: 16 MB more. That is over 24 MB for the same information.

Writing the operation on the whole array, so that compiled code runs the loop, is called **vectorisation**. The loop has not gone away. It has moved to a place where each step is cheap.

## 4. Inside an array: shape, dtype, strides

By convention NumPy is imported as `np`:

```python
import numpy as np

table = np.array([[10, 20, 30],
                  [40, 50, 60]], dtype=np.int64)
```

This array has two directions, called **axes**: axis 0 runs down the rows and axis 1 runs along the columns. An array is a block of bytes and a short label that says how to read them:

- **shape**: the length of each axis, here `(2, 3)`
- **dtype**: the type of every element, here `int64`, an integer of 64 bits, which is 8 bytes
- **strides**: how many bytes to step to move one place along each axis

Computer memory has no rows. It is one long line of bytes. NumPy normally writes the first row, then the second:

| Byte where it starts | 0 | 8 | 16 | 24 | 32 | 40 |
|---|---|---|---|---|---|---|
| Value | 10 | 20 | 30 | 40 | 50 | 60 |

There are 6 elements of 8 bytes, so the block is **48 bytes**. One step to the right is 8 bytes. One step down skips a whole row, $3 \times 8 = 24$ bytes. So the strides are **(24, 8)**. To find element `[i, j]`:

$$
\text{offset} = i \times 24 + j \times 8
$$

For `[1, 2]` that is $24 + 16 = 40$.

### New label, same bytes

Strides make some operations almost free. **Transposing** (`table.T`) swaps rows and columns. NumPy moves nothing. It writes a new label for the same block, with shape (3, 2) and strides (8, 24).

**Reshaping** also writes a new label, but a different one. `table.reshape(3, 2)` keeps the numbers in their order and cuts the line into rows of two, with strides (16, 8). Compare `[1, 0]` in both:

- transposed: $1 \times 8 + 0 \times 24 = 8$, which holds 20
- reshaped: $1 \times 16 + 0 \times 8 = 16$, which holds 30

Same shape, different table. Using `reshape` to turn a table on its side is a common mistake, and nothing warns you.

In `reshape`, one length may be `-1`, which means "work this one out". `table.reshape(-1)` gives all 6 numbers in one row.

## 5. The dtype is a promise

Python's own integers grow as needed. An `int8` has 8 bits and that is all. It holds $2^8 = 256$ different values, from -128 to 127.

**The trap.** Take two `int8` arrays that hold 100 and add them. The true sum, 200, does not fit. The counter runs past 127 and continues from -128, so the result is $200 - 256 = -56$. There is no error. You will meet this with pictures, which are usually stored as `uint8` (0 to 255). `int64` holds values up to about 9.2 × 10¹⁸, so it is the usual choice for whole numbers, including money in cents. `float64` is the same type as Python's `float`, with the same rounding.

Convert *before* the sum that overflows: `a.astype(np.int64) + b`. Converting the result is too late, because -56 is already in it.

Three more surprises follow from "one type for the whole array":

- `np.array([1, 2.5])` makes everything `float64`.
- An array never changes its type to suit a value. If `a` holds integers, `a[0] = 9.7` stores 9. The rest is cut off silently.
- `np.array([1, None])` has dtype `object`. It holds references again, and every step goes back to ordinary Python. When an array is slow for no clear reason, look at its `dtype` first.

## 6. Views and copies

In lesson 1.5, a slice of a list was a new list. A slice of an array is not. It is a **view**: a new label on the same bytes.

```python
table = np.array([[10, 20, 30], [40, 50, 60]])
part = table[0, :2]      # row 0, first two columns
part[0] = 999
```

`table[0, 0]` is now 999 as well. `part` never had numbers of its own. It is the aliasing from lesson [1.2](02-names-and-objects.md) again.

NumPy does this on purpose: a slice of any size costs one new label. The price is that you must know which operations share:

| You write | You get |
|---|---|
| `a[2:5]`, `a[:, 0]`, `a.T` | a view |
| `a.reshape(...)` | a view when possible, otherwise a copy |
| `a[a > 5]`, `a[[0, 3]]` | a copy |
| `a + 1`, `a.copy()`, `a.astype(...)` | a new array |

Why is `a[[0, 3]]` a copy? A view needs one fixed step per axis. The rows 0, 3 and 7 have no fixed step, so no strides can describe them.

To check, ask: `np.shares_memory(a, b)`. Three habits prevent most accidents:

- **Do not change an input by accident.** Inside a function, `values = values + 1` makes a new array, while `values += 1` changes the caller's numbers.
- **Do not chain a selection and an assignment.** `a[a > 5][0] = 0` changes a copy that is then thrown away. `a[a > 5] = 0` changes `a`, because it is one single operation.
- **Copy a small piece of something huge.** A view keeps the *whole* block in memory. `a[:10].copy()` lets the rest go.

## 7. Whole-array operations

Arithmetic and comparisons work element by element: `cents * 2`, `a + b`, `cents > 1000`. NumPy calls such a function a **ufunc** (universal function). Summaries such as `sum`, `mean` and `argmax` (the position of the largest) turn many numbers into one.

A comparison gives an array of True and False, called a **mask**. Used as an index, it keeps the elements where it is True.

**By hand.** Here are the eight Spendlog purchases, in cents:

| Category | food | transport | food | home | food | transport | fun | food |
|---|---|---|---|---|---|---|---|---|
| Cents | 1250 | 300 | 480 | 6400 | 2130 | 300 | 1500 | 640 |
| `categories == "food"` | T | F | T | F | T | F | F | T |

`cents[categories == "food"]` holds 1250, 480, 2130 and 640. Their sum is **4500**, the food total from the script in [Project 1](09-project-spendlog-script.md).

Join masks with `&` (and), `|` (or) and `~` (not), and **put brackets round each comparison**: `(cents > 1000) & (cents < 5000)`. The words `and` and `or` need a single True or False, and a mask has many, so they raise an error.

Now the total for every category. `np.unique` gives the different names in alphabetical order. With `return_inverse=True` it also gives, for each purchase, the position of its name in that list:

```python
def category_totals(categories, cents):
    names, codes = np.unique(categories, return_inverse=True)
    totals = np.zeros(len(names), dtype=np.int64)
    for code in range(len(names)):
        totals[code] = cents[codes == code].sum()
    return names, totals
```

The names are food, fun, home, transport, so the codes are 0, 3, 0, 2, 0, 3, 1, 0. The totals are 4500, 1500, 6400 and 600. Together they make 13000.

There is still a Python loop, but it runs once per *category*, not once per purchase. With a million purchases and four categories it takes four steps. That is the aim: not "no loops", but **no Python step per number**.

**When it does not fit.** Some loops need the result of the step before. NumPy has `np.cumsum` for a running total, but nothing ready for "add each payment, and never let the balance go below zero". Leave such a loop in Python until a profiler complains.

## 8. Random numbers you can repeat

Experiments need made-up data, and the same data tomorrow. Make one **generator** with a fixed starting number, the **seed**:

```python
rng = np.random.default_rng(7)
cents = rng.integers(1, 10_000, size=1_000)     # 1 to 9,999
```

The same seed and the same calls give the same numbers. Do not create the generator *inside* a function that you call many times, because every call would return the same values. Pass `rng` in.

A later NumPy version [may give other numbers](https://numpy.org/doc/stable/reference/random/compatibility.html) (checked 23 December 2026). If the exact data matters, save it.

## 9. The lab: when is an array faster?

**What is compared.** Four ways to get the sum of the same whole numbers, for sizes from 10 to 1,000,000: a Python loop over a list, the built-in `sum` on the list, `np.sum` on an array, and a Python loop over the array. A fifth column times something people forget: **turning the list into an array**.

**How it stays honest.** Every method gets the same numbers from a fixed seed. The script checks that all answers agree before it times anything, and it shows the conversion apart instead of hiding it.

> Run it yourself: `uv run --with numpy code/numpy_speed_lab.py lab`

The table shows nanoseconds (billionths of a second) per item. Read it like this:

- **Down one column.** If the cost per item stays level, time grows in step with the size. If it falls as the size grows, there is a fixed cost per call that is being shared by more items.
- **`loop` against `sum()`.** `sum` runs its loop in compiled code but still meets number objects. The gap is the cost of your own loop.
- **`sum()` against `np.sum`.** Find the size where the order changes, if it does.
- **`convert` plus `np.sum`, against `sum()`.** This is the true price if your data starts as a list and you need one sum. If it is higher, NumPy does not help here.
- **`loop on array`.** Each step must wrap a raw number in a new object. If this column is no better than the first, you see why an array alone fixes nothing.

**Convert once, at the edge of the program, and stay in arrays.**

### The break-even point by hand (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Say the loop costs $a$ per item, the array $b$ per item plus a fixed $c$ per call, and the conversion $d$ per item. For one use, the array wins when

$$
a\,n > d\,n + b\,n + c \quad\Longrightarrow\quad n > \frac{c}{a - b - d}
$$

Take made-up costs: $a = 30$, $b = 1$, $d = 20$ and $c = 2000$ nanoseconds. Then $n > 2000 / 9 = 222.2$, so 223 items or more.

Now let the conversion cost $d = 35$. The loop is cheaper than converting alone, so for one use the array *never* wins, however long the list. Use the array twice, and the comparison is $60n$ against $35n + 2n + 4000$. It wins above $4000/23 = 173.9$, so from 174 items.

Then put your own measured values in the formula.

## 10. Where it breaks

- **Growing an array in a loop.** `np.append` [allocates and fills a new array each time](https://numpy.org/doc/stable/reference/generated/numpy.append.html). Adding 1,000 items one by one copies $0 + 1 + \dots + 999 = 499{,}500$ items. Collect in a list and convert once, or create the full size with `np.zeros(n)`.
- **The wrong target.** If the time goes into reading a file, arrays change nothing.

## Exercises

**1. Predict.** After these lines, what do `a` and `x` hold? Decide first, then run it.

```python
a = [1, 2, 3, 4]
b = a[1:3]
b[0] = 99
x = np.array([1, 2, 3, 4])
y = x[1:3]
y[0] = 99
z = x[x > 3]
z[0] = 0
```

<details>
<summary>Answer</summary>

`a` is still 1, 2, 3, 4, because a list slice is a new list. `x` becomes 1, 99, 3, 4, because `y` is a view and its first element is `x[1]`. The mask picks 99 and 4 into a copy, so setting `z[0]` leaves `x` alone.
</details>

**2. Sizes and strides.** An array has shape (3, 4) and dtype `float32` (4 bytes). Give its size in bytes, its strides, and the offset of `[2, 1]`.

<details>
<summary>Answer</summary>

12 elements of 4 bytes make 48 bytes. One step right is 4 bytes, one step down is 4 × 4 = 16, so the strides are (16, 4). The offset of `[2, 1]` is 2 × 16 + 1 × 4 = 36.
</details>

**3. Fix it.** This should count the purchases between 1000 and 5000 cents and give their total. It raises an error. Why? Repair it, and work out the answer for the eight purchases.

```python
middle = cents[cents > 1000 & cents < 5000]
```

<details>
<summary>Answer</summary>

`&` binds more tightly than `>` and `<`, so Python reads `cents > (1000 & cents) < 5000`. A chain like that means "the first comparison `and` the second", and `and` needs one True or False, not eight. With brackets:

```python
middle = cents[(cents > 1000) & (cents < 5000)]
count, total = len(middle), middle.sum()
```

The purchases are 1250, 2130 and 1500. The count is 3 and the total 4880.
</details>

**4. Which offer?** A nightly job takes 60 minutes: 6 to load, 42 to clean, 12 to write a report. Offer one makes the cleaning 3 times faster. Offer two removes the report. Compare them. What is the best that any work on the cleaning could reach?

<details>
<summary>Answer</summary>

Offer one: 6 + 42/3 + 12 = 32 minutes. Offer two: 60 − 12 = 48 minutes. Take the first. If cleaning took no time, 18 minutes would remain, which is 60/18 = 3.33 times faster.
</details>

**5. Write it.** Write `largest_share(categories, cents)`. It returns the name of the category with the most money and its share of the total. What should it do with an empty array? Give the result for the eight purchases by hand.

<details>
<summary>Answer</summary>

```python
def largest_share(categories, cents):
    if len(cents) == 0:
        raise ValueError("no purchases")
    names, totals = category_totals(categories, cents)
    top = totals.argmax()
    return str(names[top]), float(totals[top] / totals.sum())
```

Home has 6400 of 13000 cents, a share of about 0.492. An empty array has no largest category, so raise a clear error. `str` and `float` turn NumPy's own types into ordinary Python ones.
</details>

## Check yourself

<details>
<summary>Why keep the fastest of several timings?</summary>

Other work on the computer can only make your code slower, never faster.
</details>

<details>
<summary>A colleague kept the for loop and only replaced the list with an array. Why should you not expect a gain?</summary>

Python's loop needs objects, so each step wraps a raw number in a new one and then does what the list version did. Hand the whole operation to compiled code instead, for example `values.sum()`.
</details>

## Summary

- Profile first, then choose. A speed-up can never gain more than the share of time that the part takes.
- A list holds references to objects. An array is one block of equal-size numbers with a label: shape, dtype and strides.
- Slices, transposes and most reshapes are views on the same bytes. Masks and lists of positions make copies.
- Small integer types wrap round without an error.
- An array pays off when the numbers are many or used often, and when no Python step runs for each number.

**Next: [1.12 Broadcasting](12-broadcasting.md).** So far both arrays had the same shape. When the shapes differ, NumPy may stretch one of them to fit. That can give you a wrong number without any error.

## Further reading

- NumPy: [The absolute basics](https://numpy.org/doc/stable/user/absolute_beginners.html), [Copies and views](https://numpy.org/doc/stable/user/basics.copies.html) and [Internals](https://numpy.org/doc/stable/dev/internals.html).
- Python: [`pstats`](https://docs.python.org/3/library/pstats.html), with every way to sort a profile.
