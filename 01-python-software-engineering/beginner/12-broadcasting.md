# 1.12 Broadcasting

A model predicts three numbers. You compare them with the three true values, and the error comes out seven times too large. There is no error message. Both lists of numbers are correct, and so is the formula. The problem is a shape: one array is (3, 1) and the other is (3,).

NumPy can combine arrays of different shapes by stretching one to fit the other. This is called **broadcasting**. It saves you many loops, and it is also behind some of the quietest mistakes in numerical code.

By the end you will be able to:

- say what shape an operation gives, or that it fails, before you run it
- use `axis` and `keepdims` without guessing
- write the broadcasting rule yourself and check it against NumPy
- compare every item of one set with every item of another without a loop
- estimate the memory first, and split the work when it is too much

**You need:** lesson [1.11](11-numpy-arrays.md) (shape, strides, views). **Time:** about 3 hours with the lab.

The code is in [`code/broadcasting_lab.py`](../code/broadcasting_lab.py).

## 1. A wrong number without an error

The usual way to score predictions is the **mean squared error**: subtract, square, take the mean. Squaring makes every difference positive and makes large ones count more.

```python
predictions = np.array([[1.0], [2.0], [3.0]])   # shape (3, 1)
targets = np.array([1.0, 2.0, 4.0])             # shape (3,)
error = ((predictions - targets) ** 2).mean()
```

**What we want.** The differences are 0, 0 and -1. Squared: 0, 0, 1. The mean is $1/3$.

**What we get.** Many models return a table with one column, so the predictions have shape (3, 1). NumPy reads the targets as one *row* and compares every prediction with every target:

![Predictions stretched across, targets stretched down, and a 3 by 3 result](../images/stretching.svg)

The nine squared differences are:

| | target 1 | target 2 | target 4 |
|---|---|---|---|
| prediction 1 | 0 | 1 | 9 |
| prediction 2 | 1 | 0 | 4 |
| prediction 3 | 4 | 1 | 1 |

They add up to 21, and the mean is $21/9 = 2.33$. The right answer is on the diagonal. The other six cells are pairs that nobody asked for.

A program that improves a model by lowering this number would push each prediction towards *all* the targets at once, so towards their average.

> Run it yourself: `uv run --with numpy code/broadcasting_lab.py loss`

Look at the shape of the difference first. If it is not the shape of your data, the number after it means nothing.

## 2. `axis` is the axis that disappears

Before the rule, one word needs to be clear. A summary such as `sum` or `mean` can work along one axis:

```python
table = np.array([[10, 20, 30],
                  [40, 50, 60]])     # shape (2, 3)
```

Many people learn "axis 0 is rows" and then pick the wrong one. Use this instead: **the axis you name is the one that disappears from the shape.**

- `table.mean(axis=0)`: shape (2, 3) loses its 2 and becomes (3,). Three numbers are left, one per column: 25, 35, 45.
- `table.mean(axis=1)`: shape (2, 3) loses its 3 and becomes (2,). Two numbers are left, one per row: 20, 50.

The same words work with any number of axes. Take temperatures with shape (4, 7, 24): 4 cities, 7 days, 24 hours. The mean of each day in each city must keep city and day, so the hours must go: `axis=2`, which gives (4, 7). You may also count from the end, where `axis=-1` is the last one, or remove two at once: `axis=(1, 2)` gives (4,).

So ask what shape you want to keep, and name the rest.

## 3. The rule

The full rule, from the [NumPy manual](https://numpy.org/doc/stable/user/basics.broadcasting.html) (version 2.5, checked 23 December 2026), in our words:

1. Write the two shapes under each other, **lined up on the right**.
2. If one is shorter, fill up its left side with 1s.
3. Compare each pair of sizes. They fit if they are **equal, or if one of them is 1**. A size of 1 is stretched to match the other.
4. If any pair does not fit, NumPy raises a `ValueError`.

Go back to the first example:

| | axis 0 | axis 1 |
|---|---|---|
| predictions (3, 1) | 3 | 1 |
| targets (3,), filled up on the left | 1 | 3 |
| result | 3 | 3 |

Both pairs contain a 1, so both fit, and nothing is refused. To you, (3,) and (3, 1) are the same three numbers. To the rule, one is a row and the other is a column.

Now try the table of shape (2, 3) with its own means:

- **Column means, shape (3,).** Lined up: 2 and 1, 3 and 3. It fits, and the result is (2, 3). `table - table.mean(axis=0)` subtracts 25, 35, 45 from each row, which gives -15, -15, -15 and 15, 15, 15.
- **Row means, shape (2,).** Lined up on the right, the 2 stands under the 3. They are not equal and neither is 1. It fails.

You can see that the 2 belongs to the rows. NumPy never searches for an axis with the right size. It only counts from the right.

### What stretching costs

Nothing is copied to do the stretching. Remember from lesson 1.11 that strides say how many bytes to step along each axis. To repeat a row, NumPy uses a step of **zero bytes**. The array 10, 20, 30 in `int64` has strides (8,). Stretched to (2, 3) it has strides (0, 8): moving down stays on the same bytes, so the row appears again.

The inputs cost nothing extra, but the **result** is a new array of the full size. Section 7 shows how large that can get.

## 4. Putting the axis back

To subtract row means, they must have shape (2, 1): 2 rows, one column to stretch. There are three ways to get there.

```python
row_means = table.mean(axis=1, keepdims=True)    # (2, 1)
row_means = table.mean(axis=1)[:, None]          # (2,) becomes (2, 1)
row_means = table.mean(axis=1).reshape(-1, 1)    # the same
```

`keepdims=True` leaves the axis in place with size 1 instead of removing it. `None` inside the square brackets adds an axis of size 1 at that position. Neither copies the numbers.

Prefer `keepdims=True` when you combine a summary with the array it came from. It lines up for every axis, so there is nothing to work out. By hand: 10, 20, 30 minus 20 gives -10, 0, 10, and 40, 50, 60 minus 50 gives the same.

### The square trap

The mistake above was a lucky one, because it failed. Now take a square table:

```python
square = np.array([[1, 3],
                   [10, 20]])
wrong = square - square.mean(axis=1)
right = square - square.mean(axis=1, keepdims=True)
```

The row means are 2 and 15. As a plain (2,) array they fit the shape (2, 2), but they are used as a *row*: 2 is taken from the first column and 15 from the second.

| | Row 0 | Row 1 |
|---|---|---|
| wrong | 1 - 2 = -1, 3 - 15 = -12 | 10 - 2 = 8, 20 - 15 = 5 |
| right | 1 - 2 = -1, 3 - 2 = 1 | 10 - 15 = -5, 20 - 15 = 5 |

Two of the four numbers are even correct, by accident. So **never test array code on a square table.** Use a shape such as (2, 3) or (4, 5), where a wrong axis has to fail.

## 5. Build the rule

The rule fits in one function. It takes two shapes and gives the shape of the result:

```python
def broadcast_shape(a, b):
    axes = max(len(a), len(b))
    a = (1,) * (axes - len(a)) + tuple(a)
    b = (1,) * (axes - len(b)) + tuple(b)
    result = []
    for x, y in zip(a, b):
        if x == y or y == 1:
            result.append(x)
        elif x == 1:
            result.append(y)
        else:
            raise ValueError(f"sizes {x} and {y} do not fit")
    return tuple(result)
```

The first lines fill up with 1s on the left, so `zip` can walk through the pairs. Follow it for (2, 1, 5) and (4, 1). The second becomes (1, 4, 1). The pairs are 2 and 1, 1 and 4, 5 and 1. The result is (2, 4, 5).

Why not write `max(x, y)`? It gives the same answer until an axis has size 0, which happens when a filter finds nothing. The sizes 0 and 1 fit, and the result is **0**, because no rows stretched against one row is still no rows. `max` would say 1.

**Is it correct?** NumPy has the same function, `np.broadcast_shapes`, so we can compare on many cases. The script makes every shape with up to 3 axes and sizes from 0 to 3. There are $1 + 4 + 16 + 64 = 85$ of them, so $85 \times 85 = 7{,}225$ pairs. For each pair, both functions must give the same shape or both must refuse.

> Run it yourself: `uv run --with numpy code/broadcasting_lab.py rule`

Look at the count of different answers. Zero means that the two agree on every small case. Then change the function to use `max` and see which pairs it prints.

## 6. The lab: shares of spending, with an empty week

Now a real table. Take the eight Spendlog purchases and call days 1 to 7 week 0, days 8 to 14 week 1, and so on for four weeks. In cents:

| | Week 0 | Week 1 | Week 2 | Week 3 | Total |
|---|---|---|---|---|---|
| food | 1730 | 2130 | 640 | 0 | 4500 |
| transport | 300 | 300 | 0 | 0 | 600 |
| home | 6400 | 0 | 0 | 0 | 6400 |
| fun | 0 | 1500 | 0 | 0 | 1500 |
| **Total** | 8430 | 3930 | 640 | 0 | 13000 |

**Filling the table.** The script works out a row number and a column number for each purchase and adds the cents with `np.add.at(table, (rows, columns), cents)`. The shorter `table[rows, columns] += cents` looks the same and is wrong. Two food purchases, 1250 and 480, fall in week 0. With `+=` on repeated positions, [only one addition counts](https://numpy.org/doc/stable/reference/generated/numpy.ufunc.at.html), so money disappears. That is why the table above has totals: they must come to 13000.

**Two different questions.** The words "share of spending" can mean two things:

- *Of the money in this week, how much was food?* Divide by the week totals, `axis=0`. Each **column** then adds up to 1. For week 0: $1730/8430 = 0.205$.
- *Of all the food money, how much was in this week?* Divide by the category totals, `axis=1`. Each **row** then adds up to 1. For week 0: $1730/4500 = 0.384$.

The table has 4 categories and 4 weeks. It is square, so the trap from section 4 is waiting. Without `keepdims`, the second question divides food in week 1 by the *transport* total: $2130/600 = 3.55$. A share of 355% cannot be right, and that is a check worth having.

**The empty week.** Nobody spent anything in week 3, so its shares are $0/0$. NumPy gives **nan** ("not a number") with a warning, and nan spreads: any sum or mean that includes it is nan too. What should the answer be? There was no spending, so there is no share. Zero would claim that food was 0% of something. We keep nan, and say so in the code:

```python
def shares(table, axis):
    totals = table.sum(axis=axis, keepdims=True)
    empty = np.full(table.shape, np.nan)
    return np.divide(table, totals, out=empty, where=totals != 0)
```

`where` is broadcast like everything else. Where it is False, NumPy leaves the value that was already in `out`. If you pass `where` without `out`, those places [stay uninitialised](https://numpy.org/doc/stable/reference/generated/numpy.divide.html): they hold whatever was in memory. Always give both.

**The choice changes the answer.** What is food's typical share of a week?

- Mean over the three weeks with spending: $(0.205 + 0.542 + 1)/3 = 0.582$
- Mean over four weeks, the empty one as zero: $1.747/4 = 0.437$
- Food's share of all the money: $4500/13000 = 0.346$

The first two give every week the same weight, so week 2, with one lunch, counts as much as week 0. The last gives every cent the same weight. Choose by the question, and write the choice next to the number.

> Run it yourself: `uv run --with numpy code/broadcasting_lab.py shares`

Compare the first table with the one above. Check that the columns of the second table add up to 1, except the empty week, and that the rows of the third do. In the fourth, made without `keepdims`, look for shares above 1 and find which total each was divided by.

## 7. Every pair at once, and the bill

Sometimes the stretching from section 1 is what you want. Say `a` holds $m$ points and `b` holds $n$ points, each with $d$ coordinates. We want the distance from every point in `a` to every point in `b`.

Give each array an axis of size 1 where the other has its points:

| | axis 0 | axis 1 | axis 2 |
|---|---|---|---|
| `a[:, None, :]` | m | 1 | d |
| `b[None, :, :]` | 1 | n | d |
| difference | m | n | d |

```python
def distances(a, b):
    difference = a[:, None, :] - b[None, :, :]
    return np.sqrt((difference ** 2).sum(axis=2))
```

The coordinates disappear in the sum, and an (m, n) table is left.

**By hand.** Let `a` hold (0, 0) and (3, 4). Let `b` hold (0, 0), (6, 8) and (3, 0). The distance is the square root of the summed squares:

| | (0, 0) | (6, 8) | (3, 0) |
|---|---|---|---|
| (0, 0) | 0 | √(36 + 64) = 10 | √9 = 3 |
| (3, 4) | √(9 + 16) = 5 | √(9 + 16) = 5 | √16 = 4 |

**Now the bill.** With 10,000 points on each side and 100 coordinates in `float64`, the difference alone needs

$$
10{,}000 \times 10{,}000 \times 100 \times 8 \text{ bytes} = 80 \text{ GB}
$$

The two inputs together are 16 MB. The answer is $10{,}000 \times 10{,}000 \times 8$ bytes = 800 MB. The 80 GB only exist on the way. And `difference ** 2` makes a second array of that size while the first is still in use, so the peak is about 160 GB.

**The repair: work in chunks.** Take 100 rows of `a` at a time. Each piece then needs $100 \times 10{,}000 \times 100 \times 8$ bytes = 800 MB, twice, and only the finished distances are kept:

```python
def distances_in_chunks(a, b, rows=100):
    result = np.empty((len(a), len(b)))
    for start in range(0, len(a), rows):
        stop = start + rows
        result[start:stop] = distances(a[start:stop], b)
    return result
```

There is a Python loop again, and that is fine. It runs 100 times, not 100 million times. If you only need the nearest point for each row, keep one position per row with `argmin(axis=1)` and even the 800 MB table is not needed.

### Measure the trade (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

**What is compared.** The same 1,000 by 1,000 distances with 20 coordinates, all at once and in chunks of 500, 100, 10 and 1 rows. The script measures the peak memory with `tracemalloc` and the time in a separate run, because watching memory slows a program down. It also checks that every version gives the same distances.

Work out what to expect first. The difference has $1{,}000 \times 1{,}000 \times 20 \times 8$ bytes = 160 MB, and the squares need as much again, so the version without chunks should peak a little above 320 MB.

> Run it yourself: `uv run --with numpy code/broadcasting_lab.py memory`

- **Memory.** It should fall as the chunks get smaller, but not to zero, because the 8 MB result is always there. If the first line is far from your sum, find out which array you forgot.
- **Time.** With one row at a time, the Python loop runs 1,000 times. If that is slowest, the loop costs more than it saves. If a middle size is fastest, smaller arrays that stay close to the processor are paying off. If all at once is fastest and the memory is there, chunks do not help you here. Run it three times before you believe a small difference.

## 8. Where it breaks, and how to defend yourself

**Refuse at the border.** In a function where two shapes must be the same, say so:

```python
def strict_mse(predictions, targets):
    if predictions.shape != targets.shape:
        raise ValueError(f"shapes differ: {predictions.shape} and {targets.shape}")
    return ((predictions - targets) ** 2).mean()
```

The caller must now write `predictions.reshape(-1)` and so decide what was meant.

**Write the shapes in comments** while you work: `# (m, n, d)`.

**In-place operations cannot grow.** `a += b` must put the result into `a`. If `a` is (3,) and `b` is (3, 1), the result is (3, 3), and NumPy refuses. With `a = a + b` you would get the large array without a word.

**Other libraries do the same.** PyTorch, used for neural networks in course 5, [follows the same rule](https://docs.pytorch.org/docs/2.16/notes/broadcasting.html), and so has the same trap.

## Exercises

**1. Give the shape, or say that it fails.** Do it on paper, then check with `broadcast_shape`.

(a) (5, 1) and (4,) · (b) (3, 4) and (3,) · (c) (3, 4) and (3, 1) · (d) (2, 3) and (3, 2) · (e) (7, 2) and (1,) · (f) (8, 1, 6) and (5, 1)

<details>
<summary>Answer</summary>

(a) (5, 4). (b) Fails: 4 stands above 3. (c) (3, 4). (d) Fails: 3 stands above 2. (e) (7, 2). (f) (8, 5, 6), because (5, 1) becomes (1, 5, 1).
</details>

**2. Give the shape after a summary.** `x` has shape (4, 2, 3). What is the shape of (a) `x.sum(axis=0)`, (b) `x.sum(axis=-1)`, (c) `x.sum(axis=(0, 2))`, (d) `x.sum(axis=1, keepdims=True)`? Which of the four can be subtracted from `x`?

<details>
<summary>Answer</summary>

(a) (2, 3). (b) (4, 2). (c) (2,). (d) (4, 1, 3). From the right: (a) fits, because 2, 3 match the last two axes. (b) fails, because 2 stands under 3. (c) fails for the same reason. (d) fits, as `keepdims` always does.
</details>

**3. Fix it.** This should scale each row so that its smallest value becomes 0 and its largest 1. For which shapes does it fail, and for which is it silently wrong? Repair it, and work out the result for the rows 2, 4 and 10, 30. What happens to a row of equal values?

```python
def scale_rows(x):
    return (x - x.min(axis=1)) / (x.max(axis=1) - x.min(axis=1))
```

<details>
<summary>Answer</summary>

The minimum has shape (rows,). It lines up with the columns, so in general the code fails. It is silently wrong for square tables, and for tables with a single column. The repair:

```python
def scale_rows(x):
    low = x.min(axis=1, keepdims=True)
    high = x.max(axis=1, keepdims=True)
    return (x - low) / (high - low)
```

Row 0: (2 - 2)/2 = 0 and (4 - 2)/2 = 1. Row 1: 0/20 = 0 and 20/20 = 1. A row of equal values gives 0/0, so nan. Decide what it should be, and use `np.divide` with `out` and `where`, as in section 6.
</details>

**4. Write it.** Write `one_hot(labels, count)`. For labels 2, 0 and `count` 3 it gives a table with one row per label, and True only in the column of that label. Use no loop.

<details>
<summary>Answer</summary>

```python
def one_hot(labels, count):
    return labels[:, None] == np.arange(count)
```

The labels become (2, 1) and `np.arange(3)` is (3,), so the result is (2, 3). The rows are False, False, True and True, False, False. A label outside 0 to `count - 1` gives a row without any True, so check for that first.
</details>

**5. Work out the memory.** You compare 50,000 points with 2,000 others. Each has 3 coordinates in `float64`. How large is the difference array? How many rows may a chunk have if the difference and its squares together must stay within 240 MB?

<details>
<summary>Answer</summary>

50,000 × 2,000 × 3 × 8 bytes = 2.4 GB, and the squares need the same again. One row of `a` needs 2,000 × 3 × 8 = 48,000 bytes, twice, so 96,000 bytes. 240,000,000 / 96,000 = 2,500 rows, which makes 20 chunks. The finished table needs 50,000 × 2,000 × 8 bytes = 800 MB on top.
</details>

**6. Explain.** A colleague tested a function on a 3 by 3 table, and it passed. In use, the numbers are wrong. Give two likely reasons and a better test.

<details>
<summary>Answer</summary>

On a square table a missing `keepdims` or a wrong `axis` gives the right *shape*, so a test that only looks at the shape passes. Or the test table was too regular, for example all ones, where rows and columns have the same totals. A better test uses a (2, 3) table with different numbers and an answer worked out by hand, plus a check that must always hold, such as "each row adds up to 1".
</details>

## Check yourself

<details>
<summary>Why does (3, 1) with (3,) give (3, 3)?</summary>

Shapes line up on the right, so (3,) becomes (1, 3). Each axis then has a size of 1 on one side, and both are stretched.
</details>

<details>
<summary>Which axis do you name to get one mean per row?</summary>

The columns must disappear, so `axis=1`. Add `keepdims=True` if you want to combine the means with the table.
</details>

## Summary

- Line shapes up on the right. Sizes fit when they are equal or one of them is 1.
- `axis` names the axis that disappears. `keepdims=True` keeps it with size 1, so the result fits back onto the array.
- (3, 1) minus (3,) is a 3 by 3 table. Check that shapes match wherever they must.
- Square tables hide wrong axes. Test on shapes with different sizes.
- Multiply out the shape of the result before you compare all pairs. If it is too large, work in chunks.

**Next: [1.13 The Shell](13-the-shell.md).** We leave Python for a while and learn to work with files and programs by typing commands.

## Further reading

- NumPy, [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html). With pictures, and an example where a loop is better.
- NumPy, [`broadcast_shapes`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_shapes.html) and [`broadcast_to`](https://numpy.org/doc/stable/reference/generated/numpy.broadcast_to.html).
