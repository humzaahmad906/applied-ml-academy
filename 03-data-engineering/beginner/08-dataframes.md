# 3.8 DataFrames: Labels, Selection and Copies

You can now ask a database almost any question. But much of the daily work with data happens outside the database, in Python: a CSV file arrives, you repair it, join it to something, and pass it on. The usual tool for that is **pandas**, and its main object is the **DataFrame**, a table held in memory.

It looks like a SQL table but does not behave like one. Two differences cause most of the silent mistakes: pandas matches rows by **label**, not by position, and an edit may or may not reach the table you think you are editing.

By the end you will be able to:

- predict the result of adding two columns whose labels differ
- pick rows with `loc`, `iloc` and masks, and say which one a job needs
- explain what copy-on-write does in memory (building a small version is optional)
- say in advance whether an edit will reach the original frame

**You need:** lessons 3.2 to 3.4, and NumPy arrays from [lesson 1.11](../../01-python-software-engineering/beginner/11-numpy-arrays.md). Install pandas first: [Set up once](../README.md#setup). **Time:** about 2 hours with the lab.

This lesson is written for pandas 3, which came out on [21 January 2026](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html) (checked 23 December 2026). It changed the rules on copies and on text, so older tutorials can mislead you.

The code is in [`code/dataframes_lab.py`](../code/dataframes_lab.py). Money is in pence.

## 1. The problem: two full columns, and money goes missing

Here are the six orders of Mossgate Plants with their values.

```python
import pandas as pd

orders = pd.DataFrame({
    "order_id":    [100, 101, 102, 103, 104, 105],
    "status":      ["paid", "paid", "paid", "cancelled", "paid", "paid"],
    "total_pence": [2900, 800, 2500, 1200, 3000, 2400],
})
paid = orders[orders["status"] == "paid"]
```

The courier sends its shipping charges for the five paid orders, in the same order. We add them. (A `Series` is a single column.)

```python
shipping = pd.Series([300, 0, 450, 500, 250])
to_collect = paid["total_pence"] + shipping
```

Five values plus five values, with nothing empty on either side. The true answers are 3200, 800, 2950, 3500 and 2650, which add up to 13100. pandas gives something else. To see why, look at the **index**, the column of labels that every DataFrame and Series carries at its left edge. We never asked for one, so pandas numbered the rows from 0. The filter then removed order 103, and its label went with it:

| Label | Order | Value | Shipping with this label | Sum |
|---|---|---|---|---|
| 0 | 100 | 2900 | 300 | 3200 |
| 1 | 101 | 800 | 0 | 800 |
| 2 | 102 | 2500 | 450 | 2950 |
| 3 | (103, removed) | none | 500 | missing |
| 4 | 104 | 3000 | 250 | **3250** |
| 5 | 105 | 2400 | none | missing |

pandas matched the labels, not the positions. Two results are missing. That is the part you may notice. Order 104 is worse: it was given the shipping of order 105, so it shows 3250 instead of 3500, and that looks perfectly normal.

Now add up the result. By default, `sum()` skips missing values, so it returns 3200 + 800 + 2950 + 3250 = 10200. We are 2900 pence short, and no line of code complained.

## 2. The rule: labels first, then arithmetic

A **Series** is a one-dimensional array of values plus an index. A **DataFrame** is a set of Series that share one index. When you combine two of them, pandas does this:

1. Take every label that appears on either side.
2. For each label, look up the value on both sides.
3. If one side has no such label, the result is missing. Otherwise calculate.

This is called **alignment**. In SQL terms it is a `FULL JOIN` on the index, followed by the sum.

The smallest example: let the left side be a = 1, b = 2, and the right side b = 10, c = 20.

| Label | Left | Right | Sum |
|---|---|---|---|
| a | 1 | none | missing |
| b | 2 | 10 | 12 |
| c | none | 20 | missing |

Why would anyone want this? Because positions are fragile. If one file is sorted by name and the other by date, adding by position gives nonsense for nearly every row. Adding by label is right in any order, **as long as the labels mean something**. Row numbers mean nothing. The fault in section 1 was not alignment. It was letting accidental numbers act as a key.

So the repair is to use the real key as the label:

```python
charges = pd.DataFrame({"order_id": [105, 104, 102, 101, 100],
                        "shipping_pence": [250, 500, 450, 0, 300]})

value = paid.set_index("order_id")["total_pence"]
fee   = charges.set_index("order_id")["shipping_pence"]
to_collect = value + fee
assert to_collect.notna().all()
```

The courier's rows are now in the opposite order and it does not matter. `assert` stops the program with an error if the test after it is false. So if a charge is missing, we hear about it here, and we do not find out from a total that is too small.

### Three ways to put a column into a frame

Alignment also works when you store a column, and the kind of object you store decides whether it happens:

```python
paid.assign(fee=shipping)               # a Series: matched by label
paid.assign(fee=[300, 0, 450, 500, 250])   # a list: placed by position
paid.assign(fee=shipping.to_numpy())    # an array: placed by position
```

`assign` returns a new frame with the extra column. In the first line, the labels of `paid` are kept (0, 1, 2, 4, 5). The charge with label 3 is dropped, and label 5 gets nothing. In the other two lines there are no labels to match, so pandas can only check that the lengths are equal.

You will see `.to_numpy()` used to "fix" missing values after an addition. It also removes the only thing that could have told you the two files were in a different order. Use it only when you have checked the order yourself.

## 3. Build the matching

> Optional, go deeper: the code. Read the last paragraph of this section in any case. It shows how two repeated labels turn into 2 x 3 = 6 rows.

The rule fits in a few lines of plain Python. A label may appear more than once, so we keep a list of values for each:

```python
def aligned_add(left, right):
    """Add two lists of (label, value) the way pandas adds two Series."""
    left_rows, right_rows = defaultdict(list), defaultdict(list)
    for label, value in left:
        left_rows[label].append(value)
    for label, value in right:
        right_rows[label].append(value)

    result = []
    for label in sorted(left_rows.keys() | right_rows.keys()):
        for a in left_rows.get(label, [None]):
            for b in right_rows.get(label, [None]):
                total = None if a is None or b is None else a + b
                result.append((label, total))
    return result
```

A label with no values on one side falls back to `[None]`, which produces the missing result of step 3.

If a label appears 2 times on the left and 3 times on the right, the inner loops produce 2 x 3 = 6 rows. That is the fan-out of [lesson 3.3](03-joins.md), and now it can happen inside a plus sign. pandas does the same, with one exception: when the two indexes are identical, it skips the matching and adds row by row.

## 4. What a column holds

Each column has one **dtype**, the type of all its values. It decides how much memory a value takes and which operations make sense.

| dtype | Holds | A missing value |
|---|---|---|
| `int64` | whole numbers | not possible |
| `float64` | numbers with a decimal part | `NaN` |
| `str` | text (`object` before pandas 3) | `NaN` |
| `datetime64` | points in time | `NaT` |
| `Int64` (capital I) | whole numbers | `<NA>` |
| `object` | any Python objects, slow | anything |

The first line explains something you will meet every week. `int64` uses all of its bit patterns for numbers, so it has no room for "missing". When alignment creates a gap, pandas converts the whole column to `float64`, where the special value `NaN` (not a number) can mark it. Order 104 becomes 104.0.

For small numbers that is only ugly. For large ones it destroys data. A `float64` can hold every whole number exactly only up to 2^53 = 9,007,199,254,740,992. The next whole number, ending in 993, cannot be stored and becomes the one ending in 992. If a payment provider uses 18-digit ids, one missing id can change others in the same column.

Two ways out: ask for `Int64`, which stores the gaps separately from the numbers, or keep ids as text. You never calculate with an id, so text is honest.

### A missing value in a condition

In [lesson 3.2](02-tables-and-first-queries.md), `WHERE city <> 'London'` over our four customers kept only Ben. Dev has no city, so the condition was unknown and the row was dropped. Now in pandas:

```python
customers[customers["city"] != "London"]
```

This keeps Ben **and Dev**. With the default text type there is no "unknown". `NaN` equals nothing, so "equals" gives False and "not equals" gives True. The same business question, moved from SQL to pandas, returns different customers.

The types with a capital letter, and `"string"`, follow the SQL idea and return `<NA>`, which a filter treats as False. Say what you mean instead:

```python
known = customers["city"].notna()
customers[known & (customers["city"] != "London")]
```

## 5. Choosing rows

`loc` chooses by **label**, `iloc` by **position**, and a mask by **condition**.

After our filter, the labels of `paid` are 0, 1, 2, 4, 5. So:

- `paid.iloc[3]` is the fourth row, order 104.
- `paid.loc[4]` is the row labelled 4, also order 104.
- `paid.loc[3]` raises `KeyError`, because that label left with order 103.
- `paid.iloc[4]` is order 105, while `paid.loc[4]` is order 104. Same number, different rows, no error.

On a fresh frame, labels and positions are the same numbers. Code that mixes them up works until somebody adds a filter or a sort above it.

**Slices differ too.** `paid.iloc[0:2]` gives 2 rows, because Python leaves out the end. `paid.loc[0:2]` gives 3 rows, labels 0, 1 and 2, because a label slice [includes both ends](https://pandas.pydata.org/docs/user_guide/indexing.html).

### Masks

A comparison on a column gives a Series of True and False, called a **mask**. Put it in brackets and only the True rows stay. Combine masks with `&` (and), `|` (or) and `~` (not):

```python
big_paid = orders[(orders["status"] == "paid") & (orders["total_pence"] > 2000)]
```

The inner brackets are needed, because in Python `&` binds more tightly than `==` and `>`. The word `and` fails as well: it wants a single True or False, and a column has many.

To pick rows **and** columns, use one `loc` with both: `orders.loc[mask, ["order_id", "total_pence"]]`. The shape is always `loc[rows, columns]`. A mask carries labels too, and pandas matches them, so build it from the frame you are filtering.

## 6. Did my edit reach the original?

Start with a line that looks right and does nothing:

```python
orders[orders["status"] == "cancelled"]["total_pence"] = 0
```

We want cancelled orders to count as zero. Read it as Python does, in two steps. First `orders[mask]` builds a new frame. Then `["total_pence"] = 0` changes that new frame. No variable points to it, so it is thrown away. `orders` still says 1200.

This pattern, an edit through two pairs of brackets, is called **chained assignment**. To see why it cannot work, we have to look at memory.

![A filter copies rows, a slice shares them, and a write copies the shared column first](../images/copies-and-views.svg)

A column is an array: numbers side by side in memory. When you take part of a frame, there are two possibilities.

- **A copy.** The new frame has its own array. A filter must do this. The rows it keeps are scattered, and an array cannot have holes.
- **A view.** The new frame points at the memory of the old one. A slice such as the first two rows can do this, and so can taking out one column. It costs almost nothing.

Before pandas 3, an edit to a view changed the original, and an edit to a copy did not. Which one you had depended on how the rows were selected and on how pandas stored the columns inside. When unsure, pandas printed a `SettingWithCopyWarning`.

**Copy-on-write** ends this. The rule in pandas 3 is one sentence:

> Every frame or Series that you get from another one behaves as a copy.

The memory may still be shared, because sharing is fast. But before the first edit to shared memory, pandas gives the edited object its own array. Reading stays cheap, and an edit never travels.

So there is only one question to ask: **am I changing the object itself, or something I got out of it?**

```python
orders.loc[orders["status"] == "cancelled", "total_pence"] = 0
```

One step on `orders` itself, so it works. Chained assignment never works, and pandas 3 shows a [`ChainedAssignmentError`](https://pandas.pydata.org/docs/user_guide/migration.html) for it. Despite the name it is a warning, so the script carries on with the wrong numbers.

The same mistake has a hidden form:

```python
orders["note"].fillna("", inplace=True)      # changes a temporary column
orders["note"] = orders["note"].fillna("")   # correct
```

`inplace=True` sounds as if it changes `orders`. It changes the Series that `orders["note"]` returned.

### What is not a copy

`same = orders` is not taking something out of a frame. It is a second name for one object, as with any Python object. An edit through `same` is an edit to `orders`. The same holds for function arguments. A function that runs `frame["x"] = 1` changes the caller's frame. Copy-on-write does not protect you here. If you want a separate frame, write `orders.copy()`, or let the function use `assign`, which returns a new one.

## 7. Build copy-on-write (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The idea is small enough to write ourselves. Each column needs its array, and a counter that says how many frames use that memory. The counter sits in a one-item list, so that all of them can see the same one:

```python
@dataclass
class Column:
    values: np.ndarray
    share: list          # a list with one number: how many frames use this memory
```

Now the three methods that matter:

```python
class MiniFrame:
    def filter(self, mask):
        """Rows where mask is True. The rows are scattered, so NumPy must copy."""
        return MiniFrame({name: c.values[mask] for name, c in self.columns.items()})

    def head(self, n):
        """The first n rows. They lie side by side, so the memory is shared."""
        columns = {}
        for name, c in self.columns.items():
            c.share[0] += 1
            columns[name] = Column(c.values[:n], c.share)
        return MiniFrame._from_columns(columns)

    def set(self, name, mask, value):
        """Change one column in this frame only."""
        column = self.columns[name]
        if column.share[0] > 1:
            column.share[0] -= 1
            column = Column(column.values.copy(), [1])
            self.columns[name] = column
        column.values[mask] = value
```

Follow it with two columns, `order_id` = 100, 101, 102 and `total` = 2900, 800, 2500.

1. `first = frame.head(2)`. No numbers are copied. Both counters go from 1 to 2.
2. `first.set("total", [True, False], 0)`. The counter for `total` is 2, so the memory is shared. It drops to 1, `first` gets its own copy of the two values with a counter of 1, and only then is 0 written.
3. `frame` still has 2900, 800, 2500. `first` has 0, 800.
4. `order_id` was never edited, so the two frames still share it.

Step 4 is why this is better than copying everything to be safe. Take 10 columns of 1,000,000 `int64` values, 8 bytes each. A full copy writes 80 MB. Here, editing one shared column writes 8 MB, and reading writes nothing.

If `frame` makes the first edit instead, it also finds a counter of 2, so it is `frame` that moves to new memory. The rule is the same from both sides.

The script also has a method `get`, which hands out a column as a **read-only** array. Otherwise someone could write into the array and go around the counter. pandas does the same: `.to_numpy()` returns a read-only array when the memory is shared.

Our counter has a weakness. If `first` is deleted, nobody lowers the number, so `frame` later makes a copy it did not need. The result is correct but wasteful. Exercise 4 looks at this.

## 8. The lab: predict, then check

The script takes the small shop and makes six edits, each on a fresh frame. The index is `order_id`. **Write down yes or no for each before you run it**, in the `PREDICTIONS` dictionary at the top.

```python
# 1
paid = df[df["status"] == "paid"]
paid.loc[100, "total_pence"] = 0
# 2
totals = df["total_pence"]
totals.loc[100] = 0
# 3
df["total_pence"][df["status"] == "paid"] = 0
# 4
df.loc[df["status"] == "paid", "total_pence"] = 0
# 5
same = df
same.loc[100, "total_pence"] = 0
# 6
def add_vat_flag(frame):
    frame["has_vat"] = True
add_vat_flag(df)
```

> Run it yourself: `python code/dataframes_lab.py` (from the folder `03-data-engineering/`)

For each edit it prints your answer, whether the original changed, and which warnings appeared. An edit that does not reach the original and gives **no** warning is the one that will catch you later.

The last part uses the larger shop. It adds an invented shipping charge to every paid order in three ways: by leftover row labels, by `order_id`, and by position after the courier's file has been shuffled. It counts missing and wrong results for each.

How to read it:

- **Missing results** are visible. A check with `notna()` finds them.
- **Wrong results** are not visible. Compare the row-label method with the shuffled-array method. A method with no missing values can still be the worst one.
- **The `order_id` method** is only as good as the key. It should have neither fault here. If the courier had sent one order twice, it would add a row.

Without the shuffle, plain arrays would do as well as matching by key. Position is not always wrong. It depends on a promise about order that nobody wrote down.

<details>
<summary>The six answers, with reasons</summary>

1. No. `paid` came out of a filter. No warning, because editing your own copy is allowed.
2. No. `totals` came out of `df`. It shared memory until the edit.
3. No. Two steps, so the edit lands on a temporary column. This one gives the warning.
4. Yes. One step on `df` itself.
5. Yes. `same` is another name for the same object.
6. Yes. The function received the object, not a copy.
</details>

## 9. Where it breaks: labels that repeat

SQL can refuse a repeated key. A pandas index accepts it without a word, and then several things change.

- `df.loc[100, "total_pence"]` normally returns one number. If label 100 appears twice, it returns a Series of two.
- Arithmetic between two frames multiplies the rows, as in section 3.
- `reindex`, which puts rows into a given order of labels, [raises an error](https://pandas.pydata.org/docs/user_guide/duplicates.html).

Repeated labels appear without anyone choosing them. The usual source is `pd.concat([january, february])`. Both frames are numbered from 0, so every label comes back. Pass `ignore_index=True` if the labels mean nothing.

When a column is meant to be a key, check it at the moment you make it the index:

```python
by_id = orders.set_index("order_id")
assert by_id.index.is_unique, "order_id is repeated"
```

**Should you use an index at all?** There are two good styles. One keeps every key as an ordinary column and joins with `merge` ([lesson 3.10](10-group-merge-reshape.md)). It reads like SQL. The other uses meaningful labels, which is short and pleasant for time series and tables with one clear key. We mostly use the first. The style to avoid is a third: keeping accidental row numbers and forgetting they are there.

## Exercises

**1. By hand.** Left: x = 5, y = 7. Right: y = 1, z = 2, x = 3. What is left + right? What does `sum()` of the result give, and what is the sum of all the numbers you started with? (Answer: x 8, y 8, z missing. `sum()` gives 16. The inputs add up to 18, so the 2 has vanished.)

**2. Repeated labels.** Left has labels a, a, b with values 1, 2, 3. Right has labels a, b, b with values 1, 2, 3. How many rows does the sum have, and what are they? (Answer: 2 x 1 for a and 1 x 2 for b, so 4 rows: a 2, a 3, b 5, b 6.)

**3. Predict.** `top = orders.sort_values("total_pence").tail(2)` and then `top["total_pence"] = 0`. Does `orders` change? What are the labels of `top`? (Answer: No. `top` was derived from `orders`. The labels are 0 and 4, for orders 100 and 104, because sorting moves labels together with their rows.)

**4. Harder (optional, section 7).** Give `MiniFrame` a method `release()` that a frame calls when it is finished, so that the other frame does not make a needless copy. What goes wrong if somebody calls it twice? (Answer: it lowers the counter of each column by one. A second call lowers it again, so a column still used by two frames can show a count of 1. The next edit then writes into shared memory and reaches both frames. Drop the columns from the released frame, so that a second call has nothing to lower.)

## Check yourself

<details>
<summary>Two columns have no missing values. Why can their sum have some?</summary>

pandas matches by label. A label that exists on only one side gives a missing result.
</details>

<details>
<summary>What is the difference between loc[0:2] and iloc[0:2]?</summary>

loc works on labels and includes both ends. iloc works on positions and leaves out the end. On a fresh frame they give 3 and 2 rows.
</details>

<details>
<summary>If every result behaves as a copy, does pandas copy all the data all the time?</summary>

No. Memory is shared where possible and copied only before the first edit, and then only what is being edited.
</details>

## Summary

- Every Series and DataFrame has an index. Arithmetic matches labels first, like a full outer join.
- Leftover row numbers are a bad key. They give missing values you can see and wrong values you cannot.
- `loc` is for labels, `iloc` for positions, masks for conditions. `!=` keeps missing values in default pandas columns, unlike SQL.
- In pandas 3, anything you take out of a frame behaves as a copy. To change a frame, edit it in one step with `loc`, or build a new one with `assign`.
- A second name and a function argument are the same object, not a copy.

**Next: [3.9 Look First, Then Clean](09-look-then-clean.md).** We take a dirty export, find out what is wrong with it before touching it, and clean it without losing a single real order.

## Further reading

- pandas, [Migration guides: copy-on-write and the new string type](https://pandas.pydata.org/docs/user_guide/migration.html). The full rules and the patterns to avoid.
- pandas, [Indexing and selecting data](https://pandas.pydata.org/docs/user_guide/indexing.html). Long, but the reference for `loc` and `iloc`.
