# 3.14 Making It Fast Enough

Mossgate Plants has a script that works out sales per category. It was written when the shop had a few thousand order lines. Now the export has millions, and two things happen. The script takes so long that people start it before lunch, and on some days it stops with a memory error.

These are two different problems: time and space. In this lesson we fix both, and we learn when to stop.

By the end you will be able to:

- measure a slow script and decide which part is worth changing
- replace a loop over rows with operations on whole columns, and explain why that helps
- work out how much memory a table needs before you load it
- compute an answer from a file that does not fit in memory, and know which answers cannot be built that way
- use Polars and DuckDB to let a planner do this work for you

**You need:** lessons [3.10](10-dataframes.md) and [3.12](12-group-merge-reshape.md). **Time:** about 2 hours with the lab.

The code is in [`code/fast_lab.py`](code/fast_lab.py). It has not been run at full size for this lesson, so we state no speeds. You will measure them on your own machine.

## 1. The slow script

Here is the script, shortened:

```python
df = pd.read_csv("items.csv")
totals = {}
for _, row in df.iterrows():
    if row["ordered_on"] >= "2026-10-01":
        value = row["qty"] * row["unit_price_pence"]
        totals[row["category"]] = totals.get(row["category"], 0) + value
```

It is correct and easy to read. For 300 rows, nobody should touch it. For millions of rows, almost every line has a fault. It loads every column, though it uses four. It keeps every row, though it needs only the last quarter. And it handles rows one at a time, which is the slowest way to use pandas.

## 2. Measure first

Suppose the script takes 60 seconds (an example). A stopwatch around each part says:

| Part | Seconds |
|---|---|
| Read the file | 45 |
| Compute | 12 |
| Write the report | 3 |

A clever trick makes the computing part take no time at all. The script now takes 48 seconds. That is $60/48 = 1.25$ times faster, the most you can ever win there.

Reading only the columns you need might cut 45 seconds to 15. That gives $15 + 12 + 3 = 30$ seconds, twice as fast, for one changed argument.

The general rule has a name, **Amdahl's law**. If a part takes a share $p$ of the time and you make it $s$ times faster, the whole becomes faster by

$$
\frac{1}{(1 - p) + p/s}
$$

For the computing part, $p = 12/60 = 0.2$. Even with $s$ without limit, the result is $1/0.8 = 1.25$, the same number as before.

So measure before you change anything:

```python
start = time.perf_counter()
df = pd.read_csv("items.csv")
print("read", time.perf_counter() - start)
```

For a longer program, `python -m cProfile -s cumulative script.py` lists the functions by time.

**Decide what "fast enough" means too.** A job that runs once a night and takes four minutes is finished.

## 3. Whole columns, not rows

The same calculation without the loop:

```python
recent = df[df["ordered_on"] >= "2026-10-01"]
value = recent["qty"] * recent["unit_price_pence"]
totals = value.groupby(recent["category"]).sum()
```

This is called **vectorising**: you write one operation on whole columns, and pandas runs the loop for you in compiled code.

### Why is the row loop so slow?

A number column in pandas is one block of memory. The values lie next to each other, all of the same type. To multiply two columns, a compiled loop reads two numbers, multiplies, writes the result and moves on. The type is checked once.

`iterrows` breaks this up. For **every row** it must:

1. pick one value out of each column's block
2. wrap each in a Python object, because they no longer share a type
3. build a pandas Series around them, with labels
4. look up `"qty"` by name, then `"unit_price_pence"` by name
5. ask Python which kind of `*` fits these two objects, and make a new object for the answer

For a million rows, that is a million Series, built and thrown away. The multiplication itself is a tiny part of the work.

`df.apply(function, axis=1)` also calls your Python function once per row with a Series. It is the same loop.

Also, `iterrows` **can change your values**. A Series has one type, so a row with whole numbers and decimals becomes all decimals, and very large ids get rounded. The [pandas documentation](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.iterrows.html) warns about this. If you must loop, `itertuples()` keeps the type of each column.

### Rules with "if" in them

People often fall back to `apply` when a rule has conditions. Say delivery costs nothing from 3,000 pence, 295 for supplies, and 495 for everything else:

```python
conditions = [df["value"] >= 3000, df["category"] == "supplies"]
df["delivery"] = np.select(conditions, [0, 295], default=495)
```

`np.select` checks the conditions in order, and the first true one wins, just like `if` and `elif`. For a single condition use `np.where`.

Other loops have a column form too:

| The loop does this | Write this |
|---|---|
| look up a value in a dictionary | `df["code"].map(lookup)` |
| compare with the row before | `df["x"] - df["x"].shift()` |
| keep a running total | `df["x"].cumsum()` |

### When a loop is right

Some rules cannot be written this way, because each step depends on the result of the last. Take a stock level that goes down with sales, but may never fall below zero: start with 5, then sell 4, sell 3, receive 2. Step by step that is 1, 0, 2. A running total gives 1, $-2$, 0, and raising the negative number to zero afterwards gives 1, 0, 0. The correction came too late.

For such a rule, take the columns out as lists, loop in plain Python, and put the result back. If that is too slow, a compiler such as Numba can help. The pandas guide on [enhancing performance](https://pandas.pydata.org/docs/user_guide/enhancingperf.html) shows how.

## 4. How much memory does a table need?

For number columns you can work it out before you load anything:

$$
\text{bytes} = \text{rows} \times \text{bytes per value}
$$

By default a whole number is stored as `int64`, which takes 8 bytes. One million rows take 8 MB per column. But a quantity between 1 and 3 does not need 8 bytes:

| Type | Holds | One million rows |
|---|---|---|
| `int8` | $-128$ to 127 | 1 MB |
| `int16` | $-32{,}768$ to 32,767 | 2 MB |
| `int32` | about $-2.1$ to 2.1 billion | 4 MB |
| `int64` | about $\pm 9.2 \times 10^{18}$ | 8 MB |

### Repeated text: `category`

The category column holds the same three words over and over. The `category` type stores each different word once, plus a small number per row that points to it. One byte per row is enough for about a hundred different words. So a million rows need about 1 MB, plus a few bytes for the three words.

If every value is different, such as an email address, you store all the texts anyway, and a number for each on top.

To see what a real table takes, call `df.memory_usage(deep=True)`.

### The trap: overflow

A small type has a hard limit, and pandas does not warn you when a calculation passes it. Take `int8` and add 100 + 100. The truth is 200, but the highest value is 127. The number wraps around: $200 - 256 = -56$.

With two columns it is harder to see. Store `qty` as `int8` and the price as `int16`. Both fit. Now a garden centre orders 30 roses at 1,500 pence:

$$
30 \times 1500 = 45{,}000 \quad\text{but}\quad 45{,}000 - 65{,}536 = -20{,}536
$$

The product of an `int8` and an `int16` column is an `int16` column, which ends at 32,767. The sale becomes a refund. No error, no warning.

Three habits prevent this:

- Choose the type for the **result**, not only for the input. Money in `int32` is safe up to 2,147,483,647 pence, about 21 million pounds per value. If that might not do, stay with `int64`.
- Shrink with `pd.to_numeric(df["qty"], downcast="integer")`, which picks a type that holds the values. `astype("int8")` does not check: it turns 300 into 44.
- Sums are safer than products. pandas and NumPy add up small integers in a 64-bit total. But the values you add must already be right.

### Peak memory is larger than the table

What stops your program is the **peak**: the most memory in use at any one moment. Take 1,000,000 rows and 9 columns of `int64`, so 72 MB. Now run `df = df[mask]`, where the mask keeps half the rows:

- the old table: 72 MB
- the mask, one byte per row: 1 MB
- the new table: 36 MB

Together that is 109 MB, because the old table can only be released once the new one is finished. A table that "just fits" does not fit. So drop columns **while reading**, not afterwards:

```python
df = pd.read_csv("items.csv",
                 usecols=["category", "ordered_on", "qty", "unit_price_pence"],
                 dtype={"category": "category", "qty": "int8", "unit_price_pence": "int32"})
```

`int8` times `int32` gives `int32`, so the 30 roses are safe here.

## 5. When the file does not fit: chunks

A sum does not need all rows at the same time. Read 100,000 rows, add them up, forget them, read the next 100,000. Memory now depends on the size of a chunk, not on the size of the file.

Here are the eight order lines of our tiny shop, all orders included, cut into two chunks of four:

| Category | Chunk 1 | Chunk 2 | Total |
|---|---|---|---|
| indoor | 2400 + 800 = 3200 | 1200 + 2400 = 3600 | 6800 |
| outdoor | 1500 | 3000 | 4500 |
| supplies | 500 | 1000 | 1500 |
| all | 5200 | 7600 | 12800 |

The total of 12,800 matches the value of all orders from lesson [3.2](02-joins.md). In code:

```python
totals = Counter()
for df in pd.read_csv(path, usecols=columns, chunksize=100_000):
    df = df[df["ordered_on"] >= FIRST_DAY]
    value = df["qty"] * df["unit_price_pence"]
    totals.update(value.groupby(df["category"]).sum().to_dict())
```

`Counter.update` adds to what is there. An ordinary dictionary would replace it, and you would report the last chunk only.

### Not everything can be added up

Now the average. Two chunks hold (1, 2, 3) and (9). Their averages are 2 and 9, and the average of those is 5.5. The truth is $15/4 = 3.75$. The single 9 counted as much as the other three together.

The fix is to carry the right pieces. An average is a sum and a count, and both can be added across chunks: $(6, 3)$ and $(9, 1)$ give $(15, 4)$.

```python
def chunk_mean(chunks):
    total = count = 0
    for chunk in chunks:
        total += sum(chunk)
        count += len(chunk)
    return total / count
```

Can we carry some small piece for the median too? Look at two cases:

| | Chunk 1 | Chunk 2 | Medians | True median of all six |
|---|---|---|---|---|
| Case A | 1, 2, 3 | 4, 5, 6 | 2 and 5 | 3.5 |
| Case B | 1, 2, 2 | 2, 5, 9 | 2 and 5 | 2 |

The chunks have the same medians and the same sizes, but the answers differ. So **no** formula can turn chunk medians into the true median. The information is gone.

So calculations fall into kinds:

| Answer | What to carry per chunk | Size of that |
|---|---|---|
| sum, count, smallest, largest | the value itself | one number |
| average | sum and count | two numbers |
| variance | count, sum, sum of squares (whole numbers, or rounding can hurt) | three numbers |
| count of different values | the set of values seen | grows with the number of different values |
| median | all values, or a count per value | grows with the number of different values |

The last row holds a trick. If a column has few different values, such as prices from a catalogue of 30 products, count how often each occurs. Those counts can be added, and they give the exact median. `chunk_median` in the lab does this.

Groups need the same care. A total per category carries three numbers. A total per order carries one number per order, and that grows with the file.

A cluster of 100 machines has the same problem, because each machine sees one chunk. We return to that in lesson [3.17](17-warehouses-and-clusters.md).

## 6. Let a planner do it

In the chunked version we did four things by hand: we chose the columns, filtered early, split the work and combined the parts. A **lazy** tool does these for you. You describe the whole calculation first. Nothing is read until you ask for the result, so the tool can improve the full plan.

### Polars

```python
query = (
    pl.scan_csv("items.csv")
    .filter(pl.col("ordered_on") >= "2026-10-01")
    .group_by("category")
    .agg((pl.col("qty") * pl.col("unit_price_pence")).sum().alias("value"))
)
print(query.explain())
result = query.collect(engine="streaming")
```

`scan_csv` only notes where the file is. `read_csv` would load it. `explain()` shows the plan, and `collect()` runs it. Two improvements have names:

- **Projection pushdown:** the reader keeps only the columns that are used later. In the plan, look for a line that says how many columns out of how many are read.
- **Predicate pushdown:** the filter moves into the reader, so rows that fail are dropped at once. In the plan, look for the filter beside the file scan, not above it as a separate step.

Say a file has 1,000,000 rows and 9 columns, and a quarter of the rows pass the filter. Loading everything keeps 9,000,000 values. With both improvements, it keeps 3 columns for 250,000 rows: 750,000 values, one twelfth.

The **streaming** engine works through the data in batches, as our chunk loop did. The [Polars documentation](https://docs.pola.rs/user-guide/concepts/streaming/) describes it. A filter can forget each batch, but a sort must see everything.

### DuckDB

DuckDB runs SQL on files, inside your Python process, without a server:

```python
duckdb.sql("""
    SELECT category, sum(qty * unit_price_pence) AS value
    FROM read_csv('items.csv')
    WHERE ordered_on >= DATE '2026-10-01'
    GROUP BY category
""").fetchall()
```

It guesses the column types from the file, uses several processor cores, and pushes filters and columns down as well. If grouping, joining or sorting needs more memory than allowed, it can write part of the work to disk. That is called **spilling**. The [DuckDB guide](https://duckdb.org/docs/current/guides/performance/how_to_tune_workloads) lists the limits: several of these steps in one query can still run out of memory. (We read both pages on 23 December 2026.)

### Which one?

| Situation | A good first choice |
|---|---|
| Fits in memory easily, and you are exploring or plotting | pandas |
| A long chain of steps in Python on a large file | Polars, lazy |
| Joins and groupings that you would write in SQL anyway | DuckDB |
| One simple total over a huge file, no new library allowed | pandas in chunks |

A new library has a cost: colleagues must learn it, and small things differ, such as how missing values behave. Try `usecols` and `dtype` first.

No tool here can avoid one cost. A CSV file is text, and every byte must be read to find the line ends, even for one column. Lesson [3.16](16-column-files.md) removes that cost with a better file format.

## 7. The lab

> Run it yourself: `python code/fast_lab.py --rows 1000000`

The script repeats the order lines of our generated shop until the file has a million rows.

**Part 1** computes quantity times price with `iterrows`, with `apply` and with whole columns. It uses only 20,000 rows, to keep the wait for the loops short.

**Part 2** answers one question, "item value per category since 1 October", in five ways: plain pandas, pandas with chosen columns and types, pandas in chunks, Polars and DuckDB. If DuckDB is not installed, it is left out.

Four choices keep the test honest:

- **Equal answers first.** If one method gives a different total, the script stops. A fast wrong answer is worth nothing.
- **Five runs, and the median.** One run may be slow because your computer was busy. The script also gives the fastest and slowest run. If two ranges overlap, do not claim a winner.
- **A warm start for everyone.** After the first read, the system keeps the file in spare memory, and later reads are quicker. So the script reads the file once before timing, and changes the order of the methods each round.
- **A new process for each run.** The system records the highest memory a process ever used, and that number never goes down.

How to read the results:

- **In part 1**, divide each loop time by the whole-column time. Then double `--loop-rows`. The loops should take about twice as long. If the whole-column version hardly changes, you are seeing its fixed start-up cost, and the ratio at this size is too small.
- **In part 2**, compare the peak with the "memory before" of the same method. The difference is what the query needed. The rest is the library itself.
- **Then triple `--rows`.** This matters most. A method whose extra memory triples will one day hit the wall. A method whose extra memory stays about level will only take longer.
- **If chunks are slower than plain pandas**, that is a normal result. Chunks save space, not always time.
- **If plain pandas wins at your real file size**, keep it.

The data is copies of one small shop, with few different values. Do not expect the same ratios on your own files.

## 8. Where it breaks

**Growing a table in a loop.** This innocent code gets slower with every step:

```python
result = pd.DataFrame()
for part in parts:
    result = pd.concat([result, part])
```

Each `concat` copies everything again. With 10 parts of 100,000 rows, the copies have 100,000, 200,000 and so on up to 1,000,000 rows. Together that is $100{,}000 \times 55 = 5.5$ million rows copied. Collect the parts in a list and call `pd.concat(parts)` once: 1 million rows copied.

**Chunks that cut a group in half.** An order with three lines may have two in one chunk and one in the next. "Orders with more than two lines" is then missed in both. Carry the count per order across chunks, and test the condition at the end.

**Guessed types that change between chunks.** pandas guesses types for each chunk. If an order id is missing only in chunk 7, that column becomes decimal there and nowhere else. State the types with `dtype=` for any job that runs more than once.

**Fast and different.** After each change, compare the new answer with the old one, on the same file. The old slow script is your best test, so keep it.

## Exercises

**1. The most you can win.** A job spends 70% of its time in one function. How much faster can the job get if you make that function 7 times faster? And if it took no time at all?

**2. Plan the memory.** A table has 20 million rows: an order id (`int64`), a quantity (`int8`), a price (`int32`) and a category stored as `category`. How much memory does it need? How much if all four were 8-byte columns?

**3. Find the overflow.** A column of type `int16` holds the price 1,200 pence, and you multiply by an `int8` quantity of 28. What is the true value, and what do you get?

**4. Remove the loop.** Write this without a loop: a customer gets the label "new" if this is their first order by date, otherwise "returning".

**5. Harder.** You need the number of different customers per month from a file that does not fit in memory. What do you carry between chunks? The file is sorted by date. How can you now use less memory?

<details>
<summary>Answers</summary>

**1.** $1/(0.3 + 0.7/7) = 1/0.4 = 2.5$ times. With no time at all: $1/0.3 = 3.33$ times.

**2.** $8 + 1 + 4 + 1 = 14$ bytes per row, so 280 MB plus a few bytes for the category names. With 8-byte columns: $32 \times 20$ million = 640 MB.

**3.** True value 33,600. The result stays `int16`, so you get $33{,}600 - 65{,}536 = -31{,}936$.

**4.** Sort by customer, date and order id. Then `first = ~df["customer_id"].duplicated()` and `np.where(first, "new", "returning")`. `duplicated` marks every repeat after the first. Decide what to do with guest orders first: their missing ids would all count as one customer.

**5.** Carry a set of customer ids for each month. You cannot add up counts per chunk, because one customer may appear in several chunks. With the file sorted by date, a month is finished when the next one starts. Write down the size of its set, then throw the set away. You hold only one month's set at a time.
</details>

## Check yourself

<details>
<summary>Your table takes 6 GB and your computer has 8 GB. Will the script run?</summary>

Perhaps not. Filters, sorts and new columns make copies, and the old and new versions exist side by side for a moment. The peak counts, not the size of the table.
</details>

<details>
<summary>Why can you combine averages from chunks, but not medians?</summary>

An average is a sum divided by a count, and both can be added. Two sets of chunks can have equal medians and equal sizes but a different overall median, so the medians do not hold enough information.
</details>

## Summary

- Time each part first. The share of time a part takes limits what you can win there.
- Work on whole columns. `iterrows` and `apply(axis=1)` build a Python object for every row.
- Memory is rows times bytes per value. Small types save space, but the result must fit too: $30 \times 1500$ overflows `int16`.
- Sums, counts and averages can be built from chunks. An exact median needs all values or a count of each.
- Polars and DuckDB read less because they plan first. Check that the answer is equal, then compare time and peak memory.

**Next: [3.15 Project 1: from messy export to a report you can defend](15-project-sales-report.md).** You take the dirty export of the shop and turn it into a report where every penny is accounted for.

## Further reading

- pandas: [Scaling to large datasets](https://pandas.pydata.org/docs/user_guide/scale.html). Columns, types and chunks, with more examples.
- pandas: [Categorical data](https://pandas.pydata.org/docs/user_guide/categorical.html). Read the parts on memory use and on combining columns.
- Polars: [Optimizations](https://docs.pola.rs/user-guide/lazy/optimizations/). The full list of what the planner changes.
