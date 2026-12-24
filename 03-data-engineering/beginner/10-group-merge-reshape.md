# 3.10 Group, Merge and Reshape

Most reports come from three moves. **Group** many rows into one number. **Merge** two tables into one. **Reshape** a long table into a grid that people can read. In pandas each move is a single call, and each call can lose or repeat money without an error.

This lesson opens up the three calls. Then you will build one report twice, in SQL and in pandas, and explain every difference.

By the end you will be able to:

- build a group-by from integer codes, with NumPy (and, optional, a pivot)
- choose between `agg` and `transform`
- predict how many rows a merge will give, and make pandas check it
- turn a long table wide and back again, without mixing up "nothing" and "zero"
- list the places where pandas and SQL give different answers

**You need:** [lesson 3.3](03-joins.md) (joins), [lesson 3.4](04-groups-and-ctes.md) (GROUP BY) and [lesson 3.8](08-dataframes.md) (DataFrames). **Time:** about 2 hours with the lab.

The code is in [`code/reshape_lab.py`](../code/reshape_lab.py). It is written for pandas 3.0. All money is in whole pence.

## 1. The problem

Mossgate Plants has six orders. Five are paid:

| order_id | customer_id | ordered_on | value |
|---|---|---|---|
| 100 | 1 (Ada) | 2026-01-05 | 2900 |
| 101 | 1 (Ada) | 2026-01-07 | 800 |
| 102 | 2 (Ben) | 2026-01-07 | 2500 |
| 104 | 1 (Ada) | 2026-01-12 | 3000 |
| 105 | none (guest) | 2026-01-12 | 2400 |

They add up to 11600. Now someone wants the payment details next to each order:

```python
joined = paid.merge(payments, on="order_id")
joined["value_pence"].sum()
```

Order 100 was paid in two parts, so it matches two payment rows. The result has six rows, and 2900 is in there twice. The sum is $11600 + 2900 = 14500$.

Next, someone adds the city of each customer and groups by it:

```python
paid.merge(customers, on="customer_id").groupby("city")["value_pence"].sum()
```

The guest has no customer row, so order 105 is gone. This total is $11600 - 2400 = 9200$.

One line added money and the other lost it, and neither gave an error. On five thousand rows you would not see it.

## 2. How grouping works

A group-by has three steps, often called **split, apply, combine**: split the rows by a key, apply a function to each part, combine the answers.

Filtering the table once per customer would work, but with 500 customers it reads the whole table 500 times. One pass is enough if we **replace each key with a number**.

Go down the `customer_id` column. Each time you meet a new customer, give them the next free number, starting at 0. A missing customer gets -1. For all six orders, including Chloe's cancelled order 103, that gives:

| order_id | customer_id | value | code |
|---|---|---|---|
| 100 | 1 | 2900 | 0 |
| 101 | 1 | 800 | 0 |
| 102 | 2 | 2500 | 1 |
| 103 | 3 | 1200 | 2 |
| 104 | 1 | 3000 | 0 |
| 105 | none | 2400 | -1 |

A code is now a position in an array. Make an array of three zeros, and add each value at its code:

- position 0: $2900 + 800 + 3000 = 6700$
- position 1: $2500$
- position 2: $1200$

One pass over the rows, whatever the number of groups. NumPy has this loop built in. `np.bincount(codes)` counts how often each code appears, and with `weights=` it adds up the weights instead:

```python
def make_codes(keys):
    numbers, codes = {}, []
    for key in keys:
        if pd.isna(key):
            codes.append(-1)
        else:
            codes.append(numbers.setdefault(key, len(numbers)))
    return np.array(codes, dtype=np.int64), list(numbers)

def group_sum(codes, values, n_groups):
    known = codes >= 0
    return np.bincount(codes[known], weights=values[known], minlength=n_groups)
```

`setdefault` returns the number a key already has, or stores the next free one. `minlength` makes sure that a group at the end with no rows still gets a place.

Look at the line `known = codes >= 0`. We must drop the -1 codes, because `np.bincount` refuses negative numbers. **That line is where the guest's 2400 disappears.** The three totals add up to 10400, and all six orders are worth 12800.

Pandas makes the same choice. `pd.factorize` gives missing keys the code -1, and `groupby` leaves them out unless you write `dropna=False`. SQL does the opposite: GROUP BY puts all NULL keys in one group and shows it.

## 3. `agg` makes a row per group, `transform` makes one per row

There are two useful things to do with a total per group.

**Keep it.** One row per group. This is `agg`:

```python
paid.groupby("customer_id", as_index=False).agg(
    orders=("order_id", "size"),
    revenue=("value_pence", "sum"),
    largest=("value_pence", "max"),
)
```

Each line says `new_name=(column, function)`. `as_index=False` keeps `customer_id` as an ordinary column. Without it, the key becomes the index.

**Send it back.** Each row gets the total of its own group. This is `transform`, and with codes it is one indexing step:

```python
totals[codes]
```

![Orders become codes, codes become totals, and the totals are kept or sent back to the rows](../images/group-codes.svg)

`totals[codes]` has one entry per order, in the original order: 6700, 6700, 2500, 1200, 6700, and nothing for the guest. (Python reads position -1 as the last item, so the script has to blank those rows itself.)

What is it for? Comparing a row with its group. What share of Ada's spending is each of her orders?

| Order | Value | Group total | Share |
|---|---|---|---|
| 100 | 2900 | 6700 | 0.433 |
| 101 | 800 | 6700 | 0.119 |
| 104 | 3000 | 6700 | 0.448 |

The shares add up to 1, which is a free check. In pandas:

```python
total = paid.groupby("customer_id")["value_pence"].transform("sum")
paid["share"] = paid["value_pence"] / total
```

`transform` cannot change the number of rows, so it is safer than using `agg` and merging the result back. In SQL the same idea is a window: `SUM(value) OVER (PARTITION BY customer_id)`.

`transform` is also a good filter. To keep only the orders of customers who ordered at least twice:

```python
n = paid.groupby("customer_id")["order_id"].transform("size")
repeat_orders = paid[n >= 2]
```

A third method, `apply`, hands each group to any Python function. It calls Python once per group, so prefer a named function such as `"sum"` when there is one. [Lesson 3.27](../intermediate/27-fast-enough.md) is about speed.

### Three counts and one strange zero

- `"size"` counts rows.
- `"count"` counts values that are not missing.
- `"nunique"` counts different values, also without the missing ones.

One surprise: if every value in a group is missing, pandas gives the sum as **0**. SQL gives NULL. A shop that sent no figures then looks like a shop that sold nothing. Write `.sum(min_count=1)` to get a missing value unless at least one real value was there.

## 4. Merge, with the row count known in advance

Lesson 3.3 explained the joins. Here we use one fact from it. For each key, a merge pairs every left row with every right row. If key $k$ appears $l_k$ times on the left and $r_k$ times on the right, then

$$
\text{inner rows} = \sum_k l_k\,r_k
\qquad
\text{left rows} = \sum_k l_k\,\max(r_k, 1)
$$

The `max` is there because a left merge keeps a row that has no match.

Try it on all six orders and the payments. Each order appears once on the left, so $l_k = 1$:

| Order | 100 | 101 | 102 | 103 | 104 | 105 | Total |
|---|---|---|---|---|---|---|---|
| Payments | 2 | 1 | 1 | 0 | 1 | 1 | 6 |
| Inner rows | 2 | 1 | 1 | 0 | 1 | 1 | **6** |
| Left rows | 2 | 1 | 1 | 1 | 1 | 1 | **7** |

Notice the trap in the inner merge. Six orders went in and six rows came out. **The row count did not change, and the result is still wrong:** order 100 is repeated and order 103 is missing. One error hid the other. A row count alone is not enough.

### Two arguments that do the checking

`validate="many_to_one"` says: many left rows may share a key, but each key appears at most once on the right. If that is false, pandas raises `MergeError` before you get a result. `"one_to_one"` and `"one_to_many"` work the same way. `"many_to_many"` is accepted and checks nothing.

`indicator=True` adds a column `_merge` with `both`, `left_only` or `right_only`.

They catch different faults, so you need both:

| Fault | `validate` | `indicator` |
|---|---|---|
| A key is repeated in the lookup table | stops | looks normal, all `both` |
| A left row has no match | says nothing | shows `left_only` |

Most merges in a report should add columns and never add rows. Write that down as one function:

```python
def add_columns(left, right, key):
    if right[key].isna().any():
        raise ValueError(f"the lookup table has a missing {key}")
    merged = left.merge(right, on=key, how="left", validate="many_to_one", indicator=True)
    if len(merged) != len(left):
        raise ValueError(f"{len(left)} rows became {len(merged)}")
    misses = merged.loc[merged["_merge"] == "left_only", key]
    return merged.drop(columns="_merge"), misses
```

It returns the misses instead of raising an error, because a miss may be fine. A guest order has no customer. An order with no items is a fault. Only the caller knows which it is.

Payments really do have several rows per order. Sum them to one row per order first, then merge. That is the rule from lesson 3.3.

### Missing keys match each other

In SQL, NULL never equals NULL, so a NULL key matches nothing. In pandas, a missing key on the left **does** match a missing key on the right. The [merge page](https://pandas.pydata.org/docs/reference/api/pandas.merge.html) says so directly (checked 23 December 2026).

Take an example: 250 guest orders and a table of 40 support messages from people without an account. Merge them on `customer_id`. SQL gives no rows for the guests. Pandas gives $250 \times 40 = 10000$ rows, each one linking a stranger's order to a stranger's message. That is why `add_columns` refuses a lookup table with a missing key.

### Always write `on=`

If you leave out `on`, pandas uses **every column name that both tables share**. With our six orders, `orders.merge(customers)` works, because the only shared column is `customer_id`. In the full shop, both tables also have `updated_at`. Now a row matches only if the customer record and the order were changed in the same second. The code that passed on the toy table returns nearly nothing on the real one.

### Two smaller traps

**Different types.** Pandas raises an error if order `100` is a number in one table and text in the other. But the texts `"100"` and `"0100"` just do not match, and only the indicator shows it.

**Decimal ids.** One missing value turns a column of ids into decimals, so customer 1 becomes 1.0. Use the nullable whole number type: `.astype({"customer_id": "Int64"})`, with a capital I.

### Stacking is not merging

`pd.concat([january, february], ignore_index=True)` puts tables on top of each other. It lines columns up by name. If one file says `Qty` and the other `qty`, you get two columns, each half empty. Compare the column names before you stack.

## 5. Long and wide

Here are the paid items again, added up by category and day. This is the **long** shape: one row per fact.

| category | ordered_on | revenue |
|---|---|---|
| indoor | 2026-01-05 | 2400 |
| supplies | 2026-01-05 | 500 |
| indoor | 2026-01-07 | 800 |
| outdoor | 2026-01-07 | 1500 |
| supplies | 2026-01-07 | 1000 |
| outdoor | 2026-01-12 | 3000 |
| indoor | 2026-01-12 | 2400 |

And the **wide** shape, with one column per day:

| category | 01-05 | 01-07 | 01-12 | Total |
|---|---|---|---|---|
| indoor | 2400 | 800 | 2400 | 5600 |
| outdoor | | 1500 | 3000 | 4500 |
| supplies | 500 | 1000 | | 1500 |
| Total | 2900 | 3300 | 5400 | 11600 |

People read wide tables easily. Code prefers long ones. In the long shape a new day is just a new row. In the wide shape it is a new column, and every line that lists the columns must change. So **store long, show wide**.

### A pivot is a group-by with two keys (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

You already have the code for this. Give each category a code (indoor 0, outdoor 1, supplies 2, as in the wide table) and each day a code (0, 1, 2). Then number the cells of the grid from left to right, row by row:

$$
\text{cell} = \text{row code} \times \text{number of columns} + \text{column code}
$$

Outdoor on 7 January is $1 \times 3 + 1 = 4$. Supplies on 5 January is $2 \times 3 + 0 = 6$. Every pair gets its own number from 0 to 8, so `group_sum` can do the adding. Then fold the 9 totals into 3 rows of 3. (`make_codes` numbers the keys in the order it meets them, so its rows can come out in another order. The sums are the same.)

```python
def pivot_sum(row_keys, column_keys, values):
    row_codes, rows = make_codes(row_keys)
    column_codes, columns = make_codes(column_keys)
    cell = np.where((row_codes >= 0) & (column_codes >= 0),
                    row_codes * len(columns) + column_codes, -1)
    n_cells = len(rows) * len(columns)
    sums = group_sum(cell, values, n_cells)
    counts = np.bincount(cell[cell >= 0], minlength=n_cells)
    grid = np.where(counts > 0, sums, np.nan)
    return pd.DataFrame(grid.reshape(len(rows), len(columns)), index=rows, columns=columns)
```

The second `bincount` matters. The sum of a cell with no rows is 0, and the sum of a cell with a sale and an equal refund is also 0. Only the count can tell them apart. Where the count is 0 we write a missing value.

The formula also shows the price of a wide table. Its size is rows times columns, full or not. With 100,000 customers and 365 days it has 36.5 million, most of them empty.

### The pandas calls

Turning a long table into a wide one is called a **pivot**.

| Call | What it does |
|---|---|
| `pivot(index, columns, values)` | Only moves values. Raises an error if two rows want the same cell |
| `pivot_table(..., aggfunc="sum")` | Groups first, then moves |
| `melt(id_vars, var_name, value_name)` | Wide back to long |

**`pivot_table` averages by default.** Leave out `aggfunc` and it uses the mean. Indoor plants in January have three rows: 2400, 800 and 2400. The sum is 5600 and the mean is about 1867. Both look like money. Always write `aggfunc`.

The safer habit is to group first and then call plain `pivot`. If the grain is wrong, `pivot` stops you.

### Nothing is not zero

Now turn the grid back into a long table with `melt`. We started with 7 rows. We get 9, because the two empty cells became rows with a missing value. Dropping those two gives the original 7 back.

Suppose somebody filled the empty cells with 0 to make the grid look tidy. The total is still 11600, so the usual check passes. But the average day for supplies was $1500 / 2 = 750$, over the days it sold. Now it is $1500 / 3 = 500$.

Which is right? It depends on the question, and on what an empty cell means here:

- **The shop was open and sold none.** Then 0 is true, and 500 is the honest average over these three days.
- **The product was not on sale yet, or the file did not arrive.** Then 0 is an invention.

Decide first, then fill. No fill can repair one more gap. 9 January has no paid orders, so the grid has no such column. A pivot only shows keys that appear in the data. [Lesson 3.11](11-dates-and-time-series.md) fixes that with a calendar.

## 6. The lab: one report, two tools

The report shows paid revenue by month and city: the number of orders, the number of buyers, the revenue, and the share of that month's revenue. We build it in SQL (SQLite) and in pandas, from the 5,000 orders of `make_shop`.

> Run it yourself: `python code/reshape_lab.py` (from the folder `03-data-engineering/`)

The lab first computes one number in a simple way: the total of paid orders before any customer is merged in. Both reports must reach it to the penny.

The pandas version adds the city with `add_columns`, groups with `agg`, and gets the share with `transform`. Guests and customers with an unknown city get different names, because they are different problems with different owners.

To compare the reports, the lab merges them on month and city with `how="outer"` and an indicator. That exposes rows found in only one report, and rows whose numbers differ.

These are the differences to handle:

| | SQL (SQLite) | pandas default | How we align them |
|---|---|---|---|
| Missing key in a group-by | one group for NULL | rows dropped | name it before grouping |
| Missing key in a join | matches nothing | matches other missing keys | refuse it in the lookup table |
| Whole number divided by whole number | drops the fraction | keeps it | `1.0 *` in the SQL |
| Sum when all values are missing | NULL | 0 | `min_count=1` where it can happen |
| Order of the rows | not promised without ORDER BY | sorted by key | merge on keys, never compare by position |

The third row deserves a sum. Leeds has 2500 of the 11600. SQLite calculates `2500 / 11600` with whole numbers and gives 0. With `1.0 * 2500 / 11600` the answer is about 0.216.

**How to read what you see:**

- **Rows that differ.** The aim is none. If there are some, look at which column differs. Different `orders` means that the two sides hold different rows. Equal `orders` with different `revenue` points to the values.
- **Careless versions.** The lab also runs four versions with typical shortcuts and prints how far each is from the truth. A plus sign means money was counted twice, and a minus sign means rows were lost. Two of them lose the same amount. Work out why: one loses the guests in the merge, the other in the group-by.
- **Wide and back.** The total must survive the trip.

**When would this check not help?** When both reports share a wrong idea. If "revenue" should leave out delivery charges and neither side does, they agree perfectly and are both wrong. That is a question of definitions, and [lesson 3.18](../intermediate/18-star-schemas.md) deals with it.

## 7. Where it breaks

**An average of averages.** Ada's average order is $6700 / 3 \approx 2233$ and Ben's is 2500. The average of those two is about 2367. But the average order of the two customers together is $9200 / 4 = 2300$. When you group twice, carry the sum and the count, and divide at the end.

**Repairing with `drop_duplicates()`.** If a merge multiplied rows, removing the repeats can also delete real sales that look alike. Fix the grain before the merge instead.

**A lookup that changes over time.** `customers.city` holds one city per customer. If Ada moves, last month's report needs her old city. You need the history from [lesson 3.19](../intermediate/19-history-and-as-of.md).

**Suffixes.** When both tables have a column `status`, the result has `status_x` and `status_y`. Take only the columns you need from the right table, as the lab does.

## Exercises

**1. By hand.** Use `transform` on the paid orders with `ordered_on` as the key. What share of its day's revenue is each order on 7 January?

**2. Predict the rows.** Orders 100 to 105 have 2, 1, 2, 1, 1 and 1 items, and 2, 1, 1, 0, 1 and 1 payments. How many rows does an inner merge of items to payments on `order_id` give? And a left merge that starts from the items?

**3. Add a mean.** Write `group_mean(codes, values, n_groups)` with two calls to `np.bincount`. What are the results for the six orders? What happens to a group with no rows?

**4. Harder.** Change `add_columns` so that it also takes the name of a money column and raises an error if its total changes. Can this new check ever fail when `validate="many_to_one"` has passed?

<details>
<summary>Answers</summary>

1. The day total is $800 + 2500 = 3300$. The shares are $800/3300 = 0.242$ and $2500/3300 = 0.758$.
2. Inner: $4 + 1 + 2 + 0 + 1 + 1 = 9$. Left: the item of order 103 is kept, so 10.
3. Divide `group_sum(...)` by the `bincount` of the known codes, with the same `minlength`. The means are about 2233.3, 2500 and 1200. A group with no rows gives 0 divided by 0, which NumPy turns into a missing value with a warning.
4. No, not for a column from the left table. With at most one match per key, a left merge returns each left row exactly once, so the total cannot move.

</details>

## Check yourself

<details>
<summary>Your revenue per city adds up to less than total revenue. Name two likely causes.</summary>

An inner merge dropped orders whose customer has no match, or `groupby` dropped rows whose city is missing. Use a left merge with an indicator, and name the missing city before grouping.
</details>

<details>
<summary>When do you use transform instead of agg?</summary>

When each row needs a number about its group, for example a share or a filter on group size. `transform` returns one value per row, and `agg` returns one row per group.
</details>

<details>
<summary>A merge passed validate="many_to_one". What can still be wrong?</summary>

Left rows may have no match. Use `indicator=True` to see them.
</details>

## Summary

- A group-by turns keys into codes and adds values at those positions. Missing keys get -1 and are dropped by default.
- `agg` gives one row per group. `transform` sends the group's number back to every row.
- You can calculate the rows of a merge before you run it. `validate` catches repeated keys, and `indicator` catches missing matches. Use both.
- In pandas, missing keys match each other. In SQL they do not.
- A pivot turns a long table into a grid. Store long, show wide.
- An empty cell means "no rows". Whether that is zero is your decision, not a default.

**Next: [3.11 Dates and Time Series](11-dates-and-time-series.md).** An order placed at 23:30 belongs to two different days, depending on whose clock you read.

## Further reading

All pages opened on 23 December 2026.

- [pandas: group by](https://pandas.pydata.org/docs/user_guide/groupby.html). The full guide, with more on `transform` and missing keys.
- [pandas: merge](https://pandas.pydata.org/docs/reference/api/pandas.merge.html). Read the entries for `validate` and `indicator`.
- [pandas: reshaping](https://pandas.pydata.org/docs/user_guide/reshaping.html). `pivot`, `melt`, `stack` and friends, with pictures.
- Hadley Wickham, [*Tidy Data*](https://www.jstatsoft.org/article/view/v059i10) (2014). The case for the long shape: one row per observation, one column per variable.
