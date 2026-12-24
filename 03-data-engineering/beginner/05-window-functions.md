# 3.5 Window Functions

The owner of Mossgate Plants asks a simple question: "Do people come back and spend more?" To answer it, you want a list of orders, and next to each order, what the same customer spent last time.

`GROUP BY` cannot do this. It turns many rows into one, and the single orders are gone. A **window function** looks at a group of rows too, but it keeps every row and writes its answer beside it.

By the end you will be able to:

- put a value from another row next to the current one
- choose between `ROW_NUMBER`, `RANK` and `DENSE_RANK`
- say exactly which rows a running total adds up, including when dates repeat
- keep only the latest version of each order
- split a list of times into sessions (optional)

**You need:** lessons [3.3](03-joins.md) and [3.4](04-groups-and-ctes.md), above all `GROUP BY` and CTEs. **Time:** about 2 hours with the lab.

The code is in [`code/window_functions_lab.py`](../code/window_functions_lab.py). The SQL runs on SQLite. Where DuckDB differs, the text says so.

## 1. The problem

These are the five paid orders in our tiny shop. The value of an order is the sum of quantity times price over its items, in pence.

| order | customer | ordered on | value |
|---|---|---|---|
| 100 | 1 (Ada) | 2026-01-05 | 2900 |
| 101 | 1 (Ada) | 2026-01-07 | 800 |
| 102 | 2 (Ben) | 2026-01-07 | 2500 |
| 104 | 1 (Ada) | 2026-01-12 | 3000 |
| 105 | none (guest) | 2026-01-12 | 2400 |

Every query in this lesson starts from this table, so we give it a name with a CTE:

```sql
WITH paid AS (
    SELECT o.order_id, o.customer_id, o.ordered_on,
           SUM(i.qty * i.unit_price_pence) AS total
    FROM orders AS o
    JOIN order_items AS i ON i.order_id = o.order_id
    WHERE o.status = 'paid'
    GROUP BY o.order_id, o.customer_id, o.ordered_on
)
```

The examples below leave this part out.

You could find the previous order with what you already know: join `paid` to itself on the customer, keep only earlier orders, and take the latest of them. It works, but it does too much. Suppose one customer has 1,000 orders. Pairing each order with itself and every earlier one makes $1000 \times 1001 / 2 = 500{,}500$ pairs, and nearly all of them are thrown away.

A person would sort Ada's orders by date and read down the list, remembering the line above. That is what a window function does.

## 2. The parts of a window

```sql
SELECT order_id, customer_id, total,
       SUM(total) OVER (PARTITION BY customer_id) AS customer_total
FROM paid;
```

The word `OVER` makes this a window function. Without it, `SUM` would fold the rows together. With it, five rows go in and five rows come out. Each of Ada's three rows carries Ada's total, $2900 + 800 + 3000 = 6700$.

Inside the brackets you can say three things:

| Part | Question it answers |
|---|---|
| `PARTITION BY` | Which rows belong together? |
| `ORDER BY` | In what order do we read them? |
| the **frame** | Which of them does this row look at? |

All three are optional. `OVER ()` with nothing inside means the whole result is one window.

Two facts explain most errors:

**Windows are worked out late.** In the logical order from lesson [3.2](02-tables-and-first-queries.md), they come after `WHERE`, `GROUP BY` and `HAVING`, and before the final `ORDER BY`. So `WHERE` cannot use a window function: at that moment it does not exist yet. You need a CTE around it. And a window function only sees the rows that `WHERE` left.

**The `ORDER BY` inside `OVER` does not sort your result.** It only sets the reading order for the calculation. For sorted output, write another `ORDER BY` at the end.

## 3. Looking at another row: LAG and LEAD

`LAG(x)` gives the value of `x` in the row before this one. `LEAD(x)` gives the row after.

```sql
SELECT order_id, customer_id, total,
       LAG(total) OVER (PARTITION BY customer_id
                        ORDER BY ordered_on, order_id) AS previous
FROM paid
WHERE customer_id IS NOT NULL;
```

By hand: partition 1 is Ada, with 2900, 800 and 3000 in date order. The first order has nothing before it, so `previous` is NULL. For the second it is 2900, and for the third it is 800. Ben's only order gets NULL, not Ada's 3000, because `LAG` never looks outside its partition.

`LAG(total, 1, 0)` gives 0 instead of NULL when there is no such row. But "there was no earlier order" and "the earlier order was worth nothing" are different facts, and a 0 hides which you have.

### Why the guest is left out

NULL is not equal to NULL in a `WHERE`. But `PARTITION BY`, like `GROUP BY`, puts all NULLs in **one** partition. With 200 guest orders, 200 strangers would be treated as one very loyal customer, and each guest order would get a stranger's order as its "previous" one. No error appears. If a key can be NULL, decide what to do with those rows first.

## 4. Numbering rows

Three functions give each row a position. They differ only when rows are tied. Here are all six orders of the shop, including the cancelled one, numbered by date:

| order | ordered on | `ROW_NUMBER()` | `RANK()` | `DENSE_RANK()` |
|---|---|---|---|---|
| 100 | 5 Jan | 1 | 1 | 1 |
| 101 | 7 Jan | 2 | 2 | 2 |
| 102 | 7 Jan | 3 | 2 | 2 |
| 103 | 9 Jan | 4 | 4 | 3 |
| 104 | 12 Jan | 5 | 5 | 4 |
| 105 | 12 Jan | 6 | 5 | 4 |

- `ROW_NUMBER` always gives different numbers.
- `RANK` gives tied rows the same number, then jumps. Order 103 has three orders before it, so it gets 4.
- `DENSE_RANK` does not jump. Order 103 is on the third different date, so it gets 3.

"Exactly one row for each customer" needs `ROW_NUMBER`. "The top three prices, and everyone who shares them" needs `DENSE_RANK`.

There is a trap in the `ROW_NUMBER` column. Orders 101 and 102 have the same date, so if you write only `ORDER BY ordered_on`, the database may give either of them number 2. Add a column that breaks the tie, such as `order_id`, and the answer is always the same.

## 5. The latest row for each key

This is the pattern you will use most. The shop's export sometimes holds the same order twice: an exact copy, or an older version from before it was paid. You want one row for each order, the newest.

```sql
WITH ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY order_id
                              ORDER BY updated_at DESC) AS rn
    FROM orders
)
SELECT * FROM ranked WHERE rn = 1;
```

Take these four rows, an example made for this section:

| row | order_id | status | updated_at |
|---|---|---|---|
| a | 7 | unpaid | 09:00 |
| b | 7 | paid | 11:00 |
| c | 8 | paid | 10:00 |
| d | 8 | paid | 10:00 |

The right answer has two rows, order 7 paid and order 8 once. The shortcuts fail:

- **`SELECT DISTINCT *`** removes d, because it is an exact copy of c. It keeps both a and b, because they differ.
- **`MAX(updated_at)` for each order, joined back** drops a. But c and d both match the newest time of order 8, so both stay.
- **`RANK()`** in place of `ROW_NUMBER()` fails in the same way: c and d both get 1.
- **`ROW_NUMBER()`** keeps b, and one of c and d. They are equal, so it does not matter which.

It does matter when two rows have the same `updated_at` but different contents. Then the choice is random, and the clock cannot help you. You need another column that says which came later, such as a load number. If there is none, count such cases and report them.

DuckDB has a shorter form: add `QUALIFY ROW_NUMBER() OVER (...) = 1` to the query, and no CTE is needed. `QUALIFY` filters on a window function as `HAVING` filters on a group ([documentation](https://duckdb.org/docs/current/sql/query_syntax/qualify), checked 23 December 2026). SQLite does not have it.

## 6. Running totals, and the frame you did not write

The owner now wants a running total of paid orders by date. The obvious query is:

```sql
SELECT order_id, ordered_on, total,
       SUM(total) OVER (ORDER BY ordered_on) AS running
FROM paid;
```

Once there is an `ORDER BY` in the window, `SUM` stops adding the whole partition. It adds the rows in the **frame**: the part of the partition that the current row looks at. We wrote none, so we get the default:

```sql
RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
```

This looks like "from the start to this row". But in a `RANGE` frame, `CURRENT ROW` means this row **and every row tied with it** in the `ORDER BY`. Such rows are called **peers**. [SQLite](https://sqlite.org/windowfunctions.html), Postgres and DuckDB all do this. If you want to count single rows, ask for `ROWS`:

```sql
SUM(total) OVER (ORDER BY ordered_on, order_id
                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
```

Work out both:

| order | ordered on | value | default (`RANGE`) | `ROWS`, with a tie-breaker |
|---|---|---|---|---|
| 100 | 5 Jan | 2900 | 2900 | 2900 |
| 101 | 7 Jan | 800 | 2900 + 800 + 2500 = 6200 | 2900 + 800 = 3700 |
| 102 | 7 Jan | 2500 | 6200 | 3700 + 2500 = 6200 |
| 104 | 12 Jan | 3000 | 6200 + 3000 + 2400 = 11600 | 6200 + 3000 = 9200 |
| 105 | 12 Jan | 2400 | 11600 | 9200 + 2400 = 11600 |

![For order 101, ROWS adds two rows and RANGE adds three](../images/rows-and-range.svg)

Neither column is wrong. `RANGE` says "the total at the end of that day". `ROWS` says "the total after this order". When no dates repeat, the two agree, so this mistake passes tests on tidy data and appears later.

With `ROWS`, you need the tie-breaker. Without it, orders 101 and 102 could be read in either order, and the row in the middle could show 3700 or $2900 + 2500 = 5400$.

Other frames are written the same way. `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` is this row and the two before it. `UNBOUNDED FOLLOWING` as the end means up to the last row of the partition.

A very useful one is `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`. It answers "what had this customer spent **before** this order?" For Ada it gives NULL, 2900 and 3700. A sum over no rows is NULL. Here 0 is the true answer, so wrap it in `COALESCE(..., 0)`.

Be careful when such a column will feed a model that makes a prediction at order time. `SUM(total) OVER (PARTITION BY customer_id)` has no order, so it also adds the orders that came later. The value contains the future. Lesson 4.3 (Splits and leakage) covers this problem in full.

## 7. Seven days is not seven rows

"Sales over the last 7 days" is a common request, and `ROWS BETWEEN 6 PRECEDING` is the common wrong answer. It means seven *rows*. If a day has no sales it has no row, so the frame reaches further back.

Add up the paid orders for each date first: 2900 on the 5th, 3300 on the 7th, 5400 on the 12th. The seven days that end on 12 January are the 6th to the 12th. So the right answer for the 12th is $3300 + 5400 = 8700$. With `ROWS BETWEEN 6 PRECEDING`, there are only three rows, all three fit, and the answer is $2900 + 3300 + 5400 = 11600$.

What we need is a frame measured on the date itself. `RANGE` can do that, if the `ORDER BY` value is a number:

```sql
SELECT ordered_on,
       SUM(total) OVER (ORDER BY julianday(ordered_on)
                        RANGE BETWEEN 6 PRECEDING AND CURRENT ROW) AS last_7_days
FROM daily;
```

`daily` holds one row for each date. `julianday` is a SQLite function that turns a date into a count of days, so "6 preceding" means "up to 6 less than my value".

Now the quiet failure. SQLite keeps dates as text. If you forget `julianday` and write `ORDER BY ordered_on RANGE BETWEEN 6 PRECEDING ...`, there is no error. The SQLite page explains the rule: when a value is not a number, the boundary moves to rows that are *equal* to the current one. For the 12th you get 5400, one day instead of seven. Check one row by hand.

DuckDB has a real date type and takes a length of time: `ORDER BY CAST(ordered_on AS DATE) RANGE BETWEEN INTERVAL 6 DAYS PRECEDING AND CURRENT ROW`.

A window function never invents rows. If nobody bought anything on 13 January, the 13th has no row, although its seven-day total is not zero. To show every day, build a calendar as in lesson [3.4](04-groups-and-ctes.md) and join the sales to it.

## 8. Sessions: two windows, one after the other (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

A visitor opens five pages, at 09:00, 09:10, 09:40, 10:11 and 10:20. How many visits is that? A common rule is that a **session** ends after a silence of more than 30 minutes.

Do it by hand in two passes. First mark where a new session starts. Then count the marks so far.

| time | gap in minutes | new session? | marks so far |
|---|---|---|---|
| 09:00 | none | 1 | 1 |
| 09:10 | 10 | 0 | 1 |
| 09:40 | 30 | 0 | 1 |
| 10:11 | 31 | 1 | 2 |
| 10:20 | 9 | 0 | 2 |

Two sessions. The gap of exactly 30 minutes does not start a new one, because our rule says *more than* 30. Write that decision down.

The gap is a `LAG`, and the count so far is a running `SUM`. It is tempting to nest them, as in `SUM(CASE WHEN t - LAG(t) OVER ... END) OVER ...`. The database refuses. Use one step for each pass:

```sql
WITH marked AS (
    SELECT event_id, second,
           LAG(second) OVER (ORDER BY second, event_id) AS previous
    FROM once
)
SELECT second,
       SUM(CASE WHEN previous IS NULL OR second - previous > :gap THEN 1 ELSE 0 END)
           OVER (ORDER BY second, event_id
                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS session
FROM marked;
```

`once` holds each event one time, with its time in seconds. The test `previous IS NULL` handles the first event, which has no gap. With several visitors, add `PARTITION BY visitor_id` to **both** windows.

## 9. Build it (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

To see why this is cheap, write it in Python. This function does the work of `LAG` and a `ROWS` running sum:

```python
def previous_and_running(rows, key, order, value):
    result = []
    current, previous, running = None, None, 0
    for row in sorted(rows, key=lambda r: [r[key]] + [r[c] for c in order]):
        if row[key] != current:                      # a new partition starts
            current, previous, running = row[key], None, 0
        running += row[value]
        result.append({**row, "previous": previous, "running": running})
        previous = row[value]
    return result
```

Sort once by the partition column and then by the order columns. Read down the list with three variables in memory, and reset them when the customer changes. For 1,000 orders that is one sort and 1,000 steps, against the 500,500 pairs of the self-join.

The default frame needs one more idea. A row's peers may still be coming when we reach it, so `running_with_ties` in the script holds rows back until the date changes. Order 101 arrives and waits, with the sum at 3700. Order 102 waits too, and the sum becomes 6200. Then the 12th arrives, and both leave with 6200, as in section 6.

Most of the work is the sort, and windows with the same `PARTITION BY` and `ORDER BY` can share one. To avoid writing it twice, name it with `WINDOW w AS (...)` after the `WHERE`, and use `OVER w`. The script does this.

## 10. The lab

> Run it yourself: `python code/window_functions_lab.py` (from the folder `03-data-engineering/`)

The data is the generated shop from `shop_data.py`, with 500 customers and 5,000 orders.

**Part 1, frames and LAG.** The script runs the SQL and our Python functions (from the optional section 9) on the same orders and stops with an error if a single row differs. Agreement is good evidence, not proof: both could share one wrong idea. So the tiny tables are printed first, for you to compare with the sums above.

**Part 2, one row for each order.** We take the dirty copy of the shop, where some orders are repeated. The truth is the shop from before the faults were planted, so nothing is guessed. Three methods run: `DISTINCT`, the newest date joined back, and `ROW_NUMBER`. For each one, look at three counts:

- *missing*: orders that disappeared. This should be 0.
- *extra*: rows beyond one for each order. These would count money twice.
- *old versions*: kept rows that are not the newest. These would show paid orders as unpaid.

Section 5 tells you which count to expect above zero for which method. Predict before you look. If all three methods score the same, the planted faults are too easy to tell them apart.

**Part 3, seven days.** For each customer and date, the script adds up the last 7 days in plain Python with a loop. Then it counts how often each SQL version differs: by day number, by rows, and by text. The day-number version should never differ. The version by rows is right mainly where the customer has no older orders to reach back to.

**Part 4, sessions (optional, section 8).** The delivery scans show when each parcel was packed. We cut them into sessions, with limits of 15, 30, 60 and 120 minutes, and compare the SQL with the Python version. Look at how the number of sessions falls as the limit grows. It can never rise, because a longer limit can only join sessions. If the count changes a lot between 30 and 60 minutes, "number of sessions" says as much about your limit as about the packers.

## 11. Where it breaks

**`LAST_VALUE` returns the current row.** You want Ada's latest order number beside each of Ada's orders:

```sql
LAST_VALUE(order_id) OVER (PARTITION BY customer_id ORDER BY ordered_on, order_id)
```

The result for the three rows is 100, 101, 104, not 104 three times. The default frame ends at the current row, so the "last value" in it is the row itself. Add the frame `ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING`. Or reverse the order and use `FIRST_VALUE`, which works with the default frame.

**A filter that removes history.** Suppose you want only recent orders, and write `WHERE ordered_on >= '2026-01-07'`. Order 101 is now Ada's first visible row, so its `previous` becomes NULL and Ada looks like a new customer. Compute the window first and filter outside.

**NULLs in the order column.** With `ORDER BY updated_at DESC`, SQLite and DuckDB put NULLs last, but Postgres puts them first ([DuckDB explains the difference](https://duckdb.org/docs/current/sql/query_syntax/orderby)). There, an order with no `updated_at` wins the "latest row" contest. Write `NULLS LAST` yourself.

**One giant partition.** A window without `PARTITION BY` must bring all rows into one order. On a cluster, a group of machines that share the work, that can send every row to a single machine. Lesson [3.29](../intermediate/29-warehouses-and-clusters.md) comes back to this.

## Exercises

**1. By hand.** Rank the eight order items by quantity, highest first, with all three functions. The quantities are 2, 1, 1, 1, 2, 1, 2, 3. (Answer: `ROW_NUMBER` gives 1 to 8, `RANK` gives 1, 2, 2, 2, 5, 5, 5, 5, and `DENSE_RANK` gives 1, 2, 2, 2, 3, 3, 3, 3.)

**2. A shorter limit (optional, section 8).** Cut the page views of section 8 into sessions again with a limit of 20 minutes. (Answer: the gaps 30 and 31 are both too long, so the session numbers are 1, 1, 2, 3, 3. That is three sessions.)

**3. Shares.** Write a query that shows each of Ada's paid orders as a percentage of Ada's total. (Answer: `ROUND(100.0 * total / SUM(total) OVER (PARTITION BY customer_id), 1)`, which gives $2900/6700 = 43.3\%$, $800/6700 = 11.9\%$ and $3000/6700 = 44.8\%$.)

**4. First orders.** Return the first order of each known customer, cancelled ones included. (Answer: `ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY ordered_on, order_id)` in a CTE with `WHERE customer_id IS NOT NULL`, then `rn = 1` outside. The orders are 100, 102 and 103. Dev has no orders and is not in the result.)

**5. Harder (optional, section 9).** Add a "last 7 days" column to `previous_and_running`. Keep a queue of recent rows: add the new row at one end, and remove rows older than 6 days from the other, taking their value off the sum. Test it against `SEVEN_DAYS` in the script. Empty the queue when the customer changes.

## Check yourself

<details>
<summary>Two orders have the same date, and your running total shows the same number on both. Why?</summary>

With an ORDER BY and no frame, the default is RANGE up to the current row and its peers. Tied rows see each other. Use ROWS and a tie-breaker if you want one step for each order.
</details>

<details>
<summary>When does ROWS BETWEEN 6 PRECEDING AND CURRENT ROW equal the last seven days?</summary>

When there is exactly one row for every day, with no gaps, or when there is nothing older to reach back to. Otherwise use RANGE on a number of days, or join to a calendar first.
</details>

## Summary

- A window function looks at related rows and keeps every row. `PARTITION BY` says which rows, `ORDER BY` in what order, and the frame how far.
- The default frame includes ties. Write `ROWS` and a tie-breaker when you mean single rows.
- `ROW_NUMBER` with `rn = 1` keeps the latest version of each key. `DISTINCT` and `RANK` do not.
- Seven rows are not seven days. Use `RANGE` on a number or a real date.
- For sessions (optional, section 8), mark the starts with `LAG`, then sum the marks.

**Next: [3.6 Changing Data Safely](06-writing-and-transactions.md).** So far we have only read data. Now we change it, and the program will stop at the worst possible moment.

## Further reading

- [SQLite: Window Functions](https://sqlite.org/windowfunctions.html). The exact rules for frames, with small examples.
- [PostgreSQL: Window Functions tutorial](https://www.postgresql.org/docs/current/tutorial-window.html). A good second explanation.
- [DuckDB: Window Functions](https://duckdb.org/docs/current/sql/functions/window_functions). Covers `QUALIFY` and frames over real dates.
