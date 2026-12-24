# 3.4 Groups, Conditions and Queries in Steps

"Revenue per city" is one line of a weekly report. The query groups the paid orders by city, the numbers look reasonable, and the report goes out. Then someone adds up the cities and gets £92. The bank received £116. Nobody notices for months, because a report rarely prints the total it should have reached.

This lesson is about adding things up so that the parts and the whole agree, and about building a long query in steps that you can check.

By the end you will be able to:

- group rows and know which ones fell out on the way
- choose between `WHERE` and `HAVING`, and between the forms of `COUNT`
- avoid the average of averages
- use `CASE` to put several conditions in one row
- write a query as named steps with `WITH`, including a calendar that fills empty days

**You need:** lessons [3.2](02-tables-and-first-queries.md) and [3.3](03-joins.md). **Time:** about 2 hours with the lab.

The code is in [`code/groups_lab.py`](../code/groups_lab.py).

## 1. The problem

We need the value of each order. From the item lines of the tiny shop:

| Order | Customer | City | Status | Value in pence |
|---|---|---|---|---|
| 100 | Ada | London | paid | 2 x 1200 + 500 = 2900 |
| 101 | Ada | London | paid | 800 |
| 102 | Ben | Leeds | paid | 1500 + 2 x 500 = 2500 |
| 103 | Chloe | London | cancelled | 1200 |
| 104 | Ada | London | paid | 2 x 1500 = 3000 |
| 105 | none, a guest | unknown | paid | 3 x 800 = 2400 |

The simple query:

```sql
SELECT c.city, SUM(i.qty * i.unit_price_pence) AS paid_pence
FROM orders AS o
JOIN customers AS c   ON c.customer_id = o.customer_id
JOIN order_items AS i ON i.order_id = o.order_id
WHERE o.status = 'paid'
GROUP BY c.city;
```

By hand: London is 2900 + 800 + 3000 = 6700, and Leeds is 2500. Together that is 9200. The paid orders are worth 11600, so 2400 is missing. It is the guest order: `customer_id` is NULL, the inner join finds no partner, and the row is gone before the grouping begins.

With a left join to `customers` the row stays, and a third group appears with NULL as its city: 6700 + 2500 + 2400 = **11600**. The parts now equal the whole.

A line that says "unknown: £24" may look untidy. Keep it. It tells the reader how much the report does not know.

## 2. What GROUP BY does

`GROUP BY` puts rows with equal values into one group and returns **one row per group**. The grain changes. Before, one row was an item line. After, one row is a city.

An **aggregate function** turns the many values of a group into one:

| Function | Gives |
|---|---|
| `COUNT(*)` | number of rows |
| `COUNT(x)` | number of rows where `x` is not NULL |
| `COUNT(DISTINCT x)` | number of different values, NULL not included |
| `SUM(x)`, `AVG(x)`, `MIN(x)`, `MAX(x)` | calculated over the values that are not NULL |

For our orders, `COUNT(*)` is 6, `COUNT(customer_id)` is 5 because of the guest, and `COUNT(DISTINCT customer_id)` is 3, since Ada ordered three times. Those are three different questions: how many orders, how many orders with an account, how many customers.

This matters most after a left join. If you count orders per customer, Dev has one row, filled with NULLs. `COUNT(*)` says 1, which is wrong. `COUNT(o.order_id)` says 0.

NULL behaves in two ways here, and you have to know both:

- **As a group, NULLs belong together.** All rows with an unknown city form one group, although `NULL = NULL` is not true.
- **Inside an aggregate, NULLs are skipped.** `AVG` of 10, NULL and 20 is 30 / 2 = 15, not 30 / 3 = 10. If a missing value really means zero, say so with `COALESCE`.

A small surprise: `SUM` over no rows at all is NULL, not 0. `COUNT` over no rows is 0. That is why reports are full of `COALESCE(SUM(...), 0)`.

### Every other column must make sense

Now add a column that is neither grouped nor aggregated:

```sql
SELECT customer_id, ordered_on, COUNT(*)
FROM orders
GROUP BY customer_id;
```

Ada's group has three dates. Which one should appear in her single row? The question has no answer, and PostgreSQL and DuckDB refuse the query. SQLite accepts it and gives the date from *some* row of the group. [Its documentation](https://www.sqlite.org/lang_select.html) calls this a bare column and says the value is in many cases undefined (checked December 2026). The one exception is a query with exactly one `MIN` or `MAX`, where SQLite takes the bare columns from the row that holds it. Do not build on that. "The latest order of each customer" has a proper solution in [lesson 3.5](05-window-functions.md).

The rule: every column in `SELECT` is either in `GROUP BY` or inside an aggregate function.

## 3. WHERE or HAVING

With grouping, the logical order from lesson 3.2 has two more steps:

`FROM` and joins, `WHERE`, **`GROUP BY`**, **`HAVING`**, `SELECT`, `ORDER BY`, `LIMIT`

`WHERE` filters rows before they are grouped. `HAVING` filters groups after they are added up. The choice changes the result, not only the style. Find the orders worth more than £26:

```sql
-- right: add up the order, then test the total
SELECT order_id FROM order_items
GROUP BY order_id
HAVING SUM(qty * unit_price_pence) > 2600;

-- wrong: test each line, then group what is left
SELECT order_id FROM order_items
WHERE qty * unit_price_pence > 2600
GROUP BY order_id;
```

The first gives orders 100 (2900) and 104 (3000). In the second, order 100 has lines of 2400 and 500. Neither is above 2600, so the order is lost, although it is worth 2900.

A test on a plain column, such as `status = 'paid'`, belongs in `WHERE`. It says what you want, and the database has fewer rows to group.

## 4. The average of averages

The paid orders average 11600 / 5 = **2320** pence. Now start from a table that is already grouped by city:

| City | Orders | Sum | Average |
|---|---|---|---|
| London | 3 | 6700 | 2233.33 |
| Leeds | 1 | 2500 | 2500 |
| Unknown | 1 | 2400 | 2400 |

The average of the three averages is (2233.33 + 2500 + 2400) / 3 = **2377.78**. That is not 2320. It gives London's three orders the same weight as the single order from Leeds. To get back to the truth, weight each average by its number of orders:

$$
\frac{3 \times 2233.33 + 1 \times 2500 + 1 \times 2400}{5} = \frac{11600}{5} = 2320
$$

The top of that fraction is only the sum again. So the practical rule is: **store sums and counts, and divide at the very end.** Sums can be added to sums and counts to counts, over any set of groups. Averages, percentages and `COUNT(DISTINCT)` cannot. If one customer buys in January and in February, each month counts 1, and the two months together still have 1 customer, not 2.

Neither number is false. "The average over cities" is 2377.78. It is just rarely what anyone asked for. Say in words what you divide by.

## 5. CASE: a condition inside a query

`CASE` is the if and else of SQL. It checks its conditions from top to bottom and returns the value of the first one that is true:

```sql
CASE WHEN o.customer_id IS NULL THEN 'guest'
     WHEN c.city IS NULL        THEN 'no city'
     ELSE c.city END AS place
```

The order matters. For a guest, `c.city` is NULL too, because the left join found no customer. If you test the city first, guests end up under "no city", and two different gaps become one. A guest has nothing to repair. A customer without a city is a gap that someone can fill.

Without an `ELSE`, a row that matches nothing gets NULL. A condition that is unknown counts as not true and moves on to the next line.

### Several counts in one row

Put `CASE` inside an aggregate and you can count by different conditions side by side:

```sql
SELECT customer_id,
       COUNT(*)                                             AS orders,
       SUM(CASE WHEN status = 'paid'      THEN 1 ELSE 0 END) AS paid,
       SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) AS cancelled
FROM orders
GROUP BY customer_id;
```

For Ada this adds 1 + 1 + 1 = 3 paid and 0 + 0 + 0 = 0 cancelled. Replace the 1 by an amount and you have revenue in columns, one per category. That is how a long list becomes a wide report.

Two traps:

- **`COUNT` with `ELSE 0`.** `COUNT(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END)` over our orders gives 6, not 1. `COUNT` counts everything that is not NULL, and 0 is not NULL. Use `SUM`, or leave out the `ELSE`.
- **Division of whole numbers.** The share of cancelled orders is 1 / 6. In SQLite and PostgreSQL, dividing two integers cuts off the decimals and gives 0. In DuckDB [`/` keeps them](https://duckdb.org/docs/current/sql/functions/numeric) (checked December 2026). Write `1.0 * cancelled / orders` and it is right everywhere.

## 6. A query inside a query

Which paid orders are worth more than the average paid order? You need the average before you can compare, and `WHERE value > AVG(value)` is not allowed, because `WHERE` runs before anything is added up. So one query asks another. A query in brackets inside a query is a **subquery**. It can stand in three places:

- **where a single value is expected:** `WHERE value_pence > (SELECT AVG(value_pence) FROM order_values)`. By hand: above 2320 are 2900, 2500, 3000 and 2400. Only 800 is below, so four of five orders are "above average". One small order pulls the average down.
- **where a list is expected:** after `IN`, with the warning about NULL from lesson 3.3.
- **where a table is expected:** in `FROM`, to group something that is already grouped.

A subquery that uses a column of the outer query, like the ones after `EXISTS` in lesson 3.3, is called **correlated**. Read it as "for each outer row, ask again".

Subqueries are read from the inside out. With two levels that is fine. With four, nobody can check it, including the person who wrote it.

## 7. WITH: one step at a time

`WITH` gives a query a name, and later parts use that name like a table. Each named part is a **common table expression**, or **CTE**. Here is the city report again, repaired:

```sql
WITH order_values AS (            -- one row per order
    SELECT order_id, SUM(qty * unit_price_pence) AS value_pence
    FROM order_items
    GROUP BY order_id
),
paid_orders AS (                  -- one row per paid order
    SELECT o.order_id, v.value_pence,
           CASE WHEN o.customer_id IS NULL THEN 'guest'
                WHEN c.city IS NULL        THEN 'no city'
                ELSE c.city END AS place
    FROM orders AS o
    JOIN order_values AS v   ON v.order_id = o.order_id
    LEFT JOIN customers AS c ON c.customer_id = o.customer_id
    WHERE o.status = 'paid'
)
SELECT place,                     -- one row per place
       COUNT(*)         AS orders,
       SUM(value_pence) AS paid_pence
FROM paid_orders
GROUP BY place
ORDER BY paid_pence DESC, place;
```

It reads from top to bottom. The comment on each step gives its grain, and I recommend that habit more than any other in this lesson. When a total is wrong, replace the last `SELECT` with `SELECT * FROM paid_orders` and look at the step. By hand, that step has five rows, and their values add up to 11600.

A CTE exists only while its query runs. If ten queries need `order_values`, save it in the database under its own name, with tests, as in lesson 3.20.

### Empty days: a calendar

Now paid sales per day for 5 to 12 January. Grouping by `ordered_on` gives three rows: 2900 on the 5th, 800 + 2500 = 3300 on the 7th, and 3000 + 2400 = 5400 on the 12th. The other five days are not zero in the result. They are **absent**, because `GROUP BY` can only make groups from rows that exist.

That spoils an average. Per row it is 11600 / 3 = 3866.67 a day. Over the eight days it is 11600 / 8 = 1450.

We need a list of all days. A **recursive CTE** can build one. It refers to itself:

```sql
WITH RECURSIVE days(day) AS (
    SELECT '2026-01-05'
    UNION ALL
    SELECT date(day, '+1 day') FROM days WHERE day < '2026-01-12'
)
```

Before `UNION ALL` is the start. After it is the step, which takes a row and may produce the next one. Follow it by hand:

| Row taken | Is it before 12 January? | Row added |
|---|---|---|
| 5 January | yes | 6 January |
| 6 January | yes | 7 January |
| ... | yes | ... |
| 11 January | yes | 12 January |
| 12 January | no | none, so it stops |

One start and seven steps make eight rows. Without the `WHERE`, it would never end. `date(day, '+1 day')` is SQLite's way to add a day. Other databases write it differently, and PostgreSQL and DuckDB have `generate_series` for this job.

Then join the sales to the calendar, with the calendar on the left:

```sql
SELECT d.day, COALESCE(SUM(p.value_pence), 0) AS paid_pence
FROM days AS d
LEFT JOIN paid_orders AS p ON p.ordered_on = d.day
GROUP BY d.day
ORDER BY d.day;
```

By hand: 2900, 0, 3300, 0, 0, 0, 0, 5400. The filter on `paid` sits inside the step `paid_orders`. If you put it in a `WHERE` at the end, the empty days would disappear again, for the reason in section 4 of lesson 3.3.

Is an empty day really zero? Only if the shop was open and the data arrived. If the export for the 8th failed, zero is a false statement. Lesson 3.24 checks for that.

The same recursion walks through trees, such as categories inside categories. There, a loop in the data can keep the query running forever. `UNION` instead of `UNION ALL` drops rows it has already seen, which stops it, [at the price of remembering every row](https://www.sqlite.org/lang_with.html) (checked December 2026).

### A list inside one column: JSON

Web shops often store an event as **JSON**, a text with named values and lists. Say a table `baskets` has one row per basket, and the column `body` holds:

| basket_id | body |
|---|---|
| 1 | `{"channel": "app", "items": [{"product_id": 12, "qty": 1}, {"product_id": 13, "qty": 2}]}` |
| 2 | `{"channel": "web", "items": [{"product_id": 11, "qty": 3}]}` |
| 3 | `{"items": []}` |

Two operators reach inside. `body ->> 'channel'` gives a plain value, `app`. `body -> 'items'` gives a piece of JSON, so that you can go on from there. To count products, the list must become rows. In SQLite, `json_each` does that, with one row per item and the item in `value`. In `'$.items'`, `$` is the whole text and `.items` the key:

```sql
SELECT b.basket_id, b.body ->> 'channel' AS channel,
       i.value ->> 'product_id' AS product_id, i.value ->> 'qty' AS qty
FROM baskets AS b
JOIN json_each(b.body, '$.items') AS i;
```

The grain is now one row per item, and the old traps are back. By hand:

- Basket 1 has two items and gives two rows. `COUNT(*)` per channel says 2 for the app, where there is one basket. This is the fan-out of lesson 3.3, so use `COUNT(DISTINCT b.basket_id)`.
- Basket 3 has an empty list and gives no row. It is gone. `LEFT JOIN json_each(b.body, '$.items') AS i ON true` keeps it, with NULL for the item.

A third trap is new. Basket 3 has no `channel`, so you get NULL. If you type `'chanel'`, you get NULL for **every** row, and no error. A normal column with a wrong name would stop the query.

PostgreSQL has [the same two operators](https://www.postgresql.org/docs/current/functions-json.html), and `jsonb_array_elements(body -> 'items')` for the list. There `->>` always returns text, and as text `'10'` is smaller than `'9'`. So write `(value ->> 'qty')::int`, which turns it into a whole number. Choose the type `jsonb`, which [can be searched quickly with an index](https://www.postgresql.org/docs/current/datatype-json.html), and not `json`, which keeps the text as it was typed. In SQLite the operators need [version 3.38 or newer](https://www.sqlite.org/json1.html) (all checked December 2026).

**When to keep JSON.** Store the raw event as it came, since its shape may change without notice. But whatever you filter, join or add up often belongs in a real column, with a type and a rule against missing values. Pull it out once, in one place.

## 8. Build GROUP BY with a dictionary (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

```python
def group_sum(rows, key, value):
    groups = {}
    for row in rows:
        count, filled, total = groups.get(row[key], (0, 0, None))
        amount = row[value]
        if amount is not None:
            filled += 1
            total = amount if total is None else total + amount
        groups[row[key]] = (count + 1, filled, total)
    return groups
```

One pass over the rows, one entry per group. Each rule from section 2 is visible:

- `None` works as a dictionary key, so all unknown keys share one group.
- `count` rises for every row, like `COUNT(*)`. `filled` rises only for real values, like `COUNT(x)`.
- `total` starts as `None`, not 0. A group without any values keeps `None`, like `SUM`.
- There is no `average` in the tuple. It is `total / filled`, at the end.

Run it on two halves of the data and you can add the results together, group by group. An average alone could not be combined like that. This is how databases group data in parallel, and lesson 3.29 uses it to move less data between machines.

It also shows the cost: memory grows with the number of **groups**, not rows. Grouping a year of orders by month needs 12 entries. Grouping by order needs one for each order.

## 9. The lab: a report that checks itself

The report has one row per month of 2026. Its columns are the number of paid orders, and the revenue from London, from elsewhere, from guests, from customers with no city, and in total. It is built from steps like those in section 7, with a calendar of months.

A report like this can be checked in two directions:

- **Across.** In every month, the four parts must equal the total. The total is a plain `SUM` without `CASE`, so a place that fits no category would show up as a difference.
- **Down.** The twelve months together must equal a **control total**, calculated by another road: item lines whose order is paid, found with `EXISTS`. It uses no customers, no calendar and no `CASE`, so it does not share their faults.

A control total from the same steps would prove nothing. It would repeat the same mistake and agree with it.

> Run it yourself: `python code/groups_lab.py` (from the folder `03-data-engineering/`)

The script prints the daily sales of the tiny shop first. Compare them with the eight numbers above. Then it checks the report on three shops, and shows the simple query from section 1 for comparison.

How to read it:

- **Tiny shop.** The report and the control must both be 11600, and the simple query 9200. If yours differ, start here, where you can check every row by hand.
- **Correct shop.** The report must agree with the control. The gap to the simple query is the money from guests. A gap of a few percent is dangerous exactly because it is small: nobody sees it by looking.
- **Damaged shop.** Look at both checks. The one across can pass while the one down fails. Orders with a day-first date, such as `05/01/2026`, match no month and are missing from **every** column, so the columns still agree with each other. Orders stored twice are added twice. These two faults push in opposite directions and could even cancel, so a small difference does not mean that there are few bad rows.

If the report disagrees, do not adjust it until it fits. Find the rows: list paid orders that match no month, then order numbers that appear twice. Lesson 3.9 cleans them. And notice what the control total does **not** see. Prices typed in pounds are wrong in both sums, so both agree on a wrong number. Agreement means that no money was lost between the tables and the report. It does not mean that the tables are right.

## 10. Where this breaks

- **Too many columns in `GROUP BY`.** Someone adds a column to silence an error, and each group splits into several. Read the grain again: one row per what?
- **Grouping by a name.** Two customers called Ada become one. Group by the key, and show the name.
- **Dirty labels.** `London` and `LONDON ` are two groups. The total is right and every part is wrong. The check across cannot see it, but the number of groups can.
- **`WHERE` on an optional table.** It turns the left join back into an inner join and loses the unknown group again.
- **One long query for everything.** Ten steps in one `WITH` cannot be tested one by one. Store the shared steps.

## Exercises

**1. By hand.** Calculate paid revenue per product category. (Answer: indoor 2400 + 800 + 2400 = 5600, outdoor 1500 + 3000 = 4500, supplies 500 + 1000 = 1500. The sum is 11600, as it must be.)

**2. By hand.** What is the average amount per customer with an account, over those who paid? Why is it so far from 2320? (Answer: Ada 6700 and Ben 2500, so 9200 / 2 = 4600. It divides by customers instead of orders, and Ada has three orders.)

**3. Find the fault.** `SELECT c.name, COUNT(*) FROM customers AS c LEFT JOIN orders AS o ON o.customer_id = c.customer_id GROUP BY c.name`. Name two problems. (Answer: Dev gets 1 instead of 0, so use `COUNT(o.order_id)`. Grouping by name joins two people who share one, so group by `c.customer_id, c.name`.)

**4. Write it.** Which customers have more than one paid order? (Answer: `SELECT customer_id, COUNT(*) FROM orders WHERE status = 'paid' AND customer_id IS NOT NULL GROUP BY customer_id HAVING COUNT(*) > 1;` Only Ada. Without the test for NULL, all guest orders would form one group and look like one loyal customer.)

**5. Harder.** Add a column "share of the year" to the monthly report. Which number do you divide by, and what should the twelve shares add up to? How would you catch a mistake? (Answer: divide each month by a subquery that adds up all months, with `1.0 *` in front. The shares must add up to 1. That still passes if a month is missing from both sums, so keep the control total as well.)

**6. By hand.** How many pieces are in the three baskets of section 7, and how many baskets came from each channel? What does a plain join to `json_each` get wrong? (Answer: 1 + 2 + 3 = 6 pieces. App 1, web 1, unknown 1. The join loses the unknown basket and counts the app twice if you use `COUNT(*)`.)

## Check yourself

<details>
<summary>What is the difference between COUNT(*), COUNT(x) and COUNT(DISTINCT x)?</summary>

Rows, rows where x has a value, and different values of x. After a left join, count a column of the right table, or customers without orders get 1.
</details>

<details>
<summary>When does a condition belong in HAVING?</summary>

When it tests a group result, such as a sum or a count. Tests on plain columns belong in WHERE, before the grouping.
</details>

<details>
<summary>Why can you not combine averages from several groups?</summary>

An average has lost the number of rows behind it. Keep the sum and the count, add them up, and divide at the end.
</details>

<details>
<summary>The columns of a report add up in every row. Is the report complete?</summary>

Not necessarily. A row that never reached the report is missing from all columns alike. Compare the grand total with a control total from another road.
</details>

## Summary

- Grouping changes the grain to one row per group. Rows that fell out before it leave no trace, so show the unknown group.
- `WHERE` filters rows, `HAVING` filters groups, and `CASE` inside `SUM` puts several conditions side by side.
- Keep sums and counts. Divide last.
- Write long queries as named steps, and note the grain of each one.
- Missing days are absent, not zero. Join to a calendar.
- Check a report across and down, against a total that takes another road.

**Next: [3.5 Window Functions](05-window-functions.md).** Grouping gives one row per customer and hides the orders. Next we keep every order and still see the one before it.

## Further reading

- [SQLite: Aggregate functions](https://www.sqlite.org/lang_aggfunc.html). How each one treats NULL and whole numbers.
- [SQLite: The WITH clause](https://www.sqlite.org/lang_with.html). Recursive queries step by step, with trees and graphs.
- [PostgreSQL: Aggregate functions](https://www.postgresql.org/docs/current/functions-aggregate.html). Includes the note that a sum of no rows is NULL.
