# 3.3 Joins That Do Not Lie

The shop took £116 in payments. A colleague wants to see what was sold next to what was paid, joins two tables, and reports £170. No data was damaged. The join did exactly what it was asked to do.

By the end you will be able to:

- work out how many rows a join will return before you run it
- choose between inner, left, full, self and semi joins
- join two detailed tables without counting money twice
- find rows with no partner, and avoid the version of that query that returns nobody
- check the rows and totals of any join

**You need:** [lesson 3.2](02-tables-and-first-queries.md). **Time:** about 2 hours with the lab.

The code is in [`code/joins_lab.py`](../code/joins_lab.py). It uses the same tiny shop as lesson 3.2, plus one more table.

## 1. The problem

**payments**: one row per payment

| payment_id | order_id | amount_pence |
|---|---|---|
| 1 | 100 | 2000 |
| 2 | 100 | 900 |
| 3 | 101 | 800 |
| 4 | 102 | 2500 |
| 5 | 104 | 3000 |
| 6 | 105 | 2400 |

Order 100 was paid in two parts. Order 103 was cancelled and never paid. The payments add up to 2000 + 900 + 800 + 2500 + 3000 + 2400 = **11600** pence. The items of the five paid orders add up to 11600 too, so the books are in order.

Now the query. A **join** puts rows of two tables side by side wherever a condition holds:

```sql
SELECT SUM(i.qty * i.unit_price_pence) AS items_pence,
       SUM(p.amount_pence)             AS paid_pence
FROM order_items AS i
JOIN payments AS p ON p.order_id = i.order_id;
```

(`i` and `p` are short names for the tables. `SUM` adds up a column.)

Take order 100. It has two item lines and two payments. The condition asks only whether the order numbers are equal, and they are equal in every combination. So the database returns 2 x 2 = 4 rows:

![Two items and two payments of order 100 are connected in all four ways, so both sums double](../images/fan-out.svg)

Each item appears twice, once per payment. Each payment appears twice, once per item. Do the same for every order:

| Order | Item lines | Payments | Joined rows | Items total | Payments total |
|---|---|---|---|---|---|
| 100 | 2 | 2 | 4 | 2 x 2900 = 5800 | 2 x 2900 = 5800 |
| 101 | 1 | 1 | 1 | 800 | 800 |
| 102 | 2 | 1 | 2 | 2500 | 2 x 2500 = 5000 |
| 103 | 1 | 0 | 0 | 0 | 0 |
| 104 | 1 | 1 | 1 | 3000 | 3000 |
| 105 | 1 | 1 | 1 | 2400 | 2400 |
| **Sum** | 8 | 6 | **9** | **14500** | **17000** |

Both totals should be 11600. This growth in rows is called **fan-out**.

Look at the two totals once more. They are wrong by different amounts, and order 102 has the right items total and a wrong payments total. So comparing items with payments, order by order, would send you looking for a payment problem that does not exist.

## 2. The rule behind every join

For one value of the key, let $m$ be the number of rows on the left and $n$ the number on the right. An inner join returns $m \times n$ rows for that value. For the whole join, add up over all values $k$ (the sign $\sum$ means "add up"):

$$
\text{rows} = \sum_k m_k \, n_k
$$

Three things follow, and they cover nearly every join fault:

- **$n_k = 0$: the left rows vanish.** That is order 103.
- **$n_k = 1$: each left row stays exactly once.** Every total from the left is safe.
- **$n_k > 1$: each left row is repeated $n_k$ times**, and so is everything you add up from it.

So before you write a join, ask one question: **for one row on the left, how many rows on the right can match?** If the answer is "at most one", the right side cannot change your totals upwards. You know this when the join column is a key of the right table, and lesson 3.2 showed how to test that.

| Left | Right | Right rows per left row | Effect |
|---|---|---|---|
| order_items | orders | at most 1 | safe: `order_id` is the key of orders |
| orders | order_items | 1 or more | the grain becomes one row per item line |
| order_items | payments | 0, 1 or more | repeats and losses on both sides |

The second line is not a mistake. You often want to go from orders to their items. But the result has a new grain, one row per item line, and from then on you may not add up anything that belongs to an order. Nor does `COUNT(*)` count orders any more.

## 3. Which rows without a partner do you keep?

The types of join differ only in what they do with rows that match nothing. We join customers to orders. Ada has three orders, Ben one, Chloe one, Dev none, and order 105 has no customer.

```sql
SELECT c.name, o.order_id
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id;
```

| Join | Keeps | Rows |
|---|---|---|
| `JOIN` (or `INNER JOIN`) | matches only | 3 + 1 + 1 = 5 |
| `LEFT JOIN` | also left rows with no match: Dev | 5 + 1 = 6 |
| `FULL JOIN` | also right rows with no match: order 105 | 6 + 1 = 7 |

Where there is no partner, the columns of the missing side are filled with NULL. A `RIGHT JOIN` is a left join with the tables swapped. Most people write only left joins. SQLite has had `RIGHT` and `FULL` joins since [version 3.39](https://www.sqlite.org/releaselog/3_39_0.html) of June 2022 (checked December 2026).

Order 105 matches nobody because its `customer_id` is NULL, and a comparison with NULL is unknown. The same would hold if Dev's own id were NULL: **two NULLs never match in an SQL join.** In pandas they do, as lesson 3.10 shows.

**Choose by the question, not by habit.** "Sales per customer" can use an inner join. "Total sales, with the customer's city where we know it" needs a left join from orders, because an inner join would drop the guest order and its £24.

A `FULL JOIN` is the tool for comparing two lists that should agree, such as our payments and the bank's. Everything with a NULL on one side is a difference to explain.

## 4. ON or WHERE

You want every customer, and next to each one their paid orders, if there are any. Compare these two:

```sql
-- A: the condition belongs to the join
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id AND o.status = 'paid'

-- B: the condition comes after the join
FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id
WHERE o.status = 'paid'
```

`ON` decides **what counts as a match**. `WHERE` then filters the finished rows.

- **A.** Ada has three paid orders and Ben one. Chloe's only order was cancelled, so she has no match and stays with NULLs, as does Dev. That makes 3 + 1 + 1 + 1 = **6 rows**.
- **B.** The join gives the six rows of section 3. Then `WHERE` reads Chloe's row, `cancelled`, which is false, and Dev's, NULL, which is unknown. Both go. **4 rows** are left.

Version B is an inner join in disguise. The rule: in a left join, conditions on the **right** table go in `ON`. Conditions on the left table usually go in `WHERE`, since they decide which rows you want at all.

The same thing happens in a chain. `customers LEFT JOIN orders ... JOIN order_items ON i.order_id = o.order_id` loses Dev again, because his NULL order matches no item. Once you start with a left join, the joins that build on it must be left joins too.

## 5. Repairing the £170

### DISTINCT is not the repair

Rows are repeated, so removing repeats sounds right. Try `SUM(DISTINCT ...)` on the joined rows:

- Payments: the different amounts are 2000, 900, 800, 2500, 3000 and 2400. Their sum is 11600. Correct!
- Items: the line values are 2400, 500, 800, 1500, 1000, 3000 and 2400. The value 2400 appears for two **different** lines, the ferns in order 100 and the cacti in order 105. `DISTINCT` keeps one of them. The sum is 9200, and £24 is gone.

The payments came out right only by luck, because no two customers happened to pay the same amount. This is the worst kind of repair: it passes on a small test and fails on real data. `DISTINCT` compares **values**, but the question is about **rows**.

`SELECT DISTINCT` on whole rows has the opposite weakness. If you include `line_no` and `payment_id`, all four rows of order 100 differ and nothing is removed. If you leave them out, two equal lines melt into one.

When you feel the need for `DISTINCT` after a join, find out which table repeats.

### Bring both sides to the same grain first

We want one row per order. So make each side one row per order **before** joining:

```sql
WITH items AS (
    SELECT order_id, SUM(qty * unit_price_pence) AS items_pence
    FROM order_items
    GROUP BY order_id
),
paid AS (
    SELECT order_id, SUM(amount_pence) AS paid_pence
    FROM payments
    GROUP BY order_id
)
SELECT o.order_id, o.status, i.items_pence,
       COALESCE(p.paid_pence, 0) AS paid_pence
FROM orders AS o
LEFT JOIN items AS i ON i.order_id = o.order_id
LEFT JOIN paid  AS p ON p.order_id = o.order_id
ORDER BY o.order_id;
```

`GROUP BY order_id` makes one row per order, and `WITH` gives a query a name so that you can use it like a table. Lesson 3.4 covers both.

Now every $n_k$ is 0 or 1, so no row can be repeated. The left joins keep orders with no payment. By hand: order 100 has items 2400 + 500 = 2900 and payments 2000 + 900 = 2900. Order 103 has items of 1200 and paid 0, which is right for a cancelled order. The paid column adds up to 11600, and the items column to 11600 + 1200 = 12800.

Zero is a fair value here: no payment row means that nothing was paid. Compare that with the missing amount in lesson 3.2, where we did not know.

## 6. Two joins with special names

### A self join: a table with itself

Which products are bought together? Both facts are in `order_items`, so we need it twice, under two names:

```sql
SELECT a.order_id, a.product_id, b.product_id
FROM order_items AS a
JOIN order_items AS b
  ON b.order_id = a.order_id AND a.product_id < b.product_id;
```

The `<` matters. Without it, order 100 gives 2 x 2 = 4 rows: Fern with Fern, Fern with Pot, Pot with Fern, Pot with Pot. With it, only Fern with Pot is left. The tiny shop gives two pairs: Fern and Pot in order 100, Rose and Pot in order 102. Large orders grow fast, since 100 different products in one order make 100 x 99 / 2 = 4,950 pairs.

### A semi join: only ask whether a match exists

"Which customers have ordered?" is a yes or no question about each customer. A normal join gives Ada three times. `EXISTS` asks the question directly:

```sql
SELECT c.name
FROM customers AS c
WHERE EXISTS (SELECT 1 FROM orders AS o WHERE o.customer_id = c.customer_id);
```

For each customer, the inner query looks for at least one order. The `1` only fills a place, because we need no column. The result can never have more rows than `customers`, however many orders there are, so it cannot fan out. This is called a **semi join**. DuckDB also lets you write it as [`SEMI JOIN`](https://duckdb.org/docs/current/sql/query_syntax/from) (checked December 2026). Use one whenever you need nothing from the second table but its existence.

## 7. Who never ordered? The query that returns nobody

The opposite is an **anti join**: customers with no order. The answer is Dev. The query most people write first is this:

```sql
SELECT name FROM customers
WHERE customer_id NOT IN (SELECT customer_id FROM orders);
```

It returns nobody. The list contains the NULL of the guest order. Work it out for Dev, who has id 4:

`4 NOT IN (1, 1, 2, 3, 1, NULL)` means NOT (4 = 1 OR 4 = 1 OR 4 = 2 OR 4 = 3 OR 4 = 1 OR 4 = NULL).

The first five are false and the last is unknown. False OR unknown is unknown, and NOT unknown is unknown. Dev is dropped. In plain words: the database cannot rule out that the unknown customer is Dev.

So **a single NULL in the list makes `NOT IN` return nothing at all**, in every database that follows the SQL rules. [PostgreSQL's manual](https://www.postgresql.org/docs/current/functions-subquery.html) describes the same behaviour (checked December 2026). Plain `IN` is safer, because one true comparison is enough.

Two good ways:

```sql
-- 1. NOT EXISTS
SELECT c.name FROM customers AS c
WHERE NOT EXISTS (SELECT 1 FROM orders AS o WHERE o.customer_id = c.customer_id);

-- 2. LEFT JOIN, then keep the rows without a partner
SELECT c.name FROM customers AS c
LEFT JOIN orders AS o ON o.customer_id = c.customer_id
WHERE o.order_id IS NULL;
```

In the first, the comparison with the guest order is unknown, so that row is not found, and for Dev nothing else is found either. `NOT EXISTS` is true and he is returned.

In the second, test the **key** of the right table. A column that may be empty for other reasons, such as a note, would also catch customers who did order.

I recommend `NOT EXISTS`. It says what you mean, and it cannot be broken by a NULL.

## 8. Build it: a join, and a prediction of its size

> Optional, go deeper: the two pieces of Python. The SQL query with HAVING at the end of this section is not optional. Read on from "You can ask the same thing in SQL before a large join".

The plainest join compares every left row with every right row:

```python
def join(left, right, key, how="inner"):
    pairs, matched_right = [], set()
    for l_row in left:
        found = False
        for i, r_row in enumerate(right):
            if l_row[key] is not None and l_row[key] == r_row[key]:
                pairs.append((l_row, r_row))
                matched_right.add(i)
                found = True
        if not found and how in ("left", "full"):
            pairs.append((l_row, None))
    if how == "full":
        pairs += [(None, r) for i, r in enumerate(right) if i not in matched_right]
    return pairs
```

Without `is not None`, Python would match NULL with NULL, since `None == None` is true. And `found` is a yes or no per left row, while `pairs` grows with every match. That is fan-out. (Real databases avoid comparing every pair. Lesson 3.26 builds the methods they use.)

The formula of section 2 needs no join at all, only the counts per key:

```python
in_left = Counter(k for k in left_keys if k is not None)
in_right = Counter(k for k in right_keys if k is not None)
inner = sum(n * in_right[k] for k, n in in_left.items())
```

You can ask the same thing in SQL before a large join. Which keys are repeated on the side that should be unique? (`HAVING` keeps the groups that pass a test, see lesson 3.4.)

```sql
SELECT order_id, COUNT(*) AS n
FROM payments
GROUP BY order_id
HAVING COUNT(*) > 1;
```

If this returns rows, a join to `payments` will fan out. In the tiny shop it finds order 100.

## 9. The lab: check a join by its totals

A row count alone is a weak check. Suppose 8 item lines are joined to a damaged `orders` table. One line loses its order, and another line's order is stored twice. That is 8 - 1 + 1 = 8 rows, the same as before, and two faults hide each other. So `check_join` compares three things before and after:

1. **Different keys.** Fewer than before means rows were lost.
2. **Rows minus different keys.** More than before means rows were repeated.
3. **The total** of a column from the starting table. A left join that only adds columns must not change it at all.

> Run it yourself: `python code/joins_lab.py` (from the folder `03-data-engineering/`)

The script first compares the prediction, our own join and SQLite for inner, left and full joins, and stops if they differ. It then starts from `order_items`, checking five joins on three shops: the tiny one, a correct one with 5,000 orders, and the same one with planted faults (orders stored twice, and items whose order is missing).

How to read each line:

- **Items to payments.** Expect trouble in every shop. For the tiny one, compare with your table in section 1: one key lost (order 103), 9 - 7 = 2 extra rows, and a total of 14500 in place of 12800, since the starting table includes the cancelled order.
- **Items to payments per order.** Nothing may be lost or repeated, in any shop. If something is, the repair in section 5 is wrong.
- **Items to orders.** This is safe in the correct shops, because `order_id` is unique in `orders`. In the damaged shop it is not. The same query, correct on Monday, is wrong on Tuesday because of the data. So run the check on every load.
- **On to customers, inner and left.** The inner version loses the guests. In the damaged shop, the left version cures the losses but **not** the repeats. No type of join protects you from a key that is not unique.
- **Never ordered.** Three queries, one question. If `NOT IN` differs from the other two, look for a NULL in the list.

When a check fails, do not reach for a different join type until it passes. Find the key that is lost or repeated, look at the rows, and decide what they mean.

## 10. Where this breaks

- **A join on too few columns.** Joining `order_items` to a returns table on `order_id` alone, when the key is `(order_id, line_no)`, matches every line with every return in that order.
- **A join on a value that is not a key.** Names repeat and are spelled in different ways. You get fan-out and losses at the same time.
- **Keys of different types.** The text `'0100'` and the number 100 may match in one database, fail in another and raise an error in a third. Convert them on purpose.
- **A table that changes.** Joining last year's orders to today's `customers` gives today's city, not the city at the time. Lesson 3.19 keeps the history.
- **Totals that agree by accident.** The check proves that this join kept this total. It cannot prove that the source was right.

## Exercises

**1. By hand.** `products` is joined to `order_items` on `product_id`. How many rows does an inner join give, and how many a left join from `products`? (Answer: 8 and 8. Pot has 2 lines, Fern 2, Cactus 2 and Rose 2, and every product was sold at least once.)

**2. By hand.** A key appears 3 times on the left and 4 times on the right. How many rows does it make? You add up a left column with the value 10 in each of the 3 rows. What do you get, and what is right? (Answer: 12 rows. The sum is 12 x 10 = 120, and the truth is 30: four times too much.)

**3. Find the fault.** To list every customer with any orders since 8 January, someone writes a left join with `WHERE o.ordered_on >= '2026-01-08' OR o.ordered_on IS NULL`. Who is missing, and why? (Answer: Ben. His only order is from 7 January, so he has a match, the date test is false, and his date is not NULL. Put the date test in `ON`.)

**4. Write it.** Find orders whose payments do not equal their items. Which one does it return? (Answer: use the query from section 5 with `WHERE i.items_pence <> COALESCE(p.paid_pence, 0)`. It returns order 103, with 1200 against 0. Without `COALESCE` the comparison would be unknown, and you would find nothing.)

**5. Harder.** Shipping of 500 pence is stored once per order. After a join from `orders` to `order_items`, what does `SUM(shipping_pence)` give for order 100, and how would you repair it? (Answer: 1000, because the order has two lines. Add up shipping from `orders`, before the join. Lesson 3.18 shows how to share it among the lines if a report needs that.)

## Check yourself

<details>
<summary>When is it certain that a left join does not change a total from the left table?</summary>

When the join columns are unique in the right table. Then each left row matches at most one row, and a left join keeps the rows that match none. So each left row appears exactly once.
</details>

<details>
<summary>Why did moving status = 'paid' to WHERE cut the result from 6 rows to 4?</summary>

WHERE runs after the join. Chloe's row says cancelled and Dev's status is NULL, so neither is true, and both rows are dropped. In ON, the same test only decides whether there is a match.
</details>

<details>
<summary>Why does NOT IN return nobody when the list contains NULL?</summary>

For anyone not in the list, the comparison with NULL is unknown, so the whole test is unknown. For anyone in the list it is false. It is never true.
</details>

<details>
<summary>A query gives the right total after adding DISTINCT. Is it repaired?</summary>

No. DISTINCT removes equal values, and two different sales can have the same value. Find the table that repeats and bring it to the right grain before the join.
</details>

## Summary

- For each key value, a join returns $m \times n$ rows. Zero loses rows, one keeps them, more repeats them and their money.
- The join type decides only what happens to rows without a partner. It never repairs a repeated key.
- Bring both sides to the same grain, then join. `DISTINCT` hides the fault and can remove real sales.
- Use `NOT EXISTS` for "has none". `NOT IN` fails on the first NULL.
- Compare keys, rows and totals before and after every join that carries money.

**Next: [3.4 Groups, Conditions and Queries in Steps](04-groups-and-ctes.md).** Now that the rows are right we add them up, and "revenue per city" loses a customer who never told us where they live.

## Further reading

- [PostgreSQL: Subquery expressions](https://www.postgresql.org/docs/current/functions-subquery.html). The exact rules for `EXISTS`, `IN` and `NOT IN`.
- [DuckDB: FROM and JOIN](https://duckdb.org/docs/current/sql/query_syntax/from). All join types with small examples, including semi and anti joins.
