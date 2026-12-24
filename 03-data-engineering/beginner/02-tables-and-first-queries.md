# 3.2 Tables, Keys and First Queries

"How many cities do we sell to?" sounds like an easy question. Yet the first answer is often wrong, and nothing warns you. Here you learn to know which rows an answer left out.

By the end you will be able to:

- say what one row of a table stands for, and which columns identify it
- write queries with `SELECT`, `WHERE`, `ORDER BY` and `LIMIT`
- work out by hand which rows a missing value removes
- explain why a sorted, limited query can still skip rows
- pass values to a query safely from Python

**You need:** Python as far as lesson 1.8 (Files, one line at a time). No database knowledge. **Time:** about 2 hours with the lab.

The code is in [`code/first_queries_lab.py`](../code/first_queries_lab.py) and [`code/shop_data.py`](../code/shop_data.py). It needs only Python, because our database, **SQLite**, comes with it.

## 1. The problem

The whole course follows one business: **Mossgate Plants**, a small plant shop with a website and a till.

The shop began with a spreadsheet, one line per order:

| order | customer | city |
|---|---|---|
| 100 | Ada | London |
| 101 | Ada | London |
| 102 | Ben | Leeds |
| 103 | Chloe | London |
| 104 | Ada | LONDON |

How many cities are there? Collect the different values: `London`, `Leeds`, `LONDON`. That is three. The true answer is two.

There are two faults here, and they need different repairs:

1. **The same fact is stored many times.** Ada's city is typed once per order. Here two of the three copies disagree.
2. **Nothing says which spellings are allowed.** Even with one line per customer, Ada could be in `London` and Chloe in `LONDON`.

Tables and keys remove the first fault, because each fact is stored once. They do not fix spelling: the second fault needs cleaning (lesson 3.9) or a rule in the database (lesson 3.7).

## 2. Tables: decide what one row is

A **table** has named **columns** and any number of **rows**. Unlike a spreadsheet, it comes with a promise: every row is the same kind of thing.

What one row stands for is called the **grain** of the table. Say it in a full sentence before you write any query.

Here is a tiny version of the shop, small enough to check on paper.

**customers**: one row per customer

| customer_id | name | city |
|---|---|---|
| 1 | Ada | London |
| 2 | Ben | Leeds |
| 3 | Chloe | London |
| 4 | Dev | NULL |

**orders**: one row per order

| order_id | customer_id | ordered_on | status |
|---|---|---|---|
| 100 | 1 | 2026-01-05 | paid |
| 101 | 1 | 2026-01-07 | paid |
| 102 | 2 | 2026-01-07 | paid |
| 103 | 3 | 2026-01-09 | cancelled |
| 104 | 1 | 2026-01-12 | paid |
| 105 | NULL | 2026-01-12 | paid |

**order_items**: one row per product line within an order

| order_id | line_no | product_id | qty | unit_price_pence |
|---|---|---|---|---|
| 100 | 1 | 10 | 2 | 1200 |
| 100 | 2 | 13 | 1 | 500 |
| 101 | 1 | 11 | 1 | 800 |
| 102 | 1 | 12 | 1 | 1500 |
| 102 | 2 | 13 | 2 | 500 |
| 103 | 1 | 10 | 1 | 1200 |
| 104 | 1 | 12 | 2 | 1500 |
| 105 | 1 | 11 | 3 | 800 |

**products**: one row per product

| product_id | name | category | price_pence |
|---|---|---|---|
| 10 | Fern | indoor | 1200 |
| 11 | Cactus | indoor | 800 |
| 12 | Rose | outdoor | 1500 |
| 13 | Pot | supplies | 500 |

There is also `payments`, one row per payment, which we meet in lesson 3.3.

`NULL` means that no value is stored. We do not know Dev's city. Order 105 was placed by a guest without an account, so it has no customer.

Money is stored as whole pence, because fractions such as 0.1 cannot be stored exactly in the usual number type: see lesson 1.2 (Names, objects and numbers).

## 3. Keys: how you point at a row

A **primary key** is the column, or group of columns, whose value is different in every row and never missing.

- `customers` has `customer_id`. A name would not do: two people can both be called Ada.
- `order_items` needs two columns together, `(order_id, line_no)`. The value 100 appears twice in `order_id`, and 1 appears six times in `line_no`, but the pair (100, 1) appears once. This is a **composite key**.

A **foreign key** is a column that holds the primary key of another table. `orders.customer_id` says which customer placed the order. When Ada corrects her email address, one row in `customers` changes, and all her orders still point at it.

![The five tables of the shop, with arrows from each foreign key to the table it points at](../images/keys.svg)

One customer can have many orders, so the reference sits on the "many" side. An order can have many products and a product can be in many orders, so neither can hold the other. That relation needs its own table, `order_items`.

**Test a key, do not trust it.** A column called `id` is a hope, not proof. If a key is unique and never missing, then the number of rows, the number of filled values and the number of different values are all equal. For `order_id` in `orders` that is 6, 6 and 6. For `order_id` in `order_items` it is 8 rows but only 6 different values, so it is not a key there.

```sql
SELECT COUNT(*), COUNT(order_id), COUNT(DISTINCT order_id)
FROM order_items;
```

`COUNT(*)` counts rows, `COUNT(column)` counts values that are not NULL, and `COUNT(DISTINCT column)` counts different values that are not NULL.

## 4. Your first queries

In SQL you describe the result you want, not how to find it. The database decides that, and lesson 3.26 shows how.

```sql
SELECT name, city
FROM customers
WHERE city = 'London';
```

`FROM` names the table, `WHERE` keeps the rows that pass a test, and `SELECT` chooses the columns. Text goes in single quotes, and `--` starts a comment.

To try a query, save this as `code/try.py` and run `python code/try.py`:

```python
from shop_data import TINY, load_sqlite

db = load_sqlite(TINY)        # the tables above, as a database in memory
for row in db.execute("SELECT name, city FROM customers WHERE city = 'London'"):
    print(row)
```

`SELECT` can also calculate. `AS` gives the new column a name:

```sql
SELECT order_id, line_no, qty * unit_price_pence AS line_pence
FROM order_items
WHERE qty >= 2;
```

Besides `=`, `<>` (not equal), `<`, `<=`, `>` and `>=`, you will often use these tests:

| Test | Keeps |
|---|---|
| `status IN ('paid', 'unpaid')` | any value in the list |
| `price_pence BETWEEN 500 AND 1200` | 500 to 1200, **both ends included** |
| `city IS NULL` | rows with no city |

Join tests with `AND`, `OR` and `NOT`. `AND` binds more tightly than `OR`, just as multiplication comes before addition. So `status = 'paid' OR status = 'unpaid' AND qty > 1` means paid with any quantity, or unpaid with more than one. Write the brackets anyway.

`SELECT *` returns every column. In saved code, name the columns instead, so that a new column in the table cannot change your result.

### Searching and changing text

`=` compares the whole text. To search inside it, use `LIKE` with a pattern. `%` stands for any number of characters, also none, and `_` for exactly one:

| Pattern | Product names it keeps |
|---|---|
| `name LIKE 'C%'` | Cactus: begins with C |
| `name LIKE '%o%'` | Rose, Pot: has an o somewhere |
| `name LIKE '_o%'` | Rose, Pot: the second letter is an o |

Two things surprise people:

- **Capitals.** In SQLite, `'London' LIKE 'l%'` is true, because `LIKE` [ignores capitals for the plain letters A to Z](https://www.sqlite.org/lang_expr.html), but not for letters such as Æ. PostgreSQL (or Postgres), a database that many companies use, does not ignore them and has [`ILIKE`](https://www.postgresql.org/docs/current/functions-matching.html) for that (both checked December 2026).
- **Text that contains `%` or `_`.** To find a coupon called `10%`, name an escape character: `code LIKE '10\%' ESCAPE '\'`. Without it, `'10%'` also finds `100`.

These functions cover most of the tidying. They work in `SELECT` and in `WHERE`:

| Function | Example | Gives |
|---|---|---|
| `TRIM(x)`, `LOWER(x)`, `UPPER(x)` | `LOWER(TRIM(' London'))` | `london` |
| `LENGTH(x)` | `LENGTH('Fern')` | 4 |
| `REPLACE(x, old, new)` | `REPLACE('07-01', '-', '/')` | `07/01` |
| `SUBSTR(x, start, count)` | `SUBSTR('2026-01-07', 1, 7)` | `2026-01`, the month |
| `x \|\| y` | `'Order ' \|\| 100` | `Order 100` |

Positions count from 1, not from 0 as in Python. `INSTR(x, y)` gives the position of `y` in `x` (PostgreSQL calls it `STRPOS`). Together they cut a text at a sign. In `ada@example.com` the `@` is at 4, so `SUBSTR(email, INSTR(email, '@') + 1)` starts at 5 and gives `example.com`. If there is no `@`, `INSTR` gives 0, the cut starts at 1, and you get the whole text back without a warning. So test for the sign first.

### The order in which a query is read

You write `SELECT` first, but the meaning of a query is defined in a different order:

1. `FROM`: take the rows of the table
2. `WHERE`: drop rows that fail the test
3. `SELECT`: work out the output columns
4. `DISTINCT`: drop repeated output rows, if you asked for that
5. `ORDER BY`: sort
6. `LIMIT`: keep the first few

Lesson 3.4 adds grouping between steps 2 and 3. This is the **logical order**. The database may do the work in another way, as long as the result is the same.

It explains a common error. In `SELECT qty * unit_price_pence AS v ... WHERE v > 2000`, the name `v` does not exist yet when `WHERE` is read. PostgreSQL rejects the query. SQLite accepts it as an extra. Sorting by `v` always works, because `ORDER BY` comes after `SELECT`.

## 5. NULL: the third answer

Now the part that loses rows. Give me the customers who are not in London:

```sql
SELECT name FROM customers WHERE city <> 'London';
```

You would expect Ben and Dev. Go through it row by row:

| Customer | city | Is `city <> 'London'` true? |
|---|---|---|
| Ada | London | false |
| Ben | Leeds | true |
| Chloe | London | false |
| Dev | NULL | **unknown** |

`WHERE` keeps a row only when the test is **true**. Two are false, one is true, one is unknown, so only Ben is left. Dev is gone, from this query and from the opposite one, `city = 'London'`. The two queries hold 1 + 2 = 3 customers, but the table has 4.

The rule behind it: **a comparison with NULL is unknown.** If I do not know Dev's city, I cannot say whether it is London. It also holds for `NULL = NULL`: two unknown cities may or may not be the same. That is why `WHERE city = NULL` never finds anything and you must write `IS NULL`, which always answers true or false.

### AND, OR and NOT with an unknown

Treat unknown as "could be true, could be false" and try both. If both give the same answer, the answer is known.

- **unknown AND false.** True AND false is false. False AND false is false. Both agree, so the result is **false**.
- **unknown AND true.** This gives true or false. They disagree, so it is **unknown**.
- **unknown OR true.** Both give true, so it is **true**.
- **unknown OR false.** They disagree: **unknown**.
- **NOT unknown.** Still **unknown**.

A shortcut: let false be 0, unknown ½ and true 1. Then `AND` is the smaller of the two, `OR` is the larger, and `NOT x` is 1 - x.

Now test yourself on this one:

```sql
WHERE city = 'London' OR city <> 'London'
```

Any real city passes, so surely every customer does? For Dev the left side is unknown and the right side is unknown. The larger of ½ and ½ is ½. Unknown, so Dev is dropped. SQL does not notice that the two sides cover all cases. It works out each comparison alone and then combines the answers.

### Getting the row back

There are three ways to include Dev, and they say different things:

```sql
WHERE city <> 'London' OR city IS NULL       -- plain, works everywhere
WHERE city IS DISTINCT FROM 'London'         -- treats NULL as a value; SQLite needs 3.39 or newer
WHERE COALESCE(city, 'unknown') <> 'London'  -- replaces NULL first
```

`COALESCE(a, b, ...)` returns its first value that is not NULL. It is useful for labels and dangerous for numbers. `COALESCE(amount_pence, 0)` claims that the amount *was* zero. If it is only not known yet, every average is too low.

Arithmetic follows the same rule: `NULL + 1` is NULL.

`NULLIF(a, b)` goes the other way: it gives NULL if the two are equal, and otherwise `a`. It has two common uses:

- **Empty text.** Many exports write a missing city as `''`. That is a value, so `IS NULL` does not find it. `NULLIF(TRIM(city), '')` turns it into an honest NULL.
- **Division by zero.** PostgreSQL stops the whole query with an error when one row divides by 0. `amount / NULLIF(n, 0)` gives NULL for that row instead, which is right: an average over nothing is not known.

**The check to remember:** when you split a table by a test, count three groups: true, false and unknown. They must add up to the number of rows.

## 6. Order, ties and pages

Without `ORDER BY`, the order of rows is not defined. [SQLite's documentation](https://www.sqlite.org/lang_select.html) says so, and so does [PostgreSQL's](https://www.postgresql.org/docs/current/queries-order.html): the order "must not be relied on" (both checked December 2026). Rows often come in the order you inserted them, but nobody promises it.

Sorting by a column with repeated values has the same gap. Take the three newest paid orders:

```sql
SELECT order_id FROM orders
WHERE status = 'paid'
ORDER BY ordered_on DESC
LIMIT 3;
```

Do it by hand. The paid orders are 100, 101, 102, 104 and 105. `DESC` sorts from high to low, so newest first. 104 and 105 share 12 January. Then 101 and 102 share 7 January, and only one place is left. Which one gets it? The query does not say, so either answer is correct, and tomorrow's may differ from today's.

Now imagine a program that reads a long list in pages: rows 1 to 3 first, then rows 4 to 6. On page 1 the tie goes to 102. Before page 2 the database reorganises its file, and now it puts 101 before 102. Row 4 is then 102 again. Order 102 was processed twice and order 101 never. No error is raised.

The repair is a **tie-breaker**: finish the sort with a column that is unique.

```sql
ORDER BY ordered_on DESC, order_id
```

Now only one order is possible. Do this whenever you use `LIMIT`. (New rows can still shift the list between two pages. Exercise 4 deals with that.)

**Where do NULLs go?** SQLite puts them first in rising order, since it treats NULL as smaller than everything. PostgreSQL and DuckDB, a database for large questions, put them last. If it matters, write `NULLS LAST` or `NULLS FIRST`.

### Dates stored as text

SQLite has no date type, so our dates are text, and text is compared one character at a time from the left. `2026-01-05` sorts correctly that way: year first, then month, then day. With `05/01/2026` the day is compared first, and 5 January comes after 4 December.

A **timestamp** is a date with a time, and it sets another trap. `2026-01-07T09:30:00Z` (the `Z` means UTC, the world's reference clock) begins with the same ten characters as `2026-01-07` and then goes on, so it counts as larger. A test `ordered_at <= '2026-01-07'` therefore loses the whole day of 7 January. Use a range that includes the start and leaves out the end:

```sql
WHERE ordered_at >= '2026-01-01' AND ordered_at < '2026-01-08'
```

The next week starts at `>= '2026-01-08'`, with no gap and no overlap.

## 7. Build a WHERE in Python (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Python already has the three values we need: `True`, `False` and `None`.

```python
def equal(a, b):
    return None if a is None or b is None else a == b

def negate(a):
    return None if a is None else not a

def both(a, b):                       # AND
    if a is False or b is False:
        return False
    if a is None or b is None:
        return None
    return True

def either(a, b):                     # OR
    return negate(both(negate(a), negate(b)))

def where(rows, test):
    return [row for row in rows if test(row) is True]
```

Two details:

- In `both`, false is checked **before** unknown. Swap them and `unknown AND false` becomes unknown, which is wrong.
- `where` says `is True`. A plain `if test(row)` would keep the same rows here, since `None` counts as false in Python, but it hides the decision that matters most.

Our "not in London" filter is `where(customers, lambda r: negate(equal(r["city"], "London")))`. Compare that with ordinary Python, `r["city"] != "London"`. Python says that `None != "London"` is true and keeps Dev. **The same sentence gives different rows in Python and in SQL.**

## 8. Asking from Python, safely

```python
from shop_data import TINY, load_sqlite

db = load_sqlite(TINY)
city = input("City: ")
rows = db.execute(
    "SELECT name FROM customers WHERE city = ? ORDER BY customer_id", (city,)
).fetchall()
```

The `?` is a **placeholder**, and the value travels separately in the tuple. This is called a **bound parameter**. `fetchall()` gives the rows as a list of tuples. With names, write `:city` and pass `{"city": city}`. The tempting alternative is to paste the value into the text:

```python
f"SELECT name FROM customers WHERE city = '{city}'"     # never do this
```

Put in King's Lynn, and the quote in the name ends the text too early. Now put in `x' OR '1' = '1`. The database reads

```sql
WHERE city = 'x' OR '1' = '1'
```

and `'1' = '1'` is true for every row, so the visitor gets the whole table. This is **SQL injection**. With a bound parameter the same input is only a strange city that nobody lives in. The [Python documentation](https://docs.python.org/3/library/sqlite3.html) gives the same advice: always use placeholders (checked December 2026).

A placeholder stands for a value, not for a table or column name. If a user may choose the sort column, compare their choice with a fixed list of names in your code.

### SQLite is relaxed about types

A column can be declared `INTEGER` and still hold text. If the text looks like a number, SQLite converts it. If not, it stores the text and does not complain ([SQLite's own list of quirks](https://www.sqlite.org/quirks.html), checked December 2026). Suppose a price arrives as `'£12'`:

- `price_pence > 1000` is **true** for it, because in SQLite any text is larger than any number.
- `SUM(price_pence)` counts it as 0.

So the row passes the filter and adds nothing to the total. `typeof(price_pence)` shows what is really stored. Lesson 3.7 uses `STRICT` tables, which refuse such values, as PostgreSQL and DuckDB always do.

## 9. The lab

> Run it yourself: `python code/first_queries_lab.py` (from the folder `03-data-engineering/`)

**Part 1: is our logic the same as SQLite's?** (It tests the code of the optional section 7. The five filters are worth doing on paper in any case.) It compares `both` and `either` with the real `AND` and `OR` on all nine pairs of true, false and unknown. Then it runs five filters on the four customers, and on 500 customers with planted faults, in Python and in SQL. If any answer differs, the script stops with an error. Work out the five counts for the four customers on paper first. For both shops, "in London", "not in London" and `city IS NULL` must add up to all customers.

**Part 2: how many cities?** The script damages the city names on purpose and counts them as typed, and again after `TRIM` (remove spaces at the ends) and `LOWER` (small letters). The shop has six cities. If the second count is six, these two functions were enough for the faults we planted. They may not be enough for your data: they cannot repair `Lodnon`. A count below the true number means that cleaning joined two real places, which is worse than leaving them apart.

**Part 3: does the tie-breaker matter?** It reads 1,000 orders in pages of 50 and stores the rows in a new random order before each page. That is harsher than real life, and stands in for a database that changes its plan between two requests. It counts orders never seen and orders seen again, first for `ORDER BY ordered_on` and then with `order_id` added. The two counts are always equal to each other, because the number of rows read is fixed: each repeat takes the place of a missing order. With the tie-breaker both must be zero, whatever the **seed**, the number that fixes the random order. Without it, a zero would mean only that no page happened to end inside a tie.

**Part 4** sends an injection attempt through a placeholder, and stores four prices in an `INTEGER` column to show which type each one really gets.

## 10. Where this breaks

- **Filling gaps too early.** `COALESCE(x, 0)` turns "not known" into "nothing". Keep the NULL and report how many there are.
- **A key that was only unique so far.** Test it on every load, not once.
- **A move to another database.** Loose types and names in `WHERE` that SQLite accepted are refused elsewhere.
- **Wrong values that look right.** A query can only tell you what is stored.

## Exercises

**1. By hand.** Which orders does `WHERE NOT (customer_id = 1)` return from the tiny shop? (Answer: 102 and 103. For order 105 the comparison is unknown, and NOT unknown is still unknown.)

**2. Find the key.** Someone proposes `(order_id, product_id)` as the key of `order_items`. It is unique in our eight rows. Is it a good key? (Answer: only if an order can never list the same product on two lines, for example once at full price and once at a discount. A sample cannot prove that. You have to ask the business.)

**3. Write it.** List indoor products that cost at least £10, dearest first, always in the same order. (Answer: `SELECT product_id, name, price_pence FROM products WHERE category = 'indoor' AND price_pence >= 1000 ORDER BY price_pence DESC, product_id;`)

**4. Harder.** `OFFSET 50` means "skip 50 rows". If a new order arrives at the top between two pages, every row moves down by one, and the last row of page 1 comes back on page 2. Write a query for the next page that does not count rows, but continues after the last row you saw: date `d`, order `i`. (Answer: with newest first and `order_id` rising within a day, use `WHERE ordered_on < :d OR (ordered_on = :d AND order_id > :i) ORDER BY ordered_on DESC, order_id LIMIT 50`. A row inserted higher up no longer matters.)

**5. By hand.** Which customers does `WHERE city NOT LIKE 'L%'` return? (Answer: none. London, Leeds and London begin with L. Dev has no city, so the comparison is unknown, and Dev is dropped too.)

## Check yourself

<details>
<summary>Why do "city = 'London'" and "city <> 'London'" together not return every customer?</summary>

For a customer with no city, both comparisons are unknown. WHERE keeps only rows where the test is true, so that customer is in neither result.
</details>

<details>
<summary>A query has ORDER BY and LIMIT 10. When can two runs on the same data return different rows?</summary>

When the sort column has equal values around position 10. The database may place equal rows in any order. A unique column at the end of ORDER BY removes the choice.
</details>

<details>
<summary>Why does a bound parameter stop SQL injection?</summary>

The query text is fixed before the value arrives, and the value is never read as SQL. Quotes and words inside it are only characters to compare.
</details>

## Summary

- Say what one row stands for, then test that the key is unique and never missing.
- A comparison with NULL is unknown, and `WHERE` keeps only what is true. Count true, false and unknown, and make them add up.
- A query is read as `FROM`, `WHERE`, `SELECT`, `ORDER BY`, `LIMIT`.
- Rows have no order unless you ask for one, and a sort with ties is only half an order. Finish with the key.
- Pass values as bound parameters, always.

**Next: [3.3 Joins That Do Not Lie](03-joins.md).** We put the tables back together, and watch a correct-looking query turn £116 of sales into £170.

## Further reading

- [SQLite: SELECT](https://www.sqlite.org/lang_select.html). The exact rules.
- [SQLite: Quirks, caveats and gotchas](https://www.sqlite.org/quirks.html). Short, honest and worth ten minutes.
- [Python: sqlite3](https://docs.python.org/3/library/sqlite3.html). Start with the tutorial at the top of the page.
