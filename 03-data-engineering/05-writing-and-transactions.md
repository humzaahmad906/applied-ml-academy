# 3.5 Changing Data Safely

So far we have only read from the shop's tables. If a query is wrong, you fix it and run it again, and nothing is lost. Writing is different. A wrong write stays wrong, and every report after it is wrong too.

The most dangerous write is not the one that fails. It is the one that half succeeds.

By the end you will be able to:

- add, change and delete rows without touching the wrong ones
- group several statements so that all of them happen or none of them do
- write a load that you can run twice without counting anything twice
- update a row without letting old data replace newer data

**You need:** [lesson 3.2](02-joins.md) (joins) and [lesson 3.3](03-groups-and-ctes.md) (groups). **Time:** about 2 hours with the lab.

The code is in [`code/transactions_lab.py`](code/transactions_lab.py). It uses SQLite, which comes with Python.

## 1. The problem

Mossgate Plants, our invented plant shop, now keeps a stock count. There are 10 ferns on the shelf. Ben orders 2 of them at 1200 pence each. The program does three things:

```sql
INSERT INTO orders      VALUES (106, 2, '2026-01-13');
INSERT INTO order_items VALUES (106, 1, 10, 2, 1200);
UPDATE stock SET on_hand = on_hand - 2 WHERE product_id = 10;
```

Each statement is correct. But a program can stop at any point: the server restarts, the network drops, somebody presses Ctrl-C. Let us stop it after each statement and look at what is left.

One rule should always hold. The stock we opened with equals the stock we have now plus everything we sold:

$$
\text{opening} = \text{on hand} + \text{sold}
$$

| Stopped after | Order saved | Items sold | On hand | Does 10 = on hand + sold? |
|---|---|---|---|---|
| statement 1 | yes | 0 | 10 | 10 = 10 + 0, holds |
| statement 2 | yes | 2 | 10 | 10 + 2 = 12, broken |
| statement 3 | yes | 2 | 8 | 8 + 2 = 10, holds |

After statement 2 the shop has sold two ferns and still offers all ten. Sooner or later it sells a plant that it does not have.

The first row is worse, because our rule says that all is well. Yet there is an order with nothing in it. One rule was not enough to see the damage. We need a second: *every order has at least one item*.

No statement failed here. There is no error to search for in the database, only two tables that disagree.

## 2. The three statements that change data

Before we fix the problem, here are the tools. (The lesson's tables are small copies made for the lab. They have keys and rules that the plain shop tables do not.)

**INSERT** adds rows. Always name the columns, so that the statement still means the same thing after somebody adds a column to the table:

```sql
INSERT INTO products (product_id, name, price_pence, updated_at)
VALUES (14, 'Ivy', 900, '2026-01-13T10:00:00Z');
```

An INSERT can also take its rows from a query. We use this to copy the price from the product at the moment of sale:

```sql
INSERT INTO order_items (order_id, line_no, product_id, qty, unit_price_pence)
SELECT 106, 1, product_id, 2, price_pence FROM products WHERE product_id = 10;
```

If product 10 does not exist, the SELECT finds no rows, so the INSERT adds none. It is not an error. Remember that, we will need it soon.

**UPDATE** changes the rows that match its WHERE. **DELETE** removes them:

```sql
UPDATE products SET price_pence = 950 WHERE product_id = 14;
DELETE FROM products WHERE product_id = 14;
```

Leave out the WHERE and the statement applies to the whole table. The database does not ask whether you are sure. Three habits protect you:

1. Write the WHERE first and try it in a SELECT. Look at the rows, and count them.
2. Change SELECT to UPDATE or DELETE, inside a transaction (section 3).
3. Compare the number of changed rows with the number you counted. Save only if they are equal.

In Python the number of changed rows is `cursor.rowcount`. It is worth checking in programs too. An UPDATE that matches nothing also succeeds, and changes nothing.

**TRUNCATE** empties a whole table in one step. SQLite does not have it. In Postgres it is quicker than a DELETE without WHERE, because it does not go through the rows. You may read that it cannot be undone. In Postgres that is wrong: inside a transaction it [is rolled back like any other change](https://www.postgresql.org/docs/current/sql-truncate.html) (checked 23 December 2026). Other databases differ, so look it up before you depend on it.

## 3. Transactions: all or nothing

A **transaction** is a group of statements that the database treats as one change.

```sql
BEGIN;
INSERT INTO orders ...
INSERT INTO order_items ...
UPDATE stock ...
COMMIT;
```

- `BEGIN` opens the group.
- `COMMIT` makes everything in it permanent, together.
- `ROLLBACK` throws all of it away, as if it had never been sent.

If the program dies before COMMIT, the database also throws the changes away. So go back to the table in section 1. With a transaction around the three statements, all the "stopped after" rows look the same: no order, no items, 10 on hand. The half states have not become rarer. For everyone who looks, they do not exist.

If you never write BEGIN, each statement is its own small transaction. That is what caused the problem.

### What the database promises

The promises have a short name, **ACID**:

| Letter | Promise | In our shop |
|---|---|---|
| Atomicity | All the statements count, or none | No order without items |
| Consistency | Rules you declared hold after each commit | `on_hand` never drops below 0 |
| Isolation | Others do not see your unfinished work | A report never counts half an order |
| Durability | What was committed survives a crash | Ben's order is there after a power cut |

Read the second line with care. The database only knows the rules that you gave it. We declared `CHECK (on_hand >= 0)`, so it will refuse a negative stock. We did not declare "opening = on hand + sold", so a transaction with a mistake in it will happily commit a wrong count. A transaction makes your change complete. It does not make it correct.

How a database can keep the last two promises is the subject of the next lesson.

### An error does not always undo everything

Suppose the second statement in a transaction breaks a rule. What happens to the first one?

- **SQLite** undoes only the failing statement. The transaction stays open and [the earlier changes are kept](https://sqlite.org/lang_conflict.html). If your code catches the error and then commits, you save half an order.
- **Postgres** puts the whole transaction in a failed state. It refuses more work until you roll back, or go back to a **savepoint**, which is a named point inside the transaction (see [the tutorial](https://www.postgresql.org/docs/current/tutorial-transactions.html)).

(Both pages checked 23 December 2026.) The safe pattern is the same for both: on any error, roll back and let the error continue to the caller.

## 4. Build it: `place_order`

First the statements, without any protection. The parameter `after` is a small hook that we call when a statement has finished. Normally it does nothing. In the lab it raises an error, which is how we stop the program at a chosen place.

```python
def write_order(db, order, after=keep_going):
    new = db.execute("INSERT INTO orders VALUES (?, ?, ?) ON CONFLICT (order_id) DO NOTHING",
                     (order["order_id"], order["customer_id"], order["ordered_on"]))
    if new.rowcount == 0:
        return False
    step = 1
    after(step)
    for line_no, (product_id, qty) in enumerate(order["lines"], start=1):
        item = db.execute(
            "INSERT INTO order_items "
            "SELECT ?, ?, product_id, ?, price_pence FROM products WHERE product_id = ?",
            (order["order_id"], line_no, qty, product_id))
        if item.rowcount != 1:
            raise OrderError(f"unknown product {product_id}")
        step += 1
        after(step)
        taken = db.execute("UPDATE stock SET on_hand = on_hand - ? "
                           "WHERE product_id = ? AND on_hand >= ?", (qty, product_id, qty))
        if taken.rowcount != 1:
            raise OrderError(f"not enough stock of product {product_id}")
        step += 1
        after(step)
    return True
```

Both `rowcount` checks matter. Without the first, an unknown product gives an order with a line missing. Without the second, an order for 50 ferns is saved while the stock stays the same, because the UPDATE matched no row.

Now the protection:

```python
def place_order(db, order, after=keep_going):
    if not order["lines"]:
        raise OrderError("an order needs at least one line")
    db.execute("BEGIN IMMEDIATE")
    try:
        placed = write_order(db, order, after)
        if not placed and not same_order(db, order):
            raise OrderError(f"order {order['order_id']} exists with other contents")
        db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    return "placed" if placed else "already there"
```

- `BEGIN IMMEDIATE` is SQLite's way to say "I am going to write, so reserve my turn now". Lesson 3.6 shows what goes wrong with a plain BEGIN.
- We catch `BaseException`, because Ctrl-C is not an ordinary `Exception` in Python. We raise it again at once, so nothing is hidden.
- A stock failure on line 3 of an order also undoes lines 1 and 2. We get that for free.

### Who writes BEGIN in Python?

This causes real confusion, because the `sqlite3` module has more than one mode ([docs](https://docs.python.org/3/library/sqlite3.html#transaction-control), checked 23 December 2026):

| How you connect | What happens |
|---|---|
| nothing special (the default today) | Python opens a transaction before INSERT, UPDATE, DELETE and REPLACE. You must call `commit()` |
| `autocommit=False` (Python 3.12 and later) | A transaction is always open. The docs recommend this mode |
| `isolation_level=None` | Python stays out of it. You send BEGIN and COMMIT yourself |

We use the third, because in this lesson you should see every BEGIN. Two traps to know about:

- In the default mode, if you forget `commit()` and close the connection, your changes are gone.
- `with db:` commits or rolls back at the end of the block, but it does **not** open a transaction at the start. With `isolation_level=None` and no BEGIN of your own, it protects nothing.

## 5. Running it twice

A transaction solves "it stopped in the middle". It does not solve the next problem.

The program sends COMMIT and the network drops before the answer arrives. Was the order saved? The program cannot know. If it gives up, the order may be missing. If it tries again, the order may be there twice.

The way out is to make trying again harmless. An operation is **idempotent** when doing it twice leaves the same result as doing it once. Then the answer to "was it saved?" stops mattering. Just send it again.

Compare two ways to record that we sold 2 of our 10 ferns:

| | "Take 2 off the stock" | "Record sale S1, and take 2 off if S1 is new" |
|---|---|---|
| After the first run | 8 | 8 |
| After the second run | **6** | **8** |

The first counts the sale twice. The second needs two things:

1. **A key that belongs to the event**, not to the attempt. The till gives the sale its name, S1, before it sends anything, and every retry uses the same name. If your program makes a new random ID on each try, the key protects nothing.
2. **A unique rule in the database**, so that S1 cannot be saved twice.

In SQL it looks like this:

```sql
BEGIN IMMEDIATE;
INSERT INTO sales (sale_id, product_id, qty) VALUES ('S1', 10, 2)
ON CONFLICT (sale_id) DO NOTHING;
-- only if that added a row:
UPDATE stock SET on_hand = on_hand - 2 WHERE product_id = 10;
COMMIT;
```

Why not run a SELECT first to see whether S1 exists? Because two programs can both look, both find nothing, and both go on. The unique key is checked at the moment of writing, so only one of them can win.

And both statements must be in **one** transaction. Try the alternatives:

- Save S1, commit, then stop. On the retry S1 is already there, so the stock is never reduced. The key now *prevents* the repair.
- Reduce the stock, commit, then stop. On the retry S1 is new, so the stock is reduced again.

So the two ideas need each other. The transaction ties the record to its effect, and the key makes the retry harmless. `place_order` does exactly this, with `order_id` as the key. It has one extra check: if order 106 already exists with *different* contents, that is not a retry. It is a mistake somewhere, and `same_order` makes it loud.

Three limits:

- **NULL is not a key.** In SQLite, NULL values in a UNIQUE column [count as different from each other](https://sqlite.org/lang_createtable.html), so a hundred rows with a missing sale ID are all accepted. Declare the column NOT NULL as well.
- **Not everything needs a trick.** `SET price_pence = 1300` is idempotent already. `SET price_pence = price_pence + 100` is not. Prefer writing the new value over writing the difference.
- **The outside world does not roll back.** If you send Ben an email inside the transaction and then roll back, the email is still sent. Commit first, and handle messages separately. Lesson 3.21 shows how to do it without losing any.

## 6. Upsert: insert, or update if it exists

Often a row that already exists should be *updated*. Every night a supplier sends a file of products. Some are new and some are known. An **upsert** handles both:

```sql
INSERT INTO products (product_id, name, price_pence, updated_at)
VALUES (10, 'Fern', 1300, '2026-03-10T09:00:00Z')
ON CONFLICT (product_id) DO UPDATE SET
    price_pence = excluded.price_pence,
    updated_at  = excluded.updated_at;
```

- `ON CONFLICT (product_id)` says which key decides that the row exists. There must be a unique rule on it.
- `excluded` is the row you tried to insert. A plain `price_pence` means the value in the table.

Run it five times and Fern costs 1300. Good. The same syntax works in SQLite and Postgres.

### The upsert that goes back in time

Files do not always arrive in order. On 10 March we load a price of 1300. Then a file from 3 March, which was stuck somewhere, arrives late with a price of 1250.

| Arrives | Written on | Price in the file | Table, plain upsert | Table, newer only |
|---|---|---|---|---|
| first | 10 March | 1300 | 1300 | 1300 |
| second | 3 March | 1250 | **1250** | **1300** |

The plain upsert keeps what arrived last. We want what was *written* last. One line fixes it:

```sql
ON CONFLICT (product_id) DO UPDATE SET
    price_pence = excluded.price_pence,
    updated_at  = excluded.updated_at
WHERE excluded.updated_at > products.updated_at;
```

The WHERE compares the two versions. If the new one is not newer, the row is left alone. Now the order of arrival does not matter: 1300 then 1250 ends at 1300, and so does 1250 then 1300.

It works only if some things are true, so check them:

- **The version comes from the source.** If you fill `updated_at` with the time of loading, the late file always looks newest.
- **All times have one format and one time zone.** SQLite compares these as text. `2026-03-10T09:00:00Z` sorts correctly against others of the same form. `10/03/2026` does not.
- **Ties have a rule.** With `>`, the first of two equal versions stays. With `>=`, the last to arrive wins, and order matters again.
- **Deletes need thought.** If product 10 was deleted, the table has no version left to compare with, and the late file brings it back to life. Lesson 3.21 deals with this.

### Two more traps

**`INSERT OR REPLACE` is not an update.** In SQLite it [deletes the old row and inserts a new one](https://sqlite.org/lang_conflict.html). Any column that you did not name loses its value and gets the default. Use `ON CONFLICT ... DO UPDATE` and name what should change.

**One batch, the same key twice.** If a single INSERT contains two rows for product 10, Postgres [stops with an error](https://www.postgresql.org/docs/current/sql-insert.html), because it will not update one row twice in one statement. SQLite decides row by row. Reduce the batch to the latest row per key first, with the window function from [lesson 3.4](04-window-functions.md). (Checked 23 December 2026.)

## 7. The lab: stop it everywhere

To trust `place_order`, do not test one lucky case. Stop it at *every* place it can stop.

> Run it yourself: `python code/transactions_lab.py`

**What is compared.** `place_order_unsafe`, where each statement is saved on its own, against `place_order`. Both call the same `write_order`, so the transaction is the only important difference.

**On which data.** The first 200 orders from `make_shop`, with 1000 of each product in stock so that no order fails for lack of plants. For every order and every statement, the lab builds a fresh database, raises an error right after that statement, and checks the tables. Then it calls the function again with the same order, as a retry would.

**What is counted.**

- *A rule broken after the stop:* opening stock does not add up, or an order has no items.
- *Wrong after a retry:* the tables differ from a clean run with no stop.

There is no random sample here. We go through every stopping point, so the counts need no range around them. We can even work out what the unsafe version must give. An order with $L$ lines has $1 + 2L$ statements. Take $L = 2$:

| Stop after | What is saved | Rules | After a retry |
|---|---|---|---|
| 1, order | an empty order | broken | wrong |
| 2, item 1 | item without stock change | broken | wrong |
| 3, stock 1 | line 1 complete, line 2 missing | **hold** | **wrong** |
| 4, item 2 | item without stock change | broken | wrong |
| 5, stock 2 | everything | hold | right |

That is 3 broken out of 5, and 4 wrong after the retry. In general, $L + 1$ stops break a rule and $2L$ stay wrong.

Look at stop 3. Both rules hold, the stock adds up, the order has an item, and Ben is still missing a plant. **Checks find some of the damage. A transaction prevents all of this kind.** You want both, but they are not equal.

The retry column is just as important. The unsafe version finds order 106 already there, says "already there", and leaves the damage in place for good. A unique key without a transaction made it permanent.

**How to read your counts.** For `place_order`, both counts must be zero. One single failure means that some statement runs outside the transaction. For the unsafe version, both should be large. If they are zero too, the test is broken: the stop never happened, so check the `stops` count. A test that cannot fail tells you nothing.

The last lines of the script repeat one order and replay the late price from section 6. Compare them with the hand-worked tables.

**What the lab does not show.** We raise an error inside a living program, so our own ROLLBACK runs. When the power fails, no code of ours runs. Exercise 4 gets closer, and lesson 3.6 explains how the database copes.

## 8. Where it breaks

**One huge transaction.** Loading a year of orders in one transaction is safe but clumsy. An error at the end throws away hours of work, and in SQLite nobody else can write in the meantime. One transaction per row is the other extreme: each commit has to wait for the disk. The usual answer is batches, such as one day per transaction, where each batch can be repeated without harm. Lesson 3.22 builds on this.

**Waiting inside a transaction.** Never call a web API or wait for a person between BEGIN and COMMIT. Your locks stay in place while you wait.

**Two databases.** A transaction covers one database. If stock lives in Postgres and orders live in another system, no COMMIT covers both. You need an event key, retries and a regular comparison of the two.

**Correct twice, wrong once.** Idempotent does not mean right. If the file has a wrong price, running it five times gives the same wrong price five times.

## Exercises

**1. By hand.** Stock is 10. A program sells 3, using a unique sale ID and one transaction. It stops before COMMIT, is retried, and commits. Then the retry is sent once more. What is the stock after each of the three attempts? (Answer: 10, 7, 7.)

**2. By hand.** An order has 3 lines. In the unsafe version, how many stopping points are there, how many break a rule, and how many are still wrong after a retry? (Answer: 7, 4 and 6.)

**3. Three versions.** Prices arrive in this order: 1250 (3 March), 1300 (10 March), 1280 (7 March). What does the table hold at the end with a plain upsert, and with "newer only"? Name an arrival order for which both agree. (Answer: 1280 and 1300. They agree whenever 10 March arrives last.)

**4. A real crash.** Change the lab to use a database file. Start a second Python process that calls `os._exit(1)` from the hook, so that no `except` block runs. Open the file again from the first process and call `problems`. What does it show about who does the rollback? (Answer: the rules should hold with `place_order`, although our ROLLBACK never ran. The database ignores the unfinished change when the file is opened again.)

**5. Harder: cancel an order.** Write `cancel_order(db, order_id)`, which puts the stock back. It must be safe to call twice. Then extend the lab to stop it after every statement. (Hint: add a status column, change it with `WHERE status = 'paid'`, and return stock only if `rowcount` is 1. The rule in `problems` must now leave out cancelled orders.)

## Check yourself

<details>
<summary>A transaction committed. Does that mean the data is correct?</summary>

No. It means that the whole change was saved, and that the declared rules hold. A transaction that takes 3 plants off the stock for an order of 2 commits without complaint.
</details>

<details>
<summary>Your program lost its connection during COMMIT. What should it do?</summary>

Send the same change again with the same key. If the first attempt was saved, the unique key makes the second one do nothing. If it was not saved, the second attempt does the work.
</details>

<details>
<summary>Why is a unique order ID alone not enough?</summary>

If the order row is saved but the program stops before the rest, the retry sees the ID, assumes the work is finished and skips it. The key and the work must be committed together.
</details>

<details>
<summary>Why check <code>rowcount</code> after an UPDATE?</summary>

An UPDATE that matches no row is not an error. "No such product" and "not enough stock" both look like success unless you count the rows.
</details>

<details>
<summary>A nightly load uses a plain upsert. When does it damage the table?</summary>

When an older version arrives after a newer one, for example when you load last week's file again. Compare versions from the source in the WHERE.
</details>

## Summary

- Several statements that belong together go in one transaction: all of them count, or none.
- After an error, roll back and raise it again. SQLite keeps the earlier statements if you do not.
- An idempotent write can be repeated without harm. It needs a key that belongs to the event, a unique rule, and the effect in the same transaction.
- An upsert keeps the last row to *arrive*. Add a version check to keep the last row *written*.
- Test by stopping after every statement, then retrying.

**Next: [3.6 Crashes and two people at once](06-write-ahead-log-and-isolation.md).** We trusted COMMIT to survive a power cut. Next we build the part of a database that keeps that promise, and then let two buyers reach for the same fern.

## Further reading

- [SQLite: Transaction](https://sqlite.org/lang_transaction.html). What BEGIN, COMMIT and the kinds of BEGIN do.
- [SQLite: UPSERT](https://sqlite.org/lang_upsert.html). Short, with an example of the version check.
- [PostgreSQL: Transactions](https://www.postgresql.org/docs/current/tutorial-transactions.html). A friendly introduction that includes savepoints.
- [Python: sqlite3](https://docs.python.org/3/library/sqlite3.html). Read the part on transaction control before you use the module at work.
