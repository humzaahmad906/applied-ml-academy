# 3.7 Designing Tables

Mossgate Plants started with one sheet. Each line of each order was a row, with the customer, the city and the product written out in full. For a while it was enough. Then the owner renamed "Fern" to "Boston fern" and changed one row. Now the shop sells two products that are really one, and every report by product is wrong. The table was built so that this could happen.

By the end you will be able to:

- say which columns determine which others, and test a guess against real rows
- split a wide sheet into tables, and check that nothing was lost
- choose keys, and model "many of these to many of those"
- write constraints that make the database refuse bad rows
- name the faults that no constraint can see

**You need:** lessons [3.2](02-tables-and-first-queries.md), [3.3](03-joins.md) and [3.6](06-writing-and-transactions.md). **Time:** about 2 hours with the lab.

The code is in [`code/schema_lab.py`](../code/schema_lab.py). It uses SQLite.

## 1. One wide sheet

Here is the sheet for our tiny shop. To keep it narrow, I leave out the status, the category and the id numbers of customers and products.

| order | line | date | customer | city | product | qty | unit price |
|---|---|---|---|---|---|---|---|
| 100 | 1 | 5 Jan | Ada | London | Fern | 2 | 1200 |
| 100 | 2 | 5 Jan | Ada | London | Pot | 1 | 500 |
| 101 | 1 | 7 Jan | Ada | London | Cactus | 1 | 800 |
| 102 | 1 | 7 Jan | Ben | Leeds | Rose | 1 | 1500 |
| 102 | 2 | 7 Jan | Ben | Leeds | Pot | 2 | 500 |
| 103 | 1 | 9 Jan | Chloe | London | Fern | 1 | 1200 |
| 104 | 1 | 12 Jan | Ada | London | Rose | 2 | 1500 |
| 105 | 1 | 12 Jan | none | none | Cactus | 3 | 800 |

Three things go wrong with it, and each has a name.

**Update anomaly.** "Fern" is written in 2 rows. Change one of them and the product has two names. The table has no way to say which is right.

**Delete anomaly.** Order 103 is Chloe's only order. Delete it, and we also lose the fact that Chloe exists and lives in London.

**Insert anomaly.** Dev has registered but never bought anything. There is no row for Dev, unless we invent an order with an empty product.

All three have one cause: the sheet mixes facts about different things. That Ada lives in London is a fact about Ada, but it is written on 4 rows, once for each item on Ada's orders. **A fact written in four places can be wrong in three of them.**

## 2. What determines what

To split the sheet well, we need to say what each fact is about. The tool is a simple question: *if I know this, do I know that?*

If I know the order number, I know the date. We write this as `order_id → ordered_on`, and say that the order **determines** the date. This is called a **functional dependency**. It means that two rows with the same `order_id` can never have different dates.

For our shop:

| If I know | then I know |
|---|---|
| `order_id` | date, status, customer |
| `customer_id` | name, city |
| `product_id` | name, category |
| `order_id` and `line_no` | product, quantity, unit price |

London does not determine a customer, because Ada and Chloe both live there.

### Test a guess

A program can check a rule against data. Remember the first value seen for each key, and report every row that disagrees:

```python
def depends_on(rows, left, right):
    seen, clashes = {}, []
    for row in rows:
        key = tuple(row[c] for c in left)
        value = tuple(row[c] for c in right)
        first = seen.setdefault(key, value)
        if first != value:
            clashes.append((key, first, value))
    return clashes
```

Try the rule `product_id → unit_price_pence` on the sheet by hand. Fern is 1200 both times. Pot is 500 both times, Cactus 800, Rose 1500. No clashes. So does the product determine the unit price?

**No.** It only looks that way because nobody changed a price that week. When the price of a fern goes up to 1300, the old orders must still say 1200, because that is what those customers paid.

- **One clash proves the rule false.** (Or it proves that the row is wrong. Look at it.)
- **No clashes proves nothing.** The rule may be true, or the sample may be too small to show the exception.

Suppose, as an example, that 1 row in 100 breaks a rule. The chance that 50 random rows contain no such row is $0.99^{50} = 0.605$. So a sample of 50 would more often than not tell you that the rule holds.

A dependency is a statement about how the business works. Data can refute it, but only a person who knows the shop can confirm it.

## 3. Three rules for a good split

The classic rules are called **normal forms**. In plain words:

**First: one value in one cell.** Do not store `Fern x2, Pot x1` in a single column. You cannot join on part of a cell, add up a quantity hidden in it, or stop someone from typing `Fern 2x`. Columns called `product_1`, `product_2` and `product_3` are the same mistake: the fourth product has nowhere to go. Our sheet already passes, because each item has its own row.

**Second: a fact depends on the whole key.** The key of the sheet is the pair (`order_id`, `line_no`). The quantity needs both parts. But the date needs only `order_id`. It depends on *part* of the key, so it is repeated for each line of the order. Move the date, the status and the customer to a table where `order_id` alone is the key.

**Third: a fact depends on nothing but the key.** We now have an orders table with the key `order_id`. Does the order determine the city? Yes, but only through a chain: order → customer → city. The city is really a fact about the customer. Leave it in orders, and Ada's city is stored 3 times. Move it to a table where `customer_id` is the key.

In short: *every fact depends on the key, the whole key, and nothing but the key.*

### Split the sheet by hand

Follow the dependencies. Each left side becomes a primary key, and its right side becomes the other columns.

![Four tables joined by three foreign keys](../images/four-tables.svg)

Count what we have. The full sheet has 12 columns: the 8 above, plus the status, the category, `customer_id` and `product_id`. That is $8 \times 12 = 96$ cells. After the split:

| Table | Rows | Columns | Cells |
|---|---|---|---|
| `order_items` | 8 | 5 | 40 |
| `orders` | 6 | 4 | 24 |
| `products` | 4 | 3 | 12 |
| `customers` | 3 | 3 | 9 |
| **total** | | | **85** |

From 96 to 85 is hardly a saving. Normal forms are not about space. They are about having **one place to change each fact**. "Fern" is now in one cell. Rename it, and every order shows the new name. Deleting order 103 leaves Chloe in `customers`, and Dev can have a row before buying anything.

### Did we lose anything?

A split is safe only if joining the parts gives back exactly the rows you started with. This can fail. Suppose somebody splits "who ordered what" like this:

- table 1: `order_id`, `city`
- table 2: `city`, `customer`

Both tables are correct. Now join them on `city` to find who placed each order. London has 4 orders (100, 101, 103, 104) and 2 customers, so the join makes $4 \times 2 = 8$ rows. Leeds adds 1. We get 9 rows for 5 orders, and Chloe seems to have bought everything Ada did.

There are *more* rows, and yet we have lost information: which rows are true? The safe rule is that **the shared column must be a key of one of the two tables.** `customer_id` is the key of `customers`, so each order finds one customer at most. `city` is a key of nothing.

The script checks this. It splits the sheet, joins the four tables back, and compares all rows. The guest order has no `customer_id`, so an ordinary inner join would drop it. In SQL, join `orders` to `customers` with a `LEFT JOIN`.

### Why the unit price stays on the item

`products` has a price, and `order_items` has a price. Is that not the same fact in two places?

It is not. `products.price_pence` is *what a fern costs now*. `order_items.unit_price_pence` is *what this customer paid for this fern*. If you remove the second one and read the price from `products`, then each price change rewrites the past: last year's revenue moves.

Before you delete a "copy", ask: **if one of them changes, must the other change too?** If yes, it is a copy. If no, they are two facts.

## 4. Many to many

One order holds many products, and one product appears in many orders. A foreign key on either side has room for only one.

The answer is a table in between, a **link table**, with one row for each pair. `order_items` is ours. It has a foreign key to each side, and its own facts too: quantity and unit price belong to neither the order nor the product, but to the pair.

What is its key? There are two reasonable choices, and they mean different things:

- (`order_id`, `product_id`): a product can appear only once in an order. A second fern must raise the quantity.
- (`order_id`, `line_no`): the same product can have two lines, for example one at full price and one at half price.

The key is a business rule. We chose the second. If the shop later says "never twice", we can add `UNIQUE (order_id, product_id)` without changing the key.

## 5. Choosing keys

A **natural key** already exists in the world: an email address, a barcode. A **surrogate key** is a number we make up, such as `customer_id`.

Use a surrogate for things that live a long time and change. People change their email address. If the email is the key, it is also written in every order, and one change must reach all of them. A number with no meaning never has a reason to change.

But a surrogate brings its own trap. It makes every row unique, *even when two rows are the same person*. Insert Ada twice, as customer 1 and customer 5, and there is no error. So keep the natural key as well, as a rule: `email TEXT UNIQUE`.

A detail about SQLite: with a plain `INTEGER PRIMARY KEY`, the number of a deleted row [may be given to a new one](https://sqlite.org/autoinc.html). If old ids live on in exports or logs, a new customer can inherit a stranger's history. The `AUTOINCREMENT` keyword prevents this.

## 6. Let the database refuse

A good shape makes some mistakes impossible. **Constraints** stop more. They are rules that the database checks on every write.

```sql
CREATE TABLE orders (
    order_id    INTEGER PRIMARY KEY,
    customer_id INTEGER REFERENCES customers (customer_id),
    ordered_on  TEXT NOT NULL CHECK (date(ordered_on) IS ordered_on),
    status      TEXT NOT NULL CHECK (status IN ('paid', 'unpaid', 'cancelled')),
    ordered_at  TEXT,
    updated_at  TEXT
) STRICT;
```

| Constraint | What it promises | What it still allows |
|---|---|---|
| `PRIMARY KEY` | each row has its own key | the same thing under two keys |
| `NOT NULL` | there is a value | an empty text `''` |
| `UNIQUE` | no value twice | many NULLs |
| `CHECK` | a test on this row does not fail | a test that gives NULL |
| `REFERENCES` | the row it points at, the **parent**, exists | a NULL, so guests are allowed |

There are three traps here.

**Foreign keys are off in SQLite.** You can write `REFERENCES`, and by default nothing is checked. You must run `PRAGMA foreign_keys = ON`, a setting of SQLite, for [each connection](https://sqlite.org/foreignkeys.html), and not in the middle of a transaction, where it has no effect and gives no error. Postgres and DuckDB always check.

**`CHECK` lets NULL pass.** A row is refused only when the test is false, not when it is unknown. SQLite's `date('05/01/2026')` returns NULL, because it cannot read that format. So:

- `CHECK (date(ordered_on) = ordered_on)` compares NULL with a text. The result is NULL, and **the bad date is accepted**.
- `CHECK (date(ordered_on) IS ordered_on)` asks if the two are the same, where NULL and a text are not. The result is false, and the bad date is refused.

The second form also catches 30 February: SQLite turns `2026-02-30` into `2026-03-02`, which is not the same text.

**Types are loose in SQLite.** A normal `INTEGER` column will accept the text `abc`. The word `STRICT` at the end of the table [turns on real type checks](https://sqlite.org/stricttables.html), from version 3.37. In Postgres and DuckDB you would also use a real `DATE` type and need no date test at all.

### What happens to the children?

If you delete an order, what about its items? You decide this once, in the foreign key:

- The default is to refuse the delete while children exist. Use it for customers with orders.
- `ON DELETE CASCADE` deletes the children too. Use it for parts that mean nothing alone, such as items of an order.
- `ON DELETE SET NULL` keeps the child and forgets the parent.

SQLite does not make an index on the child column for you. An **index** is a sorted list next to the table that lets the database find rows without reading all of them. Without one, each delete of a customer scans all orders (lesson [3.25](../intermediate/25-b-tree-indexes.md)).

## 7. When to store a total

`orders` has no total. We work it out from the items. One day somebody will ask to store it, for speed.

Say order 100 has a stored total of 2900. Then the customer sends one of the two ferns back, and a program changes the quantity from 2 to 1. The items now add up to $1200 + 500 = 1700$, and the order still says 2900. This is the update anomaly again. So go through the options in this order:

1. **Compute it in a query or a view.** A **view** is a query saved in the database under a name. Always right. Start here.
2. **Make it faster** with an index, if you have measured that it is slow.
3. **Store it, with a plan.** Change the items and the total in one transaction (lesson [3.6](06-writing-and-transactions.md)), or let a **trigger** do it, a statement that the database runs by itself after each change. And run a check every night that lists each order where the two differ.

One case looks the same but is different. The amount printed on an invoice is a fact in its own right: it is what we asked the customer to pay on that day. If the items change later, the invoice does not, so it is not a copy.

Reporting tables repeat facts on purpose, because they are read all day and written by one program only. Lesson [3.18](../intermediate/18-star-schemas.md) builds them. The tables where data is *born* should stay split.

## 8. The lab: what can the database see?

> Run it yourself: `python code/schema_lab.py` (from the folder `03-data-engineering/`)

**Part 1, dependencies.** The script tests six rules on the tiny sheet and then on the full shop with 5,000 orders. Look for a rule with no clashes on the tiny sheet and many on the full one. Before you run it, look at the sheet and guess which. (One is about prices. For the other, can two customers share a name?) For each rule that fails, the script prints the first clash. Decide if it shows a false rule or a bad row.

**Part 2, strict tables.** The clean shop must load in full. If a rule refuses a good row, the script stops with an error. Then the dirty copy goes in, one row at a time. For each kind of planted fault, we count how many were planted and how many were refused.

| Fault | What to expect, and why |
|---|---|
| An order appears twice | The second copy is refused. But the database keeps the one that **came first**, which may be the older version |
| A date like `05/01/2026` | Refused by the check |
| An item without an order | Refused by the foreign key, if you turned it on |
| A price in pounds | **Only some are refused.** See below |
| `LONDON ` for `London` | Accepted. It is a valid text |
| A missing city | Accepted, because we allow it |

**The price is the interesting one.** A price of 1499 pence arrives as 14.99 pounds. That is not a whole number, so the strict `INTEGER` column refuses it. But 1200 pence arrives as 12.0. SQLite can turn that into the whole number 12 without losing anything, so it does, and we now sell ferns for 12 pence. The type check let through exactly the round prices.

Would `CHECK (unit_price_pence >= 100)` help? Yes, if nothing in the shop costs less than a pound. The day somebody adds a 90p plant label, it refuses a good row. Such a limit belongs to the owner. A softer check that warns when a price is far from that product's usual one is lesson [3.24](../intermediate/24-data-quality-and-contracts.md).

Then look at the last three counts:

- **Old versions now stored.** The primary key stopped the duplicate, and may have kept the wrong one. A constraint can refuse, but it cannot choose. Choosing needs `updated_at`, and either the window from lesson [3.5](05-window-functions.md) or the upsert from 3.6.
- **Wrong prices now stored.** These are worse than the refused ones, because nobody will look for them.
- **Good items refused.** Their order was refused for its date, so they have no parent. One bad cell took correct rows down with it. So repair the dates before loading, and do not simply skip refused rows.

### Can we catch the city?

Yes, with a different design. Make a table `cities` with one row for each city, and let `customers.city` refer to it. Now `LONDON ` has no parent and is refused. The price is a new job: somebody must add each new city before the first customer from there can register. For six cities that is fine. For every town in the world, cleaning the text on the way in works better.

## 9. Where it breaks

**Rules across tables.** "The payments of a paid order add up to its items" is a clear rule, and none of the constraints above can hold it. A SQLite `CHECK` may not contain a subquery, so it sees one row at a time. Nor can they hold "every order has at least one item". These need a check that runs beside the database.

**True but wrong.** If somebody types Leeds where the customer said London, every rule passes. Constraints check that data is *possible*, not that it is *true*.

**The present only.** `customers.city` holds one city. When Ada moves, the old one is gone, and last month's report by city changes. Lesson [3.19](../intermediate/19-history-and-as-of.md) adds time.

**Rules added late.** On a table that already holds bad rows, a new constraint fails, or is not checked against the old rows. Find and repair those first.

## Exercises

**1. By hand.** In the wide sheet, how many rows must change if Ada moves to Leeds? How many after the split? (Answer: 4, then 1.)

**2. Find the form.** A table has the key (`supplier_id`, `product_id`) and the columns `cost_pence` and `supplier_phone`. Which rule does it break, and what is the fix? (Answer: the second. The phone depends on `supplier_id` alone, so it is repeated for each product. Move it to a `suppliers` table. The cost depends on the pair and stays.)

**3. Design it.** A plant can have many tags, such as "shade" or "safe for cats", and a tag can belong to many plants. Write the tables. (Answer: `tags(tag_id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE)` and `product_tags(product_id, tag_id, PRIMARY KEY (product_id, tag_id))`, with a foreign key on each column. Here the pair is the right key, because the same tag twice on one plant means nothing.)

**4. Break a check.** Which of these does `CHECK (qty > 0)` accept in a column without `NOT NULL`: 1, 0, NULL? (Answer: 1 and NULL. For NULL the test is unknown, not false.)

**5. Harder.** Add the `cities` table to the script and run part 2 again. How many misspelt customers are refused, and how many of their *orders* are refused with them? Then decide: refuse, repair, or accept and report? (A good answer compares the good orders lost with the wrong report lines avoided.)

## Check yourself

<details>
<summary>Your test finds no clash for "postcode determines city" in 1,000 rows. Is it a rule?</summary>

Not proven. The data did not refute it, but an exception may be missing from the sample. Ask somebody who knows how postcodes work.
</details>

<details>
<summary>Why is unit_price_pence on the item not a copy of the product's price?</summary>

It records what was paid that day. When the product's price changes, the item must stay as it was. A copy would have to change too.
</details>

<details>
<summary>You declared REFERENCES in SQLite, and orphan items still get in. Why?</summary>

Foreign keys are off by default. Run `PRAGMA foreign_keys = ON` on every connection, before a transaction starts.
</details>

## Summary

- Repeated facts cause update, delete and insert anomalies. Give each fact one place, in the table whose key determines it.
- A dependency is a business rule. One clash refutes it, and a clean sample does not prove it.
- A split is safe when the shared column is a key of one side.
- Constraints refuse impossible rows. They cannot choose between two versions, notice a pound price of 12.0, or know that a valid value is false.
- Do not store what you can compute, unless you also check it.

**Next: [3.8 DataFrames: Labels, Selection and Copies](08-dataframes.md).** We leave the database and load the same shop into pandas, where adding two full columns can give you missing values.

## Further reading

- [SQLite: Foreign Key Support](https://sqlite.org/foreignkeys.html). What is checked, when, and what happens on delete.
- [SQLite: Quirks](https://sqlite.org/quirks.html). A short list of surprises, by its authors.
- [PostgreSQL: Constraints](https://www.postgresql.org/docs/current/ddl-constraints.html). The same ideas in a stricter database.
