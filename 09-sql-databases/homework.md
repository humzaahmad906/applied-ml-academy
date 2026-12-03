# Homework: Module 09, SQL & Databases

One block per lesson. Read the lesson first, then do the task.

## 01. The Relational Model

Lesson: [01-relational-model.md](01-relational-model.md)

On paper (no computer needed), design the tables for a small library:

1. Sketch a `books` table and a `members` table. Give each a sensible primary key and a few columns.
2. Now model borrowing: when a member borrows a book, where does that fact live? Create a `loans` table with foreign keys pointing to both `books` and `members`, plus a `borrowed_date`.
3. Ask yourself: is the relationship between members and books one-to-many or many-to-many? Explain why your `loans` table handles it correctly.

## 02. SELECT and Filtering

Lesson: [02-select-and-filtering.md](02-select-and-filtering.md)

Using the `orders` table:

1. Write a query that returns every order placed in January 2026, sorted from newest to oldest.
2. Write a query that returns the two smallest orders by total.
3. Write a query using `IN` to find orders belonging to customer 1 or customer 3, showing `order_id`, `customer_id`, and `total`.

## 02b. CASE Expressions and Built-in Functions

Lesson: [02b-case-expressions-and-functions.md](02b-case-expressions-and-functions.md)

Using the `sales` table:

1. Write a query that labels each sale as `'weekday'` or `'weekend'`. (Hint: `EXTRACT(DOW FROM sale_date)` in Postgres returns 0 for Sunday and 6 for Saturday.)
2. Using `SUM(CASE ...)`, produce one row per month showing the count of web sales and the count of store sales side by side.
3. Write a query that returns each customer's total spend, treating a `NULL` amount as `0`.
4. Write a query that returns the distinct list of channels, lowercased and trimmed of stray whitespace.

## 03. Joins

Lesson: [03-joins.md](03-joins.md)

Using `customers` and `orders`:

1. Write an inner join that lists each customer's name alongside every order total they placed.
2. Write a left join that lists all customers and the number of order columns — then identify which customer has no orders.
3. Explain in one sentence what would change in query 1 if you switched `INNER JOIN` to `LEFT JOIN`.

## 04. Aggregation and GROUP BY

Lesson: [04-aggregation-and-groupby.md](04-aggregation-and-groupby.md)

Using `customers` and `orders`:

1. Write a query returning the number of orders and average order value for each customer_id.
2. Write a query that lists each city and how many customers live in it.
3. Write a query that finds which customers have placed more than one order, using `GROUP BY` and `HAVING`.

## 04b. Window Functions

Lesson: [04b-window-functions.md](04b-window-functions.md)

Using the `sales` table:

1. For each region, rank reps by total `amount` using `DENSE_RANK`, highest first. (Hint: you may need a `GROUP BY` inside a subquery before ranking.)
2. Write a query returning, for each rep ordered by `sale_date`, the change in `amount` from their previous sale using `LAG`.
3. Add a `running_total` column that accumulates `amount` per region over `sale_date`, then explain in one sentence why that same expression *without* `ORDER BY` would leak future information if used as an ML feature.

## 05. Subqueries and CTEs

Lesson: [05-subqueries-and-ctes.md](05-subqueries-and-ctes.md)

Using `customers` and `orders`:

1. Write a subquery that returns the names of customers who placed an order worth more than 90.
2. Rewrite the "big spenders" example as a single query using only subqueries (no `WITH`), then compare which version you find easier to read.
3. Write a CTE that computes each customer's order count, then in the main query return only customers with zero orders.

## 05b. Writing Data and Transactions

Lesson: [05b-writing-data-and-transactions.md](05b-writing-data-and-transactions.md)

Using `customers`, `orders`, and a `customer_features (customer_id, order_count, total_spent)` table:

1. Write an `INSERT ... SELECT` that fills `customer_features` with each customer's order count and total spent.
2. Write an upsert that sets customer 2's `order_count` to 3 and `total_spent` to 75.00, updating the row if it already exists.
3. Write a transaction that deletes all orders for customer 1 and then inserts a single replacement order, so the two changes commit together — and say what `ROLLBACK` would do if you ran it instead of `COMMIT`.

Sources: [PostgreSQL: Documentation — INSERT](https://www.postgresql.org/docs/current/sql-insert.html), [PostgreSQL Upsert: INSERT ON CONFLICT Guide (dbvis)](https://www.dbvis.com/thetable/postgresql-upsert-insert-on-conflict-guide/)

## 06. Indexing and Performance

Lesson: [06-indexing-and-performance.md](06-indexing-and-performance.md)

No database required — reason it through:

1. For the query `SELECT * FROM orders WHERE customer_id = 1`, which column would you index, and why would it help on a million-row table?
2. Explain in your own words why adding ten indexes to a heavily-written table might make the system *slower* overall.
3. Given `WHERE LOWER(name) = 'ada lovelace'`, explain why a plain index on `name` won't be used, and suggest one way to make the lookup indexable.

## 07. Schema Design Basics

Lesson: [07-schema-design.md](07-schema-design.md)

On paper, design a schema for a simple blog:

1. Identify the entities. At minimum you'll have authors and posts. Give each table a primary key and sensible columns, and connect posts to authors with a foreign key.
2. Now add **tags**: a post can have many tags, and a tag can apply to many posts. Design the junction table that makes this work, including its composite primary key.
3. Point to one column in your design where a `NOT NULL` or `UNIQUE` constraint would prevent a realistic data-entry mistake, and explain which mistake.
