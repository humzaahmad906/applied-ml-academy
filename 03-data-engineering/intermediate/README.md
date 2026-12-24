<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Data Engineering cover">
</p>

<h1 align="center">3. Data Engineering: Intermediate</h1>

<p align="center">What a working data team does: models, loads, checks, speed, Spark, access and releases.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [3.18 Star Schemas](18-star-schemas.md) |
| Size | 17 lessons, 1 of them a project. About 34 hours for the lessons and 2 days for the project |
| Before you start | The [Beginner](../beginner/README.md) level, or SQL and pandas from your work or studies |
| Tools used | SQLite, pandas, Polars, DuckDB, PyArrow. The ideas of dbt, Airflow, Spark, Iceberg and Postgres |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You write SQL with joins, groups and window functions, and you clean data in pandas. Now you want to run pipelines that other people depend on.

**Start here if you can** say how many rows a join will give before you run it, keep only the latest version of each order, explain what a transaction protects, and load the same day twice without counting it twice.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md).

<a id="lessons"></a>
## Lessons

- 3.18 [Star Schemas](18-star-schemas.md)
- 3.19 [Keeping History](19-history-and-as-of.md)
- 3.20 [SQL Models You Can Test](20-sql-models-and-tests.md)
- 3.21 [Crashes and Two People at Once](21-write-ahead-log-and-isolation.md)
- 3.22 [Loading Only What Changed](22-incremental-loading-and-cdc.md)
- 3.23 [Pipelines That Can Run Again](23-orchestration-and-backfills.md)
- 3.24 [Data Checks and Contracts](24-data-quality-and-contracts.md)
- 3.25 [Indexes: Inside a B-tree](25-b-tree-indexes.md)
- 3.26 [How a Query Runs: Plans and Joins](26-query-plans-and-joins.md)
- 3.27 [Making It Fast Enough](27-fast-enough.md)
- 3.28 [Inside a Column File](28-column-files.md)
- 3.29 [Warehouses and Clusters: Moving Less Data](29-warehouses-and-clusters.md)
- 3.30 [Spark in Practice](30-spark-in-practice.md)
- 3.31 [Table Formats: Files That Act Like a Table](31-table-formats.md)
- 3.32 [Who May See It, and Getting It Back](32-access-and-backups.md)
- 3.33 [Shipping a Pipeline](33-shipping-a-pipeline.md)
- 3.34 **[Project 3: A Daily Pipeline That Survives Failure](34-project-daily-pipeline.md)**

The order follows the work of a team. First you model, load, run and check the data (3.18 to 3.24). Then you make it fast and move it to larger systems (3.25 to 3.31). At the end you protect it and release changes (3.32 and 3.33).

<a id="the-shop"></a>
## The shop in one page

All lessons use one invented shop, Mossgate Plants. Many sums are done by hand on these six orders. Money is in pence.

| Order | Customer | City | Date | Status | Value |
| --- | --- | --- | --- | --- | --- |
| 100 | Ada | London | 5 January 2026 | paid | 2900 |
| 101 | Ada | London | 7 January | paid | 800 |
| 102 | Ben | Leeds | 7 January | paid | 2500 |
| 103 | Chloe | London | 9 January | cancelled | 1200 |
| 104 | Ada | London | 12 January | paid | 3000 |
| 105 | guest | none | 12 January | paid | 2400 |

Paid orders add up to 11600, all orders to 12800. A fourth customer, Dev, has no city and no order. The tables are `customers`, `products`, `orders`, `order_items` (one row for each line of an order) and `payments` (order 100 has two). A larger shop with the same tables comes from [`shop_data.py`](../code/shop_data.py).

**Five words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| key | the columns that point at exactly one row | [3.2](../beginner/02-tables-and-first-queries.md) |
| fan-out | a join repeats rows, because the key is not unique on the other side | [3.3](../beginner/03-joins.md) |
| transaction | several changes that happen completely or not at all | [3.6](../beginner/06-writing-and-transactions.md) |
| idempotent | doing it twice leaves the same result as doing it once | [3.6](../beginner/06-writing-and-transactions.md) |
| upsert | insert a row, or update it if its key is already there | [3.6](../beginner/06-writing-and-transactions.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. You join orders to their items and to their payments, and the total is too high. Why?</summary>

An order with two items and two payments gives four rows, so its money counts more than once. Add up one side per order first. Gap: lesson [3.3](../beginner/03-joins.md).
</details>

<details>
<summary>2. Which customers does <code>WHERE city &lt;&gt; 'London'</code> lose without telling you?</summary>

Those without a city. The comparison with NULL is unknown, and WHERE keeps only what is true. Gap: lesson [3.2](../beginner/02-tables-and-first-queries.md).
</details>

<details>
<summary>3. When does a condition go into HAVING and not into WHERE?</summary>

When it tests a group, such as a count or a sum. WHERE tests single rows before they are grouped. Gap: lesson [3.4](../beginner/04-groups-and-ctes.md).
</details>

<details>
<summary>4. A table holds several versions of each order. How do you keep the newest?</summary>

Number the versions of each order with ROW_NUMBER, newest first, and keep number 1. Gap: lesson [3.5](../beginner/05-window-functions.md).
</details>

<details>
<summary>5. A program takes a plant out of stock and is killed before it saves the order. What should have protected you?</summary>

One transaction around both changes. Then neither of them happens. Gap: lesson [3.6](../beginner/06-writing-and-transactions.md).
</details>

<details>
<summary>6. A sheet stores the city of the customer in every order. What will go wrong?</summary>

The customer moves, some rows are changed and some are not, and the sheet disagrees with itself. Store each fact once. Gap: lesson [3.7](../beginner/07-schema-design.md).
</details>

<details>
<summary>7. How do you make pandas stop if a merge repeats rows?</summary>

Pass `validate="many_to_one"`, or whatever you expect. Gap: lesson [3.10](../beginner/10-group-merge-reshape.md).
</details>

<details>
<summary>8. An order arrives on 30 June at 23:30 UTC. To which day in London does it belong?</summary>

To 1 July. In summer London is one hour ahead of UTC. Gap: lesson [3.11](../beginner/11-dates-and-time-series.md).
</details>

<details>
<summary>9. A script that reads an API ends without an error. How do you know that it read everything?</summary>

Compare the number of records with the total that the API states. Perhaps it read only the first page. Gap: lesson [3.13](../beginner/13-files-and-apis.md).
</details>

<details>
<summary>10. Yesterday's load ran twice. How do you build it so that nothing counts twice?</summary>

Delete that day and insert it again in one transaction, or upsert by key. Gap: lesson [3.15](../beginner/15-first-pipeline.md).
</details>

## What you can do at the end

- design a star schema and define a metric once
- keep the history of a customer, and answer "what did we know on that day?"
- build SQL models in order and test each of them
- load only what changed, without losing late or deleted rows
- run a graph of tasks, repair old days, and stop a bad batch before anybody reads it
- find out why a query is slow, and decide between an index, a better file and a cluster
- read a Spark job: what runs when, what travels, what costs
- decide who may see which data, and restore a database to a chosen minute
- release a change while others go on reading the table

In the adverts we read, SQL, pipelines, Python, data models, warehouses, Spark and orchestration all come up often. Your project shows most of them in one place.

## What this level does not make you ready for

- **One particular cloud.** A team works with its own cloud and its own tools. You know the ideas behind them, and you still need some weeks with the real ones. Course [9](../../09-cloud-kubernetes/README.md) helps.
- **Senior roles.** These ask you to decide what to build, to defend it, and to lead when something breaks. That is [Advanced](../advanced/README.md), and it also takes years of real work.
- **Data streams.** They come at the next level.
