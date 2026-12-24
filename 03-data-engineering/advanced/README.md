<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Data Engineering cover">
</p>

<h1 align="center">3. Data Engineering: Advanced</h1>

<p align="center">Decide, defend, repair: designs, streams, cost, incidents, ownership and standards.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [3.35 From a Vague Request to a Data Design](35-from-request-to-data-design.md) |
| Size | 10 lessons, 1 of them a project. About 20 hours for the lessons and 4 to 6 days for the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you run pipelines |
| Tools used | Python 3.11 or newer and SQLite for the labs, and macOS or Linux for the project. The ideas of Kafka, Flink, catalogs and service levels |
| After this | Course [11, System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You build and run pipelines at work, or you finished Intermediate. Now people ask you *what* should be built, what it costs, and what you do when a number is wrong.

**Start here if you can** build a star schema with history, explain why a load by `updated_at` loses rows, repair three old days without breaking today, and rename a column that others read.

You do not have to read all ten lessons in a row. 3.36 to 3.38 belong together, and so do 3.40 to 3.42. The final project needs 3.35, 3.38 and 3.40.

<a id="lessons"></a>
## Lessons

- 3.35 [From a Vague Request to a Data Design](35-from-request-to-data-design.md)
- 3.36 [Copies of Data, and Which Database to Choose](36-copies-and-choosing-a-database.md)
- 3.37 [The Log: Kafka from the Inside](37-the-log.md)
- 3.38 [Windows, Late Events and State](38-windows-and-late-events.md)
- 3.39 [Cost and Speed at Scale](39-cost-and-speed-at-scale.md)
- 3.40 [When Data Breaks: Promises, Alarms and Incidents](40-when-data-breaks.md)
- 3.41 [Ownership, Lineage and Privacy Across Teams](41-ownership-lineage-privacy.md)
- 3.42 [Data for Models and AI Agents](42-data-for-models-and-agents.md)
- 3.43 [Standards, Reviews and Self-Service](43-standards-reviews-self-service.md)
- 3.44 **[Final Project: One Business, Two Speeds](44-final-project.md)**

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

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. An order has two lines and one delivery charge of 500 pence. You copy the charge onto each line. What is the sum, and what is the rule?</summary>

1000, which is wrong. A value belongs at the grain at which it is true. Gap: lesson [3.18](../intermediate/18-star-schemas.md).
</details>

<details>
<summary>2. A customer moves from London to Leeds in March. How does the January report stay as it was?</summary>

Keep one row for each period with its start and end, and look up the city on the day of the order. Gap: lesson [3.19](../intermediate/19-history-and-as-of.md).
</details>

<details>
<summary>3. A load reads all rows newer than the last mark. How can it lose an order without an error?</summary>

A transaction gets its time early and commits late. The mark has already moved past it. Gap: lesson [3.22](../intermediate/22-incremental-loading-and-cdc.md).
</details>

<details>
<summary>4. A job calculates "yesterday" from the clock. When does that load the wrong day?</summary>

When it is tried again after midnight, or when you repair an old day. The day must be an input. Gap: lesson [3.23](../intermediate/23-orchestration-and-backfills.md).
</details>

<details>
<summary>5. All prices of a day arrive in pounds and not in pence. Each row looks valid. What sees it?</summary>

A check on the whole batch, for example the median price against the catalogue. Gap: lesson [3.24](../intermediate/24-data-quality-and-contracts.md).
</details>

<details>
<summary>6. There is an index on (city, ordered_on). Does it help a query that filters only by date?</summary>

Usually not. The entries are sorted by city first, so the dates are spread over the whole index. Gap: lesson [3.25](../intermediate/25-b-tree-indexes.md).
</details>

<details>
<summary>7. A table has 365 days of 2 GiB, in 20 columns of equal size. A query reads 7 days and 2 columns. How much is that?</summary>

7 x 2 x 2/20 = 1.4 GiB, if the table is stored by day and by column. Gap: lessons [3.28](../intermediate/28-column-files.md) and [3.29](../intermediate/29-warehouses-and-clusters.md).
</details>

<details>
<summary>8. In a Spark stage, 99 tasks need 10 seconds and one needs 9 minutes. Do more machines help?</summary>

No. One key holds most of the rows. Split it, or join without a shuffle. Gap: lessons [3.29](../intermediate/29-warehouses-and-clusters.md) and [3.30](../intermediate/30-spark-in-practice.md).
</details>

<details>
<summary>9. Two jobs write to the same Iceberg table at the same moment. What keeps both results?</summary>

Each one prepares its files and then tries to move one pointer. The second sees that the pointer has moved, and tries again. Gap: lesson [3.31](../intermediate/31-table-formats.md).
</details>

<details>
<summary>10. You want to rename a column that three teams read. In which order?</summary>

Add the new column and fill both, move the readers, remove the old one. Gap: lesson [3.33](../intermediate/33-shipping-a-pipeline.md).
</details>

If you miss one or two, read the lessons that are named. If you miss four or more, take [Intermediate](../intermediate/README.md) first. It is faster than reading Advanced twice.

## What you can do at the end

- turn a vague request into a one-page design, and sometimes into a good reason to build nothing
- say when a stream is worth its price, and run its hard parts: late events, state, repeats
- find the part of a bill that is worth a week of work
- promise in numbers how fresh and how right the data is
- lead the first hour of a data incident, and write the review
- show who reads which column, who owns it, and where private data goes
- give data to models and agents so that a wrong number is noticed
- set standards that help people, and review a change to data

The final project asks for all of this at once. You get the request, not the steps.

## What this level does not make you

- **Senior by itself.** The senior adverts that we read on 24 December 2026 ask for about 5 years (the middle of 36 adverts that gave a number). These lessons give you the decisions to practise. The years give you the judgement.
- **An expert in one tool.** Running a large Kafka or Spark installation is a job of its own.
- **A lawyer.** The privacy lessons show how to follow data. What you must keep or delete is a legal question.
