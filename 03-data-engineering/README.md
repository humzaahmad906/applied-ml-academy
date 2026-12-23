<p align="center">
  <img width="100%" src="images/banner.svg" alt="Data Engineering cover">
</p>

<h1 align="center">3. Data Engineering</h1>

<p align="center">SQL, database internals, pandas, column files, pipelines, streams, access and backups: the data layer under every model.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [3.1 Tables, Keys and First Queries](01-tables-and-first-queries.md) |
| Size | 30 lessons, 3 of them projects |
| Level | Beginner to intermediate |
| Before you start | Course 1. |
| Tools used | pandas, Polars, DuckDB, PyArrow, Matplotlib |
| Code | [code/](code/) |

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Do the sums on paper before you read the answer.
3. Run the scripts yourself. A lesson gives the command and says how to read the result.
4. Do the exercises, then open the answers.
5. Build the projects. They put the lessons of each part together.

<a id="lessons"></a>
## Lessons

### Part 1

- 3.1 [Tables, Keys and First Queries](01-tables-and-first-queries.md)
- 3.2 [Joins That Do Not Lie](02-joins.md)
- 3.3 [Groups, Conditions and Queries in Steps](03-groups-and-ctes.md)
- 3.4 [Window Functions](04-window-functions.md)
- 3.5 [Changing Data Safely](05-writing-and-transactions.md)
- 3.6 [Crashes and Two People at Once](06-write-ahead-log-and-isolation.md)
- 3.7 [Indexes: Inside a B-tree](07-b-tree-indexes.md)
- 3.8 [How a Query Runs: Plans and Joins](08-query-plans-and-joins.md)
- 3.9 [Designing Tables](09-schema-design.md)
- 3.9b [Copies of Data, and Which Database to Choose](09b-copies-and-choosing-a-database.md)
- 3.10 [DataFrames: Labels, Selection and Copies](10-dataframes.md)
- 3.11 [Look First, Then Clean](11-look-then-clean.md)
- 3.12 [Group, Merge and Reshape](12-group-merge-reshape.md)
- 3.13 [Dates and Time Series](13-dates-and-time-series.md)
- 3.14 [Making It Fast Enough](14-fast-enough.md)
- 3.15 **[Project 1: From Messy Export to a Report You Can Defend](15-project-sales-report.md)**

### Part 2

- 3.16 [Inside a Column File](16-column-files.md)
- 3.17 [Warehouses and Clusters: Moving Less Data](17-warehouses-and-clusters.md)
- 3.18 [Star Schemas](18-star-schemas.md)
- 3.19 [Keeping History](19-history-and-as-of.md)
- 3.20 [SQL Models You Can Test](20-sql-models-and-tests.md)
- 3.21 [Loading Only What Changed](21-incremental-loading-and-cdc.md)
- 3.22 [Pipelines That Can Run Again](22-orchestration-and-backfills.md)
- 3.23 [Data Checks and Contracts](23-data-quality-and-contracts.md)
- 3.23b [Who May See It, and Getting It Back](23b-access-and-backups.md)
- 3.24 [Table Formats: Files That Act Like a Table](24-table-formats.md)
- 3.25 **[Project 2: A Daily Pipeline That Survives Failure](25-project-daily-pipeline.md)**

### Part 3

- 3.26 [The Log: Kafka from the Inside](26-the-log.md)
- 3.27 [Windows, Late Events and State](27-windows-and-late-events.md)
- 3.28 **[Final Project: One Business, Two Speeds](28-final-project.md)**
