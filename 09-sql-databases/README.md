<p align="center">
  <img width="100%" src="images/banner.svg" alt="SQL &amp; Databases cover">
</p>

<h1 align="center">SQL &amp; Databases</h1>

<p align="center">Query and model relational data, the backbone of data engineering and analytics.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-09-0891b2?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-10-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [The Relational Model](01-relational-model.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | Data & Analytics |
| Time | About 10 hours, self-paced |
| Level | Beginner |

## About the course

Query and model relational data, the backbone of data engineering and analytics.

## Who should join

- Analysts moving into engineering
- ML engineers who need to own their data
- Anyone who works with tables, pipelines or warehouses

## Prerequisites

None. This course starts from the basics.

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 9.1 [The Relational Model](01-relational-model.md) - Before you write a single query, it helps to understand what a database is actually storing.
- 9.2 [SELECT and Filtering](02-select-and-filtering.md) - Now that you understand tables and keys, it's time to actually ask the database questions.
- 9.2b [CASE Expressions and Built-in Functions](02b-case-expressions-and-functions.md) - Filtering picks *which rows* you see.
- 9.3 [Joins](03-joins.md) - In the relational model, related data lives in separate tables connected by keys.
- 9.4 [Aggregation and GROUP BY](04-aggregation-and-groupby.md) - So far every query has returned rows more or less as they're stored.
- 9.4b [Window Functions](04b-window-functions.md) - GROUP BY answers "what's the total per group?", but it does so by *collapsing* each group into a single row.
- 9.5 [Subqueries and CTEs](05-subqueries-and-ctes.md) - Sometimes one query isn't enough, the answer depends on the *result* of another query.
- 9.5b [Writing Data and Transactions](05b-writing-data-and-transactions.md) - So far every query has *read* data.
- 9.6 [Indexing and Performance](06-indexing-and-performance.md) - Your queries return correct answers, but on a real database with millions of rows, *correct* isn't enough.
- 9.7 [Schema Design Basics](07-schema-design.md) - You've learned to query data.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../08-probability-stats/">← Probability &amp; Statistics for ML</a> · <a href="../README.md">All courses</a> · <a href="../10-pandas-analysis/">Data Analysis with Pandas →</a></p>
