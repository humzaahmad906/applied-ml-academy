<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Data Engineering cover">
</p>

<h1 align="center">3. Data Engineering: Beginner</h1>

<p align="center">From your first SQL query to a small pipeline that runs every morning.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [3.1 The Job: From Source to Report](01-the-job.md) |
| Size | 17 lessons, 2 of them projects. About 30 hours for the lessons and 3 days for the projects |
| Before you start | Python up to lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md). A few later lessons need a little more, see below |
| Tools used | SQLite, pandas, NumPy, Matplotlib, PyArrow |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You can write a small Python program, and you have never worked with a database, or only a little. No SQL is needed.

**Start here if you can** write a function, loop over a list of dicts, read a text file line by line, and find out why your program stopped with an error.

If you already join tables in SQL and clean data in pandas, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 3.8 | [1.11 NumPy Arrays and Speed](../../01-python-software-engineering/beginner/11-numpy-arrays.md) |
| 3.13 | [1.28 How a Request Travels](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md) and [1.29 Calling an API that Fails](../../01-python-software-engineering/intermediate/29-calling-an-api.md) |
| 3.15 | [1.13 The Shell](../../01-python-software-engineering/beginner/13-the-shell.md), [1.14 What a Commit Stores](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md) and [1.19 Tests](../../01-python-software-engineering/beginner/19-tests.md) |
| 3.16 | [1.23 Settings, Secrets and Logs](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md) |

<a id="lessons"></a>
## Lessons

- 3.1 [The Job: From Source to Report](01-the-job.md)
- 3.2 [Tables, Keys and First Queries](02-tables-and-first-queries.md)
- 3.3 [Joins That Do Not Lie](03-joins.md)
- 3.4 [Groups, Conditions and Queries in Steps](04-groups-and-ctes.md)
- 3.5 [Window Functions](05-window-functions.md)
- 3.6 [Changing Data Safely](06-writing-and-transactions.md)
- 3.7 [Designing Tables](07-schema-design.md)
- 3.8 [DataFrames: Labels, Selection and Copies](08-dataframes.md)
- 3.9 [Look First, Then Clean](09-look-then-clean.md)
- 3.10 [Group, Merge and Reshape](10-group-merge-reshape.md)
- 3.11 [Dates and Time Series](11-dates-and-time-series.md)
- 3.12 **[Project 1: From Messy Export to a Report You Can Defend](12-project-sales-report.md)**
- 3.13 [Getting Data from Files and APIs](13-files-and-apis.md)
- 3.14 [Where Data Lives: Files, Databases, Warehouses and Lakes](14-where-data-lives.md)
- 3.15 [Your First Pipeline](15-first-pipeline.md)
- 3.16 [Run It Every Day](16-run-it-every-day.md)
- 3.17 **[Project 2: A Small Daily Pipeline](17-project-small-daily-pipeline.md)**

Parts marked **optional** show how something works inside. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 3.18 and higher lead to the next levels, and you can leave them for later.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 6 matter now. Questions 7 to 9 matter from the lesson that is named.

<details>
<summary>1. What happens at <code>row["city"]</code> if the dict has no key <code>city</code>, and what does <code>row.get("city")</code> do?</summary>

The first stops with a `KeyError`. The second gives `None`. Gap: lesson [1.5](../../01-python-software-engineering/beginner/05-collections.md).
</details>

<details>
<summary>2. How do you read a very large text file without loading all of it?</summary>

Loop over the open file, one line at a time. Gap: lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md).
</details>

<details>
<summary>3. What is the difference between <code>print</code> and <code>return</code> in a function?</summary>

`return` gives a value back to the caller. `print` only shows it on the screen. Gap: lesson [1.6](../../01-python-software-engineering/beginner/06-functions-and-modules.md).
</details>

<details>
<summary>4. What does <code>[r["qty"] * r["price"] for r in rows]</code> give?</summary>

A list with one product for each row. Gap: lesson [1.5](../../01-python-software-engineering/beginner/05-collections.md).
</details>

<details>
<summary>5. What is <code>"12" + "5"</code>, and how do you get 17?</summary>

`"125"`, because it joins two texts. Use `int("12") + int("5")`. Gap: lesson [1.3](../../01-python-software-engineering/beginner/03-text.md).
</details>

<details>
<summary>6. An error message has ten lines. Where do you look first?</summary>

At the last line, which names the error, and then at the last line of your own code above it. Gap: lesson [1.7](../../01-python-software-engineering/beginner/07-errors-and-debugging.md).
</details>

<details>
<summary>7. (From 3.8.) What does <code>np.array([1, 2, 3]) * 2</code> give?</summary>

An array with 2, 4 and 6. Gap: lesson [1.11](../../01-python-software-engineering/beginner/11-numpy-arrays.md).
</details>

<details>
<summary>8. (From 3.13.) An API answers 503, and later 404. Which call do you try again?</summary>

The 503, because it may pass. The 404 will be the same next time. Gap: lesson [1.29](../../01-python-software-engineering/intermediate/29-calling-an-api.md).
</details>

<details>
<summary>9. (From 3.15.) Why do you write a test for a function that already works?</summary>

So that you hear about it when a later change breaks it. Gap: lesson [1.19](../../01-python-software-engineering/beginner/19-tests.md).
</details>

## What you can do at the end

- explain to the owner of a business where a number in a report comes from
- join, group and rank data in SQL, and notice when a query counts money twice
- change data so that a crash never leaves half an order
- clean a messy export in pandas and prove that no penny was lost
- fetch data from files and from an API, and notice when something is missing
- build a pipeline that runs every day, can run twice without harm, and says when it is late

You will have two projects to show: a report that you can defend, and a small daily pipeline.

## What this level does not make you ready for

It does not make you ready for most jobs with the title "Data Engineer". We read 105 job adverts for data and analytics engineers on 24 December 2026. 37 had no word such as Senior or Staff in the title. 29 of those gave a number of years, and the middle value was 3. Most of the 37 also name at least one thing from the next level: data models, orchestration, a warehouse or Spark.

It does help with junior and graduate roles, with data tasks inside a job you already have, and as a base for the courses on machine learning. If you want the title, go on to [Intermediate](../intermediate/README.md).
