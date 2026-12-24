<p align="center">
  <img width="100%" src="images/banner.svg" alt="Data Engineering cover">
</p>

<h1 align="center">3. Data Engineering</h1>

<p align="center">Three levels, from your first query to the design of a whole data system.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 44 lessons in 3 levels, 4 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs Python up to lesson 1.8. The page of each level says what it needs |
| Tools used | SQLite, NumPy, pandas, Polars, DuckDB, PyArrow, PySpark, Matplotlib |
| Code | [code/](code/) |

A data engineer takes data from the place where it is made to the place where people use it, and makes sure that it is right, on time and safe. This course follows the way that work grows: first you build a small pipeline, then you run the pipelines of a team, then you decide what should be built.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | write a small Python program | join, group and clean data, and load a day twice without harm | model, load, test and release pipelines |
| You learn to | get data, clean it, and deliver a daily report | run the pipelines that a team depends on | design, defend, repair and set standards |
| Lessons | 3.1 to 3.17 | 3.18 to 3.34 | 3.35 to 3.44 |
| Time | about 30 hours and 3 days of projects | about 34 hours and a 2-day project | about 20 hours and a project of 4 to 6 days |
| At the end | two projects: a report and a daily pipeline | a pipeline that survives two weeks of faults | a design, two data paths and an incident |

**Not sure?** The page of each level begins with a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** Beginner alone is not enough for most jobs with the title "Data Engineer". We read 105 adverts for data and analytics engineers on 24 December 2026. 37 had no word such as Senior or Staff in the title. 29 of those gave a number of years, and the middle value was 3. Each page says what its level makes you ready for, and what it does not.

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer.
4. Run the scripts yourself. A lesson gives the command and says how to read the result.
5. Build the project at the end of the level before you go on. Put it in a repository of your own.

<a id="setup"></a>
### Set up once

Course 1 starts scripts with `uv run`. Here we write `python`, so make one environment for the whole course. In a terminal, go to the folder `03-data-engineering/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python code/job_lab.py
```

Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. Lessons 3.1 to 3.7 need nothing else. Before lesson 3.8, add the packages for the rest of Beginner:

```bash
uv pip install pandas pyarrow matplotlib pytest
```

Later lessons name what else they need. What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 3.1 [The Job: From Source to Report](beginner/01-the-job.md)
- 3.2 [Tables, Keys and First Queries](beginner/02-tables-and-first-queries.md)
- 3.3 [Joins That Do Not Lie](beginner/03-joins.md)
- 3.4 [Groups, Conditions and Queries in Steps](beginner/04-groups-and-ctes.md)
- 3.5 [Window Functions](beginner/05-window-functions.md)
- 3.6 [Changing Data Safely](beginner/06-writing-and-transactions.md)
- 3.7 [Designing Tables](beginner/07-schema-design.md)
- 3.8 [DataFrames: Labels, Selection and Copies](beginner/08-dataframes.md)
- 3.9 [Look First, Then Clean](beginner/09-look-then-clean.md)
- 3.10 [Group, Merge and Reshape](beginner/10-group-merge-reshape.md)
- 3.11 [Dates and Time Series](beginner/11-dates-and-time-series.md)
- 3.12 **[Project 1: From Messy Export to a Report You Can Defend](beginner/12-project-sales-report.md)**
- 3.13 [Getting Data from Files and APIs](beginner/13-files-and-apis.md)
- 3.14 [Where Data Lives: Files, Databases, Warehouses and Lakes](beginner/14-where-data-lives.md)
- 3.15 [Your First Pipeline](beginner/15-first-pipeline.md)
- 3.16 [Run It Every Day](beginner/16-run-it-every-day.md)
- 3.17 **[Project 2: A Small Daily Pipeline](beginner/17-project-small-daily-pipeline.md)**

### [Intermediate](intermediate/README.md)

- 3.18 [Star Schemas](intermediate/18-star-schemas.md)
- 3.19 [Keeping History](intermediate/19-history-and-as-of.md)
- 3.20 [SQL Models You Can Test](intermediate/20-sql-models-and-tests.md)
- 3.21 [Crashes and Two People at Once](intermediate/21-write-ahead-log-and-isolation.md)
- 3.22 [Loading Only What Changed](intermediate/22-incremental-loading-and-cdc.md)
- 3.23 [Pipelines That Can Run Again](intermediate/23-orchestration-and-backfills.md)
- 3.24 [Data Checks and Contracts](intermediate/24-data-quality-and-contracts.md)
- 3.25 [Indexes: Inside a B-tree](intermediate/25-b-tree-indexes.md)
- 3.26 [How a Query Runs: Plans and Joins](intermediate/26-query-plans-and-joins.md)
- 3.27 [Making It Fast Enough](intermediate/27-fast-enough.md)
- 3.28 [Inside a Column File](intermediate/28-column-files.md)
- 3.29 [Warehouses and Clusters: Moving Less Data](intermediate/29-warehouses-and-clusters.md)
- 3.30 [Spark in Practice](intermediate/30-spark-in-practice.md)
- 3.31 [Table Formats: Files That Act Like a Table](intermediate/31-table-formats.md)
- 3.32 [Who May See It, and Getting It Back](intermediate/32-access-and-backups.md)
- 3.33 [Shipping a Pipeline](intermediate/33-shipping-a-pipeline.md)
- 3.34 **[Project 3: A Daily Pipeline That Survives Failure](intermediate/34-project-daily-pipeline.md)**

### [Advanced](advanced/README.md)

- 3.35 [From a Vague Request to a Data Design](advanced/35-from-request-to-data-design.md)
- 3.36 [Copies of Data, and Which Database to Choose](advanced/36-copies-and-choosing-a-database.md)
- 3.37 [The Log: Kafka from the Inside](advanced/37-the-log.md)
- 3.38 [Windows, Late Events and State](advanced/38-windows-and-late-events.md)
- 3.39 [Cost and Speed at Scale](advanced/39-cost-and-speed-at-scale.md)
- 3.40 [When Data Breaks: Promises, Alarms and Incidents](advanced/40-when-data-breaks.md)
- 3.41 [Ownership, Lineage and Privacy Across Teams](advanced/41-ownership-lineage-privacy.md)
- 3.42 [Data for Models and AI Agents](advanced/42-data-for-models-and-agents.md)
- 3.43 [Standards, Reviews and Self-Service](advanced/43-standards-reviews-self-service.md)
- 3.44 **[Final Project: One Business, Two Speeds](advanced/44-final-project.md)**
