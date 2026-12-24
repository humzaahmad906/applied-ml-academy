<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Python and Software Engineering cover">
</p>

<h1 align="center">1. Python and Software Engineering: Advanced</h1>

<p align="center">Design, change, speed up, repair: the work on a service that other people already use.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [1.35 Design Before Code: Where the Lines Go](35-design-before-code.md) |
| Size | 6 lessons, 1 of them a project. About 14 hours for the lessons and 4 to 6 days for the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you look after a service |
| Tools used | Python 3.12 or newer, SQLite, FastAPI, pytest, git |
| Install | [Set up once](../README.md#setup) |
| After this | Course [11, System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You build and run services at work, or you finished Intermediate. Now people bring you wishes and complaints, not tasks. The code is older than your time in the team, and others depend on what you change.

**Start here if you can** build a small API with a database, make a write safe to repeat, read a log, and say what a transaction protects.

You do not have to read the lessons in a row. Each one is about one kind of work. The final project needs all of them.

<a id="lessons"></a>
## Lessons

- 1.35 [Design Before Code: Where the Lines Go](35-design-before-code.md): from a vague wish to one page, and which file knows what. *2.5 h*
- 1.36 [An API That Grows](36-an-api-that-grows.md): change an API while old clients still use it. *3 h*
- 1.37 [Changing Old Code Safely](37-changing-old-code.md): tests for code without tests, small steps, old and new side by side. *2.5 h*
- 1.38 [Making a Slow Service Fast](38-making-a-slow-service-fast.md): measure, find the largest part, ask for less, and stop. *3 h*
- 1.39 [When the Service Breaks: Find the Fault](39-when-the-service-breaks.md): how large, since when, what changed, and halving the search. *2.5 h*
- 1.40 **[Final Project: Take Over Spendlog](40-final-project-take-over-spendlog.md)**: a service in use, a move that is half done, a bad day, a review. *4 to 6 days*

<a id="spendlog"></a>
## Spendlog in one page

All lessons use one small service. It stores what people spend and adds it up. Many sums are done by hand on these eight purchases. Money is in whole cents.

| Line | Day in March 2026 | Category | Cents | Note |
| --- | --- | --- | --- | --- |
| 1 | 1 | food | 1250 | groceries |
| 2 | 2 | transport | 300 | bus |
| 3 | 2 | food | 480 | lunch |
| 4 | 5 | home | 6400 | electricity |
| 5 | 8 | food | 2130 | bread, milk |
| 6 | 9 | transport | 300 | bus |
| 7 | 14 | fun | 1500 | cinema |
| 8 | 20 | food | 640 | lunch |

Food 4500, transport 600, home 6400, fun 1500, together 13000.

**The service** is in [`code/project_service/`](../code/project_service/). Read it before you start. It takes about half an hour.

| Module | What it does |
| --- | --- |
| `core.py` | the rules: `Entry`, `parse_amount`, `totals`, limits, pages. It imports nothing from the other modules |
| `store.py`, `db_store.py` | keep the entries, in a file or in SQLite. Both have `open`, `snapshot`, `add` and `export` |
| `service.py` | the routes `GET /health`, `/entries`, `/totals`, `/export` and `POST /entries` |
| `client.py`, `cli.py`, `settings.py` | a client that tries again, the command, and the settings |

A `POST` needs a key in the header `X-API-Key`. With an `Idempotency-Key`, the same request sent twice stores one entry. The database has two tables, `entry` and `request_key`.

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. A client gets no answer to its <code>POST</code>. Was the entry stored?</summary>

It cannot know. It sends the same request again with the same idempotency key, and the server recognises the repeat. Gap: lesson [1.29](../intermediate/29-calling-an-api.md).
</details>

<details>
<summary>2. The entry and its key are written one after the other. The process stops in between. What goes wrong?</summary>

If the entry went first, the repeat stores it twice. If the key went first, the purchase is lost. Write both in one transaction. Gap: lesson [1.32](../intermediate/32-a-service-with-a-database.md).
</details>

<details>
<summary>3. A lock in memory protects your file. You start a second process. What now?</summary>

Each process has its own lock, so they protect nothing from each other. Gap: lesson [1.34](../intermediate/34-final-project-spendlog-service.md).
</details>

<details>
<summary>4. When does a service answer 401, when 403, and when 422?</summary>

401: I do not know who you are. 403: I know you, and you may not. 422: the data in your request is not valid. Gap: lessons [1.30](../intermediate/30-fastapi-and-validation.md) and [1.31](../intermediate/31-protecting-a-service.md).
</details>

<details>
<summary>5. An <code>async</code> route calls <code>time.sleep(2)</code>. Who waits?</summary>

Everybody. The event loop stands still for two seconds. Gap: lesson [1.33](../intermediate/33-async-and-streaming.md).
</details>

<details>
<summary>6. What must never be in a log line?</summary>

Keys, passwords, and private text such as the note of a purchase. Gap: lesson [1.23](../intermediate/23-settings-secrets-logs.md).
</details>

<details>
<summary>7. You want to restructure a program without tests. What is the first step?</summary>

Write tests from the outside that fix what it does today, right or wrong. Gap: lesson [1.24](../intermediate/24-project-spendlog-package.md).
</details>

<details>
<summary>8. A program spends 8 of 10 seconds in one function. You make that function four times faster. What is the new time?</summary>

8 / 4 + 2 = 4 seconds. Gap: lesson [1.11](../beginner/11-numpy-arrays.md), the part "What can a fix gain?".
</details>

<details>
<summary>9. How many steps does it take to find one item among a million sorted ones by halving?</summary>

About 20, because 2 to the power of 20 is a little more than a million. Gap: lesson [1.26](../intermediate/26-search-stacks-heaps-graphs.md).
</details>

<details>
<summary>10. The totals of four categories are read with one query for the list and one for each category. What is wrong with that?</summary>

It is 5 queries, and with 200 categories 201. One query with `GROUP BY` does it. Gap: lesson [1.32](../intermediate/32-a-service-with-a-database.md).
</details>

If you miss one or two, read the lessons that are named. If you miss four or more, take [Intermediate](../intermediate/README.md) first. It is faster than reading Advanced twice.

## What you can do at the end

- turn a vague wish into one page with options, numbers and small steps
- decide which module knows what, and keep the arrows pointing one way
- change an API while old clients go on using it, and end an old version politely
- change code that has no tests, and prove that old and new agree
- find out where the time goes, fix the largest part, and stop when the target is met
- lead the first hour of a fault: how large, since when, stop it, find it
- review a change or a design, with the most harmful point first
- defend a decision with your own numbers, and say what would change your mind

The final project asks for all of this at once. You get the situation, not the steps.

## What this level does not make you

- **Senior by itself.** We looked at a fixed sample of 120 senior adverts on 24 December 2026. 88 gave a number of years, and the middle value was 5. These lessons give you the decisions to practise. The years give you the judgement.
- **A designer of large systems.** Here there is one service and one database. Queues between services, several copies and whole platforms are the subject of course [11](../../11-system-design/README.md).
- **The person who runs the machines.** Containers, clouds and alarms are in courses [9](../../09-cloud-kubernetes/README.md) and [10](../../10-mlops/README.md).
- **A leader of people.** Senior and staff adverts often ask you to help others grow. The reviews here are a start. Lesson [11.31](../../11-system-design/advanced/31-influence.md) goes on from there.
