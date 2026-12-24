<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Python and Software Engineering cover">
</p>

<h1 align="center">1. Python and Software Engineering: Intermediate</h1>

<p align="center">A program that others can install, call and trust: checks, settings, algorithms, APIs and a database.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [1.22 Checks That Run by Themselves](22-automatic-checks.md) |
| Size | 13 lessons, 2 of them projects. About 32 hours for the lessons and 4 to 5 days for the projects |
| Before you start | The [Beginner](../beginner/README.md) level, or small Python programs of your own with git and tests. Before lesson 1.32 also some SQL, see below |
| Tools used | ruff, ty, pre-commit, GitHub Actions, httpx, FastAPI, Pydantic, SQLite |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You write Python programs with functions, files and a few tests, and you use git. So far you are the only one who runs them. Now other people and other programs will.

**Start here if you can** write a command that reads a file and refuses bad lines, test it with pytest, put it on a branch, and solve a merge conflict.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md).

**You need a little more before this lesson:**

| Before lesson | Do this first |
| --- | --- |
| 1.32 | Four lessons on SQL from course 3, about 8 hours: [3.2 Tables, Keys and First Queries](../../03-data-engineering/beginner/02-tables-and-first-queries.md), [3.3 Joins That Do Not Lie](../../03-data-engineering/beginner/03-joins.md), [3.4 Groups, Conditions and Queries in Steps](../../03-data-engineering/beginner/04-groups-and-ctes.md) and [3.6 Changing Data Safely](../../03-data-engineering/beginner/06-writing-and-transactions.md). Skip them if you know joins, GROUP BY and transactions |

<a id="lessons"></a>
## Lessons

- 1.22 [Checks That Run by Themselves](22-automatic-checks.md): a machine that checks every change. *2 h*
- 1.23 [Settings, Secrets and Logs](23-settings-secrets-logs.md): refuse bad settings, keep keys secret, leave useful notes. *2 h*
- 1.24 **[Project 3: Spendlog, the Package](24-project-spendlog-package.md)**: the script becomes a package, and its behaviour stays the same. *1 day*
- 1.25 [How Work Grows: Big-O and Hash Tables](25-big-o-and-hash-tables.md): count steps, and see why a dict is fast. *3 h*
- 1.26 [Searching, Stacks, Heaps and Graphs](26-search-stacks-heaps-graphs.md): halving, queues, heaps, shortest paths. *4 h*
- 1.27 [Linked Lists, Trees and Dynamic Programming](27-linked-lists-trees-and-dynamic-programming.md): more structures and tables of answers. Mostly for interviews; you may skip it. *4 h*
- 1.28 [How a Request Travels](28-how-a-request-travels.md): from a name to an answer, one stage at a time. *2.5 h*
- 1.29 [Calling an API that Fails](29-calling-an-api.md): time limits, retries, and a write that is safe to repeat. *2.5 h*
- 1.30 [A Web API with FastAPI](30-fastapi-and-validation.md): your own API, which says no with a clear reason. *3 h*
- 1.31 [Protecting a Service](31-protecting-a-service.md): keys, rights, limits, and errors that give nothing away. *3 h*
- 1.32 [A Service with a Database](32-a-service-with-a-database.md): two writes that happen together or not at all, and tables that change. *3 h*
- 1.33 [Async and Streaming](33-async-and-streaming.md): what a server does while it waits, and answers in pieces. *3 h*
- 1.34 **[Project 4: Spendlog, the Service](34-final-project-spendlog-service.md)**: an API around your package, first with a file, then with a database. *3 to 4 days*

**The way through.** First you make a program safe for others (1.22 to 1.24). Then you learn to see how work grows (1.25 to 1.27). Then your program goes on a network (1.28 to 1.34).

You may go from 1.24 straight to 1.28 and read 1.25 and 1.26 later. For an interview, read them first. Lesson 1.27 is useful for interviews and for few other things.

<a id="spendlog"></a>
## Spendlog in one page

All lessons use one small program. It adds up what people spend. Many sums are done by hand on these eight purchases. Money is in whole cents.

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

In the file, a line looks like this: `2026-03-08,food,21.30,"bread, milk"`. `parse_amount` turns "21.30" into 2130 without a `float`, and refuses "1.234", "-1" and "0". `parse_line` makes an `Entry(day, category, cents, note)` or raises `BadLine`. The command prints one total for each category, the largest first. If a line is bad, it prints no totals at all, only the file, the line number and the reason. You find it in [`code/project_script/`](../code/project_script/), and lesson [1.9](../beginner/09-project-spendlog-script.md) explains each part.

**Five words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| generator | a function with `yield` that hands out one item at a time | [1.8](../beginner/08-files-and-iterators.md) |
| dataclass | a class for a record: you name the fields, Python writes the rest | [1.10](../beginner/10-classes-and-types.md) |
| pull request | a branch that asks to be checked and merged | [1.17](../beginner/17-github-and-pull-requests.md) |
| lockfile | the exact version of every package that a project uses | [1.18](../beginner/18-packages-and-environments.md) |
| fixture | a function that prepares something for a test | [1.19](../beginner/19-tests.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. Why is <code>int(float("19.99") * 100)</code> not 1999?</summary>

The float is a little below 19.99, and `int` cuts. You get 1998. Gap: lesson [1.2](../beginner/02-names-and-objects.md).
</details>

<details>
<summary>2. A function raises <code>ValueError</code> deep inside. Which <code>except</code> catches it?</summary>

The nearest one that fits, on the way back through the functions that were called. If there is none, the program stops. Gap: lesson [1.7](../beginner/07-errors-and-debugging.md).
</details>

<details>
<summary>3. A function has a <code>yield</code> in it. You call it and nothing is printed. Why?</summary>

Calling it only makes a generator. The work begins when somebody asks for the first item. Gap: lesson [1.8](../beginner/08-files-and-iterators.md).
</details>

<details>
<summary>4. Does Python stop if you pass a text to a parameter with the hint <code>int</code>?</summary>

No. Hints are for people and for a checker such as `ty`. The running program does not read them. Gap: lesson [1.10](../beginner/10-classes-and-types.md).
</details>

<details>
<summary>5. What does <code>set -euo pipefail</code> at the top of a script change?</summary>

The script stops at the first command that fails, at a variable that is not set, and when any part of a pipe fails. Gap: lesson [1.13](../beginner/13-the-shell.md).
</details>

<details>
<summary>6. You changed line 3 and your colleague changed line 3 in another way. What does git do, and what do you do?</summary>

Git stops with a conflict. You find out what each of you wanted, write the version that serves both, and run the tests. Gap: lesson [1.15](../beginner/15-branches-and-merges.md).
</details>

<details>
<summary>7. A wrong commit is already on the shared <code>main</code>. <code>reset</code> or <code>revert</code>?</summary>

`git revert`. It adds a new commit that takes the change back, and nobody's history breaks. Gap: lesson [1.16](../beginner/16-undo-in-git.md).
</details>

<details>
<summary>8. What is the difference between <code>pyproject.toml</code> and <code>uv.lock</code>?</summary>

The first says which versions you can accept. The second says which ones you use. Commit both. Gap: lesson [1.18](../beginner/18-packages-and-environments.md).
</details>

<details>
<summary>9. How do you test a function that sends a mail, without sending one?</summary>

Pass in the function that sends. In the test, pass one that adds the message to a list. Gap: lesson [1.19](../beginner/19-tests.md).
</details>

<details>
<summary>10. You get a program that you have never seen, and a report about a wrong number. What do you do first?</summary>

Run it and see the wrong number yourself. Then follow one value through the program. Gap: lesson [1.20](../beginner/20-reading-code-you-did-not-write.md).
</details>

## What you can do at the end

- let a machine check layout, types and tests on every change
- load settings from several places, keep keys out of the code, and write a log that helps a stranger
- say how the work of a program grows, and choose a dict, a heap or a sorted list for a reason
- say at which stage a request failed, and write a client that tries again without doing harm
- build an API that refuses bad data and strangers, and test it without a network
- keep data in a database so that a crash leaves nothing half done
- choose between threads, `async` and another process
- hand over a service with tests and an honest list of its limits

You will have two projects to show: a package with checks, and a web service with a client and a database. In the adverts we looked at, APIs, tests, databases, automatic checks and code review all come up often. Your two projects show each of them.

## What this level does not make you ready for

- **Running it for the world.** Containers and a cloud come up often in adverts for software engineers, and this course does not teach them. You find them in course [9](../../09-cloud-kubernetes/README.md).
- **One particular stack.** Many teams use another language or another framework. The ideas carry over. The first weeks are still work.
- **Senior roles.** There the request is vague and the code is old. That is [Advanced](../advanced/README.md), and it also takes years of real work.
- **Years that an advert asks for.** 85 of the 120 adverts without a level in the title gave a number, and the middle value was 3 (a fixed sample, 24 December 2026). Projects help you to get an interview. They do not count as years.
