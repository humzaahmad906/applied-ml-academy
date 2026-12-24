<p align="center">
  <img width="100%" src="images/banner.svg" alt="Python and Software Engineering cover">
</p>

<h1 align="center">1. Python and Software Engineering</h1>

<p align="center">Three levels, from your very first program to taking over a service that other people use.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels). Never written a program? [Lesson 1.1](beginner/01-your-first-program.md) |
| Size | 40 lessons in 3 levels, 5 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Nothing. Beginner starts from zero. The page of each level says what it needs |
| Tools used | Python, uv, git, bash, pytest, NumPy, httpx, FastAPI, Pydantic, SQLite |
| Code | [code/](code/) |

A software engineer writes programs that other people use, and keeps them right while they change. In the first job you make small, clear changes to code that others wrote, with tests, and somebody checks your work. Later a whole part of a product is yours: a service, its data, and what it does at night. At senior level the request is vague, the code is old, and you decide what to build, in which order, and how to go back. Above that you set the direction for several teams. That last step is the subject of course [11](../11-system-design/README.md).

This course follows that path with one small program, Spendlog, which adds up what people spend.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | use a computer. You need no experience | write a small program with functions, tests and git | run a small service with a database |
| You learn to | write programs, use git, test, and change code that others wrote | make a program that others can install, call and trust | design a change, make it safely, make it fast, and find out why it broke |
| Lessons | 1.1 to 1.21 | 1.22 to 1.34 | 1.35 to 1.40 |
| Time | about 44 hours and about 2 days of projects | about 32 hours and 4 to 5 days of projects | about 14 hours and a project of 4 to 6 days |
| At the end | two projects: your own program, and a change in somebody else's | two projects: a package and a web service | you take over a service with 200 users |

**Not sure?** The pages of Intermediate and Advanced have a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** Beginner alone is rarely enough. On 24 December 2026 we looked at a fixed sample of public adverts for software engineers. 120 had no word such as Junior, Senior or Staff in the title. 85 of those gave a number of years, and the middle value was 3. Adverts for juniors are few: we found 22. Each page says what its level makes you ready for, and what it does not.

<a id="other-courses"></a>
### Which part do the other courses need?

This is the first course of the series, so the others build on its Beginner level.

| You go on to | You need from here |
| --- | --- |
| anything in this series | lessons 1.1 to 1.8. Project 1 (lesson 1.9) shows you whether you have it |
| maths, data, machine learning or language models: courses [2](../02-maths-for-ml/README.md) to [7](../07-llm-applications/README.md) | also lessons 1.10, 1.11 and 1.12 |
| work that runs for other people: courses [3](../03-data-engineering/README.md) and [7](../07-llm-applications/README.md) to [10](../10-mlops/README.md) | also lessons 1.13, 1.14, 1.18 and 1.19 |

Three lessons of Intermediate need nothing but Beginner, and other courses ask for them early: [1.23](intermediate/23-settings-secrets-logs.md) on settings and logs, [1.28](intermediate/28-how-a-request-travels.md) on requests, and [1.29](intermediate/29-calling-an-api.md) on calling an API. Read them when a page asks for them.

If you only want to write software, read only the first two sections of lesson 1.11, on measuring, and skip lesson 1.12. Nothing later in this course needs the rest.

## How to take the course

1. If you have never written a program, begin with lesson 1.1. Otherwise take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer.
4. Run the scripts yourself. A lesson gives the command and says how to read the result. Then do the exercises.
5. Build the projects. Put them in repositories of your own.

<a id="setup"></a>
### Set up once

**Get the files.** On the front page of this repository press **Code**, then **Download ZIP**, and unpack the file. If you know git, clone the repository.

**Install one program.** All scripts of this course start with `uv run`. Lesson [1.1](beginner/01-your-first-program.md) shows step by step how to install `uv` and how to open a terminal. If you begin with that lesson, stop here and read it first.

**Work in one folder.** All commands in the lessons run from the folder `01-python-software-engineering/`. Go there with `cd` and try the first script:

```bash
uv run code/first_program.py
```

Up to lesson 1.10 you install nothing else yourself.

**The packages.** From lesson 1.11 on, some scripts need packages. A lesson names them in the command, for example `uv run --with numpy code/numpy_speed_lab.py arrays`, and `uv` fetches them. If you want to have them all in place, for example because you will work without a network, make one environment for the whole course:

```bash
uv venv
uv pip install numpy pytest pytest-cov httpx "fastapi[standard]" pydantic-settings
```

`uv run` finds this environment by itself, because it lies in the folder `.venv`. What an environment is: lesson [1.18](beginner/18-packages-and-environments.md). A few folders are projects with their own list of packages. There the lesson tells you to `cd` first.

**Your system.** The lessons are written for macOS and Linux. On Windows, PowerShell is enough up to lesson 1.12. From lesson [1.13](beginner/13-the-shell.md) on you need a real Linux inside Windows (WSL), and that lesson says how to install it. Then unpack the files of the course again inside it.

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 1.1 [Your First Program](beginner/01-your-first-program.md)
- 1.2 [Names, Objects and Numbers](beginner/02-names-and-objects.md)
- 1.3 [Text](beginner/03-text.md)
- 1.4 [Decisions and Loops](beginner/04-decisions-and-loops.md)
- 1.5 [Lists, Dicts and Sets](beginner/05-collections.md)
- 1.6 [Functions and Modules](beginner/06-functions-and-modules.md)
- 1.7 [Errors and Debugging](beginner/07-errors-and-debugging.md)
- 1.8 [Files, One Line at a Time](beginner/08-files-and-iterators.md)
- 1.9 **[Project 1: Spendlog, the Script](beginner/09-project-spendlog-script.md)**
- 1.10 [Classes, Dataclasses and Type Hints](beginner/10-classes-and-types.md)
- 1.11 [NumPy Arrays and Speed](beginner/11-numpy-arrays.md)
- 1.12 [Broadcasting](beginner/12-broadcasting.md)
- 1.13 [The Shell](beginner/13-the-shell.md)
- 1.14 [What a Commit Stores](beginner/14-what-a-commit-stores.md)
- 1.15 [Branches, Merges and Rebase](beginner/15-branches-and-merges.md)
- 1.16 [Undo in Git](beginner/16-undo-in-git.md)
- 1.17 [GitHub, SSH Keys and Pull Requests](beginner/17-github-and-pull-requests.md)
- 1.18 [Packages and Environments](beginner/18-packages-and-environments.md)
- 1.19 [Tests](beginner/19-tests.md)
- 1.20 [Reading Code You Did Not Write](beginner/20-reading-code-you-did-not-write.md)
- 1.21 **[Project 2: Your First Change in Somebody Else's Code](beginner/21-project-first-change.md)**

### [Intermediate](intermediate/README.md)

- 1.22 [Checks That Run by Themselves](intermediate/22-automatic-checks.md)
- 1.23 [Settings, Secrets and Logs](intermediate/23-settings-secrets-logs.md)
- 1.24 **[Project 3: Spendlog, the Package](intermediate/24-project-spendlog-package.md)**
- 1.25 [How Work Grows: Big-O and Hash Tables](intermediate/25-big-o-and-hash-tables.md)
- 1.26 [Searching, Stacks, Heaps and Graphs](intermediate/26-search-stacks-heaps-graphs.md)
- 1.27 [Linked Lists, Trees and Dynamic Programming](intermediate/27-linked-lists-trees-and-dynamic-programming.md)
- 1.28 [How a Request Travels](intermediate/28-how-a-request-travels.md)
- 1.29 [Calling an API that Fails](intermediate/29-calling-an-api.md)
- 1.30 [A Web API with FastAPI](intermediate/30-fastapi-and-validation.md)
- 1.31 [Protecting a Service](intermediate/31-protecting-a-service.md)
- 1.32 [A Service with a Database](intermediate/32-a-service-with-a-database.md)
- 1.33 [Async and Streaming](intermediate/33-async-and-streaming.md)
- 1.34 **[Project 4: Spendlog, the Service](intermediate/34-final-project-spendlog-service.md)**

### [Advanced](advanced/README.md)

- 1.35 [Design Before Code: Where the Lines Go](advanced/35-design-before-code.md)
- 1.36 [An API That Grows](advanced/36-an-api-that-grows.md)
- 1.37 [Changing Old Code Safely](advanced/37-changing-old-code.md)
- 1.38 [Making a Slow Service Fast](advanced/38-making-a-slow-service-fast.md)
- 1.39 [When the Service Breaks: Find the Fault](advanced/39-when-the-service-breaks.md)
- 1.40 **[Final Project: Take Over Spendlog](advanced/40-final-project-take-over-spendlog.md)**
