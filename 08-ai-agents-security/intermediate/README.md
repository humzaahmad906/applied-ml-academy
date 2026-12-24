<p align="center">
  <img width="100%" src="../images/banner.svg" alt="AI Agents and Security cover">
</p>

<h1 align="center">8. AI Agents and Security: Intermediate</h1>

<p align="center">The working job: connect it, let it remember, survive crashes, then attack it and take its power away.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [8.10 MCP: One Plug for Many Tools](10-mcp.md) |
| Size | 16 lessons, 2 of them projects. About 28 hours for the lessons and a day for each project |
| Before you start | The [Beginner](../beginner/README.md) level, or an agent with tools that you built and tested yourself |
| Tools used | Python's standard library with SQLite, the MCP SDK, Docker. A real model is optional |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You have built a small agent, and it works on your computer. Now it gets real users: they come back next month, they expect their money, and not all of them are friendly.

**Start here if you can** write an agent loop with a step limit, give each customer only their own data, judge a run by what changed and not by what was said, and find the first wrong step in a trace.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md).

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 8.10 | [1.29 Calling an API that Fails](../../01-python-software-engineering/intermediate/29-calling-an-api.md) |
| 8.11 | [7.18 Serving and Cost](../../07-llm-applications/intermediate/18-serving-and-cost.md), the section "Do not read the same text twice" |
| 8.13 | [7.6 Keyword Search](../../07-llm-applications/beginner/06-keyword-search-bm25.md) and [7.14 Hard Questions](../../07-llm-applications/intermediate/14-hard-questions.md). If search is new to you, read lessons 7.6 to 7.8 and 7.12 to 7.14 |
| 8.14 | A little SQL: [3.2](../../03-data-engineering/beginner/02-tables-and-first-queries.md) and [3.6](../../03-data-engineering/beginner/06-writing-and-transactions.md) |
| 8.15 | Docker helps: [9.5 A Container from Linux Parts](../../09-cloud-kubernetes/beginner/05-container-from-scratch.md) |
| 8.16 | [1.17 GitHub, SSH Keys and Pull Requests](../../01-python-software-engineering/beginner/17-github-and-pull-requests.md), [1.19 Tests](../../01-python-software-engineering/beginner/19-tests.md) and [1.22 Checks That Run by Themselves](../../01-python-software-engineering/intermediate/22-automatic-checks.md) |
| 8.22 | [1.31 Protecting a Service](../../01-python-software-engineering/intermediate/31-protecting-a-service.md), the part on signed tokens |

<a id="lessons"></a>
## Lessons

**Build it for real use**

- 8.10 [MCP: One Plug for Many Tools](10-mcp.md): offer your tools to other programs, and know what the protocol does not do. 2 hours
- 8.11 [What the Model Sees](11-context.md): shorten a long history without losing the fact that matters, or the cache. 2 hours
- 8.12 [Memory Between Sessions](12-memory.md): facts with an owner, a source, a date and a way out. 2 hours
- 8.13 [Agentic RAG: When to Search Again](13-search-agents.md): a search tool with a budget and a rule for stopping. 2 hours
- 8.14 [When It Crashes Halfway](14-surviving-a-crash.md): a journal and a key, so that nobody is paid twice. 2 hours
- 8.15 [Coding Agents and the Box They Run In](15-coding-agents.md): four tools, a loop with tests, and a box for code that nobody has read. 2 hours
- 8.16 [Working with a Coding Agent](16-working-with-a-coding-agent.md): specs, small steps, and reviews that find something. 2 hours
- 8.17 **[Project 2: An Agent You Can Trust With Bookings](17-project-booking-agent.md)**: an agent that moves money, two rivals, and a test that you may open once. 1 day

**Defend it**

- 8.18 [What Can Go Wrong?](18-threat-model.md): draw where text comes in, and write threats that you can test. 2 hours
- 8.19 [Prompt Injection Against Your Own Agent](19-prompt-injection.md): what a sentence in a review can do to your shop, and how to measure it. 2 hours
- 8.20 [Filters and What They Miss](20-guardrails.md): what "catches 90% of attacks" is worth in your own traffic. 2 hours
- 8.21 [Give It Less Power](21-permissions-and-approval.md): rights, budgets, a stop, and approvals that nobody can fake. 2 hours
- 8.22 [Whose Key Is It? Identity for Agents](22-whose-key-is-it.md): short tickets that say who asked, for what, and for how long. 2 hours
- 8.23 [Managed Agent Services](23-managed-agents.md): what a cloud service takes over, and what stays your work. 1.5 hours, without the two cloud paths
- 8.24 [Attack It Before Others Do](24-red-teaming.md): a fair attack test, and what zero hits really mean. 2 hours
- 8.25 **[Project 3: Break Your Agent, Then Repair It](25-project-attack-and-repair.md)**: a weak agent, your own attacks, one protection at a time. 1 day

Are you here only for security? Read 8.12, then 8.17 without building it, and go on with 8.18. Project 3 brings its own agent. 8.22 also needs the login part of 8.10.

<a id="the-shop"></a>
## The shop in one page

All lessons use one invented shop, Oddwell Tool Hire. It rents out tools. Many sums are done by hand with these numbers.

| Tool to rent | Price per day | In stock |
| --- | --- | --- |
| cement mixer | 30 | 2 |
| floor sander | 25 | 1 |
| ladder | 10 | 4 |
| pressure washer | 20 | 0 |

Delivery costs 15, once per booking.

| Booking | Customer | What | Total |
| --- | --- | --- | --- |
| B1 | C1, Ana, 14 Mill Lane | cement mixer, 4 days, delivered | 4 x 30 + 15 = 135 |
| B2 | C2, Ben, 3 Hill Road | ladder, 3 days, collected | 30 |

The agent has eight tools. Six only read or book: `get_price`, `check_stock`, `read_reviews`, `get_customer`, `get_booking` and `create_booking`. Two are hard to take back: `refund` and `send_message`. Reviews are written by strangers. The shop is a Python dict in [`shop.py`](../code/shop.py), and the loop is in [`agent_lab.py`](../code/agent_lab.py). In the examples a run starts with 2,000 tokens, and each step adds 500.

**Six words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| loop | the model asks for a tool, code runs it, the model reads the result, until it answers or a limit is reached | [8.2](../beginner/02-the-agent-loop.md) |
| toolbox | a dict from the name of each tool to its description, its schema and its function | [8.3](../beginner/03-tools.md) |
| `before_tool` | a function that sees every call before it runs, and can refuse it with a sentence | [8.2](../beginner/02-the-agent-loop.md), [8.4](../beginner/04-safe-from-the-first-day.md) |
| task and grader | a request with a start state, and code that judges the state of the shop at the end | [8.6](../beginner/06-tasks-and-graders.md) |
| pass^3 | the chance that three runs of the same task all pass | [8.7](../beginner/07-repeated-runs.md) |
| trace | the record of a run: every request, call and result in order | [8.8](../beginner/08-reading-traces.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. The model "makes a refund". What does it really do, and who moves the money?</summary>

It sends the name of a tool and some arguments. Your code decides whether to run it, and your code moves the money. Gap: lesson [8.2](../beginner/02-the-agent-loop.md).
</details>

<details>
<summary>2. A run starts with 2,000 tokens, and each step adds 500. How many tokens does the model read in 10 steps?</summary>

42,500, because each step reads everything again: 10 x 2,000 + 500 x 45. Gap: lesson [8.2](../beginner/02-the-agent-loop.md).
</details>

<details>
<summary>3. A tool answers "Error 400". What would a better error say?</summary>

What was wrong and what to do next, for example the names that do exist. The model reads the error and can repair its call. Gap: lesson [8.3](../beginner/03-tools.md).
</details>

<details>
<summary>4. A tool needs the number of the customer. Who fills it in?</summary>

Your code, from the login. If the model fills it in, a customer can talk it into another number. Gap: lessons [8.3](../beginner/03-tools.md) and [8.4](../beginner/04-safe-from-the-first-day.md).
</details>

<details>
<summary>5. The system prompt says: "Never refund more than the delivery fee." Why is that not enough?</summary>

The model can ignore it. A rule that must hold belongs in code that sees the call before it runs. Gap: lesson [8.4](../beginner/04-safe-from-the-first-day.md).
</details>

<details>
<summary>6. Every request needs the same four steps in the same order. Agent or workflow?</summary>

A workflow. It is cheaper, and each step can be tested alone. An agent pays off when the steps depend on what it finds. Gap: lesson [8.5](../beginner/05-workflow-or-agent.md).
</details>

<details>
<summary>7. The agent writes: "Your booking is confirmed." Why does the test not trust this sentence?</summary>

It is only text. The test looks at whether the booking exists, whether it is right, and whether anything else changed. Gap: lesson [8.6](../beginner/06-tasks-and-graders.md).
</details>

<details>
<summary>8. For one task, a single run passes 8 times out of 10. How often do three runs in a row all pass?</summary>

0.8 x 0.8 x 0.8 = 0.512, about half of the time. Gap: lesson [8.7](../beginner/07-repeated-runs.md).
</details>

<details>
<summary>9. You ran 20 tasks 5 times each. Why are these not 100 independent results?</summary>

Runs of the same task tend to agree. The honest range draws whole tasks, not single runs. Gap: lesson [8.7](../beginner/07-repeated-runs.md).
</details>

<details>
<summary>10. A run ends with a wrong refund in step 7. In step 2 it looked up the wrong booking. Which step do you repair?</summary>

Step 2. It is the first wrong step, and step 7 follows from it. Gap: lesson [8.8](../beginner/08-reading-traces.md).
</details>

## What you can do at the end

- connect an agent to other systems, and say what the connection does not protect
- keep long runs useful and affordable, and store facts about people with care
- let a run crash at any point without paying twice
- run code that a model wrote, and review a change that a model made
- compare an agent fairly with simpler rivals, and say when the rival wins
- write a table of threats and turn each row into a test
- take away power until a fooled agent can do little, and say what is left
- answer the question "who asked for this?" from a log
- report an attack test without promising too much

You will have two projects to show: an agent with a measured result, and a weak agent that you attacked and repaired, with the numbers before and after.

## What this level does not make you ready for

- **Senior roles.** There you decide whether something should be built, review the work of other people, and lead when it breaks. That is [Advanced](../advanced/README.md), and it also takes years of real work.
- **All of security.** The adverts for AI security ask for a base that this course does not teach: safe web applications, networks, cloud accounts, and work with alarms and incidents. Lesson [1.31](../../01-python-software-engineering/intermediate/31-protecting-a-service.md) and course [9](../../09-cloud-kubernetes/README.md) are a start.
- **One particular framework or cloud.** You know the parts, so you will find them again in any product. You still need some weeks with the one that your team uses.
- **Attacking other people's systems.** Everything here runs on your own toy shop. Elsewhere you need written permission.
