<p align="center">
  <img width="100%" src="../images/banner.svg" alt="AI Agents and Security cover">
</p>

<h1 align="center">8. AI Agents and Security: Beginner</h1>

<p align="center">From an empty file to a small agent that cannot do much harm, and a test that shows how often it works.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [8.1 The Job: Build the Agent, Then Defend It](01-the-job.md) |
| Size | 9 lessons, 1 of them a project. About 15 hours for the lessons and 1 to 2 days for the project |
| Before you start | Python up to lesson [1.10](../../01-python-software-engineering/beginner/10-classes-and-types.md), and lessons [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md) and [7.3](../../07-llm-applications/beginner/03-reliable-output.md). Two later lessons need a little more, see below |
| Tools used | Python's standard library. A real model is optional |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You write small Python programs, and you know roughly what a language model does. You have never built an agent, or you have built one from a template and could not say why it worked.

**Start here if you can** write a function that takes another function as an argument, read a small class, work with dicts inside dicts, and explain why a model needs your documents to answer a question about your shop.

If you have already written an agent loop by hand and tested it with repeated runs, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 8.4 | [1.23 Settings, Secrets and Logs](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md) |
| 8.6 | [7.5 Build the Test First](../../07-llm-applications/beginner/05-build-the-test-first.md) and [1.19 Tests](../../01-python-software-engineering/beginner/19-tests.md) |

<a id="lessons"></a>
## Lessons

- 8.1 [The Job: Build the Agent, Then Defend It](01-the-job.md): one request, seen by the person who builds and the person who defends. 1 hour
- 8.2 [The Agent Loop](02-the-agent-loop.md): write the loop yourself, with every way it can stop, and see why long runs cost so much. 2 hours
- 8.3 [Tools a Model Can Use](03-tools.md): names, descriptions, schemas, and errors that a model can repair. 2 hours
- 8.4 [Safe from the First Day](04-safe-from-the-first-day.md): count the worst case, leave tools out, put rules into code. 1.5 hours
- 8.5 [Workflow, Plan or Agent?](05-workflow-or-agent.md): build one job in three ways, and argue for the simplest that works. 2 hours
- 8.6 [Build a Test for an Agent](06-tasks-and-graders.md): judge what changed in the shop, not what the agent says. 2 hours
- 8.7 [Once Is Not Enough: pass@k and pass^k](07-repeated-runs.md): what five runs can tell you, and how sure you may be. 2 hours
- 8.8 [Find the Step That Went Wrong](08-reading-traces.md): read failed runs, find the first wrong step, choose the next repair. 2 hours
- 8.9 **[Project 1: A Counter Assistant with Small Powers](09-project-counter-assistant.md)**: three tools, 16 tasks, a limit on the harm, a one-page report. 1 to 2 days

The times include the labs and some of the exercises. Take longer if you need it.

Parts marked **optional** go deeper. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 8.10 and higher lead to the next levels, and you can leave them for later.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 7 matter now. Questions 8 to 10 matter from the lesson that is named.

<details>
<summary>1. <code>bookings</code> is a dict of dicts. What does <code>[b["total"] for b in bookings.values() if b["delivery"]]</code> give?</summary>

A list with the totals of all bookings that were delivered. Gap: lesson [1.5](../../01-python-software-engineering/beginner/05-collections.md).
</details>

<details>
<summary>2. <code>args</code> is <code>{"item": "ladder", "days": 3}</code>. What does <code>quote(**args)</code> do?</summary>

It calls `quote(item="ladder", days=3)`. An agent loop calls every tool in this way. Gap: lesson [1.6](../../01-python-software-engineering/beginner/06-functions-and-modules.md).
</details>

<details>
<summary>3. A dict holds functions: <code>tools = {"price": get_price}</code>. How do you call the function for "ladder"?</summary>

Take it out first, `f = tools["price"]`, and then call `f("ladder")`. A function is a value like any other. Gap: lesson [1.6](../../01-python-software-engineering/beginner/06-functions-and-modules.md).
</details>

<details>
<summary>4. A function may fail. How do you go on, and still keep the reason?</summary>

Put the call into `try`, and catch the error with `except ValueError as err`. The text of `err` holds the reason. Gap: lesson [1.7](../../01-python-software-engineering/beginner/07-errors-and-debugging.md).
</details>

<details>
<summary>5. A class has <code>__init__</code> and stores <code>self.next = 0</code>. Two objects are made from it. Do they share the number?</summary>

No. Each object has its own. Gap: lesson [1.10](../../01-python-software-engineering/beginner/10-classes-and-types.md).
</details>

<details>
<summary>6. A model must say how many ladders are in stock today. Why does a better wording of the prompt not help?</summary>

The model cannot know the number. Your code has to give it, in the prompt or through a tool. Gap: lesson [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md).
</details>

<details>
<summary>7. A reply is valid JSON and fits your schema. Is it right?</summary>

It has the right shape. The values can still be wrong, so code has to check them against what you know. Gap: lesson [7.3](../../07-llm-applications/beginner/03-reliable-output.md).
</details>

<details>
<summary>8. (From 8.4.) Where does the key of a paid service belong, and where not?</summary>

In the environment or in a store for secrets. Not in the code, not in the repository, not in a prompt. Gap: lesson [1.23](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md).
</details>

<details>
<summary>9. (From 8.6.) Why do you write the test examples before you improve the prompt?</summary>

Without them you cannot tell whether a change helped. You would only remember the examples that you happened to try. Gap: lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).
</details>

<details>
<summary>10. (From 8.6.) 10 of 10 answers were right. Is the true rate 100%?</summary>

Nobody knows. With 10 examples, the Wilson range goes from about 72% to 100%. Gap: lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).
</details>

If you miss one or two, read the lessons that are named. If you miss most of 1 to 5, do course [1](../../01-python-software-engineering/README.md) up to lesson 1.10 first.

## What you can do at the end

- explain what the model decides in an agent, and what your code does
- write the loop and its tools without a framework
- say what your agent could do on its worst day, and make that number small
- argue for a form or a fixed workflow when it does the job as well
- test an agent with tasks that look at the result, several times each, with an honest range
- read a failed run and name the step that went wrong first

You will have one project to show: a small assistant with few powers, its test, and a report that also says what it cannot do.

## What this level does not make you ready for

- **A job with the title "Agent Engineer" or "AI Security Engineer".** We read 102 adverts for these jobs on 24 December 2026. Only two were for students or new graduates. 65 gave a number of years, and the middle value was 6.
- **Money and strangers.** Your assistant cannot pay, and it reads no text from strangers. Before an agent does either of these, take [Intermediate](../intermediate/README.md).
- **Security work.** You have good habits now. Threat models, tests with attacks and reviews come later.

It does help you to build a small tool for your own team, to judge a demo, and to take part when others plan an agent.
