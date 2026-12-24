<p align="center">
  <img width="100%" src="../images/banner.svg" alt="System Design to Principal cover">
</p>

<h1 align="center">11. System Design to Principal: Beginner</h1>

<p align="center">Your first design: from one vague sentence to two pages that somebody can check.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [11.1 From a Vague Request to a Design](01-from-request-to-design.md) |
| Size | 8 lessons, 1 of them a project. About 14 hours for the lessons and 1 to 2 days for the project |
| Before you start | Python up to lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md), and one small web API that you wrote or changed |
| Tools used | Pen and paper, plain Python. No packages |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You can write code that works, and somebody else has decided so far what to build and where it runs. Now you are asked: "How would you build this?"

You need no machine learning here. One lesson speaks of a model that sorts tickets, and it explains what you need to know.

**Start here if you can** write a function, read a file, call a web API from Python, and say what a web server does with a request.

If you have designed a service at work and can already say how many machines it needs and what happens when its database is slow, look at the check on the [Intermediate page](../intermediate/README.md#check).

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 11.2 | [1.28 How a Request Travels](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md) and [1.30 A Web API with FastAPI](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md) |
| 11.3 | [1.29 Calling an API that Fails](../../01-python-software-engineering/intermediate/29-calling-an-api.md). If you have never seen SQL, also [3.2 Tables, Keys and First Queries](../../03-data-engineering/beginner/02-tables-and-first-queries.md) |

<a id="lessons"></a>
## Lessons

- 11.1 [From a Vague Request to a Design](01-from-request-to-design.md). What happens after the output? The question that decides everything, and a design on one page. 2 hours
- 11.2 [The Parts of a System](02-parts-of-a-system.md). Machines, databases, queues, balancers: which part earns its place, and by which number. 2 hours
- 11.3 [What It Stores and What It Answers](03-data-and-calls.md). Tables, calls, and two people who book the same last place. 2 hours
- 11.4 [Sums on Paper](04-sums-on-paper.md). From users to machines, storage and money, and which guess to check first. 2 hours
- 11.5 [Why Busy Systems Get Slow](05-queues.md). Why 95% busy looks good in a report and terrible to a visitor. 2 hours
- 11.6 [Caches](06-caches.md). Store an answer once, and survive the day on which the store is empty. 2 hours
- 11.7 [When Parts Fail](07-when-parts-fail.md). Time limits, retries, second-best answers, and a plan for the bad day. 2 hours
- 11.8 **[Project 1: Design a Website for a Ferry Company](08-project-ferry.md)**. Quiet all year, and full of people in a storm. 1 to 2 days

Parts marked **optional** show where a formula comes from, or need machine learning. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 11.9 and higher lead to the next levels, and you can leave them for later.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 5 matter now. Questions 6 to 9 matter from the lesson that is named.

<details>
<summary>1. What does <code>for arrived, work in zip(arrivals, times)</code> do?</summary>

It walks through both lists together, one pair at a time. Gap: lesson [1.4](../../01-python-software-engineering/beginner/04-decisions-and-loops.md).
</details>

<details>
<summary>2. A file with settings is in JSON. How do you get a dict from it?</summary>

Open it and use `json.load`. Gap: lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md).
</details>

<details>
<summary>3. Why does a script end with <code>if __name__ == "__main__":</code>?</summary>

So that the code under it runs only when you start this file, and not when another file imports it. Gap: lesson [1.6](../../01-python-software-engineering/beginner/06-functions-and-modules.md).
</details>

<details>
<summary>4. An error message has ten lines. Where do you look first?</summary>

At the last line, which names the error, and then at the last line of your own code above it. Gap: lesson [1.7](../../01-python-software-engineering/beginner/07-errors-and-debugging.md).
</details>

<details>
<summary>5. Some work takes 20 ms, and 100 requests a second ask for it. How many seconds of work arrive each second?</summary>

100 x 0.020 = 2 seconds. One machine that does one thing at a time cannot do that. If you could follow this, your maths is enough. Lesson [11.4](04-sums-on-paper.md) takes it slowly.
</details>

<details>
<summary>6. (From 11.2.) You type an address into a browser. Name three things that happen before you see the page.</summary>

The name is turned into a number, a connection is made, the server receives a request and sends an answer. Gap: lesson [1.28](../../01-python-software-engineering/intermediate/28-how-a-request-travels.md).
</details>

<details>
<summary>7. (From 11.2.) A client sends a request without a field that your API needs. Who notices, and what does the client get?</summary>

The check of the input, before your own code runs. The client gets an error that says what is missing, 422 in FastAPI. Gap: lesson [1.30](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md).
</details>

<details>
<summary>8. (From 11.3.) You send a payment and the answer never comes. Did it happen?</summary>

You cannot know. The request may have been lost, or only the answer. So a second try must be safe. Gap: lesson [1.29](../../01-python-software-engineering/intermediate/29-calling-an-api.md).
</details>

<details>
<summary>9. (From 11.3.) What is a primary key?</summary>

One column, or several together, that point at exactly one row. Gap: lesson [3.2](../../03-data-engineering/beginner/02-tables-and-first-queries.md).
</details>

If you miss one or two of the first five, read the lessons that are named and come back. If you miss more, take the first half of course [1](../../01-python-software-engineering/README.md) before this one.

## What you can do at the end

- find the decision behind a request, and sometimes a good reason not to build
- draw a system in two pictures and say for each part which number or failure asked for it
- design the tables and calls of a small system so that two people never get the same last place
- work out machines, storage and money from a number of users, with a low and a high answer
- say how busy a machine may be, and why
- write a failure plan that says what a visitor sees
- put all of it on two pages, with two real options

You will have one project to show: a design for a website that is quiet for weeks and gets its crowd on the worst morning of the year, with a simulation that attacks it.

## What this level does not make you ready for

- **A job as an architect.** That title comes after years of building. In the adverts that we read on 24 December 2026, 20 of 37 for architects gave a number of years, and the middle value was 8. The sample is small.
- **Owning a system alone.** You can write a first design and defend it in front of a colleague. Cost over years, misuse, launches and moving a live system come in [Intermediate](../intermediate/README.md).
- **Systems with machine learning inside.** They come at the next level too, and need courses 4 and 7.

It does help in a first or second software job, where somebody asks for "a short design" before you start. And it helps in interviews with a design question for beginners. For those, take lesson [11.32](../advanced/32-interviews.md) right after this level.
