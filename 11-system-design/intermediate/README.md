<p align="center">
  <img width="100%" src="../images/banner.svg" alt="System Design to Principal cover">
</p>

<h1 align="center">11. System Design to Principal: Intermediate</h1>

<p align="center">The design is yours: draft, review, launch, cost, misuse, moves, and what other people's failures teach.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [11.9 Owning a Design, from Draft to Launch](09-owning-a-design.md) |
| Size | 16 lessons, 2 of them projects. About 29 hours for the lessons and 4 days for the projects |
| Before you start | The [Beginner](../beginner/README.md) level, or designs that you wrote at work. For the design cases also some lessons of courses 4 and 7, see below |
| Tools used | Pen and paper, plain Python, NumPy. The sums of GPUs and language models, without a GPU |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You have written a design, or at least argued about one. Now a system has your name on it. You have to get its design through a review, bring it live, keep its promise, and explain its bill.

**Start here if you can** work out machines from a number of users, say why a machine should not be 95% busy, tell what an empty cache does to a database, and write a failure plan that says what users see.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss four or more of the first eight, start with [Beginner](../beginner/README.md). It takes about 14 hours.

**The design cases use ideas from other courses.** Do these lessons first, or have the same knowledge from your work:

| Before lesson | You need |
| --- | --- |
| 11.10, 11.12, 11.19 | [7.12 Vector Search at Scale](../../07-llm-applications/intermediate/12-vector-search.md), and [7.13 Hybrid Search and Reranking](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md) from 11.12 on |
| 11.11 | [2.11 Expectation, Variance and Covariance](../../02-maths-for-ml/beginner/11-expectation-and-variance.md) |
| 11.13 | [4.11 Scores, Thresholds and Rare Classes](../../04-machine-learning/beginner/11-scores-thresholds-rare-classes.md) and [4.12 Can You Trust the Probability?](../../04-machine-learning/beginner/12-calibration.md) |
| 11.14 | [4.17 Explanations and Fairness](../../04-machine-learning/intermediate/17-explanations-and-fairness.md) |
| 11.16, 11.17, 11.21 | [7.5 Build the Test First](../../07-llm-applications/beginner/05-build-the-test-first.md) and [7.18 Serving and Cost](../../07-llm-applications/intermediate/18-serving-and-cost.md) |
| 11.18 | [1.31 Protecting a Service](../../01-python-software-engineering/intermediate/31-protecting-a-service.md) |
| 11.20 | [7.27 Document Reader](../../07-llm-applications/intermediate/27-project-document-reader.md) |
| 11.22, 11.23 | [7.37 Did It Get Better?](../../07-llm-applications/advanced/37-did-it-get-better.md) |

**No machine learning yet?** Read 11.9, 11.18, 11.22 and 11.23 now. They are about any system. The rest can wait until you have done courses 4 and 7.

<a id="lessons"></a>
## Lessons

- 11.9 [Owning a Design, from Draft to Launch](09-owning-a-design.md). A promise in numbers, a review, a launch in steps, and an honest look four weeks later. 2 hours
- 11.10 [Two-Stage Ranking](10-two-stage-ranking.md). A fast rough choice, then a slow good one. 3 hours
- 11.11 [Learning from Clicks](11-learning-from-clicks.md). Why a system learns to admire its own choices, and how to stop it. 2 hours
- 11.12 [Design Case: Product Search](12-design-product-search.md). 20 million products and a strict time limit. 2 hours
- 11.13 [Design Case: Payment Fraud, and Why Ads Need True Probabilities](13-design-fraud.md). Block, allow or ask a person, when each has a price. 2 hours
- 11.14 [Design Case: a Credit Decision, and a Model in a Clinic](14-design-credit-and-health.md). Decisions that need reasons, and data that hides people. 2 hours
- 11.15 **[Project 2: Design and Simulate a Recommender](15-project-recommender.md)**. A front page for each reader, and three bad days. 2 days
- 11.16 [Design Case: a Chat Service](16-design-chat-service.md). One request takes ten seconds, and that changes every sum. 2 hours
- 11.17 [One Model or Several?](17-routing.md). Send the easy questions to a cheap model, and find out if it pays. 2 hours
- 11.18 [Who Could Misuse This Design?](18-misuse.md). One forgotten check, one stolen key, one busy script. 2 hours
- 11.19 [Design Case: Search over a Company's Documents](19-design-company-search.md). Who may see what is the whole design. 2 hours
- 11.20 [Design Case: Ten Million Pages a Day](20-design-document-pipeline.md). No page lost, none counted twice. 2 hours
- 11.21 [What Does One More Customer Cost?](21-unit-cost.md). When the average customer pays and the real ones do not. 2 hours
- 11.22 [Moving a Live System](22-migrations.md). Old and new side by side, group by group, with a point at which you stop. 2 hours
- 11.23 [Learning from Other People's Failures](23-reading-failures.md). Four public reports, and ten questions for your own design. 2 hours
- 11.24 **[Project 3: Design an LLM Service](24-project-llm-service.md)**. Two options carried to the end, with a cost sheet, a launch plan and three surprises. 2 days

The order: first how to own a design (11.9). Then cases that rank and decide (11.10 to 11.15), and cases with language models and private data (11.16 to 11.20). At the end the life of a system: its price, its move, its failures (11.21 to 11.23). Project 3 asks for all of it.

<a id="the-method"></a>
## The method in one page

Every design here has the same eight parts: the request in the client's words, questions with assumed answers, the load, the sums, two options in one table, the choice, the failure plan, and what would change the decision. Lesson [11.1](../beginner/01-from-request-to-design.md) builds one from a single sentence.

**The example that comes back: a reading app.** 2 million users make 20 requests a day each. All numbers are invented.

| Step | Sum | Result |
| --- | --- | --- |
| Load | 2,000,000 x 20 | 40 million a day |
| Average | 40,000,000 / 86,400 seconds | 463 a second |
| Peak | 463 x 3, a guess if you have no log | 1,389 a second |
| One machine | passed a test at 200 a second, planned to 60% | 120 a second |
| Machines | 1,389 / 120 = 11.6, so 12, and one spare | 13 |
| Money | 13 x \$1.00 x 730 hours | \$9,490 a month |

**Four more sums that we use without explaining them again**

| Question | Sum | Lesson |
| --- | --- | --- |
| How many requests are in progress? | rate x time: 50 a second at 0.4 seconds are 20 | [11.5](../beginner/05-queues.md) |
| How long is the wait at one busy server? | busy / (1 - busy) x work: 4 times the work at 80%, 9 at 90%, 19 at 95% | [11.5](../beginner/05-queues.md) |
| What does an empty cache do? | the load behind it grows by 1 / (1 - hit rate): 10 times at 90% | [11.6](../beginner/06-caches.md) |
| How often is a chain of parts up? | add the failures: three parts at 99.9% give 99.7%, about 2.2 hours down a month | [11.7](../beginner/07-when-parts-fail.md) |

**Five words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| state | what a program must remember between two requests | [11.2](../beginner/02-parts-of-a-system.md) |
| request key | a random text that lets the server see that a request came twice | [11.3](../beginner/03-data-and-calls.md) |
| swing | how much the result moves when one guess goes from low to high | [11.4](../beginner/04-sums-on-paper.md) |
| retry budget | a limit on repeated calls as a share of all calls | [11.7](../beginner/07-when-parts-fail.md) |
| fallback | a second, simpler way to give a useful answer | [11.7](../beginner/07-when-parts-fail.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. A person sorts a ticket in 2 minutes. Repairing a wrong one takes 10. When does a system that sorts do more harm than good?</summary>

When more than 2 / 10 = 20% of its choices are wrong. Above that, each extra ticket it handles makes things worse. Gap: lesson [11.1](../beginner/01-from-request-to-design.md).
</details>

<details>
<summary>2. You add a second machine behind a load balancer. Now people are logged out at random. Why?</summary>

The login is in the memory of one machine, and the next click may reach the other. Keep state in a place that both can read. Gap: lesson [11.2](../beginner/02-parts-of-a-system.md).
</details>

<details>
<summary>3. Two people get the last place in a course. The code first reads how many places are taken, then writes. What is the repair?</summary>

One step that checks and changes together, such as an update with the condition "taken is less than places". Then look at how many rows it changed. Gap: lesson [11.3](../beginner/03-data-and-calls.md).
</details>

<details>
<summary>4. 12 million requests a day, peak factor 3, a machine passed a test at 100 a second. How many machines?</summary>

139 a second on average, 417 at the peak. Planned to 60%, a machine takes 60. 417 / 60 = 6.9, so 7 and one spare: 8. Gap: lesson [11.4](../beginner/04-sums-on-paper.md).
</details>

<details>
<summary>5. Traffic rises, and a server goes from 80% to 95% busy. The work for one request stays the same. What do users notice?</summary>

The average wait grows from about 4 times the work to about 19 times. Gap: lesson [11.5](../beginner/05-queues.md).
</details>

<details>
<summary>6. A cache answers 95% of the requests. Somebody restarts it. What happens to the database?</summary>

It gets 20 times its normal load for a while. If it cannot carry that, the system may stay down. Gap: lesson [11.6](../beginner/06-caches.md).
</details>

<details>
<summary>7. The least important part of a page becomes slow, and nobody can buy anything. How is that possible?</summary>

Each request waits for the slow part and holds a worker. Soon no worker is free for anything else. A short time limit and a limit on workers for that part prevent it. Gap: lesson [11.7](../beginner/07-when-parts-fail.md).
</details>

<details>
<summary>8. "If the main provider is down, we use another model of the same provider." What is wrong?</summary>

The second one can fail for the same reason. A fallback must not need the part that failed. Gap: lesson [11.7](../beginner/07-when-parts-fail.md).
</details>

<details>
<summary>9. (From 11.10.) Why does a search by meaning often find candidates with a quick method first and sort them with a slow one after that?</summary>

The good method is too slow to look at every item. But what the first step misses, the second can never bring back. Gap: lesson [7.13](../../07-llm-applications/intermediate/13-hybrid-and-reranking.md).
</details>

<details>
<summary>10. (From 11.13.) A model gives 100 payments a fraud chance of 10%. How many of them should be fraud, if the number can be trusted?</summary>

About 10. If it is 2 or 30, you may still sort by the score, but you must not use it in a sum with money. Gap: lesson [4.12](../../04-machine-learning/beginner/12-calibration.md).
</details>

## What you can do at the end

- write a design that others can attack, and answer each comment with a change, a reason or a date
- promise something in numbers, launch in steps, and correct the page four weeks later
- design systems that search, rank, decide, chat and read documents, with their machines and their money
- say who could misuse a system, what stops them, and what you accept
- work out what one more customer costs, and when a move pays for itself
- move a live system without a bad surprise for one group of users
- read a failure report, and turn it into a question for your own design

You will have two projects to show: a recommender with a simulation and three bad days, and a service with a language model, with two complete options, a cost sheet, a misuse plan and a launch plan.

## What this level does not make you ready for

- **Staff and principal roles.** These ask which problem deserves a design at all, and how several teams get to one answer. That is [Advanced](../advanced/README.md), and it also takes years of real work. Of 120 adverts for senior engineers that we read on 24 December 2026, 85 gave a number of years, and the middle value was 5.
- **Running what you designed.** Here you calculate and simulate. Courses [9](../../09-cloud-kubernetes/README.md) and [10](../../10-mlops/README.md) build and run.
- **Security as a job.** You can plan against common misuse. Testing a system like an attacker is a profession of its own. Course [8](../../08-ai-agents-security/README.md) goes further for agents.
- **The law.** Two cases touch credit, health and private data. They show how to design for the rules, not what your lawyer will say.
