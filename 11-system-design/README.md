<p align="center">
  <img width="100%" src="images/banner.svg" alt="System Design to Principal cover">
</p>

<h1 align="center">11. System Design to Principal</h1>

<p align="center">Three levels, from your first design on one page to a plan for many teams.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 34 lessons in 3 levels, 4 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs a little Python and one small web API. The page of each level says what it needs |
| Tools used | Pen and paper, plain Python, NumPy from lesson 11.10 |
| Code | [code/](code/) |

To design a system is to decide what gets built, before it is built: which parts, how many machines, what it costs, and what happens when something breaks. Nobody starts with a job called "system designer". It is a part of a software job, and it grows. First you design a small thing and somebody checks it. Then a system is yours: you write the design, others attack it, it goes live, and it has to do what you promised. As a staff or principal engineer you decide which problems deserve a design at all, and you bring many teams to one answer. The three levels follow that way.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | write a small program and a small web API | turn a request into a page with sums and a failure plan | own a system: its cost, its launch, its review |
| You learn to | design a system for the first time, on one or two pages | own designs, from the first draft to four weeks after the launch | choose problems, make large trade-offs, lead many teams to one design |
| Lessons | 11.1 to 11.8 | 11.9 to 11.24 | 11.25 to 11.34 |
| Time | about 14 hours and a project of 1 to 2 days | about 29 hours and two projects of 2 days each | about 26 hours and a project of 5 days |
| At the end | a website for a ferry company that survives a storm | a recommender, and a service with a language model, both with a cost sheet and a failure plan | a plan for a whole group that must refuse half of its wishes, and then breaks |

**Not sure?** The page of each level has a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** No level is enough by itself, because this is a part of a job and not a job of its own. The title "architect" comes late. We read a fixed sample of adverts for software roles on 24 December 2026, at most four from one company:

| Word in the title | Adverts read | Of these, gave a number of years | Middle value |
| --- | --- | --- | --- |
| no word for the level | 120 | 74 | 3 years |
| Senior | 120 | 85 | 5 years |
| Staff or Lead | 120 | 89 | 8 years |
| Principal and similar | 118 | 91 | 10 years |

A course cannot replace those years. It gives you the decisions, the sums and the mistakes early, so that you see them when they come. Each page says what its level makes you ready for, and what it does not.

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer. In this course the sums are the main thing.
4. Run the scripts yourself. A lesson gives the command and says how to read the result.
5. Build the projects, and show each design to one other person. A design that nobody has attacked is not finished.

**An interview soon?** Take lessons 11.1 and 11.4, then [11.32 The Interview](advanced/32-interviews.md), and practise with the [Question Bank](advanced/33-question-bank.md). Come back for the rest later.

<a id="setup"></a>
### Set up once

Course 1 starts scripts with `uv run`. Here we write `python`, so make one environment for the whole course. In a terminal, go to the folder `11-system-design/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python code/parts_lab.py
```

Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. The Beginner level needs nothing else. Before lesson 11.10, add the only package of this course:

```bash
uv pip install numpy
```

What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 11.1 [From a Vague Request to a Design](beginner/01-from-request-to-design.md)
- 11.2 [The Parts of a System](beginner/02-parts-of-a-system.md)
- 11.3 [What It Stores and What It Answers](beginner/03-data-and-calls.md)
- 11.4 [Sums on Paper](beginner/04-sums-on-paper.md)
- 11.5 [Why Busy Systems Get Slow](beginner/05-queues.md)
- 11.6 [Caches](beginner/06-caches.md)
- 11.7 [When Parts Fail](beginner/07-when-parts-fail.md)
- 11.8 **[Project 1: Design a Website for a Ferry Company](beginner/08-project-ferry.md)**

### [Intermediate](intermediate/README.md)

- 11.9 [Owning a Design, from Draft to Launch](intermediate/09-owning-a-design.md)
- 11.10 [Two-Stage Ranking](intermediate/10-two-stage-ranking.md)
- 11.11 [Learning from Clicks](intermediate/11-learning-from-clicks.md)
- 11.12 [Design Case: Product Search](intermediate/12-design-product-search.md)
- 11.13 [Design Case: Payment Fraud, and Why Ads Need True Probabilities](intermediate/13-design-fraud.md)
- 11.14 [Design Case: a Credit Decision, and a Model in a Clinic](intermediate/14-design-credit-and-health.md)
- 11.15 **[Project 2: Design and Simulate a Recommender](intermediate/15-project-recommender.md)**
- 11.16 [Design Case: a Chat Service](intermediate/16-design-chat-service.md)
- 11.17 [One Model or Several?](intermediate/17-routing.md)
- 11.18 [Who Could Misuse This Design?](intermediate/18-misuse.md)
- 11.19 [Design Case: Search over a Company's Documents](intermediate/19-design-company-search.md)
- 11.20 [Design Case: Ten Million Pages a Day](intermediate/20-design-document-pipeline.md)
- 11.21 [What Does One More Customer Cost?](intermediate/21-unit-cost.md)
- 11.22 [Moving a Live System](intermediate/22-migrations.md)
- 11.23 [Learning from Other People's Failures](intermediate/23-reading-failures.md)
- 11.24 **[Project 3: Design an LLM Service](intermediate/24-project-llm-service.md)**

### [Advanced](advanced/README.md)

- 11.25 [Choosing Problems and Recording Decisions](advanced/25-decisions.md)
- 11.26 [Build or Buy](advanced/26-build-or-buy.md)
- 11.27 [A Training Run That Will Be Interrupted](advanced/27-training-run.md)
- 11.28 [Shared Platforms and Shared GPUs](advanced/28-platforms.md)
- 11.29 [One Design, Many Teams](advanced/29-one-design-many-teams.md)
- 11.30 [Writing a Strategy](advanced/30-strategy.md)
- 11.31 [Getting Agreement and Difficult Conversations](advanced/31-influence.md)
- 11.32 [The Interview](advanced/32-interviews.md)
- 11.33 [Question Bank](advanced/33-question-bank.md)
- 11.34 **[Final Project: Turn a Struggling Group Around](advanced/34-final-project.md)**
