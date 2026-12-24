<p align="center">
  <img width="100%" src="../images/banner.svg" alt="System Design to Principal cover">
</p>

<h1 align="center">11. System Design to Principal: Advanced</h1>

<p align="center">Choose the problem, make the large trade-off, and bring many teams to one answer.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [11.25 Choosing Problems and Recording Decisions](25-decisions.md) |
| Size | 10 lessons, 1 of them a project. About 20 hours for the lessons, 6 for the question bank and 5 days for the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you own the design of a running system |
| Tools used | Pen and paper, a text editor, plain Python for some sums |
| Install | [Set up once](../README.md#setup) |
| After this | A real problem near you. This is the last level of the series |

## Who this is for

You own systems at work, or you finished Intermediate. Now people bring you worries and not tasks: "our costs feel high", "every team builds the same thing", "we are too slow". You must find the problem, choose, and bring others with you, most of whom do not report to you.

**Start here if you can** defend the monthly cost of a system, move it to a new one group by group, and lead a review that ends in findings with owners and dates.

The titles differ between companies. Staff, lead, principal and architect can mean the same work or very different work. These lessons are about the work: direction, influence and large trade-offs.

You do not have to read all ten lessons in a row. 11.25, 11.30 and 11.31 belong together. So do 11.27 and 11.28. Lesson 11.32 stands alone, and you can take it at any time if you have an interview. The final project needs 11.25, 11.26 and 11.29 to 11.31, and from the level before [11.21](../intermediate/21-unit-cost.md) and [11.22](../intermediate/22-migrations.md).

**Two lessons need more:** 11.27 needs [6.24 Training on Many GPUs](../../06-llms-from-scratch/intermediate/24-many-gpus.md), and 11.28 needs [9.20 Scheduling and GPUs](../../09-cloud-kubernetes/intermediate/20-scheduling-and-gpus.md). You can leave both out if you never work with GPUs. Then read section 1 of 11.28 in any case: it says when a platform pays.

<a id="lessons"></a>
## Lessons

- 11.25 [Choosing Problems and Recording Decisions](25-decisions.md). Three problems, one of you, and a page that ends an argument for good. 2 hours
- 11.26 [Build or Buy](26-build-or-buy.md). Three years of cost, the way out, and a memo for the finance lead. 2 hours
- 11.27 [A Training Run That Will Be Interrupted](27-training-run.md). One very expensive job, how often to save it, and when to stop it. 2 hours
- 11.28 [Shared Platforms and Shared GPUs](28-platforms.md). From how many teams a platform pays, and what is fair. 2 hours
- 11.29 [One Design, Many Teams](29-one-design-many-teams.md). Everybody is on time, and the parts do not fit. 2.5 hours
- 11.30 [Writing a Strategy](30-strategy.md). A diagnosis, a few choices, and who loses by them. 2 hours
- 11.31 [Getting Agreement and Difficult Conversations](31-influence.md). Talk to each person first, and write their objection better than they did. 2 hours
- 11.32 [The Interview](32-interviews.md). What a question is really asking, the design round and the principal round. 2 hours and three practice sessions of an hour
- 11.33 [Question Bank](33-question-bank.md). 114 questions in 8 sections, to answer aloud. About 6 hours, better in small parts
- 11.34 **[Final Project: Turn a Struggling Group Around](34-final-project.md)**. 25 models, 8 teams, too many wishes, and a third month in which the plan breaks. 5 days

<a id="the-method"></a>
## The method and the money in one page

A design has eight parts: the request, questions with assumed answers, the load, the sums, two options, the choice, the failure plan, and what would change the decision ([11.1](../beginner/01-from-request-to-design.md)).

**The example behind the sums: a reading app.** 2 million users with 20 requests a day are 40 million a day, 463 a second on average, 1,389 at three times that. A machine passed a test at 200 a second and is planned to 60%. So 12 machines and a spare, \$9,490 a month ([11.4](../beginner/04-sums-on-paper.md)). All companies and amounts are invented.

**The sums of this level**

| Question | Sum | Lesson |
| --- | --- | --- |
| What does a person cost? | \$20,000 a month with everything. With 46 working weeks a year that is \$5,217 a week. (The final project has its own value, \$4,600.) | [11.21](../intermediate/21-unit-cost.md), [11.25](25-decisions.md) |
| When has a change paid for itself? | what it costs once / what it saves a month: \$60,000 / \$5,000 = 12 months. Count from the day the saving starts | [11.21](../intermediate/21-unit-cost.md) |
| What does a slow move cost? | each month costs the people **and** the second system | [11.22](../intermediate/22-migrations.md) |
| Should we go on? | compare only what is **still** to be spent with what it will bring. What is spent is gone | [11.22](../intermediate/22-migrations.md) |
| How many launches are under way? | rate x time: 12 a year at 10 weeks each are 12 x 10 / 52 = 2.3 | [11.5](../beginner/05-queues.md) |

**The ten questions for any design** (lesson [11.23](../intermediate/23-reading-failures.md)), in short: files that we make ourselves and never check; bad input; a small group that gets much worse; a part that we remove; changes that overlap; the loss before we notice; who gains when the model is wrong; what cannot be classified; a fallback that nobody tried; a person as the last layer.

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. In a review somebody writes: "What if both devices are offline?" What are the three good ways to answer a comment?</summary>

Change the design, refuse with a reason, or find out by a date. "Good point" is not an answer. Gap: lesson [11.9](../intermediate/09-owning-a-design.md).
</details>

<details>
<summary>2. After the launch, the load is close to the plan. Why do you look at the single guesses anyway?</summary>

Two large mistakes can point in opposite directions and hide each other. Next time they may not. Gap: lesson [11.9](../intermediate/09-owning-a-design.md).
</details>

<details>
<summary>3. An application has 60 calls that return private data, and every call checks the permission in its own code. What do you change?</summary>

Put the check in one place that no call can go around. With 60 separate checks, one is easily forgotten. Then test it by asking for other people's data. Gap: lesson [11.18](../intermediate/18-misuse.md).
</details>

<details>
<summary>4. The average customer brings \$2.20 a month. Growth still makes the loss larger. How?</summary>

A group that costs more than it pays stays longer or grows faster. Do the sum for each group. Gap: lesson [11.21](../intermediate/21-unit-cost.md).
</details>

<details>
<summary>5. A move saves \$12,000 a month and costs \$50,000 of work. Why does it not pay back after about 4 months?</summary>

Old and new run side by side for a while, and you pay for both. That can cost more than the work. Gap: lesson [11.21](../intermediate/21-unit-cost.md).
</details>

<details>
<summary>6. The new system is right more often than the old one. Two weeks after the move, one group of customers is angry. What was not checked?</summary>

The result for each group. A good average can hide a small group that got worse. Gap: lesson [11.22](../intermediate/22-migrations.md).
</details>

<details>
<summary>7. Half of a project is done, \$500,000 are spent, and the rest will cost twice as much as planned. What do you compare?</summary>

Only the cost of the rest with what it will bring. The \$500,000 are gone in both cases. Gap: lesson [11.22](../intermediate/22-migrations.md).
</details>

<details>
<summary>8. What belongs in a finding of a review?</summary>

What can happen, how bad it would be, with a sum, what to do, and an owner with a date. Or a signature from someone who may accept the risk. Gap: lesson [11.23](../intermediate/23-reading-failures.md).
</details>

<details>
<summary>9. Your cheap model handles most questions, and hard ones go to an expensive model. What do you compare it with, before you say that the choice is clever?</summary>

With a coin that sends questions to the expensive model at random, for the same money. Gap: lesson [11.17](../intermediate/17-routing.md).
</details>

If you miss one or two, read the lessons that are named. If you miss four or more, take [Intermediate](../intermediate/README.md) first. The lessons 11.9, 11.18, 11.21, 11.22 and 11.23 are the shortest way.

## What you can do at the end

- choose between problems by what it costs to wait, and leave good work to others
- write a decision down so that nobody has to argue about it again without a new fact
- compare building, buying and doing nothing over three years, with the cost of leaving
- set a stop rule for a very expensive job before it starts
- say when a shared platform pays, and share scarce machines by a rule that fits on one page
- cut one large design so that six teams can work on it, and join the parts early
- write a strategy that says what you will not do, and who loses
- say no to a director and to a good engineer, and keep both
- change a plan in public when it breaks, by the rule that you wrote before

The final project asks for all of this at once. You get the request and the numbers, not the steps.

## What this level does not make you

- **A principal engineer.** Of 118 adverts for principal and similar roles that we read on 24 December 2026, 91 gave a number of years, and the middle value was 10. These lessons give you the decisions to practise. The years, and the people who trust you, come from real work.
- **A manager.** You learn to lead without being the boss. Leading people as their boss is another job.
- **An expert in one field.** Principal engineers often know one area very deeply. This level gives you breadth. The depth comes from the other ten courses and from your work.
