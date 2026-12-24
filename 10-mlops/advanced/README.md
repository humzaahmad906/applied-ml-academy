<p align="center">
  <img width="100%" src="../images/banner.svg" alt="MLOps cover">
</p>

<h1 align="center">10. MLOps: Advanced</h1>

<p align="center">Design, leave out, approve, price, switch off, and make one way in for every model.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [10.30 From a Request to a Model in Use](30-from-request-to-model-design.md) |
| Size | 7 lessons, 1 of them a project. About 13 hours for the lessons and 3 to 4 days for the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you run models that others use |
| Tools used | Python and SQLite for the labs. The ideas of Feast and MLflow |
| Install | [Set up once](../README.md#setup) |
| After this | Course [11, System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You release and watch models at work, or you finished Intermediate. Now people ask you *whether* a model should be built, what may be left out, who has to approve it, what it costs, and how ten models can be run by three people.

**Start here if you can** say why a new model passed or failed its gate, go back to the old one while people wait, tell drift from broken data, and explain why a score from last week is not a score.

You do not have to read all lessons in a row. 10.32 to 10.34 belong together. 10.35 matters if you work with language models: do lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) first. The final project needs 10.30 and 10.32 to 10.34, and it uses the code of projects [10.7](../beginner/07-project-rebuild.md), [10.19](../intermediate/19-project-pipeline.md) and [10.29](../intermediate/29-project-bad-month.md). If you skipped those, read them before you begin, and run the first command of each.

<a id="lessons"></a>
## Lessons

- 10.30 [From a Request to a Model in Use](30-from-request-to-model-design.md). One vague sentence becomes a one-page design, or a good reason not to build. *2.5 hours*
- 10.31 [Do You Need a Feature Store?](31-feature-stores.md). Build a small one, then decide with three cases. *2 hours*
- 10.32 [The Model's File](32-the-model-record.md). Purpose, limits, mistakes by group, and who said yes. *2 hours*
- 10.33 [What a Model Costs, and When to Switch It Off](33-cost-and-switching-off.md). A year in money, what the model adds to four numbers, and a safe end. *2 hours*
- 10.34 [One Way In for Every Model](34-one-way-in.md). An agreement and ten tests that fit any model. *2.5 hours*
- 10.35 [Releasing a Prompt](35-releasing-a-prompt.md). Version, test and roll back a sentence that a language model reads. *2 hours*
- 10.36 **[Final Project: Ready for Monday](36-final-project.md)**. A second model, all the way, and a stranger who runs it without you. *3 days, and half a day of a stranger*

The times include the lab. Three lessons of other courses help: [4.28 Designing an A/B Test](../../04-machine-learning/intermediate/28-designing-an-ab-test.md) for 10.30, [4.17 Explanations and Fairness](../../04-machine-learning/intermediate/17-explanations-and-fairness.md) for 10.32, and [9.28 Reading a Cloud Bill](../../09-cloud-kubernetes/advanced/28-cloud-bills.md) for 10.33.

<a id="the-shop"></a>
## The shop in one page

All lessons use one shop. The orders are real: [Online Retail II](https://archive.ics.uci.edu/dataset/502/online+retail+ii), 1,067,371 invoice lines of a British gift shop, from 1 December 2009 to 9 December 2011. The team, its calls and all faults are invented.

**The decision.** Every Monday at 00:00, for each customer who bought something in the last 90 days, predict the chance that they buy again in the next 30 days. The account team calls the 100 customers with the lowest chance.

**One row** is one customer on one Monday. `snapshot(orders, as_of)` computes seven features from the 90 days before that moment: `days_since_order`, `orders_30d`, `orders_90d`, `spend_90d`, `returns_90d`, `items_per_order`, `is_uk`. By hand: a customer orders on days 3, 40 and 95, at noon. On Monday, day 91, we know two orders, none in the last 30 days, and the last one is 50 days old. The label is 1, because day 95 falls into the next 30 days. It **closes** on day 121, and may not be used before.

**The dates** hold in every lesson:

| Use | Mondays | Count |
| --- | --- | --- |
| Train | 1 March 2010 to 28 March 2011 | 57 |
| Validation | 2 May to 30 May 2011 | 5 |
| Test, opened once | 4 July to 1 August 2011 | 5 |
| Live, played week by week | 5 September to 7 November 2011 | 10 |

The four free Mondays before validation are the **gap**: their labels are still open on 2 May.

**The rule to beat** has four numbers: the share of customers who bought again, by days since the last order (0 to 6, 7 to 29, 30 to 59, 60 to 89). A model that does not clearly beat them is not worth its care.

**Three planted faults** come back often: `pence` (prices 100 times too high), `no_customer` (orders from abroad lose their customer number), `late_day` (Sunday is missing). The code is in [`shop_lab.py`](../code/shop_lab.py). With `--toy`, many scripts use a small invented shop instead of the download.

**Ten words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| gate | a function that says yes or no to a new model, with reasons | [10.16](../intermediate/16-the-model-gate.md) |
| margin | the largest loss that we accept when we replace a model | [10.16](../intermediate/16-the-model-gate.md) |
| registry | every model version, and a log of which one was live when | [10.17](../intermediate/17-the-registry.md) |
| champion, candidate | the model in use, and the one that may replace it | [10.21](../intermediate/21-shadow.md) |
| shadow | the candidate answers too, and nobody uses its answers | [10.21](../intermediate/21-shadow.md) |
| canary | a small share of users gets the candidate, with a rule that stops it | [10.22](../intermediate/22-canary.md) |
| skew | the same feature has another value in training than in use | [10.14](../intermediate/14-training-serving-skew.md) |
| drift | the inputs, or their link to the outcome, have moved | [10.24](../intermediate/24-drift.md) |
| known time | when a value reached us, not when it happened | [10.13](../intermediate/13-point-in-time-join.md) |
| stand-in | what people get when today's answer cannot be trusted | [10.28](../intermediate/28-incidents.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. A job dies after it has written 60 of 100 names. How do you make sure that nobody calls from half a list?</summary>

Write to another name, and rename the file when it is complete. Gap: lesson [10.12](../intermediate/12-when-a-run-fails-halfway.md).
</details>

<details>
<summary>2. A customer table has the columns <code>customer</code> and <code>spend_90d</code>, and is written again each night. Why can you not join it to old rows?</summary>

It holds today's values. The old rows would learn from the future. You need the value that was known at that moment. Gap: lesson [10.13](../intermediate/13-point-in-time-join.md).
</details>

<details>
<summary>3. The model was good in tests and is poor in use. All charts of the features look normal. What do you compare?</summary>

The same customers at the same moment, row by row: the features of the training code against the features that the service used. Gap: lesson [10.14](../intermediate/14-training-serving-skew.md).
</details>

<details>
<summary>4. A gate accepts a model if the test shows "no clear sign that it is worse". What is wrong with that?</summary>

With few rows nothing is ever clear, so everything passes. Ask the model to rule out a loss larger than a margin. Gap: lesson [10.16](../intermediate/16-the-model-gate.md).
</details>

<details>
<summary>5. You roll back from version 7 to 6. On Wednesday the pipeline puts 7 back. What was missing?</summary>

The way back was not written down as a decision that the pipeline respects. Gap: lessons [10.17](../intermediate/17-the-registry.md) and [10.19](../intermediate/19-project-pipeline.md).
</details>

<details>
<summary>6. A live service reads its features from a table that was filled last night. What do you gain over a stored answer?</summary>

Nothing. The model and the features are the same, so the answer is the same, and now it can crash. Gap: lesson [10.20](../intermediate/20-batch-or-online.md).
</details>

<details>
<summary>7. A canary has 200 clean answers and no failure. What has it not shown?</summary>

That the answers are right. It shows that the path works. Quality needs closed labels. Gap: lessons [10.22](../intermediate/22-canary.md) and [10.25](../intermediate/25-late-labels.md).
</details>

<details>
<summary>8. The chart of the score falls at its right edge, every week. What do you think of first?</summary>

Open labels. The newest lists had less than 30 days to show a purchase. Gap: lesson [10.25](../intermediate/25-late-labels.md).
</details>

<details>
<summary>9. Drift was found, and the pipeline starts a retrain by itself. When does that do harm?</summary>

When the drift is a data fault. The new model learns the fault, and then the check calls it normal. Gap: lesson [10.27](../intermediate/27-when-to-retrain.md).
</details>

<details>
<summary>10. The calls work, so listed customers come back more often. What does the next retrain learn?</summary>

That these customers were never at risk. Leave a few on the list uncalled, chosen at random, and learn from those. Gap: lesson [10.27](../intermediate/27-when-to-retrain.md).
</details>

If you miss one or two, read the lessons that are named. If you miss four or more, take [Intermediate](../intermediate/README.md) first. It is faster than reading Advanced twice.

## What you can do at the end

- turn a vague request into a one-page design, and sometimes into "no model yet"
- say on which day you will know whether a model helps
- leave a part out, and name the sign that would add it
- show who approved a model, for what, and for whom it works less well
- put a price on a year of one model, and say what it adds to a simple rule
- switch a model off without breaking somebody else's work
- give several teams one way in, with tests, a review and a way out
- release a prompt with the same care as a model
- hand a model to a person who has never spoken to you

The final project asks for all of this at once, and hides a fault from you too.

## What this level does not make you

- **Senior by itself.** Of the adverts that we read on 24 December 2026, 50 said senior, staff or higher. 40 of those gave a number of years, and the middle value was 6. These lessons give you the decisions to practise. The years give you the judgement.
- **A platform team.** When a shared platform pays, and how to share GPUs, is lesson [11.28](../../11-system-design/advanced/28-platforms.md). Building it needs the tools of course [9](../../09-cloud-kubernetes/README.md).
- **A lawyer.** Lesson 10.32 shows what the EU rules ask for. Whether they apply to your model is a legal question.
- **An owner of large language model systems.** Lesson 10.35 covers the release of a prompt. Serving, cost and health are lessons [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) and [7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md).
