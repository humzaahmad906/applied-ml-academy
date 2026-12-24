<p align="center">
  <img width="100%" src="../images/banner.svg" alt="MLOps cover">
</p>

<h1 align="center">10. MLOps: Intermediate</h1>

<p align="center">Build, judge, release, watch and repair a model that people depend on.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [10.11 A Pipeline That Skips Work](11-a-pipeline-that-skips-work.md) |
| Size | 19 lessons, 2 of them projects. About 37 hours for the lessons and 2 days for the projects |
| Before you start | The [Beginner](../beginner/README.md) level, or a job in which you train models and use Git |
| Tools used | scikit-learn, pandas, FastAPI, DuckDB, SQLite. The ideas of DVC, Prefect, MLflow, GitHub Actions, Evidently, Prometheus |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You can train a model, repeat the training, and give somebody a list or a file. Now other people depend on it, new data arrives every week, and a new version has to replace the old one without harm.

**Start here if you can** split rows by time, say which package versions and which data made a model, run the same job twice without harm, and read a 95% range.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss four or more, start with [Beginner](../beginner/README.md).

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 10.15 and 10.16 | [7.5 Build the Test First](../../07-llm-applications/beginner/05-build-the-test-first.md): ranges, paired comparison and kappa. It is the only lesson of course 7 that you need here |
| 10.18 | [1.19 Tests](../../01-python-software-engineering/beginner/19-tests.md) and [1.22 Checks That Run by Themselves](../../01-python-software-engineering/intermediate/22-automatic-checks.md) |
| 10.20 | [1.30 A Web API with FastAPI](../../01-python-software-engineering/intermediate/30-fastapi-and-validation.md) |
| 10.24 | [2.15 Is It Luck? Permutation Tests](../../02-maths-for-ml/beginner/15-permutation-tests.md) |
| 10.25 | [4.12 Can You Trust the Probability?](../../04-machine-learning/beginner/12-calibration.md) |

You need nothing from course 9. All labs run on one computer.

<a id="lessons"></a>
## Lessons

**Build it and judge it**

- 10.11 [A Pipeline That Skips Work](11-a-pipeline-that-skips-work.md). Steps with keys: run only what has changed. *2 hours*
- 10.12 [When a Run Fails Halfway](12-when-a-run-fails-halfway.md). Crashes, second starts, late lists, and repairing old weeks. *2 hours*
- 10.13 [The Join That Must Not See the Future](13-point-in-time-join.md). What did we *know* on that Monday? *2 hours*
- 10.14 [Same Name, Different Number](14-training-serving-skew.md). Training and use compute the same feature differently. Find it. *2 hours*
- 10.15 [Labels: Guides, Agreement and Active Learning](15-labels.md). When people decide the label: guides, agreement, and what to label next. *2.5 hours*
- 10.16 [Is the New Model Good Enough?](16-the-model-gate.md). A yes or no for a new model, with a margin and a range. *2 hours*
- 10.17 [The Registry](17-the-registry.md). Which model is live, since when, and how do we go back? *2 hours*
- 10.18 [What Runs on Every Change](18-ci-cd-for-models.md). Code changes, data changes, time passes: what runs when? *2 hours*
- 10.19 **[Project 3: From New Data to a Registered Model](19-project-pipeline.md)**. One dated run from raw orders to a champion. *a day*

**Bring it to people**

- 10.20 [A List or a Service?](20-batch-or-online.md). Batch, table or live service, and what happens when it fails. *2.5 hours*
- 10.21 [Shadow: Run It, Do Not Use It](21-shadow.md). A new model works on real requests, and nobody uses its answers. *2 hours*
- 10.22 [A Canary with a Stop Rule](22-canary.md). Some users get the new model, with a rule that stops it. *2.5 hours*

**Watch it and repair it**

- 10.23 [What to Write Down](23-the-prediction-log.md). A log that explains one prediction months later. *2 hours*
- 10.24 [Did the Data Move?](24-drift.md). PSI, KS, and whether a moved feature matters. *2.5 hours*
- 10.25 [Is It Still Right?](25-late-labels.md). Scores that arrive 30 days late, and the chart that lies. *2.5 hours*
- 10.26 [Alarms People Still Read](26-alarms.md). Few alarms, each with an owner and a first step. *2 hours*
- 10.27 [When to Retrain](27-when-to-retrain.md). How often, on how much history, and when never. *2 hours*
- 10.28 [The Bad Monday](28-incidents.md). Stop the damage, choose a stand-in, repair, review. *2 hours*
- 10.29 **[Project 4: Replay the Bad Month](29-project-bad-month.md)**. Ten Mondays on duty with hidden faults. *a day*

The times include the lab. If your model only makes a list, you may read [10.21](21-shadow.md) and [10.22](22-canary.md) quickly. Do not skip them: 10.35 and the final project use both.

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

**Eight words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| `as_of` | the moment for which we predict. Nothing later may be used | [10.1](../beginner/01-a-notebook-is-not-a-product.md) |
| closed label | its 30 days are over, so the answer is final | [10.1](../beginner/01-a-notebook-is-not-a-product.md) |
| log loss | the score for chances, lower is better | [10.1](../beginner/01-a-notebook-is-not-a-product.md) |
| hash | a short name computed from the bytes of a file. Same bytes, same name | [10.3](../beginner/03-the-same-result-twice.md) |
| lock file | the exact version of every package | [10.3](../beginner/03-the-same-result-twice.md) |
| run | one training, written down with data, code, settings, scores and reason | [10.4](../beginner/04-tracking-experiments.md) |
| data key | the hash under which one version of the data is stored | [10.5](../beginner/05-data-versions.md) |
| stand-in | what people get when the list cannot be trusted | [10.8](../beginner/08-run-it-every-monday.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. Your rows are weekly, one per customer and Monday. Why is a random split wrong?</summary>

Neighbouring weeks of one customer are nearly the same, and their labels overlap. A flexible model looks up last week's answer. Split by time. Gap: lesson [10.1](../beginner/01-a-notebook-is-not-a-product.md).
</details>

<details>
<summary>2. The label looks 30 days ahead, and validation starts on 2 May. May you train on Monday 18 April?</summary>

No. Its label closes on 18 May, inside the validation time. The last Monday that you may use is 28 March. Gap: lesson [10.1](../beginner/01-a-notebook-is-not-a-product.md).
</details>

<details>
<summary>3. A saved model gets its columns in another order. What happens?</summary>

Often nothing that you can see: it answers, and the answers are wrong. Store the names and the order with the model, and compare them. Gap: lesson [10.2](../beginner/02-from-model-to-monday-list.md).
</details>

<details>
<summary>4. Two runs have the same score. Are they the same model?</summary>

Not for sure. Compare the predictions row by row. An average can hide that the list holds other people. Gap: lesson [10.3](../beginner/03-the-same-result-twice.md).
</details>

<details>
<summary>5. You tried 20 settings. The best one beats the old model. What do you do before you believe it?</summary>

Test this one winner on data that played no part in the choice. The best of many tries is partly lucky. Gap: lesson [10.4](../beginner/04-tracking-experiments.md).
</details>

<details>
<summary>6. All prices of the new week arrive in pence. The model does not crash. What finds the fault?</summary>

A check of the whole batch against the data that the model was trained on, for example prices against the usual price of the same product. Gap: lesson [10.6](../beginner/06-data-checks.md).
</details>

<details>
<summary>7. Monday's job failed, and you run it on Thursday. What must it not do?</summary>

Use "today" as its date. It would see three more days, and make another list. The Monday is an input. Gap: lesson [10.8](../beginner/08-run-it-every-monday.md).
</details>

<details>
<summary>8. It is 6 June. What can you say about the list of 23 May?</summary>

Nothing yet. Its 30 days end on 22 June. Gap: lesson [10.9](../beginner/09-was-the-list-right.md).
</details>

<details>
<summary>9. The gain of a new model is 0.004, with a range from -0.002 to 0.010. What does that mean?</summary>

It may be no gain at all, because zero lies in the range. Gap: lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).
</details>

<details>
<summary>10. What does a check on a clean machine find that your own computer does not?</summary>

Things that exist only on yours: a file that was never committed, a package that was never written down. Gap: lesson [1.22](../../01-python-software-engineering/intermediate/22-automatic-checks.md).
</details>

## What you can do at the end

- build a pipeline that skips finished work, survives a crash and can repair an old week
- give a model only what was known at the time, in training and in use
- decide with a margin and a range whether a new model may replace the old one
- release it in steps, stop it by a rule, and go back in a minute
- explain any single prediction months later
- tell drift from a data fault, and a data fault from a bad model
- set a few alarms that people still read after a year
- say when to retrain, and when a retrain would teach the model the fault
- lead a bad Monday, from the first call to the review

You will have two projects to show: a dated run that refuses bad models, and ten Mondays on duty with a report.

## What this level does not make you ready for

- **A cloud and Kubernetes.** Most adverts for this work ask for them. They are in course 9: ship a model as an image (lesson [9.8](../../09-cloud-kubernetes/beginner/08-project-model-image.md)), score in the cloud (lesson [9.18](../../09-cloud-kubernetes/intermediate/18-project-batch-scoring.md)), and one of the lessons on AWS, Azure or Google Cloud, such as [9.33](../../09-cloud-kubernetes/advanced/33-aws-for-ml.md).
- **Large systems.** The labs run on one computer with about a million lines. The ideas stay the same with more. The tools do not.
- **Deciding what should be built.** Here the decision is already written down. In [Advanced](../advanced/README.md) you get a sentence.
- **The title by itself.** Of the 65 adverts that we read on 24 December 2026, 14 had no level word such as senior. The two projects are something to show. They do not replace a year in which people waited for your list.
