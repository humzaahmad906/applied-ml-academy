<p align="center">
  <img width="100%" src="../images/banner.svg" alt="MLOps cover">
</p>

<h1 align="center">10. MLOps: Beginner</h1>

<p align="center">From a model in a notebook to a list that arrives every Monday.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [10.1 A Notebook Is Not a Product](01-a-notebook-is-not-a-product.md) |
| Size | 10 lessons, 2 of them projects. About 15 hours for the lessons and about 2 days for the projects |
| Before you start | pandas, and one simple model that you have trained and tested. See below |
| Tools used | scikit-learn, pandas, uv, Git. A short look at MLflow and DVC |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You have trained a simple model, perhaps in a notebook, and you have never put one into use. You do not need to know anything about servers, clouds or containers.

**Start here if you can** group and join a table in pandas, train a scikit-learn model with `fit` and `predict`, test it on rows that it has not seen, and make a commit in Git.

If you already run a model on a schedule and check its data first, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 10.1 | [3.8 DataFrames](../../03-data-engineering/beginner/08-dataframes.md) to [3.10 Group, Merge and Reshape](../../03-data-engineering/beginner/10-group-merge-reshape.md), [4.2 What a Model Has to Beat](../../04-machine-learning/beginner/02-what-a-model-has-to-beat.md) and [4.3 Splits and Leakage](../../04-machine-learning/beginner/03-splits-and-leakage.md) |
| 10.2 | [1.13 The Shell](../../01-python-software-engineering/beginner/13-the-shell.md) |
| 10.3 | [1.14 What a Commit Stores](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md) and [1.18 Packages and Environments](../../01-python-software-engineering/beginner/18-packages-and-environments.md) |
| 10.8 | [3.16 Run It Every Day](../../03-data-engineering/beginner/16-run-it-every-day.md) helps, if you want to start the job by the clock |

<a id="lessons"></a>
## Lessons

- 10.1 [A Notebook Is Not a Product](01-a-notebook-is-not-a-product.md). One decision, honest dates, and four numbers that a model has to beat. *2 hours*
- 10.2 [From a Model to a Monday List](02-from-model-to-monday-list.md). Save a model, and let another program make the list for one Monday. *1.5 hours*
- 10.3 [The Same Result Twice](03-the-same-result-twice.md). Seeds, exact package versions, and why the last digits move. *2 hours*
- 10.4 [Tracking Experiments](04-tracking-experiments.md). One file per run, and why the best of 20 tries is partly lucky. *2 hours*
- 10.5 [Data Versions](05-data-versions.md). A name for data that changes when the data changes. *2 hours*
- 10.6 [Data Checks at the Door](06-data-checks.md). Stop a broken delivery before it reaches the model. *2 hours*
- 10.7 **[Project 1: A Model Anyone Can Rebuild](07-project-rebuild.md)**. A second person makes your model again from one run id. *half a day*
- 10.8 [Run It Every Monday](08-run-it-every-monday.md). The Monday as an input, a list that can be held, and a way back. *2 hours*
- 10.9 [Was the List Right?](09-was-the-list-right.md). When a list can be judged, and how much of the result is luck. *1.5 hours*
- 10.10 **[Project 2: Six Mondays](10-project-six-mondays.md)**. Run one model for six weeks, with one bad delivery and one bad model. *1 to 2 days*

The times include the lab. Parts marked **optional** show how something works inside. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 10.11 and higher lead to the next levels, and you can leave them for later.

**Little time?** Lessons 10.1, 10.2, 10.3, 10.6, 10.8 and 10.9 bring a model into use. Come back for 10.4, 10.5 and Project 1 before you share the model with others. (Lesson 10.6 speaks of a data key. That is the name of one exact version of the data, from lesson 10.5.)

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 6 matter now. Questions 7 to 9 matter from the lesson that is named.

<details>
<summary>1. You have one row per order line, with a customer and a value. How do you get the spend per customer in pandas?</summary>

`lines.groupby("customer")["value"].sum()`. Gap: lesson [3.10](../../03-data-engineering/beginner/10-group-merge-reshape.md).
</details>

<details>
<summary>2. You keep only the orders before 2 May. What does <code>orders[orders["time"] &lt; "2011-05-02"]</code> do with an order from 2 May at 09:00?</summary>

It leaves it out. The text means 2 May at 00:00. Gap: lesson [3.8](../../03-data-engineering/beginner/08-dataframes.md).
</details>

<details>
<summary>3. Why do you test a model on rows that it has not seen?</summary>

It may have learned its training rows by heart. Only new rows show what it can do. Gap: lesson [4.3](../../04-machine-learning/beginner/03-splits-and-leakage.md).
</details>

<details>
<summary>4. A model is right for 90% of customers. Is that good?</summary>

You cannot say yet. If 90% of all customers buy anyway, a rule that always says yes is as good. Compare with a simple rule first. Gap: lesson [4.2](../../04-machine-learning/beginner/02-what-a-model-has-to-beat.md).
</details>

<details>
<summary>5. What is leakage?</summary>

The model gets information in training that it will not have when it is used, for example something from the future. Gap: lesson [4.3](../../04-machine-learning/beginner/03-splits-and-leakage.md).
</details>

<details>
<summary>6. What do <code>fit</code> and <code>predict_proba</code> do in scikit-learn?</summary>

`fit` learns from rows with known answers. `predict_proba` gives a chance for each class for new rows. Gap: lesson [4.5](../../04-machine-learning/beginner/05-logistic-regression.md).
</details>

<details>
<summary>7. (From 10.2.) How do you start <code>report.py</code> with the option <code>--date 2011-05-02</code>, from a terminal?</summary>

Go to its folder with `cd`, then `python report.py --date 2011-05-02`. Gap: lesson [1.13](../../01-python-software-engineering/beginner/13-the-shell.md).
</details>

<details>
<summary>8. (From 10.3.) What does a commit store, and what does it not store?</summary>

The files that you added, as they were at that moment. Not the files that git ignores, and not your installed packages. Gap: lesson [1.14](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md).
</details>

<details>
<summary>9. (From 10.3.) Two projects need two versions of pandas. What do you do?</summary>

Give each project its own environment. Gap: lesson [1.18](../../01-python-software-engineering/beginner/18-packages-and-environments.md).
</details>

If you miss one or two, do the lessons that are named and come back. If you have never trained a model at all, start with course [4, Machine Learning](../../04-machine-learning/README.md).

## What you can do at the end

- write down the decision, the dates and the simple rule that a model has to beat
- save a model with everything that is needed to use it, and use it from another program
- repeat a training, and prove that it is the same model
- find any old run, and the data that it used
- hold a list when the week's orders are broken, and tell people why
- go back to the previous model in one minute
- say after a month whether the lists were any good, and what you cannot say

You will have two projects to show: a model that a stranger has rebuilt, and six weeks of lists with a page for the people who used them.

## What this level does not make you ready for

It does not make you an MLOps engineer. We read 65 adverts for this kind of work on 24 December 2026, and only 1 had a junior word in the title. The others expect that you have run systems before. They also ask for things that come later: automatic releases, services, drift, retraining, and a cloud.

It does help you today, if you are a data scientist, an analyst or a developer with a model that should not live in a notebook. And it is a good base for [Intermediate](../intermediate/README.md).
