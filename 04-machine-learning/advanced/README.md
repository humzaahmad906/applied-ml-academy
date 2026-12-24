<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Machine Learning cover">
</p>

<h1 align="center">4. Machine Learning: Advanced</h1>

<p align="center">Choose the number that decides, answer for causes, review the work of others.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [4.32 The Number That Decides](32-the-number-that-decides.md) |
| Size | 10 lessons, 1 of them a project. About 22 hours for the lessons and 2 to 3 days for the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you build models and read tests |
| Tools used | NumPy, SciPy, scikit-learn, statsmodels. PyTorch in one lesson that you may skip |
| Install | [Set up once](../README.md#setup) |
| After this | [MLOps](../../10-mlops/README.md) and [System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You build models and read A/B tests at work, or you finished Intermediate. Now people ask you which number should decide, what caused a change when nobody ran a test, and whether the work of a colleague holds.

**Start here if you can** build a training table with a clear moment, tell a bad slice from a hard one, plan a test and find a broken one, and say why a good prediction does not tell you what to change.

You do not have to read all ten lessons in a row. Lessons 4.33 to 4.35 belong together, and so do lessons 4.36 and 4.37. The final project needs lessons 4.32 to 4.35 and lesson 4.39.

<a id="lessons"></a>
## Lessons

- 4.32 [The Number That Decides](32-the-number-that-decides.md). Goal, deciding number, guardrails, and why seven wins do not add up. *2.5 hours*
- 4.33 [Causes Without an Experiment](33-causes-without-an-experiment.md). What records can say about causes, and exactly what you must believe. *2 hours*
- 4.34 [Difference in Differences](34-difference-in-differences.md). Use the past of each group to remove a hidden cause that does not change. *2 hours*
- 4.35 [Who Should Get It?](35-uplift.md) Find the people whom an offer changes, not the ones who would buy in any case. *2 hours*
- 4.36 [Bayesian Models: Keeping the Whole Belief](36-bayesian-models.md). Beliefs instead of single numbers, and small groups that borrow from large ones. *3 hours*
- 4.37 [Bandits: Learn While You Choose](37-bandits.md). Move people to the better choice while you are still learning. *2.5 hours*
- 4.38 [Deep Learning for Forecasts](38-deep-learning-for-forecasts.md). Networks for thousands of related series, and an honest test against boosting. You may skip it. *3 hours*
- 4-NEW-1 [Tables Without Training: TabPFN and Its Family](NEW-1-tables-without-training.md). A model that has seen many tables answers for yours in one pass. You may skip it. *2.5 hours*
- 4.39 [Reviewing the Work of Others](39-reviewing-the-work-of-others.md). Where to look first, sums that take ten minutes, and questions instead of verdicts. *2.5 hours*
- 4.40 **[Final Project: Predict, Forecast, Decide](40-final-project.md)**. One shop, three decisions, traps in the data, and a defence three months later. *2 to 3 days*

The times include the lab. Lesson 4.36 is the hardest one, and it needs lessons [2.9](../../02-maths-for-ml/beginner/09-probability-and-bayes.md), [2.10](../../02-maths-for-ml/beginner/10-distributions.md), [2.13](../../02-maths-for-ml/beginner/13-maximum-likelihood.md) and [2.14](../../02-maths-for-ml/beginner/14-confidence-intervals.md). Lesson 4-NEW-1 needs attention, lesson [6.6](../../06-llms-from-scratch/beginner/06-attention-by-hand.md). Lesson 4.38 needs neural networks, lessons [5.2](../../05-deep-learning-vision-rl/beginner/02-one-neuron.md) to [5.6](../../05-deep-learning-vision-rl/beginner/06-training-loop.md). Nothing after it needs it, so you may skip it.

<a id="the-shop"></a>
## The shop in one page

Each lesson brings its own small example and explains it, so you can start with any of them. Most of them are about an invented online shop. These numbers come back in lesson 4.32:

| What | Value |
| --- | --- |
| Customers | 1,000,000 |
| A customer spends in half a year, on average | 20 euros, with a standard deviation of 30 |
| Orders per customer | standard deviation 1.5 |
| Customers who come back | 40% |

The final project has a shop of its own. It sells a subscription that renews once a year, and its owner asks three questions: who will leave, how many support workers do we need, and who should get an offer?

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| funnel | how many records became rows, with a reason for each one that did not | [4.14](../intermediate/14-question-to-training-table.md) |
| slice | a group of rows that you score on its own | [4.15](../intermediate/15-where-the-model-fails.md) |
| coverage | the share of days on which the truth lies inside the range | [4.25](../intermediate/25-forecast-ranges.md) |
| effect | the outcome with the action minus the outcome without it, for the same people | [4.27](../intermediate/27-predicting-is-not-changing.md) |
| selection | the groups differed before anybody did anything | [4.27](../intermediate/27-predicting-is-not-changing.md) |
| power | the chance that a test sees an effect that is really there | [4.28](../intermediate/28-designing-an-ab-test.md) |
| guardrail | a number that must not get worse | [4.28](../intermediate/28-designing-an-ab-test.md) |
| broken split | the groups do not have the planned sizes, so the result means nothing | [4.30](../intermediate/30-ab-test-traps.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. At 10:00 the desk phones guests who may not come tonight. You train on all bookings of last year. Which ones do not belong in the table?</summary>

Those that were made after 10:00 on their day, and those that were cancelled before it. Nobody could have phoned them. Gap: lesson [4.14](../intermediate/14-question-to-training-table.md).
</details>

<details>
<summary>2. In one slice 50% are positive and the log loss is 0.60. In another 10% are positive and it is 0.32. Where has the model learned more?</summary>

In the first. Its base rate alone scores 0.693, so the model is 13% better. In the second the base rate scores 0.325, so the model adds almost nothing. Gap: lesson [4.15](../intermediate/15-where-the-model-fails.md).
</details>

<details>
<summary>3. An explanation says that the number of phone calls raised this person's score. Would fewer calls lower the risk?</summary>

You cannot tell. The explanation is about the model, not about the world. Gap: lesson [4.17](../intermediate/17-explanations-and-fairness.md).
</details>

<details>
<summary>4. A forecast has a MASE of 0.9. Is it better than repeating last week?</summary>

Not for certain. MASE divides by an error on the training days. Score both methods on the same test days. Gap: lesson [4.21](../intermediate/21-testing-a-forecast.md).
</details>

<details>
<summary>5. A model for the next 28 days uses yesterday's value as a column. What is wrong?</summary>

For day 28 nobody knows the value of day 27. The test score belongs to a forecast of one day. Gap: lesson [4.24](../intermediate/24-boosting-for-forecasts.md).
</details>

<details>
<summary>6. Your 80% range held 60% of the test days. What do you tell the person who plans with it?</summary>

That it is too narrow, and how often it failed. Then widen it with the errors of real past forecasts. Gap: lesson [4.25](../intermediate/25-forecast-ranges.md).
</details>

<details>
<summary>7. Customers who use the planner leave less often. Should everybody get the planner?</summary>

This comparison cannot say. Loyal customers may simply like planners. Give it to a random half and compare. Gap: lesson [4.27](../intermediate/27-predicting-is-not-changing.md).
</details>

<details>
<summary>8. You want to find an effect half as large as planned. How many more people do you need?</summary>

Four times as many. The number grows with one over the square of the effect. Gap: lesson [4.28](../intermediate/28-designing-an-ab-test.md).
</details>

<details>
<summary>9. The range for the gain is -0.2 to +1.8 points, and 0.5 points would pay. What do you decide?</summary>

The test cannot tell yet: nothing and a good gain are both possible. That is not the same as "no effect". Gap: lesson [4.29](../intermediate/29-reading-an-ab-test.md).
</details>

<details>
<summary>10. A test planned half and half ends with 5,200 and 4,800 people. The result is p = 0.01. Do you launch?</summary>

No. A fair coin almost never gives this split, so people are missing from one group, and you do not know which. Gap: lesson [4.30](../intermediate/30-ab-test-traps.md).
</details>

If you miss one or two, read the lessons that are named. If you miss four or more, take [Intermediate](../intermediate/README.md) first. It is faster than reading Advanced twice.

## What you can do at the end

- choose the number that decides, check it against past tests, and name what must not get worse
- say why seven wins do not add up, and measure the sum
- answer a question about causes without a test, and list what you had to assume
- decide who should get an offer, and not only who is likely to buy
- keep a whole belief instead of one number, and let small groups borrow from large ones
- review a colleague's work in two hours, with questions that can be answered
- defend a good decision three months later, when the simple comparison says that it failed

The final project asks for most of this at once. You get the questions, not the steps.

## What this level does not make you

- **Senior by itself.** 82 of the 100 senior adverts that we read on 24 December 2026 gave a number of years, and the middle value was 5. For staff and above it was 8, in 90 of 109 adverts. These lessons give you the decisions to practise. The years give you the judgement.
- **A senior ML engineer.** That job also asks for models that run and are watched every day, in course [10](../../10-mlops/README.md), and for the design of whole systems, such as ranking, in course [11](../../11-system-design/README.md).
- **A statistician.** You know the common tools and what each one assumes. For a medical trial or a court case, ask somebody who does only this.
