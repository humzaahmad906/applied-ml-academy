<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Machine Learning cover">
</p>

<h1 align="center">4. Machine Learning: Intermediate</h1>

<p align="center">The working job: build the table, repair the model, test the forecast, read the experiment.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [4.14 From a Question to a Training Table](14-question-to-training-table.md) |
| Size | 18 lessons, 2 of them projects. About 38 hours for the lessons and 3 days for the projects |
| Before you start | The [Beginner](../beginner/README.md) level, or models that you trained and tested at work or in your studies. A little SQL for the first lesson |
| Tools used | scikit-learn, pandas, statsmodels, SciPy, and SQLite in one lesson |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You train models in scikit-learn and test them on rows they have not seen. Now somebody brings you a problem instead of a table, and wants an answer that holds.

**Start here if you can** name the simple method that your model has to beat, split by time and say why, choose a threshold from two costs, and check whether a probability of 0.3 means 3 in 10.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md).

<a id="lessons"></a>
## Lessons

- 4.14 [From a Question to a Training Table](14-question-to-training-table.md). Nobody gives you the table. Choose the row, the moment and the label, and defend them. *2.5 hours*
- 4.15 [Where Does the Model Fail?](15-where-the-model-fails.md) Read the mistakes, find the cause, repair one thing, and prove that it helped. *2.5 hours*
- 4.16 [Support Vector Machines and Kernels](16-support-vector-machines.md). An extra: the widest street between two classes, and borders that bend. *2.5 hours*
- 4.17 [Why Did the Model Say That? Explanations and Fairness](17-explanations-and-fairness.md). Reasons that a refused person can check, and four ways to compare groups. *2.5 hours*
- 4.18 [Clustering](18-clustering.md). A method that always finds groups, and how to tell whether they exist. *2 hours*
- 4.19 [Odd Ones Out, and Maps of Data](19-odd-ones-and-maps.md). Find rows that belong nowhere, and read maps of data without being misled. *3 hours*
- 4.20 [Trend, Season and the Naive Forecast](20-time-series-basics.md). Trend, season, and three simple forecasts that are hard to beat. *2 hours*
- 4.21 [Testing a Forecast](21-testing-a-forecast.md). Test a forecast from many start days, the way it will be used. *2 hours*
- 4.22 [Exponential Smoothing](22-exponential-smoothing.md). Let old days fade out slowly, with a level, a trend and a season. *2 hours*
- 4.23 [ARIMA](23-arima.md). Use what is left in the errors, and read the plots that show it. *3 hours*
- 4.24 [Forecasting with Boosting](24-boosting-for-forecasts.md). Turn the past into columns, and train one model for many series. *3 hours*
- 4.25 [How Sure Is the Forecast?](25-forecast-ranges.md) Ranges around a forecast, and how to check that they keep their promise. *2.5 hours*
- 4.26 **[Project 2: Plan Next Month's Load](26-project-load-forecast.md)**. How much electricity to buy for the next four weeks, for 20 real clients. *1 day*
- 4.27 [Predicting Is Not Changing](27-predicting-is-not-changing.md). Why a good prediction does not say what to change, and what a coin repairs. *2 hours*
- 4.28 [Designing an A/B Test](28-designing-an-ab-test.md). How many people, for how long, and which number: all before the first visitor. *2 hours*
- 4.29 [Reading an A/B Test](29-reading-an-ab-test.md). From two shares to a range and a decision, with fewer people through CUPED. *2 hours*
- 4.30 [How A/B Tests Go Wrong](30-ab-test-traps.md). Looking every day, twenty numbers, missing people: how false wins are made. *2 hours*
- 4.31 **[Project 3: Which Bookings Will Fall Through?](31-project-hotel-bookings.md)** 119,390 real bookings, your own row and label, and a recommendation. *2 days*

The times include the lab. The level has four parts: the table and its mistakes (lessons 4.14 to 4.17), data without labels (lessons 4.18 and 4.19), forecasts (lessons 4.20 to 4.26), and tests (lessons 4.27 to 4.30). Project 3 joins the first and the last part.

**Little time?** Do lessons 4.14, 4.15, 4.17 and lessons 4.27 to 4.31 first. This is about 16 hours of lessons and Project 3. Come back for the forecasts before you start Advanced. Lesson 4.16 is an extra, and nothing later needs it.

<a id="the-data"></a>
## The data in one page

This course has no single shop. Each part uses one data set, and the small examples are explained where they appear.

| Data | What it is | Lessons |
| --- | --- | --- |
| Restaurants | Invented. Bookings at three restaurants, made by [`bookings_data.py`](../code/bookings_data.py). You see nine of them by hand | 4.14, 4.15 |
| Bikes | Real. Bikes rented per day in one city, 2011 and 2012: `day.csv` from [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset), CC BY 4.0 | 4.20 to 4.25 |
| Electricity | Real. The load of 370 clients, 678 MB: `LD2011_2014.txt` from [ElectricityLoadDiagrams20112014](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014), CC BY 4.0 | one part of 4.24, and 4.26 |
| A shop page | Invented. 10% of the visitors buy. Does a new page change that? | 4.28 to 4.30 |
| Hotels | Real. 119,390 bookings of two hotels, 17 MB, CC BY 4.0. The project gives the download command | 4.31 |

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| baseline | the simple method that a model has to beat | [4.2](../beginner/02-what-a-model-has-to-beat.md) |
| leak | a column or a row that knows the answer, or the future | [4.3](../beginner/03-splits-and-leakage.md) |
| locked rows | rows that you score once, at the very end | [4.3](../beginner/03-splits-and-leakage.md) |
| log loss | how surprised the model is by what happened. Lower is better | [4.5](../beginner/05-logistic-regression.md) |
| `paired_range` | our function for a 95% range around the difference of two models on the same rows | [4.8](../beginner/08-cross-validation.md) |
| threshold | act when the probability is above cost of a false alarm / (cost of a false alarm + cost of a miss) | [4.11](../beginner/11-scores-thresholds-rare-classes.md) |
| calibrated | of all rows that got 0.3, about 3 in 10 are positive | [4.12](../beginner/12-calibration.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. A model predicts daily sales with a mean error of 8. Is that good?</summary>

Nobody can say without a baseline. Score a simple method, such as "the same as a week ago", on the same days. Gap: lesson [4.2](../beginner/02-what-a-model-has-to-beat.md).
</details>

<details>
<summary>2. Customers appear in many rows, and you split the rows at random. What goes wrong?</summary>

The same customer is on both sides. The model can recognise the person, and the score is too good for new customers. Gap: lesson [4.3](../beginner/03-splits-and-leakage.md).
</details>

<details>
<summary>3. You fill empty cells with the mean. From which rows do you take that mean?</summary>

Only from the training rows, inside the pipeline. In cross-validation, again in each fold. Gap: lesson [4.6](../beginner/06-preparing-features.md).
</details>

<details>
<summary>4. The error is 2 on training rows and 9 on new rows. Name two things that may help.</summary>

More rows, or a simpler model, for example with a stronger penalty. The model has learned the noise. Gap: lesson [4.7](../beginner/07-overfitting-and-regularization.md).
</details>

<details>
<summary>5. You tried 100 settings. The best one scores 0.83 in cross-validation. May you report 0.83?</summary>

No. The best of 100 is partly lucky. Score the winner once on locked rows. Gap: lesson [4.8](../beginner/08-cross-validation.md).
</details>

<details>
<summary>6. Sales grow each year. Why does a boosted model predict too little for next year?</summary>

Trees cannot predict above the values they saw in training. Give the growth to another part of the model. Gap: lesson [4.10](../beginner/10-gradient-boosting.md).
</details>

<details>
<summary>7. A false alarm costs 10, a miss costs 90. From which probability do you act?</summary>

From 10 / (10 + 90) = 0.1. Gap: lesson [4.11](../beginner/11-scores-thresholds-rare-classes.md).
</details>

<details>
<summary>8. The model gives 200 people a probability of 0.3, and 90 of them buy. What do you conclude?</summary>

You expected 60, so the probabilities are too low here. The ranking may still be fine, but a threshold from costs will be wrong. Gap: lesson [4.12](../beginner/12-calibration.md).
</details>

<details>
<summary>9. (For lesson 4.14.) How do you count the bookings of each guest in SQL, and keep only guests with more than three?</summary>

`GROUP BY guest` with `COUNT(*)`, and `HAVING COUNT(*) > 3`. Gap: lesson [3.4](../../03-data-engineering/beginner/04-groups-and-ctes.md).
</details>

<details>
<summary>10. (For lesson 4.28.) Of 5,000 visitors, 10% buy. About how far can this share be off by luck?</summary>

The standard error is the square root of 0.1 x 0.9 / 5,000, which is 0.42 points. So about 0.8 points in each direction. Gap: lesson [2.12](../../02-maths-for-ml/beginner/12-sampling-and-clt.md).
</details>

## What you can do at the end

- turn a vague request into a row, a moment and a label, and explain each lost record
- find out why a model fails, and prove that a repair helped
- explain a score to the person it is about, and compare how a model treats groups
- say whether customer groups are real, and find odd rows without labels
- test a forecast the way it will be used, and put an honest range on it
- plan an A/B test, read it, and notice when it is broken
- end a project with a recommendation, its range, and what would change your mind

You will have two projects to show: a forecast that decides how much to buy, and one from raw bookings to a decision, with every choice your own.

## What this level does not make you ready for

- **Running a model every day.** Pipelines, releases and alarms are the ML engineer's other half. That is course [10, MLOps](../../10-mlops/README.md).
- **Pictures, text and language models.** Courses [5](../../05-deep-learning-vision-rl/README.md) to [8](../../08-ai-agents-security/README.md).
- **Senior roles.** They ask you to choose which number decides, to answer for causes without a test, and to review others. That is [Advanced](../advanced/README.md), and it also takes years of real work. 82 of the 100 senior adverts that we read on 24 December 2026 gave a number of years, and the middle value was 5.
