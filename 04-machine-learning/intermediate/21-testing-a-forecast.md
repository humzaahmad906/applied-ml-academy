# 4.21 Testing a Forecast

A forecast is a promise about a certain day, made on a certain earlier day. A test has to copy both. If the plan is made four weeks ahead, the test must also look four weeks ahead. This lesson builds that test, called a **backtest**, and the scores to use with it. Every model in the next lessons goes through it.

By the end you will be able to:

- build a rolling backtest that never lets a model see the future
- show how the error grows with each step of the horizon
- compute MASE by hand and explain why "MASE below 1" does not mean "beats naive"
- choose between a growing and a sliding training window
- say how much evidence a number of test windows really gives

**You need:** [lesson 4.20 (naive forecasts)](20-time-series-basics.md) and [lesson 4.8 (cross-validation)](../beginner/08-cross-validation.md). **Time:** about 2 hours with the lab.

The code is in [`code/backtest_lab.py`](../code/backtest_lab.py). It uses the same `day.csv` as lesson 4.20.

## 1. The problem

A team sells a 28-day plan for staff and stock. On the last slide they write: "Our typical error is 10 units." Someone asks how they measured it. They took each day of last year and forecast it from the data up to the day before.

That is a one-day-ahead score. The customer will use the plan on day 28, when the last known value is four weeks old.

How much does that matter? Take the simplest world from lesson 4.20, the random walk, where each day adds a new surprise. The variance of the error after $h$ days is $h$ times the variance after one day. With a typical (root mean squared) error of 10 after one day:

- on day 28 it is $10 \times \sqrt{28} = 52.9$
- the mean variance over the whole plan is $100 \times (1 + 2 + \dots + 28)/28 = 100 \times 14.5 = 1450$, so the typical error over the plan is $\sqrt{1450} = 38.1$

The slide says 10. The customer gets 38. Nothing leaked. The test simply answered a different question.

Not every series is a random walk. With a strong weekly pattern and a stable level, the error on day 28 may be close to the error on day 1. But you only know that if you measure it. Write down these four things **before** you test:

1. **Horizon:** how far ahead does the plan look?
2. **Frequency:** how often is a new forecast made?
3. **Delay:** how old is the newest data when it is made?
4. **Use:** does someone need each day, or only the total?

## 2. Rolling origins

One test period is one sample. It might hold a holiday or a week of rain. So we stand on many days in the past, one after the other, and forecast from each. The day we stand on is the **origin**. Because it moves forward, the method is called **rolling origins**, or backtesting.

At each origin:

1. Take only the rows before the cut.
2. Fit everything on them: the model, the scaling, the chosen settings.
3. Forecast the full horizon.
4. Compare with what happened. Move forward and repeat.

```python
def rolling_origins(n_rows, first_train, horizon, step):
    return [(cut, cut + horizon) for cut in range(first_train, n_rows - horizon + 1, step)]
```

**By hand.** With 20 days, a first training part of 8, a horizon of 4 and a step of 4, the cuts are 8, 12 and 16. The first window trains on rows 0 to 7 and tests on 8 to 11. The last one tests on 16 to 19. A cut at 20 would have nothing to test, so we stop. We only use full horizons, so that every origin has days that are equally far away.

With a step of 1 we would get cuts at 8, 9, ..., 16, which is 9 windows. In general, the number is $\lfloor (n - \text{first} - h)/\text{step} \rfloor + 1$. Section 7 explains why nine is not three times as much evidence.

### Growing or sliding

![Three origins with a growing and with a sliding training window](../images/rolling-origins.svg)

A **growing window** trains on everything so far. A **sliding window** keeps only the most recent part, for example the last 8 weeks.

It is a trade between noise and age. More data gives steadier estimates. Older data may describe a world that is gone. If the level of a series climbs, the mean of all past Mondays is far too low, and four recent Mondays do better although they are only four numbers. If the level is stable, the four numbers carry more noise for nothing.

You cannot settle this by thinking. The window length is a setting of the model, so test it like one. If the live system will retrain on the last year only, then the backtest must do so too.

### The loop

```python
def backtest(series, forecaster, origins, window=None, gap=0):
    rows = []
    for cut, end in origins:
        known = series[:cut - gap]
        if window is not None:
            known = known[-window:]
        forecast = forecaster(known, gap + end - cut)
        rows.append(forecast[gap:])
    return np.array(rows)
```

A `forecaster` is any function that takes the history and a horizon. The slice `series[:cut - gap]` is the only thing a method ever gets. This is a design choice worth copying: the function *cannot* leak future values of the series, because it never holds them.

### Data that arrives late

`gap` handles the delay. Suppose sales reach your table three days later. On the morning of day 100 you know the days up to 96, not up to 99. The plan still starts on day 100.

So the model gets a history that ends three days earlier, forecasts three extra steps, and we throw those three away. A model that looks good with a gap of 0 may lose much of its lead with a gap of 3, if its strength was knowing yesterday. Ask the people who run the data how late it really is. In a table of old data, every delay has disappeared.

## 3. Error by step

Do not turn the backtest into one number too early. It gives a table: one row per origin, one column per step ahead. Here is a small example with absolute errors:

| Origin | Step 1 | Step 2 | Step 3 | Mean |
|---|---|---|---|---|
| 1 | 1 | 2 | 4 | 2.33 |
| 2 | 2 | 3 | 6 | 3.67 |
| 3 | 0 | 4 | 5 | 3.00 |
| **Mean** | **1** | **3** | **5** | **3.00** |

The overall mean absolute error (MAE) is 3. The two ways of reading the table tell you more:

- **Down the columns** you see how the error grows with distance. Here it goes from 1 to 5. If someone only needs tomorrow, 3 is too dark. If someone only needs step 3, it is too rosy.
- **Across the rows** you see which periods were hard. One terrible origin has a story, such as a holiday or a storm.

This table also settles arguments between models. Many models win at step 1, because they use yesterday well, and lose at step 28 to a plain seasonal rule. There is nothing wrong with using one model for the first week and another for the rest.

## 4. Bias

The MAE does not tell you which side the errors are on. Two models forecast four days, and we write forecast minus truth:

- Model A: +5, -5, +5, -5
- Model B: -5, -5, -5, -5

Both have an MAE of 5. The mean error, called the **bias**, is 0 for A and -5 for B. If the plan covers 28 days and stock can be kept, A's mistakes cancel out in the total. B is $28 \times 5 = 140$ units short.

So print the bias beside the MAE every time. A bias far from zero often has a plain cause, such as a rising level that the model does not follow. If the user only needs the monthly total, score the total: add up the forecast over the window first, and then take the error.

## 5. Scores without units

An MAE of 200 rentals is easy to understand but hard to compare. Is it better than an MAE of 3 on a small series? We want a score without units.

### Percentages, and why they push forecasts down

MAPE is the mean absolute error as a percentage of the truth. [Lesson 4.4](../beginner/04-linear-regression.md) lists its problems. It has no value when the truth is zero, and it explodes near zero. For forecasting there is a worse one: it rewards low forecasts.

Say demand will be 10 or 40, each with a chance of one half. Compare three forecasts:

| Forecast | MAPE | MAE |
|---|---|---|
| 10 | $(0 + 0.75)/2 = 37.5\%$ | $(0 + 30)/2 = 15$ |
| 25 | $(1.5 + 0.375)/2 = 93.75\%$ | $(15 + 15)/2 = 15$ |
| 40 | $(3 + 0)/2 = 150\%$ | $(30 + 0)/2 = 15$ |

The MAE cannot separate them. MAPE strongly prefers the lowest, because a mistake on a small day is divided by a small number. A team that is judged by MAPE will learn to forecast too little, and the shop will run out.

If people want a percentage, give them the sum of the absolute errors divided by the sum of the true values, often called WAPE. For the forecast 25 it is $30/50 = 60\%$. A single zero day does no harm, and its minimum is where the MAE has its minimum.

### MASE

The **mean absolute scaled error** divides by something from the training data instead. It comes from Hyndman and Koehler (2006). The question is: how big is a normal change in this series? For a seasonal series, the scale is the mean absolute difference between each value and the one a full season earlier, *inside the training data*:

$$
\text{MASE} = \frac{\text{MAE on the test}}{\dfrac{1}{T - m}\displaystyle\sum_{t=m+1}^{T} |y_t - y_{t-m}|}
$$

Here $T$ is the number of training values and $m$ is the season. Zeros in the test do no harm. You can also average MASE over many series, because each one is measured in its own normal change.

```python
def mase(y_true, y_pred, y_train, season):
    scale = np.abs(y_train[season:] - y_train[:-season]).mean()
    return float(np.abs(y_true - y_pred).mean() / scale)
```

The version in the file also stops with an error when the scale is zero, which happens if the training series repeats exactly.

### Work one out by hand

Train on 10, 14, 11, 15, with a season of 2.

- The seasonal differences are $|11 - 10| = 1$ and $|15 - 14| = 1$. The scale is 1.
- Then the truth turns out to be 13, 16.
- **Seasonal naive** says 11, 15. Its errors are 2 and 1, its MAE is 1.5, and its MASE is **1.5**.
- **A model** says 12, 17. Its errors are 1 and 1, its MAE is 1, and its MASE is **1.0**.

You will often read "MASE below 1 means better than the naive forecast". The model here has exactly 1.0, so by that rule it is no better than naive. But it beats the naive forecast of the same two days by a third: $1/1.5 = 0.67$.

It also goes wrong the other way. Let the truth be 11.5, 15.5. Seasonal naive has an MAE of 0.5. A model that says 12.3, 16.3 has an MAE of 0.8 and a MASE of 0.8. It is below 1, and it *loses* to naive.

The reason is the denominator. It is the naive error **in the training period**, over one season. The test may be calmer or wilder than the past. It may also look further ahead, where the errors of every method are larger. The authors say this themselves: with a one-step scale, multi-step errors are typically larger than one.

So report two numbers, for two questions:

| Number | Question |
|---|---|
| MASE | How large are the errors, compared with a normal change in this series? |
| MAE of the model divided by MAE of seasonal naive, on the **same test days** | Does the model beat the simple rule? |

Only the second one decides whether the model is worth its cost.

## 6. The lab

**What is compared.** Four rules without training: naive, seasonal naive, the mean of the last four same weekdays, and the mean of all past same weekdays. The last two are a sliding window and a growing window of the same idea.

**On which data.** The last 364 days of the bike data. That is 52 whole weeks, and it divides evenly by 1, 7 and 28. So the horizons 1, 7 and 28 are all scored on *the same target days*:

| Horizon | Step | Origins | Days scored |
|---|---|---|---|
| 1 | 1 | 364 | 364 |
| 7 | 7 | 52 | 364 |
| 28 | 28 | 13 | 364 |

This matters. If the horizons were scored on different days, a hard December could look like the effect of a longer horizon.

**How it stays honest.** Each method gets only the values before the cut. At one origin, all methods forecast the same days.

**Which scores.** MAE, bias, MASE, and the ratio to seasonal naive. For the difference to seasonal naive, `paired_range` from lesson 4.8 gives a 95% bootstrap range. We resample whole blocks of 28 days, not single days, because the errors of neighbouring days are related.

> Run it yourself: `python code/backtest_lab.py data/day.csv`

How to read it:

- **A range fully below zero** means that the method beat seasonal naive by more than the luck between blocks explains.
- **A range that includes zero** means that you cannot tell them apart. Keep the simpler one.
- **Naive wins at horizon 1 but loses at 7 or 28:** yesterday is good news that goes stale. If it wins everywhere, the level moves more than the weekly pattern does.
- **Four weeks against all weeks:** check the bias of both. If the long mean is far too low, the series has grown, and old data hurts. If the two are equal, nothing much changed.
- **The week-by-week table at horizon 28** shows whether week 4 of the plan is much worse than week 1. If it is, tell the user, or make a new plan more often.
- **The last table uses a gap of 3 days.** Compare it with the horizon 7 table above it. The difference is the price of late data.

### The tools

[`TimeSeriesSplit`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html) in scikit-learn makes the same cuts. `TimeSeriesSplit(n_splits=13, test_size=28)` on 731 rows gives our 13 training sets. `max_train_size` makes the window slide, and `gap` leaves out rows before the test. It only returns row numbers, so it suits models with a feature table.

[`statsforecast`](https://github.com/Nixtla/statsforecast) (Apache 2.0, checked 2026-12-23) runs the whole loop for many series and many classical models:

```python
result = StatsForecast(models=models, freq="D").cross_validation(
    df=table, h=28, step_size=28, n_windows=13)
```

The table needs the columns `unique_id`, `ds` and `y`. The result has one column per model and a `cutoff`, the last date the model knew. `input_size` sets the length of a sliding window. The [reference page](https://nixtlaverse.nixtla.io/statsforecast/src/core/core.html) lists the rest.

> Run it yourself: `python code/backtest_lab.py data/day.csv --library`

This compares the cutoffs, and the forecasts of two of our methods with the library's versions. The cutoffs should be equal, and the differences should be no more than rounding. If they are not, look for a shift of one day first. It is the most common mistake in a backtest.

## 7. How much evidence do we have?

With a horizon of 28 and a step of 1, the last 364 days give $364 - 28 + 1 = 337$ origins. That sounds like a lot more than 13.

It is not. Two neighbouring windows share 27 of their 28 test days. One stormy day appears in up to 28 windows. All 337 windows together still cover only the same 364 days, or 13 windows' worth. If you give 337 rows to a formula that assumes independent rows, the range comes out far too narrow.

Small steps are not useless. They smooth out the accident of which weekday you start on. But count your evidence in separate periods, not in windows. Even windows that do not overlap are related, because a mild winter lasts longer than 28 days. Bootstrapping blocks helps with the days inside a block, but not with that.

And 13 blocks is few. A bootstrap over 13 blocks is itself a rough estimate. Treat a range that only just misses zero as a "maybe".

### The final test

Every time you look at a backtest and change something, you fit to it a little. After fifty changes, the winner's score is too good, for the reason shown in lesson 4.8. So keep the newest part of the data out of all of this. Choose on the earlier origins, then score the chosen method once on the last ones. Project 2 ([lesson 4.26](26-project-load-forecast.md)) locks its last three months.

## 8. Where it breaks

**Too few origins to cover a season.** If all your origins lie between March and June, you know nothing about December. Our lab covers one full year, so each part of the year is tested once. That is one example of a winter, not a sample of winters. No formula repairs this. Say in the report which periods were never tested.

**One holiday.** Suppose a single day is wrong by 3,000, for example because of a storm. In a 28-day window it adds $3000/28 = 107$ to the MAE. Averaged over 13 windows it still adds $107/13 = 8.2$. That may be more than the difference between two models. So look at the error per origin, and compare the median with the mean. Do not quietly delete the day. Report the score with and without it, and say who decides what happens on such days.

**A leak outside the loop.** The loop protects the series, not the rest. If you scaled the data, filled gaps or chose features on the full table *before* the loop, the future is already inside. So is it if you use the measured weather of day 20 as an input to a plan made on day 1. In real life you would only have a weather forecast.

**Numbers that were corrected later.** Many tables are revised: returns are booked, counts are fixed. The backtest sees the clean final version. The live model sees the first one. If you can, store what was known on each date (lesson 3.19, Keeping history).

## Exercises

**1. By hand.** You have 100 days, a first training part of 60, a horizon of 10 and a step of 5. How many origins are there, and which cuts? (Answer: $\lfloor (100 - 60 - 10)/5 \rfloor + 1 = 7$. The cuts are 60, 65, 70, 75, 80, 85, 90.)

**2. By hand.** Train on 20, 30, 24, 32, season 2. The truth is 26, 35. Compute the MASE of seasonal naive and of a forecast of 27, 33, and then the ratio of the two MAEs. (Answer: the scale is $(4 + 2)/2 = 3$. Seasonal naive says 24, 32, with errors 2 and 3, MAE 2.5 and MASE 0.83. The other forecast has errors 1 and 2, MAE 1.5 and MASE 0.5. The ratio is 0.6. Here naive itself is below 1.)

**3. Choose the window.** Add versions of `weekday_mean` with 2, 8 and 16 weeks. Choose the best on the first 7 origins at horizon 28, and score it on the last 6 against 4 weeks. Does the winner still win? What do you conclude if it does not? (Answer: if it does not, the differences between windows were mostly luck or belonged to one part of the year. Keep the simple default.)

**4. Score the total.** Change `report` so that it adds up each 28-day window before taking the error. Can the order of the methods change? (Answer: yes. A method with large daily errors on both sides can have a good total, and a method with small errors all on one side can have a bad one.)

**5. Overlap.** Run horizon 28 with a step of 1. Compute the range once with each window as its own group, and once by cutting the 337 origins into blocks of 28 in a row. Which range is wider, and which would you show? (Answer: expect the blocks to be wider, because overlapping windows repeat the same days. Show the blocks.)

## Check yourself

<details>
<summary>A model has a MASE of 0.9. Does it beat seasonal naive?</summary>

You cannot tell. The scale comes from the training period. Compare the two MAEs on the same test days.
</details>

<details>
<summary>Why must scaling and gap filling happen inside the loop?</summary>

Outside the loop they are computed from all rows, including those after the cut. The model then holds information from the future.
</details>

<details>
<summary>When is a sliding window better than a growing one?</summary>

When old data describes a different world, for example after strong growth. It costs you more noise, because it uses fewer rows.
</details>

<details>
<summary>Your backtest has 300 overlapping windows. How many independent tests is that?</summary>

At most about the number of windows that fit without overlap, and often fewer, because neighbouring periods are alike.
</details>

<details>
<summary>Two models have the same MAE, but one has a bias of -40. When does that matter most?</summary>

When errors add up, for example in stock or budgets over the whole horizon. The biased model is short by 40 every day.
</details>

## Summary

- Test the forecast you will really make: the same horizon, frequency and delay.
- Roll the origin through the past. Fit everything inside the loop.
- Look at the error by step and by origin before you average.
- MASE compares with the training period. To claim that you beat the simple rule, divide by its error on the same test days.
- Count evidence in separate periods. Many overlapping windows are still only one year.

**Next: [4.22 Exponential Smoothing](22-exponential-smoothing.md).** Four weeks or all weeks? There is a better answer than a hard cut: let old days fade out slowly. The new method goes straight into the backtest you built here.

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, third edition: [accuracy](https://otexts.com/fpp3/accuracy.html) and [rolling origins](https://otexts.com/fpp3/tscv.html).
- Hyndman and Koehler, [*Another look at measures of forecast accuracy*](https://robjhyndman.com/papers/mase.pdf) (2006). The paper that proposed MASE.
