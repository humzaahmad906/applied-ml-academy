# 4.24 Forecasting with Boosting

Gradient boosting has no idea of time. But if we put the past into columns, forecasting becomes the ordinary regression of [lesson 4.10](../beginner/10-gradient-boosting.md), and we can add calendar columns and learn from many series together.

It also becomes easy to cheat by accident. So we build the columns with care, so that they hold only what you would have known.

By the end you will be able to:

- build a table of lags for any horizon, without values from the future
- choose between one model applied again and again and one model per day ahead
- explain why trees miss growth, and fix it by changing the target
- train one model on many series, and test whether that helps
- judge a pretrained forecasting model without being fooled by its training data

**You need:** lesson 4.10 (boosting), [lesson 4.21](21-testing-a-forecast.md) (rolling origins and MASE) and [lesson 4.23](23-arima.md). **Time:** about 3 hours with the labs.

The code is in [`code/lag_model_lab.py`](../code/lag_model_lab.py).

## 1. The problem: a model that needs yesterday

A team must plan bike rentals 28 days ahead. They build a table with one row per day. One column is `yesterday`, another is `mean of the last 7 days`. They split by time, train, and get a small error on the last 28 days. They promise that accuracy for the monthly plan.

Then they try to use it. To forecast day 28, the model asks for the value of day 27. Nobody has it.

The test did not notice, because in the test file day 27 was there. For every test day, the model read the true value of the day before. So the team measured 28 forecasts of one day ahead, not one forecast of 28 days ahead. The split was by time, but the leak was in the columns.

The question from [lesson 4.3](../beginner/03-splits-and-leakage.md) finds it at once: *would I have known this at the moment of the decision?*

## 2. The table

Three words keep us honest. The **origin** is the last day we have when we forecast. The **target** is the day we forecast. The **horizon** $h$ is the distance between them.

**Every column built from the series must end at the origin.**

![A line of days: the row for day 17 may use days up to 14, and must not use days 15 and 16](../images/what-is-known.svg)

We count lags back from the origin, not from the target. Lag 0 is the newest value we have, lag 1 the one before. This way a lag can never point into the gap.

**By hand.** Take the series 10, 14, 11, 15, 12, 16, with horizon 2. We want lags 0 and 1, and the mean of the last 2 values. The first origin with enough history is day 2:

| Origin | Lag 0 | Lag 1 | 2-day mean | Target day | Target |
|---|---|---|---|---|---|
| day 2 | 14 | 10 | 12 | day 4 | 15 |
| day 3 | 11 | 14 | 12.5 | day 5 | 12 |
| day 4 | 15 | 11 | 13 | day 6 | 16 |

Six values give only three rows. One is lost at the start, because lag 1 needs a day before. Two are lost at the end, because their targets have not happened yet.

In code, all origins are handled at once:

```python
def lag_table(series, lags, windows, horizon):
    series = np.asarray(series, dtype=float)
    first_origin = max(list(lags) + [window - 1 for window in windows])
    origins = np.arange(first_origin, len(series) - horizon)
    total = np.concatenate([[0.0], np.cumsum(series)])
    columns = [series[origins - lag] for lag in lags]
    columns += [(total[origins + 1] - total[origins + 1 - window]) / window for window in windows]
    target_rows = origins + horizon
    return np.column_stack(columns), series[target_rows], target_rows
```

`total` holds running sums. The sum of a window is the difference of two of them, so there is no loop over days.

In pandas, the same mean is `series.shift(h).rolling(7).mean()`. The common mistake is `series.rolling(7).mean()` without the shift, where the window contains the target itself. `shift(1)` is right for tomorrow and wrong for every later day.

### Which columns?

**Recent values.** Lags 0 and 1, and means over 7 and 28 days, say where the level is now.

**The same weekday.** To forecast a Tuesday, you want an earlier Tuesday. Its lag depends on the horizon. The value at lag $l$ lies $h + l$ days before the target, and that must be a multiple of 7. For $h = 3$ the first such lag is 4, for $h = 7$ it is 0, and for $h = 28$ it is 0 again.

**The calendar of the target day.** The weekday, the month, public holidays. We know these in advance.

**Plans and guesses about the future.** A price you have already fixed is known. The weather is not. The bike file holds the weather of each day as it turned out. In real use you would only have a weather *forecast*, with its own errors, so the test would look better than reality. We leave the weather out.

## 3. Many days ahead: two ways

We need 28 numbers, and a regression gives one.

**Recursive.** Train one model for tomorrow. Forecast tomorrow, write the answer at the end of the series as if it had happened, and forecast again.

**Direct.** Train a separate model for each day ahead. The model for day 28 learns from rows whose target lies 28 days after their origin. It only ever sees real values.

**By hand.** Suppose the one-day model is "half of the last value plus half of the one before". After 10, 14:

- day 1: $0.5 \times 14 + 0.5 \times 10 = 12$
- day 2: $0.5 \times 12 + 0.5 \times 14 = 13$

Day 2 stands on day 1, which is itself a guess. Can we skip the guess? Put the first line into the second:

$$
\hat{y}_{t+2} = 0.5\,(0.5\,y_t + 0.5\,y_{t-1}) + 0.5\,y_t = 0.75\,y_t + 0.25\,y_{t-1}
$$

That gives $10.5 + 2.5 = 13$ again. So for a linear model that is exactly right, the two ways agree. They part when the model is not linear, or not right.

### Why feeding back forecasts can go wrong

**Small errors build up.** Take the AR(1) of lesson 4.23, with a true coefficient of 0.6, and a model that learnt 0.7. We are 5 above the mean. One day ahead, the model says 3.5 above the mean, and the best forecast is 3.0. The error is 0.5 out of 3.0, about 17%. Three days ahead it says $0.7^3 \times 5 = 1.715$ against $0.6^3 \times 5 = 1.08$, which is 59% too high. A direct model for day 3 would estimate the value 0.216 itself, and never raise a mistake to the third power.

**A forecast is not a day.** Suppose a tree learnt "below 10, the next value is 0; from 10 up, it is 20". Tomorrow will be 8 or 12, each with chance one half. The fair forecast for tomorrow is 10. Feed 10 back and the tree says 20 for the day after. The right answer is the mean of both paths: $0.5 \times 0 + 0.5 \times 20 = 10$. The model was perfect, and the recursion still failed, because an average day behaves differently from the average of the possible days.

### What direct costs

Direct is not free. You train and look after 28 models. Each has fewer rows: the model for day 28 cannot use the last 28 origins, which are the freshest. And the plan can jump from one day to the next for no reason, because the models are separate.

| | Recursive | Direct |
|---|---|---|
| Models | 1 | one per day ahead |
| Sees at forecast time | its own guesses | only real values |
| Main risk | errors build up | fewer rows, uneven plans |
| Try first when | the horizon is short | the horizon is long, or the model is far from linear |

This choice is not settled by theory. In the M5 competition on Walmart sales, the [winning entry](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf) averaged LightGBM models of both kinds (checked 2026-12-23).

## 4. Trees cannot grow

A series goes up by 2 each day: 10, 12, 14, 16, 18, 20. We ask for the value five days later. The truth is 30.

A tree answers with the mean of the training targets in a leaf ([lesson 4.9](../beginner/09-trees-and-forests.md)). The best it can do is the last leaf. If that leaf holds 18 and 20, the answer is 19. It will be 19 next month too. No depth and no extra data from the same period changes this, because 30 has never been a target. Boosting adds up many trees, so it can step slightly outside the range it has seen, but beyond the last cut it is just as flat.

Holt-Winters does not have this problem, so on a growing series it can beat boosting for this reason alone.

**The fix is to change the question.** Do not predict the value. Predict the *change* from something known at the origin. Here every value is 10 higher than the value five days before. With the change as target, every training label is 10, one leaf is enough, and the forecast is $20 + 10 = 30$.

In practice the last value is a noisy base, since one odd day would shift the whole plan. We use the mean of the last 7 days. It covers one full week, so the weekday does not disturb it. There are two versions:

- **Change:** target minus base. Use it when the swings stay the same size as the level moves.
- **Ratio:** target divided by base. Use it when the swings grow with the level. It needs a base well above zero.

Do the same to the lag columns. "15% above the base" means the same in a small year and in a large one, while "4,200 rentals" does not. After the forecast, add the base back or multiply by it. The base ends at the origin, so nothing leaks.

This does not make trees understand growth. A model that has only seen changes of up to 10 will not forecast a change of 40. It moves the problem to the change, which often stays in a steady range.

## 5. One model for many series

You rarely forecast one series. You have 20 shops or 300 clients. The classical way is a **local** model: one fit per series. The other way is a **global** model: put all the tables on top of each other and train once.

With 20 series and 700 rows each, the global model learns from 14,000 rows. If all clients use less power on Sundays, it sees that 20 times. A single client with a noisy year borrows from the others.

Two things must be right.

**Scale.** One client uses 100 kWh a day and another 10,000. With squared error, a 10% miss costs $10^2 = 100$ for the first and $1{,}000^2 = 1{,}000{,}000$ for the second. The model would work for the large client only. The ratio from section 4 fixes this: both become numbers around 1. A mean over the full series would do for scale too, but it would contain the test period. That is a leak.

**Do the series behave alike?** Pooling helps when patterns are shared. If one client is an office and another a night club, the shared Sunday effect is wrong for both, unless the model has columns to tell them apart. Their own recent weekdays do part of that job. A study of [local and global forecasting methods](https://arxiv.org/abs/2008.00444) reports that global models can do well even on mixed sets of series. That makes them worth testing. It does not make them the winner on your data.

## 6. Lab one: Bike Sharing

The data is `day.csv` from the [UCI Bike Sharing page](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (CC BY 4.0, checked 2026-12-23), in `data/`.

> Run it yourself: `python code/lag_model_lab.py data/day.csv`

The lab uses `report` from lesson 4.21, so the origins and the 364 test days are the same as for smoothing and ARIMA. It compares plans of 1, 7 and 28 days for:

1. seasonal naive
2. damped Holt-Winters from [lesson 4.22](22-exponential-smoothing.md)
3. direct boosting on the raw level
4. direct boosting on the change from the 7-day mean
5. recursive boosting on the change

The boosting model is `HistGradientBoostingRegressor` from scikit-learn, with small trees, fixed settings and a weekday column. We do not tune it. If you do, use rolling origins inside the first year, never these test days. The script trains a new model for every origin and every day ahead, so give it time.

At the end it prints one more line, marked LEAKING. That is the model of section 1, reading the true value of the day before.

**How to read it**

- **Check first:** at horizon 1, methods 4 and 5 must agree exactly. With one day ahead there is nothing to feed back. If they differ, there is a bug.
- **Leaking against honest.** Compare the leaking MAE with the recursive model at 28 days. It is the same trained model, so the whole gap comes from true values it should not have had. Compare it with the 1-day table too: that is what it really measured.
- **Level against change.** If the raw model has a clearly negative bias (forecast below truth) and the change model does not, you are looking at section 4.
- **Direct against recursive at 28 days.** If recursive is worse at 28 and equal at 7, errors are building up. If it is better, one model with more rows was worth more than 28 separate ones.
- **Boosting against the simple methods.** Look at the range beside the ratio. If it includes zero, boosting has not shown that it beats seasonal naive. If Holt-Winters has the lower error, take that seriously. One series gives boosting few rows and no useful extra columns. Then ship the smoothing model.

## 7. Lab two: 20 electricity clients

The [electricity data](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) (CC BY 4.0, checked 2026-12-23) holds the use of 370 clients in kW every 15 minutes. Dividing by 4 gives kWh, and adding up 96 values gives a day. The download is large, about 249 MB.

> Run it yourself: `python code/lag_model_lab.py --electricity data/LD2011_2014.txt`

Some clients joined after 2011 and show zeros before that. We start in 2012 and draw 20 at random, with a fixed seed, from the clients that used power on every day. The draw comes before any score is seen. The result says nothing about new clients, because we left them out. We stop on 30 September 2014, because [the project in lesson 4.26](26-project-load-forecast.md) uses the last three months as its locked test.

The lab compares three forecasts for day 7 and day 28: seasonal naive, one boosting model per client, and one shared model. Both boosting versions get the same columns and the same ratio target. Only the pooling differs. Errors are divided by each client's own seasonal scale (MASE), so a large client does not decide the result.

The range comes from `paired_range` with the origins as groups. All 20 clients share the same holidays and the same heatwave, so 20 errors on one day are not 20 separate pieces of evidence. The origins are 19 days apart. That is not a multiple of 7, so the target does not always fall on the same weekday.

**How to read it**

- **Shared minus each is below zero, range included:** pooling helped these clients.
- **The range includes zero:** no proven difference. The shared model is still attractive, since it is one model to look after instead of 20.
- **Above zero:** the clients differ too much for these columns. Give the model something that tells them apart, or keep separate models.
- **Seasonal naive wins at day 28:** then neither model has earned its place at that horizon.

**A setting that would have spoilt the comparison.** In scikit-learn, `early_stopping="auto"` [turns itself on above 10,000 rows](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html). Our shared table is above that line and the single tables are below it. So the two versions would have been trained by different rules. It also sets aside a random tenth of the rows, and random rows from a time series are close copies of their neighbours. The script switches it off for both.

## 8. The tools people use

[mlforecast](https://nixtlaverse.nixtla.io/mlforecast/forecast.html) builds the table, trains any scikit-learn style model and handles many series:

```python
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import Differences
from sklearn.ensemble import HistGradientBoostingRegressor

model = MLForecast(models=HistGradientBoostingRegressor(early_stopping=False), freq="D",
                   lags=[1, 7, 14], lag_transforms={1: [RollingMean(7)]},
                   date_features=["dayofweek"], target_transforms=[Differences([7])])
recursive = model.fit(table).predict(28)
direct = model.fit(table, max_horizon=28).predict(28)
```

`table` has the columns `unique_id`, `ds` and `y`. The default is recursive, and [`max_horizon`](https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/one_model_per_horizon.html) trains one model per step. Its lags count from the first forecast day, so its lag 1 is our lag 0.

> Run it yourself: `python code/lag_model_lab.py data/day.csv --library` (needs `uv pip install mlforecast`)

This builds the one-day table with both. The shapes should match and the largest gap should be rounding.

LightGBM and XGBoost can replace the scikit-learn model in either version. Change the library when training time is the problem. When accuracy is the problem, look at the columns first.

**Is it worth it?** The [M5 report](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf) is sobering. Its data suited global models: thousands of related series with prices and promotions. The winner used LightGBM on many series at once. But only 415 teams, 7.5% of them, beat the best benchmark, a form of exponential smoothing.

## 9. Pretrained forecasters (optional)

A newer kind of model is trained once on a huge mix of series, then forecasts yours without any training. [Chronos](https://github.com/amazon-science/chronos-forecasting) from Amazon is an open example (Apache-2.0, checked 2026-12-23). Its page now recommends Chronos-3, and lists small versions meant for a CPU. You pass a table with the history, and get a forecast with quantiles.

Treat it as one more method in the same backtest: same origins, same days, same score. It needs one extra question: **was my test data in its training data?** The [first Chronos paper](https://arxiv.org/html/2403.07815v3) lists the electricity data of section 7 among its datasets, under "in-domain evaluation". That means the model was trained on earlier parts of the same series. A good score there does not show that it can forecast a series it has never met.

Public datasets are the worst place to judge such a model. Your own recent data, from after the model was released, is the best.

## 10. Where it breaks

**The world changes shape.** A model on ratios copes with a new level. It does not cope with a new weekly pattern, such as offices that empty on Fridays. It must first see enough weeks of it.

**Rare days.** A holiday column with ten holidays in it gives a tree little to learn from. Its leaves need a minimum number of rows (20 by default here), so ten rows can never have a leaf of their own.

**Columns that arrive late.** If sales figures come in two days late, then "lag 0" is two days old when you forecast. Build the table with the real delay, or the test is too kind.

**Values corrected afterwards.** The history you download today may hold corrections that were not there on the day. Lesson 3.19 (Keeping history) shows how to keep what was known when.

**A point is not a plan.** Boosting gives one number, with nothing about how wrong it may be. That is the next lesson.

## Exercises

**1. By hand.** Series 5, 7, 6, 9, 8, 10, 12, horizon 3, lags 0 and 2, no windows. Write all rows. (Answer: lag 2 needs origin day 3 or later, and the target must exist, so origins are day 3 and day 4. Rows: 6 and 5, target 10. Then 9 and 7, target 12.)

**2. By hand.** You forecast 10 days ahead. Which are the first two lags with the weekday of the target? (Answer: $10 + l$ must be a multiple of 7, so $l = 4$ and $l = 11$.)

**3. By hand.** The model is $0.8 \times$ last value $+\; 0.2 \times$ the one before, and the last values are 20, 30. Give two recursive forecasts, and the direct formula for day 2. (Answer: 28, then $0.8 \times 28 + 0.2 \times 30 = 28.4$. The formula is $0.84\,y_t + 0.16\,y_{t-1}$, which gives $25.2 + 3.2 = 28.4$.)

**4. Find the leak.** A colleague divides each series by its mean over the whole file, then splits by time. What is wrong, and how do you fix it? (Answer: the mean contains the test period. If sales double in the test, the training values already look small. Use a mean that ends at each origin.)

**5. Harder.** Add the `holiday` column of `day.csv` for the target day. Compare with and without on the same origins, using `paired_range` on blocks of 28 days. (Answer: a year holds few holidays, so the total may hardly move even if the column is right. Look also at the error on holidays alone, and say how many there were.)

## Check yourself

<details>
<summary>Your split is by time. Can the table still leak?</summary>

Yes. A column that ends after the origin carries later values into the row, whichever way you split.
</details>

<details>
<summary>Boosting forecasts too low every week on a growing series. What do you try first?</summary>

Predict the change from, or the ratio to, a recent mean that ends at the origin. More trees will not help.
</details>

<details>
<summary>A pretrained model wins on a famous public dataset. What do you ask?</summary>

Whether that dataset was in its training data. Then test it on your own data from after its release.
</details>

## Summary

- Every column built from the series ends at the origin. Counting lags from the origin makes the leak impossible.
- Recursive uses one model and feeds back its guesses. Direct uses one model per day ahead and only real values. Test both.
- Trees cannot follow growth. Predict the change or the ratio to a recent mean.
- One shared model learns from many series if they are on the same scale. Whether it helps is a question for the backtest.
- Boosting must beat seasonal naive and smoothing on the same origins. On a single short series, it may not.

**Next: [4.25 How Sure Is the Forecast?](25-forecast-ranges.md)** A single number cannot tell you how much stock to hold. We add ranges, and check whether they keep their promise.

## Further reading

- Makridakis, Spiliotis and Assimakopoulos, [*The M5 Accuracy competition: Results, findings and conclusions*](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf). Read how the first five entries were built.
- Montero-Manso and Hyndman, [*Principles and Algorithms for Forecasting Groups of Time Series: Locality and Globality*](https://arxiv.org/abs/2008.00444). When one model can stand in for many.
