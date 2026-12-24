# 4.20 Trend, Season and the Naive Forecast

The next seven lessons are about predicting over time: how many bikes will be rented next week, how much stock a shop needs next month. The rows now have an order, and the order carries information. That changes how we test, what we look for, and what counts as a baseline.

By the end you will be able to:

- explain why a random split gives a false score on a time series
- describe a series by its trend, season, cycle and noise
- compute an autocorrelation by hand and use it to choose a baseline
- write three naive forecasts and say when each one is the best you can do
- spot an average that secretly uses the future

**You need:** [lesson 4.3 (splits and leakage)](../beginner/03-splits-and-leakage.md), and means and variances from course 2. **Time:** about 2 hours with the lab.

The code is in [`code/time_series_lab.py`](../code/time_series_lab.py). The data is `day.csv` from the [Bike Sharing dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (UCI, licence CC BY 4.0, checked 2026-12-23): daily bike rentals in Washington, D.C. in 2011 and 2012. Download it from that page and put `day.csv` in `data/`. We only use the date and `cnt`, the number of rentals that day.

## 1. The problem

A shop sold this many items in one week:

| Mon | Tue | Wed | Thu | Fri | Sat | Sun |
|---|---|---|---|---|---|---|
| 20 | 24 | 29 | 35 | 38 | 43 | 47 |

We want a method that predicts sales, and we want to know how good it is. Suppose we hold back random rows, as we could with unrelated customers. Chance picks Wednesday and Saturday as test days. Our method is simple: take the average of the day before and the day after.

- Wednesday: $(24 + 35)/2 = 29.5$. The truth is 29, so the error is 0.5.
- Saturday: $(38 + 47)/2 = 42.5$. The truth is 43, so the error is 0.5.

The mean absolute error (MAE) is 0.5 items. It looks wonderful.

Now use it for the real job. It is Friday evening, and the shop wants Saturday and Sunday. There is no day after. The best this method can still do is repeat Friday's 38. The errors are $43 - 38 = 5$ and $47 - 38 = 9$, so the MAE is 7.

**Same data, same idea, and the error is 14 times larger.** The random test asked a different question. It asked "what happened on Wednesday, if you know Tuesday *and* Thursday?" That is filling a gap. A forecast has no right-hand side.

A flexible model that gets the date as a feature learns the same trick. So the first rule for time series is:

> Train on the past, test on what came later. Never shuffle.

## 2. What a series is made of

- **Trend:** the slow direction. A shop wins customers year after year.
- **Season:** a pattern that repeats with a **fixed, known length**. Weekdays against weekends repeat every 7 days. Summer against winter repeats every year.
- **Cycle:** rises and falls **without** a fixed length, such as good and bad years in an economy.
- **Noise:** what is left. Rain, a football match, chance.

To tell season from cycle, ask: can I write down today the date of the next peak? If yes, it is a season.

A series may have several seasons at once. Daily rentals have two, the week and the year. We work with the week here, because two years of data show the year only twice.

### Adding or multiplying?

There are two common ways to combine the parts:

$$
y_t = T_t + S_t + R_t \qquad\text{or}\qquad y_t = T_t \times S_t \times R_t
$$

Here $T_t$ is the trend at time $t$, $S_t$ the season and $R_t$ the rest.

Suppose a normal day sells 100 and a Saturday sells 120. Later the shop has doubled, and a normal day sells 200. What does a Saturday sell?

- If the season **adds**, Saturday is still worth 20 more: 220.
- If the season **multiplies**, Saturday is still 20% better: 240.

If the swings stay the same size while the level grows, add. If they grow with the level, multiply.

You do not need two sets of tools, because the logarithm turns a product into a sum:

$$
\ln y_t = \ln T_t + \ln S_t + \ln R_t
$$

In the example, $\ln(120/100) = \ln(240/200) = 0.182$. After the logarithm, both Saturdays are the same distance above a normal day. So take logs, work with sums, and go back with the exponential at the end. This needs values above zero.

Going back has a cost. For 1 and 100 the average is 50.5, but $e^{(\ln 1 + \ln 100)/2} = 10$. A forecast made in logs and simply turned back aims at the median, not at the mean. [Lesson 4.2](../beginner/02-what-a-model-has-to-beat.md) showed that the two serve different error measures.

## 3. Take a series apart

The simplest version, classical decomposition, has three steps.

**Step 1: the trend.** Average over exactly one full season, centred on the day. A 7-day window always holds one Monday, one Tuesday and so on, so the weekly pattern cancels out and only the slow part is left.

**Step 2: the season.** Subtract the trend. Then average what is left over all Mondays, all Tuesdays and so on. Shift the results so that they add up to zero, or the season would hide a piece of the level.

**Step 3: the rest.** Subtract both.

### Work one out by hand

Take a season of 3 steps and these nine values:

> 14, 10, 9, 17, 13, 12, 20, 16, 15

We built them from a trend 10, 11, 12, ..., 18 and a season +4, -1, -3. Can we get them back?

The centred mean at the second value is $(14 + 10 + 9)/3 = 11$. At the third it is $(10 + 9 + 17)/3 = 12$. At the fourth it is $(9 + 17 + 13)/3 = 13$. That is the trend exactly.

Subtract it: $10 - 11 = -1$, then $9 - 12 = -3$, then $17 - 13 = 4$. That is the season exactly, and the rest is zero.

There is no trend for the first and the last value, because the window falls off the edge. And the trend of the *second* value needed the *third*. Keep this in mind for section 9.

In code:

```python
def decompose(series, season):
    half = season // 2
    trend = np.full(len(series), np.nan)
    for t in range(half, len(series) - half):
        trend[t] = series[t - half:t + half + 1].mean()
    detrended = series - trend
    pattern = np.array([np.nanmean(detrended[pos::season]) for pos in range(season)])
    pattern -= pattern.mean()
    seasonal = pattern[np.arange(len(series)) % season]
    return trend, seasonal, series - trend - seasonal
```

This version works for an odd season such as 7. With an even season, a window cannot be centred on one day, so the usual fix gives the two end values half the weight each.

**The tool people use: STL.** Our version has two weak points. It uses one weekly pattern for the whole period, and one crazy day pulls on every average that contains it. STL (seasonal and trend decomposition using LOESS, which fits smooth curves to small pieces) lets the pattern change slowly over time, and `robust=True` gives strange days less weight:

```python
from statsmodels.tsa.seasonal import STL

parts = STL(rentals, period=7, robust=True).fit()
parts.trend, parts.seasonal, parts.resid
```

STL only adds. For a season that multiplies, take logs first.

A decomposition is a way to **look**. Plot the rest and look up the largest days in a calendar.

## 4. Missing dates

Before any of this works, every step in the series must be the same length. Suppose a table has no row for the days when the shop was closed. Then "7 rows ago" is not "a week ago". If one Sunday is missing in between, 7 rows back from a Friday lands on a Thursday. Nothing crashes, and the weekly features are quietly wrong.

So put the series on a full calendar first:

```python
series = table.set_index("dteday")["cnt"].sort_index().asfreq("D")
missing = series.index[series.isna()]
```

`asfreq("D")` makes one row per day and puts an empty value where there was none. Now decide what each gap means:

| Why is it missing? | What to do |
|---|---|
| Closed, nothing could be sold | Write 0 and add a "closed" flag. You will know future closing days too |
| Nothing was sold, and no row was written | Write 0. It is a real observation |
| The counter was broken | Leave it empty, or fill it from **earlier** days. Never write 0 |

In the third case, do not draw a straight line between the day before and the day after if you want to test a model. It uses the future. The tools for calendars and gaps are in lesson 3.11 (Dates and time series).

## 5. Autocorrelation: how much does the past tell us?

**Autocorrelation** is the correlation of a series with itself, some steps earlier. The number of steps is called the **lag**. Lag 1 compares each day with the day before, and lag 7 compares it with the same weekday a week before.

With $\bar y$ as the mean of the whole series and $n$ values:

$$
r_k = \frac{\sum_{t=k+1}^{n} (y_t - \bar y)(y_{t-k} - \bar y)}{\sum_{t=1}^{n} (y_t - \bar y)^2}
$$

The top asks: when a day is above average, is the day $k$ steps earlier also above average? The bottom scales the result, so that lag 0 gives exactly 1.

### Work one out by hand

Take 10, 14, 11, 15. The mean is 12.5. The deviations are -2.5, 1.5, -1.5, 2.5. Their squares add up to $6.25 + 2.25 + 2.25 + 6.25 = 17$.

**Lag 1.** Multiply neighbours: $(1.5)(-2.5) + (-1.5)(1.5) + (2.5)(-1.5) = -3.75 - 2.25 - 3.75 = -9.75$. So $r_1 = -9.75/17 = -0.574$. High days follow low days.

**Lag 2.** $(-1.5)(-2.5) + (2.5)(1.5) = 3.75 + 3.75 = 7.5$. So $r_2 = 7.5/17 = 0.441$. Every second day is alike, so this small series has a season of length 2.

```python
def autocorrelation(series, lag):
    if lag == 0:
        return 1.0
    dev = series - series.mean()
    return float((dev[lag:] * dev[:-lag]).sum() / (dev**2).sum())
```

### Two tools, two answers

`acf` in statsmodels uses the formula above by default. `Series.autocorr` in pandas does not. It takes the part where the series and its shifted copy overlap and computes an ordinary correlation there, with a separate mean and spread for each side.

For lag 2 in our example the overlap is two pairs: (10, 11) and (14, 15). Two points always lie on a line, so pandas gives exactly 1.00 where our formula gives 0.441. For lag 1 pandas gives -0.885, not -0.574.

On a long series the two are usually close. On a short one, or at a long lag, they are not. Our formula pulls the value towards zero when few pairs are left, because the sum on top gets shorter while the bottom stays the same.

### Reading the values

- **Slowly falling values at all lags** mean a trend. If the level moves, all days in a high period are alike.
- **Peaks at 7, 14, 21** mean a weekly season.
- **All values near zero** mean that the past of the series does not help, at least not through straight-line links.

How near is near? For pure noise, about 95% of the values fall within $\pm 1.96/\sqrt n$. For two full years, $n = 731$, that is $1.96/27.04 = 0.072$. With 28 lags you expect one or two outside the band by chance.

## 6. Stationary, in plain words

A series is **stationary** when its behaviour does not depend on the date. The level, the size of the swings and the autocorrelations are the same.

A trend breaks this, because the level moves. A season breaks it too, because Saturdays behave differently from Tuesdays. We care because an average over the past only says something about the future if the future behaves like the past.

The most common repair is to look at **changes**. Replace each value by its difference from the day before, or from the same weekday a week before. In the series of section 3, the differences over 3 steps are $17 - 14 = 3$, $13 - 10 = 3$, $12 - 9 = 3$ and so on. The season is gone and the trend has become a constant. Lesson 4.23 builds a whole model on this step and explains how to choose it.

## 7. Three naive forecasts

These three methods need no training, and every later model has to beat them. The **horizon** is how many steps ahead we look.

| Method | Forecast for $h$ steps ahead | In words |
|---|---|---|
| Naive | $y_T$ | The last value |
| Seasonal naive | the last known value of the same weekday | Copy last week |
| Drift | $y_T + h\,\dfrac{y_T - y_1}{T - 1}$ | Continue the line from the first value to the last |

For 10, 14, 11, 15 with a season of 2:

- **Naive:** 15, 15.
- **Seasonal naive:** 11, 15.
- **Drift:** the slope is $(15 - 10)/3 = 1.67$, so 16.67, 18.33.

```python
def seasonal_naive(history, horizon, season):
    last_season = np.asarray(history[-season:], dtype=float)
    return last_season[np.arange(horizon) % season]
```

The remainder sign `%` makes the week repeat. Day 8 of the plan copies the same value as day 1, because the real day 1 is not known yet when we make the plan.

### When is each one the best possible?

Each method is the right answer for one kind of world.

**Naive** is right for a **random walk**, where each value is the last value plus a surprise: $y_t = y_{t-1} + e_t$. Surprises average zero and cannot be predicted. After $h$ steps we have

$$
y_{T+h} = y_T + e_{T+1} + e_{T+2} + \dots + e_{T+h}
$$

The best guess for every surprise is 0, which leaves $y_T$. The error is a sum of $h$ independent surprises, so its variance is $h\sigma^2$. The typical error grows with $\sqrt h$. At 28 days it is $\sqrt{28} = 5.3$ times as large as at one day.

**Drift** is right when the surprises have an average that is not zero. The average change over the past is

$$
\frac{(y_2 - y_1) + (y_3 - y_2) + \dots + (y_T - y_{T-1})}{T - 1} = \frac{y_T - y_1}{T - 1}
$$

because everything in the middle cancels. This also shows its weakness: the slope hangs on only two days. If the series starts in January and ends in July, drift takes the way from winter to summer for growth.

**Seasonal naive** is right when each Saturday is last Saturday plus a surprise.

### Autocorrelation picks the baseline

For a stationary series we can say which one wins, before any forecast. Let $\sigma^2$ be the variance of the series and $\rho_k$ its true autocorrelation at lag $k$. If we copy the value from $k$ steps back, the mean squared error is

$$
E\left[(y_t - y_{t-k})^2\right] = \sigma^2 + \sigma^2 - 2\rho_k\sigma^2 = 2\sigma^2(1 - \rho_k)
$$

If we forecast the overall mean instead, it is about $\sigma^2$. So:

- Copying beats the mean only when $2(1 - \rho_k) < 1$, so when $\rho_k > 0.5$.
- Copying last week beats copying yesterday, for a forecast one day ahead, when $\rho_7 > \rho_1$.

Take example values $\rho_1 = 0.4$ and $\rho_7 = 0.8$. The naive forecast has an error of $1.2\sigma^2$, which is *worse* than the plain mean. Seasonal naive has $0.4\sigma^2$, which is much better.

Why can copying be worse than the mean? Because it copies yesterday's noise too. If the series is only noise around a fixed level, then $\rho_k = 0$ and copying doubles the squared error. The smoothing methods in [lesson 4.22](22-exponential-smoothing.md) sit between "copy the last value" and "average everything".

## 8. The lab

The script does three things.

**First, it looks.** It prints autocorrelations at several lags from our function, statsmodels and pandas, and the weekly pattern from our decomposition beside the average pattern from STL. Our column must agree with statsmodels. Pandas uses its own formula. If lag 7 is above lags 1 to 3, the week matters more than nearness. If all lags are high, the slow change of level over the year is doing the work, and you should look at the remainder after decomposition before you say anything about the week.

**Second, it repeats section 1 on real data.** It hides random days, about one in five, and fills each from the known days around it. Nobody could use this method for a forecast.

**Third, it makes real forecasts.** It stands on 13 different days in the last 364 days, 28 days apart. Each time it forecasts the next 28 days with all three methods, using only values up to that day. One start could be a lucky one, so we take several. Lesson 4.21 turns this into a proper method.

> Run it yourself: `python code/time_series_lab.py data/day.csv`

How to read it:

- **Compare the filled gaps with the real forecasts.** If the first MAE is much lower, that gap is what a random split would have hidden from you.
- **Seasonal naive below naive** means that the weekly pattern is worth copying. If the two are close, the weekly pattern is small next to the slow changes and the noise, and a weekly model has little to gain.
- **Drift** depends on the start date. Look at the rows one by one. In spring and in autumn, ask which two days its slope hangs on.

## 9. Where it breaks

**The centred average.** A centred 7-day mean for day 6 contains days 7, 8 and 9:

![A centred window reaches into days that are not known yet, a trailing window does not](../images/centred-and-trailing.svg)

It is right for describing the past. As a model feature it is a leak. When you build the training table, all the days are known, so the column looks perfect. On the live system the last three values cannot exist. The same goes for the trend, the remainder and the output of STL over the whole series.

The safe choice is a **trailing** mean, which only looks back. It is late, though. A mean of the last 7 days describes the middle of its window, 3 days ago. In the example of section 3, the trailing mean of the first three values is 11 on a day when the trend is already 12. That delay is the honest price.

**The year in a short series.** With two years of data, every season of the year appears twice. You cannot separate "this summer was high because of growth" from "this summer was high because the weather was good".

**A season that moves.** Easter and many school holidays change their date. They are known in advance but do not repeat every 365 days. Handle them as calendar columns ([lesson 4.24](24-boosting-for-forecasts.md)), not as a season.

## Exercises

**1. By hand.** For the series 3, 5, 4, 8 write down the naive, seasonal naive (season 2) and drift forecasts for the next three steps. (Answer: 8, 8, 8. Then 4, 8, 4. The slope is 5/3, so drift gives 9.67, 11.33, 13.)

**2. By hand.** Compute $r_1$ of 1, 2, 3, 4, 5. The series is perfectly predictable, so why is the answer not 1? (Answer: the deviations are -2, -1, 0, 1, 2 and their squares add up to 10. Neighbours give $2 + 0 + 0 + 2 = 4$, so $r_1 = 0.4$. The formula measures how alike neighbours are around one fixed mean, and a trend has no fixed mean. On a longer line it comes close to 1. The pandas version gives 1 here.)

**3. Copy last year.** `seasonal_naive(history, 28, 364)` copies the same time last year. Why 364 and not 365? Add it to the lab. (Answer: 364 is 52 weeks exactly, so a Saturday is copied from a Saturday. It gets the time of year right but misses all growth since then. Forecasts that are too low at most starts point to growth.)

**4. Make a leak.** Generate 200 values of pure noise. Predict each value from (a) the centred 7-day mean and (b) the mean of the 7 days before it, with a straight line fitted on the first 150 values. Which one seems to work, and why is that impossible? (Answer: only the centred one, because the value itself is one of the seven numbers in its own feature.)

## Check yourself

<details>
<summary>Why does a random split give a false score on a time series?</summary>

The training set then holds days on both sides of each test day, so the model fills a gap. A real forecast only has the past.
</details>

<details>
<summary>The autocorrelation at lag 1 is 0.3 and the series is stationary. Is the naive forecast a good baseline?</summary>

No. It has a squared error of 2(1 - 0.3) = 1.4 times the variance. The plain mean has about 1, so it is the stronger baseline. Check the seasonal lag too.
</details>

<details>
<summary>A colleague adds "trend from STL" as a feature, and the backtest gets much better. What do you ask?</summary>

Was STL run on the whole series, or again at each forecast date with only the days known then? On the whole series, each trend value contains later days, and the gain is a leak.
</details>

## Summary

- Order carries information. Train on the past and test on later days. A random split measures how well you fill gaps.
- If the swings grow with the level, take logs.
- Autocorrelation says how alike days are that lie $k$ steps apart. Copying from $k$ steps back beats the mean only when it is above 0.5.
- Naive, seasonal naive and drift each fit one kind of world. They are the numbers to beat in the next lessons.
- A centred average contains the future. Use it to look, never as a feature.

**Next: [4.21 Testing a Forecast](21-testing-a-forecast.md).** We tried 13 start days and took a mean. How many do we need, how far ahead should each one look, and what does "better than naive" really mean?

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, third edition. Free online. [Time series components](https://otexts.com/fpp3/components.html), [simple methods](https://otexts.com/fpp3/simple-methods.html) and [stationarity](https://otexts.com/fpp3/stationarity.html).
- [STL in statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.tsa.seasonal.STL.html) and [acf](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.acf.html).
- Cleveland, Cleveland, McRae and Terpenning, *STL: A Seasonal-Trend Decomposition Procedure Based on Loess* (1990), Journal of Official Statistics 6, 3 to 73.
