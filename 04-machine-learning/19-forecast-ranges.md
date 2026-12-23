# 4.19 How Sure Is the Forecast?

A bakery asks for tomorrow's forecast. The model says 42 loaves, so the bakery bakes 42. The model is good, and 42 is right on average. Yet the shop loses money with it, because a missing loaf costs four times as much as a loaf left over.

The bakery needs to know how far the truth may lie from the forecast, and then choose a point on the safe side. This lesson builds such a range, and then tests whether it keeps its promise.

By the end you will be able to:

- turn the costs of too much and too little into the right number to order
- explain quantile loss, and train a model that forecasts a quantile
- build a range from past errors, with a promise that you can prove
- say when that promise fails for time series, and test it

**You need:** lessons [4.15](15-testing-a-forecast.md), [4.17](17-arima.md) and [4.18](18-boosting-for-forecasts.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/intervals_lab.py`](code/intervals_lab.py). It has not been run on the data yet, so this lesson shows no scores.

## 1. What should the bakery bake?

Here are the sales of ten similar days, sorted (example values):

> 31, 34, 36, 38, 40, 41, 43, 46, 50, 61

The mean is 42. A missing loaf costs 4 and a loaf left over costs 1. Try three orders on these ten days.

**Bake 42.** On six days there is bread left: 11 + 8 + 6 + 4 + 2 + 1 = 32 loaves. On four days some are missing: 1 + 4 + 8 + 19 = 32. The cost is $32 \times 1 + 32 \times 4 = 160$, or 16 a day.

**Bake 46.** Left over: 15 + 12 + 10 + 8 + 6 + 5 + 3 = 59. Missing: 4 + 15 = 19. The cost is $59 + 76 = 135$, or 13.5 a day.

**Bake 61.** Nothing is missing and 190 loaves are left: 19 a day.

So more than the mean is better, but not as much as possible.

### Derive the best order

Say we plan $q$ loaves and think about one more. A missing unit costs $u$ (under), a unit left over costs $o$ (over), and $D$ is the demand.

- If demand is above $q$, the extra loaf is sold. We save $u$. This happens with chance $P(D > q)$.
- If demand is $q$ or less, the extra loaf is left. We pay $o$. This happens with chance $P(D \le q)$.

Keep adding loaves while the saving is larger. The best point is where the two are equal:

$$
u\,\big(1 - P(D \le q)\big) = o\,P(D \le q)
\quad\Rightarrow\quad
P(D \le q) = \frac{u}{u + o}
$$

With $u = 4$ and $o = 1$ this is $4/5 = 0.8$. The bakery should bake the number that is enough on 80% of days. That number is called the **0.8 quantile** of demand: 80% of the values lie at or below it.

In our ten days the eighth value is 46. Any order from 46 to 50 costs the same 13.5 here. Each extra loaf there costs 1 on eight days and saves 4 on two days, so the change is zero.

So **the best number to act on is usually not the forecast of the middle.** Only the ratio of the two costs matters, so "about four times as bad" is enough to know.

## 2. A loss that finds a quantile

[Lesson 4.1](01-what-a-model-has-to-beat.md) showed that squared error leads to the mean and absolute error to the median. We now want a loss that leads to any quantile. It is the bakery's cost, scaled so that the two prices add up to 1.

For a quantile $\tau$ (say 0.9), a truth $y$ and a forecast $f$:

$$
L_\tau(y, f) =
\begin{cases}
\tau\,(y - f) & \text{if the truth is above the forecast} \\
(1 - \tau)\,(f - y) & \text{if the truth is below it}
\end{cases}
$$

This is the **quantile loss**, also called pinball loss.

**By hand.** Take $\tau = 0.9$ and a truth of 50.

- Forecast 40 is too low by 10 and costs $0.9 \times 10 = 9$.
- Forecast 60 is too high by 10 and costs $0.1 \times 10 = 1$.

The same miss costs nine times as much on one side, so a model that wants a small loss moves up until only about one truth in ten lies above it. The proof is the one from section 1 with $u = \tau$ and $o = 1 - \tau$: the balance point is $\tau / (\tau + 1 - \tau) = \tau$.

With $\tau = 0.5$ this is half the absolute error, and we are back at the median.

In code, one line covers both cases, because the maximum picks the positive term:

```python
gap = y - forecast
loss = np.maximum(level * gap, (level - 1) * gap)
```

scikit-learn has the same loss as [`mean_pinball_loss`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_pinball_loss.html), where the quantile is called `alpha`.

### From a loss to a model

Any model that can minimise this loss can forecast a quantile. Gradient boosting needs only its gradient, as in [lesson 4.9](09-gradient-boosting.md): the slope is $-\tau$ for rows above the forecast and $1 - \tau$ for rows below. In scikit-learn it is `HistGradientBoostingRegressor(loss="quantile", quantile=0.9)`.

Train one model for the 0.1 quantile and one for the 0.9 quantile. Between them lies an **80% range**: 10% of truths should fall below it and 10% above.

The width can change from row to row: wider on Saturdays, say, if they are harder to forecast. But nothing guarantees the 80%. A flexible model follows its **training** rows too closely ([lesson 4.6](06-overfitting-and-regularization.md)), and then its ranges are too narrow for new ones.

## 3. The range that ARIMA gives you

ARIMA and exponential smoothing come with ranges for free. In lesson 4.17 the error variance of an AR(1) forecast grew with each step: 1, then 1.36, then 1.4896. If the errors follow a normal curve, 80% of them lie within 1.28 standard deviations. So the half-width is 1.28 at step 1, $1.28 \times \sqrt{1.36} = 1.49$ at step 2 and $1.28 \times \sqrt{1.4896} = 1.56$ at step 3.

The range widens with the distance, as it should. In statsmodels:

```python
forecast = model.get_forecast(28)
low_high = forecast.conf_int(alpha=0.2)      # alpha is the share outside
```

But this trusts a lot: the model is the right one, its fitted numbers are exact, the errors follow a normal curve, and their size stays the same all year. None of these is quite true. Hyndman and Athanasopoulos say that [ARIMA ranges tend to be too narrow](https://otexts.com/fpp3/arima-forecasting.html), because only the variation in the errors has been counted (checked on 2026-12-23).

## 4. Let past errors set the width

A simpler idea is to assume that the next forecast will be wrong in the same way as past ones. This is called **conformal prediction**.

Take nine past forecasts that were made honestly, before the truth was known. Write down each absolute error and sort them:

> 1, 2, 2, 3, 3, 4, 5, 6, 9

Now the next forecast is 40. We want a range that holds the truth with a chance of at least 80%.

### Why a rank gives a promise

Put the next, unknown error beside the nine known ones. If none of the ten is special, it is equally likely to be the smallest, the second smallest, and so on up to the largest. Each place has a chance of $1/10$.

![Nine past errors leave ten places for the next one, and eight of them are inside](images/19-ten-places.svg)

So the chance that the new error is among the eight smallest of the ten is $8/10$. Then it is not larger than the eighth value in our list, which is 6. The range is therefore $40 - 6$ to $40 + 6$, or **34 to 46**.

In general, with $n$ past errors and a wanted coverage $c$, take the error at rank

$$
k = \lceil (n + 1)\,c \rceil
$$

where $\lceil\ \rceil$ means "round up". The chance of being inside is at least $k/(n+1)$, and that is at least $c$. Here $k = \lceil 10 \times 0.8 \rceil = 8$. (Equal errors, such as our two 2s, can only raise the chance.)

The $n + 1$ matters. With $n = 10$ errors, a careless person takes 80% of ten, the eighth. The new error has eleven places, so the promise would be only $8/11 = 0.727$. The rule gives $\lceil 8.8 \rceil = 9$, and $9/11 = 0.818$.

With 3 errors, $\lceil 4 \times 0.8 \rceil = 4$, and there is no fourth error. You know too little, and the only honest width is infinity.

```python
def conformal_width(errors, coverage=0.8):
    errors = np.sort(np.asarray(errors, float))
    if np.isnan(errors).any():
        raise ValueError("an error is missing (NaN)")
    rank = math.ceil(round((len(errors) + 1) * coverage, 9))
    return float(errors[rank - 1]) if rank <= len(errors) else math.inf
```

The inner `round` removes tiny arithmetic errors, so that 7.000000000000001 is not rounded up to 8. We used no normal curve, and nothing about how the forecast was made.

### One side only

The bakery needs one number that is enough 80% of the time. Use **signed** errors, truth minus forecast. Suppose the nine errors above were

> -6, -4, -3, -2, 1, 2, 3, 5, 9

The eighth value is 5, so the order is $40 + 5 = 45$. The same function does it, because it only sorts and picks a rank.

Do not use the top of the 80% range, 46, for this. That range leaves out 20% on **two** sides. If both sides are alike, its top is near the 0.9 quantile, not the 0.8 quantile.

### Ranges with different widths

So far every range has the same width. To change that, let the quantile models give a low and a high limit, and measure how far each past truth lay **outside**:

$$
e = \max(\text{low} - y,\; y - \text{high})
$$

If the limits were 36 and 44, a truth of 47 has $e = 3$. A truth of 40 has $e = -4$: it was inside, 4 away from the nearest limit. Suppose nine such values are -4, -3, -2, -1, 0, 1, 2, 3, 5. The eighth is 3, so we widen the next range by 3 on each side. A negative value would shrink it.

The models decide where ranges should be wide, and the past errors decide how wide they must be overall. This is called **conformalised quantile regression**.

## 5. The promise needs a condition

The proof assumed that none of the ten is special. The exact word is **exchangeable**: shuffling the errors would not change how likely the list is.

Time series break this in several ways:

- **Errors grow with the distance.** An error at day 28 is not like one at day 1. The fix is easy: keep one list per step.
- **The level grows.** Errors from a shop's small days are too small for its big ones. Divide each error by the level at that time, then multiply back.
- **Seasons differ.** Widths learned from quiet summer weeks are wrong for December.
- **Neighbours are alike.** A storm makes several forecasts wrong at once, so 28 errors from one month carry much less information than 28 separate ones.

[Barber and others](https://arxiv.org/abs/2202.13415) bound the loss of coverage when errors are not exchangeable, and [Barber and Pananjady](https://proceedings.mlr.press/v313/barber26a.html) study why the plain method can still work for series whose neighbours are alike. So it is not useless for time series. But the promise is no longer free, and **you have to measure it**.

### Errors you were allowed to know

Suppose you forecast 28 days ahead, once a week, and today you want the width for day 28. The forecast from last week also had a day 28, but that day has not happened yet. The newest day-28 error that you know comes from four weeks ago.

If you use all earlier forecasts anyway, the width has seen the future, and your test can look better than real life. The function `known_widths` in the script keeps an error only if its day lies before the day of the new forecast:

```python
errors[cuts + step < cuts[k], step]      # cuts[k]: the first unknown day at origin k
```

`errors` has one row per origin (the day a forecast was made) and one column per step.

## 6. How to score a range

**Coverage** is the share of truths that fell inside. For an 80% range it should be near 0.8.

Coverage alone is easy to cheat. Say "between zero and a billion" on eight days of ten and "exactly 7" on the other two. You get 80% and nobody learns anything. So always report the **mean width** beside it.

What if one method is narrower but misses more often? The **range score** (also called the interval score or Winkler score) is the width plus a fine for each unit outside. For an 80% range, the share outside is 0.2 and the fine is $2/0.2 = 10$ per unit:

$$
\text{score} = (\text{high} - \text{low}) + \frac{2}{1 - c} \times (\text{distance outside})
$$

**By hand**, for the range 34 to 46:

- Truth 40 is inside. The score is 12.
- Truth 49 is 3 outside. The score is $12 + 10 \times 3 = 42$.
- The wider range 30 to 50 scores 20 for both truths.

The fine is not arbitrary. Add the quantile loss of the low limit at 0.1 and of the high limit at 0.9. For a truth inside, that is $0.1 \times (y - \text{low}) + 0.1 \times (\text{high} - y)$, which is 0.1 times the width. For a truth $m$ above the high limit it is $0.1 \times (\text{width} + m) + 0.9\,m = 0.1 \times \text{width} + m$. Multiply by 10 and you have the range score. So the true 0.1 and 0.9 quantiles get the best score on average.

### How exact is a measured coverage?

Suppose the true coverage is 0.8 and you check 50 independent days. The standard error is $\sqrt{0.8 \times 0.2 / 50} = 0.057$, so a measured value between about 0.69 and 0.91 is no surprise. Days from the same month are not independent, so the real uncertainty is larger still.

## 7. The tools people use

You have met two already: `conf_int` in statsmodels, and `loss="quantile"` in scikit-learn. For conformal ranges, [MAPIE](https://mapie.readthedocs.io/en/stable/) works with scikit-learn models (version 1.6.0 on PyPI, checked on 2026-12-23). For rows that are not a time series:

```python
from mapie.regression import SplitConformalRegressor

ranger = SplitConformalRegressor(model, confidence_level=0.8, prefit=True)   # model is already fitted
ranger.conformalize(X_past, y_past)
points, limits = ranger.predict_interval(X_new)     # limits has shape (rows, 2, levels)
```

`X_past` must be rows that the model did not see in training. On training rows the errors are too small. For time series MAPIE has a separate `TimeSeriesRegressor`. One of its two methods, "aci", is short enough to explain here.

### A range that corrects itself

**Adaptive conformal inference** ([Gibbs and Candès](https://arxiv.org/abs/2106.00170)) watches its own misses. We want 20% outside. Keep a value $a$, starting at 0.2, and build each range with coverage $1 - a$. After each day, change $a$ with a small step, here 0.05:

- After a miss: $a = 0.2 + 0.05 \times (0.2 - 1) = 0.16$. The next range aims at 84%, so it is wider.
- After a hit: $a = 0.2 + 0.05 \times (0.2 - 0) = 0.21$. The next range aims at 79%, a little narrower.

A miss moves $a$ by $-0.04$ and a hit by $+0.01$. The two balance at four hits for each miss, which is 80% coverage. The price is delay: it reacts after the misses, and for day 28 it learns four weeks late.

## 8. The lab

The lab puts five kinds of range on daily Bike Sharing counts, all from the same origins.

**Data:** `day.csv` from the [UCI Bike Sharing page](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (CC BY 4.0). Put it in `code/data/`. We use only the date and `cnt`, because the weather of a future day is not known in advance.

- **naive + past errors**, the baseline: seasonal naive with a conformal width per step
- **ARIMA, own range**: the model's formula
- **ARIMA + past errors**: the same centre with a conformal width per step
- **quantile boosting**: from the 0.1 to the 0.9 model
- **boosting + past errors**: the same limits, moved by the conformal step

**How the test stays honest.**

- The first forecast is made after 364 days, then one each week, always for the next 28 days. Every model is fitted again at each origin, on the past only.
- The first 20 origins only supply past errors. The scored forecasts run from May to December 2012.
- Each width uses only errors that were known on that day (`known_widths`).
- The settings are fixed in the script. If you tune them on these origins, you need new data for the final number.

The boosting models predict the **distance from the last 7-day mean**, because trees cannot go above the values they were trained on (lesson 4.18).

**What is reported.** Coverage, mean width and range score, then coverage per week ahead and per calendar month. The difference in range score against the baseline has a 95% range from `paired_range` ([lesson 4.7](07-cross-validation.md)). Origins from the same four weeks are kept in one group, since their test days overlap. Neighbouring groups still share some days, so read that range as too narrow.

> Run it yourself: `python intervals_lab.py check`, then `python intervals_lab.py data/day.csv` (from `code/`)

The first command checks the hand sums, without data.

### How to read it

**Start with coverage by week ahead.** If ARIMA's own range starts well and falls after week 1, its formula underestimates how fast the doubt grows. If it is low everywhere, the errors are larger than the model believes. If "ARIMA + past errors" is closer to 0.8, the past errors repaired the width. If it is not, the past was a poor guide to these months.

**Then look at the months.** An overall 0.80 can be made of 0.95 in quiet months and 0.50 in a hard one. One month has few days, so small differences mean nothing.

**Then compare the scores.** If the range of a score difference includes zero, you have not shown that the method beats the baseline. Then use the baseline: it needs no training, and you can explain it in a sentence. If the difference lies wholly above zero, the method is worse, whatever its coverage says.

## 9. Where it breaks

**Right on average, wrong every December.** Coverage is an average over all days. Always split it by season, by distance, and by the group that somebody plans for. If one group is bad and has enough errors, give it its own list.

**Crossing quantiles.** The 0.1 and 0.9 models are trained separately. Nothing stops the first from giving 52 and the second 49 on the same row. Sort the two values, as the lab does, and count how often it happens.

**Eighty percent of days is not eighty percent of months.** An 80% range for each day does not hold a whole path of 28 days with a chance of 80%. If the days were independent, the chance would be $0.8^{28}$, about 0.2%. Real days move together, so it is higher, but it can never be above 80%.

**The rare event.** A width from 50 past errors has never seen a strike or a closed bridge.

## Exercises

**1. Other costs.** A pharmacy says that a missing pack is nine times as bad as a pack left over. Which quantile should it order? On the ten sales of section 1, which orders are best?

**2. Ranks.** Ten past absolute errors are 2, 3, 3, 5, 7, 8, 10, 12, 15, 20. Find the conformal width for 80%, 90% and 95% coverage.

**3. Range score.** Method A always says 90 to 110, and method B says 70 to 130. Both claim 80%. The truths are 100, 115, 80 and 105. Compute coverage and mean range score. Then change the 80 to 75 and do it again.

<details>
<summary>Answers</summary>

1. $9/(9+1) = 0.9$. The ninth value is 50 and the tenth is 61, so any order from 50 to 61 is equally good on these ten days.
2. For 80%: $\lceil 11 \times 0.8 \rceil = \lceil 8.8 \rceil = 9$, width 15. For 90%: $\lceil 9.9 \rceil = 10$, width 20. For 95%: $\lceil 10.45 \rceil = 11$, and there are only ten errors, so the width is infinite.
3. A covers 2 of 4. Its scores are 20, $20 + 50 = 70$, $20 + 100 = 120$ and 20, with mean 57.5. B covers all 4 and scores 60 each time. A is slightly better on the score, because its ranges are much narrower and its misses are small. With 75, the third score of A is $20 + 150 = 170$, its mean is 70, and B wins. Four days are far too few to choose.
</details>

## Check yourself

<details>
<summary>Your forecast is unbiased. Why can it still be the wrong number to order?</summary>

Unbiased means right on average. If a shortage costs more than a surplus, the cheapest order is a higher quantile, u/(u + o), and not the middle.
</details>

<details>
<summary>What does conformal prediction not promise?</summary>

It does not promise coverage for each season, group or single day, and without exchangeable errors even the average is not guaranteed.
</details>

## Summary

- The cost of too little and too much decides which number to use: the quantile $u/(u + o)$. For four to one that is 0.8.
- Quantile loss leads a model to that quantile. It gives ranges that can change in width, but with no guarantee.
- Conformal prediction takes the width from past errors at rank $\lceil (n+1)c \rceil$. The promise holds if the errors are exchangeable, and time series often break that.
- Use one list of errors per step, and only errors that were known at the time.
- Report coverage and width together, split by distance and by season, beside a simple baseline.

**Next: [4.19b Deep learning for forecasts](19b-deep-learning-for-forecasts.md).** One network for thousands of series: when it helps, and when a simple forecast still wins. It needs lessons 5.1 to 5.9, so you may go on to [4.20 Project 2](20-project-load-forecast.md) and come back.

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, [section on prediction intervals](https://otexts.com/fpp3/prediction-intervals.html).
- Barber, Candès, Ramdas and Tibshirani, [*Conformal Prediction Beyond Exchangeability*](https://arxiv.org/abs/2202.13415). Includes electricity data.
