# 4.22 Exponential Smoothing

In lesson 4.21 you had to choose: average the last four weeks, or all weeks? Both are crude. One forgets everything after a fixed date, the other never forgets. **Exponential smoothing** lets old values fade out slowly. The idea fits in one line of code, and with a trend and a season added it becomes Holt-Winters, a method that is cheap, easy to explain and a serious opponent for larger models.

By the end you will be able to:

- show where the weights come from and choose how fast they fade
- write simple smoothing, Holt and Holt-Winters as "forecast, look at the error, correct"
- explain why a trend is often damped
- check your code against a library, and find out who is right when they differ
- say when smoothing will fail

**You need:** [lesson 4.21 (backtests)](21-testing-a-forecast.md). **Time:** about 2 hours with the lab.

The code is in [`code/smoothing_lab.py`](../code/smoothing_lab.py). It uses the same `day.csv` as lesson 4.20.

## 1. The problem

A shop forecasts tomorrow with the mean of the last 7 days. It sells about 100 a day. One day a tour bus stops, and it sells 170.

- The next day, the forecast jumps by $70/7 = 10$, to 110.
- It stays 10 too high for seven days.
- On the eighth day it drops back to 100. Nothing happened in the shop that day. The bus day just fell out of the window.

The 7-day mean treats yesterday and last week exactly alike, and treats the day before last week as if it had never been. Its forecast moves for two reasons: because something new came in, and because something old dropped out. The second reason makes no sense to anybody who has to act on it.

We want weights that are largest for yesterday and shrink smoothly, without an edge.

## 2. Simple smoothing: one level

Keep one number, the **level** $\ell$: our current idea of a normal day. When a new value $y_t$ arrives, move the level part of the way towards it:

$$
\ell_t = \alpha\, y_t + (1 - \alpha)\,\ell_{t-1}
$$

$\alpha$ (alpha) is a setting between 0 and 1. The forecast for every future day is the last level, a flat line. This method knows no trend and no season.

### Work one out by hand

Take $\alpha = 0.5$ and a starting level of 10. The new values are 14 and 16.

- After 14: $0.5 \times 14 + 0.5 \times 10 = 12$.
- After 16: $0.5 \times 16 + 0.5 \times 12 = 14$.

The forecast for tomorrow, and for any later day, is 14.

### Where are the weights?

The rule only uses the last level. But that level contains the one before it, and so on. Put the formula into itself:

$$
\ell_t = \alpha y_t + (1-\alpha)\big[\alpha y_{t-1} + (1-\alpha)\ell_{t-2}\big]
= \alpha y_t + \alpha(1-\alpha) y_{t-1} + (1-\alpha)^2 \ell_{t-2}
$$

Go on until the start:

$$
\ell_t = \sum_{k=0}^{t-1} \alpha(1-\alpha)^k\, y_{t-k} + (1-\alpha)^t\,\ell_0
$$

Check it on our example: $0.5 \times 16 + 0.25 \times 14 + 0.25 \times 10 = 8 + 3.5 + 2.5 = 14$. The same number.

So the value that is $k$ days old has the weight $\alpha(1-\alpha)^k$. Each day back multiplies the weight by the same factor, and this is why it is called *exponential*. The weights and the share of the starting level always add up to 1. We never have to store the past. One number holds all of it.

![Weights of a 7-day mean and of exponential smoothing](../images/weights.svg)

### What does alpha mean?

- $\alpha = 1$: the level is the last value. This is the naive forecast.
- $\alpha$ close to 0: the level hardly moves. This is close to a fixed mean.

So $\alpha$ is a dial between two of the baselines from lesson 4.20. To give it a meaning in days, compare average ages. The values in a mean of the last $n$ days are on average $(n-1)/2$ days old. With exponential weights, the average age is $(1-\alpha)/\alpha$. Set them equal and solve:

$$
\alpha = \frac{2}{n + 1}
$$

A 7-day mean matches $\alpha = 2/8 = 0.25$. Both look back 3 days on average. But the exponential version gives 25% to yesterday instead of 14%, and still listens a little to day 10.

Now the tour bus. With $\alpha = 0.25$ the forecast rises by $0.25 \times 70 = 17.5$, then by 13.1, then by 9.8, and fades. The first jump is larger than with the 7-day mean. That is the price of listening to yesterday. But there is no second jump.

## 3. The same rule, seen as a correction

Write the rule in another order. The forecast for day $t$ was $\ell_{t-1}$, so its error is $e_t = y_t - \ell_{t-1}$. Then

$$
\ell_t = \ell_{t-1} + \alpha\, e_t
$$

**Forecast, look at the error, correct by a share of it.** In the example: the forecast is 10, the value is 14, the error is 4, and half of it gives 12. In code:

```python
def smooth_level(series, alpha, level):
    levels = []
    for value in series:
        level = level + alpha * (value - level)
        levels.append(level)
    return np.array(levels)
```

This form helps in three ways. It shows what $\alpha$ decides: how much of a surprise is news and how much is noise. It makes the next two extensions easy. And it shows how the uncertainty grows. If this model is right, every future error $e$ shifts the level by $\alpha e$ for good. After $h$ days the variance is

$$
\sigma^2\big[1 + (h-1)\alpha^2\big]
$$

At $\alpha = 0.5$ and 28 days that is $1 + 27 \times 0.25 = 7.75$ times the one-day variance, so the typical error is 2.8 times as large. At $\alpha = 0.1$ it is only 1.27 times the variance. The forecast is the same flat line in both cases, but the first one deserves far less trust. [Lesson 4.25](25-forecast-ranges.md) is about such ranges.

## 4. Holt: add a trend

Simple smoothing is always late when the series climbs. Suppose the values rise by $b$ every day. The level must also rise by $b$ a day to keep up, and it only moves when there is an error: $\alpha e = b$. So it settles at an error of

$$
e = \frac{b}{\alpha}
$$

With $b = 2$ and $\alpha = 0.25$, the forecast stays 8 units too low, day after day. More data does not help.

Holt's method adds a second number, the **trend** $b_t$, the change per day:

$$
\begin{aligned}
\ell_t &= \alpha y_t + (1-\alpha)(\ell_{t-1} + b_{t-1}) \\
b_t &= \beta(\ell_t - \ell_{t-1}) + (1-\beta)\,b_{t-1}
\end{aligned}
$$

The forecast for $h$ days ahead is $\ell_t + h\,b_t$. The first line is the old rule, but the level first moves on by the trend. The second line smooths the change of the level in the same way, with its own setting $\beta$.

As corrections it is shorter. The forecast was $\ell_{t-1} + b_{t-1}$, and the first line says $\ell_t = \ell_{t-1} + b_{t-1} + \alpha e_t$. Put that into the second line:

$$
b_t = \beta(b_{t-1} + \alpha e_t) + (1-\beta)b_{t-1} = b_{t-1} + \alpha\beta\, e_t
$$

One error, two corrections.

**By hand.** Take $\alpha = \beta = 0.5$, level 10, trend 2. The new value is 14.

- The forecast was $10 + 2 = 12$, so the error is 2.
- Level: $12 + 0.5 \times 2 = 13$.
- Trend: $2 + 0.25 \times 2 = 2.5$.
- The next forecasts are $13 + 2.5 = 15.5$ and $13 + 5 = 18$.

### Damping

Holt's line goes on for ever. Few real things do. Hyndman and Athanasopoulos write that methods with a constant trend tend to forecast too high, above all at long horizons ([source](https://otexts.com/fpp3/holt.html), checked 2026-12-23). So we let the trend fade by a factor $\phi$ (phi) every day:

$$
\hat y_{t+h} = \ell_t + (\phi + \phi^2 + \dots + \phi^h)\,b_t
$$

The sum in brackets never gets above $\phi/(1-\phi)$. With $\phi = 0.8$ that is 4: the forecast climbs by at most four more days' worth of trend and then goes flat. The same source usually keeps $\phi$ between 0.8 and 0.98.

**By hand**, with the same numbers and $\phi = 0.8$. The trend fades before we use it: $0.8 \times 2 = 1.6$. The forecast was 11.6 and the error is 2.4. The level becomes $11.6 + 1.2 = 12.8$ and the trend $1.6 + 0.25 \times 2.4 = 2.2$. The next forecasts are $12.8 + 0.8 \times 2.2 = 14.56$ and $12.8 + 1.44 \times 2.2 = 15.97$. However far you look, the forecast stays below $12.8 + 4 \times 2.2 = 21.6$. Without damping it would pass 21.6 on the fourth day.

## 5. Holt-Winters: add a season

For a week we keep seven more numbers, one per weekday: how far that day lies above or below the level. A day's forecast is level plus trend plus the number for its weekday, $s_{t-m}$, where $m = 7$ is the length of the season. After the error, all three parts are corrected:

$$
\begin{aligned}
e_t &= y_t - (\ell_{t-1} + b_{t-1} + s_{t-m}) \\
\ell_t &= \ell_{t-1} + b_{t-1} + \alpha e_t \\
b_t &= b_{t-1} + \alpha\beta e_t \\
s_t &= s_{t-m} + \gamma e_t
\end{aligned}
$$

Monday's error corrects only Monday's number. So each weekday number is updated once a week and learns slowly.

**By hand**, with a season of 2 steps. Level 20, trend 1, season numbers +3 and -3. Settings $\alpha = 0.5$, $\beta = 0.2$, $\gamma = 0.4$. It is the turn of +3, and the value is 26.

- Forecast: $20 + 1 + 3 = 24$. Error: 2.
- Level: $21 + 0.5 \times 2 = 22$. Trend: $1 + 0.1 \times 2 = 1.2$. Season: $3 + 0.4 \times 2 = 3.8$.
- Next step: $22 + 1.2 - 3 = 20.2$. The step after it: $22 + 2.4 + 3.8 = 28.2$.

Level and season together took $0.5 + 0.4 = 0.9$ of the error. If $\alpha + \gamma$ were above 1, they would overshoot, so we keep $\gamma \le 1 - \alpha$.

This is the additive version. When the weekly swings grow with the level, use the multiplicative one, or take logs first (lesson 4.20).

```python
def holt_winters(series, season, alpha, beta, gamma, phi=1.0):
    level, trend, pattern = start_state(series, season)
    errors = []
    for t in range(season, len(series)):
        base = level + phi * trend
        error = series[t] - (base + pattern[t % season])
        level = base + alpha * error
        trend = phi * trend + alpha * beta * error
        pattern[t % season] += gamma * error
        errors.append(error)
    return (level, trend, pattern), np.array(errors)
```

With `phi=1` there is no damping.

**The start.** The recursion needs a first level, trend and pattern. `start_state` uses the first two weeks. The difference of the two weekly means, divided by 7, is the trend. The first week minus the line through its middle gives the pattern. With small settings a bad start fades slowly, so it matters most for short series.

**The settings.** `fit_settings` looks for the $\alpha$, $\beta$, $\gamma$ and $\phi$ with the smallest sum of squared one-day errors on the *training* data. It tries three starting points, because the search can stop in a poor local minimum. Note what is optimised: one day ahead. If you need 28 days, the best one-day settings are a reasonable choice but not always the best. The backtest at horizon 28 has the last word.

## 6. The library, and a bug worth knowing

In statsmodels:

```python
from statsmodels.tsa.holtwinters import ExponentialSmoothing

model = ExponentialSmoothing(rentals, trend="add", damped_trend=True,
                             seasonal="add", seasonal_periods=7).fit()
model.forecast(28)
```

It estimates the starting values as well as the settings, so its forecasts will differ from ours. For a fair check, we give both the same start and the same fixed settings (`initialization_method="known"`, `optimized=False`). Then all the numbers should agree to rounding.

`compare_with_statsmodels` first compares the one-step errors over the whole series. If those agree, the two recursions are the same. Then it compares the next 7 forecasts, one by one. Depending on your version, you will see six that agree and a **seventh that does not**.

Which one is wrong? Read the source. In statsmodels 0.14.6 and 0.15.0, the line that prepares the future season numbers starts one place too early. It writes over the last weekday number with the one from a week before. So the forecast for exactly one season ahead, and for 14, 21 and 28 days, misses the last correction. It is off by $\gamma$ times the last error. Someone had [reported it](https://github.com/statsmodels/statsmodels/issues/9538) with a small example, and the development version on GitHub already has the corrected line. On 2026-12-23, 0.15.0 was the newest release.

The effect is small when $\gamma$ or the last error is small. The lesson is larger than the bug:

- Compare forecasts **step by step**. An average difference would have hidden this.
- When you and a library disagree, do not assume that you are wrong, and do not assume that you are right. Work out a case by hand. The formulas in section 5 decide it.

For many series, `AutoETS` in `statsforecast` tries the different versions (additive or multiplicative, with or without trend, damped or not) and chooses one. ETS stands for error, trend, season. For ranges around the forecast, use a tool that gives them, or the methods of lesson 4.25.

## 7. The lab

**What is compared.** Holt-Winters with and without damping, against seasonal naive and the mean of the last four same weekdays. The second one is the opponent to watch: it also averages and has a weekly pattern, but it has nothing to fit.

**On which data.** The last 364 days of the bike data, with rolling origins at horizons 7 and 28, exactly as in lesson 4.21.

**How it stays honest.** At every origin, the start values and the settings are fitted again on the days before the cut. We use all the days up to there (a growing window).

**Which score.** MAE, bias, MASE, the ratio to seasonal naive, and a 95% range for the difference in MAE, from blocks of 28 days.

> Run it yourself: `python code/smoothing_lab.py data/day.csv`

It fits two models at each of 65 origins in plain Python, so give it some time. How to read the result:

- **The settings on the first year.** A large $\alpha$ means that the level jumps around and only the newest days count. A $\beta$ near 0 means a steady trend. A $\gamma$ near 0 means that the weekly pattern hardly changes. A $\phi$ at its upper limit, 0.98, means that the fit would like no damping.
- **Holt-Winters below seasonal naive, with a range below zero:** averaging away the noise pays. Then compare it with the four-week mean. If the two are about equal, the weights and the trend earn nothing here, and the simpler rule should win.
- **Good at 7 days, poor at 28:** look at the trend first. Compare the damped version. If damping helps mostly at 28 days, the trend was real for a week but not for a month.
- **The bias per origin at horizon 28.** Look for a pattern through the year: too low in spring, too high in autumn. Section 8 explains why this can happen.
- **No gain at all** is a real result. It says that the last weeks hold little more than last week does.

## 8. Where it breaks

**Two seasons at once.** The bikes have a week and a year. Holt-Winters has room for one. We give it the week, so the year has to go somewhere, and it goes into the level and the trend. In spring the model sees sales climb and learns a trend. At the start of summer the climb stops, but the trend does not know that. With a trend of 10 a day, the forecast for day 28 is 280 too high. With $\phi = 0.9$ the sum in brackets is $0.9 + 0.9^2 + \dots + 0.9^{28} = 8.5$, so it is only 85 too high. Damping does not learn the year. It limits the damage.

Could we set the season to 365? Then the model needs 365 starting numbers, each corrected once a year. With two years of data that is mostly noise. Better ways are a decomposition with several seasons (`MSTL` in statsmodels), or a model with calendar columns, as in [lesson 4.24](24-boosting-for-forecasts.md).

**A level shift.** A second shop opens next door and sales fall from 100 to 70, for good. Smoothing sees one surprising day, then another. After $k$ days, a share of $(1-\alpha)^k$ of the gap is still there. With $\alpha = 0.1$ that is $0.9^7 = 48\%$ after a week, and it takes 22 days to close 90% of the gap. A large $\alpha$ adapts fast but follows every bit of noise on normal days. One fixed $\alpha$ cannot do both. If you *know* the date of the shift, use it: start the history there, or correct the older values. An alarm on the running bias helps to find shifts that nobody told you about.

**One strange day.** The tour bus also corrects the trend and that weekday's number. The next forecast for the same weekday is too high because of it, a week later. If you know the reason, replace the value in the training history by a normal one, and write down that you did.

**No room for causes.** Smoothing sees only the series. A price change or a holiday next week does not exist for it. When you know such things in advance, you need a model with features.

**Days with many zeros.** For a spare part that sells twice a month, the level creeps between 0 and 1, and says nothing about when the next sale comes. There are special methods for this, such as Croston's, which smooths the size of a sale and the time between sales separately.

## Exercises

**1. By hand.** Start at level 50 with $\alpha = 0.2$. The values are 60, then 40. Find the level, and check it with the weights. (Answer: 52, then 49.6. The weights give $0.2 \times 40 + 0.16 \times 60 + 0.64 \times 50 = 8 + 9.6 + 32 = 49.6$.)

**2. By hand.** Go on with the Holt example: level 13, trend 2.5, and the next value is 17. What are the next two forecasts? (Answer: the forecast was 15.5 and the error is 1.5. Level $15.5 + 0.75 = 16.25$. Trend $2.5 + 0.25 \times 1.5 = 2.875$. The forecasts are 19.125 and 22.)

**3. Days and alpha.** Which $\alpha$ looks back as far on average as a 28-day mean? After how many days is the weight of a value half of what it was, with $\alpha = 0.25$? (Answer: $2/29 = 0.069$. Solve $0.75^k = 0.5$: $k = \ln 0.5/\ln 0.75 = 2.4$ days.)

**4. Aim at the right horizon.** Change `fit_settings` so that it minimises the error 7 days ahead instead of one. Does the backtest at horizon 7 improve? Which settings move? (Answer: it may or may not. If the range of the difference includes zero, keep the simpler one-step fit. Be careful to use only errors whose target day lies inside the training data.)

**5. Harder.** Plant a level shift: subtract 1,000 from every day in the last 200 days. Plot the bias by origin for the undamped model. How long does it take to recover, and does the fitted $\alpha$ change after the shift? (Answer: after the shift, the errors on those days push the fit towards a larger $\alpha$, and that costs accuracy on calm days.)

## Check yourself

<details>
<summary>Why is it called exponential?</summary>

A value that is k days old has the weight α(1 - α)^k. Every day back multiplies the weight by the same factor.
</details>

<details>
<summary>Simple smoothing with α = 0.2 on a series that climbs by 3 a day. How far behind is it?</summary>

3/0.2 = 15 units, and it stays there. Add a trend.
</details>

<details>
<summary>What does damping do at horizon 1, and at horizon 28?</summary>

At 1 it changes little. At 28 it matters a lot, because the undamped trend is multiplied by 28, and the damped one by at most φ/(1 - φ).
</details>

<details>
<summary>Your Holt-Winters is too high every autumn and too low every spring. Why?</summary>

It has only the weekly season, so the trend carries the yearly one, and it always learns the turn too late. Add calendar columns or a second season.
</details>

<details>
<summary>Your code and a library give different forecasts. What do you do first?</summary>

Give both the same starting values and fixed settings, then compare the one-step errors and each forecast step on its own.
</details>

## Summary

- Smoothing moves the level by a share α of each error. Unrolled, this is a weighted mean whose weights shrink by the same factor every day.
- Holt adds a trend, and Holt-Winters a season. One error corrects all the parts.
- Damp the trend when you look far ahead.
- Fit the settings on the past only, and let the backtest at your real horizon decide.
- It has room for one season and no room for causes. A level shift takes many days to learn.

**Next: [4.23 ARIMA](23-arima.md).** After smoothing, look at the errors. If today's error helps to predict tomorrow's, there is something left to use. ARIMA is built to use it.

## Further reading

- Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*, third edition: [simple smoothing](https://otexts.com/fpp3/ses.html), [trends](https://otexts.com/fpp3/holt.html), [Holt-Winters](https://otexts.com/fpp3/holt-winters.html) and [several seasons](https://otexts.com/fpp3/complexseasonality.html).
- [ExponentialSmoothing in statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.tsa.holtwinters.ExponentialSmoothing.html) and [AutoETS in statsforecast](https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html).
