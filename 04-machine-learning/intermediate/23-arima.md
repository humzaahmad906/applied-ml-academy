# 4.23 ARIMA

Exponential smoothing keeps a level and moves it after every error. But if the errors it leaves behind follow a pattern, that pattern is a forecast you did not make.

**ARIMA** is a family of models that describes such patterns directly. It has three parts: a regression on past values, a step that removes slow movement, and a correction for past errors.

By the end you will be able to:

- fit and use a regression of a series on its own past
- say when to model the changes instead of the values, and when not to
- read an autocorrelation table and suggest a first model
- choose an order with AICc, then test it with rolling origins
- explain what the range around an ARIMA forecast leaves out

**You need:** lesson 4.20 (autocorrelation), lesson 4.21 (rolling origins), lesson 4.22 (exponential smoothing) and lesson 4.4 (least squares). **Time:** about 3 hours with the lab.

The code is in [`code/arima_lab.py`](../code/arima_lab.py).

## 1. The problem: errors that remember

Say a smoothing model made these six one-day errors (truth minus forecast), an example made up for this page:

$$
2,\; 3,\; 1,\; -1,\; -3,\; -2
$$

Their mean is 0, so the model is right on average. But errors of the same sign sit together.

Measure it with the lag 1 autocorrelation from [lesson 4.20](20-time-series-basics.md). The sum of squares is $4 + 9 + 1 + 1 + 9 + 4 = 28$. The products of neighbours are $6 + 3 - 1 + 3 + 6 = 17$. So

$$
r_1 = \frac{17}{28} = 0.607
$$

If that is real, we can use it: the last error was -2, so the next one is probably negative too. But with six values we cannot tell. For $n$ values of pure noise, about 95% of the autocorrelations fall within $\pm 1.96/\sqrt{n}$. For $n = 6$ that band is $\pm 0.80$, and 0.607 is inside it. For $n = 100$ it is $\pm 0.196$, and 0.607 would be far outside.

The habit to take from this: **after fitting any forecasting model, look at the autocorrelation of its errors, and compare it with the band.** Errors without a pattern are called **white noise**, and that is what we want to be left with.

## 2. AR: a regression on the past

The simplest way to use the past is to put it in a regression. In an **autoregressive** model of order 1, or AR(1), today is a constant plus a share of yesterday plus a new shock:

$$
y_t = c + \phi\, y_{t-1} + \varepsilon_t
$$

$\varepsilon_t$ (epsilon) is white noise with variance $\sigma^2$. $\phi$ (phi) says how much of yesterday carries over. AR(2) adds a term $\phi_2\, y_{t-2}$, and so on. The number of past values is called **p**.

This is the linear regression of [lesson 4.4](../beginner/04-linear-regression.md). The label is today's value, the feature is yesterday's, and least squares fits it.

### Forecasting several days

Take a model with known numbers: $c = 2$ and $\phi = 0.6$. The last value is 10. The best guess for the next shock is 0. For day two we do not have day one yet, so we use its forecast:

- day 1: $2 + 0.6 \times 10 = 8$
- day 2: $2 + 0.6 \times 8 = 6.8$
- day 3: $2 + 0.6 \times 6.8 = 6.08$

The forecast sinks by less each day. It stops at the value that maps to itself: $\mu = c + \phi\mu$, so

$$
\mu = \frac{c}{1 - \phi} = \frac{2}{0.4} = 5
$$

Subtract $\mu$ from both sides of the model and you see the whole behaviour at once:

$$
\hat{y}_{t+h} - \mu = \phi^h\,(y_t - \mu)
$$

We start 5 above the mean, and after three days we are $0.6^3 \times 5 = 1.08$ above it. That is 6.08, as before.

This only settles down if $\phi$ is between -1 and 1. Then the series always comes back to its mean, and it is called **stationary**: its mean, its spread and its autocorrelations stay the same over time. If $\phi = 1$ and $c = 0$, today is yesterday plus noise. That is a **random walk**. It has no mean to come back to, and its best forecast is the last value.

### How sure is the forecast?

One day ahead, we are wrong by one shock, with variance $\sigma^2$. Two days ahead we are wrong by the second shock plus $\phi$ times the first. Shocks are independent, so their variances add:

$$
\text{Var}_h = \sigma^2\left(1 + \phi^2 + \phi^4 + \dots + \phi^{2(h-1)}\right)
$$

With $\sigma^2 = 1$ and $\phi = 0.6$, this gives 1, then $1 + 0.36 = 1.36$, then $1.36 + 0.1296 = 1.4896$. A 95% range is the forecast plus or minus 1.96 standard deviations: 6.04 to 9.96, then 4.51 to 9.09, then 3.69 to 8.47.

The sum never passes $\sigma^2/(1 - \phi^2) = 1/0.64 = 1.5625$. The range widens, then levels off. For a random walk every term is 1, so the variance is $h\sigma^2$ and grows without limit.

![An AR(1) forecast returns to its mean with a range that levels off, while a random walk forecast stays flat with a range that keeps growing](../images/comes-back-or-stays.svg)

This is the most important choice in ARIMA. **Do you believe that the series comes back, or that it stays where it is?** Four weeks ahead, it decides the forecast.

## 3. I: model the changes

A series that grows has no fixed mean to come back to. The fix is to model the change from one day to the next:

$$
z_t = y_t - y_{t-1}
$$

This is called **differencing**. A random walk becomes white noise. The number of times you do it is called **d**. After forecasting the changes, you add them up again to get back to values. Adding up is also called integrating: the I in ARIMA.

**By hand.** Take ARIMA(1,1,0): one past value, one difference, no error terms. Let $\phi = 0.5$ with no constant. The last two values are 10 and 14.

- The last change is 4.
- The next changes are $0.5 \times 4 = 2$, then $0.5 \times 2 = 1$.
- The forecasts are $14 + 2 = 16$, then $16 + 1 = 17$.

The changes keep halving, so the forecast levels off at 18.

The range behaves differently now. A shock moves today's change, so it stays in every later value, and half of it returns in the next change. One shock moves the value by $1$, then $1.5$, then $1.75$ in total. The variances are $1$, then $1 + 1.5^2 = 3.25$, then $3.25 + 1.75^2 = 6.3125$. They never level off.

A constant also changes its meaning. Without differencing, a constant sets the mean. With $d = 1$, it is a step added every day, so the forecast is a straight line that never stops. With $d = 2$ it is a curve that bends upwards for ever. Leave the constant out then: such trends are [particularly dangerous when forecasting](https://otexts.com/fpp3/arima.html) (checked 2026-12-23).

### Differencing too often

Why not difference twice to be safe? Because differencing adds noise. Suppose the series is already white noise with variance $\sigma^2$. Its change is $\varepsilon_t - \varepsilon_{t-1}$, which has variance $2\sigma^2$. Two neighbouring changes share one shock with opposite signs, so their covariance is $-\sigma^2$, and

$$
r_1 = \frac{-\sigma^2}{2\sigma^2} = -0.5
$$

We doubled the noise and planted a pattern. So **a lag 1 autocorrelation near -0.5 after differencing is a warning that you went one step too far.**

Before you difference, plot the series, and ask whether there is a level it returns to and a reason for it. If you are not sure, keep both versions and let rolling origins decide. Formal tests exist too, but [they can disagree](https://otexts.com/fpp3/arima.html).

### A formal test: ADF

The best known one is the **augmented Dickey-Fuller test**, ADF for short. Take the AR(1) and subtract $y_{t-1}$ from both sides:

$$
y_t - y_{t-1} = c + (\phi - 1)\,y_{t-1} + \varepsilon_t = c + \gamma\,y_{t-1} + \varepsilon_t
$$

So regress today's change on yesterday's value. If $\gamma = 0$, then $\phi = 1$ and nothing pulls the series back. This case is called a **unit root**. If $\gamma < 0$, a high value tends to be followed by a fall. "Augmented" means that a few past changes are added as features, so that the errors left over are white noise.

**By hand**, with example values. A fit on a long series gives $\gamma = -0.10$ with a standard error of 0.04, so the test statistic is $-0.10/0.04 = -2.5$. In an ordinary regression, a one-sided 5% test would ask for less than $-1.645$, and we would say that the series comes back. That is wrong here. If the series really is a random walk, the feature is a random walk as well, and the statistic leans to the negative side by itself. Dickey and Fuller worked out the right limit: about $-2.86$ at 5%, for a long series and a regression with a constant. So $-2.5$ is not enough.

```python
from statsmodels.tsa.stattools import adfuller

result = adfuller(history, regression="c", result_object=True)
result.statistic, result.pvalue
```

(`result_object` is new in statsmodels 0.15. Older versions return a plain tuple with these two numbers first. [Page](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.adfuller.html) checked 2026-12-23.)

**Read it the right way round.** The test assumes a unit root until the data speaks against it.

- **Small p-value:** evidence that the series comes back to a level, so there is little reason to difference.
- **Large p-value:** *not shown*. It does not prove a unit root. A series with $\phi = 0.95$ comes back so slowly that a short history looks like a random walk.

The **KPSS** test starts from the opposite assumption, that the series is stationary, so there a small p-value [suggests differencing](https://otexts.com/fpp3/stationarity.html). If both p-values are large, the data cannot decide.

Two settings matter. For a series around a straight trend, use `regression="ct"`. For a strong season, take the seasonal difference of section 7 first. And run the test on the training part only: it is a choice like any other.

## 4. MA: correct for recent errors

The third part is a **moving average** model. Despite the name, it has nothing to do with a 7-day mean. An MA(1) uses the last *error*:

$$
y_t = \mu + \varepsilon_t + \theta\,\varepsilon_{t-1}
$$

A shock is felt today, partly again tomorrow, and then it is gone. Think of a delivery that slips one day: today is too low, tomorrow is too high, and the day after knows nothing about it. That is a negative $\theta$ (theta). The number of past errors is called **q**.

Today and yesterday share one shock, so their covariance is $\theta\sigma^2$. The variance is $(1 + \theta^2)\sigma^2$. So $r_1 = \theta/(1 + \theta^2)$. Two days apart nothing is shared, so $r_2 = 0$. With $\theta = 0.5$ we get $0.5/1.25 = 0.4$, then zero.

You cannot fit this with a plain regression, because the errors are not in the table. They depend on the coefficients you are looking for, so software searches for the coefficients that make the observed series most likely (maximum likelihood, lesson 2.13).

### You already know one of these models

Simple exponential smoothing is ARIMA(0,1,1). Lesson 4.22 wrote it as

$$
y_t = \ell_{t-1} + \varepsilon_t, \qquad \ell_t = \ell_{t-1} + \alpha\,\varepsilon_t
$$

Subtract the first equation for yesterday from the one for today:

$$
y_t - y_{t-1} = (\ell_{t-1} - \ell_{t-2}) + \varepsilon_t - \varepsilon_{t-1}
= \alpha\,\varepsilon_{t-1} + \varepsilon_t - \varepsilon_{t-1}
= \varepsilon_t + (\alpha - 1)\,\varepsilon_{t-1}
$$

One difference, one past error, and $\theta = \alpha - 1$.

Check it on the numbers of [lesson 4.22](22-exponential-smoothing.md): $\alpha = 0.5$, start level 10, values 14 and 16. The level goes to 12, then 14, so smoothing forecasts 14. The last error was $16 - 12 = 4$. ARIMA(0,1,1) with $\theta = -0.5$ forecasts $16 - 0.5 \times 4 = 14$. The same.

The two families overlap, and [neither contains the other](https://otexts.com/fpp3/arima.html). Every exponential smoothing model needs at least one difference, so none of them returns to a fixed mean. An AR model can. Smoothing models with multiplied parts, in turn, have no ARIMA twin.

## 5. Reading the autocorrelations

In an AR(1) with $\phi = 0.6$, today depends only on yesterday. But yesterday depends on the day before, so lag 2 is not zero. The autocorrelations are $0.6$, $0.36$, $0.216$, and so on.

The **partial autocorrelation** removes that. At lag $k$, it asks: once I know the values in between, does the value $k$ days back still add something? To get it, fit an AR model with $k$ past values and keep only the last coefficient.

For lag 2, the coefficients must reproduce both autocorrelations:

$$
r_1 = \phi_1 + \phi_2 r_1, \qquad r_2 = \phi_1 r_1 + \phi_2
$$

Solve the first for $\phi_1$ and put it in the second:

$$
\phi_2 = \frac{r_2 - r_1^2}{1 - r_1^2}
$$

For our AR(1), $r_2 = 0.36 = r_1^2$, so the partial autocorrelation at lag 2 is exactly 0. This gives the classic reading guide:

| What you see | First guess |
|---|---|
| Autocorrelation fades slowly, partial stops after lag $p$ | AR(p) |
| Autocorrelation stops after lag $q$, partial fades | MA(q) |
| Both fade | A mix of the two |
| Autocorrelation stays high for many lags | Difference first |
| A spike at lags 7, 14, 21 | A weekly season (section 7) |
| Nothing outside the band | White noise, and you are done |

"Stops" means "falls inside the band", and the band lets about 1 lag in 20 stick out by luck. In the script, `partial_autocorrelation` solves the same equations for every lag.

## 6. Choosing the order

To compare candidates we need a score. The fit on the training data will not do, because an extra term never makes the best fit worse. **AICc** charges a price for each term. With $L$ the likelihood of the data, $m$ the number of fitted numbers (count $\sigma^2$ too) and $T$ the number of values:

$$
\text{AICc} = -2\ln L + 2m + \frac{2m(m+1)}{T - m - 1}
$$

Smaller is better. The last part matters only when the series is short.

**By hand**, with example values. $T = 100$. An AR(1) with a constant has $m = 3$ and $\ln L = -141.0$. An AR(2) has $m = 4$ and $\ln L = -140.4$, a slightly better fit.

- AR(1): $282 + 6 + 24/96 = 288.25$
- AR(2): $280.8 + 8 + 40/95 = 289.22$

The second lag improved the fit, but not enough to pay for itself.

Three rules:

1. **Compare only models with the same differencing.** After a difference the model describes other data, so its likelihood is on another scale.
2. **Do not compare ARIMA with exponential smoothing this way.** The likelihoods are computed differently.
3. **AICc picks candidates. The backtest picks the winner.** AICc looks at errors one day ahead. You may need day 28.

## 7. Adding the season

Daily bike rentals have a weekly rhythm. The same three parts work at the seasonal distance too: a value one week back, a difference over one week, an error from one week back. We write $(p,d,q)(P,D,Q)_7$.

Take ARIMA$(1,0,0)(0,1,0)_7$. It looks at the difference from the same weekday last week, and says that a share $\phi$ of it carries over:

$$
\hat{y}_{t+1} = y_{t-6} + \phi\,(y_t - y_{t-7})
$$

**By hand.** Last Tuesday had 100 rentals and last Wednesday 90. Yesterday, Monday, had 130, against 120 the Monday before. With $\phi = 0.5$:

- today, Tuesday: $100 + 0.5 \times (130 - 120) = 105$
- tomorrow, Wednesday: $90 + 0.5 \times 5 = 92.5$

It is the seasonal naive forecast, corrected by how unusual the latest day was. The correction halves each day, so after a week less than 1% is left. So this model can beat seasonal naive tomorrow, and four weeks ahead it *is* seasonal naive.

The seasonal difference alone trusts one single week. A seasonal error term, $(p,d,q)(0,1,1)_7$, lets the model average over many past weeks, as Holt-Winters does.

**What about the year?** A season of 365 days needs several years of data and makes the fit very slow. The usual way out is a few sine and cosine columns as extra regressors. Two years of bike data show each season only once or twice, so we leave the year out. The models then follow it with a delay.

## 8. The tool people use

In Python, `ARIMA` from [statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html) covers everything above:

```python
from statsmodels.tsa.arima.model import ARIMA

model = ARIMA(history, order=(1, 0, 1), seasonal_order=(0, 1, 1, 7)).fit()
forecast = model.forecast(28)
low_high = model.get_forecast(28).conf_int(alpha=0.05)
```

**A trap:** without differencing, the fitted number called `const` is the mean, not the constant. For our model with $c = 2$ and $\phi = 0.6$, it aims at 5, not 2. To convert, multiply by $1 - \phi$. If you copy `const` into the equation of section 2, your forecasts will be far off and nothing will warn you.

For many series, `AutoARIMA` in [statsforecast](https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html) decides on differencing with tests, then steps through nearby orders and keeps the lowest AICc. Set `season_length=7`, because the default of 1 means no season. Backtest its choice like any other.

## 9. Lab one: a series whose answer we know

The script makes series from an AR(1) with $c = 2$ and $\phi = 0.6$, then asks four questions.

> Run it yourself: `python code/arima_lab.py --generated`

**Does the fit recover 0.6?** It fits 1,000 series each of 50, 200 and 1,000 values, and shows the mean estimate and the middle 95% of the estimates. Beside it is a prediction. The variance of a regression slope is about $\sigma^2$ divided by $n$ times the variance of $x$. Here $x$ is the series itself, with variance $\sigma^2/(1 - \phi^2)$, so

$$
\text{standard error} \approx \sqrt{\frac{1 - \phi^2}{n}} = \sqrt{\frac{0.64}{n}}
$$

For $n = 100$ that is 0.08. Check whether the spread shrinks as the formula says. A mean below 0.6 for short series is a known bias of this method. If it is still off at 1,000 values, look for a mistake.

**Do the tables point to the right model?** Look for the column that fades and the one that stops, first for the series, then after a difference it did not need.

**Does our code agree with the library?** `AutoReg` uses the same least squares, so it should match to rounding. `ARIMA` uses the full likelihood, including the first value, so a small gap is fine. If the gap is large, check the conversion of the constant.

**Do the 95% ranges hold 95%?** The script builds ranges twice, once with the true numbers and once with the numbers fitted on 25 or 200 values, and counts how often the truth lands inside. With the true numbers every assumption holds, so a share far from 0.95 would mean a bug. The gap between the two lines is the price of not knowing the coefficients.

## 10. Lab two: Bike Sharing against lesson 4.22

Now the daily rentals in `day.csv`, from the [UCI Bike Sharing page](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (CC BY 4.0, checked 2026-12-23). Put the file in `data/`.

> Run it yourself: `python code/arima_lab.py data/day.csv`

As in the last two lessons, the final 364 days are for testing. Everything we *choose* uses only the days before them.

1. **Look at what smoothing leaves behind.** The script shows the autocorrelation of the damped Holt-Winters errors, with the band. If all seven lags are inside, there is little left for ARIMA to find.
2. **Choose the orders.** It ranks $p$ and $q$ from 0 to 2, with a weekly part $(0,1,1)_7$, by AICc. It makes separate lists for $d = 0$ and $d = 1$.
3. **Check the leftovers** of both winners in the same way.
4. **Backtest.** Seasonal naive, damped Holt-Winters and the two ARIMA models forecast the same days, 7 and 28 days ahead, with the `report` function of [lesson 4.21](21-testing-a-forecast.md). The orders stay fixed, and the coefficients are fitted again at every origin.

The table shows MAE, bias, MASE, the ratio to seasonal naive, and a 95% range for the change in MAE. How to read it:

- **An ARIMA has a lower MAE than Holt-Winters.** The ranges in the table compare each method with seasonal naive, not with each other. For "ARIMA or Holt-Winters?" you need the range of *that* difference (exercise 4).
- **They are about equal.** Keep the simpler one.
- **It wins at 7 days and not at 28.** The short memory has faded, as in section 7. Use it for the weekly plan only.
- **$d = 0$ and $d = 1$ differ at 28 days.** Look at the bias column. The first model lets much of a recent change fade. The second carries it forward. Which is better depends on whether changes in this series last.
- **Seasonal naive wins.** Report that, and ship it.

Do not hide warnings that a fit did not converge. Such a model often has more terms than the data can support, so try a smaller order. Also distrust an AICc that is far below all the others: the optimiser may have broken down. This happened to us on made-up data with values in the thousands, so the script fits in thousands of rentals and multiplies back.

We bring two ARIMA models to the test. Quoting only the better one is choosing on the test set, a leak from [lesson 4.3](../beginner/03-splits-and-leakage.md). Report both.

## 11. Where it breaks

**The ranges are too narrow.** The formula in section 2 treats $\phi$ and $\sigma^2$ as known. They are estimates. With 100 values and a true $\phi$ of 0.6, an estimate of 0.44 or 0.76 would be nothing unusual. Those give long-run variances of $1/(1 - 0.44^2) = 1.24$ and $1/(1 - 0.76^2) = 2.37$, almost a factor of two apart. The formula also takes the order as true and the shocks as bell-shaped. [Lesson 4.25](25-forecast-ranges.md) measures how often ranges hold, and repairs them.

**One strange day enters twice.** A storm that empties the streets is an error today, and "the same day last week" next week.

**It is linear.** The effect of yesterday is the same share on a holiday, in winter and in a heatwave.

**One series at a time.** Each fit knows only its own history. No shop can learn from the others. The next lesson removes both of these limits.

## Exercises

**1. By hand.** An AR(1) has $c = 3$, $\phi = 0.8$ and error variance 1. The last value is 20. Give the long-run mean, two forecasts and their variances. (Answer: mean $3/0.2 = 15$. Forecasts 19 and 18.2. Variances 1 and 1.64.)

**2. By hand.** An MA(1) has $\mu = 50$ and $\theta = 0.4$. It forecast 52 and the truth was 57. Forecast the next two days, and give the lag 1 autocorrelation. (Answer: the error was 5, so $50 + 0.4 \times 5 = 52$, then 50, because the shock is forgotten. $r_1 = 0.4/1.16 = 0.345$.)

**3. By hand.** A series has $r_1 = 0.5$ and $r_2 = 0.4$. Find the partial autocorrelation at lag 2. Would an AR(1) produce this? (Answer: $(0.4 - 0.25)/(1 - 0.25) = 0.2$. An AR(1) would have $r_2 = 0.25$ and a partial of 0. With 400 values the band is about 0.098, so 0.2 suggests a second lag.)

**4. Harder.** Test ARIMA directly against Holt-Winters. `report` returns the forecasts and the truth. Pass both absolute errors to `paired_range`, with blocks of 28 days as groups. Decide first which horizon matters to you. (Answer: if the range includes zero, you cannot say which is better on this data. With only 13 blocks, "not settled" is an honest finding.)

## Check yourself

<details>
<summary>Why does the range of an AR(1) level off while the range of a random walk grows for ever?</summary>

In an AR(1) an old shock fades by the factor phi each day. In a random walk every shock stays at full size, so each day adds another full variance.
</details>

<details>
<summary>After differencing, the lag 1 autocorrelation is -0.48. What do you suspect?</summary>

One difference too many. Differencing white noise gives exactly -0.5. Compare both versions in a backtest.
</details>

## Summary

- AR is a regression on past values, I is differencing, and MA corrects for past errors. Exponential smoothing is one member of the family.
- Without differencing the forecast returns to a mean and the range levels off. With it, the forecast keeps its new level and the range keeps growing. This choice matters most at long horizons.
- Difference only when there is a reason. Too much of it adds noise. An ADF test can help, but a large p-value proves nothing.
- AICc ranks models with the same differencing. Rolling origins decide what you use.
- The ranges leave out the uncertainty in the fitted numbers, so expect them to be too narrow.

**Next: [4.24 Forecasting with Boosting](24-boosting-for-forecasts.md).** We turn the past into columns for the trees of lesson 4.10. That brings many series at once, and an easy way to cheat without noticing.

## Further reading

- Hyndman and Athanasopoulos, [*Forecasting: Principles and Practice*, chapter 9](https://otexts.com/fpp3/arima.html). Free online.
- [statsmodels: ARIMA](https://www.statsmodels.org/stable/generated/statsmodels.tsa.arima.model.ARIMA.html). See the notes on trend terms.
