# 4.4 Linear Regression

In lesson 4.2 a table of means per group beat a single constant. But a table cannot use a number such as the temperature, because nearly every day has its own value and so its own group.

Linear regression gives each feature one number, a **weight**, and adds up. It is the first model to try on almost any amount. It is also easy to misread.

By the end you will be able to:

- derive the best line, and fit one by hand
- read a weight correctly, and say what it does not tell you
- choose between MAE, RMSE, R² and MAPE, and know how each one can fool you
- read a plot of the misses
- say when the weights cannot be trusted although the predictions can

**You need:** [lesson 4.2](02-what-a-model-has-to-beat.md) for baselines, [lesson 4.3](03-splits-and-leakage.md) for time splits, and derivatives (lesson 2.5, Derivatives). **Time:** about 2 hours with the lab.

The code is [`code/linear_regression_lab.py`](../code/linear_regression_lab.py). The lab has not been run yet, so there are hand sums here and no measured results.

## 1. The mean misses in a pattern

A city rents out bicycles. Three days, with made-up numbers:

| Day | Temperature $x$ (tens of degrees) | Rentals $y$ (hundreds) | Mean | Miss, $y - 4$ |
|---|---|---|---|---|
| 1 | 1 | 2 | 4 | $-2$ |
| 2 | 2 | 3 | 4 | $-1$ |
| 3 | 3 | 7 | 4 | 3 |

Look at the misses in the order of the temperature: $-2$, $-1$, 3. They climb. **Misses that follow a feature are information the model left behind.**

## 2. The best line for one feature

We predict with a line:

$$
\hat y = a + bx
$$

$\hat y$ ("y hat") is the prediction, $b$ is the **slope** and $a$ is the **intercept**, the prediction at $x = 0$. The miss $y - \hat y$ is called a **residual**. We want the $a$ and $b$ with the smallest sum of squared residuals:

$$
\text{SSE}(a, b) = \sum_i (y_i - a - bx_i)^2
$$

At the lowest point, the slope of SSE is zero in both directions.

**First the intercept.** The derivative with respect to $a$ is $-2\sum (y_i - a - bx_i)$. Set it to zero and divide by $n$:

$$
\bar y - a - b\bar x = 0 \quad\Rightarrow\quad a = \bar y - b\bar x
$$

$\bar x$ and $\bar y$ are the means. So the best line always passes through the middle of the data, $(\bar x, \bar y)$. It also says that the residuals add up to zero.

**Now the slope.** Put this $a$ back in. Each residual becomes $(y_i - \bar y) - b(x_i - \bar x)$, and only $b$ is left. The derivative with respect to $b$ is

$$
-2\sum_i (x_i - \bar x)\big[(y_i - \bar y) - b(x_i - \bar x)\big] = 0
$$

Solve for $b$:

$$
b = \frac{\sum (x_i - \bar x)(y_i - \bar y)}{\sum (x_i - \bar x)^2} = \frac{S_{xy}}{S_{xx}}
$$

The top asks: when $x$ is above its mean, is $y$ above its mean too? The bottom divides by how much $x$ moves at all. If $x$ never changes, the bottom is zero, and no slope can be learned.

### Work it out by hand

The means are $\bar x = 2$ and $\bar y = 4$.

| $x - \bar x$ | $y - \bar y$ | product | $(x - \bar x)^2$ |
|---|---|---|---|
| $-1$ | $-2$ | 2 | 1 |
| 0 | $-1$ | 0 | 0 |
| 1 | 3 | 3 | 1 |

So $b = 5/2 = 2.5$ and $a = 4 - 2.5 \times 2 = -1$. The line predicts 1.5, 4 and 6.5. The residuals are $0.5$, $-1$ and $0.5$, which add up to zero as promised.

![Three points, the flat mean line and the fitted line, with the misses drawn upright](../images/line-and-misses.svg)

Ten degrees warmer goes with 250 more rentals. The intercept says that at 0 degrees the city rents out $-100$ bicycles. The sums are right, but the data starts at 10 degrees, and the line knows nothing about colder days.

## 3. How good is it? Four scores

The squared residuals are 0.25, 1 and 0.25, so $\text{SSE} = 1.5$. From that and the absolute misses:

- **MAE** $= (0.5 + 1 + 0.5)/3 = 0.667$. The average size of a miss.
- **RMSE** $= \sqrt{1.5/3} = 0.707$. The root of the mean squared error, back in the units of $y$.
- **R²** compares with the mean. The mean has squared misses $4 + 1 + 9 = 14$, called SST (total sum of squares):

$$
R^2 = 1 - \frac{\text{SSE}}{\text{SST}} = 1 - \frac{1.5}{14} = 0.893
$$

R² is the skill score of lesson 4.2, with squared error and the mean as the baseline. The line removed 89% of the squared error that the mean makes, on the rows we fitted on.

- **MAPE**, the mean absolute percentage error, divides each miss by the truth: $(0.5/2 + 1/3 + 0.5/7)/3 = 0.218$, or 21.8%.

### What each score rewards

**RMSE sees the big misses.** Model A misses by 2, 2, 2 and 2. Model B misses by 0, 0, 0 and 8. Both have an MAE of 2. The RMSE is 2 for A and $\sqrt{64/4} = 4$ for B. A large gap between RMSE and MAE says that a few rows carry most of the error. Look at them.

**R² depends on the rows you test on.** Suppose the RMSE is 10, so the mean squared error is 100. On a whole year, with a variance of 400 in demand, $R^2 = 1 - 100/400 = 0.75$. On one summer, with a variance of 125, $R^2 = 1 - 100/125 = 0.2$. The misses are the same size. Never compare R² between two different test sets.

**R² can be negative on new data.** Score any constant $c$ on test rows with mean $\bar y$. The sum of squared misses is $\text{SST} + n(\bar y - c)^2$, because the cross terms cancel. So

$$
R^2 = -\frac{n(\bar y - c)^2}{\text{SST}}
$$

It is 0 only if $c$ equals the mean of the *test* rows. If demand grew after training, the honest training mean has a negative R². The "mean" inside R² has seen the answers, so print your own baseline next to it.

**R² on training rows never falls when you add a column**, even a column of random numbers, because the fit can always give it the weight 0. Only new rows can tell you if a column helps.

**MAPE rewards low guesses.** Suppose demand is 50 or 150, equally often.

| Guess every day | Miss at 50 | Miss at 150 | MAPE |
|---|---|---|---|
| 100, the mean | 50/50 = 100% | 50/150 = 33% | 67% |
| 50 | 0% | 100/150 = 67% | 33% |

MAPE prefers the guess of 50, although it is far too low every second day. The same miss counts more when the truth is small. So a team that is judged by MAPE learns to order too little. If a true value is 0, MAPE cannot be computed at all. scikit-learn returns a huge number instead of an error ([documentation](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.mean_absolute_percentage_error.html), checked 23 December 2026).

**In short:** report MAE, because everyone understands it. Put RMSE next to it when large misses hurt more. Use R² only on one fixed test set. Always add the mean of $y - \hat y$, which shows if the model is too low or too high overall. And remember that least squares aims at the mean, which is not the best guess for MAE (lesson 4.2).

## 4. Many features

With $k$ features, the prediction is

$$
\hat y = a + w_1x_1 + w_2x_2 + \dots + w_kx_k
$$

> Optional, go deeper: the next lines write the same sum with matrices. You can read on from the paragraph that begins with "Linear" and come back in Intermediate.

Put the features in a table $X$, with one row per case and a column of ones for the intercept, and put all weights in $w$. Setting the derivative to zero for every weight gives one equation per column. Together:

$$
X^T(y - Xw) = 0 \quad\Rightarrow\quad X^TX\,w = X^Ty
$$

These are the **normal equations**. Lesson 2.18 (Least squares) derives them from geometry and explains why good libraries do not solve them in this form: building $X^TX$ squares the condition number, so nearly equal columns lose many digits. Libraries work on $X$ itself, with QR or SVD.

"Linear" means that the *weights* enter in a simple way. The features may be anything. For a demand that falls again on very hot days, add a column with $x^2$. For the weekday, give each day a column with 0 or 1, but leave one day out. That day becomes the reference, and every other weight means "compared with that day". With all seven, the columns add up to the column of ones, and the weights are no longer unique. [Lesson 4.6](06-preparing-features.md) covers such columns.

## 5. What a weight means

The weight $w_1$ is the change in the *prediction* when $x_1$ goes up by 1 **and all other columns in the model stay the same**. People forget the second half.

A shop writes down its advertising $x_1$, a season score $x_2$ (2 in the busy season, 0 in the quiet one) and its sales:

| Advertising $x_1$ | Season $x_2$ | Sales $y$ |
|---|---|---|
| 0 | 2 | 10 |
| 1 | 2 | 12 |
| 2 | 0 | 4 |
| 3 | 0 | 6 |

**Advertising alone.** $\bar x_1 = 1.5$ and $\bar y = 8$. Then $S_{xy} = (-1.5)(2) + (-0.5)(4) + (0.5)(-4) + (1.5)(-2) = -10$ and $S_{xx} = 5$. The slope is $-2$. More advertising goes with *lower* sales.

**Both columns.** The equation $y = 2x_1 + 5x_2$ fits all four rows exactly: 10, 12, 4 and 6. Now the weight of advertising is $+2$.

The sign flipped, and neither sum is wrong. The shop advertises more in the quiet season, so in the first model advertising also carries the news "it is the quiet season". When $x_1$ goes up by 1, $x_2$ falls by 0.8 on average: its slope on $x_1$ is $-4/5$. So

$$
\underbrace{-2}_{\text{alone}} = \underbrace{2}_{\text{own part}} + \underbrace{5}_{\text{weight of season}} \times \underbrace{(-0.8)}_{\text{how season moves with it}}
$$

Three consequences:

1. **A weight belongs to a model, not to a feature.** Add or remove a column and the others may change.
2. **You cannot rank features by the size of raw weights.** Measure the temperature in degrees instead of tens of degrees, and its weight becomes ten times smaller with the same predictions. Compare weight times the usual change of the column.
3. **A weight is not an effect.** Is $+2$ what advertising *does*? Only if nothing else differs between the days with much and little advertising. The data does not warn you about the columns you never wrote down. [Lesson 4.33](../advanced/33-causes-without-an-experiment.md) shows when a weight may be read as a cause.

## 6. Build it

For one feature:

```python
def fit_line(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    slope = (dx @ dy) / (dx @ dx)
    return y.mean() - slope * x.mean(), slope
```

For a table, we use the trick from section 2. Subtract the means, and the intercept drops out:

```python
def fit_linear(X, y):
    x_mean, y_mean = X.mean(axis=0), y.mean()
    weights, _, rank, _ = np.linalg.lstsq(X - x_mean, y - y_mean, rcond=None)
    return y_mean - x_mean @ weights, weights, rank
```

The **rank** is the number of columns that say something of their own. If it is lower than the number of columns, some column can be built from the others, and its weight is one choice among many.

**The library version** uses SciPy's `lstsq` ([guide](https://scikit-learn.org/stable/modules/linear_model.html), checked 23 December 2026):

```python
from sklearn.linear_model import LinearRegression

model = LinearRegression().fit(X_train, y_train)
prediction = model.predict(X_test)
```

The weights are in `coef_`. The command `python code/linear_regression_lab.py check` compares our fit and our four scores with the library, and tests the hand sums.

If you need a range for each weight, `statsmodels` prints them. Its default ranges assume that the misses are independent of each other. On daily data they usually are not, and then the printed ranges are too narrow.

## 7. The lab: bike rentals

The [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) data has daily rental counts for 2011 and 2012 from one city, with the calendar and the weather (Hadi Fanaee-T, CC BY 4.0, page checked 23 December 2026). Download the zip from that page and put `day.csv` in `data/`.

> Run it yourself: `python code/linear_regression_lab.py data/day.csv`

**The question.** How many bicycles will be rented on a later day? The label is the column `cnt`.

**How the test stays honest.** The last 20% of the days are the test, using `time_split` from lesson 4.3. That is 146 of 731 days. Weights and means come from the earlier days only.

**What is compared.**

1. The training mean.
2. The mean of each weekday in each month, which a sensible person could look up in a table.
3. Linear regression on the calendar: month, weekday, holiday and the day number, which gives a straight trend.
4. The same plus temperature, temperature squared, humidity and wind.
5. A leak: only the columns `casual` and `registered`.

Number 4 needs a warning. The file has the *measured* weather of the day, which nobody has on the evening before. It stands in for a weather forecast, so read its score as "what is possible with perfect weather forecasts".

**The scores** are the MAE on training days, then MAE, RMSE, R² and the mean miss on test days. For methods 3 and 4 against method 2, there is a 95% range for the difference in absolute error. It draws whole weeks at random (lesson 2.14, Confidence intervals and the bootstrap).

**How to read it.**

- **Start with the mean miss of the two baselines.** It is truth minus prediction. If it is clearly above zero, the city rented more in the test days than the past suggested. A table of means cannot know about growth. The trend column can, as long as the growth goes on in a straight line.
- **Calendar model against the table.** If the whole range is below zero, the line earned its place. If it includes zero, 20 weeks cannot tell, so keep the table. If it is above zero, look at the mean miss of the calendar model. The trend may have run too far.
- **Training MAE against test MAE.** If the test is much worse, the later days differ or the model fitted chance (lesson 4.7).
- **The leak.** Its error is zero, apart from rounding, and both weights are 1. We know that without running it, because `cnt` *is* `casual` plus `registered`. Both are counted during the day we want to predict. When a score is perfect, look for the column that contains the answer.

## 8. Look at the misses

A score is one number for 146 days. The residuals show where it comes from. The script writes two plots to `code/results/03-residuals.png`. A good model leaves shapeless clouds around zero.

**Residuals against predictions:**

- **A curve**, for example below zero at both ends and above it in the middle: the truth bends and the line does not. Add a square, or a column for the case that is missing.
- **A funnel** that opens to the right: busy days have larger misses. One range for all days would then be too wide on quiet days and too narrow on busy ones. Predicting $\log y$ often helps, but turning the answer back gives something nearer the median than the mean, so check the mean miss again.

**Residuals against time:**

- **A drift** at the right end: the trend changed after training.
- **Runs of days on the same side:** the misses are related. There is something left to learn from recent days, which lesson 4.24 uses. It is also why we draw whole weeks for the range.

Use the *training* days to improve the model. If you change it after looking at the test days, they have become training data.

## 9. Where it breaks

### One extreme point

Add one day to our three: $x = 10$ and $y = 3$, perhaps a sensor that wrote 100 degrees. Now $\bar x = 4$ and $\bar y = 3.75$. $S_{xx} = 9 + 4 + 1 + 36 = 50$ and $S_{xy} = (-3)(2) + (-2)(3) + (-1)(7) + (6)(3) = -1$. The slope falls from 2.5 to $-1/50 = -0.02$.

And it hides. The new intercept is $3.75 + 0.02 \times 4 = 3.83$, so the residuals of the four days are $-1.81$, $-0.79$, $3.23$ and $-0.63$. The bad row has the *smallest* one. Points far from the mean of $x$ pull the line towards themselves, which is called **leverage**. So plot each feature before you fit, and see how far the weights move without the most extreme rows.

### Two columns that say nearly the same

Our data has `temp` and `atemp`, the temperature and the "feels like" temperature. They measure nearly the same thing, so expect them to move together (the script prints their correlation). Then "raise one and hold the other fixed" describes days that hardly exist.

Take a small case without an intercept. Two rows have the features $(1, 1)$ and $(1, 1.1)$. With $y = (5, 5.2)$ the exact fit is $w = (3, 2)$. Change the second value to 5.5, a small wobble, and the fit is $w = (0, 5)$. Change it to 4.9 and the fit is $w = (6, -1)$. The weights jump, yet they add up to 5 every time.

Predict two new rows with each fit:

| New row | $w = (3, 2)$ | $w = (0, 5)$ | $w = (6, -1)$ |
|---|---|---|---|
| $(2, 2.1)$, columns move together as before | 10.2 | 10.5 | 9.9 |
| $(2, 1)$, they do not | 8 | 5 | 11 |

**Predictions are steady as long as the new rows follow the old pattern. The single weights are not steady at all.**

The last part of the lab refits the model on 200 resamples of the training weeks, with both `temp` and `atemp`. For each it prints the effect of one usual change of `temp` alone, of `atemp` alone, and of both together. If the first two ranges are wide and the third is narrow, the data knows what warmth does but not which of the two columns to thank. If all three are narrow, both weights can be read.

For predicting, keep one of them, or use ridge regression, which prefers small and even weights ([lesson 4.7](07-overfitting-and-regularization.md)).

### Outside the data

A line goes on for ever. The bikes will not. Compare every new row with the smallest and largest training value of each feature, and give a warning when it is outside.

## Exercises

**1. By hand.** Fit a line to $x = 1, 2, 3, 4$ and $y = 1, 3, 2, 6$. Find R² and MAE.

<details>
<summary>Answer</summary>

The means are 2.5 and 3. $S_{xy} = (-1.5)(-2) + (-0.5)(0) + (0.5)(-1) + (1.5)(3) = 7$ and $S_{xx} = 5$. So $b = 1.4$ and $a = 3 - 3.5 = -0.5$. The predictions are 0.9, 2.3, 3.7 and 5.1. The residuals are 0.1, 0.7, $-1.7$ and 0.9. SSE is $0.01 + 0.49 + 2.89 + 0.81 = 4.2$, and SST is $4 + 0 + 1 + 9 = 14$. R² is $1 - 0.3 = 0.7$ and the MAE is $3.4/4 = 0.85$.
</details>

**2. Read the scores.** The truth is 100, 200, 300, 400, 500 and the predictions are 110, 190, 310, 380, 700. Compute MAE, RMSE, R² and MAPE. What does the gap between the first two say?

<details>
<summary>Answer</summary>

The absolute misses are 10, 10, 10, 20 and 200, so the MAE is 250/5 = 50. The squares add up to 40,700, so the MSE is 8,140 and the RMSE is 90.2. SST is 100,000, so R² is 0.593. MAPE is $(0.1 + 0.05 + 0.033 + 0.05 + 0.4)/5 = 12.7\%$. The RMSE is far above the MAE because one row carries almost all of the squared error. MAPE shows it less, because that row has the largest truth.
</details>

**3. Harder.** Replace the eleven month columns by two: $\sin(2\pi d/365)$ and $\cos(2\pi d/365)$, where $d$ is the day of the year. Why do you need both?

<details>
<summary>Answer</summary>

A weighted sum of the two is one wave with a free height *and* a free date for its peak. With the sine alone, the date of the peak is fixed. You save nine weights and have no jump on the first day of a month, but you can only describe a season that is a simple wave.
</details>

## Check yourself

<details>
<summary>A model has an R² of 0.2. Is it bad?</summary>

You cannot tell. The test rows may vary little, or the outcome may be mostly chance. Compare its MAE with the best simple rule on the same rows, and with the cost of a miss.
</details>

<details>
<summary>The weight of "number of support calls" is positive in a model for spending. Should we make customers call more often?</summary>

No. The weight says that customers who call more also spend more, with the other columns held fixed. It does not say what would happen if you changed the number of calls.
</details>

## Summary

- The best line passes through the means, with slope $S_{xy}/S_{xx}$. With many columns, the same idea gives the normal equations, and libraries solve them through $X$ itself.
- A weight means "with the other columns held fixed". It can change its sign when a column is added. It is not a cause.
- Report MAE and the mean miss next to a baseline. R² depends on the spread of the test rows and can be negative. MAPE rewards low guesses.
- Plot the residuals. A pattern in them is something the model could still learn.
- One far point can turn the line and hide. Twin columns make weights jump while predictions stay steady.

**Next: [4.5 Logistic Regression](05-logistic-regression.md).** What if the label is yes or no? A line will happily predict a probability of 1.1, so we give it a better shape.

## Further reading

- James, Witten, Hastie, Tibshirani and Taylor, [An Introduction to Statistical Learning](https://www.statlearning.com/). The chapter on linear regression goes further into ranges and tests for weights.
- Hyndman and Athanasopoulos, [Forecasting: Principles and Practice](https://otexts.com/fpp3/accuracy.html), on the trouble with percentage errors.
