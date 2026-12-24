# 2.11 Expectation, Variance and Covariance

You have two models that predict tomorrow's temperature. Each one is wrong by about 2 degrees on a typical day. Someone suggests using the average of the two predictions. Will it help?

Sometimes it helps a lot, and sometimes not at all. The answer is in one number that you can measure before you build anything.

By the end you will be able to:

- work out an expectation and a variance by hand, and say what each one means
- derive the variance of a sum, and see where covariance comes from
- explain correlation as the cosine of an angle
- split a squared error into variance and bias
- predict when averaging two models helps, and by how much

**You need:** random variables from [lesson 2.10](10-distributions.md), and the cosine from [lesson 2.2](02-dot-products.md). **Time:** about 2 hours with the lab.

The code is in [`code/variance_lab.py`](../code/variance_lab.py).

## 1. The problem

Write the error of model A on one day as $A$: its prediction minus the true temperature. Write the error of model B as $B$. If we average the predictions, the error of the result is

$$
\frac{A + B}{2}
$$

Two stories:

- **Story 1.** A is 2 degrees too high and B is 2 degrees too low. The average is exactly right.
- **Story 2.** Both are 2 degrees too high. The average is 2 degrees too high. Nothing was gained.

The errors have the same size in both stories. So comparing their size, the natural first thing to do, cannot tell us whether averaging helps. The question is: **do they go wrong together?**

## 2. Expectation: the centre

The **expectation** of a random variable $X$ is its average over all outcomes, where each value counts as much as its probability:

$$
E[X] = \sum_x x \, P(X = x)
$$

It is also called the **mean**, and written $\mu$. For a fair die, each face has probability $1/6$:

$$
E[X] = \frac{1+2+3+4+5+6}{6} = \frac{21}{6} = 3.5
$$

No roll ever shows 3.5. The expectation is a balance point, not a prediction of the next value.

If $X$ has a density, an area (an **integral**) replaces the sum, and every rule below stays the same.

### Expectations add up, always

For any two random variables, even if one depends on the other:

$$
E[X + Y] = E[X] + E[Y]
$$

This is called **linearity**. To prove it, go through every pair of outcomes $(x, y)$ and split the sum:

$$
\begin{aligned}
E[X+Y] &= \sum_{x,y} (x + y)\,P(x, y) \\
&= \sum_{x} x \sum_y P(x,y) + \sum_{y} y \sum_x P(x,y) \\
&= \sum_x x\,P(x) + \sum_y y\,P(y)
\end{aligned}
$$

The last step uses only this: add $P(x, y)$ over every possible $y$ and you get the chance of $x$. We never needed independence.

**An extreme case.** Roll one die. Let $X$ be the top face and $Y$ the bottom face. Opposite faces add to 7, so the two are completely tied together. Still $E[X] + E[Y] = 3.5 + 3.5 = 7$, which is right.

Constants come out too: $E[aX + b] = aE[X] + b$.

But in general $E[X^2] \ne E[X]^2$. For the die:

$$
E[X^2] = \frac{1+4+9+16+25+36}{6} = \frac{91}{6} \approx 15.17, \qquad E[X]^2 = 12.25
$$

That gap is the subject of the next section.

## 3. Variance: the spread

A service that always answers in 200 ms has the same mean as one that answers in 10 ms or 390 ms with equal chance. We need a number for spread. Averaging $X - \mu$ fails at once: $E[X - \mu] = \mu - \mu = 0$, because distances above and below cancel. So we square them first. That is the **variance**:

$$
\text{Var}(X) = E\left[(X - \mu)^2\right]
$$

Its square root is the **standard deviation**, written $\sigma$. It has the same unit as $X$.

There is a shorter way to compute it. Expand the square and use linearity ($\mu$ is a fixed number):

$$
\begin{aligned}
E[(X-\mu)^2] &= E[X^2 - 2\mu X + \mu^2] \\
&= E[X^2] - 2\mu E[X] + \mu^2 \\
&= E[X^2] - \mu^2
\end{aligned}
$$

So the variance is exactly the gap from the last section. For the die: $91/6 - 12.25 = 35/12 \approx 2.917$, and $\sigma \approx 1.708$.

**It is not the average distance from the mean**, though people often say so. For the die the distances are 2.5, 1.5, 0.5, 0.5, 1.5, 2.5. Their average is $9/6 = 1.5$, not 1.708.

Squaring gives large distances more weight. We still prefer it, because variances have a simple rule for sums and average distances do not.

**Shifting and scaling.** Adding a constant does not change the spread. Multiplying by $a$ multiplies each distance by $a$, and squaring gives $a^2$:

$$
\text{Var}(aX + b) = a^2\,\text{Var}(X)
$$

So halving a quantity cuts its variance to a quarter.

## 4. Covariance: moving together

When $X$ is above its mean, is $Y$ usually above its mean too? Multiply the two distances and average:

$$
\text{Cov}(X, Y) = E\left[(X - \mu_X)(Y - \mu_Y)\right]
$$

When both are above or both below, the product is positive. When one is above and one below, it is negative. With no pattern, these cancel.

The covariance of $X$ with itself is its variance. The same expansion as before gives a short form: $\text{Cov}(X,Y) = E[XY] - \mu_X\mu_Y$.

If $X$ and $Y$ are independent, then $E[XY] = E[X]E[Y]$, so the covariance is 0. The reverse is false, as section 9 shows.

### Work one out by hand

Four days, with $x = 1, 2, 3, 4$ and $y = 2, 4, 5, 9$. The means are 2.5 and 5.

| $x$ | $y$ | $x - 2.5$ | $y - 5$ | product |
|---|---|---|---|---|
| 1 | 2 | -1.5 | -3 | 4.5 |
| 2 | 4 | -0.5 | -1 | 0.5 |
| 3 | 5 | 0.5 | 0 | 0 |
| 4 | 9 | 1.5 | 4 | 6 |

The products add to 11. Divide by $n = 4$: the covariance is **2.75**.

Is 2.75 a lot? We cannot say. Switch $y$ from metres to centimetres and the covariance becomes 275, though nothing real has changed. Only the sign means something by itself.

## 5. Correlation: covariance without units

Divide by both standard deviations and the units cancel:

$$
\rho = \frac{\text{Cov}(X, Y)}{\sigma_X\,\sigma_Y}
$$

This is the **correlation**, $\rho$ (the Greek letter "rho"). For our four days, the variances are $(2.25 + 0.25 + 0.25 + 2.25)/4 = 1.25$ and $(9 + 1 + 0 + 16)/4 = 6.5$, so

$$
\rho = \frac{2.75}{\sqrt{1.25 \times 6.5}} = \frac{2.75}{2.850} \approx 0.965
$$

### Why it stays between -1 and 1

Put the distances from the mean into two vectors: $u = (-1.5, -0.5, 0.5, 1.5)$ and $v = (-3, -1, 0, 4)$. Then:

- the covariance is $u \cdot v / n$
- the standard deviations are $\|u\|/\sqrt{n}$ and $\|v\|/\sqrt{n}$

Divide, and every $n$ cancels:

$$
\rho = \frac{u \cdot v}{\|u\|\,\|v\|} = \cos\theta
$$

**Correlation is the cosine of the angle between two columns, after subtracting their means.** So it cannot leave the range from -1 to 1. At 1 the points lie exactly on a rising line, at -1 on a falling line, and at 0 the two vectors are at a right angle.

Correlation is not steepness. $y = 0.01x$ and $y = 100x$ both have correlation 1.

### Many columns: the correlation matrix

A table with ten columns has $10 \times 9 / 2 = 45$ pairs. Put all the correlations in a square table, the **correlation matrix**. Row $j$, column $k$ holds the correlation of columns $j$ and $k$. The diagonal is all ones, and the two halves mirror each other.

Take four flats, made up for this page, in units of 10 square metres:

| Indoor | Outdoor | Total |
|---|---|---|
| 1 | 1 | 2 |
| 1 | 3 | 4 |
| 3 | 1 | 4 |
| 3 | 3 | 6 |

The distances from the means are $(-1, -1, 1, 1)$, $(-1, 1, -1, 1)$ and $(-2, 0, 0, 2)$. Indoor and outdoor have dot product $1 - 1 - 1 + 1 = 0$. Indoor and total have $2 + 0 + 0 + 2 = 4$, and their lengths are 2 and $\sqrt 8$, so the correlation is $4/(2\sqrt 8) \approx 0.71$. Outdoor and total give the same:

| | Indoor | Outdoor | Total |
|---|---|---|---|
| **Indoor** | 1 | 0 | 0.71 |
| **Outdoor** | 0 | 1 | 0.71 |
| **Total** | 0.71 | 0.71 | 1 |

With many columns, draw it as a **heat map**, one coloured square for each number:

```python
R = np.corrcoef(X, rowvar=False)                 # one variable per column
plt.imshow(R, cmap="RdBu", vmin=-1, vmax=1)      # fix the ends, so that white means 0
plt.colorbar()
```

It is a good first look at a new table. Look for three things:

- **Two features close to 1 or -1.** They may be one fact stored twice, such as a price in two currencies. In a linear model you can usually drop one. Keep the one that is easier to get or to explain.
- **A feature close to 1 with the target.** Be suspicious before you are happy. It may be a copy of the answer ([lesson 4.3](../../04-machine-learning/beginner/03-splits-and-leakage.md)).
- **A block of related columns.** They may share one cause, and PCA ([lesson 2.26](../advanced/26-pca.md)) can replace them with fewer.

**What it misses.** In our table no pair is above 0.71, yet total is *exactly* indoor plus outdoor. In statistics this is called **multicollinearity**, and pairs do not show it. Lesson [2.17](../intermediate/17-rank.md) shows how to find it. The idea: predict each feature from all the others. If almost nothing is left over, that feature is repeated.

So do not delete columns by a fixed limit such as 0.9. Two features with correlation 0.95 can differ in the part that matters, and a low correlation with the target does not make a feature useless (section 9, trap 3). The matrix shows where to look. Decide by the score on **held-out data**: rows new to the model.

## 6. The variance of a sum

Write $a = X - \mu_X$ and $b = Y - \mu_Y$. The mean of $X + Y$ is $\mu_X + \mu_Y$, by linearity, so the distance of the sum from its mean is $a + b$. Then:

$$
\begin{aligned}
\text{Var}(X+Y) &= E[(a+b)^2] \\
&= E[a^2] + 2E[ab] + E[b^2] \\
&= \text{Var}(X) + \text{Var}(Y) + 2\,\text{Cov}(X,Y)
\end{aligned}
$$

Variances add only when the covariance is zero. For a difference the last sign flips: $\text{Var}(X-Y) = \text{Var}(X) + \text{Var}(Y) - 2\,\text{Cov}(X,Y)$.

### Back to the two models

Suppose each error has mean 0 and standard deviation 2, so variance 4. With correlation $\rho$, the covariance is $\rho \times 2 \times 2 = 4\rho$. Averaging divides the sum by 2, and so divides its variance by 4:

$$
\text{Var}\left(\frac{A+B}{2}\right) = \frac{4 + 4 + 8\rho}{4} = 2 + 2\rho
$$

| Correlation of the errors | Variance of the average | Standard deviation |
|---|---|---|
| 0 | 2 | 1.41 |
| 0.5 | 3 | 1.73 |
| 1 | 4 | 2.00 |

![Two errors drawn as arrows, at correlation 0, 0.5 and 1, with their average](../images/error-arrows.svg)

This is the cosine picture again. Each error is an arrow, its length is the standard deviation, and the correlation is the cosine of the angle between them. At a right angle, the average is clearly shorter than either arrow. When both point the same way, it is no shorter at all.

So the number to measure is **the correlation of the errors**, not of the predictions. Two decent models have correlated predictions because both follow the truth: both say it is warm in July. Subtract the truth first.

### More than two models

With $k$ models, each with variance $\sigma^2$, and every pair with correlation $\rho$, the sum has $k$ variances and $k(k-1)$ covariances of $\rho\sigma^2$. Divide by $k^2$:

$$
\text{Var}(\text{average}) = \frac{\sigma^2}{k}\bigl(1 + (k-1)\rho\bigr) = \rho\sigma^2 + \frac{(1-\rho)\,\sigma^2}{k}
$$

The second part goes to zero as you add models. The first part never moves. With $\sigma^2 = 4$ and $\rho = 0.5$, two models give 3, ten give $2 + 0.2 = 2.2$, and a million give 2. **More models cannot remove the error that they share.**

That is why a random forest tries to make its trees different from each other: lesson 4.9 (Trees and forests).

### When averaging hurts

What if model B is worse, with variance 16? With $\rho = 0$, the plain average has variance $(4 + 16)/4 = 5$. Model A alone has 4, so averaging made things worse.

Weights do better. Give A the weight $w$ and B the weight $1 - w$. The variance is $4w^2 + 16(1-w)^2$. Set the slope to zero: $8w - 32(1-w) = 0$, so $w = 0.8$, and the variance is $4 \times 0.64 + 16 \times 0.04 = 3.2$. The weak model helps after all, if you listen to it less. Just do not choose the weight on the data that gives the final score.

### The same formula, turned around

When you compare two models on the same test questions, you look at the *difference* of their scores. There, a high correlation is good news. With variance 4 each and $\rho = 0.5$, the difference has variance $4 + 4 - 4 = 4$. On two separate sets of questions you would get 8. [Lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) shows this on real search results: the same gain has a range of 0.054 ± 0.050 from two averages, and 0.054 ± 0.022 question by question.

## 7. Squared error is variance plus bias squared

So far each error had mean 0. Real models can also be wrong in the same direction every time. That is **bias**: the mean of the error.

Let $D$ be a model's error, with mean $b$. We showed that $\text{Var}(D) = E[D^2] - b^2$. Move $b^2$ to the other side:

$$
E[D^2] = \text{Var}(D) + b^2
$$

The left side is the **mean squared error**. Its two parts are how much the errors spread, and how far off centre they are.

**By hand.** The truth is 9. Three versions of a model, each trained on different data, say 8, 10 and 12. The errors are -1, 1 and 3.

- Mean squared error: $11/3 \approx 3.67$.
- Bias: $(-1 + 1 + 3)/3 = 1$, so bias squared is 1.
- Variance: distances from 1 are -2, 0, 2, so $(4 + 0 + 4)/3 = 8/3 \approx 2.67$.

And $2.67 + 1 = 3.67$.

What does averaging do to each part? Expectations add up, so two models with bias 1 have an average with bias 1. With variance 4 each and uncorrelated errors, the squared error goes from $4 + 1 = 5$ to $2 + 1 = 3$.

**Averaging cures wobble. It does not cure a shared mistake.** If two thermometers both hang in the sun, their average is still too warm. Lesson 4.7 (Too simple, too flexible) shows how to trade one part against the other.

## 8. Why divide by n - 1?

When we estimate a variance from $n$ values, there is a small trap. Take a population where 0 and 2 are equally likely. The mean is 1 and every value is at distance 1, so the true variance is 1. Draw two values. There are four equally likely samples:

| Sample | Sample mean | Sum of squared distances | Divided by $n = 2$ | Divided by $n - 1 = 1$ |
|---|---|---|---|---|
| 0, 0 | 0 | 0 | 0 | 0 |
| 0, 2 | 1 | 2 | 1 | 2 |
| 2, 0 | 1 | 2 | 1 | 2 |
| 2, 2 | 2 | 0 | 0 | 0 |
| **Average** | | | **0.5** | **1** |

Dividing by $n$ gives half the truth on average. Dividing by $n - 1$ is right on average.

**Where does the loss come from?** The distances are from the *sample* mean, not the true mean. The sample mean sits in the middle of its sample, so the distances look too short.

> Optional, go deeper: the exact amount. You can go on with section 9.

Here is the exact amount. For any sample,

$$
\sum_i (x_i - \bar{x})^2 = \sum_i (x_i - \mu)^2 - n(\bar{x} - \mu)^2
$$

This is the short form of the variance again, for the numbers $x_i - \mu$, multiplied by $n$. Take expectations on the right. The first sum gives $n\sigma^2$. For the second we need the variance of $\bar{x}$. The values are independent, so their variances add up to $n\sigma^2$, and dividing the sum by $n$ divides the variance by $n^2$. That leaves $\sigma^2/n$. So:

$$
n\sigma^2 - n \cdot \frac{\sigma^2}{n} = (n-1)\,\sigma^2
$$

Divide by $n - 1$ and you get $\sigma^2$. The correction matters for 5 values and hardly at all for 5,000. It also assumes independent values, so copies of the same row break it.

## 9. Build it, and the traps

The formulas become a few lines of NumPy, with the correlation written as a cosine:

```python
def correlation(x, y):
    dx, dy = x - x.mean(), y - y.mean()
    return dx @ dy / np.sqrt((dx @ dx) * (dy @ dy))


def variance_of_average(var_a, var_b, rho):
    cov = rho * np.sqrt(var_a * var_b)
    return (var_a + var_b + 2 * cov) / 4
```

The script first checks the hand sums with these functions, and the functions against `np.cov` and `np.corrcoef`.

**Trap 1: NumPy uses two different defaults.** [`np.var`](https://numpy.org/doc/stable/reference/generated/numpy.var.html) divides by $n$. [`np.cov`](https://numpy.org/doc/stable/reference/generated/numpy.cov.html) divides by $n - 1$. (Checked on 23 December 2026.) Mix them on our four days and you get $3.667/2.850 = 1.286$, an impossible correlation. Set `ddof` yourself, or call `np.corrcoef`.

**Trap 2: rows or columns.** `np.cov` and `np.corrcoef` expect one variable per *row*. Our tables keep one variable per column, so pass `rowvar=False`.

**Trap 3: zero correlation is not "no relation".** Take $x = -2, -1, 0, 1, 2$ and $y = x^2 = 4, 1, 0, 1, 4$. If you know $x$, you know $y$ exactly. But the mean of $x$ is 0, and $\sum x\,y = -8 - 1 + 0 + 1 + 8 = 0$, so the correlation is 0. Correlation only sees straight lines.

**Trap 4: one point can make a correlation.** The corners of a square have correlation 0. Add one point far away on the diagonal, and the correlation is close to 1. Always draw the points.

And a correlation, however strong, does not say what causes what: lesson 4.27 (Predicting is not changing).

## 10. The lab: predict it before you see it

We forecast the error of an average from biases, variances and correlation, then test the forecast on new data.

**The data.** The true curve is one wave of a sine. A training set is 20 points on that curve, with normal noise of standard deviation 0.3. The script makes 4,000 pairs of training sets, A and B. On each one it fits a polynomial by least squares (the curve with the smallest sum of squared misses, see lesson [2.18](../intermediate/18-least-squares.md)) and predicts at $x = 0.35$. We know the curve, so we know the exact error.

**What is compared.** The average against the better single model, for four pairs:

| Case | Model 1 | Model 2 | Idea |
|---|---|---|---|
| 1 | degree 9 on A | degree 9 on A | the same model twice |
| 2 | degree 5 on A | degree 9 on A | different models, same data |
| 3 | degree 9 on A | degree 9 on B | same recipe, separate data |
| 4 | straight line on A | straight line on B | both far too simple |

**How it stays honest.** The formula is plain algebra, so on one fixed set of errors it agrees perfectly and proves nothing. The script therefore makes its forecast, and picks the best single model, on the first 2,000 repeats. It measures the error on the other 2,000.

**The score** is the mean squared error, with a range of 1.96 standard errors on each side, which [lesson 2.12](12-sampling-and-clt.md) explains. A forecast can fall outside the range by chance. The forecast is itself estimated from 2,000 repeats, and the range does not count that noise, so expect it more often than 1 time in 20. If it does so with every seed, look for a bug.

> Run it yourself: `python code/variance_lab.py`

First write down which cases you expect to gain. Then read the result:

- **Case 1.** The two errors are identical, so the correlation must be 1 and the gain must be zero. If not, the code is wrong.
- **Case 2.** Both models saw the same noise, so expect related errors. If one model is much steadier than the other, the plain average can be worse than the steadier one, and the gain is negative. That is section 6, not a bug.
- **Case 3.** The training sets are independent, so the true correlation is 0. The measured one will not be exactly 0. This is the case that averaging is made for.
- **Case 4.** The true correlation is again 0, so averaging cuts the variance. But a straight line cannot follow a wave. Both models miss in the same direction, and that part of the error stays.

**What this does not show.** Case 3 had two complete training sets. In real life you have one. **Bagging** draws several training sets from it, with repeats, and averages the models. Their errors are correlated, so the gain is smaller. Breiman's paper, listed below, says that it helps when small changes in the training data change the model a lot. In our words: when variance is the problem.

## 11. Use it at work

Before you build an **ensemble** (several models whose predictions are combined), take both models' predictions on the same held-out data and subtract the truth. Work out the biases, the variances and the correlation of the errors, and put them in the formula. If the forecast gain is not worth running two models for every request, stop. Otherwise confirm it on data that you have not used yet.

This is for squared error. If your models vote on a class, the formula does not carry over. Count how often both are wrong on the same example.

## Exercises

**1. By hand.** $X$ is 0 with probability 0.8 and 10 with probability 0.2. Find the mean, the variance and the standard deviation. Then find the average distance from the mean. (Answer: mean 2; $E[X^2] = 20$, so the variance is $20 - 4 = 16$ and the standard deviation 4; average distance $0.8 \times 2 + 0.2 \times 8 = 3.2$.)

**2. By hand.** $x = 1, 2, 3$ and $y = 3, 1, 2$. Find the covariance over $n$, and the correlation. (Answer: distances $-1, 0, 1$ and $1, -1, 0$; the products add to $-1$, so the covariance is $-1/3$. Both variances are $2/3$, so the correlation is $-0.5$.)

**3. Will it help?** Model A has bias 0 and error variance 9. Model B has bias 0 and error variance 16. The error correlation is 0.5. Should you use the plain average instead of A? (Answer: no. The covariance is $0.5 \times 3 \times 4 = 6$, so the average has variance $(9 + 16 + 12)/4 = 9.25$, slightly worse than A alone.)

**4. Harder.** Find the best weight $w$ for model A in general, by minimising $w^2\sigma_A^2 + (1-w)^2\sigma_B^2 + 2w(1-w)c$, where $c$ is the covariance. Use it on exercise 3 with $\rho = 0.5$. (Answer: $w = (\sigma_B^2 - c)/(\sigma_A^2 + \sigma_B^2 - 2c)$. Here $w = 10/13 \approx 0.77$. The variance is $108/13 \approx 8.31$, a small gain over 9.)

## Check yourself

<details>
<summary>Do you need independence to add expectations? And to add variances?</summary>

Expectations always add. Variances add only if the covariance is zero. Independence is enough for that, but not required.
</details>

<details>
<summary>You average 50 models and the error stops falling after about 10. Why?</summary>

The part that shrinks with more models is already small. What is left is the shared part, $\rho\sigma^2$, plus the squared bias. You need models that differ more, or models with less bias.
</details>

<details>
<summary>The predictions of two models have correlation 0.98. Is averaging them useless?</summary>

You cannot tell yet. Both follow the truth, so their predictions agree. Ask for the correlation of the errors.
</details>

## Summary

- Expectation is the balance point, and expectations always add up. Variance is $E[X^2] - E[X]^2$.
- The variance of a sum has an extra part, twice the covariance. Correlation is that covariance without units, and it is a cosine.
- A correlation matrix shows all pairs of columns at once. It cannot show a relation between three.
- Averaging two models helps when their errors are of similar size and have low correlation.
- Mean squared error is variance plus bias squared. Averaging leaves a shared bias alone.
- Divide by $n - 1$ when you measure around the sample mean, and check what your library does.

**Next: [2.12 Samples and the Central Limit Theorem](12-sampling-and-clt.md).** A score on 100 examples is an average too. We use the variance of a sum to say how far that score could be from the truth.

## Further reading

- Breiman, [*Bagging Predictors*](https://link.springer.com/article/10.1007/BF00058655) (1996). Averages models trained on resampled data, and explains why unstable models gain the most.
- [Seeing Theory](https://seeing-theory.brown.edu/), Brown University. Free interactive pictures of expectation, variance and correlation.
