# 4.7 Too Simple, Too Flexible

A model with enough freedom can repeat its training data perfectly and still know nothing. A model with too little freedom misses a pattern that is plainly there. This lesson gives you a way to tell the two apart, a reason why both happen, and a dial to move between them.

By the end you will be able to:

- explain why a training error of zero proves nothing
- split the error of a model into bias, variance and noise, by hand
- derive ridge and lasso for one feature, and say why only lasso gives weights of exactly zero
- choose the strength of a penalty without touching the test rows
- read a learning curve and decide whether more data would help

**You need:** [4.4 Linear regression](04-linear-regression.md) and [4.6 Preparing features](06-preparing-features.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/regularization_lab.py`](../code/regularization_lab.py). Most of it uses generated data, where we know the true curve. On real data you can never see bias and variance separately.

## 1. The problem: a perfect score

Here is a method that needs no training. To predict a new row, find the training row that is most similar and copy its label. This is **1-nearest-neighbour**.

Now measure its error on the training rows. The most similar row to each row is that row itself. So it copies the correct answer, every time. As long as no two rows have the same features and different labels, the training error is exactly zero, on any data. It would be zero if the labels were coin flips.

A score that comes out perfect on pure noise cannot be evidence that something was learned. The training error answers "how well can this model repeat what it saw?" We want to know "how well will it do on rows it has not seen?"

### A dial from flexible to simple

Copying one neighbour is nervous: one strange row decides everything near it. So take the mean of the $k$ nearest rows. This is **k-nearest neighbours**, or k-NN.

Four training rows, with $x = 1, 2, 3, 4$ and $y = 1, 3, 2, 6$. Predict at $x = 2.2$. The distances are 1.2, 0.2, 0.8 and 1.8.

| $k$ | Neighbours used | Prediction |
|---|---|---|
| 1 | $x = 2$ | 3 |
| 3 | $x = 2, 3, 1$ | (3 + 2 + 1)/3 = 2 |
| 4 | all | 12/4 = 3 |

With $k$ equal to the number of rows, every prediction is the overall mean, whatever the features say. That is the constant baseline from [lesson 4.2](02-what-a-model-has-to-beat.md). So $k$ is a dial with "memorise everything" at one end and "ignore everything" at the other. Neither end is what you want.

- **Overfitting:** the model has followed the accidents of its training rows. Low error on them, clearly higher error on new ones.
- **Underfitting:** the model is too simple for the pattern. High error on both.

## 2. Why both ends fail

Say the labels come from a true curve $f$ plus noise: $y = f(x) + \varepsilon$. The noise has mean 0 and variance $\sigma^2$, and no model can predict it.

> Optional, go deeper: the next lines show why the error splits into three parts. The result is enough for now: expected squared error = noise + bias squared + variance. Read on from the three points below the formula.

Imagine that you could collect the training data again and again, and fit the model each time. At one fixed point $x$ you would get a different prediction $\hat f$ each time. Call the average of all those predictions $m$. Now take the error on a new label and add and subtract $m$:

$$
y - \hat f = \varepsilon + (f - m) + (m - \hat f)
$$

Square it and take the average over all those repeats. The products between the three parts vanish: the new noise averages to zero and has nothing to do with $\hat f$, and $m - \hat f$ averages to zero because $m$ is the average of $\hat f$. What is left is

$$
\text{expected squared error} = \underbrace{\sigma^2}_{\text{noise}} + \underbrace{(f - m)^2}_{\text{bias}^2} + \underbrace{\text{Var}(\hat f)}_{\text{variance}}
$$

- **Bias** is how far off the model is *on average*. A straight line through a curve stays wrong, however much data you collect.
- **Variance** is how much the prediction jumps when the training rows change.
- **Noise** is the floor. No model gets below it.

**By hand.** The true value at some point is 10, and the noise variance is 1. We fit two models on three different samples each.

| Model | Predictions | Mean | Bias² | Variance | Total with noise |
|---|---|---|---|---|---|
| rigid | 7, 8, 9 | 8 | (10 - 8)² = 4 | (1 + 0 + 1)/3 = 0.67 | 5.67 |
| flexible | 6, 10, 14 | 10 | 0 | (16 + 0 + 16)/3 = 10.67 | 11.67 |

Check the first row directly: the squared distances to 10 are 9, 4 and 1, with mean 4.67, which is 4 + 0.67.

The flexible model is exactly right on average. It still loses, because you do not get the average. You get one sample and one fit. **It can pay to be slightly wrong on purpose, if that makes you much steadier.**

### The same thing for k-NN

If the neighbours are so close that the true curve hardly changes between them, the prediction is $f$ plus the mean of $k$ noise values. That mean has variance $\sigma^2/k$. So the expected error is about

$$
\sigma^2 + \frac{\sigma^2}{k} + \text{bias}^2
$$

With $k = 1$ that is $2\sigma^2$: twice the floor, from a model whose training error is zero. With $k = 4$ it is $1.25\sigma^2$. A larger $k$ lowers the variance further, but it has to reach for rows that are farther away, where $f$ is different. That is the bias.

"Close" is also a luxury that disappears when you have many columns. Spread rows evenly over a box with $d$ columns, each from 0 to 1. To catch 1% of the rows, a small box needs sides of length $0.01^{1/d}$. For one column that is 0.01. For ten columns it is 0.63, more than half the range of every column. Your "neighbours" are then not near at all. This is called the **curse of dimensionality**, and it is why k-NN suits tables with few columns.

## 3. Ridge: pay for large weights

For a linear model, the dial is not $k$. Its freedom lies in the weights. When there are many columns, or two that say nearly the same, the weights can become large with opposite signs, just to pass through a few noisy points. So we add a price for large weights:

$$
\text{minimise} \quad \sum_i (y_i - \hat y_i)^2 + \lambda \sum_j w_j^2
$$

This is **ridge regression**. The dial $\lambda$ (lambda) is zero or more. This whole idea, adding a price for complexity, is called **regularisation**.

**Derive it for one feature.** Centre $x$ and $y$ first, so that the intercept drops out. Write $S_{xy} = \sum x_i y_i$ and $S_{xx} = \sum x_i^2$. The loss is

$$
L(w) = \sum (y_i - w x_i)^2 + \lambda w^2
$$

$$
L'(w) = -2 S_{xy} + 2 w S_{xx} + 2 \lambda w = 0
\quad\Rightarrow\quad
w = \frac{S_{xy}}{S_{xx} + \lambda}
$$

With $\lambda = 0$ this is the slope from lesson 4.4. A larger $\lambda$ makes the bottom larger, so the weight shrinks towards zero. It never gets there.

**By hand.** Take $x = -1, 0, 1$ and $y = -2, -1, 3$. Both have mean 0. Then $S_{xy} = 2 + 0 + 3 = 5$ and $S_{xx} = 2$.

| $\lambda$ | 0 | 2 | 8 |
|---|---|---|---|
| ridge weight $5/(2 + \lambda)$ | 2.5 | 1.25 | 0.5 |

With many columns, the same steps give one formula with matrices: $w = (X^\top X + \lambda I)^{-1} X^\top y$. (If you skipped the matrix lines in lesson 4.4, read it as $S_{xy}/(S_{xx} + \lambda)$ for all columns at once, and go on with the two rules.) Adding $\lambda$ along the diagonal also repairs the case where two columns are copies of each other and $X^\top X$ has no inverse.

Two rules follow from the formula:

- **Scale the columns first.** The price depends on the size of $w$, and that depends on the unit of the column.
- **Do not penalise the intercept.** It only sets the general level.

### When is shrinking a good deal? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Now use section 2. Suppose the true weight is $w^*$ and the noise variance is $\sigma^2$. The unpenalised weight is right on average and has variance $\sigma^2/S_{xx}$. Ridge multiplies it by $c = S_{xx}/(S_{xx} + \lambda)$. So the expected squared error of the ridge weight is

$$
\underbrace{(1 - c)^2\, w^{*2}}_{\text{bias}^2} + \underbrace{c^2\, \sigma^2 / S_{xx}}_{\text{variance}}
$$

Take $S_{xx} = 2$ and $\sigma^2 = 4$, so the variance without a penalty is 2.

| True weight | $\lambda = 0$ ($c = 1$) | $\lambda = 2$ ($c = 0.5$) |
|---|---|---|
| 1 | 0 + 2 = **2** | 0.25 + 0.5 = **0.75** |
| 3 | 0 + 2 = **2** | 2.25 + 0.5 = **2.75** |

With a weak true effect, shrinking cuts the error by more than half. With a strong one, the same $\lambda$ does harm. The best $\lambda$ here is $\sigma^2 / w^{*2}$: 4 in the first case, 0.44 in the second. It depends on the true weight, which you do not know. That is why $\lambda$ has to be chosen on held-out rows.

## 4. Lasso: weights of exactly zero

**Lasso** charges for the size of a weight instead of its square:

$$
\text{minimise} \quad \tfrac12 \sum_i (y_i - \hat y_i)^2 + \lambda \sum_j |w_j|
$$

(The half only makes the formulas shorter.) For one centred feature with $S_{xy} > 0$, look for a positive weight. There $|w| = w$, so

$$
-S_{xy} + w S_{xx} + \lambda = 0 \quad\Rightarrow\quad w = \frac{S_{xy} - \lambda}{S_{xx}}
$$

If $\lambda$ is larger than $S_{xy}$, this gives a negative number, which contradicts "a positive weight". Trying a negative weight fails in the same way. Then the best point is the corner itself, $w = 0$. In one formula, for $S_{xy} > 0$: $w = \max(S_{xy} - \lambda, 0)/S_{xx}$.

In our example: $\lambda = 2$ gives $(5 - 2)/2 = 1.5$, and $\lambda = 5$ gives exactly **0**.

![The ridge curve falls towards zero and never arrives. The lasso line reaches zero at lambda 5](../images/ridge-and-lasso.svg)

**Why does only lasso arrive at zero?** Think of two forces on the weight. The data pull it away from zero. At $w = 0$ that pull has strength $S_{xy} = 5$. The penalty pushes it back:

- The ridge push is proportional to $w$. Close to zero there is almost no push left, so even a weak pull from the data wins. The weight stays small, but not zero.
- The lasso push is $\lambda$, always the same, however small the weight is. If the pull is weaker than that, the weight cannot leave zero.

So lasso does two jobs: it shrinks, and it drops columns. That is useful when you believe that only a few of many columns matter, or when each column costs money to collect.

### Twins

Lasso has a weakness. Suppose two columns are copies, and together they need a weight of 2.

| Split of the weight | Ridge price $w_1^2 + w_2^2$ | Lasso price $\lvert w_1\rvert + \lvert w_2\rvert$ |
|---|---|---|
| 2 and 0 | 4 | 2 |
| 1 and 1 | **2** | 2 |

Ridge prefers to share. Lasso does not care, so when the columns are *nearly* copies, tiny accidents in the sample decide which one stays. Collect the data again, and the other twin may survive. So never read a lasso list as "these columns matter and those do not". It says "with these, I did not need those". `ElasticNet` mixes both prices for this case.

## 5. Build it

```python
def ridge_fit(X, y, lam):
    """Minimise squared error + lam * sum(w^2). The intercept is not penalised."""
    x_mean, y_mean = X.mean(axis=0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ yc)
    return w, y_mean - x_mean @ w
```

The line with `solve` finds all weights at once. For a single column, `Xc.T @ Xc` is $S_{xx}$ and `Xc.T @ yc` is $S_{xy}$, so it gives the $S_{xy}/(S_{xx} + \lambda)$ from section 3.

Centring keeps the intercept out of the penalty. It is worked out at the end from the means.

> Optional, go deeper: how a program solves the lasso. Read on from "The library uses other units".

Lasso has no such formula for many columns, because of the corner at zero. But for *one* weight, with the others held still, we have just solved it. So go round the columns, again and again, and solve one at a time. This is **coordinate descent**:

```python
    for _ in range(rounds):
        for j in range(len(w)):
            rest = yc - Xc @ w + Xc[:, j] * w[j]           # what the other columns leave over
            sxy = Xc[:, j] @ rest
            w[j] = np.sign(sxy) * max(abs(sxy) - lam, 0) / sxx[j]
```

The sign handles negative weights. (The full function in the script also skips columns that never change.)

**The library uses other units.** [`Ridge`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) minimises exactly our formula, so `alpha` is our $\lambda$. [`Lasso`](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html) divides the squared error by $2n$, so its `alpha` is our $\lambda/n$. For our three rows, $\lambda = 2$ means `alpha=2/3`. In `LogisticRegression` the dial is turned round: `C` is $1/\lambda$, so a *small* `C` is a strong penalty. (From version 1.10 on, `alpha` replaces `C`.) The penalty there is on by default, which surprises many people.

> Run it yourself: `python code/regularization_lab.py`

It first prints our weights beside those of scikit-learn. They should agree with each other and with the numbers above.

## 6. Lab 1: see bias and variance

The true curve is one full sine wave with noise of standard deviation 0.3, so the floor is $0.3^2 = 0.09$. The script draws 30 points, fits a model, and repeats that 500 times with new points. For each model it reports bias², variance, their sum with the noise, and an error measured directly on fresh labels.

The models are polynomials of degree 1, 3, 5 and 9, the degree 9 one again with three values of $\lambda$, and k-NN with $k = 1, 3, 9, 30$.

How to read it:

- **Check the sum first.** It should be close to the measured error in each row. If not, the maths or the code is wrong.
- **Go down the polynomials.** Bias should fall and variance should rise. Look at where the total is lowest. It need not be the model with the least bias.
- **Compare degree 9 with and without the penalty.** The polynomial is the same. If a moderate $\lambda$ gives a lower total, you have bought steadiness with a little bias. If a large $\lambda$ gives a high total, the bias has taken over.
- **In k-NN,** $k = 30$ uses all 30 rows, so it must predict the mean.

A second table shows **learning curves**: training error and fresh error for 15, 30, 100 and 1,000 rows, for degree 1 and degree 9.

| What you see as rows are added | What it means | What to do |
|---|---|---|
| training error low, fresh error far above it, the gap closing | variance | more rows, or a stronger penalty |
| both errors high and close together | bias | better columns or a more flexible model; more rows will not help |
| both close to the floor | done | stop |

On real data you do not know the floor, so "high" means high compared with your baseline and with what the decision needs.

A last line counts how often lasso keeps only the first or only the second of two almost equal columns over 200 samples. If both counts are well above zero, the "selected feature" was a matter of luck.

## 7. Lab 2: ridge on real data

The second lab uses [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (UCI, licence CC BY 4.0, page checked 2026-12-23), the daily bike rentals from lesson 4.4. We predict `cnt` from the calendar only: month, weekday, working day, holiday and a slowly growing time column. The weather of the day is left out, because on the day of the forecast you would not know it.

Then we give the model far too much freedom on purpose, by adding the product of every pair of columns. With month times weekday and all the rest, there are over a hundred columns for fewer than 500 fitting rows.

**Keeping it honest.** The last 20% of the days are locked as the test. The last 20% of what remains is for validation. We fit on the oldest part with nine values of $\lambda$, from 0.001 to 100,000, and choose the one with the lowest validation MAE. Then we refit on everything before the test. The baseline is the mean for the same month and weekday. The range for the difference comes from resampling whole weeks ([lesson 4.8](08-cross-validation.md)).

> Run it yourself: `python code/regularization_lab.py --bike data/day.csv`

How to read it:

- **The error on seen rows** can only stay or get worse in squared error as $\lambda$ grows. It will never tell you which $\lambda$ to use.
- **The validation error** may fall and then rise. If the best value is at the end of the list, extend the list.
- **The chosen $\lambda$ against 0.001 on the test days.** If the chosen one is better, the penalty earned its place.
- **Against the baseline.** A range below zero means that ridge beats the calendar mean. If it includes zero, or lies above it, the simple table is as good or better, and easier to explain. The number of rentals grew over the two years, so the last part differs from the first. A gap between validation and test can come from that change, and not from overfitting.

## 8. Other dials, same idea

Every flexible method has a dial of this kind: the depth of a tree and the number of rows in a leaf ([4.9](09-trees-and-forests.md)), the learning rate and the number of steps in boosting ([4.10](10-gradient-boosting.md)). More training rows reduce variance too, and they add no bias.

## 9. Where it breaks

**A gap is not always overfitting.** If the test rows come from a later time or from other customers, a model can fail there without having overfitted. Make a second check on held-out rows from the *training* period. Good there and bad later means that the world moved.

**The U-shape is not a law.** The usual picture says that the error falls and then rises as models get more flexible. For very large models it can fall again beyond the point where they fit the training data perfectly. [Belkin and others](https://arxiv.org/abs/1812.11118) called this double descent. For the tables and models in this course, trust your validation error, not a picture.

**Shrunken weights are biased on purpose.** Do not read a ridge or lasso weight as the size of an effect, and do not compute an ordinary confidence interval from it. Prediction and explanation are different jobs. Lesson [4.33](../advanced/33-causes-without-an-experiment.md) covers the second one.

**The dial was chosen on the validation rows.** So their error is now slightly too good. With nine values of $\lambda$ that is a small problem. With nine hundred it is not, and this is where the next lesson starts.

## Exercises

**1. By hand.** For $S_{xy} = 5$ and $S_{xx} = 2$, find the ridge weight and the lasso weight for $\lambda = 3$. (Answer: ridge 5/5 = 1, lasso (5 - 3)/2 = 1.)

**2. By hand.** A model predicts 11, 13 and 12 at a point where the truth is 10. The noise variance is 2. Find bias², variance and the expected error on a new label. (Answer: the mean is 12, bias² = 4, variance = 2/3 = 0.67, total 6.67.)

**3. By hand (optional).** For $S_{xx} = 2$, $\sigma^2 = 4$ and a true weight of 1, work out the expected squared error of the ridge weight for $\lambda = 4$. Is it better than for $\lambda = 2$? (Answer: $c = 1/3$, so $4/9 + (1/9) \times 2 = 0.667$. Yes, it beats 0.75. It is the best value.)

**4. In code.** Change the noise in the lab from 0.3 to 0.05, and then to 1. Before you run it, say which way the best polynomial degree should move. (Answer: less noise means less variance, so more flexibility pays. With more noise, a simpler model should win.)

**5. Harder.** Add lasso to the Bike Sharing lab and choose its $\lambda$ on the validation rows. List the columns it keeps. Repeat with the validation part moved four weeks earlier. How many columns are on both lists, and how close are the two test errors? (How to read it: different lists with nearly equal errors are the twins problem on real data. The prediction is stable. The story about which columns matter is not.)

## Check yourself

<details>
<summary>A colleague shows a training error of zero. What do you ask?</summary>

What the error is on rows the model has not seen, how those rows were chosen, and what a simple baseline scores on them.
</details>

<details>
<summary>Both errors are high and nearly equal. Should you collect more rows?</summary>

Probably not. That is bias. Look for better columns or a more flexible model.
</details>

<details>
<summary>Why can a biased model have a lower error than an unbiased one?</summary>

You only get one sample. If a little bias removes a lot of variance, the sum of the two is smaller.
</details>

<details>
<summary>Why does ridge never give a weight of exactly zero?</summary>

Its push is proportional to the weight and vanishes near zero, so any pull from the data wins there. (Only when the data do not pull at all, $S_{xy} = 0$, is the weight zero.)
</details>

## Summary

- A training error only says how well a model repeats what it saw.
- Expected squared error = noise + bias² + variance. Simple models suffer from bias, flexible ones from variance.
- Ridge shrinks all weights and shares between twins. Lasso can set weights to exactly zero, and picks between twins almost at random.
- The best strength depends on the unknown truth, so choose it on validation rows, after scaling.
- More rows cure variance. They do not cure bias.

**Next: [4.8 Cross-Validation and Tuning](08-cross-validation.md).** One validation split is itself a matter of luck. We will use every row for checking, and then find out how much of a winner's score is luck.

## Further reading

- James, Witten, Hastie, Tibshirani and Taylor, [An Introduction to Statistical Learning](https://www.statlearning.com/). Free PDF, with a Python edition. Read the chapter on model selection and regularization.
- Hastie, Tibshirani and Friedman, [The Elements of Statistical Learning](https://hastie.su.domains/ElemStatLearn/). The same subject in more depth.
- scikit-learn, [Linear models](https://scikit-learn.org/stable/modules/linear_model.html). The exact formulas behind `Ridge`, `Lasso` and `ElasticNet`.
