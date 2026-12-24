# 4.5 Logistic Regression

Will this customer buy? Will this machine fail? The label is yes or no, and the useful answer is a probability, because a probability can be combined with costs.

Logistic regression is linear regression with one change: the straight line no longer predicts the probability itself, but its *log-odds*. That gives you probabilities between 0 and 1, a loss with a single valley, and weights you can put into words.

By the end you will be able to:

- say why a straight line is the wrong shape for a probability
- derive the sigmoid and the log loss without notes (the gradient is optional)
- take a training step by hand
- translate a weight into words, without confusing odds and probability
- recognise the case where the weights grow without end

**You need:** [lesson 4.4](04-linear-regression.md), derivatives and the chain rule (lesson 2.6), and maximum likelihood (lesson 2.13). **Time:** about 2 hours with the lab.

The code is [`code/logistic_regression_lab.py`](../code/logistic_regression_lab.py). It has not been run yet, so there are hand sums here and no measured results.

## 1. A line that predicts 110%

Four visitors of a web shop. $x$ is the number of visits this month, and $y$ is 1 if they bought:

| $x$ | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| $y$ | 0 | 0 | 1 | 1 |

Fit a line as in lesson 4.4. The means are 2.5 and 0.5, $S_{xy} = 0.75 + 0.25 + 0.25 + 0.75 = 2$ and $S_{xx} = 5$. So the line is $\hat y = 0.4x - 0.5$.

For 4 visits it predicts **1.1**, and for 1 visit **$-0.1$**. A probability of 110% has no meaning. Cutting the values off at 0 and 1 does not repair the model, because there is a second problem.

Add a fifth visitor with 10 visits who bought. Now $\bar x = 4$, $\bar y = 0.6$, $S_{xx} = 50$ and $S_{xy} = 5$. The line becomes $\hat y = 0.1x + 0.2$. Say we call it a likely sale from 0.5 upwards. Before, that point was at 2.5 visits. Now it is at 3, and the visitor with 3 visits is exactly on the border.

**An easy, obvious case has made the model worse at the hard ones.** At $x = 10$ a slope of 0.4 would have predicted 3.5, and squared error punishes "too right" as much as wrong. We need a shape that flattens out, and a loss that does not punish being right.

## 2. From probability to a scale without borders

A line can produce any number, from minus to plus infinity. A probability cannot. So we look for a way to rewrite $p$ until it has no borders.

**Step 1: odds.** The odds are the chance of yes divided by the chance of no:

$$
\text{odds} = \frac{p}{1-p}
$$

At $p = 0.8$ the odds are $0.8/0.2 = 4$, or "4 to 1". Odds have no upper border, but they cannot go below 0.

**Step 2: the log.** The log of a number between 0 and infinity can be anything:

| $p$ | 0.01 | 0.2 | 0.5 | 0.8 | 0.99 |
|---|---|---|---|---|---|
| odds | 0.0101 | 0.25 | 1 | 4 | 99 |
| log-odds | $-4.60$ | $-1.39$ | 0 | 1.39 | 4.60 |

The **log-odds**, also called the **logit**, have no borders, and they treat yes and no alike: 0.2 and 0.8 have the same size with opposite signs. This is a scale that a line can live on:

$$
\ln\frac{p}{1-p} = z, \qquad z = b + w_1x_1 + \dots + w_kx_k
$$

$z$ is the **score**, $b$ the intercept and $w$ the weights.

**Step 3: turn it around.** We want $p$. Take the exponential of both sides, multiply by $1 - p$, and collect $p$:

$$
\frac{p}{1-p} = e^z
\;\Rightarrow\; p = e^z - pe^z
\;\Rightarrow\; p = \frac{e^z}{1+e^z} = \frac{1}{1+e^{-z}}
$$

This is the **sigmoid**, written $\sigma(z)$. We did not pick it for its shape. It is what you get if the log-odds follow a straight line.

![The sigmoid curve, with equal steps in the score giving smaller and smaller steps in the probability](../images/sigmoid.svg)

The same step in $z$ moves $p$ a lot in the middle and hardly at all near the ends. One more visit matters for someone who is undecided, and not for someone who buys anyway.

## 3. What a weight means

If $x_1$ goes up by 1 and the other columns stay the same, the log-odds go up by $w_1$. So the *odds* are multiplied by $e^{w_1}$. This factor is called the **odds ratio**.

Take $w_1 = 0.5$. Then $e^{0.5} = 1.65$. What that does to the probability depends on where you start:

| Start $p$ | Odds | Odds x 1.65 | New $p$ |
|---|---|---|---|
| 0.50 | 1 | 1.65 | 0.622 |
| 0.90 | 9 | 14.8 | 0.937 |
| 0.01 | 0.0101 | 0.0167 | 0.0164 |

The same weight adds 12 points, 4 points or less than 1 point. So never say "one more visit raises the chance by 65%". Say "it multiplies the odds by 1.65", or better, give the two probabilities for a typical case.

Two shortcuts:

- **For small $p$, odds and probability are nearly equal**, so there the odds ratio is close to the ratio of probabilities. In the last row 1% became 1.64%. For large $p$ this fails badly. Going from 0.5 to 0.8 is an odds ratio of 4, but the chance is only 1.6 times as large.
- **One unit of $x$ moves the probability by at most $w/4$.** The slope of $p$ in $x$ is $w\,p(1-p)$, and $p(1-p)$ is never above $1/4$.

Everything from lesson 4.4 still holds. The weight belongs to this set of columns, its size depends on the unit, twin columns make it jump, and it is not a cause.

## 4. The loss: how surprised are we?

How do we choose the weights? Take those that make the labels we saw as likely as possible. This is maximum likelihood, from lesson 2.13.

The model gives a row the probability $p$ of being 1. So the probability of the label we saw is $p$ if $y = 1$ and $1 - p$ if $y = 0$. One expression covers both:

$$
p^{\,y}(1-p)^{1-y}
$$

If the rows are independent, we multiply over all of them. A product of thousands of small numbers is hard to handle, so take the log, which turns it into a sum. Put a minus in front so that smaller is better, and divide by $n$. This is the **log loss**:

$$
L = -\frac{1}{n}\sum_i \big[\,y_i\ln p_i + (1-y_i)\ln(1-p_i)\,\big]
$$

For each row only one of the two parts counts: minus the log of the probability given to what happened. If you said 0.9 and it happened, the loss is 0.105. If you said 0.9 and it did *not* happen, it is $-\ln 0.1 = 2.30$. Said with 0.999 and wrong, it is 6.91. Confident mistakes are expensive, and being "too right" costs nothing.

**The baseline.** The best constant probability is the base rate. If 10% of rows are positive, it scores

$$
-(0.1\ln 0.1 + 0.9\ln 0.9) = 0.230 + 0.095 = 0.325
$$

A model with a log loss of 0.40 on such rows is worse than one that ignores every feature. Always compute this number for your own share of positives.

## 5. The gradient, step by step

> Optional, go deeper: the derivation. Take two results with you. The slope for a weight is prediction minus truth, times the feature, averaged over the rows (for the intercept, the feature is 1). And the loss of one row can be written as $\ln(1+e^z) - yz$, which the code in section 6 uses. Then read on from "Two results come for free".

To train, we need the slope of the loss for each weight. Take one row, and first write the loss with $z$. From section 2, $p = e^z/(1+e^z)$ and $1 - p = 1/(1+e^z)$. So

$$
\ln p = z - \ln(1+e^z), \qquad \ln(1-p) = -\ln(1+e^z)
$$

Put both into the loss of one row. The part $\ln(1+e^z)$ appears $y + (1-y) = 1$ times, and what remains is

$$
\ell = \ln(1+e^z) - yz
$$

**The slope in $z$.** The derivative of $\ln(1+e^z)$ is $e^z/(1+e^z)$, which is $p$ again:

$$
\frac{d\ell}{dz} = p - y
$$

**The slope in a weight.** $z$ contains $w_jx_j$, so $dz/dw_j = x_j$. For the intercept it is 1. By the chain rule, and averaged over the rows:

$$
\frac{\partial L}{\partial w_j} = \frac{1}{n}\sum_i (p_i - y_i)\,x_{ij},
\qquad
\frac{\partial L}{\partial b} = \frac{1}{n}\sum_i (p_i - y_i)
$$

Prediction minus truth, times the feature. Linear regression has the same form, with $\hat y$ in place of $p$.

Two results come for free.

**There is only one valley.** The derivative of $p - y$ in $z$ is $p(1-p)$, which is never negative. So the loss of a row bends upwards everywhere, a sum of such curves does too, and walking downhill cannot get stuck in a second-best place. Squared error on top of a sigmoid does not have this property.

**The average is right.** At the bottom, the slope for $b$ is zero, so $\sum p_i = \sum y_i$. On the training rows, the mean prediction equals the share of positives. The same holds inside every group that has its own 0/1 column. This is why logistic regression often gives usable probabilities without repair. A penalty on the weights breaks the part about groups, weighting the classes breaks both, and on new data nothing is promised. Lesson 4.12 checks it.

Unlike in lesson 4.4, setting the slopes to zero gives no formula for $w$, because $w$ sits inside the sigmoid. We have to walk.

### Work it out by hand

Two rows: $x = 1$ with $y = 1$, and $x = -1$ with $y = 0$. Start at $w = 0$, $b = 0$.

- **Predictions.** Both scores are 0, so both $p = 0.5$.
- **Loss.** $-\ln 0.5 = 0.693$ for each row, so the mean is 0.693.
- **Slope of $w$.** $\frac12[(0.5 - 1)(1) + (0.5 - 0)(-1)] = -0.5$.
- **Slope of $b$.** $\frac12[(0.5 - 1) + (0.5 - 0)] = 0$.

Take a step of size 1 against the slope: $w = 0 + 0.5 = 0.5$, and $b$ stays 0. Now the scores are 0.5 and $-0.5$, and the predictions are 0.622 and 0.378. Both rows give their own label the probability 0.622, so the loss is $-\ln 0.622 = 0.474$.

## 6. Build it

The model is short. The care is in the two functions that touch large numbers:

```python
def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


def log_loss(z, y):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def gradient(X, y, intercept, weights):
    error = sigmoid(intercept + X @ weights) - y           # p - y, one per row
    return error.mean(), X.T @ error / len(y)
```

`np.logaddexp(0, z)` computes $\ln(e^0 + e^z)$ without ever holding $e^z$. The plain way fails for a score of 1,000, because $e^{1000}$ is too large for the computer. It also fails for a confident mistake: $p$ gets rounded to exactly 1, and $\ln(1-p)$ becomes minus infinity. So `log_loss` takes the score $z$ and not $p$.

`fit_logistic` starts at zero and repeats "subtract step times slope" until every slope is tiny. The step comes from the data. The loss never bends more than the largest eigenvalue of $X^TX/n$ (with a column of ones) times $1/4$, and one divided by that is a safe step (lesson 2.8, Gradient descent and the learning rate). If it does not arrive, it raises an error, so you never read half-trained weights by accident.

**Check the gradient.** A wrong sign often still trains, only badly. So compare each slope with a measured one. Move a single weight by a tiny $h$ to both sides and compute

$$
\frac{L(w+h) - L(w-h)}{2h}
$$

Do it at some random point and not at the bottom, where all slopes are zero and a wrong formula can hide.

**The library version:**

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(C=np.inf).fit(X_train, y_train)
probability = model.predict_proba(X_test)[:, 1]
```

Three things to know, from the [documentation](https://scikit-learn.org/1.8/modules/generated/sklearn.linear_model.LogisticRegression.html) for version 1.8 (checked 23 December 2026):

- **By default it does not fit the model of this lesson.** It adds a penalty on large weights, with strength $1/C$ and `C=1.0`. `C=np.inf` turns it off. Version 1.8.0 may print a warning about `penalty=None` when you do this. Ignore it. From version 1.10, `C` is being replaced by `alpha`, which equals $1/C$ ([current page](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html)).
- **With the penalty, units matter.** A column in kilometres needs a weight 1,000 times larger than the same column in metres, so it is punished more. Scale the columns first ([lesson 4.6](06-preparing-features.md)).
- `predict` uses a threshold of 0.5. That is a choice about costs, and [lesson 4.11](11-scores-thresholds-rare-classes.md) makes it properly. Keep the probabilities.

> Run it yourself: `python code/logistic_regression_lab.py check`

This compares our code with the hand sums, the measured slopes and scikit-learn. It stops at the first difference.

For more than two classes, each class gets its own score, and the softmax takes the place of the sigmoid (lesson 2.23, Softmax and its gradient). The gradient is still $p - y$.

## 7. The lab: does it find the truth?

With real data you never learn the true weights. So we make data where we know them: three columns of random numbers, true weights 1.0, $-0.5$ and 0, and an intercept of $-1$. For each row we compute the true probability and toss a coin with that chance.

> Run it yourself: `python code/logistic_regression_lab.py`

**What is compared.** Training sets of 50, 200, 800, 3,200 and 12,800 rows, with 200 fresh sets for each size. Every fit is scored by log loss on the same 50,000 new rows. There are two reference points. The *baseline* is the base rate of that training set. The *floor* is the log loss of the true probabilities. It is not zero, because even someone who knows the true chance cannot know how the coin lands.

**How to read it.**

- **The spread of the first weight.** Each size has four times as many rows as the one before. Theory says that the width of the range should about halve each time, because it shrinks with $\sqrt n$. If it stays wide, something is wrong with the fit.
- **The mean of the first weight.** For large samples it should come close to 1.0. For small ones, look whether it is *above* 1. Maximum likelihood tends to give weights that are too large when there are few rows, because a small sample can look cleaner than the truth. A huge mean points to the extreme case in section 8.
- **The third weight.** The truth is 0. See how far from 0 it lands by pure chance at 50 rows. Remember that width when somebody shows you a surprising weight from a small table.
- **Model loss against base-rate loss.** If the model's loss is lower, the features helped. The last column counts how often the model was *worse* than the base rate. If that happens at 50 rows, the signal was real but the weights were too noisy. The base rate, or a penalty, was then the better choice.
- **Model loss against the floor.** The gap is the price of not knowing the weights. It should shrink as rows are added. With real data it may stay, because the shape of the model is wrong. Here it cannot, since we built the data from this very model.

## 8. Where it breaks

### Perfectly separated classes

Return to the hand example. After one step, $w = 0.5$. After the second, $w = 0.878$ and the loss is 0.348. Where does it end?

It does not. All positives have $x > 0$ and all negatives have $x < 0$, so a larger $w$ makes both predictions more certain and both are right. With $b = 0$ the loss is $\ln(1 + e^{-w})$, which falls for ever and never reaches zero. **There are no best weights.** The slope is $-1/(1+e^w)$, so each step is smaller than the last. After 1,000 steps of size 1, $w$ is about 6.9, and it is still climbing.

The program stops when its patience ends, so the "weights" you see depend on the number of steps. The four visitors from section 1 have the same problem: any border between 2 and 3 visits separates them.

This happens with real tables too, mostly in two ways:

- **A small group with one outcome.** All three customers from one town bought. The weight of the town's column grows without end.
- **A leak.** A column that is filled in only after a sale separates the classes perfectly. Treat a perfect separation as a warning first and a success second.

**The repair is a penalty.** Add $\frac{1}{2}w^2$ to $C$ times the total loss, as scikit-learn does. For our two rows with $C = 1$ we minimise $2\ln(1+e^{-w}) + \frac12 w^2$. The slope is zero when $w(1+e^w) = 2$, which gives $w = 0.675$. Check: $0.675 \times (1 + 1.964) = 2.00$. The weight is now finite, but it is our choice of $C$ that made it so, and not the data. The last part of the lab prints the weight for three values of $C$. It must grow with $C$. [Lesson 4.7](07-overfitting-and-regularization.md) shows how to choose it.

### The log-odds are not a straight line

A sick patient may have a temperature that is too high or too low. One weight cannot say "both ends are bad", and the model may give the feature a weight near 0. The same holds when a column matters only for some rows. As in lesson 4.4, you can add a square, a product or groups. [Trees](09-trees-and-forests.md) find such shapes themselves.

To check, sort the rows by the feature, cut them into ten groups, and compare the mean prediction with the share of positives in each group.

### Odds ratios change when you add a column (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Take two groups of equal size, and a treatment given by a coin flip, so nothing is mixed up:

| Group | $p$ without | $p$ with | Odds ratio |
|---|---|---|---|
| A | 0.5 (odds 1) | 0.8 (odds 4) | 4 |
| B | 0.2 (odds 0.25) | 0.5 (odds 1) | 4 |
| Both together | 0.35 (odds 0.538) | 0.65 (odds 1.857) | **3.45** |

The odds ratio is 4 in each group and 3.45 overall. No confounding, no mistake: averages of probabilities do not turn into averages of log-odds. So do not compare a logistic weight between two models with different columns, and do not conclude that a column "hides part of the effect" because another weight moved. The difference in *probability* behaves better. It is 0.3 in each group and 0.3 overall.

### Rows that belong together

The likelihood multiplied the rows as if they were independent. Ten rows from one customer are not ten facts. The fit still runs, but any range computed for the weights is too narrow. Resample whole customers, and split by customer ([lesson 4.3](03-splits-and-leakage.md)).

## Exercises

**1. By hand.** A model has $b = -2$ and $w = 0.8$. Find $p$ for $x = 0$, $x = 2.5$ and $x = 5$. By what factor does one unit of $x$ change the odds?

<details>
<summary>Answer</summary>

The scores are $-2$, 0 and 2. So $p$ is 0.119, 0.5 and 0.881. The odds change by $e^{0.8} = 2.23$ per unit.
</details>

**2. The next step.** Continue the hand example from $w = 0.5$, $b = 0$, with step 1. Find the new $w$ and the new loss.

<details>
<summary>Answer</summary>

The predictions are 0.622 and 0.378. The slope of $w$ is $\frac12[(0.622 - 1)(1) + (0.378)(-1)] = -0.378$. So $w = 0.878$, both rows give their label the probability 0.706, and the loss is $-\ln 0.706 = 0.348$.
</details>

**3. A model with no features.** Use the gradient to find the best $b$ when there are no columns and 20% of the labels are 1.

<details>
<summary>Answer</summary>

The slope of $b$ is zero when $p$ equals the share of ones, so $p = 0.2$ and $b = \ln(0.2/0.8) = -1.39$. The model with no features is the base rate.
</details>

**4. In code.** Repeat the lab with `C=1.0` instead of `C=np.inf`. What do you expect for the first weight and for the test loss at 50 rows, and what at 12,800?

<details>
<summary>Answer</summary>

The penalty pulls every weight towards 0. At 50 rows this should be visible: a smaller mean and a smaller spread. Whether the loss improves is what the run tells you. It often helps when the weights are noisy. At 12,800 rows the total loss is much larger than the penalty, so both versions should nearly agree.
</details>

**5. Harder (optional).** Leave out the second column, whose true weight is $-0.5$, and fit the first alone. The columns are independent, so in linear regression the first weight would not change on average. What happens here, and which table in section 8 explains it?

<details>
<summary>Answer</summary>

The first weight should settle a little below 1.0, even with very many rows. It is the same effect as in the table of the two groups: averaging over a column that matters flattens the curve.
</details>

## Check yourself

<details>
<summary>Why does log loss not punish a prediction for being "too right"?</summary>

For a label of 1 the loss is $\ln(1+e^{-z})$. It only falls as $z$ grows. Squared error on a straight line rises again once the prediction passes 1.
</details>

<details>
<summary>A weight is 0.7. Does the chance double?</summary>

The odds double, because $e^{0.7} = 2.01$. The chance about doubles only if it was small. From 0.5 it goes to 0.67.
</details>

<details>
<summary>A model has a weight of 25 on one 0/1 column. What do you check?</summary>

If all rows with that column have the same label, the weight is only as large as the number of steps allowed. Then ask whether the column is a small group or a leak.
</details>

## Summary

- A line has no borders and a probability has two. Log-odds remove the borders, and turning them around gives the sigmoid.
- A weight multiplies the *odds* by $e^w$. Its effect on the probability depends on where you start.
- Log loss is minus the log of the probability you gave to what happened. Its gradient is $(p - y)x$, and it has a single valley.
- Compare the log loss with that of the base rate.
- If a column separates the classes, no best weights exist. Look for a leak, then use a penalty. Libraries often add one without asking.

**Next: [4.6 Preparing Features](06-preparing-features.md).** Both models so far need numbers in sensible units. Real tables have city names, empty cells and dates.

## Further reading

- James, Witten, Hastie, Tibshirani and Taylor, [An Introduction to Statistical Learning](https://www.statlearning.com/). The chapter on classification starts with logistic regression.
- scikit-learn, [Linear models](https://scikit-learn.org/stable/modules/linear_model.html). The section on logistic regression gives the exact formula that the library minimises, and compares the solvers.
