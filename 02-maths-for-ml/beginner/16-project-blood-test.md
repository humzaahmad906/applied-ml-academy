# 2.16 Project 1: Is the Blood Test Worth It?

A clinic can note a patient's age, sex, body mass index and blood pressure in a few minutes. A blood test adds six more numbers. It costs money and a needle. Does it make the forecast of the disease one year later enough better to be worth it?

Most work in machine learning meets this question: does more input help, and are we sure?

At the end you will have:

- a gradient that you derived on paper and checked with a script
- a rule for the decision, written before you saw the result
- one page that answers the clinic's question with a range

**You need:** lessons [2.2](02-dot-products.md), [2.7](07-gradients.md), [2.8](08-gradient-descent.md), [2.10](10-distributions.md), [2.11](11-expectation-and-variance.md), [2.13](13-maximum-likelihood.md), [2.14](14-confidence-intervals.md) and [2.15](15-permutation-tests.md). **Time:** about a day.

The code is in [`code/blood_test_project.py`](../code/blood_test_project.py). You get most of it. The maths, the decision and the report are yours. This lesson shows no results: you find them.

> This is an exercise in maths on an old public dataset. It is not medical advice.

## 1. The task and the data

The **diabetes** dataset comes with scikit-learn. It has 442 patients and ten columns. The number to predict, the **target**, is "a quantitative measure of disease progression one year after baseline". It runs from 25 to 346.

| Model | Columns | Shape of $X$ for $n$ patients |
|---|---|---|
| **A** | age, sex, bmi (body mass index), bp (blood pressure) | $(n, 5)$ |
| **B** | the same four, and the six blood values `s1` to `s6` | $(n, 11)$ |

The extra column holds ones. Its weight is the bias (lesson 2.7, exercise 3).

> Run it yourself: `python code/blood_test_project.py explore`

It shows five training patients, how far a target typically is from the average, and the correlation matrix (lesson 2.11).

We load the original units with `scaled=False`, because we want to do the scaling ourselves, with training patients only.

For your report: the [page of the loader](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html) says that the meaning of some columns might be unclear, and the [dataset page](https://scikit-learn.org/stable/datasets/toy_dataset.html) describes `s5` as "possibly log of serum triglycerides level" (both checked on 24 December 2026).

## 2. Write the rule first

**The score.** For each test patient, the *miss* is $|y - \hat y|$: how far the forecast was from the truth, in points of the target. For the same patient, compute

$$
\text{gain} = \text{miss of A} - \text{miss of B}
$$

A positive gain means that the blood test helped. We decide on the average gain and its 95% range.

**The margin.** How large must the average gain be before the blood test is worth its price? This number is not in the data. In a real clinic you would ask the people who pay and the people who use the forecast. Our example is **3 points**. Choose your own, and write one sentence that says why. The typical distance from `explore` helps you to judge the size.

**The rule:**

| The 95% range of the average gain | We say |
|---|---|
| lies above the margin | worth it |
| lies below the margin | not worth it, even if there is some gain |
| contains the margin | cannot tell with these patients |

Why compare with the margin and not with 0? Because a gain can be real and still too small to pay for. A range from 0.5 to 2.5 leaves out 0, but it is below 3, so we do not buy. The sign-flip test asks the other question: is there any gain at all? It goes in the report, and it does not decide.

Write the date, the margin and your sentence in the form of section 10 now.

## 3. Split and scale

A model may not be judged on patients it has learned from. Its score would be too kind. So we shuffle once with a fixed seed, train on 300 patients and keep 142 for the test (more in lesson [4.3](../../04-machine-learning/beginner/03-splits-and-leakage.md)).

Then `scale` subtracts the mean of each column, divides by its standard deviation and adds the ones. For both parts it uses the numbers of the **training** patients.

After scaling, each training column has mean 0 and variance 1. So the mean of its squares is $1 + 0^2 = 1$ (lesson 2.11). The column of ones also has mean square 1. Section 5 needs this.

## 4. The gradient: on paper, then checked

The loss is the one of lesson 2.8, half the mean squared error:

$$
L(w) = \frac{1}{2n}\sum_i (x_i \cdot w - y_i)^2
$$

Here $x_i$ is row $i$ of $X$: one patient. **Your task:** derive the gradient on paper, line by line, as in section 5 of lesson 2.7. Then open the answer.

<details>
<summary>The gradient</summary>

The chain rule gives $\frac{1}{2n}\sum_i 2\,(x_i \cdot w - y_i)\,X_{ik}$ for weight $k$. The 2 cancels the half. For all weights at once:

$$
\nabla L = \frac{1}{n}X^T(Xw - y)
$$

Shapes for B: $(11, n)$ times $(n,)$ gives $(11,)$, like $w$.
</details>

**Try it by hand** with one column and three rows: $x = [-1, 0, 1]$ and $y = [-2, -1, 3]$. Start at $w = 0$, so every prediction is 0 and $Xw - y = [2, 1, -3]$.

- The gradient is $\frac{1}{3}(-1 \times 2 + 0 \times 1 + 1 \times (-3)) = -\frac{5}{3}$.
- The curvature is the mean of $x^2$, which is $\frac{2}{3}$. By section 2 of lesson 2.8, the rate must stay below $2 / \frac{2}{3} = 3$.
- The gradient at any $w$ is $\frac{2}{3}w - \frac{5}{3}$, so the bottom is at $w = 2.5$.
- With rate 1, $w$ goes 0, 1.667, 2.222. Each step leaves a third of the distance to 2.5, because $1 - \frac{2}{3} = \frac{1}{3}$.

**Now check your formula on the real table.** Save this as `code/my_gradient.py` and fill in the missing line:

```python
import numpy as np
from blood_test_project import columns_for, load_parts, scale
from gradient_descent_lab import least_squares
from gradients_lab import numeric_gradient


def gradient(w, X, y):
    return ...                      # your line


X_train, X_test, y_train, _, names = load_parts()
for model in ("A", "B"):
    columns = columns_for(model, names)
    X, _ = scale(X_train[:, columns], X_test[:, columns])
    w = np.random.default_rng(1).normal(size=X.shape[1])
    loss, _ = least_squares(X, y_train)
    mine = gradient(w, X, y_train)
    gap = np.max(np.abs(mine - numeric_gradient(loss, w)))
    print(model, "largest gap:", gap, " length of the gradient:", np.linalg.norm(mine))
```

> Run it yourself: `python code/my_gradient.py`

The gap should be tiny next to the length. If not, look for a lost sign, a lost $\frac{1}{n}$ or a factor of 2. We check at random weights, because at $w = 0$ the part $Xw$ vanishes and a mistake in it would stay hidden.

The script checks its own gradient in the same way, and all hand sums:

> Run it yourself: `python code/blood_test_project.py check`

## 5. A learning rate that is safe without trying

In lesson 2.8, a rate of 0.1 looked harmless and exploded. Here you find a safe rate before the first step. You do not need eigenvalues for it.

**Step 1: the curvature in one direction.** Stand at any $w$ and walk a distance $s$ in a direction $v$ of length 1. The error of row $i$ was $r_i$. It becomes $r_i + s\,(x_i \cdot v)$. So the loss is

$$
\frac{1}{2n}\sum_i \big(r_i + s\,(x_i \cdot v)\big)^2
$$

This is a parabola in $s$. Its second derivative is the curvature:

$$
\text{curvature along } v = \frac{1}{n}\sum_i (x_i \cdot v)^2
$$

**Step 2: a bound for every direction.** Cauchy-Schwarz (lesson 2.2) says $|x_i \cdot v| \le \|x_i\|\,\|v\|$, and $\|v\| = 1$. So $(x_i \cdot v)^2 \le \|x_i\|^2$, and no direction has a curvature above the mean of $\|x_i\|^2$.

**Step 3: that mean is a number you know.** $\|x_i\|^2$ is the sum of the squares in row $i$. Its average over the rows is the sum of the columns' mean squares, and each of those is 1 (section 3). So it is **the number of columns: 5 for A and 11 for B**.

**Step 4: the rate.** Each step walks along one straight line, downhill. On that line the loss is a parabola with curvature at most 5 (or 11). By the table in section 2 of lesson 2.8, a rate below 2/curvature may pass its bottom, but still ends lower than it began. So with a rate below $2/5$ for A, or $2/11$ for B, **the loss falls at every step until the gradient is zero.** We take half of the limit: $\frac{1}{5}$ and $\frac{1}{11}$. In the script this is `safe_rate`.

**Is the bound any good?** Each of the four deliveries of lesson 2.8, such as $[1, 10]$, has $\|x_i\|^2 = 1 + 100 = 101$. So the bound is 101, and the steepest curvature there was 100. If a bound is far too high, training is slower than it could be, but still safe.

## 6. Fit, and compare with the exact answer

> Run it yourself: `python code/blood_test_project.py fit`

This runs `descend` from lesson 2.8 for 5,000 steps from zero, next to the exact answer from [`np.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html). Compare loss, predictions and weights.

- **All three agree.** Done.
- **Loss and predictions nearly agree, but some weights do not.** Two or more columns say nearly the same thing. Raise one weight and lower the other, and the predictions hardly move. Find the most correlated pair of blood columns in the matrix from `explore`. Are theirs the weights that differ?
- **The loss is clearly higher than the exact one.** Descent has not arrived. Raise `steps` in the function `fit`.

Such a model can still forecast well. But do not read a single weight of the pair as an "effect". Lesson [2.17](../intermediate/17-rank.md) explains why.

## 7. Look at the misses

Lesson 2.13 told the story behind squared error: bell-shaped noise with the same spread everywhere. Is that believable here? For truth minus forecast on the training patients, `fit` also prints:

- **The shares within one and two standard deviations.** In a bell curve they are 68.3% and 95.4% (lesson 2.10). Shares a few points away are no surprise with 300 patients.
- **The spread for low and for high forecasts.** If one is clearly larger, the noise is not the same everywhere.

If the story does not fit, the forecasts are still usable, with a weaker reason for squared error.

## 8. Open the test part once

First by hand, on **five invented patients**:

| Patient | 1 | 2 | 3 | 4 | 5 | Mean |
|---|---|---|---|---|---|---|
| Miss of A | 50 | 30 | 20 | 40 | 60 | 40 |
| Miss of B | 40 | 35 | 20 | 30 | 50 | 35 |
| Gain | 10 | -5 | 0 | 10 | 10 | 5 |

- **The range.** The distances from 5 are 5, -10, -5, 5, 5, and their squares add to 200. So $s = \sqrt{200/4} = 7.07$ and the standard error is $7.07/\sqrt5 = 3.16$. For five values we use 2.776 (lesson 2.14): $5 \pm 2.776 \times 3.16$, which is **-3.8 to 13.8**.
- **The sign flips.** The total is 25 and the sizes add up to 35. To stay at 25 or more, the negative sizes may add up to at most 5: no minus at all, or a minus on the 5. The zero can have either sign, so that makes $2 \times 2 = 4$ patterns, and 4 more at the other end. $p = 8/32 = 0.25$.
- **The decision.** The range contains 3, so we cannot tell. Five patients settle nothing.

Now the real test. Is your margin written down, with a date? Put it in place of the 3:

> Run it yourself: `python code/blood_test_project.py test --margin 3`

The command shows:

- the average miss of three forecasts: *always the training average*, A, and B
- the average gain with its bootstrap range, and the sign-flip p-value
- the line of the rule that applies

A model that cannot beat the first has learned nothing useful (lesson [4.2](../../04-machine-learning/beginner/02-what-a-model-has-to-beat.md)).

Run this once. If you change something after seeing the score, the 142 patients are no longer new.

## 9. How to read each outcome

- **Worth it.** Give the whole range, not only the average.
- **Not worth it.** If the whole range is also above 0, say both: there is a gain, and it is too small for this price.
- **Cannot tell.** This is a result, and it does not mean "no effect". Say how many patients might settle it: the width shrinks with $\sqrt n$, so **half the width needs four times the patients**.
- **p is small, but the range contains the margin.** There seems to be a gain, perhaps too small.
- **B is worse than A.** Possible. Six more weights can learn accidents of the training patients (lesson [4.7](../../04-machine-learning/beginner/07-overfitting-and-regularization.md)).
- **A is no better than the training average.** Look for a bug first. If there is none, report that the four columns say little.

## 10. The report

One page. Copy the form and fill it in.

**Before the test** (date: ______)

| | |
|---|---|
| The question, in one sentence | |
| Margin, and why | |
| Data, split and scaling | |
| Gradient check: at which weights, largest gap | |
| Rate for A and for B, and why it is safe | |
| Descent against the exact answer | |
| What the misses look like | |

**After the test** (date: ______)

| Forecast | Average miss on 142 patients |
|---|---|
| Always the training average | |
| A: four cheap columns | |
| B: with the blood test | |

Average gain: ______ points, 95% range ______ to ______ (paired bootstrap). Sign-flip p: ______

**Decision, in one sentence:** ______

**Three limits:** ______

Some candidates: only 442 patients, from one old study. One split. Columns whose meaning is not certain. A target in points, which is not a unit that a doctor uses.

### Where it breaks

- **Scaling with all 442 rows.** The test patients leak into the model.
- **Choosing the margin after the result.** You will pick the answer you like.
- **Trying ten seeds and reporting the nicest** (lesson 2.15, section 6).
- **Treating a weight as a cause.** A column can help a forecast without causing anything (lesson [4.27](../../04-machine-learning/intermediate/27-predicting-is-not-changing.md)).

### Marking list

One point for each line. With 8 or more, and all three **required** lines, go on.

- [ ] **Required:** the rule and the margin were written before the test part was opened
- [ ] **Required:** the test part was opened once
- [ ] **Required:** the sentence of the decision fits the rule
- [ ] The margin has a reason
- [ ] The gradient is derived line by line, with shapes
- [ ] The gradient check passes at random weights, for A and for B
- [ ] The report explains why both rates are safe
- [ ] The scaling uses numbers from the training patients only
- [ ] The gain has a range from paired differences, not from two separate ranges
- [ ] Three limits are named, and no sentence turns "cannot tell" into "no effect"

## Exercises

**1. Another margin.** The clinic says that a gain of 1 point is enough. For a range from 1.5 to 6, what does the rule say for margin 3, and for margin 1? Why must the margin be fixed before the test?

**2. An eager colleague.** The range of the gain is -1 to 9 and the margin is 3. A colleague says: "The average gain is 4, so it is worth it." Answer in two sentences. Then: would four times the patients settle it, if the average stayed at 4?

**3. Two rates.** Why is the safe rate for A larger than the one for B?

**4. Harder.** We used one split. Would ten splits, with ten p-values, be ten pieces of evidence?

<details>
<summary>Answers</summary>

**1.** For 3 it says "cannot tell", because the range contains 3. For 1 it says "worth it". So whoever picks the margin after the test picks the answer.

**2.** "The range contains the margin, so the true gain may well be below 3. These patients cannot settle it." Four times the patients halve the width, so the range would be about 1.5 to 6.5. That still contains 3. The distance from 4 to each end must fall from 5 to below 1, which needs more than 25 times the patients.

**3.** A has fewer columns, so the bound on its curvature is smaller: 5 against 11. A flatter valley allows a larger step.

**4.** No. The same 442 patients come back in every split, so the ten results depend on each other. They only show how much the answer moves with the split.
</details>

## Summary

- "Does more input help?" becomes the paired gain on new patients, with a range, against a margin chosen before.
- On scaled columns, no direction is steeper than the number of columns. One over that number is a safe rate.
- "Not worth it", "cannot tell" and "no effect" are three different things.

**Next: [2.17 Rank: How Much a Matrix Really Says](../intermediate/17-rank.md).** You can now read the maths of a simple model, train it with a gradient you derived, and say how sure you are of the result. This is the end of the Beginner level, and a good place to stop: it is the maths that course 4 (Machine Learning) uses. If you go on, Intermediate starts with two models that have different weights and give the same predictions on every example.

## Further reading

- scikit-learn, [*Diabetes dataset*](https://scikit-learn.org/stable/datasets/toy_dataset.html). The columns and their source.
- Efron, Hastie, Johnstone and Tibshirani, [*Least Angle Regression*](https://arxiv.org/abs/math/0406456) (2004). The first pages describe this data.
