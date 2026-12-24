# 4.10 Gradient Boosting: Fit What Is Left

A random forest grows trees that know nothing of each other and averages them. **Gradient boosting** grows them in a row. Each new tree looks at what the sum so far still gets wrong, and corrects a part of it. On tables this is one of the strongest methods we have. It also overfits if you let it run, and it cannot see beyond the range of its training data.

By the end you will be able to:

- carry out boosting by hand for a few rounds, and write it in Python
- use the same recipe for probabilities, and (optional) explain why the "errors" are a gradient
- set the learning rate, tree size and number of trees, and stop at the right moment
- test boosting honestly against a simple model on data with a time order

**You need:** [lesson 4.9](09-trees-and-forests.md), log loss from [lesson 4.5](05-logistic-regression.md), and gradient descent from course 2. **Time:** about 3 hours with the lab.

The code is in [`code/boosting_lab.py`](../code/boosting_lab.py).

## 1. The problem: right on average, wrong everywhere

Here are four rows:

| $x$ | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| $y$ | 2 | 4 | 8 | 10 |

A tree with a single question is called a **stump**. The best stump cuts at 2.5 and predicts the two means, 3 and 9. Its errors are $-1, +1, -1, +1$. They add up to zero, so it is right on average. It is also wrong on every row.

Would a forest of stumps repair this? No. Averaging lowers variance, the part of the error that changes from one training sample to the next. This stump has a different problem: it is too simple. That is **bias**, and an average of many too simple models is still too simple.

We could grow a deeper tree. Boosting takes another way: keep the small tree, look at what is left over, and fit the next small tree to that.

## 2. Fit what is left, by hand

What is left over is the **residual**: label minus prediction. Start with the simplest model, the mean of $y$:

$$
F_0 = \frac{2+4+8+10}{4} = 6
$$

The residuals are $-4, -2, 2, 4$. Their sum of squares (SSE) is $16+4+4+16 = 40$.

**Round 1.** Fit a stump to the residuals. The best cut is 2.5. The left mean is $-3$ and the right mean is $+3$. We do not add the whole step. We multiply it by a **learning rate** $\nu$, here 0.5:

$$
F_1 = 6 - 1.5 = 4.5 \text{ on the left}, \qquad F_1 = 6 + 1.5 = 7.5 \text{ on the right}
$$

The new residuals are $-2.5, -0.5, 0.5, 2.5$ and the SSE is $6.25 + 0.25 + 0.25 + 6.25 = 13$.

**Round 2.** The best cut is 2.5 again. The means are now $-1.5$ and $+1.5$, and half of that is 0.75:

| $x$ | 1 | 2 | 3 | 4 | SSE |
|---|---|---|---|---|---|
| $y$ | 2 | 4 | 8 | 10 | |
| $F_0$ | 6 | 6 | 6 | 6 | 40 |
| $F_1$ | 4.5 | 4.5 | 7.5 | 7.5 | 13 |
| $F_2$ | 3.75 | 3.75 | 8.25 | 8.25 | 6.25 |

**Round 3** is different. The residuals are $-1.75, 0.25, -0.25, 1.75$. The two groups now have small means, and the biggest errors are at the ends. A cut at 1.5 or at 3.5 is now better than one at 2.5. The sum of stumps gets a second step.

![The prediction of the hand example at the start and after one, two and three trees](../images/fitting-what-is-left.svg)

So the model is a sum:

$$
F_M(x) = F_0 + \nu\,h_1(x) + \nu\,h_2(x) + \dots + \nu\,h_M(x)
$$

Each $h_m$ is a small tree. No tree is ever changed after it was added.

![In a random forest, trees grow side by side on different samples and are averaged. In boosting, small trees grow one after the other on what is left, and are added up](../images/forest-and-boosting.svg)

The upper trees could grow at the same time, and the lower ones cannot, because each one needs the errors of the one before.

## 3. Why it is called *gradient* boosting (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate. The result: what is left, label minus prediction, tells each row which way to move. For another loss, only this number changes.

Fitting residuals looks like a trick for squared error. It is a special case of gradient descent, and seeing this lets us use any smooth loss.

In lesson 4.5, gradient descent changed the *weights* of a model. Here, change the *predictions* themselves. Pretend each row's prediction $F_i$ is a number we may move freely. Take half the squared error of one row:

$$
L = \tfrac12 (y_i - F_i)^2, \qquad \frac{\partial L}{\partial F_i} = -(y_i - F_i)
$$

Gradient descent moves against the gradient, so the direction is

$$
-\frac{\partial L}{\partial F_i} = y_i - F_i
$$

That is the residual. **The residuals are the negative gradient of the loss.** The half is there only so that the 2 disappears.

One thing is missing. Moving each training prediction freely would just copy the labels, and it would say nothing about a new row. So we fit a small tree to the directions. The tree has to give the same step to all rows in a leaf, and it can give a step to rows it has never seen. The tree is what makes the descent general.

The recipe for any loss is then:

1. Start with the best constant.
2. For every row, compute the negative gradient at the current prediction.
3. Fit a small regression tree to those numbers.
4. Add it, multiplied by the learning rate. Go back to 2.

## 4. The same recipe for probabilities

For a yes/no label, the sum $F$ is a log-odds, and $p = \sigma(F) = 1/(1+e^{-F})$. The loss of one row is

$$
L = -\big[y \ln p + (1-y)\ln(1-p)\big]
$$

Lesson 4.5 derived its gradient with respect to the log-odds: $p - y$. So the negative gradient is

$$
y - p
$$

It is "label minus prediction" once more. A buyer to whom the model gives 0.9 pulls with 0.1. A buyer at 0.2 pulls with 0.8. So the trees inside a boosted classifier are regression trees: they predict pulls, not classes.

### How big should the step in a leaf be? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The mean of $y - p$ is a pull on the probability scale, but the leaf value is added to the log-odds. To find a good size, approximate the loss of all rows in the leaf around the current point. Let the leaf add $w$, let $g_i = p_i - y_i$ be the gradient, and $h_i = p_i(1-p_i)$ the second derivative:

$$
\sum_i \left(g_i w + \tfrac12 h_i w^2\right)
$$

Set the derivative to zero: $\sum g_i + w\sum h_i = 0$, so

$$
w = \frac{\sum_i (y_i - p_i)}{\sum_i p_i(1-p_i)}
$$

**By hand.** Eight rows, half of them positive, so the start is $F_0 = 0$ and $p = 0.5$ for everybody. A stump sends four rows to the right, with labels 1, 1, 1, 0. The sum of $y - p$ is $0.5+0.5+0.5-0.5 = 1$. The sum of $p(1-p)$ is $4 \times 0.25 = 1$. So $w = 1$. With $\nu = 0.5$ the log-odds become 0.5 and $p = 0.622$. The log loss of this leaf falls from 0.693 to $-0.75\ln 0.622 - 0.25\ln 0.378 = 0.599$.

The leaf's own log-odds are $\ln 3 = 1.10$, so the step of 1 was a good guess of the full distance.

XGBoost uses this second derivative for the cuts as well, and adds a penalty $\lambda$ under the fraction: $w = \sum(y_i-p_i)/(\sum h_i + \lambda)$. A leaf with little evidence has a small $\sum h_i$, so the penalty shrinks it most. This is ridge from [lesson 4.7](07-overfitting-and-regularization.md), applied to leaves. The [XGBoost tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/model.html) has the full derivation.

## 5. The dials

### Learning rate and number of trees

These two belong together. Suppose every round finds the same leaf. Each step removes a share $\nu$ of what is left, so after $m$ rounds a share $(1-\nu)^m$ remains. To get below 5% you need

$$
m > \frac{\ln 0.05}{\ln(1-\nu)}
$$

That is 29 rounds for $\nu = 0.1$ and 59 for $\nu = 0.05$. Half the rate needs about twice the trees.

Why go slowly at all? A full step trusts the first tree completely, and its cuts were chosen partly by noise. With small steps, many trees with slightly different cuts share the work, and the noise in single cuts averages out. The price is only computing time. So **do not tune both**. Fix a small rate, such as 0.05, and let the data choose the number of trees (section 6).

### Tree size

A stump uses one column. A sum of stumps is therefore a sum of one-column curves, and it can never hold the interaction from lesson 4.9, however many you add. A tree of depth 2 can combine two columns, and in general a tree of depth $d$ up to $d$ columns.

So give boosted trees enough depth for the interactions, and no more. A deep tree would fit nearly all of the residual at once and leave only noise for the others. A forest is the opposite: it wants deep trees and removes their variance by averaging.

### Sampling and penalties

- **Rows and columns.** Fit each tree on a random part of the rows, and offer it only some of the columns. Trees become less alike, as in a forest.
- **Leaf size and a penalty $\lambda$ on the leaf values.** Both stop a leaf from making a big step on little evidence.

## 6. When to stop

More trees never hurt a forest. They do hurt boosting. Each round lowers the training loss, first by learning the pattern and later by learning the noise. Training error will never tell you to stop.

**Early stopping** uses other data. After each round, measure the error on a validation set. Keep the number of rounds with the lowest value, or stop when it has not improved for, say, 50 rounds. Three rules make it honest:

1. **The validation set is not the test set.** You choose with it, so its lowest error is a little too good. Report the test set.
2. **It must look like the future.** For rows in time order, use the latest block of the training period. A random slice puts validation days between training days. The model then only has to fill gaps, and it may be rewarded for far too many trees.
3. **Refit afterwards.** Take the chosen number of rounds and train again on training and validation rows together. With time data, the validation block holds the newest rows, and you do not want to lose them.

A detail in scikit-learn: `HistGradientBoostingRegressor` turns early stopping on by itself when there are more than 10,000 rows, and takes a *random* 10% for it. For time data, switch it off or pass your own block with `fit(X, y, X_val=..., y_val=...)`, which exists since version 1.7. ([Documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html), read on 2026-12-23.)

## 7. Build it

> The branch "else" in the code belongs to the optional parts above. The branch for squared error is the method of section 2.

The stump search works like the one in lesson 4.9: sort once, keep running sums, and score every cut. The boosting loop is short, and the two losses differ in one place:

```python
def boost(X, y, rounds, rate, loss="squared"):
    mean = np.mean(y)
    start = mean if loss == "squared" else np.log(mean / (1 - mean))
    score, stumps = np.full(len(y), start, dtype=float), []
    for _ in range(rounds):
        if loss == "squared":
            residual, curvature = y - score, np.ones(len(y))
        else:
            p = 1 / (1 + np.exp(-score))
            residual, curvature = y - p, p * (1 - p)
        stump = fit_stump(X, residual, curvature)
        score += rate * stump_values(stump, X)
        stumps.append(stump)
    return start, stumps
```

- `score` holds the current sum for every training row.
- `curvature` is the second derivative. For squared error it is 1, so the leaf value `residual.sum() / curvature.sum()` becomes the plain mean.
- To predict, you need the same `rate` as in training. Forgetting it is a classic bug: the predictions have the right shape and the wrong size.

The script compares this with scikit-learn's `GradientBoostingRegressor` and `GradientBoostingClassifier` at `max_depth=1`, on the same rows. They follow the same steps, so the largest gap should be rounding error. A large gap points to a wrong leaf value, a missing rate, or equally good cuts. Round 3 of our hand example is such a tie, so the script stops that one after two rounds.

## 8. The tools at work

Sorting every column at every split is slow. Modern libraries first put each column into at most about 255 **bins** and only try cuts between bins. This is what "histogram" means in their names.

| Tool | Choose it when |
|---|---|
| `HistGradientBoosting...` in scikit-learn | The default for this course: no extra package, handles missing values, fits into a `Pipeline` |
| `GradientBoosting...` in scikit-learn | You have a small table and want exact cuts or row sampling (`subsample`) |
| LightGBM (MIT licence) | You need more control: row sampling, ranking losses, very large tables |
| XGBoost (Apache 2.0 licence) | The same needs, or your team already runs it. It uses the second derivative and $\lambda$ from the optional part of section 4 |

All of them do the same job, and the choice rarely matters as much as the columns do. Watch how they grow a tree. LightGBM always splits the leaf with the largest gain, wherever it is, and XGBoost by default grows level by level. So limit LightGBM by the number of leaves, `num_leaves`. Its [tuning guide](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html) explains how. CatBoost by default asks [the same question in a whole level](https://catboost.ai/docs/en/references/training-parameters/common), which gives a symmetric tree.

![Three trees with four leaves each: grown level by level, grown at the best leaf first, and grown with one question per level](../images/level-leaf-symmetric.svg)

All three trees have four leaves, but the one in the middle is deeper, so limit it by its leaves and not by its depth.

**What about neural networks?** A [2022 benchmark on 45 tables](https://arxiv.org/abs/2207.08815) found tree-based models still ahead at around 10,000 rows. Newer models such as TabPFN work differently: a transformer is trained once on millions of artificial tables and then predicts for your table without fitting. Its authors report better results than earlier methods on [tables of up to 10,000 rows](https://www.nature.com/articles/s41586-024-08328-6). Before you use it, read the [licence and hardware notes](https://github.com/PriorLabs/TabPFN). On 2026-12-25, the weights of its newest versions were for non-commercial use and a GPU was recommended. Test it like any other model. Lesson [4.NEW-1](../advanced/NEW-1-tables-without-training.md) shows how it is built.

## 9. The lab: does boosting beat ridge?

We predict the number of bikes rented per day, with `day.csv` from [Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) (CC BY 4.0, 2011 and 2012). Put the file in `data/`.

> Run it yourself: `python code/boosting_lab.py data/day.csv`.

**What is compared.** The mean for the same month and weekday, ridge, a random forest, boosting, and one combination: fit ridge first, then boost its residuals. That last one starts from something better than the mean.

**The columns.** The first run uses the calendar only: a day counter, month, weekday and holiday. The second adds temperature, humidity and wind of the day itself. Nobody knows those in advance, so the measured weather stands in for a weather forecast, and the second result is a little too good. `casual` and `registered` are never used, because they add up to the answer.

**How it stays honest.** The rows stay in time order. The last 146 days, from 8 August 2012, are the test. The 117 days before them are for choosing: the penalty for ridge, leaf size and columns for the forest, tree size and rounds for boosting. Every model is then refitted on all days before the test. Ridge also gets a squared temperature column, because a weak baseline proves nothing.

**The score.** The models are trained on squared error, so we compare squared error, and print its root (RMSE) because that is in bikes. The range for each difference comes from `paired_range` with whole weeks as groups, since neighbouring days share weather and mood.

**How to read it.** The differences are "new minus old" in squared bikes. Read the sign and the range there, and judge the size from the two RMSE values.

- *Boosting minus ridge below zero, range without zero:* there were curves or interactions that ridge missed, and they were worth the extra work.
- *Range includes zero:* this test cannot separate them. Keep ridge. It is easier to explain and to maintain.
- *Above zero:* ridge wins. That is quite possible here, and the mean error can tell you why.

**Look at the mean error**, prediction minus actual. The service grew from 2011 to 2012. Ridge has a slope for the day counter and can continue the growth. Trees cannot. If forest and boosting have a clearly negative mean error and ridge does not, the trees did not fail at finding patterns. They failed at going past the end of the training period. Then see whether "ridge, then boosting" repairs it: ridge carries the trend, and the trees add the bends.

**The second experiment** chooses the number of rounds twice, with a random slice and with the latest block. It prints the error each one promised and the error on the test. If the random slice promises much less than the test shows, you have seen rule 2 of section 6. If both promises are equally good, leakage between neighbouring days was small here. One warning: the latest block runs from April to early August, and the test from August to December. Even an honest block is a different season.

All of this is one test period, so the result is about autumn 2012. In [lesson 4.21](../intermediate/21-testing-a-forecast.md) we repeat such a test over many start dates.

## 10. Where it breaks

**Growth beyond the training range.** After the last cut on a column, every tree gives the same value, so the sum is flat too. Three repairs are common: start from a linear model as in the lab, predict the change or ratio to a recent level instead of the level, or supply recent values as columns. [Lesson 4.24](../intermediate/24-boosting-for-forecasts.md) does this properly.

**Outliers under squared error.** Boosting works hardest on the rows with the largest pull, and with squared error the pull is the whole residual. Take a leaf with residuals $-1, 0, 1, 2, 98$. Its mean is 20, so four normal rows are pushed far off to please one strange row. The next trees then have to repair those four. With absolute error, the pull is only $+1$ or $-1$, and the leaf value is the median, 1. Use `loss="absolute_error"` if the outliers are mistakes. If they are real and expensive, you may want squared error after all. The two losses answer different questions: mean or median (lesson 4.2).

**Wrong labels.** The same effect hits classification. A row with a wrong label keeps a large $y - p$ in every round, and later trees work harder and harder on it. Read the rows with the largest loss before you add trees.

**Few rows.** With few rows, a limit of 20 rows per leaf (the scikit-learn default) allows only very small trees, and lowering it raises the variance. Always try a linear model there.

**Too much tuning.** Boosting has many dials, and a long search on one validation set finds lucky settings (lesson 4.8). A sensible order is: fix the rate at 0.05, choose the rounds by early stopping, tune the tree size, then leaf size, then sampling. Stop when the gains are smaller than the range of the difference.

## Exercises

**1. By hand.** Finish round 3 of the example with the cut at 1.5 and $\nu = 0.5$. (Answer: the left mean is $-1.75$, the right mean is $(0.25 - 0.25 + 1.75)/3 = 0.583$. The predictions become 2.875, 4.042, 8.542, 8.542 and the SSE is 3.19.)

**2. The effect of $\lambda$ (optional).** A leaf holds five rows, all at $p = 0.2$, with three positives. Find the leaf value for $\lambda = 0$ and $\lambda = 1$. (Answer: the sum of $y - p$ is $3 - 1 = 2$ and the sum of $p(1-p)$ is $5 \times 0.16 = 0.8$. So $2/0.8 = 2.5$ and $2/1.8 = 1.11$.)

**3. Slower.** How many rounds does a rate of 0.02 need to get below 5% in the setting of section 5? (Answer: $\ln 0.05/\ln 0.98 = 148.3$, so 149.)

**4. Drop the day counter.** Remove `day` from `CALENDAR` and run the lab again. Before you do, write down which models you expect to get worse and what the mean error will do. (Hint: without `day`, no column tells any model that the service is growing.)

**5. Harder (optional).** Add absolute error to `boost`: the residual becomes `np.sign(y - score)`, the start value the median, and each leaf value the median of `y - score` in that leaf. Check it against `GradientBoostingRegressor(loss="absolute_error", max_depth=1)`. Then multiply one label by 100 and compare how far both losses move the other predictions.

## Check yourself

<details>
<summary>Forests use deep trees and boosting uses small ones. Why?</summary>

A forest lowers variance by averaging, so its trees should have low bias, which means deep. Boosting lowers bias step by step, so it starts from simple trees and adds only as much detail as the data supports.
</details>

<details>
<summary>You halve the learning rate and keep the number of trees. The test error gets worse. Is the smaller rate bad?</summary>

Not necessarily. With the same number of trees, the model has only gone about half the way. Choose the number of rounds again by early stopping, then compare.
</details>

<details>
<summary>What does a boosted classifier's tree predict?</summary>

A step in log-odds. It is fitted to y - p, and only the whole sum, passed through the sigmoid, is a probability.
</details>

<details>
<summary>Suppose early stopping picks 900 trees on a random 10%, and 120 on the latest month. Which do you trust for a forecast?</summary>

The latest month, because it asks the question you will face: later days. The random rows lie between training days, so extra trees that memorise single weeks still look useful there.
</details>

## Summary

- Boosting adds small trees one after another. Each is fitted to what is left, which is `y - F` for squared error and `y - p` for log loss.
- A small learning rate needs more trees and usually gives a steadier model. Fix the rate and choose the number of trees by early stopping.
- Tree depth decides how many columns can work together. A sum of stumps holds no interactions.
- Stop on data that looks like the future, report on a separate test, and always keep a simple model beside it.
- Trees are flat beyond their training range. If the level grows, give the growth to another part of the model.

**Next: [4.11 Scores, Thresholds and Rare Classes](11-scores-thresholds-rare-classes.md).** Boosting gives a probability. Somebody still has to decide where to cut, and that depends on what each kind of mistake costs.

## Further reading

- Friedman, *Greedy Function Approximation: A Gradient Boosting Machine*, Annals of Statistics 29 (2001). The paper behind this lesson.
- Chen and Guestrin, [*XGBoost: A Scalable Tree Boosting System*](https://arxiv.org/abs/1603.02754) (2016). The second derivative, the penalty and the engineering.
- Hastie, Tibshirani and Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/), 2nd edition, chapter 10.
