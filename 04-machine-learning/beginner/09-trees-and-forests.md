# 4.9 Trees and Forests: Models That Ask Questions

A linear model gives every column one weight. That fails as soon as the effect of one column depends on another: "the discount works, but only for new customers". A **decision tree** handles it by asking one question after another. A single tree is unstable, so in practice we grow hundreds of them and average. That is a **random forest**.

By the end you will be able to:

- choose the best split by hand with the Gini number, and write the search in Python
- explain why one tree is unstable, and why averaging trees with random columns helps
- use the out-of-bag score, and say when it is not honest
- measure which columns a forest relies on, and spot when two similar columns hide each other

**You need:** lessons [4.5](05-logistic-regression.md), [4.7](07-overfitting-and-regularization.md) and [4.8](08-cross-validation.md), and variance from course 2. **Time:** about 3 hours with the lab.

The code is in [`code/trees_lab.py`](../code/trees_lab.py). It makes its own data.

## 1. The problem

A shop tests a discount. Here is the average spend in four equally large groups. The numbers are made up.

| | No discount | Discount |
|---|---|---|
| Returning customer | 50 | 50 |
| New customer | 20 | 40 |

Now fit a linear model with two columns, `discount` and `is_new`. It has one weight for the discount, so it must give everybody the same effect. The best it can do is the average, 10. With the least squares fit from [lesson 4.4](04-linear-regression.md) it predicts:

| | No discount | Discount |
|---|---|---|
| Returning customer | 45 | 55 |
| New customer | 25 | 35 |

(The overall mean is 40. Returning customers are 10 above it, new ones 10 below. The discount moves both by 5 up or down.)

Every cell is wrong by 5, and the model says to give discounts to returning customers too. More data does not help. The model cannot hold the pattern.

When the effect of one column depends on the value of another, we call it an **interaction**. You can repair a linear model by hand: add a third column, `discount x is_new`. That works if you know which product to add. With 40 columns there are 780 pairs.

A tree finds such a pattern by itself. It asks "is the customer new?", and then, only for the new ones, "is there a discount?".

## 2. A tree is a list of questions

A decision tree starts with all training rows in one group, called the **root**. It asks a yes/no question about one column, such as "is age at most 27.5?". The rows go left or right. Each group is then split again by its own question. A group that is not split any further is a **leaf**.

To predict for a new row, follow the answers down to a leaf. For a category, the prediction is the share of each class among the training rows in that leaf. For a number, it is their mean.

So a tree cuts the data into boxes and gives the best constant for each box ([lesson 4.2](02-what-a-model-has-to-beat.md)).

## 3. Choosing a question: the Gini number

A good question gives two groups that are each nearly all one class. To measure how mixed a group is, take a group where a share $p$ of the rows has label 1, and draw two rows at random, putting the first one back. How often do they have different labels? Either the first is a 1 and the second a 0, or the other way round:

$$
G = p(1-p) + (1-p)p = 2p(1-p)
$$

This is the **Gini impurity**. It is 0 for a pure group and at most 0.5, when the classes are equal.

There is a second way to read it: the variance of a 0/1 label is $p(1-p)$, so Gini is twice the variance of the labels. Lowering Gini is the same as lowering squared error around the group's own mean. So a tree for numbers uses the same search with squared error, as we will in the next lesson.

A cut makes a left group with $n_L$ rows and a right group with $n_R$. Its score is the average impurity, weighted by size, and its **gain** is how much that is below the parent:

$$
\text{gain} = G_{\text{parent}} - \left(\frac{n_L}{n}G_L + \frac{n_R}{n}G_R\right)
$$

### Work it out by hand

Six people, and whether they bought:

| Age | 20 | 25 | 30 | 35 | 40 | 45 |
|---|---|---|---|---|---|---|
| Bought | 0 | 0 | 1 | 1 | 0 | 1 |

Three of six bought, so the root has $G = 2 \times 0.5 \times 0.5 = 0.5$. All cuts between the same two neighbours give the same groups, so we try the five midpoints.

**Cut at 27.5.** The left group is 0, 0. It is pure, so $G_L = 0$. The right group is 1, 1, 0, 1, so $p = 0.75$ and $G_R = 2 \times 0.75 \times 0.25 = 0.375$. The weighted score is

$$
\frac{2}{6}\times 0 + \frac{4}{6}\times 0.375 = 0.250
$$

All five:

| Cut | 22.5 | 27.5 | 32.5 | 37.5 | 42.5 |
|---|---|---|---|---|---|
| Weighted Gini | 0.400 | **0.250** | 0.444 | 0.500 | 0.400 |
| Gain | 0.100 | **0.250** | 0.056 | 0.000 | 0.100 |

## 4. Growing the tree, and when to stop

Now repeat the search inside each group. The left group (20, 25) is pure and becomes a leaf. The right group holds 30, 35, 40, 45 with labels 1, 1, 0, 1 and Gini 0.375. Its cuts at 32.5, 37.5 and 42.5 score 0.333, 0.250 and 0.333, so 37.5 wins. One more cut at 42.5 separates the last two people.

![The six people on a line with three cuts, and the tree the cuts make](../images/first-tree.svg)

The tree now has no training error. But the rule "people between 37.5 and 42.5 do not buy" rests on **one person**. This is the trap of 1-nearest-neighbour from lesson 4.7: zero training error, and no evidence.

So we need a brake:

| Setting in scikit-learn | What it does | When it helps |
|---|---|---|
| `max_depth` | Limits the number of questions in a row | You want a tree that people can read |
| `min_samples_leaf` | Each leaf must hold at least this many rows | Usually the first to tune: it says how much evidence a rule needs |
| `ccp_alpha` | Grows a big tree, then removes branches that do not pay for their size | You want one good tree |

Choose the value by cross-validation, as in lesson 4.8.

### Greedy means it can miss

Finding the best whole tree is too expensive. So the search is **greedy**: it takes the best question now and never looks ahead or goes back. It can miss a pattern completely. Suppose somebody buys when exactly one of two things is true:

| $a$ | $b$ | Bought |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

This is **XOR**. Split on $a$: each side has one 0 and one 1, so the weighted Gini is 0.5 and the gain is 0. The same holds for $b$. No first question looks useful, yet two questions in a row solve it perfectly. A rule that stops at zero gain, like our code below, gives up at the root.

On real data, chance pushes the search into some first cut, often in an odd place, and it needs more levels to repair that.

## 5. One tree is unstable

Go back to the six people and change one label: the 25-year-old bought after all. The labels are now 0, 1, 1, 1, 0, 1, and the root has $p = 4/6$ and Gini 0.444. The five cuts score 0.267, 0.417, 0.444, 0.417 and 0.400. The winner is now 22.5, not 27.5.

One label moved the first question, and everything below it is then grown on different groups. A small change in the data can give a completely different tree.

In the words of lesson 4.7, a deep tree has low bias and high variance. A shorter tree has more bias. There is another way: keep the deep trees and reduce the variance by averaging.

## 6. From one tree to a forest

### Bagging: many trees from one dataset

With 100 separate training sets we could grow 100 trees and average them. We have one, so we imitate new datasets with the **bootstrap** from lesson 2.14 (Confidence intervals and the bootstrap): draw $n$ rows from the $n$ we have, with replacement. Grow a deep tree on each such sample and average the predictions. This is **bagging** (*bootstrap aggregating*).

### How much does averaging help? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate. The result: more trees remove only the noise that the trees do not share, so the trees must differ from each other.

Let each tree's prediction for one fixed row have variance $\sigma^2$, and let any two trees have correlation $\rho$. The variance of the average of $B$ trees is

$$
\text{Var}\left(\frac{1}{B}\sum_{b=1}^{B} T_b\right) = \frac{1}{B^2}\left[\,B\sigma^2 + B(B-1)\rho\sigma^2\right]
$$

The first part is each tree with itself. The second is the $B(B-1)$ ordered pairs of different trees, each with a covariance of $\rho\sigma^2$. Tidy up:

$$
\text{Var} = \rho\sigma^2 + \frac{(1-\rho)\,\sigma^2}{B}
$$

More trees shrink only the second term. The first one stays.

**With numbers.** Take $\sigma^2 = 4$ and $B = 100$.

- If $\rho = 0.5$: $0.5 \times 4 + 0.5 \times 4/100 = 2 + 0.02 = 2.02$.
- If $\rho = 0.2$: $0.2 \times 4 + 0.8 \times 4/100 = 0.8 + 0.032 = 0.832$.

Almost all the remaining variance comes from the correlation. Going to 1,000 trees changes 2.02 into 2.002. Making the trees less alike changes it to 0.832.

### Random columns

Bagged trees are alike: if one column is strong, almost every tree uses it first. A **random forest** breaks this up. At every split, it draws a few columns at random and may only choose among those, so other columns get their turn.

There is a price: each tree is often denied the best question. Fewer columns means lower correlation, but weaker trees. If only 2 of 100 columns are useful and each split sees 10, the chance that a split sees neither is $\frac{90}{100}\times\frac{89}{99} = 0.81$. In that case use more columns per split.

In scikit-learn, `RandomForestClassifier` looks at $\sqrt{d}$ of the $d$ columns by default. `RandomForestRegressor` looks at all of them (`max_features=1.0`), which is plain bagging. Try smaller values such as 0.3.

## 7. A free test: out-of-bag rows

A bootstrap sample leaves some rows out. The chance that one particular row is missed in one draw is $1 - 1/n$, so for all $n$ draws it is

$$
\left(1-\frac1n\right)^n \approx e^{-1} = 0.368
$$

For $n = 10$ it is $0.9^{10} = 0.349$, already close.

So every tree has never seen about 37% of the rows. For each row, average only the trees that did not see it, and compare with the label. This is the **out-of-bag** score, or OOB. It is a validation score without a separate split, with the limits of any random split:

- **Time.** If rows are days, the trees that did not see Tuesday did see Monday and Wednesday. The score is too good. Use a time split.
- **Groups.** If a customer has five rows, a tree that missed one of them probably saw another. Use a group split.
- **Choosing.** If you try 50 settings and keep the best OOB score, that score is too good, for the same reason as in lesson 4.8. Keep a test set.

## 8. Build it

Recounting the labels for every cut would be slow. Instead we sort the column once and keep a running count of the ones on the left:

```python
def best_split(X, y, columns):
    n, parent = len(y), gini(y)
    best = (0.0, None, None)
    for column in columns:
        order = np.argsort(X[:, column])
        x, labels = X[order, column], y[order]
        n_left = np.arange(1, n)
        ones_left = np.cumsum(labels)[:-1]
        p_left = ones_left / n_left
        p_right = (labels.sum() - ones_left) / (n - n_left)
        weighted = (n_left * 2 * p_left * (1 - p_left)
                    + (n - n_left) * 2 * p_right * (1 - p_right)) / n
        weighted[x[1:] == x[:-1]] = np.inf       # no cut between equal values
        i = int(np.argmin(weighted))
        gain = parent - weighted[i]
        if gain > best[0] + 1e-12:
            best = (gain, column, (x[i] + x[i + 1]) / 2)
    return best
```

The line with `np.inf` matters: a question about age cannot send two people of the same age to different sides. Without it, the code would report cuts that do not exist.

The cut depends only on the *order* of the values. So trees do not need scaled columns, and taking the logarithm of a column leaves the training groups unchanged.

`grow` calls this search on each group until the depth runs out, the group is pure, or no cut has a positive gain. For the forest, `grow_forest` draws rows with replacement, grows a tree on them, and adds its predictions for the rows it did not see to the out-of-bag total. The random columns are drawn inside `grow`, once per split. Drawing them once per tree is a different and weaker method.

The script checks our code against scikit-learn. A single tree has no randomness, so the leaves should agree to rounding. If they do not, suspect ties first: two programs may pick different cuts when both are equally good. The forests use different random draws, so there we compare the size of the error, not the single predictions.

## 9. Which columns matter?

A forest of 300 trees cannot be read, but we can ask which columns it relies on. **Permutation importance** does that by breaking one column. Score the model on held-out rows. Shuffle one column, so that each row gets some other row's value, and score again. The rise in error is that column's importance. It works for any model, without refitting.

scikit-learn's trees also have `feature_importances_`, which adds up the Gini gains during training. The [scikit-learn guide](https://scikit-learn.org/stable/modules/permutation_importance.html) lists two problems with it. It can give credit to columns that do not help on new rows, because it is computed on training data. And it favours columns with many different values, because those offer more cuts to try.

### Two similar columns hide each other

Shuffling has its own trap, and we can compute it. Let $x$ be a useful column with variance $s^2$, and let the label be exactly $y = x$.

**Model 1 uses $x$ alone.** After shuffling, a row has value $x'$ from another row and the error is $x' - x$. For two independent draws, the mean squared difference is $2s^2$. The importance is $2s^2$.

**Model 2 has two identical copies**, $x_1 = x_2 = x$, and predicts $0.5x_1 + 0.5x_2$. Its predictions are the same as before. Shuffle only $x_1$. The error is $0.5(x_1' - x_1)$, and its mean square is $0.25 \times 2s^2 = 0.5s^2$. The same for $x_2$.

So each copy looks four times less important than the single column did. Shuffle both with the same order and you get $2s^2$ again. Forests share work among similar columns in this way, because the random draw often offers only one of them.

A low importance therefore has two readings: the column is useless, or it has a stand-in. To tell them apart, look for correlated columns and shuffle them **as a group**.

Importance also never says that *changing* the column would change the outcome. That is a question about causes, see [lesson 4.33](../advanced/33-causes-without-an-experiment.md).

## 10. The lab

> Run it yourself: `python code/trees_lab.py`. It uses `paired_range` from [`cross_validation_lab.py`](../code/cross_validation_lab.py) (lesson 4.8).

**The data.** We generate orders, so we know the true chance that each customer buys. For new customers the log-odds rise with the discount. For returning customers the discount does nothing. The number of visits helps everybody. `page_views` is nearly a copy of `visits`, and two columns are pure noise.

**What is compared.** Seven models: the base rate, plain logistic regression, logistic regression with `discount x is_new`, a deep tree without a brake, a tuned tree, bagged trees (all columns at every split) and a random forest ($\sqrt{d}$ columns). The logistic model with the product has exactly the form of the truth, so it is a very strong opponent.

**The score.** We know the true chance, so we can measure the mean squared gap between the predicted chance and the true one. With real data you would use log loss or the Brier score ([lesson 4.12](12-calibration.md)) on held-out labels.

**How it stays honest.** Tree and forests choose from the same four leaf sizes, using training rows only: the tree by cross-validation, the forests by OOB. Because trees are unstable, one training set proves little. The script repeats everything on 20 fresh training sets and gives a range for the paired differences. With only 20 values that range is a little too narrow, so do not trust one that only just misses zero.

**How to read it.** Differences are "new minus old", so below zero means the new method is better.

- *Random forest against plain logistic.* If the range is below zero, the interaction was worth more than the noise the forest added. If not, the forest had too few rows to learn it, and the simple model is the better choice.
- *Random forest against the tuned tree.* This shows what averaging is worth. If the range includes zero, one readable tree is enough here.
- *Random forest against bagged trees.* This isolates the random columns. If the forest is worse, remember section 6: with six columns, and only three or four useful ones, denying the best column may cost more than the lower correlation brings.
- *Logistic with the product against the forest.* If the product wins, one good column has beaten 300 trees. If the forest wins, check the code first, because no model should reliably beat one that has the true form.

Then read the importance table. Compare `visits` shuffled alone, `page_views` alone, and both together. If the sum of the first two is well below the third, you are seeing the hiding effect from section 9. The noise columns should be near zero when shuffled. Check whether the built-in Gini importance gives them more.

## 11. Where it breaks

**A tree cannot go beyond its training labels.** A leaf predicts the mean of the training labels in it, so no prediction can be above the largest label seen. An average of trees cannot either. Suppose sales grew from 100 to 200 during the training years and are now at 260. A forest that predicts sales directly can never say more than 200. A straight line can. The repair is in [lesson 4.24](../intermediate/24-boosting-for-forecasts.md).

**Probabilities.** Averaging pulls predictions away from 0 and 1. Before you use one in a decision, check it as in lesson 4.12.

### Which one at work?

| Situation | Choose | Reason |
|---|---|---|
| People must follow the rules by hand | One shallow tree | It fits on a page |
| You want a good result today with little tuning | Random forest | More trees do not cause overfitting, and the defaults are reasonable |
| The effects are close to linear, or rows are few | Linear or logistic model | A tree draws a slope as a staircase, which takes more data |
| You have time to tune | Gradient boosting (lesson 4.10) | It lowers bias, but it can overfit |

More trees do not cause overfitting, because averaging more of them only removes noise. The *depth* of the trees can still be wrong.

## Exercises

**1. By hand.** Ages 20, 25, 30, 35 with labels 0, 1, 1, 1. Which cut wins, and what is its gain? (Answer: the root has $p = 0.75$ and Gini 0.375. The cut at 22.5 gives two pure groups, so its score is 0 and its gain is 0.375.)

**2. The limit of averaging (optional).** With $\sigma^2 = 9$ and $\rho = 0.3$, what is the variance for 50 trees, and for endless trees? (Answer: $0.3 \times 9 + 0.7 \times 9/50 = 2.7 + 0.126 = 2.826$. Endless: 2.7. More than 50 trees can remove only 0.126.)

**3. Beyond the range.** The lab draws discounts from 0 to 30. Ask the forest and the logistic model with the product column for the chance at discounts of 30, 40 and 50 for a new customer. What must the forest do, and why? (Answer: the same value three times. No cut lies above 30, so the rows share a leaf in every tree.)

**4. Harder (optional).** Estimate $\rho$. Grow 50 trees on each of 30 fresh training sets and keep the predictions for one test row. Compute the variance of single trees and the covariance between two trees of one forest. Does the formula predict the variance of the forest?

## Check yourself

<details>
<summary>You go from 500 to 5,000 trees and the error does not move. What do you try?</summary>

More trees remove only what the trees do not share, and that is gone. Lower the correlation with fewer columns per split, tune the leaf size, or look for better columns.
</details>

<details>
<summary>Two columns both have an importance near zero. May you drop both?</summary>

Not yet. They may stand in for each other. Shuffle them together, or drop one and refit. If the error stays the same after you drop both and refit, they can go.
</details>

## Summary

- A tree picks the question that lowers the weighted Gini number the most, then repeats inside each group. For numbers, it does the same with squared error.
- It finds interactions without help, but it is greedy, unstable, and memorises.
- Averaging removes only the noise that the trees do not share. Random columns make the trees less alike, so more of it goes away.
- Out-of-bag rows give a free validation score, but only when a random split would be honest.
- Shuffle similar columns together, or they hide each other.

**Next: [4.10 Gradient Boosting: Fit What Is Left](10-gradient-boosting.md).** A forest averages trees that do not know about each other. What if each new tree looked at what the others got wrong?

## Further reading

- Breiman, [*Random Forests*](https://link.springer.com/article/10.1023/A:1010933404324), Machine Learning 45 (2001). The original paper.
- Hastie, Tibshirani and Friedman, [*The Elements of Statistical Learning*](https://hastie.su.domains/ElemStatLearn/), 2nd edition. Chapter 9 for trees, chapter 15 for forests.
- scikit-learn user guide: [trees](https://scikit-learn.org/stable/modules/tree.html), [forests](https://scikit-learn.org/stable/modules/ensemble.html) and [permutation importance](https://scikit-learn.org/stable/modules/permutation_importance.html). Read on 2026-12-23.
