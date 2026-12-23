# 4.9b Support Vector Machines and Kernels

A **support vector machine** (SVM) starts from one question: if several borders separate the training rows, which one leaves the most room?

Two useful ideas follow. The model depends only on the few rows near the border. And it can draw a curved border while doing nothing but compare rows with each other. The second idea is called the **kernel trick**.

By the end you will be able to:

- work out a margin and a hinge loss by hand, and say what `C` buys
- show that a kernel is a dot product in a longer table
- explain what `gamma` does to an RBF model, and why scaling decides the result
- write an SVM solver in fifteen lines
- say when an SVM is still worth trying next to boosting

**You need:** [logistic regression](04-logistic-regression.md), [scaling](05-preparing-features.md), penalties and k-NN from [lesson 4.6](06-overfitting-and-regularization.md), and [dot products](../02-maths-for-ml/02-dot-products.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/svm_lab.py`](code/svm_lab.py). Its `check` was run. The experiment was not, so this lesson states no results from it.

## 1. The problem: too many correct borders

Five customers, with one column $x$. In this lesson the labels are $-1$ and $+1$, because it makes the formulas shorter.

| $x$ | 1 | 2 | 6 | 6 | 7 |
|---|---|---|---|---|---|
| $y$ | $-1$ | $-1$ | $+1$ | $+1$ | $+1$ |

Every border between 2 and 6 gets all five right. But suppose the next customer is a negative at 2.3. A border at 2.01 gets it wrong. One at 4 has room.

Logistic regression without a penalty has no answer here. Lesson 4.4 showed that on separated classes its weights grow for ever. So we need a rule that picks one border. "Stay as far as possible from both classes" gives 4.

## 2. The widest street

Write the score as $f(x) = w \cdot x + b$. Predict $+1$ if it is positive and $-1$ if it is negative. The border is where $f(x) = 0$.

Double $w$ and $b$, and the border stays in place. So we must fix the scale. Ask every row to have a score of at least 1 on its own side:

$$
y_i\, f(x_i) \ge 1
$$

The number $y_i f(x_i)$ is positive when the row is on the right side. Call it the row's **margin score**.

Now there is a street between the lines $f = -1$ and $f = +1$, with the border in the middle. How wide is it? Walk from the border straight towards the positive side, in the direction of $w$, for a distance $d$. The score changes by $w \cdot (d\,w/\lVert w \rVert) = d\,\lVert w \rVert$. To reach the score 1 you need

$$
d = \frac{1}{\lVert w \rVert}
$$

This distance from the border to the edge is the **margin**. A wide street means a *small* $w$. So the rule "widest street" becomes: make $\tfrac12 \lVert w \rVert^2$ as small as possible, while every row keeps its margin score of at least 1.

![Two classes and a border in the middle of a street. Three points lie on the edges of the street and hold it in place](images/09b-widest-street.svg)

**By hand.** The nearest rows are 2 and 6. They must get the scores $-1$ and $+1$:

$$
2w + b = -1, \qquad 6w + b = 1 \quad\Rightarrow\quad w = 0.5,\; b = -2
$$

The border is at $x = 4$ and the margin is $1/0.5 = 2$. The rows 1 and 7 have the scores $-1.5$ and $1.5$, so they are outside the street.

Delete them, and nothing changes. Move row 7 to 700, and nothing changes. Only the rows on the edge of the street hold it in place. They are the **support vectors**.

You have met $\lVert w \rVert^2$ already, as the penalty of ridge in lesson 4.6. Here it is a picture: a small $w$ is a wide street.

## 3. The hinge loss

Real classes overlap, so "every row must have 1" usually cannot be met. We let rows break the rule and make them pay for it. The price is the **hinge loss**:

$$
\text{hinge} = \max\big(0,\; 1 - y f(x)\big)
$$

Here it is beside the log loss from lesson 4.4, which is $\ln(1 + e^{-y f})$ with these labels:

| Margin score $y f$ | 2 | 1 | 0.5 | 0 | $-1$ |
|---|---|---|---|---|---|
| What it means | right, outside the street | on the edge | right, but in the street | on the border | wrong |
| Hinge | 0 | 0 | 0.5 | 1 | 2 |
| Log loss | 0.127 | 0.313 | 0.474 | 0.693 | 1.313 |

Far on the wrong side, both grow like a straight line. The difference is on the left. The log loss never reaches zero, so every row pulls a little, for ever. The hinge is exactly zero from 1 on. **A row that is clearly right has no pull at all.** That is why most rows do not matter to an SVM.

The price: the hinge only asks "is this row far enough on its side?", so the score does not turn into a probability (section 9).

## 4. C: how much is one odd row worth?

The full SVM adds the two parts:

$$
\text{minimise} \quad \tfrac12 \lVert w \rVert^2 + C \sum_i \max\big(0,\; 1 - y_i f(x_i)\big)
$$

$C$ is the price of breaking the rule. It works like $1/\lambda$ in lesson 4.6.

**By hand.** Add one odd customer to the table: $x = 5$ with label $-1$. The classes can still be separated, but only through the narrow gap between 5 and 6.

Keep the two rows at 6 on the edge, so $6w + b = 1$ and the score at any place is $f(x) = 1 - (6 - x)w$. The odd row has the score $1 - w$, and its hinge is $1 + (1 - w) = 2 - w$. As long as $w$ is between 0.5 and 2, all other rows pay nothing. The total is

$$
\tfrac12 w^2 + C(2 - w)
$$

Its slope is $w - C$, so the best weight is $w = C$. The border is where $f = 0$, at $x = 6 - 1/w$.

| $C$ | $w$ | Border | Margin | Hinge of the odd row |
|---|---|---|---|---|
| 0.3 | 0.5 | 4 | 2 | 1.5 |
| 1 | 1 | 5 | 1 | 1 |
| 1.5 | 1.5 | 5.33 | 0.67 | 0.5 |
| 2 or more | 2 | 5.5 | 0.5 | 0 |

In the first line $w$ stops at 0.5, because below that, row 2 would have to pay as well.

With $C = 0.3$ the model accepts one training mistake. With $C = 10$ it builds its whole border around one customer. If the odd row is a typing error, you want the first. If there are many such customers, you want the second. Cross-validation has to tell you.

## 5. Curves: from a longer table to a kernel

Four rows on a line, positive outside and negative inside:

| $x$ | $-2$ | $-1$ | 1 | 2 |
|---|---|---|---|---|
| $y$ | $+1$ | $-1$ | $-1$ | $+1$ |

No single border works. But add the column $x^2$, with the values 4, 1, 1, 4, and a border at 2.5 does.

Doing this for everything gets expensive. With 1,000 columns, all squares and products of pairs give $1{,}000 + 499{,}500 = 500{,}500$ new columns.

### The model only needs dot products

Look at the slope of the full loss. A row outside the street contributes nothing. A row that breaks the rule contributes $-C\,y_i x_i$. On the edge, the hinge has a corner, and any amount between the two is allowed. Setting the slope to zero gives

$$
w = \sum_i \alpha_i\, y_i\, x_i, \qquad 0 \le \alpha_i \le C
$$

- outside the street: $\alpha_i = 0$
- exactly on the edge: anything from 0 to $C$
- inside the street or wrong: $\alpha_i = C$

So the weights are a **mix of training rows**, and only support vectors are in the mix. Check it in the table above with $C = 1$. The support vectors are the row 5 and the rows at 6, whose shares add up to 1. That gives $w = -1 \times 5 + 1 \times 6 = 1$, as before.

Now put this $w$ into the score:

$$
f(x) = \sum_i \alpha_i\, y_i\, (x_i \cdot x) + b
$$

To predict, you need only the dot product of the new row with each support vector. The same is true in training.

### So change the dot product

Take two columns, and suppose we want the longer row $\phi(x) = (x_1^2,\; \sqrt2\,x_1 x_2,\; x_2^2)$. Use $x = (1, 2)$ and $z = (3, 1)$.

**The long way.** $\phi(x) = (1,\, 2\sqrt2,\, 4)$ and $\phi(z) = (9,\, 3\sqrt2,\, 1)$. The dot product is $9 + 12 + 4 = 25$.

**The short way.** $x \cdot z = 3 + 2 = 5$, and $5^2 = 25$.

It is always the same number: $(x_1 z_1 + x_2 z_2)^2 = x_1^2 z_1^2 + 2 x_1 x_2 z_1 z_2 + x_2^2 z_2^2$. We got the dot product of the long rows and never built them.

A function $K(x, z)$ that gives the dot product of some longer rows is a **kernel**. Replace every dot product with $K$, and the straight border in the long table becomes a curved one in yours. That is the kernel trick.

## 6. The RBF kernel: similarity as a vote

The most used kernel is the **RBF** (radial basis function):

$$
K(x, z) = e^{-\gamma \lVert x - z \rVert^2}
$$

It is 1 for two equal rows and falls to 0 with distance. Its long table has endlessly many columns, because the series of $e^{2\gamma\, x \cdot z}$ contains every power of $x \cdot z$. The short way is the only way.

It is easier to read as a **vote**. Each support vector votes for its own class. Its weight is $\alpha_i$ times how similar it is to the new row.

**By hand.** Take the four rows from section 5, give each the same $\alpha = 1$, and set $b = 0$ and $\gamma = 0.5$. (These weights are chosen for easy sums, not trained.) At a squared distance of 1, $K = e^{-0.5} = 0.607$. At 4 it is $e^{-2} = 0.135$. For a new row at 0:

$$
f(0) = 0.135 - 0.607 - 0.607 + 0.135 = -0.94
$$

Negative, as it should be in the middle. At $x = 1.6$ the squared distances to $-2, -1, 1, 2$ are 12.96, 6.76, 0.36 and 0.16:

$$
f(1.6) = 0.002 - 0.034 - 0.835 + 0.923 = 0.06
$$

This is just past the border, and no $x^2$ column was needed.

### What gamma does

$\gamma$ sets how far a vote reaches. With $\gamma = 2$, the similarity at a squared distance of 1 is 0.135, and at 4 it is 0.0003.

- **Very large $\gamma$:** each row is similar only to itself, so every training row can get its own small island. Training error is low, and new rows between the islands all get nearly the score $b$.
- **Very small $\gamma$:** all rows look alike, and the border becomes almost straight.

$C$ is a second dial on the same thing, so search the two **together**. A stiff $\gamma$ with a large $C$ can do as well as a flexible one with a small $C$. The [scikit-learn example](https://scikit-learn.org/stable/auto_examples/svm/plot_rbf_parameters.html) shows good pairs along a diagonal.

### Scaling is not optional

Take P and R from lesson 4.5: one year apart, with incomes 1,000 apart. In raw numbers, the squared distance is $1 + 1{,}000{,}000$, and $K$ is zero for any normal $\gamma$. Make $\gamma$ tiny enough for the income, and the age has no effect.

So standardise first, inside the pipeline. Then there is also a good first value for $\gamma$. For two unrelated rows, each standardised column adds about 2 to the squared distance on average (two variances of 1). With $d$ columns that is $2d$. The choice $\gamma = 1/d$ gives such a pair $K = e^{-2} = 0.135$: far apart, but not invisible. This is what scikit-learn's default `gamma="scale"` works out to on standardised data.

## 7. The simple rival: k nearest neighbours

A vote of similar rows sounds familiar. Lesson 4.6 used **k-NN** to predict a number. For classes, let the $k$ nearest rows vote and take the majority.

On our four rows, take the new point 1.6 again. The nearest is 2, so $k = 1$ says $+1$. With $k = 3$ the voters are 2, 1 and $-1$, and the answer is $-1$.

In k-NN every row is kept and nothing is trained. In an RBF SVM only the support vectors vote, with learned weights, and training is expensive. Both need scaling, and both suffer from useless columns, because every column adds to the distance. Always run k-NN beside an SVM. If they score the same, k-NN is easier to explain and to update.

## 8. Build it

Section 5 told us what the finished $\alpha$ must look like. So visit one row after another and repair it.

Change $\alpha_i$ by $\delta$. The margin score of row $i$ then changes by $\delta K(x_i, x_i)$. We want that score to be 1, so $\delta = (1 - y_i f(x_i))/K(x_i, x_i)$. If this takes $\alpha_i$ below 0 or above $C$, stop at the limit.

```python
def fit_svm(K, y, C, rounds=2000, tol=1e-7):
    """One alpha per row. Add 1 to the kernel before the call: that gives the model its intercept."""
    alpha, score = np.zeros(len(y)), np.zeros(len(y))
    for _ in range(rounds):
        largest = 0.0
        for i in range(len(y)):
            wanted = alpha[i] + (1.0 - y[i] * score[i]) / K[i, i]    # would put row i exactly on the edge
            step = min(max(wanted, 0.0), C) - alpha[i]
            alpha[i] += step
            score += step * y[i] * K[:, i]
            largest = max(largest, abs(step))
        if largest < tol:
            break
    return alpha
```

- `K` holds the kernel for every pair of training rows. The solver never sees a column.
- Repairing one row disturbs the others, so we go round until no step is larger than `tol`.
- Adding 1 to every dot product is the same as adding a column of ones. The model then pays a penalty for $b$ too, which a standard SVM does not. So `check` compares with `LinearSVC(loss="hinge")`, which [also penalises the intercept](https://scikit-learn.org/stable/modules/generated/sklearn.svm.LinearSVC.html).

> Run it yourself: `python svm_lab.py check` from the `code/` folder. If one check fails, it stops with an error.

`K` has one entry per *pair* of rows. For 20,000 rows that is 400 million numbers, or 3.2 GB at 8 bytes each. This is the weak point of kernel methods.

## 9. At work

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

model = make_pipeline(StandardScaler(), SVC())
grid = {"svc__C": [0.1, 1, 10, 100], "svc__gamma": [0.001, 0.01, 0.1, 1]}
search = GridSearchCV(model, grid, cv=5).fit(X_train, y_train)
```

Search in steps of multiplication, not addition. A [guide by the authors of LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/papers/guide/guide.pdf) uses powers of two: $C$ from $2^{-5}$ to $2^{15}$ and $\gamma$ from $2^{-15}$ to $2^3$. If the best pair lies at the edge of your grid, extend the grid.

**Size.** The [`SVC` page](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html) says that training time grows at least with the square of the number of rows, and may be impractical beyond tens of thousands. (All scikit-learn pages here are for version 1.10, read on 23 December 2026.) For more rows:

- `LinearSVC` or `SGDClassifier(loss="hinge")`, for a straight border.
- [`Nystroem`](https://scikit-learn.org/stable/modules/kernel_approximation.html) followed by a linear model. It compares each row with a sample of rows only, and makes new columns from those similarities.

**Probabilities.** An SVM gives a score from `decision_function`, not a probability. The threshold formula of lesson 4.10 needs one. The old option `SVC(probability=True)` is deprecated since version 1.9 and will be removed in 1.11. The page recommends `CalibratedClassifierCV(SVC(), ensemble=False)`. That is Platt scaling, which [lesson 4.11](11-calibration.md) derives.

**More than two classes.** `SVC` trains one model for each pair of classes and lets them vote. Ten classes need $10 \times 9/2 = 45$ models. For predicting numbers there is `SVR`, where errors smaller than a set $\varepsilon$ cost nothing.

### When is an SVM still worth it?

A study from 2014 compared [179 classifiers on 121 data sets](https://jmlr.org/papers/v15/delgado14a.html). Random forests came first with 94.1% of the best accuracy per data set, and an RBF SVM second with 92.3%. A [reply](https://jmlr.org/papers/volume17/15-374/15-374.pdf) then showed that the settings had been tuned on test rows. It added that the lead of the forests over SVMs was not significant. So even a famous benchmark can leak. It is also older than the boosting libraries and TabPFN from lesson 4.9. Treat it as a reason to try an SVM, not as a proof.

Try an SVM when there are few rows and many meaningful columns, such as word counts or measurements. A wide street is a strong brake on overfitting, and a linear SVM may be enough. Try the RBF kernel when the border is smooth and all columns share a unit, because distance then means something.

Choose something else for a table that mixes units, categories and gaps, or that has many useless columns. Trees need no scaling and can skip columns. Choose logistic regression when you need probabilities or simple reasons.

## 10. The lab: a fair race

> Run it yourself: `python svm_lab.py`. Nothing is downloaded.

**What is compared.** The largest class, logistic regression, a linear SVM, k-NN, an RBF SVM and boosting. Each is tuned by five folds on the training rows only, over a small grid.

**Test 1: digits.** Small images of handwritten digits, 64 columns, included in scikit-learn. We train on 100, 300 and 1,000 rows and always test on the same 600. All pixels share a unit, so we only divide by 16.

**Test 2: boxes.** Made data. The label follows two yes/no questions, one label in ten is flipped, and 20 more columns hold nothing. This world suits trees.

**Test 3: units.** The digits again, with one pixel column multiplied by 1,000.

**How it stays honest.** The test rows are never used for tuning. The score is the share of wrong answers, and each model gets a paired 95% range for its difference from boosting. Our main comparison, chosen in advance, is the RBF SVM against boosting on 300 digits. One limit: the images come from 13 writers, and the table does not say who wrote which. The same hand can be in training and test. So the result is about *known* writers, not new ones.

**How to read it.**

- *RBF minus boosting below zero, range without zero:* on few rows with a shared unit, distance was the better guide.
- *Range includes zero:* this test cannot separate them. Choose the cheaper one to maintain.
- *k-NN as good as the RBF SVM:* the learned weights earned nothing. Take k-NN.
- *Boxes:* theory says that boosting should win. If it does not, look at its settings first.
- *Units:* here the unscaled SVM should be the worse one.
- *Support vectors:* the script prints how many rows the model kept. If it is nearly all of them, the street is full. The classes overlap, or $\gamma$ is too large.

## 11. Where it breaks

**Far away, it says nothing.** At a point far from all support vectors, every similarity is 0, so $f(x) = b$. The model gives the same class everywhere out there, and nothing warns you.

**Outliers.** One extreme value squeezes the rest of a scaled column (lesson 4.5), and the kernel then sees little difference between normal rows.

**Slow answers.** Each prediction compares the new row with every support vector. With 5,000 of them and 100 columns, that is 500,000 multiplications per row. A linear model needs 100.

## Exercises

**1. By hand.** Rows at 0 and 3 are negative, rows at 5 and 9 are positive. Find $w$, $b$, the border and the margin for a very large $C$. Which rows can you delete? (Answer: $3w + b = -1$ and $5w + b = 1$ give $w = 1$, $b = -4$. The border is 4, the margin 1. Rows 0 and 9 can go.)

**2. By hand.** With that model, a new positive row arrives at 4.5. What is its margin score and its hinge loss? (Answer: the score is 0.5 and the hinge 0.5. It is right, but inside the street, so it pays.)

**3. A kernel by hand.** Take $x = (2, 1)$, $z = (1, 3)$ and $K = (x \cdot z)^2$. Compute it both ways. (Answer: $x \cdot z = 5$, so 25. The long rows are $(4, 2\sqrt2, 1)$ and $(1, 3\sqrt2, 9)$, and $4 + 12 + 9 = 25$.)

**4. Reach.** For which $\gamma$ does the RBF similarity fall to one half at distance 2? (Answer: $e^{-4\gamma} = 0.5$, so $\gamma = 0.693/4 = 0.173$.)

**5. Too good.** A colleague has 0% training error with `gamma=100` on standardised data, and nearly every row is a support vector. What happened? (Answer: at a squared distance of only 0.1 the similarity is $e^{-10}$, so each row is similar to itself alone. The model stored the labels. Judge it on held-out rows, and search smaller values.)

## Check yourself

<details>
<summary>Why does deleting a row far from the border change logistic regression a little, but an SVM not at all?</summary>

The log loss of that row is small but not zero, so it still pulls. Its hinge loss is exactly zero, and so is its slope, so it has no share in the weights.
</details>

<details>
<summary>You found the best C with gamma fixed at 1, then the best gamma with that C. What is wrong?</summary>

Both dials change the flexibility, so the best value of one depends on the other. Search a grid, or random pairs.
</details>

## Summary

- Among all correct borders, an SVM takes the one with the widest street. The margin is $1/\lVert w \rVert$.
- The hinge loss is zero for rows that are clearly right. Only the support vectors shape the model.
- $C$ is the price of breaking the rule. Large means flexible, small means a wide street.
- A kernel is a dot product in a longer table that you never build. With the RBF kernel, support vectors vote by similarity, and $\gamma$ sets how far a vote reaches.
- Scale first, search $C$ and $\gamma$ together, and do not read the score as a probability. Always run k-NN and boosting beside it.

**Next: [4.10 Scores, thresholds and rare classes](10-scores-thresholds-rare-classes.md).** An SVM gives a score and boosting gives a probability. Either way, somebody still has to decide where to cut.

## Further reading

- Cortes and Vapnik, *Support-Vector Networks*, Machine Learning 20 (1995). The version with a price for broken rules.
- Platt, [*Sequential Minimal Optimization*](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr-98-14.pdf) (1998). How to train with two rows at a time, which keeps the intercept free of a penalty.
- Rahimi and Recht, [*Random Features for Large-Scale Kernel Machines*](https://papers.nips.cc/paper_files/paper/2007/file/013a006f03dbc5392effeb8f18fda755-Paper.pdf) (2007). Another way to turn a kernel back into ordinary columns.
- scikit-learn, [*Support Vector Machines*](https://scikit-learn.org/stable/modules/svm.html).
