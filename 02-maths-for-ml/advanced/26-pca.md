# 2.26 PCA: Directions That Matter

You have 1,797 small pictures of handwritten digits. Each picture is 64 numbers, so each one is a point in a space with 64 axes. You want to see them all at once. Your screen has two axes.

**PCA** (principal component analysis) is the standard way out. It finds the few directions in which the data really varies, and keeps only those.

By the end you will be able to:

- say why PCA centres the data, and what goes wrong without it
- derive the best direction from the covariance matrix
- work out a full PCA by hand, and rebuild the data from it
- test PCA on rows it has not seen, against a simpler method
- say when the direction with the most variance is the wrong one to keep

**You need:** projection from [lesson 2.2](../beginner/02-dot-products.md), eigenvectors from [lesson 2.19](../intermediate/19-eigenvalues.md) and the SVD from [lesson 2.25](25-svd.md). **Time:** about 2 hours with the lab.

## 1. The simple way fails

The simplest way to go from 64 columns to two is to keep two columns. Pick two pixels, draw one on each axis, and put a dot for every picture.

Each pixel is a whole number from 0 to 16, so there are 17 possible values. Two pixels can only give $17 \times 17 = 289$ different spots. We have 1,797 pictures, so many different pictures must land on the same spot. And two pixels cannot tell you about a loop or a long stroke somewhere else.

Neighbouring pixels also repeat each other, because a pen stroke usually covers both. Keep two neighbours, and you pay twice for nearly the same fact.

So do not choose among the old columns. **Build new ones**, where each new column is a mix of all 64 pixels. "A lot of ink on the left and little in the middle" can be one number.

A mix is a dot product. Take a direction $v$ with 64 numbers and length 1. For a picture $x$, the new number is $x \cdot v$. From lesson 2.2, this is how far $x$ reaches along $v$. We call it a **score**.

So the question is: *which direction $v$ should we use?*

## 2. A good direction spreads the points out

If every picture had the same score along $v$, that score would tell us nothing. A useful direction is one where the scores differ a lot.

We measure "differ a lot" with the **variance**: the average squared distance from the mean. So we want the direction with the largest variance of the scores.

### First, centre

Variance is about distance from the mean, so subtract from each column its mean. Call the table of centred rows $X_c$, with shape $(n, d)$: one row for each example and one column for each pixel. The cloud keeps its shape. Only its middle has moved to zero.

### Then, one matrix holds every variance

After centring, the scores along $v$ are the entries of $X_c v$. Their mean is zero, because every column of $X_c$ has mean zero. So their variance is

$$
\begin{aligned}
\text{variance} &= \frac{1}{n-1}\,|X_c v|^2 && \text{mean is zero, so just square and add} \\
&= \frac{1}{n-1}\,(X_c v)^T (X_c v) && \text{squared length is a dot product} \\
&= v^T \left(\frac{X_c^T X_c}{n-1}\right) v && \text{since } (X_c v)^T = v^T X_c^T
\end{aligned}
$$

The matrix in the brackets is the **covariance matrix**:

$$
C = \frac{X_c^T X_c}{n-1}, \qquad \text{variance along } v = v^T C v
$$

It has shape $(d, d)$. Entry $(j, j)$ is the variance of column $j$. Entry $(j, k)$ says how columns $j$ and $k$ move together: positive when both tend to be above their means at the same time, negative when one is up while the other is down.

We divide by $n - 1$ and not $n$ because the mean was worked out from the same rows. [Lesson 2.11](../beginner/11-expectation-and-variance.md) explains this. It does not affect the directions, since it scales everything equally.

Compute $C$ once, and you can get the variance in **any** direction without touching the data again.

## 3. The best direction is an eigenvector

We want the largest value of $v^T C v$ with $|v| = 1$. (Without the length rule, doubling $v$ would make the variance four times larger, and there would be no best answer.)

$C$ is symmetric, so lesson 2.19 gives us $d$ eigenvectors $q_1, \dots, q_d$ of length 1, all perpendicular to each other. Order them so that $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d$. Use them as axes and write any $v$ as

$$
v = a_1 q_1 + a_2 q_2 + \dots + a_d q_d
$$

**Step 1.** The axes are perpendicular and have length 1, so by Pythagoras $|v| = 1$ means

$$
a_1^2 + a_2^2 + \dots + a_d^2 = 1
$$

**Step 2.** Multiply by $C$. Each eigenvector is only stretched:

$$
Cv = a_1\lambda_1 q_1 + a_2\lambda_2 q_2 + \dots + a_d\lambda_d q_d
$$

**Step 3.** Take the dot product with $v$. Every product of two different axes is zero, so only the matching ones stay:

$$
v^T C v = a_1^2\lambda_1 + a_2^2\lambda_2 + \dots + a_d^2\lambda_d
$$

The numbers $a_j^2$ are not negative and add up to 1. So the variance is a **weighted average of the eigenvalues**. It can never be larger than the largest one. To reach $\lambda_1$, put all the weight there: $a_1 = 1$ and the rest zero.

The best direction is $v = q_1$, with variance $\lambda_1$.

For a second direction, ask for the most variance among directions perpendicular to the first. That forces $a_1 = 0$, and the same argument gives $q_2$. And so on. The directions are called **principal components**, and the first $k$ of them are the ones we keep.

### How much did we keep?

The variances of the original columns sit on the diagonal of $C$. Their sum equals the sum of all eigenvalues, because turning the axes does not change the total squared length of the centred data. So the **explained variance** of the first $k$ directions is a share:

$$
\frac{\lambda_1 + \dots + \lambda_k}{\lambda_1 + \dots + \lambda_d}
$$

Here "explained" only means "kept". PCA says nothing about causes.

## 4. The same thing through the SVD

In lesson 2.25 the right singular vectors of a matrix $A$ were the eigenvectors of $A^T A$, with eigenvalues $\sigma^2$. Put $A = X_c$. Our covariance matrix is $X_c^T X_c$ divided by $n-1$. Dividing a matrix by a number leaves its eigenvectors alone and divides its eigenvalues. So:

$$
\text{directions} = \text{rows of } V^T, \qquad \lambda_j = \frac{\sigma_j^2}{n-1}
$$

**PCA is the SVD of a centred table.** And lesson 2.25 said that keeping the top $k$ singular values gives the closest rank-$k$ copy. So PCA answers two questions that sound different:

- Which $k$ directions keep the most variance?
- Which $k$ directions let us rebuild the data with the smallest squared error?

You can see why with one point. Its centred vector, its shadow on the direction, and the leftover form a right angle. Pythagoras says $|\text{point}|^2 = |\text{shadow}|^2 + |\text{leftover}|^2$. The left side is fixed. A larger shadow has to mean a smaller leftover.

## 5. Work one out by hand

Four rows and two columns:

| Row | Column 1 | Column 2 | Centred |
|---|---|---|---|
| 1 | 7 | 4 | (2, 1) |
| 2 | 6 | 5 | (1, 2) |
| 3 | 4 | 1 | (-1, -2) |
| 4 | 3 | 2 | (-2, -1) |

**The mean** is $(20/4, 12/4) = (5, 3)$. Subtract it to get the last column.

**The products.** Column 1 with itself: $4 + 1 + 1 + 4 = 10$. Column 2 with itself: $1 + 4 + 4 + 1 = 10$. Column 1 with column 2: $2 + 2 + 2 + 2 = 8$. So

$$
X_c^T X_c = \begin{bmatrix} 10 & 8 \\ 8 & 10 \end{bmatrix},
\qquad
C = \frac{1}{3}\begin{bmatrix} 10 & 8 \\ 8 & 10 \end{bmatrix}
$$

**The directions.** Try $[1, 1]$: the matrix gives $[18, 18]$, so the eigenvalue is 18. Try $[1, -1]$: it gives $[2, -2]$, so the eigenvalue is 2. After the division by 3, the variances are 6 and $2/3$.

**The share.** The first direction keeps $18/(18+2) = 90\%$.

**The scores.** With $v = [1, 1]/\sqrt{2}$, row 1 scores $(2 + 1)/\sqrt{2} = 2.121$. Row 2 scores the same. Rows 3 and 4 score $-2.121$.

**Going back.** Multiply the score by the direction and add the mean again:

$$
(5, 3) + 2.121 \times \frac{[1, 1]}{\sqrt{2}} = (5, 3) + (1.5, 1.5) = (6.5, 4.5)
$$

![Four points, their mean, the first direction, and the part that is lost](../images/pca-projection.svg)

Rows 1 and 2 both come back as $(6.5, 4.5)$. The difference between them is gone. Row 1 was $(7, 4)$, so it is off by $(0.5, -0.5)$, a squared error of 0.5. All four rows lose the same, so the total is $4 \times 0.5 = 2$. That is exactly the eigenvalue we dropped.

We went from two numbers per row to one. The mean and the direction are stored once for the whole table.

## 6. What centring and scaling each change

### Without centring, you find the middle, not the spread

Skip the subtraction in our example. Then

$$
X^T X = \begin{bmatrix} 110 & 68 \\ 68 & 46 \end{bmatrix}
$$

Its largest eigenvalue is about 153.15, along roughly $[1, 0.635]$. The line from zero to the mean has direction $[1, 0.6]$, and the spread runs along $[1, 1]$. The answer has been pulled towards the mean. It tells us mostly *where the cloud is*.

The share is $153.15 / 156 = 98.2\%$, which looks better than our 90%. But 156 is the squared distance from **zero**, not from the middle of the data. Move the cloud further from zero, and the share gets closer to 100% while telling you less.

### Without scaling, the loudest unit wins

Centring does not touch units. Suppose column 1 was measured in centimetres and somebody changes it to millimetres. All its numbers become ten times larger:

$$
X_c^T X_c = \begin{bmatrix} 1000 & 80 \\ 80 & 10 \end{bmatrix}
$$

The top eigenvalue is now about 1006.42, along roughly $[1, 0.080]$. It "explains" $1006.42/1010 = 99.6\%$. The first direction is almost exactly column 1. Only the ruler changed.

The common fix is to divide each centred column by its standard deviation, the square root of its variance. Every column then has variance 1, and each gets an equal vote. This is called **standardising**.

| Your columns | Do this |
|---|---|
| All in the same unit, and size matters (pixels, sensors of one kind) | Centre only |
| Different units (age, income, height) | Centre, then divide by the standard deviation |
| A column that never changes | Drop it. Its standard deviation is 0, and it holds no information |

In the digits, a pixel in the corner that is almost always blank has a tiny variance. Standardise, and a few stray specks there count as much as the main stroke. For pixels we centre only.

## 7. Build it

The code follows the maths line by line:

```python
def fit_pca(X, k):
    """X (n, d) -> mean (d,), directions (k, d), variances (k,), largest first."""
    mean = X.mean(axis=0)
    centred = X - mean
    C = centred.T @ centred / (len(X) - 1)
    values, vectors = np.linalg.eigh(C)          # smallest first, one direction per column
    best = np.argsort(values)[::-1][:k]
    return mean, vectors[:, best].T, values[best]


def scores(X, mean, V):
    """(n, d) -> (n, k): how far each centred row lies along each direction."""
    return (X - mean) @ V.T


def reconstruct(Z, mean, V):
    """(n, k) -> (n, d): go back to the original columns."""
    return mean + Z @ V
```

Three details matter:

- [`eigh`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html) is for symmetric matrices. It returns eigenvalues from smallest to largest, with the directions in **columns**. We want the reverse order, and we store directions in rows, so we sort and transpose. Forget to reverse, and you keep the *worst* directions with no error message.
- `scores` takes the mean as an input. New data must be centred with the mean of the **training** rows, not its own.
- The sign of a direction is free. If $v$ is an eigenvector, so is $-v$. Two correct programs can give scores with opposite signs.

The script [`code/pca_lab.py`](../code/pca_lab.py) checks this against the hand example and the SVD.

### The tool people use

In practice you would write this:

```python
from sklearn.decomposition import PCA

pca = PCA(n_components=20).fit(X_train)
Z = pca.transform(X_test)
copy = pca.inverse_transform(Z)
```

`components_` holds the directions in rows and `explained_variance_` holds the variances, also with $n - 1$. The [documentation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) (checked on 23 December 2026) says the data is "centered but not scaled". So units are your job. It offers several solvers. Building $C$, as we do, is fast when there are many rows and few columns. An SVD of the table is safer for small variances, because $X_c^T X_c$ squares the condition number ([lesson 2.18](../intermediate/18-least-squares.md)).

## 8. The lab: does it work on new pictures?

On the rows it was fitted on, PCA **cannot lose**. The rank-$k$ result from lesson 2.25 promises that, even for random numbers. The fair question is about pictures it has not seen.

**Data.** The [digits set](https://scikit-learn.org/stable/datasets/toy_dataset.html) in scikit-learn: 1,797 pictures of 8 × 8 pixels. We shuffle with a fixed seed, hold out 500 pictures, and use the other 1,297 for training. Everything is fitted on the training part.

**Two methods**, each allowed $k$ numbers for a picture, with $k$ = 2, 10, 20 and 40:

- **PCA:** keep $k$ scores.
- **Pixels:** keep the $k$ pixels that vary most in training, and fill the others with their training mean.

The second one uses variance too. What it lacks is the ability to mix columns.

**Score.** The mean squared error per pixel on the held-out pictures. Pixels run from 0 to 16, so an error of 4 means a typical miss of about 2 steps.

**Range.** Both methods see the same pictures, so for each picture we take the pixel error minus the PCA error. Then we redraw the 500 differences with repeats, 2,000 times, and take the middle 95% of the averages. This is the bootstrap that [lesson 7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md) uses, and [lesson 2.14](../beginner/14-confidence-intervals.md) explains why it works.

> Run it yourself: `python code/pca_lab.py` (needs `numpy` and `scikit-learn`)

### How to read it

The first line is the error of answering every picture with the mean digit. The last column compares PCA with it: the share of the held-out variation that PCA kept. For each $k$, look at three things.

1. **"pixels minus PCA".** If the whole range is above zero, PCA rebuilds new pictures better at the same cost. If the range includes zero, this test cannot separate the two methods, and the simple one is good enough for that $k$. If it is below zero, the directions did not carry over to new pictures.
2. **PCA on training against PCA on held-out.** A gap that grows with $k$ says that the later directions were fitted to accidents in the training rows.
3. **The step from one $k$ to the next.** Going from 20 to 40 doubles the cost. Is the drop in error worth it for what you want to do?

**One limit you must report.** This data is a copy of a test set written by 13 people, and the table does not say who wrote which picture. Our random split therefore puts the same person's digits on both sides. The result may look better than it would for a stranger, and the range does not include that risk.

### How many directions?

There is no correct $k$. Three honest ways to choose:

- **To look at the data:** take 2 or 3, because the screen decides. Write the share kept next to the picture. If it is low, points that look close may be far apart in the dropped directions.
- **To store data:** choose the largest error you accept, then the smallest $k$ that meets it, as in the next lesson.
- **To feed a model:** try several $k$ and pick the one with the best validation score *of that model*. "Keep 95% of the variance" is only a habit.

## 9. Where PCA breaks

### The most variance is not the most useful

PCA never sees the labels. It cannot know what you care about. Here are two classes that form two long stripes:

| Class | Points |
|---|---|
| A | (-6, 1), (0, 1), (6, 1) |
| B | (-6, -1), (0, -1), (6, -1) |

The mean is $(0, 0)$. The squares in column 1 add up to $4 \times 36 = 144$, and in column 2 to $6 \times 1 = 6$. The products of the two columns add up to zero, so the directions are the two axes. The first keeps $144/150 = 96\%$.

Keep only that one, and class A has the scores $-6, 0, 6$. So does class B. The classes are now impossible to tell apart, though the raw data separates them perfectly. All the useful information was in the 4% we threw away.

A rare signal such as a fault can live in a low-variance direction. If you have labels, test your model with and without PCA before you trust it.

### Other traps

- **One wild row.** Variance uses squares, so a point 100 times further out than the others counts 10,000 times as much. One typing error can turn the first direction towards itself. Look at the largest scores first.
- **Curves.** PCA only finds flat directions: lines, planes and so on. Points on a circle have one real degree of freedom, the angle. PCA still needs two directions for them.
- **Fitting on everything.** If you fit PCA on all rows and split afterwards, the test rows have already helped to choose the directions. Split first, then fit. Lesson 4.3 (Splits and leakage) has more.
- **Reading meaning into a direction.** A direction is a mix of all 64 pixels. Nothing forces it to mean something you can name. When two eigenvalues are nearly equal, a slightly different sample can turn that pair of directions into quite different ones.

## Exercises

**1. By hand.** The rows are (1, 0), (3, 2), (5, 4). Find the mean, the centred table, both eigenvalues of $X_c^T X_c$, and the share kept by the first direction. What does the second eigenvalue tell you? (Answer: the mean is (3, 2) and the centred rows are (-2, -2), (0, 0), (2, 2). The matrix is [[8, 8], [8, 8]], with eigenvalues 16 and 0. The share is 100%. Zero means that the points lie on one line, so one number per row loses nothing.)

**2. Rebuild a row.** In the example of section 5, a new row (8, 8) arrives. Work out its score on the first direction, its rebuilt version and its squared error. (Answer: centred it is (3, 5), so the score is $8/\sqrt{2} = 5.657$. Rebuilt it is (5, 3) + (4, 4) = (9, 7). The squared error is $1 + 1 = 2$, four times that of each training row.)

**3. Find an odd one.** Rows with a large rebuilding error do not follow the pattern of the training data. Fit PCA on images of the digit 0 only. Compare the errors of held-out zeros with the errors of other digits. Then, for the four-point example, name a strange row that this alarm would miss. (Answer to the last part: a row far out *along* the kept direction, such as (105, 103). Its error is 0. So check the scores too.)

**4. A stronger opponent.** The pixel method fills missing pixels with their mean. Predict them from the $k$ kept pixels instead, with least squares from lesson 2.18. Can this beat PCA on the training rows? (Answer: no. Each rebuilt centred row is a linear mix of $k$ fixed rows, so the copy has rank at most $k$, and PCA is the best copy of rank $k$. On held-out rows there is no such promise, so measure it.)

**5. Explain it.** A colleague runs PCA on a table with age in years and income in euros, without scaling. They get 99.9% for the first direction and conclude that one number describes a customer. Write three sentences: what the first direction is, what centring did, and what scaling would change. (Answer: The direction is almost exactly income, because its numbers are thousands of times larger. Centring made 99.9% a share of the spread, but did nothing about units. After scaling, both columns count equally, and the share says how strongly age and income move together.)

## Check yourself

<details>
<summary>Why is the top eigenvector of C the direction with the most variance?</summary>

Write any unit vector in the eigenvector axes. Its variance is then an average of the eigenvalues, with weights that add up to 1. The average is largest when all the weight is on the largest eigenvalue.
</details>

<details>
<summary>Why must new data be centred with the training mean?</summary>

The scores measure distance from one fixed point. A batch centred with its own mean is measured from another point, so its scores cannot be compared with the old ones.
</details>

<details>
<summary>The first two directions keep 95% of the variance. Is it safe to drop the rest before training a classifier?</summary>

Not without a test. The labels may depend on a direction with little variance, as in the two stripes. Compare the validation score with and without PCA.
</details>

## Summary

- PCA replaces many columns with a few mixes of them, chosen to keep the most variance.
- Centre first. The variance along $v$ is then $v^T C v$, and it is largest along the top eigenvector of $C$.
- PCA is the SVD of the centred table, with $\lambda = \sigma^2/(n-1)$. The squared error of the copy is the sum of the dropped $\sigma^2$.
- Centring is always part of it. Scaling is a decision about units.
- Test it on rows it has not seen, and remember that variance is not the same as usefulness.

**Next: [2.27 Project 3: An Image Compressor](27-project-image-compression.md).** You use the SVD to make a photo smaller, and then find out what it takes to compete with JPEG.

## Further reading

- Jolliffe and Cadima, [*Principal component analysis: a review and recent developments*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4792409/) (2016). Free to read. A survey of the method and its variants.
- [scikit-learn: PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html). Read the notes on the solvers.
