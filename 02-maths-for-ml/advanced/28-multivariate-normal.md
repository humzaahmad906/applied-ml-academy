# 2.28 The Bell Curve in Many Dimensions

You watch two measurements of a machine. Each one has mean 0 and spread 1, and their correlation is 0.6: when one is high, the other is usually high too. A new row arrives: $(2, -2)$.

Check it column by column. About 5% of normal values are at least two spreads from the mean. Nothing special. Yet the pair is very strange, because these two measurements rarely go in opposite directions. One bell curve per column cannot see that. We need one bell curve for the whole row.

By the end you will be able to:

- build a bell curve with any covariance from plain independent noise, and draw rows from it
- derive its density, and measure how strange a whole row is
- say what one column tells you about another, with a mean and a spread
- combine two uncertain measurements into one
- decide when a full covariance matrix is worth its price, and see when it is not one

**You need:** the normal distribution ([2.10](../beginner/10-distributions.md)), covariance ([2.11](../beginner/11-expectation-and-variance.md)), the determinant and the inverse of a 2×2 matrix ([2.3](../beginner/03-matrices-as-maps.md), section 7), eigenvectors of a symmetric matrix ([2.19](../intermediate/19-eigenvalues.md)) and PCA ([2.26](26-pca.md)). **Time:** about 2 hours with the lab.

The code is [`code/gaussian_lab.py`](../code/gaussian_lab.py). It needs NumPy and SciPy.

## 1. One bell per column fails

Call the two columns $x$ and $y$. Treat them as independent, and the density of a row is the product of two bell curves. Products of exponentials add their exponents:

$$
e^{-x^2/2} \cdot e^{-y^2/2} = e^{-(x^2 + y^2)/2}
$$

For $(2, 2)$ the sum of squares is $4 + 4 = 8$. For $(2, -2)$ it is also 8. This model finds the two rows equally likely. The correlation was in the data, and we threw it away when we wrote a product.

## 2. Build one from plain noise

It is easiest to *make* such data first and read the formula off afterwards. Take two independent standard normal numbers, $z_1$ and $z_2$ (mean 0, variance 1). Set

$$
x = z_1, \qquad y = 0.6\,z_1 + 0.8\,z_2
$$

$y$ copies a part of $x$ and adds some news of its own. Check it with the rules of lesson 2.11:

- $\text{Var}(y) = 0.6^2 + 0.8^2 = 0.36 + 0.64 = 1$
- $\text{Cov}(x, y) = 0.6 \times \text{Var}(z_1) = 0.6$, because $z_2$ has nothing to do with $z_1$

This is exactly our machine. As a matrix, it is a map applied to the noise:

$$
\begin{bmatrix} x \\ y \end{bmatrix} = Az, \qquad A = \begin{bmatrix} 1 & 0 \\ 0.6 & 0.8 \end{bmatrix}
$$

### Any covariance

From here on, a bold $\mathbf{x}$ is the whole row, written as a column of $d$ numbers, and plain $x$ and $y$ are single columns of the table.

For $\mathbf{x} = Az$ the means are 0. The covariance matrix holds the average of every product of two entries, so it is $E[\mathbf{x}\mathbf{x}^T]$:

$$
\begin{aligned}
C = E\left[(Az)(Az)^T\right] &= A\,E[zz^T]\,A^T && A \text{ is fixed, so it leaves the average} \\
&= AA^T && z \text{ is independent with variance 1, so } E[zz^T] = I
\end{aligned}
$$

Turn this around and you have a recipe. **To draw from a bell curve with mean $\mu$ and covariance $C$, find a matrix $A$ with $AA^T = C$, and return $\mu + Az$.** We write $\mathbf{x} \sim N(\mu, C)$. (Papers and [lesson 4.19](../../04-machine-learning/intermediate/19-odd-ones-and-maps.md) write $\Sigma$ for the covariance. Lesson 2.25 uses $\Sigma$ for the table of singular values, so we keep $C$, as in lesson 2.26.)

### Find A by hand

Look for a triangular $A$, with zeros above the diagonal:

$$
\begin{bmatrix} a & 0 \\ b & c \end{bmatrix}\begin{bmatrix} a & b \\ 0 & c \end{bmatrix} = \begin{bmatrix} a^2 & ab \\ ab & b^2 + c^2 \end{bmatrix} = \begin{bmatrix} 1 & 0.6 \\ 0.6 & 1 \end{bmatrix}
$$

Read it from the top left. $a^2 = 1$, so $a = 1$. Then $ab = 0.6$, so $b = 0.6$. Then $c^2 = 1 - 0.36 = 0.64$, so $c = 0.8$. Each number needs only those before it. This triangular $A$ is called the **Cholesky factor** of $C$, and the same walk works for any size.

It also tests the table you gave it. If some $c^2$ comes out negative, no such noise exists and $C$ is not a covariance. Section 9 has an example.

## 3. Mixes stay normal

Is $y = 0.6z_1 + 0.8z_2$ itself normal? We know its mean and variance, but not yet its shape.

The density of $d$ independent standard normals is a product, so the exponents add:

$$
\frac{1}{(2\pi)^{d/2}}\,e^{-(z_1^2 + \dots + z_d^2)/2} = \frac{1}{(2\pi)^{d/2}}\,e^{-|z|^2/2}
$$

It depends only on the **length** of $z$. The cloud is perfectly round. Turn the axes, and nothing changes, so the coordinate along *any* direction of length 1 is again standard normal.

Now $0.6 z_1 + 0.8 z_2$ is the dot product of $z$ with $[0.6, 0.8]$, which has length $\sqrt{0.36 + 0.64} = 1$. So it is standard normal. For other lengths, only the scale changes. $3z_1 + 4z_2$ is 5 times a coordinate along $[0.6, 0.8]$, so it is normal with spread 5, not 7.

Hence **every mix of independent normals is normal**, and its variance is the sum of the squared weights. [Lesson 5.37](../../05-deep-learning-vision-rl/advanced/37-diffusion.md) (section 2) relies on this: it replaces hundreds of small noise steps by a single jump.

## 4. The density: undo the map

Where does a row $\mathbf{x}$ come from? Undo the recipe: $z = A^{-1}(\mathbf{x} - \mu)$. The noise has the round density above, so we need its squared length:

$$
|z|^2 = (\mathbf{x}-\mu)^T (A^{-1})^T A^{-1} (\mathbf{x}-\mu) = (\mathbf{x}-\mu)^T C^{-1} (\mathbf{x}-\mu)
$$

The last step uses $C^{-1} = (AA^T)^{-1} = (A^{-1})^T A^{-1}$: to undo two maps, undo the last one first.

One more thing. The map $A$ stretches every small patch of area by $|\det A|$ (lesson 2.3). The chance inside the patch stays the same, so the height must fall by that factor. And $\det C = \det A \cdot \det A^T = (\det A)^2$, so $|\det A| = \sqrt{\det C}$. Together:

$$
\boxed{\;p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}\sqrt{\det C}}\,\exp\left(-\frac{1}{2}(\mathbf{x}-\mu)^T C^{-1}(\mathbf{x}-\mu)\right)\;}
$$

With one column, $C = \sigma^2$ and this is the formula of lesson 2.10.

### By hand

$\det C = 1 - 0.36 = 0.64$, so

$$
C^{-1} = \frac{1}{0.64}\begin{bmatrix} 1 & -0.6 \\ -0.6 & 1 \end{bmatrix}
\qquad\Longrightarrow\qquad
|z|^2 = \frac{x^2 - 1.2\,xy + y^2}{0.64}
$$

- For $(2, 2)$: $(4 - 4.8 + 4)/0.64 = 3.2/0.64 = 5$.
- For $(2, -2)$: $(4 + 4.8 + 4)/0.64 = 12.8/0.64 = 20$.

Check it through the noise. $(2, 2)$ needs $z_1 = 2$ and then $1.2 + 0.8z_2 = 2$, so $z = (2, 1)$ with squared length 5. $(2, -2)$ needs $1.2 + 0.8z_2 = -2$, so $z_2 = -4$, and $4 + 16 = 20$. A noise value of $-4$: that is what is strange about this row.

The two heights differ by the factor $e^{(20 - 5)/2} = e^{7.5} \approx 1808$. The model with one bell per column said 1.

### A distance with a name

$\sqrt{(\mathbf{x}-\mu)^T C^{-1} (\mathbf{x}-\mu)}$ is the **Mahalanobis distance**. It is ordinary distance after undoing the map. It counts spreads, like $(x - \mu)/\sigma$, but knows which columns move together.

How large is large? In two dimensions, a ring of radius $r$ and width $dr$ has area $2\pi r\,dr$ and height $e^{-r^2/2}/2\pi$, so it holds the chance $r e^{-r^2/2}\,dr$. Adding up all rings beyond $r$ gives $e^{-r^2/2}$ (its slope is $-re^{-r^2/2}$, as it should be). So:

- a squared distance above 5 has chance $e^{-2.5} = 0.082$, about 1 row in 12
- a squared distance above 20 has chance $e^{-10}$, about 1 row in 22,000

These chances hold if the model is right. For $d$ columns, use `scipy.stats.chi2(d).sf(squared_distance)`: the squared length of $d$ standard normals is called a **chi-squared** variable. The limit must grow with $d$, because $|z|^2$ has the average $d$. Lesson 4.19 (section 3) uses this distance to find unusual rows, and shows what to do when one ellipse does not fit the data.

## 5. The picture

![Two tilted ellipses of equal height, the points (2, 2) and (2, -2), and the vertical line at x = 2](../images/tilted-bell.svg)

Points of equal height have the same $|z|^2$. In the round world of $z$ they form a circle, and lesson 2.25 showed that a matrix turns a circle into an ellipse.

Its axes are the eigenvectors of $C$. Here $[1, 1]$ gives $[1.6, 1.6]$ and $[1, -1]$ gives $[0.4, -0.4]$, so the eigenvalues are 1.6 and 0.4. They are the variances along the two axes.

That gives a third way to our numbers. Both points have the squared length 8. $(2, 2)$ lies fully along the first axis, so its distance is $8/1.6 = 5$. $(2, -2)$ lies along the second: $8/0.4 = 20$. **The same step is short along a wide axis and long along a narrow one.** PCA (lesson 2.26) finds exactly these axes.

## 6. One value tells you about another

You read $x = 2$. The second sensor is broken. What do you expect for $y$?

Our recipe answers at once. $z_1$ is now known to be 2, and $z_2$ is as unknown as before:

$$
y = 0.6 \times 2 + 0.8\,z_2
$$

So $y$ is normal with mean $1.2$ and variance $0.8^2 = 0.64$. No integral was needed. And $-2$ is $3.2/0.8 = 4$ spreads away: the $z_2 = -4$ from before.

The same step for any two columns. Split $y$ into a part that follows $x$ and a rest $r$:

$$
y = \mu_y + b\,(x - \mu_x) + r, \qquad b = \frac{\text{Cov}(x, y)}{\text{Var}(x)}
$$

With this $b$, $\text{Cov}(x, r) = \text{Cov}(x, y) - b\,\text{Var}(x) = 0$. Both are mixes of the same normal noise, and for such a pair covariance 0 means independent, because the ellipse has no tilt and the density splits into a product. So knowing $x$ says nothing about $r$, and

$$
\text{mean of } y = \mu_y + \frac{\text{Cov}(x,y)}{\text{Var}(x)}\,(x - \mu_x), \qquad
\text{variance of } y = \text{Var}(y) - \frac{\text{Cov}(x,y)^2}{\text{Var}(x)}
$$

Two things are worth noticing:

- **The mean is a straight line in $x$.** It is the least squares line of [lesson 2.18](../intermediate/18-least-squares.md).
- **The variance does not depend on which $x$ you saw.** If your real data spreads more at one end, this model cannot say so.

### Many known columns

Let $k$ columns be known and $r$ columns not. Cut $C$ into blocks: $C_{kk}$ of shape $(k, k)$ among the known ones, $C_{rk}$ of shape $(r, k)$ between the two groups, and $C_{rr}$ of shape $(r, r)$. The fraction becomes a matrix:

$$
\text{mean} = \mu_r + \underbrace{C_{rk}C_{kk}^{-1}}_{(r,\,k)}(\mathbf{x}_k - \mu_k), \qquad
\text{covariance} = C_{rr} - C_{rk}C_{kk}^{-1}C_{rk}^T
$$

The argument is the same. This fills in missing sensors. It is also all there is to a **Gaussian process** ([lesson 4.36](../../04-machine-learning/advanced/36-bayesian-models.md), section 6): the "columns" are the values of a curve at different points, and the covariance is chosen by distance.

## 7. Two opinions about one number

One instrument says a temperature is 20, with error variance 4. Another says 23, with error variance 1. Their errors are normal and independent. What do you believe, and how firmly?

If you knew nothing before, the density for the true value $m$ is proportional to the product of the two bells. Add the exponents and collect the powers of $m$:

$$
-\frac{(m-20)^2}{2 \times 4} - \frac{(m-23)^2}{2 \times 1} = -\frac{1}{2}\Big[\underbrace{(0.25 + 1)}_{1.25}\,m^2 - 2\,\underbrace{(20 \times 0.25 + 23 \times 1)}_{28}\,m\Big] + \text{constant}
$$

A bell with mean $\hat m$ and variance $v$ has the exponent $-\frac12\left[\frac1v m^2 - 2\frac{\hat m}{v}m\right] + \text{constant}$. Compare: $1/v = 1.25$, so $v = 0.8$, and $\hat m = 28/1.25 = 22.4$.

One over the variance is called the **precision**. So the rule is: **precisions add, and the mean is weighted by precision.** Exercise 2 of [lesson 2.13](../beginner/13-maximum-likelihood.md) found such a mean as the most likely value. New is the spread: 0.8 is lower than either 4 or 1. Lesson 5.37 (section 5) uses exactly this to take one step of denoising.

The variance would be 0.8 even if the second instrument had said 50. **The formula does not notice that the opinions contradict each other.** So check first. The difference of the two readings has variance $4 + 1 = 5$, so a gap of 3 is $3/2.24 = 1.3$ spreads: fine. A gap of 30 is 13 spreads. Then something is broken, and averaging is the wrong answer.

## 8. Build it, and use it at work

Two functions hold most of the lesson:

```python
def draw(mean, cov, n, rng):
    """n rows from N(mean, cov), shape (n, d)."""
    A = np.linalg.cholesky(cov)                    # A @ A.T == cov, A is lower triangular
    z = rng.standard_normal((n, len(mean)))        # one row of plain noise per draw
    return mean + z @ A.T                          # A @ z for every row


def squared_distance(x, mean, cov):
    """Squared Mahalanobis distance of each row of x (n, d) from the mean -> (n,)."""
    gap = np.atleast_2d(x) - mean
    return np.sum(gap * np.linalg.solve(cov, gap.T).T, axis=1)
```

Rows are examples, so $Az$ becomes `z @ A.T` (lesson 2.4). The distance uses `solve` and not `inv`: we never need $C^{-1}$ itself, only its product with something, and `solve` is faster and more accurate. For the density use `slogdet`, because the determinant of a large matrix easily overflows.

At work, call [`scipy.stats.multivariate_normal(mean, cov).logpdf(x)`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_normal.html) and [`rng.multivariate_normal(mean, cov, size)`](https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.multivariate_normal.html). Three facts from their pages, checked on 24 December 2026:

- SciPy says "Symmetry is not checked; only the lower triangular portion is used". [`np.linalg.cholesky`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.cholesky.html) does not check either. A table with a typing error above the diagonal passes in silence.
- NumPy's sampler uses `method='svd'` unless you ask for `'cholesky'`, which is the fastest of its three. For the same seed the methods give different rows.
- By default NumPy only *warns* when the table is not a covariance. Pass `check_valid='raise'`.

### Which covariance can you afford?

A full $C$ has $d(d+1)/2$ different numbers. For 10 columns that is 55. For 1,000 columns it is 500,500, and you must estimate them all from your rows.

| Choice | Numbers for $d = 1{,}000$ | Take it when | What would change my mind |
|---|---|---|---|
| Diagonal: one variance per column | 1,000 | Few rows, or columns that hardly correlate | Pairs that break a pattern are the point, as in section 1 |
| Full | 500,500 | Many more rows than columns | The smallest eigenvalues change a lot between two halves of the data |
| Full, plus a small number on the diagonal | 500,500 | Rows and columns of similar size | The result depends strongly on that number |
| $k$ PCA directions, plus one noise variance | about $1{,}000k$ | The eigenvalues fall fast | A rare fault lives in the dropped directions |

Judge them by the log-density of rows that were not used for the fit. A full $C$ always wins on the rows that made it.

## 9. The lab, and where it breaks

> Run it yourself: `python code/gaussian_lab.py`

It first checks every sum above, and `log_density` against SciPy. Then come three parts.

**(a) Look at a slice.** Draw 200,000 rows and keep those with $x$ close to 2. Their $y$ should have mean 1.2 and variance 0.64. "Close" is tried with three widths. A narrow slice keeps few rows, so expect a larger standard error. In a wide slice the density falls from 1 to 3, so most of its rows sit below $x = 2$ and pull the mean down. If the wide slice misses 1.2 by many standard errors, that is bias, not a bug: **more rows of the wrong kind make you surely wrong.**

**(b) How long is a random vector?** In $d$ dimensions, $|z|^2$ is a sum of $d$ squares. Each has mean 1 and variance 2 (since $E[z^4] = 3$ and $3 - 1^2 = 2$). For $d = 1{,}000$ that makes $1{,}000 \pm 45$, so the length is $31.6 \pm 0.7$. The density is highest at 0, and yet almost no draw comes near it: there is hardly any room around 0, and a great deal of room at distance 31.6. So compare the printed range with $\sqrt d$, and do not call the peak a typical row.

**(c) Too few rows.** Estimate a covariance of 20 columns whose true eigenvalues are all 1. Look at the smallest and the largest value. With 10 rows, centring leaves a rank of at most 9, so at least 11 eigenvalues are 0. The ellipse is flat, $\det C = 0$, and there is no density at all. With 21 rows the inverse exists, but a tiny eigenvalue makes some harmless rows look enormously far away. How many rows does it take until the values are close to 1? The last column adds 0.1 to the diagonal, which lifts every eigenvalue by 0.1. That repairs the inverse, not the lack of data.

### Four traps

**1. Normal columns need not be normal together.** Let $x$ be standard normal, flip a fair coin $s = \pm 1$, and set $y = sx$. Both columns are perfectly normal. Their covariance is $E[s]\,E[x^2] = 0$. But they are not independent, since $|y| = |x|$, and $x + y$ is exactly 0 half the time, which no bell curve does. So "covariance 0 means independent" needs the *joint* bell curve. Drawing one histogram per column does not prove it. Draw pairs, or test some mixes.

**2. Not every symmetric table is a covariance.** Take three columns with correlations 0.9, $-0.9$ and 0.9:

$$
C = \begin{bmatrix} 1 & 0.9 & -0.9 \\ 0.9 & 1 & 0.9 \\ -0.9 & 0.9 & 1 \end{bmatrix}
$$

The first two move together, the last two move together, and yet the first and the last move apart. The mix $v = [1, -1, 1]$ would have variance $v^TCv = 3 - 1.8 - 1.8 - 1.8 = -2.4$. That is impossible. One eigenvalue is $-0.8$. Such tables appear when each pair is computed from different rows because of missing values. Check the smallest eigenvalue.

**3. Real data has more far points.** The chance of 1 in 22,000 rests on $e^{-r^2/2}$, far out, where you have no data. Sums of money, waiting times and sensor faults reach far more often than that. Use the distance to *rank* rows, and set the limit from observed quantiles.

**4. The far points hide themselves.** One wild row widens the covariance that should catch it. Fit on rows you trust, or use a robust fit such as `sklearn.covariance.MinCovDet`.

How far apart are two bell curves? [Lesson 5.38](../../05-deep-learning-vision-rl/advanced/38-latent-diffusion.md) (section 2) works out that KL.

## Exercises

**1. Condition.** Two columns have mean 0, spread 1 and correlation 0.8. You see $x = 1.5$. What do you expect for $y$, and with which variance? (Answer: mean $0.8 \times 1.5 = 1.2$, variance $1 - 0.64 = 0.36$.)

**2. Fuse.** Combine a reading of 10 with variance 1 and a reading of 16 with variance 2. Then check whether you should have. (Answer: the precisions are 1 and 0.5, so the variance is $1/1.5 = 0.667$ and the mean $(10 + 8)/1.5 = 12$. The gap of 6 has variance 3, so it is $6/1.73 = 3.5$ spreads. That is a warning: look at the instruments before you use the 12.)

**3. Mix.** What are the mean and the spread of $2z_1 - z_2 + 3$? (Answer: mean 3, variance $4 + 1 = 5$, spread 2.236.)

**4. Cholesky by hand.** Find the triangular $A$ for $C = \begin{bmatrix} 4 & 2 \\ 2 & 5 \end{bmatrix}$. The mean is $[1, 3]$ and you see $x_1 = 3$. What do you expect for $x_2$? (Answer: $a = 2$, $b = 2/2 = 1$, $c = \sqrt{5 - 1} = 2$, so the rows are $[2, 0]$ and $[1, 2]$. Seeing 3 means $z_1 = (3 - 1)/2 = 1$. So $x_2 = 3 + 1 + 2z_2$: mean 4, variance 4.)

**5. Harder.** Take two columns with spread 1 and correlation $\rho$. Divide the joint density by the density of $x$. Show that the exponent of what is left is $-\frac12 (y - \rho x)^2/(1 - \rho^2)$. (Answer: the joint exponent is $-\frac12 (x^2 - 2\rho xy + y^2)/(1-\rho^2)$. Write $x^2 - 2\rho xy + y^2 = (y - \rho x)^2 + (1 - \rho^2)x^2$. The second part, divided by $1 - \rho^2$, is $x^2$, which is the exponent of the density of $x$ and cancels. What is left is a bell with mean $\rho x$ and variance $1 - \rho^2$, as in section 6.)

## Check yourself

<details>
<summary>Why is (2, -2) stranger than (2, 2), although both are equally far from the mean?</summary>

Undo the map that made the data. (2, 2) comes from the noise (2, 1), and (2, -2) from (2, -4). Or look at the ellipse: the first lies along the wide axis and the second along the narrow one.
</details>

<details>
<summary>You have a covariance matrix and a source of independent standard normal numbers. How do you draw a row?</summary>

Find A with A times its transpose equal to C, for example the Cholesky factor. Multiply the noise by A and add the mean.
</details>

<details>
<summary>Your covariance comes from 50 rows and 200 columns. What happens when you ask for the density of a new row?</summary>

There is none. The rank is at most 49, so the determinant is 0 and there is no inverse. Use a diagonal covariance, keep fewer directions, or add to the diagonal, and test the choice on held-out rows.
</details>

## Summary

- A bell curve in many dimensions is a matrix applied to round noise: $\mu + Az$, with covariance $AA^T$.
- Every mix of independent normals is normal.
- Its density depends on the Mahalanobis distance, which is ordinary distance after undoing the map. Equal heights form ellipses along the eigenvectors of $C$.
- Knowing one column moves the mean of another along the least squares line, and lowers its variance by an amount that does not depend on the value you saw.
- Multiplying two bells adds their precisions. The formula does not notice when they contradict each other.
- A full covariance needs many more rows than columns.

**Next: [2.29 The Slope of an Average](29-slope-of-an-average.md).** We can now draw random points from any bell curve. Sometimes the knob we want to turn is inside the random draw itself. How do you find a slope through a dice roll?

## Further reading

- Deisenroth, Faisal and Ong, [*Mathematics for Machine Learning*](https://mml-book.com) (2020). The PDF is free. The chapter on probability and distributions covers the same ground with more proofs.
- [SciPy: `multivariate_normal`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.multivariate_normal.html). Read the notes on singular covariances before you pass `allow_singular=True`.
