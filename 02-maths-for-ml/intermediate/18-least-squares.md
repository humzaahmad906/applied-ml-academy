# 2.18 Least Squares: The Best Wrong Answer

Real measurements never lie exactly on a line. So we cannot ask for weights that hit every target. We ask for the weights that miss by the least. This lesson finds them with one idea from school: the shortest way to a flat surface is straight down.

By the end you will be able to:

- derive the equations for the best weights from the word "perpendicular"
- fit a line by hand
- say when the best weights are unique
- explain why good libraries do not solve those equations directly
- see how one bad point can pull a line and hide

**You need:** projection from [lesson 2.2](../beginner/02-dot-products.md), and span, rank and the condition number from [lesson 2.17](17-rank.md). **Time:** about 2 hours with the lab.

The code is [`code/least_squares_lab.py`](../code/least_squares_lab.py). This lesson has sums you can check by hand. It shows no measured results, so that you read your own.

## 1. Three points and no line

We have three measurements: at $x = 0, 1, 2$ we saw $y = 1, 2, 4$. We want a line $y = a + bx$.

Two points fix a line, so the simple method is to use two and drop the third. There are three ways to do it:

| Points used | Line | At the dropped point | Miss |
|---|---|---|---|
| first and second | $y = 1 + x$ | says 3, saw 4 | 1 |
| first and third | $y = 1 + 1.5x$ | says 2.5, saw 2 | $-0.5$ |
| second and third | $y = 2x$ | says 0, saw 1 | 1 |

Three choices, three different lines. With 1,000 points there would be 499,500 pairs to choose from, and each one throws away nearly all of the data.

Write the problem as a matrix. One row per point, a column of ones for $a$ and a column for $x$:

$$
X = \begin{pmatrix}1&0\\ 1&1\\ 1&2 \end{pmatrix}, \quad
w = \begin{pmatrix}a\\ b \end{pmatrix}, \quad
y = \begin{pmatrix}1\\ 2\\ 4 \end{pmatrix}
$$

$Xw = y$ has no solution. In the words of lesson 2.17, $y$ is not in the span of the columns of $X$.

## 2. What does "miss by the least" mean?

For any weights $w$, the **leftover** is what we saw minus what we predicted:

$$
r = y - Xw
$$

It is also called the **residual**. It has one number per point.

**Adding the leftovers fails.** The flat line $y = 7/3$ has leftovers $-4/3$, $-1/3$ and $5/3$. They add up to 0, which looks perfect, and the line is clearly poor. Misses above and below cancel.

**Squaring them first** stops that. The score is

$$
|r|^2 = r_1^2 + r_2^2 + \dots + r_n^2
$$

and the method is called **least squares**. Why squares and not, say, absolute values? Three reasons:

- The sum of squares is a squared *length*. So we can use geometry, and the answer comes from solving plain linear equations.
- Two misses of 1 cost 2, and one miss of 2 costs 4. So the method prefers many small misses to one big one. Section 10 shows when that is a weakness.
- It is the right choice if the noise follows a bell curve. [Lesson 2.13](../beginner/13-maximum-likelihood.md) proves that, and shows which noise leads to absolute values.

## 3. The picture: straight down to a plane

Forget the drawing with three points and a line. Draw a different space, where each *measurement* is an axis. We have three measurements, so $y = (1, 2, 4)$ is a single arrow in 3D.

Now, which predictions can a line make? $Xw$ is $a$ times the first column plus $b$ times the second:

$$
Xw = a\begin{pmatrix}1\\ 1\\ 1 \end{pmatrix} + b\begin{pmatrix}0\\ 1\\ 2 \end{pmatrix}
$$

As $a$ and $b$ take all values, this covers the span of two independent columns, which is a flat plane through zero. **Every possible line is one point in this plane.** The target $y$ floats outside it. The best line is the point of the plane closest to $y$.

![The target above a plane, and the best prediction straight below it](../images/06-projection.svg)

Think of standing in a room: the closest point of the floor is straight below you, at a right angle to the floor.

### Proof

Let $w$ be weights whose leftover $r = y - Xw$ is perpendicular to every arrow in the plane. Take any other weights $w'$. Their leftover is

$$
y - Xw' = (y - Xw) + X(w - w') = r + X(w - w')
$$

The second part, $X(w - w')$, is an arrow *in* the plane, so it is perpendicular to $r$. The two parts make a right angle, and Pythagoras gives

$$
|y - Xw'|^2 = |r|^2 + |X(w - w')|^2 \ge |r|^2
$$

So no other weights can do better. We used no calculus. The equation also says how much worse the others are: exactly the squared distance between the two predictions.

Is there only one answer? A tie needs $X(w - w') = 0$, so $w - w'$ must be in the null space of $X$. **If the columns are independent, the best weights are unique. If not, there are many best weights, and all of them give the same predictions.**

## 4. From "perpendicular" to equations

An arrow is perpendicular to the whole plane if it is perpendicular to each column that spans it. Perpendicular means a dot product of zero. So for each column $x_j$ of $X$:

$$
x_j \cdot (y - Xw) = 0
$$

The columns of $X$ are the rows of $X^T$, so all these conditions fit in one line:

$$
X^T(y - Xw) = 0
$$

Multiply out and move one part across:

$$
X^TX\,w = X^Ty
$$

These are the **normal equations**. "Normal" is an old word for perpendicular. If you forget them, start from the right angle.

Look at the sizes. $X$ may have a million rows, but with $k$ columns $X^TX$ is only $k \times k$. The number of equations is the number of weights.

**With one column,** they become $(x \cdot x)\,w = x \cdot y$, so $w = (x \cdot y)/(x \cdot x)$. That is the projection onto a line from lesson 2.2.

**When can we solve them?** We need $X^TX$ to have independent columns. Suppose $X^TXv = 0$. Multiply by $v^T$ from the left:

$$
0 = v^TX^TXv = (Xv) \cdot (Xv) = |Xv|^2
$$

A length of zero means $Xv = 0$. If the columns of $X$ are independent, then $v = 0$. So $X^TX$ can be solved exactly when the columns of $X$ are independent, the same condition as before.

## 5. Work it out by hand

Each entry of $X^TX$ is a dot product of two columns, $[1, 1, 1]$ and $[0, 1, 2]$:

$$
X^TX = \begin{pmatrix}3&3\\ 3&5 \end{pmatrix}, \quad
X^Ty = \begin{pmatrix}1+2+4\\ 0+2+8 \end{pmatrix} = \begin{pmatrix}7\\ 10 \end{pmatrix}
$$

So $3a + 3b = 7$ and $3a + 5b = 10$. Subtract the first from the second: $2b = 3$, so $b = 3/2$. Then $3a = 7 - 9/2 = 5/2$, so $a = 5/6$. The best line is

$$
y = \tfrac{5}{6} + \tfrac{3}{2}x
$$

| $x$ | Saw | Predicted | Leftover |
|---|---|---|---|
| 0 | 1 | 5/6 | 1/6 |
| 1 | 2 | 7/3 | $-1/3$ |
| 2 | 4 | 23/6 | 1/6 |

**Check the right angles.** With the column of ones: $1/6 - 1/3 + 1/6 = 0$. With the $x$ column: $0 - 1/3 + 2/6 = 0$. Both hold.

The first check has a meaning. A column of ones forces the leftovers to add up to zero.

**Check the score.** The sum of squares is $1/36 + 4/36 + 1/36 = 1/6$. The three lines from section 1 scored 1, 1/4 and 1. For the middle one, $y = 1 + 1.5x$, the proof tells us the difference in advance. Its predictions are $1/6$ higher at every point, so it should be worse by $3 \times 1/36 = 1/12$. And $1/6 + 1/12 = 1/4$.

## 6. Build it

The normal equations need one line:

```python
def fit_normal(X, y):
    return np.linalg.solve(X.T @ X, X.T @ y)
```

Do not compute the inverse of $X^TX$. It costs more work and more rounding.

The script checks the hand example. When you fit anything yourself, keep one check: compute `X.T @ (y - X @ w)`. The entries should be tiny compared with those of `X.T @ y`. This works for any data, even when you do not know the right answer.

## 7. Why libraries do it differently

On a computer, the normal equations can throw away information before the solving starts.

Take two columns that are nearly the same, with a small number $e$:

$$
X = \begin{pmatrix}1&1\\ e&0\\ 0&e \end{pmatrix}, \quad
X^TX = \begin{pmatrix}1 + e^2&1\\ 1&1 + e^2 \end{pmatrix}
$$

Let $e = 10^{-8}$. The computer has no trouble storing $X$. The columns are different, and the rank is 2. But $e^2 = 10^{-16}$, and next to 1 a 64-bit number can only take steps of about $2.2 \times 10^{-16}$. So $1 + e^2$ is rounded to 1. The computer now holds

$$
\begin{pmatrix}1&1\\ 1&1 \end{pmatrix}
$$

which has rank 1. The two columns have become equal, and no solver can get the lost part back.

The condition number shows how general this is. Look at how this $X$ stretches two directions:

- $[1, 1]$ goes to $[2, e, e]$. The squared length goes from 2 to $4 + 2e^2$, so the squared stretch is $2 + e^2$.
- $[1, -1]$ goes to $[0, e, -e]$. The squared length goes from 2 to $2e^2$, so the squared stretch is $e^2$.

Now send the same directions through $X^TX$. You get $(2 + e^2)[1, 1]$ and $e^2[1, -1]$. The stretches of $X^TX$ are the *squares* of those of $X$. That is true for every matrix (lesson 2.25 shows why), so

$$
\kappa(X^TX) = \kappa(X)^2
$$

Use the rule of thumb from lesson 2.17: a condition number of $10^k$ can cost $k$ of your 16 digits. If $\kappa(X) = 10^6$, a method that works on $X$ may lose about 6 digits. One that works on $X^TX$ may lose about 12.

### QR: get the right angles first

There is a way to use the right angles without building $X^TX$. Replace the columns of $X$ by columns that span the same plane, but are perpendicular to each other and have length 1. Put them in $Q$. This is called **QR**, and the recipe is **Gram-Schmidt**: take the columns in order, and subtract from each one its projection on those already done.

For our example:

- The first column has length $\sqrt{3}$, so $q_1 = [1, 1, 1]/\sqrt{3}$.
- The second column, $[0, 1, 2]$, has the projection $[1, 1, 1]$ on $q_1$. What remains is $[-1, 0, 1]$, with length $\sqrt{2}$. So $q_2 = [-1, 0, 1]/\sqrt{2}$.

Keep the lengths and projections in a small triangle $R$, and we have $X = QR$:

$$
R = \begin{pmatrix}\sqrt{3}&\sqrt{3}\\ 0&\sqrt{2} \end{pmatrix}
$$

Because the columns of $Q$ are perpendicular with length 1, $Q^TQ$ is the identity matrix. Put $X = QR$ in the normal equations:

$$
R^TQ^TQRw = R^TQ^Ty \quad\Rightarrow\quad R^TRw = R^TQ^Ty \quad\Rightarrow\quad Rw = Q^Ty
$$

In the last step we removed $R^T$ from both sides. That is allowed when the columns of $X$ are independent, because then $R$ has no zero on its diagonal.

$R$ is a triangle, so we solve from the bottom. $Q^Ty = [7/\sqrt{3},\ 3/\sqrt{2}]$. The last row says $\sqrt{2}\,b = 3/\sqrt{2}$, so $b = 3/2$. The first row says $\sqrt{3}\,a + \sqrt{3}\,b = 7/\sqrt{3}$, so $a = 7/3 - 3/2 = 5/6$. The same line, and nothing was squared on the way.

Look at $[-1, 0, 1]$ again. It is $x$ minus its average. Making a column perpendicular to the ones is the same as **centring** it.

The script has both steps, `gram_schmidt` and `fit_qr`. Libraries build $Q$ in a more careful way, because on hard cases the columns from Gram-Schmidt slowly stop being perpendicular.

### SVD: when the columns are dependent

If the columns are dependent, $R$ gets a zero on its diagonal and QR in this form stops too. The **SVD**, which you build in lesson 2.25, separates the directions that $X$ squeezes to zero from the others. A solver can then leave them alone, and return the shortest vector among all best weights.

For example, add a third column to our $X$ that is the sum of the first two. All best weights are $[5/6, 3/2, 0] + t[1, 1, -1]$. The squared length is $(5/6 + t)^2 + (3/2 + t)^2 + t^2$. It is smallest when the weights are perpendicular to the null direction $[1, 1, -1]$: $5/6 + t + 3/2 + t + t = 0$, so $t = -7/9$. That gives $[1/18, 13/18, 7/9]$. The predictions are still $5/6$, $7/3$ and $23/6$.

Being the shortest is a rule for choosing. It does not make these weights the "true" ones.

## 8. At work

```python
w, _, rank, singular_values = np.linalg.lstsq(X, y)
```

[`np.linalg.lstsq`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.lstsq.html) takes $X$ itself, not $X^TX$. It treats very small singular values as zero, and returns the shortest answer if there are several. It also hands you the rank. **Look at it.** If it is below the number of columns, some of your weights are not decided by the data. (Page checked 23 December 2026.)

| Method | Use it when |
|---|---|
| `np.linalg.lstsq` | Almost always. It is the safe default |
| scikit-learn `LinearRegression` | You want the same fit inside a model pipeline. For ordinary tables it calls SciPy's `lstsq` ([guide](https://scikit-learn.org/stable/modules/linear_model.html), checked 23 December 2026) |
| `np.linalg.qr`, then a triangle solve | You have many targets that arrive over time, with the same $X$ |
| Normal equations | There are very many rows, few columns, and a small condition number |

The last row is a real use. $X^TX$ and $X^Ty$ are sums over the rows, so you can add them up piece by piece without ever holding the whole table. With 20 columns you keep $400 + 20$ numbers, for any number of rows. Scale the columns first, and check the condition number.

Lesson 4.4 (Linear regression) uses this fit as a model: how to read its weights and how to test it on new data.

## 9. The lab: when does squaring hurt?

> Run it yourself: `python code/least_squares_lab.py`

We need a problem that gets harder in small steps. Powers of $x$ are perfect for that. Take 50 values of $x$ between 0 and 1, and use the columns $1, x, x^2, \dots$ up to some power. On that range $x^9$ and $x^{10}$ look nearly the same, so the condition number grows with every power.

**The test is honest because we know the answer.** We choose random weights, compute $y = Xw$ from them without noise, and ask each method to find them again. So every error comes from the arithmetic. We do this for 20 random weight vectors per power, with a fixed seed. The table shows the middle relative error, with the smallest and the largest next to it.

Two methods are compared: the normal equations and `lstsq`. Read it like this:

- **Start with the two condition numbers.** The second should be about the square of the first. When the second passes about $10^{16}$, it stops following. From there even the computed condition number is mostly rounding.
- **Low powers.** If the ranges of the two methods overlap here, the normal equations cost you nothing on an easy problem.
- **High powers.** Look for the first power where the ranges separate. Compare each error with $10^{-16}$ times the condition number that belongs to the method. If the normal equations follow the squared one, you are seeing the loss from section 7.
- **An error near 1** means that the weights are as wrong as if you had answered zero.
- **If `lstsq` is not better anywhere,** first check that the condition numbers really grow.

Then the script does it all again with $x$ between $-1$ and 1. Compare the condition numbers for the same power. If they are much lower, you have learned a cheap habit: centre and scale your columns before you reach for a cleverer solver.

One warning. This lab measures how well the *weights* come back. Poor weights can still give good predictions, for the reason in lesson 2.17: a nearly null direction hardly changes them.

## 10. Where it breaks

### One bad point can pull the line and hide

Suppose the last measurement was typed wrong, 10 instead of 4. Then $X^Ty = [13, 22]$. Subtracting gives $2b = 9$, so $b = 9/2$, and $3a = 13 - 27/2$, so $a = -1/6$. One typing mistake has tripled the slope.

Now find the bad point by looking for the largest miss:

| $x$ | Saw | Predicted | Leftover |
|---|---|---|---|
| 0 | 1 | $-1/6$ | 7/6 |
| 1 | 2 | 13/3 | $-7/3$ |
| 2 | 10 | 53/6 | 7/6 |

The largest miss is at the *good* point in the middle. The bad one pulled the line towards itself, so its own leftover looks ordinary. Points at the ends of the range pull hardest. This pull is called **leverage**.

So do not hunt for errors only in the leftovers. Plot the data, or leave out one point at a time and see how far the weights move.

### Dependent columns

`fit_normal` may stop with an error, or, worse, rounding may hide the problem and it returns huge weights without a word. `lstsq` returns the shortest answer and a low rank. In both cases, go back to lesson 2.17 and fix the columns.

### A perfect fit proves nothing

Add a column $x^2$ to our three points. Now there are three independent columns for three measurements, so the plane has become the whole space. *Every* target can be hit. Here the curve is $y = 1 + x/2 + x^2/2$, which gives exactly 1, 2 and 4.

A leftover of zero looks like success. But it would be zero for any three values of $y$, even random ones, so it says nothing about the data. At $x = 3$ the curve predicts 7 and the line predicts $5/6 + 9/2 = 16/3$, about 5.33. These three points cannot tell you which is nearer the truth. Only new points can. See lesson 4.3 (Splits and leakage).

### Only the misses in y count

Least squares measures misses up and down, and treats $x$ as exact. If you swap the roles and predict $x$ from $y$, you get a different line. For our points, the fit of $x$ on $y$ has slope $9/14$. Turned round, that is $14/9 \approx 1.56$, not 1.5.

## Exercises

**1. By hand.** Fit a line to $(0, 0)$, $(1, 1)$, $(2, 1)$, $(3, 4)$. Check both right angles. (Answer: $X^TX$ has rows $[4, 6]$ and $[6, 14]$, and $X^Ty = [6, 15]$. So $a = -0.3$ and $b = 1.2$. The leftovers are $0.3, 0.1, -1.1, 0.7$. They add up to 0, and so do $0.1 - 2.2 + 2.1$.)

**2. From the right angle.** Close the lesson. Derive the best weights for a matrix with a single column of ones. What have you found? (Answer: the leftover must be perpendicular to the ones, so $\sum (y_i - w) = 0$ and $w$ is the average of $y$. The average is the constant with the smallest sum of squared misses.)

**3. Remove the ones.** Fit $y = bx$ to the three points of this lesson. Do the leftovers still add up to zero? (Answer: $b = (x \cdot y)/(x \cdot x) = 10/5 = 2$. The leftovers are $1, 0, 0$. They are perpendicular to $x$, but they add up to 1. Only a column of ones, or columns that can build it, forces the sum to zero.)

**4. A different mistake.** Change the *middle* value from 2 to 5, and keep the others at 1 and 4. What happens to the slope, and why? (Answer: $X^Ty = [10, 13]$, so $b = 3/2$ as before and $a = 11/6$. The slope depends on $y$ through $[-1, 0, 1]$, the centred $x$, and the middle entry is 0. That point can lift the line but cannot tilt it.)

**5. With code.** Write a function that reads $X$ and $y$ in blocks of 1,000 rows and returns the same weights as `fit_normal`, keeping only $X^TX$ and $X^Ty$ in memory. Test it against `lstsq` on made-up data with known weights.

## Check yourself

<details>
<summary>Why must the leftover be perpendicular to every column?</summary>

If it had a part along some column, you could change that column's weight a little and remove that part. The leftover would get shorter, so the weights were not the best.
</details>

<details>
<summary>The columns are dependent. Are the best predictions still unique?</summary>

Yes. There is one closest point in the span. Only the weights that lead to it are not unique.
</details>

<details>
<summary>Someone shows you a fit with no leftover at all. What do you ask?</summary>

How many weights and how many points? With as many independent columns as points, any target can be hit. Then ask for the result on points that were not used in the fit.
</details>

## Summary

- When no weights hit every target, take those with the smallest sum of squared misses.
- All possible predictions form the span of the columns. The best one is straight below the target, so the leftover is perpendicular to every column.
- That one sentence is the normal equations: $X^TXw = X^Ty$.
- The best predictions are always unique. The best weights are unique only if the columns are independent.
- Building $X^TX$ squares the condition number. Use `lstsq`, and look at the rank it returns.
- One bad point can pull the line and keep a small leftover. A perfect fit may only mean too many columns.

**Next: [2.19 Eigenvalues: What Happens If You Repeat It](19-eigenvalues.md).** So far we used a matrix once. Now we apply the same one again and again, and ask what grows, what fades and what stays.

## Further reading

- Gilbert Strang, [Linear Algebra, 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), MIT OpenCourseWare. Free lectures.
- Nick Higham, [Seven Sins of Numerical Linear Algebra](https://nhigham.com/2022/10/11/seven-sins-of-numerical-linear-algebra/). Number 2 is forming $X^TX$, with an example like the one in section 7.
