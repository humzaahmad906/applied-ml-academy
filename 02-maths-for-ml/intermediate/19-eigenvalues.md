# 2.19 Eigenvalues: What Happens If You Repeat It

Send a number through the same step 50 times. If the step multiplies it by 0.9, almost nothing is left. If the step multiplies it by 1.1, it becomes more than 100 times larger. A matrix also changes the size of what passes through it, but a matrix has many numbers in it. Which of them decides whether a signal dies or explodes?

None of them does alone. The answer is hidden in a few special directions.

By the end you will be able to:

- find the eigenvalues and eigenvectors of a 2 x 2 matrix by hand
- predict whether a repeated map grows, shrinks or settles
- write power iteration, and say how many steps it needs
- recognise the matrices for which this story fails

**You need:** matrices as maps and the determinant ([lesson 2.3](../beginner/03-matrices-as-maps.md), with its optional section 7), independent vectors ([lesson 2.17](17-rank.md)), and the dot product ([lesson 2.2](../beginner/02-dot-products.md)). **Time:** about 2 hours.

The code is in [`code/eigen_lab.py`](../code/eigen_lab.py). It needs only NumPy.

## 1. The problem

Start with single numbers, where everything is clear:

$$
0.9^{50} = 0.00515 \qquad\qquad 1.1^{50} = 117.39
$$

Now use a matrix, with two numbers in and two numbers out:

$$
W = \begin{bmatrix} 0.8 & 0.3 \\ 0.3 & 0.8 \end{bmatrix}
$$

We start with $[1, 0]$ and apply $W$ 50 times. Does the signal grow or shrink? Here are two reasonable guesses:

- **Look at the entries.** Every entry is below 1, so the signal should shrink.
- **Look at the determinant.** It is $0.8 \times 0.8 - 0.3 \times 0.3 = 0.55$. The map shrinks areas to about half, so the signal should shrink.

Both guesses are wrong. After 50 steps, each of the two numbers is about 58.7.

To see why, feed $W$ two well-chosen vectors:

$$
W\begin{bmatrix}1\\1\end{bmatrix} = \begin{bmatrix}1.1\\1.1\end{bmatrix}
\qquad
W\begin{bmatrix}1\\-1\end{bmatrix} = \begin{bmatrix}0.5\\-0.5\end{bmatrix}
$$

Along $[1,1]$, this matrix is just the number 1.1. Along $[1,-1]$, it is just the number 0.5. The first direction explodes, the second dies. The determinant could not tell us, because it only sees the product: $1.1 \times 0.5 = 0.55$.

Such factors exist, then. We need a way to find them.

## 2. Directions that stay on their line

A matrix usually turns a vector: what comes out points somewhere else. A few directions are different. They come out on the same line through zero, only longer, shorter or flipped.

A nonzero vector $v$ is an **eigenvector** of the square matrix $A$ if

$$
Av = \lambda v
$$

for some number $\lambda$ (the Greek letter lambda). That number is the **eigenvalue** of $v$. It is the factor by which $A$ stretches this direction. ("Eigen" is German for "own": these are the matrix's own directions.)

We will use this example for the rest of the lesson:

$$
A = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
$$

![Three arrows before and after the map. The arrows on the lines of [1,1] and [1,-1] stay on their line. The arrow [1,0] turns.](../images/same-line.svg)

The arrow $[1,0]$ lands on $[2,1]$. It turned, so it is not an eigenvector. The arrow $[1,1]$ lands on $[3,3]$. It stayed on its line, so it is an eigenvector with eigenvalue 3. The arrow $[1,-1]$ does not move at all: its eigenvalue is 1.

Three points:

- **The length of $v$ does not matter.** If $v$ works, so does $5v$, because $A(5v) = 5Av = 5\lambda v = \lambda(5v)$. An eigenvector is really a direction. Libraries return the version with length 1.
- **Zero is not allowed as a vector.** $A \cdot 0 = \lambda \cdot 0$ is true for every $\lambda$, so it tells us nothing.
- **Zero is allowed as an eigenvalue.** It means that $A$ crushes that direction to nothing. That direction is in the null space from lesson 2.17.

Under repetition, a direction grows if $|\lambda|$ is above 1 and shrinks if it is below 1. If $\lambda$ is negative, it also flips at every step.

## 3. Finding them by hand

We have one equation, $Av = \lambda v$, and two unknowns: the number and the vector. The trick is to find the number first.

Bring everything to one side. Write $\lambda v$ as $\lambda I v$, where $I$ is the identity matrix, so that we subtract a matrix from a matrix:

$$
(A - \lambda I)\,v = 0
$$

So the matrix $A - \lambda I$ sends the nonzero vector $v$ to zero. It also sends zero to zero. Two different inputs give the same output, so the map cannot be undone. In lesson 2.3 we saw what that means for a square matrix: its determinant is zero.

$$
\det(A - \lambda I) = 0
$$

**Step 1: the eigenvalues.** For our example:

$$
\det\begin{bmatrix} 2-\lambda & 1 \\ 1 & 2-\lambda \end{bmatrix}
= (2-\lambda)^2 - 1 = \lambda^2 - 4\lambda + 3 = (\lambda - 3)(\lambda - 1)
$$

It is zero for $\lambda = 3$ and for $\lambda = 1$.

**Step 2: the eigenvectors.** Put each value back.

For $\lambda = 3$, the matrix $A - 3I$ is $\begin{bmatrix}-1 & 1\\ 1 & -1\end{bmatrix}$. We need $-v_1 + v_2 = 0$, so the two entries are equal: $[1, 1]$.

For $\lambda = 1$, the matrix $A - I$ is $\begin{bmatrix}1 & 1\\ 1 & 1\end{bmatrix}$. We need $v_1 + v_2 = 0$: $[1, -1]$.

In both cases the two rows say the same thing, because we chose $\lambda$ so that the matrix loses a rank. If your rows disagree, your eigenvalue is wrong.

### A free check

For a general 2 x 2 matrix with rows $[a, b]$ and $[c, d]$, the same determinant is

$$
(a-\lambda)(d-\lambda) - bc = \lambda^2 - (a+d)\lambda + (ad - bc)
$$

If the two solutions are $\lambda_1$ and $\lambda_2$, this must equal $(\lambda-\lambda_1)(\lambda-\lambda_2) = \lambda^2 - (\lambda_1+\lambda_2)\lambda + \lambda_1\lambda_2$. Compare the two:

- the eigenvalues **add up** to $a + d$, the sum of the diagonal, called the **trace**
- the eigenvalues **multiply** to the determinant

For our example: $3 + 1 = 4 = 2 + 2$, and $3 \times 1 = 3 = 4 - 1$. Both facts hold for larger square matrices too, if you count repeated and complex eigenvalues.

## 4. Why this answers the question

Eigenvectors make repetition easy, because applying $A$ again just multiplies by $\lambda$ again:

$$
A^k v = \lambda^k v
$$

What about a vector that is not an eigenvector? Split it into pieces that are. Take $x = [1, 0]$:

$$
\begin{bmatrix}1\\0\end{bmatrix} = \tfrac12\begin{bmatrix}1\\1\end{bmatrix} + \tfrac12\begin{bmatrix}1\\-1\end{bmatrix}
$$

A matrix keeps sums and scaling (lesson 2.3), so each piece travels alone:

$$
A^k x = \tfrac12 \cdot 3^k \begin{bmatrix}1\\1\end{bmatrix} + \tfrac12 \cdot 1^k \begin{bmatrix}1\\-1\end{bmatrix}
$$

Check it against plain multiplication. Starting from $[1,0]$, three steps give

$$
[2,1] \;\to\; [5,4] \;\to\; [14,13]
$$

The formula for $k = 3$ gives $\tfrac12 \cdot 27\,[1,1] + \tfrac12[1,-1] = [13.5 + 0.5,\ 13.5 - 0.5] = [14, 13]$.

The same split explains the opening. For $W$, the start $[1,0]$ also splits into half of $[1,1]$ and half of $[1,-1]$. After 50 steps the first half is $0.5 \times 1.1^{50} = 58.7$ and the second is below $10^{-15}$. Only the growing part is left.

**The rule.** If every eigenvalue has size below 1, every start dies out. If one has size above 1, every start that contains some of that direction explodes. In the long run, the largest $|\lambda|$ decides. It is called the **spectral radius**.

This works whenever there are enough independent eigenvectors to build every vector. Put the eigenvectors in the columns of $V$ and the eigenvalues on the diagonal of $\Lambda$. The equations $Av_i = \lambda_i v_i$ side by side read $AV = V\Lambda$, so

$$
A = V \Lambda V^{-1} \qquad\text{and}\qquad A^k = V \Lambda^k V^{-1}
$$

This is called **diagonalising** a matrix.

## 5. Symmetric matrices are the good case

Our example had a bonus: its two eigenvectors are perpendicular, since $[1,1]\cdot[1,-1] = 0$. That happens because $A$ is **symmetric**: it is equal to its own transpose, $A = A^T$.

**Claim.** If $A$ is symmetric, two eigenvectors with different eigenvalues are perpendicular.

**Proof.** Let $Av_1 = \lambda_1 v_1$ and $Av_2 = \lambda_2 v_2$. Look at the single number $v_1^T A v_2$ and work it out in two ways.

Let $A$ act on the right: $v_1^T (A v_2) = \lambda_2\, v_1^T v_2$.

Let $A$ act on the left. Since $A = A^T$, we have $v_1^T A = (A^T v_1)^T = (A v_1)^T = \lambda_1 v_1^T$. So the same number is $\lambda_1\, v_1^T v_2$.

Subtract one from the other:

$$
(\lambda_1 - \lambda_2)\; v_1^T v_2 = 0
$$

The eigenvalues are different, so the first factor is not zero. So the dot product must be.

Real symmetric matrices also have only real eigenvalues. In the 2 x 2 case, with $b = c$, the quantity under the square root in the solution formula is

$$
(a+d)^2 - 4(ad - b^2) = (a-d)^2 + 4b^2
$$

This sum of squares is never negative.

The full statement is the **spectral theorem**: every real symmetric $n \times n$ matrix has $n$ perpendicular eigenvectors of length 1, even when some eigenvalues are equal. We use the parts we did not prove.

Perpendicular eigenvectors make splitting easy. The amount of $v_i$ in $x$ is just the dot product $v_i \cdot x$, the projection from lesson 2.2.

Symmetric matrices are common. $X^TX$ is symmetric for any table $X$, and so is the covariance matrix ([lesson 2.26](../advanced/26-pca.md)).

## 6. Power iteration

For a 2 x 2 matrix we solved a quadratic. For a 1000 x 1000 matrix, the determinant gives a polynomial of degree 1000. Nobody solves that. Section 4 already contains a better idea: **repetition finds the answer by itself**. The strongest direction outgrows the others, so keep multiplying and see where the vector points.

In our example the vectors were $[2,1]$, $[5,4]$, $[14,13]$. The second entry divided by the first is 0.5, then 0.8, then 0.929. It moves towards 1, which is the direction $[1,1]$.

The numbers grow like $3^k$ and would overflow in the end. We only want the direction, so we scale the vector back to length 1 after every step.

### Reading off the eigenvalue

Suppose $v$ has length 1 and is close to an eigenvector. What is the best guess for $\lambda$? We want $\lambda v$ as close as possible to $Av$. That is the projection of $Av$ on $v$ (lesson 2.2), and for a unit vector its size is

$$
\lambda \approx v^T A v
$$

This is the **Rayleigh quotient**. Try it at step 1, where the direction is $[2,1]/\sqrt5$. We know $A[2,1] = [5,4]$, so the estimate is $(2 \times 5 + 1 \times 4)/5 = 2.8$. At step 2 it is $(5 \times 14 + 4 \times 13)/41 = 2.976$. The true value is 3.

### When to stop

Stopping when the vector no longer moves is a trap: with a negative eigenvalue the vector flips sign at every step, even when the direction is perfect. Check the definition instead. How far is $Av$ from $\lambda v$?

$$
r = Av - \lambda v
$$

For a symmetric matrix this leftover comes with a guarantee: **some true eigenvalue is within $|r|$ of your $\lambda$.** To see it, write $v = \sum c_i v_i$ with perpendicular unit eigenvectors. Then $r = \sum (\lambda_i - \lambda) c_i v_i$, and by Pythagoras

$$
|r|^2 = \sum_i (\lambda_i - \lambda)^2 c_i^2 \;\ge\; \min_i (\lambda_i - \lambda)^2 \sum_i c_i^2 = \min_i (\lambda_i - \lambda)^2
$$

because the $c_i^2$ add up to 1. At step 1 the leftover is $[5 - 5.6,\ 4 - 2.8]/\sqrt5 = [-0.6, 1.2]/\sqrt5$, with length 0.6. The true value 3 is 0.2 away from 2.8, safely inside.

The guarantee says *some* eigenvalue, not the largest one. Section 9 shows how that goes wrong.

### How many steps?

After $k$ steps, the ratio between the second part and the first part has been multiplied by

$$
\left|\frac{\lambda_2}{\lambda_1}\right|^k
$$

In our example that is $(1/3)^k$, which is fast. To make the unwanted part 1000 times smaller, solve $(\lambda_2/\lambda_1)^k = 1/1000$:

$$
k = \frac{\ln 1000}{\ln(\lambda_1/\lambda_2)}
$$

| $\lambda_2 / \lambda_1$ | Steps for a factor of 1000 |
|---|---|
| 1/3 | 7 |
| 0.5 | 10 |
| 0.9 | 66 |
| 0.99 | 688 |

Only the gap between the two largest eigenvalues matters, not the size of the matrix.

### Getting the second one

Subtract what you found. If $v_1$ has length 1 and $A$ is symmetric, let

$$
B = A - \lambda_1 v_1 v_1^T
$$

The matrix $v_1 v_1^T$ is a column times a row. Test $B$ on both eigenvectors:

- $Bv_1 = \lambda_1 v_1 - \lambda_1 v_1 (v_1^T v_1) = 0$. The first direction is gone.
- $Bv_2 = \lambda_2 v_2 - \lambda_1 v_1 (v_1^T v_2) = \lambda_2 v_2$. The second is untouched, because the two are perpendicular.

So the largest eigenvalue of $B$ is the second one of $A$. By hand:

$$
B = \begin{bmatrix}2&1\\1&2\end{bmatrix} - \frac{3}{2}\begin{bmatrix}1&1\\1&1\end{bmatrix} = \begin{bmatrix}0.5&-0.5\\-0.5&0.5\end{bmatrix}
$$

and $B[1,-1] = [1,-1]$, eigenvalue 1, as expected. This is called **deflation**. Errors pass from round to round, so use it for a few directions only.

## 7. Build it

```python
def power_iteration(A, start, tol=1e-10, max_steps=10_000):
    """Return (value, unit vector, steps). A must be symmetric."""
    A, v = checked(A, start)          # floats, and v scaled to length 1
    for step in range(max_steps + 1):
        moved = A @ v
        value = v @ moved
        leftover = np.linalg.norm(moved - value * v)
        if leftover <= tol * max(1.0, abs(value)):
            return value, v, step
        v = moved / np.linalg.norm(moved)
    raise RuntimeError(f"no answer after {max_steps} steps, leftover {leftover:.2e}")
```

Two details matter:

- **The tolerance scales with the eigenvalue.** A leftover of 0.001 is small if $\lambda$ is a million, and large if it is 0.01. The `max(1.0, ...)` keeps the test possible when $\lambda$ is zero. If all the numbers in your matrix are tiny, rescale it first.
- **It raises an error when it does not settle.** A function that returns its last guess would hide exactly the cases in section 9.

The script also has `top_two`, which adds the deflation step. It checks the hand examples and compares with `np.linalg.eigh`. When you compare eigenvectors, remember that $v$ and $-v$ are both correct. Compare the size of their dot product with 1, not the entries.

## 8. The lab: predict the steps first

The step formula is a claim, so test it. We build matrices whose eigenvalues we choose. Take random perpendicular directions as the columns of $Q$ (`np.linalg.qr` makes them from random numbers) and compute $Q\Lambda Q^T$. By construction, the columns of $Q$ are its eigenvectors.

**What is compared.** The predicted number of steps for a factor of 1000, against a count. The largest eigenvalue is 1, and the second is 0.5, 0.9 or 0.99. The matrices are 6 x 6, and there are two versions:

- **alone:** the other four eigenvalues are 0.1
- **crowded:** the other four are equal to the second one

**How it stays fair.** Every run starts with the same amount of every eigenvector, so no start is lucky. Each setting is repeated with 20 random sets of directions, and we print the lowest, middle and highest count.

> Run it yourself: `python code/eigen_lab.py`

How to read it:

| If you see | It means |
|---|---|
| Lowest and highest are the same | Good. The directions are random but the eigenvalues are not, and only the eigenvalues matter |
| Crowded matches the prediction, rounded up | All unwanted parts shrink at the same rate, exactly as the formula assumes |
| Alone needs somewhat fewer steps | Four of the five unwanted parts vanish almost at once. The formula describes only the slowest one, so here it is a cautious estimate |

## 9. Where it breaks

**1. Ties.** Take $\begin{bmatrix}0&1\\1&0\end{bmatrix}$, which swaps the two entries. Its eigenvalues are 1 and -1: equal in size. From $[1,0]$, power iteration jumps between $[1,0]$ and $[0,1]$ forever. If the two are equal with the same sign, there is a whole plane of eigenvectors, and the start decides which one you get.

**2. An unlucky start.** Start our example at $[1,-1]$. It contains nothing of $[1,1]$, so the method stops at once and reports 1. The leftover is zero and the answer is a real eigenvalue, just not the largest. Use a random start.

**3. Rotations.** A quarter turn, $R = \begin{bmatrix}0&-1\\1&0\end{bmatrix}$, moves every arrow off its line. The equation is $\lambda^2 + 1 = 0$, which has no real solution. The eigenvalues are the complex numbers $i$ and $-i$. They still carry information: their size is 1, so a rotation neither grows nor shrinks anything.

**4. Too few directions.** The matrix $S = \begin{bmatrix}1&1\\0&1\end{bmatrix}$ gives $(1-\lambda)^2 = 0$, so 1 is the only eigenvalue. Its eigenvectors need $v_2 = 0$, so there is just one direction, $[1,0]$. We cannot build every vector from it, and the rule of section 4 does not apply. Indeed, $S^{50}[0,1] = [50,1]$. It grows, slowly but forever, although no eigenvalue is above 1.

**5. The long run is not the next step.** This matrix has eigenvalues 0.5 and 0.4, so everything dies out in the end:

$$
\begin{bmatrix}0.5&10\\0&0.4\end{bmatrix}\begin{bmatrix}0\\1\end{bmatrix} = \begin{bmatrix}10\\0.4\end{bmatrix}
$$

But the first step makes the vector 10 times longer. Its eigenvectors are nearly parallel, so large pieces that cancelled at the start stop cancelling. For the largest stretch in a *single* step you need singular values, which are the subject of lesson [2.25](../advanced/25-svd.md). Symmetric matrices do not have this surprise.

**6. Different maps cannot be read one by one.** Let $M_1 = \begin{bmatrix}0&2\\0&0\end{bmatrix}$ and $M_2 = \begin{bmatrix}0&0\\2&0\end{bmatrix}$. All eigenvalues of both are zero. Yet $M_1M_2 = \begin{bmatrix}4&0\\0&0\end{bmatrix}$, which multiplies $[1,0]$ by 4. A deep network uses a different matrix in every layer, with a nonlinear step in between, so the eigenvalues of single layers do not predict its behaviour. The clean story belongs to maps that really repeat, such as the recurrent networks of course 6.

## 10. At work

You will rarely write power iteration yourself. Pick the library call by the kind of matrix:

| Call | Use it when | Watch out for |
|---|---|---|
| `np.linalg.eigh` | The matrix is symmetric | Eigenvalues come **smallest first**. It reads only one triangle |
| `np.linalg.eig` | It is square but not symmetric | No promised order. The results may be complex |
| `scipy.sparse.linalg.eigsh` | It is symmetric and huge, and you want a few eigenvalues | You must ask for fewer than $n$ |

(Checked in the [eigh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigh.html), [eig](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html) and [eigsh](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html) pages, 23 December 2026.)

All three return eigenvectors as **columns**. The first one is `V[:, 0]`, not `V[0]`. For a square matrix both have the same shape, so the mistake raises no error.

The triangle is a silent trap. By default `eigh` uses the lower half and ignores the rest. Give it $\begin{bmatrix}0.9&0.5\\0.1&0.5\end{bmatrix}$, and it solves $\begin{bmatrix}0.9&0.1\\0.1&0.5\end{bmatrix}$ instead. The true eigenvalues are 1 and 0.4. It answers 0.476 and 0.924, with no warning. Check with `np.allclose(A, A.T)` first.

**When is repetition still the right tool?** When the matrix is too large to store. Power iteration only needs a function that returns $Av$. If $A = X^TX$ for a table with a million columns, $A$ would have $10^{12}$ entries, but $X^T(Xv)$ needs only two cheap products.

**Now go back once.** Sections 3 and 4 of lesson [2.8](../beginner/08-gradient-descent.md) use eigenvalues to say how large a learning rate may be and how many steps a problem needs. They were optional there. Read them now, and do exercises 2, 3 and 5. Lesson 2.21 builds on them.

## Exercises

**1. By hand.** Find the eigenvalues and eigenvectors of $\begin{bmatrix}4&2\\2&1\end{bmatrix}$. What does the smaller eigenvalue say about the rank? (Answer: $\lambda^2 - 5\lambda = 0$, so 5 along $[2,1]$ and 0 along $[1,-2]$. A zero eigenvalue means that a direction is lost, so the rank is 1.)

**2. Something that settles.** An example shop has two plans. Each week 90% of the people on plan A stay and 10% move to B. Of those on B, half move to A. The columns of the matrix are $[0.9, 0.1]$ and $[0.5, 0.5]$. Find the eigenvalues. What share is on plan A after a long time, and does the start matter? (Answer: the trace is 1.4 and the determinant is 0.4, so the eigenvalues are 1 and 0.4. For $\lambda = 1$ we need $-0.1v_1 + 0.5v_2 = 0$, so $v = [5,1]$. Scaled to add up to 1, it is $[5/6, 1/6]$. The other part shrinks by 0.4 each week, so every start ends with 83.3% on plan A.)

**3. Shift it.** Show that $A + cI$ has the same eigenvectors as $A$, with $c$ added to each eigenvalue. Use this to repair the tie between 1 and -1 in section 9. (Answer: $(A + cI)v = \lambda v + cv = (\lambda + c)v$. With $c = 1$ the eigenvalues become 2 and 0, and power iteration finds $[1,1]$ in one step from $[1,0]$. Subtract 1 again at the end.)

**4. Grow or decay?** For each matrix, say what happens to *most* starts after many steps, without multiplying: (a) $\begin{bmatrix}0.5&0.6\\0.6&0.5\end{bmatrix}$, (b) $\begin{bmatrix}-0.9&0\\0&0.2\end{bmatrix}$, (c) $\begin{bmatrix}0.7&0.4\\0.4&0.1\end{bmatrix}$. (Answers: (a) eigenvalues 1.1 and -0.1, grows along $[1,1]$. (b) -0.9 and 0.2, dies out while the first entry flips sign. (c) The trace is 0.8 and the determinant is -0.09, so 0.9 and -0.1: it dies out.)

## Check yourself

<details>
<summary>Why does the determinant of A - λI have to be zero?</summary>

Because A - λI sends the nonzero vector v to zero. A map that sends something nonzero to zero cannot be undone, and for a square matrix that means a zero determinant.
</details>

<details>
<summary>Power iteration returned a leftover of zero. Do you have the largest eigenvalue?</summary>

You have an eigenvalue. It may not be the largest, if the start contained nothing of the strongest direction. Try another random start.
</details>

## Summary

- An eigenvector stays on its line. Its eigenvalue is the factor by which it is stretched.
- To predict a repeated map, split the start into eigenvectors. Each part is multiplied by $\lambda^k$, and the largest $|\lambda|$ wins.
- Symmetric matrices have real eigenvalues and perpendicular eigenvectors. Other matrices may have complex ones, or too few.
- Power iteration needs only products $Av$. Its speed depends on the gap between the two largest eigenvalues.

**Next: [2.20 The Chain Rule with Matrices](20-matrix-chain-rule.md).** So far the weights were a vector and the model had one output. A layer of a network has a weight *matrix* and many outputs. We find the gradient for all of it, in three short lines.

## Further reading

- [3Blue1Brown, Eigenvectors and eigenvalues](https://www.3blue1brown.com/lessons/eigenvalues). The same ideas in moving pictures, including the rotation and the shear.
- Trefethen and Bau, [*Numerical Linear Algebra*](https://people.maths.ox.ac.uk/trefethen/text.html) (1997). How eigenvalues are really computed, for readers who want the next level.
