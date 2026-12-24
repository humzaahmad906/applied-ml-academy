# 2.25 SVD from Scratch

You have a large table and want a small copy of it. The copy should be as close to the original as possible. It sounds like a question of taste: which columns do you keep? But there is one best answer, and you can calculate it. The tool is the **singular value decomposition**, or **SVD**.

By the end you will be able to:

- take a matrix apart into simple pieces, on paper, and put it back together
- explain why the SVD works for every table, square or not
- make the best small copy of a table and say exactly how much it loses
- recognise tables where the SVD gives a wrong answer without complaint

**You need:** eigenvalues of symmetric matrices ([lesson 2.19](../intermediate/19-eigenvalues.md)), rank ([lesson 2.17](../intermediate/17-rank.md)) and projection ([lesson 2.2](../beginner/02-dot-products.md)). **Time:** about 2 hours.

The code is in [`code/svd_lab.py`](../code/svd_lab.py). It needs only NumPy.

## 1. The problem

Three people rate two films:

$$
R = \begin{bmatrix} 2 & 4 \\ 1 & 2 \\ 3 & 6 \end{bmatrix}
$$

**First try: keep one column.** Keep film 1 and write zeros for film 2. We lose $4^2 + 2^2 + 6^2 = 56$ of the total squared size, which is $4+16+1+4+9+36 = 70$. That is most of the table.

It is also unnecessary, because film 2 is always twice film 1:

$$
R = \begin{bmatrix} 2 \\ 1 \\ 3 \end{bmatrix}\begin{bmatrix} 1 & 2 \end{bmatrix}
$$

A column times a row rebuilds everything. It is one "taste": how much each person has of it, and how much each film rewards it. In lesson 2.17 we called such a matrix **rank 1**.

Real tables are not this tidy. The second column is only *roughly* twice the first, and no column times row fits exactly. Then which column and which row come closest?

**Second try: eigenvectors.** In lesson [2.19](../intermediate/19-eigenvalues.md), a few special directions explained a whole matrix. But $R$ takes in 2 numbers and gives out 3. The equation $Rv = \lambda v$ compares a list of 3 with a list of 2. It cannot even be written down.

We need directions for a map whose input and output live in different spaces. The idea is to use **two** sets of directions: one for the input, one for the output.

## 2. Matrices that change no lengths

A square matrix $Q$ is **orthogonal** if its columns are perpendicular to each other and each has length 1. The entry in row $i$, column $j$ of $Q^TQ$ is the dot product of columns $i$ and $j$. That is 1 if they are the same column, and 0 otherwise. So the definition fits in one line:

$$
Q^TQ = I
$$

The inverse is free: it is $Q^T$.

**An orthogonal matrix keeps every length.** The squared length of any vector $a$ is $a^Ta$, so

$$
|Qx|^2 = (Qx)^T(Qx) = x^TQ^TQx = x^Tx = |x|^2
$$

Try it with $Q = \begin{bmatrix}0.6 & -0.8\\0.8 & 0.6\end{bmatrix}$ and $x = [3,4]$. The result is $[1.8 - 3.2,\ 2.4 + 2.4] = [-1.4, 4.8]$. Its squared length is $1.96 + 23.04 = 25$, the same as $9 + 16$.

Such a map can only turn space, or turn and mirror it. It never stretches. This is useful for deep networks, where a signal passes many layers: [one paper](https://arxiv.org/abs/1312.6120) proposed random orthogonal starting weights for this reason (checked 23 December 2026).

**A warning for later.** If $U$ is tall, with perpendicular unit columns but fewer columns than rows, $U^TU = I$ still holds and lengths are kept. But $UU^T$ is *not* $I$. It is the projection onto the span of the columns.

## 3. Finding the right directions

Which input direction does $A$ stretch most? Take a unit vector $v$ and look at the squared length of what comes out:

$$
|Av|^2 = (Av)^T(Av) = v^T(A^TA)\,v
$$

The matrix in the middle is the trick. If $A$ has shape $(m, n)$, then $A^TA$ has shape $(n, n)$. It is always square, and it is symmetric, because $(A^TA)^T = A^TA$. So the good case of lesson 2.19 applies to *every* table: $A^TA$ has $n$ perpendicular unit eigenvectors $v_1, \dots, v_n$.

Its eigenvalues cannot be negative. If $A^TAv_i = \lambda_i v_i$ and $v_i$ has length 1, then

$$
|Av_i|^2 = v_i^TA^TAv_i = \lambda_i\,v_i^Tv_i = \lambda_i
$$

and a squared length is never below zero. So we can take the root. The **singular value** $\sigma_i$ (sigma) is

$$
\sigma_i = \sqrt{\lambda_i} = |Av_i|
$$

It is the factor by which $A$ stretches direction $v_i$. We number them from largest to smallest.

**The output directions.** For every $\sigma_i$ above zero, take the output and scale it to length 1:

$$
u_i = \frac{Av_i}{\sigma_i}
$$

Now something remarkable happens. The $u_i$ are perpendicular too:

$$
u_i^Tu_j = \frac{v_i^TA^TAv_j}{\sigma_i\sigma_j} = \frac{\lambda_j\,v_i^Tv_j}{\sigma_i\sigma_j} = 0 \quad\text{for } i \ne j
$$

So every matrix has a set of perpendicular inputs that land on perpendicular outputs.

![A circle of inputs becomes an ellipse. The two perpendicular inputs land on the two axes of the ellipse.](../images/circle-to-ellipse.svg)

Feed in all vectors of length 1, a circle. Out comes an ellipse. The $v_i$ are the inputs that land on its axes, the $u_i$ are the directions of those axes, and the $\sigma_i$ are the half-lengths. (The picture is drawn for the matrix we take apart in the next section.)

## 4. Taking the matrix apart

The $v_i$ are perpendicular unit vectors that fill the input space, so any input is the sum of its projections:

$$
x = \sum_i v_i\,(v_i^Tx)
$$

Apply $A$ to both sides. It keeps sums, and $Av_i = \sigma_iu_i$ (if $\sigma_i = 0$, that part vanishes):

$$
Ax = \sum_i \sigma_i\,u_i\,(v_i^Tx)
$$

This holds for every $x$, so the matrices themselves are equal:

$$
A = \sum_{i=1}^{r} \sigma_i\,u_iv_i^T
$$

Each $u_iv_i^T$ is a column times a row: a rank 1 piece. The number $r$ of singular values above zero is the rank of $A$.

Put the $u_i$ in the columns of $U$, the $\sigma_i$ on the diagonal of $\Sigma$ and the $v_i$ in the columns of $V$. Then the same sum is

$$
A = U\Sigma V^T
$$

Read it from right to left. $V^T$ measures the input along the special directions. $\Sigma$ stretches each one by its own factor. $U$ places the results in the output space.

### Work one out by hand

$$
A = \begin{bmatrix}3&0\\4&5\end{bmatrix}
$$

**Step 1.** Build $A^TA$ from the dot products of the columns $[3,4]$ and $[0,5]$:

$$
A^TA = \begin{bmatrix}25&20\\20&25\end{bmatrix}
$$

**Step 2.** Its eigenvalues. $(25-\lambda)^2 - 400 = 0$ gives $25 - \lambda = \pm 20$, so $\lambda = 45$ and $\lambda = 5$. The singular values are $\sqrt{45} = 6.708$ and $\sqrt5 = 2.236$.

**Step 3.** Its eigenvectors, scaled to length 1: $v_1 = [1,1]/\sqrt2$ and $v_2 = [1,-1]/\sqrt2$.

**Step 4.** The outputs. $A[1,1] = [3,9]$, so

$$
u_1 = \frac{[3,9]}{\sqrt2\,\sqrt{45}} = \frac{[3,9]}{\sqrt{90}} = \frac{[1,3]}{\sqrt{10}}
\qquad
u_2 = \frac{[3,-1]}{\sqrt2\,\sqrt5} = \frac{[3,-1]}{\sqrt{10}}
$$

Check: $[1,3]\cdot[3,-1] = 0$.

**Step 5.** The pieces. The numbers in front are $\sqrt{45}/\sqrt{20} = 1.5$ and $\sqrt5/\sqrt{20} = 0.5$:

$$
1.5\begin{bmatrix}1\\3\end{bmatrix}\begin{bmatrix}1&1\end{bmatrix} + 0.5\begin{bmatrix}3\\-1\end{bmatrix}\begin{bmatrix}1&-1\end{bmatrix}
= \begin{bmatrix}1.5&1.5\\4.5&4.5\end{bmatrix} + \begin{bmatrix}1.5&-1.5\\-0.5&0.5\end{bmatrix}
= \begin{bmatrix}3&0\\4&5\end{bmatrix}
$$

**These are not the eigenvalues of $A$.** Those are 3 and 5 (check: the trace is 8 and the determinant 15). Eigenvalues describe many repeated steps, singular values describe one. In one step $A$ can stretch a vector by 6.708, more than any eigenvalue suggests. For a symmetric matrix the two agree, up to sign: $\sigma = |\lambda|$.

## 5. The best small copy

Keep the first $k$ pieces and drop the rest:

$$
A_k = \sum_{i=1}^{k}\sigma_i\,u_iv_i^T
$$

This is the **truncated SVD**. How much does it lose?

Measure a matrix by its **squared size** $\|A\|^2$, the sum of all its squared entries. An orthogonal matrix keeps the length of every column, so multiplying by $U$ on the left changes nothing. In the same way, $V^T$ on the right keeps the length of every row. Only $\Sigma$ is left:

$$
\|A\|^2 = \|\Sigma\|^2 = \sigma_1^2 + \sigma_2^2 + \dots + \sigma_r^2
$$

The part we dropped is a sum of the same kind, so

$$
\|A - A_k\|^2 = \sigma_{k+1}^2 + \dots + \sigma_r^2
$$

**The error is the sum of the squared singular values you dropped.** You know it before you build the copy.

In our example, the copy with $k = 1$ is $\begin{bmatrix}1.5&1.5\\4.5&4.5\end{bmatrix}$. Its squared error is $2.25 + 2.25 + 0.25 + 0.25 = 5 = \sigma_2^2$. The total is $9 + 16 + 25 = 50$, so the copy keeps $45/50 = 90\%$.

Compare it with keeping a real column. Keep $[3,4]$ and rebuild the other as its best multiple. The projection of $[0,5]$ on $[3,4]$ is $\tfrac{20}{25}[3,4] = [2.4, 3.2]$, and the squared error is $2.4^2 + 1.8^2 = 9$. Keeping $[0,5]$ also costs 9. The SVD loses 5, because it may use a column that is not in the table.

### Why nothing beats it

**For $k = 1$ we can prove it.** All rows of a rank 1 matrix lie along one direction. Call it $v$, with length 1. The best copy of a row $a$ along $v$ is its projection, and by Pythagoras the squared error is $|a|^2 - (a\cdot v)^2$. Add this up over all rows. The dot products of the rows with $v$ are the entries of $Av$, so

$$
\text{error} = \|A\|^2 - |Av|^2
$$

The smallest error needs the largest $|Av|^2$. Write $v = \sum c_iv_i$, where the $c_i^2$ add up to 1. Then

$$
|Av|^2 = \sum_i \lambda_ic_i^2 \le \lambda_1\sum_i c_i^2 = \lambda_1
$$

and $v = v_1$ reaches that limit. So the first piece of the SVD is the best rank 1 copy.

**For any $k$** the same is true: no matrix of rank $k$ or less has a smaller squared error than $A_k$. This is the Eckart-Young theorem, from [a paper of 1936](https://doi.org/10.1007/BF02288367). We use the general case without proof. The best copy is unique if $\sigma_k$ is strictly larger than $\sigma_{k+1}$ ([statement and proof](https://en.wikipedia.org/wiki/Low-rank_approximation), both checked 23 December 2026).

### What you save

A table of $m$ rows and $n$ columns has $mn$ numbers. The copy needs $k$ columns of length $m$, $k$ rows of length $n$ and $k$ singular values: $k(m + n + 1)$.

For a 1000 x 500 table that is 500,000 numbers against $20 \times 1501 = 30{,}020$ for $k = 20$, or 6.0%. For our 2 x 2 example, $k = 1$ needs 5 numbers to replace 4. Small tables do not compress.

## 6. Build it

The derivation is already the algorithm: eigenvectors of $A^TA$, roots, then $u_i = Av_i/\sigma_i$.

```python
def svd_from_eigh(A):
    A = np.asarray(A, dtype=float)
    values, V = np.linalg.eigh(A.T @ A)          # smallest first
    values, V = values[::-1], V[:, ::-1]         # now largest first
    cutoff = values[0] * max(A.shape) * np.finfo(float).eps
    keep = values > cutoff                       # drop zeros and rounding noise
    s = np.sqrt(values[keep])
    V = V[:, keep]
    U = (A @ V) / s                              # each column divided by its own s
    return U, s, V.T
```

Two lines need care:

- `eigh` sorts from smallest to largest. The SVD wants the opposite.
- An eigenvalue that should be 0 may come out as a tiny number, even a negative one. Its root would be noise or `nan`, and dividing by it would fill $U$ with nonsense. So we drop everything that is as small as rounding error.

For real work we call the library, and the small copy takes two short functions:

```python
def truncate(A, k):
    if not 1 <= k <= min(A.shape):
        raise ValueError(f"k must be from 1 to {min(A.shape)}")
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return U[:, :k], s[:k], Vt[:k]


def rebuild(U, s, Vt):
    return (U * s) @ Vt
```

`U * s` multiplies each column of $U$ by its own singular value. That is $U\Sigma$ without building the mostly empty matrix $\Sigma$.

## 7. The lab: find the hidden tastes

Small copies have a second use. If a table is a simple pattern plus noise, the pattern may sit in the few large pieces, while noise spreads over all of them. Dropping small pieces would then *clean* the table. To test this we need to know the true pattern, so we make one.

**The data.** 200 people and 50 films. Each person and each film gets two random "taste" numbers, and the clean table is their product, so its rank is 2. Then we add random noise to every entry, with a standard deviation of 0.5, 2 or 8.

**What is compared,** for $k$ from 1 to 50:

- the SVD copy against the *noisy* table, which is all you would have in real life
- the SVD copy against the *clean* table, which only a planted example can show
- a baseline that keeps the $k$ largest columns and rebuilds the others as their best mixtures. It stores about as many numbers
- the noisy table itself against the clean one. A copy that is worse than this has cleaned nothing

**How to choose $k$ without the clean table.** Shuffle every column on its own. This destroys the links between columns and keeps the values. Take the largest singular value of 20 shuffled tables as the limit. Only pieces of the real table above that limit are more than chance would give.

The score is the mean squared error over all entries. Everything is repeated with 20 random seeds, and the script prints the mean, the lowest and the highest.

> Run it yourself: `python code/svd_lab.py`

How to read it:

| If you see | It means |
|---|---|
| The error against the noisy table falls for every larger $k$ | This must happen, by section 5. It says nothing about the best $k$ |
| The error against the clean table falls, then rises | The first pieces brought pattern, the later ones brought noise. The lowest point is the right $k$ |
| At $k = 50$ the SVD error against the clean table equals that of the noisy table | Correct. With all pieces you have rebuilt the noisy table exactly |
| The columns do better than the SVD against the noisy table | A bug. Eckart-Young says it cannot happen |
| Shuffling chooses 1 or 0 instead of 2 | The noise hides a taste, or the limit is too strict. Shuffled tables still contain the full spread of the pattern, so this rule is cautious and misses weak tastes |
| With strong noise, no $k$ clearly beats the others | The method did not help. The pattern is weaker than the noise, and its pieces no longer come first |

The most important line is the first. **A small error against your own data is not proof of a good copy.** That error rewards you for copying the noise.

## 8. Where it breaks

**1. Missing is not zero.** This is the most common mistake with ratings. Take $R$ from section 1 and suppose that person 2 has not seen film 2. The true rating would be 2. Someone stores 0:

$$
\begin{bmatrix}2&4\\1&0\\3&6\end{bmatrix}
$$

The best rank 1 copy of *this* table puts about 0.40 in the empty place. The SVD has done its job: it copied a rating of zero, which means "hates it". Nothing in the numbers says "unknown". Filling the gap with the column mean is less bad, but it is still an invented rating. The honest way is to fit the two small matrices to the known entries only, for example with gradient descent ([lesson 2.8](../beginner/08-gradient-descent.md)). For that problem there is in general no closed formula like the SVD.

**2. $A^TA$ loses small values.** Take

$$
A = \begin{bmatrix}1&1\\e&0\\0&e\end{bmatrix} \quad\text{with } e = 10^{-9}
$$

Its singular values are $\sqrt{2+e^2}$ and $e$, so the rank is 2. But the diagonal of $A^TA$ is $1 + 10^{-18}$, and a float64 has only about 16 digits. It stores exactly 1. The matrix becomes all ones, with rank 1, and the second singular value is gone before we start. Squaring uses up half of your digits. That is why our function is for learning, and why libraries work on $A$ directly.

**3. Signs are not unique.** Replace $u_1$ and $v_1$ by $-u_1$ and $-v_1$. The piece $\sigma_1u_1v_1^T$ is unchanged. So two libraries can return opposite signs, and both are right. Compare the pieces or the rebuilt matrix, never single vectors. And do not read meaning into "a negative score".

**4. Ties have no fixed directions.** If $\sigma_1 = \sigma_2$, any perpendicular pair in their plane works. With nearly equal values, a little noise can turn the vectors a long way. Do not give names to such directions.

**5. Squared size is not importance.** The SVD serves the largest numbers first. If one column is in millions and the rest are below 10, the first piece describes that column. Scaling comes back in [lesson 2.26](26-pca.md).

## 9. At work

| Call | Use it when | Watch out for |
|---|---|---|
| `np.linalg.svd(A, full_matrices=False)` | The table fits in memory | The third result is $V^T$: directions are **rows** |
| `scipy.sparse.linalg.svds(A, k=...)` | The table is huge or mostly true zeros, and you want a few pieces | The order of the singular values is not guaranteed. Sort them |

(Checked in the [NumPy](https://numpy.org/doc/stable/reference/generated/numpy.linalg.svd.html) and [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.svds.html) pages, 23 December 2026.)

**Do not forget `full_matrices=False`.** The default is `True`, and it returns a square $U$ of shape $(m, m)$. For a million rows and 50 columns, that is $10^{12}$ numbers, or 8 terabytes in float64. You need only the first 50 columns.

You will meet the SVD again in this series:

- [Lesson 2.26](26-pca.md) uses it to find the main directions of a data table (PCA).
- [Lesson 2.27](27-project-image-compression.md) compresses photographs with `truncate` and `rebuild`.
- [Lesson 7.7](../../07-llm-applications/beginner/07-embeddings.md) uses it to turn word counts into vectors with meaning.
- [Lesson 7.31](../../07-llm-applications/advanced/31-lora.md) uses it to ask how much of a trained change is low rank.

## Exercises

**1. The tidy table.** Find the SVD of $R$ from section 1. (Answer: $R^TR = \begin{bmatrix}14&28\\28&56\end{bmatrix}$ has eigenvalues 70 and 0. So $\sigma_1 = \sqrt{70}$, $v_1 = [1,2]/\sqrt5$, $u_1 = [2,1,3]/\sqrt{14}$, and the rank is 1.)

**2. Choose k.** The singular values of a table are 10, 5, 2 and 1. Which $k$ keeps at least 95% of the squared size? (Answer: the squares are 100, 25, 4, 1, total 130. $k=1$ keeps 76.9%, $k=2$ keeps 96.2%. So $k = 2$, with squared error 5.)

**3. Break-even.** For a 1000 x 500 table, what is the largest $k$ that still saves numbers? (Answer: $500{,}000 / 1501 = 333.1$, so 333.)

**4. Best at two jobs.** Show that $\sigma_1$ is the largest factor by which $A$ can stretch any vector. (Answer: section 5 showed $|Av|^2 \le \lambda_1 = \sigma_1^2$ for every unit $v$, and $v_1$ reaches it. Longer vectors scale in the same way.)

**5. Harder.** In the lab, change the noise so that each film has its own level, from 0.1 to 5. Which films does the first piece now describe, those with the strongest pattern or those with the most noise? Then divide each column by its standard deviation and repeat. Write down which question each version answers.

**6. The whole thing on paper.** Take $B = \begin{bmatrix}2&2\\-1&1\end{bmatrix}$ apart, rebuild it from its pieces, and give the error of the rank 1 copy. (Answer: $B^TB = \begin{bmatrix}5&3\\3&5\end{bmatrix}$ has eigenvalues 8 and 2, with $v_1 = [1,1]/\sqrt2$ and $v_2 = [1,-1]/\sqrt2$. $u_1 = [4,0]/\sqrt{16} = [1,0]$ and $u_2 = [0,-2]/\sqrt4 = [0,-1]$. The pieces are $\begin{bmatrix}2&2\\0&0\end{bmatrix}$ and $\begin{bmatrix}0&0\\-1&1\end{bmatrix}$. The squared error is 2 out of 10.)

## Check yourself

<details>
<summary>Why does every table have an SVD, when many matrices have too few eigenvectors?</summary>

Because we take the eigenvectors of AᵀA, not of A. That matrix is always square and symmetric, and symmetric matrices always have enough perpendicular eigenvectors.
</details>

<details>
<summary>You know the singular values but not the table. Can you say how good the copy with k = 3 is?</summary>

Yes. The squared error is the sum of the squares of all singular values after the third.
</details>

<details>
<summary>Your copy with k = 40 is closer to the data than the one with k = 5. Is it better?</summary>

It must be closer. That is no evidence. It may have copied noise. You need clean data, entries you hid, or a comparison with shuffled tables.
</details>

## Summary

- Every matrix sends one set of perpendicular directions to another. The stretch factors are the singular values.
- $A = \sum \sigma_iu_iv_i^T$: a sum of column-times-row pieces, largest first.
- The first $k$ pieces are the best copy of rank $k$. The squared error is the sum of the dropped $\sigma^2$.
- Missing entries are not zeros, signs are arbitrary, and the largest numbers get served first.

**Next: [2.26 PCA: Directions That Matter](26-pca.md).** The SVD describes a table as it is, measured from zero. For data we usually want to know how the points spread around their mean. One subtraction changes the answer completely.

## Further reading

- Eckart and Young, [*The approximation of one matrix by another of lower rank*](https://doi.org/10.1007/BF02288367) (1936). The original paper, eight pages.
- Trefethen and Bau, [*Numerical Linear Algebra*](https://people.maths.ox.ac.uk/trefethen/text.html) (1997). How the SVD is computed without $A^TA$.
