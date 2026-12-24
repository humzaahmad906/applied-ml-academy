# 2.17 Rank: How Much a Matrix Really Says

A table can have three columns and only two columns' worth of information. This lesson shows how to find out, and what goes wrong in a model if you do not.

By the end you will be able to:

- find the rank of a matrix by hand
- list every change to a model's weights that your data cannot detect
- say when $Aw = b$ has no solution, one, or many
- explain why a matrix that is *nearly* short of information is dangerous too

**You need:** matrix products from [lesson 2.3](../beginner/03-matrices-as-maps.md) and [lesson 2.4](../beginner/04-batches-and-einsum.md). **Time:** about 2 hours with the lab.

The code is [`code/rank_lab.py`](../code/rank_lab.py). This lesson has sums you can check by hand. It shows no measured results, so that you read your own.

## 1. Two models that cannot be told apart

Here are three flats. Each row is one flat, and the columns are indoor area, outdoor area and total area, in units of 10 square metres. The numbers are invented.

$$
X = \begin{pmatrix}1&2&3\\ 2&4&6\\ 1&0&1 \end{pmatrix}
$$

A linear model predicts a price as $Xw$, with one weight per column. Two people fit one each:

- Model A has weights $[2, 1, 0]$.
- Model B has weights $[0, -1, 2]$.

Model A says that outdoor space raises the price. Model B says it *lowers* it. Which one fits better?

| Flat | Model A | Model B |
|---|---|---|
| 1 | $2 + 2 + 0 = 4$ | $0 - 2 + 6 = 4$ |
| 2 | $4 + 4 + 0 = 8$ | $0 - 4 + 12 = 8$ |
| 3 | $2 + 0 + 0 = 2$ | $0 - 0 + 2 = 2$ |

They agree on every flat, so no score can prefer one to the other, and the data cannot say who is right about outdoor space.

The obvious cure is more data. But while the third column is the sum of the first two, the predictions agree on every new row too. The third column says nothing new. We need a way to count how much a table really says.

## 2. Independent vectors

Take some vectors $a_1, \dots, a_n$. Multiply each by any number and add them up. The result is a **linear combination**, from [lesson 2.1](../beginner/01-vectors.md). The set of everything you can reach this way is their **span**.

For example, $[1, 0]$ and $[0, 1]$ span the whole flat plane. $[1, 2]$ and $[2, 4]$ span only a line, because the second is twice the first.

The vectors are **dependent** if at least one of them is a combination of the others. Otherwise they are **independent**.

There is a handier test. The vectors are independent when the only way to get zero is the boring way:

$$
c_1 a_1 + c_2 a_2 + \dots + c_n a_n = 0 \quad\text{only when every } c_i = 0
$$

Why is this the same thing? Suppose some other choice gives zero, with $c_2 \ne 0$ for example. Move everything else to the other side and divide by $c_2$: now $a_2$ is a combination of the rest. It works backwards too.

**A trap.** People often say that independent vectors "point in different directions". For three vectors that is not enough. $[1, 0]$, $[0, 1]$ and $[1, 1]$ point three different ways, and the third is still the sum of the first two. So checking columns in pairs will not find the problem in our flats table.

## 3. Elimination: finding the rank by hand

You can spot a sum among three columns, but not among three hundred. **Elimination** finds it in a fixed way. We are allowed three moves on the rows:

1. swap two rows
2. multiply a row by a number that is not zero
3. subtract a multiple of one row from another

Why are these moves safe? Each one can be undone, and each one treats all columns alike. If $c_1 a_1 + c_2 a_2 + c_3 a_3 = 0$ before a move, it is still true after it, and the other way round. So the moves never change *how the columns depend on each other*.

Start with $X$. Subtract 2 times row 1 from row 2, and row 1 from row 3:

$$
\begin{pmatrix}1&2&3\\ 0&0&0\\ 0&-2&-2 \end{pmatrix}
$$

Row 2 has vanished, because flat 2 was exactly twice flat 1. Swap rows 2 and 3, then divide the new row 2 by $-2$:

$$
\begin{pmatrix}1&2&3\\ 0&1&1\\ 0&0&0 \end{pmatrix}
$$

Last, subtract 2 times row 2 from row 1:

$$
\begin{pmatrix}1&0&1\\ 0&1&1\\ 0&0&0 \end{pmatrix}
$$

This is the **reduced form**. The leading 1 in each row is called a **pivot**, and it stands alone in its column. Here the pivots are in columns 1 and 2.

Now read it. The two pivot columns are clearly independent. Column 3 is column 1 plus column 2. So the same is true in the original table: total = indoor + outdoor.

The number of pivots is the **rank**. It is the number of independent columns. Here the rank is 2, in a matrix with 3 columns.

Each row holds at most one pivot and so does each column, which gives a simple limit:

$$
\text{rank} \le \min(\text{rows}, \text{columns})
$$

A table with 100 rows and 500 columns has rank 100 at most, whatever it contains.

## 4. The null space: changes the data cannot see

A column without a pivot is called **free**. Every free column gives a direction in which the weights can move without anybody noticing.

Look for all $w$ with $Xw = 0$. The reduced form says $w_1 + w_3 = 0$ and $w_2 + w_3 = 0$. Column 3 is free, so choose $w_3 = -1$. Then $w_1 = 1$ and $w_2 = 1$:

$$
X \begin{pmatrix}1\\ 1\\ -1 \end{pmatrix} = \begin{pmatrix}1 + 2 - 3\\ 2 + 4 - 6\\ 1 + 0 - 1 \end{pmatrix} = \begin{pmatrix}0\\ 0\\ 0 \end{pmatrix}
$$

All vectors that $X$ sends to zero form its **null space**. Here it is the line through $[1, 1, -1]$.

If $n$ is in the null space, then

$$
X(w + n) = Xw + Xn = Xw
$$

so adding $n$ to the weights changes no prediction. The opposite holds too: if two weight vectors give the same predictions, then $X(w - w') = 0$, so their difference *must* be in the null space. Models A and B differ by $[2, 1, 0] - [0, -1, 2] = [2, 2, -2]$, which is 2 times $[1, 1, -1]$.

Each column either has a pivot or is free, so

$$
\text{rank} + \text{number of independent null directions} = \text{number of columns}
$$

For us, $2 + 1 = 3$. This is called the **rank-nullity theorem**.

![Weights on one line give the same predictions](../images/null-direction.svg)

The figure shows a smaller case with two features, where the second is always twice the first. The prediction for the row $[1, 2]$ is $w_1 + 2w_2$. All weights on the blue line give 4. The null direction $[2, -1]$ runs along the line.

### What can you still trust?

Some combinations of weights, $c \cdot w$, are the same for *every* model on the line. Moving along the null direction $n$ changes it by $c \cdot n$, so we need $c \cdot n = 0$.

- "The weight of outdoor area" is $c = [0, 1, 0]$. Then $c \cdot n = 1$. It cannot be known.
- "The effect of one more unit of outdoor area, which also adds one to the total" is $c = [0, 1, 1]$. Then $c \cdot n = 0$. It can be known.

Check it: model A gives $1 + 0 = 1$, and model B gives $-1 + 2 = 1$. They only split the same effect between two columns in different ways.

**With dependent columns, predictions can be fine while a single weight means nothing.**

Predictions stop being fine when a new row $x$ breaks the relation, so that $x \cdot n \ne 0$. Suppose a flat arrives with indoor 1, outdoor 1 and total 3, because someone counted a shared hall. Model A predicts $2 + 1 = 3$. Model B predicts $-1 + 6 = 5$.

## 5. Two thin matrices, and why rows and columns agree

Every column of $X$ is a combination of its pivot columns. We can write that as a product. Put the pivot columns, taken from the *original* matrix, in $C$. Put the nonzero rows of the reduced form in $R$:

$$
\begin{pmatrix}1&2&3\\ 2&4&6\\ 1&0&1 \end{pmatrix}
=
\begin{pmatrix}1&2\\ 2&4\\ 1&0 \end{pmatrix}
\begin{pmatrix}1&0&1\\ 0&1&1 \end{pmatrix}
$$

Read the right matrix by columns. Its first column says "take one of pivot column 1". Its third says "take one of each". Any matrix of rank $r$ splits like this, into $C$ with $r$ columns and $R$ with $r$ rows.

So far, rank counted independent columns. What about rows? Each row of $A = CR$ is a combination of the $r$ rows of $R$, so at most $r$ rows of $A$ can be independent:

$$
\text{row rank} \le \text{column rank}
$$

This holds for every matrix, so it holds for $A^T$, whose rows are the columns of $A$. That gives column rank $\le$ row rank. Both can only be true if they are **equal**. In our table, flat 2 repeats flat 1, and column 3 repeats the other two.

### Storage

An $m \times n$ matrix holds $mn$ numbers. The two factors hold $rm + rn = r(m + n)$. For a $1000 \times 1000$ matrix of rank 20, that is $20 \times 2000 = 40{,}000$ instead of $1{,}000{,}000$, or 25 times fewer.

It is not always a saving. Our $3 \times 3$ example at rank 2 needs $2 \times 6 = 12$ numbers to replace 9. The factors win only when $r < mn/(m+n)$.

You can also *force* a low rank: choose two thin matrices and train only them. A product with a middle size of $r$ can never have a rank above $r$. That is how [LoRA in lesson 7.31](../../07-llm-applications/advanced/31-lora.md) changes a large weight matrix with few numbers.

## 6. None, one or many

Are there weights that hit every target exactly? In symbols: can we solve $Aw = b$?

$Aw$ is a combination of the columns of $A$. So a solution exists exactly when $b$ is in the span of the columns. To test it, glue $b$ on as an extra column and eliminate. If $b$ gets its own pivot, it adds something new, so it is outside the span. Try two targets with our table.

**Targets $[4, 8, 2]$.** The same row moves turn the last column into $[2, 1, 0]$. The bottom row reads $0 = 0$. A solution exists, namely $[2, 1, 0]$. Column 3 is free, so we can add any multiple of $[1, 1, -1]$. There are **many**.

**Targets $[4, 9, 2]$.** Row 2 of the table is exactly twice row 1, so its target would have to be $2 \times 4 = 8$. Subtracting twice row 1 leaves $0 = 1$. There are **none**.

| $b$ in the span? | Columns independent? | Solutions |
|---|---|---|
| no | either | none |
| yes | yes | one |
| yes | no | many |

Two solutions always differ by a null vector. If the columns are independent, only zero is a null vector, so there is no room for a second solution.

With many rows and few columns, the usual answer is "none". Then we ask for the *best* wrong answer, which is lesson 2.18.

## 7. Nearly dependent is almost as bad

Suppose the total was rounded. Now the three columns are independent on paper. Is the problem gone? Look at a small system with two columns that are nearly the same:

$$
A = \begin{pmatrix}1&1\\ 1&1.001 \end{pmatrix}
$$

The rank is 2, so each $b$ has exactly one solution. For $b = [2, 2.001]$ it is $[1, 1]$. For $b = [2, 2.002]$ it is $[0, 2]$, since $0 + 2 = 2$ and $0 + 2.002 = 2.002$.

One target moved by 0.001, and the weights went from "both matter equally" to "only the second matters".

### Its name in statistics

When the columns are the features of a linear model, this is called **multicollinearity**: one feature is nearly a combination of the others. You will meet the word in papers and in the warnings of statistics programs. It is not a new problem. The data hardly says how to split an effect between the columns, so a small change in the targets can move the single weights a lot. The predictions on similar rows can still be good.

A quick first look is the table of correlations between all pairs of columns, in [lesson 2.11](../beginner/11-expectation-and-variance.md). But section 2 already showed its limit: a check in pairs can miss a relation between three columns.

### Measuring the danger

As a map, $A$ stretches some directions a lot and others very little. Try two:

- Along $[1, 1]$ the output is $[2, 2.001]$. The length goes from 1.4142 to 2.8291, a stretch of about 2.0005.
- Along $[1, -0.9995]$ the output is $[0.0005, -0.0004995]$. The length goes from 1.4139 to 0.00070675, a stretch of about 0.0005.

These are very close to the largest and the smallest stretch that this matrix has. (Lesson 2.25 shows how to find them for any matrix.) Their ratio is the **condition number**:

$$
\kappa = \frac{\text{largest stretch}}{\text{smallest stretch}} \approx \frac{2.0005}{0.0005} \approx 4{,}002
$$

A null direction has a stretch of exactly 0, which makes $\kappa$ infinite. A large condition number means there is *almost* a null direction.

Why is the ratio the right thing to measure? Call the largest stretch $s_{\max}$ and the smallest $s_{\min}$. Let the target change by $\Delta b$ and the solution by $\Delta w$, so $A\,\Delta w = \Delta b$.

- Every arrow is stretched by at least $s_{\min}$. So $|\Delta b| \ge s_{\min}|\Delta w|$, which means $|\Delta w| \le |\Delta b|/s_{\min}$.
- No arrow is stretched by more than $s_{\max}$. So $|b| \le s_{\max}|w|$, which means $1/|w| \le s_{\max}/|b|$.

Multiply the two:

$$
\frac{|\Delta w|}{|w|} \;\le\; \kappa\,\frac{|\Delta b|}{|b|}
$$

**The condition number is the most that a relative error can grow** on the way from the targets to the weights. In our example the target changed by $0.001/2.8291 = 0.000353$ of its length, and the weights by $1.4142/1.4142 = 1$. The growth is about 2,829, below the limit of 4,002. It is a limit, not a forecast.

A rule of thumb for computers: a normal 64-bit number carries about 16 decimal digits. With a condition number of $10^k$ you can lose about $k$ of them, even if your data is perfect, because rounding is an error too.

## 8. Build it

The code follows section 3, with two additions.

```python
def row_reduce(A, tol=None):
    R = np.array(A, dtype=float)
    m, n = R.shape
    if tol is None:
        tol = 1e-12 * np.abs(R).max()
    pivots = []
    row = 0
    for col in range(n):
        if row == m:
            break
        best = row + int(np.argmax(np.abs(R[row:, col])))
        if abs(R[best, col]) <= tol:
            R[row:, col] = 0.0                      # call it zero, no pivot here
            continue
        R[[row, best]] = R[[best, row]]             # swap the largest entry up
        R[row] /= R[row, col]
        for other in range(m):
            if other != row:
                R[other] -= R[other, col] * R[row]
        pivots.append(col)
        row += 1
    return R, pivots
```

**Swap the largest entry up.** By hand we swap only when we meet a zero. The code always moves the largest number in the column into the pivot place, because dividing by a tiny pivot also magnifies rounding errors.

**A tolerance.** On paper, $0.3 - 0.1 - 0.2$ is zero. On a computer it is a tiny number instead, because these decimals cannot be stored exactly. Taken as a pivot, it would make the rank too high. So anything below `tol` counts as zero. The value $10^{-12}$, relative to the largest entry, is our choice, not a law.

`null_directions` sets one free weight to 1 and reads the pivot weights from $R$ with the sign turned round. `factor_cr` returns the pivot columns and the nonzero rows. `count_solutions` glues $b$ on and checks whether the last column got a pivot.

## 9. At work

NumPy has the two calls you need:

```python
np.linalg.matrix_rank(X)      # counts the directions that are not squeezed to zero
np.linalg.cond(X)             # largest stretch / smallest stretch
```

[`matrix_rank`](https://numpy.org/doc/stable/reference/generated/numpy.linalg.matrix_rank.html) does not eliminate. It computes stretches, called singular values, and counts those above a threshold: the largest one, times the longer side of the matrix, times about $2.2 \times 10^{-16}$ for 64-bit numbers. You can set your own with `tol` or, from NumPy 2.0, `rtol` (page checked 23 December 2026).

Why not count pivots? Because every pivot can look healthy while some direction is squeezed almost to nothing. The last source in the reading list has a famous example.

**What to do when columns are dependent or nearly so:**

- **Drop one,** for example the total. This is the best choice when you know the relation.
- **Collect rows that break the relation,** if you need to separate two effects.
- **Leave it,** if you only need predictions on rows like the ones you have. Then do not interpret the weights.
- **Add a penalty on large weights,** which picks one model from the line. See lesson 4.7 (Too simple, too flexible).

One common case is easy to miss: a column of ones for the base price, plus one 0/1 column for each city. Each flat is in exactly one city, so the city columns add up to the column of ones. The rank is one short. The usual cure is to leave one city out and read the others as differences from it.

## 10. The lab

> Run it yourself: `python code/rank_lab.py`

The script first checks the hand sums, and our rank against NumPy's on random matrices built with a known rank. Then it runs two experiments on made-up numbers with a fixed seed, so that we know the right answer.

**Experiment 1: does the limit hold?** We take the matrix from section 7 with a gap that goes from 1 down to $10^{-9}$. For each gap we nudge $b$ in 1,000 random directions, always by one part in a million, and record how many times larger the relative change in the weights is.

- The worst value should not be clearly above the condition number. If it is, suspect the code.
- If the worst value is close to it, the limit is really reached. If it stays far below, the limit is too gloomy for this matrix.
- If the middle value is close to the worst, an ordinary nudge does the damage, not just an unlucky one.

**Experiment 2: which rank do you mean?** The third column is the sum of the first two plus growing noise. Three counts are shown: ours, NumPy's default, and NumPy with `rtol=0.01`, which ignores directions weaker than 1% of the strongest. Look for the noise level where each count changes from 2 to 3. They need not agree. The default asks "is this more than rounding error?". The other asks "is this more than 1%?". Only you know how exact your data is.

## 11. Where it breaks

**Noise hides dependence.** A little noise makes the rank full, but the columns are not fine. Look at the condition number too.

**Units change the condition number.** Put one column in kilometres and another in millimetres and the stretches differ wildly, although no information is repeated. Scale the columns to a similar size first.

**Rank sees only straight-line relations.** With a column $x$ and a column $x^2$, the second is completely decided by the first. As soon as $x$ takes three different values, a column of ones, $x$ and $x^2$ are independent.

## Exercises

**1. By hand.** Reduce this matrix. Give its rank, its pivot columns, and two independent null directions.

$$
E = \begin{pmatrix}1&2&0&1\\ 2&4&1&3\\ 3&6&1&4 \end{pmatrix}
$$

(Answer: the reduced form has rows $[1, 2, 0, 1]$, $[0, 0, 1, 1]$ and zeros. The rank is 2, with pivots in columns 1 and 3. Null directions are $[-2, 1, 0, 0]$ and $[-1, 0, -1, 1]$.)

**2. None, one or many?** For the same matrix, take $b = [1, 3, 4]$ and then $b = [1, 3, 5]$. (Answer: many, because $b$ is column 4 itself. Then none, because row 3 is row 1 plus row 2, so its target would have to be 4.)

**3. Storage.** A 2000 x 500 matrix has rank 30. How many numbers do the two factors hold, and at what rank do they stop saving anything? (Answer: $30 \times 2500 = 75{,}000$ instead of $1{,}000{,}000$. The break-even rank is $1{,}000{,}000 / 2500 = 400$.)

**4. Changes no data can detect.** A model has a column of ones and one 0/1 column for each of two cities. Every flat is in one of the cities. The weights are $[10, 2, 5]$.

- Find every other weight vector with the same predictions.
- Can we know the base price? The weight of city 1? The difference between the cities?

(Answer: ones = city 1 + city 2, so the null direction is $[1, -1, -1]$ and the weights are $[10 + t,\ 2 - t,\ 5 - t]$. For example, $[12, 0, 3]$ also predicts 12 and 15. Only the difference can be known: $c = [0, 1, -1]$ gives $c \cdot n = 0$, and it is $-3$ in both. The other two change with $t$.)

## Check yourself

<details>
<summary>Two models have different weights and the same predictions on all your data. What do you know about the difference of the weights?</summary>

It is in the null space of the data matrix. If the weights really differ, the columns are dependent.
</details>

<details>
<summary>The rank is full, but the condition number is 100,000,000. Should you trust the single weights?</summary>

Not yet. An error in the targets could grow up to 100,000,000 times. First scale the columns, to see whether it is only a matter of units.
</details>

## Summary

- Vectors are independent when only zero coefficients give zero. Different directions are not enough.
- The rank is the number of pivots. It counts independent columns, and also independent rows.
- Every null direction is a change of the weights that your data cannot detect. A single weight may then mean nothing, while some combinations still do.
- $Aw = b$ has a solution when $b$ is in the span of the columns, and only one when the columns are independent.
- On a computer, "dependent" is a matter of degree. The condition number says how much an error can grow.

**Next: [2.18 Least Squares: The Best Wrong Answer](18-least-squares.md).** Most real targets are outside the span of the columns, so no weights hit them all. We find the ones that come closest, using nothing but right angles.

## Further reading

- Gilbert Strang, [Linear Algebra, 18.06](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), MIT OpenCourseWare. Free lectures.
- Nick Higham, [What Is a Condition Number?](https://nhigham.com/2020/03/19/what-is-a-condition-number/)
- Nick Higham, [Seven Sins of Numerical Linear Algebra](https://nhigham.com/2022/10/11/seven-sins-of-numerical-linear-algebra/). Number 6 is the example mentioned in section 9: a determinant of 1 and a matrix that is nearly singular.
