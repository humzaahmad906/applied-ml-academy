# 2.3 A Matrix Is a Map

So far a vector was a point or an arrow. A model has to do something with those arrows: turn 64 pixel values into 10 scores, or two house features into a price. The tool for that is a **matrix**, a grid of numbers with rows and columns. Most courses start with the rule for multiplying matrices. We start with what a matrix does to an arrow, and the rule falls out.

By the end you will be able to:

- write down a matrix from where two arrows land
- derive the row-times-column rule instead of remembering it
- show on paper that two linear layers in a row are one layer
- use the determinant to say whether a 2×2 map can be undone (optional)

**You need:** linear combinations ([lesson 2.1](01-vectors.md)) and the dot product ([lesson 2.2](02-dot-products.md)). **Time:** about 2 hours with the lab.

The code is in [`code/matrix_maps_lab.py`](../code/matrix_maps_lab.py). It uses only NumPy.

## 1. The problem: two layers that are one

A **linear layer** is the most common part of a neural network. It takes a vector $x$, multiplies it by a matrix of weights $W$, and adds a vector $b$, called the bias:

$$
y = Wx + b
$$

Suppose a model with one such layer is not accurate enough, so we put a second layer after the first. More weights, so surely a more capable model? Here is a tiny version. The first layer is

$$
W_1 = \begin{bmatrix}1&1\\ 1&-1\end{bmatrix}, \quad b_1 = \begin{bmatrix}1\\ 0\end{bmatrix}
$$

and the second is

$$
W_2 = \begin{bmatrix}2&0\\ 1&1\end{bmatrix}, \quad b_2 = \begin{bmatrix}0\\ 3\end{bmatrix}
$$

Send $x = [2, 1]$ through both:

- after layer 1: output one is $x_1 + x_2 + 1$ and output two is $x_1 - x_2$, so $[4, 1]$
- after layer 2: $[2 \times 4,\; 4 + 1 + 3] = [8, 8]$

Now try this single layer on the same input:

$$
W = \begin{bmatrix}2&2\\ 2&0\end{bmatrix}, \quad b = \begin{bmatrix}2\\ 4\end{bmatrix}
$$

It gives $[6 + 2,\; 4 + 4] = [8, 8]$, the same answer. It agrees with the pair for every $x$ there is. The two layers hold 12 numbers, the single one holds 6, and the 12 can compute nothing that the 6 cannot.

Why must that $W$ and $b$ exist? To answer, we need to know what "multiply by a matrix" means.

## 2. What "linear" means

A **map** is a rule that turns a vector $x$ into another vector, $T(x)$. A map is **linear** if it keeps two promises, for all vectors $u$ and $v$ and every number $c$:

1. **It keeps sums.** $T(u + v) = T(u) + T(v)$. Add first and then map, or map first and then add: same result.
2. **It keeps scaling.** $T(c\,u) = c\,T(u)$. An arrow three times as long lands three times as far out.

Three rules that break them:

- **A shift**, $T(x) = x + 1$ on single numbers. $T(1) + T(1) = 4$, but $T(1 + 1) = 3$.
- **Squaring**, $T(x) = x^2$. $T(2) = 4$, but $2\,T(1) = 2$.
- **Cutting off negatives**, $T(x) = \max(0, x)$. $T(-1) + T(1) = 1$, but $T(-1 + 1) = 0$.

Two facts follow at once. **Zero stays put:** take $c = 0$ in the second promise.

And **a straight line stays straight, with even spacing.** Points on a line can be written $p + t\,d$, where $p$ is a start, $d$ a direction and $t$ any number. Then

$$
T(p + t\,d) = T(p) + T(t\,d) = T(p) + t\,T(d)
$$

The result is again a start plus $t$ times a direction, so it is a line, and equal steps in $t$ still give equal steps. (If $T(d) = 0$, the whole line falls onto one point. Section 7 meets that case.)

So a linear map can turn, stretch, slant or flatten graph paper, but the grid lines stay straight, parallel and evenly spaced.

## 3. The columns are where the axes land

In two dimensions, the **axis arrows** are $e_1 = [1, 0]$ and $e_2 = [0, 1]$. Any vector is a mix of them:

$$
x = \begin{bmatrix}x_1\\ x_2\end{bmatrix} = x_1 e_1 + x_2 e_2
$$

Apply a linear map, using one promise per line:

$$
\begin{aligned}
T(x) &= T(x_1 e_1 + x_2 e_2) \\
&= T(x_1 e_1) + T(x_2 e_2) && \text{it keeps sums} \\
&= x_1\,T(e_1) + x_2\,T(e_2) && \text{it keeps scaling}
\end{aligned}
$$

If you know where the two axis arrows land, you know where **every** vector lands. So those two landing places are all we need to store. Put them side by side as the columns of a grid. That grid is the matrix.

Suppose $e_1$ lands on $[2, 1]$ and $e_2$ lands on $[1, 3]$. Then

$$
A = \begin{bmatrix}2&1\\ 1&3\end{bmatrix}
$$

and "multiply $A$ by $x$" means: take $x_1$ of the first column and $x_2$ of the second. For $x = [1, 2]$:

$$
Ax = 1 \begin{bmatrix}2\\ 1\end{bmatrix} + 2 \begin{bmatrix}1\\ 3\end{bmatrix} = \begin{bmatrix}4\\ 7\end{bmatrix}
$$

You did this sum in lesson 2.1. A matrix times a vector is a linear combination of the columns.

![A square grid before and after the map A. The unit square becomes a slanted parallelogram.](../images/matrix-map-grid.svg)

Before the map, the point $[1,2]$ is one step along the first arrow and two along the second. After it, the same is true of the new arrows.

### The same answer by rows

The top number of the answer was $1 \times 2 + 2 \times 1 = 4$. That is the dot product of the **top row** of $A$ with $x$. The bottom one is the bottom row with $x$: $[1, 3] \cdot [1, 2] = 7$.

So there are two ways to read $Ax$:

- **By columns:** a mix of the columns, with $x$ as the recipe. Column $j$ says what input $j$ adds to every output.
- **By rows:** a list of dot products. Row $i$ says what output $i$ looks for in the input.

In a classifier with 64 pixels and 10 classes, a row holds the 64 weights that make one class score. A column holds the 10 effects of one pixel, one on each class.

### Any size

Nothing above needed two dimensions. With $n$ inputs there are $n$ axis arrows, and each lands on a list of $m$ numbers. So the matrix has $n$ columns of $m$ numbers. Its **shape** is $(m, n)$: rows first, then columns. **A matrix of shape $(m, n)$ takes $n$ numbers and gives $m$.** That is why a layer's weights have shape (outputs, inputs) in this course.

It also works the other way round. Mixing columns keeps both promises, since a recipe of $u_j + v_j$ parts of each column is the mix for $u$ plus the mix for $v$. So any grid of numbers is a linear map, and "matrix" and "linear map" are two names for one thing, once the axes are chosen.

## 4. Write a matrix from a picture

Ask where $[1,0]$ goes and where $[0,1]$ goes, and write the answers as columns.

| What we want | $e_1$ lands on | $e_2$ lands on | Matrix |
|---|---|---|---|
| Stretch sideways by 2 | $[2,0]$ | $[0,1]$ | $\begin{bmatrix}2&0\\ 0&1\end{bmatrix}$ |
| Quarter turn, anticlockwise | $[0,1]$ | $[-1,0]$ | $\begin{bmatrix}0&-1\\ 1&0\end{bmatrix}$ |
| Mirror left and right | $[-1,0]$ | $[0,1]$ | $\begin{bmatrix}-1&0\\ 0&1\end{bmatrix}$ |
| Slant to the right (a **shear**) | $[1,0]$ | $[1,1]$ | $\begin{bmatrix}1&1\\ 0&1\end{bmatrix}$ |
| Change nothing (the **identity**, $I$) | $[1,0]$ | $[0,1]$ | $\begin{bmatrix}1&0\\ 0&1\end{bmatrix}$ |

For a turn by any angle $\theta$, $e_1$ lands on $[\cos\theta, \sin\theta]$, by the definition of cosine and sine. $e_2$ is a quarter turn ahead, on $[-\sin\theta, \cos\theta]$. Those are the columns.

### When the arrows are not the axes

Often you know where two *other* arrows land. Say a linear map sends $[1,1]$ to $[3,4]$ and $[1,-1]$ to $[1,-2]$. What is its matrix?

Build the axis arrows from what you have:

$$
e_1 = \tfrac12\big([1,1] + [1,-1]\big), \qquad e_2 = \tfrac12\big([1,1] - [1,-1]\big)
$$

The map is linear, so the same recipe works on the outputs:

$$
T(e_1) = \tfrac12\big([3,4] + [1,-2]\big) = [2,1], \qquad T(e_2) = \tfrac12\big([3,4] - [1,-2]\big) = [1,3]
$$

The columns are $[2,1]$ and $[1,3]$. It is $A$ again.

This works for any two arrows that do not lie on one line. If they do, no mix of them reaches the other directions, and you cannot know what the map does there ([lesson 2.17](../intermediate/17-rank.md)).

## 5. One map after another

Now do two maps in a row: first $B$, then $A$. The result is $A(Bx)$. Both steps keep sums and scaling, so the combination does too. That means it has a matrix, called $AB$, and we find it the usual way: see where the axes land.

Column $j$ of $B$ is $b_j$, the place where $B$ puts $e_j$. Then $A$ moves it to $A b_j$. Therefore

$$
AB = \begin{bmatrix}A b_1&A b_2&\cdots\end{bmatrix}
$$

**Column $j$ of $AB$ is $A$ times column $j$ of $B$.** Now read a single entry. From section 3, entry $i$ of $A b_j$ is row $i$ of $A$ dotted with $b_j$. So

$$
(AB)_{ij} = \sum_k A_{ik} B_{kj}
$$

(The sign $\sum_k$ means: put $k = 1$, then $k = 2$, and so on to the last one, and add up the results.)

That is the row-times-column rule. It is the only rule for which "multiply the matrices" means "do one map, then the other".

The shapes follow too. If $B$ gives $n$ numbers, $A$ must take $n$ numbers:

$$
(m, n)\ \text{times}\ (n, p) \;\to\; (m, p)
$$

### Order matters

$AB$ means **$B$ first**, because $B$ is next to the $x$. Read products from right to left.

Take the quarter turn $R$ and the sideways stretch $S$ from the table.

**$SR$: turn, then stretch.** The columns of $R$ are $[0,1]$ and $[-1,0]$. The stretch doubles the first number of each: $[0,1]$ and $[-2,0]$.

**$RS$: stretch, then turn.** The columns of $S$ are $[2,0]$ and $[0,1]$. A quarter turn sends $[a, b]$ to $[-b, a]$, so they become $[0,2]$ and $[-1,0]$.

$$
SR = \begin{bmatrix}0&-2\\ 1&0\end{bmatrix}, \qquad
RS = \begin{bmatrix}0&-1\\ 2&0\end{bmatrix}
$$

They differ, and $e_1$ shows why. Turn first, and it points up, where a sideways stretch does nothing to it. Stretch first, and it is already twice as long when it turns.

What you *may* change is the bracketing. $(AB)C$ and $A(BC)$ are the same matrix, because both mean "do $C$, then $B$, then $A$". The amount of work can be very different, though, as lesson 2.4 shows.

## 6. Back to the two layers

With a bias, zero lands on $b$ instead of staying put. So the layer is a linear map followed by a **shift**. The proper name is an **affine** map, though everyone says "linear layer".

Put two of them in a row:

$$
\begin{aligned}
y &= W_2\,(W_1 x + b_1) + b_2 \\
&= W_2 (W_1 x) + W_2 b_1 + b_2 && W_2 \text{ keeps sums} \\
&= (W_2 W_1)\,x + (W_2 b_1 + b_2) && \text{definition of the product}
\end{aligned}
$$

That is one layer, with weights $W = W_2 W_1$ and bias $b = W_2 b_1 + b_2$. Check it on the opening example, by columns:

- Column 1 of $W_1$ is $[1,1]$, and $W_2$ sends it to $[2 \times 1,\; 1 + 1] = [2, 2]$.
- Column 2 is $[1,-1]$, and $W_2$ sends it to $[2,\; 1 - 1] = [2, 0]$.
- For the bias, $W_2 [1, 0] = [2, 1]$, plus $[0, 3]$ gives $[2, 4]$.

Those are the numbers from section 1. A third layer then merges with the merged pair, and so on. **A hundred linear layers in a row can compute nothing that a single one cannot.**

Two things this does *not* say:

- That both **learn** the same way. The weights are arranged differently, so the training steps differ.
- That the stack can reach **every** single layer. If the middle is narrow, say 64 inputs to 5 numbers to 10 outputs, everything must squeeze through 5 numbers. Lesson 2.17 gives this limit a name: rank. It is used on purpose to shrink a trainable update ([lesson 7.31](../../07-llm-applications/advanced/31-lora.md)).

### What stops the collapse

Put something between the layers that is not affine. A common choice is $\max(0, x)$ on each number, known as **ReLU**. We saw in section 2 that it breaks the promises, so $W_2$ can no longer be pulled through.

One example shows that something new appears. Take one input $x$, a first layer giving $[x, -x]$, a ReLU, and a second layer that adds the two numbers:

$$
\max(0, x) + \max(0, -x) = |x|
$$

No single layer $wx + b$ can do this. An affine map keeps midpoints: the output at the middle of two inputs is the middle of the two outputs. Check $x = -1$ and $x = 1$. The outputs are 1 and 1, so the middle should be 1. But $|0| = 0$. The line has been bent. Keep this midpoint check: you can run it on any function without looking inside. What many such bends can build belongs to course 5.

## 7. How much does it stretch? The determinant (optional)

> Optional, go deeper. You can skip this now. You need it before lesson 2.19 (Eigenvalues).

Take the square with corners $[0,0]$, $[1,0]$, $[1,1]$, $[0,1]$. Its area is 1. After a map with columns $[a, c]$ and $[b, d]$, it becomes a parallelogram with those two arrows as sides. What is its area?

Draw a box around it, with width $a + b$ and height $c + d$ (all four positive, with the second arrow to the left of the first). The parallelogram is the box minus the parts outside it:

- two triangles with sides $a$ and $c$: together $ac$
- two triangles with sides $b$ and $d$: together $bd$
- two small rectangles of size $b$ by $c$: together $2bc$

$$
(a + b)(c + d) - ac - bd - 2bc = ad - bc
$$

This number is the **determinant**:

$$
\det \begin{bmatrix}a&b\\ c&d\end{bmatrix} = ad - bc
$$

For our $A$, the box is $3 \times 4 = 12$. Take away $ac = 2$, $bd = 3$ and $2bc = 2$. That leaves 5, and the formula agrees: $6 - 1 = 5$.

The grid stays even, so every square is stretched by the same amount. Any other shape can be filled with tiny squares, so its area grows 5 times too.

**The sign.** Mirror left and right: $\det = (-1)(1) - 0 = -1$. The area is unchanged, but the sheet has been turned over. A minus sign means "flipped", so we call it a *signed* area.

**Products.** Do $B$ and then $A$, and areas are multiplied by $\det B$ and then by $\det A$. So $\det(AB) = \det A \cdot \det B$. Check: $\det R = 1$, $\det S = 2$, and both $SR$ and $RS$ have determinant 2.

### Undoing a map

The map that undoes $A$ is called its **inverse**, $A^{-1}$. For a 2×2 matrix:

$$
A^{-1} = \frac{1}{ad - bc} \begin{bmatrix}d&-b\\ -c&a\end{bmatrix}
$$

Check it by multiplying that grid by $A$: you get $ad - bc$ on the diagonal and 0 elsewhere, and the division leaves the identity.

For our $A$, undo $[4, 7]$: $\frac15 [3 \times 4 - 7,\; -4 + 2 \times 7] = \frac15 [5, 10] = [1, 2]$.

If the determinant is 0, the formula divides by zero, and the picture says why. Take

$$
N = \begin{bmatrix}1&2\\ 2&4\end{bmatrix}, \qquad \det N = 4 - 4 = 0
$$

Both columns lie on the line through $[1,2]$, so the whole plane is squashed onto that line. The input $[1,0]$ lands on $[1,2]$. So does $[3,-1]$, because $3[1,2] - [2,4] = [1,2]$. Given only $[1,2]$, you cannot say which input it came from. **The information is gone**, and no later layer can bring it back.

In more dimensions the determinant measures volume in the same way. It exists only for square matrices.

## 8. Build it

Multiplying by a vector, both ways:

```python
def apply_by_columns(A, x):
    result = np.zeros(A.shape[0])
    for j in range(A.shape[1]):
        result += x[j] * A[:, j]              # x[j] of column j
    return result


def apply_by_rows(A, x):
    return np.array([sum(A[i, k] * x[k] for k in range(A.shape[1]))
                     for i in range(A.shape[0])])
```

The product needs three loops, the innermost one doing the adding:

```python
def matmul(A, B):
    if A.shape[1] != B.shape[0]:
        raise ValueError(f"inner sizes differ: {A.shape} and {B.shape}")
    C = np.zeros((A.shape[0], B.shape[1]))
    for i in range(A.shape[0]):
        for j in range(B.shape[1]):
            for k in range(A.shape[1]):
                C[i, j] += A[i, k] * B[k, j]
    return C
```

And merging a list of layers, straight from section 6:

```python
def collapse(layers):
    W, b = layers[0]
    for W_next, b_next in layers[1:]:
        W, b = matmul(W_next, W), apply_by_rows(W_next, b) + b_next
    return W, b
```

The new weights go on the **left**, because the new layer comes later. With square layers, the wrong order raises no error and gives a different map.

**Is it correct?** The script checks the main hand sums with `np.allclose`, then compares `matmul` with NumPy's own `@` on random matrices of unequal sizes. If anything disagrees, it stops with an error.

### At work

You will write `A @ x` and `A @ B`, which run in fast compiled code. Three habits:

- **`*` is not `@`.** `A * B` multiplies matching entries. For two square matrices both run and give different answers.
- **Do not use `np.linalg.inv` just to solve $Ax = y$.** Use `np.linalg.solve(A, y)`, which works on the equations directly.
- **Do not test a computed determinant with `== 0`.** (optional, section 7) NumPy finds it by a [factorisation](https://numpy.org/doc/stable/reference/generated/numpy.linalg.det.html) with rounded numbers, so a value that should be zero can come out as a tiny one. Lesson 2.17 has a better test.

## 9. The lab: does depth add anything?

**What is compared.** The same stack of five random layers (8 inputs, middle layers of 8, 3 outputs), with and without a ReLU between them. Weights and inputs are random with a fixed seed. No training is needed: the claim covers all layers and inputs.

**Two tests.**

1. **Collapse.** Merge the five layers with `collapse`. Send 1,000 random inputs through the stack and through the merged layer. Record the largest difference in any output.
2. **Midpoint.** Take pairs of inputs. Compare the output at the middle with the middle of the outputs, and record the largest gap.

> Run it yourself: `python code/matrix_maps_lab.py`

**How to read it.**

- *Without ReLU,* both numbers should be of rounding size, tiny next to the outputs themselves. If one is not, suspect the order of a product.
- *With ReLU,* the merged layer is wrong, because `collapse` ignores the ReLU. The midpoint gap should be far above rounding size.
- *A small midpoint gap with ReLU* does not prove the network is affine. If no ReLU switches on or off between the two inputs, the network is affine on that stretch. The script therefore repeats the test on pairs that lie very close together. Compare the shares of pairs with a visible gap. A test that never crosses a bend cannot see that there are any.

## 10. Where it breaks

- **Most of the world is not linear.** Twice the study hours does not give twice the marks.
- **A map to fewer numbers always loses something.** A matrix with more columns than rows sends some nonzero input to zero.
- **A small determinant is not a warning of trouble by itself.** (optional, section 7) Shrinking everything by 0.1 in ten dimensions has determinant $0.1^{10}$, one in ten billion, yet it is undone perfectly by multiplying by 10. What matters is whether some directions are squashed much more than others (lesson 2.17).
- **Some books and libraries use rows for examples.** Then the product is written $xW^T$, which is the subject of the next lesson.

## Exercises

**1. From arrows to matrix.** A linear map sends $[1,0]$ to $[3,1]$ and $[0,1]$ to $[-1,2]$. Write its matrix and find where $[2,3]$ lands. (Optional: find the determinant.)

<details>
<summary>Answer</summary>

The matrix has rows $[3,-1]$ and $[1,2]$. $[2,3]$ lands on $2[3,1] + 3[-1,2] = [3, 8]$. The determinant is $3 \times 2 - (-1) \times 1 = 7$.
</details>

**2. Can it be undone? (optional, section 7)** For which value of $k$ can $\begin{bmatrix}2&3\\ 4&k\end{bmatrix}$ not be undone? For that $k$, find a nonzero input that lands on zero.

<details>
<summary>Answer</summary>

$2k - 12 = 0$, so $k = 6$. The second column is then 1.5 times the first, so $[3,-2]$ gives $3[2,4] - 2[3,6] = [0,0]$.
</details>

**3. Two arrows, not the axes.** A linear map sends $[1,2]$ to $[4,7]$ and $[1,1]$ to $[3,4]$. Find its matrix.

<details>
<summary>Answer</summary>

$e_2 = [1,2] - [1,1]$, so it lands on $[4,7] - [3,4] = [1,3]$. $e_1 = [1,1] - e_2$, so it lands on $[3,4] - [1,3] = [2,1]$. The matrix is $A$ from this lesson.
</details>

**4. Harder.** A colleague says: "Our network has a ReLU, but after training every number that enters the ReLU is positive on all our data." What does the network compute on that data, and what could you replace it with? What is the risk?

<details>
<summary>Answer</summary>

For positive numbers ReLU changes nothing, so on that data the network is one affine layer, $W_2 W_1 x + W_2 b_1 + b_2$, and that could replace it. The risk is new data: an input that makes one of those numbers negative switches a ReLU off, and the two models can then disagree.
</details>

## Check yourself

<details>
<summary>In ABx, which map is done first, and why must the inner sizes agree?</summary>

$B$ first, as it is next to $x$. Its outputs are $A$'s inputs, so $A$ must have as many columns as $B$ has rows.
</details>

## Summary

- A linear map keeps sums and scaling. That forces it to be a matrix whose columns are where the axes land.
- $Ax$ is a mix of the columns, and also a list of dot products with the rows.
- $AB$ means "$B$, then $A$". The row-times-column rule follows from that, and so does the fact that order matters.
- Affine layers in a row merge into one: $W = W_2 W_1$, $b = W_2 b_1 + b_2$. A bend between them stops it.
- The 2×2 determinant $ad - bc$ is the signed change in area. Zero means the map cannot be undone. (optional, section 7)

**Next: [2.4 Batches, Shapes and Einsum](04-batches-and-einsum.md).** Real code pushes thousands of examples through a layer at once, stored as rows. One forgotten transpose there gives wrong answers with no error at all.

## Further reading

- [Linear transformations and matrices](https://www.3blue1brown.com/lessons/linear-transformations), 3Blue1Brown. Sections 3 and 4 in moving pictures.
- [MIT 18.06 Linear Algebra](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/), Gilbert Strang. A full course with video lectures.
