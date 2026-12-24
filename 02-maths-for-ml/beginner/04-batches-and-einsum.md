# 2.4 Batches, Shapes and Einsum

[Lesson 2.3](03-matrices-as-maps.md) sent one vector through a layer. Real code sends hundreds at once, stored in one array. The maths does not change, but the bookkeeping does, and that is where many bugs live. The dangerous ones raise no error. The code runs, the numbers look like numbers, and they are wrong.

By the end you will be able to:

- derive why a batch goes through a layer as $XW^T$
- say what every axis of an array means (optional: read `@` on arrays with three or more axes)
- find the silent bug of $(n,)$ against $(n, 1)$
- turn a sentence into an `einsum` string (optional)
- count the multiplications in a product and choose the cheaper order (optional)

**You need:** lesson 2.3, and lesson 1.12 (Broadcasting). **Time:** about 2 hours with the lab.

The code is in [`code/batches_lab.py`](../code/batches_lab.py). It uses only NumPy.

## 1. The problem: no error, wrong answer

A layer has two inputs and two outputs. Its weights are

$$
W = \begin{bmatrix}2&1\\ 0&3\end{bmatrix}
$$

For the input $x = [1, 2]$ the answer is $Wx = [2 + 2,\; 0 + 6] = [4, 6]$.

Now we have three examples. We store them the usual way, one per row, like a table:

$$
X = \begin{bmatrix}1&2\\ 0&1\\ 3&1\end{bmatrix}
$$

`W @ X` fails, because $W$ takes two numbers and the columns of $X$ have three. So we swap the two and write `X @ W`. The shapes are $(3, 2)$ and $(2, 2)$, the inner sizes agree, and it runs. The first row of the result is

$$
[1 \times 2 + 2 \times 0,\;\; 1 \times 1 + 2 \times 3] = [2, 7]
$$

It should be $[4, 6]$. Nothing warned us. The result even has the shape we wanted, three rows of two.

If $W$ had shape $(5, 2)$, `X @ W` would have stopped with an error. The bug could hide only because $W$ is square. Square weight matrices are common in real networks, so this happens to working engineers, not only to beginners.

A model *trained* with `X @ W` from the start would be fine. It would simply learn the transpose. The bug bites when two pieces of code disagree: weights loaded from another library, or a formula copied from a paper that uses columns.

## 2. Why the transpose appears

The **transpose** $W^T$ swaps rows and columns: $(W^T)_{dk} = W_{kd}$. We need one fact about it.

**The transpose of a product is the product of the transposes in reverse order**, $(AB)^T = B^T A^T$. Take one entry and follow the definitions:

$$
\begin{aligned}
\big((AB)^T\big)_{ij} &= (AB)_{ji} && \text{transpose swaps the indices} \\
&= \textstyle\sum_k A_{jk} B_{ki} && \text{row times column} \\
&= \textstyle\sum_k (B^T)_{ik} (A^T)_{kj} && \text{transpose, and swap the two numbers} \\
&= (B^T A^T)_{ij}
\end{aligned}
$$

Now the batch. Row $n$ of $X$ is example $x_n$ lying on its side, $x_n^T$. We want row $n$ of $Y$ to be the answer $y_n = W x_n$, also on its side:

$$
y_n^T = (W x_n)^T = x_n^T W^T
$$

Every row of $X$ is multiplied on the right by the same $W^T$. Stack the rows and you have

$$
\boxed{\,Y = X W^T + b\,}
$$

The bias $b$ has one number per output, and broadcasting adds it to every row. On our example, without a bias:

$$
X W^T = \begin{bmatrix}1&2\\ 0&1\\ 3&1\end{bmatrix} \begin{bmatrix}2&0\\ 1&3\end{bmatrix} = \begin{bmatrix}4&6\\ 1&3\\ 7&3\end{bmatrix}
$$

Row one is $[4, 6]$, as it should be. Row three is $[6 + 1,\; 0 + 3] = [7, 3]$.

So there are two ways to write one layer, and both are right:

| | One example | A batch |
|---|---|---|
| Formula | $y = Wx + b$ | $Y = XW^T + b$ |
| Input | $x$, a column of $D$ numbers | $X$, shape $(N, D)$ |
| Weights | $W$, shape $(K, D)$ | the same $W$, shape $(K, D)$ |
| Output | $K$ numbers | shape $(N, K)$ |

Here $N$ is the number of examples, $D$ the number of inputs and $K$ the number of outputs. PyTorch's `nn.Linear` follows this convention: it [stores the weights as (outputs, inputs)](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Linear.html) and computes $xA^T + b$ (checked 23 December 2026). Other code stores $(D, K)$ and writes `X @ W`. Neither is better. **Find out which one you are reading before you copy a line of it.**

## 3. Give every axis a name

An **axis** is one direction of an array: rows are axis 0 and columns axis 1. A shape such as $(64, 64)$ says how long each axis is. It does not say what the axis *means*, and that is the part that goes wrong.

So write shapes in letters. $X$ is $(N, D)$, examples by features. A product joins two axes and removes them, so ask: **what am I summing over?** Two products from the same $X$ show the difference:

- $X^T X$ has shape $(D, D)$. It sums over **examples**. Entry $(i, j)$ compares feature $i$ with feature $j$.
- $X X^T$ has shape $(N, N)$. It sums over **features**. Entry $(i, j)$ compares example $i$ with example $j$.

By hand, with the $X$ above:

$$
X^T X = \begin{bmatrix}10&5\\ 5&6\end{bmatrix}, \qquad
X X^T = \begin{bmatrix}5&2&5\\ 2&1&1\\ 5&1&10\end{bmatrix}
$$

The 10 in the first is $1^2 + 0^2 + 3^2$, column one with itself. The 10 in the second is $3^2 + 1^2$, row three with itself. The equal values mean nothing. You will meet $X^TX$ in least squares ([lesson 2.18](../intermediate/18-least-squares.md)) and PCA ([lesson 2.26](../advanced/26-pca.md)).

## 4. More than two axes (optional)

> Optional, go deeper: sections 4 to 7. You can go on with section 8. You need them in course 5, and lesson 2.20 uses one line of einsum.

A sentence is a list of words, and each word is a list of numbers. A batch of sentences therefore has three axes: $(N, T, D)$, for sentence, position in the sentence, and feature.

`@` handles this with one rule. **The last two axes are matrices. Everything before them is a stack.** The [NumPy page](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html) says the same: an array with more than two axes is "treated as a stack of matrices residing in the last two indexes and broadcast accordingly".

| Left | Right | Result | Meaning |
|---|---|---|---|
| $(N, T, D)$ | $(D, K)$ | $(N, T, K)$ | one shared matrix, used on every sentence |
| $(N, Q, D)$ | $(N, D, T)$ | $(N, Q, T)$ | matrix $n$ on the left with matrix $n$ on the right |

The first row is a layer applied at every position: `H @ W.T`. The second appears whenever two sets of vectors are compared inside each example, as attention does (course 6).

Two traps wait here.

**`.T` reverses all the axes.** On $(N, T, D)$ it gives $(D, T, N)$, not $(N, D, T)$. To swap only the last two, write `np.swapaxes(A, -1, -2)`.

**A stack of vectors looks like a matrix.** Suppose `A` holds one matrix per example, $(N, T, D)$, and `v` holds one vector per example, $(N, D)$. You want matrix $n$ times vector $n$. But `A @ v` sees two axes on `v` and treats it as **one** matrix of shape $(N, D)$, used for the whole stack. With different sizes you get an error. When $N = D$ it runs, mixes the examples together, and returns three axes where you wanted two. Write `(A @ v[:, :, None])[:, :, 0]`, which makes each vector a one-column matrix and then drops that column. NumPy 2.2 added [`np.matvec`](https://numpy.org/doc/stable/reference/generated/numpy.matvec.html) for this case. Or use the tool in the next section.

## 5. Einsum: say what you mean (optional)

Look again at one entry of the batched layer:

$$
Y_{nk} = \sum_d X_{nd}\, W_{kd}
$$

This has no transpose in it. It only says which numbers to multiply and what to add over. `einsum` lets you write exactly that:

```python
Y = np.einsum("nd,kd->nk", X, W)
```

Three rules cover almost everything:

1. **Before the arrow,** give each axis of each input a letter. The same letter means "these move together", so their lengths must match.
2. **After the arrow,** list the axes you want to keep, in the order you want them.
3. **A letter that is missing after the arrow is summed.**

In short: name the axes, and sum the missing ones. Work out one entry by hand, $n$ = first example and $k$ = second output:

$$
\sum_d X_{0d} W_{1d} = 1 \times 0 + 2 \times 3 = 6
$$

which is the 6 in $[4, 6]$. Notice that nobody had to remember a transpose. If you write `"nd,dk->nk"` by mistake, you are saying that $W$ is stored as $(D, K)$. That can still be false, but now the claim is visible on the page.

### From a sentence to a string

Go in three steps: write the letters of each input, decide which survive, put the survivors in order. The word **each** or **every** marks a letter to keep. The words **sum over** mark a letter to drop.

| Sentence | String |
|---|---|
| Sum each row of $A$ | `'ij->i'` |
| Transpose $A$ | `'ij->ji'` |
| For each example, the dot product of its two vectors | `'nd,nd->n'` |
| Compare every example with every example | `'nd,md->nm'` |
| Compare every feature with every feature, summed over examples | `'ni,nj->ij'` |
| For each example, its own matrix times its own vector | `'ntd,nd->nt'` |

The fourth needs two letters, $n$ and $m$, for the same kind of thing. With `'nd,nd->n'` the examples walk in step, so each meets only its partner. With $n$ and $m$ they walk freely, so each meets all.

Here is a longer one. *For every sentence, multiply each word's vector by that word's weight, and sum over the words.* The vectors are $(N, T, D)$, the weights $(N, T)$. We keep the sentence and the feature, and sum over words: `'ntd,nt->nd'`. With one sentence, two words $[1, 2]$ and $[3, 4]$, and weights 0.25 and 0.75:

$$
0.25\,[1, 2] + 0.75\,[3, 4] = [2.5, 3.5]
$$

**Always write the arrow.** Without it NumPy chooses the output for you: it sums repeated letters and puts the rest in [alphabetical order](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html). So `'nd,kd'` returns axes $k, n$, the transpose of what you wanted. It is the bug from section 1, back through another door.

## 6. What a product costs (optional)

To make $AB$ from shapes $(m, n)$ and $(n, p)$ we fill $m \times p$ entries, and each needs $n$ multiplications:

$$
\text{cost} = m \times n \times p
$$

For einsum with two inputs the rule is as short: **multiply the lengths of all the different letters.** A layer on a batch, `'nd,kd->nk'`, costs $N \times D \times K$.

(Libraries have cleverer methods and hardware does many multiplications at once, so this is a count of work, not a time.)

Lesson 2.3 said that $(AB)x$ and $A(Bx)$ are equal. Count them, for two $1000 \times 1000$ matrices and one vector:

- $(AB)x$: first $1000^3 = 1{,}000{,}000{,}000$ for $AB$, then $1000^2 = 1{,}000{,}000$ for the vector. Total **1,001,000,000**.
- $A(Bx)$: $1{,}000{,}000$ for $Bx$ and $1{,}000{,}000$ for the rest. Total **2,000,000**.

Same answer, about 500 times the work. The reason is what sits in the middle. $AB$ is a million numbers, while $Bx$ is only a thousand. **Keep the thing in the middle small.** Python reads `A @ B @ x` from left to right, which is the expensive way here. Write `A @ (B @ x)`.

### When merging does pay

Now send $N$ vectors through instead of one. With square matrices of size $n$:

- one after the other: $2Nn^2$
- merge first, then use $AB$: $n^3 + Nn^2$

Merging is cheaper when $n^3 + Nn^2 < 2Nn^2$. Take away $Nn^2$ from both sides and divide by $n^2$: $n < N$. So with more vectors than the matrix has rows, form the product once and reuse it. For one vector, never.

The opposite trick is to keep a matrix in two thin pieces. If $U$ is $1000 \times 20$ and $V$ is $20 \times 1000$, then $U(Vx)$ costs $20{,}000 + 20{,}000 = 40{,}000$ multiplications, and $(UV)x$ costs a million even after $UV$ is ready. [Lesson 2.25](../advanced/25-svd.md) finds such pieces for a given matrix.

### Einsum with three inputs

`np.einsum("ij,jk,k->i", A, B, x)` has three letters of length 1000. Done in one go, it visits every combination of $i$, $j$ and $k$, a billion of them. NumPy's `optimize` argument lets it work in pairs instead, but it is [off by default](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html) (checked 23 December 2026). Pass `optimize=True` with three or more inputs. `np.einsum_path` prints the order it would choose.

## 7. Build it (optional)

Rule 3 says "sum the missing letters", and the whole of einsum for two inputs is that sentence as a loop. Go through every combination of all the letters. For each, multiply one number from each input and add the result to the output entry named after the arrow.

```python
def einsum2(spec, A, B):
    inputs, out = spec.replace(" ", "").split("->")
    a, b = inputs.split(",")
    size = {}
    for letters, array in ((a, A), (b, B)):
        if len(letters) != array.ndim:
            raise ValueError(f"'{letters}' does not fit shape {array.shape}")
        for letter, length in zip(letters, array.shape):
            if size.setdefault(letter, length) != length:
                raise ValueError(f"'{letter}' has two lengths: {size[letter]} and {length}")

    result = np.zeros([size[letter] for letter in out])
    for values in itertools.product(*(range(n) for n in size.values())):
        at = dict(zip(size, values))              # for example {'n': 0, 'd': 1, 'k': 1}
        result[tuple(at[c] for c in out)] += (A[tuple(at[c] for c in a)]
                                              * B[tuple(at[c] for c in b)])
    return result
```

Read it with the cost rule in mind. The loop runs once for each combination, which is the product of all the lengths. The `setdefault` line is the shape check: the first time a letter appears it records the length, and later it must agree.

The script runs `einsum2` and `np.einsum` on eight strings, with arrays whose axes all have different lengths, and stops if any pair disagrees.

**At work,** use `@` for a plain product, where it is short and everyone can read it. Use `einsum` when there are three or more axes, or when you would need a transpose to make the shapes fit. PyTorch has [`torch.einsum`](https://docs.pytorch.org/docs/2.16/generated/torch.einsum.html) with the same strings.

## 8. The other silent bug: (n,) against (n, 1)

A model gives predictions of shape $(n, 1)$, one row per example. The true values are a plain list of shape $(n,)$. You want the mean squared error, so you write `np.mean((y - pred) ** 2)`.

Broadcasting lines shapes up from the right. The $(n,)$ counts as $(1, n)$. Against $(n, 1)$, both axes are stretched, and the difference has shape $(n, n)$: **every** true value minus **every** prediction.

Take a perfect model, with predictions 1, 2, 3 and true values 1, 2, 3. The loss should be 0. Instead:

$$
\begin{bmatrix}0&1&2\\ -1&0&1\\ -2&-1&0\end{bmatrix}
\qquad \text{mean of squares} = \frac{4 \times 1 + 2 \times 4}{9} = \frac{12}{9} \approx 1.33
$$

What would a model learn from this loss? Fix one prediction $p$. It is compared with all the true values $y_j$, whose mean is $\bar y$:

$$
\frac1n \sum_j (p - y_j)^2 = (p - \bar y)^2 + \frac1n \sum_j (y_j - \bar y)^2
$$

(Write $p - y_j$ as $(p - \bar y) - (y_j - \bar y)$ and square it. The cross term vanishes, because the gaps $y_j - \bar y$ add to zero.) The second part does not depend on $p$, so the loss is smallest at $p = \bar y$, for every example. The model is pushed to predict **the average for everyone**. The loss goes down during training, then stops, and it looks like a weak model rather than a bug.

The cure is one line before the loss:

```python
assert pred.shape == y.shape, (pred.shape, y.shape)
```

## 9. The lab: which bugs does a shape test catch?

"Check your shapes" is common advice. How far does it get you? The lab plants bugs on purpose and counts.

**What is compared.** Five correct lines and a broken version of each:

| Job | Planted bug |
|---|---|
| Layer on a batch | forgotten transpose |
| Compare examples | $X^TX$ in place of $XX^T$ |
| A matrix per example times a vector per example (section 4, optional) | `A @ v` |
| Squared error | $(n,)$ minus $(n, 1)$ |
| Make each row add to 1 | divide by the column sums |

**On which data.** Random arrays with a fixed seed, built twice: once with every length equal to 4, and once with all lengths different.

**How each is judged.** The script sorts each bug into one of four groups: it raised an error, it gave a wrong shape, it gave the right shape with wrong values, or it gave the right answer.

> Run it yourself: `python code/batches_lab.py`

**How to read it.**

- Compare the two size settings row by row. A bug that moves from "wrong values" to "error" or "wrong shape" was hidden only by equal sizes.
- A bug that stays at "right shape, wrong values" in both settings cannot be found from the shape of the result. Watch the last two rows. The mean turns an $(n, n)$ array into one number, just as it should turn an $(n,)$ array. Dividing by the wrong sums keeps the shape too. The first needs the `assert` from section 8. The second needs a check on values, such as "does each row add to 1?"
- If any row says "right answer", the test data was too special to show the bug. Data of all ones, or a symmetric $W$, would do that.

So the advice becomes sharper. **Test with a different length for every axis, and also compare the values with a slow version you trust.** Shape tests are cheap and worth having. They are not proof.

Optional, section 6: The script also counts the multiplications for $(AB)x$ and $A(Bx)$ and times both. The ratio of times need not match the ratio of counts, since memory and parallel work matter too. If the two times are close, raise `SIZE` and look again.

## 10. Where it breaks

- **Equal lengths.** A batch of 32 with 32 features hides mistakes. Do not test with round, equal sizes.
- **A batch of one.** An axis of length 1 broadcasts against anything, so a bug can pass every test on single examples and appear with the second one.
- **`squeeze()` with no axis.** It removes every axis of length 1. With a batch of one, it removes the batch as well. Name the axis: `squeeze(axis=1)`.
- **Einsum checks letters, not meanings.** (optional, section 5) If time and features have the same length, swapping $t$ and $d$ in the string runs without complaint.
- **Counting is not timing.** (optional, section 6) Two orders with the same count can take different times, and a product may fail for lack of memory before it is slow.

## Exercises

**1. By hand.** With $W$ and $X$ from section 1 and a bias $b = [1, -1]$, work out the output of the layer for all three examples.

<details>
<summary>Answer</summary>

Add $b$ to each row of $XW^T$: $[5, 5]$, $[2, 2]$, $[8, 2]$.
</details>

**2. Letters.** (optional, sections 5 and 6) `P` has shape $(N, D)$ and `C` has shape $(K, D)$: examples and cluster centres. Write the einsum for "the dot product of every example with every centre". What is the output shape and the cost?

<details>
<summary>Answer</summary>

`'nd,kd->nk'`, shape $(N, K)$, cost $N \times K \times D$. It is the linear layer again: a layer compares each input with each row of $W$.
</details>

**3. Sentence to string.** (optional, sections 5 and 6) Images are stored as $(N, H, W, C)$: image, height, width, colour. (a) "The average colour of each image." (b) "Mix the 3 colours of every pixel into one grey value, with weights $g$ of shape $(C,)$."

<details>
<summary>Answer</summary>

(a) `'nhwc->nc'`, then divide by $H \times W$, because einsum sums and does not average. (b) `'nhwc,c->nhw'`.
</details>

**4. Order.** (optional, sections 5 and 6) $A$ is $10 \times 1000$, $B$ is $1000 \times 5$, $C$ is $5 \times 1000$. Count both orders for $ABC$.

<details>
<summary>Answer</summary>

$(AB)C$: $10 \times 1000 \times 5 = 50{,}000$, then $10 \times 5 \times 1000 = 50{,}000$, total 100,000. $A(BC)$: $1000 \times 5 \times 1000 = 5{,}000{,}000$, then $10 \times 1000 \times 1000 = 10{,}000{,}000$, total 15,000,000. The first is 150 times cheaper.
</details>

**5. Harder.** A colleague's model has a training loss that falls and then sticks. Its predictions are nearly the same number for every example. Name one shape bug that would cause exactly this, and one check that would confirm it.

<details>
<summary>Answer</summary>

$(n,)$ against $(n, 1)$ in the loss, as in section 8. Print the shape of the difference inside the loss: it should be $(n,)$ or $(n, 1)$, not $(n, n)$. A second sign is that the repeated prediction is close to the mean of the targets. A weak model can also predict the mean, so check the shape before you decide.
</details>

## Check yourself

<details>
<summary>Why is there a transpose in the batch formula and none in the single one?</summary>

In a batch each example lies on its side as a row. Turning $y = Wx$ on its side gives $y^T = x^T W^T$.
</details>

<details>
<summary>(Optional.) What does 'bqd,btd->bqt' compute?</summary>

For each item $b$, the dot product of every vector $q$ from the first set with every vector $t$ from the second. $d$ is summed.
</details>

<details>
<summary>All shapes are right. Is the code right?</summary>

Not proven. Square matrices, equal lengths and sums over the wrong axis can all give the right shape with wrong values.
</details>

## Summary

- One example is $y = Wx + b$. A batch stored as rows is $Y = XW^T + b$, because transposing a product reverses its order.
- `@` works on the last two axes and treats the rest as a stack. (optional)
- Einsum: name the axes, keep the ones after the arrow, sum the missing ones. Always write the arrow. (optional)
- A product costs the lengths of all its letters multiplied together. Keep the middle result small. (optional)
- Equal lengths hide bugs. Test with different lengths, and check values as well as shapes.

**Next: [2.5 Derivatives](05-derivatives.md).** A layer is now one line of code, but somebody still has to find good weights for it. For that we need to know which way is down.

## Further reading

- [`numpy.einsum`](https://numpy.org/doc/stable/reference/generated/numpy.einsum.html). The full rules, including `...` for "any other axes".
- [Einsum is all you need](https://rockt.ai/2018/04/30/einsum), Tim Rocktäschel. More strings from deep learning models.
- [Broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html) in the NumPy guide.
