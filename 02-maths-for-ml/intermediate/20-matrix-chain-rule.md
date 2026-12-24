# 2.20 The Chain Rule with Matrices

A neural network is mostly one piece repeated many times: multiply by a weight matrix, add a bias, bend the result. To train it we need the gradient of the loss for every weight in every matrix. In this lesson we derive that gradient for one layer. The answer is three short lines.

By the end you will be able to:

- use the chain rule when many numbers feed into many others
- derive the gradients of a linear layer for its weights, its bias and its input
- do it for a whole batch, and get the $1/n$ right
- explain why nobody builds the full table of derivatives
- catch a gradient that has the right shape and the wrong values

**You need:** gradients and `numeric_gradient` ([2.7](../beginner/07-gradients.md)), the chain rule for single numbers ([2.6](../beginner/06-chain-rule-exp-log.md)), and the row and column conventions of [2.4](../beginner/04-batches-and-einsum.md). **Time:** about 2 hours with the lab.

The code is in [`code/matrix_chain_lab.py`](../code/matrix_chain_lab.py).

## 1. The problem

One layer, one example. The layer computes $y = Wx$, we want the output to be $t$, and the loss is half the squared error:

$$
W = \begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix}, \quad
x = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \quad
t = \begin{bmatrix} 1 \\ 7 \end{bmatrix}, \quad
L = \tfrac{1}{2}\lvert y - t \rvert^2
$$

The output is $y = [4, 6]$, the errors are $[3, -1]$, and the loss is $(9 + 1)/2 = 5$.

Somebody tells you the gradient is "the errors times the inputs". There are two ways to arrange that as a 2 by 2 table:

$$
G = \begin{bmatrix} 3 & 6 \\ -1 & -2 \end{bmatrix}
\qquad \text{or} \qquad
G' = \begin{bmatrix} 3 & -1 \\ 6 & -2 \end{bmatrix}
$$

Both have the shape of $W$. Both contain the same four numbers. NumPy will subtract either from $W$ without complaint. Take a step of 0.1 with each:

| Gradient used | New output | New errors | New loss |
|---|---|---|---|
| $G$ | [2.5, 6.5] | [1.5, -0.5] | 1.25 |
| $G'$ | [3.9, 5.8] | [2.9, -1.2] | 4.925 |

$G$ is right. But look at $G'$. The loss went *down* with it too, from 5 to 4.925. There is no error message, the shapes match, and training seems to work, only badly. Such a bug is costly, because it looks like a hard problem or a poor learning rate. Checking the shape is worth doing, but it is not enough. We need to know where each number comes from.

## 2. The chain rule with several routes

In lesson 2.6 there was one route from the input to the loss, and the rates along it multiply. In a layer, one input feeds *every* output, and every output affects the loss. So one input reaches the loss by several routes. Lesson 2.7 tells us what to do with them. For small moves, the changes simply add up:

$$
dL = \sum_i \frac{\partial L}{\partial y_i}\, dy_i
$$

Here $dy_i$ means a small change in output $i$. If the only thing we moved is input $x_j$, by a small $dx_j$, then each output moves by $dy_i = \frac{\partial y_i}{\partial x_j}\, dx_j$. Put that in and divide by $dx_j$:

$$
\boxed{\;\frac{\partial L}{\partial x_j} = \sum_i \frac{\partial L}{\partial y_i}\,\frac{\partial y_i}{\partial x_j}\;}
$$

**Multiply along each route, then add the routes.** Everything in this lesson is this one line.

The first factor appears so often that it gets a name. We write

$$
\delta_i = \frac{\partial L}{\partial y_i}
$$

and call $\delta$ (delta) the **error signal** at $y$. It has the same shape as $y$, and says how the loss reacts to each output. For $L = \frac{1}{2}\lvert y - t \rvert^2$ it is simply $\delta = y - t$. The half cancels the 2 from the square. The layer does not need to know the loss. It only needs $\delta$, whatever came after it.

## 3. The Jacobian, and why nobody builds it

The rates $\partial y_i / \partial x_j$ form a table, with one row for each output and one column for each input. This table is called the **Jacobian**, $J$. In it, the boxed rule is a matrix product. The sum runs over $i$, the *rows* of $J$, so the transpose appears:

$$
\frac{\partial L}{\partial x} = J^T \delta
$$

For $y = Wx$, output $i$ is $W_{i1}x_1 + W_{i2}x_2 + \dots$, so $\partial y_i / \partial x_j = W_{ij}$. The Jacobian is $W$ itself, which gives the first result for free:

$$
\boxed{\;\frac{\partial L}{\partial x} = W^T\delta\;}
$$

Now try the same for the weights. With $d$ inputs and $k$ outputs, $W$ has $k \times d$ entries. The Jacobian needs a row for each output and a column for each *weight*, so it has $k \times kd$ entries.

Take a layer with 1,000 inputs and 1,000 outputs. It has a million weights, and its Jacobian has $1{,}000 \times 1{,}000{,}000 = 10^9$ entries. At 4 bytes each, that is 4 GB, for one example. A batch of 64 has 64 times as many outputs and needs 256 GB.

And almost all of it is zeros. Output $i$ uses only row $i$ of $W$, so each row of the Jacobian has 1,000 useful entries out of a million.

We never wanted that table. We want $J^T\delta$, which has only a million entries. So we work out the product directly, on paper, and let the zeros disappear before we write any code.

## 4. The gradient for the weights

Pick one weight, $W_{ab}$. It sits in row $a$ and column $b$. Which outputs contain it?

$$
y_i = \sum_j W_{ij}x_j
$$

**Step 1.** Only $y_a$ uses row $a$. Inside $y_a$, the weight appears once, multiplied by $x_b$. So

$$
\frac{\partial y_i}{\partial W_{ab}} =
\begin{cases} x_b & \text{if } i = a \\ 0 & \text{otherwise} \end{cases}
$$

**Step 2.** Put this into the rule for routes. The sum over $i$ has one term that is not zero:

$$
\frac{\partial L}{\partial W_{ab}} = \sum_i \delta_i\,\frac{\partial y_i}{\partial W_{ab}} = \delta_a\,x_b
$$

**Step 3.** Entry $(a, b)$ is "entry $a$ of $\delta$ times entry $b$ of $x$". A table built that way is a column times a row, called an **outer product**:

$$
\boxed{\;\frac{\partial L}{\partial W} = \delta\,x^T\;}
$$

The rule in words: **a weight's gradient is the error signal at its output times the value at its input.** A weight whose input was zero had no part in the result, so its gradient is zero.

This settles section 1. In $W$, rows belong to outputs and columns to inputs. So the errors run down the rows and the inputs run across the columns, which is $G$. $G'$ is $x\,\delta^T$, with the two roles swapped.

**The bias.** For $y = Wx + b$, moving $b_a$ moves $y_a$ by the same amount and nothing else. The rate is 1, so $\partial L/\partial b = \delta$.

## 5. Work it out by hand

Now a layer that is not square, with 3 inputs and 2 outputs:

$$
W = \begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & -1 \end{bmatrix}, \quad
x = \begin{bmatrix} 1 \\ 2 \\ 1 \end{bmatrix}, \quad
t = \begin{bmatrix} 1 \\ 2 \end{bmatrix}
$$

**Forward.** $y_1 = 1 + 0 + 2 = 3$ and $y_2 = 0 + 2 - 1 = 1$. The error signal is $\delta = [3 - 1,\ 1 - 2] = [2, -1]$, and $L = (4 + 1)/2 = 2.5$.

**Weights.** Each row is one entry of $\delta$ times all of $x$:

$$
\delta x^T = \begin{bmatrix} 2 \times [1, 2, 1] \\ -1 \times [1, 2, 1] \end{bmatrix}
= \begin{bmatrix} 2 & 4 & 2 \\ -1 & -2 & -1 \end{bmatrix}
$$

**Input.** Each entry is a column of $W$ dotted with $\delta$:

$$
W^T\delta = \begin{bmatrix} 1 \times 2 + 0 \times (-1) \\ 0 \times 2 + 1 \times (-1) \\ 2 \times 2 + (-1) \times (-1) \end{bmatrix}
= \begin{bmatrix} 2 \\ -1 \\ 5 \end{bmatrix}
$$

![Input 3 reaches the loss through both outputs. Weight W12 reaches it only through output 1](../images/routes.svg)

Input $x_3$ has two routes, so two products are added. Weight $W_{12}$ has only one.

**Check one entry.** The gradient says $W_{12}$ has slope 4. Raise it from 0 to 0.1. Then $y_1 = 3.2$, and the loss is $(2.2^2 + 1)/2 = 2.92$. It rose by 0.42. The slope predicts $4 \times 0.1 = 0.4$, and the other 0.02 comes from the curve, because the step was not tiny.

**Why do we want the gradient for $x$?** Nobody changes the data. But in a network, the input of this layer is the *output* of the layer before it. So $W^T\delta$ is the error signal that the earlier layer needs.

## 6. Functions that act entry by entry

After the linear step, a network applies a function to each number separately, such as the sigmoid: $a_i = \sigma(z_i)$.

Output $i$ depends only on input $i$. The Jacobian is zero except on its diagonal, where it holds the slopes $\sigma'(z_i)$. Multiplying by a diagonal matrix just scales each entry, so there is again no reason to build it:

$$
\frac{\partial L}{\partial z} = \delta_a \odot \sigma'(z)
$$

Here $\delta_a$ is the error signal at $a$, and $\odot$ means entry by entry, which is `*` in NumPy.

**Example.** Take $z = [0, \ln 3]$ with targets $[0, 1]$. The sigmoid gives $a = [0.5, 0.75]$, because $1/(1 + 1/3) = 0.75$. The slopes $a(1-a)$ are $[0.25, 0.1875]$. The error signal at $a$ is $[0.5, -0.25]$. So the signal at $z$ is

$$
[0.5 \times 0.25,\ -0.25 \times 0.1875] = [0.125, -0.046875]
$$

If $z$ came from a linear layer with input $x = [1, 2]$, that layer now has all it needs. Its weight gradient is this signal times $x^T$:

$$
\begin{bmatrix} 0.125 & 0.25 \\ -0.046875 & -0.09375 \end{bmatrix}
$$

That is the whole method. Go forward and keep the values. Then come back from the loss, turning the signal at the output of each step into the signal at its input. Doing this for a deep network is called backpropagation, and course 5 builds it.

## 7. A whole batch

From lesson 2.4, a batch $X$ has one example in each **row**, and the layer becomes $Y = XW^T + b$. With $n$ examples, the shapes are:

| Array | Shape |
|---|---|
| $X$ | $(n, d)$ |
| $W$ | $(k, d)$ |
| $b$ | $(k,)$ |
| $Y$ and $\Delta$ | $(n, k)$ |

$\Delta$ (capital delta) holds the error signals, one row for each example: $\Delta_{ia} = \partial L / \partial Y_{ia}$.

**Weights.** All examples share the same $W$, so each one is another route to the loss. Add them:

$$
\frac{\partial L}{\partial W_{ab}} = \sum_{i=1}^{n} \Delta_{ia} X_{ib}
$$

The sum runs down column $a$ of $\Delta$ and column $b$ of $X$. That is a matrix product with the first factor transposed: $G_W = \Delta^T X$.

**Bias.** It is shared by all rows too. Its gradient is the sum down each column of $\Delta$.

**Input.** Row $i$ of $Y$ depends only on row $i$ of $X$, so nothing is added over examples. For one example the signal was $W^T\delta$. Written as a row, that is $\delta^T W$. Stack the rows and you get $\Delta W$.

$$
\boxed{\;G_W = \Delta^T X, \qquad G_b = \textstyle\sum_i \Delta_i, \qquad G_X = \Delta W\;}
$$

**By hand.** Add a second example to section 5: $x = [0, 1, 1]$ with target $[1, 1]$. Its output is $[2, 0]$, so its signal is $[1, -1]$.

$$
\Delta = \begin{bmatrix} 2 & -1 \\ 1 & -1 \end{bmatrix}, \quad
G_W = \begin{bmatrix} 2 & 4 & 2 \\ -1 & -2 & -1 \end{bmatrix} + \begin{bmatrix} 0 & 1 & 1 \\ 0 & -1 & -1 \end{bmatrix}
= \begin{bmatrix} 2 & 5 & 3 \\ -1 & -3 & -2 \end{bmatrix}
$$

The bias gradient is $[2 + 1,\ -1 - 1] = [3, -2]$. The second row of $G_X$ is $[1, -1]\,W = [1, -1, 3]$.

### Sum or mean?

The formulas do not contain $1/n$, and that is on purpose. If the loss is the *sum* over examples, $\Delta$ is $Y - T$. If it is the *mean*, every entry of $\Delta$ is already divided by $n$. In our example the mean gives half of each number above.

**Put the $1/n$ into $\Delta$, once, where the loss is.** Then no layer needs to know the batch size.

Forgetting it leaves the *direction* correct, so training still moves. But the step is $n$ times too long, and it changes whenever you change the batch size.

Also check what "mean" means in your library. We average over the $n$ examples. PyTorch's `MSELoss` averages over [all the elements](https://docs.pytorch.org/docs/stable/generated/torch.nn.MSELoss.html), which here means dividing by $nk$, and it has no half in front.

## 8. Build it

```python
def linear(X, W, b):
    return X @ W.T + b

def linear_backward(D, X, W):
    return D.T @ X, D.sum(axis=0), D @ W       # for W (k, d), b (k,), X (n, d)
```

And the gradients for a linear layer, a sigmoid and a squared error:

```python
def gradients(W, b, X, T):
    A = sigmoid(linear(X, W, b))
    D_A = (A - T) / len(X)                     # squared error, with the 1/n of the mean
    D_Z = D_A * A * (1 - A)                    # through the sigmoid, entry by entry
    return linear_backward(D_Z, X, W)          # through the linear layer
```

Each line turns one error signal into the one before it, from the loss back to the weights.

If the transposes confuse you, name the axes instead. `np.einsum("nk,nd->kd", D, X)` says that $n$ is summed, and that the result has outputs first and inputs second.

**What does it cost?** The forward step needs $nkd$ multiplications. $\Delta^T X$ needs $nkd$ as well, and so does $\Delta W$. So going back costs about twice as much as going forward, however many weights there are. The numeric gradient would need two forward steps for *each* weight.

### In practice

PyTorch's `nn.Linear` uses the same convention as this lesson: [weights of shape (outputs, inputs), and $y = xA^T + b$](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html). You do not write the backward step yourself. The library knows a rule like `linear_backward` for each operation, and its own tutorial describes it as [an engine for computing $J^T v$](https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html). That is section 3: the product, never the table.

When you do write a new operation with its own backward rule, [`torch.autograd.gradcheck`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.gradcheck.gradcheck.html) compares it with finite differences. Its page warns that the check will probably fail with less than double precision, for the reason we saw in 2.7. (Pages checked on 23 December 2026.)

## 9. The lab: which test catches which bug?

> Run it yourself: `python code/matrix_chain_lab.py`

First the script checks every hand example, and compares our gradients for $W$, $b$ and $X$ with `numeric_gradient`. Each gap should be tiny next to the largest entry of the gradient, which is printed below them.

Then it tests the *tests*. It takes the right gradient for $W$ and three wrong ones:

- **transposed:** inputs and outputs swapped
- **sigmoid forgotten:** the factor $a(1-a)$ is missing
- **sum, not mean:** the $1/n$ is missing

Each goes through three tests. Does the shape match? Does the loss fall after one small step? How far is it from the numeric gradient? This is done with a square $W$ and with one that is not square, on five random datasets each.

How to read it:

- **Shape.** Compare the transposed row in the two tables. A shape test can catch it only when $W$ is not square. The other two mistakes always keep the shape.
- **Loss fell.** Look for wrong gradients that still say `True`. Each one is a bug that this test would let through. Section 4 of lesson [2.7](../beginner/07-gradients.md) explains why: any direction less than 90° from straight down lowers the loss, if the step is small. A missing $1/n$ keeps the direction exactly. A missing sigmoid slope multiplies each signal by a positive number, which often keeps the direction roughly right. If a wrong gradient says `False`, look at the other seeds before you trust this test.
- **Largest gap.** Compare each wrong row with the "right" row of the same dataset. If a wrong gradient has a gap as small as the right one, the numeric test failed too. If the *right* row has a large gap, our derivation or code is wrong.

The data is random. That is fine, because the lab asks whether the calculus is right, not whether the model is good.

## 10. Where it breaks

**1. A square matrix hides a transpose.** Test your layers with sizes that are all different, for example $n = 8$, $d = 5$, $k = 3$. Then a shape test is worth much more. Run the numeric check as well.

**2. The bias keeps its batch axis.** The gradient for $b$ must have shape $(k,)$. If you return $\Delta$ without adding up its rows, the update `b - step * D` gives an $(n, k)$ array through broadcasting. The next forward step still runs, and now every example has its own private bias.

**3. A weight that is used twice.** Some models use the same matrix in two places. Then it has two routes to the loss, and its gradient is the **sum** of the gradients from both. Overwriting the first with the second keeps the shape and loses a route.

**4. The numeric check can pass for a bad reason.** If a sigmoid input is around 40, its slope is almost zero. The right gradient and many wrong ones are then all close to zero, and they agree. Check at a point where the gradient has a normal size, and look at the size as well as the gap.

**5. Conventions differ.** Many papers write a batch as $XW$, with $W$ of shape (inputs, outputs). Then the gradient is $X^T\Delta$, the transpose of ours. Neither is wrong. Mixing them is. Write down the shape of $W$ before you copy a formula.

## Exercises

**1. By hand.** $W$ has rows $[1, 2]$, $[0, 1]$ and $[1, -1]$, with $x = [2, 1]$ and $t = [3, 2, 1]$. The loss is $\frac{1}{2}\lvert Wx - t \rvert^2$. Find $\delta$ and the gradients for $W$ and $x$.

(Answer: $y = [4, 1, 1]$ and $\delta = [1, -1, 0]$. The gradient for $W$ has rows $[2, 1]$, $[-2, -1]$ and $[0, 0]$. For $x$ it is $[1, 1]$. Output 3 is already right, so its weights get no push.)

**2. Get back an old result.** Lesson 2.7 derived $\frac{2}{n}X^T(Xw - y)$. Get it from $G_W = \Delta^T X$.

(Answer: there is one output, so $W$ is the single row $w^T$. For the mean squared error, $\Delta = \frac{2}{n}(Xw - y)$, with shape $(n, 1)$. Then $\Delta^T X$ is a row of length $d$. Turned into a column, it is $\frac{2}{n}X^T(Xw - y)$.)

**3. Count the Jacobian.** A layer has 512 inputs and 256 outputs. How many entries has the Jacobian of the outputs with respect to the weights, for one example? How many are not zero, at most? How many entries has the gradient we want?

(Answer: $256 \times (256 \times 512) = 33{,}554{,}432$. Each output uses 512 weights, so at most $256 \times 512 = 131{,}072$ are not zero. The gradient has 131,072 entries as well.)

**4. A weight used twice.** For single numbers, let $y = w \cdot (w \cdot x)$. Find $dy/dw$ by adding routes.

(Answer: through the outer $w$ the rate is $wx$. Through the inner $w$ it is $w \times x$. The sum is $2wx$, which is the derivative of $w^2x$. One route alone gives half.)

**5. Derive a new layer.** This layer scales each output with its own learned number: $y = s \odot (Wx)$, where $s$ has one entry for each output. Given $\delta = \partial L / \partial y$, derive the gradients for $s$, $W$ and $x$ on a blank page. Then use $W$ and $x$ from section 5, $s = [2, 1]$, target $[5, 3]$ and $L = \frac{1}{2}\lvert y - t \rvert^2$.

(Answer: let $z = Wx$. Output $i$ is $s_i z_i$, so $\partial L/\partial s = \delta \odot z$ and the signal at $z$ is $\delta \odot s$. From there it is a linear layer: $\partial L/\partial W = (\delta \odot s)\,x^T$ and $\partial L/\partial x = W^T(\delta \odot s)$. With numbers, $z = [3, 1]$, $y = [6, 1]$ and $\delta = [1, -2]$. The gradient for $s$ is $[3, -2]$. The signal at $z$ is $[2, -2]$. The gradient for $W$ has rows $[2, 4, 2]$ and $[-2, -4, -2]$, and for $x$ it is $[2, -2, 6]$. Check it with `numeric_gradient`.)

## Check yourself

<details>
<summary>Why do we add the routes?</summary>

For small moves, the change in the loss is the sum of the changes caused by each output. If one input moves several outputs, each of them adds its share.
</details>

<details>
<summary>Your gradient has the right shape and the loss goes down. Is it correct?</summary>

Not necessarily. A transposed gradient of a square matrix or a missing factor can pass both tests. Compare it with central differences.
</details>

<details>
<summary>You double the batch size and training becomes unstable, with the same learning rate. What do you check?</summary>

Whether the loss is a sum instead of a mean. With a sum, the gradient grows with the batch.
</details>

## Summary

- Multiply along each route from a number to the loss, then add the routes.
- For $y = Wx + b$ with error signal $\delta$: the weights get $\delta x^T$, the bias gets $\delta$, and the input gets $W^T\delta$.
- For a batch with one example in each row: $\Delta^T X$, the column sums of $\Delta$, and $\Delta W$.
- An entry-by-entry function multiplies the signal by its slope.
- The full Jacobian is huge and mostly zeros. We compute its product with $\delta$ and never build it.
- A matching shape proves little, and so does a falling loss. Check with numbers.

**Next: [2.21 Better Steps: Noise, Momentum and Adam](21-momentum-and-adam.md).** We can now find the direction for any linear layer. But a long valley needs hundreds of steps, and each step reads every row. We make the steps cheaper, then smarter.

## Further reading

- Parr and Howard, [*The Matrix Calculus You Need For Deep Learning*](https://arxiv.org/abs/1802.01528) (2018). Slow and careful, with many small examples.
- CS231n, [Backpropagation, intuitions](https://cs231n.github.io/optimization-2/). The same chain rule drawn as a circuit, with a section on matrix operations.
