# 2.7 Gradients: Slopes in Many Directions

In [lesson 2.5](05-derivatives.md) we had one weight, and the slope told us which way to move it. Real models have thousands or billions of weights. We need one slope for each, and a way to read them together as one instruction: *go this way*. That is the **gradient**.

By the end you will be able to:

- find partial derivatives by hand, and say in words what each one means
- find the slope in any direction with one dot product
- prove that the gradient is the direction of steepest climb
- derive the gradient of squared error for a linear model, entry by entry
- check a gradient without trusting your own algebra

**You need:** derivatives and finite differences ([2.5](05-derivatives.md)), the dot product and its angle formula ([2.2](02-dot-products.md)), and $Xw$ as a matrix product ([2.4](04-batches-and-einsum.md)). **Time:** about 2 hours with the lab.

The code is in [`code/gradients_lab.py`](../code/gradients_lab.py). It needs only NumPy.

## 1. The problem

A tiny table with two rows, two features, and the answers we want:

$$
X = \begin{bmatrix} 1 & 2 \\ 3 & 1 \end{bmatrix}, \qquad y = \begin{bmatrix} 5 \\ 5 \end{bmatrix}
$$

The model predicts $Xw$, with one weight for each feature. The loss is the average squared error. Start from $w = [1, 1]$. The predictions are $1 + 2 = 3$ and $3 + 1 = 4$, so the errors are $-2$ and $-1$, and the loss is $(4 + 1)/2 = 2.5$.

The simplest idea is to **tune one weight at a time.** Hold $w_2$ still and find the best $w_1$. Then hold $w_1$ still and find the best $w_2$. Repeat. For this table the best values are

$$
w_1 = 2 - 0.5\,w_2, \qquad w_2 = 3 - w_1
$$

(section 5 shows why). Follow them from $[1, 1]$:

| Move | $w$ |
|---|---|
| start | [1, 1] |
| change $w_1$ | [1.5, 1] |
| change $w_2$ | [1.5, 1.5] |
| change $w_1$ | [1.25, 1.5] |
| change $w_2$ | [1.25, 1.75] |

The exact answer is $[1, 2]$, because $1 + 4 = 5$ and $3 + 2 = 5$. Look at $w_1$. It started at 1, which was *already correct*. We moved it to 1.5, and have been moving it back ever since, because its best value changes every time $w_2$ moves. After $k$ rounds both weights are still $0.5^k$ away. To get within 0.001 takes ten rounds, because $0.5^{10} = 0.00098$. That is twenty searches for two weights.

With a million weights, one round is a million searches. If all we can do is ask for the loss, each search reads the whole dataset several times. We want to move all the weights at once, in a good direction, for the price of a look or two at the data.

## 2. Partial derivatives: one input at a time

Take a smaller function first, with two inputs:

$$
f(x, y) = 3x^2 + xy
$$

Think of $x$ and $y$ as a position on a map, and $f$ as the height there. We stand at $(1, 2)$, where the height is $3 + 2 = 5$.

The slope depends on which way you walk. Start with the easy case, where only $x$ changes. Hold $y$ still. Then $f$ is a function of one number, and the definition from lesson 2.5 applies:

$$
\frac{f(x+h,\,y) - f(x,\,y)}{h}
= \frac{3(x+h)^2 + (x+h)y - 3x^2 - xy}{h}
= \frac{6xh + 3h^2 + hy}{h}
= 6x + 3h + y
$$

As $h$ shrinks to 0, this becomes $6x + y$. It is called the **partial derivative** of $f$ with respect to $x$, and written with a curly d:

$$
\frac{\partial f}{\partial x} = 6x + y
$$

You do not need the limit each time. Treat every other input as a fixed number and use the ordinary rules. For $y$, the term $3x^2$ is fixed and adds nothing, and $xy$ is a fixed number times $y$:

$$
\frac{\partial f}{\partial y} = x
$$

At $(1, 2)$ the two values are $6 + 2 = 8$ and $1$.

**Say what they mean in words.** The 8 says: *from here, if only $x$ goes up by a small amount, $f$ goes up by about 8 times that amount.* "From here", because at another point the number is different. "Only $x$", because everything else stands still. "Small", because it is the slope of a curve at one point. And it is a rate: its unit is units of $f$ per unit of $x$.

## 3. The gradient: small changes add up

Put the partial derivatives in a vector, one entry for each input. This is the **gradient**, written $\nabla f$ and read "grad f":

$$
\nabla f(1, 2) = \begin{bmatrix} 8 \\ 1 \end{bmatrix}
$$

It becomes useful when both inputs move together. Move $x$ by $a$ and $y$ by $b$:

$$
\begin{aligned}
f(1 + a,\ 2 + b) &= 3(1+a)^2 + (1+a)(2+b) \\
&= 3 + 6a + 3a^2 + 2 + b + 2a + ab \\
&= 5 + \underbrace{8a + b}_{\text{first power}} + \underbrace{3a^2 + ab}_{\text{small times small}}
\end{aligned}
$$

If $a$ and $b$ are small, the last group is much smaller still. Try $a = 0.01$ and $b = 0.02$. The first group is $0.08 + 0.02 = 0.1$. The last group is $0.0003 + 0.0002 = 0.0005$. So

$$
f(1 + a,\ 2 + b) \approx 5 + 8a + 1b
$$

and this is a dot product: $\nabla f \cdot [a, b]$. For a smooth function this always holds:

$$
\boxed{\,f(p + s) \approx f(p) + \nabla f(p) \cdot s \quad \text{for a small step } s\,}
$$

## 4. The slope in any direction

What is the slope if we walk in the direction $[3, 4]$? A slope is height gained *per unit walked*, so the direction must have length 1. The length of $[3, 4]$ is 5, so we use the unit vector $u = [0.6, 0.8]$.

Walk a distance $t$ from $p$ along $u$. The box above, with $s = tu$, says the height changes by about $t\,(\nabla f \cdot u)$. Divide by $t$ and let it shrink:

$$
\text{slope along } u = \nabla f \cdot u
$$

At $(1, 2)$ this gives $8 \times 0.6 + 1 \times 0.8 = 5.6$.

If you forget to scale and use $[3, 4]$ itself, you get 28, which is the change for walking 5 units, not 1. The partial derivatives are special cases: along $[1, 0]$ the slope is 8, and along $[0, 1]$ it is 1.

### Which direction is steepest?

From [lesson 2.2](02-dot-products.md), a dot product is the two lengths times the cosine of the angle $\theta$ between them. Since $u$ has length 1:

$$
\nabla f \cdot u = \lvert \nabla f \rvert \cos\theta
$$

We can only choose the angle. The cosine is largest at $\theta = 0$, when $u$ points exactly along the gradient. That is the whole proof:

- **The gradient points in the direction of steepest climb.**
- **Its length is the slope in that direction.** Here it is $\sqrt{8^2 + 1^2} = 8.062$.
- **The opposite direction is the steepest way down**, with slope $-8.062$.

| Angle to the gradient | 0° | 30° | 60° | 90° | 180° |
|---|---|---|---|---|---|
| Slope at (1, 2) | 8.062 | 6.982 | 4.031 | 0 | -8.062 |

You do not have to go exactly downhill. **Every direction less than 90° from "straight down" lowers $f$, if the step is small enough.** This is why a rough estimate of the gradient, made from a few rows of data, can still train a model (lesson 2.21).

### Contour lines

Join up all the points with the same height and you get a **contour line**, like the ones on a walking map. Along a contour the height does not change, so the slope is zero, so the gradient must be at 90° to it. **The gradient crosses contour lines at a right angle.** Here is the loss from section 1 drawn that way:

![One weight at a time makes a staircase. A step against the gradient leaves the contour line at a right angle](../images/contours.svg)

For the step on the right we need the gradient of the loss, so let us derive it.

## 5. The gradient of squared error

With $n$ rows and $d$ features, $X$ has shape $(n, d)$, $w$ has $(d,)$ and $y$ has $(n,)$. The **residual** of row $i$ is its prediction minus its answer:

$$
r_i = \sum_{j=1}^{d} X_{ij} w_j - y_i, \qquad L(w) = \frac{1}{n}\sum_{i=1}^{n} r_i^2
$$

We want $\partial L / \partial w_k$ for one weight $k$, with the others held still.

**Step 1.** The derivative of a sum is the sum of the derivatives:

$$
\frac{\partial L}{\partial w_k} = \frac{1}{n}\sum_i \frac{\partial}{\partial w_k}\, r_i^2
$$

**Step 2.** Each term is a square with something inside. The chain rule from [lesson 2.6](06-chain-rule-exp-log.md) gives

$$
\frac{\partial}{\partial w_k}\, r_i^2 = 2\,r_i\,\frac{\partial r_i}{\partial w_k}
$$

**Step 3.** Look inside $r_i$. It is $X_{i1}w_1 + X_{i2}w_2 + \dots - y_i$. Only the term $X_{ik}w_k$ contains $w_k$, so

$$
\frac{\partial r_i}{\partial w_k} = X_{ik}
$$

**Step 4.** Put it together:

$$
\frac{\partial L}{\partial w_k} = \frac{2}{n}\sum_{i} X_{ik}\, r_i
$$

**Step 5.** This is the dot product of *column* $k$ of $X$ with $r$. Doing that for every column at once is what multiplying by $X^T$ means:

$$
\boxed{\,\nabla L = \frac{2}{n}\,X^T(Xw - y)\,}
$$

The shapes fit: $(d, n)$ times $(n,)$ gives $(d,)$, like $w$.

### What each entry says

Read step 4 again in words: *for each row, multiply the error by the value of feature $k$, then average and double.*

- If the model predicts too high on rows where feature $k$ is large and positive, the entry is positive. Raising $w_k$ would make things worse, so it should go down.
- If it predicts too low on those rows, the entry is negative, and $w_k$ should go up.
- If the positive and negative products cancel, the errors that are left do not line up with feature $k$, and the entry is close to zero.

### Work it out by hand

At $w = [1, 1]$ the residuals were $r = [-2, -1]$. With $n = 2$ the factor $2/n$ is 1.

- Column 1 is $[1, 3]$: $\ 1 \times (-2) + 3 \times (-1) = -5$
- Column 2 is $[2, 1]$: $\ 2 \times (-2) + 1 \times (-1) = -5$

So $\nabla L = [-5, -5]$. Take a small step against the gradient, 0.1 times its size:

$$
w_{\text{new}} = [1, 1] - 0.1 \times [-5, -5] = [1.5, 1.5]
$$

The residuals become $-0.5$ and $1$, and the loss is $(0.25 + 1)/2 = 0.625$. It was 2.5.

The staircase reached the same point after two complete searches. The gradient step used one pass over the data to find $r$, and one more to compute $X^T r$. With a million weights it would still need only two.

### Where the gradient is zero

At the lowest point no small move helps, so every slope is zero:

$$
X^T(Xw - y) = 0 \quad\Longleftrightarrow\quad X^TX\,w = X^Ty
$$

These are called the **normal equations**. Each entry of the gradient is the dot product of a column with the leftover, so at the lowest point the leftover is perpendicular to every column. Lesson [2.18](../intermediate/18-least-squares.md) starts from that right angle and finds the same equations without any slope.

For our table, the two entries work out to $10w_1 + 5w_2 - 20$ and $5w_1 + 5w_2 - 15$. Set each to zero and you get the two formulas in section 1.

## 6. Build it

The gradient itself is one line:

```python
def mse_gradient(w, X, y):
    return 2 / len(y) * X.T @ (X @ w - y)
```

The script also has `mse_gradient_loops`, which follows step 4 with plain loops.

### Check it without algebra

It is easy to lose a sign, a transpose or a factor of 2. So measure each slope directly, with the central difference from lesson 2.5:

```python
def numeric_gradient(f, w, h=1e-5):
    w = np.array(w, dtype=np.float64)          # a copy, so the caller's w is untouched
    grad = np.zeros_like(w)
    for i in np.ndindex(w.shape):
        old = w[i]
        w[i] = old + h
        up = f(w)
        w[i] = old - h
        down = f(w)
        w[i] = old                             # put it back before the next entry
        grad[i] = (up - down) / (2 * h)
    return grad
```

Three details are easy to miss:

- `np.array` makes a copy. Without it, the function would change the caller's weights.
- `np.ndindex(w.shape)` visits every position of an array of any shape. Lesson 2.20 uses it on a matrix.
- The weights are 64-bit. A 32-bit number near 1 is rounded by up to about 0.00000006. Two such errors divided by $2h = 0.00002$ give an error of up to 0.006 in the slope, and that can look like a bug. The function `f` must also use 64 bits inside.

In [lesson 2.24](../intermediate/24-project-classifier.md) you build a full checking tool around this function.

### Why not use only this?

It calls the loss twice for each weight. One loss costs about $nd$ multiplications, so the numeric gradient costs about $2nd^2$. The formula costs about $2nd$. With 1,000 rows and 1,000 weights, that is 2,000,000,000 against 2,000,000. The formula is $d$ times cheaper, so the gap grows with the model. **Use the formula to train, and the differences to check the formula.**

When even one check is too slow, there is a cheaper one. Pick one random direction $u$ of length 1 and compare two numbers:

$$
\frac{L(w + hu) - L(w - hu)}{2h} \qquad \text{and} \qquad \nabla L \cdot u
$$

This takes two loss calls for any number of weights. It cannot tell you *which* entry is wrong, and it misses an error that is perpendicular to $u$, so repeat it with a few directions.

### Tools for this

Be careful with names. `np.gradient` does **not** do this job. It takes an array of heights already measured on a grid and [returns the differences between neighbours](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html).

SciPy has [`approx_fprime`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.approx_fprime.html), which estimates a gradient from a function, and [`check_grad`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.check_grad.html), which compares your formula with it. With `direction='random'`, `check_grad` does the cheap check above. (Pages checked on 23 December 2026.)

## 7. The lab

> Run it yourself: `python code/gradients_lab.py`

The script first checks the hand examples and stops with an error if one disagrees. Then it does three things on made-up data with fixed seeds.

**1. Formula against differences.** It prints the largest gap over 20 weights. A correct formula leaves a gap that is tiny next to the gradient's length, printed two lines further down. If it is not tiny, suspect the formula, or a loss computed in 32 bits.

**2. Ten thousand random directions.** It measures the slope along each one and prints the steepest, next to the length of the gradient. By the proof in section 4, no direction may beat that length. See how far below it the best guess stays.

**3. One at a time against all together.** Both methods start at zero and get the same budget of loss calls, where a gradient counts as two. Both go to the best point on the line they chose, so neither gets a lucky step size. The columns of $X$ are correlated on purpose. The score is the loss above the best possible one, found with `lstsq`, NumPy's direct solver for squared error, so zero is perfect. Five datasets for each size show whether a difference repeats.

How to read it:

- **If one at a time wins or ties at 2 weights,** nothing is wrong. With two weights a round is cheap.
- **If the gradient's lead grows with the number of weights,** you see the argument of section 1. With 200 weights and 61 calls, the first method has moved only 20 of them.
- **If the gradient gains little between 61 and 301 calls,** it is stuck in a long narrow valley, the subject of lesson 2.8.
- **If the winner changes from seed to seed,** this budget does not separate the methods, and you should not claim that it does.

## 8. Where it breaks

**1. Steepest is only local.** In our example the lowest point is at $[1, 2]$, straight along the $w_2$ axis from $[1, 1]$. The step went 45° away from it and made $w_1$ worse. Steepest does not mean "towards the answer". Nor does it say how far to go. Use 0.2 instead of 0.1 and we land on $[2, 2]$. The residuals are 1 and 3, and the loss is $(1 + 9)/2 = 5$. The direction was right and the loss doubled. Choosing the step is [lesson 2.8](08-gradient-descent.md).

**2. Steepest depends on your units.** Suppose feature 1 was in centimetres and we change it to millimetres. Its column is multiplied by 10, so for the same predictions its weight is divided by 10, and $w = [0.1, 1]$. The model and its loss of 2.5 are the same. But the gradient is now

$$
\left[\,10 \times 1 \times (-2) + 10 \times 3 \times (-1),\ \ -5\,\right] = [-50, -5]
$$

Feature 1's weight needs moves that are 10 times *smaller*, and its gradient entry is 10 times *larger*. A step of 0.1 gives $w = [5.1, 1.5]$ and predictions of 54 and 154.5, where we wanted 5 and 5. This is why we scale features before training.

**3. A big entry does not mean an important feature.** Changing the unit changes the entry. And at the best weights all entries are zero, for useful and useless features alike.

**4. A zero gradient is not always a lowest point.** It can be a top, a flat stretch, or a point that is lowest in one direction and highest in another. With a linear model and squared error it is always a lowest point. With neural networks it need not be (lesson 2.21).

**5. One at a time is not always foolish.** In section 1 we could only ask for the loss. In a linear model, moving $w_k$ changes the predictions only through column $k$, so an update can read one column instead of the table, and a round costs about as much as one gradient. This is called coordinate descent, and scikit-learn [uses it for `Lasso`](https://scikit-learn.org/stable/modules/linear_model.html). In a neural network, one early weight affects everything after it, so this trick is lost.

## Exercises

**1. By hand.** For $f(x, y) = x^2 + 4y^2$ at $(2, 1)$, find the gradient, its length, and the slope when you walk straight towards $(0, 0)$. Is that the steepest way down?

(Answer: the gradient is $[4, 8]$ with length 8.944. The direction to the origin is $[-2, -1]/\sqrt{5}$, and the slope is $(-8 - 8)/2.236 = -7.155$. The steepest is $-8.944$, along $[-4, -8]$. So the lowest point is not in the steepest direction.)

**2. A second step.** Continue the example from $w = [1.5, 1.5]$. Find the gradient, take another step of 0.1, and find the loss.

(Answer: $r = [-0.5, 1]$. Column 1 gives $-0.5 + 3 = 2.5$ and column 2 gives $-1 + 1 = 0$. The new $w$ is $[1.25, 1.5]$, the residuals are $[-0.75, 0.25]$, and the loss is 0.3125. The gradient has started to pull $w_1$ back.)

**3. Add a bias.** The model is now $Xw + b$. Derive $\partial L/\partial b$, and find its value at $w = [1, 1]$, $b = 0$.

(Answer: $\partial r_i/\partial b = 1$, so the result is $\frac{2}{n}\sum_i r_i$, twice the average error. Here it is $-3$. A bias acts like a feature whose column is all ones.)

**4. A flat direction.** Feature 3 is exactly feature 1 plus feature 2. What is the link between the three gradient entries? What is the slope along $[1, 1, -1]$?

(Answer: column 3 is the sum of the other two, so its dot product with $r$ is the sum of theirs: entry 3 = entry 1 + entry 2. The slope is proportional to entry 1 + entry 2 - entry 3 = 0, at every point. Lesson 2.17 calls this a null direction: no data can see it.)

**5. Say it in words.** A model predicts rent in euros from the area in square metres and the number of rooms. The loss is the mean squared error. At the current weights the gradient is $[-40, 3]$. Write one sentence for each entry. Then say whether area matters more than rooms.

(Answer: "If I raise the weight for area by a small amount and leave the rest alone, the loss *falls* by about 40 for each unit of weight, so by about 0.4 for a rise of 0.01." "If I raise the weight for rooms by a small amount and leave the rest alone, the loss *rises* by about 3 for each unit, so by about 0.03 for a rise of 0.01." We cannot say which feature matters more. Square metres and rooms are different units, and the entries only describe the errors left at this point.)

## Check yourself

<details>
<summary>Where does the transpose in the squared error gradient come from?</summary>

Each weight belongs to a column of X. Its slope is the dot product of that column with the residuals. Multiplying by the transpose does this for all columns at once.
</details>

<details>
<summary>Your numeric check of a model with 10,000 weights is too slow. What can you do?</summary>

Check a random selection of entries, or compare slopes along a few random directions, which costs two loss calls each. Do it on a few rows of data, in 64 bits.
</details>

## Summary

- A partial derivative is the slope when one input moves and the rest stay still. The gradient collects them all.
- For a small step $s$, a smooth function changes by about $\nabla f \cdot s$. The slope along a unit vector $u$ is $\nabla f \cdot u$. It is largest along the gradient and zero along a contour line.
- For mean squared error, $\nabla L = \frac{2}{n}X^T(Xw - y)$. Each entry asks whether the remaining errors line up with one feature.
- Numeric gradients need two loss calls for each weight. Use them to check, not to train.
- The gradient is local, and it depends on your units.

**Next: [2.8 Gradient Descent and the Learning Rate](08-gradient-descent.md).** We know the direction now. How far should we step? The same step can work for one weight and explode for another.

## Further reading

- MIT OpenCourseWare, [18.02SC Multivariable Calculus](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/). Unit 2, part B covers this lesson, with many exercises.
- CS231n, [Neural networks, part 3](https://cs231n.github.io/neural-networks-3/). Practical advice on gradient checks.
