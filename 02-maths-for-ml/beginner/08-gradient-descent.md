# 2.8 Gradient Descent and the Learning Rate

In lesson 2.7 we found the direction that lowers a loss fastest. Now we walk. The walking is one line of code, and one number in it is yours to choose: the **learning rate**. Too small, and training takes forever. Too large, and the loss grows without end. There is a rule underneath, and you can derive it with school algebra.

By the end you will be able to:

- predict, before running anything, whether a learning rate will converge or blow up
- work out how many steps a problem needs from two numbers (optional, section 4)
- say what feature scaling fixes, and what "convex" promises

**You need:** [2.5 Derivatives](05-derivatives.md) and [2.7 Gradients](07-gradients.md). Sections 3 and 4 also use eigenvalues ([2.19](../intermediate/19-eigenvalues.md)). They are optional here. **Time:** about 2 hours with the lab.

The code is [`code/gradient_descent_lab.py`](../code/gradient_descent_lab.py). It needs only NumPy.

## 1. One rate, two weights

We want to predict how many minutes a delivery takes. The features are the distance, in units of 10 km, and the parcel's weight, in kg. Everything is measured from its average. Here are four made-up deliveries:

| Distance $x_1$ | Weight $x_2$ | Minutes above average $y$ |
|---|---|---|
| 1 | 10 | 13 |
| -1 | 10 | -3 |
| 1 | -10 | 3 |
| -1 | -10 | -13 |

The rule behind them is exact: $y = 8x_1 + 0.5x_2$. So the best weights are $w = [8, 0.5]$.

The model is $\hat y = Xw$, with one delivery per row of $X$. The loss is half the mean squared error:

$$
L(w) = \frac{1}{2n}\sum_i (\hat y_i - y_i)^2
\qquad\qquad
\nabla L = \frac{1}{n}X^T(Xw - y)
$$

The half cancels the 2 that comes down from the square. Lesson 2.7 did not have it, so its gradient was twice as large. **A learning rate only makes sense together with the loss it was chosen for.**

Gradient descent repeats one line, where $\eta$ (eta) is the learning rate:

$$
w \leftarrow w - \eta\,\nabla L(w)
$$

The gradient points uphill, so we subtract it. Start at $w = [0, 0]$. All predictions are 0, so $Xw - y = -y$, and

- first entry: $-\frac{1}{4}(13 + 3 + 3 + 13) = -8$
- second entry: $-\frac{1}{4}(130 - 30 - 30 + 130) = -50$

Try $\eta = 0.1$, a harmless-looking number:

| Step | $w_1$ (should reach 8) | $w_2$ (should reach 0.5) |
|---|---|---|
| 0 | 0 | 0 |
| 1 | 0.8 | 5 |
| 2 | 1.52 | -40 |
| 3 | 2.168 | 365 |

The second weight is flying off. So lower the rate to $\eta = 0.01$. Now $w_2$ moves by $0.01 \times 50 = 0.5$ and is exactly right after one step. But $w_1$ moves by 0.08, with 8 to go. A rate that suits one weight is far too slow for the other, and we have only one rate.

## 2. One weight: the rule for the learning rate

Take the simplest valley:

$$
f(x) = \tfrac{1}{2}\lambda x^2, \qquad f'(x) = \lambda x
$$

The number $\lambda$ (lambda) is the **curvature**: how fast the slope changes as you move. It is the derivative of the derivative, called the **second derivative** and written $f''(x)$. A large $\lambda$ is a steep, narrow valley. A small one is wide and shallow.

Put this slope into the update and take out the common $x$:

$$
x_{\text{new}} = x - \eta\lambda x = (1 - \eta\lambda)\,x
$$

**Each step multiplies the distance to the bottom by the same number, $1 - \eta\lambda$.** After $t$ steps the distance is $(1 - \eta\lambda)^t$ times what it was. It shrinks only if that number lies between -1 and 1:

$$
-1 < 1 - \eta\lambda < 1
\quad\Longleftrightarrow\quad
0 < \eta < \frac{2}{\lambda}
$$

(Subtract 1, then divide by $-\lambda$, which turns the signs round.) Everything a learning rate can do is in this table:

| Rate | Each step multiplies the distance by | What you see |
|---|---|---|
| below $1/\lambda$ | between 0 and 1 | walks in from one side |
| exactly $1/\lambda$ | 0 | lands on the bottom in one step |
| between $1/\lambda$ and $2/\lambda$ | between -1 and 0 | jumps across every time, and still arrives |
| exactly $2/\lambda$ | -1 | bounces between two points forever |
| above $2/\lambda$ | below -1 | each jump lands farther away |

### Work one out by hand

Take $f(x) = (x - 4)^2$ and start at $x = 0$. The slope is $2(x - 4)$, and the slope of the slope is $\lambda = 2$. So any rate below $2/2 = 1$ will work. The bottom is at 4, so "distance" means $x - 4$.

**With $\eta = 0.1$** the factor is $1 - 0.1 \times 2 = 0.8$. The distance goes $-4, -3.2, -2.56, -2.048$, so $x$ goes

$$
0,\quad 0.8,\quad 1.44,\quad 1.952
$$

We can also jump ahead. After 30 steps the distance is $-4 \times 0.8^{30} = -0.005$, so $x = 3.995$.

**With $\eta = 1.1$** the factor is $1 - 2.2 = -1.2$. The distance goes $-4, 4.8, -5.76$, and $x$ goes $0, 8.8, -1.76$. It is never coming back. Starting nearer to 4 would only delay the explosion.

## 3. Two weights: a curvature for each direction (optional)

> Optional, go deeper: sections 3 and 4. Go on with section 5, which starts with a short recap. Come back after lesson 2.19 (Eigenvalues).

With more weights, take the derivative of each entry of the gradient with respect to each weight. The square table of results is the **Hessian**, $H$:

$$
H_{ij} = \frac{\partial^2 L}{\partial w_i\,\partial w_j}
$$

Entry $(i, j)$ says how much the slope for weight $i$ changes when you move weight $j$. For smooth functions the order of the two derivatives does not matter, so the table is symmetric.

Our gradient is $\frac{1}{n}X^TXw - \frac{1}{n}X^Ty$, and only the first part contains $w$, so

$$
H = \frac{1}{n}X^TX
$$

At the best weights $w^*$ the gradient is zero, which means $\frac{1}{n}X^Ty = Hw^*$. Put that back in:

$$
\nabla L(w) = Hw - Hw^* = H(w - w^*)
$$

Let $e = w - w^*$ be the error in the weights. One step gives

$$
e_{\text{new}} = e - \eta He = (I - \eta H)\,e
$$

It is the same formula, with a matrix in place of $\lambda$. Now use lesson 2.19. If $e$ points along an eigenvector of $H$ with eigenvalue $\lambda_i$, then $He = \lambda_i e$, and the step multiplies $e$ by $1 - \eta\lambda_i$. A symmetric matrix has a full set of perpendicular eigenvectors, so any error is a mix of them, and each part shrinks or grows **on its own, with its own factor**.

So one rate has to serve every direction, and the steepest one sets the limit:

$$
\boxed{\;0 < \eta < \frac{2}{\lambda_{\max}}\;}
$$

**Back to the deliveries.** The columns of $X$ are $[1, -1, 1, -1]$ and $[10, 10, -10, -10]$. Their dot products with themselves are 4 and 400, and with each other $10 - 10 - 10 + 10 = 0$. Divide by $n = 4$:

$$
H = \begin{bmatrix} 1 & 0 \\ 0 & 100 \end{bmatrix}
$$

The curvatures are 1 and 100. The limit is $2/100 = 0.02$. At $\eta = 0.1$ the second factor is $1 - 10 = -9$, and indeed the error in $w_2$ went $-0.5, 4.5, -40.5, 364.5$. At $\eta = 0.01$ it is 0, which is why $w_2$ landed in one step.

### Do not read the limit off the diagonal

Now take a valley that lies at an angle:

$$
H = \begin{bmatrix} 3 & 1 \\ 1 & 3 \end{bmatrix}
$$

Each weight alone has curvature 3, which suggests a limit of $2/3$. A rate of 0.6 looks safe. But multiply $H$ by $[1, 1]$: you get $[4, 4]$. That is an eigenvector with eigenvalue 4, so the real limit is $2/4 = 0.5$. At 0.6, an error of $[1, 1]$ becomes $[-1.4, -1.4]$, then $[1.96, 1.96]$, and so on upwards. Each weight's step pushes up the other's slope. The eigenvalues see this and the diagonal does not.

## 4. How long will it take? (optional)

The steepest direction limits the rate, and the flattest one has to live with it. Let $\lambda_{\min}$ be the smallest curvature. The factors at the two ends are $1 - \eta\lambda_{\min}$ and $1 - \eta\lambda_{\max}$. Raise $\eta$ from zero. The first factor falls towards 0, which is good. The second passes 0 and heads for -1, which is bad. The best rate is where the two have the same size:

$$
\begin{aligned}
1 - \eta\lambda_{\min} &= -(1 - \eta\lambda_{\max}) && \text{same size, opposite sign} \\
2 &= \eta(\lambda_{\min} + \lambda_{\max}) && \text{collect the terms} \\
\eta_{\text{best}} &= \frac{2}{\lambda_{\min} + \lambda_{\max}}
\end{aligned}
$$

Put that back into the first factor:

$$
1 - \frac{2\lambda_{\min}}{\lambda_{\min} + \lambda_{\max}}
= \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}}
= \frac{\kappa - 1}{\kappa + 1},
\qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}
$$

The number $\kappa$ (kappa) is the **condition number** of $H$: how many times steeper the steepest direction is than the flattest. Only this ratio decides the speed.

To cut the error 1,000 times we need $\text{factor}^t = 1/1000$, so $t = \ln 1000 / (-\ln \text{factor})$. Round up to a whole step:

| Curvatures | $\kappa$ | Best rate | Factor | Steps for an error 1,000 times smaller |
|---|---|---|---|---|
| 1 and 1 | 1 | 1 | 0 | 1 |
| 1 and 10 | 10 | 2/11 | 9/11 | 35 |
| 1 and 100 | 100 | 2/101 | 99/101 | 346 |

Ten times the ratio, about ten times the steps. The deliveries are the last row: 346 steps for two weights and four rows. With the rate of 0.01 the slow factor is 0.99, and that takes 688.

![In a long valley the path zigzags, in a round bowl it goes straight to the bottom](../images/valley-and-bowl.svg)

On the left, $\kappa = 10$. The gradient points down the nearest wall, which is mostly *across* the valley, not *along* it.

## 5. The cure: scale the features

**If you skipped sections 3 and 4:** with several weights, each direction has its own curvature. The square table $H = \frac{1}{n}X^TX$ holds them. For our deliveries it has 1 (distance) and 100 (weight) on its diagonal and 0 elsewhere. The steepest direction sets the limit for the rate: $2/100$. The flattest one then has to crawl at that rate. In general the limit is $2/\lambda_{\max}$, where $\lambda_{\max}$ is the largest curvature. The ratio of the two is the condition number $\kappa$, here 100, and a large $\kappa$ means slow training. An *eigenvalue* of $H$ is the curvature along one of a few special directions. Where this section gives eigenvalues, take the numbers as they are.

The bad ratio came from our units. Measure weight in units of 10 kg and the second column becomes $[1, 1, -1, -1]$. Then

$$
H = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \qquad \kappa = 1
$$

With $\eta = 1$ the first step goes from $[0, 0]$ to $[8, 5]$, and training is over. The second weight is now minutes per 10 kg. Divide by 10 and you have the old 0.5.

That is why people subtract the mean of each column and divide by its standard deviation, which makes the diagonal of $H$ all ones.

**Subtracting the mean matters too.** Suppose the model has an intercept, a column of ones, and next to it a feature with mean 10 and standard deviation 1. The mean of its square is $10^2 + 1^2 = 101$, so

$$
H = \begin{bmatrix} 1 & 10 \\ 10 & 101 \end{bmatrix}
$$

The eigenvalues add up to the trace, 102, and multiply to the determinant, $101 - 100 = 1$. So they are about 101.99 and 0.0098, and $\kappa$ is about 10,400. The *offset* did the damage: raising the weight and lowering the intercept nearly cancel, and that makes a long flat valley. Subtract the 10, and $H$ is the identity again.

**What scaling cannot fix.** Take two scaled features with correlation 0.9. Now $H$ has ones on the diagonal and 0.9 beside them. Its eigenvalues are 1.9 and 0.1, so $\kappa = 19$. The two features say nearly the same thing, so the data hardly tells you how to share the weight between them. PCA ([lesson 2.26](../advanced/26-pca.md)) can rotate such features apart, or you can drop one.

In real projects, compute the mean and spread on the training rows only. Lesson 4.3 (Splits and leakage) explains why.

## 6. Will it find the lowest point?

For the losses so far, yes. They are **convex**: the straight line between any two points of the curve never goes below the curve. For smooth functions there is an easier test: the curvature is never negative. With several weights, no eigenvalue of $H$ is negative anywhere.

A smooth convex curve lies on or above each of its tangent lines:

$$
f(z) \ge f(x) + f'(x)(z - x) \quad \text{for every } z
$$

At a flat point $f'(x) = 0$, so the last term is gone and $f(z) \ge f(x)$ for every $z$. In a convex function, **every flat point is a lowest point**.

Least squares, which means making the squared error of section 1 as small as possible, is always convex. Take any direction $v$ and compute the curvature along it:

$$
v^THv = \frac{1}{n}v^TX^TXv = \frac{1}{n}\|Xv\|^2 \ge 0
$$

A squared length cannot be negative. It *can* be zero, when $Xv = 0$, which lesson [2.17](../intermediate/17-rank.md) calls the null space. Then the valley has a perfectly flat floor, and many weights are equally good.

### A curve with two valleys

Neural networks are not convex. A small example of the trouble:

$$
f(x) = 3x^4 - 4x^3 - 12x^2, \qquad f'(x) = 12x(x - 2)(x + 1)
$$

The slope is zero at three points. The second derivative, $f''(x) = 36x^2 - 24x - 24$, says what each one is:

| $x$ | $f(x)$ | $f''(x)$ | What it is |
|---|---|---|---|
| -1 | -5 | 36 | a bottom, but not the lowest: a **local minimum** |
| 0 | 0 | -24 | a top |
| 2 | -32 | 72 | the lowest point: the **global minimum** |

Start at 0.5. The slope is $12 \times 0.5 \times (-1.5) \times 1.5 = -13.5$, so we move right and find 2. Start at -0.5. The slope is $12 \times (-0.5) \times (-2.5) \times 0.5 = 7.5$, so we move left and stop at -1.

Near each bottom, the rule of section 2 applies with that bottom's curvature. The limit at -1 is $2/36 = 0.056$. At 2 it is $2/72 = 0.028$. So with $\eta = 0.04$, gradient descent can settle in the worse valley and *cannot* settle in the better one. The learning rate also decides which bottoms you are able to stay in.

## 7. When the weights are not free: Lagrange multipliers (optional)

> Optional, go deeper. The support vector machines of lesson [4.16](../../04-machine-learning/intermediate/16-support-vector-machines.md) use the same idea.

Sometimes the lowest point is not allowed. Two vans must deliver 12 parcels. Say the delay of a van grows with the square of its load, and the second van is twice as slow. With loads $x$ and $y$, we want the smallest

$$
f(x, y) = x^2 + 2y^2 \qquad \text{with} \qquad g(x, y) = x + y = 12
$$

Gradient descent on $f$ walks to $[0, 0]$: no delay, and no parcels delivered. The rule $g = 12$ is a **constraint**.

**The idea.** Stand on the line $x + y = 12$. You may only move along it, in the direction $[1, -1]$. If $f$ has a slope in that direction, you can still improve. So at the best point, the gradient of $f$ must be perpendicular to the line. The gradient of $g$ is always perpendicular to it, because $g$ does not change along the line ([lesson 2.7](07-gradients.md)). Two arrows perpendicular to the same line are parallel:

$$
\nabla f = \alpha\,\nabla g
$$

The number $\alpha$ is the **Lagrange multiplier**. Most books write $\lambda$, which is our curvature here.

**By hand.** $\nabla f = [2x, 4y]$ and $\nabla g = [1, 1]$. So $2x = \alpha$ and $4y = \alpha$, which gives $x = 2y$. With $x + y = 12$ we get $y = 4$, $x = 8$, $\alpha = 16$ and $f = 64 + 32 = 96$. An equal split costs more: $36 + 72 = 108$.

**What $\alpha$ tells you.** It is the price of the constraint: how fast the best $f$ grows when the limit is raised. For 13 parcels the best loads are $26/3$ and $13/3$, and $f = 112.67$. That is 16.67 more, close to the 16 that $\alpha$ promised for a small change.

**You will see this again.** PCA asks for the largest $v^TCv$ with $v^Tv = 1$. The gradients are $2Cv$ and $2v$, so $Cv = \alpha v$. That is the eigenvector equation of [lesson 2.26](../advanced/26-pca.md), in one line. In lesson [4.16](../../04-machine-learning/intermediate/16-support-vector-machines.md), each training row of a support vector machine gets a number $\alpha_i$. Those are multipliers too, one for each constraint.

**Two cautions.** The condition finds candidates, and a highest point on the line passes it too, so compare the values of $f$. And for a limit such as $x + y \le 12$, first check whether the free lowest point is already allowed. If it is, the constraint does nothing and $\alpha = 0$.

## 8. Build it

```python
def descend(grad, start, lr, steps):
    w = np.atleast_1d(np.array(start, dtype=float))
    path = [w]
    for _ in range(steps):
        w = w - lr * grad(w)
        path.append(w)
    return np.array(path)
```

Do not write `w -= ...` here. It changes the array in place, and every entry of `path` would show the last point.

The prediction:

```python
def curvatures(X):
    return np.linalg.eigvalsh(X.T @ X / len(X))
```

`eigvalsh` is for symmetric matrices (equal to their own transpose, as $H$ is) and returns the eigenvalues from smallest to largest ([NumPy page](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html), checked 23 December 2026). If you change the loss, change this function. Without the half, every curvature doubles and every limit halves.

This stops with an error if the code and the examples above disagree:

> Run it yourself: `python code/gradient_descent_lab.py check`

### At work

For plain least squares on a table that fits in memory, use `np.linalg.lstsq`. It gives the answer directly, with no rate to choose. Gradient descent earns its place when there is no direct formula, as with neural networks, or when $H$ is too big to store. For a million weights, $H$ has $10^{12}$ entries. The gradient has a million.

In PyTorch, `torch.optim.SGD` with its default settings (no momentum, no weight decay) is exactly our update line ([PyTorch page](https://docs.pytorch.org/docs/2.16/generated/torch.optim.SGD.html), checked 23 December 2026). In practice you try rates about 3 times apart, find where the loss blows up, and stay clearly below it.

## 9. The lab: predict, then run

The lab makes 200 rows with three features whose spreads are about 1, 10 and 0.1, a known rule, and some noise in $y$. It trains on three versions of the table: raw, centred, and fully scaled. Each gets 200 steps from zero at six rates: 0.5, 0.99, 1, 1.01 and 1.1 times the limit $2/\lambda_{\max}$, and the best rate, which is 2 divided by the sum of the smallest and the largest curvature (section 4).

**Before you run it**, write down for each version and rate: will it converge, bounce or explode?

> Run it yourself: `python code/gradient_descent_lab.py`

*Extra loss* is the loss minus the loss of the exact answer from `lstsq`. The noise in $y$ keeps the loss above zero even there. *Distance* is how far the weights are from the exact ones, as a share of the length of the exact weights. This compares ways of solving one training problem. It says nothing about predictions on new rows.

How to read it:

| What you see | What it means |
|---|---|
| Small extra loss, large distance | The steep directions are solved and a flat one is not. This is what a large $\kappa$ looks like |
| 1.01 looks nearly as good as 0.99 | The factor is only -1.02 per step. Raise `steps` in `try_rates` and look again |
| Centring changes little | These features already have a mean near zero. This is no evidence that centring is useless |
| Scaling does not help | Compare the printed ratios first. If the ratio did not fall, the features are correlated and scaling had nothing to fix |
| Something explodes below the limit | The formula or the code is wrong. Check that the loss and `curvatures` agree on the factor $\frac{1}{n}$ |

How much scaling helps on *your* data depends on your own $\kappa$.

## 10. Where it breaks

**1. A network has no single curvature.** For least squares, $H$ is the same everywhere. For a neural network it changes with the weights, so the limit moves as you train. Cohen and others studied networks trained on the full dataset at every step. They [report](https://arxiv.org/abs/2103.00065) that the largest curvature typically ends up just above $2/\eta$, while the loss still falls over long stretches (checked 23 December 2026). So $2/\lambda_{\max}$ is a way to think, not a guarantee.

**2. A flat loss curve is not proof of arrival.** It can mean a rate that is far too small, a long flat valley, or a bounce at exactly the limit. Try other rates before you decide.

**3. No bottom at all.** A yes/no classifier trained with the log loss on classes that can be separated perfectly has no best weights. Larger weights always lower the loss a bit more, so they grow for as long as you train. Lesson 4.5 (Logistic regression) comes back to this.

**4. Changing the loss and keeping the rate.** Switching from the mean to the sum over 1,000 rows multiplies the gradient and every curvature by 1,000. Divide the rate by 1,000 to get the same steps.

**5. Every step reads every row.** With ten million rows, that is slow. Lesson 2.21 starts there.

## Exercises

**1. By hand.** Take $f(x) = 3(x + 1)^2$ and start at $x = 1$. What is the curvature? Which rates converge? Which rate lands in one step? Where are you after two steps with $\eta = 0.3$?

**2. Predict (optional, sections 3 and 4).** The curvatures of a loss are 0.5 and 8. Give the limit, the best rate, the factor per step, and the number of steps to make the error 1,000 times smaller.

**3. Tilted bowl (optional, sections 3 and 4).** For $H = \begin{bmatrix} 5 & 3 \\ 3 & 5 \end{bmatrix}$, find the two eigenvalues by trying $[1, 1]$ and $[1, -1]$. What limit would the diagonal suggest, and what is the true one? Pick a rate between the two and check it with `descend`.

**4. A constraint (optional, section 7).** Find the smallest $x^2 + y^2$ with $x + 2y = 10$. What does the multiplier say about a limit of 11?

**5. Harder (optional, sections 3 and 4).** A model has an intercept and one feature, age, with mean 40 and standard deviation 10. Write down $H$ for the raw feature and for the scaled one. Predict what $\eta = 0.01$ does in both cases, then check it with a table you make yourself.

<details>
<summary>Answers</summary>

**1.** $f'(x) = 6(x + 1)$, so $\lambda = 6$. Rates between 0 and $1/3$ converge, and $1/6$ lands in one step. With 0.3 the factor is $1 - 1.8 = -0.8$. The distance to -1 goes $2, -1.6, 1.28$, so $x = 0.28$ after two steps.

**2.** The limit is $2/8 = 0.25$. The best rate is $2/8.5 = 0.235$. Here $\kappa = 16$, so the factor is $15/17 = 0.882$. Then $\ln 1000 / (-\ln 0.882) = 55.2$, so 56 steps.

**3.** $H[1, 1] = [8, 8]$ and $H[1, -1] = [2, -2]$, so the eigenvalues are 8 and 2. The diagonal suggests $2/5 = 0.4$. The true limit is $2/8 = 0.25$. At 0.3, for example, an error along $[1, 1]$ is multiplied by $1 - 2.4 = -1.4$ and grows.

**4.** $2x = \alpha$ and $2y = 2\alpha$, so $y = 2x$. Then $5x = 10$, so $x = 2$, $y = 4$, the value is 20 and $\alpha = 4$. At 11 the value rises by about 4. (Exactly: $x = 2.2$, $y = 4.4$ and 24.2.)

**5.** The mean of age squared is $40^2 + 10^2 = 1700$, so

$$
H_{\text{raw}} = \begin{bmatrix} 1 & 40 \\ 40 & 1700 \end{bmatrix}
$$

The trace is 1701 and the determinant is 100, so the largest eigenvalue is about 1700.94 and the limit is about 0.0012. A rate of 0.01 explodes. After scaling, $H$ is the identity and the limit is 2. A rate of 0.01 is safe but slow, with a factor of 0.99. A rate of 1 finishes in one step.
</details>

## Check yourself

<details>
<summary>The loss falls, but the weights jump to the other side of the valley at every step. Is the rate too high?</summary>

Not too high to converge. The factor is between -1 and 0, so the error still shrinks.
</details>

<details>
<summary>You multiply every feature by 10. What happens to the largest safe rate?</summary>

$X^TX$ grows 100 times, so every curvature does too. The limit becomes 100 times smaller. If every column is multiplied, the ratio $\kappa$ stays the same.
</details>

<details>
<summary>Does convexity promise fast training?</summary>

No. It promises that every flat point is a lowest point. A convex valley with a large condition number is still slow.
</details>

## Summary

- On a valley with curvature $\lambda$, each step multiplies the distance to the bottom by $1 - \eta\lambda$. It converges when $0 < \eta < 2/\lambda$.
- With many weights, the curvatures are the eigenvalues of the Hessian. The largest sets the limit. (optional)
- The ratio $\kappa = \lambda_{\max}/\lambda_{\min}$ sets the speed. The best factor per step is $(\kappa - 1)/(\kappa + 1)$. (optional)
- Centring and scaling the features can shrink $\kappa$ enormously. They cannot fix strongly correlated features.
- In a convex loss, every flat point is a lowest point. Networks are not convex.
- With a constraint, the best point is where the two gradients are parallel. The multiplier is the price of the constraint. (optional)

**Next: [2.9 Conditional Probability and Bayes](09-probability-and-bayes.md).** A trained model gives answers, and some of them are wrong. A fraud alarm catches 90% of fraud, and it rings. We work out how much to believe it.

## Further reading

- Goh, [*Why Momentum Really Works*](https://distill.pub/2017/momentum/) (2017). This lesson's analysis with pictures you can move.
- Cohen and others, [*Gradient Descent on Neural Networks Typically Occurs at the Edge of Stability*](https://arxiv.org/abs/2103.00065) (2021). What happens near $2/\lambda_{\max}$ in real networks.
