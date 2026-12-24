<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Maths for ML cover">
</p>

<h1 align="center">2. Maths for ML: Intermediate</h1>

<p align="center">The maths of training a network, and of finding out why it does not train.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [2.17 Rank: How Much a Matrix Really Says](17-rank.md) |
| Size | 8 lessons, 1 of them a project. About 14 hours for the lessons, 1 hour for a step back, and half a day for the project |
| Before you start | The [Beginner](../beginner/README.md) level, or a first course in calculus and statistics and some NumPy |
| Tools used | NumPy, SciPy, scikit-learn |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You can follow the maths of a linear model. Now you want to train networks, and to know what to do when the loss is flat, explodes or falls too slowly.

**Start here if you can** find a gradient on paper, say which learning rates explode on a simple valley, multiply matrices without mixing up rows and columns, and put a range on an accuracy.

Take the check below. If you miss one or two questions, do the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md).

<a id="lessons"></a>
## Lessons

**What a matrix does to data**

- 2.17 [Rank: How Much a Matrix Really Says](17-rank.md): two models with different weights and the same predictions.
- 2.18 [Least Squares: The Best Wrong Answer](18-least-squares.md): the best weights from one right angle.
- 2.19 [Eigenvalues: What Happens If You Repeat It](19-eigenvalues.md): which numbers decide whether a signal dies or explodes?
- One step back: sections 3 and 4 of lesson [2.8](../beginner/08-gradient-descent.md): how large may the learning rate be, and how many steps will it take? They need lesson 2.19, so they belong here.

**Train**

- 2.20 [The Chain Rule with Matrices](20-matrix-chain-rule.md): the gradient of a layer, in three short lines.
- 2.21 [Better Steps: Noise, Momentum and Adam](21-momentum-and-adam.md): cheaper steps, then smarter ones.

**The loss behind classifiers and language models**

- 2.22 [Entropy, Cross-Entropy and KL](22-entropy-and-cross-entropy.md): what the number means, and which part of it no model can avoid.
- 2.23 [Softmax and Its Gradient](23-softmax.md): from scores to chances, and the gradient "chance given minus chance wanted".
- 2.24 **[Project 2: A Classifier and Its Gradient Checker](24-project-classifier.md)**: first the tool that catches wrong gradients, then the classifier.

Each lesson takes about 2 hours with its lab.

If you begin course 5 now, read 2.19, the step back and 2.21 before lesson 5.7, and 2.20, 2.22 and 2.23 before lesson 5.15. Lessons 2.17 and 2.18 can wait a little.

<a id="examples"></a>
## Symbols and examples in one page

The same symbols come back in all lessons.

| Symbol | Meaning |
| --- | --- |
| $X$, shape $(n, d)$ | the data: one example per row, one feature per column |
| $w$ or $W$ | the weights. $W$ has one row per output |
| $Wx$ and $XW^T$ | one example through a layer, and a whole batch through the same layer |
| $L$ and $\nabla L$ | the loss, and its gradient: one slope for each weight |
| $\eta$ | the learning rate |
| $H$, $\lambda$, $\kappa$ | the table of curvatures, one curvature, and the ratio of the largest to the smallest |
| $E[\cdot]$ | the average over all outcomes, each counted by its chance |
| $\sigma$ | a spread (standard deviation), or the sigmoid function when it is written $\sigma(z)$ |

**The deliveries.** Four made-up deliveries: the distance (in units of 10 km) and the weight (in kg), both measured from their average, and the minutes above average.

| Distance | Weight | Minutes |
| --- | --- | --- |
| 1 | 10 | 13 |
| -1 | 10 | -3 |
| 1 | -10 | 3 |
| -1 | -10 | -13 |

The best weights are 8 and 0.5. The curvatures are 1 and 100, so no single learning rate suits both weights. Lessons 2.8 and 2.21 use this table.

**The digits.** 1,797 small pictures of handwritten digits from scikit-learn, 8 by 8 pixels, so 64 numbers each. Project 2 and the Advanced level use them.

**Five words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| projection | the point on a line or plane that is closest to a given point | [2.2](../beginner/02-dot-products.md) |
| central difference | a slope measured by nudging a number both ways | [2.5](../beginner/05-derivatives.md) |
| curvature | how fast the slope changes when you move | [2.8](../beginner/08-gradient-descent.md) |
| standard error | the typical distance of an average from the truth | [2.12](../beginner/12-sampling-and-clt.md) |
| likelihood | the chance of the data you saw, for given settings | [2.13](../beginner/13-maximum-likelihood.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. You project a vector on a line. What angle does the leftover make with the line, and why?</summary>

A right angle. Otherwise a further step along the line would bring you closer. Gap: lesson [2.2](../beginner/02-dot-products.md).
</details>

<details>
<summary>2. A matrix has the rows [2, 1] and [4, 2]. What is its determinant, and what does it tell you?</summary>

2 × 2 - 1 × 4 = 0. The map squashes the plane onto a line and cannot be undone. Gap: lesson [2.3](../beginner/03-matrices-as-maps.md), section 7.
</details>

<details>
<summary>3. One example goes through a layer as <code>W x</code>. The batch <code>X</code> has one example per row. What do you write, and why?</summary>

`X @ W.T`. Each example now lies on its side, and turning a product on its side reverses the order. Gap: lesson [2.4](../beginner/04-batches-and-einsum.md).
</details>

<details>
<summary>4. What is the slope of ln(3x + 1)?</summary>

3 / (3x + 1). The slope of ln is one over its input, times the slope of the inside. Gap: lesson [2.6](../beginner/06-chain-rule-exp-log.md).
</details>

<details>
<summary>5. The gradient of a loss is [4, -3]. In which direction does the loss fall fastest, and how steeply?</summary>

Along [-4, 3], with a slope of -5 for each unit of length. Gap: lesson [2.7](../beginner/07-gradients.md).
</details>

<details>
<summary>6. A valley has curvature 4. Which learning rates arrive at the bottom?</summary>

Those between 0 and 2/4 = 0.5. At 0.25 one step is enough. Gap: lesson [2.8](../beginner/08-gradient-descent.md), section 2.
</details>

<details>
<summary>7. X is 0 with chance 0.8 and 10 with chance 0.2. What are its mean and its variance?</summary>

The mean is 2. The average square is 20, so the variance is 20 - 4 = 16. Gap: lesson [2.11](../beginner/11-expectation-and-variance.md).
</details>

<details>
<summary>8. A model gets 80% on 100 independent examples. What is the standard error, and how many examples halve it?</summary>

4 points. For 2 points you need 400 examples. Gap: lesson [2.12](../beginner/12-sampling-and-clt.md).
</details>

<details>
<summary>9. Why does bell-shaped noise lead to the squared error?</summary>

Minus the log of the bell curve is the squared distance, up to constants. So the most likely line is the one with the smallest squared misses. Gap: lesson [2.13](../beginner/13-maximum-likelihood.md).
</details>

<details>
<summary>10. Model B beats A by 1 point on the same test images. The 95% range of the difference is -0.5 to 2.5. What do you say?</summary>

That this test cannot tell. B may be better, and it may also be a little worse. Gap: lesson [2.14](../beginner/14-confidence-intervals.md).
</details>

## What you can do at the end

- find out whether features repeat each other, and what that does to the weights
- predict from the curvatures how large a learning rate may be and how long training will take
- derive the gradient of a layer for a whole batch, and get the factor 1/n right
- work out a step of Adam by hand, and say what it repairs and what it hides
- say what a cross-entropy of 0.6 means, and which part of it a better model can remove
- write a softmax loss that survives scores of any size
- prove that your gradient code is right before you train

You will have one project to show: a gradient checker, and a digit classifier that has passed it. This is the maths that course [5](../../05-deep-learning-vision-rl/README.md) uses from lesson 5.7 on, and that course [6](../../06-llms-from-scratch/README.md) expects.

## What this level does not make you ready for

- **Training real networks.** You know the maths of one layer and one loss. Layers, initial weights, normalisation and training loops are course [5](../../05-deep-learning-vision-rl/README.md).
- **Papers with probability in them.** Diffusion models, variational autoencoders and policy gradients use averages over random draws. That is [Advanced](../advanced/README.md).
- **New methods.** You can follow and check a derivation. Finding one takes more practice.
