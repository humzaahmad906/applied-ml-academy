<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Maths for ML cover">
</p>

<h1 align="center">2. Maths for ML: Advanced</h1>

<p align="center">Take a table apart, find a slope through random draws, check a paper, defend a decision.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [2.25 SVD from Scratch](25-svd.md) |
| Size | 7 lessons, 2 of them projects. About 11 hours for the lessons and 1.5 days for the projects |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job or studies in which you train networks and derive gradients |
| Tools used | NumPy, SciPy, scikit-learn, Pillow |
| Install | [Set up once](../README.md#setup) |
| After this | Courses [5](../../05-deep-learning-vision-rl/README.md) and [6](../../06-llms-from-scratch/README.md), where most lessons lead to papers |

## Who this is for

You train models, at work or in your studies. Now you want to read the maths in a paper and not skip it, adapt a method, or defend a result in front of people who ask hard questions.

**Start here if you can** find the eigenvalues of a small symmetric matrix, derive the gradient of a softmax layer, explain every symbol in Adam, and say what KL measures.

You do not have to read all seven lessons in a row. 2.25 to 2.27 belong together. 2.28 and 2.29 prepare you for diffusion models and reinforcement learning. 2.30 stands almost alone. The final project needs 2.26.

<a id="lessons"></a>
## Lessons

**Take a table apart**

- 2.25 [SVD from Scratch](25-svd.md): the best small copy of any table, and how much it loses. About 2 hours.
- 2.26 [PCA: Directions That Matter](26-pca.md): 64 axes down to a few, and when that is a mistake. About 2 hours.
- 2.27 **[Project 3: An Image Compressor](27-project-image-compression.md)**: your SVD against JPEG, at equal bytes. About half a day.

**Work with noise**

- 2.28 [The Bell Curve in Many Dimensions](28-multivariate-normal.md): what one column says about another. About 2 hours.
- 2.29 [The Slope of an Average](29-slope-of-an-average.md): two ways to find a slope through a random draw, and where each one fails. About 2 hours.

**Judge**

- 2.30 [Read the Maths in a Paper](30-read-the-maths-in-a-paper.md): fill in a missing line, and break a bound with a pencil. About 3 hours.
- 2.31 **[Final Project: Which Model Do We Ship?](31-final-project.md)**: a rule, a margin, one look at the test set, and a report. About a day.

The final project compares two digit classifiers and builds on the code of Project 2. If you did not do that project, read sections 1 to 5 of lesson [2.24](../intermediate/24-project-classifier.md) first. The code is ready to use.

<a id="examples"></a>
## Symbols and examples in one page

| Symbol | Meaning |
| --- | --- |
| $X$, shape $(n, d)$ | the data: one example per row, one feature per column |
| $Wx$ and $XW^T$ | one example through a layer, and a whole batch |
| $\eta$ | the learning rate |
| $\lambda$, $\kappa$ | an eigenvalue or curvature, and the ratio of the largest to the smallest |
| $C$ | a covariance matrix. Papers often write $\Sigma$ for it. In lesson 2.25, $\Sigma$ is the table of singular values |
| $E[\cdot]$, $\text{Var}$, $\text{Cov}$ | average, variance, covariance |
| $N(\mu, \sigma^2)$ | the bell curve with mean $\mu$ and variance $\sigma^2$ |

**The digits.** 1,797 small pictures of handwritten digits from scikit-learn, 8 by 8 pixels, so 64 numbers each. Lessons 2.26 and 2.31 use them.

**The classifier.** One linear layer from 64 pixels to 10 scores, then softmax, trained on cross-entropy with a small penalty on the weights. It is Project 2 and model A of the final project.

**Five words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| rank | the number of columns that are not a mix of the others | [2.17](../intermediate/17-rank.md) |
| eigenvector | a direction that a matrix only stretches, by its eigenvalue | [2.19](../intermediate/19-eigenvalues.md) |
| covariance | how two numbers move together, around their means | [2.11](../beginner/11-expectation-and-variance.md) |
| KL | the extra cost of believing the wrong distribution | [2.22](../intermediate/22-entropy-and-cross-entropy.md) |
| paired difference | the gain on each example, when both models see the same ones | [2.14](../beginner/14-confidence-intervals.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. A table has the rows [1, 2], [2, 4] and [3, 6]. What is its rank?</summary>

1. The second column is twice the first, so it adds nothing. Gap: lesson [2.17](../intermediate/17-rank.md).
</details>

<details>
<summary>2. The columns of your data depend on each other. Are the best weights unique? Are the best predictions?</summary>

The predictions are. The weights are not: many weights give the same predictions. Gap: lesson [2.18](../intermediate/18-least-squares.md).
</details>

<details>
<summary>3. The table of curvatures has the rows [3, 1] and [1, 3]. What is the largest learning rate that does not explode?</summary>

Just below 2/4 = 0.5. The direction [1, 1] is stretched by 4, more than the 3 on the diagonal suggests. Gap: lessons [2.19](../intermediate/19-eigenvalues.md) and [2.8](../beginner/08-gradient-descent.md), section 3.
</details>

<details>
<summary>4. A batch goes through <code>Z = X @ W.T</code>. D holds the gradient of the loss for Z. What is the gradient for W?</summary>

`D.T @ X`. It has the shape of W: outputs by inputs. Gap: lesson [2.20](../intermediate/20-matrix-chain-rule.md).
</details>

<details>
<summary>5. The first gradient of a weight is 4. How long is the first step of Adam? And if the gradient is 4,000?</summary>

One learning rate, both times. The size of the gradient cancels. Gap: lesson [2.21](../intermediate/21-momentum-and-adam.md).
</details>

<details>
<summary>6. The cross-entropy of your model is stuck at 0.6. Is the model bad?</summary>

You cannot tell from this number. Part of it is entropy, which no model can remove. The rest is KL. Gap: lesson [2.22](../intermediate/22-entropy-and-cross-entropy.md).
</details>

<details>
<summary>7. Softmax gives the chances 0.7, 0.2 and 0.1, and the second class is right. What is the gradient of the loss for the scores?</summary>

[0.7, -0.8, 0.1]: the chance given minus the chance wanted. Gap: lesson [2.23](../intermediate/23-softmax.md).
</details>

<details>
<summary>8. Your gradient has the right shape and the loss falls. How do you find out whether it is right?</summary>

Compare it with central differences, at random weights and in 64 bits. Wrong gradients can pass both other tests. Gap: lessons [2.20](../intermediate/20-matrix-chain-rule.md) and [2.24](../intermediate/24-project-classifier.md).
</details>

<details>
<summary>9. X and Y both have variance 1, and their correlation is 0.6. What is the variance of X + Y?</summary>

1 + 1 + 2 × 0.6 = 3.2. Gap: lesson [2.11](../beginner/11-expectation-and-variance.md).
</details>

<details>
<summary>10. A comparison gives p = 0.03. Is the chance 3% that the models are equally good?</summary>

No. If they were equally good, a gap at least this large would turn up in 3% of the cases. Gap: lesson [2.15](../beginner/15-permutation-tests.md).
</details>

If you miss one or two, read the lessons that are named. If you miss four or more, take [Intermediate](../intermediate/README.md) first. It is faster than reading Advanced twice.

## What you can do at the end

- make the best small copy of a table, and say exactly what it loses
- find the directions in which data varies, and notice when they are the wrong ones to keep
- draw from a bell curve in many dimensions, and update it when you learn one of its values
- choose between two ways to a gradient when there is randomness inside, and predict which one is noisier
- read a derivation in a paper, list what it assumes, and test it with small numbers
- write a decision that a stranger can check, and say "this test cannot tell" when that is true

You will have two projects to show: a compressor with an honest comparison, and a one-page decision between two models.

## What this level does not make you

- **A mathematician.** We derive what models need. Proofs about convergence, measure theory and much of statistics are not here.
- **A researcher.** Research roles ask for papers of your own, and often for a degree. These lessons help you read the work of others.
- **Ready for every paper.** Some fields bring their own tools, such as differential equations or optimal transport. You will know how to list what you are missing.
