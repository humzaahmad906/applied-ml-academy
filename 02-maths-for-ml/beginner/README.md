<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Maths for ML cover">
</p>

<h1 align="center">2. Maths for ML: Beginner</h1>

<p align="center">Read a simple model, train it with your own gradient, and say how sure you are.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [2.1 Turning Things into Vectors](01-vectors.md) |
| Size | 16 lessons, 1 of them a project. About 30 hours for the lessons and a day for the project |
| Before you start | School maths, Python up to lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md), and lesson [1.11 NumPy Arrays and Speed](../../01-python-software-engineering/beginner/11-numpy-arrays.md) |
| Tools used | NumPy, SciPy, scikit-learn |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You remember some school maths, you can write a small Python program, and formulas in articles on machine learning stop you.

**Start here if you can** solve an equation with one unknown, read a graph, use sine and cosine a little, and multiply two NumPy arrays. You do not need calculus or statistics. Both start from zero here.

If you already find gradients on paper and put ranges on scores, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 2.1 | [1.11 NumPy Arrays and Speed](../../01-python-software-engineering/beginner/11-numpy-arrays.md) |
| 2.4 | [1.12 Broadcasting](../../01-python-software-engineering/beginner/12-broadcasting.md) |

<a id="lessons"></a>
## Lessons

**Describe things with numbers**

- 2.1 [Turning Things into Vectors](01-vectors.md): which flat is most like this one, and why do the units decide?
- 2.2 [Dot Products, Angles and Projection](02-dot-products.md): compare directions, not sizes.
- 2.3 [A Matrix Is a Map](03-matrices-as-maps.md): what a layer does to its input, and why two layers can be one.
- 2.4 [Batches, Shapes and Einsum](04-batches-and-einsum.md): many examples at once, and the bugs that raise no error.

**Make a model better, step by step**

- 2.5 [Derivatives](05-derivatives.md): which way should this number move?
- 2.6 [The Chain Rule, Exp, Log and Sigmoid](06-chain-rule-exp-log.md): why the wrong loss stops a very wrong model from learning.
- 2.7 [Gradients: Slopes in Many Directions](07-gradients.md): one slope for each weight, and how to check them.
- 2.8 [Gradient Descent and the Learning Rate](08-gradient-descent.md): how far to step, and when it explodes.

**Reason about chance**

- 2.9 [Conditional Probability and Bayes](09-probability-and-bayes.md): the alarm rings. How likely is fraud?
- 2.10 [Random Variables and Distributions](10-distributions.md): how often do five requests arrive together?
- 2.11 [Expectation, Variance and Covariance](11-expectation-and-variance.md): when does averaging two models help?
- 2.12 [Samples and the Central Limit Theorem](12-sampling-and-clt.md): how much does a score move by luck alone?
- 2.13 [Maximum Likelihood](13-maximum-likelihood.md): where squared error and log loss come from.

**Decide**

- 2.14 [Confidence Intervals and the Bootstrap](14-confidence-intervals.md): 50 out of 50, and still not perfect.
- 2.15 [Is It Luck? Permutation Tests](15-permutation-tests.md): four wins out of five may mean nothing.
- 2.16 **[Project 1: Is the Blood Test Worth It?](16-project-blood-test.md)**: two models, your own gradient, one decision.

Each lesson takes about 2 hours with its lab. If you are new to all of it, plan 3.

Parts marked **optional** go deeper. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 2.17 and higher lead to the next levels, and you can leave them for later.

**In a hurry for course 4?** Lessons 2.1 to 2.8 are enough to begin it. Read 2.9 to 2.15 while you go, at the latest when a lesson there names them.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 3 are school maths. No lesson of this series repeats it from the start, so if all three are strange, a school book is the better first step.

<details>
<summary>1. For which w is 8w - 24 = 0?</summary>

3. Add 24 on both sides, then divide by 8. You will solve this exact equation in lesson 2.5. Gap: equations with one unknown, from school.
</details>

<details>
<summary>2. You walk 3 km east and 4 km north. How far are you from the start in a straight line?</summary>

5 km, because 9 + 16 = 25. Gap: Pythagoras, from school. Lesson [2.1](01-vectors.md) uses it and shows it once more.
</details>

<details>
<summary>3. What is 2³ × 2⁴, and what is 10⁻²?</summary>

2⁷ = 128, and 0.01. Gap: powers, from school. You need them in lesson 2.6.
</details>

<details>
<summary>4. <code>def f(x): return x * x</code>. What is <code>f(f(2))</code>?</summary>

16. The inner call gives 4, and the outer one works on that 4. Gap: lesson [1.6](../../01-python-software-engineering/beginner/06-functions-and-modules.md).
</details>

<details>
<summary>5. What does <code>[a * b for a, b in zip([1, 2], [3, 4])]</code> give?</summary>

`[3, 8]`. Gap: lessons [1.4](../../01-python-software-engineering/beginner/04-decisions-and-loops.md) (`zip`) and [1.5](../../01-python-software-engineering/beginner/05-collections.md) (the short form of the loop).
</details>

<details>
<summary>6. What is the difference between <code>[1, 2, 3] * 2</code> and <code>np.array([1, 2, 3]) * 2</code>?</summary>

The list is repeated and has six entries. The array is doubled: 2, 4, 6. Gap: lesson [1.11](../../01-python-software-engineering/beginner/11-numpy-arrays.md).
</details>

<details>
<summary>7. A script stops with ten lines of error text. Where do you look first?</summary>

At the last line, which names the error, and then at the last line of your own code above it. Gap: lesson [1.7](../../01-python-software-engineering/beginner/07-errors-and-debugging.md).
</details>

<details>
<summary>8. (From 2.4.) <code>X</code> has the shape (100, 3). What does <code>X.mean(axis=0)</code> give?</summary>

Three numbers, the mean of each column. Gap: lesson [1.12](../../01-python-software-engineering/beginner/12-broadcasting.md).
</details>

<details>
<summary>9. (From 2.4.) You subtract an array of shape (3,) from one of shape (3, 1). What shape comes out?</summary>

(3, 3), every value against every other one. Gap: lesson [1.12](../../01-python-software-engineering/beginner/12-broadcasting.md).
</details>

## What you can do at the end

- read the formula of a linear model or a layer, and say what each shape is
- find a gradient on paper, and prove with a small script that it is right
- choose a learning rate, and explain why another one explodes
- turn "the alarm rang" into a chance, with a table of counts
- say which story about noise is behind a loss
- put a range on a score, and on the difference between two models
- write the rule for a decision before you see the result

You will have one project to show: a page that says whether a blood test is worth it, with a range.

## What this level does not make you ready for

- **Networks.** You can follow one layer and one weight vector. Training a network with several layers needs [Intermediate](../intermediate/README.md), at the latest from lesson 5.15 on. Lesson 5.7 already uses lesson [2.21](../intermediate/21-momentum-and-adam.md).
- **A job by itself.** Maths supports a job in data or machine learning. It is not one. Go on with course [4](../../04-machine-learning/README.md), where you use all of this on real questions.
- **Statistics as a profession.** You can compare two models honestly. Planning a medical study is another matter.
