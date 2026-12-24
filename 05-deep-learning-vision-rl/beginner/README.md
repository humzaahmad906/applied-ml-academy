<p align="center">
  <img width="100%" src="../images/banner.svg" alt="Deep Learning, Vision and RL cover">
</p>

<h1 align="center">5. Deep Learning, Vision and RL: Beginner</h1>

<p align="center">From one neuron to a classifier for your own pictures, and an agent that learns by trying.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | 5.1 [The Job: Networks That See and Act](01-the-job.md) |
| Size | 14 lessons, 2 of them projects. About 29 hours for the lessons, and 1 to 2 days for each project |
| One path only | Vision: 24 hours and one project. Reinforcement learning: 26 hours and one project |
| Before you start | Python up to lesson [1.12](../../01-python-software-engineering/beginner/12-broadcasting.md), eleven lessons of course 2 (nine for the vision path), and four of course 4. The table below names them |
| Tools used | NumPy, PyTorch, torchvision, Pillow, Gymnasium |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You can program in Python, you have met slopes and matrices, and you have never trained a neural network, or only with somebody else's code.

**Start here if you can** write a Python function that loops over a list, find the slope of a simple formula by hand, multiply two small matrices, and say what logistic regression does.

If you already write your own training loop in PyTorch and know what a convolution does, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**What you need, and when**

| Before lesson | Do this first |
| --- | --- |
| 5.1 | Python up to [1.8 Files, One Line at a Time](../../01-python-software-engineering/beginner/08-files-and-iterators.md) |
| 5.2 | Vectors and matrices: lessons [2.1](../../02-maths-for-ml/beginner/01-vectors.md), [2.2](../../02-maths-for-ml/beginner/02-dot-products.md) and [2.3](../../02-maths-for-ml/beginner/03-matrices-as-maps.md). Slopes: [2.5](../../02-maths-for-ml/beginner/05-derivatives.md), [2.6](../../02-maths-for-ml/beginner/06-chain-rule-exp-log.md), [2.7](../../02-maths-for-ml/beginner/07-gradients.md) and [2.8](../../02-maths-for-ml/beginner/08-gradient-descent.md). First models: lessons [4.2](../../04-machine-learning/beginner/02-what-a-model-has-to-beat.md) to [4.5](../../04-machine-learning/beginner/05-logistic-regression.md) |
| 5.5 | [1.11 NumPy Arrays and Speed](../../01-python-software-engineering/beginner/11-numpy-arrays.md), [1.12 Broadcasting](../../01-python-software-engineering/beginner/12-broadcasting.md) and [2.4 Batches, Shapes and Einsum](../../02-maths-for-ml/beginner/04-batches-and-einsum.md) |
| 5.7 | [2.21 Better Steps: Noise, Momentum and Adam](../../02-maths-for-ml/intermediate/21-momentum-and-adam.md) |
| 5.12 | Averages and chances: [2.9 Conditional Probability and Bayes](../../02-maths-for-ml/beginner/09-probability-and-bayes.md) and the start of [2.11](../../02-maths-for-ml/beginner/11-expectation-and-variance.md) |

<a id="lessons"></a>
## Lessons

| Lesson | What you get | Time | Vision only | RL only |
| --- | --- | --- | --- | --- |
| 5.1 [The Job: Networks That See and Act](01-the-job.md) | what the three jobs are, and when a score is good enough | 1 h | yes | yes |
| 5.2 [One Neuron and What It Cannot Do](02-one-neuron.md) | why networks have layers | 2 h | yes | yes |
| 5.3 [A Gradient Engine from Scratch](03-gradient-engine.md) | the slope of every weight in one backward pass | 3 h | yes | yes |
| 5.4 [A Classifier for Many Classes](04-many-classes.md) | a network for many classes, with nothing but NumPy | 3 h | yes | yes |
| 5.5 [Tensors, Shapes and Shape Errors](05-tensors-and-shapes.md) | PyTorch tensors, and the mistakes that raise no error | 2 h | yes | yes |
| 5.6 [Modules, Data and the Training Loop](06-training-loop.md) | a training loop that you can use for years | 3 h | yes | yes |
| 5.7 [Overfitting and What to Do](07-overfitting.md) | how to notice that a network learned by heart, and what helps | 3 h | yes | yes |
| 5.8 [Convolution by Hand](08-convolution.md) | the operation that made networks good at pictures | 2 h | yes | yes |
| 5.9 [A Small CNN](09-small-cnn.md) | a small network, and how much of a shoe it really sees | 2 h, plus training | yes | yes |
| 5.10 [Transfer Learning and Augmentation](10-transfer-learning.md) | a good classifier from few photos | 3 h, plus the lab | yes | no |
| 5.11 **[Project 1: A Classifier for Your Own Pictures](11-project-own-pictures.md)** | your own photos, your own labels, an honest test | 1 to 2 days | yes | no |
| 5.12 [Values and the Bellman Equation](12-values-and-bellman.md) | how good a situation is, worked out on paper | 2 h | no | yes |
| 5.13 [Q-learning and DQN](13-q-learning.md) | an agent that learns by trying | 2.5 h, plus training | no | yes |
| 5.14 **[Project 2: A Cart in a Small World](14-project-cart.md)** | a world that you describe, and a reward that goes wrong | 1 to 2 days | no | yes |

**One path only.** Lessons 5.1 to 5.9 are for everybody. For **vision**, go on with 5.10 and 5.11. You have then finished this level. For **reinforcement learning**, go from 5.9 straight to 5.12. For **language models**, lessons 5.1 to 5.7 are enough to start [course 6](../../06-llms-from-scratch/README.md).

Parts marked **optional** go deeper. Skip them on a first reading. Nothing later in this level needs them. Links to lessons 5.15 and higher lead to the next levels, and you can leave them for later.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 7 matter now. Questions 8 to 10 matter from the lesson that is named.

<details>
<summary>1. What does <code>[2 * x for x in [1, 2, 3]]</code> give?</summary>

The list `[2, 4, 6]`. Gap: lesson [1.5](../../01-python-software-engineering/beginner/05-collections.md).
</details>

<details>
<summary>2. What is the slope of x squared at x = 3?</summary>

It is 2x, so 6. Gap: lesson [2.5](../../02-maths-for-ml/beginner/05-derivatives.md).
</details>

<details>
<summary>3. What is the slope of (2x + 1) squared at x = 1?</summary>

Outside 2 times 3, inside 2, together 12. That is the chain rule. Gap: lesson [2.6](../../02-maths-for-ml/beginner/06-chain-rule-exp-log.md).
</details>

<details>
<summary>4. A matrix has 4 rows and 3 columns, another has 3 rows and 2 columns. What shape has their product?</summary>

4 rows and 2 columns. The two inner sizes must be equal. Gap: lesson [2.3](../../02-maths-for-ml/beginner/03-matrices-as-maps.md).
</details>

<details>
<summary>5. A weight is 2, the slope of the loss is 4, and the learning rate is 0.1. What is the weight after one step?</summary>

2 - 0.1 x 4 = 1.6. We go against the slope. Gap: lesson [2.8](../../02-maths-for-ml/beginner/08-gradient-descent.md).
</details>

<details>
<summary>6. Logistic regression adds up its inputs and gets a score of 0. Which chance does it give?</summary>

0.5. The sigmoid turns a score of 0 into one half. Gap: lesson [4.5](../../04-machine-learning/beginner/05-logistic-regression.md).
</details>

<details>
<summary>7. Why do you keep some data away from training?</summary>

To see how the model does on data that it has not learned from. Gap: lesson [4.3](../../04-machine-learning/beginner/03-splits-and-leakage.md).
</details>

<details>
<summary>8. (From 5.5.) You add an array of shape (3, 1) and one of shape (4,). What shape comes out?</summary>

(3, 4). Both are stretched to fit. Gap: lesson [1.12](../../01-python-software-engineering/beginner/12-broadcasting.md).
</details>

<details>
<summary>9. (From 5.7.) Which two running averages does Adam keep for each weight?</summary>

One of the gradient, and one of its square. Gap: lesson [2.21](../../02-maths-for-ml/intermediate/21-momentum-and-adam.md).
</details>

<details>
<summary>10. (From 5.12.) A move wins 10 points with chance 0.8 and nothing otherwise. What is it worth on average?</summary>

8 points. Gap: lesson [2.11](../../02-maths-for-ml/beginner/11-expectation-and-variance.md).
</details>

## What you can do at the end

- say what a mistake costs, and which score a system needs before it helps anybody
- build a network from nothing, and find every slope with one backward pass
- write a training loop in PyTorch, and find the shape mistakes that raise no error
- tell overfitting from underfitting, and choose a remedy
- explain what a small CNN can see, and what it throws away
- *vision:* photograph, label and split your own pictures, and train a classifier that may say "not sure"
- *agents:* describe a task as states, actions and rewards, find the best possible result, and let a table or a small network learn it

You will have one project for each path to show: a classifier that you tested on things it had never seen, or a cart that learned its way in your own world.

## What this level does not make you ready for

It does not make you ready for most jobs with "computer vision" or "reinforcement learning" in the title. We read public adverts on 24 December 2026, most of them from US companies. Of 76 without a word such as Senior in the title, 37 gave a number of years, and the middle value was 3. Junior titles were nearly all internships, often for students of a master's or doctoral programme.

It does help with an internship, with a tool for the place where you already work, and as a base for [course 6](../../06-llms-from-scratch/README.md) and [course 7](../../07-llm-applications/README.md). You cannot yet find objects in a picture, repair a training run that fails in a new way, or train an agent for a robot. For that, go on to [Intermediate](../intermediate/README.md).
