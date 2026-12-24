<p align="center">
  <img width="100%" src="../images/banner.svg" alt="LLMs from Scratch cover">
</p>

<h1 align="center">6. LLMs from Scratch: Beginner</h1>

<p align="center">From a table of counts to a story model that you trained on a budget fixed before the first run.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [6.1 The Job: From a Question to a Trained Model](01-the-job.md) |
| Size | 13 lessons, 1 of them a project. About 26 hours for the lessons, plus training, and 1 to 2 days for the project |
| Before you start | Python, [course 2](../../02-maths-for-ml/README.md) and lessons 5.2 to 5.7 and 5.15 to 5.18 of [course 5](../../05-deep-learning-vision-rl/README.md). A few lessons need one more lesson, see below |
| Tools used | NumPy, PyTorch, regex. Transformers for one check in 6.8 |
| Install | [Set up once](../README.md#setup) |
| Next level | [Intermediate](../intermediate/README.md) |

## Who this is for

You can train a small neural network in PyTorch, and you know what a gradient, a softmax and a conditional probability are. You have never built a language model, or you have only used one through an API.

**Start here if you can** write a PyTorch training loop, explain what cross-entropy measures, and multiply two matrices by hand.

If you have already trained a transformer from scratch, look at the check on the [Intermediate page](../intermediate/README.md#check). You may be able to start there.

**You need a little more before these lessons:**

| Before lesson | Do this first |
| --- | --- |
| 6.2 | [1.11 NumPy Arrays and Speed](../../01-python-software-engineering/beginner/11-numpy-arrays.md) and [2.9 Conditional Probability and Bayes](../../02-maths-for-ml/beginner/09-probability-and-bayes.md) |
| 6.4 | [2.23 Softmax and Its Gradient](../../02-maths-for-ml/intermediate/23-softmax.md) and [5.6 Modules, Data and the Training Loop](../../05-deep-learning-vision-rl/beginner/06-training-loop.md) |
| 6.5 | [4.5 Logistic Regression](../../04-machine-learning/beginner/05-logistic-regression.md), for the sigmoid and log-loss |
| 6.9 | [2.20 The Chain Rule with Matrices](../../02-maths-for-ml/intermediate/20-matrix-chain-rule.md) |
| 6.10 | [2.21 Better Steps: Noise, Momentum and Adam](../../02-maths-for-ml/intermediate/21-momentum-and-adam.md) |
| 6.13 | [1.14 What a Commit Stores](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md), to commit your settings before the first run |

<a id="lessons"></a>
## Lessons

- 6.1 [The Job: From a Question to a Trained Model](01-the-job.md): what the job hands over, and why every claim needs a pass mark first. About 1 hour
- 6.2 [Counting: the Bigram Model](02-bigram-model.md): the first model, perplexity, and the baseline every model must beat. About 2 hours
- 6.3 [A Byte-Level BPE Tokenizer](03-bpe-tokenizer.md): the tokenizer that every later lesson uses. About 3 hours
- 6.4 [From Counts to a Trained Model](04-neural-next-token.md): embeddings, logits and the starting loss. About 3 hours
- 6.5 [Word Vectors](05-word-vectors.md): what vectors learn from neighbours, and what they cannot. About 2.5 hours
- 6.6 [Attention by Hand](06-attention-by-hand.md): attention worked with pencil and paper, then tested. About 2 hours
- 6.7 [Many Heads and Positions: RoPE and Long Context](07-heads-and-rope.md): heads, and how a model knows where a word stands. About 2.5 hours
- 6.8 [The Transformer Block](08-transformer-block.md): feed-forward, residual path, norms, and every parameter counted. About 2 hours
- 6.9 [Counting the Cost: FLOPs and Memory](09-flops-and-memory.md): whether a run fits and how long it takes, on paper. About 2 hours
- 6.10 [Training the Model](10-training-loop.md): a loop that does not shift wrong, leak or blow up. About 2 hours, plus training
- 6.11 [Choosing the Next Token](11-decoding.md): greedy, beams, sampling and their traps. About 2 hours
- 6.12 [The KV Cache](12-kv-cache.md): writing faster without changing one token. About 2 hours
- 6.13 **[Project 1: A Story Model from Scratch](13-project-story-model.md)**: all the parts together, three seeds against a fair baseline. About a day, two on a laptop

Parts marked **optional** go deeper. Skip them on a first reading: nothing later in this level needs them. Links to lessons 6.14 and higher lead to the next levels, and you can leave them for later.

<a id="check"></a>
## Are you ready to start?

Answer in your head, then open the answer. Questions 1 to 6 matter now. Questions 7 to 9 matter from the lesson that is named.

<details>
<summary>1. A model gives probability 1/4 to the right next token. What is its cross-entropy loss for that token?</summary>

$-\ln(1/4) = \ln 4 = 1.386$ nats. Gap: lesson [2.22](../../02-maths-for-ml/intermediate/22-entropy-and-cross-entropy.md).
</details>

<details>
<summary>2. What is the gradient of softmax followed by cross-entropy with respect to the scores?</summary>

The predicted probabilities minus the one-hot target, $p - y$. Gap: lesson [2.23](../../02-maths-for-ml/intermediate/23-softmax.md).
</details>

<details>
<summary>3. <code>x</code> has shape [32, 256, 64] and <code>W</code> has shape [64, 128]. What is the shape of <code>x @ W</code>?</summary>

[32, 256, 128]. The last axis of `x` meets the first axis of `W`. Gap: lesson [5.5](../../05-deep-learning-vision-rl/beginner/05-tensors-and-shapes.md).
</details>

<details>
<summary>4. In a PyTorch training step, in which order do you call <code>backward</code>, <code>step</code> and <code>zero_grad</code>, and why?</summary>

`zero_grad`, then `backward`, then `step` (or `zero_grad` at the end). Gradients add up across calls, so old ones must be cleared. Gap: lesson [5.6](../../05-deep-learning-vision-rl/beginner/06-training-loop.md).
</details>

<details>
<summary>5. What is P(B | A), in words and as a formula?</summary>

The chance of B among the cases where A happened: $P(A \text{ and } B) / P(A)$. Gap: lesson [2.9](../../02-maths-for-ml/beginner/09-probability-and-bayes.md).
</details>

<details>
<summary>6. A loss falls far below every baseline after 20 steps. Why should that worry you?</summary>

It is often a leak: the answer is somewhere in the input. Check the targets before you celebrate. Gap: lesson [5.18](../../05-deep-learning-vision-rl/intermediate/18-broken-training.md).
</details>

<details>
<summary>7. (From 6.5.) What does a sigmoid give for 0, and what is the log-loss of predicting 0.8 for a true 1?</summary>

0.5, and $-\ln 0.8 = 0.223$. Gap: lesson [4.5](../../04-machine-learning/beginner/05-logistic-regression.md).
</details>

<details>
<summary>8. (From 6.9.) For Y = XW and a loss L, what is the gradient with respect to W?</summary>

$X^\top \, \partial L / \partial Y$. Gap: lesson [2.20](../../02-maths-for-ml/intermediate/20-matrix-chain-rule.md).
</details>

<details>
<summary>9. (From 6.10.) What does Adam's second average do to the size of each step?</summary>

It divides each weight's step by the typical size of its recent gradients, so weights with large gradients take smaller steps. Gap: lesson [2.21](../../02-maths-for-ml/intermediate/21-momentum-and-adam.md).
</details>

## What you can do at the end

- explain what a research engineer on language models hands over, and write a pass mark before a run
- build a tokenizer, a transformer, a training loop, a sampler and a KV cache, each with a test that catches its silent mistakes
- count the parameters, FLOPs and memory of a model on paper, and check the paper against the machine
- train a story model with three seeds and show that every seed beats a fair baseline on the same tokens
- read samples critically, and say what a loss number does not tell you

You will have one project to show: a story model trained from scratch, with its budget, its scores and its samples.

## What this level does not make you ready for

It does not make you ready for most jobs in this field. We read 104 adverts on 24 December 2026, and almost none were junior. People usually come in through a fellowship, a residency or a research internship, or from a neighbouring job. This level helps with those routes, with work near language models in a job you already have, and as the base for [course 7](../../07-llm-applications/README.md). For the working job, go on to [Intermediate](../intermediate/README.md): fair experiments, speed, evaluation, scale and serving.
