# 6.1 The Job: From a Question to a Trained Model

Here is an example. Your team trains a small model that writes children's stories. Two versions finished last night. They differ in one part, the one that tells the model where each word stands in the text. Each was tested on stories it had never seen, and got one number, its **loss**: how surprised the model was, on average, by the word that really came next. Lower is better.

| Version | Loss on unseen stories (example numbers) |
|---|---|
| A, old part | 1.92 |
| B, new part | 1.90 |

Your lead asks: "Do we switch to B?"

B has the lower number. Before you read on, write down what you would want to know before you say yes.

By the end you will be able to:

- say what a research engineer on language models hands over, in three kinds of team
- name the steps from raw text to a served model, and a silent mistake at each one
- write an experiment card with a pass mark, before the first run
- work out by hand how often luck alone would pass your test, and what the test costs
- say how the job changes with experience

**You need:** Python. Nothing about language models. **Time:** about 1 hour.

The code is in [`code/job_lab.py`](../code/job_lab.py). It needs only Python and trains no model.

## 1. What the job is

A **language model** is a program that reads a text and gives a probability to everything that could come next. A **research engineer** on language models turns a question about such a model into runs and numbers that other people can trust. They also write the code that trains, scores and serves it. A **run** is one training of a model from start to end.

Most of this work is code and measurement, not new mathematics. Your lead did not ask you to invent the new part, but to find out whether it helps. "1.90 is less than 1.92" is not yet an answer.

Mistakes are costly, because a run takes hours on a laptop, or a great deal of money on many machines. And many mistakes raise no error. A model with a bug can still train, print a loss and write sentences. So the job is full of small tests that catch silent mistakes.

## 2. The path of a model

![Seven boxes in a row: text, tokens, model, training, score, tuning, serving. After the score, an arrow goes back to the model: change one thing, train again](../images/model-path.svg)

The numbers under the boxes are lessons of this course. Each step has its own silent mistake, for example:

| Step | What happens | What can go wrong without an error | Lessons |
|---|---|---|---|
| **Text** | Collect and clean what the model will read | The test stories are also in the training stories, so the score looks too good | [6.22](../intermediate/22-pretraining-data.md) |
| **Tokens** | Cut the text into small pieces, called tokens. The model reads and writes these | Two models cut the text differently, and someone compares their losses | [6.2](02-bigram-model.md), [6.3](03-bpe-tokenizer.md) |
| **Model** | Build the network that turns tokens into a prediction | A position can see the token that it should predict | [6.4](04-neural-next-token.md) to [6.8](08-transformer-block.md) |
| **Training** | Work out the cost, then adjust the weights step by step | The run is too short, and someone blames the model | [6.9](09-flops-and-memory.md), [6.10](10-training-loop.md), later [6.21](../intermediate/21-scaling-laws.md) and [6.24](../intermediate/24-many-gpus.md) |
| **Score** | Measure the model on text it has not seen | A difference made by luck is reported as a gain | [6.20](../intermediate/20-evaluating-base-models.md), and every project |
| **Tuning** | Teach the model to follow requests, not only to continue text | The model learns to please the judge, not to be right | [6.25](../intermediate/25-post-training-theory.md), [6.26](../intermediate/26-distillation.md) |
| **Serving** | Write text for users, fast and cheaply | A faster version writes slightly different text | [6.11](11-decoding.md), [6.12](12-kv-cache.md), then [6.27](../intermediate/27-open-a-released-model.md) to [6.31](../intermediate/31-project-inference-engine.md) |

In Beginner you walk this path once, on a small model. Links to 6.14 and higher lead to the next level. Leave them for later.

Look at the dashed arrow: change one thing, train again, compare. The lead's question sits at the end of one turn of this loop.

## 3. Three kinds of team

Adverts for this job fall into three families. To tell them apart, ask what the person hands over:

| Family | Hands over | An example question |
|---|---|---|
| **Pre-training** | A **base model**: it has read a great deal of text and can continue any text. With it come its scores and its cost | "Does the new mix of data give a lower loss for the same amount of computing?" |
| **Post-training** | A model that follows requests, and tests that show it | "The reward went up. Are the answers really better?" |
| **Inference** | A server that gives the same text faster and cheaper | "The new code is 20% faster. Is the text exactly the same?" |

A **reward** is a score that a program or another model gives to an answer, so that training can push the model towards better ones. **Inference** means using a trained model, as opposed to training it.

In all three, something looks better on one number, and somebody has to find out whether it *is* better.

## 4. The experiment card

Back to A and B. How many runs were there? Did both read the same text? Are both the same size? An **experiment card** collects such answers in seven lines. You fill it in **before the first run**.

| Line | Card for A against B |
|---|---|
| **Question** | Does our story model predict stories better with the new position part (B) than with the old one (A)? |
| **The one change** | The position part. The old one is a table of learned numbers. The new one is called RoPE. You build both in lesson [6.7](07-heads-and-rope.md) |
| **What stays equal** | The same 16,384,000 training tokens, 2,000 steps, the same learning rate, the same tokenizer, and the number of weights within 1% |
| **The score** | Loss per token on the same 999,936 tokens of unseen stories, measured once, at the end of training |
| **The pass mark** | Three runs of each version. B passes if **every** B run has a lower loss than **every** A run |
| **The cost** | 6 runs of about 55 minutes, about 5.5 hours (section 6) |
| **What it cannot tell you** | Whether B also wins in a larger model, on longer texts, on other data, or with another learning rate |

**"What stays equal" takes work.** Our model A has 5,836,032 weights, and 65,536 of them are the old position table. RoPE needs no table, so B would be $65{,}536 / 5{,}836{,}032 = 1.12\%$ smaller. If B then lost, was it the new part or the smaller size? So B gets a slightly wider layer in another place, until both sizes agree within 1%. [Project 2](../intermediate/19-project-modern-model.md) does that sum.

### Why the pass mark comes first

Suppose you look at the losses first and then decide what counts as a win. All B runs are lower? You say "every run". Only the mean? "On average". Only one? "The best run". With a free choice of rule, nearly every result becomes a win. A rule that was written down first can fail, and that gives a pass its value.

## 5. How often does luck pass the test?

A run starts from random weights and reads the text in a random order. The starting number of the random generator is called the **seed**. Another seed gives another loss.

So here is the question to ask of any test: **if the change does nothing, how often will it pass anyway?**

**One run each.** If the new part does nothing, A and B are two draws from the same hat. B is the lower one half of the time. Luck passes this test 1 time in 2. The two numbers of this morning are no better than a coin.

**Two runs each.** Now there are four losses. Sort them from lowest to highest and write down only the letters. Six orders are possible:

`BBAA`, `BABA`, `BAAB`, `ABBA`, `ABAB`, `AABB`

If the new part does nothing, all six are equally likely. Only the first one, with both B runs below both A runs, passes. That is 1 in 6.

**Three runs each.** Six losses. In how many ways can the three B's take three of the six places? The first B has 6 places to choose from, the second 5, the third 4. The order of the three B's does not matter, and three things can be put in $3 \times 2 \times 1 = 6$ orders, so we divide by 6:

$$
\binom{6}{3} = \frac{6 \times 5 \times 4}{3 \times 2 \times 1} = 20
$$

The symbol on the left is read "6 choose 3". Only `BBBAAA` passes, so luck passes this test **1 time in 20**.

This is a small permutation test, the method of lesson [2.15](../../02-maths-for-ml/beginner/15-permutation-tests.md). Projects 1 and 2 use the same rule: three seeds, and every one must win.

**Read it on an example.** Suppose the six runs end like this (example numbers):

| | Seed 0 | Seed 1 | Seed 2 | Mean | Spread |
|---|---|---|---|---|---|
| A | 1.92 | 1.95 | 1.93 | 1.933 | 0.03 |
| B | 1.90 | 1.91 | 1.93 | 1.913 | 0.03 |

The **spread** is the largest minus the smallest: what the seed alone does to the loss. B is 0.02 better on average. But the worst B (1.93) is not below the best A (1.92). B does not pass. The report says: "0.02 lower on average, less than the spread between seeds. Not shown."

**A pass is not a proof.** A team that tests 20 useless changes should expect about one pass. **A fail does not show that B is useless.** The gain may be real and too small for three runs, so write "not shown". Lesson [6.14](../intermediate/14-an-experiment-that-answers.md) works out how small a gain a test can see.

## 6. What does the answer cost?

Work this out before the first run too. One run does 2,000 steps. Each step reads 32 pieces of text of 256 tokens:

$$
2{,}000 \times 32 \times 256 = 16{,}384{,}000 \text{ tokens}
$$

Suppose your computer trains on 5,000 tokens a second (an example speed; yours will differ):

$$
\frac{16{,}384{,}000}{5{,}000} = 3{,}277 \text{ seconds} \approx 55 \text{ minutes}
$$

Three runs of A and three of B are $6 \times 55 = 330$ minutes, or 5.5 hours.

**Never guess the speed.** Time a few real training steps and divide. [Project 1](13-project-story-model.md) has a command for it. At 500 tokens a second, the same plan takes 55 hours, and you want to know that before you start.

Then ask whether the answer is worth 5.5 hours. If nobody will act on it, do not run the experiment. Here somebody will, so you can tell your lead:

> "Not yet. B was 0.02 lower, but that is one run each, and luck gives that half of the time. I suggest three runs of each, the same size and the same text. It takes about 5.5 hours. If every B run beats every A run, we switch. If not, we keep A, because we have not shown a gain. Shall I start?"

## 7. How the job grows

The University of Washington describes its research engineers in [eight levels](https://hr.uw.edu/wp-content/uploads/2026/08/RSE-Career-Path-Guidelines.pdf) (read on 24 December 2026). The guide covers all of science, not only language models.

**At first, you are trusted to do a clear task well.** The first level "solves well-defined problems using accepted methods and techniques". Someone else has chosen the question and the method. You build the part, test it, and report honestly what came out. This is our **Beginner** level.

**Then you choose the method.** The third level "evaluates, selects and applies" standard techniques. You get a question such as the lead's, and you write the card yourself. You also find out where the time goes and make it faster. This is our **Intermediate** level.

**As a senior you decide what is worth doing.** Higher levels of the guide identify "root causes", start new projects and mentor others. On language models, this means choosing which run deserves the computing time and finding out why a long run broke in the middle. This is our **Advanced** level.

## 8. An honest word on job adverts

We read 104 adverts for this job, from 26 organisations, on 24 December 2026. Only one was a junior route: a programme of four months for new researchers. 33 had Senior, Staff, Principal or Lead in the title, and the other 70 had no such word.

32 of the 104 gave a number of years. The middle value was 5. That number mixes all levels, and most of the 32 were senior or staff roles. It is one sample from one day.

So Beginner alone does not make you ready for most of these jobs. People usually come in one of two ways:

- **Through a fellowship, a residency or a research internship**: a fixed period in which you do a small project with a mentor.
- **From a neighbouring job**, such as machine learning engineer, or software engineer on the systems that serve models.

For both, it helps to have one project that you can explain line by line: the question, the pass mark, the cost, the result, and what it does not say.

## 9. The lab: test the test

> Run it yourself: `python code/job_lab.py check` (from the folder `06-llms-from-scratch/`)

All commands of this course start from that folder. If your computer does not know `python`, see [Set up once](../README.md#setup). The command repeats the sums of this lesson. Each line should start with `ok`.

The pass mark and its luck are two short functions:

```python
def all_below(new, old):
    return max(new) < min(old)

def by_luck(n_new, n_old):
    return 1 / math.comb(n_new + n_old, n_new)
```

`all_below` is the rule from the card: the worst new run must beat the best old one. `by_luck` is the sum from section 5. A third function, `simulate`, tests that sum: it draws both sides from the same bell curve, so the change does nothing, and counts how often it passes in 100,000 trials.

> Run it yourself: `python code/job_lab.py luck --seeds 3`

It prints the exact chance and the simulated one. They should agree closely, but not to the last digit, because the simulation has luck of its own. Then do exercise 1 on paper, and check it with `--seeds 4`.

> Run it yourself: `python code/job_lab.py card`

It prints the card for A against B, and a line with its gaps. Now empty the text of `pass_mark` in the script and run it again. The gap is named. The program finds an **empty** line, not a **bad** one: "B should be better" fills the box and is no pass mark.

## 10. Where it breaks

- **A card filled in after the run.** It cannot fail. Commit it before you start, so the order is on record.
- **One seed for each version.** Luck passes 1 time in 2.
- **Runs that read different amounts of text.** The one that read more will usually have the lower loss, whatever you changed.
- **A pass mark that moves when the result is close.** "Two out of three is nearly all" is a new, easier test, and luck passes it more often.
- **A speed that was guessed.** The time runs out after two of six runs, and somebody draws a conclusion from two.

## Exercises

**1. By hand.** You train four seeds of each version. What is the chance by luck that every B is below every A? (Answer: $1/\binom{8}{4}$. $\frac{8 \times 7 \times 6 \times 5}{4 \times 3 \times 2 \times 1} = \frac{1{,}680}{24} = 70$, so 1 in 70.)

**2. By hand.** You cut each run to 500 steps. How many tokens is that, and how long does one run take at 5,000 tokens a second? (Answer: $500 \times 32 \times 256 = 4{,}096{,}000$ tokens, and $4{,}096{,}000 / 5{,}000 = 819$ seconds, about 14 minutes.) What do you lose? (Answer: the version that wins after 500 steps need not win after 2,000.)

**3. Find the trap.** The model knows 4,096 different tokens. Fill in a card for the question "Is a tokenizer with 8,192 tokens better?" Which line is the trap? (Answer: the score. A tokenizer with more tokens cuts the same story into fewer, longer pieces. Each piece is harder to guess, so loss per token cannot be compared between the two. Lesson [6.20](../intermediate/20-evaluating-base-models.md) divides by the number of bytes in the text instead, which is the same for both.)

**4. Good number, bad work.** For each family, name what it hands over, and one way it can look good and be wrong. (Answer, for example: pre-training hands over a base model, and its loss is low because the test text was in the training text. Post-training hands over a model that follows requests, and its reward is high because the judge likes long answers. Inference hands over a server, and it is fast because a bug skips part of the calculation, so the text is no longer the same.)

## Check yourself

<details>
<summary>Why must the pass mark be written before the run?</summary>

After the run you can find a rule that the result passes, almost every time. Only a rule that was fixed first can fail, so only that rule tells you something when it passes.
</details>

<details>
<summary>Why does one pair of runs prove nothing?</summary>

Two runs of the same model end at different losses because of the seed. If the change does nothing, the new version is still lower half of the time.
</details>

<details>
<summary>What does Beginner not make you ready for?</summary>

Most adverts for this job, because almost none are junior. It is a base for a fellowship, a residency, an internship or a neighbouring job, and for Intermediate.
</details>

## Summary

- A research engineer turns a question about a model into runs and numbers that others can trust, and writes the code that trains, scores and serves the model.
- Pre-training hands over a base model, post-training a model that follows requests, inference a server.
- An experiment card has seven lines: question, change, what stays equal, score, pass mark, cost, and what it cannot tell you. Fill it in before the first run.
- With three seeds each and the rule "every new run beats every old run", a useless change passes 1 time in 20. With one seed each it is 1 in 2.
- Work out the cost with a measured speed, and ask whether anyone will act on the answer.

**Next: [6.2 Counting: the Bigram Model](02-bigram-model.md).** You know what the job hands over and how a claim is tested. We start with the simplest model that predicts text at all, and the score that every later model must beat.

## Further reading

- University of Washington, [*Research Scientist/Engineer Career Path Guidelines*](https://hr.uw.edu/wp-content/uploads/2026/08/RSE-Career-Path-Guidelines.pdf). What is expected at each of eight levels, in one table.
- Karpathy, [*A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/) (2019). Why training "fails silently", and a careful way of working that catches it.
