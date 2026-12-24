# 2.23 Softmax and Its Gradient

A classifier ends with a row of scores, one for each class. Scores can be any numbers: 7, 0, -3. The cross-entropy of [lesson 2.22](22-entropy-and-cross-entropy.md) needs chances: numbers from 0 to 1 that add to 1. Something must turn one into the other.

That something is **softmax**. It sits at the end of most classifiers, and at the end of every step in which a language model picks its next token. With cross-entropy, its gradient is very simple: the chance you gave, minus the chance you should have given.

By the end you will be able to:

- explain why softmax uses an exponential and not something simpler
- derive the gradient $p - y$ on a blank page
- compute the loss without overflow, for scores of any size
- say what temperature changes and what it leaves alone

**You need:** the chain rule and the sigmoid ([2.6](../beginner/06-chain-rule-exp-log.md)), gradients of a layer ([2.20](20-matrix-chain-rule.md)) and cross-entropy ([2.22](22-entropy-and-cross-entropy.md)). **Time:** about 2 hours.

The code is in [`code/softmax_lab.py`](../code/softmax_lab.py).

## 1. The problem

A model looks at a photo and gives three scores: cat 2, dog 1, bird 0. We want three chances.

**First try: divide by the sum.** The sum is 3, so we get 0.667, 0.333 and 0. That looks fine. Now change the scores:

| Scores | Divide by the sum | What is wrong |
|---|---|---|
| 2, 1, 0 | 0.667, 0.333, 0 | the bird is called impossible |
| 2, 1, -1 | 1, 0.5, -0.5 | a negative chance |
| 1, 0, -1 | division by 0 | no answer at all |
| 12, 11, 10 | 0.364, 0.333, 0.303 | same gaps as the first row, very different answer |

Look at the last row. A linear layer has no natural zero for its scores. If we add 10 to every score, no class has gained on another. The chances should not move, but here they do.

So we want four things:

1. every chance is positive
2. the chances add to 1
3. a higher score gives a higher chance
4. adding the same number to every score changes nothing

## 2. Why the exponential

Let us look for a rule of this form. Pass each score through some positive function $g$, then divide by the sum:

$$
p_i = \frac{g(z_i)}{\sum_k g(z_k)}
$$

Dividing by the sum gives us points 1 and 2. If $g$ always rises, we have point 3. Point 4 is the one that decides what $g$ must be.

Compare two classes with scores $a$ and $b$. The sum cancels, so the ratio of their chances is $g(a)/g(b)$. Adding a constant $c$ to every score must leave it alone:

$$
\frac{g(a+c)}{g(b+c)} = \frac{g(a)}{g(b)}
$$

Set $b = 0$ and multiply both sides by $g(c)$:

$$
g(a+c) = \frac{g(a)\,g(c)}{g(0)}
$$

Now write $h(x) = g(x)/g(0)$. Divide the line above by $g(0)$ and it becomes

$$
h(a+c) = h(a)\,h(c)
$$

**Adding inputs multiplies outputs.** Among continuous functions that are positive, only the exponentials $h(x) = e^{kx}$ do this. For $g$ to rise, $k$ must be above 0. The factor $g(0)$ cancels when we divide by the sum.

So we had no choice but the exponential. The only freedom left is $k$, and with $k = 1$ we have **softmax**:

$$
p_i = \frac{e^{z_i}}{\sum_k e^{z_k}}
$$

We will meet $k$ again in section 8.

### What a score means

Divide the chance of one class by the chance of another and take the log:

$$
\ln\frac{p_i}{p_j} = z_i - z_j
$$

**A gap between two scores is a log of odds**, the same quantity we added up in [lesson 2.9](../beginner/09-probability-and-bayes.md). A gap of 1 means that the first class is $e \approx 2.718$ times as likely as the second, whatever the other classes do. A single score on its own means nothing. Only gaps do.

These raw scores have a name you will see everywhere: **logits**.

## 3. One example by hand

Scores $z = [2, 1, 0]$.

| Class | $z$ | $e^z$ | Chance |
|---|---|---|---|
| A | 2 | 7.389 | 7.389 / 11.107 = 0.665 |
| B | 1 | 2.718 | 2.718 / 11.107 = 0.245 |
| C | 0 | 1.000 | 1.000 / 11.107 = 0.090 |
| Sum | | 11.107 | 1.000 |

Check the meaning of a gap: $0.665 / 0.245 = 2.71$, which is $e$ up to rounding.

Now the scores 12, 11, 10. Each $e^z$ is $e^{10}$ times larger, on top and on the bottom, so it cancels. The chances are the same three numbers. Point 4 holds.

## 4. Two classes give the sigmoid

Take two classes with scores $z_1$ and $z_2$. Divide top and bottom by $e^{z_1}$:

$$
p_1 = \frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)
$$

This is the sigmoid of lesson 2.6, applied to the gap. So a yes/no model with one output is a softmax with two classes, where the score of "no" is fixed at 0.

It also shows that softmax has one output more than it needs. With $K$ classes only $K - 1$ gaps are free. In a linear classifier, you can add the same row of numbers to every row of $W$ and every prediction stays the same. In the words of [lesson 2.17](17-rank.md), that is a direction the data can never detect. So **two models with different weights may be the same model**. Do not compare such weights one by one.

## 5. The loss

Let $y$ be the right class. The cross-entropy with a one-hot label is $-\ln p_y$. Put softmax in and split the log of the fraction:

$$
L = -\ln\frac{e^{z_y}}{\sum_k e^{z_k}} = -z_y + \ln\sum_k e^{z_k}
$$

The log cancelled the exponential on top, and only the second part still has one. That second part is called **log-sum-exp**. So the loss says: *raise the score of the right class compared with the others.*

**By hand.** Scores $[2, 1, 0]$ and the right class is B. Then

$$
L = -1 + \ln(11.107) = -1 + 2.408 = 1.408
$$

You get the same from $-\ln(0.245)$, with a little rounding.

## 6. The gradient

How does the loss change when we move each score? We will derive it twice. The long way shows what happens inside. The short way is the one to remember.

### The long way: through the Jacobian

A small move in one score changes *all* the chances, because they share a sum. So we need the slope of every $p_i$ with respect to every $z_j$. That table of slopes is the Jacobian from lesson 2.20.

Write $S = \sum_k e^{z_k}$, so $p_i = e^{z_i}/S$. The slope of $S$ with respect to $z_j$ is $e^{z_j}$, because only one term contains $z_j$.

**Case 1: the same class, $i = j$.** Top and bottom both move, so use the quotient rule:

$$
\frac{\partial p_i}{\partial z_i} = \frac{e^{z_i} S - e^{z_i} e^{z_i}}{S^2} = p_i - p_i^2 = p_i(1 - p_i)
$$

**Case 2: another class, $i \ne j$.** Only the bottom moves:

$$
\frac{\partial p_i}{\partial z_j} = \frac{0 - e^{z_i} e^{z_j}}{S^2} = -p_i p_j
$$

Both cases fit in one line. Let $\delta_{ij}$ be 1 when $i = j$ and 0 otherwise:

$$
\frac{\partial p_i}{\partial z_j} = p_i(\delta_{ij} - p_j)
$$

For our example the table is

| | $z_A$ | $z_B$ | $z_C$ |
|---|---|---|---|
| $p_A$ | 0.223 | -0.163 | -0.060 |
| $p_B$ | -0.163 | 0.185 | -0.022 |
| $p_C$ | -0.060 | -0.022 | 0.082 |

Each row adds to 0, up to rounding. That must be so: moving all scores together changes nothing. Each column adds to 0 too, because the chances always add to 1, so what one class gains the others lose.

Now apply the chain rule to $L = -\ln p_y$. The slope of $-\ln p_y$ with respect to $p_y$ is $-1/p_y$:

$$
\frac{\partial L}{\partial z_j} = -\frac{1}{p_y}\,p_y(\delta_{yj} - p_j) = p_j - \delta_{yj}
$$

The $p_y$ cancels. Since $\delta_{yj}$ is just the one-hot label, call it $y_j$, we have

$$
\boxed{\frac{\partial L}{\partial z} = p - y}
$$

### The short way

Start from the loss in section 5, $L = -z_y + \ln S$. The slope of $\ln S$ with respect to $z_j$ is

$$
\frac{1}{S}\cdot e^{z_j} = p_j
$$

So **the gradient of log-sum-exp is softmax**. The slope of $-z_y$ is $-1$ for the right class and 0 for the rest. Add the two: $p_j - y_j$. Done in two lines.

This also works when the label is not one-hot. If the target is a row of chances $y$ that adds to 1, the loss is $-\sum_k y_k z_k + \ln S$ and the gradient is still $p - y$.

### Read it

For scores $[2, 1, 0]$ with B as the right class:

$$
p - y = [0.665,\ 0.245 - 1,\ 0.090] = [0.665, -0.755, 0.090]
$$

![Three classes with their score, chance, label, gradient and direction of the step](../images/softmax-push.svg)

A step of gradient descent goes against the gradient, so B goes up and the other two go down. Four facts follow from the formula:

- **The pushes add to 0**, because both $p$ and $y$ add to 1.
- **Wrong classes are pushed in proportion to their chance.** A is pushed down about seven times harder than C, because the model believed in it more.
- **The push stops when the model is right.** With $p_y = 1$ the gradient is 0.
- **No entry leaves the range -1 to 1.** One terrible example cannot give a huge gradient at the scores.

### Why not squared error?

We could also train on $\frac{1}{2}|p - y|^2$. Its gradient with respect to $p$ is $p - y$, but we must still go through the Jacobian $J$ to reach the scores, so we get $J(p-y)$. ($J$ is symmetric, so we need no transpose.)

Take two classes with scores $[0, 10]$, where the first class is right. The model is very sure and wrong. Now $p = [0.0000454, 0.9999546]$. Every entry of $J$ has size $p_1 p_2 = 0.0000454$, so

$$
J(p - y) \approx 0.0000454 \times [-2, 2] = [-0.0000908,\ 0.0000908]
$$

Cross-entropy gives $[-0.99995, 0.99995]$, about 11,000 times more. With squared error, the worst mistakes teach the least. This is the failure from lesson 2.6, now for any number of classes. The log in cross-entropy undoes the exponential that causes it.

### From one example to the weights

For a batch, $Z$ has one row per example, and the loss is the **mean** over $n$ rows. So each row of the gradient is divided by $n$:

$$
\Delta = \frac{1}{n}(P - Y)
$$

$P$, $Y$ and $\Delta$ all have shape $(n, K)$. If the scores come from a linear layer, $Z = XW^T + b$, lesson 2.20 finishes the job: $G_W = \Delta^T X$, and $G_b$ is the column sum of $\Delta$. That is the entire gradient of a classifier. We build it in the next lesson.

**A bonus: one bottom.** The second derivatives of $L$ with respect to the scores are the slopes of $p - y$. The label is fixed, so they are the Jacobian of softmax. For any direction $v$,

$$
v^T J v = \sum_i p_i v_i^2 - \Big(\sum_i p_i v_i\Big)^2
$$

This is $E[v^2] - E[v]^2$, a variance, for a random class drawn with chances $p$. [Lesson 2.11](../beginner/11-expectation-and-variance.md) showed that this is never negative. So the loss never curves downward: it is convex in the scores. A linear layer keeps it convex in the weights. There are no false bottoms to get stuck in, until we add hidden layers.

## 7. When the numbers get large

Type the formula in as it stands and it works for our example. Then a model gives a score of 1000. The largest number that float64 can hold is about $e^{709.78}$, so $e^{1000}$ becomes `inf`. The division gives `inf / inf`, which is `nan`, "not a number". One `nan` spreads to every weight in the next step. In float32 the limit is only about $e^{88.7}$.

**First repair: subtract the largest score.** Adding a constant changes nothing, so take $m = \max_k z_k$ away from every score. Now the largest exponent is $e^0 = 1$, and overflow is impossible.

That saves the chances, but not the loss. Scores $[1000, 0]$ with the second class right: after the shift, $e^{-1000}$ is too small to store and becomes 0. Then $-\ln 0$ is infinite. The true loss is 1000, a perfectly ordinary number.

**Second repair: never form the chance.** Use the loss from section 5, where the log and the exponential have already met on paper:

$$
L = -z_y + \underbrace{m + \ln\sum_k e^{z_k - m}}_{\text{log-sum-exp}}
$$

Why is this allowed? Take $e^m$ out of the sum: $\sum_k e^{z_k} = e^m\sum_k e^{z_k - m}$. The log of a product is a sum of logs, and $\ln e^m = m$.

Now $[1000, 0]$ with the second class right gives $-0 + 1000 + \ln(1 + 0) = 1000$. Correct.

And $[1000, 999, 998]$ with the middle class right gives $-999 + 1000 + \ln(1 + e^{-1} + e^{-2}) = 1 + 0.408 = 1.408$. The gaps match section 5, and so does the loss.

The rule from lesson 2.6 holds again: **simplify on paper, then code.**

## 8. Temperature

In section 2 the factor $k$ was free. Write it as $1/T$:

$$
p_i = \frac{e^{z_i/T}}{\sum_k e^{z_k/T}}
$$

$T$ is the **temperature**, and it must be above 0. Dividing all scores by $T$ divides all gaps by $T$. For the scores $[2, 1, 0]$:

| $T$ | A | B | C |
|---|---|---|---|
| 0.5 | 0.867 | 0.117 | 0.016 |
| 1 | 0.665 | 0.245 | 0.090 |
| 2 | 0.506 | 0.307 | 0.186 |
| 10 | 0.367 | 0.332 | 0.301 |

- **Near 0**, the gaps grow without limit, and all the chance goes to the highest score. If two scores tie for first place, they share it.
- **Very large**, the gaps vanish and every class gets $1/K$.
- **The order never changes.** So the top answer stays the same, and so does accuracy. The loss does change.

By the chain rule, the gradient with respect to the scores becomes $\frac{1}{T}(p - y)$, where $p$ is computed at temperature $T$.

You will meet temperature in three jobs. When a language model writes, it sets how adventurous the choice is ([lesson 7.3](../../07-llm-applications/beginner/03-reliable-output.md)). In contrastive training it decides which wrong answers get pushed ([lesson 7.7](../../07-llm-applications/beginner/07-embeddings.md) and lesson 7.22). And one number $T$, fitted on held-out data, can repair chances that are too confident: lesson 4.12 (Can you trust the probability?).

## 9. Build it

`Z` has shape (n, K). `y` holds the number of the right class for each row, shape (n,).

```python
def softmax(Z):
    E = np.exp(Z - Z.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)


def log_sum_exp(Z):
    top = Z.max(axis=1, keepdims=True)
    return top[:, 0] + np.log(np.exp(Z - top).sum(axis=1))


def cross_entropy(Z, y):
    right = Z[np.arange(len(y)), y]
    return float(np.mean(log_sum_exp(Z) - right))


def score_gradient(Z, y):
    G = softmax(Z)
    G[np.arange(len(y)), y] -= 1
    return G / len(y)
```

Three details are easy to miss:

- `axis=1` means "within one example". With `axis=0` each column would add to 1, and no shape would warn you.
- `Z[np.arange(len(y)), y]` picks one score per row. It needs `y` of shape (n,). A `y` of shape (n, 1) gives an (n, n) table and a loss that is wrong without an error.
- `score_gradient` never builds the one-hot table $Y$. Subtracting 1 in the right place does the same with less memory.

**Is it correct?** The script repeats the main hand sums above. It nudges each score a little up and down, as in lesson 2.5, and compares the slopes with $p - y$. It also compares the loss with `scipy.special.log_softmax`, on scores up to tens of thousands.

## 10. What people use at work

Always ask: **does this function want scores or chances?**

| Tool | Give it |
|---|---|
| `torch.nn.CrossEntropyLoss` | raw scores. Its [documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html) asks for unnormalised logits and takes the mean by default |
| `torch.nn.NLLLoss` | [log-chances](https://docs.pytorch.org/docs/2.16/generated/torch.nn.NLLLoss.html), the output of `LogSoftmax` |
| `scipy.special.log_softmax` | raw scores. Set `axis`, because the [default](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html) is the whole array, not each row |

(All pages read on 23 December 2026.)

Choose the function that takes raw scores whenever you train. It can use log-sum-exp inside. A function that receives chances cannot recover what was lost when a chance was rounded to 0.

## 11. The lab

> Run it yourself: `python code/softmax_lab.py`

The script needs NumPy and SciPy, and stops with an error if any check fails. Then it prints two tables.

**Table 1: large scores.** It uses two classes, where the wrong one leads by a gap that grows from 1 to 1000. The naive formula and the stable one get the same input. For small gaps the two columns should agree. Find the first row where the naive column stops being a normal number, and compare it with the 709.78 of section 7. The stable column should follow the gap.

**Table 2: recovering from a bad start.** We take the scores $[0, 10, 0]$, where the first class is right, and run gradient descent on the scores themselves. One copy uses cross-entropy, the other squared error after softmax, with the same start, learning rate and number of steps. The table shows the chance given to the right class.

Read it like this:

- If cross-entropy climbs early while squared error stays near its start, you are seeing the tiny gradient from section 6.
- If both climb, the settings hid the problem. Start from a worse gap, such as 20.
- If you start from $[0, 0, 0]$, the difference may be small. Squared error is not useless. It fails when the model is sure and wrong.

This is one start and one learning rate, so it shows a mechanism. It says nothing about accuracy on real data.

## 12. Where it breaks

**1. Softmax twice.** You apply softmax in the model, then hand the result to a loss that applies it again. Nothing crashes. Our example goes from $[0.665, 0.245, 0.090]$ to $[0.451, 0.296, 0.253]$, much flatter. Worse, the scores seen by the second softmax are chances, so no gap can be larger than 1. Even a perfect model, sure of the right class, is stuck at

$$
L = -\ln\frac{e}{e + K - 1}
$$

For 10 classes that is $\ln(1 + 9/2.718) = 1.461$. **A loss that will not fall below a fixed floor, while accuracy looks reasonable, is the sign.** Compute the floor for your $K$ and compare.

**2. "The gradient is bounded, so it cannot vanish."** The bound holds at the scores. Below them, the chain rule multiplies by the slopes of every layer, and those can shrink the signal to nothing or make it explode. In lesson 2.6, ten sigmoids were enough. Course 5 deals with this.

**3. A chance is not a promise.** Softmax always gives numbers that look like chances. If a model says 0.9, is it right nine times in ten? Nothing in the formula guarantees it. Measure it: lesson 4.12.

**4. There is always a winner.** Show the photo classifier a picture of a car. Cat, dog and bird must still share all the chance. A high value means "more like a cat than like a dog or a bird", not "this is a cat".

**5. Labels that do not exclude each other.** A film can be a comedy and a romance. Softmax forces the two to compete. When several labels can be true at once, use one sigmoid per label.

## Exercises

**1. By hand.** Scores are $[3, 1, 0]$ and the first class is right. Work out the chances, the loss and the gradient. (Answer: $e^3 = 20.086$, sum 23.804, chances 0.844, 0.114, 0.042. Loss 0.170. Gradient $[-0.156, 0.114, 0.042]$.)

**2. The free check.** A classifier starts with all weights at 0. What is its loss for $K$ classes, before any training? (Answer: all scores are 0, all chances are $1/K$, so the loss is $\ln K$. For 10 classes, 2.303. If your first loss is far from this, look for a bug.)

**3. Temperature backwards.** Two classes have scores 2 and 0. Which $T$ gives the first a chance of 0.75? (Answer: the log of odds must be $\ln(0.75/0.25) = \ln 3 = 1.099$. It equals $2/T$, so $T = 1.82$.)

**4. The blank page.** Close this lesson. Start from $p_i = e^{z_i}/\sum_k e^{z_k}$ and $L = -\sum_k y_k \ln p_k$, where the target chances $y_k$ add to 1. Derive the gradient with respect to $z_j$. Say where you use the fact that the targets add to 1. (Answer: $\ln p_k = z_k - \ln S$, so $L = -\sum_k y_k z_k + \ln S \sum_k y_k$. The last sum is 1, which is where we use it. The slope is $-y_j + e^{z_j}/S = p_j - y_j$.)

## Check yourself

<details>
<summary>Why is subtracting the maximum not enough for a safe loss?</summary>

It prevents overflow, but a very unlikely class can still be rounded to a chance of 0, and the log of 0 is infinite. Log-sum-exp works out the loss without forming that chance.
</details>

<details>
<summary>A model with 10 classes trains, but its loss never goes below about 1.46. What do you check first?</summary>

Whether softmax is applied twice. 1.461 is the lowest loss possible in that case.
</details>

## Summary

- Softmax is the exponential of each score, divided by the sum. If chances may depend only on the gaps between scores, the exponential is the only choice.
- With cross-entropy, the gradient at the scores is $p - y$: what you gave, minus what you should have given.
- Compute the loss as $-z_y$ plus log-sum-exp, with the maximum taken out first. Never compute the chance and then its log.
- Temperature divides the gaps. It changes how sure the model sounds, not which class wins.

**Next: [2.24 Project 2: A Classifier and Its Gradient Checker](24-project-classifier.md).** You train a classifier for handwritten digits with this gradient. But first you build a tool that catches wrong gradients.

## Further reading

- Goodfellow, Bengio and Courville, [*Deep Learning*, chapter 6](https://www.deeplearningbook.org/contents/mlp.html) (2016). Section 6.2.2 explains how the log in the cost undoes the exponential in the output.
- Hinton, Vinyals and Dean, [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531) (2015). Uses softmax at a high temperature to train a small model on the chances of a larger one.
- [SciPy `logsumexp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html). The tested version of the function in section 9.
