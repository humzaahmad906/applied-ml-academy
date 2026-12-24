# 2.21 Better Steps: Noise, Momentum and Adam

In [lesson 2.8](../beginner/08-gradient-descent.md), a valley with curvatures 1 and 100 needed 346 steps, and every step read every row. With ten million rows, that is about 3.5 billion row reads for a problem with two weights. Rescaling the features saved us, but deep inside a neural network there is no such table to rescale.

So we attack both costs. We make each step cheaper by reading only a few rows. Then we make the steps better, by remembering earlier gradients. The result is **Adam**.

By the end you will be able to:

- show why a gradient from a few rows is right on average, and how wrong it is each time
- explain what momentum does along a valley and across it
- explain every symbol in Adam, and work out two steps by hand
- say what a saddle point is and why it looks like the end of training
- compare optimisers without cheating by accident

**You need:** lesson [2.8](../beginner/08-gradient-descent.md) with its sections 3 and 4, and the variance of an average (lesson [2.12](../beginner/12-sampling-and-clt.md)). **Time:** about 2 hours, plus the lab.

The code is [`code/optimisers_lab.py`](../code/optimisers_lab.py). It needs only NumPy.

## 1. Read a few rows, not all of them

The loss is an average over rows, so its gradient is an average too. Let $g_i$ be the gradient from row $i$ alone:

$$
g = \frac{1}{n}\sum_{i=1}^{n} g_i
$$

Pick $B$ rows at random, a **mini-batch**, and average those. This is **stochastic gradient descent**, SGD. (*Stochastic* means random.)

**Is it right?** Take one weight and four rows, whose gradients are 6, 2, -1 and 1. The full gradient is $8/4 = 2$. Now list every possible batch of two:

| Rows | 6, 2 | 6, -1 | 6, 1 | 2, -1 | 2, 1 | -1, 1 |
|---|---|---|---|---|---|---|
| Batch gradient | 4 | 2.5 | 3.5 | 0.5 | 1.5 | 0 |

They add up to 12, and $12/6 = 2$. No single batch gave 2, but **the average over all batches is exactly the full gradient**. This always holds if every row is equally likely to be picked, because then every $g_i$ counts equally often.

**How wrong is one batch?** Measure the spread of the row gradients by their average squared distance from 2, the **variance**: $(16 + 0 + 9 + 1)/4 = 6.5$. For $B$ independent picks, the variance of the batch average is the row variance divided by $B$. Lesson 2.12 derived this. The typical error is the square root:

$$
\text{noise} = \frac{\text{spread of the row gradients}}{\sqrt{B}}
$$

Four times the rows cost four times the work and only halve the noise. That is why small batches exist. With ten million rows and batches of 100, one pass over the data gives 100,000 steps instead of one.

(Our six batches never use a row twice. That makes them slightly better than independent picks: their variance is 2.17, not $6.5/2 = 3.25$. When the batch is a tiny part of the data, the difference disappears.)

## 2. The price: you never quite arrive

At the lowest point the full gradient is zero, but the batch gradients are not. Each step kicks you off the bottom again.

How far? Take the valley $\frac{1}{2}\lambda x^2$ and add random noise $z$ to the gradient, with mean 0 and variance $s^2$. One step is

$$
x_{\text{new}} = (1 - \eta\lambda)\,x - \eta z
$$

Square both sides and average. The cross term disappears, because $z$ has mean 0 and does not depend on $x$. Let $S$ be the average of $x^2$:

$$
S_{\text{new}} = (1 - \eta\lambda)^2 S + \eta^2 s^2
$$

The first part shrinks $S$, the second adds to it. They balance when $S_{\text{new}} = S$. Solve for $S$:

$$
S = \frac{\eta\,s^2}{\lambda\,(2 - \eta\lambda)}
$$

Take $\lambda = 1$ and $s^2 = 4$. With $\eta = 0.1$, $S = 0.4/1.9 = 0.21$, so $x$ wanders about 0.46 from the bottom, however long you train. With $\eta = 0.01$, $S = 0.04/1.99 = 0.02$, and it wanders about 0.14.

So a large rate travels fast and ends badly, and a small one travels slowly and ends well. The answer is to do both: start large, then lower the rate. This is **learning rate decay**.

One case shows why decay works. Take the loss $\frac{1}{2}(x - c_t)^2$, where $c_t$ is the row you see at step $t$, and use $\eta = 1/t$:

$$
x_{\text{new}} = x + \frac{1}{t}(c_t - x)
$$

This is the formula for a running mean. With 6, 2, -1, 1 you get 6, 4, 2.33, 2: the exact mean of the rows seen so far. A falling rate averages the noise away.

## 3. Momentum: keep a running sum

In a long valley, the gradient *across* flips its sign at every step, while the gradient *along* stays small and keeps its sign. If we add up recent gradients, the first kind cancels and the second kind builds up. That is **momentum**:

$$
\begin{aligned}
v &\leftarrow \beta v + g \\
w &\leftarrow w - \eta v
\end{aligned}
$$

$v$ starts at zero. $\beta$ (beta) says how much of the past to keep, often 0.9. Written out, $v = g_t + \beta g_{t-1} + \beta^2 g_{t-2} + \dots$

Take the two extreme cases with $\beta = 0.9$, and let $v$ settle:

- **The gradient is always $g$.** Then $v = \beta v + g$, so $v = g/(1 - \beta) = 10g$. The step is ten times longer.
- **The gradient flips between $g$ and $-g$.** Then $v$ flips too, so the old $v$ is $-v$ and $v = -\beta v + g$. That gives $v = g/(1 + \beta) = 0.53g$. The step is about half as long.

### How much does it help?

Combine the two lines into one. The last move was $x_t - x_{t-1} = -\eta v$, so on the valley $\frac{1}{2}\lambda x^2$

$$
x_{t+1} = x_t - \eta\lambda x_t + \beta(x_t - x_{t-1})
$$

Look for solutions that shrink by a fixed factor, $x_t = r^t$. Put that in and divide by $r^{t-1}$:

$$
r^2 - (1 + \beta - \eta\lambda)\,r + \beta = 0
$$

The product of the two roots of a quadratic is its last number, here $\beta$. When the part under the square root is negative, the roots are a complex pair of equal size, so each has size $\sqrt{\beta}$. So $x$ swings back and forth while it shrinks by $\sqrt\beta$ per step. **And $\lambda$ is gone.** Steep and flat directions shrink at the same speed.

This holds while $(1 + \beta - \eta\lambda)^2 \le 4\beta$, which is the same as

$$
(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2
$$

We want all curvatures inside this window. Put $\lambda_{\min}$ on the left edge and $\lambda_{\max}$ on the right, then divide one by the other. With $\kappa = \lambda_{\max}/\lambda_{\min}$ from lesson 2.8:

$$
\sqrt\kappa = \frac{1 + \sqrt\beta}{1 - \sqrt\beta}
\quad\Longrightarrow\quad
\sqrt\beta = \frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}
$$

Plain gradient descent had $(\kappa - 1)/(\kappa + 1)$. Momentum replaces $\kappa$ by its square root. For curvatures 1 and 100, the factor per step goes from $99/101$ to $9/11$. To cut the error 1,000 times, that is roughly 35 steps instead of 346.

This is the best case: full gradients, a perfect valley, and $\beta$ and $\eta$ chosen from curvatures you normally do not know. With noisy batches the gain is smaller, because the longer steps also carry the noise farther.

## 4. Adam: a step size for each weight

Momentum still has one rate for all weights. In section 1 of lesson 2.8, one weight had a gradient of -8 and the other -50, and no rate suited both. What if we divide each weight's step by the usual size of its own gradient?

Adam keeps two running averages for every weight. All operations are done weight by weight:

$$
\begin{aligned}
m &\leftarrow \beta_1 m + (1 - \beta_1)\,g && \text{which way, lately?} \\
v &\leftarrow \beta_2 v + (1 - \beta_2)\,g^2 && \text{how large, lately?}
\end{aligned}
$$

The usual values are $\beta_1 = 0.9$ and $\beta_2 = 0.999$. The first is momentum, written as an average instead of a sum. The second averages the *squares*, so signs cannot cancel, and its square root is a typical gradient size. (This $v$ is not the $v$ of momentum. The names are the usual ones.)

### Why a correction?

Both averages start at zero, and that zero is not data. Suppose every gradient is the same number $g$. After $t$ steps, $m$ holds

$$
\begin{aligned}
m_t &= (1 - \beta_1)\,(1 + \beta_1 + \dots + \beta_1^{t-1})\,g && \text{unroll the update} \\
&= (1 - \beta_1^t)\,g && \text{sum of a geometric series}
\end{aligned}
$$

It should be $g$, and it is too small by exactly the factor $1 - \beta_1^t$. If the gradients are random with a steady mean, the same sum holds for the averages. So divide by that factor, and do the same for $v$:

$$
\hat m = \frac{m}{1 - \beta_1^t}, \qquad
\hat v = \frac{v}{1 - \beta_2^t}, \qquad
\boxed{\;w \leftarrow w - \eta\,\frac{\hat m}{\sqrt{\hat v} + \epsilon}\;}
$$

The tiny $\epsilon$ (epsilon), often $10^{-8}$, prevents division by zero. The correction fades as $t$ grows, because $\beta^t$ goes to zero.

![One Adam step: two running averages of the gradient, each corrected, then divided](../images/adam-step.svg)

### Two steps by hand

One weight, gradients 4 and then 2, and $\epsilon$ left out.

**Step 1.** $m = 0.1 \times 4 = 0.4$ and $v = 0.001 \times 16 = 0.016$. Corrected: $\hat m = 0.4/0.1 = 4$ and $\hat v = 0.016/0.001 = 16$. The step is

$$
\eta\,\frac{4}{\sqrt{16}} = \eta
$$

The 4 has cancelled. A first gradient of 4,000 or 0.004 would give the same step.

**Step 2.**

- $m = 0.9 \times 0.4 + 0.1 \times 2 = 0.56$, and $\hat m = 0.56/(1 - 0.81) = 2.9474$
- $v = 0.999 \times 0.016 + 0.001 \times 4 = 0.019984$, and $\hat v = 0.019984/(1 - 0.998001) = 9.9970$

The step is $\eta \times 2.9474/\sqrt{9.9970} = 0.932\,\eta$. The gradient halved, and the step fell by only 7%.

**Without the correction**, step 1 would be $0.4/\sqrt{0.016} = 3.16\,\eta$ and step 2 would be $0.56/\sqrt{0.019984} = 3.96\,\eta$. The slow average $v$ is much further from its true value than $m$, so the bottom is too small and the first steps are too long.

### What Adam fixes, and what it does not

Multiply all gradients of one weight by 1,000. Then $\hat m$ grows 1,000 times, $\sqrt{\hat v}$ grows 1,000 times, and the step stays the same. Badly scaled weights no longer force a tiny rate on everyone.

There are two limits. First, Adam scales **each weight on its own**. If the valley lies at an angle, like the tilted one in lesson 2.8, both weights have similar gradients, and dividing them by similar numbers changes little. Second, **the steps do not shrink near the bottom** the way they do in plain gradient descent, where a small gradient gives a small step. Adam needs decay to settle.

## 5. Saddle points: flat, but not the bottom

A flat point can go up in one direction and down in another, like a saddle on a horse, or a mountain pass. The simplest one is

$$
f(x, y) = x^2 - y^2, \qquad \nabla f = [2x, -2y]
$$

With $\eta = 0.1$, each step multiplies $x$ by $1 - 0.2 = 0.8$ and $y$ by $1 + 0.2 = 1.2$.

**Start at $(1, 0)$.** $y$ is zero and stays zero. $x$ shrinks, and gradient descent stops at $(0, 0)$, although the ground falls away on both sides.

**Start at $(1, 0.000001)$.** Now $y$ grows 1.2 times per step. To reach 1 it needs $\ln(10^6)/\ln 1.2 = 75.8$, so 76 steps. For most of that time $x$ and $y$ are both tiny, the gradient is nearly zero, and the loss curve looks finished. Then it drops.

So a plain start on the exact ridge is stuck, and any small push escapes. Mini-batch noise usually provides one. Lee and others [proved](https://arxiv.org/abs/1602.04915) that gradient descent from a random start almost surely ends in a local minimum, not on a saddle (under conditions on the function and the rate). The real cost is time.

Why care? A flat point is a bottom only if *every* direction curves up. With many weights, that is a lot to ask. Dauphin and others [argue](https://arxiv.org/abs/1406.2572) that in large networks saddles, not bad local minima, are the main obstacle. (Both pages checked 23 December 2026.)

## 6. Build it

Each method is a function that takes the weights and a gradient and returns new weights. Whatever it must remember goes in `state`:

```python
def sgd_step(w, g, state, lr):
    return w - lr * g

def momentum_step(w, g, state, lr, beta=0.9):
    state["v"] = beta * state.get("v", 0.0) + g
    return w - lr * state["v"]

def adam_step(w, g, state, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    t = state["t"] = state.get("t", 0) + 1
    state["m"] = beta1 * state.get("m", 0.0) + (1 - beta1) * g
    state["v"] = beta2 * state.get("v", 0.0) + (1 - beta2) * g ** 2
    m_hat = state["m"] / (1 - beta1 ** t)
    v_hat = state["v"] / (1 - beta2 ** t)
    return w - lr * m_hat / (np.sqrt(v_hat) + eps)
```

`t` starts at 1. If it starts at 0, the correction divides by zero. Momentum stores one extra number per weight and Adam stores two, which matters when a model barely fits in memory.

> Run it yourself: `python code/optimisers_lab.py check`

This stops with an error if the code and the examples above disagree.

### At work

In PyTorch these are `torch.optim.SGD(params, lr, momentum=0.9)` and `torch.optim.Adam(params, lr)`. The [Adam page](https://docs.pytorch.org/docs/2.16/generated/torch.optim.Adam.html) gives our formula, with $\epsilon$ outside the root and the same default values. The [SGD page](https://docs.pytorch.org/docs/2.16/generated/torch.optim.SGD.html) uses our sum form of momentum (both checked 23 December 2026).

Other code may write $v \leftarrow \beta v + (1 - \beta)g$. Then all steps are $1 - \beta$ times as long, so with 0.9 you need a rate ten times larger for the same run. Check this before you copy a rate.

For large networks people mostly use AdamW, which changes how a penalty on large weights is applied. Lesson 5.15 (Optimisers: from SGD to AdamW) covers it, with warm-up and other schedules.

## 7. The lab: a fair race

"Adam beat SGD" is easy to produce. Tune Adam, leave SGD on its default rate, and publish. So the rules come first:

1. **Same budget.** Every run gets 1,000 gradients from batches of 32, with the same batches and the same straight-line decay to zero.
2. **Same tuning.** Every method tries the same 11 rates, from 0.0001 to 10. The list is wide because the methods need very different rates.
3. **Tune and judge on different problems.** Rates are chosen on seeds 0 to 4. The comparison uses seeds 100 to 119. Each seed makes new data, a new true answer and new batches.
4. **Compare in pairs.** On each seed, subtract SGD's score from the other's. A hard problem is then hard for both.

The task is least squares with ten weights, because there `lstsq` gives the exact answer. It comes in three shapes: *round* (equal curvatures), *stretched* (curvatures about 100 times apart, lined up with the weights), and *tilted* (the stretched data, rotated).

The score is $\log_{10}$ of the extra loss that is left, as a share of the extra loss at the start. So -3 means a thousandth is left, and lower is better. A run that blows up scores 9.

> Run it yourself: `python code/optimisers_lab.py`

**Check the lab first.** Rotating the features rotates the gradient in the same way, so SGD and momentum should score the same on *stretched* and *tilted*, apart from rounding. If they do not, there is a bug. Adam has no such guarantee, and the difference between its two scores is what the tilt costs it.

Then read each comparison:

| What you see | What it means |
|---|---|
| Better on nearly all 20 seeds, and the median is clearly below zero | A real gain on this kind of problem |
| Better on about half, median near zero | **Plain SGD is as good here.** Use the simpler method |
| Good on *stretched*, not on *tilted* | The gain came from separate step sizes per weight. Scaling the features might give the same |
| A gain in the median, but a few very bad seeds | The chosen rate is close to blowing up. Look at the worst runs |
| "Edge of the list" | The best rate may lie outside the list. Widen it and start again |

How many wins out of 20 are enough? Lesson 2.14 puts a range around such a difference, and lesson 2.15 asks whether luck could produce it.

Whatever wins, it wins on a ten-weight valley. That does not tell you what wins on a network.

## 8. Where it breaks

**1. Uneven tuning.** In 2017, Wilson and others [reported](https://arxiv.org/abs/1705.08292) that adaptive methods such as Adam do worse on new data than SGD on several networks. In 2019, Choi and others [showed](https://arxiv.org/abs/1910.05446) that such rankings can flip when you change which settings are tuned and over what range. With wide tuning, the adaptive methods in their tests never did worse than momentum or plain gradient descent (both checked 23 December 2026). When you read a comparison, look for the tuning budget first.

**2. Adam hides a scaling bug.** Multiply the loss by 1,000 by mistake. SGD blows up at once, and you find the bug. Adam trains on as if nothing happened. Log the length of the gradient, whatever the optimiser.

**3. Gradients as small as epsilon.** If a weight's gradient is about $10^{-8}$, then $\sqrt{\hat v} = \epsilon$ and the step is only half as long as you expect. Much smaller gradients hardly move the weight at all.

**4. Rows in order.** "Right on average" needs random rows. If your file is sorted by class, each batch pulls towards one class. Shuffle before every pass.

**5. Copying a rate between methods.** A rate for SGD multiplies a gradient. A rate for Adam is roughly the distance each weight moves. A good value for one says nothing about the other.

## Exercises

**1. Noise.** With batches of 25 rows, the noise in your gradient is 0.8. What batch size brings it down to 0.2? For the valley in section 2 with $\lambda = 2$, $s^2 = 9$ and $\eta = 0.1$, how far from the bottom does $x$ typically wander?

**2. Adam by hand.** Use $\beta_1 = \beta_2 = 0.5$, no $\epsilon$, and gradients 1 and then 3. Work out both steps in units of $\eta$.

**3. Saddle.** For $f = x^2 - 2y^2$ with $\eta = 0.1$, start at $(1, 0.0001)$. After how many steps is $y$ larger than 1?

**4. Break the correction.** Remove the two divisions by $1 - \beta^t$ from `adam_step` and run the lab again. Which rate do you expect the tuning to choose now, compared with before? What could make the final scores nearly equal?

**5. Explain it.** Write one sentence for each part of the boxed Adam formula: $\hat m$, $\sqrt{\hat v}$, the two corrections, $\epsilon$ and $\eta$. For each one, say what goes wrong if you remove it.

<details>
<summary>Answers</summary>

**1.** The noise must fall 4 times, so the batch must grow 16 times, to 400. $S = 0.1 \times 9 / (2 \times 1.8) = 0.25$, so $x$ wanders about 0.5 from the bottom.

**2.** Step 1: $m = 0.5$, $v = 0.5$, both corrected to 1, so the step is $\eta$. Step 2: $m = 0.25 + 1.5 = 1.75$ and $v = 0.25 + 4.5 = 4.75$. Divide both by $1 - 0.25 = 0.75$: 2.333 and 6.333. The step is $2.333/2.517 = 0.927\,\eta$.

**3.** $y$ is multiplied by $1 + 0.4 = 1.4$. $\ln(10^4)/\ln 1.4 = 27.4$, so 28 steps.

**4.** The first steps become several times longer, so a smaller rate may be chosen. The effect fades as $\beta_2^t$ falls: after 1,000 steps, $0.999^{1000} = 0.37$, so it is still visible at the end. Because the rate is tuned again, a smaller rate can make up for much of the difference.

**5.** $\hat m$ is the recent direction. Without it, use $g$, and each noisy batch steers the step. $\sqrt{\hat v}$ is the usual gradient size. Without it, one rate must suit all weights again. The corrections undo the start at zero. Without them the first steps are too long. $\epsilon$ prevents division by zero, for example when a weight has had no gradient yet. $\eta$ sets the length of the step. Without decay it also sets how far you wander at the end.
</details>

## Check yourself

<details>
<summary>Why not always use the largest batch that fits?</summary>

The noise falls only with the square root of the batch size, while the work grows in proportion. Many cheap, noisy steps often get further than a few exact ones.
</details>

<details>
<summary>What does momentum do to a gradient that flips its sign at every step?</summary>

With 0.9, the step settles at about half its size without momentum. A gradient that keeps its sign gets a step ten times longer.
</details>

<details>
<summary>The loss has been flat for 500 steps. Is training finished?</summary>

You cannot tell from the curve. It may be a minimum, a saddle or a rate that is too small. Try a larger rate from the same point, or keep going for a while, and see whether it moves.
</details>

## Summary

- A mini-batch gradient is right on average. Its noise falls as $1/\sqrt{B}$.
- With a constant rate, SGD keeps wandering around the bottom. Lowering the rate lets it settle.
- Momentum sums recent gradients. In an ideal valley it replaces $\kappa$ by $\sqrt\kappa$ in the speed.
- Adam divides a running mean of the gradient by its usual size, for each weight. The correction repairs the start at zero.
- Adam handles badly scaled weights, not tilted valleys, and it can hide a scaling bug.
- A comparison of optimisers is only as fair as its tuning.

**Next: [2.22 Entropy, Cross-Entropy and KL](22-entropy-and-cross-entropy.md).** Adam walks down any loss you give it. Next we look at the loss that most classifiers and language models use, and find out what its number means.

## Further reading

- Kingma and Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) (2014). Section 3 derives the bias correction.
- Goh, [*Why Momentum Really Works*](https://distill.pub/2017/momentum/) (2017). The momentum analysis, with pictures you can move.
- Reddi, Kale and Kumar, [*On the Convergence of Adam and Beyond*](https://arxiv.org/abs/1904.09237) (2018). A simple convex problem on which Adam fails.
