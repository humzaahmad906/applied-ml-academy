# 5.15 Optimisers: from SGD to AdamW

Lesson 5.4 gave us a gradient for every weight in a network. The **optimiser** is the rule that turns those gradients into a change of the weights. In the labs since lesson 5.6 we handed the gradients to a ready optimiser and did not ask what it does. Now we see where the simplest rule wastes time, build the one most people use today (**AdamW**), and learn to compare optimisers fairly.

By the end you will be able to:

- write momentum, Adam and AdamW, and explain every term
- show why "L2 penalty" and "weight decay" are the same for SGD and different for Adam
- plan a warm-up and a decay in the right unit
- run a fair race between two optimisers, and accept a tie

**You need:** lesson 5.4 (a network trained with matrices), lesson 2.8 (Gradient descent and the learning rate) and lesson 2.21 (Better steps: noise, momentum and Adam). **Time:** about 3 hours with the lab.

The code is [`code/optimiser_lab.py`](../code/optimiser_lab.py). The race needs only NumPy and downloads nothing. The check also needs PyTorch.

## 1. The problem: one rate for every direction

Take a loss with two weights:

$$
f(x, y) = \frac{x^2 + 25y^2}{2}
$$

It is a long, narrow valley, with a gentle floor along $x$ and steep walls along $y$. The gradient is $(x,\ 25y)$, so one step of plain gradient descent with rate $\eta$ gives

$$
x \leftarrow (1 - \eta)\,x \qquad\qquad y \leftarrow (1 - 25\eta)\,y
$$

Each weight is multiplied by its own number, which must lie between -1 and 1 for the weight to shrink. For $y$ this means $25\eta < 2$, so **$\eta$ must stay below 0.08**. Above that, $y$ jumps from wall to wall and grows.

The best rate makes both equally slow: $1 - \eta = 25\eta - 1$, so $\eta = 2/26 = 0.077$. Both weights then shrink by $12/13 = 0.923$ per step. From 1 down to 0.01 takes $\ln 0.01 / \ln 0.923$, which is 58 steps.

The steep direction sets the speed limit, and the flat direction pays for it. Here one curve is 25 times steeper. In a real network the ratio can be far larger.

There is a second problem. We use a **mini-batch**, a small random sample of the data. Its gradient is right on average, but any single one is off by a random amount. Four times the batch only halves that noise (lesson 2.21).

## 2. Momentum: remember where you were going

**Momentum** keeps a running sum $v$ of past gradients that fades:

$$
v \leftarrow \beta v + g \qquad\qquad w \leftarrow w - \eta v
$$

The usual value is $\beta = 0.9$. Two short sequences show what it does:

| Gradients seen | $v$ after each one |
|---|---|
| 4, 4, 4 | 4, 7.6, 10.84 |
| 4, -4, 4 | 4, -0.4, 3.64 |

Work out the first row: $0.9 \times 4 + 4 = 7.6$, then $0.9 \times 7.6 + 4 = 10.84$. If the gradients keep agreeing, $v$ climbs towards $4/(1 - 0.9) = 40$, ten times one gradient. If they keep changing sign, $v$ stays small.

That suits the valley: across the walls gradients cancel, along the floor they add up.

**A trap in the definition.** Some books write $v \leftarrow \beta v + (1 - \beta) g$. PyTorch's `SGD` uses the form above. So if you switch on `momentum=0.9` and leave the rate alone, your steps become up to ten times longer.

### Why 0.9?

Let $h$ be the curvature in one direction (1 for $x$, 25 for $y$), so the gradient is $hw$. The step we just took tells us $\eta v_{old} = w_{t-1} - w_t$. Put that into the update:

$$
w_{t+1} = (1 + \beta - \eta h)\,w_t - \beta\,w_{t-1}
$$

Try a solution of the form $w_t = r^t$. It works if $r^2 - (1 + \beta - \eta h)\,r + \beta = 0$. The two solutions multiply to $\beta$. When they are complex numbers they have the same size, so each has size $\sqrt{\beta}$. In that case **the shrink per step is $\sqrt\beta$, whatever the curvature $h$ is**. Steep and flat directions now move at the same speed.

With $\beta = 0.9$ this is $\sqrt{0.9} = 0.949$. For our valley that is no improvement on 0.923, because a ratio of 25 is mild. But 0.949 still holds at a ratio of about 1,400, where the best plain descent shrinks by only 0.9986 per step. To get to 0.01, that is about 87 steps against more than 3,200. Momentum is a tool for bad valleys, and gives little on easy ones.

## 3. Adam: divide by the size of the gradient

Momentum still has one rate for all weights. **Adam** gives each weight its own. Lesson 2.21 derives it, so this is a recap. Keep two running averages per weight:

$$
m \leftarrow \beta_1 m + (1-\beta_1)\,g \qquad\qquad s \leftarrow \beta_2 s + (1-\beta_2)\,g^2
$$

The first is the average gradient. The second is the average *squared* gradient. (Papers call it $v$, but we have used that letter.) Both start at zero, so early on both are too small. **Bias correction** repairs that by dividing by the total weight given so far:

$$
\hat m = \frac{m}{1 - \beta_1^t} \qquad \hat s = \frac{s}{1 - \beta_2^t} \qquad
w \leftarrow w - \eta\,\frac{\hat m}{\sqrt{\hat s} + \epsilon}
$$

The usual settings are $\beta_1 = 0.9$, $\beta_2 = 0.999$ and $\epsilon = 10^{-8}$, which only avoids dividing by zero.

### Adam ignores the size of the gradient

Do the first step by hand, once with gradient 4 and once with gradient 0.04, at $\eta = 0.001$.

| | $g = 4$ | $g = 0.04$ |
|---|---|---|
| $m = 0.1g$ | 0.4 | 0.004 |
| $s = 0.001g^2$ | 0.016 | 0.0000016 |
| $\hat m = m/0.1$ | 4 | 0.04 |
| $\hat s = s/0.001$ | 16 | 0.0016 |
| step $= \eta\,\hat m/\sqrt{\hat s}$ | 0.001 | 0.001 |

The gradients differ by a factor of 100, and the steps are equal. This holds beyond the first step: multiply every gradient by any positive number $c$, and $\hat m$ grows by $c$ and $\sqrt{\hat s}$ grows by $c$ too. The $c$ cancels.

Three useful facts follow:

- **The rate gets a clear meaning.** In Adam, $\eta$ is roughly the largest distance a weight usually moves in one step. With SGD, it depends on how you scaled the loss.
- **The valley disappears, if it lines up with the weights.** In our $f(x, y)$, a gradient 25 times larger gives the same step. But if the valley runs diagonally across two weights, Adam cannot straighten it, because it scales each weight on its own.
- **What is left is agreement.** When the gradients of one weight have mean $\mu$ and spread $\sigma$, the average step is about $\eta\,\mu/\sqrt{\mu^2 + \sigma^2}$. With no noise, that is a full step $\eta$. With $\mu = 1$ and $\sigma = 3$, it is $1/\sqrt{10} = 0.32$ of it.

The cost is memory. Adam stores two extra numbers for every weight, and momentum stores one.

## 4. AdamW: decay that really decays

We often want weights to stay small, because that can reduce overfitting (lesson 5.7). There are two ways to do it, and they are easy to mix up.

**L2 penalty.** Add $\frac{\lambda}{2}w^2$ to the loss, so the gradient becomes $g + \lambda w$.

**Weight decay.** Leave the gradient alone. At each step, also multiply the weight by $(1 - \eta\lambda)$.

For plain SGD these are the same thing:

$$
w - \eta\,(g + \lambda w) = (1 - \eta\lambda)\,w - \eta g
$$

For Adam they are not. The L2 term goes into the gradient, and Adam then divides by the size of the gradient. Take $w = 10$ with a loss gradient of 0, with $\eta = 0.001$ and $\lambda = 0.01$:

- **AdamW** removes $\eta\lambda w = 0.001 \times 0.01 \times 10 = 0.0001$.
- **Adam with L2** sees a gradient of $0.01 \times 10 = 0.1$. On the first step Adam turns any gradient into a move of $\eta$, so the weight moves by **0.001**. Ten times as much.

Repeat it with $w = 0.1$. AdamW removes 0.000001, the same share. Adam with L2 again moves by 0.001, now a full 1% of the weight. The penalty has lost its connection to the size of the weight.

Real weights also have a loss gradient. Suppose it is noise around zero with typical size $R$. Then $\sqrt{\hat s}$ settles near $\sqrt{(\lambda w)^2 + R^2}$, and each method pulls our weight $w = 10$ towards zero by about this much per step:

| Typical gradient size $R$ | Adam with L2 | AdamW |
|---|---|---|
| 0.01 | 0.00100 | 0.0001 |
| 1 | 0.0001 | 0.0001 |
| 100 | 0.000001 | 0.0001 |

With L2 inside Adam, weights with large gradients are hardly decayed at all. AdamW decays all weights by the same share. This is the argument of [Loshchilov and Hutter](https://arxiv.org/abs/1711.05101), who proposed the split.

In PyTorch the difference is one letter: `weight_decay` means the L2 term in `Adam`, and real decay in `AdamW`. The defaults differ too: 0 for [`Adam`](https://docs.pytorch.org/docs/2.16/generated/torch.optim.Adam.html) and 0.01 for [`AdamW`](https://docs.pytorch.org/docs/2.16/generated/torch.optim.AdamW.html) (checked 2026-12-23).

### How strong is a decay of 0.01?

Weaker than it looks. Each step multiplies the weight by $1 - \eta\lambda$. With $\eta = 0.001$ and $\lambda = 0.01$ that is 0.99999. After 1,000 steps, 99% of the weight is still there. Halving it takes $\ln 2 / 0.00001$, about 69,000 steps.

What counts is $\lambda$ times the *sum of all learning rates* over the run. The same setting can do nothing in a short run and a lot in a long one, so work out that product first.

Biases are normally left out of the decay, and so are the scale weights in normalisation layers (lesson 5.17). A bias only shifts an output, so a small one does not make the function simpler.

## 5. The rate should change during training

### Why it should come down

Take one direction with curvature $h$, near the bottom of the valley. Each mini-batch gradient is $hw$ plus random noise with variance $\sigma^2$. One step of plain SGD multiplies $w$ by $(1 - \eta h)$ and adds noise of variance $\eta^2\sigma^2$. The spread of $w$ stops changing when what is lost equals what is added:

$$
E[w^2] = (1 - \eta h)^2\,E[w^2] + \eta^2\sigma^2
\quad\Longrightarrow\quad
E[w^2] = \frac{\eta\,\sigma^2}{h\,(2 - \eta h)}
$$

The average loss in this direction, $\frac{h}{2}E[w^2]$, therefore settles at $\dfrac{\eta\sigma^2}{2(2 - \eta h)}$. **The floor is almost proportional to the learning rate.** With $h = \sigma = 1$:

| $\eta$ | Loss floor | Steps to forget the start, about $1/(\eta h)$ |
|---|---|---|
| 0.1 | 0.0263 | 10 |
| 0.01 | 0.0025 | 100 |

A large rate travels fast, then rattles around above the bottom. A small rate gets lower but takes ten times as long. So start large and finish small.

A popular way is **cosine decay**. If $p$ is the share of the decay already done, from 0 to 1, then

$$
\eta(p) = \eta_{peak} \cdot \tfrac{1}{2}\,(1 + \cos \pi p)
$$

It stays high for a while, falls fastest in the middle, and flattens near zero. Nothing is sacred about the cosine. What matters is spending real time at a high rate and at a low one.

### Why it should start low

On Adam's first step, every weight moves by the full $\eta$, however unreliable its gradient is. And these moves work together. Take one neuron with 1,000 inputs, all of size 1. Its weights start with a spread of about $1/\sqrt{1000} = 0.032$, so its output has a size of about 1. For one example, the gradient of weight $i$ is some number $\delta$ times input $i$, so all the signs line up. One Adam step with $\eta = 0.001$ then changes the output by $1000 \times 0.001 = 1$. One noisy guess has moved the output by as much as its whole normal size.

**Warm-up** avoids this. Raise the rate from near zero to its peak over the first few percent of training. [Liu et al.](https://arxiv.org/abs/1908.03265) argue that it works by reducing the variance of the early per-weight rates.

Here is the whole schedule, as a number that multiplies the peak rate:

```python
def warmup_cosine(step, warmup, total, floor=0.0):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
```

Check it by hand with 100 warm-up steps out of 1,000. Step 0 gives 0.01 and step 99 gives 1. Step 550 is halfway through the decay and gives $\frac12(1 + \cos\frac{\pi}{2}) = 0.5$. Step 775 is three quarters through and gives 0.146.

## 6. Build it

Each rule takes a weight array, its gradient, and a dictionary that holds the memory:

```python
def sgd_step(w, g, state, lr, beta=0.0, l2=0.0):
    g = g + l2 * w
    state["v"] = beta * state.get("v", 0.0) + g
    return w - lr * state["v"]


def adam_step(w, g, state, lr, b1=0.9, b2=0.999, eps=1e-8, l2=0.0, decay=0.0):
    g = g + l2 * w
    state["t"] = t = state.get("t", 0) + 1
    state["m"] = b1 * state.get("m", 0.0) + (1 - b1) * g
    state["s"] = b2 * state.get("s", 0.0) + (1 - b2) * g * g
    m_hat = state["m"] / (1 - b1**t)
    s_hat = state["s"] / (1 - b2**t)
    return w - lr * decay * w - lr * m_hat / (np.sqrt(s_hat) + eps)
```

`l2` enters on the first line, so it passes through both averages. `decay` appears only in the last line and never touches them. That is the whole difference between Adam with L2 and AdamW.

Give each weight array its own dictionary, or their averages get mixed.

**Check it.** `check_by_hand` repeats every hand sum in this lesson. `check_against_torch` feeds the same 50 random gradients to our functions and to `torch.optim`, and stops if the final weights differ.

> Run it yourself: `python code/optimiser_lab.py --check`

### What you use at work

```python
decay, no_decay = [], []
for p in model.parameters():
    (decay if p.ndim >= 2 else no_decay).append(p)

optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 0.01},
    {"params": no_decay, "weight_decay": 0.0},
], lr=1e-3)

total = epochs * len(train_loader)
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer, lambda step: warmup_cosine(step, total // 20, total))
```

The `ndim` test is a common shortcut: weight matrices have two or more dimensions, biases and normalisation scales have one. In the loop, call `optimizer.step()` first and `scheduler.step()` straight after it. In the other order, [the first value of the schedule is skipped](https://docs.pytorch.org/docs/2.16/optim.html).

### Which one should you choose?

| Situation | Start with | Why |
|---|---|---|
| New model, little time to tune | AdamW, warm-up, cosine | Its rate has a stable meaning, so a few trials go far |
| Transformers, or fine-tuning a pretrained model | AdamW | It is the usual recipe, so change it only with a reason |
| A CNN with a known recipe | What the recipe uses, often SGD with momentum | The rate, decay and schedule were tuned together |

You will also meet **Muon** (`torch.optim.Muon`). Adam scales each weight alone. Muon treats a weight matrix as one object: it pushes all singular values of the momentum matrix towards the same size, so no direction dominates the update. It is meant for the 2D weights of hidden layers, and the [PyTorch page](https://docs.pytorch.org/docs/2.16/generated/torch.optim.Muon.html) says to give biases and embeddings to a method such as AdamW (checked 2026-12-23).

## 7. The lab: a fair race

"Adam beat SGD" often means "I tuned Adam, and left SGD at its default". Our race avoids that.

- **Data:** points on three spiral arms, made by the script. Each run draws its own 900 training points. A separate 900 points are for validation and 9,000 for the test.
- **Model:** the two-layer network from lesson 5.4, with 64 hidden units. Every method gets 2,000 updates with batches of 64, and the same warm-up and cosine schedule.
- **Equal tuning:** SGD, momentum, Adam and AdamW each get **seven rates**, about a factor of three apart, on three seeds. The lowest validation loss wins. The ranges differ, but the number of tries does not. AdamW's decay stays at 0.01.
- **Fresh seeds for the result:** the chosen rate is trained on ten new seeds and scored once on the test points. The winner of a search looks better than it is ([lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).
- **Paired:** with the same seed, every method gets the same training points, starting weights and batches. We subtract SGD's accuracy seed by seed and give a 95% range.

> Run it yourself: `python code/optimiser_lab.py`

Read the output in this order:

1. **The validation loss at each rate.** If the best rate is the first or last of its grid, the script says so. Widen that grid before you go on.
2. **How wide the good zone is.** A method with many good neighbouring rates is easier to use, even if its best score is no higher.
3. **The paired range.** If it lies completely above zero, that method beat SGD on this task. If it contains zero, you cannot say who won. **A tie is a valid result**, and on a small problem like this one it would be no surprise.
4. **Adam against AdamW.** Before you look, work out how much the decay can do. The schedule averages about half the peak, so with a peak of 0.01 the rates add up to about $2000 \times 0.005 = 10$. Times $\lambda = 0.01$ gives 0.1, and $e^{-0.1} = 0.90$. The decay removes only about 10% of a weight.

Then run it with `--schedule constant` and see whether the best rates move.

Your conclusion holds only for this setup. A [benchmark of fifteen optimisers](https://arxiv.org/abs/2007.01547) with more than 50,000 runs found that performance varies greatly between tasks, that no method clearly won everywhere, and that Adam remained a strong contender.

## 8. Where it breaks

**The scheduler is stepped in the wrong unit.** Take 5 epochs of 430 batches, so 2,150 updates, with 215 for warm-up. The plan counts *batches*. If you call `scheduler.step()` once per *epoch*, it is called 5 times in total. The rate climbs from 1/215 to 5/215 of the peak, and training ends inside the warm-up, at about 2% of the rate you chose. Nothing crashes.

![The same schedule stepped once per batch and once per epoch](../images/schedule-units.svg)

The opposite mistake is as bad. Plan for 5 steps and call it per batch, and our schedule reaches zero after 5 batches and stays there. PyTorch's `CosineAnnealingLR` behaves differently: called beyond `T_max`, its rate climbs back up and keeps swinging. Either unit is fine, but the unit of your plan and the place of the call must match. Log the learning rate at every step and look at it once.

**Adam hides a scaling fault.** One layer can have gradients a million times smaller than another, and training still seems to move. The fault can return as rounding trouble in 16-bit training, so look at gradient sizes per layer (lesson 5.18).

**A better optimiser is not always a better model.** The optimiser lowers the training loss, but you care about new data. [Wilson et al.](https://arxiv.org/abs/1705.08292) reported adaptive methods that trained better and generalised worse than SGD. Loshchilov and Hutter later argued that the L2 problem from section 4 is a major cause. So judge on validation data.

## Exercises

**1. By hand.** Run momentum with $\beta = 0.9$ on the gradients 2, 2, -2. Where does $v$ settle if the gradient stays at 2? (Answer: 2, 3.8, 1.42. It settles at $2/0.1 = 20$.)

**2. No bias correction.** What is Adam's first step if you leave out both corrections? (Answer: $0.1g / \sqrt{0.001g^2} = 3.16$, so the step is $3.16\,\eta$, more than three times too long.)

**3. Decay over a run.** You train for 20,000 steps at a constant rate of 0.0003 with $\lambda = 0.1$. What share of a weight would decay alone leave? What if you use cosine decay from the same peak, without warm-up? (Answer: $20000 \times 0.0003 \times 0.1 = 0.6$ and $e^{-0.6} = 0.55$. Cosine halves the sum of the rates, so $e^{-0.3} = 0.74$. So the schedule changes the regularisation too.)

**4. Find the bug.** A colleague trains for 10 epochs of 200 batches with `CosineAnnealingLR(optimizer, T_max=10)` and calls `scheduler.step()` after every batch. What does the rate do? (Answer: it falls to zero in 10 batches, climbs back in the next 10, and repeats this 100 times. Use `T_max=2000`, or step once per epoch.)

**5. Harder.** Add Nesterov momentum to `sgd_step`. Read the formula on the [PyTorch SGD page](https://docs.pytorch.org/docs/2.16/generated/torch.optim.SGD.html), add a case to `check_against_torch`, then enter it in the race with its own seven rates. (Answer: after updating `v`, step with `g + beta * v` and not with `v`.)

## Check yourself

<details>
<summary>Why does Adam ignore the size of the gradient?</summary>

It divides an average of the gradients by the root of the average squared gradient. Multiply all gradients by the same number, and that number appears on the top and the bottom, so it cancels.
</details>

<details>
<summary>You tried 20 rates for your new optimiser and it beats SGD at its default rate. What have you shown?</summary>

Very little. Give SGD 20 rates as well, choose both on validation data, and compare them on fresh seeds with a paired range.
</details>

## Summary

- One rate for all directions is limited by the steepest one. Momentum adds up steps that agree and cancels steps that do not.
- Adam divides by the gradient's typical size, so its rate means roughly "distance per step", for every weight.
- With Adam, an L2 penalty is not weight decay. AdamW keeps them apart. The effect of the decay depends on the sum of all rates in the run.
- Warm up because Adam's first steps are full-size guesses. Decay because the noise floor falls with the rate.
- Plan the schedule and step it in the same unit. Compare optimisers with equal tuning, fresh seeds and a range.

**Next: [5.16 Keeping Signals Alive](16-signals-and-initialisation.md).** No optimiser can help if the gradient has shrunk to nothing before it reaches the first layer. We see why that happens, and which starting weights prevent it.

## Further reading

- Kingma and Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) (2014). Section 3 derives the bias correction.
- Loshchilov and Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (2017). The AdamW paper.
