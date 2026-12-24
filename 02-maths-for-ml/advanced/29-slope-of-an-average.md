# 2.29 The Slope of an Average

You throw at a target at 3. You aim at $m$, and you land at $x = m + z$, where $z$ is standard normal noise. A throw costs $(x - 3)^2$, and you care about the average cost. You aim at $m = 1$. Should you aim higher, and how strongly does it matter?

Here we can work it out. The distance $x - 3$ has mean $m - 3$ and variance 1, so the average cost is $(m-3)^2 + 1$, and its slope at $m = 1$ is $2(1 - 3) = -4$. Aim higher.

Now suppose that you know no formula and can only throw. Move $m$ by 0.01 each way, throw 100 times on each side, and divide the difference by 0.02. That is the central difference of [lesson 2.5](../beginner/05-derivatives.md). The answer will typically be wrong by 30, on a slope of $-4$.

By the end you will be able to:

- say why nudging a random average fails, and repair it
- find the slope of an average in two ways, and derive both
- work out which one is quieter, and what a baseline changes
- choose between them for a new problem, and name the cases where each one is wrong
- explain why the log of an average is not the average of the logs

**You need:** derivatives and the chain rule ([2.5](../beginner/05-derivatives.md), [2.6](../beginner/06-chain-rule-exp-log.md)), variance ([2.11](../beginner/11-expectation-and-variance.md)), the standard error ([2.12](../beginner/12-sampling-and-clt.md)), $\ln p$ ([2.13](../beginner/13-maximum-likelihood.md)), mini-batches ([2.21](../intermediate/21-momentum-and-adam.md)) and the normal density ([2.28](28-multivariate-normal.md)). **Time:** about 2 hours with the lab.

The code is [`code/average_slope_lab.py`](../code/average_slope_lab.py). It needs only NumPy.

## 1. Why nudging fails

First, how noisy is one throw? At $m = 1$ the cost is $(z - 2)^2 = 4 - 4z + z^2$. For standard normal $z$, the averages of $z, z^2, z^3, z^4$ are 0, 1, 0, 3. So $\text{Var}(z^2) = 3 - 1 = 2$, the covariance of $z$ and $z^2$ is 0, and

$$
\text{Var}(4 - 4z + z^2) = 16 \times 1 + 2 = 18
$$

An average of 100 throws has variance $18/100$. The difference of two such averages has variance $2 \times 18/100 = 0.36$, so a spread of 0.6. Then we divide by 0.02, and get **30**. A smaller nudge makes it worse. A larger one makes the formula itself less exact. More throws help only with their square root: for an error of 0.3 you would need 10,000 times as many.

**Now use the same 100 noise values on both sides.** For one $z$ the difference is

$$
\frac{(z - 1.99)^2 - (z - 2.01)^2}{0.02} = \frac{0.04z - 0.08}{0.02} = 2z - 4
$$

Its average is $-4$, and its spread is 2 per throw, or 0.2 for 100 throws. That is 150 times less noise, for the same work. The luck of each throw was the same on both sides, so it cancelled.

So **hold the noise still while you move the knob**. The next section does this exactly, without a nudge.

## 2. Way A: put the noise outside

Write the draw as a fixed recipe applied to noise:

$$
x = m + s\,z, \qquad z \sim N(0, 1)
$$

The noise does not know $m$ or $s$. So the average over $z$ is a sum with fixed weights, and the slope of a sum is the sum of the slopes:

$$
\frac{\partial}{\partial m} E\left[f(m + sz)\right] = E\left[f'(x)\right], \qquad
\frac{\partial}{\partial s} E\left[f(m + sz)\right] = E\left[f'(x)\,z\right]
$$

This is only the chain rule: $x$ moves by 1 for each unit of $m$, and by $z$ for each unit of $s$.

**Check it by hand** with a simple noise that is $+1$ or $-1$ with equal chance. It also has mean 0 and variance 1. At $m = 1$ and $s = 1$ you land at 2 or at 0, where the slope $2(x - 3)$ is $-2$ or $-6$.

- For $m$: the average of $-2$ and $-6$ is $-4$. Right.
- For $s$: $-2 \times 1$ and $-6 \times (-1)$ average to 2. The average cost is $(m-3)^2 + s^2$, with slope $2s = 2$. Right.

Papers call this the **pathwise** gradient or the **reparameterisation trick**. You follow the path from the knob to the cost. For many columns the recipe is $\mu + Az$ from lesson 2.28.

It asks for two things: you can write the draw as knob plus noise, and $f$ has a slope that you can compute.

## 3. Way B: take the slope of the chances

Often $f$ has no slope. It is a yes or a no, a score from a game, or the answer of a program. Then turn the picture around. **Do not move the landing points. Change how likely each one is.**

Let $p(x)$ be the density of the draw. It depends on the knob, and $f$ does not:

$$
\begin{aligned}
\nabla \int p(x)\,f(x)\,dx &= \int f(x)\,\nabla p(x)\,dx && \text{only } p \text{ has the knob inside} \\
&= \int p(x)\,f(x)\,\nabla \ln p(x)\,dx && \text{since } \nabla \ln p = \nabla p / p \\
&= E\left[f(x)\,\nabla \ln p(x)\right]
\end{aligned}
$$

The middle step matters. $\int f\,\nabla p$ is not an average, so you cannot estimate it with draws. Multiplying and dividing by $p$ makes it one again. (For things that you can count, read a sum for the integral.)

For the normal, $\ln p = -\frac{(x-m)^2}{2s^2} + \dots$, so the slope for $m$ is $(x - m)/s^2$, and

$$
\frac{\partial}{\partial m} E[f(x)] = E\left[f(x)\,\frac{x - m}{s^2}\right]
$$

Read it as a vote. You landed to the right of your aim. If $f$ was large there, the average grows when you move right. The formula needs values of $f$, and never its slope.

**By hand,** with the same two points. Landing at 2 costs 1, with $z = 1$: $1 \times 1 = 1$. Landing at 0 costs 9, with $z = -1$: $9 \times (-1) = -9$. The average is $-4$. (Coin noise has no density with a slope, so this checks our arithmetic and proves nothing. That it comes out exactly is luck of this $f$. The lab uses real normal noise.)

Papers call $\nabla \ln p$ the **score function** and this estimate the score function estimator, or **REINFORCE**. [Lesson 5.30](../../05-deep-learning-vision-rl/intermediate/30-policy-gradients.md) (section 3) applies it to whole games.

## 4. Which one is quieter?

Both are right on average. What does a single draw look like, at $m = 1$ and $s = 1$?

**Way A** gives $2(x - 3) = 2(z - 2) = 2z - 4$. Its variance is 4.

**Way B** gives $(z - 2)^2 z$. Its variance is **87**.

> Optional sum. $(z-2)^2 z = 4z - 4z^2 + z^3$. Square it and take averages, where odd powers vanish and $z^2, z^4, z^6$ give 1, 3, 15. The squares give $16 + 16 \times 3 + 15 = 79$. The products add $2 \times 4 \times 1 \times 3 = 24$, from $z \cdot z^3$. Total 103. Subtract the squared mean: $103 - 16 = 87$.

Way B is noisy because it multiplies the whole cost by a random sign. Most of the cost has nothing to do with the knob. That part cancels only on average.

### Subtract something first

Add any constant to $f$, and the slope of the average does not change. Way B's noise does. So choose the constant well. We may use $f(x) - b$, because

$$
E\left[b\,\nabla \ln p\right] = b\int p\,\frac{\nabla p}{p}\,dx = b\,\nabla\!\int p\,dx = b\,\nabla 1 = 0
$$

$b$ is called a **baseline**. Take the average cost, 5. The first term of the sum above changes from $4z$ to $-z$, and the variance becomes $1 + 48 + 15 - 6 - 16 = 42$.

| Estimate | Variance of one draw | Typical error with 100 draws |
|---|---|---|
| Nudge, fresh noise | 90,000 | 30 |
| Nudge, same noise | 4 | 0.2 |
| Way A | 4 | 0.2 |
| Way B | 87 | 0.93 |
| Way B, minus 5 | 42 | 0.65 |

(For the nudges, "one draw" is one throw on each side.)

The average is a good baseline, not the best one. Here 7 gives a variance of 38. Lesson 5.30 makes the same point in section 6, and its exercise 3 derives the best constant: weight $f$ by the squared score. For us that is $E[z^2 f(x)] = 4 - 0 + 3 = 7$.

### More knobs make way B worse

Suppose $f$ adds up the same cost over $d$ separate throws, each with its own aim. You want the slope for the first aim. Way A sees only the first throw, so its noise stays at 4. Way B multiplies the *total* cost, about $5d$, by the noise of the first throw. So its spread grows like $5d$. After you subtract the average, what is left is the wobble of the total, with variance $18d$. The spread then grows like $\sqrt{18d}$. For 100 aims and 100 draws these are errors of about 50 and 4.2, where way A has 0.2.

That is the core of the choice: way A gets a separate message for every knob, and way B gets one number to share among all of them.

### But A does not always win

Take $f(x) = 0.1 \sin(100x)$. Its values never exceed 0.1, so one draw of way B is at most $0.1\,|z|/s$. Its slopes reach 10, and so does one draw of way A. When $f$ is small but wiggles quickly, B is quieter. A long simulation in which tiny changes grow at each step can behave like that. The slope along one path is then exact, huge and useless.

## 5. When each one is wrong

Noise can be paid for with more draws. These errors stay for ever.

**A step.** Let $f(x) = 1$ if you land above 3, and 0 if not. The slope of $f$ is 0 everywhere, except at 3, where there is none. So way A answers exactly 0, with no noise at all. But aiming higher does raise the chance of landing above 3. Moving the slope inside the average is only allowed when $f$ has no jumps. Way B never asks for the slope of $f$, and is right.

**A moving edge.** Let $x$ be uniform between 0 and $\theta$, and $f(x) = x$. The average is $\theta/2$, with slope $\frac12$.

- Way B: $p = 1/\theta$, so $\ln p = -\ln\theta$, with slope $-1/\theta$. Then $E[x \times (-1/\theta)] = -\frac{\theta}{2}\cdot\frac{1}{\theta} = -\frac12$. **Even the sign is wrong.** The formula saw the density fall, and it did not see that new values became possible at the edge. Way B needs a range that does not depend on the knob.
- Way A: $x = \theta u$ with $u$ uniform between 0 and 1. The slope is $E[u] = \frac12$. Right.

**A choice.** A model picks one of five words. There is no $m + sz$, because half a word does not exist. Way B works. Or use a smooth stand-in for the choice, and accept an answer that is slightly wrong and much quieter.

| Your problem | Use | Why |
|---|---|---|
| $f$ is smooth and you have its code | A | Quiet, one message per knob |
| $f$ has jumps, or is a program or a person | B, with a baseline | It needs only values |
| The draw is a choice among classes | B, or a smooth stand-in | No path through a choice |
| The range of $x$ moves with the knob | A | B misses the edge |
| A handful of knobs and a simulator you can restart with the same seed | Nudge, same noise | Two runs per knob, and no derivation |

The last row is a serious option. With 5 knobs it costs 10 runs. With 5 million it is out of the question. If $f$ has jumps, it gets noisy again: most throws show no difference, and a few show a huge one.

**What would change your mind?** Measure it. Take 100 separate estimates at one fixed setting, and compare their spread with their mean. If the spread is ten times the mean, the choice of method matters more than the learning rate.

## 6. The log of an average is not the average of the logs

Sometimes the average sits inside a function, most often a logarithm. Take the values 1 and 4 with equal chance:

$$
\ln\frac{1 + 4}{2} = \ln 2.5 = 0.916, \qquad \frac{\ln 1 + \ln 4}{2} = \frac{0 + 1.386}{2} = 0.693
$$

The second one is lower. That is no accident. The curve of $\ln$ bends down, so it lies below each of its tangent lines. Take the tangent at the average $\mu = E[x]$:

$$
\ln x \le \ln\mu + \frac{x - \mu}{\mu} \qquad \text{for every } x > 0
$$

Now average both sides. The last term has the average 0, so

$$
\boxed{\;E[\ln x] \le \ln E[x]\;}
$$

This is **Jensen's inequality**. For a curve that bends up, such as $x^2$, the sign turns: $E[x^2] \ge E[x]^2$, and the gap is the variance.

You have met it before. In [lesson 2.22](../intermediate/22-entropy-and-cross-entropy.md) we proved that KL is never negative. In the new words it takes one line: $-\text{KL}(p\,\|\,q) = E_p\left[\ln\frac{q}{p}\right] \le \ln E_p\left[\frac{q}{p}\right] \le \ln 1 = 0$. It is also the middle step in the loss of a variational autoencoder ([lesson 5.39](../../05-deep-learning-vision-rl/advanced/39-latent-diffusion.md), section 2). There $\ln E[\cdot]$ is what we want, $E[\ln \cdot]$ is what we can compute, and raising a floor is the next best thing.

**The practical trap.** You want $\ln E[x]$ and use the log of a batch average. With batches of two from our values, the averages are 1, 2.5, 2.5 and 4, and their logs average to $(0 + 0.916 + 0.916 + 1.386)/4 = 0.805$. That is better than 0.693 and still below 0.916. More *batches* do not repair it. They only make you surer of 0.805. Larger batches do. The slope of such a log is off for the same reason, so "every mini-batch gradient is right on average" (lesson 2.21) is false when the average sits inside a curve.

## 7. At work

PyTorch has both ways in [`torch.distributions`](https://docs.pytorch.org/docs/2.16/distributions.html). Its page says of way B that "we only need `sample()` and `log_prob()` to implement REINFORCE", and of way A that "the pathwise derivative requires the derivative" of $f$ (checked on 24 December 2026).

```python
curve = torch.distributions.Normal(m, s)

# way A: the draw keeps its link to m and s
x = curve.rsample((n,))
loss = f(x).mean()

# way B: the draw is cut off, and the slope goes through log_prob
x = curve.sample((n,))
value = f(x).detach()
loss = ((value - baseline) * curve.log_prob(x)).mean()
```

Then call `loss.backward()`. Three things to know:

- `sample()` cuts the link. If you use it with way A, the gradient for `m` is missing. If `f` also has weights of its own, those still train, and nothing warns you.
- `curve.has_rsample` says whether way A exists. It is true for `Normal` and false for `Categorical`.
- The *number* in the loss of way B means nothing. Only its slope does. Watch the average of `value` instead.

| Lesson | What is drawn | Way |
|---|---|---|
| [5.39](../../05-deep-learning-vision-rl/advanced/39-latent-diffusion.md) Variational autoencoder | A latent code | A |
| [5.32](../../05-deep-learning-vision-rl/intermediate/32-continuous-actions.md) SAC, a robot controller | A continuous action, scored by a network | A |
| [5.30](../../05-deep-learning-vision-rl/intermediate/30-policy-gradients.md) Policy gradients | A game, scored by the world | B |
| [6.25](../../06-llms-from-scratch/intermediate/25-post-training-theory.md) Training on preferences | An answer in words | B |
| [7.36](../../07-llm-applications/advanced/36-grpo.md) GRPO | An answer, checked by code | B, with the group as baseline |

Compare the second and the third row. Both train an agent. SAC first learns a network that predicts the score, because a network has a slope. That buys the quiet way, and the price is that the slope belongs to the network and not to the world.

## 8. The lab

> Run it yourself: `python code/average_slope_lab.py`

It first tests every sum above, and compares each estimate with the exact slope, allowing four standard errors. Then:

**(a) Noise.** Six estimates of the same slope, with 10, 100 and 1,000 draws, each repeated 1,000 times. The table shows the spread over the repeats. Compare the column for 100 with the table in section 4. Then read along a row: 100 times the draws should cut the spread about 10 times. The order of the methods should stay. More draws do not turn a noisy method into a quiet one.

**(b) More knobs.** The spread of the slope for the first aim, with 1, 10 and 100 aims. If way A's spread changes with the number of aims, there is a bug. Way B should grow about in proportion without a baseline, and about with the square root when the average is subtracted.

**(c) The wrong tool.** The step and the moving edge, with 100,000 draws. Compare each mean with the exact slope and its standard error. This is the part to remember: an estimate that is wrong for ever comes with a *small* error bar, and in one case with an error bar of zero. **The standard error measures noise. It says nothing about bias.**

Then change something. Put $f(x) = 0.1\sin(100x)$ and its slope into part (a), and see whether the order turns, as section 4 predicts.

## 9. Where it breaks

**1. Forgetting that the draw depends on the knob.** You compute $E[f]$ from draws, call the draws "data", and differentiate only the rest. If the knob also sits inside $f$, there are two parts: the slope of $f$ at fixed $x$, and the part through the draw. Leave one out and the code still runs.

**2. A baseline that has seen the draw.** The proof needs a $b$ that does not depend on $x$. The average cost of the same batch contains $f(x)$ itself, so the slope comes out too small, by the factor $(n-1)/n$ for $n$ independent draws. Lesson 7.36 (section 3) derives this. Use the average of the *other* draws, or an older average.

**3. A spread close to 0.** Way B divides by $s^2$, and one draw has the size $f \cdot |z|/s$. As a policy becomes sure of itself, its gradient gets noisier. Keep $s$ above a floor.

**4. A gradient check with fresh noise.** That is the 30 from section 1. Pass the same noise to both sides (lesson 2.5, section 9).

**5. Old draws.** Both formulas average over draws from the *current* setting. After a step, draw again, or correct for the difference (lesson 5.31).

## Exercises

**1. One draw.** $f(x) = x^2$, $x = m + z$, at $m = 2$. Give the exact slope, and what way A and way B say for the single draw $z = 1$. (Answer: the average is $m^2 + 1$, so the slope is $2m = 4$. You land at 3. Way A: $2 \times 3 = 6$. Way B: $9 \times 1 = 9$.)

**2. A coin.** It shows 1 with chance $p$ and 0 otherwise, with $f(1) = 5$ and $f(0) = 2$. Find the slope of the average for $p$, directly and by way B. (Answer: the average is $5p + 2(1-p)$, with slope 3. The slopes of $\ln p$ and $\ln(1-p)$ are $1/p$ and $-1/(1-p)$. So way B gives $p \cdot 5/p - (1-p) \cdot 2/(1-p) = 5 - 2 = 3$.)

**3. The score has mean zero.** Show it for the coin. Why does that allow a baseline? (Answer: $p \cdot \frac{1}{p} - (1-p)\cdot\frac{1}{1-p} = 0$. So subtracting $b$ from $f$ subtracts $b \times 0$ from the average.)

**4. The price of noise.** Way A uses 100 draws at $m = 1$. How many does way B need for the same error, without a baseline and with 5? When would you still choose B? (Answer: the variances are 87 and 42 against 4, so 21.75 and 10.5 times as many: 2,175 and 1,050. Still choose B if $f$ has no slope, or if a draw is so cheap that the factor does not matter.)

**5. Harder.** A language model writes an answer, and a program says pass or fail. Which way do you use, and why not the other? What would you need to change to use the other one? (Answer: way B. The answer is a row of choices, so there is no path, and pass or fail is a step, so there is no slope. For way A you would need a smooth stand-in for the words and a network that predicts "pass". You would then climb the network's opinion and not the real check.)

## Check yourself

<details>
<summary>Say in one sentence each what way A and way B move.</summary>

Way A keeps the noise fixed and moves the point where each draw lands. Way B keeps the points fixed and changes how likely each one is.
</details>

<details>
<summary>Your estimate is -0.500 with a standard error of 0.001. Is the slope about -0.5?</summary>

Only if the method is allowed here. For the moving edge, way B gives exactly this, and the truth is +0.5. The standard error measures noise, not bias.
</details>

<details>
<summary>You average ln(batch mean) over a million small batches. What do you get?</summary>

A very precise number that is too low. The logarithm bends down, so the average of the logs lies below the log of the average. Use larger batches, not more of them.
</details>

## Summary

- Nudging a random average with fresh noise divides that noise by a tiny number. Use the same noise on both sides.
- Way A writes the draw as knob plus noise and follows the slope of $f$. Way B weights the values of $f$ by $\nabla \ln p$ and never needs a slope.
- For a smooth $f$ with many knobs, A is far quieter. A baseline helps B and changes nothing on average.
- A fails on jumps and on choices. B fails when the range moves with the knob. A small standard error does not reveal either.
- The log of an average is at least the average of the logs.

**Next: [2.30 Read the Maths in a Paper](30-read-the-maths-in-a-paper.md).** You have the tools that papers use. Now we take a famous paper, fill in the lines it leaves out, and find a sentence that is not true for every case.

## Further reading

- Mohamed, Rosca, Figurnov and Mnih, [*Monte Carlo Gradient Estimation in Machine Learning*](https://arxiv.org/abs/1906.10652) (2019). A survey of both ways and a third one, with the conditions for each.
- [PyTorch: `torch.distributions`](https://docs.pytorch.org/docs/2.16/distributions.html). The first section shows both ways as code.
