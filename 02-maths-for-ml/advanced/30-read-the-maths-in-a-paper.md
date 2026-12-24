# 2.30 Read the Maths in a Paper

You built Adam in [lesson 2.21](../intermediate/21-momentum-and-adam.md), in a few lines. Now open the paper that introduced it: [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) by Kingma and Ba. A symbol called $\zeta$ appears between two equations and is never written out. One sentence gives an upper bound that two lines of arithmetic can break. And the proof of its main theorem had a mistake that other people published three years later.

None of this makes it a bad paper. Adam is one of the most used methods in the field. It is a *normal* paper, and this lesson shows how to read one with a pencil.

By the end you will be able to:

- decide in ten minutes how much of your time a paper deserves
- turn its symbols into your own, and fill in a line that it skips
- list what a theorem assumes, and compare that with your case
- test a claim with small numbers, and look for the worst case instead of a random one
- write one page that says what you checked and whether you may use the result

**You need:** Adam (2.21), expectation ([2.11](../beginner/11-expectation-and-variance.md)) and the Cauchy-Schwarz inequality ([2.2](../beginner/02-dot-products.md#two-promises-kept)). **Time:** about 3 hours, with the paper open next to you.

We read version 9 of the Adam paper (30 January 2017), and version 1 of the second paper below. Both were opened on 24 December 2026. The code is [`code/paper_check_lab.py`](../code/paper_check_lab.py). It needs only NumPy.

## 1. Read in passes

Nobody reads a paper from the first line to the last. Go over it several times, and stop as soon as you know enough.

| Pass | Time | Read | You can stop when |
|---|---|---|---|
| 1 | 10 minutes | Title, abstract, pictures, tables, conclusion | You can write the claim in one sentence, and you do not need it |
| 2 | an hour | The method and the experiments, no proofs | You could write the algorithm as code |
| 3 | as long as it takes | Only the claims that you want to rely on | You have redone their maths |

Most papers deserve pass 1 only. Go to pass 2 if the claim would change something you do. Go to pass 3 if being wrong would cost you more than the afternoon.

For our paper, pass 1 gives: *one step size per weight, made from running averages of the gradient and its square, works well with little tuning.* Pass 2 gives the ten lines of lesson 2.21. The rest of this lesson is pass 3, for three claims.

## 2. A table of symbols

Before any equation, make a table. Write for each symbol what it means, and its shape.

| Paper | Here | Meaning | Shape |
|---|---|---|---|
| $\theta$ | $w$ | the weights | $(d,)$ |
| $\alpha$ | $\eta$ | the learning rate | one number |
| $f_t$ | | the loss on batch $t$ | one number |
| $g_t$ | $g$ | its gradient | $(d,)$ |
| $g_t^2$ | | the square, **entry by entry** | $(d,)$ |
| $m_t$, $v_t$ | $m$, $v$ | the two running averages after step $t$ | $(d,)$ |
| $\beta_1^t$ | | $\beta_1$ **to the power** $t$ | one number |

Look at the last two rows. In $v_t$ the $t$ counts steps. In $\beta_1^t$ it is an exponent. Both are written small and to the right, and only the table keeps them apart. A symbol that you cannot fill in is your first question to the paper.

**Now read with the table next to you.** Section 3 of the paper is about $v_t$, which uses $\beta_2$. There you find that the error is small since "the exponential decay rate $\beta_1$ can (and should) be chosen" to forget the distant past. $\beta_1$ does not occur in $v_t$ at all. It must mean $\beta_2$. That is a small slip, and harmless once you see it. Without the table you might spend an hour looking for a link that does not exist.

## 3. Fill in a missing line

Lesson 2.21 derived the correction for steady gradients. The paper does it for random ones. Unroll the running average:

$$
v_t = (1-\beta_2)\sum_{i=1}^{t}\beta_2^{\,t-i}\,g_i^2
$$

Then it takes the average on both sides, and the next lines read

$$
E[v_t] = E[g_t^2]\,(1-\beta_2)\sum_{i=1}^{t}\beta_2^{\,t-i} + \zeta = E[g_t^2]\,(1-\beta_2^t) + \zeta
$$

What happened? $E[g_i^2]$ was inside the sum, with an $i$. Then $E[g_t^2]$ stands outside, with a $t$. You may not do that in general, and $\zeta$ (zeta) is the name for the damage. The paper says when it is 0, and not what it is. So write it out, as the left side minus the first part on the right:

$$
\zeta = (1-\beta_2)\sum_{i=1}^{t}\beta_2^{\,t-i}\left(E[g_i^2] - E[g_t^2]\right)
$$

Now we can read it. **$\zeta$ compares the typical squared gradient of the past with that of today.** If the two are equal at every step, it is 0. That is what the paper means by "stationary".

**Put numbers in.** Take $\beta_2 = 0.5$ and two steps, with $E[g_1^2] = 9$ and $E[g_2^2] = 1$. The gradient is shrinking, as it should during training.

- Exactly: $E[v_2] = 0.5 \times 0.5 \times 9 + 0.5 \times 1 = 2.75$.
- Without $\zeta$: $1 \times (1 - 0.25) = 0.75$.
- So $\zeta = 2$, and the formula for it agrees: $0.5 \times 0.5 \times (9 - 1) = 2$.

The corrected value is $2.75/0.75 = 3.67$, and today's true value is 1. So **the correction repairs the start at zero. It does not repair a gradient that changes.** When gradients shrink quickly, $\hat v$ is too large, and Adam steps too carefully for a while.

This took one line of algebra. Skipped lines are often like that: "clearly" and "it follows" mark a place where your pencil should move.

## 4. List what is assumed

The paper proves a theorem (4.1). It bounds the **regret**: the sum, over all steps, of your loss minus the loss of the best fixed answer. If the average regret goes to zero, you do as well as that best answer in the long run.

A theorem is a sentence of the form "if all this, then that". Copy out the "if", and put your own case next to it:

| Theorem 4.1 assumes | Training a neural network |
|---|---|
| Each loss $f_t$ is convex (bowl-shaped, no second valley) | No |
| Gradients never exceed a fixed bound | Not guaranteed |
| The weights stay within a fixed distance of each other | Not guaranteed |
| The rate falls like $1/\sqrt t$ | Sometimes. Often another schedule |
| $\beta_1$ itself decays towards 0 | Usually not. It stays at 0.9 |
| $\beta_1^2/\sqrt{\beta_2} < 1$ | Yes: $0.81/0.9995$ |

So the theorem does not cover what most people do with Adam. The authors say so themselves: in section 6.2 they write that "our convergence analysis does not apply to non-convex problems", and they turn to experiments.

Be careful with the conclusion. A theorem says *nothing* about a case outside its list. It does not say that the method fails there. For networks, the evidence for Adam is experiments, so judge it as you judge experiments (lesson 2.21, section 7).

## 5. Test a claim with small numbers

Section 2.1 of the paper is about how far one weight can move in a step, $|\Delta_t|$, with $\epsilon = 0$. It gives two upper bounds:

$$
|\Delta_t| \le \alpha\,\frac{1-\beta_1}{\sqrt{1-\beta_2}} \;\text{ if } 1-\beta_1 > \sqrt{1-\beta_2}, \qquad |\Delta_t| \le \alpha \;\text{ otherwise}
$$

It adds that the first case only happens when a gradient "has been zero at all timesteps except at the current timestep". With the usual 0.9 and 0.999 the first bound is $0.1/\sqrt{0.001} = 3.16\,\alpha$.

That is a clear claim about numbers, so try numbers. Let us be late in training, so that both corrections are 1. The step in units of $\alpha$ is then $m/\sqrt v$.

**Their own story first.** A long silence, then a gradient of 1. $m = 0.1$, $v = 0.001$, and the ratio is $0.1/0.0316 = 3.16$. Exactly the bound. We have understood the claim.

**Now one step further.** A second gradient of 1 follows:

- $m = 0.9 \times 0.1 + 0.1 = 0.19$
- $v = 0.999 \times 0.001 + 0.001 = 0.001999$
- the ratio is $0.19/0.0447 = \mathbf{4.25}$

This is larger than the "upper bound", and we needed only one more gradient. The sentence describes its own example correctly. It is not a bound for every sequence. The second case breaks too: with $\beta_2 = 0.99$ the two sides of the condition are equal, so the paper promises at most $\alpha$. Two ones after a silence give $0.19/\sqrt{0.0199} = 1.35\,\alpha$.

### Then what is the true limit?

One broken bound is half the work. A better one is more useful. We need the largest $m$ for a given $v$. Late in training, write $g_{(k)}$ for the gradient $k$ steps ago:

$$
\begin{aligned}
m &= (1-\beta_1)\sum_k \beta_1^k\, g_{(k)} = (1-\beta_1)\sum_k \frac{\beta_1^k}{\beta_2^{k/2}} \cdot \beta_2^{k/2} g_{(k)} && \text{split each term in two} \\
m^2 &\le (1-\beta_1)^2 \sum_k \left(\frac{\beta_1^2}{\beta_2}\right)^k \cdot \sum_k \beta_2^k\, g_{(k)}^2 && \text{Cauchy-Schwarz} \\
&= \frac{(1-\beta_1)^2}{1 - \beta_1^2/\beta_2} \cdot \frac{v}{1-\beta_2}
\end{aligned}
$$

The split was chosen so that the second sum is $v$, and the first one is a geometric series (it needs $\beta_1^2 < \beta_2$). So

$$
\boxed{\;\frac{|m|}{\sqrt v} \le \frac{1-\beta_1}{\sqrt{(1-\beta_2)\,(1-\beta_1^2/\beta_2)}}\;}
$$

For 0.9 and 0.999 this is **7.27**. It cannot be improved: Cauchy-Schwarz is an equality when the two lists are proportional, which here means gradients that grow by the factor $\beta_2/\beta_1 = 1.11$ at each step. A steady gradient after a silence comes close. After 12 steps, $m = 1 - 0.9^{12} = 0.718$ and $v = 1 - 0.999^{12} = 0.0119$, and the ratio reaches its top, 6.57.

**What it means at work.** After a quiet time, a weight can move up to about seven times the learning rate in one step. This can happen to a rarely used word, or to a layer that you have just unfrozen. $v$ is almost zero there, and $m$ reacts much faster than $v$. If your loss jumps at such a moment, you now have a suspect. Lower the rate for that part, or raise it slowly ([lesson 5.15](../../05-deep-learning-vision-rl/intermediate/15-optimisers.md), section 5).

## 6. Find the case that breaks it

A later paper did this to the theorem itself: [*On the Convergence of Adam and Beyond*](https://arxiv.org/abs/1904.09237) by Reddi, Kale and Kumar. It has one weight $x$, held between $-1$ and 1, and three losses that repeat for ever:

$$
Cx, \quad -x, \quad -x \qquad \text{with } C = 3
$$

Over three steps the slopes add up to $3 - 1 - 1 = 1$. So the total falls when $x$ falls, and the best place is $x = -1$. Every loss is a straight line, which is convex, and the gradients and the distances are bounded. **The example obeys the list of section 4.** That is what makes it dangerous for the proof.

They take $\beta_1 = 0$, so $m = g$, and $\beta_2 = 1/(1 + C^2) = 0.1$. What does Adam do once it has settled? $v$ must return to the same value after three steps. After the large gradient,

$$
v = 0.9 \times (9 + 0.1 \times 1 + 0.01 \times 1) + 0.001\,v \quad\Rightarrow\quad v = \frac{8.199}{0.999} = 8.207
$$

The next two values are $0.1 \times 8.207 + 0.9 = 1.721$ and $0.1 \times 1.721 + 0.9 = 1.072$. The steps are $-g/\sqrt v$:

| Gradient | $v$ | Adam's step | Plain gradient step |
|---|---|---|---|
| 3 | 8.207 | $-1.047$ | $-3$ |
| $-1$ | 1.721 | $+0.762$ | $+1$ |
| $-1$ | 1.072 | $+0.966$ | $+1$ |
| **Sum** | | $\mathbf{+0.681}$ | $-1$ |

Adam walks to $+1$, the worst point there is. The rare large gradient is divided by its own size and becomes one step of ordinary length. The small ones are more numerous, and they win. At $+1$ you lose $C - 2 = 1$ in every three steps, where the best answer gains 1. The average regret settles at $2/3$ and not at 0, against the theorem. (Our sums use a constant rate. The paper proves it with one that falls like $1/\sqrt t$, and says that both fail.)

**Change one setting.** With $\beta_2 = 0.999$ the average is slow, and $v$ stays near the mean square $(9 + 1 + 1)/3 = 3.67$. The steps are $-1.57$, $0.52$ and $0.52$, together $-0.52$: the right way. The paper says that its example gives an intuition for why a large $\beta_2$ is "advisable". But it also proves that for *any* fixed $\beta_2$ (with $\beta_1 < \sqrt{\beta_2}$) some example fails.

You can guess how to build one. An average with $\beta_2$ remembers roughly $1/(1-\beta_2)$ steps: 10 for 0.9, and 1,000 for 0.999. If the large gradient comes less often than that, it has been forgotten when the small ones are divided. **So the question for your problem is: how rare are the gradients that matter, compared with $1/(1 - \beta_2)$ steps?**

**The mistake and the repair.** The proof needed Adam's effective rate, $\alpha_t/\sqrt{v_t}$, to never go up. When $v$ falls quickly, it does. The second paper says that the first one "erroneously assumes" this. Their repair, **AMSGrad**, divides by the largest $v$ seen so far, which cannot fall. PyTorch has it as [`Adam(..., amsgrad=True)`](https://docs.pytorch.org/docs/2.16/generated/torch.optim.Adam.html), and it is off by default. It has a price: one giant gradient makes all later steps of that weight small.

**What this does not show.** It does not show that Adam with 0.999 fails on your network. A method can be right for most work and wrong as a general statement. The counterexample tells you *where to look* if it fails: rare, large, important gradients.

## 7. The lab

> Run it yourself: `python code/paper_check_lab.py`

It first tests every sum above. The check also confirms that `adam_step` from lesson 2.21 makes the same three moves. If it did not, the mistake might be in our copy and not in the paper.

**Part 1: the longest step.** Four sequences of gradients, all late in training, next to the bound of the paper and our limit of 7.27. The last one is 10,000 random normal gradients. Compare its longest step with the bound. If you had tested only this, what would you have concluded? A random case shows typical behaviour. A bound is about the worst case, so you must go and look for it.

**Part 2: where does Adam end?** Each table shows the end point for SGD, Adam and AMSGrad with different values of $\beta_2$. Near $-1$ is right. Near $+1$ is wrong. Something in the middle means that the walk has not arrived, or that it swings within each cycle. Then use the last column, the exact move over one settled cycle: below zero is the right way.

- **$C = 3$.** Find where the sign turns.
- **$C = 10$.** Write down first whether a larger rare gradient makes things worse. The true slope over a cycle is now $10 - 2 = 8$.
- **One gradient of 120, then 100 small ones.** The slopes add up to 20, so $-1$ is still best. Compare 0.99, with a memory of about 100 steps, and 0.999, with about 1,000. Does the rule about memory hold?

If AMSGrad and Adam end in the same place, the repair bought nothing there. That is a result too.

## 8. Write your page

A paper you have read and not written down is gone in a month. One page is enough, with six lines. Here it is for Adam:

| Line | Example |
|---|---|
| **The claim, in one sentence** | One rate per weight, from running averages of $g$ and $g^2$, works well with little tuning (version 9) |
| **What it assumes** | For the theorem: convex, bounded, falling rate, decaying $\beta_1$. For the practice: experiments on a few models |
| **The step I filled in** | $\zeta$ compares past and present squared gradients. The correction repairs only the start |
| **The number I checked** | "At most $3.16\,\alpha$" is not a bound. Two ones give 4.25, and the true limit is 7.27 |
| **What would break it** | Important gradients that come less often than every $1/(1-\beta_2)$ steps |
| **May I use it here?** | Yes, with warm-up, and I log the longest step per layer. I would change my mind if rare classes stop learning |

The last line is why you read it. "Yes", "no" and "not until I have tested X" are all good answers. "Interesting" is not one.

## 9. Where it goes wrong

**1. You trust the abstract.** It holds the strongest version of every claim, without the conditions. Read the "if" of the theorem and the setup of the tables.

**2. You take a bound for a typical value.** 7.27 is the worst case. Typical steps are shorter than $\alpha$, because noisy gradients partly cancel in $m$ and not in $v$.

**3. A word changes its meaning.** The end of section 3 says that for sparse gradients you should average over many of them "by chosing a small value of $\beta_2$", and that without the correction this gives much larger first steps. But a small $\beta_2$ forgets quickly. Test it: the first step without correction is $0.1/\sqrt{1 - \beta_2}$, which is 3.16 for 0.999 and 0.14 for 0.5. So the sentence is true for $\beta_2$ close to **1**. Section 2 gives the key: it calls the rates small when "the $\beta$s are close to 1".

**4. You call the paper wrong because your code has a bug.** First reproduce a case where the paper is certainly right, as we did with the silence and a single 1. Only then report a failure.

**5. You found one failure and threw the method away.** Ask whether your problem looks like the counterexample.

**6. You cite "the paper".** arXiv shows nine versions of this one. Write down which one you read.

## Exercises

**1. Another setting.** Take $\beta_1 = 0.9$ and $\beta_2 = 0.99$. Which case of section 2.1 applies, and what is the true limit? (Answer: $1 - 0.9 = 0.1$ and $\sqrt{0.01} = 0.1$ are equal, so "otherwise", with the bound 1. The true limit is $0.1/\sqrt{0.01 \times (1 - 0.81/0.99)} = 1/\sqrt{0.1818} = 2.35$.)

**2. From the first step.** The gradients are 1, 1, 1, ... from step 1, with both corrections on. How long is each step? Why is this not a contradiction to 6.57? (Answer: exactly $\alpha$, because $\hat m = 1$ and $\hat v = 1$ at every step. The 6.57 needs a silence *before* the ones. The corrections know when training began, and not when this weight woke up.)

**3. Weaken the example.** Replace $C = 3$ by 1.5. Where is the best point now, and is moving right still a mistake? (Answer: the slope over three steps is $1.5 - 2 = -0.5$, so the best point is $+1$, and moving right is correct. The example needs $C > 2$.)

**4. Find the assumptions.** What must be true for the sentence "the gradient of a mini-batch is right on average"? (Answer: every row is equally likely to be picked, the pick does not depend on the weights, and the loss is a plain average over rows. If the average sits inside a logarithm, it fails: lesson [2.29](29-slope-of-an-average.md), section 6.)

**5. Harder.** Take a paper that a lesson of course 5 or 6 links to. Do pass 1, and pass 3 for a single line of maths. Fill in the six lines of section 8. (There is no fixed answer. A good page names one step that the paper left out, and one number that you computed yourself. If you cannot find a number to check, say what the paper would have to report so that you could.)

## Check yourself

<details>
<summary>You have ten minutes for a paper. What do you read, and what do you write?</summary>

Title, abstract, pictures, tables and conclusion. Write the claim in one sentence, and decide whether it would change anything you do.
</details>

<details>
<summary>A theorem assumes a convex loss, and yours is not convex. What does it tell you?</summary>

Nothing, in either direction. The method may work well or badly. You need other evidence, such as experiments close to your case.
</details>

<details>
<summary>You tested a bound on 10,000 random inputs, and it held every time. Is it a bound?</summary>

You do not know. Random inputs are typical, and a bound is about the worst case. Build the case that should hurt most, or prove the limit.
</details>

<details>
<summary>Why does Adam walk the wrong way in the example with C = 3 and a small beta2?</summary>

The large gradient is divided by an average that it dominates itself, so it becomes a step of ordinary size. By the time the small ones arrive, the average has forgotten it, so they get full steps too. There are two of them.
</details>

## Summary

- Read in passes, and stop when you know enough. Do the maths only for claims that you will rely on.
- Make a table of symbols first. It finds slips and saves hours.
- Fill in one skipped line yourself. Here it showed that the correction repairs the start, not a changing gradient.
- A theorem covers its list of assumptions and nothing else.
- Test claims with small numbers, start with a case that must be right, then look for the worst one.
- End with a page whose last line is a decision.

**Next: [2.31 Final Project: Which Model Do We Ship?](31-final-project.md).** You checked the claims of other people. In the final project you make a claim of your own, about two models, and write it so that a stranger can check it.

## Further reading

- Kingma and Ba, [*Adam: A Method for Stochastic Optimization*](https://arxiv.org/abs/1412.6980) (2014, version 9 from 2017). We used sections 2.1, 3 and 4.
- Reddi, Kale and Kumar, [*On the Convergence of Adam and Beyond*](https://arxiv.org/abs/1904.09237) (2018). Section 3 has the example, and its remarks are as useful as its theorems.
