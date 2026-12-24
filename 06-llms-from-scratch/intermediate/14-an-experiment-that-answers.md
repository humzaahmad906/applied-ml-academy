# 6.14 An Experiment That Answers a Question

Here is an example. A colleague writes: "RoPE is worth 0.03 nats on our story model." You ask for the evidence. One seed per side. The RoPE model has 2% more weights than the baseline. The learning rate was tried five times for the RoPE model and once for the baseline.

How much of the 0.03 survives? By the end of this lesson you can answer with numbers: most of it can be explained without RoPE doing anything at all.

By the end you will be able to:

- list what must be held equal between two runs, and how each one leaks into the result
- work out how much of a gain unequal tuning buys by luck alone
- compute the smallest effect a number of seeds can show, and the seeds needed for a given effect
- read a ladder of changes in its order, and count the runs of three designs
- write up a null result that says what could have been seen

**You need:** [Project 1](../beginner/13-project-story-model.md) and its three seeds, and the experiment card of [lesson 6.1](../beginner/01-the-job.md). Lessons [2.14](../../02-maths-for-ml/beginner/14-confidence-intervals.md) (confidence intervals) and [2.15](../../02-maths-for-ml/beginner/15-permutation-tests.md) (permutation tests) help. **Time:** about 2.5 hours.

The code is in [`code/ablation_lab.py`](../code/ablation_lab.py). It trains no model and needs only NumPy. Its `check`, `luck` and `plan` commands were tried on a CPU; it has not been run on scores from Project 1.

**If you start at this level.** The course model has a vocabulary of 4,096, 6 layers, width 256, 8 heads of 32 and a context of 256. The GPT-2 style version of Project 1 (LayerNorm, learned positions, GELU feed-forward of 1,024) has 5,836,032 parameters; the modern version of Project 2 (RMSNorm, RoPE, SwiGLU) has 5,868,800. One run reads 2,000 steps of 32 rows of 256 tokens, 16,384,000 tokens. The **experiment card** of lesson 6.1 is seven lines written before the first run: question, the one change, what stays equal, score, pass mark, cost, and what it cannot tell you. The pass mark of Projects 1 and 2 is "every new seed below every old seed", which a change that does nothing passes 1 time in 20 with three seeds each ([lesson 6.1](../beginner/01-the-job.md), [Project 1](../beginner/13-project-story-model.md)).

## 1. The problem: one gain, four explanations

An advert for a pre-training research engineer asks for the "ability to design an ablation that answers a research question and explain what its results do and don't show" ([advert](https://jobs.ashbyhq.com/PrimeIntellect/9dae2470-0e2c-4d42-8e7f-20b7f534440e), read on 25 December 2026). An **ablation** removes or swaps one part of a model to see what that part is worth.

The colleague's 0.03 mixes four things: **RoPE**, the change we care about; **size**, since a model with 2% more weights can win for being bigger; **tuning**, the best of five learning rates against one; and **luck**, because two seeds of the same recipe end at different losses.

"Train both once and compare" cannot tell these apart. This lesson puts a number on each and shows how to remove it.

Throughout, we use a seed spread of $\sigma = 0.02$ nats. This is an **example**. Your own value is the standard deviation of your three Project 1 seed losses; section 10 reads it from your files.

## 2. What must be held equal

Each line below, if it differs, leaks into the result.

- **Tokens:** the same data, in the same order, the same number. A model that reads more usually ends lower. Equal *steps* is not enough if the batch differs.
- **Parameters**, within 1%. More weights can store more. RoPE removes the position table, $256 \times 256 = 65{,}536$ weights, so [Project 2](19-project-modern-model.md) widens the feed-forward to give them back.
- **FLOPs per token.** Nearly automatic with equal tokens and parameters, but a longer context adds attention work with no new weights.
- **Tuning effort:** the same number of tries for each side, on the same held-out data (section 3).
- **The evaluation tokens:** the same 999,936 predicted validation tokens, scored by the same function.
- **The code path:** the same loop, number format and kernels. A bug on one side can move the loss a lot.

For each line, write on the card how it is held equal. If one cannot be, say so with its direction: "B has 0.56% more weights, which favours B."

## 3. Tuning only one side

Suppose the five learning rates the colleague tried were all about equally good. Then the five runs differ only by luck, like five seeds, and keeping the lowest is keeping the luckiest.

**How lucky is the best of $k$?** Take two draws $X$ and $Y$ from a normal distribution with mean 0 and standard deviation $\sigma$. The smaller one is

$$
\min(X, Y) = \frac{X + Y}{2} - \frac{|X - Y|}{2}
$$

The first part has mean 0. $X - Y$ is normal with standard deviation $\sigma\sqrt{2}$, and the mean absolute value of a normal variable with standard deviation $s$ is $s\sqrt{2/\pi}$. So

$$
E\,|X - Y| = \sigma\sqrt{2}\cdot\sqrt{2/\pi} = \frac{2\sigma}{\sqrt{\pi}}, \qquad E\,\min(X, Y) = -\frac{\sigma}{\sqrt{\pi}} = -0.564\,\sigma
$$

For more tries there is no short formula, so the script simulates it:

| Tries $k$ | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Best of $k$, below the mean | 0 | $0.564\,\sigma$ | $0.846\,\sigma$ | $1.029\,\sigma$ | $1.163\,\sigma$ |

Each extra try buys less, but always something. With $\sigma = 0.02$, five tries buy $1.163 \times 0.02 = 0.023$ nats. Of the claimed 0.03, about 0.023 is what one-sided tuning gives a change that does nothing.

**How often does it fool the pass mark?** With one seed each, the tuned side keeps the lowest of five draws and the other side has one. All six draws come from the same distribution, so each is equally likely to be the lowest. The untuned side wins only if its draw is the lowest of six: $1/6$. So the tuned side "wins" $5/6$ of the time, against $1/2$ in a fair test. With three seeds each there is no short formula; the lab simulates it.

**Two repairs.** Give both sides the same number of tries, chosen on held-out training tokens, never on validation. Or use one fixed recipe for both, as Project 2 does. That is cheaper, but a change that needs a different rate is then judged at the wrong one, which Project 2's exercise 3 tests.

## 4. How many seeds

The pass mark is strict and simple. To plan, we also need to know how small a real gain it can see.

Each side's mean over $n$ seeds has a standard deviation of $\sigma/\sqrt{n}$. The difference of two independent means has a **standard error**

$$
\text{SE} = \sigma\sqrt{\frac{2}{n}}
$$

With $\sigma = 0.02$ and $n = 3$: $0.02 \times \sqrt{0.667} = 0.0163$.

Two mistakes are possible. A **false alarm**: the change does nothing and the test says it helps. A **miss**: it helps and the test does not see it. The usual choice is false alarms at 5% and a real effect seen 80% of the time, called a **power** of 80%. A false alarm rate of 5% (two-sided) puts the line at 1.96 standard errors. For a real effect to land past that line 80% of the time, it must sit another 0.84 further out, since 80% of a normal distribution lies above $-0.84$. So the smallest effect we usually see is

$$
\delta_{\min} = (1.96 + 0.84)\,\text{SE} = 2.8\,\sigma\sqrt{\frac{2}{n}}
$$

| Seeds per side | SE ($\sigma = 0.02$) | Smallest effect seen most of the time |
|---|---|---|
| 1 | 0.0283 | 0.079 |
| 3 | 0.0163 | 0.046 |
| 5 | 0.0126 | 0.035 |
| 10 | 0.0089 | 0.025 |

The colleague's design could only reliably see 0.079. Their 0.03 is well inside its noise.

**Turned around**, to see an effect $\delta$:

$$
n = 2\left(\frac{2.8\,\sigma}{\delta}\right)^2
$$

To see 0.01 with $\sigma = 0.02$: $2 \times 5.6^2 = 62.7$, so **63 seeds per side**, 126 runs. At about 55 minutes a run (the example speed of lesson 6.1), that is about 115 hours.

So at this size a small effect is **not shown**, which is not the same as **no effect**. The honest sentence is: "We could have seen 0.046 most of the time; we saw nothing larger." Intervals around a difference are in [lesson 2.14](../../02-maths-for-ml/beginner/14-confidence-intervals.md).

**A warning about $\sigma$.** Three seeds give only a rough estimate. Two that happen to land close together make every effect look large. Widen $\sigma$ if a later experiment shows a larger spread.

## 5. Paired seeds

In Project 1 the seed fixes the starting weights and the order of the batches. If seed 0 of A and seed 0 of B read the batches in the same order, they share part of their luck: a hard batch early on hurts both. Then compare them pair by pair.

**By hand (example numbers):**

| | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| A | 2.010 | 1.990 | 2.030 |
| B | 1.995 | 1.978 | 2.012 |
| A minus B | 0.015 | 0.012 | 0.018 |

"Every B below every A" fails: 2.012 is above 1.990. But each pair moved the same way.

If B does nothing, each difference is equally likely to point either way, so all three point towards B with chance $1/2^3 = 1/8$. That is weaker than 1 in 20, which is why Project 2 keeps the stricter rule with three seeds. Five pairs that all agree: $1/32$, stronger than 1 in 20.

**When pairing helps.** The spread of one paired difference is $\sigma\sqrt{2(1 - \rho)}$, where $\rho$ is the correlation between the two runs of a pair. If the data order explains much of the luck, $\rho$ is large and the differences are tight, as here. If the starting weights explain most of it and they differ between A and B, $\rho$ is near 0 and pairing gains little. For scores of an application on the same test questions, the same idea is in [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).

## 6. Interactions: why a ladder has an order

Project 2 tests changes as a **ladder**: each rung adds one change on top of the rung above. It is cheap, but it answers a narrower question than people think.

**A 2 x 2 by hand (example numbers).** Train all four combinations:

| | Learned positions | RoPE |
|---|---|---|
| GELU | 2.000 | 1.970 |
| SwiGLU | 1.980 | 1.960 |

- RoPE alone: $2.000 - 1.970 = 0.030$. RoPE on top of SwiGLU: $1.980 - 1.960 = 0.020$.
- SwiGLU alone: $2.000 - 1.980 = 0.020$. SwiGLU on top of RoPE: $1.970 - 1.960 = 0.010$.

The **interaction** is "alone" minus "on top": $0.030 - 0.020 = 0.010$. The two changes partly do the same job, so together they are worth less than the sum of their solo gains.

A ladder that adds RoPE first reports RoPE 0.030, then SwiGLU 0.010. The other order reports SwiGLU 0.020, then RoPE 0.020. Both add up to 0.040, but the shares depend on the order. So a ladder says what each change earns **on top of the ones before it, in the order chosen**, not what it is worth alone.

**Three designs** for $k$ changes:

| Design | Models | For $k = 5$ | With 3 seeds |
|---|---|---|---|
| Full grid, every combination | $2^k$ | 32 | 96 runs |
| Ladder: the base, then one change per rung | $k + 1$ | 6 | 18 runs |
| Leave-one-out: the full model, and each change removed once | $k + 1$ | 6 | 18 runs |

The grid answers every question at five times the cost. The ladder describes the path you took. **Leave-one-out** says what each change is worth on top of all the others, which is the question "can I drop this from my final model?" Choose the design by the question on your card.

## 7. Small first, then larger: a ladder of proxies

A **proxy** is a smaller, cheaper run that stands in for the one you care about. Test at a small size and budget first. Go on only if the effect is beyond the noise there, by the sums of section 4, **and** has the same sign at a second size. If the gain shrinks from the first size to the second, expect it to shrink again.

What a proxy cannot show:

- **Effects that only appear at scale**, such as a change that only helps once the model is large enough to use it, or an instability that needs a long run to build up.
- **Effects that need what the proxy lacks.** RoPE's main promise, positions beyond the trained length, is invisible at a fixed context of 256. [Lesson 6.21](21-scaling-laws.md) shows how even the best size moves with the budget.

Write on the card what the proxy can and cannot see before you trust it.

## 8. Many comparisons

Project 2 has six rungs. Each is tested at 1 in 20. If none does anything, the chance that at least one passes by luck is

$$
1 - 0.95^6 = 1 - 0.735 = 0.265
$$

More than one time in four. Write your predictions before you run, as Project 2's report form asks; repeat a surprise with new seeds before you build on it; and ask fewer, sharper questions.

## 9. The code

The core of `code/ablation_lab.py`:

```python
def expected_best(k, trials=200_000, seed=0):
    rng = np.random.default_rng(seed)
    return float(-rng.standard_normal((trials, k)).min(axis=1).mean())

def smallest_effect(sigma, n, z=2.8):
    return z * sigma * math.sqrt(2 / n)

def seeds_needed(sigma, effect, z=2.8):
    return math.ceil(2 * (z * sigma / effect) ** 2 - 1e-9)

def false_gain_rate(sigma, tries, seeds, studies=20_000, seed=0):
    rng = np.random.default_rng(seed)
    new = rng.normal(0, sigma, (studies, seeds, tries)).min(axis=2)
    old = rng.normal(0, sigma, (studies, seeds))
    return float((new.max(axis=1) < old.min(axis=1)).mean())
```

`expected_best` keeps the lowest of `k` draws per trial and averages; the minus sign makes "below the mean" positive. `false_gain_rate` simulates studies in which **nothing is real**: both sides come from the same distribution, each new seed keeps the best of `tries`, and a study passes if every new value is below every old one. So every pass is a false gain. The `1e-9` in `seeds_needed` stops a rounding error from turning an exact 16.0 into 17.

`interaction` returns the numbers of section 6, `design_runs` the run counts, and `project1_sigma` the sample standard deviation of the seed losses that Project 1's `score` step saves in `code/project_story_model/results/score.json`.

## 10. The lab: put numbers on your own experiment

> Run it yourself: `python code/ablation_lab.py check`

Every line should start with `ok`. Each is a sum of this lesson; if one fails, find which is wrong, the lesson's sum or yours.

> Run it yourself: `python code/ablation_lab.py luck --tries 5 --seeds 1`

It prints the share of no-effect studies that pass when both sides are tuned once, the share when the new side keeps the best of five, and the expected head start in nats. Compare the first two with the hand sums of section 3, $1/2$ and $5/6$: close, not equal, because the simulation has luck of its own. Then try `--seeds 3`. The first number should be near 1 in 20. The second is the real false alarm rate of a study that tunes only one side; if it is several times the first, the pass mark has lost most of its meaning.

> Run it yourself: `python code/ablation_lab.py plan --from-project1 --effect 0.02` (after Project 1's `score` step)

It prints your $\sigma$, the smallest effect 3, 5 and 10 seeds per side can usually show, and the seeds needed for the effect you gave. Without Project 1, use `--sigma 0.02` and compare with the table of section 4.

- **Your $\sigma$ is much smaller than 0.02.** Smaller effects are visible. Check that the seeds really differed: three identical losses give $\sigma = 0$.
- **Much larger.** Every comparison needs more seeds or must aim at larger effects. Look for a seed that blew up before you accept it.
- **More seeds than you can afford.** Write "not shown at this size" on the card in advance, as what the experiment cannot tell you. It is still a useful experiment.

## 11. The write-up of a null result

A **null result** is an experiment that did not show an effect. It is the common outcome, and it is worth a page if the page says exactly what was ruled out. An example for one rung of Project 2 (the numbers are examples):

> **RoPE in place of learned positions, at 6 layers, width 256, 16,384,000 tokens.**
>
> **Card.** Question: does RoPE lower validation loss on our story model? Change: RoPE, feed-forward widened from 1,024 to 1,048 to keep the size (+0.14%). Equal: tokens and their order, steps, batch, learning rate and schedule, evaluation tokens, code path. Score: loss on 999,936 validation tokens. Pass mark: every RoPE seed below every baseline seed. Cost: 3 new runs.
>
> **Numbers.** Baseline 2.010, 1.990, 2.030 (mean 2.010). RoPE 1.995, 1.978, 2.012 (mean 1.995). Difference 0.015; paired differences 0.012 to 0.018.
>
> **Verdict.** Not shown at this size, budget and number of seeds. The smallest effect we could have seen most of the time was 0.046. All pairs point towards RoPE, which happens by luck 1 time in 8.
>
> **What it cannot tell.** Whether RoPE helps at longer contexts, at larger sizes, or at its own best learning rate.
>
> **Next.** Two more seed pairs would make "all pairs agree" a 1 in 32 test. Or keep RoPE for a reason we can state: it has no table that limits the context.

Nobody can read "RoPE does not help" into this page, and nobody can read "RoPE helps" either.

## Where it breaks

- **Equal steps but a different batch.** The tokens differ. Count tokens, not steps.
- **A checkpoint chosen on validation.** That tunes on the test. Use the final weights, as Project 1 does.
- **Stopping as soon as it looks good.** Adding seeds one at a time until it passes gives luck several chances. Fix the number of seeds on the card.
- **Seeds that cannot be paired.** If shapes differ, the same seed gives different starting weights. The data order can still match: seed the data loader separately.
- **Reading a ladder as "what each change is worth alone".**
- **A $\sigma$ from too few seeds.** If later runs spread more, redo section 4.

## Exercises

1. Best of four tries with $\sigma = 0.02$: what head start does luck give? (Answer: $1.029 \times 0.02 = 0.021$ nats.)
2. Seeds per side to see 0.02 most of the time with $\sigma = 0.02$? (Answer: $2 \times 2.8^2 = 15.68$, so 16.)
3. A 2 x 2: base 3.10, change X alone 3.05, change Y alone 3.08, both 3.06. What is the interaction? (Answer: X alone is worth 0.05, X on top of Y $3.08 - 3.06 = 0.02$, so the interaction is 0.03. Together they are worth 0.04, less than the sum of the solo gains, 0.07.)
4. Six rungs at 1 in 20, none real: chance of at least one false clear gain? (Answer: $1 - 0.95^6 = 0.265$.)
5. Pick one rung of [Project 2](19-project-modern-model.md). Write its card and the null-result page of section 11 before you run it, with every number blank except the smallest effect your seeds can show. Then run it and fill in the blanks. (If you want to change the pass mark once the numbers are in, that is the moment the card was written for.)

## Check yourself

<details>
<summary>Your colleague tried five learning rates for the new model and one for the old. What do you say first?</summary>

That five tries give a head start of about $1.163\sigma$ by luck, 0.023 nats with a spread of 0.02. Give both sides the same tries, or one fixed recipe.
</details>

<details>
<summary>Three seeds per side, and the difference is inside the noise. Does the change do nothing?</summary>

You do not know. It was not shown, and the smallest effect you could usually have seen was $2.8\,\sigma\sqrt{2/3}$, 0.046 with a spread of 0.02.
</details>

<details>
<summary>Why does a ladder give RoPE a different gain if SwiGLU comes first?</summary>

The two changes interact. Each rung reports what its change earns on top of what is already there.
</details>

<details>
<summary>When does pairing seeds help?</summary>

When the two runs of a pair share much of their luck, such as the same data order. If most of the spread comes from starting weights that differ, it gains little.
</details>

## Summary

- Hold equal the tokens, parameters, FLOPs per token, tuning effort, evaluation tokens and code path, and write on the card how.
- One-sided tuning with the best of $k$ tries gives a head start by luck: $0.564\sigma$ for two tries, $1.163\sigma$ for five.
- The smallest effect seen most of the time is $2.8\,\sigma\sqrt{2/n}$: 0.046 for three seeds at $\sigma = 0.02$, and 0.01 needs 63 seeds per side. "Not shown" is not "no effect".
- A ladder reports what each change earns on top of the ones before it; a grid or leave-one-out answers other questions.
- Six rungs at 1 in 20 give a false gain with chance 0.265. A null result is worth a page that says what could have been seen.

**Next: [6.15 Fast Attention](15-fast-attention.md).** You can now tell a real gain from a lucky seed. The first changes we test are about speed, starting with the attention matrix that grows with the square of the context.

## Further reading

- Dodge and others, [*Show Your Work: Improved Reporting of Experimental Results*](https://arxiv.org/abs/1909.03004) (2019). Expected validation score as a function of the number of tuning tries: section 3, done carefully. Opened 25 December 2026.
- Bouthillier and others, [*Accounting for Variance in Machine Learning Benchmarks*](https://arxiv.org/abs/2103.03098) (2021). How much data sampling, starting weights and tuning each move a result. Opened 25 December 2026.
- Godbole and others, [*Deep Learning Tuning Playbook*](https://github.com/google-research/tuning_playbook). Its "scientific" and "nuisance" settings are the honest way to tune both sides of a comparison. Opened 25 December 2026.
