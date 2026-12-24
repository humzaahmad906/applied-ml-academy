# 6.25 From Base Model to Assistant: the Theory

Ask a base model "What is the capital of France?" and it may answer with three more quiz questions. It was trained to continue web pages, and there one quiz question often follows another.

**Post-training** is everything we do after that to get an assistant. One formula sits under most of it: earn reward, but pay for every step away from the model you started with. We will find its exact best answer, see why nobody can use it directly, and work out when the idea turns against you.

By the end you will be able to:

- say what training on good answers can and cannot teach
- derive the best policy under a price on distance, and prove that it is the best
- explain what PPO adds for a language model, and why it needs four models
- show on paper how more reward can mean worse answers

**You need:** cross-entropy as the training loss ([6.4](../beginner/04-neural-next-token.md)), and from other courses lesson 2.22 (Entropy, cross-entropy and KL) and lesson 5.30 (Policy gradients derived). If you have not done lesson 5.30, section 3 of [lesson 7.36](../../07-llm-applications/advanced/36-grpo.md) derives the same gradient in one page. **Time:** about 2 hours.

The code is in [`code/kl_objective_lab.py`](../code/kl_objective_lab.py). No GPU is needed.

## 1. First try: show it good answers

The simplest method is **supervised fine-tuning**, or **SFT**: collect questions with good answers, and keep training with the same next-token loss, counted only on the tokens of the answers. Lesson [7.30](../../07-llm-applications/advanced/30-training-data.md) covers the templates and the masking.

The [LIMA paper](https://arxiv.org/abs/2305.11206) tuned a 65-billion-parameter model on only 1,000 carefully chosen examples. The authors conclude that almost all knowledge comes from pretraining, and that a little tuning teaches the model to use it.

So where does it stop? Look at what the loss measures. Let $p(y \mid x)$ be how the writers of the examples answer question $x$, and $\pi(y \mid x)$ the chance that our model writes answer $y$. The average loss is a cross-entropy, so by lesson 2.22 it splits in two:

$$
\mathbb{E}_{y \sim p}\left[-\ln \pi(y \mid x)\right] = H(p) + \text{KL}(p \,\|\, \pi)
$$

The model is pulled towards *copying the writers*. Three limits follow:

1. **No "worse than".** The loss says that this answer is good. It never shows an answer that is almost right and says "not this one".
2. **No better than the writers.** At the lowest loss, $\pi = p$. If the writers are wordy, so is the model.
3. **Writing is harder than judging.** Most people can say which of two poems is better. Few can write the better one. The next step uses judging.

## 2. Turn choices into a score

Show a person two answers to the same question, and ask which is better. We want to give each answer one number $r(x, y)$, its **reward**. The Bradley-Terry model from lesson [7.34](../../07-llm-applications/advanced/34-dpo.md) connects it to the choice:

$$
P(y_w \text{ beats } y_l) = \sigma(r_w - r_l)
\qquad
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

A **reward model** is usually a language model with its last layer replaced. Instead of 4,096 scores for the next token it gives one number, read at the last token of the answer. We train it with maximum likelihood:

$$
\mathcal{L} = -\ln \sigma(r_w - r_l)
$$

The derivative with respect to $r_w$ is $-(1 - \sigma(r_w - r_l))$, and for $r_l$ it is the same with a plus sign. So each pair pushes the winner up and the loser down, by one minus the chance that the model already gave to the real choice. With a gap of 0 the push is 0.5. With a gap of 2 the model gives 0.881 already, and the push is only 0.119.

### What the number hides

**It has no zero.** Add 5 to every answer to one question, and all the differences stay the same. A reward of 3.2 means nothing alone. Nor can you compare rewards between two questions.

**It has a noise ceiling.** In the [InstructGPT paper](https://arxiv.org/abs/2203.02155), training labelers agreed with each other 72.6% of the time. If people split 73 to 27 on a pair, the right gap is only $\ln(0.73/0.27) = 0.99$.

**It cannot hold a circle.** Suppose people prefer A to B, B to C, and C to A, each time by two to one. No three numbers do that. The three pairs are symmetric, so the best fit makes all three rewards equal and predicts 50% everywhere.

**It averages people.** Suppose 60% of people like short answers and 40% like long ones. The fitted gap is $\ln(0.6/0.4) = 0.405$. The minority is still visible in that number. The next section can make it vanish.

## 3. The objective

Why not simply pick the model that earns the most reward? Because it would write, every time, the one answer that scores highest. Somewhere among all possible texts is a strange one that the reward model scores highly by mistake. Pure maximising goes and finds it.

So we charge for distance. Keep a frozen copy of the SFT model, the **reference** $\pi_{\text{ref}}$. The model that learns is called the **policy**, $\pi$. For each question we maximise

$$
J(\pi) = \underbrace{\sum_y \pi(y)\, r(y)}_{\text{average reward}} - \beta \underbrace{\sum_y \pi(y) \ln \frac{\pi(y)}{\pi_{\text{ref}}(y)}}_{\text{KL}(\pi \,\|\, \pi_{\text{ref}})}
$$

$\beta$ is the price of one nat of distance. (From here on I leave out $x$.)

![The policy writes an answer, a frozen reward model and a frozen reference judge it, and the combined score updates the policy](../images/reward-loop.svg)

### The best policy, with a proof

Lesson 7.34 finds the maximum by setting a derivative to zero. Here is a route without calculus that tells us more. Define

$$
\pi^*(y) = \frac{\pi_{\text{ref}}(y)\, e^{r(y)/\beta}}{Z}
\qquad
Z = \sum_y \pi_{\text{ref}}(y)\, e^{r(y)/\beta}
$$

$Z$ only makes the chances add up to 1. Take the logarithm of $\pi^*$ and solve for the reward:

$$
r(y) = \beta \ln \frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta \ln Z
$$

Put this into $J$, for *any* policy $\pi$, not only the best one:

$$
\begin{aligned}
J(\pi) &= \sum_y \pi(y) \left[ \beta \ln \frac{\pi^*(y)}{\pi_{\text{ref}}(y)} + \beta \ln Z - \beta \ln \frac{\pi(y)}{\pi_{\text{ref}}(y)} \right] \\
&= \beta \ln Z - \beta \sum_y \pi(y) \ln \frac{\pi(y)}{\pi^*(y)} \\
&= \beta \ln Z - \beta\, \text{KL}(\pi \,\|\, \pi^*)
\end{aligned}
$$

The reference cancelled. The first part of the last line does not depend on $\pi$. The second is never positive, because a KL is never negative, and it is zero only when $\pi = \pi^*$. So:

- $\pi^*$ is the best policy, and the only one.
- The best possible value is $\beta \ln Z$.
- A policy that is not there yet misses the top by exactly $\beta\, \text{KL}(\pi \,\|\, \pi^*)$.

### Work it out by hand

Three possible answers, with reference chances 0.5, 0.3, 0.2 and rewards 0, 1, 2. Take $\beta = 1$:

| Answer | $\pi_{\text{ref}}$ | $r$ | $\pi_{\text{ref}}\, e^{r}$ | Divided by $Z$ |
|---|---|---|---|---|
| 1 | 0.5 | 0 | 0.500 | 0.179 |
| 2 | 0.3 | 1 | 0.815 | 0.292 |
| 3 | 0.2 | 2 | 1.478 | 0.529 |

The sum is $Z = 2.793$. The average reward is $0.292 + 2 \times 0.529 = 1.350$. The three parts of the distance, $\pi \ln(\pi / \pi_{\text{ref}})$, are $-0.184$, $-0.008$ and $0.515$, together 0.323. So $J = 1.350 - 0.323 = 1.027$. The formula promised $\ln Z = \ln 2.793 = 1.027$. They agree.

Try to beat it. Always giving answer 3 earns 2, but its distance is $\ln(1/0.2) = 1.609$, so $J = 0.391$. Staying at the reference earns 0.7.

### What beta does

| $\beta$ | Best policy | Average reward | KL |
|---|---|---|---|
| very large | 0.500, 0.300, 0.200 | 0.700 | 0 |
| 2 | 0.325, 0.322, 0.353 | 1.028 | 0.084 |
| 1 | 0.179, 0.292, 0.529 | 1.350 | 0.323 |
| 0.5 | 0.037, 0.163, 0.801 | 1.764 | 0.915 |
| close to 0 | 0, 0, 1 | 2 | 1.609 |

- **Only $r/\beta$ matters.** Double all rewards and double $\beta$, and nothing changes. So a $\beta$ from a paper means little without the scale of its rewards.
- **A chance of zero stays zero.** The best policy *multiplies* the reference. If the reference never writes a correct proof, no reward produces one.
- **Small preferences grow.** Go back to the 60 to 40 split, with a gap of 0.405. Start from equal chances and take $\beta = 0.1$. The odds become $e^{4.05} = 57.7$ to 1, so short answers now come 98.3% of the time.

## 4. From the formula to a trained model

Why not just use the best policy? Because $Z$ is a sum over all possible answers. With a vocabulary of 4,096 there are already $4096^2$, almost 17 million, answers of two tokens.

So we climb instead, with sampled answers. The slope of $J$ is

$$
\nabla J = \sum_y \nabla \pi(y) \left[ r(y) - \beta \ln \frac{\pi(y)}{\pi_{\text{ref}}(y)} \right] - \beta \sum_y \pi(y)\, \nabla \ln \pi(y)
$$

The last sum is $\sum_y \nabla \pi(y) = \nabla 1 = 0$. In the first one use $\nabla \pi = \pi\, \nabla \ln \pi$, as in lesson 5.30:

$$
\nabla J = \mathbb{E}_{y \sim \pi}\left[ s(y)\, \nabla \ln \pi(y) \right]
\qquad
s(y) = r(y) - \beta \ln \frac{\pi(y)}{\pi_{\text{ref}}(y)}
$$

This is the ordinary policy gradient with one change: the reward $r$ became the score $s$. Subtract the average of $s$ as a baseline, and you have the **advantage** of an answer.

**Why it stops.** At the best policy, the formula for $r$ from section 3 gives $s(y) = \beta \ln Z$ for *every* answer. Check two of them: $0 - \ln(0.179/0.5) = 1.027$, and $2 - \ln(0.529/0.2) = 1.027$. When all scores are equal, every advantage is zero and nobody is pushed. Answer 3 is still the best answer, but it has become exactly as expensive as it is good.

### What changes for a language model

An answer is many tokens. Its probability is a product, so the distance is a sum, and each token pays its own part:

$$
\ln \frac{\pi(y)}{\pi_{\text{ref}}(y)} = \sum_t \ln \frac{\pi(y_t \mid y_{<t})}{\pi_{\text{ref}}(y_t \mid y_{<t})}
$$

The reward arrives only at the end. Which of 300 tokens earned it? **PPO**, which lesson 5.31 (Actor-critic and PPO) builds in full, brings two tools:

- A **value model** predicts, at every token, the score we should expect from here. A token's advantage is how much the prediction changed after it.
- **Clipping** lets us reuse a batch of answers for several updates, and stops rewarding a token once its probability has moved by more than, say, 20% in one round. This limits the step from the *last* policy. $\beta$ limits the distance from the *first* one.

So the classic recipe, **RLHF** (reinforcement learning from human feedback), needs four models: policy, reference, reward model and value model. Take 7 billion parameters each. The two that learn need 16 bytes per parameter with Adam in 32-bit numbers ([6.9](../beginner/09-flops-and-memory.md)), so 112 GB each. The two frozen ones need 2 bytes in bf16, so 14 GB each. That is 252 GB before a single activation.

In the InstructGPT paper, people preferred the answers of its 1.3-billion-parameter model to those of the 175-billion-parameter GPT-3.

### Ways around the heavy part

| Method | What it drops | What you pay |
|---|---|---|
| DPO ([7.34](../../07-llm-applications/advanced/34-dpo.md)) | The reward model, the value model and the sampling. It solves section 3 for $r$ and trains on pairs | It learns from fixed pairs, not from what your model writes today |
| GRPO ([7.36](../../07-llm-applications/advanced/36-grpo.md)) | The value model. The average of a group of answers is the baseline | Many answers per question. All tokens share one advantage |
| A check in code ([6.41](../advanced/41-reasoning-models.md)) | The reward model and the people | Only works where code can judge |

**How to choose.** If you can write the good answer, use SFT. If people can only choose, collect pairs and use DPO first. If code can judge, use a check. Train a separate reward model when you must score *new* answers many times.

## 5. Check the maths with code

The closed form is four lines. We work with logarithms, because $e^{r/\beta}$ overflows quickly when $\beta$ is small:

```python
def best_policy(ref, reward, beta):
    scores = ref.log() + reward / beta
    return scores.softmax(0), beta * scores.logsumexp(0)
```

The softmax divides by $Z$, and `logsumexp` is $\ln Z$. Now a climb that knows nothing about the closed form, only samples and scores:

```python
logp = logits.log_softmax(0)
y = torch.multinomial(logp.detach().exp(), batch, replacement=True, generator=generator)
with torch.no_grad():
    score = reward[y] - beta * (logp[y] - ref.log()[y])
    advantage = score - score.mean()
grad, = torch.autograd.grad((advantage * logp[y]).mean(), logits)
```

The score sits under `no_grad`. In the derivation the bracket is only a weight on $\nabla \ln \pi$. The slope of its own $\ln \pi$ is the sum that came out as zero.

> Run it yourself: `python code/kl_objective_lab.py maths`

Look at three things:

1. Do the three methods agree? If only the sampled climb is a little off, it needs more steps. If the exact one is off, a formula is wrong.
2. Is "missing height" equal to "$\beta$ x KL to the best", as section 3 says?
3. In the last two lines, how much variety is left without a price?

## 6. When more reward means worse answers

So far the reward was the truth. A learned reward is only a stand-in, and it fails when pushed hard enough. This is **Goodhart's law**, and with learned rewards it is called **overoptimisation**.

Take a small world. Each answer has one trait $x$, say how much detail it gives. In the reference, $x$ follows a normal curve with mean 0 and spread 1. The true quality is

$$
g(x) = x - \tfrac14 x^2
$$

More detail helps at first, is best at $x = 2$, and hurts after that. The reward model has seen pairs from the reference only. There, more detail nearly always won, so it learned $r(x) = x$.

**The best policy.** Multiply the normal curve by $e^{x/\beta}$ and complete the square:

$$
e^{-x^2/2}\, e^{x/\beta} = e^{-(x - 1/\beta)^2/2} \times \text{a constant}
$$

It is the same curve, moved to the mean $m = 1/\beta$. The reward model reports an average of $m$. The distance between the two curves is $m^2/2$. And since the average of $x^2$ is $m^2 + 1$, the true quality is $m - (m^2 + 1)/4$:

| $\beta$ | Mean $m$ | KL | The reward model says | True quality |
|---|---|---|---|---|
| very large | 0 | 0 | 0 | -0.25 |
| 1 | 1 | 0.5 | 1 | 0.50 |
| 0.5 | 2 | 2 | 2 | **0.75** |
| 0.25 | 4 | 8 | 4 | -0.25 |

The reported reward climbs on every row. The truth climbs, turns, and falls back to where we started.

Write $d = \sqrt{\text{KL}}$, so $m = \sqrt2\, d$. The true gain over the start is $m - m^2/4 = d\,(\sqrt2 - \tfrac12 d)$. Compare that with [Gao et al.](https://arxiv.org/abs/2210.10760), who measured this with real reward models and a larger "gold" model in the place of people. When they took the best of $n$ samples, the gold score followed $d\,(\alpha - \beta' d)$, with two fitted numbers. (Their $\beta'$ is not our price.) Our toy has the same shape. That does not prove the same cause. It shows that a reward which is right near home and wrong far away is enough.

**Does a KL price prevent it?** Less than you may have read. $\beta$ decides how far along the curve you go. It does not lift the curve. Gao et al. report the same for PPO in their setting: the KL penalty gave no measurable improvement in the gold score at a given distance, and acted much like stopping early. They add that this may depend on settings.

### The experiment

The `sweep` command makes the world bigger. An answer has 10 traits, each good or bad in its own measure, and too much of any trait hurts. A simulated person, noisy like a real one, compares pairs from the reference. We fit a reward model on 30, 300 or 3,000 pairs, and move the policy along the direction that this model likes. We repeat this in 200 worlds and print the average and the middle 95%.

> Run it yourself: `python code/kl_objective_lab.py sweep`

- **Compare the two columns at large KL.** The reward model's column can only rise. Find the distance where the true column turns.
- **Compare the peaks for 30 and 3,000 pairs.** If the fitted direction has cosine $c$ with the true one, moving by $m$ gains $cm - m^2/4$. The top is at $m = 2c$ and has height $c^2$. A cosine of 0.7 allows only 49% of the possible gain, whatever $\beta$ you choose.
- **If 300 and 3,000 pairs look alike**, more pairs of this kind will not help. They all come from the reference, so none shows what happens far away. Collect new pairs from the *current* policy and fit the reward again.

### How to notice it in a real run

The reward chart cannot show it. Keep these next to it:

- a small set of fresh human choices between the new model and the reference
- KL from the reference, and average length. Both rising while human choices stay flat is the usual pattern
- the twenty answers with the highest reward, read by you

[Stiennon et al.](https://arxiv.org/abs/2009.01325) did the first of these for summaries. Light optimisation helped. Under heavy optimisation the reward model became *anti*-correlated with what people preferred.

## 7. Can a model do the judging?

Human choices are slow and expensive. **RLAIF** (reinforcement learning from AI feedback) asks a language model instead. In [Constitutional AI](https://arxiv.org/abs/2212.08073), people write only a list of principles. First, the model criticises and rewrites its own answers, and is trained with SFT on the rewrites. Then a model chooses the better of two answers, and these choices train the reward model for reinforcement learning.

In section 3, only the source of $r$ has changed. A [later comparison](https://arxiv.org/abs/2309.00267) on summaries and dialogue found results comparable to human feedback. It even helped when the judge was the same model as the starting policy.

The risk follows from the same formula. A judge that slightly prefers long answers gives every pair the same small lean, and the exponential makes it large. So test the judge against people first. Lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) shows how.

## 8. The real tool

[TRL](https://huggingface.co/docs/trl/reward_trainer) trains a reward model from pairs (documentation of version 1.20.0, checked on 23 December 2026):

```python
from datasets import load_dataset
from trl import RewardTrainer

trainer = RewardTrainer(
    model="Qwen/Qwen3-0.6B",
    train_dataset=load_dataset("trl-lib/ultrafeedback_binarized", split="train"),
)
trainer.train()
```

It puts one output on top of the model for you. The [list of trainers](https://huggingface.co/docs/trl/index) has GRPO and DPO, but no PPO.

## 9. After the release: learning new things

Your assistant is live. Then a law changes, a product gets a new name, and users ask about both. The weights still hold the world as it was on the last day of the training data. Chatting does not change them. Can we just keep training on what is new? This is called **continual learning**, and the simple way fails.

**By hand.** Two weights start at $(0, 0)$, where the old skill is perfect. Its loss is $10 w_1^2 + 0.1 w_2^2$, so it depends strongly on $w_1$ and hardly on $w_2$. The new task has the loss $(w_1 + w_2 - 1)^2$. Any point with $w_1 + w_2 = 1$ solves it.

- **Train on the new task only.** The slope is the same for both weights, so they move together and stop at $(0.5,\ 0.5)$. The old loss is now $10 \times 0.25 + 0.1 \times 0.25 = 2.525$.
- **Look for the point that hurts least.** Among the solutions, the old loss is lowest at $w_1 = 1/101$ and $w_2 = 100/101$. It is 0.099, about 25 times lower, and the new task is solved just as well.

A good solution existed. The new data alone could not point to it. Something must speak for the old skills:

- **Replay:** mix old training examples into every batch. Simple, and the first thing to try.
- **A price on moving weights that matter**, as with $w_1$ here. [Kirkpatrick et al.](https://arxiv.org/abs/1612.00796) estimate how important each weight was for the old task.
- **New weights for the new task**, such as a LoRA adapter (lesson [7.31](../../07-llm-applications/advanced/31-lora.md)). Switch it off, and the old model is back.

**New facts are a special case.** [Gekhman et al.](https://arxiv.org/abs/2405.05904) fine-tuned a model on facts it did not know. It learned them slowly, and once it had, it made up more answers to other questions. So first ask where the new thing should live:

| What is new | Where to put it |
|---|---|
| Facts that change, or need a source | Outside the weights: search at question time (lesson [7.6](../../07-llm-applications/beginner/06-keyword-search-bm25.md) onwards) |
| Something about one user | A memory store (lesson [8.12](../../08-ai-agents-security/intermediate/12-memory.md)) |
| A format, a tone, a task | A small fine-tune or an adapter |
| A new language or field | More pretraining on it, with old text mixed in, then post-training again |

**Do not train live on what users do.** Thumbs and clicks are one more learned reward, with all the faults of section 6, and strangers can push them on purpose. Collect them, check them, train a *candidate*, and compare it with the live model.

That comparison needs two numbers after each update: the score on the new task, and the *drop* on a fixed set of old tests. Suppose the new task goes from 40 to 75 and an old one from 80 to 71. The gain of 35 is easy to report. The loss of 9 is the one people forget. Lesson [7.37](../../07-llm-applications/advanced/37-did-it-get-better.md) shows how to test for lost skills.

This is not a solved problem. A [survey from March 2026](https://arxiv.org/abs/2603.12658) reports progress in some settings, but says that adding knowledge smoothly is still a basic open problem.

## 10. Where the theory stops

**1. Old skills can fade.** The price is paid on the prompts you train on, and nowhere else. InstructGPT got worse on some public tests after PPO. A larger KL price did not fully repair it. Mixing some pretraining text into the updates worked better.

**2. The direction of the KL matters.** Ours averages over the *policy's* answers. It hardly notices when the policy stops writing things the reference used to write, so variety can disappear cheaply. Lesson [6.26](26-distillation.md) looks at both directions by hand.

**3. People differ.** Write down who judged, and look at the results for each group separately.

## Exercises

**1. By hand.** Two answers have reference chances 0.8 and 0.2, and rewards 0 and 1. Find the best policy, $Z$, and the best value of $J$ for $\beta = 0.5$. (Answer: the weights are 0.8 and $0.2 \times e^2 = 1.478$, so $Z = 2.278$ and the policy is 0.351 and 0.649. The value is $0.5 \ln 2.278 = 0.412$.)

**2. A stricter truth.** In section 6, let the true quality be $x - \tfrac12 x^2$. Where is the best mean, and for which $\beta$ is the policy as good as the reference again? (Answer: the average is $m - (m^2+1)/2$, with its top at $m = 1$, so $\beta = 1$. It returns to the start when $m = m^2/2$, so $m = 2$ and $\beta = 0.5$.)

**3. Harder.** Change `one_world` so that half of the pairs come from a policy that has already moved by $m = 2$ along the first fitted direction, and fit the reward again on all pairs. Does the peak rise? Use the same total number of pairs, or the comparison is not fair. (No fixed answer. Look at the cosine first. Then ask what kind of reward model could learn the bend. A linear one cannot.)

## Check yourself

<details>
<summary>At the best policy, are all answers equally good?</summary>

No. Their scores are equal: reward minus the price for how far each answer was raised. Better answers have been raised until the extra price eats up the extra reward.
</details>

<details>
<summary>The reward rises steadily for a whole run. Is that good news?</summary>

It is no news. The policy is trained to raise that number, so it rises whether the answers get better or worse. Ask people to compare new answers with the reference, and watch KL and length.
</details>

<details>
<summary>Can a KL price make up for a bad reward model?</summary>

It limits the harm. It does not raise the best quality you can reach. For that you need a better reward, for example new pairs from the current policy.
</details>

## Summary

- SFT copies the people who wrote the answers. Preferences add what copying cannot: "this one is worse".
- A reward model turns choices into numbers whose differences matter. It has no zero, cannot hold circles, and averages people who disagree.
- With a price $\beta$ on distance, the best policy is the reference times $e^{r/\beta}$. Every other policy misses the top by exactly $\beta$ times its KL to that target.
- PPO climbs towards it from samples. DPO and GRPO remove machinery, not the objective.
- Pushed far enough, a learned reward keeps rising while quality falls. Only a better reward raises the peak.
- Training on new data alone damages old skills. Mix in old data, keep changing facts outside the weights, and measure the loss next to the gain.

**Next: [6.26 Distillation](26-distillation.md).** Here a reward drew the target. Next, a bigger model does, at every single token.

## Further reading

- Ouyang et al., [*Training language models to follow instructions with human feedback*](https://arxiv.org/abs/2203.02155) (2022). The InstructGPT paper. Read section 3.5.
- Gao, Schulman and Hilton, [*Scaling Laws for Reward Model Overoptimization*](https://arxiv.org/abs/2210.10760) (2022). The best measurement of section 6.
- Korbak, Perez and Buckley, [*RL with KL penalties is better viewed as Bayesian inference*](https://arxiv.org/abs/2205.11275) (2022). The target of section 3, read as Bayes' rule.
