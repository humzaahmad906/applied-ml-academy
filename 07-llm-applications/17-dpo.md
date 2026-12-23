# 7.17 Preference Tuning: DPO

In lesson 7.13 we trained a model by showing it good answers. Often two answers are both correct, and people still prefer one, because it is clearer, safer or less wordy. You can rarely write down the rule, but people can point at the better one.

**DPO** (direct preference optimization) trains a model on those choices. It has a famous trap: the model learns that people like *long* answers, and starts to pad.

By the end you will be able to:

- check a set of preference pairs for a length habit
- derive the DPO loss from a simple model of how people choose
- say what beta does, and what goes wrong when it is too low
- write the loss yourself and check it against a library
- say which numbers will not warn you when a run goes bad

**You need:** lessons 7.13 (training data) and 7.14 (LoRA), logarithms, and derivatives. **Time:** about 3 hours with the lab.

Every number here comes from [`code/dpo_lab.py`](code/dpo_lab.py), with raw output in [`code/results/dpo_lab.txt`](code/results/dpo_lab.txt). The full training comparison in section 7 needs a GPU and has not been run yet.

```bash
cd code
pip install torch transformers peft trl datasets matplotlib numpy
python dpo_lab.py maths
```

## 1. The problem

Can a model already tell a better answer from a worse one? A language model gives every text a probability. So we could pick the answer the model finds more likely.

We tried it with `Qwen/Qwen2.5-0.5B-Instruct`, a small open model, on 100 pairs of answers where people had chosen the better one:

| Rule | Agrees with people | 95% range |
|---|---|---|
| Pick the answer the model finds likelier | 39% | 30% to 49% |
| Pick the likelier one *per token* | 50% | 40% to 60% |
| Pick the longer answer | 59% | 49% to 68% |

A coin would get 50%, and the model's own probability does *worse*. Every extra token lowers the probability of the whole text, so the likelier answer was also the shorter one in 82% of pairs. Correct for length, and the model has no opinion we can detect.

A rule that cannot read got 59%, and 58.0% on our full test set of 400 pairs. **Any method that learns from these pairs can gain by learning "longer is better".**

Training only on the preferred answers does not fix this directly. It says "write like this", but never "and not like that", because the model never sees the worse answer.

## 2. What a preference pair is

A pair has three parts: the **prompt** $x$, the **chosen** answer $y_w$ that people preferred ($w$ for winner), and the **rejected** answer $y_l$ ($l$ for loser).

We use [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2), a public set of 9,125 pairs judged by paid human annotators, with the strength of each preference (licence CC-BY-4.0). We leave out ties, conversations with several turns, and pairs with an answer above 256 tokens, so that everything fits on a laptop. That leaves 1,233 pairs.

As in lesson 7.5, we ask what makes two examples nearly the same. Here it is the question. We group questions that share at least half of their words and keep one pair from each group, so no test question should have a close copy in the training set. Then 400 pairs are for testing and 640 for training.

Before you train on any preference data, look at the lengths:

| Set | Pairs | Chosen, average tokens | Rejected, average tokens | The longer answer won |
|---|---|---|---|---|
| Training | 640 | 130 | 118 | 56.1% |
| Test | 400 | 131 | 122 | 58.0% |

That is a small lean. Section 6 shows what it can grow into.

## 3. From "A beat B" to a formula

### Step 1. Give every answer a hidden score

Suppose each answer has a hidden score $r(x, y)$, called its **reward**. We only see who won. The **Bradley-Terry model**, from 1952, links the two. The same idea sits behind chess ratings:

$$
P(y_w \text{ beats } y_l) = \frac{e^{r_w}}{e^{r_w} + e^{r_l}}
$$

Divide the top and bottom by $e^{r_w}$:

$$
P(y_w \text{ beats } y_l) = \frac{1}{1 + e^{-(r_w - r_l)}} = \sigma(r_w - r_l)
$$

$\sigma$ is the **sigmoid**, which turns any number into a chance. Equal scores give 0.5. Only the *difference* matters: add 100 to both and nothing changes. Step 3 depends on this.

Classic **RLHF** (reinforcement learning from human feedback) trains a second model to predict $r$, then uses reinforcement learning to earn more of it. DPO finds a shortcut.

### Step 2. Say what we want from the model

Let $\pi(y \mid x)$ be the chance that our model writes answer $y$. Let $\pi_{\text{ref}}$ be the **reference model**: a frozen copy from before training. We want high reward without wandering far from the reference, because the reference can already write good English. So we maximise

$$
\sum_y \pi(y \mid x)\, r(x, y) \;-\; \beta \sum_y \pi(y \mid x) \ln \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

The first sum is the average reward. The second is the **KL divergence**, a measure of how far $\pi$ has moved from $\pi_{\text{ref}}$. It is zero when they are the same. $\beta$ (beta) is the price of moving.

Take the derivative for one answer $y$. The chances must add up to 1, which adds a constant $\lambda$:

$$
r(x, y) - \beta \ln \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \beta + \lambda = 0
$$

Solve for $\pi$. The number $Z(x)$ collects everything that does not depend on $y$, and makes the chances add up to 1:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, e^{\,r(x, y)/\beta}
$$

In words: start from the reference, and multiply each answer by a bonus that grows with its reward.

### Step 3. Turn it around

$Z(x)$ is a sum over every possible answer, so we cannot compute it. Solve for the reward instead:

$$
r(x, y) = \beta \ln \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \ln Z(x)
$$

Take the difference between two answers to the same question. $Z(x)$ is the same for both, so it cancels:

$$
r_w - r_l = \beta \left[ \ln \frac{\pi(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \ln \frac{\pi(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right]
$$

This is the whole trick. The language model, compared with its own past, *is* the reward model.

Call the part in brackets the **margin**, $m$: how much more did the winner go up than the loser?

### Step 4. Make the wins likely

Put it into Bradley-Terry, and take minus the log of the chance of what really happened:

$$
\mathcal{L}_{\text{DPO}} = -\ln \sigma(\beta\, m)
$$

The derivative of $-\ln \sigma(z)$ is $-(1 - \sigma(z))$, so

$$
\frac{\partial \mathcal{L}}{\partial \ln \pi(y_w)} = -\beta\,(1 - \sigma(\beta m))
\qquad
\frac{\partial \mathcal{L}}{\partial \ln \pi(y_l)} = +\beta\,(1 - \sigma(\beta m))
$$

Training moves against the gradient, so the winner is pushed up and the loser down, with equal strength. When $\beta m$ is large, the pair is settled and the push fades to nothing.

### One pair by hand

The log-probability of an answer is the sum over its tokens, a negative number like -40.

| | Reference | Now | Change |
|---|---|---|---|
| Chosen | -44 | -42 | +2 |
| Rejected | -30 | -33 | -3 |

The margin is $2 - (-3) = 5$. With $\beta = 0.1$:

$$
\sigma(0.1 \times 5) = \frac{1}{1 + e^{-0.5}} = 0.622
\qquad
\mathcal{L} = -\ln 0.622 = 0.474
$$

The push is $0.1 \times (1 - 0.622) = 0.038$ on each answer.

The model still finds the rejected answer far more likely, -33 against -42. DPO looks only at what *changed*. Long answers usually have lower log-probabilities, because they add up more tokens. Comparing with the reference takes that away, which solves the problem from section 1.

## 4. What beta does

Take three possible answers with reference chances 0.70, 0.25 and 0.05, and rewards 0, 1 and 2. The formula from step 2 gives the best policy for each $\beta$:

| $\beta$ | Chances of the three answers | Average reward | KL |
|---|---|---|---|
| 10 | 0.675, 0.266, 0.059 | 0.38 | 0.00 |
| 1 | 0.400, 0.389, 0.211 | 0.81 | 0.25 |
| 0.5 | 0.133, 0.350, 0.517 | 1.38 | 1.11 |
| 0.1 | 0.000, 0.000, 1.000 | 2.00 | 2.99 |

A large $\beta$ keeps the model at home. A small one lets it bet everything on the highest reward, which is dangerous when the reward is a guess from a few hundred noisy pairs.

Or suppose people prefer A over B 75% of the time. The loss is smallest when $\sigma(\beta m) = 0.75$, so $m = \ln 3 / \beta$:

| $\beta$ | Margin the loss is aiming for |
|---|---|
| 1 | 1.1 |
| 0.1 | 11.0 |
| 0.01 | 109.9 |

A margin of 110 means a change by a factor of $e^{110}$. No sensible edit of the model does that. In real data each pair is usually judged once, so the data says "100%" and the loss always wants more. A small $\beta$ makes that hunger bigger.

## 5. Build it

```python
def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    margin = (chosen - ref_chosen) - (rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()
```

`logsigmoid` is safer than `log(sigmoid(...))`, which turns into minus infinity when the margin is very negative.

The rest is getting the four log-probabilities right. The centre of `answer_logps`, without the padding that saves memory:

```python
hidden = inner.model(input_ids=ids, attention_mask=seen).last_hidden_state[:, :-1]
target, use = ids[:, 1:], scored[:, 1:]          # position t predicts token t + 1
where = use.flatten().nonzero()[:, 0]            # only where an answer token comes next
logits = inner.lm_head(hidden.flatten(0, 1)[where])
picked = -F.cross_entropy(logits, target.flatten()[where], reduction="none")
```

- **Only answer tokens count.** The prompt is the same on both sides. This is the masking from lesson 7.13.
- **The end token counts too.** Leave it out and the model gets no signal about when to stop, which would spoil a lesson about length.
- **We sum, we do not average.** The derivation needs the chance of the whole answer, a sum of logs.

We train a LoRA adapter (lesson 7.14). This gives us the reference for free: switch the adapter off and you have the old model again. It never changes, so we compute its log-probabilities once, before training.

**Check it.** We compared the gradient formula with small nudges on 50 random pairs. The largest gap was 3.8e-10. Then we gave 4 real pairs and the same adapter to TRL, filled with small random weights, because a fresh adapter gives margins of zero. Our loss was 0.711587 and TRL's was 0.711582. That is rounding.

### The real tool

At work you would use [TRL](https://huggingface.co/docs/trl/dpo_trainer) (we used version 1.20.0, documentation checked on 23 December 2026):

```python
from peft import LoraConfig
from trl import DPOConfig, DPOTrainer

trainer = DPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    train_dataset=pairs,                         # columns: prompt, chosen, rejected
    args=DPOConfig(output_dir="out", beta=0.1, learning_rate=1e-5, num_train_epochs=1),
    peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear"),
)
trainer.train()
```

Its default $\beta$ is 0.1. Its default learning rate is 1e-6, for training the whole model, and the documentation suggests about 1e-5 for adapters. Watch `rewards/margins` (our margin times $\beta$) and `rewards/accuracies` (how often the winner went up more). Neither shows length, so log it yourself.

## 6. What beta and length do, in a world where we know the truth

With real answers we never know the true quality. So we first test DPO in a small made-up world where we do. **This is a simulation, not a language model.**

- There is one question with 1,000 possible answers. The reference model gives each one a probability.
- Every answer has a true quality, a length, and 20 traits the model can see. Length is one of them. Part of the quality is hidden from the model, as in real life.
- Raters mostly pick the better answer, but lean a little towards longer ones. We draw 640 pairs. The longer answer wins 56.0% of them, almost as in our real training pairs.
- The policy raises or lowers each answer's reference probability according to its traits. We train it with the DPO loss until it stops moving.

Each cell shows the average over 50 worlds, and the middle 95% of them:

| $\beta$ | True quality | Average length | KL | Agrees with raters | Chance of the top answer |
|---|---|---|---|---|---|
| Before training | 0.01 | 149 | 0.00 | | 1.7% |
| 10 | 0.06 (-0.03 to 0.16) | 151 (144 to 161) | 0.00 | 67.2% | 1.8% |
| 1 | 0.60 (0.40 to 0.75) | 171 (159 to 196) | 0.35 | 67.2% | 3.4% |
| 0.3 | 1.80 (1.12 to 2.87) | 220 (168 to 367) | 3.19 | 67.2% | 28.9% |
| 0.1 | 2.34 (1.06 to 3.39) | 249 (131 to 547) | 6.08 | 67.2% | 70.5% |
| 0.03 | 2.39 (0.91 to 3.72) | 260 (119 to 655) | 6.89 | 67.2% | 89.9% |

![True quality and average answer length against beta, for pairs as collected and for length-balanced pairs](images/17-dpo-beta.svg)

**Lower beta helps, and then it stops helping.** At $\beta = 10$ the model has hardly moved. From 0.3 to 0.1, quality rises by 0.54 (range +0.43 to +0.66). From 0.1 to 0.03 it rises by 0.05, and the range is -0.01 to +0.12, so we cannot say it rose at all.

**What you pay keeps growing.** At $\beta = 0.03$ one answer out of 1,000 gets 89.9% of the probability on average. The model has almost become one fixed reply. This is called **collapse**. The spread grows too: the worlds now run from 0.91 to 3.72. Bet everything on one answer, and the result depends on luck.

We expected quality to fall at the lowest $\beta$. On average it did not, because all 1,000 answers here are proper. A real language model can also write broken text, and only the reference holds it back. So this is no proof that a low $\beta$ is safe.

**The usual score cannot notice any of this here.** Agreement with raters on new pairs is 67.2% in every row, and the maths of the simulation guarantees that. We train until the loss is at its minimum, and there only $\beta$ times the margin matters. So halving $\beta$ doubles every margin, and never changes which answer of a pair comes out ahead. **The equal scores are not evidence about real models**, where training stops early and agreement can change with $\beta$. What carries over is what the score measures: which answer of a pair moved up more, not how far the model went.

### The length habit

The longer answer won only 56% of the time. Yet the average answer grew from 149 tokens to 249 at $\beta = 0.1$. A small lean became a large change, because the policy multiplies probabilities by $e^{r/\beta}$, and a small $\beta$ makes a small $r$ count for a lot.

We also chose 640 pairs so that the longer answer won exactly half the time, and trained again on the same worlds:

| $\beta$ | Length, as collected | Length, balanced | Change in length | Change in true quality |
|---|---|---|---|---|
| 1 | 171 | 159 | -12 (-13 to -11) | -0.001 (-0.009 to +0.007) |
| 0.3 | 220 | 180 | -39 (-47 to -32) | +0.022 (-0.018 to +0.064) |
| 0.1 | 249 | 186 | -63 (-86 to -43) | +0.068 (-0.018 to +0.168) |

Balancing removed much of the extra length, but not all: 186 is still above 149. We measured no clear loss of quality. Counting only *who* won ignores *by how much* the lengths differed. For the real pairs, our code also matches the size of the gap.

But do not balance blindly. Sometimes the longer answer really says more.

## 7. On a real model

The code trains `Qwen2.5-0.5B-Instruct` once over the 640 real pairs with a LoRA adapter, in six runs:

| Run | What it answers |
|---|---|
| `base` | How long are answers before training? |
| `sft` | What if we train on the preferred answers only? |
| `dpo-0.1` | The normal setting |
| `dpo-0.1-balanced` | The same, on pairs matched by length |
| `dpo-1` | $\beta$ high |
| `dpo-0.01` | $\beta$ too low |

> Run it yourself: `cd 07-llm-applications/code && for r in base sft dpo-0.1 dpo-0.1-balanced dpo-1 dpo-0.01; do python dpo_lab.py run $r; done && python dpo_lab.py report`

This has not been run in full. The code was tested on a tiny model with random weights, and training was tried on 32 real pairs. Neither says anything about quality.

The report prints four things:

1. **Agreement on the 400 test pairs**, with a range, split into pairs where the longer answer won and pairs where the shorter one won. If the first is high and the second is low, the model has learned length, not quality.
2. **How much each side moved.** A margin of 5 can mean that the preferred answer went up by 5, or that both went *down* and the rejected one fell further. The [TRL documentation](https://huggingface.co/docs/trl/dpo_trainer) says that in practice the margin typically widens by making the rejected answer less likely, rather than by making the preferred one more likely. It does not say what usually happens to the preferred answer, so look at both numbers.
3. **Length of sampled answers**, compared with the base model on the same 150 questions.
4. **KL from the reference**, measured on the model's own answers, with the share of answers that hit the length limit and the share of repeated text. A $\beta$ that is too low should show up here.

## 8. Where DPO breaks

**1. The pairs teach something you did not intend.** Before training, find the dumbest rule that predicts the winner, and see how far it gets. Ours got 58.0%.

**2. Beta too low.** The model drifts far from the reference and its answers become alike, while the loss looks excellent. Read real samples during training.

**3. The pairs come from other models.** The answers in HelpSteer2 are not from our small model. DPO may push up answers it would never write, and push down mistakes it would never make. Pairs sampled from your own model aim at what it really does.

**4. DPO is the wrong tool.** If the model lacks a fact, use search. If it cannot follow the format, train on good answers first. If code can check the answer, the next lesson fits better.

## Exercises

**1. By hand.** The chosen answer goes from -50 to -47, and the rejected one from -20 to -18. Find the margin, the chance and the loss for $\beta = 0.1$. (Answer: the margin is $3 - 2 = 1$, the chance is $\sigma(0.1) = 0.525$, and the loss is 0.644. Both answers went up, and DPO still counts it as a small win.)

**2. The first step.** What is the loss before any training, for any pair and any $\beta$? (Answer: the model equals the reference, so the margin is 0, $\sigma(0) = 0.5$ and the loss is $\ln 2 = 0.693$. If your first logged loss is far from this, suspect the reference or the masking.)

**3. Best policy.** Two answers each have a reference chance of 0.5, with rewards 0 and 1. Find the best policy for $\beta = 1$ and for $\beta = 0.5$. (Answer: multiply by $e^{r/\beta}$ and rescale. For $\beta = 1$: 0.269 and 0.731. For $\beta = 0.5$: 0.119 and 0.881.)

**4. A stronger lean.** In `toy_world`, change the raters' lean from 0.3 to 1.0. What happens to length and true quality at $\beta = 0.1$? Does balancing still help? Guess first. (No fixed answer. Report the range over the 50 worlds, not only the average.)

**5. Harder.** Find a second dumb rule that predicts the winner in the real pairs, such as "has a bulleted list" or "starts by repeating the question". Pick it on the training pairs, and report its test score with a `wilson` range from lesson 7.3.

## Check yourself

<details>
<summary>Why does DPO not need a separate reward model?</summary>

For the best policy, the reward difference between two answers equals beta times the margin. So the model and its reference already give it. Z, which nobody can compute, cancels.
</details>

<details>
<summary>What does a lower beta do?</summary>

It makes moving away from the reference cheaper. The model chases the preferences harder, wrong ones included, and its answers become less varied.
</details>

<details>
<summary>Agreement on new pairs is the same for two models. Are they equally good?</summary>

You cannot tell. Agreement checks only which side moved up more. One model may have hardly changed while the other has collapsed. Compare length, KL and real samples too.
</details>

<details>
<summary>The DPO loss is falling, and users say the answers got wordy. What do you check?</summary>

How often the longer answer won in your training pairs, and agreement on the test pairs where the shorter one won. If that second number is low, balance the pairs by length and train again.
</details>

## Summary

- DPO comes from two ideas: people choose by a hidden score (Bradley-Terry), and the best policy is the reference multiplied by $e^{r/\beta}$.
- Beta is the price of leaving the reference. In our simulation, going from 0.1 to 0.03 gave no gain we could measure, and moved the model closer to a single reply.
- A 56% lean towards longer answers grew into 100 extra tokens per answer in the simulation. Balancing the pairs removed much of it.
- Agreement with raters stayed at 67.2% for every beta, but the maths of the simulation guarantees that. It is not evidence about real models. Track length and distance from the reference too.

**Next: [7.17b Beyond DPO](17b-beyond-dpo.md)**, then [7.18 Checkable rewards: GRPO](18-grpo.md). Sometimes code can say whether an answer is right. We train on that, and see how to cheat a badly written check.

## Further reading

- Rafailov et al., [*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290) (2023). The original paper.
- Singhal et al., [*A Long Way to Go: Investigating Length Correlations in RLHF*](https://arxiv.org/abs/2310.03716) (2023). How much of the gain from preference training is just length.
- Park et al., [*Disentangling Length from Quality in Direct Preference Optimization*](https://arxiv.org/abs/2403.19159) (2024). The same trap in DPO, with a fix inside the loss.
- [TRL documentation for DPO](https://huggingface.co/docs/trl/dpo_trainer). All settings, other losses and logged numbers.
