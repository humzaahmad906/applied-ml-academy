# 7.17 Preference Tuning: DPO

In lesson 7.13 we trained a model by showing it good answers. That works when there is one right way to answer. Often there is not. Two answers can both be correct, and people still prefer one, because it is clearer, safer or less wordy. You can rarely write down the rule. But show people two answers, and they can point at the better one.

**DPO** (direct preference optimization) trains a model on those choices. We will derive its formula step by step, and look hard at its best-known trap: the model learns that people like *long* answers, and starts to pad.

By the end you will be able to:

- explain what a preference pair is, and check a set of them for a length habit
- derive the DPO loss from a simple model of how people choose
- say what beta does, and what goes wrong when it is too low
- write the loss yourself and check it against a library
- say which numbers will not warn you when a run goes bad

**You need:** lessons 7.13 (training data) and 7.14 (LoRA), logarithms, and derivatives. **Time:** about 3 hours with the lab.

Every number here comes from [`code/dpo_lab.py`](code/dpo_lab.py), and the raw output is in [`code/results/dpo_lab.txt`](code/results/dpo_lab.txt). One part, the full training comparison in section 7, needs a GPU and has not been run yet. It is marked.

```bash
cd code
pip install torch transformers peft trl datasets matplotlib numpy
python dpo_lab.py maths
```

## 1. The problem

Can a model already tell a better answer from a worse one? A language model gives every text a probability. So here is a simple method: given two answers to the same question, pick the one the model finds more likely.

We tried it with `Qwen/Qwen2.5-0.5B-Instruct`, a small open model, on 100 pairs of answers where people had chosen the better one:

| Rule | Agrees with people | 95% range |
|---|---|---|
| Pick the answer the model finds likelier | 39% | 30% to 49% |
| Pick the likelier one *per token* | 50% | 40% to 60% |
| Pick the longer answer | 59% | 49% to 68% |

A coin would get 50%. The model's own probability does *worse* than a coin. The reason is dull: every extra token lowers the probability of the whole text, so the likelier answer was also the shorter one in 82% of pairs. Correct for length, and the model has no opinion we can detect.

Now look at the last row. A rule that cannot read got 59%. On our full test set of 400 pairs it gets 58.0%. **Any method that learns from these pairs can score points by learning "longer is better".**

Training only on the preferred answers does not fix this directly. It says "write like this". It never says "and not like that", because the model never sees the worse answer next to the better one.

## 2. What a preference pair is

A pair has three parts:

- the **prompt** $x$: a question from a user
- the **chosen** answer $y_w$, the one people preferred ($w$ for winner)
- the **rejected** answer $y_l$ ($l$ for loser)

We use [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2), a public set of 9,125 pairs judged by paid human annotators (licence CC-BY-4.0). Each pair also says how strong the preference was. We leave out ties, conversations with several turns, and pairs with an answer above 256 tokens, so that everything fits on a laptop. That leaves 1,233 pairs.

As lesson 7.5 taught us, we ask what makes two examples nearly the same. Here it is the question. We put questions that share at least half of their words into one group and keep one pair from each group. Then 400 pairs are for testing and 640 for training. So no test question should have a close copy in the training set.

Look at the lengths before you train on any preference data:

| Set | Pairs | Chosen, average tokens | Rejected, average tokens | The longer answer won |
|---|---|---|---|---|
| Training | 640 | 130 | 118 | 56.1% |
| Test | 400 | 131 | 122 | 58.0% |

People preferred the longer answer a little more often than not. That is a small lean. Section 6 shows what it can grow into.

## 3. From "A beat B" to a formula

We want to turn a list of wins and losses into something we can train on. We do it in four steps.

### Step 1. Give every answer a hidden score

Suppose each answer has a score $r(x, y)$, called its **reward**. We never see it. We only see who won. The **Bradley-Terry model**, from 1952, links the two. The same idea sits behind chess ratings:

$$
P(y_w \text{ beats } y_l) = \frac{e^{r_w}}{e^{r_w} + e^{r_l}}
$$

Here $r_w$ and $r_l$ are the scores of the two answers. Divide the top and bottom by $e^{r_w}$:

$$
P(y_w \text{ beats } y_l) = \frac{1}{1 + e^{-(r_w - r_l)}} = \sigma(r_w - r_l)
$$

$\sigma$ is the **sigmoid**, which turns any number into a chance between 0 and 1. Equal scores give 0.5. Only the *difference* between the scores matters. Add 100 to both and nothing changes. Step 3 depends on this.

Classic **RLHF** (reinforcement learning from human feedback) trains a second model to predict $r$, then uses reinforcement learning to earn more of it. DPO finds a shortcut.

### Step 2. Say what we want from the model

Let $\pi(y \mid x)$ be the chance that our model writes answer $y$. Let $\pi_{\text{ref}}$ be the **reference model**: a frozen copy of the model from before training. We want high reward, but we do not want to wander far from the reference, because the reference can already write good English. So we maximise

$$
\sum_y \pi(y \mid x)\, r(x, y) \;-\; \beta \sum_y \pi(y \mid x) \ln \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}
$$

The first part is the average reward. The second sum is the **KL divergence**, a measure of how far $\pi$ has moved from $\pi_{\text{ref}}$. It is zero when they are the same. $\beta$ (beta) is the price of moving.

Which $\pi$ is best? Take the derivative for one answer $y$. The chances must add up to 1, which adds a constant $\lambda$ to the equation:

$$
r(x, y) - \beta \ln \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)} - \beta + \lambda = 0
$$

Solve for $\pi$, and collect everything that does not depend on $y$ into one number $Z(x)$:

$$
\pi^*(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x)\, e^{\,r(x, y)/\beta}
$$

In words: start from the reference model, and multiply each answer by a bonus that grows with its reward. $Z(x)$ only makes the chances add up to 1.

### Step 3. Turn it around

We cannot use that formula directly, because $Z(x)$ is a sum over every possible answer. So solve it for the reward instead:

$$
r(x, y) = \beta \ln \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \ln Z(x)
$$

Now take the difference between two answers to the same question. $Z(x)$ is the same for both, so it cancels:

$$
r_w - r_l = \beta \left[ \ln \frac{\pi(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \ln \frac{\pi(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right]
$$

This is the whole trick. We never build a reward model. The language model, compared with its own past, *is* the reward model.

Call the part in brackets the **margin**, $m$. It asks: how much more did the winner go up than the loser?

### Step 4. Make the wins likely

Put it into Bradley-Terry and use the usual loss, minus the log of the chance of what really happened:

$$
\mathcal{L}_{\text{DPO}} = -\ln \sigma(\beta\, m)
$$

The gradient is short. The derivative of $-\ln \sigma(z)$ is $-(1 - \sigma(z))$, so

$$
\frac{\partial \mathcal{L}}{\partial \ln \pi(y_w)} = -\beta\,(1 - \sigma(\beta m))
\qquad
\frac{\partial \mathcal{L}}{\partial \ln \pi(y_l)} = +\beta\,(1 - \sigma(\beta m))
$$

Training moves against the gradient, so the winner is pushed up and the loser is pushed down, with equal strength. When $\beta m$ is large, the pair is already settled and the push fades to nothing.

### One pair by hand

The log-probability of an answer is the sum of the log-probabilities of its tokens, so it is a negative number like -40.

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

Notice that the model still finds the rejected answer far more likely, -33 against -42. DPO does not mind. It looks only at what *changed*. This is why the reference matters: long answers usually have lower log-probabilities, because they have more tokens to add up. Comparing with the reference takes away that head start. It is the problem from section 1, solved.

## 4. What beta does

Take three possible answers. The reference gives them chances 0.70, 0.25 and 0.05, and their rewards are 0, 1 and 2. The formula from step 2 gives the best policy for each $\beta$:

| $\beta$ | Chances of the three answers | Average reward | KL |
|---|---|---|---|
| 10 | 0.675, 0.266, 0.059 | 0.38 | 0.00 |
| 1 | 0.400, 0.389, 0.211 | 0.81 | 0.25 |
| 0.5 | 0.133, 0.350, 0.517 | 1.38 | 1.11 |
| 0.1 | 0.000, 0.000, 1.000 | 2.00 | 2.99 |

A large $\beta$ keeps the model at home. A small one lets it bet everything on the answer with the highest reward. That is dangerous when the reward is a guess from a few hundred noisy pairs.

There is a second way to see it. Suppose people prefer A over B 75% of the time. The loss is smallest when $\sigma(\beta m) = 0.75$, so $m = \ln 3 / \beta$:

| $\beta$ | Margin the loss is aiming for |
|---|---|
| 1 | 1.1 |
| 0.1 | 11.0 |
| 0.01 | 109.9 |

A margin of 110 means a change by a factor of $e^{110}$. No sensible edit of the model does that. In real data it is worse, because each pair is usually judged once, so the data says "100%" and the loss always wants more. Nothing in the loss says stop. A small $\beta$ makes that hunger bigger.

## 5. Build it

The loss is three lines:

```python
def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    margin = (chosen - ref_chosen) - (rejected - ref_rejected)
    return -F.logsigmoid(beta * margin).mean()
```

`logsigmoid` is safer than `log(sigmoid(...))`, which turns into minus infinity when the margin is very negative.

The rest of the work is getting the four log-probabilities right. Here is the centre of `answer_logps`, without the padding that saves memory:

```python
hidden = inner.model(input_ids=ids, attention_mask=seen).last_hidden_state[:, :-1]
target, use = ids[:, 1:], scored[:, 1:]          # position t predicts token t + 1
where = use.flatten().nonzero()[:, 0]            # only where an answer token comes next
logits = inner.lm_head(hidden.flatten(0, 1)[where])
picked = -F.cross_entropy(logits, target.flatten()[where], reduction="none")
```

Three details matter:

- **Only answer tokens count.** The prompt is the same on both sides. This is the masking from lesson 7.13.
- **The end token counts too.** Leave it out and the model gets no signal about when to stop. For a lesson about length, that would spoil everything.
- **We sum, we do not average.** The derivation is about the chance of the whole answer, and that is a sum of logs.

We train a LoRA adapter (lesson 7.14) and leave the base model alone. This gives us the reference for free: switch the adapter off and you have the old model again. The reference never changes, so we compute its log-probabilities once, before training.

**Check it.** We compared the gradient formula with small nudges on 50 random pairs. The largest gap was 3.8e-10. Then we gave 4 real pairs and the same adapter to the TRL library. A fresh adapter changes nothing, so we filled it with small random weights to get margins that are not zero. Our loss was 0.711587 and TRL's was 0.711582. The gap is rounding.

### The real tool

At work you would use [TRL](https://huggingface.co/docs/trl/dpo_trainer). We used version 1.20.0, and checked its documentation on 23 December 2026:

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

Its default $\beta$ is 0.1. Its default learning rate is 1e-6, meant for training the whole model, and the documentation suggests about 1e-5 for adapters. While it runs, watch `rewards/margins` (our margin times $\beta$) and `rewards/accuracies` (how often the winner went up more). Neither one tells you about length, so log that yourself.

## 6. What beta and length do, in a world where we know the truth

With real answers we never know the true quality. We only know what people picked. So we first test DPO in a small made-up world where we do know. **This is a simulation, not a language model.**

- There is one question with 1,000 possible answers. The reference model gives each one a probability.
- Every answer has a true quality, a length, and 20 traits the model can see. Length is one of the traits. Part of the quality is hidden from the model, as in real life.
- Raters mostly pick the better answer, but have a small lean towards longer ones. We draw 640 pairs. The longer answer wins 56.0% of them, almost the same as in our real training pairs.
- The policy is the reference, with each answer's probability raised or lowered according to its traits. We train it with the DPO loss until it stops moving.

We repeat this in 50 different worlds. Each cell shows the average, and the middle 95% of worlds:

| $\beta$ | True quality | Average length | KL | Agrees with raters | Chance of the top answer |
|---|---|---|---|---|---|
| Before training | 0.01 | 149 | 0.00 | | 1.7% |
| 10 | 0.06 (-0.03 to 0.16) | 151 (144 to 161) | 0.00 | 67.2% | 1.8% |
| 1 | 0.60 (0.40 to 0.75) | 171 (159 to 196) | 0.35 | 67.2% | 3.4% |
| 0.3 | 1.80 (1.12 to 2.87) | 220 (168 to 367) | 3.19 | 67.2% | 28.9% |
| 0.1 | 2.34 (1.06 to 3.39) | 249 (131 to 547) | 6.08 | 67.2% | 70.5% |
| 0.03 | 2.39 (0.91 to 3.72) | 260 (119 to 655) | 6.89 | 67.2% | 89.9% |

![True quality and average answer length against beta, for pairs as collected and for length-balanced pairs](images/17-dpo-beta.svg)

Read it from top to bottom.

**Too high, and nothing happens.** At $\beta = 10$ the model has hardly moved.

**Lower beta helps, and then it stops helping.** From 0.3 to 0.1, quality rises by 0.54 (range +0.43 to +0.66). From 0.1 to 0.03 it rises by 0.05, and the range is -0.01 to +0.12, so we cannot say it rose at all.

**What you pay keeps growing.** At $\beta = 0.03$ one single answer out of 1,000 gets 89.9% of the probability on average. The model has almost stopped being a model and become one fixed reply. This is called **collapse**. Look at the spread as well: the worlds now run from 0.91 to 3.72. When you bet everything on one answer, the result depends on luck.

We expected quality to fall at the lowest $\beta$. On average it did not, because this world is kind: every one of the 1,000 answers is a proper answer. A real language model can also write broken text, and only the reference holds it back. Our simulation cannot show that damage, so do not read it as proof that a low $\beta$ is safe.

**The usual score did not notice any of this.** Agreement with raters on new pairs is 67.2% in every row. In this world, changing $\beta$ stretches all the margins together, and never changes which answer of a pair comes out ahead. So a model that barely moved and a model that collapsed get the same score. Agreement tells you whether the *direction* was learned. It says nothing about how far you went.

### The length habit

The raters had only a small lean towards length. The longer answer won 56% of the time. Yet the average answer grew from 149 tokens to 249 at $\beta = 0.1$. A small lean in the data became a large change in behaviour, because the policy multiplies probabilities by $e^{r/\beta}$, and a small $\beta$ makes a small $r$ count for a lot.

Can we fix the data instead? We chose 640 pairs so that the longer answer won exactly half the time, and trained again on the same worlds:

| $\beta$ | Length, as collected | Length, balanced | Change in length | Change in true quality |
|---|---|---|---|---|
| 1 | 171 | 159 | -12 (-13 to -11) | -0.001 (-0.009 to +0.007) |
| 0.3 | 220 | 180 | -39 (-47 to -32) | +0.022 (-0.018 to +0.064) |
| 0.1 | 249 | 186 | -63 (-86 to -43) | +0.068 (-0.018 to +0.168) |

Balancing removed much of the extra length, and we could not measure any loss of quality in these three rows. It did not remove all of it: 186 is still above 149. Counting only *who* won ignores *by how much* the lengths differed. For the real pairs, our code also matches the size of the gap.

Do not balance blindly. Sometimes the longer answer wins because it really says more.

## 7. On a real model

The code trains `Qwen2.5-0.5B-Instruct` once over the 640 real pairs with a LoRA adapter. There are six runs:

| Run | What it answers |
|---|---|
| `base` | How long are answers before training? |
| `sft` | What if we train on the preferred answers only? |
| `dpo-0.1` | The normal setting |
| `dpo-0.1-balanced` | The same, on pairs matched by length |
| `dpo-1` | $\beta$ high |
| `dpo-0.01` | $\beta$ too low |

> NEEDS RUN: `cd 07-llm-applications/code && for r in base sft dpo-0.1 dpo-0.1-balanced dpo-1 dpo-0.01; do bash ../../docs/agents/heavy.sh python dpo_lab.py run $r; done && python dpo_lab.py report`

We have not run it in full, so there are no scores here. So far the code has only been tested from end to end on a tiny model with random weights, and training was tried on 32 real pairs to check that it runs. Neither says anything about quality.

The report prints four things. This is how to read each one:

1. **Agreement on the 400 test pairs**, with a range, split into pairs where the longer answer won and pairs where the shorter one won. If the first is high and the second is low, the model has learned length, not quality. This split is the most useful line in the report.
2. **How much each side moved.** The loss cares only about the difference. A margin of 5 can mean that the preferred answer went up by 5, or that both went *down* and the rejected one fell further. The TRL documentation says the second is typical in practice.
3. **Length of sampled answers**, compared with the base model on the same 150 questions.
4. **KL from the reference**, measured on the model's own answers, with the share of answers that hit the length limit and the share of repeated text. This is where a $\beta$ that is too low should show up.

## 8. Where DPO breaks

**1. The pairs teach something you did not intend.** Length is the famous case. Before training, find the dumbest rule that predicts the winner, and see how far it gets. Ours got 58.0%.

**2. Beta too low.** The model drifts far from the reference and its answers become alike. The loss looks excellent while this happens. Sample real answers during training and read them.

**3. The pairs come from other models.** The answers in HelpSteer2 were not written by our small model. DPO pushes up answers it would never write, and pushes down mistakes it would never make. Pairs sampled from your own model aim at what it really does.

**4. DPO is the wrong tool.** If the model lacks a fact, use search. If it cannot follow the format at all, train on good answers first. If code can check the answer, you do not need opinions, and the next lesson fits better.

## Exercises

**1. By hand.** The chosen answer goes from -50 to -47, and the rejected one from -20 to -18. Find the margin, the chance and the loss for $\beta = 0.1$. (Answer: the margin is $3 - 2 = 1$, the chance is $\sigma(0.1) = 0.525$, and the loss is 0.644. Both answers went up, and DPO still counts it as a small win.)

**2. The first step.** What is the loss before any training, for any pair and any $\beta$? (Answer: the model equals the reference, so the margin is 0, $\sigma(0) = 0.5$ and the loss is $\ln 2 = 0.693$. If your first logged loss is far from this, something is wrong. The usual suspects are the reference or the masking.)

**3. Best policy.** Two answers each have a reference chance of 0.5, with rewards 0 and 1. Find the best policy for $\beta = 1$ and for $\beta = 0.5$. (Answer: multiply by $e^{r/\beta}$ and rescale. For $\beta = 1$: 0.269 and 0.731. For $\beta = 0.5$: 0.119 and 0.881.)

**4. A stronger lean.** In `toy_world`, change the raters' lean from 0.3 to 1.0. What happens to length and true quality at $\beta = 0.1$? Does balancing still help? Guess first. (No fixed answer. Report the range over the 50 worlds, not only the average.)

**5. Harder.** Find a second dumb rule that predicts the winner in the real pairs, such as "has a bulleted list" or "starts by repeating the question". Test it on the training pairs, and report its score on the test pairs with a `wilson` range from lesson 7.3.

## Check yourself

<details>
<summary>Why does DPO not need a separate reward model?</summary>

For the best policy, the reward difference between two answers equals beta times the margin. So the language model compared with its reference already gives the reward difference. The part nobody can compute, Z, is the same for both answers and cancels.
</details>

<details>
<summary>What does a lower beta do?</summary>

It makes moving away from the reference cheaper. The model chases the preferences harder, including the wrong ones, and its answers become less varied.
</details>

<details>
<summary>Agreement on new pairs is the same for two models. Are they equally good?</summary>

You cannot tell. Agreement checks only which side moved up more. One model may have hardly changed while the other gives nearly the same reply to everything. Compare length, KL and real samples too.
</details>

<details>
<summary>The DPO loss is falling, and users say the answers got wordy. What do you check?</summary>

How often the longer answer won in your training pairs, and agreement on the test pairs where the shorter one won. If that second number is low, balance the pairs by length and train again.
</details>

## Summary

- DPO comes from two ideas: people choose by a hidden score (Bradley-Terry), and the best policy is the reference multiplied by $e^{r/\beta}$.
- Beta is the price of leaving the reference. In our simulation, lowering it from 0.1 to 0.03 gave no gain we could measure, and pushed the model closer to a single reply.
- A 56% lean towards longer answers grew into 100 extra tokens per answer in the simulation. Balancing the pairs removed much of it.
- Agreement with raters stayed at 67.2% for every beta. Always track length and distance from the reference next to it.

**Next: 7.18 Checkable rewards: GRPO.** Sometimes you do not need opinions, because code can say whether an answer is right. We train on that, and then watch a model cheat a badly written check.

## Further reading

- Rafailov et al., [*Direct Preference Optimization: Your Language Model is Secretly a Reward Model*](https://arxiv.org/abs/2305.18290) (2023). The original paper.
- Singhal et al., [*A Long Way to Go: Investigating Length Correlations in RLHF*](https://arxiv.org/abs/2310.03716) (2023). How much of the gain from preference training is just length.
- Park et al., [*Disentangling Length from Quality in Direct Preference Optimization*](https://arxiv.org/abs/2403.19159) (2024). The same trap in DPO, with a fix inside the loss.
- [TRL documentation for DPO](https://huggingface.co/docs/trl/dpo_trainer). All settings, other losses and logged numbers.
