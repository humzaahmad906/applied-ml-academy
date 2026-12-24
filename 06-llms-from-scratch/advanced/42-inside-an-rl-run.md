# 6.42 Inside an RL Run: Rollouts, Judges and Stale Weights

A team trains a model on maths problems with reinforcement learning. The GPUs that write the answers sit idle for much of each step, because they wait for the longest answer. So the team lets them write without waiting. The run gets faster. The reward keeps rising for a day, and then it collapses. Afterwards they find that the pass rate on held-out problems had started to fall a few hours before. (The story is an example.)

Nothing in lesson 6.41 explains this. That lesson treated RL as one formula. A real run is four programs that pass data around, and each hand-over can go wrong without an error message.

By the end you will be able to:

- name the parts of an RL run and what flows between them
- work out by hand how much of a step the writers wait
- say what stale weights do to the update, and what a limit on staleness costs
- measure the gap between two programs that should compute the same numbers
- work out how often a judge rewards a wrong answer, and set gates that stop a run in time

**You need:** GRPO and clipping from [lesson 7.36](../../07-llm-applications/advanced/36-grpo.md), the KL objective and reward hacking from [lesson 6.25](../intermediate/25-post-training-theory.md), and reasoning recipes from [lesson 6.41](41-reasoning-models.md). The writers are inference engines as in [lesson 6.30](../intermediate/30-serving-internals.md). **Time:** about 3 hours with the lab.

The code is in [`code/rl_system_lab.py`](../code/rl_system_lab.py). It simulates the system with example numbers and trains no language model. All four commands were tried on a laptop CPU on 24 December 2026, the day on which the sources below were read.

## 1. The parts

![Writers, judges and trainer in a loop, and the time each takes in one example step](../images/rl-loop.svg)

- **Writers** (often called rollout workers) are an inference engine with a copy of the weights. They take prompts and write answers. For each token they also record its log-probability under the weights they used.
- **Judges** score each answer. A judge can be code that checks a number or runs tests, or a reward model.
- **The trainer** holds the real weights and the optimiser. It turns rewards into advantages, as in lesson 7.36, computes the loss and takes a step.
- **The weight sync** copies the new weights from the trainer to the writers.

In one step, prompts go to the writers, answers and their log-probabilities go to the judges, answers with rewards go to the trainer, and weights go back. Each arrow is a place where two programs must agree on something: on the tokens, on the weights, on what a reward means.

### How big is one step?

Take 64 prompts with 8 answers each, and answers of up to 2,000 tokens. That is

$$
64 \times 8 \times 2{,}000 = 1{,}024{,}000 \text{ tokens}
$$

to write before the trainer can take a single step. Writing a token means one pass through the model for every answer in the batch, and this is the decode phase of lesson 6.30, limited by memory traffic. Training on the same tokens is a forward and backward pass over all of them at once, which is limited by arithmetic. So in most runs, writing takes most of the time. In the figure, an example, it is 40 of 52 seconds.

## 2. Waiting for the longest answer

In a **synchronous** step, the writers start all answers together and the step is over when the last one ends. Take eight answers with these example lengths:

$$
300,\ 400,\ 500,\ 600,\ 700,\ 800,\ 1{,}200,\ 2{,}000
$$

The mean is $6{,}500 / 8 = 812.5$ tokens and the longest is 2,000. A writer that handles them side by side spends 2,000 token-times, but has work for only 812.5 of them on average. So it is busy

$$
\frac{812.5}{2{,}000} = 40.6\%
$$

of the writing time, and nothing at all while the trainer works. Reasoning makes this worse, because long answers are the ones RL is trying to produce, and their lengths are spread wide.

### Three repairs

**Cap the length.** With a cap of 1,200 tokens, the last answer is cut and the mean becomes 712.5. The busy share rises to $712.5 / 1{,}200 = 59.4\%$. The price: a cut answer has no final result, so the judge gives it 0, even if it was on its way to being right. The model is then pushed away from long answers, including correct ones. Lesson 6.41 showed the soft length penalty of DAPO, which softens this. Log the share of answers that hit the cap.

**Write while you train.** Let the writers start the next batch while the trainer works on the last one, and let a slot that finishes an answer take a new prompt at once. [AReaL](https://arxiv.org/abs/2505.24298) "completely decouples generation from training", and reports up to 2.77 times faster training than synchronous systems with the same number of GPUs.

**Change the weights in the middle of an answer.** [PipelineRL](https://arxiv.org/abs/2509.19128) sends new weights to the writers while they are writing. An answer that is in progress goes on with the new weights from the next token. The paper reports about two times faster learning on 128 GPUs.

The second and third repairs remove the waiting. They pay for it with something new: the answers are no longer written by the weights that are being trained.

## 3. Stale weights

Say the trainer is at version 10. An answer that was written by version 8 is **stale** by 2 steps. GRPO and PPO were derived for answers written by the current policy. Applied to old answers, they push in the wrong direction by an amount that grows with the staleness.

### The importance ratio

The repair is the ratio from lesson 7.36. For each token, compare its probability under the weights now with its probability under the weights that wrote it:

$$
\text{ratio} = \frac{\pi_{new}(y_t)}{\pi_{old}(y_t)} = e^{\ln \pi_{new} - \ln \pi_{old}}
$$

By hand: a token had log-probability $-1.20$ under the writer's weights and has $-0.90$ now. The ratio is $e^{0.30} = 1.35$. With $\epsilon = 0.2$, and a positive advantage, the clipped objective counts only $1.2$: the token has already moved more than this round allows, so it gets no further push. (With a negative advantage, the `min` keeps the full 1.35, so a bad token that became more likely is pushed down in full.)

The further the weights move, the more tokens hit the clip and the less a batch teaches. So log **the share of clipped tokens**. It is the cost of staleness made visible.

### How much do the samples still count?

A ratio far from 1 also makes the estimate noisy, because a few tokens carry most of the weight. One measure, used by PipelineRL, is the **effective sample size**: with weights $w_i$ for $N$ samples,

$$
\text{ESS} = \frac{\left(\sum w_i\right)^2}{N \sum w_i^2}
$$

It is 1 when all weights are equal, and $1/N$ when one sample outweighs the rest. By hand, for four samples with weights 4, 0.5, 0.5 and 1:

$$
\frac{(4 + 0.5 + 0.5 + 1)^2}{4 \times (16 + 0.25 + 0.25 + 1)} = \frac{36}{70} = 0.51
$$

Four answers count as about two.

### A limit on staleness

AReaL sets a hyperparameter $\eta$, the largest staleness allowed. A writer may start a new answer only if the batch it belongs to is at most $\eta$ versions ahead of the current weights. With $\eta = 0$ the system is synchronous again.

In their ablation on a 1.5B model, plain PPO lost accuracy even at small staleness. With a corrected objective, a limit of up to about 8 steps cost little, and unlimited staleness still did worse than none. The correction separates two policies that plain PPO treats as one: the old weights that *wrote* the tokens, which the importance ratio divides by, and a recent version that the clip is *centred* on.

The choice of $\eta$ is a trade. A small limit means writers wait again when a few very long answers hold up their batch. A large one means more clipping, a smaller effective sample, and more risk. The lab measures both sides.

## 4. Two programs, two numbers

Even with no staleness at all, the writers and the trainer do not compute the same probabilities. The writer is an inference engine: other kernels, other batch sizes, often another number format. The trainer adds numbers in another order. For the same weights and the same tokens, the two log-probabilities differ a little.

A post by Thinking Machines ([10 September 2025](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)) puts it in one sentence: the different numerics between training and inference "implicitly turns our on-policy RL into off-policy RL". In their experiment, without an importance-weighting correction the reward collapsed partway through training. With the correction, or with writer and trainer made to agree in every bit, it trained smoothly.

The ratio of section 3 handles this too. The writer sends its own log-probabilities with the answers, and the trainer divides by those, not by its own recomputed ones. If you divide by the trainer's numbers, the ratio is exactly 1 on the first update and hides the gap.

**Measure the gap.** For a sample of tokens, compute both log-probabilities and log the mean and the largest absolute difference. A sudden rise means that something changed: a new engine version, a new number format, a sync that sent the wrong weights.

```python
def score(x):
    logits, _ = model(x)
    return logits[:, :-1].float().log_softmax(-1).gather(-1, x[:, 1:, None])[..., 0]

one_by_one = torch.cat([score(row[None]) for row in ids])     # the "trainer": fp32, one text at a time
with torch.autocast("cpu", dtype=torch.bfloat16):
    together = score(ids)                                     # the "writer": bf16, all texts at once
gap = (together - one_by_one).abs()
```

The lab runs this on a small random `TinyLM`. It is the same weights and the same tokens in both lines. Every difference comes from the arithmetic.

## 5. Judges make mistakes

A judge can fail in two ways: it can fail a right answer, or pass a wrong one. The second kind is the dangerous one, because RL pushes towards whatever passes.

**By hand.** The model is right on 10% of the problems. The judge never misses a right answer, and passes 2% of the wrong ones. Of all answers, $0.1$ are right and passed, and $0.9 \times 0.02 = 0.018$ are wrong and passed. So of the rewarded answers

$$
\frac{0.018}{0.1 + 0.018} = 15.3\%
$$

are wrong. A judge that looks 98% accurate makes one in seven rewards a lie, because right answers are rare.

And the share does not stay put. If wrong answers of one particular kind fool the judge, the model learns to write that kind. Lesson 7.36 showed this with a toy policy, and lesson 6.25 with a learned reward. Here, more training means that the "2%" applies to more and more answers that were *made* to pass.

**Timeouts.** A code judge that runs tests can hang. What does a timeout count as?

| A timeout counts as | What the model learns |
|---|---|
| a pass | to write code that hangs. Fast |
| a fail | nothing bad, but slow right answers lose their reward, and a busy judge machine fails good code |
| dropped from the batch | nothing from those answers. Fair, as long as you log how many are dropped |

Dropping is usually the safest. Whatever you choose, log timeouts and judge errors as their own columns. A rise in them is often the first sign that the model has found something.

**A second judge.** Keep a **held-out judge** that the trainer never sees: a different checker, a stricter test set, or a stronger model. Score a sample of answers with it at every check. Have a person read some of the highest-rewarded answers every day. [Lesson 8.32](../../08-ai-agents-security/advanced/32-agent-training.md) does the same for traces of agents.

## 6. What to log, and the gates

| Line | What it shows |
|---|---|
| reward, training judge | what the model optimises. Proves nothing alone |
| pass rate, held-out judge | what you want |
| answer length: mean, longest, share cut off by the cap | waiting time, and the cap biting |
| KL to the reference | how far the model has moved (lesson 6.25) |
| ratio: mean, largest, share clipped, effective sample size | the cost of staleness |
| staleness: mean and largest, in steps | whether the limit holds |
| entropy of the policy | variety collapsing |
| log-probability gap, writer against trainer | two programs drifting apart |
| judge timeouts and errors | the judge breaking, or being broken |
| share of groups with equal rewards | how much of a batch teaches nothing (lesson 7.36) |

**Gates are fixed before the run.** Three are enough to start:

1. **Stop if the held-out pass rate falls at three checks in a row while the reward rises.** How large must a fall be? With 500 held-out problems and a pass rate of 0.35, one check has a standard error of $\sqrt{0.35 \times 0.65 / 500} = 0.021$. Ask for a fall of more than 0.03 over the three checks, or random noise will stop the run.
2. **Stop if the share cut off by the cap grows above a set value**, for example 10%. Then the cap is shaping the model.
3. **Stop if the log-probability gap or the share of clipped tokens jumps.** Look at the sync and the engine before you look at the model.

A stop means: keep the checkpoints, look, decide. Lesson 6.40 has the way to look.

## 7. The lab

> Run it yourself: `python code/rl_system_lab.py check`

It tests the hand sums of this lesson, and three claims of the simulation.

### Writers and waiting

> Run it yourself: `python code/rl_system_lab.py rollouts`

A small event simulation. 512 writing slots take answers with example lengths from a log-normal curve, and a trainer needs a fixed time per step. The table shows, for no cap and two caps, and for staleness limits of 0, 1, 2 and 4: time per trainer step, the share of time the writers are busy, the mean and largest staleness, and the share of answers cut off.

- **Compare the rows with limit 0 and limit 1.** This is the gain from writing while training. Is the gain mostly in the first step of the limit, or does it keep growing?
- **Look at the largest staleness without a cap.** A single very long answer can be much older than the limit, because the limit is checked when an answer *starts*. Is that what you see? What does a cap do to it?
- **Find the cheapest setting** that keeps the writers busy and the staleness low. Then ask what the cut-off share means for the reward of long correct answers.
- Try `--seed 1`. A conclusion that changes with the seed is not one.

### Reward rises, the truth falls

> Run it yourself: `python code/rl_system_lab.py hack`

A toy policy chooses between ten kinds of answer. Nine are honest, and each is right with its own chance. The tenth is a cheat: never right, but the training judge passes it with chance 0.6 (an example). The policy starts with 3% cheats and learns only from the training judge. The table shows reward, held-out pass rate and share of cheats every 100 steps, and the step at which gate 1 would stop.

- **Find the step where the two curves part.** Until then, reward and held-out rate rise together, and nothing looks wrong.
- **How many steps after the parting does the gate fire?** How much held-out rate is lost by then?
- Run it with `--cheat-fp 0.02`. If the cheat is no better than an honest wrong answer, does the model still find it?
- Run it with `--stale 200`, answers written by the policy of 200 steps ago and no correction. What changes? This toy has no clip and no ratio, so read it as "late feedback", not as a test of PPO.
- Run it with `--cheat-start 0.01`. A rare cheat may be found late or not at all in 2,000 steps. Which is more dangerous for a team that watches only the reward?

### Two programs

> Run it yourself: `python code/rl_system_lab.py gap`

It prints the mean and largest difference per token, for the same weights scored in a batch in fp32 and in a batch in bf16, against one text at a time in fp32. If the fp32 line is exactly zero, your CPU added the numbers in the same order both times. On GPUs that is often not so. The bf16 line shows what one change of number format does. Compare it with section 3: a difference of 0.18 in log-probability is already a ratio of 1.2. How many tokens would be clipped for reasons that have nothing to do with learning?

## 8. Where it breaks

**A reward that rises while the held-out rate falls.** It is the main failure of RL with a judge, and it looks like success on the main chart.

**A cap that hides long correct answers.** The model learns to be short, and the report says "the model learned to be efficient".

**Staleness without correction.** The run is faster and learns something slightly different from what the paper describes. Use the writer's log-probabilities, a limit, and a log of the clipped share.

**A judge that nobody tested on wrong answers.** Before the run, give it answers that are wrong in known ways, and count how many pass.

**Comparing runs with different numbers of answers per prompt.** The group size changes the advantages and the share of groups that teach anything (lesson 7.36). Two runs are comparable only at the same group size, the same cap and the same judge. Running such jobs on a cluster is lesson [9.22](../../09-cloud-kubernetes/intermediate/22-batch-and-training.md).

## Exercises

**1. Busy share.** Four answers have lengths 500, 500, 500 and 2,500. What share of the writing time is a synchronous writer busy? (Answer: the mean is 1,000, so $1{,}000 / 2{,}500 = 0.4$.)

**2. Ratio and clip.** A token had log-probability $-2.0$ under the writer and has $-1.5$ now, with a positive advantage and $\epsilon = 0.2$. What are the ratio and the clipped value? (Answer: $e^{0.5} = 1.65$, clipped to 1.2.)

**3. A judge.** The true pass rate is 0.3 and the judge passes 5% of the wrong answers. What share of the rewarded answers is wrong? (Answer: $0.7 \times 0.05 = 0.035$, and $0.035 / (0.3 + 0.035) = 10.4\%$.)

**4. The first sign.** Which line of the table in section 6 shows reward hacking first, and why? (Answer: usually the held-out pass rate, because it is the only line that measures what you want without the training judge. Timeouts, judge errors or a sudden change of answer length can come even earlier, when the trick works through the judge itself. The reward is the last line to tell you, because it keeps rising.)

**5. Design a limit.** Your writers are busy 40% of the time in synchronous mode. Choose a staleness limit, say what you would log to see its cost, and what would make you lower it. (No fixed answer. A good answer names the clipped share and the effective sample size as the cost, the busy share as the gain, and a held-out pass rate below the synchronous run at the same number of samples as the reason to go back.)

## Check yourself

<details>
<summary>Why must the trainer divide by the writer's log-probabilities and not by its own?</summary>

Its own would give a ratio of exactly 1 on the first update. The gap between the two programs, and any staleness, would be hidden instead of corrected.
</details>

<details>
<summary>A judge passes only 2% of wrong answers. Why can 15% of the rewards still be wrong?</summary>

Because right answers are rare. With 10% right, the 2% of the 90% wrong ones are 0.018, against 0.1 right ones.
</details>

<details>
<summary>The run is twice as fast after a change to asynchronous writing. What do you check before you celebrate?</summary>

The held-out pass rate at the same number of samples as the old run, the share of clipped tokens, the staleness, and the log-probability gap.
</details>

## Summary

- An RL run is writers, judges, a trainer and a weight sync. Each hand-over is a place for a silent bug.
- In a synchronous step the writers wait for the longest answer. With the example lengths they are busy 41% of the writing time.
- Writing while training removes the wait and makes the answers stale. Correct with the writer's own log-probabilities, limit the staleness, and log the clipped share.
- Even with fresh weights, writer and trainer compute slightly different numbers. Measure the gap.
- A judge that is wrong 2% of the time can make 15% of the rewards wrong. Keep a held-out judge and fix the gates before the run.

**Next: [6.43 Looking Inside a Model](43-looking-inside-a-model.md).** A judge can be fooled, and a score says only how often a model is right. Next we open the model and ask how it gets there.

## Further reading

- Fu et al., [*AReaL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning*](https://arxiv.org/abs/2505.24298) (2025). Section 5 and its ablation on staleness.
- Piché et al., [*PipelineRL: Faster On-policy Reinforcement Learning for Long Sequence Generation*](https://arxiv.org/abs/2509.19128) (2025). In-flight weight updates and the effective sample size.
- He and Thinking Machines, [*Defeating Nondeterminism in LLM Inference*](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) (2025). Why the same request gives different numbers, and what it does to RL.
