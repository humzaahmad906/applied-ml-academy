# 6.37 When a Long Run Goes Wrong

A run on 256 GPUs is at step 41,200 of 60,000. The loss jumps from 2.31 to 3.95. When you look at the log, you see that the gradient norm rose 30 times five steps earlier. The last checkpoint is from step 41,000. Every hour of this run costs 256 GPU-hours. (The run is an example.)

What do you do in the next hour?

You could wait, because some spikes go away. You could go back, and perhaps meet the same spike again. You could lower the learning rate. Each choice has a price, and the right one depends on the cause.

By the end you will be able to:

- choose what to log, so that a fault leaves a sign
- build an alarm that rings once for one incident
- tell data, instability and hardware apart with one replay
- choose between four repairs, with their price in GPU-hours
- write a hand-over note that another person can act on

**You need:** the training loop of [lesson 6.10](../beginner/10-training-loop.md), many GPUs from [lesson 6.24](../intermediate/24-many-gpus.md), and the checks of [lesson 5.18](../../05-deep-learning-vision-rl/intermediate/18-broken-training.md). How often to save is the subject of [lesson 11.27](../../11-system-design/advanced/27-training-run.md). **Time:** about 3 hours with the lab.

The code is in [`code/long_run_lab.py`](../code/long_run_lab.py). It plants faults in a tiny model on made-up data, so it needs no GPU and no download. Its commands were tried on a laptop CPU on 24 December 2026, the day on which the papers below were read.

## 1. What to log before anything goes wrong

You cannot run this again to see what happened. A value that was not logged at step 41,195 is gone.

| Log at every step | What it can show |
|---|---|
| loss | that something happened, usually late |
| gradient norm before clipping, in total and for embedding, attention, feed-forward and head | trouble some steps before the loss, and in which part |
| size of the update divided by size of the weights | a wrong learning rate, or an optimiser that lost its memory |
| the largest attention logit, and the size of the output logits | instability that builds up over thousands of steps |
| learning rate | a schedule that restarted |
| data shard, batch index and seed | which text the model saw, and whether it sees it twice |
| with fp16: the loss scale, and how many steps were skipped for Inf or NaN | numbers that leave the range |
| seconds per step on each rank | a slow machine |

**The gradient norm rings first.** The team of [GLM-130B](https://arxiv.org/abs/2210.02414) reports that a collapse "usually lags behind a 'spike' in gradient norm by a few training steps". The parts matter too: in their case the unusual gradients came from the embedding layer.

**People write a second log.** Every restart, changed setting and swapped machine gets one line, with the step and a name.

## 2. An alarm that rings once

### First try: mean and standard deviation

Take the average of the last values and ring when a new value is many standard deviations away. OLMo 2 uses this idea to *score* a whole run. Its **spike score** is "the percentage of values in a time series that are at least seven standard deviations away from a rolling average of the last 1,000 values" ([OLMo 2](https://arxiv.org/abs/2501.00656), section 3).

As an alarm, it has a weakness. Take this short loss series and a window of 5:

$$
2.31,\ 2.33,\ 2.30,\ 2.32,\ 2.34,\ 2.36,\ 3.95,\ 3.10
$$

When 3.95 arrives, the five values before it have mean 2.33 and standard deviation 0.02. That is 81 deviations, a clear spike. One step later the window holds the spike itself: 2.30, 2.32, 2.34, 2.36, 3.95. The mean is 2.654, and the standard deviation is 0.648. The next ring would need a value above

$$
2.654 + 7 \times 0.648 = 7.19
$$

**One spike has made the alarm deaf.**

### Median and MAD

Use the median instead of the mean. For the spread, take the distance of each value to the median, and then the median of those distances: the **median absolute deviation**, or MAD. For normally distributed data, $1.4826 \times \text{MAD}$ is close to the standard deviation.

By hand, for the first five values: the median is 2.32. The distances are 0.01, 0.01, 0.02, 0 and 0.02, and their median is 0.01. The spread is 0.0148, only 0.6% of the loss. So that a very calm hour does not make the alarm nervous, we set a floor of 1% of the median, here 0.0232, and ring at six spreads:

$$
2.32 + 6 \times 0.0232 = 2.459
$$

2.36 is quiet. At 3.95 it rings. In the next step the window with the spike has median 2.34 and MAD 0.02. The limit is $2.34 + 6 \times 1.4826 \times 0.02 = 2.518$. It has hardly moved.

### One incident, one ring

3.10 is still unusual, but it is the same incident. An alarm that rings at each of the next 200 steps gets switched off. So after a ring we stay silent until 10 values in a row were normal:

```python
for i in range(window, len(x)):
    past = x[i - window:i]
    middle = np.median(past)
    spread = max(1.4826 * np.median(np.abs(past - middle)), 0.01 * abs(middle))
    if not math.isfinite(x[i]) or x[i] > middle + k * spread:
        if quiet_for >= 10:
            fired.append(first_step + i)
        quiet_for = 0
    else:
        quiet_for += 1
```

**How do you choose $k$?** Run the alarm over a calm stretch of your own log and count the rings.

> Run it yourself: `python code/long_run_lab.py calm --k 3`

Then with `--k 6` and `--k 10`. Every ring here is false, because nothing is wrong with this run. Take the smallest $k$ whose false rings you can live with. With five columns, false rings add up.

**Where this alarm is deaf.** Early in training the loss falls so fast that its normal spread is wide, and a jump can hide in it. The gradient norm is flatter, so watch both.

**Some lines need no statistics.** You know in advance what the learning rate and the batch index must be at each step. Ring on *any* difference.

## 3. Six causes, and the test that separates them

### The replay

The most useful test is simple: load the last checkpoint before the first strange step, run the same batches again, and compare.

![A loss curve with a spike and the last good checkpoint. One replay spikes again at the same step, the other does not](../images/spike-and-replay.svg)

- **It spikes again at the same step.** The batches together with these weights are enough to produce it. A random hardware error is ruled out.
- **It does not spike.** The data and the weights at the checkpoint are not enough. Something else happened in between: a machine, a restart, a change in the code.

A replay is worth only as much as its precision. In a healthy stretch, the replayed loss must equal the logged one, on our CPU in every digit. PaLM's training was [bitwise reproducible](https://arxiv.org/abs/2204.02311) from any checkpoint, by design. On GPUs some operations add numbers in a different order each time, so two correct runs may differ slightly. Then replay a *calm* stretch twice, see how far the two drift apart, and count no smaller difference as evidence.

### Cause 1: a batch

In the batches at which spikes occurred, the OLMo 2 team found many texts with long repeats, such as a row of 255s. They now remove documents in which a span of 1 to 13 tokens repeats 32 times or more.

But "bad batch" is often only half of the truth. The PaLM team saw about 20 spikes, took the batches around a spike, and trained on them from a *different, earlier* checkpoint. No spike. They conclude that spikes "only occur due to the combination of specific data batches with a particular model parameter state".

So one replay says "data and state". A second one, of the same batches from an earlier checkpoint, tells you whether the data alone is enough. In any case, *read the text*. You have the batch index.

### Cause 2: instability that builds up

No single step is guilty. For thousands of steps a number inside the model grows, until an ordinary batch is enough.

**Attention logits.** If queries and keys grow, one score wins every softmax. The repair is **QK-norm**: normalise queries and keys before the product. By hand: with 32 numbers per head and RMSNorm, each vector has length $\sqrt{32}$. The product of two of them is at most 32, and after dividing by $\sqrt{32}$ the logit is at most 5.66, times whatever gain is learned.

**Output logits.** Softmax ignores a constant that is added to all logits, so nothing stops them from drifting away together. A **z-loss** does: it adds $10^{-4} \ln^2 Z$ to the loss, where $Z$ is the sum of the exponentials. PaLM used exactly this.

[Small-scale proxies](https://arxiv.org/abs/2309.14322) (2023) shows that both problems also appear in small models at high learning rates, and that the repairs help there too. So you can test a repair on a small model before you touch the large one.

**The sign:** a slow climb in the logit columns, long before the spike.

### Cause 3: the number format

With fp16, the loss is multiplied by a large scale so that small gradients do not become zero. If a gradient overflows, the step is skipped and the scale is lowered. The [OPT team](https://arxiv.org/abs/2205.01068) saw divergence together with "our dynamic loss scalar crashing to 0", while the activations of the last layer spiked. They chose restart points at which the scale was still at least 1.0.

bf16 has the same range as fp32 and needs no such scale, so with it this cause mostly disappears.

### Cause 4: hardware

A chip can compute a wrong number and report nothing. Lesson 11.27 has the published counts, and how to compare copies of the weights between ranks.

**The test:** replay the same step, with the same data and state, on *other machines*. On the same machine a permanent defect would repeat, and you would blame the data. If the other machines give a calm curve, take the first ones out of the job until they are tested.

Machines also fail loudly. OPT reports at least 35 manual restarts in two months. Each restart is a chance for the next cause.

### Cause 5: a resume that forgot something

The job was restarted, and one part of the state did not come back:

- **The schedule** begins again with its warm-up. The learning rate drops to nearly zero and then climbs back to its peak.
- **The optimiser** begins with empty averages. Adam divides by a running average of the squared gradient. With an empty one, its first step moves nearly *every* weight by the full learning rate, whether its gradient is large or small. The update ratio jumps, and the loss may show little.
- **The data** begins again at batch 1. The loss looks normal, or better, because the model knows these texts.

None of these has to set off a loss alarm. The columns `lr`, `update_ratio` and `batch_index` show them at once.

### Cause 6: the measurement

The training loss is calm, and the validation loss jumps. Score an *old* checkpoint with today's evaluation code. If its number has changed too, the ruler moved and not the model (lesson [6.20](../intermediate/20-evaluating-base-models.md)).

### The table to keep

| What you see | Suspect first | What settles it |
|---|---|---|
| replay spikes at the same step | batch and state | same batches from an earlier checkpoint; read the text |
| logits climb for thousands of steps, then a spike | instability | small model at a high learning rate, with and without the repair |
| loss scale falls again and again | number format | replay in bf16 or fp32 |
| replay is calm, and the log cannot be repeated | hardware | the same step on other machines |
| a jump in `lr`, `update_ratio` or `batch_index` | a resume | the logbook, and the code that loads |
| only the validation score jumps | the measurement | score an old checkpoint again |

New architectures bring their own lines to log: the share of tokens per expert ([lesson 6.33](33-mixture-of-experts.md)), or the gain along the streams of hyper-connections ([lesson 6.36](36-sparse-attention-and-new-residuals.md)).

## 4. Four decisions and their price

**1. Continue.** GLM-130B's authors write that some spikes recover on their own. So waiting is an option, if you set the limit *before* you wait: "If the loss is not below 2.40 after 100 steps, we go back." At 4 seconds per step (example), 100 steps are 400 seconds, or $400 \times 256 / 3{,}600 = 28$ GPU-hours. First protect the checkpoint of step 41,000, because a job that keeps only its last three files will delete it.

**2. Go back and skip data.** PaLM restarted roughly 100 steps before the spike and skipped 200 to 500 batches. The loss did not spike again at the same point.

**3. Go back with a lower learning rate.** OPT did this after divergences, and the run recovered. The price is more than the lost steps: your comparison with the scaling prediction is no longer clean.

**4. Change the recipe in the middle.** GLM-130B multiplied the gradient of the embedding by $\alpha = 0.1$, and shrank it further when late spikes came. OPT lowered gradient clipping from 1.0 to 0.3 early in training. This can save a run, but the final model then has no single recipe, and the report must say so.

**The sums for our example:**

| Action | Sum | Price |
|---|---|---|
| go back 200 steps | $200 \times 4 \text{ s} \times 256 / 3{,}600$ | 57 GPU-hours |
| let the machines stand still while we think for an hour | $256 \times 1$ | 256 GPU-hours |
| skip 300 batches of 4 million tokens | $1.2$ of $240$ billion tokens | 0.5% of the data |

**One hour of thinking with an idle cluster costs more than four rollbacks.** So go back early, and think while the machines work.

### So, what do we do in the first hour?

My plan for step 41,200:

1. **Minute 0.** Protect the checkpoints of 41,000 and the two before it.
2. **Minutes 1 to 8.** Let it run for at most 100 more steps. Meanwhile read every column from 41,000 on, and the logbook.
3. **Minute 8.** The loss is still above 2.40. Stop. Replay from 41,000 for 250 steps, with the same batches, on the same number of *other* machines if there are spares. That takes 17 minutes.
4. **Minute 25, it spikes again.** Data and state. Restart from 41,000 and skip 300 batches, which covers the spike at batch 41,200. Give the text of batches 41,190 to 41,200 to one person to read.
5. **Minute 25, it does not spike.** Then the replay *is* the repair. Let it go on. Take the old machines out and test them.

**What would change my mind.** If the attention logits had climbed for 5,000 steps, skipping would only delay the next spike, and I would first test QK-norm or a lower rate on a small model. If the last good checkpoint were a day old, I would wait longer than 100 steps, because going back would cost $24 \times 256 = 6{,}144$ GPU-hours.

## 5. The mystery lab

A small model (2 layers, width 64) trains for 400 steps on tokens from a random chain. One fault from this list is planted somewhere between steps 150 and 300:

| Name | What happens |
|---|---|
| `bad_batch` | three batches in a row are long repeats of one short pattern |
| `bit_flip` | one weight of the first block is multiplied by 1,000, as a broken chip might do |
| `lr_restart` | at a restart, the schedule begins again |
| `lost_moments` | at a restart, AdamW begins with empty averages |
| `data_repeat` | at a restart, the data begins again at batch 1 |

> Run it yourself: `python code/long_run_lab.py check`

The line that matters most: a replay without a fault repeats the logged losses exactly. If it fails on your computer, trust no replay there.

> Run it yourself: `python code/long_run_lab.py mystery --seed 1`

You get every twentieth step and the alarms per column. Look closer with `--around STEP`. Then replay from *before* the first strange step:

> Run it yourself: `python code/long_run_lab.py replay --seed 1 --from 150`

Write down the cause, the first bad step and your decision. Then ask with `answer --seed 1`. Go on with seeds 2, 3 and 4.

**How to read it:**

- **The replay repeats the whole log, spike included.** The spike is in the batches and the weights.
- **The replay leaves the log and stays calm.** Is there a jump in `lr`, `update_ratio` or `batch_index`? If all three are clean, what is left?
- **The replay differs one step after the jump in the column.** The loss of a step is computed *before* its update, so a wrong update shows in the next loss. The first bad step is the one in the column.
- **You started from a checkpoint after the fault.** The damage is inside it, so the replay repeats the log and tells you nothing. Start earlier.
- **No alarm rang at all.** Some of these faults hardly touch the loss. Which column shows it, and what alarm would you put there?

## 6. The hand-over note and the review

At 06:00 your shift ends, and the cause is not known. The next person needs five lines:

> **What happened:** loss 2.31 to 3.95 at step 41,200. Gradient norm up 30 times from 41,195. No restart since 38,400.<br>
> **What I did:** stopped at 41,300. Kept checkpoints 40,000, 40,500 and 41,000. Replay from 41,000 on other machines has been running since 05:40.<br>
> **Not known:** whether the replay spikes. The text of batches 41,190 to 41,200 has not been read.<br>
> **Next check:** the replay reaches 41,200 at about 05:55. If it spikes, restart from 41,000 and skip 300 batches. If not, let it go on, and keep the old machines out.<br>
> **Who decides:** the run owner, if we would lose more than 500 steps. Otherwise you.

The fourth line gives the decision *before* the result is known.

A few days later comes the review: one page, without blame. [Lesson 3.40](../../03-data-engineering/advanced/40-when-data-breaks.md) has the form and the roles. For a training run, add one question: **which single change would have shown this earlier?** In our example it is one alarm on the gradient norm.

For restarts on a cluster, see lesson [9.22](../../09-cloud-kubernetes/intermediate/22-batch-and-training.md).

## 7. Where it breaks

**An alarm that nobody reads.** Count false rings per week, and treat a high number as a fault.

**Going back without the data position.** You repair one incident and start another.

**A replay that cannot repeat a calm stretch.** Test this in the first week of the run, not on the bad day.

**Two changes at once.** You skip the data *and* lower the rate. The run recovers, and you have learned nothing for the next spike.

**No logbook.** Then nobody can say what a person changed at step 40,800.

## Exercises

**1. By hand.** Compute the spike score of 3, 5, 3, 5, 4, 5, 4, 20, 4, 19, 5, 4 with a window of 5 and a limit of 7 standard deviations. Score only values with five values before them. Which spike does it miss, and why? (Answer: seven values are scored, the 6th to the 12th. For the 8th, the window 3, 5, 4, 5, 4 has mean 4.2 and deviation 0.748, so 20 is 21 deviations away. For the 10th, the window 4, 5, 4, 20, 4 has mean 7.4 and deviation 6.31, so 19 is only 1.8 away. The score is $1/7 = 14.3\%$. The first spike is in the window of the second.)

**2. The price of waiting.** You can roll back 500 steps at 6 seconds per step on 512 GPUs, or keep the job stopped for two hours while you look for the cause. Compare. (Answer: $3{,}000 \text{ s} \times 512 / 3{,}600 = 427$ GPU-hours against $2 \times 512 = 1{,}024$.)

**3. Read a replay.** The replay from the checkpoint spikes again at the same step, on other machines. Which causes are left? (Answer: the data, or the data together with this state, which includes an instability that has built up in the weights. Damage from before the checkpoint is part of the state too.)

**4. Too good.** After a restart the training loss falls faster than before. The validation loss does not. Which column do you look at first? (Answer: `batch_index`. The model may be reading texts that it has already seen.)

**5. The note.** Run `mystery --seed 2`, look at the log and one replay, and write the five-line note *before* you ask for the answer. Then compare: did your third line say what you did not know?

## Check yourself

<details>
<summary>Why is the replay run on other machines?</summary>

A chip with a permanent defect would make the same mistake again, and the replay would seem to accuse the data. Other machines separate the two.
</details>

<details>
<summary>An alarm uses mean and standard deviation over the last 50 values. Why may it miss the second of two spikes?</summary>

The first spike is in the window. It raises the mean and widens the deviation. The median and the MAD hardly move.
</details>

<details>
<summary>The replay does not spike. What do you do with the run?</summary>

Go on from the replay, which is already past the bad step. Then look at machines, restarts and changes of code.
</details>

## Summary

- Log the gradient norm by part, the update ratio, the logits, the learning rate and the batch index.
- An alarm with median and MAD stays alert after a spike. Choose its limit on calm data, and let it ring once per incident.
- A replay from the last good checkpoint separates data and state from everything outside. It counts only if a calm stretch repeats.
- Continue, skip, slow down or change the recipe: each has a price that you can work out in GPU-hours. An idle cluster is the expensive one.
- Hand over what you do not know, and the decision that follows from the next check.

**Next: [6.38 Reasoning Models and Test-Time Compute](38-reasoning-models.md).** You can keep a long run alive. Some of the most expensive runs teach a model to reason, so next we look at where long answers come from, and when they help.

## Further reading

- Zhang et al., [*OPT: Open Pre-trained Transformer Language Models*](https://arxiv.org/abs/2205.01068) (2022). Section 2.5 is one honest page on what went wrong.
- Chowdhery et al., [*PaLM*](https://arxiv.org/abs/2204.02311) (2022). Section 5.1 on loss spikes.
- OLMo Team, [*2 OLMo 2 Furious*](https://arxiv.org/abs/2501.00656) (2024). Section 3 on spikes, repeats and initialisation.
- Wortsman et al., [*Small-scale proxies for large-scale Transformer training instabilities*](https://arxiv.org/abs/2309.14322) (2023). How to study a large problem in a small model.
