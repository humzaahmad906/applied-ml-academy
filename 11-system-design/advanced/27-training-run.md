# 11.27 A Training Run That Will Be Interrupted

Meta trained Llama 3 405B on up to 16,384 GPUs. In one stretch of 54 days, [the paper](https://arxiv.org/abs/2407.21783) counts 466 interruptions of the job, 419 of them unexpected. That is one unplanned stop every 3.1 hours, for almost two months.

All those GPUs work in step on one job. When one breaks, the others have nothing to do. So do not ask whether a machine will fail. Ask how often, what each failure costs, and who has already decided what to do.

By the end you will be able to:

- turn a model size and a data size into GPU-hours, days and dollars
- work out how often a job will fail, and how often to save its state
- find the parts of a run that waste time without stopping it
- write a budget with a stop rule, and choose between fixed machines and cheap ones that may be taken away

**You need:** [lesson 11.4](../beginner/04-sums-on-paper.md). How training is split over GPUs is in lesson 6.24 (Training on many GPUs in PyTorch). **Time:** about 2 hours with the lab.

The code is in [`code/checkpoint_lab.py`](../code/checkpoint_lab.py), in plain Python. All outside facts were read on 23 December 2026.

## 1. The request

A team writes: "We want to train our own model with 8 billion weights on a trillion tokens of our own text. We can have 256 GPUs. Can we be done in a week, and what do we tell finance?"

First ask whether to train at all. Lesson [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md) covers the cheaper options. Here the answer was yes.

### Size it

Training costs about 6 operations per weight per token: two for the forward pass and four for the backward pass. Lesson 6.9 (Counting the cost: FLOPs and memory) derives this. So

$$
6 \times 8 \times 10^9 \times 10^{12} = 4.8 \times 10^{22} \text{ operations}
$$

An H100 can do 990 trillion bfloat16 operations a second on paper ([lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md)). No run reaches the paper speed. The Llama 3 paper reports 38 to 43% for its settings. We plan with 40%:

$$
\frac{4.8 \times 10^{22}}{0.4 \times 9.9 \times 10^{14}} = 1.212 \times 10^8 \text{ GPU-seconds} = 33{,}670 \text{ GPU-hours}
$$

On 256 GPUs that is 131.5 hours, or 5.5 days. At an example price of \$3 per GPU-hour it is \$101,000.

That is the answer for a run in which nothing goes wrong. The rest of this lesson is about the difference.

The input to measure first is the 40%. At 30%, the same run takes 7.3 days and the week is gone. So measure it for an hour on the real machines with the real data.

## 2. How often will it fail?

Failures belong to the hardware, so count them per GPU-hour. From the Llama 3 numbers, 54 days are 1,296 hours:

$$
\frac{16{,}384 \times 1{,}296}{419} = 50{,}677 \text{ GPU-hours per unexpected stop}
$$

One GPU at that rate would run for almost six years between stops. But a synchronous job stops when *any* part stops, so with $G$ GPUs the average time between stops is

$$
M = \frac{\text{GPU-hours per stop}}{G}
$$

| GPUs | Average time between stops at that rate |
|---|---|
| 64 | 792 hours, 33 days |
| 256 | 198 hours, 8.2 days |
| 16,384 | 3.1 hours |

If you double the GPUs, the job stops twice as often but needs half the time, so the expected *number* of stops stays the same. Each stop, however, now leaves twice as many GPUs idle.

At this rate our run expects $33{,}670 / 50{,}677 = 0.66$ stops. The chance of none is $e^{-0.66} = 0.52$. That is a coin toss.

A new cluster and a new team may do worse, and nobody can tell you in advance by how much. So we plan with **one stop a day, $M = 24$ hours**. This is an assumption, on purpose worse than the paper. Replace it with your own count as soon as you have one. It means $131.5 / 24 = 5.5$ stops.

## 3. How often to save

With no saved state, a stop sends you back to the beginning. A **checkpoint** is the saved state: the weights, the optimiser's numbers, the learning-rate schedule, the random state and the position in the data. Lesson 5.6 (Modules, data and the training loop) shows how to write one.

### What happens without one

Suppose a job needs a stretch of $S$ hours without a stop, and stops come at random with an average gap of $M$. The chance that one stretch survives is $p = e^{-S/M}$.

On average it takes $1/p$ attempts, so $1/p - 1$ of them fail. While the job is running, one failure comes every $M$ hours. So the average running time is $M$ times the average number of failures:

$$
\text{time} = M\left(e^{S/M} - 1\right)
$$

For our run, $S = 131.5$ and $M = 24$. That gives $24 \times (e^{5.48} - 1) = 24 \times 238.9 = 5{,}733$ hours, or 239 days, for a job of 5.5 days. In practice it never ends.

### The best interval

Let $T$ be the work between two saves and $C$ the time for which training stops to save. For every minute of useful work you pay:

- $C / T$ for saving
- $T / (2M)$ for lost work, because a stop comes about once every $M$ minutes and on average hits halfway between two saves

$$
\text{extra} \approx \frac{C}{T} + \frac{T}{2M}
$$

Saving more often raises the first part and lowers the second. The sum is lowest where the slope is zero: $-C/T^2 + 1/(2M) = 0$, so

$$
T^* = \sqrt{2\,C\,M}
$$

Put this back into the formula. Both parts become equal, and the total is

$$
\text{extra at } T^* \approx \sqrt{\frac{2C}{M}}
$$

This is **Young's rule** from 1974. Lesson 9.9 (Renting machines) uses it for one rented machine. [Aupy and others](https://arxiv.org/abs/1302.3752) derive it with every assumption written down.

With $C = 5$ minutes and $M = 1{,}440$ minutes, $T^* = \sqrt{2 \times 5 \times 1440} = 120$ minutes, and the extra time is $5/120 + 120/2880 = 8.3\%$.

![Extra time against the interval between saves](../images/save-interval.svg)

How bad is a wrong guess? At 30 minutes: $5/30 + 30/2880 = 17.7\%$. At 480 minutes: $5/480 + 480/2880 = 17.7\%$. The same number, because being $k$ times too short costs as much as being $k$ times too long. In general the extra is multiplied by $(k + 1/k)/2$: 1.25 for a factor of 2, and 2.13 for a factor of 4.

You never know $M$ well, so this is good news. If your guess for $M$ is wrong by 4, $T^*$ is wrong by only 2, and you lose a quarter of a small number.

**The rule has a limit.** It assumes that $T$ is much smaller than $M$, so at most one stop falls into an interval. For a daily save, the short formula gives $5/1440 + 1440/2880 = 50\%$. The exact formula from above, applied to one interval plus its save, gives $1440 \times (e^{1445/1440} - 1)/1440 - 1 = 73\%$. When $T$ comes near $M$, use the exact one.

### Add the restart

After a stop, someone or something must notice it, replace the machine, load the checkpoint and begin. Call this $R$. It adds about $R/M$ and does not change $T^*$. With $R = 15$ minutes it adds 1.0%, so the total is 9.4%, and the run takes 143.9 hours, 6.0 days.

A stop that nobody notices is the expensive kind. If a job hangs at 11 in the evening and a person sees it at 8, then $R$ is nine hours: $9 \times 256 = 2{,}304$ GPU-hours, or \$6,900. So let a small program check every minute whether the step number still goes up, and restart the job if it does not.

## 4. Make the save cheaper

You cannot do much about $M$. You can do a lot about $C$: a save that is four times faster halves $\sqrt{2C/M}$.

Look at the Llama 3 case. The paper says that more than 90% of the elapsed time went into useful training. How is that possible with a stop every 3.1 hours, which is 186 minutes? With $C = 5$ minutes, saving alone would cost $\sqrt{10/186} = 23\%$. Suppose restarts take 5 minutes, which costs $5/186 = 2.7\%$. To stay under 10% in total, saving may cost 7.3%:

$$
C = \frac{0.073^2 \times 186}{2} = 0.50 \text{ minutes} = 30 \text{ seconds}
$$

This is our estimate, not the paper's. But the paper does say that the team cut both startup time and checkpoint time. The sum shows why they had to.

### Pause and upload are two things

The trick is to stop training only while the state is copied into the machine's normal memory. Then training goes on, and the copy is written to storage in the background. Now there are two times:

- the **pause** $C$, for which the GPUs wait
- the **upload** $U$, until the copy is complete and safe

A stop during the upload means that you go back to the save before it. So

$$
\text{extra} \approx \frac{C}{T} + \frac{T/2 + U + R}{M}
$$

With a pause of half a minute and an upload of 5 minutes, $T^* = \sqrt{2 \times 0.5 \times 1440} = 38$ minutes. The saving and lost work cost 2.6%, and the upload adds $5/1440 = 0.3\%$. Together 3.0%, instead of 8.3%. On our run the difference is worth about \$5,400.

PyTorch does this with [`async_save`](https://docs.pytorch.org/tutorials/recipes/distributed_async_checkpoint_recipe.html). Each GPU process writes its own part:

```python
import torch.distributed.checkpoint as dcp

if step % save_every == 0:
    if pending is not None:
        pending.result()                       # the last save must be complete first
    state = {"app": AppState(model, optimizer),        # the wrapper from the PyTorch recipe
             "schedule": schedule.state_dict(), "step": step,
             f"loader_{rank}": loader.state_dict()}    # differs on every process
    pending = dcp.async_save(state, checkpoint_id=f"{folder}/step_{step}")
```

The copy needs extra memory on the host, as large as the part each process saves. The recipe advises only one save in progress at a time, which is why we wait for the last one. That call also brings up any error from the last save. Without it, a full disk goes unnoticed until the day you need the file. The PyTorch documentation still marks this function as experimental, so check it again when you upgrade.

**How many do you keep?** With 4 bytes per weight and two optimiser numbers of 4 bytes each, a checkpoint takes $8 \times 10^9 \times 12 = 96$ GB. A save every two hours over six days makes 72 of them, or 6.9 TB. Keep the last three and one per day. Section 5 shows why.

## 5. Failures that do not stop the job

A crash at least tells you. These three do not.

### One slow machine

Every step waits for the slowest GPU. If one of 256 is 10% slower, every step takes 1.1 times as long. The run loses $1 - 1/1.1 = 9.1\%$ of its speed, which is the work of 23 GPUs, because of one.

Is it worth stopping to replace it? Save first, so no work is lost. The swap costs $C + R = 5 + 15 = 20$ minutes. The slow GPU costs 1 minute in every 10 minutes of normal work. So the swap pays if more than 200 minutes of work are left.

So log the time of each step *per process*, before the processes wait for each other. After the wait they all look equally slow. Such machines are called stragglers.

### Wrong numbers without an error

Sometimes a chip computes a wrong result and reports nothing. This is **silent data corruption**. In the Llama 3 table it caused 6 of the 419 stops, and those are the cases somebody found. Meta also [reported it on ordinary processors](https://arxiv.org/abs/2102.11245), in hundreds of them.

You cannot prevent it. You can make it visible:

- **Compare copies.** Processes that hold the same weights must hold exactly the same bytes. Compare a checksum from time to time. With three or more copies, the odd one out is the suspect.
- **Watch the loss and the size of the gradient.** A sudden jump is a reason to look. It can also be bad data, so check the batch first.
- **Test the hardware before the run.** Give every GPU the same calculation and compare answers and times.

Now see why old checkpoints matter. If corruption began at hour 50 and you noticed at hour 58, all files from the last eight hours are bad. If you kept only three, two hours apart, none is good.

### Data read twice, or never

Imagine the data in 100 files. The job saves after file 36 and stops during file 40. The weights go back to file 36. If the data loader starts again from file 1, the model sees files 1 to 36 twice, and if the number of steps is fixed, it never reads the last 36. Nothing crashes. The loss may even look better, because the model has seen those files before.

So the position in the data belongs in the checkpoint. In PyTorch, [`StatefulDataLoader`](https://docs.pytorch.org/data/main/torchdata.stateful_dataloader.html) replaces the normal loader and adds `state_dict` and `load_state_dict`. Test it on a tiny run: note the row numbers of steps 1 to 20, then stop at 10, restart, and compare steps 11 to 20.

## 6. The budget and the stop rule

Finance asked for a number. Every line below except the first is an example value to replace.

| Line | GPU-hours | Why |
|---|---|---|
| The run itself | 33,670 | section 1 |
| Saving, lost work, restarts | 3,367 | 10%, section 3 |
| Small test runs | 5,051 | 15%, to choose settings |
| Going back one day, once | 6,144 | a problem found late: $24 \times 256$ |
| **Total** | **48,232** | 43% above the first number |

At \$3 that is \$144,700, not \$101,000. Say the larger number first.

### Decide in advance when to stop

After \$60,000, nobody wants to hear that it is not working. Write the rule before the start.

| Point | Continue only if | Otherwise |
|---|---|---|
| Before the start | hardware test passed; a stop and restart gives the same next steps | fix it, on a few machines |
| 1% of the tokens | measured speed is at least 35% of the paper speed | stop, find the cause |
| 10% | loss is inside the range predicted from the small test runs | stop, go back to the small runs |
| 50% | the score on the frozen test set beats our last model at the same number of tokens | the owner decides within one day |

The prediction at 10% comes from smaller runs with the same data and settings (lesson 6.21, Scaling laws). Write down the range, not only the middle.

What is the 10% check worth? Suppose there is a 30% chance that something is wrong with the run, and that the check sees it. Without the rule you always pay \$101,000. With it, you pay $0.7 \times 101{,}000 + 0.3 \times 10{,}100 = 73{,}700$ on average. That saves \$27,300. The rule can also stop a good run by mistake, so make the range wide enough that a normal run stays inside it.

## 7. Two options: fixed or cheap machines

On 23 December 2026, [Together](https://www.together.ai/pricing) lists an H100 in a cluster at \$3.99 an hour on demand and \$2.00 preemptible. **Preemptible** means that the provider may take the machine back.

We assume a stop every 24 hours for the fixed cluster, and every 2 hours for the cheap one, because any of its 32 machines may go. With $C = 5$ and $R = 15$ minutes, and the exact formula with the restart included (`exact_overhead` in the code), each at its own best interval:

| | Fixed, \$3.99 | Preemptible, \$2.00 | Preemptible, slow replacement |
|---|---|---|---|
| Average gap between stops | 24 h | 2 h | 2 h |
| Time to restart | 15 min | 15 min | 2 h 15 min |
| Save every | 120 min | 35 min | 35 min |
| Total time against pure training | 1.10 times | 1.54 times | 4.18 times |
| Days | 6.0 | 8.4 | 22.9 |
| Dollars | 148,000 | 103,000 | 281,000 |

The same half price ends up 30% cheaper or 90% more expensive. What differs is how long you wait for a replacement while the other 31 machines cost money. (The last column charges for all 32, so it is slightly too high.)

Where does it turn? The cheap machines win as long as their time factor is below $1.10 \times 3.99 / 2.00 = 2.19$. With these inputs that is a restart of about 58 minutes. So **ask about the replacement time before you ask about the price.**

**The choice.** Only the fixed cluster is done within the week, so the main run goes there. The small test runs use few GPUs and have no date, so they go on preemptible machines.

**What would change the decision:** no deadline and a measured restart under 30 minutes, or a job that can go on with 31 machines while it waits for the 32nd.

### The failure plan

| What fails | What people see | Who acts |
|---|---|---|
| One machine dies | step number stands still; automatic restart from the last save on a spare | nobody, unless it happens twice in an hour |
| Loss jumps | alarm | person on duty: check the batch, then compare weights between copies |
| Second stop in an hour at the same step | restart loop | person on duty: it is not the hardware; look at the data of that step |

Without the last row, an automatic restart that meets a broken input will restart for ever.

## 8. The lab

`checkpoint_lab.py` plays the whole run many times with random stops, for several save intervals. In each round, all intervals get the *same* stop times, so no interval is lucky.

> Run it yourself: `python code/checkpoint_lab.py`

For each interval it prints the extra time by the short formula, the median and the middle 80% of the simulated runs, the cost, and the share of runs not finished in 60 days.

- **Median close to the paper column:** the short formula is good enough for this interval. If it is not close, the interval is probably too near the gap between stops.
- **Wide range:** your promise to finance should use the upper end, not the median. A short run sees few stops, so luck plays a large part.
- **"best / 4" and "best x 4" look alike:** this is the symmetry from section 3.

Then try:

```bash
python code/checkpoint_lab.py --pause 0.5 --upload 5        # save in the background
python code/checkpoint_lab.py --restart 540                 # nobody notices until morning
python code/checkpoint_lab.py --mean-gap 198                # the Llama 3 rate for 256 GPUs
python code/checkpoint_lab.py --mean-gap 2 --price 2.00 --restart 135
```

In the third case stops are rare. The best interval is now 345 minutes, and by the formula hourly saving costs 8.3% to avoid losses that are far smaller.

**What the simulation leaves out.** Its stops are independent. Real ones come in groups: a bad cable, a hot room, an update on every machine.

## 9. Where it breaks

**The checkpoint that was never loaded.** The save works every hour, and the first restart fails because the learning-rate schedule is missing. Kill the job on purpose on day one. A checkpoint is only proven when it has been loaded.

**Saves that block each other.** Many jobs share one storage system and all save on the hour. Spread the start times and measure $C$ under load.

## Exercises

**1. Another size.** A model of 3 billion weights, 500 billion tokens, 64 GPUs, 40% of the paper speed. How many GPU-hours and days? (Answer: $9 \times 10^{21}$ operations, 6,313 GPU-hours, 98.6 hours or 4.1 days)

**2. Twice the GPUs.** Our example moves from 256 to 512 GPUs at the same speed per GPU, and $C$ stays 5 minutes. What happens to $M$, $T^*$, the extra time and the number of stops? (Answer: $M$ is 12 hours, $T^*$ is 85 minutes, the extra goes from 8.3% to 11.8%, the number of stops stays about 5.5. The run ends in about half the time and costs slightly more.)

**3. Harder.** Change `simulate` so that stops come in groups: after each stop, the average gap is one hour for the next three hours, then normal again. Lengthen the normal gap so that the total number of stops stays the same. Does the best interval move? Say what you expect before you run it.

## Check yourself

<details>
<summary>Why does doubling the GPUs not double the number of failures in a run?</summary>

Stops come twice as often, but the run needs half the time. The expected number depends on the total GPU-hours. What doubles is the number of GPUs that stand still at each stop.
</details>

<details>
<summary>You do not know the time between failures, only that it is between 12 and 48 hours. Is the rule useless?</summary>

No. Take 24 hours. The interval depends on the square root, so at worst it is wrong by a factor of 1.4, and that raises a small loss by about 6%.
</details>

## Summary

- Plain training time is $6 \times$ weights $\times$ tokens, divided by the speed you really reach.
- Stops grow with GPU-hours. Save every $\sqrt{2CM}$; the loss is then about $\sqrt{2C/M}$. A guess for $M$ is good enough.
- Make the pause short, notice stops quickly, and prove that a checkpoint loads.
- Slow machines, wrong numbers and a lost data position do not stop the job, so you must look for them.
- Budget for the waste, and write the stop rule before the first dollar is spent.
- With cheap machines, the time to get a replacement decides more than the price.

**Next: [11.28 Shared Platforms and Shared GPUs](28-platforms.md).** One team had 256 GPUs to itself. Usually many teams want them at once, so who gets them, and when does it pay to build one thing for all?

## Further reading

- [The Llama 3 Herd of Models](https://arxiv.org/abs/2407.21783), section 3.3. How a very large run was kept alive.
- Aupy, Robert, Vivien and Zaidouni, [Checkpointing algorithms and fault prediction](https://arxiv.org/abs/1302.3752). Sections 2 and 3 derive the rule with every assumption stated.
- Dixit and others, [Silent Data Corruptions at Scale](https://arxiv.org/abs/2102.11245). How one wrong calculation was traced to one processor.
