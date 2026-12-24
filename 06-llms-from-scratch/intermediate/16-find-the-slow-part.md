# 6.16 Find the Slow Part: Profiling a Training Step

Take the GPT-2 style story model of Project 1 and a batch of 8 rows of 256 tokens. From [lesson 6.9](../beginner/09-flops-and-memory.md), training costs 39,321,600 FLOPs per token, so one step costs

$$
2{,}048 \times 39{,}321{,}600 = 8.05 \times 10^{10} \text{ FLOPs}
$$

Suppose your machine does $10^{11}$ FLOP/s on a large matrix product (an example speed). Then the step should take about 0.8 seconds. Your clock says 2.1. Where is the rest?

The usual answer is a guess: somebody remembers that attention is slow, spends a day on it, and the step still takes two seconds. This lesson measures instead.

By the end you will be able to:

- write down the time a step should take before you measure it
- read a profile, and tell self time from total time
- recognise six kinds of slow by their signs
- say how much a repair can win before you make it
- write a speed test that fails when the code gets slower, and not when the machine is busy

**You need:** FLOP counts from [lesson 6.9](../beginner/09-flops-and-memory.md), the training loop of [lesson 6.10](../beginner/10-training-loop.md), and the roofline and fusion of [lesson 6.15](15-fast-attention.md). **Time:** about 2.5 hours.

The code is [`code/profile_lab.py`](../code/profile_lab.py). It was tried on a laptop CPU, not on a GPU. Every time in this lesson is an example or a hand sum, not a measurement.

## 1. Write the expected time first

A profile lists hundreds of numbers, and any of them can look large. So first work out what the step should cost.

**The speed of your machine.** Time one large matrix product. A $1{,}024 \times 1{,}024$ product costs $2 \times 1{,}024^3 = 2.15 \times 10^9$ FLOPs. If it takes 21.5 ms, your machine does $10^{11}$ FLOP/s. This is close to the best it can do, because a large product is compute-bound (lesson 6.15).

**The step.** Divide:

$$
\text{expected seconds} = \frac{\text{training FLOPs per token} \times \text{tokens per step}}{\text{measured FLOP/s}} = \frac{8.05 \times 10^{10}}{10^{11}} = 0.805
$$

In code:

```python
def matmul_speed(n=1024, repeats=10, device="cpu"):
    a, b = torch.randn(n, n, device=device), torch.randn(n, n, device=device)
    return matmul_flops(n, n, n) / statistics.median(time_steps(lambda: a @ b, repeats, device=device))

def expected_step_seconds(cfg, batch, speed):
    return flops_per_token(cfg)["train"] * batch * cfg.ctx / speed
```

Now write the ratio down: $2.1 / 0.8 = 2.6$. Do not expect 1. Our products are smaller than 1,024 square, the norms and additions cost time and are not in the count, and the count includes the masked half of attention, which fused kernels skip. For a small model a ratio of several times is normal, above all on a chip with special units that make large products very fast. The ratio is a reason to look, not a grade.

> Run it yourself: `python code/profile_lab.py speed`

It logs the speed of your machine, then the expected time, the measured time and the ratio for two models: the small one that this lab profiles, and the GPT-2 style model of the opening example.

## 2. A clock you can trust

[Lesson 5.20](../../05-deep-learning-vision-rl/intermediate/20-faster-training.md) explains honest timing in full. In short:

- **Leave out the first steps.** They include start-up work, such as reserving memory.
- **Repeat, and take the middle value.** One pause by the operating system should not decide the result.
- **On a GPU, wait before you read the clock.** Python puts work in a queue and goes on. Without `torch.cuda.synchronize()` you time the asking, not the work.

The same lesson derives **Amdahl's law**. If a part takes a share $p$ of the time and becomes $s$ times faster, the whole becomes $1/((1-p) + p/s)$ times faster. We use it in section 5.

A clock tells you *that* a step is slow. The profiler tells you *where*.

## 3. The profiler

PyTorch runs a model as a list of **operators**: `aten::mm` multiplies two matrices, `aten::add_` adds in place, and so on. `torch.profiler` writes down when each one starts and ends.

It does not know what your code *means*. You add that yourself with labels:

```python
from torch.profiler import ProfilerActivity, profile, record_function, schedule

with record_function("data"):
    rows = next_batch()
with record_function("forward"):
    loss = loss_of(model, rows)
with record_function("backward"):
    loss.backward()
with record_function("optimizer"):
    optimizer.step()
```

Then record a few steps:

```python
with profile(activities=[ProfilerActivity.CPU],
             schedule=schedule(wait=1, warmup=1, active=3, repeat=1)) as prof:
    for _ in range(5):
        step()
        prof.step()

print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=10))
prof.export_chrome_trace("runs/trace.json")
```

The **schedule** ignores one step, uses one to warm up the profiler itself, and records three. `prof.step()` tells it that a step has ended.

The last line writes a **trace**, a timeline of every operator. Open [ui.perfetto.dev](https://ui.perfetto.dev) and load the file. A table tells you what is large. The timeline also shows *gaps*, times when nothing ran.

### Self time and total time

Every row has two times, and mixing them up is the most common mistake. The PyTorch [recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) says it exactly: "self cpu time excludes time spent in children operator calls, while total cpu time includes it" (read 24 December 2026).

Here is an invented profile of our 2.1-second step, for one step, in milliseconds:

| Name | Self | Total | Calls |
|---|---|---|---|
| `data` | 900 | 900 | 1 |
| `aten::mm` | 560 | 560 | 111 |
| elementwise operators (add, multiply, divide) | 230 | 230 | 420 |
| fused attention, both directions | 140 | 140 | 12 |
| GELU, both directions | 120 | 120 | 12 |
| `optimizer` and its update | 80 | 80 | 1 |
| `backward` | 40 | 740 | 1 |
| `forward` | 30 | 380 | 1 |

Add the **self** column: 2,100, the whole step. Each millisecond is counted once, so self times are shares of a whole. The **total** column adds up to more than the step, because the time of `aten::mm` is also inside `forward` and `backward`.

So use them for two different questions:

- **Total time of the labels:** which phase is slow? Here `data` 900, `forward` 380, `backward` 740, `optimizer` 80.
- **Self time of the operators:** which work is slow? `backward` has a large total and a small self time. It only calls others.

One row needs care. `data` has 900 ms of *self* time. The profiler sees PyTorch operators, and it does not see ordinary Python. When a label holds a lot of self time, the work is in Python code between the operators: a loop, a tokenizer, a list. To find the function, use Python's own profiler. Here it lists the functions of our own files, sorted by total time:

```bash
python -m cProfile -s cumtime code/profile_lab.py profile --kind tokenise | grep lab.py
```

### What the profiler costs

The profiler is itself work. The [documentation](https://docs.pytorch.org/docs/2.16/profiler.html) warns that "Enabling shape and stack tracing results in additional overhead" (read 24 December 2026). Leave `record_shapes` and `with_stack` off, unless you need to know which call of `aten::mm` is the slow one. And never quote a time from a profile as the speed of your step. Use the profile for *shares*, and the clock of section 2 for *seconds*.

### On a GPU

Add `ProfilerActivity.CUDA`. Without it you see only when Python *launched* the work, not when the GPU did it. Then a harmless line that waits for a result, such as `loss.item()`, seems to take all the time. With it, sort by the device time, and look at the row of the GPU in the timeline. Gaps mean that it waits for you.

## 4. Six kinds of slow

Each kind has its own sign and its own repair.

| Limit | Sign in the profile | Usual repair |
|---|---|---|
| **Input** | much time under `data`, and the model waits | prepare token ids once and store them, as lesson 6.10 does |
| **Python and launch overhead** | thousands of short operators; on a GPU, gaps between them | fewer and larger operations; `torch.compile` (lesson 6.15) |
| **Compute** | matrix products on top, near the speed of section 1 | nothing is broken. Use fewer FLOPs, or a faster chip |
| **Memory traffic** | elementwise work (softmax, masks, norms) large next to the products | fuse it: fused attention, `torch.compile` (lesson 6.15) |
| **Waiting** | calls of `aten::item`, and inside it `aten::_local_scalar_dense`, in every step | log every N steps |
| **Communication** | only with many GPUs: time in all-reduce | [lesson 6.24](24-many-gpus.md) |

Three of these need a little more.

**Overhead, by hand.** Starting an operator costs a fixed time, whatever its size. Say 20 microseconds, as an example. A step with 2,400 operators pays $2{,}400 \times 20 = 48{,}000$ microseconds, or 48 ms. In a step of 2 seconds nobody notices. In a step of 60 ms it is most of the time. So the same code can be fine for a large model and bad for a small one.

**Compute is the good case.** If products are on top and run near the measured speed, the machine does what you asked for. More speed must come from asking for less. That changes the model, so it needs an experiment ([lesson 6.14](14-an-experiment-that-answers.md)).

**Waiting hides on a CPU.** `.item()` turns a tensor into a Python number. On a GPU, Python must stop there until the queue is empty, so the two no longer work side by side. On a CPU there is no queue, and `.item()` takes almost no time. You can still see the *calls*. Count them, and compare with a step that you know is healthy. Some are normal: PyTorch's optimiser may read its own step counters this way.

## 5. By hand: what is worth repairing?

Go back to the invented profile. The expected compute was 0.8 s. The products and the fused attention took $560 + 140 = 700$ ms. That is close, so the machine multiplies as fast as it should. Do not touch the products.

`data` took 900 of 2,100 ms, which is 43%. Compare two repairs.

**Make the model part twice as fast**, for example with a better GPU. The model part is 57%:

$$
\frac{1}{0.43 + 0.57/2} = 1.40
$$

**Prepare the data once**, so that this part nearly vanishes:

$$
\frac{1}{0.57} = 1.75
$$

The cheap repair beats the expensive one. After it, the step takes 1.2 s and the profile is a different one. Repair one thing, measure, and look again.

When do you stop? Compute the best possible gain first. A part that takes 5% of the step can give you $1/0.95 = 1.05$ at most. If that is not worth an afternoon, leave it.

## 6. The lab: a hidden slowdown

You learn signs by being wrong a few times. So the script hides a slowdown in a training step, and you have to name it.

**The step.** A small GPT-2 style model with 2 layers, width 128, 4 heads, a vocabulary of 512 and a context of 1,024. A batch is 2 rows, and the step sends them through the model one at a time and adds up the gradients. That is **gradient accumulation**: a way to use a large batch with little memory. Each row is a *piece*.

**The planted kinds:**

| Kind | What the step does wrong |
|---|---|
| `none` | nothing |
| `tokenise` | encodes its text again in every step |
| `copy` | keeps the whole token file as a Python list, and turns it into a tensor in every step to take two rows |
| `mask` | builds the causal mask row by row in a Python loop, in every layer |
| `attention` | uses plain attention, which builds the score matrix, and not the fused one |
| `item` | logs the loss and the size of every gradient after every piece, each with `.item()` |

The heart of the script, shortened:

```python
def step():
    with record_function("data"):
        rows = make_rows(kind)
    total = torch.zeros((), device=device)
    for piece in rows.chunk(batch):
        with record_function("forward"):
            logits, _ = model(piece[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), piece[:, 1:].flatten()) / batch
        with record_function("backward"):
            loss.backward()
        total += loss.detach()               # no .item(): nothing waits here
    with record_function("optimizer"):
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
    return total
```

**What keeps it honest.** All six kinds start from the same weights and see the same tokens. So they must give the same loss, step after step, up to rounding. A slowdown changes the time and nothing else. The `check` command tests this for all kinds. The same test belongs to every speed repair you make at work: **if the loss changes, you did not make the step faster, you made a different step.**

> Run it yourself: `python code/profile_lab.py check`, then `python code/profile_lab.py profile --kind none`

The second command shows a healthy step. Keep it on your screen, because every sign is a *difference* from it. It logs four things: the share of each label, the operators started per step, the waiting calls per step, and the ten names with the most self time over the three recorded steps.

Now the hidden ones. Seeds 0 to 4 contain each kind once, in a mixed order.

> Run it yourself: `python code/profile_lab.py mystery --seed 0`. Write down a kind and the sign that gave it away. Only then run `python code/profile_lab.py answer --seed 0`.

**How to read it.** Go through the questions in this order:

1. **Is the share of `data` clearly above zero?** Then it is the input. Two kinds share this sign, and operators alone may not tell them apart, because both do their work in Python or in one large conversion. Open the timeline, or use `cProfile` as in section 3: it names the function.
2. **Has the number of operators exploded?** Then a loop starts them one by one. For `mask` you can predict it: $1{,}024$ rows $\times$ 2 layers $\times$ 2 pieces $= 4{,}096$ small writes per step, each made of several operators.
3. **Are softmax, masks and divisions suddenly near the top?** Then it is memory traffic. The score matrix is back, the one that lesson 6.15 removed.
4. **Is nothing large, but the number of waiting calls is higher?** Then it is `item`. The model has 19 tensors of weights, so 2 pieces log $2 \times (1 + 19) = 40$ numbers per step. On a CPU the time hardly moves. On a GPU the same code can leave the device idle 40 times per step.
5. **Does nothing differ from the healthy step?** Run both again. On a busy laptop shares move by several points.

If you name the wrong kind, find the line in the profile that should have told you.

## 7. Prefill against decode

So far we trained. Profile the model while it *writes*, and the picture changes. [Lesson 6.12](../beginner/12-kv-cache.md) split writing into **prefill**, where the whole prompt goes in at once, and **decode**, where one token goes in at a time. Both cost about the same number of FLOPs per token. Do they cost the same time?

Work it out for the GPT-2 style model with a full context, in 32-bit numbers. One token costs 13,107,200 FLOPs forward (lesson 6.9). Take three example speeds: $10^{11}$ FLOP/s for arithmetic, 50 GB per second for memory, and 2 microseconds to start an operator.

- **Arithmetic:** $13{,}107{,}200 / 10^{11} = 0.13$ ms.
- **Reading the weights:** $5{,}767{,}168 \times 4 = 23.1$ MB. At 50 GB per second, 0.46 ms.
- **Reading the cache:** $2 \times 6 \times 8 \times 32 \times 4 = 12{,}288$ bytes per old token, so 3.1 MB for 256 tokens, or 0.06 ms.
- **Starting operators:** if one token needs 1,000 of them, 2 ms.

The FLOPs are the smallest part but one. In decode, overhead and memory set the time. In prefill, 256 tokens share one reading of the weights and one set of launches, so per token those costs almost disappear.

> Run it yourself: `python code/profile_lab.py decode`

It logs the milliseconds and the operators per token for both phases, then the top operators. Compare the two pairs. If decode needs many more operators per token and also much more time, overhead explains a large part of it. For a model with billions of weights the overhead stays the same and the reading grows, so memory takes over. That is why servers put many users into one batch: [lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) works out the cost, and Project 3 builds such a server.

## 8. Keep it fast

You found the slow part and repaired it. Three weeks later somebody adds a helpful log line, and the step is slow again. Nobody notices, because every test still passes.

So speed needs a test too. The first idea is to save the old time and fail if the new one is longer. But no two timings are equal, so that test often fails for no reason, and people switch it off.

A better rule needs the **spread** of the baseline. Time 20 steps and sort them. The middle is the time. The spread is the distance between the slow quarter and the fast quarter, which ignores the few extreme values. Then fail only if the new middle is slower by more than *both*

- 5% of the old middle, and
- three times the spread.

```python
def is_slower(new_middle, middle, spread, tolerance=0.05):
    return new_middle - middle > max(tolerance * middle, 3 * spread)
```

**By hand.** The baseline is 100 ms with a spread of 1 ms. Three spreads are 3 ms and 5% is 5 ms, so the limit is 105 ms. On a noisy machine the spread is 4 ms. Then the limit is $100 + 12 = 112$ ms. The price: on the noisy machine, a real slowdown of 10% passes. The rule cannot find what the machine hides. To catch smaller changes, make the machine quieter or take more timings. Do not lower the limit.

> Run it yourself: `python code/profile_lab.py regression` twice, then `python code/profile_lab.py regression --kind copy`

The first call saves `runs/perf_baseline.json`. The second should pass. The third should fail and end with an error code, which is what a CI job looks at. If the second fails, something else was running during one of the two: delete the file and start again. If the third passes, look at the allowed difference in the log. Your spread is wide.

A baseline belongs to one machine. The file stores the PyTorch version, the number of threads and the platform, and the test refuses to compare with a baseline from another set-up.

## 9. Where it breaks

**Profiling the first step.** It includes start-up work, and with `torch.compile` the compiling itself. Use the schedule.

**Timing with the profiler on.** Code with many small operators looks worse than it is. Time without it.

**Reading CPU times as GPU times.** On a GPU the CPU column shows launches and waits.

**A repair that changes the loss.** "Faster" attention with a wrong mask is fast. Compare the loss on fixed weights and a fixed batch before and after.

**Profiling a toy and deploying a giant.** The kind of limit depends on the size. Overhead disappears as matrices grow, and memory for activations appears. Profile at the size you will run.

## Exercises

**1. Expected time.** The batch of the opening example doubles to 16 rows. How long should a step take at $10^{11}$ FLOP/s? (Answer: $4{,}096 \times 39{,}321{,}600 = 1.61 \times 10^{11}$ FLOPs, so 1.6 s.)

**2. Overhead.** A step starts 1,200 operators, at 20 microseconds each. When does that matter? (Answer: it costs 24 ms. In a step of 30 ms it is 80% of the time. In a step of 2 s it is 1.2%, and you leave it alone.)

**3. Amdahl.** Input takes 40% of a step. The model part becomes 2 times faster. What is the new speed-up? (Answer: $1/(0.4 + 0.6/2) = 1.43$. And with free input instead? $1/0.6 = 1.67$.)

**4. The mystery.** Run `mystery --seed 3`. Name the kind and its sign, then check with `answer --seed 3`. Do the same for the other seeds up to 4. For each one, say which repair of section 4 fits.

**5. Your own limit.** Run `regression` once and read the middle and the spread from the file. Work out the limit by hand. Why would a tolerance of 1% with no spread rule be a bad choice? (Answer: compare the spread with 1% of the middle. If two honest timings of the same code differ by more than 1%, the test fails although nothing changed. People then learn to ignore it.)

**6. Harder.** Repair the `mask` kind without changing the loss: replace the loop in `LoopMaskAttention` by one operation. Then prove it twice: `check` still passes, and the number of operators is back near the healthy step. (Answer: `torch.ones(T, T, dtype=torch.bool, device=x.device).tril()`, or `is_causal=True` and no mask at all. The second is better, because a dense mask still costs $T^2$ values to write and read.)

## Check yourself

<details>
<summary>Why do you work out the expected time before you profile?</summary>

Without it you cannot tell whether a large number is a problem. Matrix products on top are good news if they run at the speed of the machine, and bad news if they take five times longer than their FLOPs say.
</details>

<details>
<summary>The label <code>data</code> has much self time and no children. What does that tell you?</summary>

The work is not in PyTorch operators. It is Python code, which this profiler cannot see inside. Use `cProfile` to find the function.
</details>

<details>
<summary>On a GPU the profile says that <code>loss.item()</code> takes 90% of the CPU time. Is it the slow part?</summary>

Probably not. Python waits there until the GPU has finished the work before it. Record the CUDA activity and look at what the GPU did in that time. But if you call it in every step, call it less often.
</details>

<details>
<summary>A change makes the step 6% slower and the regression test passes. How can that be?</summary>

The spread of the baseline was more than 2% of the middle, so three spreads allow more than 6%. The test cannot see a change that small on this machine.
</details>

## Summary

- First the expected time: FLOPs of the step over the measured speed of a large product. Then the clock, then the profiler.
- Labels tell you which phase is slow, by total time. Operators tell you which work is slow, by self time. Self time without children is Python.
- Input, overhead, compute, memory traffic, waiting and communication have different signs and different repairs. Compute at full speed is not a problem.
- Do the Amdahl sum before a repair, and compare the loss after it.
- A speed test needs the spread of its baseline, or noise will make it fail until somebody switches it off.

**Next: [6.17 Smaller Attention: MQA, GQA, MLA and Windows](17-smaller-attention.md).** When the model writes, every new token reads the whole KV cache, and the cache grows with every token and every user. Next we make it smaller: we share keys and values between heads, compress them, and cut them off with a window.

## Further reading

- [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html). Tables, traces and schedules in short examples, also for GPUs.
- [PyTorch 2.16 profiler reference](https://docs.pytorch.org/docs/2.16/profiler.html). All options, and which of them are deprecated.
- [Perfetto: other trace formats](https://perfetto.dev/docs/getting-started/other-formats). The Perfetto viewer opens the Chrome JSON traces that PyTorch writes.
