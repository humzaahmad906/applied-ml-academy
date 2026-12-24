# 5.20 Faster Training: 16-bit and Compile

You rent a faster GPU. It does the model's work in half the time. You start the same training run, and it is only 1.25 times as fast as before.

Nothing is broken. In each step of 100 ms, the program spent 60 ms preparing the next batch and 40 ms in the model. The new GPU cut the 40 to 20. The 60 did not move, so a step now takes 80 ms. For most of that time, an expensive machine is waiting for data.

So in this lesson we measure first, and then look at three tools: faster loading, 16-bit numbers, and `torch.compile`. Each one repairs a different problem.

By the end you will be able to:

- time a training step correctly, and say whether loading or the model is the bottleneck
- explain what float16 and bfloat16 lose, and why loss scaling works
- write a 16-bit training step with gradient clipping in the right place
- say when `torch.compile` pays for itself, and what makes it compile again
- check that the fast version still gives the right answers

**You need:** the training loop ([5.6](../beginner/06-training-loop.md)) and gradient clipping ([5.18](18-broken-training.md)). A GPU helps, but the script also runs without one and skips what your machine cannot do. **Time:** about 2 hours with the lab.

## 1. The most you can gain

Let a part of the work take the share $p$ of the time, and make that part $s$ times faster. The rest stays. The new time, as a share of the old, is $(1-p) + p/s$, so the whole becomes faster by

$$
\text{speed-up} = \frac{1}{(1-p) + p/s}
$$

In our example the model takes $p = 0.4$, and the new GPU has $s = 2$: $1/(0.6 + 0.2) = 1.25$. Even with an infinitely fast GPU, the result is $1/0.6 = 1.67$. This rule is called **Amdahl's law**. Work it out *before* you spend a day on something. If a part takes 5% of the time, the best possible gain is $1/0.95 = 1.05$.

| Where the time goes | What helps | What does not |
|---|---|---|
| Reading and preparing data | workers, smaller files, preparing once | 16-bit, compile, a bigger GPU |
| Large matrix products and convolutions | 16-bit | more workers |
| Many small operations, one after the other | compile | more workers |
| Waiting caused by your own code (`.item()`, printing) | doing it less often | a bigger GPU |

## 2. Time it properly

Here is a timer that gives a wrong answer on a GPU:

```python
start = time.perf_counter()
loss = loss_fn(model(inputs), targets)
loss.backward()
seconds = time.perf_counter() - start
```

A GPU works **asynchronously**. Python puts work in a queue and goes on at once, without waiting for the result. So this code measures how long it takes to *ask* for the work. The real cost then shows up later, in some innocent line that needs a value, such as `loss.item()`. People then "optimise" that line.

The repair is to wait for the device before each look at the clock:

```python
def sync(device):
    """Wait until the device has finished everything it was given."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()
```

Three more rules for an honest time:

- **Leave out the first steps.** They include memory set-up and, with compile, the compiling itself. Report them apart.
- **Use the median**, not the mean. One pause by the operating system should not decide the result.
- **Synchronise only while measuring.** Waiting after every step costs time in a real run.

The same queue explains why `loss.item()` in every step can slow training: Python must wait there for the GPU to finish. Our `fit` from 5.6 does it for simplicity. In a run where it matters, add up `loss.detach()` on the device and call `.item()` once per epoch.

### First question: is the model waiting for data?

`loader_share` in [`code/speed_lab.py`](../code/speed_lab.py) goes through one epoch and adds up the time between "I want the next batch" and "here it is". Divide by the total and you have the share for Amdahl's law.

There is also a simpler test. Take *one* batch, keep it on the GPU, and train on it again and again. If the steps become much faster, loading was the problem.

## 3. Faster loading

By default, a `DataLoader` prepares each batch in the main program, while the model waits. With `num_workers` you start helper processes that prepare batches *during* the training step.

![Without workers loading and training alternate; with two workers the training steps follow each other](../images/loading.svg)

Take our 60 ms of loading and 40 ms of training again. With $w$ workers, a batch is ready every $60/w$ ms on average, and a step cannot be shorter than the slower side:

$$
\text{step time} \approx \max(60/w,\ 40)
$$

One worker gives 60 ms, two give 40 ms, and a third changes nothing, because now the model is the slow side. Two workers brought us from 100 to 40 ms. The faster GPU alone brought us to 80.

Workers are not free. Each is a separate process with its own memory, and it takes time to start. When the data already lies in memory as finished tensors, as our Fashion-MNIST does, sending batches between processes can cost more than it saves. Try 0, 2 and 4, and measure.

Other settings and habits:

- **`persistent_workers=True`** keeps the workers alive between epochs, instead of starting them again each time.
- **`pin_memory=True`** puts batches in memory that a CUDA GPU can copy from faster. Combined with `inputs.to(device, non_blocking=True)`, the program need not wait for the copy. Do not use `non_blocking` for copies *from* the GPU without a sync. You may read values that have not arrived yet, as PyTorch's [guide](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html) warns (checked 2026-12-23).
- **Do slow work once.** If each epoch opens huge photos and shrinks them to 224 pixels, save the small versions first.
- **Keep the `if __name__ == "__main__":` guard.** On macOS and Windows, and on Linux since Python 3.14, each worker starts by importing your script again. Without the guard, it would start the training again too.

## 4. 16 bits: what fits and what is lost

A `float32` takes 4 bytes. A 16-bit number takes 2. Half the bytes means half the traffic between memory and the chip, and many GPUs have special units that multiply 16-bit matrices faster. There are two 16-bit formats, which spend their bits differently:

| | Bits for range | Bits for precision | Largest value | Next number after 1 |
|---|---|---|---|---|
| float32 | 8 | 23 | about $3.4 \times 10^{38}$ | $1 + 2^{-23}$ |
| float16 | 5 | 10 | 65,504 | $1 + 2^{-10}$ |
| bfloat16 | 8 | 7 | about $3.4 \times 10^{38}$ | $1 + 2^{-7}$ |

**float16 has a small range.** Its smallest positive number is $2^{-24} \approx 5.96 \times 10^{-8}$. A gradient of $10^{-8}$ is less than half of that, so it is rounded to 0. The weight behind it stops learning.

**bfloat16 has little precision.** It keeps the range of float32, so $10^{-8}$ is no problem. But close to 1 its numbers are $2^{-7} = 0.0078$ apart. $1 + 2^{-9} = 1.00195$ is rounded to exactly 1.

The second fact has a serious consequence. Suppose a weight is 1.0 and the update is 0.001. In bfloat16, $1.001$ is rounded back to 1. However many such steps you take, the weight never moves. **So the weights stay in float32**, and only the calculations of the forward and backward pass use 16 bits. That is why it is called **mixed precision**.

Long sums have the same problem. Add 1 again and again in bfloat16, and the total stops at 256: near there the numbers are 2 apart, and 257 is rounded back to 256.

### Autocast chooses per operation

You do not convert anything yourself. You wrap the forward pass and the loss:

```python
with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = loss_fn(model(inputs), targets)
loss.backward()                      # outside
optimizer.step()
```

Inside, matrix products and convolutions run in 16 bits. Operations that need range or precision, such as softmax, sums and cross-entropy, run in float32. The [list](https://docs.pytorch.org/docs/2.16/amp.html) is part of the documentation (checked 2026-12-23). The backward pass stays outside. Its operations use the same types as the matching forward ones.

Older code says `torch.cuda.amp.autocast()`. That form is deprecated. Use `torch.autocast` or `torch.amp.autocast` with a device name.

**What it does to memory.** The values kept for the backward pass become half as large. One layer with 64 channels of 28 by 28, for a batch of 128, keeps $128 \times 64 \times 784 = 6.4$ million numbers: 25.7 MB in float32, 12.8 MB in 16 bits. Weights, their gradients and the optimiser's averages stay in float32. So a small model with large batches saves nearly half, and a huge model with tiny batches saves much less. Lesson [7.32](../../07-llm-applications/advanced/32-qlora-and-memory.md) does this sum for a language model.

## 5. Loss scaling, for float16 only

How do we save that gradient of $10^{-8}$? Multiply the loss by a constant $S$ before the backward pass. By the chain rule, every gradient is then multiplied by $S$ too:

$$
\frac{\partial (S \cdot L)}{\partial w} = S \cdot \frac{\partial L}{\partial w}
$$

With $S = 1024$, the value becomes $1.024 \times 10^{-5}$, which float16 can hold. After the backward pass, the finished gradients lie in float32 beside the weights. There we divide by 1024 and get $10^{-8}$ back. The update is the one we wanted, but the small numbers survived the trip.

Why not take an enormous $S$? Because of the other end of the range. PyTorch starts with $S = 65{,}536$. If somewhere in the backward pass a gradient has size 2, the scaled value is 131,072, which is above 65,504. It becomes infinity, and the update would destroy the weights.

So `GradScaler` searches for a good value during training:

1. If any gradient is infinite or NaN, skip this update and halve $S$.
2. After 2,000 good steps in a row, double $S$.

For our gradient of 2: 65,536 fails, and 32,768 fails as well, because $2 \times 32{,}768 = 65{,}536$ is still too large. 16,384 works. **Two skipped steps at the start are normal.** Skipped steps throughout the run are not. Then the gradients really explode: go back to 5.18.

### Clipping goes after unscaling

Take a gradient of (3, 4), which has length 5. We want to clip it to length 1, and the scale is 1,024.

- **Right:** divide by the scale first. The length is 5, clipping gives (0.6, 0.8), length 1.
- **Wrong:** clip the scaled gradient. Its length is 5,120. Clipping makes it 1, and *then* the scaler divides by 1,024. The update uses a gradient of length 0.00098.

The wrong version raises no error. The model hardly learns, and how badly depends on the current scale. The order is:

```python
scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

optimizer.zero_grad()
with torch.autocast("cuda", dtype=dtype):
    loss = loss_fn(model(inputs), targets)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)           # real size again
nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)               # knows that unscaling is done; skips if inf or NaN
scaler.update()
```

**bfloat16 needs no scaler**, because it has the range of float32. But the scaler does not notice by itself which type you use. It scales whatever you give it. Pass `enabled=False`, as above, or leave it out. When it is off, all its calls simply pass through, so one loop can serve both types.

**Which one?** If your GPU supports bfloat16, use it: one thing less can go wrong. Ask with `torch.cuda.is_bf16_supported()`. Use float16 with a scaler on older GPUs. On Apple's `mps`, the AMP page does not describe the support, so let the script test it.

## 6. `torch.compile`

Normally PyTorch runs one operation at a time. For `torch.relu(x * a + b)`, Python starts a multiplication, which reads all of `x` and writes a temporary result. The addition reads and writes everything again, and so does the ReLU. That is three starts and three trips through memory.

`torch.compile` watches your model once, writes down the operations as a graph, and creates new code for it. The three steps can become one that reads each number once. This joining is called **fusion**.

```python
model.compile()                      # in place
```

You will also see `model = torch.compile(model)`. That returns a wrapper, and the names in its `state_dict` then start with `_orig_mod.`, so the file does not load into a plain model. The in-place form keeps the names.

**It has to pay for itself.** Compiling happens in the first steps and can take long. Suppose, as an example, that it costs 40 seconds and shortens a step from 100 to 80 ms:

$$
40\ \text{s} \div 0.020\ \text{s} = 2{,}000 \text{ steps until break-even}
$$

Our ten epochs with 4,300 steps would win $2{,}300 \times 0.020 = 46$ seconds. A quick test with 200 steps would lose. While you hunt bugs, leave it off.

### Recompiling

The compiled code was made for certain conditions, such as the shapes it saw. When a shape changes, PyTorch may have to compile again. According to the [documentation](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html) (checked 2026-12-23), by default it notices the change and then tries to build a version that accepts varying sizes. After 8 versions of the same code, it gives up and runs that part without compiling.

You already know one changing shape: the last batch of 88 images. Set `drop_last=True` in the *training* loader. Shuffling makes sure that other images are left out each time. Never do this for validation, where every image must count. With images or texts of varying size, sort them into a few fixed sizes.

### Graph breaks

Some Python code cannot go into the graph: `print`, `.item()`, or an `if` that depends on a tensor's value. There the graph **breaks**. PyTorch compiles the part before and the part after, and runs the piece between them normally. The result is still right, but fusion stops at each break, and part of the gain is lost, without any message.

- `TORCH_LOGS="graph_breaks" python train.py` shows where and why.
- `model.compile(fullgraph=True)` turns every break into an error. Use it if you want to be sure that there are none.
- `TORCH_LOGS="recompiles" python train.py` shows each new compilation and its cause.

The usual repair is to move printing and checks out of `forward`.

There are also modes. `"default"` is the place to start. `"reduce-overhead"` lowers the cost of Python for small batches on CUDA, and uses more memory. `"max-autotune"` searches longer for fast matrix code, which only makes sense for long runs.

## 7. Is it still the same model?

16-bit and compiled code give slightly different numbers. Two checks tell you whether that matters:

**Parity on one batch.** Take the *same* weights and the *same* images in `eval()` mode. Compute the outputs in plain float32 and with the fast version. Look at the largest absolute difference, and at how many predicted classes changed.

What is "small"? Do not take a limit from a blog. Compare it with the gap that matters: the distance between the highest and second-highest logit. A difference of 0.01 changes nothing if that gap is usually 3. It matters if many images are close calls. This is why the script also counts the changed answers.

**Score over several seeds.** Parity says that one step is similar. It does not say that thousands of steps end in an equally good model. So train both versions with the same seeds and compare the validation scores. The seeds show you how much the score moves for no reason. A difference inside that spread is not evidence of harm.

## 8. The lab

**Compared:** five versions of the same training: float32, bfloat16, float16 with scaling, compiled float32, and compiled bfloat16. The model is the small residual network from [5.19](19-residual-networks.md).

**Kept honest by:**

- timing with sync, the median after the first 50 steps, and the first step reported apart
- all batches on the device beforehand, so that loading cannot hide a difference. The share of loading is measured separately
- three seeds, with the same start, the same batch order and the same learning rate for each version
- validation accuracy of all versions computed in float32

**Scores:** time per step, peak memory (CUDA only), validation accuracy, largest output difference, and share of changed answers. Read them *together*.

> Run it yourself: `python code/speed_lab.py --quick`, then `python code/speed_lab.py`. The first run tells you which versions your machine supports.

**How to read it:**

- **The share of waiting is large.** Work on loading first (section 3). Nothing else in the table will shorten your real run much.
- **16-bit is not faster.** This can easily happen here. Our images are tiny, so starting the operations costs more than the arithmetic, and 16 bits only speed up the arithmetic. Repeat with `width=128` in `build` and `largest_difference` before you decide about a bigger model. On a CPU, 16-bit can even be slower.
- **Compile helps and 16-bit does not.** Then the many small operations were the problem. The reverse points to large matrix work.
- **Compile helps, but its first step is very long.** Do the break-even sum with *your* numbers.
- **The accuracy is lower in every seed.** Do not accept it for the speed. For float16, count the skipped steps: after each one, `scaler.get_scale()` is lower than before. Then check the clipping order.
- **The accuracies overlap and few answers change.** You found nothing against the fast version. Three seeds can still miss a small loss.

## 9. Where it breaks

| Mistake | What you see | Check |
|---|---|---|
| Timing without sync | the forward pass looks almost free | add `sync` on both sides |
| Timing the first step | compile looks terrible | leave out the warm-up |
| float16 without a scaler | loss falls, then stalls, or some layers never learn | share of gradients that are exactly 0 |
| Clipping before `unscale_` | hardly any learning | print the norm that `clip_grad_norm_` returns |
| `model.half()` for training | small updates vanish | the weights must be float32 |
| Shapes that keep changing | some steps are very slow | `TORCH_LOGS="recompiles"` |

One limit of the whole lesson: **a faster step is not the goal. A good model sooner is.** If you double the batch size to fill the GPU, each second handles more images, but you take half as many steps per epoch. You may need a new learning rate, and the comparison starts again. Measure the time until a given validation score, not only images per second.

## Exercises

**1. Amdahl.** Loading takes 30 ms of a 120 ms step. Which is better: making loading free, or making the model 1.5 times as fast? (Answer: free loading gives $120 - 30 = 90$ ms. The faster model gives $30 + 90/1.5 = 90$ ms. They are equal, so take the cheaper one. Workers are usually cheaper than a GPU.)

**2. Workers.** Loading takes 150 ms per batch and the model 40 ms. How many workers do you need at least? (Answer: $150/w \le 40$ gives $w \ge 3.75$, so 4.)

**3. Scale.** The largest gradient inside the backward pass is 0.5, and the smallest that matters is $10^{-9}$. Is there a scale that saves both? (Answer: the top needs $0.5\,S < 65{,}504$, so $S = 65{,}536$ works. Then $10^{-9} \times 65{,}536 = 6.6 \times 10^{-5}$, which float16 can hold. Yes.)

**4. bfloat16 by hand.** A weight of 2 receives an update of 0.005. Would it move, if the weights were stored in bfloat16? (Answer: from 2 upwards the numbers are $2^{-6} = 0.0156$ apart. Half of that is 0.0078, and 0.005 is less. It stays at 2.)

**5. Break the graph.** Put `if x.mean() > 0: x = x * 1.0` into the `forward` of a small model. The result is the same as before. What does `fullgraph=True` do now, and how would you write it without the break? (Answer: it raises an error, because the path depends on a value. Here you simply delete the line. When the two paths really differ, compute both and choose with `torch.where`.)

**6. Harder.** Change `fit` from 5.6 to accept a `dtype`. Which three places change, and which test proves that the old behaviour stayed? (Answer: the forward pass goes into autocast, the backward pass and step go through a scaler that is enabled only for float16, and `unscale_` comes before clipping. The test: with `dtype=None`, the same seed on the CPU gives exactly the same weights as the old version.)

## Check yourself

<details>
<summary>Your GPU is busy only 30% of the time. Do you switch on 16-bit?</summary>

No. The GPU is waiting for something, most likely data. Measure the share of loading and repair that first. Faster arithmetic would only make it wait longer.
</details>

<details>
<summary>Why does float16 need loss scaling, and bfloat16 not?</summary>

float16 has 5 bits for the range, so small gradients become 0. bfloat16 has 8 bits, like float32, so they survive. What it loses is precision.
</details>

<details>
<summary>Why do the weights stay in float32?</summary>

Updates are much smaller than the weights. In 16 bits, adding a small update to a large weight is rounded back to the old weight, and learning stops.
</details>

<details>
<summary>A compiled model is slow at the end of every epoch. Why?</summary>

The last batch is smaller, and the new shape can trigger another compilation. Drop the last batch in training. For validation, keep all images.
</details>

## Summary

- Measure first. The gain is limited by the share of time that the improved part takes.
- Time with a sync on both sides, without the warm-up, and report the median.
- Workers repair loading. 16-bit repairs large matrix work and memory. Compile repairs many small operations.
- float16 loses range and needs a scaler, with unscaling before clipping. bfloat16 loses precision and needs no scaler. The weights stay in float32.
- Check parity on one batch and the score over several seeds before you trust the fast version.

**Next: [5.21 Project 3: A Trainer You Can Trust](21-project-trainer.md).** You put the last lessons together: one command that trains, resumes, tests itself and reports honestly.

## Further reading

- [PyTorch: Automatic mixed precision](https://docs.pytorch.org/docs/2.16/amp.html) and its [examples](https://docs.pytorch.org/docs/2.16/notes/amp_examples.html). Which operation uses which type, and clipping with a scaler.
- [PyTorch: Working with graph breaks](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/compile/programming_model.graph_breaks_index.html).
- [PyTorch: Performance tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html). More settings, once you know your bottleneck.
- Micikevicius et al., [*Mixed Precision Training*](https://arxiv.org/abs/1710.03740) (2017). Where loss scaling and float32 weights come from.
