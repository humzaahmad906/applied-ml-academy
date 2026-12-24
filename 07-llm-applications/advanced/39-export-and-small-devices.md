# 7.39 Export and Small Devices

You want a search box inside a phone app. It must work without a network, so the embedding model has to run on the phone. In lesson 7.38, one command turned a language model into a GGUF file. This model is an encoder, and the app is not written in Python. So you export it, and everything runs. A week later, somebody types a long sentence and gets nonsense. The exporter had seen one short example, and took its length for a law.

By the end you will be able to:

- explain what an exported graph contains and what it silently loses
- check an exported file against the original, and say when a small difference matters
- choose between ONNX Runtime, Core ML, ExecuTorch and LiteRT
- prune weights, neurons, heads and layers by hand, and say which of them saves time
- work out memory and battery, and test for heat

**You need:** lessons [7.37](37-did-it-get-better.md) and [7.38](38-run-it-yourself.md) (GGUF, MLX, sizes), and [6.29](../../06-llms-from-scratch/intermediate/29-quantised-inference.md) for rounding. **Time:** about 3 hours.

The code is [`code/export_check.py`](../code/export_check.py). Its toy checks need only NumPy and PyTorch. The export of a real model has not been run, and neither has any snippet in sections 4 and 5. They follow the tools' own pages, read on 23 December 2026.

> Run it yourself: `python code/export_check.py check`

It tests the sums and the toys below, and stops at the first check that fails.

## 1. What an exported graph is

A PyTorch model is a Python program. It needs Python, PyTorch and your classes, and a phone app has none of these.

An **exported graph** is a list of operations with no Python left: multiply this by that, add this, take the largest. [In ONNX](https://onnx.ai/onnx/repo-docs/IR.html), one common format, a file holds a list of nodes in an order that can be run from top to bottom. The weights are stored next to it as constants.

### Build a recorder

How do you get such a list out of a Python function? Run the function once with a special value that writes down everything done to it. The core of ours is short:

```python
class Traced:
    def _record(self, op, value, *inputs):
        name = f"v{len(self.steps) + 1}"
        self.steps.append((name, op, inputs))
        return Traced(value, name, self.steps)

    def __mul__(self, number):
        return self._record("mul", self.value * number, self.name, number)
```

Python calls `__mul__` for `x * 2`. So each operation does its work *and* leaves a line. Try it on this function, with the example $x = (1, 2)$:

```python
def two_ways(x):
    if x.sum() > 0:
        return x * 2 + 1
    return x * -1
```

The sum is 3, so Python takes the first branch. The list is:

| Name | Operation | Inputs |
|---|---|---|
| v1 | sum | x |
| v2 | mul | x, 2 |
| v3 | add | v2, 1 |

The `if` is missing. Python decided it while we were recording, and only the chosen side left a trace.

Now replay the list with $x = (-3, 1)$. The function gives $(3, -1)$, because the sum is negative. The graph gives $(-3 \times 2 + 1,\ 1 \times 2 + 1) = (-5, 3)$. It is wrong, with no error. **A recording keeps what happened for one example.** An `if` on the data, a loop whose length depends on the data, a Python number read from a tensor: each becomes whatever it was that day.

### What PyTorch does about it

The older `torch.jit.trace` records like our toy. The newer [`torch.export`](https://docs.pytorch.org/docs/2.11/user_guide/torch_compiler/export.html) refuses: with an `if` that depends on the values, it stops with an error. The repair is to make the choice part of the graph:

```python
torch.where(x.sum() > 0, x * 2 + 1, -x)
```

Now both sides are computed and one is picked at run time. The current ONNX exporter and the tools for phones in section 5 can all start from `torch.export`. So make that step work first.

## 2. Shapes

Sizes are the next thing a recording takes for granted. Export with an example of 2 texts and 10 tokens, and `torch.export` fixes both numbers. Its graph checks them and refuses 12 tokens. Other tools may not check.

You say which sizes may change:

```python
from torch.export import Dim, export

shapes = {0: Dim("texts", max=64), 1: Dim("tokens", max=512)}
program = export(model, (example,), dynamic_shapes=(shapes,))
```

If the model turns a size into a fixed number somewhere, the export stops and says so. Use an example with at least 2 texts and 2 tokens, because a size of 1 is often treated as special. And give a true maximum: our toy has 512 positions, so 600 tokens cannot work.

### Fixed can be better

Special chips for neural networks like to know all sizes in advance. The [Core ML guide](https://apple.github.io/coremltools/docs-guides/source/flexible-inputs.html) recommends a list of allowed shapes over a free range for best speed.

The simplest form is one fixed length with padding. Take a length of 512 and a text of 40 tokens. Layers that treat each token alone do $512 / 40 = 12.8$ times the work. Attention compares every token with every other, so its table is $12.8^2 = 164$ times larger.

With the list 64, 128, 512, the same text is padded to 64. That is $64/40 = 1.6$ times, and $1.6^2 = 2.56$ times. **Look at the lengths of your real inputs, then choose a few sizes.**

## 3. The parity check

A **parity check** gives the same inputs to the old and the new model and compares the outputs.

They will not be equal to the last digit, because different programs add numbers in a different order. So how much is too much?

### From a gap to a decision

Say the model picks the label with the highest score. The two best scores are 2.31 and 2.30, so the **margin** is 0.01. The largest gap between old and new, over all scores of this input, is $g$. In the worst case the winner drops by $g$ and the second rises by $g$. So the choice cannot change as long as

$$
\text{margin} > 2g
$$

- With $g = 0.003$: $2g = 0.006$, below 0.01. The choice is safe.
- With $g = 0.02$: $2g = 0.04$. The scores may become 2.29 and 2.32, and the winner changes.

So the tolerance follows from your margins. `parity` returns the largest gap, how many first choices changed, and how many *could* change by this rule.

### Which inputs?

The example you exported with is the input most likely to work. Use others: one text and several together, the shortest and the longest you allow, a batch of mixed lengths with padding, and odd ones such as an empty text or a black picture.

**A model that writes text** needs special care. If one token differs, everything after it differs, and the comparison means nothing. So give both models the same fixed text, and compare the scores at each position. Then run the release check of lesson 7.38 on whole answers.

### What parity cannot see

Often the file is right and the app feeds it wrong. Suppose training turned a pixel value of 128 into $(128/255 - 0.5)/0.5 = 0.004$. The app sends 128. No error appears, and every answer is nonsense.

The tokenizer, the order of the colours, the size of the picture, the averaging of vectors: all of this was Python around the model. Put what you can inside the graph, as our `Embedder` does with the averaging. Test the rest in the app's own language, with a few raw inputs whose correct outputs you saved from Python.

## 4. ONNX, step by step

[ONNX Runtime](https://onnxruntime.ai/docs/tutorials/mobile/) runs ONNX files on servers, desktops, Android and iOS, and in the browser. The [export](https://docs.pytorch.org/docs/2.16/onnx_export.html) is one call:

```python
both = {0: "batch", 1: "tokens"}
torch.onnx.export(embedder, (ids, mask), "model.onnx",
                  input_names=["input_ids", "attention_mask"], output_names=["vector"],
                  dynamic_shapes=(both, both), dynamo=True)
```

`dynamo=True` chooses the exporter built on `torch.export`. It has been the default since PyTorch 2.9. `dynamic_axes`, in many guides, belongs to the older one.

Run it with a session, and compare:

```python
session = onnxruntime.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
vectors = session.run(None, {"input_ids": ids, "attention_mask": mask})[0]
```

A **provider** does the work on one kind of hardware. Check parity on the processor first. If a faster provider then fails, you know where the fault is.

Rounding to 8 bits comes *after* the parity check, or you cannot tell the two kinds of error apart. The [quantization page](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) generally recommends the dynamic kind for transformers. It needs no calibration data.

### The lab

**Compared:** an embedding model in PyTorch, the same model in ONNX with 32 bits, and in ONNX with 8 bits. **Data:** your own texts, one on each line, from two words to a few hundred. The script makes batches of 1, 2, 3 and more, so shapes keep changing. **Scores:** the largest gap, the lowest cosine between old and new vector, and for how many texts the nearest other text changed. A user of the search box would notice the last one.

> Run it yourself: `python code/export_check.py onnx sentence-transformers/all-MiniLM-L6-v2 texts.txt minilm_onnx` (it downloads the model; needs `uv pip install onnx onnxscript onnxruntime transformers`)

How to read it:

- **The 32-bit gap is tiny and no neighbour changed.** The export is right.
- **The 32-bit gap is large.** Do not go on to 8 bits. Try one text at a time. If single texts agree and batches do not, look at the padding mask.
- **32 bits is fine, and 8 bits changes some neighbours.** Read those pairs. If two texts were almost equally near, the change may do no harm. Decide with the search test of lesson [7.7](../beginner/07-embeddings.md), not with the gap.

## 5. Which format for which device?

These tools do the same three steps: take the graph, prepare it for a chip, run it from an app.

| Tool | Choose it when |
|---|---|
| **ONNX Runtime** | the same file should run on servers, desktops and phones, or the app is in C# or JavaScript |
| **Core ML** (`.mlpackage`) | the app is only for Apple devices and should use Apple's own chips |
| **ExecuTorch** (`.pte`) | your team lives in PyTorch and wants the same steps for Android, iOS and small boards |
| **LiteRT** (`.tflite`) | mostly Android, or you already have TensorFlow Lite files. LiteRT is its new name |
| **GGUF or MLX** (7.38) | a language model that writes text, in a common family |

```python
program = torch.export.export(model, (example,))

coremltools.convert(program).save("model.mlpackage")                      # Core ML

to_edge_transform_and_lower(program, partitioner=[XnnpackPartitioner()]   # ExecuTorch, for phone processors
                            ).to_executorch()                             # then write .buffer to a .pte file

litert_torch.convert(model, (example,)).export("model.tflite")            # LiteRT starts from the model itself
```

These lines follow the pages of [Core ML Tools](https://apple.github.io/coremltools/docs-guides/source/convert-pytorch-workflow.html), [ExecuTorch](https://docs.pytorch.org/executorch/stable/getting-started.html) and [LiteRT](https://ai.google.dev/edge/litert/conversion/pytorch/overview). Apple's page still calls its `torch.export` path a beta and recommends the older trace. If you do that, remember section 1.

**Why not simply export a chat model?** A model that writes needs its KV cache (lesson [6.12](../../06-llms-from-scratch/beginner/12-kv-cache.md)). The graph must take the cache as an input and give it back, with room for the longest chat. The special tools do this for you: llama.cpp, MLX, [LiteRT-LM](https://ai.google.dev/edge/litert-lm/overview), or ExecuTorch's [export for language models](https://docs.pytorch.org/executorch/stable/llm/getting-started.html).

### Two surprises on the device

**Sixteen bits.** Core ML [usually runs parts of a model in 16-bit floats](https://apple.github.io/coremltools/docs-guides/source/typed-execution.html). The largest value there is 65,504. If some layer produces 70,000, it becomes infinite, and soon everything is "not a number". Convert once with `compute_precision=ct.precision.FLOAT32`. If that repairs it, you have found the cause.

**The jump between chips.** A fast chip knows only some operations, and the rest go back to the processor. Example values: the processor needs 40 ms for the whole model, and the fast chip 4 ms. Each unknown operation costs 1 ms on the processor and two transfers of 3 ms, so 7 ms.

- One unknown operation: $4 + 7 = 11$ ms. Still much faster.
- Six of them, spread out: $4 + 6 \times 7 = 46$ ms. **Slower than the processor alone.**

So ask the tool how many pieces the graph was cut into, and replace the operation that cuts it.

## 6. Pruning: cutting parts out

Rounding makes each weight smaller. **Pruning** removes weights. In 2015, [Han and others](https://arxiv.org/abs/1506.02626) removed about 89% of the weights of a picture model (61 million down to 6.7) without losing accuracy, by cutting and training again in turns.

### Single weights

The simple rule is to set the smallest weights to zero. Take one row $w = (0.5,\ 0.2)$ and remove one. The rule removes 0.2.

But the harm depends on what the weight meets. Say the inputs are usually about $(1, 10)$. Removing 0.2 changes the output by $0.2 \times 10 = 2$. Removing 0.5 changes it by $0.5 \times 1 = 0.5$. So the *larger* weight should go. [Wanda](https://arxiv.org/abs/2306.11695) uses this score: the size of the weight times the size of its input, from a little calibration text.

### Zeros alone save nothing

You set half the weights to zero. How much faster is the model?

![A full matrix, one with zeros, and one with rows removed](../images/zeros-or-removed.svg)

An ordinary program multiplies the whole matrix. $0 \times x$ takes as long as any other product. The file is the same size too, because a zero takes 16 bits like every other weight. PyTorch's own pruning tool even makes it bigger at first: it [keeps the old weights and adds a mask](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html), until you call `prune.remove`.

To save space, you must leave the zeros out and store where they were. There are two ways, here with a share $z$ of zeros and $b$ bits per weight:

- **A mask** of 1 bit per place: $1 + (1 - z)\,b$ bits.
- **A position** of 32 bits with each weight that is left: $(1 - z)(b + 32)$ bits.

| | Full | Mask, half zeros | Positions, half zeros |
|---|---|---|---|
| 16-bit weights | 16 | $1 + 8 = 9$ | $0.5 \times 48 = 24$ |
| 4-bit weights | 4 | $1 + 2 = 3$ | $0.5 \times 36 = 18$ |

Half zeros with positions make the file *bigger*. At 16 bits, positions pay only above two thirds zeros. [Core ML](https://apple.github.io/coremltools/docs-guides/source/opt-pruning-overview.html) stores its sparse weights with such a mask.

Time is harder still. Some chips can skip zeros in one fixed pattern. [NVIDIA's](https://arxiv.org/abs/2104.08378) handle 2 zeros in every 4 neighbours, for twice the throughput. If your chip and your program have no such path, single zeros buy no speed.

> Run it yourself: `python code/export_check.py time`

It times the three matrices of the figure, in a larger size. If the first two are about equal, the zeros are not used. The third has half the work.

### Whole neurons

So remove whole rows and columns. A feed-forward layer computes $\text{down}(f(\text{up}(x)))$. One inner neuron is one row of `up` and one column of `down`. Delete both, and two smaller full matrices remain.

Which one? A neuron is weak if little goes in or little comes out:

| Neuron | Size of its row | Size of its column | Product |
|---|---|---|---|
| A | 3.0 | 0.1 | 0.3 |
| B | 1.0 | 1.0 | 1.0 |
| C | 0.5 | 4.0 | 2.0 |

A has the largest incoming weights and matters least, because nobody listens to it. `remove_neurons` uses this product.

### Heads and layers

Count before you cut. Qwen2.5-1.5B from lesson 7.38 has 28 blocks of 46,797,824 weights. In each block, 41,287,680 are in the feed-forward part and 5,507,072 in attention.

| Cut | Weights removed | Share of the model |
|---|---|---|
| a quarter of the inner neurons (2,240 of 8,960) | $28 \times 3 \times 1536 \times 2240 = 289$ million | 18.7% |
| a third of the heads (4 of 12) | $28 \times 4 \times 2 \times 1536 \times 128 = 44$ million | 2.9% |
| a quarter of the blocks (7 of 28) | $7 \times 46{,}797{,}824 = 328$ million | 21.2% |

**Heads.** An early paper found that [many heads can be removed](https://arxiv.org/abs/1905.10650) with little loss. In this model it hardly pays, because the heads hold few weights. And six query heads share one head of keys and values here, so you must take the same number from each group.

**Blocks.** Each block computes $x + f(x)$. Take it out, and $x$ goes on with the right shape. [ShortGPT](https://arxiv.org/abs/2403.03853) removes the blocks that change $x$ least. This also shrinks the KV cache: a token needs 28,672 bytes (lesson 7.38), and with 21 blocks 21,504.

At 4.89 bits per weight, the file goes from 0.94 to 0.74 GB. By the ceiling in lesson 6.29, writing could be up to $1 / (1 - 0.212) = 1.27$ times faster.

### After the cut

A pruned model is a *different* model. The parity check does not apply. Use your task test and the paired comparison from lesson 7.37.

1. Remove one candidate at a time, and measure the loss on development questions.
2. Cut the cheapest parts.
3. Train again. The [Minitron paper](https://arxiv.org/abs/2407.14679) cut a 15B model to 8B and 4B, and then trained with less than 3% of the original data, using the big model as the teacher. Lesson [6.26](../../06-llms-from-scratch/intermediate/26-distillation.md) explains that step.
4. Compare on the test set, once. Then export and round.

**Do not start here.** First look for a smaller model of the same family that somebody has already trained well. Then round it. Prune if nothing of the right size exists and you can train again.

## 7. What a phone allows

### Memory

Weights and cache of our 1.5B model take 1.06 GB (lesson 7.38). A [2024 paper on phone models](https://arxiv.org/html/2402.14905) advises that an app should use at most 10% of the memory. On a phone with 6 GB, that is 0.6 GB. Even the pruned file with its smaller cache, $0.74 + 0.09 = 0.83$ GB, is above it. A model with half a billion weights needs $0.5 \times 4.89 / 8 = 0.31$ GB.

The 10% is advice, not a limit of the system. iOS apps can [ask for a higher limit](https://developer.apple.com/documentation/bundleresources/entitlements/com.apple.developer.kernel.increased-memory-limit), but only some devices grant it, and the app must still work without it. Decide what the app does when the model does not fit.

### Battery

The same paper gives rough estimates: 0.1 joule per token for each billion weights, and about 50,000 joules in a full iPhone battery. For our model:

$$
1.544 \times 0.1 = 0.154 \text{ J per token}, \qquad 200 \text{ tokens} = 31 \text{ J} = 0.06\% \text{ of the battery}
$$

One answer is cheap. Let it run all the time at 10 tokens a second. That is 1.54 watts, so the battery lasts $50{,}000 / 1.54 \approx 32{,}500$ seconds, or 9 hours, with nothing else switched on. An assistant that answers is fine. One that reads along all day is not. (These are estimates. Measure on your phone.)

### Heat

Most phones have no fan. When it gets hot, the system slows the chips down. With 20 tokens a second when cool and 8 when hot (example values), an answer of 240 tokens takes 12 seconds in your demo and 30 for a user in the sun.

Both systems tell the app about it. iOS has a [thermal state](https://developer.apple.com/documentation/foundation/processinfo/thermalstate-swift.enum) with four steps, from nominal to critical. Android gives a [thermal headroom](https://developer.android.com/games/optimize/adpf/thermal), where 1.0 means heavy slowing. Use them: write shorter answers, wait between jobs, or stop work in the background *before* the system steps in.

**An honest speed test on a device:**

1. Take the oldest phone you support, not your own new one. Let it cool, and pull out the charger.
2. Run your real inputs one after another for 15 minutes.
3. Write down for each answer: time to the first token, tokens a second, memory, thermal state. Note the battery at the start and the end.
4. Report the first minute and the last minute separately, and the time to load the model.

If the last minute is much slower, plan with it. If the app is closed on the way, look at memory first.

## 8. Where it breaks

**1. Parity on one input.** It passes with the example from the export and fails with the first long text. Test several shapes.

**2. A fallback that nobody sees.** The tool cannot use the fast chip, and quietly runs on the processor. The answers are right, but slow. Log which chip did the work.

## Exercises

**1. By hand.** Record `two_ways` with $x = (-3, 1)$. Which steps are in the list, and what does the graph give for $(1, 2)$? (Answer: sum, and mul by -1. It gives $(-1, -2)$, and the function gives $(3, 5)$.)

**2. By hand.** The best two scores are 1.40 and 1.25, and the largest gap is 0.06. Can the first choice change? (Answer: no. The margin is 0.15, and $2 \times 0.06 = 0.12$ is smaller.)

**3. By hand.** Weights have 8 bits, and 75% are zero. How many bits per weight with a mask, and with 32-bit positions? (Answer: $1 + 0.25 \times 8 = 3$, and $0.25 \times 40 = 10$, which is more than the full 8.)

**4. By hand.** A fast chip needs 5 ms for a model, and the processor 30 ms. Each unknown operation costs 6 ms. From how many on is the processor alone faster? (Answer: $5 + 6k > 30$ gives $k > 4.17$, so from 5.)

**5. Break it.** In `make_embedder`, take the mean over all tokens, padding included. Does the parity check find the mistake? (Answer: no. Old and new model make the same mistake. It shows up only when you compare a text alone with the same text in a mixed batch, or in the search test.)

## Check yourself

<details>
<summary>The exported file agrees with PyTorch on all texts, and the app gives bad results. Where do you look?</summary>

At what the app feeds in and what it does with the output: tokenizer, special tokens, padding, scaling. Send one raw text through both sides and compare the token ids first.
</details>

## Summary

- An exported graph is a list of operations and weights. It holds what happened for one example, unless you say what may change.
- `torch.export` stops at an `if` on the data. Older tracing keeps one side of it in silence.
- Compare old and new on many shapes. A first choice is safe while its margin is more than twice the gap.
- Export, check, round, check again.
- Zeros save nothing by themselves. Removed neurons and blocks save memory and time everywhere, and then the model needs training and a real test.
- On a phone, plan with the memory of the oldest device and the speed after 15 minutes.

**Next: [7.40 Project 4: A Small Model Against a Big Prompt](40-project-small-model.md).** Can a small tuned model replace a large one with a long prompt? In the project you find out, on quality, time and cost.

## Further reading

- Liu et al., [*MobileLLM*](https://arxiv.org/abs/2402.14905) (2024). Models designed for phones from the start.
