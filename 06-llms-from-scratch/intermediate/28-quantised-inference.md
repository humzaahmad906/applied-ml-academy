# 6.28 Quantised Inference

A trained model is a pile of numbers in 16 bits. For answering questions, 16 bits is more than most of those numbers need. In 8 or 4 bits the model is smaller, and often faster. The hard part is repairing what the rounding breaks.

By the end you will be able to:

- say why smaller weights make text come out faster, and when they do not
- explain why activations are harder to round than weights, and three ways to deal with it
- derive the repair step of GPTQ, and work it by hand for two weights
- check a quantised model before you trust it

**You need:** [lesson 6.12](../beginner/12-kv-cache.md) for the KV cache, and [lesson 7.31](../../07-llm-applications/advanced/31-qlora-and-memory.md) for number formats, scales, blocks and NF4. **Time:** about 2 hours with the lab.

The code is [`code/quant_lab.py`](../code/quant_lab.py). Only its functions were checked, on toy inputs.

## 1. The problem

You want to run a model with 8 billion weights on a laptop. In 16 bits they take 16 GB. How fast can it write?

To make one token, the processor must read every weight from memory once. So there is a ceiling:

$$
\text{tokens per second} \le \frac{\text{memory bandwidth}}{\text{bytes of weights}}
$$

Take a bandwidth of 100 GB per second as an example value. Then $100 / 16 = 6.25$ tokens per second, however fast the chip can multiply. Lesson [6.15](15-fast-attention.md) calls this being **memory-bound**.

Now store the same weights in 4 bits plus some overhead, about 4.9 GB. The ceiling rises to $100 / 4.9 = 20.4$.

Two limits:

- **It is a ceiling.** The KV cache must be read too, and unpacking codes takes work.
- **It holds for writing one token at a time.** With a long prompt or many users, one read of the weights serves many tokens. Then multiplying becomes the limit (lesson [6.29](29-serving-internals.md)).

### The simple method, and how it fails

Take the largest absolute value, divide the range into equal steps, and round. For $b$ bits the codes run from $-(2^{b-1}-1)$ to $2^{b-1}-1$, so from -127 to 127 for 8 bits:

$$
s = \frac{\max |w|}{2^{b-1} - 1}, \qquad \text{code} = \text{round}(w / s)
$$

Try it on `[0.1, -0.2, 0.15, 10]`. The scale is $10 / 127 = 0.0787$, and the codes are `[1, -3, 2, 127]`. The value 0.1 comes back as 0.079, an error of 21%.

Remove the 10. The scale is $0.2 / 127 = 0.00157$, and the codes are `[63, -127, 95]`. (The first is exactly 63.5, so 64 is as good.) Now 0.1 comes back within 1%.

**One large value takes the precision away from all its neighbours.** Such a value is called an **outlier**. Most of this lesson is about living with outliers.

## 2. What can be rounded

A model holds three kinds of numbers when it runs, and each can be rounded separately.

| What | When it is known | Difficulty |
|---|---|---|
| **Weights** | Before anyone uses the model | Easiest. You have hours to choose the codes |
| **Activations**, the values flowing between layers | Only at run time | Harder. They change with every input, and they have outliers |
| **KV cache** | Only at run time, then kept | Harder. An error stays for the rest of the text |

**W4A16** means 4-bit weights and 16-bit activations. The codes are turned back into 16-bit numbers inside the chip, and multiplied as usual. This saves reading, but no multiplication.

**W8A8** means 8 bits for both, and it multiplies whole numbers. If $w = s_w q_w$ and $x = s_x q_x$, then

$$
\sum_i w_i x_i = s_w s_x \sum_i q_{w,i}\, q_{x,i}
$$

The sum on the right uses only integers. This also speeds up the *compute*-bound case, on chips with fast 8-bit units.

There is also **FP8**, an 8-bit float with 4 bits for the power and 3 for the digits (called E4M3). Its steps are fine near zero and coarse far away, up to a largest value of [448](https://arxiv.org/abs/2209.05433), so it copes better with outliers than int8.

## 3. Weights in groups

You met the first defence in lesson 7.31: do not share one scale across a whole matrix. Cut each row into groups of 64 or 128 weights, each with its own scale. An outlier then spoils only its own group.

```python
def absmax_scale(groups, bits):
    top = 2 ** (bits - 1) - 1                          # 127 for 8 bits, 7 for 4 bits
    return groups.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / top

def quantize_weight(w, bits=8, group_size=64):
    w = w.detach().float()
    groups = w.unflatten(-1, (-1, fit_group(w.shape[-1], group_size)))
    scale = absmax_scale(groups, bits)
    codes = torch.round(groups / scale).to(torch.int8)
    return codes.flatten(-2), scale.squeeze(-1)

def dequantize_weight(q, scale):
    group = q.shape[-1] // scale.shape[-1]
    return (q.unflatten(-1, (-1, group)) * scale.unsqueeze(-1)).flatten(-2)
```

Rounding moves a weight by at most half a step. `quant_lab.py check` tests that.

`fit_group` handles rows that do not divide evenly. Our feed-forward layer has rows of 704, and $704 / 128 = 5.5$. The function then picks the largest group that divides the row, 88.

To quantise a model, we copy it and swap every `nn.Linear` for a layer that stores codes and scales:

```python
class QuantLinear(nn.Module):
    def forward(self, x):
        weight = dequantize_weight(self.codes, self.scale).to(x.dtype)
        return nn.functional.linear(x, weight, self.bias)
```

This layer shows what rounding does to *quality*. It is not faster, because it rebuilds the full matrix on every call. Real tools unpack small pieces next to the multipliers.

### How small does our model get?

The modern model has 5,868,800 weights, or 11,737,600 bytes in 16 bits. The linear layers hold 4,816,896 of them. The other 1,051,904 are the token table, which is also the output head, and the normalisation layers. We leave those in 16 bits.

With 4 bits, groups of 64 and 16-bit scales:

| Part | Sum | Bytes |
|---|---|---|
| Codes | 4,816,896 / 2 | 2,408,448 |
| Scales | 4,816,896 / 64 x 2 | 150,528 |
| Left in 16 bits | 1,051,904 x 2 | 2,103,808 |
| **Total** | | **4,662,784** |

From 16 to 4 bits you might expect a model four times smaller. We get $11{,}737{,}600 / 4{,}662{,}784 = 2.5$ times. The token table is now almost half of the file. In a large model its share is much smaller.

## 4. Outliers in activations

For weight-only quantisation, groups solve much of the outlier problem. Activations are worse.

[LLM.int8()](https://arxiv.org/abs/2208.07339) (2022) looked at where the large values are. They sit in a few fixed **channels** (positions of the hidden vector), the same ones from layer to layer. In a model with 6.7 billion parameters, all outliers lay in 6 channels. One scale must stretch to cover those few, and the other channels are rounded to almost nothing.

There are three ways out.

**1. Take the outliers aside.** LLM.int8() finds the channels with a value above a threshold (they use 6), multiplies those in 16 bits, does the rest in 8 bits, and adds the two results. Splitting the matrix costs time.

**2. Move the problem into the weights.** This is [SmoothQuant](https://arxiv.org/abs/2211.10438). It uses a simple identity. Divide a channel of $x$ by $s_j$, multiply the matching column of $W$ by $s_j$, and nothing changes:

$$
\sum_j W_{ij}\, x_j = \sum_j (W_{ij}\, s_j)\,(x_j / s_j)
$$

Divide by the full size of the channel, and all the trouble moves into the weights. So SmoothQuant goes part of the way, with a setting $\alpha$:

$$
s_j = \frac{(\max |x_j|)^\alpha}{(\max |W_j|)^{1-\alpha}}
$$

By hand, with $\alpha = 0.5$. Two channels reach 1 and 100. The matching weight columns reach 0.5 and 0.2. Then $s = [\sqrt{1/0.5},\ \sqrt{100/0.2}] = [1.41,\ 22.4]$. Afterwards both the activations and the weights reach 0.71 and 4.47. The ratio between large and small fell from 100 to 6.3 for the activations, and rose from 2.5 to 6.3 for the weights. The division by $s$ costs nothing at run time, because it is folded into the layer before.

**3. Rotate.** Multiply the vector by a matrix that mixes all channels, so that no channel stands out. If $R$ is a rotation, then $W x = (W R^\top)(R x)$, so the output is again unchanged. A **Hadamard matrix** is handy, because it holds only +1 and -1 times one constant:

$$
\frac{1}{\sqrt 2}\begin{bmatrix}1 & 1\\ 1 & -1\end{bmatrix}\begin{bmatrix}10\\ 0.1\end{bmatrix} = \begin{bmatrix}7.142\\ 7.000\end{bmatrix}
$$

The outlier is now shared by both channels. Does it help? Try four channels, `[10, 1, -0.6, 0.6]`, with 4 bits, so codes from -7 to 7.

- **Directly.** The step is $10/7 = 1.429$ and the codes are `[7, 1, 0, 0]`. The restored vector is `[10, 1.43, 0, 0]`. Two channels are gone. The squared error is 0.904.
- **Rotated** with the 4 x 4 Hadamard matrix. The vector becomes `[5.5, 3.9, 5.5, 5.1]`. The step is $5.5/7 = 0.786$ and the codes are `[7, 5, 7, 6]`. The squared error is 0.150, and rotating back does not change it, because rotations keep lengths.

The gain comes from the smaller maximum. With $d$ channels and one lone outlier, the largest value shrinks by up to $\sqrt d$. If all channels have a similar size already, a rotation gains nothing.

[QuaRot](https://arxiv.org/abs/2404.00456) (2024) uses random Hadamard rotations to bring weights, activations and the cache to 4 bits.

## 5. GPTQ: round, then repair

Back to weights at 4 bits. So far, each weight is rounded on its own. But what matters is the *output* of the layer.

Take one row $w$ of a layer. We replace it by $w + d$. Over a set of example inputs $x$, the output changes by $d \cdot x$. The total squared error is

$$
E(d) = \sum_x (d \cdot x)^2 = d^\top H d, \qquad H = \sum_x x x^\top
$$

$H$ is a table of how strongly the inputs move together. If two inputs always rise together, an error in one weight can be cancelled by an opposite error in the other. Rounding each weight alone never uses that. [GPTQ](https://arxiv.org/abs/2210.17323) does.

**The repair.** Round weight $i$. This fixes its error $e$. All weights still to come, call them $r$, are free to move by $d_r$. Write out the error:

$$
E = H_{ii} e^2 + 2 e\, H_{ri}^\top d_r + d_r^\top H_{rr} d_r
$$

Take the derivative for $d_r$, set it to zero, and solve:

$$
2 e H_{ri} + 2 H_{rr} d_r = 0 \quad\Rightarrow\quad d_r = -e\, H_{rr}^{-1} H_{ri}
$$

### Two weights by hand

Let $w = (1.4,\ 0.3)$ with a step of 1, and $H = \begin{bmatrix}1 & 0.8\\ 0.8 & 1\end{bmatrix}$. The two inputs often move together.

**Each alone.** Round to $(1, 0)$. The errors are $d = (-0.4, -0.3)$:

$$
E = 0.16 + 0.09 + 2 \times 0.8 \times 0.12 = 0.442
$$

Both errors are negative, so they add up in the output.

**With repair.** Round the first: $1.4 \to 1$, so $e = -0.4$. The second should move by $-(-0.4) \times 0.8 / 1 = +0.32$, to 0.62. Now round it: 1. Measured from the *original* weight, the errors are $d = (-0.4, +0.7)$:

$$
E = 0.16 + 0.49 - 2 \times 0.8 \times 0.28 = 0.202
$$

The second weight moved more than twice as far, yet the output error is less than half. The errors now cancel.

![Two weights, the grid of allowed values, and ovals of equal loss](../images/gptq-valley.svg)

GPTQ does not find the best point. The point $(2, 0)$ has $d = (0.6, -0.3)$ and $E = 0.36 + 0.09 - 0.288 = 0.162$. GPTQ could not reach it, because it had already fixed the first weight at 1. It is a **greedy** method: good, quick, and not optimal.

### In code

Solving for $H_{rr}^{-1}$ again after every weight would be slow. There is a shortcut. Factor the inverse of $H$ once as $U^\top U$, with $U$ upper triangular. Then row $i$ of $U$, divided by $U_{ii}$, holds exactly the numbers $-H_{rr}^{-1} H_{ri}$ that we need.

```python
def gptq_weight(w, H, bits=4, group_size=64, damp=0.01):
    ...
    H += damp * H.diagonal().mean() * torch.eye(width, dtype=H.dtype)
    U = repair_rows(H)
    codes, scales = torch.zeros_like(w), []
    for i in range(width):
        if i % group == 0:                             # scale from the repaired weights
            scales.append(absmax_scale(w[:, i:i + group], bits))
            top = 2 ** (bits - 1) - 1
        codes[:, i] = torch.round(w[:, i] / scales[-1][:, 0]).clamp(-top, top)
        error = w[:, i] - codes[:, i] * scales[-1][:, 0]
        w[:, i:] -= torch.outer(error / U[i, i], U[i, i:])
    return codes.to(torch.int8), torch.cat(scales, dim=1).float()
```

- **All rows at once.** Every row of the matrix sees the same inputs, and so has the same $H$. One loop over the columns handles them all.
- **`damp`** adds 1% of the average diagonal to $H$, as in the paper. Without it, inputs that never vary make $H$ impossible to invert.
- **`clamp`** is needed because a repaired weight can end up outside the range that set the scale.

The inputs come from **calibration data**: a small sample of real text sent through the model. The paper uses 128 pieces of 2,048 tokens. We collect all inputs from the original model, which is a simplification. The real method goes layer by layer, so each layer sees the errors of the ones before it.

## 6. AWQ: protect the weights that matter

[AWQ](https://arxiv.org/abs/2306.00978) asks a simpler question. Which weights matter most? Those that meet large activations, because an error there is multiplied by a large number.

It uses the same identity as SmoothQuant, in the other direction. For a channel with large activations, multiply the weight column *up* before rounding, and divide the activation. The rounding error stays about the same size, and is then divided by $s$.

By hand. A group has weights $(1.0,\ 0.35)$ and the activations are $(0.1,\ 10)$. With 4 bits the step is $1/7 = 0.143$.

- **Plain.** $0.35 / 0.143 = 2.45$, code 2, restored 0.286. The error is -0.064, and it meets an activation of 10. The output is off by **-0.64**.
- **With $s = 2$ on the second weight.** $0.70 / 0.143 = 4.9$, code 5, restored $0.714 / 2 = 0.357$. The error is 0.007, and the output is off by **0.07**.

The largest weight in the group is still 1.0, so the step did not change and the first weight paid nothing. With a larger $s$ it becomes the largest, the step grows, and every other weight in the group suffers. So AWQ tries several strengths and keeps the one with the smallest output error. It uses no gradients.

GPTQ looks at how inputs move together, AWQ at how large each input is. Try both on your model and your data. If neither is good enough, you can train again, with the rounding switched on.

## 7. Quantisation-aware training

All methods so far repair a finished model. **Quantisation-aware training** (QAT) lets the model get used to rounding: it trains for a while with rounded weights in every forward pass.

There is one obstacle. Rounding is a staircase. Move a weight a little, and the rounded value does not change, so the slope is 0 and nothing learns. The way out is a deliberate lie, the **straight-through estimator** ([Bengio and others, 2013](https://arxiv.org/abs/1308.3432)): use the rounded value going forward, and pretend going backward that the rounding was not there.

```python
def fake_quantize(w, bits=4, group_size=64):
    rounded = dequantize_weight(*quantize_weight(w, bits, group_size))
    return w + (rounded - w).detach()
```

The value is `rounded`. The gradient sees only `w`, because the rest is detached. The optimizer keeps the full-precision `w`, and small updates add up there until a weight crosses to the next step.

**By hand.** Take the two weights of section 5, $(1.4,\ 0.3)$, with the same $H$. They round to $(1, 0)$, so $d = (-0.4,\ -0.3)$ and $E = 0.442$. The slope of $d^\top H d$ is $2Hd$:

$$
2 \times (-0.4 - 0.24,\ \ -0.32 - 0.3) = (-1.28,\ -1.24)
$$

One step with a learning rate of 0.1 gives $w = (1.528,\ 0.424)$. That rounds to $(2, 0)$, with $E = 0.162$, the best point, which GPTQ could not reach.

Take one more step. Now $d = (0.6,\ -0.3)$ and the slope is $(0.72,\ 0.36)$, so $w = (1.456,\ 0.388)$, which rounds to $(1, 0)$ again. A weight near an edge can jump back and forth. So let the learning rate fall to zero, and keep the checkpoint that scores best *with* rounding.

**What it costs.** You need a training run, the training data and memory for the full weights. One way to need less is to ask the unrounded model for the targets (distillation, lesson [6.26](26-distillation.md)). Google did this for Gemma 3, in [about 5,000 steps](https://developers.googleblog.com/en/gemma-3-quantized-aware-trained-state-of-the-art-ai-to-consumer-gpus/), and reports that the loss in perplexity from rounding to Q4_0 became 54% smaller. [Gemma 4](https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/) also has QAT checkpoints, since June 2026. So look for one before you train your own.

In PyTorch, [torchao](https://docs.pytorch.org/ao/stable/workflows/qat.html) swaps the layers for you. (We have not run this code. It follows the linked page, read on 23 December 2026.)

```python
from torchao.quantization import Int4WeightOnlyConfig, quantize_
from torchao.quantization.qat import QATConfig

config = Int4WeightOnlyConfig(group_size=32)
quantize_(model, QATConfig(config, step="prepare"))     # round in every forward pass
train(model)                                            # your usual loop
quantize_(model, QATConfig(config, step="convert"))     # now store real 4-bit codes
```

Train with exactly the format you will ship. A model that got used to groups of 32 has not learned to live with one scale per row. And use QAT only when the test shows that GPTQ and AWQ lose too much, most likely at 4 bits and below.

## 8. The KV cache

With long texts and many users, the cache can be larger than the weights (lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md)).

Our model stores $2 \times 6 \times 8 \times 32 = 3{,}072$ values per token, or 6,144 bytes in 16 bits. With 4 bits, and one 16-bit scale for each head's 32 values, a value costs $4 + 16/32 = 4.5$ bits. That is $3{,}072 \times 4.5 / 8 = 1{,}728$ bytes, or 3.6 times less.

Keys and values behave differently. [KIVI](https://arxiv.org/abs/2402.02750) (2024) found that keys have outliers in fixed channels, and values do not. So it gives keys one scale per *channel*, shared by several tokens, and values one scale per *token*. A per-channel scale needs a block of tokens before it can be set. KIVI therefore keeps the newest tokens in full precision and rounds them once the block is full.

A cached key is used again by every later token, and so is its error. Test with long texts.

## 9. The tools at work

| Tool | Choose it when |
|---|---|
| `llama.cpp` with GGUF files | A laptop, a processor, or a mix of processor and GPU |
| `llm-compressor`, then vLLM | A GPU server with many users |
| `bitsandbytes` | You want to train adapters on top (lesson 7.31) |

Many guides still use [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ) and [AutoAWQ](https://github.com/casper-hansen/AutoAWQ). Both were archived in 2025.

**GGUF** is the file format of `llama.cpp`. One file holds the weights, the tokenizer and the settings. Its names look like codes, and you can work them out ([source](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)):

- **Q4_K** has super-blocks of 256 weights, cut into 8 blocks of 32. Each block has a 6-bit scale and a 6-bit minimum, and the super-block has two 16-bit numbers to scale those. The sum is $256 \times 4 + 8 \times 12 + 32 = 1{,}152$ bits, or 4.5 per weight.
- **Q4_K_M** (M for medium) is a *mix*: some matrices get more bits. The [project's table](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md) gives 4.89 bits per weight for Llama 3.1 8B.

```bash
python convert_hf_to_gguf.py --outtype bf16 --outfile model-bf16.gguf path/to/model
./build/bin/llama-imatrix -m model-bf16.gguf -f calibration.txt
./build/bin/llama-quantize --imatrix imatrix.gguf model-bf16.gguf model-Q4_K_M.gguf Q4_K_M
```

The second line is optional. It measures on your text which inputs are large, as AWQ does.

For a server, GPTQ takes a few lines ([full example](https://github.com/vllm-project/llm-compressor/blob/main/examples/quantization_w4a16/llama3_example.py)):

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier

recipe = GPTQModifier(targets="Linear", scheme="W4A16", ignore=["lm_head"])
oneshot(model=model, dataset="perfectblend", splits="train[:512]", recipe=recipe,
        max_seq_length=2048, num_calibration_samples=512)
```

`ignore=["lm_head"]` leaves the output head alone, as we did. Use your own kind of text for calibration if you can. (Tool pages checked 23 December 2026.)

## 10. The lab

**What is compared.** One trained model against seven rounded copies: plain rounding with 8 and 4 bits and groups of 64 and 128, plain 4 bits with one scale per row, and GPTQ with 4 bits and both group sizes.

**On which data.** GPTQ is calibrated on 500 stories from the *training* file. All scores use 1,000 validation stories.

**Which scores.** Bits per byte, explained in lesson [6.20](20-evaluating-base-models.md), where lower is better. Every copy reads the same stories, so we take the difference per story and give a paired bootstrap range. The second score is the largest difference between any two logits on one fixed piece of text.

> Run it yourself: `python quant_lab.py lab --model ../runs/gpt2_style_seed0.pt` (from `code/`, after lesson [6.10](../beginner/10-training-loop.md))

If the 8-bit rows are clearly worse than the original, suspect a bug first. Then read on:

| You see | It means |
|---|---|
| The 4-bit range includes zero | At this size of test, you cannot tell the copy from the original |
| 4 bits is worse, and one scale per row much worse | Outliers inside rows. Smaller groups are worth their extra bits |
| GPTQ beats plain rounding, and the ranges do not touch | The inputs move together, and the repair uses it |
| GPTQ is no better | Keep plain rounding, which needs no data |
| GPTQ is worse | Too little calibration text, or text unlike the test. Try 2,000 stories |

**The logit gap** has no "good" value here. If bits per byte barely move but one logit moved a lot, find that input and read it. The gap is also the right **parity check** between two programs that hold the same quantised weights. There it should be close to zero.

## 11. Where it breaks

**1. The average hides the damage.** A quantised model can match on average text and fail on long sums, rare languages or strict output formats. Test your own task (lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)), not only bits per byte.

**2. Smaller but not faster.** If the chip has no fast path for your format, unpacking can cost more than it saves. Time it on the real machine, with the real number of users.

**3. Rounding twice.** Turning a 4-bit file into another 4-bit format adds a second error to the first. Always start from the 16-bit weights.

**4. Mixed-up names.** "4-bit" can mean NF4, Q4_K_M or W4A16 with GPTQ. Write down the format, the group size, the method and the calibration data.

## Exercises

**1. By hand.** Quantise `[0.7, -0.26, 0.12]` to 4 bits with one scale. (Answer: the scale is $0.7/7 = 0.1$, the codes are 7, -3 and 1, and the values come back as 0.7, -0.3 and 0.1.)

**2. GPTQ.** Let $w = (1.3,\ 0.4)$, a step of 1, and an off-diagonal value in $H$ of 0.5. Compare plain rounding with repair. (Answer: plain gives $(1, 0)$ and $E = 0.09 + 0.16 + 0.12 = 0.37$. With repair, the second weight moves by $0.3 \times 0.5 = 0.15$ to 0.55 and is rounded to 1. Then $E = 0.09 + 0.36 - 0.18 = 0.27$.)

**3. The cache.** Our model with 2 KV heads stores 768 values per token. How many bytes is that in 4 bits, with one 16-bit scale per 32 values? (Answer: $768 \times 4.5 / 8 = 432$ bytes, instead of 1,536.)

**4. Harder: which layers are sensitive?** Quantise one layer at a time to 4 bits, leave the rest alone, and measure bits per byte. Give the most sensitive ones 8 bits and the rest 4. Does the mix beat plain 4 bits with groups of 32 at the same size? Pick the layers on one half of the stories and report on the other half.

## Check yourself

<details>
<summary>Why can 4-bit weights speed up writing but barely speed up reading a long prompt?</summary>

Writing one token at a time is limited by reading the weights from memory, and there is less to read. A long prompt uses each weight for many tokens per read, so the multiplications are the limit, and W4A16 does not reduce those.
</details>

<details>
<summary>What do SmoothQuant, AWQ and rotations have in common?</summary>

They rewrite W x as two other factors with the same product, chosen so that rounding does less harm.
</details>

## Summary

- Writing text is usually limited by reading weights from memory. Fewer bits mean less to read.
- One outlier takes the precision away from its neighbours. Groups contain it, SmoothQuant moves it, rotations spread it.
- GPTQ rounds one weight at a time and lets the others cancel the error: $d_r = -e H_{rr}^{-1} H_{ri}$. It is greedy, not optimal.
- AWQ gives finer steps to weights that meet large activations.
- Quantisation-aware training rounds in the forward pass and ignores the rounding in the backward pass. It costs a training run.
- Check quality on held-out text and on your own task, and time it on the real machine.

**Next: [6.29 Serving Internals](29-serving-internals.md).** How one server shares its memory between many users.

## Further reading

- Frantar and others, [*GPTQ*](https://arxiv.org/abs/2210.17323) (2022). Section 3 has the full algorithm.
- Lin and others, [*AWQ*](https://arxiv.org/abs/2306.00978) (2023). Figure 2 shows the idea in one picture.
- Dettmers and others, [*LLM.int8()*](https://arxiv.org/abs/2208.07339) (2022).
- Liu and others, [*KIVI*](https://arxiv.org/abs/2402.02750) (2024).
