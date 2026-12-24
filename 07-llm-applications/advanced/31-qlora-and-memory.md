# 7.31 QLoRA and Memory: What Fits on Your GPU

LoRA made the trained part small. The frozen part is still full size, and it is now most of the bill. QLoRA stores it in 4 bits per weight.

By the end you will be able to:

- say what float32, float16, bf16 and int8 can and cannot hold
- work out the 16 values of NF4, and quantize a few weights by hand
- explain why weights are quantized in small blocks, and what the blocks cost
- write a full memory sum for a training run, with the part most sums forget
- decide what to change when a run does not fit

**You need:** [lesson 7.30](30-lora.md) for LoRA and its memory sum. **Time:** about 2 hours with the lab.

The code is [`code/quantization_lab.py`](../code/quantization_lab.py). It has not been run on a model yet, so this lesson has sums and no measured results. Section 7 marks their place.

```bash
uv pip install torch transformers datasets numpy bitsandbytes accelerate
python code/quantization_lab.py check    # NF4 against hand sums and bitsandbytes
python code/quantization_lab.py sums     # the memory sums below
python code/quantization_lab.py          # everything
```

## 1. The sum that was wrong

You want to tune a 7B model on a GPU with 8 GB. You do a quick sum: 7 billion weights at 4 bits each is 3.5 GB. LoRA adds little. It fits, with room to spare.

Then the run stops with "out of memory" on the first batch.

The quick sum has two mistakes. Not every weight becomes 4 bits. And it leaves out the values the model must remember between the forward and the backward pass, which can be larger than the model. We will do the sum properly, for [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/config.json) (its settings were checked 23 December 2026).

## 2. How a number is stored

A computer stores a fraction like you write 6.02 x 10²³: a sign, a few digits, and a power that says how big it is. More bits for the **power** give a wider range. More bits for the **digits** give finer steps.

| Format | Bytes | Sign, power, digits (bits) | In short |
|---|---|---|---|
| float32 | 4 | 1, 8, 23 | Wide range, fine steps |
| float16 | 2 | 1, 5, 10 | Finer than bf16, but nothing above 65,504 |
| bf16 | 2 | 1, 8, 7 | The range of float32, with coarse steps |
| int8 | 1 | none | 256 whole numbers. It needs a scale to mean anything |
| 4-bit | 0.5 | none | 16 values. It needs a scale too |

**Why bf16 is popular for training.** Gradients can be very large or very small. In float16 they can overflow or become zero. bf16 avoids that by keeping the range of float32.

**What bf16 cannot do.** It has 7 bits for digits, so just above 1 the next number is $1 + 2^{-7} = 1.0078$. Now train a weight of 1 with an update of 0.001. The result, 1.001, is closer to 1 than to 1.0078, so it is rounded back to 1. The update is *lost*. Do it a thousand times and the weight has still not moved.

Smaller weights have finer steps, so the damage depends on the weight. Still, the rule is useful: **store frozen weights in few bits, and be careful with the weights you train.** LoRA is a good fit, because the two are kept apart.

## 3. Sixteen values

With 4 bits you can name 16 things. So we choose 16 values, and each weight is replaced by the nearest one. We store only its number in the list, from 0 to 15. That number is the **code**.

Weights are small, such as 0.03, so the list is made for the range from -1 to 1 and each group of weights gets a **scale**: its largest absolute value.

1. Divide the weights by the scale. Now all lie between -1 and 1.
2. Replace each one with the nearest of the 16 values, and store its code.
3. To use a weight, look up its value and multiply by the scale.

Which 16 values? The simple choice is even steps from -1 to 1. But the weights of a trained network are not spread evenly. They usually look like a bell curve: many near zero, few far away. Even steps spend as many values on the empty ends as on the crowded middle.

### How NF4 picks its values

**NF4** ("normal float, 4 bits") puts the values where a bell curve has its weights. It comes from the [QLoRA paper](https://arxiv.org/abs/2305.14314). The recipe in the [`bitsandbytes` library](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/main/bitsandbytes/functional.py) is short (checked 23 December 2026).

Let $Q(p)$ be the point on a standard bell curve with a share $p$ of the area to its left. So $Q(0.5) = 0$.

1. Start at $p = 0.9677$ and walk down to 0.5 in 8 equal steps. The points $Q(p)$, without the last one, are the 8 positive values.
2. Do the same in 7 equal steps, and put a minus sign in front. Those are the 7 negative values.
3. Add zero. That makes 16.
4. Divide everything by the largest, $Q(0.9677) = 1.848$, so that the list ends at 1.

Here is one value worked out. The steps on the positive side are $(0.9677 - 0.5) / 8 = 0.0585$ wide. The second point is at $0.9677 - 0.0585 = 0.9092$. A table of the bell curve gives $Q(0.9092) = 1.336$. Divide: $1.336 / 1.848 = 0.723$.

The full list, rounded:

| | | | | | | | | |
|---|---|---|---|---|---|---|---|---|
| Negative | -1 | -0.696 | -0.525 | -0.395 | -0.284 | -0.185 | -0.091 | |
| Zero and up | 0 | 0.080 | 0.161 | 0.246 | 0.338 | 0.441 | 0.563 | 0.723, 1 |

![Sixteen even steps and the 16 values of NF4 on a line from -1 to 1](../images/nf4-values.svg)

Equal steps in *probability* become unequal steps in *value*: about 0.08 apart near zero, and 0.28 or more at the ends. The two sides differ because zero takes one place, and that leaves an odd number to share.

### Four weights by hand

Take the weights 0.40, -0.06, 0.02 and -0.11. The scale is 0.40.

| Weight | Divided by 0.40 | NF4 value | Restored | Even step | Restored |
|---|---|---|---|---|---|
| 0.40 | 1 | 1 | 0.400 | 1 | 0.400 |
| -0.06 | -0.150 | -0.185 | -0.074 | -0.200 | -0.080 |
| 0.02 | 0.050 | 0.080 | 0.032 | 0.067 | 0.027 |
| -0.11 | -0.275 | -0.284 | -0.114 | -0.333 | -0.133 |

Add up the squared errors: 0.00035 for NF4 and 0.00099 for even steps. NF4 is better in total, but not for every weight. For 0.02 the even step is closer. We picked these four numbers, so they prove nothing. The lab does it for every matrix of a real model.

## 4. Blocks

Change one weight. Make the 0.40 a 4.0. The scale is now 4.0, and the other three become -0.015, 0.005 and -0.0275. The nearest value for all three is **zero**. One large weight has wiped out its neighbours.

If a whole matrix shared one scale, one unusual weight could damage millions. So the matrix is cut into **blocks** of 64 weights, each with its own scale. A large weight now spoils at most 63 others.

Small blocks cost memory, because each scale must be stored. In 32 bits, that is $32 / 64 = 0.5$ extra bits per weight, so "4-bit" is really 4.5.

**Double quantization** shrinks that. The scales are stored in 8 bits, and every 256 of them share one 32-bit number:

$$
4 + \frac{8}{64} + \frac{32}{64 \times 256} = 4 + 0.125 + 0.002 = 4.127 \text{ bits}
$$

That saves 0.373 bits per weight, which matches the 0.37 in the paper.

## 5. Build it

The 16 values, with nothing but Python's own bell curve:

```python
def nf4_values(offset=0.9677083):
    q = NormalDist().inv_cdf
    top = q(offset)
    above = [q(offset + (0.5 - offset) * i / 8) / top for i in range(8)]
    below = [-q(offset + (0.5 - offset) * i / 7) / top for i in range(7)]
    return torch.tensor(sorted(above + [0.0] + below))
```

And the quantizer:

```python
def quantize(w, values, block=64):
    flat = w.detach().float().cpu().flatten()
    fill = -len(flat) % block                                  # fill up the last block with zeros
    blocks = torch.cat([flat, torch.zeros(fill)]).view(-1, block)
    scale = blocks.abs().amax(dim=1, keepdim=True)
    ratio = blocks / scale.clamp(min=1e-12)
    borders = (values[1:] + values[:-1]) / 2                   # halfway between neighbours
    codes = torch.bucketize(ratio, borders).to(torch.uint8)
    return codes, scale

def dequantize(codes, scale, values, shape):
    return (values[codes.long()] * scale).flatten()[:shape.numel()].view(shape)
```

To find the nearest value we do not compare with all 16. We take the 15 borders between them and ask which gap the weight falls into.

One thing is easy to miss. `uint8` uses a whole byte for each code, so this saves only half of what it should. The script also has `pack`, which puts two codes in one byte: `(a << 4) | b`.

`python code/quantization_lab.py check` compares the list with the one written in `bitsandbytes`, repeats the hand examples, and, if the library is installed, quantizes the same matrix both ways and stops if more than 1 weight in 1,000 differs.

### Why you can train on top of this

Rounding has no useful slope. Move a weight a little and its code usually does not change at all. So you cannot train 4-bit weights in the normal way.

QLoRA does not try. The 4-bit weights are frozen. When a layer is used, its weights are turned back into 16-bit numbers for a moment, multiplied, and thrown away. The gradient passes *through* the layer to $A$ and $B$, which are ordinary numbers. They can also learn to correct some of the damage that the rounding did.

## 6. The full memory sum

One training step holds five things:

1. **Frozen weights**
2. **Trained weights**, their **gradients** and the **optimizer** averages
3. **Activations**, the values kept for the backward pass
4. **Scores**, one for every word in the vocabulary at every position
5. **Extras**: temporary copies, and memory the framework reserves

We use rank 16, and batches of 4 rows with 1,024 tokens, so $T = 4{,}096$ tokens.

### 1. Frozen weights

The linear layers have 6,525,288,448 of the 7,615,616,512 weights. They become 4-bit:

$$
6{,}525{,}288{,}448 \times 4.127 / 8 = 3.37 \text{ GB}
$$

The other 1,090,328,064 are almost all in two large tables: the embedding, and the output layer that turns the last hidden values into scores. By default these stay in 16 bits, which takes 2.18 GB. Together that is **5.55 GB**, not 3.5.

### 2. The trained part

From lesson 7.30: 40,370,176 numbers at 16 bytes, or **0.65 GB**.

### 3. Activations

This is the forgotten part. The gradient of a layer is $g\,x^\top$, so the backward pass needs $x$, the input from the forward pass. Every block must keep its values until the backward pass returns.

How many? For this model, a token has 3,584 hidden values, the feed-forward part has 18,944, and `k` and `v` have 512 each. For one token in one block we count:

| Kept for | Values |
|---|---|
| Two normalisation layers, their inputs | 2 x 3,584 |
| Input of `q`, `k` and `v` | 3,584 |
| `q`, `k` and `v` themselves | 3,584 + 2 x 512 |
| Input of `o_proj` | 3,584 |
| Input of `gate_proj` and `up_proj` | 3,584 |
| Inside the feed-forward part, 4 sets | 4 x 18,944 |
| **Total** | **98,304** |

With 28 blocks, 2 bytes per value and 4,096 tokens:

$$
98{,}304 \times 28 \times 2 \times 4{,}096 = 22.5 \text{ GB}
$$

Four times the size of the frozen weights. **Quantizing the model does nothing to this number.** Only fewer tokens, or the next trick, will.

**Gradient checkpointing** keeps only the input of each block and throws the rest away. When the backward pass reaches a block, it runs that block forward again. Now we keep 3,584 values per block instead of 98,304:

$$
3{,}584 \times 28 \times 2 \times 4{,}096 = 0.82 \text{ GB}
$$

plus the full set for the one block being redone, $98{,}304 \times 2 \times 4{,}096 = 0.81$ GB. The price is time: each block runs forward twice.

### 4. Scores

The vocabulary has 152,064 entries, and a simple training loop computes all of them for every token, in 16 bits. Transformers then makes a [32-bit copy](https://github.com/huggingface/transformers/blob/main/src/transformers/loss/loss_utils.py) for the loss:

$$
152{,}064 \times (2 + 4) \times 4{,}096 = 3.74 \text{ GB}
$$

You can avoid it by computing the loss in pieces. The current version of [TRL](https://github.com/huggingface/trl/blob/main/trl/trainer/sft_trainer.py) does so (both checked 23 December 2026).

### The bill

The scores and the redone block are not in memory at the same moment, so the peak counts only the larger one.

| Setting, GB | Weights | Trained part | Activations | Larger of block and scores | Peak |
|---|---|---|---|---|---|
| LoRA, 16-bit base | 15.23 | 0.65 | 22.55 | 3.74 | **42.2** |
| LoRA, 4-bit base | 5.55 | 0.65 | 22.55 | 3.74 | **32.5** |
| and checkpointing | 5.55 | 0.65 | 0.82 | 3.74 | **10.8** |
| and scores in pieces | 5.55 | 0.65 | 0.82 | 0.81 | **7.8** |

Look at the second row. Going to 4 bits alone does not get us onto a 24 GB card. Checkpointing saves twice as much as quantizing did. You need both, and most tools turn on checkpointing for you.

And the last row explains section 1. On an 8 GB card, 7.8 GB before extras leaves no room. Halve the tokens per batch, or use a smaller model.

## 7. The experiment

**1. Does NF4 beat even steps on real weights?** We take all 210 linear matrices of `SmolLM2-135M-Instruct`, quantize each with both lists, and compare the size of the error with the size of the weights. We do it with blocks of 64, blocks of 1,024, and one scale for the whole matrix. The same matrix is rounded both ways, so we compare in pairs and give a bootstrap range over the matrices.

**2. Does the error matter to the model?** A rounding error is not a wrong answer. So we put the rounded weights back in the model and measure the loss on the answers of the 300 test rows from lesson 7.29. Nothing is trained.

**3. Is the memory sum right?** We run one training step on random tokens, because memory depends on the shape and not on the words. We read the memory after loading, after the forward pass, after the backward pass and after the update, and print our sum next to it. There are four settings: full tuning, LoRA, LoRA with checkpointing, and LoRA on a 4-bit base with checkpointing.

> Run it yourself: `python code/quantization_lab.py | tee code/results/quantization_lab.txt`

### How to read what you get

| You see | It means |
|---|---|
| NF4 has a smaller error for blocks of 64, and the range excludes zero | The bell curve is a good description of these weights |
| Even steps are as good or better | These weights are not shaped like a bell curve inside a block. Look at a histogram of the scaled weights |
| The error grows a lot with one scale per matrix | A few large weights set the scale, as in section 4 |
| NF4 has a smaller error, but the loss does not differ | The gain is real for the weights, and too small to matter for this model |
| The loss is much worse for both | Do not blame the lists yet. A very small model may have less to spare than a large one |

For the memory, expect a gap, and look at *where* it is. After loading and after the update, our sum is only a count of numbers, so a large gap there means a mistake: a part you believed was frozen, or a table in 32 bits instead of 16. After the forward pass the sum is an estimate. We counted the main values, not every temporary one. Two effects can push the measured number up: PyTorch keeps some values we did not list, and it hands out memory in fixed-size pieces. If the measured number is *lower*, some values that we counted separately are one shared tensor.

`nvidia-smi` shows more again, because it includes memory that PyTorch holds in reserve. Compare your sum with `torch.cuda.max_memory_allocated()`.

## 8. The real tool

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",               # the default is "fp4"
    bnb_4bit_use_double_quant=True,          # 4.127 bits instead of 4.5
    bnb_4bit_compute_dtype=torch.bfloat16,   # the default is float32, which is slower
)
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-7B-Instruct", quantization_config=config, dtype=torch.bfloat16)
```

Then pass `model` and the `LoraConfig` from lesson 7.30 to `SFTTrainer`. TRL turns on checkpointing by default. It also stores the QLoRA adapters in bf16, which halves our 0.65 GB. That sounds like a break of the rule in section 2. It is a trade: adapter values are mostly small, where the steps of bf16 are fine.

**Where it runs.** The [`bitsandbytes` page](https://github.com/bitsandbytes-foundation/bitsandbytes) lists 4-bit QLoRA for NVIDIA and AMD GPUs, for processors, and for Apple chips with macOS 14 or later (checked 23 December 2026). Apple support is recent. If it fails on your machine, use a free Colab GPU.

## 9. Where it breaks

**1. The big tables grow.** `peft` has a helper, `prepare_model_for_kbit_training`, that turns every remaining 16-bit weight into 32 bits. For our model the two tables go from 2.18 GB to 4.36 GB. If your run needs 2 GB more than your sum, look here first.

**2. One long row.** Rows in a batch are padded to the longest one. If 3 rows have 200 tokens and one has 2,000, the batch costs $4 \times 2{,}000 = 8{,}000$ tokens. The run can work for an hour and then stop on one row. Sort the rows by length and **try the longest batch first**.

**3. Slower steps.** Turning weights back into 16 bits takes time in every layer. If the 16-bit model fits, use it.

**4. Merging into 4-bit weights.** After training you may want to add $sBA$ to $W$. If $W$ is in 4 bits, the sum must be rounded again, and small corrections can vanish in the rounding. Load the original 16-bit model and merge there. Lesson 7.36 works through an example.

**5. Fitting is not the goal.** With a tiny batch and short rows almost anything fits. But if rows are cut to save memory, the end token goes first, and lesson 7.29 showed what that does.

### What to change when it does not fit

In this order: turn on checkpointing, compute the scores in pieces, use fewer rows per batch with accumulation (lesson 7.32), quantize the base, shorten the rows without cutting answers, choose a smaller model. Lowering the rank comes last. The whole trained part is 0.65 GB.

## Exercises

**1. By hand.** Quantize 0.20, -0.05 and 0.09 with NF4. (Answer: the scale is 0.20 and the ratios are 1, -0.25 and 0.45. The nearest values are 1, -0.284 and 0.441, so the weights come back as 0.200, -0.057 and 0.088.)

**2. Blocks.** How many bits per weight do you need with blocks of 32 and no double quantization? (Answer: $4 + 32/32 = 5$.)

**3. Lost updates.** Just above 0.5, the numbers of bf16 are $2^{-8} = 0.0039$ apart. Is an update of 0.001 to a weight of 0.5 lost? (Answer: yes. It is less than half a step, 0.00195.)

**4. What fits?** With 4-bit weights, checkpointing and full scores, the fixed part is 6.20 GB. Each token costs $3{,}584 \times 28 \times 2 = 200{,}704$ bytes of activations and 912,384 bytes of scores. How many tokens per batch fit in 8 GB, without extras? (Answer: $1.80 \times 10^9 / 1{,}113{,}088 = 1{,}617$. That is one row of 1,024 tokens, not two.)

**5. Harder: other lists.** Write a list of 16 values made for the real weights of one matrix: sort its scaled weights and cut them into 16 equal groups, then take the mean of each. Does it beat NF4 on that matrix? Does it still beat NF4 on a matrix it has not seen?

## Check yourself

<details>
<summary>You quantize the base to 4 bits and still run out of memory on the first batch. Why?</summary>

Activations and scores do not depend on how the weights are stored. Turn on checkpointing and use fewer tokens per batch.
</details>

<details>
<summary>Why is a "4-bit" 7B model larger than 3.5 GB?</summary>

Each block needs a scale, and the embedding and output tables stay in 16 bits. In our sum those two tables alone take 2.18 GB.
</details>

<details>
<summary>Why not one scale for the whole matrix?</summary>

One very large weight would set the scale, and most other weights would be rounded to zero.
</details>

## Summary

- bf16 has the range of float32 and coarse steps. Small updates to large weights can be lost in it.
- NF4 is a list of 16 values, placed at even steps of probability under a bell curve. Each block of 64 weights has its own scale.
- With double quantization, a weight costs 4.127 bits. The embedding and output tables stay larger.
- Activations can be larger than the model. In our sum, checkpointing takes them from 22.5 GB to 0.8.
- Do the whole sum: weights, trained part, activations, scores. Then compare it with measured memory.

**Next: [7.32 The Training Run: Reading a Loss Curve](32-the-training-run.md).** The model fits, and the loss goes down. That does not mean it is learning what you want. We will break a run in five ways, and see which of them the loss curve hides.

## Further reading

- Dettmers and others, [*QLoRA: Efficient Finetuning of Quantized LLMs*](https://arxiv.org/abs/2305.14314) (2023). Section 3 explains NF4 and double quantization.
- [Transformers: bitsandbytes](https://huggingface.co/docs/transformers/quantization/bitsandbytes). All the settings.
- [Transformers: what uses GPU memory](https://huggingface.co/docs/transformers/model_memory_anatomy). The same kind of sum, for training every weight.
