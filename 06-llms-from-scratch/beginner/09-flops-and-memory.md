# 6.9 Counting the Cost: FLOPs and Memory

You have a model with 5,868,800 parameters ([lesson 6.8](08-transformer-block.md)) and a plan to train it on 300 million tokens. Will it finish tonight, and will it fit in memory? Both can be worked out on paper. This lesson shows how, and how to check the paper against the machine.

By the end you will be able to:

- count the operations of any matrix product, and derive the 2N and 6N rules from it
- add the attention term that 6N leaves out (and, optional, say when it takes over)
- turn an operation count into hours, using MFU
- add up training memory: weights, gradients, optimizer state and activations
- say what gradient checkpointing saves and what it costs (optional)

**You need:** [lesson 6.8](08-transformer-block.md) for the parameter count, and the chain rule with matrices from lesson 2.20 (The chain rule with matrices). **Time:** about 2 hours with the lab.

The code is [`code/cost_lab.py`](../code/cost_lab.py). It imports `Config`, `TinyLM` and `count_params` from [`block_lab.py`](../code/block_lab.py). Its hand sums were checked; its timing has not been run, so this lesson shows no measured speeds.

```bash
uv pip install torch
python code/cost_lab.py check      # the hand sums below, and PyTorch's own FLOP count
python code/cost_lab.py price      # the paper bill for 300M tokens
python code/cost_lab.py measure    # time 20 training steps on your machine
```

## 1. The guess that is six times too small

A first guess: each token meets each weight once, so the run needs about $N \times D$ operations, with $N$ parameters and $D$ tokens:

$$
5{,}868{,}800 \times 3 \times 10^8 = 1.76 \times 10^{15}
$$

It is almost 7 times too small. Meeting a weight costs two operations, the backward pass costs twice the forward, and attention does work that no parameter accounts for.

The unit is the **FLOP**, one floating-point operation: one addition or one multiplication. (FLOP/s, with a lower-case s, is FLOPs per second, a speed.)

## 2. One matrix product: $2mnp$

Multiply $A$, of shape $[m, n]$, by $B$, of shape $[n, p]$. The result has $m \cdot p$ entries. Each entry is a dot product of length $n$: $n$ multiplications and $n$ additions into a running total. So

$$
\text{FLOPs}(AB) = 2mnp
$$

**By hand.** $[2, 3] \times [3, 2]$: 4 entries, each with 3 multiplications and 3 additions, so 24 FLOPs, and $2 \times 2 \times 3 \times 2 = 24$. Strictly, the first addition of each entry is into zero, so a careful count is 20. Hardware fuses a multiply and an add into one step, so everyone uses $2mnp$.

```python
def matmul_flops(m, n, p):
    """[m, n] @ [n, p]: m * p outputs, each n multiplies and n adds."""
    return 2 * m * n * p
```

The rest of the lesson builds on it.

## 3. The forward pass: $2N$, plus attention

### The weights

A linear layer with a weight of shape $[d_{in}, d_{out}]$, applied to $T$ tokens, is a product $[T, d_{in}] \times [d_{in}, d_{out}]$: $2 \cdot T \cdot d_{in} \cdot d_{out}$ FLOPs. Divide by $T$: each token costs **two FLOPs for every weight in the matrix**. Add this up over every matrix and a forward pass costs $2N$ per token, where $N$ counts only weights that take part in a product.

Which weights are those? In our modern model:

- The embedding lookup is not a product. It copies a row. **Free.**
- The output layer, $[d, V]$, is a product, and it uses the same table because the weights are tied. **Counts once.**
- The norm gains multiply number by number, $d$ operations per token, not $d^2$. **Left out.**

So $N = 5{,}868{,}800 - 13 \times 256 = 5{,}865{,}472$ (13 norms of 256), and

$$
2N = 11{,}730{,}944 \text{ FLOPs per token}
$$

### Attention

Two products in attention use no weights. Counting the full $T \times T$ square, each token pays in each layer for:

- **scores**: its query against $T$ keys, $2 \cdot T \cdot d$ FLOPs over all heads
- **the weighted sum**: $T$ weights times $T$ value vectors, another $2 \cdot T \cdot d$

That is $4Td$ per layer per token. A plain matrix product computes the whole square, even though the causal mask throws half of it away; [lesson 6.15](../intermediate/15-fast-attention.md) shows kernels that skip the masked half. For our model, with 6 layers and $T = 256$:

$$
4 \times 6 \times 256 \times 256 = 1{,}572{,}864
$$

The forward pass is $11{,}730{,}944 + 1{,}572{,}864 = 13{,}303{,}808$ FLOPs per token. Attention is 11.8% of it.

In the code, `flops_per_token(cfg)` returns these parts as a dictionary, with `train` and `six_n` from the next section.

## 4. The backward pass: twice the forward

Take one layer, $Y = XW$, with $X$ of shape $[T, d_{in}]$ and $W$ of shape $[d_{in}, d_{out}]$. The forward pass is one product, $2 T d_{in} d_{out}$ FLOPs. The backward pass receives $G = \partial L / \partial Y$, of the same shape as $Y$, and must produce two things, as lesson 2.20 (The chain rule with matrices) showed:

$$
\frac{\partial L}{\partial X} = G\, W^\top \qquad \frac{\partial L}{\partial W} = X^\top G
$$

- $G W^\top$ is $[T, d_{out}] \times [d_{out}, d_{in}]$: $2 T d_{in} d_{out}$ FLOPs. It sends the gradient on to earlier layers.
- $X^\top G$ is $[d_{in}, T] \times [T, d_{out}]$: also $2 T d_{in} d_{out}$. It is what the optimizer needs.

**Two products of the same size as the forward one.** The same holds for the two attention products. So one training step costs three forward passes:

$$
\text{training FLOPs per token} = 3 \times (2N + \text{attention}) = 6N + 3 \times \text{attention}
$$

This is where **6N** comes from: $2N$ forward, $4N$ backward. Over $D$ tokens, the whole run costs about $6ND$, the number that scaling laws are built on ([lesson 6.21](../intermediate/21-scaling-laws.md)).

The PaLM paper writes the same formula as $6N + 12LHQT$, with $L$ layers, $H$ heads of size $Q$ and context $T$. Since $HQ = d$, that is $3 \times 4LdT$, our attention term times three. Kaplan and others write $2LTd$ for the forward attention, half of ours. That is what you get by counting only the keys a token may see, $T/2$ on average. Say which you use. Elementwise steps such as softmax cost a few FLOPs per value and are left out.

### By hand: the 300M-token run

$$
3 \times 13{,}303{,}808 = 39{,}911{,}424 \text{ FLOPs per token}
$$

$$
39{,}911{,}424 \times 3 \times 10^8 = 1.197 \times 10^{16} \text{ FLOPs}
$$

$6ND$ alone gives $6 \times 5{,}865{,}472 \times 3 \times 10^8 = 1.056 \times 10^{16}$, so here the attention term adds 13% on top. Our first guess, $1.76 \times 10^{15}$, was 6.8 times too small.

**The optimizer** does about a dozen operations per weight per step, against $8{,}192 \times 6N$ for a step of 8,192 tokens. It is a rounding error.

## 5. When attention takes over (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

At our size attention is a small share. That changes with context, because attention grows with $T$ per token and the weights do not. Per layer and per token:

$$
\text{weights: } 2\,(4d^2 + 3 d\, d_{ff}) \qquad \text{attention: } 4Td
$$

### By hand: a model shaped like GPT-2 XL

Take $d = 1{,}600$, 48 layers, a context of 1,024, a vocabulary of 50,257 and a SwiGLU FFN with $d_{ff} = 4{,}288$. (The real GPT-2 XL used GELU with $4d$. This is the same shape with a modern FFN.) For one row of $T = 1{,}024$ tokens, per layer:

| Part | Formula | FLOPs |
|---|---|---|
| $q$, $k$, $v$ and output projections | $2 \cdot T \cdot 4d^2 = 8Td^2$ | $2.097 \times 10^{10}$ |
| FFN, three matrices | $2 \cdot T \cdot 3 d\, d_{ff} = 6 T d\, d_{ff}$ | $4.215 \times 10^{10}$ |
| Scores and weighted sum | $4T^2 d$ | $6.71 \times 10^{9}$ |

Over 48 layers that is $48 \times 6.983 \times 10^{10} = 3.352 \times 10^{12}$. The output layer adds $2 \times 1{,}024 \times 1{,}600 \times 50{,}257 = 1.647 \times 10^{11}$. The forward pass for one row is about $3.52 \times 10^{12}$ FLOPs.

**Where is the crossover?** Set the two per-token terms equal and solve for $T$:

$$
4Td = 2\,(4d^2 + 3 d\, d_{ff}) \quad\Rightarrow\quad T = \frac{2\,(4 \times 1{,}600^2 + 3 \times 1{,}600 \times 4{,}288)}{4 \times 1{,}600} = \frac{61{,}644{,}800}{6{,}400} = 9{,}632
$$

Beyond about 9,600 tokens of context, attention costs more than all the weights of a layer. That is why long context is expensive, and why [lesson 6.17](../intermediate/17-smaller-attention.md) and [lesson 6.36](../advanced/36-hybrids.md) look for cheaper attention.

## 6. From FLOPs to hours: MFU

A chip has a **peak** speed, the FLOP/s its maker states. No real run reaches it: memory transfers, small matrices, launching each operation and waiting for data all take time. The share you actually get is the **MFU**, model FLOPs utilisation, defined in the PaLM paper:

$$
\text{MFU} = \frac{\text{tokens per second} \times \text{FLOPs per token}}{\text{peak FLOP/s}}
$$

"FLOPs per token" is the formula count of section 4, not what the machine did. Work that you redo (section 8) earns no credit, which keeps runs comparable.

So the time of a run is

$$
\text{seconds} = \frac{\text{total FLOPs}}{\text{peak} \times \text{MFU}}
$$

**Use the right peak.** NVIDIA's H100 page lists 1,979 TFLOP/s for bf16, marked "with sparsity", a special case where half the weights are zero (checked 23 December 2026). For ordinary dense matrices the number is half: about 989.5 TFLOP/s. Use the dense bf16 number.

**An example.** At an MFU of 0.3 (an example value, not a measurement) on one H100, our run takes $1.197 \times 10^{16} / (989.5 \times 10^{12} \times 0.3) = 40$ seconds. Treat that as a warning: with $d = 256$ the matrices are small, and a fast GPU spends much of its time waiting for the next small task, so the MFU will be far below what large models reach. It is unknown until you measure it.

### The honest way: measure the speed, then multiply

The FLOP count gives the shape of the bill. For the time, run 20 training steps and time them. If you measure 20,000 tokens per second (an example value), then

$$
\frac{3 \times 10^8}{20{,}000} = 15{,}000 \text{ s} = 4.2 \text{ hours}
$$

and the run finishes tonight. Turned around: to finish 300M tokens in 8 hours you need $3 \times 10^8 / 28{,}800 = 10{,}417$ tokens per second, which is $4.16 \times 10^{11}$ FLOP/s of model work.

## 7. Memory: the model state

Training keeps four things per weight. In plain float32 with AdamW:

| Kept | Bytes per weight |
|---|---|
| The weight | 4 |
| Its gradient | 4 |
| Adam's first average | 4 |
| Adam's second average | 4 |
| **Total** | **16** |

For our model: $5{,}868{,}800 \times 16 = 93{,}900{,}800$ bytes, or **93.9 MB**. (Here every weight counts, the embedding too, because each one has a gradient and two averages.) A model with 1 billion weights needs 16 GB before a single activation; 7 billion need 112 GB, more than one 80 GB GPU holds. [Lesson 6.24](../intermediate/24-many-gpus.md) splits that across GPUs.

**With 16-bit training the total does not halve.** A float32 copy of the weights stays, because small updates to a 16-bit weight are rounded away ([lesson 7.32](../../07-llm-applications/advanced/32-qlora-and-memory.md) shows how), and the two averages stay in float32 too. Two layouts are common, and they are easy to mix up:

- **The ZeRO paper's layout**: 16-bit weights (2) and gradients (2), plus a float32 copy of the weights, the first average and the second average ($4 + 4 + 4$). Total **16 bytes**, the same as plain float32.
- **A 16-bit working copy with float32 gradients**: $2 + 4 + 4 + 4 + 4 = $ **18 bytes**.

PyTorch's `autocast`, which [lesson 6.10](10-training-loop.md) uses, does neither exactly. It keeps the weights in float32 and makes a 16-bit copy of each matrix as it is used. So the model state is the float32 16 bytes, plus short-lived copies. Say which layout you counted.

## 8. Memory: activations

To compute $X^\top G$ in the backward pass, we need $X$, the input that the layer saw in the forward pass. So every layer keeps its inputs until the backward pass reaches it. These kept values are the **activations**. They grow with the number of tokens in a batch, not with the number of weights.

### By hand: one block of the modern model

Count the values kept per token. With $d = 256$, 8 heads, $d_{ff} = 704$ and context 256:

| Kept for the backward pass | Values per token |
|---|---|
| Attention norm: its input and its output (the input of $q$, $k$, $v$) | $2 \times 256$ |
| $q$, $k$ and $v$, for the gradient of the scores | $3 \times 256$ |
| Attention weights after the softmax, one row per head | $8 \times 256 = 2{,}048$ |
| Input of the output projection | 256 |
| FFN norm: input and output | $2 \times 256$ |
| FFN: gate, its SiLU, up, and their product | $4 \times 704 = 2{,}816$ |
| **Total** | **6,912** |

This is an estimate. It counts the main tensors and misses small ones, such as the scale each norm keeps for each token. The lab compares it with the real number.

Take a batch of 32 rows of 256 tokens, 8,192 tokens, in 2 bytes per value:

$$
6{,}912 \times 6 \text{ blocks} \times 2 \text{ bytes} \times 8{,}192 = 679.5 \text{ MB}
$$

The output scores add more. Each token has 4,096 scores in 16 bits, plus a 32-bit copy for the loss:

$$
8{,}192 \times 4{,}096 \times (2 + 4) = 201.3 \text{ MB}
$$

So for this batch the activations and scores, about 881 MB, are **more than nine times** the model state of 93.9 MB. When a run is out of memory, look here first.

Look again at the attention weights: $8 \times T$ values per token. Everything else in the table is fixed per token; this term grows with context. At $T = 2{,}048$ it is $8 \times 2{,}048 = 16{,}384$ values per token, more than three times the other 4,864. [Lesson 6.15](../intermediate/15-fast-attention.md) shows how fused attention avoids keeping these weights at all.

### Gradient checkpointing (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

**Gradient checkpointing** keeps only the input of each block and throws away everything inside. When the backward pass reaches a block, it runs that block forward again to rebuild its values, uses them, and drops them. Now we keep 256 values per token per block, plus the full set for the one block being rebuilt:

$$
6 \times 256 \times 2 \times 8{,}192 + 6{,}912 \times 2 \times 8{,}192 = 25.2 + 113.2 = 138.4 \text{ MB}
$$

down from 679.5 MB. The price is one more forward pass: four forwards per step instead of three, so $4 \times 13{,}303{,}808 = 53{,}215{,}232$ FLOPs per token, a third more work. Chen and others described the method in 2016 for deep networks in general. In PyTorch it is `torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)`. The PyTorch 2.16 docs recommend `use_reentrant=False` and say it should be passed explicitly (checked 23 December 2026).

Checkpointing does nothing for the 201 MB of scores. Those are cut by computing the loss in pieces, as [lesson 7.32](../../07-llm-applications/advanced/32-qlora-and-memory.md) shows.

## 9. The real tool: counting with PyTorch

PyTorch can count FLOPs itself:

```python
from torch.utils.flop_counter import FlopCounterMode

with FlopCounterMode(display=False) as counter:
    model(ids)
total = counter.get_total_flops()
```

`FlopCounterMode` records every matrix product while the code inside the `with` block runs. `python code/cost_lab.py check` uses it on one full row, for both course models, and requires that the total equals `flops_per_token(cfg)["forward"] * cfg.ctx` exactly. Then it runs a backward pass inside the counter and logs the ratio to the forward count, which section 4 says should be 3.

For memory on an NVIDIA GPU, `torch.cuda.max_memory_allocated()` reports the peak that PyTorch handed out since the last `torch.cuda.reset_peak_memory_stats()`. `nvidia-smi` shows more, because it includes memory held in reserve.

## 10. The lab: price your own run

> Run it yourself: `python code/cost_lab.py check`. Each line is a hand sum from this lesson, and the script stops at the first one that fails. The last lines compare the formula with `FlopCounterMode`.

> Run it yourself: `python code/cost_lab.py price --tokens 300e6`. It prints the parameter count, the FLOPs per token and for the whole run, the model state in the three layouts, the activations with and without checkpointing (optional, section 8), and the scores. Then try `--layers 12 --d-model 512` and `--ctx 1024`, and say which line grew and why before you look.

> Run it yourself: `python code/cost_lab.py measure --peak <your chip's dense peak>`. It trains the modern model for 3 untimed and 20 timed steps on random tokens, with a batch of 32 rows of 256. It prints tokens per second, the FLOP/s that implies, the MFU against the peak you gave, and the hours for 300M tokens. On an NVIDIA GPU it also prints the peak memory next to our sum.

Random tokens are fine: speed and memory depend on shapes, not words. The untimed steps keep start-up work out, and the script waits for the GPU before reading the clock, because GPU calls return before the work is done. Memory is read on CUDA only.

**How to read it:**

| You see | It means |
|---|---|
| Hours well under one night | You can afford three seeds instead of one |
| A low MFU on a big GPU | Expected at $d = 256$. Raise `--batch` or `--d-model`; if MFU climbs, small matrices were the limit |
| Tokens per second barely change when you double the batch | Fixed costs per step dominate, not the products |
| Measured memory close to our sum | The count is right. Small gaps are tensors we did not list |
| Measured memory far above the sum | Find the part. Common causes: scores kept in float32 twice, or an old tensor kept alive by a Python variable |
| Measured memory below the sum | Some values we counted separately are one shared tensor, or PyTorch freed them early |

## 11. Where it breaks

**1. Counting the embedding as a product.** With untied weights, the input table is a lookup and costs nothing; only the output matrix is a product. Using the full parameter count in $6N$ then overstates the cost, by a lot in a small model where the table is a big share.

**2. Forgetting attention at long context.** $6N$ alone is fine at 256 tokens and badly wrong at 16,000. Add $12 L d T$ per token.

**3. Mixing up MFU and hardware use.** With checkpointing (optional, section 8) the machine does four forwards, but MFU counts three. Code that counts the real work reports a higher number, sometimes called hardware FLOPs utilisation. Know which one a report uses.

**4. The wrong peak.** A peak "with sparsity", or for another number format, makes your MFU look half as good as it is.

**5. Memory that the sums never see.** PyTorch keeps freed memory in reserve and hands it out in fixed-size pieces. A batch that fits at step 1 may fail at step 500 because of a longer row ([lesson 7.32](../../07-llm-applications/advanced/32-qlora-and-memory.md)). Try the largest batch first.

## Exercises

**1. One product.** FLOPs of $[4, 8] \times [8, 2]$? (Answer: $2 \times 4 \times 8 \times 2 = 128$.)

**2. The GPT-2 style model.** Count its product weights and its training FLOPs per token at context 256. (Answer: $5{,}836{,}032 - 65{,}536$ positions $- 3{,}328$ norm gains $= 5{,}767{,}168$. $2N = 11{,}534{,}336$, plus attention $1{,}572{,}864$, is $13{,}107{,}200$ forward; times 3 is $39{,}321{,}600$.)

**3. Crossover for our model (optional, section 5).** At what context does attention cost as much as the weights of a modern layer? (Answer: $2\,(4 \times 256^2 + 3 \times 256 \times 704) = 1{,}605{,}632$, divided by $4 \times 256 = 1{,}024$, gives 1,568 tokens.)

**4. Fit.** With fp32 AdamW, what is the largest model whose model state fits in 24 GB, ignoring activations? (Answer: $24 \times 10^9 / 16 = 1.5$ billion weights.)

**5. Checkpointing (optional, section 8).** A run takes 6 hours without checkpointing. If speed is set by FLOPs, about how long with it? (Answer: four forwards instead of three, so about $6 \times 4/3 = 8$ hours.)

## Check yourself

<details>
<summary>Why is the backward pass about twice the forward?</summary>

For each product $Y = XW$ it computes two products of the same size: $GW^\top$ for the earlier layers and $X^\top G$ for the weight.
</details>

<details>
<summary>What does 6N leave out, and when does it matter?</summary>

The attention products, $12LdT$ per token in training. They grow with the context $T$, so they matter when it is long. (Optional, section 5: once it is a sizeable fraction of the crossover, 9,632 tokens for the GPT-2 XL shape and 1,568 for our model.)
</details>

<details>
<summary>Does training in bf16 halve the memory of the model state?</summary>

No. The optimizer averages and a float32 copy of the weights remain, so it stays at about 16 bytes per weight, or 18 in some layouts.
</details>

<details>
<summary>Your run is out of memory and the model state is only 94 MB. Where do you look?</summary>

At the activations and the scores, which grow with tokens per batch. Use a smaller batch with accumulation, compute the loss in pieces, or turn on checkpointing (optional, section 8).
</details>

## Summary

- A product $[m, n] \times [n, p]$ costs $2mnp$ FLOPs. So the forward pass costs $2N$ per token, and training $6N$, plus $12LdT$ for attention.
- Our 300M-token run needs $1.197 \times 10^{16}$ FLOPs; $6ND$ alone gives $1.056 \times 10^{16}$.
- Time is FLOPs over peak times MFU. Measure the speed.
- fp32 AdamW keeps 16 bytes per weight: 93.9 MB for our model. Activations and scores are usually larger.
- Checkpointing cuts activations by keeping only block inputs, for a third more compute. (Optional, section 8.)

**Next: [6.10 Training the Model](10-training-loop.md).** We have the price. Now we pay it: a training loop that does not shift wrong, leak validation, or blow up.

## Further reading

- Kaplan and others, [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) (2020). Section 2.1 derives the $6N$ count.
- Chowdhery and others, [*PaLM: Scaling Language Modeling with Pathways*](https://arxiv.org/abs/2204.02311) (2022). Appendix B defines MFU.
- Rajbhandari and others, [*ZeRO: Memory Optimizations Toward Training Trillion Parameter Models*](https://arxiv.org/abs/1910.02054) (2019). Section 3.1 has the 16-bytes-per-weight sum.
- Chen and others, [*Training Deep Nets with Sublinear Memory Cost*](https://arxiv.org/abs/1604.06174) (2016). Gradient checkpointing.
