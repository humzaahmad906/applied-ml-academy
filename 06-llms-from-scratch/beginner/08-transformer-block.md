# 6.8 The Transformer Block

You can build attention with many heads and give it a sense of order ([lesson 6.7](07-heads-and-rope.md)). That is not yet a language model. Stack attention layers on their own and two things go wrong: the stack can move information but cannot compute much with it, and once it gets deep it stops learning. This lesson adds the three parts that fix that, a feed-forward network, a residual connection and a normalisation layer, and puts them together into the block that every model in this course uses.

By the end you will be able to:

- prove by hand that averaging cannot compute a simple rule, and show how a feed-forward layer fixes it
- explain the residual stream, and why pre-norm trains where post-norm needs care
- compute LayerNorm and RMSNorm by hand (and, optional, say why the squares are summed in 32 bits)
- derive why SwiGLU uses $d_{ff} = \tfrac{8}{3}d$
- count every parameter of both course models, term by term

**You need:** [lesson 6.6](06-attention-by-hand.md), [lesson 6.7](07-heads-and-rope.md) and weight tying from [lesson 6.4](04-neural-next-token.md). Section 2 explains the residual connection that we need; lesson 5.19 (Residual Connections) shows the same idea in image networks. **Time:** about 2 hours with the lab.

The code is [`code/block_lab.py`](../code/block_lab.py). Later lessons import `Config`, `TinyLM` and `count_params` from it. Its experiment has not been run yet, so this lesson shows no results.

```bash
uv pip install torch transformers
python code/block_lab.py check    # hand sums, counts, causality, the cache, and a match with Llama
python code/block_lab.py signal   # gradient size at every depth, before training
python code/block_lab.py          # the experiment: five ways to wire a stack
```

## 1. Attention moves, but does not compute

A tiny task. The input is a row of random bits. At each position the model must output the XOR of this bit and the one before it: 1 if they differ, 0 if they are the same.

Attention takes a weighted average of value vectors. Say each bit is embedded as $e_0$ or $e_1$, and attention puts equal weight on the current and the previous position. The four cases give:

| Previous, current | Average | XOR wanted |
|---|---|---|
| 0, 0 | $e_0$ | 0 |
| 1, 1 | $e_1$ | 0 |
| 0, 1 or 1, 0 | $\tfrac12(e_0 + e_1)$ | 1 |

(The value matrix is linear and changes nothing below, so we leave it out.)

The output layer $f$ is linear too, and a linear map takes a midpoint to the midpoint: $f\big(\tfrac12(e_0 + e_1)\big) = \tfrac12 f(e_0) + \tfrac12 f(e_1)$. If the score for "1" is below some line at both ends, it is below that line in the middle. **No linear output can read XOR from an average.**

The fix is a nonlinear step after the mixing. Let $s$ be one number read from the mixed vector: 0 for $e_0$, 1 for $e_1$, 0.5 for the midpoint. Two ReLU units, $\max(0, z)$, are enough:

$$
\text{XOR} = 1 - \max(0,\ 2s - 1) - \max(0,\ 1 - 2s)
$$

Check: $s = 0$ gives $1 - 0 - 1 = 0$; $s = 1$ gives $1 - 1 - 0 = 0$; $s = 0.5$ gives $1 - 0 - 0 = 1$.

That is the job of the **feed-forward network** (FFN) in each block. It works on one position at a time: widen the vector, apply a nonlinear function to each number, narrow it back. Attention moves information *between* positions; the FFN computes *within* one.

The proof has a gap, and the lab tests it. We fixed the weights at one half. Real softmax weights depend on the query and the key, which is a nonlinear step of its own, so attention alone may manage XOR clumsily.

## 2. Depth needs a straight path

In the backward pass the gradient is multiplied by each layer's slope on its way down. Take one number per layer. If every layer multiplies the gradient by 0.05, after 12 layers we have $0.05^{12} = 2.4 \times 10^{-16}$. The first layers get no signal and never learn.

The fix is a **residual connection**: each layer *adds* to its input, $x \leftarrow x + F(x)$. One step now has slope $1 + F'$, and 12 of them give $(1 + 0.05)^{12} = 1.796$. Multiply out $(1 + a)(1 + b)\cdots$ and the first term is a plain 1: there is always one path from the loss to the first layer that passes through no layer.

### The residual stream

In a transformer there is one vector per token, $d$ numbers wide, that runs from the embedding to the output. It is called the **residual stream**. Each attention layer and each FFN *reads* the stream and *adds* its result back. Nothing overwrites it.

Two matrices per block write to the stream: the output projection of attention and the last matrix of the FFN. That shapes how we start the weights. If $2L$ writers each add an independent term with variance $v$, the stream's variance grows by $2Lv$, so deeper models start louder. GPT-2 scaled the starting weights of the writers by $1/\sqrt{N}$, with $N$ the number of residual layers. Scaling a weight by $c$ scales the variance of its output by $c^2$, so each writer adds $v/(2L)$ and the total is $v$ at any depth. Our code uses a standard deviation of $0.02/\sqrt{2L}$ for the writers: $0.02/\sqrt{12} = 0.0058$ for 6 blocks.

## 3. Where the norm goes

Each block also has a **normalisation layer**, which rescales each token's vector to a fixed size. Lesson 5.17 (Normalisation layers) covers the idea. Language models normalise each token on its own, never across the batch. The question is where the norm sits.

**Post-norm**, the 2017 design used by GPT-1, adds first and then normalises: $x \leftarrow \text{Norm}\big(x + F(x)\big)$.

**Pre-norm** normalises a copy on its way into the layer, and adds to the stream itself: $x \leftarrow x + F\big(\text{Norm}(x)\big)$.

![Two blocks side by side. In post-norm the residual path runs through a norm twice in every block. In pre-norm the path is an unbroken line, and the norms stand on the side branches.](../images/pre-post-norm.svg)

Follow the thick line: on the left it is interrupted twice in each block, on the right never.

In pre-norm the stream is a straight line. Over the whole stack,

$$
x_L = x_0 + \sum_{l=1}^{L} F_l\big(\text{Norm}(x_{l-1})\big)
$$

so the slope of $x_L$ with respect to any $x_l$ contains a plain identity, the straight path of section 2. In post-norm every path goes through a norm in every block. A norm divides by the size of its input, and its slope depends on that size, so the clean 1 is gone.

Xiong and others showed in 2020 that post-norm has large gradients near the output at the start of training, so it needs a learning-rate warm-up to stay stable. Pre-norm's gradients are well-behaved at the start, and they trained it without warm-up. GPT-2 moved to pre-norm, and nearly every model since has followed.

Pre-norm has a cost. Nothing shrinks the stream, so it grows as blocks add to it. So a **final norm** is needed after the last block, before the output layer; GPT-2 added one.

## 4. LayerNorm and RMSNorm

Both work on the $d$ numbers of one token and end with a learned gain $g$, one number per dimension. **LayerNorm** subtracts the mean $\mu$ and divides by the standard deviation (the original also adds a learned bias, which we drop):

$$
\text{LayerNorm}(x)_i = g_i \cdot \frac{x_i - \mu}{\sqrt{\tfrac{1}{d}\sum_j (x_j - \mu)^2 + \varepsilon}}
$$

**RMSNorm** skips the mean and divides by the root mean square:

$$
\text{RMSNorm}(x)_i = g_i \cdot \frac{x_i}{\sqrt{\tfrac{1}{d}\sum_j x_j^2 + \varepsilon}}
$$

The small $\varepsilon$ ($10^{-5}$ here) prevents division by zero.

### By hand

Take $x = [3, 4]$, $g = [1, 1]$, and ignore $\varepsilon$.

**RMSNorm.** The mean square is $(9 + 16)/2 = 12.5$, its root $3.5355$, so the output is $[3, 4] / 3.5355 = [0.8485,\ 1.1314]$. Its mean square is $(0.72 + 1.28)/2 = 1$.

**LayerNorm.** The mean is 3.5, so the deviations are $[-0.5, 0.5]$. The standard deviation is 0.5, so the output is $[-1, 1]$.

LayerNorm forgets the mean: $[3, 4]$ and $[103, 104]$ both become $[-1, 1]$. RMSNorm forgets only the size: $[3, 4]$ and $[30, 40]$ match, $[103, 104]$ does not.

Zhang and Sennrich proposed RMSNorm in 2019, guessing that re-centring is not needed. In their tests it matched LayerNorm and ran faster. Llama, Qwen and Mistral use it. Why the mean is not needed is not settled.

### Why the squares are summed in 32 bits (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

When we train in 16-bit numbers ([lesson 6.10](10-training-loop.md)), the norm is one of the places that can break, because it squares and adds up $d$ numbers:

- **float16 overflows.** Its largest number is 65,504. An activation of 256 squares to 65,536, which becomes infinity.
- **bf16 loses small terms.** It keeps 8 significant bits. Between 256 and 512 its numbers are 2 apart, so $256 + 1$ rounds back to 256, and small squares vanish from a large sum.

[Lesson 7.31](../../07-llm-applications/advanced/31-qlora-and-memory.md) explains these formats. So our `RMSNorm.forward` turns its input into float32 with `x.float()`, divides by the root mean square, multiplies by the gain, and turns the result back with `.to(x.dtype)`. `LayerNorm` is the same, plus one line that subtracts the mean.

## 5. The feed-forward network: GELU and SwiGLU

The GPT-2 style FFN widens to $4d$, applies GELU, and narrows back:

$$
\text{FFN}(x) = W_{down}\, \text{GELU}(W_{up}\, x), \qquad \text{GELU}(z) = z \cdot \Phi(z)
$$

$\Phi(z)$ is the share of a standard bell curve below $z$. GELU keeps a large positive number nearly as it is and sends a large negative one to nearly zero: $\text{GELU}(1) = 0.8413$ and $\text{GELU}(-1) = -0.1587$. It is a smooth ReLU.

**SwiGLU** adds a gate. It has three matrices. One projection goes through SiLU, $\text{SiLU}(z) = z \cdot \sigma(z)$, and multiplies a second projection, number by number:

$$
\text{FFN}(x) = W_{down}\Big(\text{SiLU}(W_{gate}\, x) \odot W_{up}\, x\Big)
$$

If a hidden unit has gate input 1 and up input 2, its value is $\text{SiLU}(1) \times 2 = 0.7311 \times 2 = 1.4621$. With gate input $-1$ it is $-0.2689 \times 2 = -0.5379$: the gate mostly shuts the up value off. One projection decides how much of the other gets through.

Shazeer tested these gated units inside T5 in 2020 and found them better than ReLU and GELU at equal size. He offered no theory; the paper says "we attribute their success, as all else, to divine benevolence." Llama and most models since use SwiGLU.

![Left, a feed-forward part with two matrices and GELU between them. Right, SwiGLU with three matrices: one branch is a gate that multiplies the other branch number by number.](../images/ffn-gelu-swiglu.svg)

The new part is the gate: one branch decides how much of the other gets through. The next part shows where the width 704 comes from.

### Why $d_{ff} = \tfrac{8}{3}d$

Keep the parameter count equal. GELU has two matrices of $d \times 4d$, so $8d^2$ weights. SwiGLU has three of $d \times d_{ff}$:

$$
3\, d\, d_{ff} = 8 d^2 \quad\Rightarrow\quad d_{ff} = \tfrac{8}{3} d
$$

Shazeer did the same: he reduced the hidden width by a factor of 2/3 to keep parameters and compute equal. For us $\tfrac{8}{3} \times 256 = 682.7$. Matrix hardware likes multiples of 64, so we round **up** to **704** (11 x 64). That makes the modern FFN a little larger: $3 \times 256 \times 704 = 540{,}672$ weights against $524{,}288$.

## 6. The whole model

One pre-norm block, as the code builds it:

```python
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        norm = RMSNorm if cfg.norm == "rms" else LayerNorm
        ffn = SwiGLU if cfg.ffn == "swiglu" else GeluFFN
        self.attn_norm = norm(cfg.d_model)
        self.attn = Attention(cfg)
        self.ffn_norm = norm(cfg.d_model)
        self.ffn = ffn(cfg.d_model, cfg.ffn_width)

    def forward(self, x, rope=None, past=None):
        moved, present = self.attn(self.attn_norm(x), rope, past)
        x = x + moved
        x = x + self.ffn(self.ffn_norm(x))
        return x, present
```

`TinyLM` looks up each token ($[B, T]$ ids become $[B, T, d]$), adds a learned position vector in the GPT-2 style or passes RoPE tables to attention in the modern style, runs 6 blocks, applies the final norm, and multiplies by the embedding table itself to get $[B, T, V]$ scores. No linear layer has a bias. GPT-2 had them; Llama dropped them, and so do we.

![The whole model from bottom to top: token ids, embedding table, six blocks with norm, attention, norm and feed-forward beside a straight residual path, a final norm, and scores from the same embedding table. Marks show where the GPT-2 style and the modern style differ.](../images/whole-transformer.svg)

This is every part of the model; the marks 1 to 3 are the only places where the two styles differ. Mark 1 stands twice, because the GPT-2 style adds the position above the embedding table, and RoPE works inside attention.

Read it once from bottom to top and name each part with its lesson: tokens (6.3), embedding (6.4), attention (6.6), heads and RoPE (6.7), norm and feed-forward (this lesson). Released models are built on the same drawing. [Lesson NEW-1](../intermediate/NEW-1-what-changed-since-gpt-2.md) puts six of them on it.

The forward pass also takes `cache` and `start_pos`, for [lesson 6.12](12-kv-cache.md). With `cache=[]` each layer returns its `(k, v)`, shaped `[B, n_kv_heads, T_total, d_head]`; with `None` nothing is kept. With `fused_attention=True`, attention calls PyTorch's `scaled_dot_product_attention` instead of the hand version.

## 7. Count every parameter

Every later lesson uses this count. With $V = 4{,}096$, $d = 256$, 6 blocks and context 256:

| Part | Formula | GPT-2 style | Modern |
|---|---|---|---|
| Token embedding, shared with the output | $Vd$ | 1,048,576 | 1,048,576 |
| Learned positions | $T_{ctx}\, d$ | 65,536 | 0 (RoPE has no weights) |
| Attention per block: $q$, $k$, $v$, output | $4d^2$ | 262,144 | 262,144 |
| FFN per block | $2 \cdot d \cdot 4d$ or $3 \cdot d \cdot 704$ | 524,288 | 540,672 |
| Two norms per block | $2d$ | 512 | 512 |
| **One block** | | **786,944** | **803,328** |
| Six blocks | | 4,721,664 | 4,819,968 |
| Final norm | $d$ | 256 | 256 |
| **Total** | | **5,836,032** | **5,868,800** |

GPT-2 style: $4{,}721{,}664 + 256 + 1{,}048{,}576 + 65{,}536 = 5{,}836{,}032$. Modern: $4{,}819{,}968 + 256 + 1{,}048{,}576 = 5{,}868{,}800$.

- **The FFN is two thirds of each block.** Most of the computing and most of the weights are there.
- **The embedding is 18% of the model** ($1{,}048{,}576 / 5{,}836{,}032 = 0.180$). In a large model it is a small slice. In a small one it is a big choice, which is why [lesson 6.3](03-bpe-tokenizer.md) weighed the vocabulary size and why we share the table with the output.

With 2 key and value heads ([lesson 6.17](../intermediate/17-smaller-attention.md)), $k$ and $v$ shrink to $256 \times 64$. Attention per block is $2 \times 256^2 + 2 \times 256 \times 64 = 163{,}840$, a block is 705,024, and the total is 5,278,976.

`count_params(cfg)` computes this from the formula without building the model, and returns `embedding`, `attention`, `ffn`, `norms` and `total`.

## 8. Tests, and the real tool

`python code/block_lab.py check` runs these tests for the GPT-2 style, the modern model, the modern model with 2 key and value heads, and an untied one:

1. The hand sums above: both norms of $[3, 4]$ and the three totals.
2. **Formula equals module**: `count_params` against `sum(p.numel() for p in model.parameters())`, which counts the shared table once.
3. **No look into the future**: change the tokens after position 25 and check that the scores up to 25 do not move.
4. **Cached equals uncached**: 30 tokens, then 7, then 3 one at a time with the cache, against one full pass.
5. **Fused equals hand-written**, with the same weights.
6. **The starting loss is near $\ln 4{,}096 = 8.318$** ([lesson 6.4](04-neural-next-token.md)).

The last test is the strongest. Our modern model is the Llama design: pre-norm, RMSNorm, RoPE, SwiGLU, no biases, optional shared key and value heads. So `to_llama` copies our weights into the `LlamaForCausalLM` class of Hugging Face `transformers`, with random weights and no download, and checks that both give the same scores. The copy uses `load_state_dict` in its strict default, so a missing or extra name stops the script.

Two settings are traps (transformers 5.27 docs, checked 23 December 2026):

- **`rms_norm_eps` defaults to $10^{-6}$**; ours is $10^{-5}$. Leave the default and the models differ a little everywhere. PyTorch's `nn.RMSNorm` has a third default, `eps=None`, the machine epsilon of float32 (PyTorch 2.16 docs, same day).
- **RoPE pairs.** We rotate neighbouring dimensions (0, 1), (2, 3). The Llama code in transformers rotates dimension $i$ with $i + d_{head}/2$. Both are correct, but weights made for one are wrong for the other, so `to_llama` reorders the rows of the $q$ and $k$ matrices.

> Run it yourself: `python code/block_lab.py check`. Each test prints one "ok" line, and the script stops at the first failure and names it. A failing cache test with a passing causality test usually means `start_pos` was not used for the positions.

In your own projects, use `nn.RMSNorm` and `nn.LayerNorm(d, bias=False)`. Ours exist to show the 32-bit step (the optional part of section 4).

## 9. The experiment: five ways to wire a stack

We wire the same layers five ways and see which can learn the XOR task of section 1:

- **pre**: the block of this lesson
- **post**: the norm after the addition
- **no residual**: $x \leftarrow F(\text{Norm}(x))$, nothing added back
- **no ffn**: attention only, with residuals and norms
- **no norm**: residuals, no norms inside the blocks

The model has $d = 64$, 4 heads, rows of 32 bits, RMSNorm, RoPE and SwiGLU. Each wiring trains for 500 steps of 64 random rows with AdamW at $10^{-3}$, with 2 blocks and with 12. **How it stays fair:** for a given seed every wiring starts from the same weights, sees the same rows and uses the same steps and rate. The test set is 512 rows drawn once with its own seed. The score is accuracy on the 31 positions that have a label; guessing gives 0.5. Three seeds, each printed, so you see the spread and not one lucky number.

> Run it yourself: `python code/block_lab.py signal`. No training. For a 12-block stack it prints the gradient size at the input of each block, before the first step. For "pre" the numbers should stay about level from block 12 down to block 1. A wiring whose numbers shrink by orders of magnitude towards block 1 has lost the straight path. (A jump at block 1 alone, as in "post", is only a change of scale: the embedding starts small, and the first norm makes it large.) Zeros everywhere mean something worse: the signal died on the way *up*. Without a residual, each block passes on a smaller vector than it got, until $\varepsilon$ outweighs it in the norm and nothing reaches the output.

> Run it yourself: `python code/block_lab.py`. It trains 30 small models on the processor and prints one line per depth and wiring, with three accuracies.

| You see | It means |
|---|---|
| "pre" near 1.0 at both depths | The block works; compare the rest with it |
| "no residual" near 0.5 at 12 blocks, better at 2 | Without a straight path the signal dies with depth. `signal` shows where |
| "post" fine at 2, worse or spread out at 12 | Post-norm needs care at depth. Try a warm-up and see if it recovers |
| "post" as good as "pre" at 12 | At this size and rate post-norm is fine. Xiong's warning concerns deeper models and larger rates; one toy cannot settle it |
| "no ffn" near 0.5 | Mixing alone does not compute XOR, as section 1 proved |
| "no ffn" near 1.0 | The softmax weights did the nonlinear work. Check that the weights differ for equal and unequal bits |
| "no norm" unstable at 12 | The stream grows without control inside the stack |
| Seeds disagree a lot | Add seeds before you believe a difference |

## 10. Where it breaks

**1. The norm in the wrong place.** `x = self.attn_norm(x + moved)` instead of `x = x + moved` makes a post-norm model. It runs and trains at 6 blocks, and behaves differently only at depth. Read the block line by line against the formula.

**2. No final norm.** The size of the scores then depends on how large the stream has grown, which changes with depth and during training. The starting-loss test does *not* catch it: with our small starting weights the stream starts small, so the loss still starts near $\ln V$. Compare with a known model, as `to_llama` does.

**3. A different epsilon or different RoPE pairs** when moving weights between code bases. Both give small differences that look like noise. Compare scores on one input before you trust a loaded model.

**4. Tying before initialising.** If you share the table and then initialise the weights again, the second pass can overwrite the first. Our code initialises, then ties. Check `model.head.weight is model.embed.weight`.

**5. Counting a shared matrix twice.** Summing over `named_parameters(remove_duplicate=False)` or over the state dictionary reports 6,884,608 for the GPT-2 style model, exactly 1,048,576 too many.

## Exercises

**1. By hand.** RMSNorm and LayerNorm of $[1, 2, 3]$, gain 1, no epsilon. (Answer: the mean square is $14/3$, its root 2.160, so RMSNorm gives $[0.463, 0.926, 1.389]$. LayerNorm: mean 2, standard deviation $\sqrt{2/3} = 0.816$, so $[-1.225, 0, 1.225]$.)

**2. Width.** $d_{ff}$ for SwiGLU with $d = 512$, rounded up to a multiple of 64, and the FFN weights per block? (Answer: $\tfrac{8}{3} \times 512 = 1{,}365.3$, so 1,408; then $3 \times 512 \times 1{,}408 = 2{,}162{,}688$.)

**3. Count.** The GPT-2 style model with untied embeddings? (Answer: $5{,}836{,}032 + 1{,}048{,}576 = 6{,}884{,}608$.)

**4. XOR with one GELU.** Section 1 used two ReLU units. Can one GELU unit, with a weight and bias before it and after it, separate $s = 0.5$ from $s = 0$ and $s = 1$? (Answer: yes, weakly. One ReLU cannot, because it never goes down and then up. GELU dips to about $-0.170$ near $z = -0.75$. Map $s = 0$ to $z = -2$ and $s = 1$ to $z = -0.1$: both give about $-0.046$, and the middle, $z = -1.05$, gives $-0.154$. Flip the sign afterwards and the middle is highest, but by only about 0.11.)

**5. Harder: depth.** Add 24 blocks to the experiment. Does "post" fall further behind "pre"? Add a 100-step linear warm-up for "post" only and run the three seeds again. Is the gap now inside the spread across seeds?

## Check yourself

<details>
<summary>Why can averaging plus a linear output not compute XOR?</summary>

A linear read-out of a midpoint is the average of the read-outs at the ends. XOR needs the midpoint to differ from both ends.
</details>

<details>
<summary>What does pre-norm keep that post-norm loses?</summary>

A straight path from the output to every block that passes through no norm and no layer, so part of the gradient always arrives unchanged.
</details>

<details>
<summary>Why does a pre-norm model need a final norm?</summary>

Nothing shrinks the residual stream, so it grows with depth. The final norm resets its size before the output layer.
</details>

<details>
<summary>Why 704 and not 1,024 for the SwiGLU width?</summary>

Three matrices instead of two, so $\tfrac{8}{3}d$ keeps the weights equal to a $4d$ GELU layer: 682.7, rounded up to a multiple of 64.
</details>

## Summary

- Attention moves information between tokens; the FFN computes on each token.
- The residual stream is a straight line from embedding to output. Every layer reads it and adds to it.
- Pre-norm keeps that line clean and trains at depth. It needs a final norm.
- RMSNorm drops LayerNorm's mean and bias. Sum the squares in float32 (optional, section 4).
- SwiGLU uses three matrices, so $d_{ff} = \tfrac{8}{3}d$, here 704.
- The GPT-2 style model has 5,836,032 parameters, the modern one 5,868,800.

**Next: [6.9 Counting the Cost: FLOPs and Memory](09-flops-and-memory.md).** We turn the parameter count into the two numbers that decide whether a run is possible: operations and memory.

## Further reading

- Vaswani and others, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017). The original post-norm block.
- Radford and others, [*Language Models are Unsupervised Multitask Learners*](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019). Section 2.3 moves the norm, adds the final norm and scales the writers.
- Xiong and others, [*On Layer Normalization in the Transformer Architecture*](https://arxiv.org/abs/2002.04745) (2020). Why post-norm needs warm-up.
- Zhang and Sennrich, [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467) (2019).
- Shazeer, [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202) (2020). The source of SwiGLU and the 2/3 rule.
