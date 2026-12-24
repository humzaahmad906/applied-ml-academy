# 6.15 Fast Attention

Our story model reads 256 tokens at a time. Suppose we want it to read 4,096, so it can follow a whole chapter. Nothing in the maths changes: you set `ctx=4096` and train. But memory use jumps far more than the 16 times longer context suggests, and on a small GPU the first step may not fit at all.

The culprit is one matrix that plain attention builds and throws away: the scores between every query and every key. This lesson is about not building it, and why that also makes attention faster.

By the end you will be able to:

- explain why most of a GPU's time goes to moving bytes, not to arithmetic
- place an operation on a roofline and say whether compute or memory limits it
- derive the online softmax and work it by hand, in any block order
- write tiled attention in NumPy and check it against the plain version
- use `scaled_dot_product_attention` and `torch.compile`, and measure them honestly

**You need:** attention from [lesson 6.6](../beginner/06-attention-by-hand.md), FLOP counts from [lesson 6.9](../beginner/09-flops-and-memory.md), and the stable softmax from lesson 2.23 (Softmax and its gradient). **Time:** about 2.5 hours with the lab.

The code is in [`code/flash_lab.py`](../code/flash_lab.py). Its `check` command tests the hand sums and the tiled code on small inputs. Its `memory` lab has not been run for this lesson, so no speeds from it appear here. Outside numbers come from the linked papers and spec pages, checked on 23 December 2026.

## 1. The problem: a matrix nobody needs

Plain attention does three steps per head:

$$
S = \frac{QK^\top}{\sqrt{d}}, \qquad P = \text{softmax}(S), \qquad O = PV
$$

With $T$ tokens, $Q$, $K$, $V$ and $O$ are $T \times d$. $S$ and $P$ are $T \times T$.

At $T = 256$, one layer of our model (8 heads) holds $8 \times 256^2 = 524{,}288$ scores per sequence. Small. At $T = 4{,}096$:

$$
8 \times 4096^2 = 134{,}217{,}728 \text{ scores}
$$

In bfloat16 (2 bytes) that is about 268 MB for one layer and one sequence. Training keeps $P$ for the backward pass, so 6 layers need about 1.6 GB per sequence in the batch. The keys and values for the same 4,096 tokens take $6{,}144 \times 4{,}096 = 25{,}165{,}824$ bytes by the formula of [lesson 6.12](../beginner/12-kv-cache.md), about 25 MB. The scores are 64 times bigger than what they are computed from.

Size is half the problem. $S$ is written, read, written again as $P$ and read again. The FlashAttention paper ([Dao et al., 2022](https://arxiv.org/abs/2205.14135), Figure 2) shows the effect for GPT-2 medium on an A100, forward plus backward: plain attention did 66.6 GFLOPs, moved 40.3 GB and took 41.7 ms. FlashAttention did *more* arithmetic, 75.2 GFLOPs, but moved 4.4 GB and took 7.3 ms.

## 2. Where the bytes live

- **HBM** (high-bandwidth memory) is the big memory on the card, the "80 GB" in "an 80 GB GPU". Weights, activations and the KV cache live here.
- **SRAM** is small, fast memory inside each streaming multiprocessor (SM), the units that do the arithmetic. Data must come from HBM into SRAM or registers before anything is done with it.

For the H100 SXM, NVIDIA lists [80 GB of HBM at 3.35 TB/s](https://www.nvidia.com/en-us/data-center/h100/). The [Hopper architecture post](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/) gives 132 SMs with 256 KB of shared memory and L1 cache each. So: a few hundred kilobytes of fast memory per SM, against 80 GB of slow memory.

A **kernel** is one function the GPU runs across many threads. It loads inputs from HBM, computes, and writes outputs back to HBM.

## 3. The roofline

Is an operation slow because of arithmetic or because of memory? Count both and divide. **Arithmetic intensity** is FLOPs per byte moved to or from HBM:

$$
I = \frac{\text{FLOPs}}{\text{bytes moved}}
$$

A chip with peak compute $C$ (FLOP/s) and bandwidth $W$ (bytes/s) can run an operation of intensity $I$ no faster than $\min(C,\; I \times W)$. Plotted against $I$ this is the **roofline** ([Williams, Waterman and Patterson, 2008](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf)): a slope, then a flat roof. The corner, $C/W$, is the **ridge point**. Below it an operation is **memory-bound**: the arithmetic units wait for data. Above it, it is **compute-bound**.

The H100 page lists 1,979 bfloat16 TFLOPS, marked "with sparsity", a 2:4 pattern of zeros that ordinary models do not have. Dense is half, 989.5 TFLOPS:

$$
\text{ridge} = \frac{989.5 \times 10^{12}}{3.35 \times 10^{12}} \approx 295 \text{ FLOPs per byte}
$$

### Three operations by hand

**A big square matmul** of two $n \times n$ bfloat16 matrices does $2n^3$ FLOPs and moves $3n^2$ numbers at 2 bytes, so $I = 2n^3 / 6n^2 = n/3$. At $n = 4{,}096$, $I \approx 1{,}365$: compute-bound.

**Adding two tensors** is one FLOP per element for 6 bytes (read two, write one): $I = 1/6$, about 1,800 times below the ridge. The arithmetic is free; the bytes are the cost.

**Writing the scores.** $QK^\top$ for one head does $2T^2 d$ FLOPs and, when $T \gg d$, mostly moves the $T^2$ scores it writes: $I \approx 2T^2 d / 2T^2 = d$. With $d = 64$ that is 64, memory-bound even though it is a matmul. The softmax then reads $S$, does a few FLOPs per element and writes $P$: intensity near 1. Plain attention is a chain of memory-bound steps passing a huge matrix between them.

## 4. Fusion

If several steps work on the same data, do them in one kernel: load once, compute in registers, write once. This is **kernel fusion**. For `y = relu(x) + b` on $n$ elements, two kernels move $5n$ values (read $x$, write $t$; read $t$ and $b$, write $y$). One fused kernel moves $3n$. Same FLOPs, 40% less traffic, and for a memory-bound chain, time follows traffic.

Compilers fuse such chains by themselves. Attention is harder: softmax needs the whole row before it can divide, and training needs $P$ again later. FlashAttention answers with the online softmax and with recomputation.

## 5. The online softmax

The stable softmax of lesson 2.23 (Softmax and its gradient) subtracts the largest score $m$ before exponentials. Attention needs the weighted sum of values:

$$
o = \frac{\sum_j e^{s_j - m}\, v_j}{\sum_j e^{s_j - m}} = \frac{\tilde{o}}{l}
$$

Done naively, that is three passes over the row: one for $m$, one for $l$, one for $\tilde{o}$. We want one pass, block by block, with three running numbers.

**The key fact.** Suppose we summed some terms using maximum $m$, and a new block brings a larger maximum $m'$. Each old term is $e^{s_j - m}$ but should be $e^{s_j - m'}$. Since

$$
e^{s_j - m'} = e^{s_j - m} \cdot e^{m - m'}
$$

we do not need the old scores. We multiply the running sum by one number, $e^{m - m'}$. The same factor fixes $\tilde{o}$, since each of its terms is $e^{s_j - m}$ times a value. So for each block of scores $s$ and values $v$:

$$
\begin{aligned}
m' &= \max(m, \max_j s_j) \\
l' &= l \cdot e^{m - m'} + \textstyle\sum_j e^{s_j - m'} \\
\tilde{o}' &= \tilde{o} \cdot e^{m - m'} + \textstyle\sum_j e^{s_j - m'}\, v_j
\end{aligned}
$$

Start from $m = -\infty$, $l = 0$, $\tilde{o} = 0$, and finish with $o = \tilde{o}/l$. [Milakov and Gimelshein (2018)](https://arxiv.org/abs/1805.02867) published this for softmax; FlashAttention uses it with $\tilde{o}$ as a vector.

**Why it is exact.** After each block, $l$ equals $\sum e^{s_j - m}$ over all scores so far, with the current $m$: true at the start (an empty sum), and kept true by each update. So the final sums are those of the three-pass version; only rounding differs.

### Work it by hand

One query, scores $[1, 3, 2, 0]$, scalar values $[10, 20, 30, 40]$, two blocks of two.

**Block 1:** scores $[1, 3]$, values $[10, 20]$. $m = 3$; the factor is $e^{-\infty} = 0$, and there is nothing old anyway.

- $l = e^{-2} + e^{0} = 0.1353 + 1 = 1.1353$
- $\tilde{o} = 10 \times 0.1353 + 20 = 21.3534$

**Block 2:** scores $[2, 0]$, values $[30, 40]$. $m' = \max(3, 2) = 3$, factor $e^0 = 1$.

- $l = 1.1353 + e^{-1} + e^{-3} = 1.1353 + 0.3679 + 0.0498 = 1.5530$
- $\tilde{o} = 21.3534 + 30 \times 0.3679 + 40 \times 0.0498 = 34.3812$

Answer: $34.3812 / 1.5530 = 22.1386$. The slow way agrees: the weights $e^s$ are $[2.718, 20.086, 7.389, 1]$, summing to 31.193, the weighted values sum to 690.57, and $690.57 / 31.193 = 22.1386$.

That order never used the rescale. Swap the blocks, as happens whenever a row's largest score comes late.

**Block 1:** scores $[2, 0]$: $m = 2$, $l = 1 + e^{-2} = 1.1353$, $\tilde{o} = 30 + 40 \times 0.1353 = 35.4134$.

**Block 2:** scores $[1, 3]$ raise the maximum to 3. Multiply both running numbers by $e^{2-3} = 0.3679$: $l$ becomes 0.4177, $\tilde{o}$ becomes 13.0279. Then add the new terms $e^{-2} = 0.1353$ and $e^0 = 1$:

- $l = 0.4177 + 0.1353 + 1 = 1.5530$
- $\tilde{o} = 13.0279 + 10 \times 0.1353 + 20 = 34.3812$

Same sums, same answer.

## 6. FlashAttention: tiling

Split $Q$ into blocks of $B_r$ rows, and $K$ and $V$ into blocks of $B_c$ rows. For each query block:

1. Load it into SRAM, with $m = -\infty$, $l = 0$, $\tilde{O} = 0$ for each row.
2. For each key block, load $K_j$ and $V_j$, compute the $B_r \times B_c$ score tile, and apply the update of section 5 to every row.
3. At the end, write $O = \tilde{O}/l$ and, per row, the log-sum-exp $m + \ln l$.

![Tiled attention: one query block stays on chip while key and value blocks stream past](../images/tiled-attention.svg)

Only one score tile exists at a time, and it never leaves the chip. With a causal mask, key blocks wholly in the future of the query block are skipped, which saves nearly half the work.

**Does it fit?** As an example take $B_r = B_c = 128$ and $d = 64$. Query, key and value blocks in bfloat16: $3 \times 128 \times 64 \times 2 = 49{,}152$ bytes. Score tile in float32: $128 \times 128 \times 4 = 65{,}536$. Running output in float32: $128 \times 64 \times 4 = 32{,}768$. Total 147,456 bytes, inside an H100 SM's 256 KB.

### Count the bytes

Plain attention moves $Q$, $K$, $V$, $O$ once and $S$, $P$ twice each. Tiled attention reads each query block and writes each output block once, and reads all of $K$ and $V$ once per query block:

$$
\text{plain} = 4T^2 + 4Td, \qquad \text{tiled} = 2Td\left(1 + \frac{T}{B_r}\right)
$$

At $T = 4{,}096$, $d = 64$, $B_r = 128$, in bfloat16:

- plain: $(4 \times 4096^2 + 4 \times 4096 \times 64) \times 2 = 136{,}314{,}880$ bytes
- tiled: $2 \times 4096 \times 64 \times 33 \times 2 = 34{,}603{,}008$ bytes

About 4 times less traffic, and no $T \times T$ allocation, so memory grows like $T$, not $T^2$. The paper proves the general form: $\Theta(T^2 + Td)$ HBM accesses for plain attention against $\Theta(T^2 d^2 / M)$ for tiled, where $M$ is the SRAM size. Bigger SRAM, bigger blocks, fewer passes over $K$ and $V$.

The FLOPs have not gone away; every score is still computed. It is faster because the time was never in the FLOPs.

### The backward pass: recompute, do not store

The backward pass needs $P$. FlashAttention keeps only $L = m + \ln l$ per query row. From it, any tile of weights is rebuilt exactly as $P = e^{S - L}$, with no running maximum. So the backward pass reloads blocks, recomputes each score tile and uses it at once. That is extra FLOPs, and still faster, because the GPU had arithmetic to spare.

[FlashAttention-2](https://arxiv.org/abs/2307.08691) puts queries in the outer loop, so query blocks run on different SMs at once, and divides by $l$ only at the end, because on the A100 each non-matmul FLOP costs 16 times a matmul FLOP. [FlashAttention-3](https://arxiv.org/abs/2407.08608) targets the H100 and adds FP8.

## 7. Build it

The forward pass in NumPy, from `flash_lab.py`. It is slow on a CPU, but it never holds more than one tile of scores, and it does every step a GPU kernel does.

```python
def tiled_attention_np(q, k, v, block_q=4, block_k=4, causal=True):
    n, d = q.shape
    out = np.zeros((n, v.shape[1]))
    lse = np.zeros(n)
    for i0 in range(0, n, block_q):
        qi = q[i0:i0 + block_q] / math.sqrt(d)
        rows = np.arange(i0, i0 + len(qi))
        m = np.full(len(qi), -np.inf)
        l = np.zeros(len(qi))
        acc = np.zeros((len(qi), v.shape[1]))
        for j0 in range(0, n, block_k):
            if causal and j0 > rows[-1]:
                break                                      # every key in this block is in the future
            s = qi @ k[j0:j0 + block_k].T                  # [block_q, block_k], the only scores we hold
            if causal:
                cols = np.arange(j0, j0 + s.shape[1])
                s = np.where(cols[None, :] > rows[:, None], -np.inf, s)
            m_new = np.maximum(m, s.max(axis=1))
            shrink = np.exp(m - m_new)
            p = np.exp(s - m_new[:, None])
            l = l * shrink + p.sum(axis=1)
            acc = acc * shrink[:, None] + p @ v[j0:j0 + block_k]
            m = m_new
        out[i0:i0 + len(qi)] = acc / l[:, None]
        lse[i0:i0 + len(qi)] = m + np.log(l)
    return out, lse
```

Three details:

- The first key block contains key 0, which every query may see, so `m_new` is never $-\infty$ and `shrink` never becomes `exp(nan)`. A kernel that starts elsewhere must guard rows with no allowed keys.
- Masked scores become $-\infty$ *before* the maximum, so a future key can never raise $m$.
- The `break` is the causal block skip.

The `check` command compares this with plain attention on 13 tokens with ragged blocks of 4 and 5.

> Run it yourself: `python code/flash_lab.py check`

Every line should start with `ok`. If "tiled equals plain" fails only with `causal=True`, check the mask; if it fails in both modes, check `shrink` on `acc`. Forgetting it is the classic bug, and it shows only when a later block has a larger maximum, which is why the hand example tried both orders.

## 8. The tool people use: SDPA and `torch.compile`

PyTorch ships fused attention as `torch.nn.functional.scaled_dot_product_attention` (SDPA). From the [PyTorch 2.16 page](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html):

```python
F.scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0,
                               is_causal=False, scale=None, enable_gqa=False)
```

Inputs are `[batch, heads, T, d_head]`; our `TinyLM` calls it when `fused_attention=True`. From the docs:

- It chooses among FlashAttention-2, memory-efficient attention and a plain C++ "math" version, from the inputs. CPU has FlashAttention and math; Apple's MPS has memory-efficient and math; CUDA adds cuDNN.
- If no fused kernel accepts the inputs, it falls back to math with a warning. Math builds the full matrix, so the saving is gone.
- `torch.nn.attention.sdpa_kernel(...)` limits the choice. Allow only one fused backend and you get an error instead of a quiet fallback.
- A boolean `attn_mask` uses True for "may attend", and you cannot pass it together with `is_causal`. Prefer `is_causal=True`: a dense mask is itself $T \times T$.
- Dropout applies whenever `dropout_p` is above zero, even in eval mode.

`enable_gqa` belongs to [lesson 6.17](17-smaller-attention.md).

`torch.compile(fn)` traces Python into a graph and hands it to a backend, by default TorchInductor, which writes fused kernels. Lesson 5.20 (Faster training: 16-bit and compile) covers using it in training. The [PyTorch tutorial](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) says its speedup "mainly comes from reducing Python overhead and GPU read/writes". Whether it rewrites a hand-written attention into a fused one depends on the version and the code, so do not assume it: the lab measures it.

The order at work: call SDPA, compile the model, profile, and only then consider writing a kernel.

## 9. One level down: warps, and a kernel in Triton

When a profile shows a slow step that no library covers, you write a kernel. For that you need to know how an SM works through its threads.

**Threads run in groups of 32, called warps.** All 32 [run the same code in step](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html). If an `if` sends half of them one way and half the other, the warp does both branches in turn, with the other half switched off. Two branches of 10 cycles cost 20. That is why GPU code prefers "compute both, then select", like `np.where` in section 7.

**Waiting is hidden by having other work.** Say a warp computes for 10 cycles, then waits 500 for HBM (example values). One warp keeps the SM busy $10/510 = 2\%$ of the time. With 51 warps taking turns, somebody is always ready. With 32 it is $320/510 = 63\%$.

The share of warp places in use is called **occupancy**. An H100 SM has [64 places, and 65,536 registers](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html). Now $65{,}536 / (64 \times 32) = 32$, so a kernel that needs more than 32 registers per thread cannot fill all places. At 64 registers only 32 warps fit. This is a second reason to batch: small work leaves places empty. But full is not always faster, since more warps also share the same bandwidth.

**Triton** is a Python-like language in which you write for a *block* of data, and the compiler deals with threads and warps. On GPUs, `torch.compile` itself [builds on it](https://docs.pytorch.org/docs/2.16/user_guide/torch_compiler/torch.compiler.html). Here is the fused `relu(x) + b` of section 4:

```python
import torch
import triton
import triton.language as tl

@triton.jit
def relu_add_kernel(x_ptr, b_ptr, out_ptr, n, BLOCK: tl.constexpr):
    start = tl.program_id(axis=0) * BLOCK                  # which block is mine?
    offsets = start + tl.arange(0, BLOCK)
    mask = offsets < n                                     # the last block may be ragged
    x = tl.load(x_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    y = tl.where(x > 0, x, 0.0) + b                        # stays on the chip
    tl.store(out_ptr + offsets, y, mask=mask)

def relu_add(x, b, block=1024):                            # x, b: contiguous, same shape, on the GPU
    out = torch.empty_like(x)
    grid = (triton.cdiv(x.numel(), block),)                # how many blocks to start
    relu_add_kernel[grid](x, b, out, x.numel(), BLOCK=block)
    return out
```

Two loads and one store: the $3n$ of section 4. (This code was not run for the lesson. It needs a supported GPU, and follows the [Triton tutorial](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html).)

`tiled_attention_np` carries over almost line by line. The loop over `i0` disappears, because each query block becomes one program with its own `program_id`. The loop over `j0` stays. `@` becomes `tl.dot`, which can use the **tensor cores**, the special matrix units behind the 989.5 TFLOPS of section 3.

If you write one, first compare its output with plain PyTorch, also for a length that is not a multiple of the block. Then time it as in the next section, against `torch.compile`. If the compiler is as fast, delete your kernel.

## 10. The lab: memory and time as the context grows

**What is compared.** Three ways to compute the same causal attention, forward and backward: `plain_attention` (builds the full matrix), `fused_attention` (SDPA with `is_causal=True`), and with `--compile`, `plain_attention` through `torch.compile`.

**On what data.** Random $Q$, $K$, $V$ shaped like our model (batch 4, 8 heads of 32) at $T$ = 256 to 4,096, doubling. Attention's speed and memory do not depend on what the numbers mean, so random inputs are fair.

**How it stays honest.** All methods get the same tensors from a fixed seed. The code first prints the largest gap between plain and SDPA outputs; if they disagree, the timings mean nothing. An untimed warm-up step comes first. GPU calls return before the work is done, so the clock starts and stops after `torch.accelerator.synchronize()`. It reports the median of several repeats. Peak memory comes from `torch.accelerator.memory.max_memory_allocated()`, reset before each method, minus what was already allocated. A CPU has no such counter, and neither does Apple's MPS in PyTorch 2.11, so there it prints times only.

> Run it yourself: `python code/flash_lab.py memory --compile`

**How to read it.** Each line prints the size of one full score matrix. Use it as a ruler.

- **Plain's peak** should be a small multiple of the ruler and grow about 4 times per doubling of $T$.
- **SDPA's peak** should grow about 2 times per doubling if a fused kernel ran, since only $Q$, $K$, $V$, $O$ and their gradients grow. If it grows 4 times, it fell back to math. Wrap the call in `sdpa_kernel(SDPBackend.FLASH_ATTENTION)` (`EFFICIENT_ATTENTION` on MPS) and the error will name the input it refused.
- **The compiled column** growing like SDPA's means the compiler swapped in fused attention. Growing like plain's means it fused only the steps around the matrix. Both are real results.
- **Times.** At $T = 256$ plain may even win, since launch overhead dominates small work. Watch how times grow. A row where plain runs out of memory and SDPA does not is the lesson in one line.
- **On a CPU**, do not draw GPU conclusions: the HBM-against-SRAM story is a GPU story.

## 11. Where it breaks

**The arithmetic is still quadratic.** Memory is now linear in $T$, but scores and values still cost about $4T^2 d$ FLOPs per layer (lesson 6.9). At very long contexts time grows with $T^2$ again. Changing that needs a different model: windows in [lesson 6.17](17-smaller-attention.md), linear attention and state space models in [lesson 6.35](../advanced/35-hybrids.md).

**Decoding is a different shape.** Writing one token gives one query row per head, so tiling over queries has nothing to split, and the work is reading the KV cache. The merge rule still helps: split the keys into chunks, run them in parallel, and combine the partial $(m, l, \tilde{o})$ results (exercise 4). [Lesson 6.29](29-serving-internals.md) builds on this.

**Unusual masks fall back.** A custom mask passed as a dense tensor costs $T^2$ memory before attention starts and may push SDPA onto math. Check which backend runs.

**Small models gain little.** At our context of 256 the hand version may be as fast. Project 2, [lesson 6.19](19-project-modern-model.md), tests whether fused attention's gain on our model is outside the noise.

## Exercises

**1. By hand.** Scores $[0, 2]$ then $[4]$, values $[1, 3]$ then $[5]$. Give $m$, $l$, $\tilde{o}$ after each block, and the answer. (Answer: after block 1, $m = 2$, $l = 1.1353$, $\tilde{o} = 3.1353$. Block 2 raises $m$ to 4, factor $e^{-2} = 0.1353$: $l = 0.1536 + 1 = 1.1537$, $\tilde{o} = 0.4243 + 5 = 5.4243$. Answer 4.7019.)

**2. Roofline.** While decoding a batch of 16, a layer multiplies a $16 \times 4096$ activation by a $4096 \times 4096$ bfloat16 weight. Compute-bound on an H100? (Answer: $2 \times 16 \times 4096^2 = 536{,}870{,}912$ FLOPs over $(2 \times 16 \times 4096 + 4096^2) \times 2 = 33{,}816{,}576$ bytes: intensity about 15.9, far below 295. Memory-bound. A bigger batch raises intensity almost for free, which is why servers batch: [lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md).)

**3. Block size.** Redo the traffic count with $B_r = 64$. (Answer: $2 \times 4096 \times 64 \times 65 \times 2 = 68{,}157{,}440$ bytes, half of plain instead of a quarter. Smaller blocks mean more passes over $K$ and $V$.)

**4. Merge two halves.** Write `merge(a, b)` for two partial results $(m_1, l_1, \tilde{o}_1)$ and $(m_2, l_2, \tilde{o}_2)$ over disjoint keys. Test it on the hand example's blocks, $(3, 1.1353, 21.3534)$ and $(2, 1.1353, 35.4134)$. (Answer: $m = \max(m_1, m_2)$, $l = l_1 e^{m_1 - m} + l_2 e^{m_2 - m}$, same for $\tilde{o}$. Here $l = 1.1353 + 1.1353 \times 0.3679 = 1.5530$, $\tilde{o} = 21.3534 + 35.4134 \times 0.3679 = 34.3812$, answer 22.1386.)

**5. Harder.** Add a `window` argument to `tiled_attention_np` so query $i$ sees only keys $i - w + 1$ to $i$, skipping whole key blocks outside the window. Check against plain attention with a banded mask. How many key blocks does each query block visit? (Answer: its rows together need $w + B_r - 1$ keys, so about $(w + B_r) / B_c$ blocks, whatever $T$ is. Work per query becomes constant. Mind the rows that see no key in the first block: there $m$ is still $-\infty$. Lesson 6.17 uses this.)

## Check yourself

<details>
<summary>FlashAttention does more FLOPs than plain attention. Why is it faster?</summary>

Plain attention is memory-bound: its time goes to writing and rereading $T \times T$ matrices in HBM. FlashAttention keeps tiles on chip and moves far fewer bytes. The extra arithmetic, mostly recomputation, uses compute that was idle.
</details>

<details>
<summary>When a block raises the running maximum, what changes, and by what?</summary>

Both $l$ and $\tilde{o}$ are multiplied by $e^{m_\text{old} - m_\text{new}}$, then the block's terms are added using $m_\text{new}$.
</details>

<details>
<summary>Is FlashAttention an approximation?</summary>

No. It computes the same sums. Results differ only in rounding, because additions happen in another order.
</details>

<details>
<summary>SDPA's peak memory grows 4 times when you double T. What happened?</summary>

It probably fell back to the math backend, which builds the full matrix. Force a fused backend with `sdpa_kernel` and read the error.
</details>

## Summary

- On a GPU most operations are limited by bytes moved, not FLOPs. Intensity against the ridge point (about 295 FLOPs per byte for a dense bfloat16 H100) tells you which.
- Plain attention writes and rereads a $T \times T$ matrix, so it is memory-bound and its memory grows with $T^2$.
- The online softmax keeps a running maximum, sum and output, rescaled by $e^{m - m'}$ when the maximum rises. It is exact in any block order.
- A GPU hides waiting by switching between warps of 32 threads. Triton lets you write a kernel block by block.
- FlashAttention tiles so scores never leave the chip, and recomputes them in the backward pass from one log-sum-exp per row. Memory becomes linear in $T$; FLOPs stay quadratic.

**Next: [6.16 Find the Slow Part: Profiling a Training Step](16-find-the-slow-part.md).** You can make one part fast. Before you change anything else, you need to know which part is slow, so next we measure a real training step.

## Further reading

- Dao et al., [*FlashAttention*](https://arxiv.org/abs/2205.14135) (2022). Sections 2 and 3 explain the memory hierarchy and the IO count.
- Dao, [*FlashAttention-2*](https://arxiv.org/abs/2307.08691) (2023). Section 3 for the new loop order.
- Milakov and Gimelshein, [*Online normalizer calculation for softmax*](https://arxiv.org/abs/1805.02867) (2018). Four pages; the origin of the rescale.
- Williams, Waterman and Patterson, [*Roofline*](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf) (2008).
- [PyTorch SDPA documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html), with the backend notes.
