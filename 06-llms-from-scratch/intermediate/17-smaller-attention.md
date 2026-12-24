# 6.17 Smaller Attention: MQA, GQA, MLA and Windows

[Lesson 6.15](15-fast-attention.md) got rid of the score matrix. While the model writes text, though, the score matrix was never the problem. The KV cache is. Each new token must read every cached key and value from memory, and the cache grows with every token and every user.

[Lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) worked out that Qwen3-8B keeps 147,456 bytes per token. Its config has 32 query heads but only 8 key-value heads. With one key-value head per query head, the cache would be 4 times bigger: 589,824 bytes per token. That gap decides how many users fit on a GPU.

This lesson covers five ways to shrink the cache, each cutting a different term of one formula.

By the end you will be able to:

- explain multi-query, grouped-query and multi-head latent attention, and sliding windows
- work out cache size and parameter count for each, by hand
- derive why MLA can skip rebuilding keys, and why RoPE breaks that
- convert a trained model from MHA to GQA and measure what it costs

**You need:** [lessons 6.7](../beginner/07-heads-and-rope.md) (heads and RoPE), [6.12](../beginner/12-kv-cache.md) (the cache) and [6.15](15-fast-attention.md). The lab needs the three models of [Project 1](../beginner/13-project-story-model.md). If you start at this level, run its steps `data` and `train` first. **Time:** about 2.5 hours with the lab.

The code is in [`code/gqa_lab.py`](../code/gqa_lab.py). Its `check` command tests the hand sums and the equalities below on small inputs. Its two experiments read the models from project 1 and have not been run for this lesson. Outside numbers come from the linked papers and configs, checked on 23 December 2026.

## 1. The problem, and the simple fix that fails

From lesson 6.12, the cache keeps, per token:

$$
\text{bytes per token} = 2 \times L \times H_{kv} \times d_\text{head} \times b
$$

for $L$ layers, $H_{kv}$ key-value heads of $d_\text{head}$ numbers, at $b$ bytes each. For our model: $2 \times 6 \times 8 \times 32 \times 2 = 6{,}144$ bytes.

Each factor is a lever. Fewer layers makes a weaker model, but not every layer needs a cache of its own (section 6). Fewer bytes per number is quantisation, [lesson 6.29](29-quantised-inference.md). That leaves heads, the numbers per head, and the number of tokens kept.

The obvious fix is to use fewer heads. [Shazeer (2019)](https://arxiv.org/abs/1911.02150), the paper that introduced multi-query attention, tried that first. On English-to-German translation, with parameters held equal, the baseline with 8 heads reached a dev log-perplexity of 1.424. Cutting to 1 head of the same width gave 1.518, worse than every other option in the table. Fewer heads means fewer different things each layer can look at.

So we keep the query heads and share what is cached.

## 2. Multi-query attention (MQA)

In MQA every query head has its own query projection, but all heads share **one** key head and **one** value head. Head $h$ computes

$$
\text{softmax}\left(\frac{q_h K^\top}{\sqrt{d}}\right) V
$$

with the same $K$ and $V$ for every $h$. The cache shrinks by a factor of $H$, the number of heads. In the same table, MQA reached 1.439 against the baseline's 1.424, with the feed-forward layers widened so the parameter counts matched. Slightly worse, and much closer than cutting heads.

Why does it speed up decoding? From lesson 6.15, a decode step is memory-bound: its time is mostly reading weights and the cache. With MQA, every key read from memory is used by $H$ queries instead of one. That is $H$ times the arithmetic intensity on the cache.

## 3. Grouped-query attention (GQA)

MQA can cost quality, and the [GQA paper (Ainslie et al., 2023)](https://arxiv.org/abs/2305.13245) also reports training instability. GQA sits between: $H_q$ query heads share $H_{kv}$ key-value heads in groups of $H_q / H_{kv}$. MHA is $H_{kv} = H_q$, MQA is $H_{kv} = 1$.

![Eight query heads sharing key-value heads: eight in MHA, two in GQA, one in MQA](../images/shared-heads.svg)

Query head $h$ uses key-value head $\lfloor h / (H_q/H_{kv}) \rfloor$. With 8 query heads and 2 key-value heads, heads 0 to 3 read key-value head 0 and heads 4 to 7 read head 1.

### Our model by hand

The modern model of lesson 6.8 has 5,868,800 parameters. Its key and value projections are each $256 \times 256 = 65{,}536$ weights per layer. With 2 key-value heads of 32, each becomes $256 \times 64 = 16{,}384$. Per layer that saves $2 \times 49{,}152 = 98{,}304$, over 6 layers $589{,}824$:

$$
5{,}868{,}800 - 589{,}824 = 5{,}278{,}976 \text{ parameters}
$$

The cache drops 4 times:

$$
2 \times 6 \times 2 \times 32 \times 2 = 1{,}536 \text{ bytes per token}
$$

and with MQA, 768.

A fair comparison should not hand MHA 10% more weights. The SwiGLU feed-forward has $3 \times 256 = 768$ weights per unit of width, and $98{,}304 / 768 = 128$ exactly. So GQA-2 with $d_{ff} = 704 + 128 = 832$ has 5,868,800 parameters again. Project 2, [lesson 6.19](19-project-modern-model.md), trains that version. For MQA, $2 \times 256 \times (256 - 32) = 114{,}688$ per layer is $149.3$ units; $d_{ff} = 853$ gives 5,867,264, within 0.03%.

### What it costs in quality

Two papers, two different answers.

- GQA paper, Table 1: a T5-XXL model with MHA scored 47.2 on average over its tasks, at 1.51 ms per sample. Converted to GQA with 8 groups and trained a little more, 47.1 at 0.28 ms. MQA, 46.6 at 0.24 ms.
- [DeepSeek-V2](https://arxiv.org/abs/2405.04434), Table 8: three 7B models trained from scratch on 1.33T tokens. On MMLU, MHA 45.2, GQA with 8 groups 41.2, MQA 37.9.

Those are different models, tasks and recipes, so they do not contradict each other. They do say that "GQA is free" is not a law. Measure on your own model.

### Converting a trained model

The GQA paper does not train from scratch. It **mean-pools**: the key projection of each new group is the average of the key projections of the heads in it, and the same for values. Then it continues pre-training for a small share $\alpha$ of the original steps, which it calls uptraining. The paper reports that both gain from $\alpha = 0.05$, with diminishing returns from 0.10. In the lab you do this to the project 1 model.

## 4. Build it: GQA without copying

The easy way to run GQA is to copy each key-value head to every query head in its group with `repeat_interleave`, then run normal attention. Our `TinyLM` does this after the cache, so the cache stays small, but each step makes a temporary full-size copy. The other way is to *view* the queries as groups:

```python
def gqa_attention(q, k, v, causal=True):
    b, hq, t, d = q.shape
    hkv = k.shape[1]
    group = hq // hkv
    qg = q.view(b, hkv, group, t, d)                                   # heads kv*group .. kv*group + group - 1
    scores = qg @ k.unsqueeze(2).transpose(-2, -1) / math.sqrt(d)      # [B, Hkv, group, T, T]
    if causal:
        future = torch.ones(t, k.shape[2], dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    out = scores.softmax(dim=-1) @ v.unsqueeze(2)                      # [B, Hkv, group, T, d]
    return out.reshape(b, hq, t, d)
```

`q.view(b, hkv, group, t, d)` puts query heads $0..3$ under key-value head 0, the same order as `repeat_interleave`. `k.unsqueeze(2)` adds a size-1 group axis, and broadcasting lets every query in the group read the same keys with no copy.

The tool people use is SDPA with `enable_gqa=True`, from the [PyTorch 2.16 docs](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html). Pass keys and values with fewer heads; the query head count must be a multiple of theirs. The docs mark it experimental, and list it as working with FlashAttention, cuDNN and math on CUDA, and with memory-efficient attention on NVIDIA CUDA. On other devices, check which backend runs, as in lesson 6.15.

The `check` command tests the grouped view and `enable_gqa=True` against plain attention on copied heads.

## 5. Multi-head latent attention (MLA)

GQA shares heads. MLA, from DeepSeek-V2, compresses instead. For token input $h_t$:

$$
c_t = W_{DKV}\, h_t, \qquad k_t = W_{UK}\, c_t, \qquad v_t = W_{UV}\, c_t
$$

$c_t$ is a **latent** of $d_c$ numbers, much smaller than all heads' keys and values together. Only $c_t$ is cached. The up-projections $W_{UK}$ and $W_{UV}$ rebuild every head's keys and values from it.

That looks expensive: rebuild every cached key at every step? No. Look at one head's score with one cached token:

$$
q^\top k_j = q^\top (W_{UK}\, c_j) = (W_{UK}^\top q)^\top c_j
$$

Compute $\tilde{q} = W_{UK}^\top q$ once per step, and take its dot product with each cached latent. The keys never exist. The paper calls this absorbing $W_{UK}$ into the query. The same works for values: the output $\sum_j p_j W_{UV} c_j = W_{UV} \sum_j p_j c_j$, so weight the latents first and apply $W_{UV}$ once, or merge it into the output projection.

![Each token vector is shrunk to a latent of 512 numbers, and only that is stored; the keys and values of all 128 heads are never built](../images/mla-latent.svg)

Look at the one indigo box: it takes the place of the two dashed ones. The sizes are those of DeepSeek-V3, which we count below: $128 \times 128 = 16{,}384$ numbers for the keys of all heads, and the same for the values.

The upper row happens once per token, when it is read. The lower row happens for each new token. The enlarging matrices $W_{UK}$ and $W_{UV}$ work once per step on the side of the new token, and not once per stored token. (The small extra key for the position is left out of the picture. The part on RoPE adds it.)

**By hand.** Latent $c = [1, 2]$, $W_{UK} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \end{bmatrix}$, query $q = [2, 1]$.

- The long way: $k = W_{UK} c = [1, 3]$, and $q \cdot k = 2 + 3 = 5$.
- Absorbed: $W_{UK}^\top q = [2 + 1, 0 + 1] = [3, 1]$, and $[3, 1] \cdot c = 3 + 2 = 5$.

Same score, and the key $[1, 3]$ was never built.

### Why RoPE breaks it, and the fix

RoPE (lesson 6.7) turns each key by a rotation $R_j$ that depends on its position $j$:

$$
q^\top R_i^\top R_j W_{UK} c_j
$$

Now a position-dependent matrix sits between $q$ and $W_{UK}$. There is no single $\tilde{q}$ that works for every cached token. You would have to rebuild the keys, which is what we were avoiding.

DeepSeek's answer is **decoupled RoPE**. Each head's query gets an extra small part $q^R$ that carries position, and there is one extra key $k^R_j$ of $d_R$ numbers, rotated by RoPE and **shared by all heads**. The score adds the two:

$$
\text{score} = \frac{q_C^\top k_{C,j} + {q^R}^\top k^R_j}{\sqrt{d_\text{head} + d_R}}
$$

The content part absorbs as above. The position part is small and is cached as it is. So MLA caches $d_c + d_R$ numbers per token per layer.

`mla_plain` and `mla_absorbed` in the lab file do both versions, and `check` tests that they agree.

### DeepSeek-V3 by hand

The [DeepSeek-V3 config](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) has 61 layers, 128 heads with keys of 128 (`qk_nope_head_dim`) and values of 128, `kv_lora_rank` 512 and `qk_rope_head_dim` 64. Per token per layer:

- full MHA: $2 \times 128 \times 128 = 32{,}768$ numbers
- MLA: $512 + 64 = 576$ numbers

$32{,}768 / 576 = 56.9$ times smaller. Over 61 layers in bfloat16, that is $576 \times 61 \times 2 = 70{,}272$ bytes per token, against $3{,}997{,}696$ for full MHA. Compare Qwen3-8B's 147,456 bytes: a far larger model with half the cache per token.

The DeepSeek-V2 paper puts it another way: since $d_c = 4 d_h$ and $d_R = d_h / 2$, MLA caches $4.5 d_h$ per layer, the same as GQA with 2.25 groups. Its Table 9 compares MLA with MHA in MoE models of two sizes trained the same way: MLA scored higher on all four benchmarks at the large size and on three of four at the small size, with 4% and 14% of MHA's cache.

**At our size it does not pay.** With $d_c = 4 \times 32 = 128$ and $d_R = 16$, our model would cache $144 \times 6 \times 2 = 1{,}728$ bytes per token, more than GQA-2's 1,536, and add projections and complexity. MLA wins when there are many large heads to compress.

## 6. Sliding windows

The next lever is the number of tokens. With a **sliding window** of $W$, query $i$ sees only keys $i - W + 1$ to $i$. The cache never holds more than $W$ tokens. A **rolling buffer** stores the keys of position $i$ in slot $i \bmod W$, overwriting the oldest.

For our model with $W = 64$: $64 \times 6{,}144 = 393{,}216$ bytes, whatever the length. That equals the full 256-token cache of GQA-2, $256 \times 1{,}536$.

**Reach through layers.** One layer sees $W - 1$ tokens back. But the token it reads already mixed in the $W - 1$ tokens before *it*, in the layer below. After $L$ layers, information can travel $L(W - 1)$ positions. For our model, $6 \times 63 = 378$, more than the context of 256. The `check` command confirms this by multiplying the band mask by itself.

Conventions differ by one. [Mistral 7B](https://arxiv.org/abs/2310.06825) lets position $i$ attend positions $i - W$ to $i$, so it gets $W \times k$ after $k$ layers. With its $W = 4{,}096$ and 32 layers, the paper gives "approximately 131K tokens": $32 \times 4{,}096 = 131{,}072$.

**Reach is not recall.** A fact 300 tokens back reaches the last layer only by being passed through other tokens' states, layer by layer, squeezed in with everything else. A window model can *in principle* use it, and often does so badly. Exact recall of a distant name is what full attention does well and windows do poorly.

**Mixing windows with full layers.** So many models keep a few full layers. [Gemma 3](https://arxiv.org/abs/2503.19786) uses 5 local layers with a span of 1,024 for every global layer. By hand, at a context of 32,768, a block of 6 such layers caches

$$
\frac{32{,}768 + 5 \times 1{,}024}{6 \times 32{,}768} = \frac{37{,}888}{196{,}608} = 19.3\%
$$

of what 6 global layers would. As the context grows, this tends to $1/6$. The report states that changing the local-to-global ratio had minimal impact on perplexity in its tests.

![Six layers over sixteen tokens: five store only the last four tokens, one stores all sixteen](../images/window-and-full-layers.svg)

The full layer is the only one that can still look up the oldest token. Count the filled cells: $5 \times 4 + 16 = 36$ of 96, or 37.5%. With the real numbers of Gemma 3 it was 19.3%. The longer the text, the more the one full layer decides the size of the cache.

### Fewer layers that own a cache

One factor in the formula is still untouched: $L$, the number of layers. Must every layer keep its own keys and values?

No. A layer needs its own queries, but it may read keys and values that a lower layer has stored. There are two forms. In [Cross-Layer Attention](https://arxiv.org/abs/2405.12981) (2024), neighbouring layers share. In [YOCO](https://arxiv.org/abs/2405.05254) (2024), "you only cache once", the lower half of the model makes one cache and the whole upper half reads it.

**By hand.** Our model with GQA-2 caches 1,536 bytes per token over 6 layers, so 256 per layer. Let layers 4 to 6 borrow from layer 3. Now three layers own a cache: $3 \times 256 = 768$ bytes, half.

![Left, six layers with six caches. Right, layers four to six have no cache and read the keys and values of layer three](../images/layers-that-borrow.svg)

The upper layers still ask their own questions; they only stop keeping their own answers.

**A real one.** [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it/blob/main/config.json) has 42 layers in groups of 6: 5 with a window of 512, then 1 full. The last 18 layers borrow. Window layers read the last window layer that has a cache, and full layers the last such full layer. So 20 of 35 window layers and 4 of 7 full layers own a cache. Both shares are $4/7$, so 57% of the memory is left, at any length.

**The second gain is time.** While the model only reads a prompt, the borrowing layers have nothing to store, so most prompt tokens can skip them. [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) (September 2026) builds on this. The lower 20 of its 40 layers read the prompt. The upper 20 take the keys and values for the whole text from the result of layer 20. Only their small windows still need the last tokens of the prompt. The report calls this a causal encoder-decoder. [Lesson 6.37](../advanced/37-sparse-attention-and-new-residuals.md), section 4, gives its bytes per token.

**What it costs.** The borrowed keys were made for another layer, so the model must be trained this way. You cannot switch it on in a finished model and expect the same text.

## 7. The lab: what conversion costs

**What is compared.** The three models from project 1 (lesson 6.13), trained with 8 key-value heads, converted by mean-pooling to 4, 2 and 1 key-value heads. The 8-head row is the unchanged model: the control.

**On what data.** Project 1's `val.npy`, the same validation tokens for every row, scored with `evaluate` from lesson 6.10.

**How it stays honest.** Nothing here looks at validation to choose anything. All three seeds are run, and the spread between them is the noise. With `--uptrain`, every model gets the same number of extra steps, *including the 8-head control*, because extra training lowers loss on its own. Compare each uptrained GQA model with the uptrained control, never with the original.

> Run it yourself: `python code/gqa_lab.py convert`

> Run it yourself: `python code/gqa_lab.py convert --uptrain 100`

100 steps is 5% of project 1's 2,000, the share the GQA paper used. If you trained Project 1 with 500 steps, the small route of lesson 6.13, use `--uptrain 25`.

**How to read it.** The score is validation loss in nats per token. For each number of key-value heads, take the change from the control, per seed, and compare it with the spread of the control across seeds.

- **Right after pooling**, the loss should rise as heads drop, since the model was never trained to share. A rise far bigger than the seed spread says pooling alone is not enough.
- **After uptraining**, if GQA-2's gap to the uptrained control is inside the seed spread, the conversion is close to free on this model, for a cache 4 times smaller. That is a good result.
- **If MQA stays clearly worse after uptraining** while GQA-2 recovers, you have reproduced the papers' pattern. If even GQA-2 stays far behind, 100 steps may be too few for a model this small. Try 200 before concluding.
- **If nothing changes at all**, check the pooling: with groups of one, `mean_pool_kv` must return the weight unchanged, and `check` tests exactly that.

A second experiment adds a sliding window to the same models *after* training, without retraining:

> Run it yourself: `python code/gqa_lab.py window`

The window of 256 is the control and should match the unchanged model. As $W$ shrinks, watch where the loss starts to rise beyond the seed spread. That is roughly how far back the model really uses context. The models were trained with full attention, so this measures the damage of imposing a window, not the quality of a model trained with one.

## 8. Where it breaks

**MQA's quality and stability.** One shared head can be too little. Many open models use GQA instead: Qwen3-8B and Mistral 7B both have 32 query heads and 8 key-value heads.

**Splitting over GPUs.** Tensor parallelism ([lesson 6.24](24-many-gpus.md)) splits heads across GPUs. With 8 GPUs and 2 key-value heads, the heads cannot be split 8 ways, so each one has to be held on several GPUs, and some of the saving is lost.

**MLA's cost is complexity.** It needs the decoupled RoPE, its own kernels, and more projections in training. Ordinary GQA kernels do not run it.

**Windows lose exact recall** beyond the window, as section 6 explained. Adding a window to a model trained without one, as in the lab, is usually worse than training with it.

**None of this shrinks the weights.** GQA and MLA shrink the cache, so they help most with long contexts and many users. For one short prompt on one device, the weights still dominate memory.

## Exercises

**1. By hand.** A model has 32 layers, 32 query heads, 8 key-value heads, $d_\text{head} = 128$, bfloat16. Bytes per token? With full MHA? (Answer: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$; MHA $524{,}288$, 4 times more.)

**2. Match the parameters.** Show why MQA in our model needs $d_{ff} = 853$ for equal parameters, and how far off it stays. (Answer: key and value shrink from $256 \times 256$ to $256 \times 32$ each, saving $2 \times 256 \times 224 = 114{,}688$ per layer. $114{,}688 / 768 = 149.3$, so add 149 to 704. The total is 5,867,264, which is $6 \times 256 = 1{,}536$ short.)

**3. Absorb by hand.** $c = [2, -1]$, $W_{UK} = \begin{bmatrix} 1 & 2 \\ 0 & 1 \end{bmatrix}$, $q = [1, 3]$. Compute the score both ways. (Answer: $k = [0, -1]$, $q \cdot k = -3$. $W_{UK}^\top q = [1, 5]$, and $[1, 5] \cdot [2, -1] = -3$.)

**4. Window.** $W = 128$ and our 6 layers. Reach in our convention and in Mistral's, and cache bytes per sequence? (Answer: $6 \times 127 = 762$ and $6 \times 128 = 768$; $128 \times 6{,}144 = 786{,}432$ bytes.)

**5. Local and global.** With 5 local layers of span 1,024 per global layer, what share of a global-only cache is kept at a context of 8,192? (Answer: $(8{,}192 + 5{,}120) / 49{,}152 = 27.1\%$.)

**6. Harder.** In `gqa_lab.py`, add RoPE to the content keys of `mla_absorbed` (rotate $W_{UK} c_j$ by position $j$) and show the absorbed and plain versions now disagree. Then explain in two sentences why the decoupled key fixes it. (Answer: the rotation sits between $q$ and $W_{UK}$ and differs for each $j$, so no single $W_{UK}^\top q$ exists. The decoupled key carries position in a separate small part, so the content part stays rotation-free and absorbable.)

## Check yourself

<details>
<summary>Why does GQA speed up decoding but not training?</summary>

Decoding is memory-bound, and GQA reads a smaller cache. Training does the same projection and attention arithmetic per query head, so its FLOPs barely change.
</details>

<details>
<summary>What does MLA cache, and why can it skip rebuilding keys?</summary>

A latent $c_j$ and a small shared RoPE key. The content score $q^\top W_{UK} c_j$ equals $(W_{UK}^\top q)^\top c_j$, so the up-projection moves into the query.
</details>

<details>
<summary>A window of 64 over 6 layers reaches 378 tokens. Can the model recall a name from 300 tokens back?</summary>

Only through other tokens' states relayed layer by layer, which loses detail. Reach is not recall.
</details>

<details>
<summary>You convert to GQA, train 100 more steps, and loss improves. Did GQA help?</summary>

You cannot tell without a control. Give the unchanged model the same 100 steps and compare with that.
</details>

## Summary

- The cache is $2 L H_{kv} d_\text{head} b$ per token. MQA and GQA cut $H_{kv}$, MLA replaces $2 H_{kv} d_\text{head}$ with $d_c + d_R$, and windows cap the tokens. Layers can also borrow the cache of a lower layer.
- For our model GQA-2 cuts the cache from 6,144 to 1,536 bytes per token and 589,824 parameters, which $d_{ff} = 832$ gives back.
- MLA's trick is algebra: $q^\top W_{UK} c = (W_{UK}^\top q)^\top c$. RoPE breaks it, so position goes in a separate shared key. DeepSeek-V3 caches 576 numbers per layer instead of 32,768.
- Windows reach $L(W-1)$ tokens, but recall fades; models mix local and global layers.
- Quality costs differ between studies. Convert, uptrain with a control, and measure.

**Next: [6.18 Reading Papers, with a Glossary and a Timeline](18-papers-glossary-timeline.md).** FlashAttention, GQA and MLA each came from a paper that reported a gain. Next we learn to read such a paper quickly, and to find what it did not test.

## Further reading

- Shazeer, [*Fast Transformer Decoding: One Write-Head is All You Need*](https://arxiv.org/abs/1911.02150) (2019). Short, with the cost argument worked out.
- Ainslie et al., [*GQA*](https://arxiv.org/abs/2305.13245) (2023). Mean-pooling and uptraining.
- DeepSeek-AI, [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434) (2024), section 2.1 and appendix C for MLA in full.
- Jiang et al., [*Mistral 7B*](https://arxiv.org/abs/2310.06825) (2023), for windows and the rolling buffer.
- Gemma Team, [*Gemma 3 Technical Report*](https://arxiv.org/abs/2503.19786) (2025), section 5.2 on local and global layers.
