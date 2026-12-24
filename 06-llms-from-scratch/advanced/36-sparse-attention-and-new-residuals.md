# 6.36 Sparse Attention and New Residual Paths

Since late 2025, some open models have changed two more things in the block. Attention stopped reading every key, and the residual connection was replaced by something learned. Both arrive together with a new optimiser and more data, so it is hard to see what each part does. This lesson works each idea by hand, and then asks what has been shown and what has only been claimed.

By the end you will be able to:

- explain how a model chooses which keys to read, and how that choice is trained
- work out the cache and the attention work of DeepSeek-V3.2 and V4-Pro at a long context
- say what compression loses that selection does not
- show by hand why free hyper-connections explode, and what the constraint fixes
- read an architecture claim and ask what was held equal

**You need:** the residual stream ([lesson 6.8](../beginner/08-transformer-block.md)), MLA and windows ([lesson 6.17](../intermediate/17-smaller-attention.md)), hybrids ([lesson 6.35](35-hybrids.md)), top-k choice ([lesson 6.33](33-mixture-of-experts.md)), and eigenvalues from course 2. **Time:** about 2.5 hours, plus training time.

The code is in [`code/sparse_attention_lab.py`](../code/sparse_attention_lab.py). Outside facts come from the linked papers and configuration files, read on 23 December 2026. One command checks the small sums below:

> Run it yourself: `python code/sparse_attention_lab.py check`

## 1. The problem

MLA made each cached token small. It did not change how many of them a new token reads. DeepSeek-V3 has 61 layers and 128 heads. In each layer, every head compares its query of 576 numbers with every key, and then adds up values of 512 numbers. For one key that is

$$
128 \times (576 + 512) = 139{,}264 \text{ multiply-adds}
$$

At a context of 131,072 tokens, one new token costs $61 \times 131{,}072 \times 139{,}264 = 1.11 \times 10^{12}$ multiply-adds in attention alone. The 37 billion active parameters add only about $0.04 \times 10^{12}$.

Yet softmax gives most of these keys a weight near zero. Can we skip them?

**The simple method fails.** Six earlier tokens have the attention weights and values below. The numbers are invented.

| Token | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Weight | 0.02 | 0.60 | 0.03 | 0.05 | 0.28 | 0.02 |
| Value | 10 | 20 | 30 | 40 | 50 | 60 |

Reading everything gives $0.2 + 12 + 0.9 + 2 + 14 + 1.2 = 30.3$. Suppose we may read only two keys.

- **The last two** (a window): $(0.28 \times 50 + 0.02 \times 60) / 0.30 = 50.67$. Far off.
- **The best two**, tokens 2 and 5: $(12 + 14) / 0.88 = 29.55$. Close.

So a good choice needs very few keys. But to find the best two we used the weights, and to get those we compared the query with every key. That is the work we wanted to avoid.

## 2. A cheap judge: DeepSeek sparse attention

The way out is a small, rough scorer that looks at all keys. The real attention then reads only the $k$ keys that the scorer liked best. This is **DeepSeek Sparse Attention** (DSA), from [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556). The scorer is called the **lightning indexer**:

$$
I_{t,s} = \sum_{j=1}^{H_I} w_{t,j} \cdot \text{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)
$$

The query token $t$ makes a few small queries $q^I$ and one weight $w$ for each. An earlier token $s$ makes one small key $k^I$, shared by all of them. We need only the order, so there is no softmax.

In V3.2 there are 64 index queries of 128 numbers, so one key costs $64 \times 128 = 8{,}192$ multiply-adds. That is 17 times less than 139,264. The real attention then runs on $k = 2{,}048$ keys. All heads of a token share one choice, because separate sets would be slow to fetch.

```python
q = self.q(x).unflatten(-1, (self.heads, -1))                # [B, T, H, d_index]
match = torch.einsum("bthd,bsd->bths", q, self.k(x)).relu()
scores = (self.w(x).unsqueeze(-1) * match).sum(dim=2)        # [B, T, S]
```

![For one new token a cheap indexer scores all 131,072 earlier tokens. The best 2,048 are kept, and only those are read by the real attention](../images/dsa-flow.svg)

Cheap work touches every token, expensive work touches only the chosen ones. The dashed cells still exist. They were not chosen now, but the next token may choose them. That is why the cache does not shrink.

### Training the judge

As in lesson 6.33, a top-k has no gradient, so the language loss cannot tell the indexer that it chose badly. DeepSeek gives it its own teacher. Average the real attention weights over the heads. That is a distribution $p$ over the keys. Train the softmax of the index scores to match it, with the KL divergence from course 2:

$$
L_I = \sum_t D_{KL}\big(p_t \,\|\, \text{softmax}(I_t)\big)
$$

**By hand.** The heads put $[0.5, 0.25, 0.25]$ on three keys. An untrained indexer scores them all 0, so its softmax is $\tfrac13$ each. The loss is $0.5 \ln 1.5 + 2 \times 0.25 \ln 0.75 = 0.2027 - 0.1438 = 0.0589$.

V3.2 started from a trained model with full attention and went through two stages:

1. **Warm-up.** Attention stays full, the model is frozen, and only the indexer learns, for 1,000 steps.
2. **Sparse training.** The top-k is switched on and everything is trained, for 943.7 billion tokens. The model learns from the language loss only, the indexer from the KL loss only, now taken over the chosen keys.

### Three things DSA does not do

**It does not make attention linear.** The indexer still looks at every key. At 131,072 tokens the work per layer falls from $1.83 \times 10^{10}$ to $1.36 \times 10^{9}$ multiply-adds, 13.4 times less. Of what remains, 79% is the indexer. The gain can never pass 17.

**It does not shrink the cache.** Any old token may be chosen later, so all are kept, plus one index key each.

**It does not help short texts.** Below 2,048 tokens, every key is chosen and the indexer is extra work. The two cost the same where $139{,}264\,L = 8{,}192\,L + 2{,}048 \times 139{,}264$, which gives $L = 2{,}176$.

## 3. Compress first, then choose

[DeepSeek-V4](https://arxiv.org/abs/2606.19348) first merges neighbouring tokens into **blocks**. A block of $m$ tokens gets one cache entry, a weighted average. Learned matrices compute the contents $c$ and the gate scores $z$ from the tokens:

$$
C_i = \sum_{j \in \text{block } i} \text{softmax}(z)_j \odot c_j
$$

Every channel has its own weights. **By hand.** One channel, $m = 2$, contents 10 and 40, gate scores $0$ and $\ln 3$. The softmax is $[\tfrac14, \tfrac34]$, and the entry is $2.5 + 30 = 32.5$.

From 32.5 nobody can get 10 and 40 back. **Selection leaves the chosen keys exact. Compression loses detail for good**, though only within one block.

V4 uses two sizes, in alternating layers:

- **Compressed Sparse Attention (CSA)**: $m = 4$, then an indexer picks the top 1,024 blocks (512 in the smaller V4-Flash). Each entry also mixes in the four tokens before its block, which softens the cuts.
- **Heavily Compressed Attention (HCA)**: $m = 128$ and no choice. Every query reads all blocks.

![Which of sixteen earlier tokens one new token reads, under five rules](../images/which-keys.svg)

**Why the small window?** A block can be read only when all of its tokens are in the past. Otherwise a token would see its own future, mixed into the average. So the newest tokens, usually the most useful ones, would be missing. V4 adds the last 128 tokens uncompressed to every query. That also covers the unfinished block.

## 4. The bill at one million tokens

Count the bytes that one token adds to the cache. We leave out the small scale factors of the 8-bit and 4-bit formats ([lesson 6.28](../intermediate/28-quantised-inference.md)).

**V3.2.** Per layer: 512 numbers of latent in 8 bits, 64 rotary numbers in 16 bits, and an index key of 128 numbers, which [DeepSeek's code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py) stores in 8 bits. That is $512 + 128 + 128 = 768$ bytes, and over 61 layers

$$
61 \times 768 = 46{,}848 \text{ bytes per token}
$$

DeepSeek itself prints 48,068 (Figure 1 of the V4.1 paper below). The difference is 20 bytes per layer, which fits one 4-byte scale factor for every 128 numbers in 8 bits.

**V4-Pro.** One entry holds 512 numbers and serves as key and value for all heads: 448 in 8 bits and 64 rotary ones in 16 bits, so 576 bytes. A CSA entry also needs an index key of 128 numbers in 4 bits, 64 bytes. The configuration file lists 30 CSA and 31 HCA layers:

$$
30 \times \frac{576 + 64}{4} + 31 \times \frac{576}{128} = 4{,}800 + 139.5 = 4{,}939.5 \text{ bytes per token}
$$

The ratio is 9.5, the same as in Figure 1 of the V4 paper. At 1,048,576 tokens the two caches are 49.1 GB and 5.2 GB. The windows add a fixed amount that does not grow.

Now the work of attention for one new token at that length, in billions of multiply-adds. In V4-Pro one entry costs $128 \times (512 + 512) = 131{,}072$.

| | Sum per layer | Layers | Total |
|---|---|---|---|
| V3.2, indexer | $1{,}048{,}576 \times 8{,}192$ | 61 | 524.0 |
| V3.2, chosen keys | $2{,}048 \times 139{,}264$ | 61 | 17.4 |
| V4-Pro, CSA indexer | $262{,}144 \times 8{,}192$ | 30 | 64.4 |
| V4-Pro, CSA chosen and window | $(1{,}024 + 128) \times 131{,}072$ | 30 | 4.5 |
| V4-Pro, HCA | $(8{,}192 + 128) \times 131{,}072$ | 31 | 33.8 |

That is 541.4 against 102.8. Add the active parameters, 37 and 49 billion, and we get 578 against 152, or 3.8 times less. The paper says 3.7. Our count reproduces the published claim closely, which is a good reason to believe it.

One remark on fairness: the configuration file limits V3.2 to 163,840 tokens, so at one million V4 is compared with a V3.2 that nobody uses.

> Run it yourself: `python code/sparse_attention_lab.py cost --context 4096 131072 1048576`. Compare the attention work with the 37 or 49 billion of the rest: from which length does attention dominate?

**Where it went next.** The next factor to cut is the number of layers that own a cache. [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) (September 2026) has 40 layers, of which only four store keys for the whole context. Two use just a window, and the other 34 borrow. The paper gives 890 bytes per token. [Lesson 6.17](../intermediate/17-smaller-attention.md) shows how a layer can borrow a cache.

## 5. A second look at the residual connection

Now look at the plus sign. In [lesson 6.8](../beginner/08-transformer-block.md) every layer reads the stream and adds to it: $x \leftarrow x + F(x)$.

[Hyper-connections](https://arxiv.org/abs/2409.19606) (HC) keep $n$ streams instead of one, stacked as the rows of $X$. A layer does three things:

$$
X \leftarrow B X + C\, F(A X)
$$

- $A$ (one row of $n$ numbers) mixes the streams into **one** normal input. The layer itself does not change.
- $C$ (one column) says how strongly the result is written to each stream.
- $B$ ($n \times n$) mixes the streams with each other.

With $n = 1$ and $A = B = C = 1$ this is the ordinary residual connection. In mHC (section 6), $n = 4$, and all three are computed from the current token.

**By hand.** Two streams of width 1, $X = [1, 3]$. Take $A = [0.5, 0.5]$, a layer $F(x) = 10x$, $C = [1, 0.5]$ and $B = \begin{bmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{bmatrix}$.

- The layer reads $0.5 + 1.5 = 2$ and returns 20.
- Mixing: $BX = [0.9 + 0.3,\ 0.1 + 2.7] = [1.2,\ 2.8]$.
- Writing: $[1.2 + 20,\ 2.8 + 10] = [21.2,\ 12.8]$.

In code this is `B @ X + C.unsqueeze(1) * layer(A @ X)`.

What is it for? The width of the stream limits how much a layer can pass on to later layers. More streams give more room, while the expensive part, $F$, costs the same.

## 6. Why it explodes, and the constraint

The plain residual has a straight path: a 1 that survives any depth. Now that path is a product of matrices, $B_L \cdots B_2 B_1$. V4-Pro has 61 blocks with two such steps each, so 122 factors.

Say each $B$ has rows that add up to 1.1 instead of 1. A signal equal in all streams grows by $1.1^{122} = 112{,}178$. With 0.9 it shrinks to $0.9^{122} = 0.0000026$. In a 27B model, DeepSeek measured gains of up to about 3,000 along this path, together with jumps in the loss.

[Manifold-constrained hyper-connections](https://arxiv.org/abs/2512.24880) (mHC) allow only certain matrices $B$: no negative entries, every row adds up to 1, and every column adds up to 1. Such a matrix is called **doubly stochastic**. Three facts make it the right choice:

- **Rows.** A signal that is equal in all streams stays as it is: $B\mathbf{1} = \mathbf{1}$. Columns do the same for the gradient on the way back.
- **Products.** If $B_1$ and $B_2$ have the property, so does $B_2 B_1$, since $B_2 B_1 \mathbf{1} = B_2 \mathbf{1} = \mathbf{1}$, and no negative number can appear. So it holds at any depth.
- **Length.** Such a matrix is an average of matrices that only reorder the streams (Birkhoff's theorem). Reordering keeps a vector's length, and an average of vectors is never longer than the longest.

### Getting there: Sinkhorn

To turn 16 free numbers into such a matrix, make them positive with exp. Then divide each column by its sum, then each row by its sum, and repeat. This is the **Sinkhorn-Knopp** method.

**By hand.** Start with $\begin{bmatrix} 1 & 3 \\ 1 & 1 \end{bmatrix}$. The column sums are 2 and 4, which gives $\begin{bmatrix} 0.5 & 0.75 \\ 0.5 & 0.25 \end{bmatrix}$. The row sums are now 1.25 and 0.75, which gives $\begin{bmatrix} 0.4 & 0.6 \\ 0.667 & 0.333 \end{bmatrix}$. The rows are right and the columns, at 1.067 and 0.933, are closer. The limit has 0.366 on the diagonal and 0.634 beside it.

mHC stops after 20 rounds, so the sums are only nearly 1. The paper reports a largest gain of about 1.6 over the whole depth, in place of 3,000.

### What the constraint does not promise

**The streams can still melt together.** Take $B = \begin{bmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{bmatrix}$. The average of the streams has eigenvalue 1 and survives. The *difference* between them has eigenvalue $0.9 - 0.1 = 0.8$, and $0.8^{122}$ is about $10^{-12}$. What an early layer wrote into one stream only is now spread over both. To carry a difference through, $B$ must stay close to the identity: with 0.999 and 0.001, $0.998^{122} = 0.78$ is left. But then it hardly mixes. A later paper with [another constraint](https://arxiv.org/abs/2603.20896) names both problems.

**The stream itself still grows.** The constraint is on $B$ only, and the layers still add their outputs.

> Run it yourself: `python code/sparse_attention_lab.py depth`

It multiplies 122 random matrices close to the identity, once free and once after Sinkhorn, and trains nothing. See how far the largest row sum moves from 1, and what share of a difference between streams is left. A calm row sum with almost no difference left is the melting above.

### What it costs

The extra parameters are few: $(n^2 + 2n) \times nd = 24 \times 28{,}672 = 688{,}128$ per step at width 7,168, or 84 million over 122 steps. Memory traffic is the real cost. By the count in the mHC paper, a plain residual step reads and writes $3d$ numbers per token. A direct version of HC moves about $(8n + 2)d = 34d$. With merged kernels and recomputing, DeepSeek reports 6.7% more training time.

## 7. Who uses what

| Model | How attention saves work | Residual |
|---|---|---|
| [GLM-5](https://arxiv.org/abs/2602.15763) (February 2026) | DSA, 2,048 tokens. [GLM-5.2](https://huggingface.co/zai-org/GLM-5.2) shares one choice between four layers | |
| [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (April) | CSA and HCA | mHC, 4 streams |
| [MiniMax-M3](https://arxiv.org/abs/2606.13392) (June) | picks 16 blocks of 128 tokens; the tokens inside stay exact | |
| [Motif-3-Beta](https://huggingface.co/Motif-Technologies/Motif-3-Beta) | its own latent attention | a changed mHC, 4 streams |
| [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3) | hybrid: 69 linear layers, 24 with full MLA | attention residuals |
| [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (August) | hybrid: 36 linear layers, 12 that choose small blocks of tokens | gated, widened stream |
| [Hy4](https://huggingface.co/tencent/Hy4) | DSA, 2,048 tokens, one choice for up to four layers | another kind of hyper-connections, 4 streams |
| [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | the same, but the 24 now use DSA | attention residuals |

An empty cell means that we did not find a statement.

**Attention residuals** ([Kimi Team](https://arxiv.org/abs/2603.15031)) are the other answer to section 5. Each layer reads a softmax-weighted average of the results of earlier groups of layers. That is attention over depth, and the weights add up to 1.

![Three ways to pass results upwards. One stream that every layer adds to. Four streams that are mixed at every layer. Or a weighted choice among the results of all earlier groups of layers](../images/residual-paths.svg)

All three answer one question: what does a layer get to read from the layers below it?

**By hand, for the right column.** The embedding gave $[1, 0]$, the first group of layers $[0, 2]$, the second $[1, 1]$. A learned query gives them the scores $0$, $\ln 3$ and $0$, so the softmax is $[0.2, 0.6, 0.2]$. The next layer reads

$$
0.2\,[1,0] + 0.6\,[0,2] + 0.2\,[1,1] = [0.4,\ 1.4]
$$

A plain residual path would hand it the sum $[2, 3]$. In Kimi K3 the groups have 12 layers ([report](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf), section 2.2). Inside a group, a layer also reads the sum of what its own group has written so far.

## 8. What is shown and what is claimed

Ask one question of each result: **what was held equal?**

| Statement | Evidence | How strong |
|---|---|---|
| Sparse attention costs far less at long contexts | Arithmetic, which we redid | Strong |
| Choosing keys keeps quality close to full attention | MiniMax trained two models of 109B parameters on the same 3 trillion tokens, one sparse and one full. The training losses are nearly equal, and single tests differ in both directions. GLM's test of recall at 128K on a smaller model: 79.21 full, 78.86 sparse, but the sparse one had 150 billion tokens of extra training | Good, from two groups, on the tests they chose |
| Free HC becomes unstable at scale, mHC does not | Gains and loss curves of a 27B model, plus the proof above | Good, for one setting |
| mHC makes a better model | Loss lower by 0.021 than the plain residual at 27B, and higher on all 8 tests. In Kimi's table a light version of mHC also beats the plain residual at five sizes (1.694 against 1.719 at the largest) | Fair. We found no range over seeds |
| V4 is good *because of* CSA, HCA or mHC | None. The V4 paper has no test that removes one part | Not shown |

The last row matters most. V4 also changed the optimiser, the data and the post-training. Its authors write themselves that keeping many tricks "made the architecture relatively complex".

### A theorem, read with care

A [paper of November 2026](https://arxiv.org/abs/2611.39147) proves that sparse attention with too few keys cannot solve a certain task: compute an address from bits all over the text, then look it up. It suggests that this may be why open models fall behind closed ones.

The proof needs small states per token and $k$ below about $N^{1/(L-1)}$, for $L$ layers and a table of $N$ entries. The same paper shows that $k^{L-1} \ge N$ is *enough* to solve the task. With $k = 1{,}024$ and $N = 1{,}048{,}576$ we have $k^2 = N$, so three layers suffice, and real models have dozens. (Compressed blocks are not single tokens, so for V4 this is a rough guide.) So the theorem does not show that today's models are limited, and the link to the gap rests on timing.

## 9. The lab: the same number of keys, chosen four ways

A two-layer model with four heads is trained with full attention. Then the model is frozen and only the indexer learns, as in stage 1. Now each query may read only $k$ keys:

- **window**: the last $k$
- **exact**: the best $k$ by the real attention weights; this saves nothing and shows what the indexer could reach
- **indexer**: the best $k$ by the cheap score
- **indexer, trained on**: the same, after 500 more steps with the sparse choice switched on, as in stage 2

There are two tasks. **Copy** is that of lesson 6.35: each answer sits in one earlier place. In **count**, the model must say how many small symbols have come so far, so every earlier token matters.

> Run it yourself: `python code/sparse_attention_lab.py select --task copy --length 32`

> Run it yourself: `python code/sparse_attention_lab.py select --task count --length 16`

The score is the share of correct answers on 256 fixed test strings, for three seeds. Guessing gives 0.0625 on copy. How to read it:

- **Start with "all keys".** If it is not close to 1 on copy, the model has not learned the task. Raise `--steps`.
- **Exact and indexer are close**: the cheap judge has learned to choose. If exact is much better, train the indexer longer.
- **Both beat the window on copy**: the choice depends on the content, as in section 1.
- **Exact itself falls on count**: then no indexer can save you, because the task needs many keys and not the right few.
- **Training on helps**: be careful. The "all keys" model did not get the 500 extra steps. Exercise 4 asks you to add this control.

## 10. Where it breaks

**Many equal weights.** If a thousand keys each hold a thousandth, any small choice loses most of the sum. Totals, averages and "does this appear anywhere?" are the questions to test.

**Exact strings after compression.** An identifier cut into blocks of 4 survives only as averages. Selection does not have this problem. Test recall of numbers and names at *your* length.

**A choice that is not repeatable.** GLM's authors report that non-deterministic top-k operators ruined reinforcement learning after a few steps. They use a slower one that always gives the same result.

**Small models.** With a context of 256 tokens, like ours, there is nothing to save.

## Exercises

**1. By hand.** In the table of section 1, read only tokens 2 and 4. What comes out? (Answer: $(12 + 2) / 0.65 = 21.54$.)

**2. By hand.** A model needs 65,536 multiply-adds per key in full attention and 4,096 in its indexer, with $k = 1{,}024$. From which length does it save work, and what is the largest possible gain? (Answer: $65{,}536\,L = 4{,}096\,L + 1{,}024 \times 65{,}536$ gives $L = 1{,}092.3$. The gain cannot pass $65{,}536 / 4{,}096 = 16$.)

**3. By hand.** V4-Flash has 21 CSA, 20 HCA and 2 window-only layers, with the same entry sizes as V4-Pro. Find its bytes per token. (Answer: $21 \times 160 + 20 \times 4.5 = 3{,}450$. The V4.1 paper prints 3,514; we left out the scale factors.)

**4. Harder.** In `select`, give the full-attention model the same 500 extra steps and print its score.

## Check yourself

<details>
<summary>Why does DSA not give a smaller cache?</summary>

The choice is made anew for every query. A token that nobody has read so far may be chosen next, so all entries stay.
</details>

<details>
<summary>A new model has sparse attention and scores higher than the last one. What do you ask?</summary>

What else changed. Only a pair of models with the same data, size and steps, with and without the part, says something about the part.
</details>

## Summary

- Most attention weights are near zero, but you must look to know which. DSA looks cheaply at all keys and carefully at $k$ of them.
- Selection cuts work and keeps keys exact. Compression also cuts the cache, and loses detail inside a block. DeepSeek-V4 uses both.
- Hyper-connections keep several residual streams. Free mixing can explode over 122 steps. Doubly stochastic mixing cannot, but it may melt the streams together.
- The savings are arithmetic. Equal quality has some fair tests behind it. What each part adds to a finished model is mostly not shown.

**Next: [NEW-2 Diffusion Language Models](NEW-2-diffusion-language-models.md).** So far each new token cost one pass. Next: models that repair a whole block of blanks in a few passes, and what that costs in quality.

## Further reading

- DeepSeek-AI, [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556) (2025). Section 2 is three pages and describes DSA in full.
- DeepSeek-AI, [*DeepSeek-V4*](https://arxiv.org/abs/2606.19348) (2026). Sections 2.2 and 2.3, and 4.2 for the settings.
- Xie and others, [*mHC*](https://arxiv.org/abs/2512.24880) (2025), after Zhu and others, [*Hyper-Connections*](https://arxiv.org/abs/2409.19606) (2024).
