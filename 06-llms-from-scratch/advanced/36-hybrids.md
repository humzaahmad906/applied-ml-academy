# 6.36 Linear Attention, State Space Models and Hybrids

Attention remembers everything and pays for it: the KV cache grows with every token. A recurrent network remembers in a fixed space, but its training is a queue. This lesson is about models that try to get both good sides: training in parallel, and a memory that never grows.

They almost manage it. The "almost" has a precise mathematical reason, which you will prove in four lines. It explains why so many recent long-context models are **hybrids**: mostly cheap layers, with a few layers of real attention.

By the end you will be able to:

- turn attention into a running sum, and check that both forms agree
- say exactly how many facts a fixed state can hold
- read the names S4, Mamba and Mamba-2 as answers to three small questions
- work out the memory of a hybrid from its model card
- test the recall limit yourself on a copy task

**You need:** attention ([lesson 6.6](../beginner/06-attention-by-hand.md)), the KV cache ([lesson 6.12](../beginner/12-kv-cache.md)), recurrence ([lesson 6.35](35-recurrent-networks.md)), and matrix rank: lesson 2.17 (Rank: how much a matrix really says). **Time:** about 2.5 hours, plus training time.

The code is in [`code/linear_attention_lab.py`](../code/linear_attention_lab.py). The experiments have not been run yet, so this lesson reports no scores.

## 1. The problem

Take a model with 48 layers, 2 key-value heads per layer, 256 numbers per head and 2 bytes per number. These are the attention settings of a real model that we meet in section 8. With the formula of lesson 6.12, each token costs

$$
2 \times 48 \times 2 \times 256 \times 2 = 98{,}304 \text{ bytes}
$$

That model accepts 262,144 tokens. If every layer used ordinary attention, a full context would need 25.8 GB of cache, for **one** conversation. And each new token has to read all of it.

Smaller attention ([lesson 6.17](../intermediate/17-smaller-attention.md)) cuts the price per token. It does not change the shape of the problem: the memory still grows with every token. We want to change the shape.

## 2. Change the order of the multiplication

Write attention for one query $q$ over the past, before dividing by $\sqrt{d}$:

$$
o = \frac{\sum_j \exp(q \cdot k_j)\, v_j}{\sum_j \exp(q \cdot k_j)}
$$

The trouble sits in $\exp(q \cdot k_j)$. It ties each query to each key, so we must keep every key until its query comes.

Now replace the exponential by something that comes apart: a dot product of two feature vectors, $\phi(q) \cdot \phi(k_j)$. The function $\phi$ must give positive numbers, so that the weights stay positive. [Katharopoulos and others](https://arxiv.org/abs/2006.16236) used $\phi(x) = \text{elu}(x) + 1$, a smooth curve that is always above zero.

The query no longer depends on $j$, so it moves out of the sum:

$$
o = \frac{\sum_j \big(\phi(q) \cdot \phi(k_j)\big)\, v_j}{\sum_j \phi(q) \cdot \phi(k_j)}
= \frac{\phi(q)^\top \overbrace{\sum_j \phi(k_j)\, v_j^\top}^{S}}{\phi(q)^\top \underbrace{\sum_j \phi(k_j)}_{z}}
$$

That is the whole trick, and it is only brackets. $(QK^\top)V$ needs a matrix with one entry for each pair of tokens. $Q(K^\top V)$ does not. The softmax stands in the way of moving the brackets, and we removed it.

$S$ is a table of size $d \times d$, and $z$ is a vector of size $d$. **They do not depend on the query.** So they can be built before the query arrives, one token at a time:

$$
S_t = S_{t-1} + \phi(k_t)\, v_t^\top \qquad z_t = z_{t-1} + \phi(k_t)
$$

This is a recurrent network, with a state $(S, z)$. But there is no $\tanh$ around the state, just a sum. That will matter in section 6.

![Softmax attention keeps every key and value, linear attention adds them into one table](../images/growing-or-fixed.svg)

## 3. By hand, and what we lost

Use single numbers and $\phi(x) = x$. The keys are 1 and 2, and the values are 10 and 40. The query is 1.

$$
S = 1 \times 10 + 2 \times 40 = 90 \qquad z = 1 + 2 = 3 \qquad o = \frac{1 \times 90}{1 \times 3} = 30
$$

The long way gives the same: weights $1/3$ and $2/3$, so $10/3 + 80/3 = 30$.

Softmax on the same numbers has weights 0.269 and 0.731, and returns 31.93. So far the two look alike. Now make the query stronger, $q = 10$. The scores are 10 and 20, softmax puts nearly all its weight on the second key, and returns 40.00.

And linear attention? $\frac{10 \times 90}{10 \times 3} = 30$. The query cancels.

With one number per key that is extreme. With more numbers the query does have a say, through its *direction*. But making it longer never makes the choice sharper, because $\phi(q) \cdot \phi(k)$ grows by the same factor for every key. (With elu + 1 this holds roughly, not exactly.) **Softmax can select. Linear attention can only mix.**

## 4. Two ways to compute one thing

In training we know all the tokens, so we compute every $S_t$ at once with a cumulative sum:

```python
def linear_attention(q, k, v):                                         # [..., T, d]
    fq, fk = phi(q), phi(k)
    S = (fk.unsqueeze(-1) * v.unsqueeze(-2)).cumsum(dim=-3)            # [..., T, d, d]
    z = fk.cumsum(dim=-2)                                              # [..., T, d]
    top = (fq.unsqueeze(-2) @ S).squeeze(-2)
    return top / (fq * z).sum(dim=-1, keepdim=True)
```

While generating, we take one step:

```python
def linear_attention_step(q, k, v, S, z):                              # q, k, v: [..., d]
    fq, fk = phi(q), phi(k)
    S = S + fk.unsqueeze(-1) * v.unsqueeze(-2)
    z = z + fk
    out = (fq.unsqueeze(-2) @ S).squeeze(-2) / (fq * z).sum(dim=-1, keepdim=True)
    return out, S, z
```

The script compares both with a third version that builds the full matrix of weights. All three must agree, or one is wrong.

> Run it yourself: `python code/linear_attention_lab.py check`

**What does it cost?** Take one layer of our model: 8 heads of size 32. The state holds $8 \times (32 \times 32 + 32) = 8{,}448$ numbers. The KV cache holds $2 \times 256 = 512$ numbers per token. So the fixed state is *bigger* until token 17, and after that it is free. At our context of 256 tokens the cache is 15.5 times larger. At 262,144 tokens it is not a contest.

To see the cost in time, measure one new token with more and more tokens before it:

> Run it yourself: `python code/linear_attention_lab.py speed`

The linear column should not depend on the length of the past. If the softmax column is flat too at short lengths, you are measuring the overhead of the calls and not the work. Look at the longer ones.

## 5. How much fits in the state?

Think of $S$ as a phone book: write names and numbers in, then look one up. When is the answer exactly right?

Store $n$ pairs, and ask for each of them. Put the features of the $n$ queries in a matrix $\Phi_q$ ($n \times d$), those of the keys in $\Phi_k$, and the values in $V$. The $n$ answers are

$$
O = D\, \Phi_q\, \Phi_k^\top\, V
$$

where $D$ is a diagonal matrix that does the division. We want $O = V$ for *any* values. So we need $D\, \Phi_q \Phi_k^\top = I$, the identity matrix of size $n$. That has rank $n$. But a product with an inner size of $d$ has rank at most $d$. Therefore

$$
n \le d
$$

**One head with $d$ features can return at most $d$ arbitrary facts exactly.** No training gets around this, because it holds for every choice of $\phi$, keys and queries. Softmax attention escapes, since $\exp(QK^\top)$ is not a product of two thin matrices and may have full rank.

Three honest limits of this proof. It is about *exact* answers. A model that only has to pick the right word out of 16 can live with some error. It is about *arbitrary* values, and text has patterns, so much of it need not be stored. And a model has many heads and layers, each with its own state. So the wall is soft and further away than $d$, but it is there. A cache has no such wall.

## 6. State space models

The second family comes from control engineering. Take the simplest linear memory, one number $h$ that fades and is topped up:

$$
h_t = a\, h_{t-1} + b\, x_t \qquad y_t = c\, h_t
$$

This is a **state space model**, or SSM. The real ones use a vector for $h$ and matrices for $a$, $b$ and $c$. Compare it with lesson 6.35: it is a plain RNN with the $\tanh$ removed. What did removing it buy?

**By hand.** Let $a = 0.5$, $b = c = 1$, and inputs 1, 0, 0, 2. Step by step: 1, 0.5, 0.25, and $0.125 + 2 = 2.125$.

Now unroll it. The last answer is $0.5^3 \times 1 + 0.5^0 \times 2$. Each input is multiplied by a power of $a$ that depends only on how long ago it came. That is a **convolution** with the kernel $1, a, a^2, a^3, \dots$, and convolutions run in parallel.

There is a second parallel way, which works even if $a$ changes at every step. Two steps in a row, $(a_1, u_1)$ then $(a_2, u_2)$ with $u = b\,x$, act like one step:

$$
h \;\to\; a_2(a_1 h + u_1) + u_2 = (a_2 a_1)\,h + (a_2 u_1 + u_2)
$$

So steps can be **joined** before we know $h$. Join steps 1 and 2 of the example: $(0.25,\ 0.5)$. Join steps 3 and 4: $(0.25,\ 2)$. Both joins can happen at the same time. Join the results: $0.25 \times 0.5 + 2 = 2.125$. Four steps took two rounds, and 1,024 steps take ten. This is a **parallel scan**. With a $\tanh$ in the chain you cannot do it, because two squashed steps do not make one squashed step.

Now the three names, as three questions.

**S4: how do we keep the memory useful over thousands of steps?** With a random $a$ it fades or explodes, as in lesson 6.35. [S4](https://arxiv.org/abs/2111.00396) starts from a specially structured matrix, designed so that the state is a good summary of the past, and computes the long convolution efficiently.

**Mamba: how can the memory depend on the content?** In S4, $a$ and $b$ are the same for every token, so "Lily" and "the" are remembered equally well. [Mamba](https://arxiv.org/abs/2312.00752) lets the token choose. The main dial is a step size $\Delta$. In its simplest form,

$$
a = e^{-\Delta} \qquad b = 1 - e^{-\Delta}
$$

| $\Delta$ | Keep the old ($a$) | Write the new ($b$) |
|---|---|---|
| 0.1 | 0.905 | 0.095 |
| 2 | 0.135 | 0.865 |

A small $\Delta$ says "this word is filler, move on". A large one says "this matters, write it down". It is the LSTM's pair of gates in one dial, except that it depends on the current token and not on the state. That exception is what keeps the chain linear in $h$, so the scan still works. The convolution does not, because there is no longer one fixed kernel. The paper's other half is about making the scan fast on a GPU.

**Mamba-2: is this really different from attention?** No. Put a fading factor $a_t$ (one number) into linear attention, and unroll it:

$$
S_T = a_T\, S_{T-1} + \phi(k_T)\, v_T^\top = \sum_j \Big(\prod_{i=j+1}^{T} a_i\Big)\, \phi(k_j)\, v_j^\top
$$

This is linear attention with a mask. In place of 1 for "may look", the entry for token $j$ is the product of all fading factors since then. With $a = 0.5$ the third row of the mask is $[0.25,\ 0.5,\ 1]$. With $a = 1$ it is the ordinary causal mask. [Mamba-2](https://arxiv.org/abs/2405.21060) is built on this equality. In training it uses the matrix form inside short chunks, because GPUs are best at large matrix products, and it passes the state from chunk to chunk. (It leaves out the division by $z$.)

So these are not rival ideas. They are one operation: **a linear recurrence, with a choice of what to keep, what to write, and how to compute it.** And all of them carry a state of fixed size, so all of them meet the wall of section 5.

## 7. Better writing: replace, do not add

Say the text states "the door is red" and later "the door is blue". Linear attention adds both under the key "door". Fading helps, but it fades *everything*, not just the door.

The **delta rule** looks up what is stored under the key and writes only the difference:

$$
S \leftarrow S + k\,\big(v - S^\top k\big)^\top \qquad (k \text{ of length } 1)
$$

Let the key be $[1, 0]$, and write 10, then 50. Adding gives 60. The delta rule reads 10, adds the difference of 40, and holds 50.

Now a second key that is close to the first. Start again with 10 under $[1, 0]$, then write 50 under $[0.6, 0.8]$:

- Read the old content for the new key: $0.6 \times 10 = 6$. The difference is 44.
- The table becomes $[10 + 0.6 \times 44,\ 0.8 \times 44] = [36.4,\ 35.2]$.
- Read the new key: $0.6 \times 36.4 + 0.8 \times 35.2 = 50$. Exact.
- Read the first key: 36.4. It was 10.

The last write is always exact, and it damages its neighbours. Better writing uses the room well, but it does not make more room.

### One update, five names

Reports of 2025 and 2026 name Gated DeltaNet, Kimi Delta Attention and RWKV-7. Are these new ideas?

Mostly they are new mixtures. Each one changes the table in up to three steps: **fade** the old content, **erase** what stands under the new key, **write** the new value.

**By hand.** The table holds 10 under key A and 20 under key B. Now 50 arrives under key A. Where a layer fades, it keeps 0.9. Where it erases, it erases and writes with strength 0.5.

| Layer | Under A | Under B | What it can do |
|---|---|---|---|
| Linear attention | $10 + 50 = 60$ | 20 | only write |
| Mamba-2 | $9 + 50 = 59$ | 18 | fade everything by one factor, write |
| Delta rule | $5 + 25 = 30$ | 20 | erase and write |
| [Gated DeltaNet](https://arxiv.org/abs/2412.06464) | $0.9 \times 5 + 25 = 29.5$ | 18 | fade everything by one factor, erase, write |
| [Kimi Delta Attention](https://arxiv.org/abs/2510.26692) (KDA) | $9 - 4.5 + 25 = 29.5$ | 20 | fade each channel by its own factor (here A by 0.9, B by 1), erase, write |

The picture shows the last row.

![A memory with two entries is changed in three steps: one entry fades from 10 to 9, half of it is erased to 4.5, and half of the new value 50 is added to give 29.5. The other entry stays 20](../images/fade-erase-write.svg)

The models differ in which of the three steps they have, and in how finely they can set them.

[RWKV-7](https://arxiv.org/abs/2503.14456) belongs to the same family. It has a decay for each channel, and an erase step with a strength for each channel. RWKV [began](https://arxiv.org/abs/2305.13048) as an RNN that trains in parallel like a transformer, and [a version of August 2026](https://huggingface.co/RWKV/RWKV7-13.3B-20260805) has 13.3 billion parameters. It has no attention layers at all, so it meets the wall of section 5.

If you want the formulas, with fading $\alpha$ and strength $\beta$:

- Gated DeltaNet: $S \leftarrow \alpha\,(I - \beta\, k k^\top)\, S + \beta\, k v^\top$, where $\alpha$ is one number
- KDA: $S \leftarrow (I - \beta\, k k^\top)\,\mathrm{Diag}(\alpha)\, S + \beta\, k v^\top$, where $\alpha$ has one number per channel of the key

Finer control does not add room. The table still has $d$ rows, one per feature of the key.

## 8. The recall wall, and hybrids

Does the wall matter for real models? [Waleffe and others](https://arxiv.org/abs/2406.07887) trained models of 8 billion parameters on the same data and gave them a phone book to look things up in. The transformer stayed close to 100% up to the 4,096 tokens it was trained on. Mamba and Mamba-2 began to fail beyond about 500 tokens. The wrong answers were often *nearly* right, with several digits in place. That is what an overfull table looks like.

On many other tests the Mamba models matched or beat the transformer. So the state is fine for most of what language needs, and bad at one thing: looking up an exact detail.

The answer is almost obvious. Keep the cheap layers, and add a few attention layers for the lookups. In the same paper, a model with 7% attention layers beat the transformer on all 12 standard tests. This is a **hybrid**. Six published recipes:

| Model | Layers that mix tokens |
|---|---|
| [Jamba](https://arxiv.org/abs/2403.19887) | 1 attention for every 7 Mamba |
| [Nemotron-H 8B](https://arxiv.org/abs/2504.03624) | 4 attention, 24 Mamba-2 |
| [Qwen3-Next 80B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | 12 attention, 36 Gated DeltaNet |
| [Nemotron 3 Ultra](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16/blob/main/config.json) (2026) | 12 attention, 48 Mamba-2 |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) (August 2026) | 16 attention, 48 Gated DeltaNet |
| [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json) (June 2026) | 24 attention, 69 Kimi Delta Attention |

The first three were checked on 23 December 2026, the last three on 25 December 2026.

![Five models as strips of layers. Most layers keep a state of fixed size. Between one in eight and about one in four is an attention layer with a growing cache](../images/hybrid-stacks.svg)

The recipes differ in the fixed-size layer they use, but the share of attention stays between one in eight and about one in four.

Every strip counts only the layers that mix tokens, so the shares can be compared. Kimi K3 ends with two attention layers in a row, and the others spread theirs almost evenly. The pattern to remember is the same everywhere: a cheap stack, with an exact lookup every few layers. The last strip, [olmicro](https://huggingface.co/allenai/olmicro-2.7b-base), shows that a small open model of 2.7B uses the same recipe, with 1 in 5.

In several models of 2026 the few attention layers are sparse as well ([lesson 6.37](37-sparse-attention-and-new-residuals.md)).

**A trap when you compare them.** Nemotron-H says that 8% of its layers are attention. It counts feed-forward layers as layers: 4 of 52. Qwen counts one mixer plus one feed-forward part as a layer: 12 of 48, or 25%. Count only the layers that mix tokens, and Nemotron-H has 4 of 28, or 14%. Always ask what is being counted.

**The memory of a hybrid.** Only the attention layers have a growing cache. For Qwen3-Next that is 12 layers, so each token costs $98{,}304 / 4 = 24{,}576$ bytes. The full context needs 6.4 GB in place of 25.8 GB, plus a fixed state in the other 36 layers. The curve still grows, at a quarter of the slope.

That also shows how to go further. To get a memory that stops growing completely, the remaining attention layers must use a sliding window (lesson 6.17), and then the exact lookup reaches only as far as the window.

## 9. The lab: copy a string

The task is pure recall: $n$ random symbols, a separator, then the same $n$ symbols again. Random symbols have no pattern, so there is nothing to compress. There are 16 symbols, so guessing scores 0.0625.

We train three small models from scratch for each length. They have two layers, four heads of size 16, the same number of weights, and the same number of steps:

- **softmax**: two layers of ordinary attention
- **linear**: two layers of linear attention
- **hybrid**: first a linear layer, then a softmax layer

> Run it yourself: `python code/linear_attention_lab.py copy --lengths 8 16 32 64 128`

The score is the share of symbols copied correctly on 256 new strings, for three seeds. Before you look, use section 5 to guess. One head can hold 16 exact facts, and one layer has four heads.

How to read it:

- **Linear drops as $n$ grows, softmax does not.** This is the wall. To be sure that the state is the cause, change its size and nothing else: `--heads 1` gives one head of size 64, with four times the state and the same number of weights. If the drop moves to longer strings, you have your cause.
- **All three drop.** Then you are not seeing the wall. You are seeing too little training. Raise `--steps` until softmax is near 1.0, and compare again.
- **None drops.** Also possible. Katharopoulos and others report that a larger linear model learned a copy task of up to 128 tokens as well as softmax did. Then make the strings longer.
- **The hybrid** answers one question: is a single attention layer enough for this task? One seed near 1.0 and another far below is a problem of training, not of room.

This is a toy. It says where the limit comes from. It does not say how good these models are at language.

## 10. When to use what

| Your case | Start with |
|---|---|
| Short contexts, a few thousand tokens | A plain transformer with GQA. The tools are mature, and the cache is small |
| Very long inputs, many users, limited memory | A hybrid |
| Exact lookups: code, tables, long lists of tools | More attention layers, and test recall at *your* length |
| Endless streams on a small device | A pure SSM or an LSTM |

Two practical warnings. A serving program for a hybrid must handle two kinds of memory. A cache can be cut back to an earlier token, for example to share a common beginning between users ([lesson 6.30](../intermediate/30-serving-internals.md)). A running state cannot, because the later tokens are already mixed in. You must have saved a copy at that point.

And you cannot swap the layers of a finished model for free. The mix is chosen before training. To see the choice in a published model, read the `layer_types` list in its configuration in `transformers`.

## Exercises

**1. By hand.** With $\phi(x) = x$, keys 1, 2, 3 and values 10, 40, 20, find $S$, $z$ and the output for query 1. (Answer: $S = 10 + 80 + 60 = 150$, $z = 6$, output 25.)

**2. By hand.** A one-number SSM has $a = 0.9$. After how many steps is less than half of an input left? (Answer: $0.9^6 = 0.531$ and $0.9^7 = 0.478$, so 7 steps.)

**3. By hand.** Join $(0.5, 1)$ and then $(0.2, 3)$ into one step, and check it with $h = 4$. (Answer: $(0.1,\ 3.2)$. One step: $0.4 + 3.2 = 3.6$. Two steps: $0.5 \times 4 + 1 = 3$, then $0.6 + 3 = 3.6$.)

**4. By hand.** A model has 32 token-mixing layers and 8 KV heads of size 128, with 2 bytes per number. One layer in 8 is attention. How large is the cache at 100,000 tokens, and how large would it be with attention everywhere? (Answer: 4 layers cost $2 \times 4 \times 8 \times 128 \times 2 = 16{,}384$ bytes per token, so 1.64 GB. With 32 layers it is 13.1 GB.)

**5. Turn the hybrid around.** Put the softmax layer first and the linear layer second. Does the copy task care about the order? Write down your guess and your reason first.

## Check yourself

<details>
<summary>Which single change turns attention into a recurrence?</summary>

Replacing the exponential of q times k by a product of features of q and features of k. Then the sum over past tokens no longer contains the query, and it can be kept as a running total.
</details>

<details>
<summary>Why can one head with 32 features not return 100 random facts exactly?</summary>

The matrix that maps stored values to answers has rank at most 32. Returning 100 arbitrary values exactly needs the identity matrix of size 100, which has rank 100.
</details>

<details>
<summary>An LSTM and Mamba both have gates. Why does only Mamba train in parallel?</summary>

Mamba's gates depend on the current token, not on the previous state, so the update is linear in the state, and steps can be joined in any grouping. An LSTM's gates depend on the last hidden state, so each step must wait.
</details>

<details>
<summary>A hybrid is advertised with "constant memory". What do you ask?</summary>

Whether it has full attention layers. If it does, its cache grows, only more slowly. If they use a sliding window, the memory is bounded, but exact lookup ends at the window.
</details>

## Summary

- Without the softmax, the brackets can move: attention becomes a running sum with a state of fixed size.
- The price is recall. One head with $d$ features returns at most $d$ arbitrary facts exactly.
- SSMs are the same kind of linear recurrence. S4 keeps the memory stable, Mamba lets each token choose what to keep, and Mamba-2 shows the link to attention.
- Hybrids keep a few attention layers for exact lookups. Their cache still grows, but with a smaller slope.

**Next: [6.37 Sparse Attention and New Residual Paths](37-sparse-attention-and-new-residuals.md).** A hybrid keeps a few attention layers for exact recall. Next, attention that reads only the keys it needs, and a residual path that is learned.

## Further reading

- Katharopoulos and others, [*Transformers are RNNs*](https://arxiv.org/abs/2006.16236) (2020). Short, and the source of sections 2 to 4.
- Gu and Dao, [*Mamba*](https://arxiv.org/abs/2312.00752) (2023), and Dao and Gu, [*Transformers are SSMs*](https://arxiv.org/abs/2405.21060) (2024).
- Waleffe and others, [*An Empirical Study of Mamba-based Language Models*](https://arxiv.org/abs/2406.07887) (2024). The comparison to read before you choose.
- Arora and others, [*Zoology*](https://arxiv.org/abs/2312.04927) (2023). Measures how much of the gap to attention is recall.
