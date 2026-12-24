# 6.12 The KV Cache

Our writing loop from lesson 6.11 has an absurd habit. To write token 200 of a story, it reads the whole story from the beginning. Then it adds one token, forgets everything, and reads the whole story again.

In this lesson we stop that. The text does not change at all. Only the work does.

By the end you will be able to:

- count the work of a writing loop with and without a cache
- prove which numbers inside the model can be kept, and which cannot
- add a cache to attention, with the right mask and the right positions
- test that the cached model gives the same scores
- work out the memory the cache needs, and say when the cache becomes invalid

**You need:** [lesson 6.6](06-attention-by-hand.md) (attention by hand), [lesson 6.7](07-heads-and-rope.md) (RoPE) and [lesson 6.11](11-decoding.md). **Time:** about 2 hours with the lab.

The code is [`code/kv_cache_lab.py`](../code/kv_cache_lab.py). The timing lab has not been run yet, so this lesson gives no measured speeds. It needs no trained model, because random weights take exactly as long as good ones.

```bash
python code/kv_cache_lab.py check      # cached and uncached must agree
```

## 1. Count the waste

Take a prompt of 10 tokens and write 200 new ones. For the first new token the model reads 10 positions, for the second 11, and for the last one 209:

$$
10 + 11 + \dots + 209 = 21{,}900 \text{ positions}
$$

There are only 209 different tokens to read. (The last new token is never fed back, because nothing is written after it.) So we do $21{,}900 / 209 = 105$ times the necessary work.

In general, for a prompt of $P$ tokens and $n$ new ones:

$$
\text{without a cache: } nP + \frac{n(n-1)}{2}
\qquad\qquad
\text{with a cache: } P + n - 1
$$

The first grows with the *square* of the answer length, and the second in a straight line.

## 2. What can we keep?

To write one token, we need the model's output at the *last* position only. Follow what that needs, layer by layer. In one attention layer, the new token $t$ computes

$$
o_t = \sum_{j \le t} \text{softmax}_j\!\left(\frac{q_t \cdot k_j}{\sqrt{d}}\right) v_j
$$

From the new token itself it needs $q_t$, $k_t$ and $v_t$. From all *earlier* tokens $j$ it needs just two things: $k_j$ and $v_j$. It never uses their queries, and it never uses their outputs.

So the plan is to store $k_j$ and $v_j$ for every token in every layer. This works only if they do not change when a new token arrives.

### Why they do not change

**Claim.** In a causal model, the vector of position $j$ in every layer depends only on tokens 1 to $j$.

- **At the bottom** the vector of position $j$ is the embedding of token $j$ (plus its position, if positions are learned). It depends on nothing else.
- **One layer up.** Suppose the claim holds for the input of a layer. Attention at position $j$ mixes only positions up to $j$, because of the causal mask, and each of those depends only on tokens up to $j$. The norm, the feed-forward part and the residual additions work on each position alone. So the claim holds for the output too.

Repeat this from layer to layer, and it holds everywhere. Since $k_j$ and $v_j$ are made from the vector of position $j$, a token that arrives later cannot change them. They can be stored.

The proof also shows where a cache is *not* allowed. A masked language model such as BERT (lesson 6.10) lets position $j$ look to the right. There, every new token changes every key and value in every layer after the first.

### Why not keep something else?

| Could we keep... | Answer |
|---|---|
| the queries? | They are used once, by their own token, and never again |
| the attention weights? | They belong to old rows. The new token needs a new row, over all keys |
| the vectors that go into each layer, and compute $k$ and $v$ from them when needed? | It is correct, but then two matrix products for *every* old token come back at each step |

![One layer writes token 5 with four cached keys and values](../images/kv-cache.svg)

## 3. One step by hand

In lesson 6.6 we worked out attention for three tokens, with queries equal to keys:

$$
K = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \qquad
V = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 3 & 1 \end{bmatrix}
$$

Now play it as a writing loop. Tokens 1 and 2 are done, and the first two rows of $K$ and $V$ are in the cache. Token 3 arrives. We compute only its own three vectors: $q_3 = k_3 = [1, 1]$ and $v_3 = [3, 1]$. We add $k_3$ and $v_3$ to the cache and use the query once:

- scores: $q_3 \cdot k_1 = 1$, $q_3 \cdot k_2 = 1$, $q_3 \cdot k_3 = 2$
- divided by $\sqrt{2}$: 0.707, 0.707, 1.414
- after softmax: 0.2483, 0.2483, 0.5035
- output: $0.2483 \times [1, 0] + 0.2483 \times [0, 2] + 0.5035 \times [3, 1] = [1.7587, 1.0]$

This is row 3 from lesson 6.6. We got it with one query instead of three, and three scores instead of nine.

## 4. Shapes, masks and positions

For each layer, the cache is a pair of tensors:

$$
k, v: \quad [\,B,\; n_{\text{kv}},\; T_{\text{total}},\; d_{\text{head}}\,]
$$

$B$ is the number of texts, $n_{\text{kv}}$ the number of key-value heads (8 for now, fewer in [lesson 6.17](../intermediate/17-smaller-attention.md)), and $T_{\text{total}}$ grows by one at each step. This is the heart of the change in the attention layer of lesson 6.8:

```python
q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))   # new tokens only
if rope is not None:
    q, k = rotate(q, *rope), rotate(k, *rope)
if past is not None:
    k = torch.cat((past[0], k), dim=2)
    v = torch.cat((past[1], v), dim=2)
```

(`split` stands for the reshaping into heads.) The queries have $T$ rows, one for each new token. The keys have $T_{\text{total}}$. So the table of scores is no longer square.

There are two places to go wrong here, and neither raises an error.

### Trap 1: the mask

Say 4 tokens are cached and 2 new ones arrive together. New token 1 may see the 4 cached tokens and itself. New token 2 may see all 6:

| | c1 | c2 | c3 | c4 | n1 | n2 |
|---|---|---|---|---|---|---|
| **n1** | yes | yes | yes | yes | yes | no |
| **n2** | yes | yes | yes | yes | yes | yes |

It is the usual triangle, moved to the right by the number of cached tokens:

```python
allowed = torch.ones(T, total, dtype=torch.bool).tril(total - T)
```

For a single new token the row is all "yes", so no mask is needed.

Now the trap. PyTorch's `scaled_dot_product_attention` has the option `is_causal=True`, and it is tempting to leave it on. PyTorch builds that triangle from the *top left* corner. With one query and three keys, the mask is the first row of a triangle: yes, no, no. The new token may see only the **first** token of the text.

In our example, token 3 would then return $v_1 = [1, 0]$ and not $[1.7587, 1.0]$. Every new token reads the first word of the story and nothing else, not even itself. The model still writes, because the last token enters through the residual path, so what you get looks like a badly trained model.

### Trap 2: the positions

A new token comes in alone, so its row number in the input is 0. Its place in the text is not. With learned positions we must add the vector for place $T_{\text{old}}$, and with RoPE we must turn $q$ and $k$ by the angle for that place. This is what `start_pos` is for.

If you forget it, every new token believes that it is the first. The keys in the cache are already turned, each by its own place, and they stay that way. RoPE scores depend on the distance between query and key (lesson 6.7), so the distances are now wrong.

`TinyLM` refuses to run if `start_pos` differs from the number of cached tokens.

## 5. The writing loop

```python
@torch.no_grad()
def generate(model, prompt_ids, max_new, use_cache=True, seed=0, **sampling):
    ...
    ids = list(prompt_ids)
    cache = [] if use_cache else None
    fed = 0                                            # tokens already in the cache
    for _ in range(max_new):
        new = torch.tensor([ids[fed:]], device=device)
        logits, cache = model(new, cache=cache, start_pos=fed)
        if use_cache:
            fed = len(ids)
        ids.append(sample_next(logits[0, -1], history=ids, generator=generator, **sampling))
    return ids[len(prompt_ids):]
```

One variable decides everything. `fed` counts the tokens that the cache already holds, and we send the rest.

- **First round:** `fed` is 0, so the whole prompt goes in at once. This is called **prefill**.
- **Later rounds:** one token goes in. This is **decode**.
- **Without a cache:** `fed` stays 0, so the whole text goes in every time.

The two modes share all other lines, so when we compare them, only the cache can cause a difference.

## 6. Prove that nothing changed

A cache must not change the result. What exactly do we compare?

**Comparing the texts is a weak test.** Greedy decoding looks only at the best token. A cache with a small mistake may change all the scores a little and still give the same best token for a while.

**Comparing the scores is a strong test.** Feed the same 40 tokens twice: once in a single pass, and once in pieces with a cache. Then compare all scores at all positions.

They will not be equal to the last digit. Multiplying one row and multiplying forty rows may add up the numbers in a different order, and rounding depends on the order. So we ask for the largest difference to be below a small limit, 0.0001 in float32.

The check does this for three models (learned positions, RoPE, and RoPE with fewer key-value heads), each with hand-written and with fused attention. It feeds the tokens in two ways:

- **one by one**, which tests the positions
- **in pieces of 10, 7, 1 and 22**, which tests the moved triangle. With single tokens only, a wrong mask for several new tokens would never show.

After that, it compares whole texts, greedy and sampled with the same seed.

> Run it yourself: `python code/kv_cache_lab.py check`

Because of rounding, two texts can still part ways in rare cases, when two tokens have almost the same score. In bf16, where the steps between numbers are larger, this is more likely. If the scores agree within the limit and one greedy text differs, look at the two best scores at the place where they split. If they are nearly equal, it is a tie and not a bug.

## 7. How much faster is one step?

Section 1 counted positions. Now use the operation counts of [lesson 6.9](09-flops-and-memory.md), for our modern model:

- each token that goes in costs $2N = 11{,}730{,}944$ operations in the matrices
- attention costs $4 L d = 4 \times 6 \times 256 = 6{,}144$ operations for each key it looks at

With 256 tokens in the text, one cached step costs

$$
11{,}730{,}944 + 6{,}144 \times 256 = 13{,}303{,}808
$$

At the start of a text, with one token, the same step costs $11{,}737{,}088$. So a step gets slower as the text grows, but only a little: 13% over the whole context. Looking back equals the rest when the text has $11{,}730{,}944 / 6{,}144 = 1{,}909$ tokens, which is far more than our model can hold. For models with long contexts, it matters a lot.

Without a cache, the step at 256 tokens costs 256 times as much.

So "a cached step has a constant cost" is not quite true. The matrix part is constant. The looking back grows with the length.

### Operations are not time

One more comparison. Looking back costs 6,144 operations per old token. The next section shows that the cache holds 6,144 *bytes* per old token in a 16-bit format, and each step reads all of them. That is **one operation for each byte read**. Processors can calculate much faster than they can fetch from memory, so in this part the processor mostly waits. [Lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) shows what follows for the speed of a server, and lesson 6.15 explains the limit itself.

## 8. The price is memory

For each token we store two vectors, in $L$ layers, for $n_{\text{kv}}$ heads, with $d_{\text{head}}$ numbers of $b$ bytes:

$$
\text{bytes per token} = 2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times b
$$

For our model in a 16-bit format:

$$
2 \times 6 \times 8 \times 32 \times 2 = 6{,}144 \text{ bytes}
$$

| | Per token | Full context of 256 |
|---|---|---|
| 8 key-value heads | 6,144 bytes | 1,572,864 bytes |
| 2 key-value heads | 1,536 bytes | 393,216 bytes |

The id of a token takes 2 bytes. Its place in the cache takes 3,072 times as much. For our model the full cache is still small next to the weights ($5{,}868{,}800 \times 2 = 11.7$ MB). But the weights are stored once, and every text that is being written needs its own cache. Lesson 7.18 does the sum for Qwen3-8B, which needs 147,456 bytes per token, and shows how this decides the number of users on a GPU.

Look at the formula again. The vocabulary, the width of the feed-forward part and the number of *query* heads are not in it. To make the cache smaller you can use fewer key-value heads (lesson 6.17), fewer bytes per number ([lesson 6.28](../intermediate/28-quantised-inference.md)), or keep fewer tokens.

### How it grows

`torch.cat` cannot extend a tensor in place. It reserves new memory and copies everything. To go from $T$ to $T+1$ tokens it copies $T$ old ones. For one full context, starting from one token:

$$
6{,}144 \times (1 + 2 + \dots + 255) = 6{,}144 \times 32{,}640 \approx 200 \text{ MB copied}
$$

to build a cache of 1.6 MB. The square is back, only smaller. For our model it does not matter. For Qwen3-8B at 8,192 tokens, every single step would copy 1.2 GB.

The repair is to reserve the full length once and write into it:

```python
def update(self, k, v):
    end = self.used + k.shape[2]
    if end > self.k.shape[2]:
        raise ValueError("the cache is full")
    self.k[:, :, self.used:end] = k
    self.v[:, :, self.used:end] = v
    self.used = end
    return self.k[:, :, :end], self.v[:, :, :end]
```

This is `FixedLayerCache` in the lab file. It trades one cost for another: a text that ends after 20 tokens has still reserved room for all 256. [Lesson 6.29](../intermediate/29-serving-internals.md) gives out memory in small pages, which avoids both costs.

## 9. The lab: when does the gain appear?

**Compared.** The same `generate` function with `use_cache=True` and `use_cache=False`, on the GPT-2 style model with random weights, always with greedy decoding.

**Lengths.** A prompt of 8 tokens, and 15, 30, 60, 120 and 240 new ones.

**Keeping it honest.** One round of each kind runs first and is not counted, because the first calls include setup work. Each setting then runs five times. We print the middle time with the lowest and highest. `sample_next` copies the scores to the CPU, so the clock cannot stop before the GPU has finished.

> Run it yourself: `python code/kv_cache_lab.py`

The last two columns are the ones to compare. *Work ratio* is the count from section 1. *Time ratio* is what your machine did. For 240 new tokens the work ratio is $30{,}600 / 247 = 124$.

| You see | It means |
|---|---|
| The time ratio grows with the length, but stays far below the work ratio | Expected in principle. A pass over many tokens runs in parallel, so 100 positions do not take 100 times as long as one |
| The time ratio is near 1 at all lengths | At this size, fixed costs such as starting each operation from Python hide the work. Try `--device cpu` or a larger model |
| The cached version is slower for short answers | Also possible. Joining tensors costs time, and there was little to save |
| The lowest and highest times are far apart | Something else was running. Close it and repeat |

The work ratio is the limit for a very slow processor or a very large model. A small model on a fast GPU is the case where the cache helps least.

## 10. The tool at work

In `transformers`, `generate` uses a cache by default. `use_cache=False` turns it off, which is useful when you suspect the cache. There are several [kinds](https://huggingface.co/docs/transformers/kv_cache):

- **`DynamicCache`**, the default, grows by joining tensors, like ours.
- **`StaticCache`** reserves a fixed length, chosen with `cache_implementation="static"`. The shapes never change, so `torch.compile` can prepare fast code for them. The price is that short texts pay for the unused room, in memory and in calculation.

## 11. Where it breaks

**1. The context is full.** Our model has 256 places. `generate` stops with an error if prompt and answer do not fit. Can we drop the oldest token and go on?

- With *learned positions*, no. Every remaining token moves one place to the left and gets a new position vector, so the whole cache is wrong.
- With *RoPE*, the distances between the remaining tokens stay the same, so the program runs. But it is not the same as reading the shorter text from scratch. The old keys and values were computed when the dropped tokens were still visible, and they carry traces of them. [Xiao and others](https://arxiv.org/abs/2309.17453) (2023) also found that simply dropping the first tokens ruins the text, because models put a lot of attention on them. Keeping those few and a window of recent tokens repaired most of it.

**2. An earlier token changes.** Change token 5, and by the proof in section 2 everything from position 5 on is invalid. Positions 1 to 4 are still good. This is why servers can share the cache of a common beginning, and only of a beginning (lesson 6.29).

**3. Going back.** Sometimes we want to remove the last few tokens, for example when a guess is rejected in [lesson 6.30](../intermediate/30-speculative-decoding.md). Cut the last rows from $k$ and $v$ and reduce the count. Forget the count, and trap 2 is back.

**4. Texts of different lengths in one batch.** The shorter ones need padding. Then the mask must hide the padding, and each text needs its own positions. `generate` avoids this by writing one text at a time.

**5. Training.** The cache has no use there. The whole text is known, so all positions are computed in one pass.

## Exercises

**1. By hand.** A prompt has 100 tokens and the answer 50. How many positions are processed without and with a cache? (Answer: $50 \times 100 + 50 \times 49 / 2 = 6{,}225$, and 149. That is 42 times less.)

**2. Memory.** A model has 12 layers, 4 key-value heads, 64 numbers per head and 2 bytes per number. How large is the cache for 1,024 tokens? (Answer: $2 \times 12 \times 4 \times 64 \times 2 = 12{,}288$ bytes per token, so 12,582,912 bytes, or 12.6 MB.)

**3. Draw the mask.** 2 tokens are cached and 3 new ones arrive. Write the table. What would `is_causal=True` allow instead? (Answer: the rows are 11100, 11110, 11111. The triangle from the top left gives 10000, 11000, 11100, so the first new token sees only the first cached one.)

**4. Store less?** Someone keeps the input vector of each layer (256 numbers) and not $k$ and $v$ ($2 \times 8 \times 32 = 512$ numbers). How much memory is saved, and what does it cost per step? What if the model has 2 key-value heads? (Answer: half the memory, but both matrices must be applied to every old token at each step, so the work grows with the length again. With 2 key-value heads, $k$ and $v$ have only 128 numbers, so the trick needs *more* memory.)

**5. Break it on purpose.** Copy `block_lab.py`, remove the check on `start_pos`, and always use position 0 for new tokens. Which part of the check fails first? Then use the correct position but `is_causal=True` always. Does feeding tokens one by one find it? (Hint: compare the first position with the later ones. In both cases the first token is right.)

## Check yourself

<details>
<summary>Why do we store keys and values, but not queries?</summary>

A query is used only by its own token, at the moment that token is processed. Keys and values are read again by every later token.
</details>

<details>
<summary>Which property of the model makes the cache correct?</summary>

The causal mask. Position j never depends on later tokens, in any layer, so its key and value are final.
</details>

<details>
<summary>The cached model writes poor text, and the uncached one writes good text. Where do you look?</summary>

At the mask and the positions of the new tokens. Compare the scores position by position, and find the first one that differs.
</details>

## Summary

- Without a cache, the work grows with the square of the answer length. With one, each token is processed once.
- Keys and values of old tokens can be kept because the causal mask makes them final.
- Two silent traps: a mask that starts in the wrong corner, and new tokens that believe they are at position 0.
- Test the scores and not only the text, and feed the tokens in uneven pieces.
- The price is $2 \times L \times n_{\text{kv}} \times d_{\text{head}} \times b$ bytes per token, for each text being written.
- Joining tensors copies the whole cache at every step. Reserving the memory first avoids it.

**Next: [6.13 Project 1: A Story Model from Scratch](13-project-story-model.md).** You now have a tokenizer, a model, a training loop, a sampler and a cache. Time to put them together and let the model tell a story.

## Further reading

- Pope and others, [*Efficiently Scaling Transformer Inference*](https://arxiv.org/abs/2211.05102) (2022). The costs of prefill and decode for very large models.
- [Transformers: cache strategies](https://huggingface.co/docs/transformers/kv_cache). All cache types with their trade-offs.
- Xiao and others, [*Efficient Streaming Language Models with Attention Sinks*](https://arxiv.org/abs/2309.17453) (2023). What happens when the oldest tokens are dropped.
