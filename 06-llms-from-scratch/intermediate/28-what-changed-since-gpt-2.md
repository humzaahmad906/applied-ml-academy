# 6.28 What Changed Since GPT-2: Six Models on One Drawing

You open the `config.json` of gpt-oss-20b. You built its great-grandparent in [lesson 6.8](../beginner/08-transformer-block.md). Six years lie between GPT-2 (2019) and gpt-oss (2025). How much of what you learned still holds?

Nearly all of it. The drawing is the same, and a handful of places on it changed. This lesson shows you where to look, and then counts gpt-oss-20b to the last weight.

By the end you will be able to:

- put a released model on one drawing with seven questions
- say what pre-norm, sandwich norm and output norm are, and tell them apart in a file
- work QK-norm by hand
- count gpt-oss-20b to the last weight
- name what a config does not tell you

**You need:** the block of [lesson 6.8](../beginner/08-transformer-block.md), shared key-value heads and windows from [lesson 6.17](17-smaller-attention.md), and the counting of [lesson 6.27](27-open-a-released-model.md). **Time:** about 2 hours.

The code is [`code/architecture_lab.py`](../code/architecture_lab.py). It reads configs, needs only Python itself, and loads no model. Nothing here says how well a model writes. All configs, files and reports were read on 25 December 2026.

## 1. One drawing, seven questions

![GPT-2, Llama 3.1 and gpt-oss as three equal drawings. The order of the parts is the same. New in Llama are RMSNorm, shared key-value heads with RoPE, SwiGLU and an own output table. New in gpt-oss are windows and experts](../images/gpt2-llama-gptoss.svg)

Compare the columns row by row: the order of the parts never changes, only what stands in the boxes.

Read one column from bottom to top. Token ids become vectors. Each block reads the thick line twice, once for attention and once for the feed-forward part, and adds the results to it. A last norm and a table turn the vectors into scores. That is GPT-2, and also gpt-oss.

The numbers 1 to 7 mark the places where models differ. They are seven questions:

1. **Norm:** which kind, and where does it stand?
2. **Positions:** how does the model know the order?
3. **Attention:** how many heads share a key and a value?
4. **Reach:** which earlier tokens may a layer read?
5. **Feed-forward:** one part or many experts?
6. **Residual path:** one stream or something else?
7. **Extras:** anything outside the block (more heads, memories, loops)?

One word is new. An **expert** is one of many feed-forward parts that stand side by side in a block. A small layer, the **router**, picks a few of them for each token, and the others do nothing. [Lesson 6.34](../advanced/34-mixture-of-experts.md) teaches how that is trained; here we only count it.

Now the same questions for six models. A **KV head** is a pair of one key head and one value head. The heading of each column links to the config.

| | [GPT-2 small](https://huggingface.co/openai-community/gpt2/blob/main/config.json) | [Llama 3.1 8B](https://huggingface.co/unsloth/Llama-3.1-8B/blob/main/config.json) | [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) | [OLMo 3 32B](https://huggingface.co/allenai/Olmo-3-1125-32B/blob/main/config.json) | [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json) | [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json) |
|---|---|---|---|---|---|---|
| Year | 2019 | 2024 | 2025 | 2025 | 2026 | 2025 |
| Layers, width | 12, 768 | 32, 4,096 | 36, 4,096 | 64, 5,120 | 60, 5,376 | 24, 2,880 |
| 1 Norm | LayerNorm, pre | RMSNorm, pre | RMSNorm, pre, QK-norm | RMSNorm on outputs, QK-norm | RMSNorm, sandwich, QK-norm | RMSNorm, pre |
| 2 Positions | learned, 1,024 | RoPE, base 500,000 | RoPE, base 1,000,000 | RoPE, base 500,000 | RoPE, base 10,000 in windows, 1,000,000 in full layers | RoPE, base 150,000 |
| 3 Query heads / KV heads | 12 / 12 | 32 / 8 | 32 / 8 | 40 / 8 | 32 / 16 in windows, 32 / 4 in full layers | 64 / 8 |
| 4 Reach | all full | all full | all full | 3 windows of 4,096, 1 full | 5 windows of 1,024, 1 full | 1 window of 128, 1 full |
| 5 Feed-forward | GELU, 3,072 | SwiGLU, 14,336 | SwiGLU, 12,288 | SwiGLU, 27,648 | gated GELU, 21,504 | 32 experts, 4 work, SwiGLU, 2,880, values cut at 7 |
| 6 Residual path | one stream | one stream | one stream | one stream | one stream | one stream |
| 7 Extras | none | none | none | none | soft limit on the last scores | none |
| Weights | 124,439,808 | 8,030,261,248 | 8,190,735,360 | 32,233,522,176 | about 30.7 billion | 20,914,757,184 |

Question 6 has the same answer in all six models, and question 7 is nearly empty. Those two moved in 2026, and [lesson 6.39](../advanced/39-open-models-side-by-side.md) is about them.

Some notes on the table:

- **Llama 3.1** is behind a login at Meta, so its config was read in a copy, which the link shows.
- **The rounded number.** The file of Gemma 4 31B also holds a vision encoder, so its size is not the count of the text model. The [report](https://arxiv.org/abs/2607.02770) gives rounded numbers in its Table 1: 1.41 billion for the embedding and 29.29 billion for the layers.
- **Gated GELU** is SwiGLU with GELU in the place of SiLU: three matrices, one half opens and closes the other.
- **Values cut at 7.** The config of gpt-oss has a key `swiglu_limit: 7.0`. It works *inside* each expert: before the two halves of SwiGLU are multiplied, the gate is held below 7 and the other half between -7 and 7 ([code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py)). So it is an answer to question 5, and question 7 stays "none".
- **The soft limit** of Gemma works *after* the last table, on the scores $z$: $30 \tanh(z / 30)$. No score can pass 30 in either direction. That is outside the block, so it is an answer to question 7.
- **Longer texts.** Llama 3.1, OLMo 3 and gpt-oss also stretch their RoPE, by factors of 8, 8 and 32. The optional section 7 of [lesson 6.7](../beginner/07-heads-and-rope.md) shows how that works.

## 2. Where the norm stands

In lesson 6.8 you met two places for the norm. There are two more in use:

![Four places for the norm around one attention layer: on the residual path after the sum, before the layer, before and after the layer, or only after the layer but before the sum](../images/norm-places.svg)

Only in the first column does a norm stand on the thick line itself.

Follow the thin path: it leaves the stream, passes the layer $F$ and comes back at the plus sign.

- **Post-norm** normalises after the sum: $x \leftarrow \text{Norm}(x + F(x))$.
- **Pre-norm** normalises what the layer reads: $x \leftarrow x + F(\text{Norm}(x))$.
- **Sandwich norm** normalises what it reads and what it writes: $x \leftarrow x + \text{Norm}(F(\text{Norm}(x)))$. Gemma 4 does this.
- **Output norm** normalises only what it writes: $x \leftarrow x + \text{Norm}(F(x))$. OLMo 2 and 3 do this.

The feed-forward part gets the same treatment as attention.

### By hand: a loud layer

The stream holds $x = [3, 4]$. A layer returns $[30, 40]$, ten times as large.

**Pre-norm** adds it as it is: $[3, 4] + [30, 40] = [33, 44]$. The old content is now a small part of the sum.

**With a norm on the output**, we first divide by the root mean square of $[30, 40]$, which is $\sqrt{(900 + 1{,}600)/2} = 35.36$. That gives $[0.8485, 1.1314]$, and the sum is $[3.8485, 5.1314]$.

So one loud layer cannot shout over the stream. The size of what it writes is set by the learned gain of the norm, and not by the size that came out of the layer.

### Is this not post-norm again?

No. In post-norm the *stream* goes through a norm in every block, and the straight path of lesson 6.8 is lost. With sandwich norm and output norm, only the *branch* is normalised. The stream itself goes on by plain additions.

The [OLMo 2 report](https://arxiv.org/abs/2501.00656) puts it in one sentence: "We normalize the outputs to the attention and feedforward (MLP) layers within each transformer block, instead of the inputs".

### The trap: names that mislead

The config does not say where the norm stands. The names of the weights help, but they mislead:

| Weight name | In Llama, Qwen3, gpt-oss | In OLMo 3 | In Gemma 4 |
|---|---|---|---|
| `input_layernorm` | before attention | does not exist | before attention |
| `post_attention_layernorm` | **before the feed-forward part** | **on the output of attention** | on the output of attention |
| `pre_feedforward_layernorm` | does not exist | does not exist | before the feed-forward part |
| `post_feedforward_layernorm` | does not exist | on the output of the feed-forward part | on the output of the feed-forward part |

`post_attention_layernorm` has two meanings. In Llama it stands after attention *in time*, and it normalises what the feed-forward part reads. In OLMo 3 it normalises what attention writes. A program that fills Llama's block with OLMo's weights by name finds one norm missing. A program that ignores the missing name builds a wrong model.

So do one of two things. Read the forward function, or look at the whole *set* of names: Gemma 4 has four per block, the others two, and `input_layernorm` is absent only in OLMo.

## 3. QK-norm

The score of a query and a key is $q \cdot k / \sqrt{d_{head}}$. The norm in front of attention limits the vector that goes *in*. But $q$ and $k$ come out of learned matrices, and nothing limits their length. If the matrices grow in training, the scores grow, one key takes all the weight, and the softmax has almost no slope left to learn from.

**QK-norm** normalises the queries and the keys just before they are compared. The idea is from 2020 ([Henry and others](https://arxiv.org/abs/2010.04245)).

### By hand

Two numbers per head. The query is $q = [3, 4]$, the keys are $a = [6, 8]$ and $b = [4, 3]$.

**Without the norm:**

- $q \cdot a = 18 + 32 = 50$, and $50/\sqrt{2} = 35.36$
- $q \cdot b = 12 + 12 = 24$, and $24/\sqrt{2} = 16.97$

The difference is 18.39. So the softmax gives $b$ a weight of about $e^{-18.39}$, which is 0.00000001. The key $b$ points nearly the same way as $q$, and it still gets nothing.

**With RMSNorm on both sides:**

- $q$ has the root mean square $\sqrt{(9 + 16)/2} = 3.5355$ and becomes $[0.8485, 1.1314]$
- $a$ is twice $q$, so it becomes the same $[0.8485, 1.1314]$
- $b$ becomes $[1.1314, 0.8485]$

The scores are $(0.72 + 1.28)/\sqrt{2} = 1.4142$ and $(0.96 + 0.96)/\sqrt{2} = 1.3576$. The softmax gives 0.514 and 0.486.

The direction still decides, and the length no longer does. There is also a hard limit now. A vector of $d$ numbers with root mean square 1 has length $\sqrt{d}$. The product of two of them is at most $d$, and after the division the score is at most $\sqrt{d_{head}}$. Here that is $\sqrt{2} = 1.4142$, which $a$ reaches because it points exactly like $q$. The learned gains of the two norms can raise the limit if the model needs sharper attention.

[Lesson 6.40](../advanced/40-when-a-long-run-goes-wrong.md) uses the same sum as a repair: with 32 numbers per head the limit is 5.66.

### Who has it, and what it costs

| Model | QK-norm | Weights per layer |
|---|---|---|
| Qwen3-8B | one norm for queries and one for keys, 128 numbers each, used by every head | $2 \times 128 = 256$ |
| Gemma 4 31B | the same way, on each head | $2 \times 256 = 512$ in windows, $2 \times 512 = 1{,}024$ in full layers |
| OLMo 3 32B | over all heads together, before they are split | $40 \times 128 + 8 \times 128 = 6{,}144$ |
| gpt-oss-20b | none | 0 |

The limit $\sqrt{d_{head}}$ holds where each head is normalised on its own. OLMo normalises all heads as one long vector, so one head may still be longer than another.

In a layer of Qwen3-8B with more than 190 million weights, 256 more are nothing. The OLMo 2 report gives its reason: QK-norm "avoids attention logits being too large, which can lead to training loss divergence". It is a safety part for training. Our comparison does not tell you whether it makes a finished model better.

## 4. What a layer may read

Lesson 6.17 taught windows. A window layer reads only the last $W$ tokens, so its cache stops growing. A few full layers keep the exact view of the whole text. The models differ in the mix:

| Model | Pattern, repeated through the stack |
|---|---|
| GPT-2, Llama 3.1, Qwen3 | all full |
| OLMo 3 32B | 3 windows of 4,096, then 1 full |
| Gemma 4 31B | 5 windows of 1,024, then 1 full |
| gpt-oss-20b | 1 window of 128, then 1 full |

**By hand, gpt-oss-20b in 16-bit numbers.** One layer stores a key and a value for 8 KV heads of 64 numbers, at 2 bytes each:

$$
2 \times 8 \times 64 \times 2 = 2{,}048 \text{ bytes per token}
$$

Of the 24 layers, 12 are full and 12 have windows. Twelve layers store $12 \times 2{,}048 = 24{,}576$ bytes per token. At the largest context of 131,072 tokens, the full layers keep every token and the window layers keep 128:

$$
24{,}576 \times 131{,}072 + 24{,}576 \times 128 = 3{,}224{,}371{,}200 \text{ bytes} = 3.22 \text{ GB}
$$

If all 24 layers were full, it would be 6.44 GB. The second term, 3 MB, hardly counts. So with half of the layers as windows, a long text costs half the cache, however small the window is. To save more you need fewer full layers, as in Gemma 4, and not smaller windows.

## 5. The whole of gpt-oss

![gpt-oss-20b from bottom to top: embedding, 24 blocks with RMSNorm, attention with 64 query heads and 8 key-value heads, RMSNorm and a router that picks 4 of 32 experts, then a last norm and the output table](../images/gpt-oss-whole.svg)

Every box here was taught in an earlier lesson except the experts, which wait in lesson 6.34.

Read it once and say the shape on the thick line: 2,880 numbers per token, from the first block to the last. In each block, attention reads the normalised stream and adds its answer. Then the router scores 32 experts, the best 4 work, and their weighted sum is added.

**Now count it.** Each expert is a SwiGLU with three matrices of $2{,}880 \times 2{,}880$. The heads have 64 numbers, so the queries are $64 \times 64 = 4{,}096$ wide and the keys and values $8 \times 64 = 512$.

| Part | Sum | Weights |
|---|---|---|
| Experts | $24 \times 32 \times 3 \times 2{,}880 \times 2{,}880$ | 19,110,297,600 |
| Biases inside the experts | $24 \times 32 \times 3 \times 2{,}880$ | 6,635,520 |
| Routers | $24 \times (2{,}880 \times 32 + 32)$ | 2,212,608 |
| Attention: q and output, k and v | $24 \times (2 \times 2{,}880 \times 4{,}096 + 2 \times 2{,}880 \times 512)$ | 637,009,920 |
| Attention: biases, and one number per head | $24 \times (4{,}096 + 512 + 512 + 2{,}880 + 64)$ | 193,536 |
| Two norms per layer, and the last one | $24 \times 2 \times 2{,}880 + 2{,}880$ | 141,120 |
| Embedding and output table (not shared) | $2 \times 201{,}088 \times 2{,}880$ | 1,158,266,880 |
| **Total** | | **20,914,757,184** |

### Test the count

Lesson 6.27 compared a count with the file. The [model page](https://huggingface.co/openai/gpt-oss-20b) gives its number of parameters, and the exact value in the data of that page is 20,914,757,184. Our sum is the same to the last one.

The bytes agree too. The experts' matrices are stored with 4 bits per number, and one extra byte for every 32 numbers ([lesson 6.29](29-quantised-inference.md) explains such formats). Everything else has 16 bits:

- matrices of the experts: $19{,}110{,}297{,}600 / 2 + 19{,}110{,}297{,}600 / 32 = 10{,}152{,}345{,}600$ bytes
- the rest: $1{,}804{,}459{,}584 \times 2 = 3{,}608{,}919{,}168$ bytes

Together 13,761,264,768. The three files have 13,761,316,904 bytes. The difference, 52,136, is the three headers.

### How much of it works?

$19{,}110{,}297{,}600 / 20{,}914{,}757{,}184 = 91\%$ of the weights are in the experts, and only 4 of 32 experts work for one token. The other 28 have $24 \times 28 \times 3 \times 2{,}880 \times 2{,}881 = 16{,}727{,}316{,}480$ weights. Take them away, and take away the embedding table, of which a token reads only one row: 3,608,307,264 are left. The [model card](https://arxiv.org/abs/2508.10925) gives 3.61 billion active parameters, and it leaves out the embedding as we did.

So the model has to *store* like a model of 21 billion weights, and it *computes* like one of under 4 billion.

### What the config did not tell

Four things in this model are not in its config:

- **The biases inside the experts.** The config has `attention_bias: true` and says nothing about the experts. The names `gate_up_proj_bias` and `down_proj_bias` in the file do.
- **64 numbers per layer called `sinks`**, one for each query head. The card calls it "a learned bias in the denominator of the softmax". It works like one more key that has no value, so a head can give its weight to nothing.
- **A one that is added.** In the code linked in section 1, the second half of SwiGLU gets $+1$ after the cut at 7. A footnote of the card mentions both: its SwiGLU is "unconventional, including clamping and a residual connection". No key and no weight shows the $+1$. A loader without it would fit every shape and compute something else.
- **A factor of 1.702.** The config says `hidden_act: silu`, so you expect the gate to be $x\,\sigma(x)$. The code computes $x\,\sigma(1.702\,x)$, which is very close to GELU. The factor is only a default value in the code.

The first two are 6.6 million numbers in 21 billion, and only an exact count finds them. The last two are found by reading, or by the parity ladder of lesson 6.27.

## 6. A reader for configs

The script holds the six models with their links and answers the seven questions for any config.

```bash
python code/architecture_lab.py check
python code/architecture_lab.py card gpt-oss-20b
python code/architecture_lab.py compare gpt2 llama-3.1-8b gpt-oss-20b
```

The heart of it is a dictionary, `KEYS`, that gives each config key the number of its question: `rope_theta` belongs to 2, `sliding_window` to 4, `swiglu_limit` to 5. The number 0 is for the size. `read_parts` makes one short answer for each question. If a key belongs to a question but no rule uses it, the key is added at the end of the answer, so that you see it.

What about a key that is in no list?

```python
def unknown_keys(config):
    """Keys that no rule knows. They are shown, never skipped in silence."""
    return sorted(set(config) - set(KEYS) - IGNORED)
```

This is the rule of lesson 6.27 again. `IGNORED` is short and holds only names that change nothing in the finished model, such as token ids and the dropout of the training.

The place of the norm is not in the config, so `norm_place` takes the names of the weights. It compares whole *sets* of names, because one name alone has two meanings. For a set that it does not know, it stops.

`count_weights` counts five of our six models and `cache_bytes` gives the cache. Both refuse a model for which they have no rule. For Gemma 4 `count_weights` raises an error, and that is right: a guessed number looks exactly like a counted one.

> Run it yourself: `python code/architecture_lab.py check`. It repeats the sums of this lesson and plants mistakes, such as a strange key and a strange set of norm names. Every line should start with `ok`.

> Run it yourself: `python code/architecture_lab.py compare qwen3-8b olmo-3-32b gemma-4-31b`. Where two lines are equal, you already know the part. Where they differ, you know what to read in the report.

## 7. Where it breaks

**The head size is not always width divided by heads.** For gpt-oss, $2{,}880 / 64 = 45$. But the config has `head_dim: 64`. A program that reads only the first two numbers builds other matrices. If it then loads the weights with a strict check, it stops. If it only counts or plans memory, it gives a wrong number and no error.

**The file holds more than weights.** The [file of GPT-2](https://huggingface.co/openai-community/gpt2) has 137,022,720 numbers, and the model has 124,439,808 weights. The difference is $12 \times 1{,}024 \times 1{,}024 = 12{,}582{,}912$: a causal mask, stored once for each layer under the name `attn.bias`. Nothing in it was learned.

**One name, two meanings.** `post_attention_layernorm` in section 2. Trust the forward function, then the set of names, and a single name last.

**A list of parts is not a cause.** These six models also differ in data, size and training. Nothing in the table says which part made a model better. That takes a pair of runs with one change, as in lessons [6.14](14-an-experiment-that-answers.md) and [6.19](19-project-modern-model.md).

## Exercises

**1. QK-norm by hand.** One head with two numbers, $q = [1, 1]$ and $k = [2, 0]$. Give the score with and without QK-norm (gain 1). (Answer: $q$ has root mean square 1 and stays. $k$ has $\sqrt{4/2} = 1.4142$ and becomes $[1.4142, 0]$. The score is $1.4142/\sqrt{2} = 1.0$. Without the norm it is $2/\sqrt{2} = 1.4142$.)

**2. Two caches.** How large is the cache at 4,096 tokens in 16-bit numbers, for Qwen3-8B and for gpt-oss-20b? (Answer: Qwen3-8B stores $2 \times 36 \times 8 \times 128 \times 2 = 147{,}456$ bytes per token, so $147{,}456 \times 4{,}096 = 604$ MB. gpt-oss-20b: $24{,}576 \times 4{,}096 + 24{,}576 \times 128 = 104$ MB.)

**3. Count the big one.** gpt-oss-120b has 36 layers and 128 experts, and everything else as in section 5. How many weights? (Answer: experts 114,661,785,600, their biases 39,813,120, routers 13,275,648, attention 955,514,880 and 290,304, norms 210,240, tables 1,158,266,880. Total **116,829,156,672**. The model page has the same number.)

**4. Name the place.** A block has the weights `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm` and `post_feedforward_layernorm`. Which place is it, and where does `post_attention_layernorm` stand? (Answer: sandwich. Here it stands on the output of attention, not before the feed-forward part.)

**5. Harder: a model of your choice.** Download the `config.json` of a model that is not in the table and run `python code/architecture_lab.py card PATH_TO_CONFIG`. Which keys does the script not know, and to which question do they belong? (Answer: it depends on the model. Look up each key in the model's report or code and write down what it changes. Then add it to `KEYS` with its number. If it changes nothing in the finished model, add it to `IGNORED`. The norm place will be missing in any case: find it in the names of the weights.)

## Check yourself

<details>
<summary>What is the difference between post-norm and output norm?</summary>

Post-norm normalises the stream after the sum, so the straight path goes through a norm in every block. Output norm normalises only what the layer adds. The stream itself is changed by additions only.
</details>

<details>
<summary>Why does QK-norm put a limit on the attention scores?</summary>

After RMSNorm with gain 1, a query and a key of $d$ numbers both have length $\sqrt{d}$. Their product is at most $d$, and after dividing by $\sqrt{d}$ the score is at most $\sqrt{d}$. Without the norm nothing limits their length.
</details>

<details>
<summary>gpt-oss uses a window of 128 in half of its layers. Would a window of 64 save much more cache for a long text?</summary>

No. At a long context nearly all of the cache is in the full layers. The windows add only a few megabytes. Fewer full layers would save more.
</details>

<details>
<summary>Your count of a new model is 6 million weights too low, out of 21 billion. Do you go on?</summary>

No. The missing weights are parts that you do not know about, such as biases or an extra number per head. Look for names in the file that your count does not use. A model without them is another model.
</details>

## Summary

- From GPT-2 to gpt-oss the drawing is the same. Seven questions find what changed: norm, positions, attention, reach, feed-forward, residual path, extras.
- Sandwich norm and output norm normalise what a layer writes. The stream stays free of norms.
- QK-norm takes the length out of the attention scores. With gain 1 no score passes $\sqrt{d_{head}}$.
- With windows in half of the layers, a long text needs half the cache. The size of the window hardly matters.
- gpt-oss-20b has 20,914,757,184 weights. 91% are in the experts, and 4 of 32 experts work for a token.
- A config leaves things out: the place of the norm, some biases, details of the code. Count to the last weight, and never skip a key that you do not know.

**Next: [6.29 Quantised Inference](29-quantised-inference.md).** You can say how a released model is built and check its size. Now we make its weights smaller and see what that costs.

## Further reading

- OpenAI, [*gpt-oss-120b & gpt-oss-20b Model Card*](https://arxiv.org/abs/2508.10925) (2025). Section 2 describes the architecture on one page.
- Team OLMo, [*2 OLMo 2 Furious*](https://arxiv.org/abs/2501.00656) (2024). The section on the architecture gives a reason for each change, such as the output norm and QK-norm.
- Gemma Team, [*Gemma 4 Technical Report*](https://arxiv.org/abs/2607.02770) (2026). A short list of parts that you can now place on the drawing.
