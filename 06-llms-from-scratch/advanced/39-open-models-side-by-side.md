# 6.39 Open Models Side by Side

It is December 2026. A new open model comes out nearly every week, and its report may have 60 pages. Which of it is new, and which do you know already?

The seven questions of [lesson 6.28](../intermediate/28-what-changed-since-gpt-2.md) sort almost everything. This lesson asks them of eight models from 2026, explains the two parts that you have not met yet, and then places a model from nothing but its config.

By the end you will be able to:

- describe a new open model with seven short answers, and say where each answer comes from
- work a lookup memory for short phrases by hand
- count the layer runs of a model that uses some layers twice
- notice when a config, a model card and a weight file do not agree
- say what no table of parts can tell you

**You need:** [lesson 6.28](../intermediate/28-what-changed-since-gpt-2.md), experts ([lesson 6.34](34-mixture-of-experts.md)), hybrids ([lesson 6.36](36-hybrids.md)) and sparse attention with its new residual paths ([lesson 6.37](37-sparse-attention-and-new-residuals.md)). **Time:** about 2 hours.

The script is [`code/architecture_lab.py`](../code/architecture_lab.py) from lesson 6.28. It reads configs and loads no model. All configs, cards and reports were read on 25 December 2026.

## 1. The seven questions again

![One transformer block with seven numbered places. Beside each place stand the known answers and the lesson that explains them](../images/seven-questions.svg)

A new model is a choice at each of these seven places.

1. **Norm:** which kind, and where does it stand? (6.28)
2. **Positions:** how does the model know the order? ([6.7](../beginner/07-heads-and-rope.md))
3. **Attention:** how many heads share a key and a value? ([6.17](../intermediate/17-smaller-attention.md))
4. **Reach:** which earlier tokens may a layer read? (6.17, 6.36, 6.37)
5. **Feed-forward:** one part or many experts? (6.8, 6.34)
6. **Residual path:** one stream or something else? (6.37, and section 4 below)
7. **Extras:** anything outside the block? ([6.31](../intermediate/31-speculative-decoding.md), and section 3 below)

Questions 3 and 4 are easy to mix up. Question 3 is about the *size* of what is stored for one token. Question 4 is about *which* tokens are read.

## 2. Eight models of 2026

First the drawings. They leave out the norms, except where they stand in an unusual place, and the few dense layers at the bottom of some models. A dashed line in a blue box separates two kinds of layers. Each layer is one or the other.

![Four open models of 2026 in one drawing style. Two have an n-gram memory, two mix linear layers with a few attention layers, all four use sparse attention and experts, and each has another residual path](../images/open-models-1.svg)

Look along one row at a time: the feed-forward row is nearly the same in all four, the residual path is different in each.

![Four more open models in the same drawing style: sparse attention with borrowed caches, block-sparse attention, a hybrid with Mamba-2 and latent experts, and a dense model with windows and sandwich norm](../images/open-models-2.svg)

The last column is the closest to the model you built: no experts, one stream, ordinary attention.

Now the same with numbers. The heading of each column links to the model page. The config is the file `config.json` there.

| | [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) | [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | [Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) | [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4) | [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) | [MiniMax-M3](https://huggingface.co/MiniMaxAI/MiniMax-M3) | [Nemotron 3 Ultra](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16) | [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) |
|---|---|---|---|---|---|---|---|---|
| Month in 2026 | September | December | November | December | September | June | June | [March](https://ai.google.dev/gemma/docs/releases) |
| Layers, width | 40, 5,120 | 40, 2,048 | 93, 7,168 | 78 stored, 106 runs, 6,144 | 72, 6,144 | 60, 6,144 | 60 mixers, 48 with experts, 8,192 | 60, 5,376 |
| 2 Positions | RoPE | RoPE on a quarter of each head | none in the attention layers | RoPE | RoPE, none in every 4th layer | RoPE on half of each head | none in the attention layers | RoPE, on a quarter of each head in full layers |
| 3, 4 Token mixing | window of 128 in all layers; 38 also have sparse attention | 30 Gated DeltaNet, 10 sparse attention | 69 Kimi Delta Attention, 24 sparse MLA | sparse MLA | sparse MLA, 9 layers borrow a cache | 3 full, 57 block-sparse, 4 KV heads | 48 Mamba-2, 12 attention, 2 KV heads | 50 windows of 1,024, 10 full |
| 5 Experts: all / chosen / shared | 384 / 6 / 1 | 256 / 8 / 1 | 896 / 16 / 2, at 3,584 | 256 / 8 / 1 | 128 / 4 / 1 | 128 / 4 / 1 | 512 / 22 / 1, at 2,048 | none; one part, 21,504 wide |
| 6 Residual path | mHC, 4 streams | gated, 4 streams | attention residuals | one stream, loop | one stream | not stated in the config | one stream | one stream |
| 7 Extras | n-gram memory, draft of 3 layers | n-gram memory, MTP | none in the config | MTP | draft of 3 layers, soft limit on scores | MTP in the config, no weights for it in the file | MTP | soft limit on scores; the draft is a separate model |
| Total / active weights | 552B / 16B when writing, 8B when reading; plus 196B memory | 35B / 3B; plus 20B memory, 2B MTP | 2.8T / 104B | not stated; the files hold 754B numbers | 1T / 49B | 428B / 23B | 550B / 55B | 30.7B, all active |
| Longest text | 1,048,576 | 1,048,576 | 1,048,576 | 1,048,576 | 1,048,576 | 1,048,576 | 262,144 in the config, "up to 1M" on the card | 262,144 |

**There is no row for question 1.** The config does not say where the norm stands. We read it in the published code or the report for five of them: the DeepSeek-V4 family, GLM-5.4, Mistral Large 4 and Nemotron 3 use pre-norm, and Gemma 4 uses the sandwich. Qwen4, MiniMax-M3 and Gemma 4 have QK-norm.

**"Sparse MLA"** is MLA with the indexer of DeepSeek sparse attention from lesson 6.37. In all three models that have it, the indexer picks 2,048 tokens.

### One column in full: Qwen4-35B-A3B

Read the second column from bottom to top. A token becomes a vector of 2,048 numbers. Near the bottom, layer 2 adds something from a table of short phrases. That is section 3.

Then come 40 layers in groups of four. The first three of each group are Gated DeltaNet. They keep a state of fixed size, so they need no growing cache (6.36). The fourth is sparse attention: it can look up exact tokens, but only 2,048 of them. After each mixer stand 256 experts. Eight are chosen, and one shared expert always works.

The residual path has four streams. A layer reads them through a gate, which sets for each number how much of each stream it takes. The idea is explained in the [report of an earlier model](https://github.com/QwenLM/Qwen3.8-Flash-Next/blob/main/tech_report.pdf) of the same group, section 2.2. At the end stand the scores, and one more block that drafts for faster writing.

So a config that looks foreign holds only one part that is new to you: the table.

### The others, only by their differences

- **DeepSeek-V4.1-Flash.** The upper 20 layers take the keys and values for the whole text from the result of layer 20 (6.17), so most of a prompt needs only the lower half. That is why two numbers of active weights are given. In layers 3 to 20 two tokens share one cache entry; the upper 20 do not compress ([report](https://arxiv.org/abs/2609.19969), section 2.1 and Figure 3).
- **Kimi K3.1 Pro.** The largest of the eight, and like Qwen4 mostly linear layers. Its experts work on 3,584 numbers, half the width. In place of the residual sum each layer chooses among the results of earlier groups of 12 layers (6.37).
- **GLM-5.4.** All layers are sparse MLA, and the blocks are ordinary. What is new is that the middle 28 layers run twice (section 4).
- **Mistral Large 4.** Very close to DeepSeek-V3.2. New are the 9 layers that read the cache of layer 35, and every fourth layer without positions ([docs](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/mistral_large4.md)).
- **MiniMax-M3.** It keeps shared KV heads instead of MLA, and chooses 16 blocks of 128 tokens. That is also 2,048 tokens, but in larger pieces ([report](https://arxiv.org/abs/2606.13392)).
- **Nemotron 3 Ultra.** 48 of its 60 mixers are Mamba-2. The experts work on a quarter of the width, and only 48 of the 60 mixers are followed by experts.
- **Gemma 4 31B.** No experts, no indexer. Windows and full layers as in 6.17, with a norm before and after each part.

The layers of the hybrids are drawn one by one in [lesson 6.36](36-hybrids.md), and experts in a smaller space in [lesson 6.34](34-mixture-of-experts.md).

## 3. A memory that is looked up

This is a new answer to question 7.

**The problem.** "Alexander the Great" is always the same person. But the model sees three tokens, and it must build the meaning from them again each time, with attention and feed-forward work in the first layers.

**The idea.** Store it in a table. [Engram](https://arxiv.org/abs/2601.07372) (January 2026) does this for **n-grams**, which are runs of $n$ tokens that you know from the bigram model of [lesson 6.2](../beginner/02-bigram-model.md):

1. Take the last two or three tokens.
2. Turn their ids into a row number by a fixed rule, a **hash**. Nothing is learned here.
3. Read that row. Two learned matrices make a key and a value from it.
4. Compare the key with the present state. The result is a **gate** between 0 and 1.
5. Add gate times value to the residual path, before attention.

The paper also runs a short convolution over the gated values. DeepSeek-V4.1-Flash leaves it out, and so do we.

![The last two tokens are turned into a row number. The row is read from a large table, a gate compares it with the present state, and the gated value is added to the residual path before attention](../images/ngram-memory.svg)

No layer computes the row number, so the table can be read ahead of time.

### By hand

All numbers here are invented. "red" has the id 17, "door" has 42, and the table has 10 rows. Our rule is

$$
(17 \times 31 + 42) \bmod 10 = 569 \bmod 10 = 9
$$

Row 9 gives the key $k = [2, 1]$ and the value $v = [4, 0]$. The stream is $h = [1, 2]$. The gate is

$$
\alpha = \sigma\!\left(\frac{\text{RMSNorm}(h) \cdot \text{RMSNorm}(k)}{\sqrt{d}}\right)
$$

Both vectors have the root mean square $\sqrt{(1 + 4)/2} = 1.5811$. After the norm they are $[0.6325, 1.2649]$ and $[1.2649, 0.6325]$. Their product is $0.8 + 0.8 = 1.6$, and $1.6/\sqrt{2} = 1.131$. So $\alpha = \sigma(1.131) = 0.756$, and the layer adds $0.756 \times [4, 0] = [3.02, 0]$.

**Why the gate?** Ten rows cannot hold all pairs of words. Another pair may land in row 9 too: a **collision**. Then the row belongs to something else. With a key that points the other way, $k = [-2, -1]$, the gate is $\sigma(-1.131) = 0.244$, and much less is added. Real models also use several rules at once, each with its own table. Two phrases that collide under one rule will rarely collide under all.

### The size

DeepSeek-V4.1-Flash has two such memories. Each looks up runs of 2, 3 and 4 tokens, with 8 rules for each length, and every row has 256 numbers. The config gives the rows of the two memories:

$$
(384{,}006{,}168 + 384{,}016{,}682) \times 256 = 196.6 \text{ billion}
$$

That is more than a third of the 552 billion weights of the rest. But one token reads only

$$
2 \times 3 \times 8 \times 256 = 12{,}288
$$

of them. That is why this memory is cheap although it is huge. It also does not need to fill the GPU. The row numbers are known as soon as the tokens are known, so the rows can be fetched from the normal memory of the machine while the GPU still works on the layers below.

Qwen4-35B-A3B has a memory for runs of 2 and 3 tokens at layer 2. Its card gives 20 billion numbers, next to 35 billion ordinary weights.

### Does it help?

The Engram paper has a small test of the kind we want. The same 12-layer model with 3 billion weights was trained on 100 billion tokens, with and without a memory of 1.6 billion numbers. The validation loss was 1.768 with it and 1.808 without (section 6 there). The backbone was held equal. The number of stored weights was not, and that is the point of the method: it buys quality with cheap memory instead of work.

**What it costs.** Memory and disk space. A row knows words, not meaning: "the red door" and "the crimson door" are two rows that share nothing.

## 4. A model that runs some layers twice

This is a new answer to question 6.

**The problem.** More layers help a model, but each one adds weights that must be stored in GPU memory. Is there depth without new weights?

**The idea.** Use the same layers again. This is a **loop transformer**. It is older than GLM: [Ouro](https://arxiv.org/abs/2510.25741) (October 2025) sends the text through one stack of layers several times. GLM-5.4 repeats only the middle:

$$
26 + 2 \times 28 + 24 = 106 \text{ layer runs, with the weights of } 26 + 28 + 24 = 78 \text{ layers}
$$

![Left, 78 layers that run once. Right, the middle 28 layers run twice, with a gate after each round, so 78 stored layers make 106 layer runs](../images/loop-transformer.svg)

The loop adds work and depth, but no weights except those of two very small gates.

Walk through the right column. The first 26 layers run as usual. Then the 28 layers run, and a gate decides how much of their result is taken. The mixed state goes back to the start of the 28 layers for the second round, through the same weights and a second gate. After that come the last 24 layers.

### The gate

Let $x_{old}$ be the state before a round and $h$ the state after it. The gate is

$$
x \leftarrow x_{old} + \beta\,(h - x_{old})
$$

with one number $\beta$ between 0 and 1 for each token. It is computed from $x_{old}$. With $\beta = 1$ the round counts fully, with $\beta = 0$ it is skipped.

**By hand**, with $\beta = 0.5$, which is the value at the start of training: $x_{old} = 2$ and $h = 6$ give $2 + 0.5 \times 4 = 4$. In training the model then learns, token by token, how far each round may go.

### The cache

Do two rounds need two caches? Not two full ones. The second round reads the keys and values that the first round stored, and also the first round's choice of 2,048 tokens. Only for the last 128 tokens does it use keys of its own. So the cache of the second round has a fixed size, however long the text is.

The rule of the gate and the reuse of the keys are not on the model page. We read them in [code for the `transformers` library](https://github.com/huggingface/transformers/pull/52355) that was still under review on 25 December 2026. If the merged version is different, believe the merged version.

### What it costs

Work. A model with 78 layers, each used once, needs 78 layer runs. This one needs $106 / 78 = 1.36$ times as many, for every token.

What is not known: whether the loop is why the model is good. The model page says that it reaches the level of much larger models, but it shows no twin that was trained without the loop. For the general idea, the Ouro paper has controlled tests with models of up to 2.6 billion weights.

## 5. Small parts with odd names

Configs are full of names that sound important. Most of them stand for something small:

| Key or name | What it is | Seen in |
|---|---|---|
| `attn_output_gate`, `mla_use_output_gate` | a gate on the result of attention, so that a head can stay silent ([paper](https://arxiv.org/abs/2505.06708)) | Qwen3.8, Kimi K3 and K3.1 |
| `swiglu_limit` | cuts off very large values inside SwiGLU | gpt-oss, MiniMax-M3, DeepSeek-V4.1 |
| `final_logit_softcapping` 30 | $30 \tanh(z/30)$ on the last scores, so that none can run away | Gemma 4, Mistral Large 4 |
| `partial_rotary_factor` 0.25 | only a quarter of each head turns with the position | Qwen4, full layers of Gemma 4 |
| `no_rope_layer_interval` 4 | every fourth layer gets no positions | Mistral Large 4 |
| `mla_use_nope` | "nope" means no positional embedding: this MLA does not use RoPE | Kimi K3 and K3.1 |
| `num_nextn_predict_layers`, `mtp_num_hidden_layers` | extra blocks for drafting (6.31) | GLM-5.4, Qwen4, DeepSeek-V4.1 |
| `hidden_size_per_layer_input` | a small extra embedding for every layer | Gemma 4 E4B |

**Why can a model live without positions?** In Kimi K3.1 and Nemotron 3, most layers are recurrent. They read the tokens in order, so what reaches the attention layers already carries the order. Without RoPE there is also nothing to stretch for longer texts.

## 6. What closed models do not tell

We searched the public documents of some closed models for statements about their own architecture:

| Model | What the document says |
|---|---|
| GPT-4 | The [report](https://arxiv.org/abs/2303.08774) (2023) says that it contains "no further details about the architecture (including model size)" |
| GPT-6 Astra | In the [announcement](https://openai.com/index/gpt-6-astra/) we found no statement |
| Gemini 2.5 | The [report](https://arxiv.org/abs/2507.06261) says "sparse mixture-of-experts (MoE)" |
| Gemini 4 Argon | The [model card](https://deepmind.google/models/model-cards/gemini-4-argon) (October 2026) says "large scale sparse mixture-of-experts (MoE)", transformer-based. We found no number of layers, experts or weights |
| Claude Opus 5.5 | In the [system card](https://www.anthropic.com/claude-opus-5-5-system-card) we found no statement |

Everything else that you read about their inside is a guess. A guess is fine if it is called one.

## 7. Place a model you have never seen

You get a config and nothing else. We take Qwen4-35B-A3B again, but this time key by key.

```bash
mkdir -p data
curl -L -o data/qwen4.json https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/config.json
python code/architecture_lab.py card data/qwen4.json
```

The text model is inside the entry `text_config`, because the model also reads pictures. The script opens that part for you.

| Question | Keys and values | What they say |
|---|---|---|
| Size | `hidden_size` 2,048, `num_hidden_layers` 40 | width and depth |
| 1 Norm | `rms_norm_eps` | RMSNorm; its place is not stated |
| 2 Positions | `partial_rotary_factor` 0.25 | RoPE on 64 of the 256 numbers of a head |
| 3 Attention | `num_attention_heads` 16, `num_key_value_heads` 2, `head_dim` 256 | 8 query heads share one KV head. Note that $16 \times 256 = 4{,}096$ is twice the width |
| 4 Reach | `layer_types`: 3 times `linear_attention`, then `full_attention` | a hybrid, 30 to 10 |
| 4 Reach | `indexer_budget` 2,048, `indexer_compress_ratio` 4 | the attention layers choose $2{,}048/4 = 512$ blocks of 4 tokens |
| 5 Feed-forward | `num_experts` 256, `num_experts_per_tok` 8, `moe_intermediate_size` 512 | small experts, 8 at work |
| 6 Residual path | `hc_count` 4 | four streams |
| 7 Extras | `ngram_size` 3, `ngram_vocab_size_base` 10,000,000, `mtp_num_hidden_layers` 1 | n-gram memory and one draft block |

### The trap: a label is not a promise

The config calls ten layers `full_attention`. But `indexer_budget` in the same file, and the model card, show that these layers choose 2,048 tokens. They are not full attention. A program that plans the work from `layer_types` alone gets it wrong, and no error tells you.

**A name in a config is a label, not a promise.** The table of section 2 has more cases:

- **MiniMax-M3** has `num_nextn_predict_layers: 1`. But the list of weights in its files names no such layer. If you planned to draft with it, you would find nothing to load.
- **Nemotron 3 Ultra** has 262,144 positions in the config and "up to 1M" on the card. For a model whose attention uses no positions, the first number is a setting of the software and not a limit of the network.
- **Mistral Large 4** has a list `no_rope_layers` of ones and zeros. By its name, a 1 should mean "no RoPE", and that would be three layers of four. The docs say that every fourth layer has none, so a 1 means that the layer *has* RoPE.

### Your reader can be wrong too

The script answers from rules, and the rules were written for the plain models of lesson 6.28. When we first tried it on the models of this lesson, three answers were wrong, and nothing warned us:

- For Nemotron 3 Ultra it said LayerNorm, because the key is called `layer_norm_epsilon`. The [published code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/nemotron_h/modeling_nemotron_h.py) uses RMSNorm.
- For GLM-5.4 it found no `head_dim` and divided the width by the heads, which gives 96. The right size of a key is in `qk_head_dim`: 256.
- For Nemotron 3 Ultra it said RoPE with base 10,000, because the config has a `rope_theta`. The published code never turns a query or a key.

Now it says "not stated" in the first case and reads the right key in the second. The third answer is still wrong today: the key is there, and only the code shows that nothing uses it. The next new model may break another rule. So check two or three answers by hand before you believe the rest.

The last line of the card lists the keys that no rule knows. For Qwen4 there are 20. **That list is your reading list.** Go through it, and ask of each key which question it belongs to. For example, `ple_layer_ids` holds a 2, the layer that reads the n-gram memory: question 7. If you find a key that fits none of the seven questions, you have found something really new, and it is worth opening the report.

### Say where each answer comes from

Write the source beside each answer: *config*, *card*, *report*, *code*, *weight names*, or *not stated*. The code and the weights are what runs. A config is read by the code, but it may hold keys that nothing uses. A card is written by people. When two disagree, trust what runs.

## 8. What the table cannot tell you

No column of the table says which part made a model better. The eight models also differ in data, size, optimiser and post-training. [Lesson 6.37](37-sparse-attention-and-new-residuals.md), section 8, gave the test: what was held equal? Here, nothing was.

There is a weaker sign, and it is still useful: **what do groups choose that do not work together?** Count the rows of section 2:

| Part | How many of the eight |
|---|---|
| Experts | 7 |
| Linear or sparse attention in most layers | 7 |
| Draft blocks inside the published files | 5 |
| A residual path that is not one plain stream run once | 4 |
| N-gram memory | 2 |

Experts and cheap mixing are now the normal choice for large open models. The one exception, Gemma 4 31B, is also the smallest of the eight by total weights. Drafting is common. The residual path is open: four models, four different answers.

Be careful with this sign too. Groups read the same papers and copy each other. Agreement shows that a part works well enough, not that it is the best.

## Exercises

**1. By hand.** A loop model has 4 layers, then 10 layers that run three times, then 4 layers. How many layers are stored, and how many layer runs are there? (Answer: $4 + 10 + 4 = 18$ stored, $4 + 30 + 4 = 38$ runs.)

**2. By hand.** Take the gate of section 3 with $h = [1, 2]$ and $k = [2, -1]$. (Answer: the dot product is $2 - 2 = 0$, and the norm does not change that, so the gate is $\sigma(0) = 0.5$. A key that has nothing to do with the state still lets half of the value through.)

**3.** How many layers of Kimi K3.1 Pro have a cache that grows with the text? (Answer: 24 of 93. The 69 layers with Kimi Delta Attention keep a state of fixed size.)

**4. By hand.** In Mistral Large 4, 9 of 72 layers borrow their cache. Which share of the cache is left? (Answer: $63/72 = 87.5\%$.)

**5. Harder.** Take a model that came out after this lesson was written. Fill in the seven answers from its config and card. Mark each one *config*, *card*, *code* or *not stated*. (A good answer has at least one *not stated*.)

## Check yourself

<details>
<summary>Why can a table with 196 billion numbers be cheap to use?</summary>

One token reads only 12,288 of them, and no layer has to compute which ones. The row numbers follow from the tokens, so the rows can be fetched from normal memory before they are needed.
</details>

<details>
<summary>A loop transformer has 78 stored layers and 106 layer runs. Which costs follow which number?</summary>

The memory for the weights follows 78. The work for each token follows 106. The cache lies near 78, because the second round reuses the keys of the first and adds only a fixed window.
</details>

<details>
<summary>Seven of eight models have experts. Does that prove that experts make a model better?</summary>

No. The models differ in many other things. It shows that several groups found experts worth their trouble. A proof needs two runs that differ only in this part.
</details>

## Summary

- Seven questions place almost any new model. The parts differ, the drawing does not.
- In 2026 most large open models have experts, cheap token mixing in most layers, and often a draft. Their residual paths still differ.
- An n-gram memory looks up a row by a fixed rule and adds it through a gate. It is huge, but a token reads little of it.
- A loop transformer runs some layers twice. It adds depth and work, but almost no weights.
- Names in a config are labels. Check them against the card, the code and the weights, and write down where each answer comes from.
- "Not stated" is a good answer. For closed models it is nearly the only one.

**Next: [6.40 When a Long Run Goes Wrong](40-when-a-long-run-goes-wrong.md).** Each of these models came out of a long and expensive run. Next: what you do when such a run goes wrong in the middle, and how you find out why.

## Further reading

- Cheng and others, [*Conditional Memory via Scalable Lookup*](https://arxiv.org/abs/2601.07372) (2026). Sections 2.2 and 2.3 describe the table and the gate in three pages.
- Zhu and others, [*Scaling Latent Reasoning via Looped Language Models*](https://arxiv.org/abs/2510.25741) (2025), for loops over a whole stack.
- DeepSeek-AI, [*DeepSeek-V4.1-Flash*](https://arxiv.org/abs/2609.19969) (2026). Read Figure 3 with the seven questions beside you.
