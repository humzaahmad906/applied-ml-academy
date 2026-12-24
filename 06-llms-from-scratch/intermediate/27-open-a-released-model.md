# 6.27 Open a Released Model and Prove It Matches

An example. A new open model was released this morning, and your team wants its scores on your tests by tonight. You write a loader. The model runs, and it writes fluent text. But its loss on your test is 4% worse than its model card made you expect.

Is the model worse, or is your loader wrong?

Fluent text does not answer that. A model with a small mistake in its positions still writes whole sentences. This lesson gives you a way to know: load the weights yourself, refuse everything you do not understand, and compare with a second implementation, one step at a time.

By the end you will be able to:

- count the parameters and the cache of a released model from its config, by hand
- read a safetensors file byte by byte
- map the names and the layout of a release onto your own code
- name the mistakes that raise no error, and make your loader refuse them
- find the first place where two implementations disagree

**You need:** the block of [lesson 6.8](../beginner/08-transformer-block.md), RoPE from [lesson 6.7](../beginner/07-heads-and-rope.md), the cache from [lesson 6.12](../beginner/12-kv-cache.md), and grouped-query attention (GQA) from [lesson 6.17](17-smaller-attention.md). **Time:** about 2.5 hours. The real model is optional: a free download of about 270 MB.

The code is [`code/open_model_lab.py`](../code/open_model_lab.py). Its `check` was run on a CPU with random weights and needs no download. The real model was not run for this lesson, so nothing here says how it scores.

## 1. What is in a release

Our example is **SmolLM2-135M**, a small base model with an open licence. Its [page](https://huggingface.co/HuggingFaceTB/SmolLM2-135M) says Apache 2.0 and 2 trillion training tokens (read 24 December 2026). The folder holds:

| File | What it holds |
|---|---|
| `config.json` | the shape of the model, and choices such as the RoPE base |
| `model.safetensors` | the weights. Large models have several files, called **shards**, and an index that says which tensor is in which |
| `tokenizer.json` and others | the vocabulary, the merges and the special tokens |
| `generation_config.json` | default settings for writing text |
| `README.md` | the **model card**: licence, training data, scores, limits |

Start with the config. It is short, and everything else must agree with it.

## 2. Count it by hand

The [config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/main/config.json) says (read 24 December 2026): width 576, 30 layers, 9 heads, 3 key-value heads, feed-forward 1,536 with SiLU, vocabulary 49,152, tied embeddings, RMSNorm with an eps of 1e-5, `rope_theta` 100,000.

A head has $576 / 9 = 64$ numbers. The model type is `llama`, so the feed-forward part is SwiGLU with three matrices, and there are no biases. That is the shape of our modern `TinyLM`.

| Part | Sum | Weights |
|---|---|---|
| Query and output projections | $2 \times 576 \times 576$ | 663,552 |
| Key and value projections | $2 \times 576 \times (3 \times 64)$ | 221,184 |
| Feed-forward | $3 \times 576 \times 1{,}536$ | 2,654,208 |
| Two norms | $2 \times 576$ | 1,152 |
| **One block** | | **3,540,096** |
| 30 blocks | | 106,202,880 |
| Embedding (tied, so the head is free) | $49{,}152 \times 576$ | 28,311,552 |
| Final norm | | 576 |
| **Total** | | **134,515,008** |

The embedding alone is 21% of the model. That is typical of a small model with a large vocabulary.

**The cache**, in 16-bit numbers: $2 \times 30 \times 3 \times 64 \times 2 = 23{,}040$ bytes per token. For the full context of 8,192 tokens that is 188.7 MB for each text being written.

**Now test the count.** The weights are stored in bf16, 2 bytes each: $134{,}515{,}008 \times 2 = 269{,}030{,}016$ bytes. The page of files lists `model.safetensors` with 269,060,552 bytes. The difference is 30,536 bytes. The next section shows that this is the header. So the count is right, to the last weight, and we know one thing more: there is no room for a second table of 28 million weights. The head is not stored. Your loader has to know that.

**And a warning.** The model card shows a line of Python that gives the memory of this model in bf16 as 723.56 MB. At 2 bytes per weight that would be about 362 million weights. It does not fit the 135M model, whatever the reason. Cards are written by hand, and lines are copied from one card to another. The config and the file sizes are what you check against.

> Run it yourself: `python code/open_model_lab.py check`. Its first lines are the sums of this section.

## 3. The safetensors format

A safetensors file has three parts ([format](https://github.com/huggingface/safetensors), read 24 December 2026):

1. **8 bytes:** a whole number $N$, unsigned, with the lowest byte first ("little-endian"). It is the size of the header.
2. **$N$ bytes:** the header, in JSON. For each tensor name it gives `dtype`, `shape` and `data_offsets`. There may also be a `__metadata__` entry with text.
3. **The rest:** the numbers of all tensors, one after another, with no holes.

`data_offsets` are the first byte and one past the last byte, counted from the start of part 3, not from the start of the file.

**By hand.** A file begins with the bytes `a0 00 00 00 00 00 00 00`. The lowest byte comes first, so $N$ is hexadecimal `a0`, which is $10 \times 16 = 160$. The numbers start at byte $8 + 160 = 168$. A tensor of shape `[2, 3]` in bf16 with offsets `[0, 12]` fills the bytes 168 to 179: $2 \times 3 \times 2 = 12$ bytes.

That explains the 30,536 bytes above: 8, plus a header of 30,528 bytes for 272 tensors.

Reading it takes a few lines:

```python
def read_header(path):
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]          # little-endian, unsigned, 64 bits
        header = json.loads(f.read(size))
    return header, 8 + size

header, data_start = read_header(path)
buffer = bytearray(Path(path).read_bytes()[data_start:])
info = header[name]
begin, end = info["data_offsets"]
count = math.prod(info["shape"])
tensor = torch.frombuffer(buffer, dtype=torch.bfloat16, count=count, offset=begin).reshape(info["shape"])
```

The full version checks that the offsets fit the shape, that no bytes are left over, and that it knows the number format. An unknown format raises an error with the name of the tensor.

The file holds numbers and names, and nothing that runs. Older checkpoint formats can run code when you open them. [Lesson 8.34](../../08-ai-agents-security/advanced/34-supply-chain.md) explains that risk, and which files to trust.

At work you call `safetensors.torch.load_file`. We read the format once ourselves because a header answers many questions without loading a single weight: which names, which shapes, which format, and is there a head.

## 4. The name map

The release and our code use different names for the same matrices:

| In the release | In `TinyLM` |
|---|---|
| `model.embed_tokens.weight` | `embed.weight` |
| `model.layers.{i}.self_attn.q_proj.weight` | `blocks.{i}.attn.q.weight` (rows reordered) |
| `model.layers.{i}.self_attn.k_proj.weight` | `blocks.{i}.attn.k.weight` (rows reordered) |
| `model.layers.{i}.self_attn.v_proj.weight` | `blocks.{i}.attn.v.weight` |
| `model.layers.{i}.self_attn.o_proj.weight` | `blocks.{i}.attn.out.weight` |
| `model.layers.{i}.mlp.gate_proj.weight`, `up_proj`, `down_proj` | `blocks.{i}.ffn.gate.weight`, `up`, `down` |
| `model.layers.{i}.input_layernorm.weight` | `blocks.{i}.attn_norm.gain` |
| `model.layers.{i}.post_attention_layernorm.weight` | `blocks.{i}.ffn_norm.gain` |
| `model.norm.weight` | `final_norm.gain` |

That is 9 tensors per block and 2 more: $30 \times 9 + 2 = 272$.

Look at `post_attention_layernorm`. It sounds like a norm *after* attention, as in a post-norm model. It is the norm before the feed-forward part. A name is a hint. The code that uses the tensor decides.

### Why two of them are reordered

RoPE turns *pairs* of numbers in each query and key. Lesson 6.7 warned that there are two layouts. We pair neighbours: (0, 1), (2, 3). The Llama code in transformers pairs the first half with the second half. Row $i$ of the query matrix makes number $i$ of the query, so changing the layout means changing the order of the rows.

**One head of size 4.** The release turns the pairs (0, 2) and (1, 3). Our code turns the numbers at places (0, 1) and (2, 3). So places 0 and 1 must receive rows 0 and 2, and places 2 and 3 must receive rows 1 and 3:

$$
\text{our rows} = \text{release rows } [0, 2, 1, 3]
$$

**One head of size 8.** The release turns (0, 4), (1, 5), (2, 6), (3, 7). Our order is $[0, 4, 1, 5, 2, 6, 3, 7]$. The way back is $[0, 2, 4, 6, 1, 3, 5, 7]$, a different order. For size 4 both directions are the same, so a test with heads of 4 cannot tell you that you went the wrong way. Test with 8 or more.

```python
def to_neighbours(weight, heads):
    size = weight.shape[0] // heads
    return weight.reshape(heads, 2, size // 2, -1).transpose(1, 2).reshape(weight.shape)
```

Two details. The reordering is done *per head*, and the key matrix has 3 heads here and not 9. And why do $v$ and the output projection stay as they are? A score is $q \cdot k$, a sum over all places. If queries and keys change places in the same way, the sum stays the same. So the order matters only for the rotation, and values are never rotated.

## 5. Mistakes that raise no error

Each of these gives a model that loads, runs and writes text.

| Mistake | Why nothing complains |
|---|---|
| RoPE rows not reordered | the shapes are the same |
| `rope_theta` left at our default of 10,000 | theta is a setting. It is not in the weights |
| A tied release loaded into a model with its own head | the head keeps its random start, if you load with `strict=False` |
| Another eps in the norm | it is a setting too |
| Key-value heads shared in the wrong groups | the shapes are the same |
| A config key that your code does not know | nobody reads it |

**How large is a wrong theta?** Take a head of size 64, and pair 16 of its 32 pairs. Its speed is $\theta^{-32/64} = 1/\sqrt{\theta}$. With 100,000 that is 0.00316 per token, and with 10,000 it is 0.01. Between two tokens that are 100 places apart, the correct angle is 0.316 radians and yours is 1.0. Pair 0 has speed 1 in both cases, so near neighbours look almost right. The model still handles short distances and slowly loses long ones. That is exactly the kind of model that writes fluently and scores 4% worse.

### Refuse what you do not understand

`load_state_dict` in PyTorch is strict by default: a missing or extra name is an error. `strict=False` turns the error into a return value that people do not read. So the first rule is: **never use `strict=False` to make an error go away.** If you must, look at `missing_keys` and explain every name in it.

The config has no such guard. If a release says `"sliding_window": 4096` and your code has never heard of it, you get full attention and no message. So we build the guard:

```python
ONLY_VALUE = {"model_type": "llama", "hidden_act": "silu", "rms_norm_eps": 1e-5, "attention_bias": False,
              "mlp_bias": False, "rope_scaling": None, "rope_interleaved": False, "pretraining_tp": 1}

unknown = sorted(set(config) - KNOWN_KEYS)
if unknown:
    raise ValueError(f"config keys that this loader does not know: {unknown}")
for key, value in ONLY_VALUE.items():
    if key in config and config[key] != value:
        raise ValueError(f"{key} is {config[key]!r}, and TinyLM can only follow {value!r}")
```

Every key is in one of three groups: we use it, it does not change the result of a forward pass, or we can follow only one value. Any other key stops the program. This will annoy you. Each new model brings a key that you have to look up. But that is ten minutes of reading now, against a wrong table of scores that somebody else finds next month.

One real case: newer configs keep theta inside a small dictionary called `rope_parameters`. A loader that reads only `rope_theta`, and falls back to a default, gets the wrong angle without a word. Ours reads both places, and refuses if neither gives a value.

## 6. The parity ladder

Now prove it. **Parity** means that two implementations give the same numbers for the same input. The second one is `LlamaForCausalLM` from transformers, code that you did not write.

You could compare only the final scores. If they differ, you know that something is wrong, and nothing else. So compare on the way up:

1. the output of the embedding
2. the output of each block, in order
3. the final scores
4. 20 greedy tokens

**Stop at the first rung that fails.** Everything below it is right, so the bug is in that step. Everything above it is wrong because of it, and tells you nothing new.

| First rung that fails | Look at |
|---|---|
| embedding | the wrong table, or its rows in another order; the ids |
| block 0 | RoPE (pairs, theta), key-value groups, the mask, the feed-forward names, the norm eps |
| a later block, after good ones | one tensor of that block, for example from a wrong shard |
| scores, after good blocks | the head: tied or not |
| only the tokens | a near tie between two tokens, if the scores agree |

A trap in the comparison itself: with `output_hidden_states=True`, transformers returns the last hidden state *after* the final norm. Compare it with your last block before the norm, and you will hunt for a bug that does not exist. Our ladder applies the norm first and names that rung "and final norm".

### How close is close enough?

Two correct programs differ in the last digits, because they add numbers in a different order. How much is allowed depends on what you compare:

- **Our own model, saved in fp32 and loaded again, same code:** exactly equal, or below $10^{-6}$. Nothing was rounded.
- **bf16 weights, both sides computing in fp32:** every bf16 number is also an fp32 number, so both start from identical weights. The differences come only from the order of the additions. We start with a limit of $10^{-3}$.
- **One side computing in bf16:** bf16 keeps 8 significant bits, so each result is rounded by up to about 0.4%. The same limit will fail, and it should. Load the other model with `dtype=torch.float32` before you compare.

The numbers inside a deep model can be large, and rounding grows with them. So the script multiplies the limit by the largest number of the rung, if that is above 1. Do not raise the limit until the test passes. Look at the *shape* of the differences: rounding grows slowly from block to block, and a bug appears as a jump at one rung.

### A test must be able to fail

The `check` command needs no download. It makes a small model with random weights, GQA and theta 100,000, writes it to a folder as a release, loads it back, and climbs the ladder. If transformers is installed, it does the same against `LlamaForCausalLM`. Then it plants three mistakes, and each must fail at the right rung: unordered pairs and a wrong theta at block 0, and a random head at the scores.

There is a trap here as well. With freshly started weights, queries and keys are tiny, all scores are near zero, and attention is almost a plain average. Then the angles hardly matter, and a loader with wrong pairs can pass block 0. So the script first multiplies some of the random weights by 10, to make attention sharp. **A test on a model that does not use the feature does not test the feature.** Plant the bug, and see the test fail, before you trust it.

> Run it yourself: `uv pip install transformers tokenizers`, then `python code/open_model_lab.py check`

Every line should start with `ok`. If "round trip" fails, the export and the loader disagree with each other. If the round trip holds and the line about transformers fails, they agree with each other and are both wrong: the same mistake was made twice. That is why you need an implementation that is not yours.

## 7. The tokenizer

The weights can be perfect and the ids wrong. Our BPE from [lesson 6.3](../beginner/03-bpe-tokenizer.md) reads its own file format, so here we use the `tokenizers` library: `Tokenizer.from_file("tokenizer.json")`. Check four things.

1. **Size.** The tokenizer may not have more tokens than the embedding has rows.
2. **Special tokens.** The config gives `bos_token_id` and `eos_token_id` (beginning and end of a text). Both are 0 for this model. Ask the tokenizer what it calls token 0.
3. **Is a beginning token added?** Some tokenizers put it in front of every text, some do not. A model trained with it and tested without it scores worse on the first tokens of every text. Do what the training did, and write down what you did.
4. **Round trip.** Encode and decode strings that break tokenizers: two spaces, digits, a name with accents, an emoji, a line break. You should get the same text back.

## 8. With the real model

This part is optional. The model is free and needs no account. It uses about 270 MB of disk, and more than twice that in memory, because we compute in fp32.

```bash
uv pip install huggingface_hub transformers tokenizers
hf download HuggingFaceTB/SmolLM2-135M --local-dir data/smollm2-135m
python code/open_model_lab.py count data/smollm2-135m/config.json
python code/open_model_lab.py load data/smollm2-135m --compare
```

`count` gives the table of section 2. `load` checks the config, the number of weights and every name, tests the tokenizer, climbs the ladder on one sentence, and writes 20 tokens for you to read.

**How to read it.** All rungs `ok`: your code computes what theirs does, for this sentence. A failure at one rung: use the table of section 6. A slow growth that crosses the limit in a late block: compare the difference with the size of the numbers there before you call it a bug.

**Before you report a score**, four last points:

- **The licence.** May you use this model for what you plan?
- **The limits on the card.** This one says that the models work mainly in English and that their text may be wrong.
- **The ladder**, passed, with its limit written down.
- **One sample, read by a person.**

And only then the scores, with the rules of [lesson 6.20](20-evaluating-base-models.md). Now you can answer the question of the opening. If the ladder holds and the ids are right, the loader is not the reason. Next, ask whether your test and the card's test measure the same thing.

## 9. Where it breaks

**Shards read as one file.** A large model has an index, `model.safetensors.index.json`, that maps each name to a file. Load one shard and you have a part of the model. A strict load finds it.

**A card for another version.** Weights are sometimes replaced after a release. Note the revision (the commit) that you downloaded, and give it with every score.

**Parity on one short text.** A wrong theta grows with distance, and a sliding window changes nothing before the window is full. Climb the ladder again with a long input.

**Parity against a wrong reference.** If transformers warns about new, missing or unused weights while loading, the reference is not a reference. Read the warnings.

**Other formats.** A GGUF file stores another layout, often with rounded weights. [Lesson 6.29](29-quantised-inference.md) reads its names, and [lesson 7.38](../../07-llm-applications/advanced/38-run-it-yourself.md) runs such files.

## Exercises

**1. Count by hand.** Width 1,024, 24 layers, 16 heads, 4 key-value heads, SwiGLU of 2,816, vocabulary 32,000, *untied*. (Answer: heads of 64. Per block $2 \times 1{,}024^2 + 2 \times 1{,}024 \times 256 = 2{,}621{,}440$, plus $3 \times 1{,}024 \times 2{,}816 = 8{,}650{,}752$, plus 2,048, is 11,274,240. 24 blocks: 270,581,760. Embedding and head: $2 \times 32{,}768{,}000$. Final norm: 1,024. Total **336,118,784**.)

**2. The first bytes.** A file starts with `10 01 00 00 00 00 00 00`. Where do the numbers start? (Answer: $N = 16 + 1 \times 256 = 272$, so at byte 280.)

**3. Read the ladder.** The loss is 4% worse and the text is fluent. The embedding passes, and block 0 fails by a small amount. Name three causes. (Answer: another theta, the RoPE pairs, another eps in the norm. Test theta first: feed a text of *one* token. At position 0 every angle is zero, so theta and the pairs cannot matter. If the difference is gone, it is RoPE. If it stays, look at the norm.)

**4. Why refuse?** A colleague wants to print a warning for unknown keys and go on. What do you answer? (Answer: a warning is one line among hundreds, and the score that comes out has no mark on it. Stopping forces a person to decide once: add the key to the harmless group with a reason, or write the code.)

**5. Harder.** Change `ONLY_VALUE` so that the eps can be 1e-6. What must change in `block_lab.py`, and which planted mistake would you add to `check`? (Answer: `Config` needs a field for the eps, which every `RMSNorm` receives. Plant a model with the wrong eps. With norms of large vectors the eps changes almost nothing, so first make the vectors small, or the test cannot fail.)

## Check yourself

<details>
<summary>The model writes good sentences. Why is that not enough?</summary>

Many mistakes, such as a wrong theta, damage only long distances. The text stays fluent and the scores fall a little. Only a comparison of numbers finds them.
</details>

<details>
<summary>Your loader and your export pass a round trip. What has that shown?</summary>

That they are each other's inverse. The same wrong idea in both would also pass. Compare with an implementation that somebody else wrote.
</details>

<details>
<summary>A tied release has no <code>lm_head.weight</code>. What should a loader do?</summary>

Read `tie_word_embeddings`. If it is true, use the embedding table as the head. If it is false, stop: a tensor is missing.
</details>

<details>
<summary>Why do we compare in fp32 when the weights are bf16?</summary>

The conversion to fp32 is exact, so both sides have identical weights and the remaining differences are tiny. In bf16 every step is rounded, and the rounding hides small bugs.
</details>

## Summary

- Read the config first. Count the weights and compare with the size of the file, not with the model card.
- A safetensors file is a length, a JSON header and the raw numbers.
- Same shape does not mean same meaning. RoPE pairs, theta, eps and tying all fail in silence.
- Refuse config keys that you do not know, and never hide missing names with `strict=False`.
- Climb the ladder (embedding, blocks, scores, tokens) against code you did not write, and stop at the first rung that fails. Plant a bug to prove that the test can fail.

**Next: [6.28 What Changed Since GPT-2: Six Models on One Drawing](28-what-changed-since-gpt-2.md).** SmolLM2 was built like our own model. Many others are not. Next: six models on one drawing, and how to see in their files what is different.

## Further reading

- [The safetensors format](https://github.com/huggingface/safetensors). The section "Format" is one page, with the reasons for its limits.
- [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M): config, files and model card.
- Ben Allal and others, [*SmolLM2: When Smol Goes Big*](https://arxiv.org/abs/2502.02737) (2025). How the family was trained, and on which data.
