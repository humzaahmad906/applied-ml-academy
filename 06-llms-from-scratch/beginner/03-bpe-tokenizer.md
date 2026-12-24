# 6.3 A Byte-Level BPE Tokenizer

In lesson 6.2 a token was one byte. That works, but it is wasteful. "Once upon a time" is 16 bytes, so a byte model makes 16 predictions to write four very common words, and in a context of 256 tokens it can hold only 256 characters of story. The other obvious choice, one token per word, fails the first time a child in a story is called "Zorblax", or someone types an emoji.

A **tokenizer** sits between the two. It learns pieces of text that are as long as the data allows, and falls back to single bytes when it must. The method that nearly every large language model uses is **byte-pair encoding**, or BPE. We build it from scratch, train it on TinyStories, and save the tokenizer that every later lesson uses.

By the end you will be able to:

- train BPE by hand on a small example and in code on 100 MB of text
- explain why text is cut into chunks first, and special tokens before that
- measure a tokenizer, and price its vocabulary in parameters
- spot the failures that come from the tokenizer, not the model

**You need:** lesson 6.2, Python dictionaries and `Counter` (lesson 1.5). **Time:** about 3 hours with the lab.

The code is in [`code/tokenizer_lab.py`](../code/tokenizer_lab.py). It needs one package, `regex`.

## 1. The problem

Two simple tokenizers, and why each one fails:

| | Bytes | Whole words |
|---|---|---|
| Vocabulary | 256 | every word in the training text, and more |
| "Once upon a time" | 16 tokens | 4 tokens |
| "Zorblax waved 🙂" | 18 tokens, all known | "Zorblax" and "🙂" are unknown |
| Problem | sequences are long | anything new becomes one `<unk>` token |

Long sequences fit less story in the model's window, and attention (lesson 6.6) does work that grows with the square of the length. An unknown token is worse: if "Zorblax" and "Quimby" both become `<unk>`, the model can neither tell them apart nor write them back.

We want pieces that are long for common text, like " upon", and short for rare text, down to single bytes.

## 2. Bytes first: UTF-8

Computers store text as bytes using **UTF-8**. It gives each character one to four bytes:

| Character | UTF-8 bytes | Count |
|---|---|---|
| `a` | 97 | 1 |
| `é` | 195, 169 | 2 |
| `न` (Hindi) | 224, 164, 168 | 3 |
| `🙂` | 240, 159, 153, 130 | 4 |

If our smallest pieces are the 256 byte values, any text at all can be written with them. There is no unknown token, ever. That is the guarantee of a *byte-level* tokenizer.

The price is that one character can be split across tokens, and a model writing one token at a time can stop halfway through a character. Byte `195` alone is not valid UTF-8, so we decode with `errors="replace"`, which shows `�` instead of crashing. A program that streams text to a user must hold the leftover bytes until the character is complete.

## 3. BPE: merge the most common pair

BPE was a compression method before Sennrich, Haddow and Birch used it for rare words in translation (2016). GPT-2 then ran it on bytes. The loop:

1. Write the training text as bytes. The vocabulary is the 256 byte values.
2. Count every pair of neighbouring tokens.
3. Take the most common pair, give it a new id, and replace every copy of it with the new token. Write the pair down in a list of **merges**.
4. Repeat until the vocabulary has the size you want.

The output is a **vocabulary** (each id and its bytes) and the **ordered list of merges**.

### Work one out by hand

A tiny corpus of words, with how often each one appears:

| Word | Times | Letters |
|---|---|---|
| low | 5 | l o w |
| lower | 2 | l o w e r |
| newest | 6 | n e w e s t |
| widest | 3 | w i d e s t |

Counting letters times frequency, this corpus is $15 + 10 + 36 + 18 = 79$ tokens. Pairs never cross from one word into the next. Section 4 explains why.

**Count the pairs.** Each pair is counted once for each time its word appears. "es" is in newest (6) and widest (3), so it has 9. The top of the list:

| Pair | Count | From |
|---|---|---|
| e s | 9 | newest 6, widest 3 |
| s t | 9 | newest 6, widest 3 |
| w e | 8 | lower 2, newest 6 |
| l o | 7 | low 5, lower 2 |
| o w | 7 | low 5, lower 2 |

**Ties.** "es" and "st" both have 9. The choice barely matters for quality, but it must be *fixed*, or tests cannot check anything. Our rule: take the pair whose bytes sort later. "s" sorts after "e", so we merge **(s, t)**.

**Merge 1: (s, t) to "st".** newest is now `n e w e st`, widest is `w i d e st`. Each of the 9 copies saves one token: 79 becomes 70.

**Merge 2: (e, st) to "est".** It now has 9 too, and nothing else does. Down to 61.

**Merge 3: (o, w) to "ow".** "lo" and "ow" both have 7. "o" sorts after "l", so (o, w) wins. Down to 54.

**Merge 4: (l, ow) to "low".** 7 copies. Down to 47.

**Merge 5: (w, est) to "west".** Now three pairs have 6: (n, e), (e, w) and (w, est), all from newest. "w" sorts last. Down to **41**.

| After merge | low | lower | newest | widest | Tokens |
|---|---|---|---|---|---|
| none | l o w | l o w e r | n e w e s t | w i d e s t | 79 |
| 5 | low | low e r | n e west | w i d est | 41 |

Five new tokens cut 79 tokens to 41. It learned "low", a whole word, and "est", a real English ending, from counts alone. It also learned "west", which no person would cut out of "newest". BPE knows counts, not meaning.

## 4. Cut into chunks first

Run over raw text, BPE would count pairs across word edges and learn pieces like " of the" that glue two words together. The same word would then split differently depending on its neighbours. So first a regular expression cuts the text into **chunks**, and merges never cross a chunk edge. We use GPT-2's pattern, with the `regex` package because the standard `re` does not know `\p{L}`:

```python
PATTERN = regex.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
```

Read the alternatives from left to right:

- `'(?:[sdmt]|ll|ve|re)`: English endings such as 's, 't and 'll
- ` ?\p{L}+`: an optional space, then letters in any language (`\p{L}` means "a letter")
- ` ?\p{N}+`: an optional space, then digits
- ` ?[^\s\p{L}\p{N}]+`: an optional space, then punctuation or symbols
- `\s+(?!\S)` and `\s+`: runs of spaces and newlines

Apply it by hand to "Once upon a time, Lily's cat saw 12345 birds." You get: `Once`, ` upon`, ` a`, ` time`, `,`, ` Lily`, `'s`, ` cat`, ` saw`, ` 12345`, ` birds`, `.`

The space belongs to the word *after* it, so " cat" and "cat" become different tokens. That is why a prompt ending in a space can change what a model writes. And ` 12345` is one chunk, split later by whatever digit pairs were common (section 11).

## 5. Special tokens

Our stories are joined by a marker, `<|endoftext|>`. It must always be one token with one id, never `<`, `|`, `end`. Such **special tokens** are added to the vocabulary by hand, not learned. The order of steps matters:

1. **Cut the text at the special tokens first.** Then each story is chunked and counted alone. No merge can join the end of one story to the start of the next.
2. **When encoding, write each special token as its own id**, without running it through the regex or the merges.

```python
def split_special(text, special_tokens):
    if not special_tokens:
        return [text]
    names = sorted(special_tokens, key=len, reverse=True)
    return regex.split("(" + "|".join(regex.escape(n) for n in names) + ")", text)
```

The brackets make `regex.split` keep the markers. The longest name goes first, so that if one special token starts another, the longer wins.

There is a safety problem. If a *user* types `<|endoftext|>`, our `encode` makes it the real marker, and in a chat model that could fake the end of a message. `tiktoken`, OpenAI's tokenizer library, raises an error by default when text contains a special token. Fine for our stories; not for text from users (course 8).

## 6. Encoding new text

To encode, cut into chunks, write each chunk as bytes, and apply the merges **in the order they were learned**: always the earliest merge that fits, until none fits.

```python
def encode_chunk(chunk, rank):
    ids = list(chunk.encode("utf-8"))
    while len(ids) > 1:
        pair = min(zip(ids, ids[1:]), key=lambda p: rank.get(p, float("inf")))
        if pair not in rank:
            break
        ids = merge_ids(ids, pair, 256 + rank[pair])
    return ids
```

`rank` maps each merge to its place in the list. A pair never learned gets infinity. **Why the order?** Training built each token from tokens that existed before it: "low" came from "l" and "ow". The same order rebuilds the same tokens.

Encode "lowest", which was not in our training words. Its bytes are `l o w e s t`. Merge 1 gives `l o w e st`. Merge 2 gives `l o w est`. Merge 3 gives `l ow est`. Merge 4 gives `low est`. Merge 5 needs "w" next to "est", and there is none. Result: **low, est**. A word never seen in training costs two tokens and loses nothing.

Decoding is the easy direction. Look up each id's bytes, join them, and decode:

```python
def decode(ids, vocab):
    return b"".join(vocab[int(i)] for i in ids).decode("utf-8", errors="replace")
```

The chunks cover the text with no gaps, so `decode(encode(text)) == text` for any text. That is the **round trip**, and the lab checks it on the whole validation file.

## 7. Training fast (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The simple loop counts every pair again after each merge. For 3,839 merges over 100 MB, that is far too slow. Two ideas fix it.

**Count distinct chunks, not text.** " the" may appear millions of times, but it is stored once, with its count. All pair counts are counts within chunks, times the chunk's frequency.

**After a merge, update only what changed.** Keep a table of pair counts, and for each pair the set of chunks that contain it. When we merge $(A, B)$, only those chunks change. For each one, take away the counts of its old pairs and add the counts of its new pairs:

```python
for w in where.pop(best):
    old = words[w]
    new = merge_ids(old, best, new_id)
    if len(new) == len(old):               # a stale entry: the pair is gone already
        continue
    for pair in zip(old, old[1:]):
        pair_counts[pair] -= freqs[w]
    for pair in zip(new, new[1:]):
        pair_counts[pair] += freqs[w]
        where[pair].add(w)
    words[w] = new
```

A merge now costs work in proportion to the chunks that hold the pair, not the size of the text. The full function also deletes pairs whose count reaches zero. The `where` sets are never cleaned, so the code skips chunks where the merge changed nothing. The best pair is `max` with the key `(count, bytes of left, bytes of right)`: the tie rule in one line.

**Test the fast version against the slow one** (exercise 6). A slightly wrong count still gives a tokenizer that works, so only a comparison catches it.

`save` writes the bytes as hex, because bytes are not valid JSON. The ids follow one rule: 0 to 255 are bytes, then one id per merge, then the special tokens. With 4,096 tokens, `<|endoftext|>` is id 4,095.

## 8. Measuring a tokenizer

Two numbers tell you most of what you need.

**Compression** is bytes per token on held-out text. Higher means shorter sequences, and a byte tokenizer scores exactly 1. More merges always help it, so compare only equal vocabulary sizes. **Fertility** is tokens per word, which is easy to compare across languages.

### The vocabulary costs parameters

Each token needs one row in the embedding table of the model (lesson 6.4). Our model has width 256, so:

$$
4{,}096 \times 256 = 1{,}048{,}576 \text{ parameters}
$$

The GPT-2 style model in this course has 5,836,032 parameters in total, so the embedding is **18%** of it. GPT-2's own vocabulary has 50,257 tokens. At our width that would be 12,865,792 parameters, more than twice our whole model.

So vocabulary size is a trade-off:

| Bigger vocabulary | Smaller vocabulary |
|---|---|
| shorter sequences, more text in the window | more tokens for the same text |
| more parameters in the embedding (and the output, if it is not tied) | a cheaper embedding |
| rare tokens are seen less, so their rows learn less | each row gets many updates |

There is no formula for the best size. 4,096 suits a small model and simple stories; models for many languages use far more.

## 9. The tools people use at work

Our Python trainer is right but slow. Two libraries are used in practice:

| Library | Use it when |
|---|---|
| `tokenizers` (Hugging Face) | You want to train your own tokenizer quickly. It is written in Rust. |
| `tiktoken` (OpenAI) | You want to encode fast with an existing vocabulary, for example to count tokens for a GPT model. |

Training the same kind of tokenizer with `tokenizers`:

```python
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=4096, special_tokens=["<|endoftext|>"],
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
tok.train_from_iterator(stories, trainer=trainer)
```

`ByteLevel` uses GPT-2's pattern and shows each byte as a printable character, so a space appears as `Ġ`. `initial_alphabet` puts all 256 bytes in the vocabulary, even unseen ones. `stories` is a list of strings, so the marker is never inside the text. Its merges need not equal ours, because small details such as tie rules differ. A model is tied to the exact ids of its tokenizer, so switching means retraining.

To look inside a production tokenizer:

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
pieces = [enc.decode_single_token_bytes(t) for t in enc.encode("Lily saw 12345 birds")]
```

This shows the bytes of each token. `get_encoding` downloads the vocabulary on first use.

## 10. The lab

```bash
uv pip install regex
```

> Run it yourself: `python code/tokenizer_lab.py data/TinyStories-train.txt data/TinyStories-valid.txt`

It trains on the first 100 MB of the training file (change it with `--train-mb`), saves `data/tokenizer.json`, and reports on held-out text.

**How the test stays honest.** The tokenizer learns only from training text, and every number comes from text it never saw: the validation stories, Python source (the `argparse` module), and Article 1 of the Universal Declaration of Human Rights in English, Spanish, Russian and Hindi. Article 1 means the same in each, so the four compare fairly.

**What to look at, and how to read it.**

- **The first merges** should be common letter pairs, often with a space in front. If you see `<|`, the special token was not cut out first.
- **The longest tokens** are the commonest words of the stories.
- **The round trip** must say "exact". If not, look for a special token handled twice or a pattern that drops characters.
- **Validation compression.** This is the main score. Compare it with a byte tokenizer, which scores 1. Train again with `--vocab-size 1024 --out data/tok1024.json`, and with 8192. If the gain per step shrinks, that is the trade-off of section 8.
- **Code.** Python has different words and lots of spaces. If its compression is well below the stories', the tokenizer has specialised, as it should.
- **The four languages.** With no merges the cost is bytes: Article 1 is 170 bytes in English, 173 in Spanish, 293 in Russian and 499 in Hindi. Our training text holds almost no Russian or Hindi, so check how close those come to one token per byte. Then compare tokens per word across the four.
- **Tokens used.** Of the 4,096 tokens, how many appear at all in the validation stories? Any that never appear are candidates for the problem in section 11.

## 11. Where it breaks

**Glitch tokens.** A token that is in the vocabulary but rare in the model's training data gets an embedding that is barely trained. Feed it to the model and it can behave very strangely. The famous case is " SolidGoldMagikarp" in the GPT-2 and GPT-3 vocabulary ([Rumbelow and Watkins, 2023](https://www.lesswrong.com/posts/aPeJE8bSo6rAFoLqg/solidgoldmagikarp-plus-prompt-generation)). It happens when the tokenizer is trained on different text from the model. [Land and Bartolo (2024)](https://arxiv.org/abs/2405.05417) found such under-trained tokens in many open models, using the tokenizer and the model's weights. The lesson: train the tokenizer on text like the model's training text, and check for tokens that never occur.

**Numbers are split unevenly.** With our pattern, ` 12345` is one chunk, and BPE splits it however the training counts say. "1234" might be one token and "1235" two. The model then sees numbers with no regular digit positions, which makes arithmetic hard to learn. Production tokenizers fix this in the chunk pattern. Llama 3's pattern uses `\p{N}{1,3}`, so numbers are cut into groups of at most three digits ([source](https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py), checked 23 December 2026). Qwen2.5's tokenizer uses `\p{N}`, one digit per chunk ([tokenizer.json](https://huggingface.co/Qwen/Qwen2.5-0.5B/blob/main/tokenizer.json), checked 23 December 2026).

**Languages pay different prices.** A tokenizer trained mostly on English gives English long tokens and other scripts short ones. The same meaning then costs more tokens, so it costs more money, fills more of the window, and gives the model fewer tokens of text per prediction. [Petrov and others (2023)](https://arxiv.org/abs/2305.15425) measured gaps of up to 15 times between languages for the same text. The fix is in the tokenizer's training data, not in the model.

**The tokenizer is frozen.** Once a model is trained, its embedding rows and output scores are tied to these exact ids. You cannot add a better tokenizer later without training at least those layers again, and usually much more. Two models with different tokenizers cannot share a draft model for speculative decoding (lesson 6.31) without extra work. So choose the tokenizer as carefully as the model.

## 12. Other ways to cut, and models that do not cut (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Byte-level BPE is the common choice for large models. You will meet two others.

**WordPiece** is the tokenizer of BERT ([lesson 6.23](../intermediate/23-encoders.md)). It merges pairs too, but it does not take the most common one. Google never published its training code. The [usual description](https://huggingface.co/learn/llm-course/chapter6/6) is this score:

$$
\text{score}(a, b) = \frac{\text{count}(ab)}{\text{count}(a) \times \text{count}(b)}
$$

Pieces inside a word are marked with `##`, so "low" starts as `l ##o ##w`. Take the corpus of section 3. The pair (##s, ##t) scores $9 / (9 \times 9) = 0.111$. The pair (w, ##i), from "widest", scores $3 / (3 \times 3) = 0.333$, because in this corpus a "w" at the start of a word is always followed by "i". So WordPiece merges a pair seen 3 times before one seen 9 times. It asks which letters *belong* together, not which are common.

To encode, it takes the longest piece in the vocabulary that fits the start of the word, then goes on with the rest. With `low` and `##est`, "lowest" becomes `low ##est`. If the rest cannot be covered, the *whole word* becomes `[UNK]`.

**Unigram** ([Kudo, 2018](https://arxiv.org/abs/1804.10959)) works from the other end. It starts with far too many pieces, gives each a probability, and again and again deletes those that the text misses least. A word is cut in the most likely way. Say `low` has 0.05, `est` 0.04, `lo` 0.02 and `west` 0.01. Then "lowest" as `low est` has $0.05 \times 0.04 = 0.002$, and as `lo west` only $0.0002$. The first cut wins.

**SentencePiece** is not a third method. It is [a library](https://arxiv.org/abs/1808.06226) with both BPE and Unigram. It reads raw text, without cutting it into words first, and writes a space as `▁`. That helps with languages that put no spaces between words.

### No tokenizer at all

Why not feed bytes to the model and avoid all the trouble of section 11? [ByT5](https://arxiv.org/abs/2105.13626) did, and coped better with spelling mistakes. The price is length. At 4 bytes per token, the sequence is 4 times longer, and attention has 16 times as many pairs.

The way out is two sizes of model. A small one reads every byte and joins neighbours into **patches**. The large one runs once per patch. With 1,000 bytes and patches of 4 bytes on average, it takes 250 steps, as many as with tokens. Where should a patch end?

- After a fixed number of bytes ([MEGABYTE](https://arxiv.org/abs/2305.07185)).
- Where the next byte is hard to guess, so that easy text gets long patches ([Byte Latent Transformer](https://arxiv.org/abs/2412.09871)).
- Where the model itself learns to cut ([H-Net](https://arxiv.org/abs/2507.07955)).

![Twelve bytes go into a small model that joins them into three patches. A large model runs once for each patch, and a second small model turns its result back into bytes.](../images/byte-patches.svg)

Look at how often each model runs: the small ones once per byte, the large one once per patch. In the picture the 12 bytes of `The red door` become 3 patches of 4 bytes. The expensive model runs 3 times and not 12. The two small models are cheap, so they may touch every byte.

You need not start from zero. [Bolmo](https://arxiv.org/abs/2512.15586) (December 2025) turned a finished token model into a byte model, with less than 1% of a typical pretraining budget. Its authors report scores that match token models on standard tests, and better ones on tasks about single characters.

Consider such a model for noisy text, or for languages your tokenizer cuts badly. For most projects tokens are still the practical choice, because training and serving tools expect them.

## Exercises

**1. By hand.** Train BPE on the corpus `aaab` x 4 and `ab` x 2, with the tie rule from section 3. What are the first two merges, and how many tokens are left? (Answer: "aa" appears twice in each `aaab`, so it has 8, and "ab" has 4 + 2 = 6. Merge (a, a). Now `aaab` is `aa a b`, with pairs (aa, a) 4 and (a, b) 4 + 2 = 6. Merge (a, b). The corpus goes from 20 tokens to 16 and then to 10.)

**2. Encode by hand.** With the five merges of section 3, encode "slow" and "west". (Answer: "slow" is `s l o w`. Merge 3 gives `s l ow`, merge 4 gives `s low`. "west" is `w e s t`, then `w e st`, then `w est`, then `west`, one token.)

**3. Count bytes.** How many tokens does a byte tokenizer give for "café 🙂"? (Answer: c, a, f are 1 each, é is 2, the space is 1, the emoji is 4, so 10.)

**4. Fix the numbers.** Change `PATTERN` to cut digits one per chunk. Retrain, check the round trip, and explain the change in validation compression.

**5. The trap of special tokens.** Write a test that encodes a user message containing `<|endoftext|>` and shows that it becomes the real marker. Then add an `allowed_special` argument, like `tiktoken`'s, that raises an error unless the caller allows it.

**6. Harder: check the fast trainer (optional, section 7).** Write a slow trainer that recounts every pair after each merge. Train both on 1 MB of stories with 300 merges and assert the merge lists are equal. Then delete the `continue` line. Does the test fail? (Answer: no. For an unchanged chunk the subtraction and addition cancel, so that line only saves work.)

## Check yourself

<details>
<summary>Why can a byte-level BPE tokenizer never meet an unknown token?</summary>

The 256 byte values are always in the vocabulary, and any text is a sequence of bytes. In the worst case each byte is its own token.
</details>

<details>
<summary>Why must encoding apply the merges in the order they were learned?</summary>

Each token was built from tokens that existed at that moment. Another order can build different pieces, which the model never saw in training.
</details>

<details>
<summary>Why cut the text into chunks before merging?</summary>

So that merges never cross word or punctuation edges. Otherwise the vocabulary fills with pieces like "e d" across two words, and a word is split differently depending on what is next to it.
</details>

## Summary

- A byte-level tokenizer starts from the 256 byte values, so any text can be encoded and nothing is unknown.
- BPE learns merges by joining the most common pair again and again, with a fixed rule for ties. Encoding applies the merges in the same order.
- Text is cut into chunks by a pattern first, and special tokens are cut out before that, so merges never cross words or stories.
- Compression and fertility measure a tokenizer. A bigger vocabulary means shorter sequences but a bigger embedding: 1,048,576 parameters, 18% of our model.
- Glitch tokens, uneven numbers and expensive languages all come from the tokenizer, and the tokenizer is frozen once the model is trained.
- (Optional, section 12.) WordPiece merges letters that belong together, Unigram deletes pieces it can miss, and byte models group bytes into patches inside the network.

**Next: [6.4 From Counts to a Trained Model](04-neural-next-token.md).** We replace the count table with numbers that are learned by gradient descent, and see that it lands on the same answer before it can do better.

## Further reading

- Sennrich, Haddow and Birch, [*Neural Machine Translation of Rare Words with Subword Units*](https://arxiv.org/abs/1508.07909) (2016). BPE for language.
- Karpathy, [minbpe](https://github.com/karpathy/minbpe). A short, clean BPE in Python, close to ours.
- [tiktoken](https://github.com/openai/tiktoken). The file `tiktoken_ext/openai_public.py` holds the chunk patterns of the GPT tokenizers.
- [Hugging Face `tokenizers` trainers](https://huggingface.co/docs/tokenizers/api/trainers). The options of `BpeTrainer`.
