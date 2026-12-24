# 6.38 Diffusion Language Models

Every new token costs one pass through all the weights. Speculative decoding (lesson [6.31](../intermediate/31-speculative-decoding.md)) let one pass confirm several tokens, but the text was still written from left to right. What if a pass could work on a whole block of blanks?

A **diffusion language model** does that. It starts from a block with nothing in it, guesses every word, and repairs the block over a few passes. The transformer hardly changes for that. What goes wrong is that words guessed together need not fit together.

By the end you will be able to:

- turn a causal transformer into one that fills blanks, and work out its training loss by hand
- show with numbers why words that are guessed together clash
- draw the mask of block diffusion, and say which part of the text can be cached
- estimate the gain in speed from two numbers
- decide when such a model is a sensible choice, and what to test first

**You need:** the block ([lesson 6.8](../beginner/08-transformer-block.md)), the KV cache ([lesson 6.12](../beginner/12-kv-cache.md)), learning by filling gaps ([lesson 6.23](../intermediate/23-encoders.md)) and speculative decoding ([lesson 6.31](../intermediate/31-speculative-decoding.md)). **Time:** about 2 hours.

The code is [`code/diffusion_text_lab.py`](../code/diffusion_text_lab.py). It needs only NumPy. Outside facts come from the linked papers and model pages, read on 25 December 2026.

## 1. The same block, without the mask

You do not need a new network. Take the transformer of lesson 6.8 and change two things:

1. **The mask.** No causal mask inside the text. Every token may look at every other, to the left and to the right.
2. **The target.** Not the next token, but every token that is covered.

![The same transformer twice. Left, with a causal mask it predicts one next token. Right, without the mask it fills all covered tokens at once](../images/causal-or-canvas.svg)

The boxes are equal; the grid and the output are what changed.

Read both sides from the bottom up. On the left, four words go in, and each row of the grid may look only at itself and at earlier words. The last position gives one new token, "by". On the right, two of the four words are covered with `[MASK]`. The grid is full, so the blank after "Lily" can also use "the" on its right. Both blanks get their word in the same pass.

[LLaDA](https://arxiv.org/abs/2502.09992) (February 2025) says it in the same words: a transformer that "does not use a causal mask". Attention, feed-forward part, norms and residual path are the ones you know.

The name comes from image models. There, a network learns to remove noise from a picture, and then starts from pure noise ([lesson 5.38](../../05-deep-learning-vision-rl/advanced/38-diffusion.md)). Here the noise is a covered or a wrong word.

## 2. Training: cover and restore

A diffusion language model is trained to repair a text in which some tokens were covered. One training step:

1. Pick a share $t$ between 0 and 1 at random.
2. Cover each token with chance $t$: replace it by `[MASK]`.
3. Run the model once, and predict the covered tokens.

The loss looks only at the covered places. With $T$ tokens in the text:

$$
L = -\frac{1}{t\,T} \sum_{\text{covered}} \log p(\text{right word})
$$

**By hand.** The text has 8 tokens: "Lily found the key by the red door". We draw $t = 0.5$, and 4 tokens are covered. The model gives the right words the chances 0.5, 0.25, 0.5 and 0.125.

- The surprises $-\ln p$ are 0.693, 1.386, 0.693 and 2.079. Together: 4.852.
- Divide by $0.5 \times 8 = 4$. The loss is 1.213.

Why divide by $t\,T$? It is the number of tokens we *expect* to cover. Without it, heavily covered texts would dominate, because they ask more questions.

In code, for a batch `ids` of shape `[B, T]`:

```python
share = 1 - torch.rand(B, 1)                       # one per text, above 0
covered = torch.rand(ids.shape) < share
inputs = ids.masked_fill(covered, mask_id)
logits = model(inputs)                             # no causal mask, and no shift by one
surprise = F.cross_entropy(logits.flatten(0, 1), ids.flatten(), reduction="none").view_as(ids)
loss = (surprise * covered / share).sum() / ids.numel()
```

**Is this not just BERT?** Nearly. But BERT ([lesson 6.23](../intermediate/23-encoders.md)) always chose 15% of the tokens. A model that *writes* starts with everything covered and ends with one blank left, so it must handle every share in between. That is why $t$ is drawn anew for each text.

## 3. Writing: guess all, keep the surest

**Writing** starts with blanks only. The model guesses all of them at once, keeps the surest guesses, covers the rest again, and repeats. [LLaDA](https://arxiv.org/abs/2502.09992) trained a model of 8 billion parameters like this from scratch. *You* choose the number of passes. With as many passes as tokens, nothing is gained over writing from left to right.

### Why not keep all guesses in the first pass?

Say two blanks follow "I live in", and the truth is "New York" with chance 0.6 and "San Francisco" with 0.4. Each blank gets its own list:

| | First blank | Second blank |
|---|---|---|
| 0.6 | New | York |
| 0.4 | San | Francisco |

Both lists are perfect. Now draw one word from each, in the same pass. The halves do not match when we get "New Francisco" or "San York":

$$
0.6 \times 0.4 + 0.4 \times 0.6 = 48\%
$$

Fill one blank, look again, then fill the other, and they always match. After "New", the second list is York 1.0.

This is the "New Francisco" problem of lesson 6.31, section 6, where two heads guessed side by side. The cause is the same. One pass gives a separate list for each place. It does not say which words belong *together*. More training cannot repair that, because the lists are already right.

**More tokens per pass means more clashes. More passes means less speed.**

### Being sure is not enough

Does "keep the surest" solve this? Make the sentence longer:

> I live in ▢ ▢, and moved ▢ ▢.

The second pair is "last spring" or "this week", with chance 0.5 each, independent of the first. All words are drawn by their chances.

- **One pass over all four blanks.** The first pair matches in $0.6^2 + 0.4^2 = 52\%$ of cases, the second in $0.5^2 + 0.5^2 = 50\%$. Both are right in $0.52 \times 0.5 = 26\%$.
- **Two passes, two blanks each, surest first.** Which blanks are the surest? Both blanks of the first pair, because their best word has 0.6 and the others only 0.5. So "New" and "York" are drawn together, and "last" and "spring" are drawn together in the second pass. Still 26%. The second pass bought *nothing*.
- **Four passes, one blank each.** After the first word of a pair, its partner is certain, so it comes next. Always right: 100%.

And if the two passes were split differently? Take the first blank of *each* pair, then the two partners. The two first words do not depend on each other, so drawing them together does no harm. That is 100% in two passes.

So the number of passes is not what counts. What counts is whether words that depend on each other are drawn in the same pass. **Being sure of each word is not being sure of the pair.** That is the central weakness of the method. A real model does not know which words depend on each other, and neighbours often do.

**What if we always take the likeliest word?** The sampler printed in the LLaDA paper does. In our example it writes "New York" each time, without a clash. But "San Francisco" is then never written, and clashes can still happen. Let the truth be "New York" 0.4, "San Francisco" 0.3 and "San Diego" 0.3. The first blank is San with 0.6. The second is York with 0.4, against 0.3 and 0.3. In one pass the likeliest words are "San" and "York", and *every* text is wrong.

## 4. Blocks, so that the cache works again

There is a second bill. In lesson 6.12 we proved that a causal model may store its keys and values, because a later token cannot change them. Without the causal mask, that proof is gone: each word that is filled in changes the states of all others. So LLaDA has no KV cache, and every pass reads the prompt and the whole answer again. It also starts with a fixed number of blanks.

The repair is **block diffusion** ([Arriola and others](https://arxiv.org/abs/2503.09573), March 2025). Newer models write one block of blanks at a time, from left to right. Inside the present block, attention looks both ways. Between blocks it only looks back. Finished blocks go into a KV cache, and the text can have any length.

![Finished text sits in a cache. The present block is repaired in several passes, in both directions inside the block. When it is settled it is read once and joins the cache, and the next block starts](../images/block-diffusion.svg)

Inside the block there is no left and right; between blocks there is.

Start at the cache. It holds the prompt and all finished blocks. The passes over the present block *read* it and do not write to it. The first pass sees only noise, later ones see more and more settled words. When the block is done, the model reads it once more, now as clean text, and stores its keys and values. This extra pass is needed: the keys of the earlier passes were made while some words were still wrong. Then the next block starts with noise again.

**The mask by hand.** Take 2 prompt tokens and 2 blocks of 2. A row may look at the columns with a 1. The prompt is read from left to right, as usual:

| | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| 1, prompt | 1 | | | | | |
| 2, prompt | 1 | 1 | | | | |
| 3, block 1 | 1 | 1 | 1 | 1 | | |
| 4, block 1 | 1 | 1 | 1 | 1 | | |
| 5, block 2 | 1 | 1 | 1 | 1 | 1 | 1 |
| 6, block 2 | 1 | 1 | 1 | 1 | 1 | 1 |

It is the causal triangle with full squares along the diagonal. No row of block 1 has a 1 under columns 5 and 6. So whatever happens in block 2, block 1 does not change, and the proof of lesson 6.12 holds again, for whole blocks.

```python
mask = np.tril(np.ones((total, total), dtype=bool))            # causal
for start in range(prompt, total, block):
    mask[start:start + block, start:start + block] = True      # both directions inside a block
```

The block size sets the compromise. A block of 1 is ordinary writing from left to right. A block as long as the answer is LLaDA. In between, the cache works, and there are still many blanks to fill at once.

## 5. A present model: DiffusionGemma

[DiffusionGemma](https://arxiv.org/abs/2608.00146) (July 2026) was not trained from scratch. It was made from a finished left-to-right model, Gemma 4 26B A4B, by further training. The same weights now play two roles:

- **Reader.** A causal pass reads the prompt and each finished block, and writes the cache. For finished text it therefore uses the plain triangle, also inside a block. This is the arrow "read once, left to right" in the picture. The full squares of our table apply only while a block is being repaired.
- **Repairer.** A pass in both directions over a **canvas** of 256 tokens. It also reads the cache, but does not change it.

Four details differ from LLaDA:

1. **It starts from *random* tokens in place of masks.** With masks, a word that was kept is settled. Here nothing marks a word as open or finished, so a word can still change until its block is done.
2. **It sees its own last guess.** The chances from the previous pass come back as an extra input. This is **self-conditioning**. So a guess that was not kept still helps.
3. **It keeps the words with the lowest uncertainty.** The measure is the entropy of the list at each place (course 2): 0 when one word has all the chance. Places are accepted in that order until their entropies have used up a budget of 0.1. The others get new random words.
4. **It stops early.** When the average entropy is below 0.005 and the likeliest text is the same as one pass before, the block is done. The limit is 48 passes.

Test detail 3 on "New York", leaving out the temperature. With 0.6 and 0.4 the entropy is $-0.6 \ln 0.6 - 0.4 \ln 0.4 = 0.673$. The surest place is always accepted, but it uses up the budget. So the first word is drawn alone, and in the next pass its partner is certain. With a budget for the *sum* of uncertainty, this clash cannot happen. Two words that are each nearly certain can still clash, but rarely.

### How much faster?

You need two numbers.

- **Tokens per pass.** The report gives about 20 tokens per pass, on average over its tests. A canvas of 256 is then done in about $256 / 20 \approx 13$ passes.
- **What a pass costs.** A pass over 256 tokens takes 3.2 times as long on the GPU as a pass for one token. It is not 256 times, because the weights are read once for all of them (lesson [6.29](../intermediate/29-quantised-inference.md)). It is not 1 either. One reason is the experts: one token wakes 8 of them per layer, while a canvas wakes about 84 different ones, and all of those must be read.

$$
\text{gain} = \frac{\text{tokens per pass}}{\text{cost of a pass}} = \frac{20}{3.2} \approx 6
$$

So expect a gain of about 6 over plain decoding. Below 3.2 tokens per pass, the method would lose.

For one user on one H100 the report states 1,479 tokens per second, against 303 for the starting model with multi-token prediction. That is a factor of 4.9. Against plain decoding the report gets 7.1. That sum uses the full clock instead of GPU time alone, and a slightly lower speed of 1,456. **Always ask what the fast model was compared with.**

## 6. One model, three ways to write

The mask is an input, not a weight. So one set of weights can be trained to work with both masks.

[Nemotron-Labs-Diffusion](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B) does this. Its page describes three modes of the same model:

| Mode | Mask | What a pass gives |
|---|---|---|
| Left to right | causal | one token |
| Diffusion | full inside the block | several tokens, with the risk of clashes |
| Self-speculation | first full, then causal | a run of proposed tokens, then a check |

The third mode joins this lesson with 6.31. Diffusion proposes a run of tokens, and the left-to-right mode checks them in one pass, with a shared cache. A clash such as "New Francisco" is no longer an error in the text. The check rejects "Francisco" after "New", and you only lose time. With the accept rule of lesson 6.31, the text follows the left-to-right mode. The price is the checking pass.

In the page's code, the modes are three methods: `ar_generate`, `generate` and `linear_spec_generate`. The model runs with `trust_remote_code=True`, which executes Python from the repository, so read that code first.

DiffusionGemma can also still write from left to right.

**A forgotten word.** Say the block holds "Lily found key by the red door" and "the" is missing. In a block of fixed places, the only way to make room is to rewrite everything after it, one place further.

LLaDA2.2 ([model page](https://huggingface.co/inclusionAI/LLaDA2.2-mini), September 2026) adds two special tokens for that. If the model puts `DELETE` at a place, the token there disappears and the rest moves left. `INSERT` opens a new blank, which a later pass fills (the code on that page calls it `split`). They are instructions and never appear in the final text. The block itself keeps its length: it is filled up with blanks, or cut at the end.

## 7. When is it worth it?

The DiffusionGemma report shows the price openly. "Same weights, left to right" is DiffusionGemma with the causal mask:

| Test | Diffusion | Same weights, left to right | Starting model |
|---|---|---|---|
| AIME 2026 (maths) | 69.1 | 84.2 | 88.3 |
| LiveCodeBench (code) | 69.1 | 71.4 | 77.1 |
| Tokens per second, one user | 1,479 | 204 | 303, with its draft |

Read the first row from right to left. The further training cost 4.1 points. Writing in blocks cost another 15.1. On the code test the split is the other way round: 5.7 and 2.3. So the loss depends on the task, and an average over many tests would hide that.

**Many users.** From around 32 users at once, the left-to-right model has the higher total throughput. The reason stands in lesson 6.31, section 11. With many users, one read of the weights already serves many tokens. Then it costs real time to compute the same 256 places again and again.

So keep the difference in mind. Speculative decoding gives you the *same* model, faster. A diffusion model is *another* model, and needs its own quality test.

Try one when a single user is waiting and speed matters more than the last points of quality. Stay with left to right on a busy server, and for long reasoning where one wrong step spoils the answer. If you need the text of a certain model, only faster, use speculative decoding.

What would change your mind? A test on *your* task where the scores are equal within the range of chance ([lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)), and a speed measured at *your* number of users.

## 8. The lab

The script has no network. It uses the small truth of section 3, so you can check each result by hand.

`fill` is the writing loop. `chances` gives it the list for each blank:

```python
for i in range(passes):
    n = SLOTS // passes + (i < SLOTS % passes)
    options = chances(known)                                   # one pass: every slot, from the same state
    blank = [slot for slot in APART if known[slot] is None]
    chosen = blank[:n] if order == "apart" else surest({slot: options[slot] for slot in blank}, n)
    for slot in chosen:
        known[slot] = draw(options[slot], rng)
```

The important line is `options = chances(known)`. It stands *outside* the inner loop. All words of one pass are drawn from lists that were made before any of them was known. That is the whole problem in one line. `draw` picks a word by its chance and does not take the largest.

> Run it yourself: `python code/diffusion_text_lab.py check`. It compares the code with the hand sums of sections 2 to 4.

> Run it yourself: `python code/diffusion_text_lab.py lab`. It prints one row per number of passes.

**What is compared.** The number of passes, 1 to 4, and two orders: `surest` keeps the surest blanks first, `apart` takes one blank from each pair before the partners. Both run on the same truth, with 20,000 texts each. The score is the share of texts in which both pairs exist.

**How to read it.**

- Start with one pass. Both orders must agree there, up to chance, because they fill the same four blanks. If they do not, the code is wrong.
- Compare 1 and 2 passes for `surest`. More passes should help only when they split the pairs.
- Compare both orders at 2 passes. If `apart` were no better than `surest`, the code would be wrong.
- At 3 passes, `surest` fills two blanks first and then one at a time. Predict the share before you look. (Only the first pair is drawn together, so 52%.)

The lab gives the model perfect lists and a truth with two neat pairs. It shows the clash and nothing else.

## 9. Where it breaks

**1. Clashes.** Words that depend on each other are drawn in one pass. Raise the number of passes and see whether such errors become rarer.

**2. Fixed length.** A block has a fixed number of places. A short answer still pays for a block, and a forgotten word has no room, unless the model has tokens such as `INSERT`.

**3. Many users.** The gain shrinks as the batch grows, and then turns around. Measure at your real load.

**4. Tools that compare token by token.** The text of one seed is not the text of another method, or of another number of passes. A test that expects equal tokens, like the greedy test in lesson 6.31, will fail without any bug. Compare scores over many texts.

**5. The chance of a text.** A causal model gives the log-probability of a whole text in one pass, and lesson [6.20](../intermediate/20-evaluating-base-models.md) uses it to score answers. Here the chance of a whole text is not a simple product, so that scoring needs another method.

## Exercises

**1. By hand.** Two blanks take a name of two words. The truth has two names, with chances 0.7 and 0.3, that share no word. How often does one pass clash? (Answer: $2 \times 0.7 \times 0.3 = 42\%$.)

**2. Speed.** A block of 64 tokens is done in 8 passes, and a pass takes 2 times as long as a pass for one token. What is the gain? (Answer: $64 / 8 / 2 = 4$.)

**3. The mask.** Draw `block_mask(2, 2, 2)` by hand. Which entries differ from the causal mask? (Answer: the table of section 4. Two entries differ: row 3 sees column 4, and row 5 sees column 6.)

**4. The cache.** Why may the finished blocks be cached, but not the present one? (Answer: they no longer change. In the present block every pass changes tokens, so its keys and values change too.)

**5. Harder.** Add a third pair that depends on the first: after "New York" it is "yellow cabs" or "tall towers", after "San Francisco" it is "steep hills" or "cable cars". Find an order that needs only 3 passes and is always right. (Answer: first the first word of pairs 1 and 2. Then the second words of both, and with them the first word of pair 3, which needs only to know the city. Then the last word. You must also change `chances`, so that pair 3 looks at pair 1.)

## Check yourself

<details>
<summary>What do you change in a causal transformer to get a diffusion language model?</summary>

The mask and the target. Attention looks both ways, and the loss asks for the covered tokens instead of the next one. The blocks stay as they are, but the weights must be trained for the new task.
</details>

<details>
<summary>The model's list for each blank is perfect. Why can the text still be wrong?</summary>

Each list is right for its own place. Words drawn in the same pass do not know of each other, so two words that never occur together can both be picked.
</details>

<details>
<summary>A vendor says its diffusion model is 5 times faster. What do you ask?</summary>

Compared with what: plain decoding, or decoding with a draft? For how many users at once? And what are the scores of both models on the same tests, and on yours?
</details>

## Summary

- A diffusion language model is a transformer without the causal mask. It is trained to restore covered tokens, for every share from few to all.
- It writes by guessing all blanks, keeping some, and repeating. Words drawn in one pass can clash, even if each list is perfect.
- What helps is not more passes as such, but keeping words that depend on each other out of the same pass.
- Block diffusion writes blocks from left to right. Finished blocks are cached, and the text can have any length.
- The gain is tokens per pass divided by the cost of a pass. It is largest for one user, and gone on a busy server.
- It is another model, not the same text faster. Test its quality on your task before you look at its speed.

**Next: [6.39 Open Models Side by Side](39-open-models-side-by-side.md).** You have now met every kind of part that present models are made of. Next: whole models on one drawing, and how to place the one that comes out next week.

## Further reading

- Nie and others, [*Large Language Diffusion Models*](https://arxiv.org/abs/2502.09992) (2025). Section 2 is short, and Algorithms 1 to 5 show training and sampling.
- Arriola and others, [*Block Diffusion*](https://arxiv.org/abs/2503.09573) (2025). Section 3 for blocks and the cache.
- [*DiffusionGemma Technical Report*](https://arxiv.org/abs/2608.00146) (2026). Section 3 for the architecture, and Table 3 for speed and quality next to each other.
