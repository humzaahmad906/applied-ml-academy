# 6.13 Project 1: A Story Model from Scratch

You have written every part of a language model by hand: a tokenizer, a baseline, attention, a block, a training loop, a sampler and a cache. Each one passed its own small test. That does not mean they work together. A tokenizer can train on the wrong file, a loop can leak validation text, and a model can look fine while it is worse than a table of counts.

In this project you join the parts into one pipeline and train a GPT-2-style model on TinyStories. Then you test it against a pass mark that you fix before the first run: **every one of three seeds must beat the bigram model on the same validation tokens.**

**You need:** lessons [6.2](02-bigram-model.md) to [6.12](12-kv-cache.md). **Time:** about a day, or two on a laptop without a GPU. Most of it is waiting for training and reading samples.

The code is in [`code/project_story_model/story_model.py`](../code/project_story_model/story_model.py). **It has not been run yet**, so this lesson shows no scores. You will fill them in.

## 1. The task

**In:** the two TinyStories text files, `TinyStories-train.txt` and `TinyStories-valid.txt`, from `roneneldan/TinyStories` on Hugging Face. The licence is CDLA-Sharing-1.0. The training file is about 1.9 GB. Lesson 6.2 downloaded it into `data/`, which git ignores.

**Out:** a model that continues a story, and a test of whether it learned more than token pairs.

The script imports only functions from earlier lessons:

| Function | From | Job here |
|---|---|---|
| `train_bpe`, `encode`, `decode`, `save`, `load` | [6.3](03-bpe-tokenizer.md) | text to ids and back |
| `bigram_perplexity` | [6.2](02-bigram-model.md) | the baseline to beat |
| `Config`, `TinyLM`, `count_params` | [6.8](08-transformer-block.md) | the model and its size on paper |
| `train` | [6.10](10-training-loop.md) | the training loop |
| `generate`, `kv_bytes_per_token` | [6.12](12-kv-cache.md) | samples, with and without the cache |

The model is the "GPT-2 style" model of the course: 6 layers, width 256, 8 heads, context 256, LayerNorm, learned positions, a GELU feed-forward of 1,024, tied embeddings. It has **5,836,032** parameters.

## 2. Fix the settings and the pass mark first

Every number below is a choice made before any result. They sit at the top of the script.

| Setting | Value | Why |
|---|---|---|
| Vocabulary | 4,096, one special token `<|endoftext|>` | the course tokenizer |
| Text for learning merges | first 5,000,000 characters of the training file | enough for 4,096 merges, quick in plain Python |
| Steps, batch, context | 2,000, 32, 256 | the token budget below |
| Learning rate | 1e-3 peak, warm-up 100, cosine | the schedule worked by hand in 6.10 |
| Held-out training tokens | 500,000 | only to choose the bigram's smoothing |
| Validation tokens | 1,000,000 from the validation file | the same for every model |
| Seeds | 0, 1, 2 | three runs of the same recipe |

**The pass mark.** Validation loss is measured in nats per token. The model passes if **all three seeds** have a lower validation loss than the bigram on the same tokens. The mean is not enough. If two seeds pass and one fails, the recipe is not reliable, and that is worth knowing.

Commit these settings before you run anything, so the bar cannot move later. This is the experiment card of [lesson 6.1](01-the-job.md): the question, the change, what stays equal, the score, the pass mark and the cost.

### Give the baseline a fair chance

The bigram from [lesson 6.2](02-bigram-model.md) has one setting, the smoothing `alpha`. With add-one smoothing and 4,096 tokens, rare pairs get probability they do not deserve, and a weak baseline makes any model look good.

So the script tries five values of `alpha` on the 500,000 held-out training tokens and keeps the best. It never looks at validation for this choice. Then it scores the bigram once on validation. The held-out tokens are also kept out of the model's training, so both sides learn from exactly the same 16,384,000 tokens.

## 3. Step 1: tokens

```bash
python code/project_story_model/story_model.py data data
```

The first `data` is the step, the second the folder with the two TinyStories files. The script writes to its own folders, `code/project_story_model/data/` and `code/project_story_model/results/`. Below, `results/` is the latter.

This does three things:

1. Learns 4,096 tokens from the first 5,000,000 characters of the **training** file, or loads `tokenizer.json` from its own `data` folder if it exists (you can copy the one from lesson 6.3 there).
2. Encodes the training file until it has 16,384,000 + 500,000 tokens, and splits them into `train.npy` and `held_out.npy`.
3. Encodes the validation file until it has 1,000,000 tokens and saves `val.npy`.

Ids are stored as 16-bit integers, since every id is below 4,096. Encoding tens of megabytes in plain Python is slow, but it happens once.

**Why not learn merges on validation too?** A tokenizer fitted to the test stories cuts them into fewer tokens, which can lower the loss per token for reasons that have nothing to do with the model.

## 4. Step 2: the baseline

```bash
python code/project_story_model/story_model.py bigram
```

It prints the held-out perplexity for each `alpha`, the one it chose, and then the validation perplexity and loss. Perplexity and loss carry the same information:

$$
\text{loss} = \ln(\text{perplexity}), \qquad \text{perplexity} = e^{\text{loss}}
$$

**An example, with a made-up number.** If the bigram's validation perplexity were 20, the loss to beat would be $\ln 20 = 2.996$ nats per token. A model at 2.10 nats would have perplexity $e^{2.10} = 8.17$. Read that as: on average, it is as unsure as if it were choosing among about 8 tokens, where the bigram chooses among about 20.

If the chosen `alpha` is at either end of the list, the best value may lie outside it. Add one and run again. That is still fair: you only look at held-out training tokens.

### The same tokens for both

The model reads windows of 257 tokens: 256 in, 256 targets. To score validation, the script cuts it into windows that **overlap by one token**: the last target of one window is the first input of the next. So every token after the very first is predicted exactly once.

With 1,000,000 validation tokens, that gives $\lfloor 999{,}999 / 256 \rfloor = 3{,}906$ windows. They use $3{,}906 \times 256 + 1 = 999{,}937$ tokens and predict 999,936 of them. The bigram is scored on exactly those 999,937 tokens, so it also predicts every token after the first. Same targets, same count.

Inside a window, the first target sees one token of context and the last sees 256. The bigram always sees one. That difference is what the model is supposed to use.

## 5. Step 3: the budget on paper

```bash
python code/project_story_model/story_model.py budget
```

Before you spend an afternoon on training, check what it will cost. Work it by hand first, then let the script check you.

**Tokens.** $2{,}000 \times 32 \times 256 = 16{,}384{,}000$ tokens. That is $16{,}384{,}000 / 5{,}836{,}032 = 2.8$ tokens per parameter. Lesson 6.21 shows that this is far fewer than a compute-optimal run would use. We accept that: the goal here is a working pipeline, not the best model for the money.

**FLOPs.** From [lesson 6.9](09-flops-and-memory.md), a matrix multiply costs 2 FLOPs per weight per token forward, and training costs about 3 times the forward pass. The weights that take part in matrix multiplies are 4,718,592 in the six blocks plus 1,048,576 in the tied output head: $N = 5{,}767{,}168$. The learned positions and the norms are lookups and element-wise work, so they are left out.

$$
6ND = 6 \times 5{,}767{,}168 \times 16{,}384{,}000 = 5.67 \times 10^{14}
$$

Attention scores add $4 \cdot L \cdot d = 4 \times 256 \times 256$ FLOPs per layer per token forward. Over 6 layers that is 1,572,864. With them, one training token costs $3 \times (11{,}534{,}336 + 1{,}572{,}864) = 39{,}321{,}600$ FLOPs, and the run costs $6.44 \times 10^{14}$.

**Memory.** Weights, gradients and the two AdamW moments, all in fp32, take 16 bytes per parameter: $16 \times 5{,}836{,}032 = 93.4$ MB. Activations come on top and grow with the batch.

**Time.** The script times 10 full training steps on random ids, after 3 warm-up steps that it does not time. Then it divides the token budget by the speed. **An example:** at 10,000 tokens a second, one seed takes $16{,}384{,}000 / 10{,}000 = 1{,}638$ seconds, about 27 minutes. Three seeds take three times as long.

The step also does two checks that catch most broken models before training starts:

- **The count.** `count_params` from the formula must equal `sum(p.numel())` from the module. If they differ, either the formula or the module is wrong, and the FLOP sum is wrong with it.
- **The starting loss.** A fresh model should be close to uniform over the vocabulary, so its loss should be near $\ln 4{,}096 = 8.318$. Far above that, the initial weights are too large and the model is confidently wrong. See [lesson 6.4](04-neural-next-token.md).

> Run it yourself: `python code/project_story_model/story_model.py budget`. Compare the printed FLOPs and memory with your hand sums.

**No GPU?** Run `budget` first. If it predicts more than two hours per seed, set `STEPS = 500` before the first run and commit it. That is 4,096,000 tokens, 0.7 tokens per parameter, and $6 \times 5{,}767{,}168 \times 4{,}096{,}000 = 1.42 \times 10^{14}$ FLOPs: about 24 minutes per seed at an example speed of $10^{11}$ FLOP/s. The warm-up stays 100 steps, a fifth of the run. Later projects read `STEPS` from this file, so they follow. The model will be weaker, the pass mark stays the same, and the report names your route.

**After any change of `STEPS`, run `data` and `bigram` again.** Otherwise the bigram learns from more text than the model reads, and the comparison is not fair.

## 6. Step 4: train three seeds

```bash
python code/project_story_model/story_model.py train --seed 0
python code/project_story_model/story_model.py train --seed 1
python code/project_story_model/story_model.py train --seed 2
```

The seed fixes the starting weights and, inside `train`, the order of the batches. Everything else is shared.

`train` scores a sample of validation windows every 250 steps, so you can watch the run. **Do not pick a checkpoint from those numbers.** The script saves only the final weights. Stopping at the best validation point would tune on validation.

How to read the curves in `results/seedN.json`:

- **The loss starts near 8.3 and falls fast**, then more slowly. Normal.
- **It stays flat near 8.3.** Nothing is being learned. Check the learning rate and that the targets are the inputs moved by one.
- **It falls far below the bigram in the first few steps.** Suspect a leak, such as a mask that lets a position see the token it must predict.
- **It jumps up and does not come back.** The run blew up. Check gradient clipping and the warm-up.

## 7. Step 5: the pass mark

```bash
python code/project_story_model/story_model.py score
```

It loads the three saved models, scores each on the same 999,937 validation tokens, and prints each loss, the mean, the spread (largest minus smallest) and the bigram's loss. Then it prints `PASS` if the worst seed is below the bigram.

The spread shows how much one run moves by luck. In [project 2](../intermediate/19-project-modern-model.md) every change is compared against this kind of spread.

**How to read the outcomes:**

- **All three seeds far below the bigram.** The pipeline works, and the model uses more than the last token.
- **All three below, but only just.** The model has learned little beyond pairs. Look at the training curve: if it was still falling at the end, the budget was too small. If it flattened early, look at the learning rate.
- **Some seeds below, some not.** The recipe is unstable. Compare the curves of a good and a bad seed. A seed that blew up shows a jump.
- **None below.** Something is broken. Redo the two checks of step 3, then train on 10,000 tokens for many steps. A working model drives training loss on that tiny set close to zero. If it cannot, the bug is in the model or the loop.

## 8. Step 6: read the samples

```bash
python code/project_story_model/story_model.py samples --seed 0
```

For five fixed prompts, it writes a greedy continuation and a sampled one (temperature 0.8, top-k 50) to `results/samples_seed0.md`. Greedy decoding is run twice, with and without the KV cache, and the script stops with an error if the two differ. They must be equal: the cache changes how much work is done, not what is computed. If they differ, check `start_pos` and the shape of the cache, as in [lesson 6.12](12-kv-cache.md).

Read every sample and mark it on three questions:

1. Are the sentences grammatical?
2. Does the story keep its characters? If Lily goes to the park, is she still Lily three sentences later?
3. Does it end, or stop in the middle?

Expect greedy output to loop, as [lesson 6.11](11-decoding.md) explained. A loss below the bigram can still come with dull or broken stories, so report both the number and your reading.

## 9. The report

Copy this form into `results/report.md` and fill it in.

**Setup**

| | |
|---|---|
| Date and commit of the settings | |
| Device | |
| Tokenizer: characters used, tokens per validation character | |
| Steps, batch, context, tokens | |
| Route: 2,000 steps or 500 steps, and why | |
| Bigram alpha chosen, and the values tried | |

**Budget**

| | By hand | From the script |
|---|---|---|
| Parameters | 5,836,032 | |
| Training FLOPs, 6ND | 5.67e14 (500 steps: 1.42e14) | |
| Training FLOPs, with attention | 6.44e14 (500 steps: 1.61e14) | |
| Optimizer state, MB | 93.4 | |
| Tokens per second | | |
| Minutes per seed, predicted and actual | | |

**Scores on validation (999,936 predicted tokens)**

| | Loss (nats) | Perplexity |
|---|---|---|
| Bigram | | |
| Seed 0 | | |
| Seed 1 | | |
| Seed 2 | | |
| Mean, spread | | |
| Pass mark: every seed below the bigram | PASS or FAIL | |

**In words**

- Did it pass? One sentence.
- What the samples do well and badly, with one quoted example of each.
- What this test cannot tell you.

Two to start with: TinyStories uses a small, simple vocabulary, so the model may fail on other text; and validation comes from the same generator as training, so it is closer to training than real text would be.

## 10. Go further

**Can it copy?** A transformer can learn **induction heads**: pairs of attention heads that find an earlier copy of the current token and predict what came after it. A bigram cannot do this at all. Test it:

```bash
python code/project_story_model/story_model.py repeat --seed 0
```

The script makes 20 sequences of 64 random tokens, each followed by the same 64 tokens again, and prints the mean loss on each copy. Random tokens cannot be predicted, so the first copy should cost about as much as uniform guessing, 8.318 nats, or more. The second copy can be predicted by copying. If its loss is far below the first, the model has learned to copy. If the two are about the same, it has not, and with 2.8 tokens per parameter that is possible. Run it on checkpoints from different steps to see when copying appears.

**The logit lens.** Catch the residual stream after each block with a forward hook, apply the final norm and the tied head, and look at the top 5 tokens. You see the model's guess at each depth. Read 20 positions by hand before you trust any summary.

## Exercises

**1. By hand.** You halve `STEPS` to 1,000. What are the new token budget, the 6ND FLOPs and the tokens per parameter?

<details>
<summary>Answer</summary>

$1{,}000 \times 32 \times 256 = 8{,}192{,}000$ tokens. $6 \times 5{,}767{,}168 \times 8{,}192{,}000 = 2.83 \times 10^{14}$ FLOPs. $8{,}192{,}000 / 5{,}836{,}032 = 1.4$ tokens per parameter. The warm-up stays 100 steps, now a tenth of the run.
</details>

**2. By hand.** With 500,000 validation tokens, how many windows are there, and how many tokens are predicted?

<details>
<summary>Answer</summary>

$\lfloor 499{,}999 / 256 \rfloor = 1{,}953$ windows, using $1{,}953 \times 256 + 1 = 499{,}969$ tokens and predicting $499{,}968$.
</details>

**3. Find the leak.** A friend gets a model far below the bigram after 50 steps. Their loss is computed as `cross_entropy(logits, x)` with `logits, _ = model(x)`. What is wrong?

<details>
<summary>Answer</summary>

The targets are the inputs themselves, not the inputs moved by one. Each position is asked to predict the token it already sees, which the residual path makes easy. The fix is `logits, _ = model(x[:, :-1])` and targets `x[:, 1:]`.
</details>

**4. Think.** Why does the script choose `alpha` on held-out training tokens and not on validation?

<details>
<summary>Answer</summary>

Choosing on validation would tune the baseline to the test, and its score would be a little too good. Then the test is no longer the same for both sides: the bigram was tuned on validation and the model was not.
</details>

## Check yourself

<details>
<summary>Why must all three seeds pass, not just the mean?</summary>

A mean can pass while one run fails. The question is whether the recipe works, and one failed seed says it does not always work.
</details>

<details>
<summary>The loss before training is 25. What do you check?</summary>

The initial weights. Uniform guessing gives ln 4096 = 8.318. A loss far above that means the model starts out confidently wrong, usually because the output layer or embeddings start too large.
</details>

<details>
<summary>Cached and uncached greedy output differ. Is the model bad?</summary>

No. The model is the same in both. The difference is a bug in the cache path, most often a wrong `start_pos` for the positions or a cache that grows along the wrong dimension.
</details>

## Summary

- Join the parts, then test the whole: count check, starting loss, cached equals uncached.
- Fix the budget, the seeds and the pass mark before the first run, and commit them.
- Give the baseline its best `alpha`, chosen without touching validation.
- Score every model on the same tokens. Report each seed and the spread, not only the mean.
- A number below the bigram and good stories are two different claims. Check both.

**Next: [6.14 An Experiment That Answers a Question](../intermediate/14-an-experiment-that-answers.md).** You can now build a language model from its parts, train it on a budget fixed in advance, and test it against a fair baseline. This is the end of Beginner. You may stop here, or go on to Intermediate, where every change you make has to prove that it is more than luck.

## Further reading

- Eldan and Li, [*TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*](https://arxiv.org/abs/2305.07759) (2023). The paper behind the dataset.
- Olsson et al., [*In-context Learning and Induction Heads*](https://arxiv.org/abs/2209.11895) (2022). The copying test of section 10, studied in depth.
- [TinyStories on Hugging Face](https://huggingface.co/datasets/roneneldan/TinyStories). Files and licence, checked 23 December 2026.
