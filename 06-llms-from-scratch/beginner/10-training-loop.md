# 6.10 Training the Model

We have a tokenizer, a transformer and a loss. What is missing is the loop that connects them. It is short, and it can be wrong in ways that raise no error. The loss goes down, and the model is useless.

By the end you will be able to:

- cut a stream of tokens into training windows, and test that the targets are right
- keep the validation loss honest
- explain what weight decay, the schedule and clipping each do, with sums on paper
- write the whole loop, and check it before you spend hours on it
- say why a model that writes text is trained on the next token and not on hidden words

**You need:** [lesson 6.4](04-neural-next-token.md) for the loss, [lesson 6.8](08-transformer-block.md) for the model, and [lesson 6.9](09-flops-and-memory.md) for the cost. Lesson 2.21 (Better steps: noise, momentum and Adam) explains Adam. **Time:** about 2 hours, plus the training runs.

The code is [`code/train_lab.py`](../code/train_lab.py). The full lab has not been run yet, so this lesson gives no training results. Later lessons import `train` from this file.

```bash
uv pip install torch numpy regex
python code/train_lab.py check      # small tests, no data needed
```

## 1. A loss that is too good

Here is the first loop many people write:

```python
logits, _ = model(x)
loss = F.cross_entropy(logits.flatten(0, 1), x.flatten())      # wrong
```

It trains beautifully. The loss starts at $\ln 4096 = 8.318$ or below (our tied model leans towards repeating its input from the start) and falls towards zero.

Look at the target. At position $t$ the model reads token $t$, and we ask it for token $t$. It only has to copy its input.

The target must be the *next* token. The same symptom, a loss that is too low, also appears when the causal mask from lesson 6.6 is missing: position $t$ can then look at token $t+1$, which is the answer.

So **be more suspicious of a very low loss than of a high one.** We now build the loop piece by piece, and ask of each piece how it can be wrong and what would show it.

## 2. From a long text to a batch

After tokenizing, the training set is one long row of token ids. Stories follow each other, with the special token `<|endoftext|>` between them. Our vocabulary has 4,096 entries, so each id fits in two bytes (`uint16` holds numbers up to 65,535).

The model reads 256 tokens at a time. To train on one window we cut **257** tokens:

- the inputs $x$ are tokens 1 to 256
- the targets $y$ are tokens 2 to 257

![A window of six tokens, cut into inputs and targets](../images/windows.svg)

```python
def random_batch(ids, ctx, batch_size, generator):
    starts = torch.randint(0, len(ids) - ctx, (batch_size,), generator=generator)
    windows = torch.stack([ids[s:s + ctx + 1] for s in starts.tolist()]).long()
    return windows[:, :-1], windows[:, 1:]
```

One window is 256 lessons at once. The first position predicts from one token, the second from two, and the last from 256. The causal mask keeps them apart.

A window can start in the middle of a story and run into the next one. The end token marks the border.

### Random starts are not a pass over the data

Each start is drawn on its own, so some tokens are seen several times and others never. How many are missed?

Say we draw enough windows to cover the data $c$ times on average. With $N$ tokens and windows of length $w$, that is $cN/w$ windows. One window misses a given token with chance $1 - w/N$. All of them miss it with chance

$$
\left(1 - \frac{w}{N}\right)^{cN/w} \approx e^{-c}
$$

For $c = 1$ this is $e^{-1} = 0.37$. After "one pass", more than a third of the tokens have never been seen. For $c = 3$ it is $0.05$.

For a small experiment this is fine. If data is scarce, shuffle a list of window starts and walk through it instead.

## 3. A validation loss you can trust

[Lesson 7.32](../../07-llm-applications/advanced/32-the-training-run.md) shows how to read the training and validation curves together. Three things make the validation number honest.

**A separate file.** TinyStories comes with its own validation file. Random windows from the training stream would not do: they overlap, so a "held-out" window would share most of its tokens with a training window. Even two separate files can contain nearly the same story. [Lesson 6.20](../intermediate/20-evaluating-base-models.md) measures that overlap.

**The same windows every time.** The windows are fixed, so a change in the loss means the *model* changed.

**Every token predicted once.** We put the windows back to back. Window $r$ covers tokens $256r$ to $256r + 256$. Its last target is the first input of the next window, so no prediction is skipped or counted twice.

This also makes the comparison with the bigram model fair. If we use $n$ windows, the model makes $256n$ predictions. A bigram model that walks through the first $256n + 1$ tokens makes exactly the same predictions. If anything, this helps the bigram: the first positions in each window have little context, so our loss is slightly worse than the model could do.

## 4. The update

For each batch we compute the gradient and let the optimizer move the weights. We use AdamW. Lesson 2.21 works Adam out by hand, and lesson 5.15 (Optimisers: from SGD to AdamW) compares it with others. In one line: Adam keeps a running average $m$ of the gradient and $v$ of its square, and moves each weight by about $\eta\, m / \sqrt{v}$, where $\eta$ is the learning rate.

### What the W does

AdamW adds **weight decay**. At each step, every weight also shrinks a little, separately from the gradient:

$$
w \leftarrow w - \eta\,\lambda\,w = (1 - \eta\lambda)\,w
$$

With $\eta = 0.001$ and $\lambda = 0.1$ the factor is $0.9999$. It repeats at every step, so over a run the factor is about $e^{-\lambda \sum \eta}$. For the schedule in section 5, the learning rates of all 2,000 steps add up to about 1.095. So a weight that gets no gradient ends at $e^{-0.1095} = 0.90$ of its size.

A weight keeps its size only if the data keeps asking for it.

We decay the matrices and leave the norm gains alone. A gain starts at 1 and sets the scale of a whole feature. There is no reason to pull it towards zero.

```python
groups = [{"params": [p for p in params if p.dim() >= 2], "weight_decay": 0.1},
          {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0}]
optimizer = torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))
```

The betas say how long the averages remember: about $1/(1-\beta)$ steps. The default for $v$ is 0.999, which is 1,000 steps. We use 0.95, which is 20, as GPT-3 did ([Brown and others](https://arxiv.org/abs/2005.14165), appendix B). In a run of 3,000 steps, a memory of 1,000 would carry the wild early gradients through a third of the run.

## 5. The schedule

One learning rate does not suit the whole run. In the first steps, Adam's averages rest on a few batches, and every weight moves by the full rate whatever its gradient ([lesson 7.32](../../07-llm-applications/advanced/32-the-training-run.md) shows why). So we start small. This is **warm-up**. Near the end we want small corrections, because a large step keeps jumping over the lowest point. In between, we go down along half a cosine:

$$
\eta(s) = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos \frac{\pi\,(s - W)}{S - W}\right)
$$

Here $s$ is the step, $W$ the number of warm-up steps and $S$ the total.

```python
def lr_at(step, max_lr, warmup, total, min_lr):
    if step < warmup:
        return max_lr * step / warmup
    if step >= total:
        return min_lr
    progress = (step - warmup) / (total - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * progress))
```

**By hand.** Take a highest rate of 0.001, a lowest of 0.0001, 100 warm-up steps and 2,000 in total.

| Step | Sum | Rate |
|---|---|---|
| 0 | $0.001 \times 0/100$ | 0 |
| 50 | $0.001 \times 50/100$ | 0.0005 |
| 100 | progress 0, $\cos 0 = 1$ | 0.001 |
| 1,000 | progress $900/1900 = 0.474$, cosine $0.0826$: $0.0001 + 0.00045 \times 1.0826$ | 0.000587 |
| 2,000 | the end | 0.0001 |

At step 0 the rate is zero, so that update would do nothing. Our loop therefore counts updates from 1.

One trap: **the schedule belongs to a fixed number of steps.** If you plan 10,000 steps and stop at 5,000, the rate never came down, and the model looks worse than a planned run of 5,000 would. Compare runs only at the end of their own schedules.

## 6. Clipping: one bad batch

Sometimes a batch gives a huge gradient. **Clipping** puts all gradients of the model into one long vector and measures its length. If the length is above a limit, it scales the whole vector down to the limit.

By hand, with a limit of 1: the gradient $(3, 4)$ has length $\sqrt{9 + 16} = 5$. Divide by 5 and get $(0.6, 0.8)$. The direction stays. Only the length changes. GPT-3 used the same limit of 1.

### Why clip, if Adam already divides by the size?

Adam divides by $\sqrt{v}$, so a spike cannot cause a giant step. Follow one weight to see what the spike does instead.

Its gradient has been 1 for a long time, so $m = 1$ and $v = 1$, and each step is one full $\eta$. Now one batch gives 100:

$$
m = 0.9 \times 1 + 0.1 \times 100 = 10.9, \qquad
v = 0.95 \times 1 + 0.05 \times 100^2 = 500.95
$$

$$
\frac{m}{\sqrt{v}} = \frac{10.9}{22.4} = 0.49
$$

The step got *smaller*. After that, all gradients are 1 again, but the averages remember. Applying the same two rules step by step gives:

| Steps after the spike | $m$ | $v$ | Step size, in units of $\eta$ |
|---|---|---|---|
| 0 | 10.9 | 501 | 0.49 |
| 10 | 4.45 | 300 | 0.26 |
| 40 | 1.15 | 65 | 0.14 |
| 80 | 1.00 | 9.3 | 0.33 |
| 120 | 1.00 | 2.1 | 0.70 |

So the damage is not an explosion. For about 20 steps, $m$ points mostly where the one bad batch pointed. And for about a hundred steps the weight **moves at a fraction of its normal speed**, because $v$ forgets slowly.

If clipping had cut the spike from 100 to 2, then $m = 1.1$ and $v = 0.95 + 0.05 \times 4 = 1.15$. The step is $1.1 / 1.07 = 1.03$, and nobody would have noticed.

`clip_grad_norm_` returns the length *before* clipping. Log it when you look for the cause of a bad run.

## 7. Number formats and big batches

**bf16.** On an NVIDIA GPU we let PyTorch run the matrix products in bf16, a 16-bit format with the range of float32 (formats: [lesson 7.31](../../07-llm-applications/advanced/31-qlora-and-memory.md)). The weights stay in float32, because small updates vanish in bf16. We also compute the loss in float32. On other devices the lab stays in float32.

```python
with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
    logits, _ = model(x)
loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
```

Only the forward pass goes inside. PyTorch's [guide](https://docs.pytorch.org/docs/2.16/amp.html) advises against running `backward()` there. Older code also has a `GradScaler`. That is for float16, where small gradients can become zero.

**Accumulation.** If a batch does not fit in memory, cut it into pieces, call `backward()` on each, and update once. Gradients add up by themselves. Divide each piece's summed loss by the number of targets in the *whole* batch:

```python
for px, py in zip(x.chunk(pieces), y.chunk(pieces)):
    loss = next_token_loss(model, px, py, reduction="sum") / y.numel()
    loss.backward()
```

Forgetting to divide makes the gradient four times too large for four pieces. With plain gradient descent you would see it. Adam cancels a constant factor, so the run looks nearly normal, except that clipping now cuts almost every step. A test finds it.

## 8. The whole loop

```python
for step in range(1, steps + 1):
    x, y = random_batch(train_ids, ctx, batch_size, generator)
    for group in optimizer.param_groups:
        group["lr"] = lr_at(step, lr, warmup, steps, lr / 10)

    optimizer.zero_grad(set_to_none=True)
    recent += backward_in_pieces(model, x.to(device), y.to(device))
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
```

The order matters. Clear the old gradients, collect the new ones, clip once when they are complete, then update.

`error_if_nonfinite=True` stops the run at the first infinite or `nan` gradient. Without it, `nan` spreads into every weight.

**Two seeds.** The first weights and the order of the batches both come from random numbers. `train` takes a seed for the batches. The caller sets `torch.manual_seed` before building the model. To see how much luck there is in a result, change both.

**Saving.** To *use* a model later, save the weights and the config. To *continue* a run, you also need the optimizer's state, the step and the generator. Lesson 5.6 (Modules, data and the training loop) shows how.

### Test before you train

`python code/train_lab.py check` runs in seconds and covers the silent mistakes:

1. The rates at the steps in our table.
2. **The shift.** On the ids 0, 1, 2, 3 and so on, every target must be its input plus one.
3. **The future.** Change token 10 in a window. The outputs at positions 0 to 9 must stay the same, and later ones must change. This finds a broken mask.
4. **Accumulation.** One piece and four pieces must give the same gradient.

Two more need no code. The loss before the first update should be close to 8.318. And a healthy loop can drive the loss on *one* fixed batch close to zero.

## 9. Why the next token, and not a hidden one?

There is another well-known way to train on raw text. BERT ([Devlin and others](https://arxiv.org/abs/1810.04805), 2018) picks 15% of the tokens at random, replaces most of them with a `[MASK]` token, and asks the model for the originals. There is no causal mask, so the model may read both sides. This is **masked language modelling** (MLM). Ours is **causal language modelling**.

| | Causal | Masked |
|---|---|---|
| "Lily saw a ___ ball ." | sees "Lily saw a" | sees both sides |
| Predictions from 256 tokens | 256 | $0.15 \times 256 \approx 38$ |
| Can it write text? | yes | not directly |
| Good for | generation | one vector per token or text, for labels and search |

**Predictions.** Both pay for a full pass over the window. The causal model learns from every position, the masked one from about one in seven. The BERT paper names this cost itself.

**Writing.** The chain rule from lesson 6.2 turns next-token chances into the chance of a whole text:

$$
p(x_1, \dots, x_n) = \prod_t p(x_t \mid x_1, \dots, x_{t-1})
$$

A causal model gives exactly these factors, so we can write a text from left to right. A masked model gives $p(\text{hidden token} \mid \text{everything around it})$. When you write, there is no text on the right yet.

**Speed.** In a causal model, a new token never changes the results of earlier tokens, so they can be stored. Lesson 6.12 is built on this.

**When the masked model wins.** If you never need to write, for example to label an email or to embed a text for search ([lesson 7.7](../../07-llm-applications/beginner/07-embeddings.md)), the right-hand side is free information. "He sat on the bank of the ___" needs the word after "bank" to know which bank it is.

## 10. The lab: does the transformer beat counting?

**Compared.** The "GPT-2 style" model of lesson 6.8 (5,836,032 parameters) against the bigram table of lesson 6.2.

**Data.** The first 50 MB of the TinyStories training file, and the first 5 MB of the validation file. Both use the tokenizer from lesson 6.3. If `tokenizer.json` is missing, the lab trains one on 10 MB of training text, never on validation text.

**Budget.** 3,000 updates of 32 windows: $3000 \times 32 \times 256 = 24{,}576{,}000$ tokens. By the counting rule of lesson 6.9, this model costs $11{,}534{,}336 + 1{,}572{,}864 = 13{,}107{,}200$ operations per token forward, and three times that for training. The run needs

$$
39{,}321{,}600 \times 24{,}576{,}000 = 9.7 \times 10^{14} \text{ operations}
$$

Divide by what your device really does per second. If that is more time than you have, lower `--steps`.

**Honest test.** Both models are scored on the same predictions, in up to 1,024 back-to-back windows. Both learn from the same text. The bigram's $\alpha$ is chosen on the last 5% of the training ids, because beating an untuned table proves little (lesson 6.2). The transformer is trained with three seeds, and we report the lowest and the highest loss.

Download `TinyStories-train.txt` and `TinyStories-valid.txt` from the [dataset page](https://huggingface.co/datasets/roneneldan/TinyStories) into `data/`, next to `code/`. (Licence CDLA-Sharing-1.0, checked 23 December 2026.)

> Run it yourself: `python code/train_lab.py --data-dir data`

The first start is slow, because our tokenizer is plain Python. The ids are saved for later starts. Models go to `runs/`, and lesson 6.11 uses them.

### How to read it

| You see | It means |
|---|---|
| The loss before training is far from 8.318 | The first weights are wrong. Go back to lesson 6.4 before you train |
| It stays near 8.3 | The rate is far too low, or the gradients do not arrive. Try the one-batch test |
| It falls, then stops near the bigram loss | The model may use only the last token. Look at the mask and the positions |
| All three seeds end below the bigram loss | Context helps. The gap, in nats per token, is what the extra tokens are worth |
| The seeds are spread wider than the gap | You cannot claim a win yet. Train longer or add seeds |
| It goes far below everything, close to 0 | Do not celebrate. Run the shift test and the future test |
| Training loss falls and validation loss rises | The model is memorising. Look at the number of passes the lab prints, and use more text |

To feel what a gap means, turn it into a ratio. If a loss is 0.7 lower, the right token typically gets $e^{0.7} = 2.0$ times the chance.

## 11. The tool at work

In the `transformers` library, `Trainer` runs it, and a *collator* builds the batches:

```python
from transformers import DataCollatorForLanguageModeling
collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
```

`mlm=False` is the causal version. The default is `True`, which is the masked one.

There is a trap here for anyone who has just learned to shift targets. This collator returns labels that are a plain *copy* of the inputs, and the **model shifts them inside its loss** ([source](https://github.com/huggingface/transformers/blob/main/src/transformers/loss/loss_utils.py), read in version 5.27.1). If you shift them yourself as well, the model learns to predict two tokens ahead. That can be learned too, so the loss still goes down, just not as far. You notice only when the model writes, because each new token skips one.

For any library, ask: *who does the shift?*

## 12. Where it breaks

**1. A run that differs in two ways.** You double the batch and keep the number of steps, and the loss improves. It also saw twice as many tokens. Compare at equal tokens, which is why `train` returns `tokens_seen`.

**2. Tuning on the validation set.** Each time you pick a setting by validation loss, that number becomes a little too good. For a final claim, keep a part of the file that no decision ever touched.

## Exercises

**1. By hand.** Highest rate 0.0006, lowest 0.00006, 200 warm-up steps, 1,000 in total. What is the rate at steps 100, 600 and 1,000? (Answer: 0.0003. At 600 the progress is $400/800 = 0.5$ and the cosine is 0, so $0.00006 + 0.00027 = 0.00033$. At 1,000 it is 0.00006.)

**2. By hand.** A gradient has the values 6, 8 and 0, and the limit is 5. What is left after clipping? (Answer: the length is 10, so everything is halved: 3, 4 and 0.)

**3. Count.** A text of 1,000,000 tokens, batches of 16 windows of 256. How many updates make two passes on average, and what share of the tokens has still not been seen, with random starts? (Answer: $2{,}000{,}000 / 4{,}096 \approx 488$ updates, and $e^{-2} = 13.5\%$.)

**4. Break it on purpose.** In `random_batch`, return the same slice for inputs and targets. Which tests fail? (Answer: the shift test fails. The mask is still fine, so the future test passes. Each test finds its own mistake.)

**5. Harder.** Replace random starts by a shuffled list of back-to-back starts, so that each token is a target exactly once per pass. At the same number of tokens, with three seeds, does the validation loss change? (Hint: look at $e^{-c}$. Neither a very small nor a very large $c$ leaves much to gain.)

## Check yourself

<details>
<summary>Your loss reaches 0.02 after ten minutes. What do you check first?</summary>

The shift and the mask. Either the target equals the input, or the model can see the next token. Real text cannot be predicted that well.
</details>

<details>
<summary>Adam cannot take a giant step. Why clip the gradient?</summary>

Because a spike stays in the running averages. For some steps the direction is that of the bad batch, and for many more the weight hardly moves, since v is still large.
</details>

## Summary

- Cut 257 tokens to train on 256. The targets are the inputs moved by one. Test this on counting numbers.
- Validate on a separate file, with the same back-to-back windows each time, so that the bigram model can be scored on the same predictions.
- Warm up, go down along a cosine, and compare runs only at the end of their schedules.
- Clipping protects Adam's memory, not only the size of one step.
- Causal training gives a prediction at every position and a model that can write. Masked training sees both sides and suits labels and search.
- A loss that is too low is a warning.

**Next: [6.11 Choosing the Next Token](11-decoding.md).** The trained model gives a score to every token that could come next. Next we turn those scores into text, and see why the obvious rule writes loops.

## Further reading

- Brown and others, [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020). Appendix B lists the training settings of GPT-3 in one paragraph.
- Loshchilov and Hutter, [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101) (2017). Why decay should not go through Adam's division.
- Devlin and others, [*BERT*](https://arxiv.org/abs/1810.04805) (2018). Section 3.1 describes the masking.
- Eldan and Li, [*TinyStories*](https://arxiv.org/abs/2305.07759) (2023). The dataset, and what very small models can learn from it.
