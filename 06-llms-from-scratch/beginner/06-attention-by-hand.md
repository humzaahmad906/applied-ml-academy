# 6.6 Attention by Hand

> Lily found a small key under the bed. She ran to the red door. She opened it with the ...

To write "key", a model has to look back past the door and the bed and pick out one word. The bigram model of [lesson 6.2](02-bigram-model.md) sees only "the", so it cannot do this, however much data we give it. In this lesson we build the part that can: **attention**, a way for each token to choose which earlier tokens to read.

By the end you will be able to:

- work out an attention layer with pencil and paper
- derive why the scores are divided by the square root of the vector size
- write attention in NumPy and PyTorch, and test it
- find a mask that leaks the future
- say what attention still cannot do

**You need:** [lesson 6.4](04-neural-next-token.md) (embeddings and logits), dot products, matrix multiplication and softmax. **Time:** about 2 hours with the lab.

The code is [`code/attention_lab.py`](../code/attention_lab.py). It needs only NumPy and PyTorch, and no GPU.

```bash
uv pip install numpy torch
python code/attention_lab.py checks    # the hand example, and tests against PyTorch
python code/attention_lab.py lookup    # averaging against attention on a small task
```

## 1. First try: average the past

After lesson 6.4, each token is a vector of $d$ numbers. Token $t$ must predict token $t+1$, so its vector should carry information about everything before it. The simplest way to give it that is to average the vectors so far:

$$
o_t = \frac{1}{t} \sum_{j \le t} x_j
$$

This fails because **every token gets the same weight.** There are 19 words before the gap in our story, so "key" gets 1/19 of the average, exactly as much as "a" or "the". It is blurred together with everything else.

The weights also ignore what we are looking for. After "opened it with the" we want a tool. After "She ran to the" we want a place.

We want a *weighted* average, where the reading token decides the weights:

$$
o_t = \sum_{j \le t} w_{tj}\, v_j, \qquad w_{tj} \ge 0, \qquad \sum_{j \le t} w_{tj} = 1
$$

Attention is a rule for choosing $w_{tj}$. It was first added to recurrent translation models, so that they could look back at the input sentence. In 2017, ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) removed the recurrent part and kept the attention. [Lesson 6.34](../advanced/34-recurrent-networks.md) builds those older models.

## 2. Query, key and value

Think of a Python dict. You hold a **query**, compare it with every **key**, and get back the **value** stored under the matching key.

In a dict the match must be exact, and the result is all or nothing, so there is no slope for training to follow. Attention is a soft dict. It compares the query with *every* key, turns each comparison into a weight, and returns a mix of all the values.

Every token plays all three parts, using three vectors made from its embedding $x$:

| Vector | Made by | The question it answers |
|---|---|---|
| query $q = x W_Q$ | matrix $W_Q$ | What am I looking for? |
| key $k = x W_K$ | matrix $W_K$ | What can I be found by? |
| value $v = x W_V$ | matrix $W_V$ | What do I hand over if chosen? |

The comparison is a dot product, $q \cdot k$. It is large when the two vectors point the same way.

**Why three matrices? Could we not compare the embeddings directly?** The score of two tokens would be $x_i \cdot x_j$, and a vector usually has a high dot product with vectors like itself. The word "the" would mostly read other copies of "the". But a token rarely needs its own twin. With separate $W_Q$ and $W_K$, it can search for something quite different from what it is. The value is separate for a similar reason: what makes a token easy to find need not be what is worth passing on.

Nobody tells the model what the queries should mean. The matrices start random and are trained by the next-token loss.

## 3. From scores to weights

For the token at position $i$, take the dot product with every key and apply softmax **over the keys**:

$$
s_{ij} = q_i \cdot k_j, \qquad
w_{ij} = \frac{e^{s_{ij}}}{\sum_{m} e^{s_{im}}}
$$

The weights are positive and add up to 1. The sum runs over $m$, the keys. Each *reader* shares out one unit of attention among the tokens it can read. Running the softmax over the readers instead would not crash. It would just be wrong.

If all scores in a row are equal, we are back to the plain average. So attention can do everything averaging can. It has to *learn* to do more.

## 4. Why we divide by the square root of d

Raw dot products grow with the size of the vectors. How fast? Suppose the $d$ numbers in $q$ and in $k$ are independent, with mean 0 and variance 1. This is a rough picture of the start of training. The dot product is a sum of $d$ terms:

$$
q \cdot k = \sum_{r=1}^{d} q_r k_r
$$

Take one term. For independent numbers, the mean of a product is the product of the means:

$$
\mathbb{E}[q_r k_r] = \mathbb{E}[q_r]\,\mathbb{E}[k_r] = 0
$$

$$
\text{Var}(q_r k_r) = \mathbb{E}[q_r^2 k_r^2] - 0 = \mathbb{E}[q_r^2]\,\mathbb{E}[k_r^2] = 1 \times 1 = 1
$$

The variances of independent terms add up (lesson 2.11, Expectation, variance and covariance), so

$$
\text{Var}(q \cdot k) = d
$$

The standard deviation is $\sqrt d$. For $d = 64$ it is 8, so a score of 16 is only two standard deviations from the middle, which is not rare.

Now look at what softmax does with a gap that big, for two keys:

| Scores | Weights |
|---|---|
| $[16, 0]$, not divided | $[0.9999999,\ 0.0000001]$ |
| $[2, 0]$, divided by $\sqrt{64} = 8$ | $[0.881,\ 0.119]$ |

Without the division, one key gets everything. Random starting numbers made that choice, and it is hard to undo. The next section, which is optional, shows why.

Dividing by $\sqrt d$ gives the scores a variance of $d / (\sqrt d)^2 = 1$, whatever the size of the vectors.

Why not divide by $d$? The variance would be $d/d^2 = 1/d$. With $d = 64$ the scores would have a standard deviation of 1/8, the weights would be almost equal, and we would start near the plain average. After training, large scores can still appear where the model needs a sharp choice.

## 5. What training pushes on (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Follow the loss backwards into one score. Take one reader, with scores $s_j$ (after dividing), weights $w_j$ and output $o = \sum_j w_j v_j$. Lesson 2.23 (Softmax and its gradient) derives the slope of softmax:

$$
\frac{\partial w_m}{\partial s_j} = w_m (\mathbb{1}[m = j] - w_j)
$$

where $\mathbb{1}[m = j]$ is 1 if $m = j$ and 0 otherwise. Multiply by $v_m$ and add up over $m$:

$$
\frac{\partial o}{\partial s_j}
= \sum_m v_m w_m (\mathbb{1}[m = j] - w_j)
= w_j v_j - w_j \sum_m w_m v_m
= w_j\,(v_j - o)
$$

If $g$ is the slope of the loss with respect to the output $o$, the slope for the score is

$$
\frac{\partial \mathcal{L}}{\partial s_j} = w_j\; g \cdot (v_j - o)
$$

$v_j - o$ is how token $j$ differs from the mix we have now. The dot product with $g$ asks whether moving towards token $j$ would raise or lower the loss. So **a token gains attention when its value would have helped**.

The factor $w_j$ is the danger. In the undivided example, the second key's slope is multiplied by $w_2 = 0.0000001$. For the first key, $o \approx v_1$, so $v_1 - o$ is almost zero. Both slopes vanish. If the model starts by reading the wrong token, almost nothing tells it to look elsewhere. With $w = [0.881, 0.119]$, both slopes have a useful size.

## 6. Do not look ahead

During training, we show the model a whole text and ask for the next token at *every* position at once. Token 2 must predict token 3, which is right there in the same table. If token 2 may read it, the task becomes copying. The loss would fall nicely, and the model would be useless, because the next token does not exist yet when it has to write.

So position $i$ may read only positions $j \le i$, itself included. This is the **causal mask**: set every score with $j > i$ to $-\infty$ **before** the softmax. Since $e^{-\infty} = 0$, those weights are exactly 0, and the others still add up to 1.

It is tempting to do the softmax first and set the unwanted weights to 0 afterwards. That is a quiet bug. The future scores are already in the bottom of the softmax fraction, so they still change the result. Section 7 has the numbers.

## 7. All positions at once

Stack the queries, keys and values as rows of three matrices. Then every dot product comes from one matrix multiplication:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt d} + M\right) V
$$

$M$ is 0 where reading is allowed and $-\infty$ where it is not. The softmax runs along each row. For a text of $T$ tokens, $Q$, $K$ and $V$ are $T \times d$, with one row per token. The scores and weights are $T \times T$, with one row per reader. The output is $T \times d$ again.

![Token vectors are multiplied by three learned matrices into queries, keys and values. Queries and keys give a table of scores, the mask removes later tokens, softmax makes weights, and the weights mix the values.](../images/attention-flow.svg)

Only the three matrices at the bottom are learned; everything above them is arithmetic. The picture uses $d = 256$, as in our models. Read it from the bottom. Q and K decide who listens to whom. V does not take part in that: it waits on the right and is mixed at the end. The table of scores is the only part that grows with $T \times T$.

A longer text needs no more parameters. But the score table has $T^2$ entries: 65,536 for our context of 256 tokens, and four times as many if we double the context. [Lesson 6.9](09-flops-and-memory.md) and [lesson 6.15](../intermediate/15-fast-attention.md) deal with that bill.

### Work one out by hand

Three tokens, with vectors of size $d = 2$. We choose the numbers ourselves, and let the queries equal the keys:

| Token | $q = k$ | $v$ |
|---|---|---|
| 1 | $[1, 0]$ | $[1, 0]$ |
| 2 | $[0, 1]$ | $[0, 2]$ |
| 3 | $[1, 1]$ | $[3, 1]$ |

**Step 1, the scores.** Row = reader, column = token being read. The dot products are 0, 1 or 2, and $1/\sqrt 2 = 0.7071$.

$$
\frac{QK^\top}{\sqrt 2} = \begin{bmatrix} 0.7071 & 0 & 0.7071 \\ 0 & 0.7071 & 0.7071 \\ 0.7071 & 0.7071 & 1.4142 \end{bmatrix}
$$

**Step 2, the mask.** Everything above the diagonal becomes $-\infty$.

**Step 3, softmax on each row.** We need $e^{0} = 1$, $e^{0.7071} = 2.0281$ and $e^{1.4142} = 4.1133$.

- Row 1 can only read itself: $[1, 0, 0]$.
- Row 2: $1 + 2.0281 = 3.0281$, so the weights are $1/3.0281 = 0.3302$ and $2.0281/3.0281 = 0.6698$.
- Row 3: $2.0281 + 2.0281 + 4.1133 = 8.1695$, so the weights are $0.2483$, $0.2483$ and $0.5035$.

![The three steps for the example: scores, mask, softmax](../images/causal-weights.svg)

**Step 4, mix the values.**

- Token 1: $[1, 0]$, its own value.
- Token 2: $0.3302 \times [1, 0] + 0.6698 \times [0, 2] = [0.3302,\ 1.3395]$.
- Token 3: $0.2483 \times [1, 0] + 0.2483 \times [0, 2] + 0.5035 \times [3, 1] = [1.7587,\ 1.0]$ (from unrounded weights).

The plain average of the three values is $[1.333, 1.0]$. Attention moved token 3 towards its own value, because its query matched its own key best.

### Which way would training push? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Suppose that for token 2 the loss would fall if the first output number were larger, say $g = [-1, 0]$. Use the formula from section 5, with $o = [0.3302, 1.3395]$:

- Score of token 1: $0.3302 \times (-1) \times (1 - 0.3302) = -0.2212$.
- Score of token 2: $0.6698 \times (-1) \times (0 - 0.3302) = +0.2212$.

Training moves against the slope, so token 1's score goes up and token 2's goes down. Token 1 has the larger first number, so this helps. The slopes always add up to zero.

### The late mask, in numbers

Do row 1 the wrong way: softmax over all three scores, then set the future weights to 0. The sum is $2.0281 + 1 + 2.0281 = 5.0562$, so token 1's weight on itself is $2.0281 / 5.0562 = 0.4011$, not 1.

Now change token 3's key from $[1, 1]$ to $[5, 0]$. Token 1's scaled score for it becomes $5/\sqrt 2 = 3.5355$, and $e^{3.5355} = 34.31$. The weight becomes $2.0281 / (2.0281 + 1 + 34.31) = 0.054$.

Token 1's output changed because of token 3, which it must not see. The model can learn to use that signal in training. When it writes text later, the signal is gone.

## 8. Build it

In NumPy, each step above is one line:

```python
def attention_np(q, k, v, causal=True):
    """q, k: [T, d]; v: [T, d_v]. Returns (outputs [T, d_v], weights [T, T])."""
    scores = q @ k.T / math.sqrt(q.shape[-1])
    if causal:
        future = np.triu(np.ones(scores.shape, dtype=bool), k=1)
        scores = np.where(future, -np.inf, scores)
    weights = softmax_np(scores)
    return weights @ v, weights
```

`np.triu(..., k=1)` keeps the part strictly above the diagonal. With `k=0`, row 1 would have nothing left to read, and its softmax would give `nan`. `softmax_np` subtracts the largest score of each row before calling `exp`, so that a big score cannot overflow (lesson 2.23 again).

The PyTorch version, `attention`, does the same for any number of leading batch dimensions. It uses `k.transpose(-2, -1)`, not `.T`, which would reverse *all* the dimensions of a batch.

A complete one-head layer adds the three learned matrices:

```python
q, k, v = self.wq(x), self.wk(x), self.wv(x)      # three nn.Linear(d, d, bias=False)
y, weights = attention(q, k, v)
```

With $d = 256$ that is $3 \times 256^2 = 196{,}608$ weights.

## 9. Test it

Wrong attention code usually still runs, and often still trains. So we test its *behaviour*. The `checks` part of the lab has four tests. The first compares the code with the hand example. The second compares it with PyTorch's own function on random inputs.

The third looks for a leak. Change the last token by a large amount and run the layer again. Every earlier output must stay the same, and the last one must change:

```python
changed = x.clone()
changed[-1] += 5.0
before, _ = attention(x, x, x)
after, _ = attention(changed, changed, changed)
torch.testing.assert_close(before[:-1], after[:-1])
assert not torch.allclose(before[-1], after[-1])
```

Keep this test. It works on a whole model too. The last line matters as well: without it, a layer that ignores its input would pass.

The fourth checks for a weakness, which we come to in section 12. The script then prints the variance of $q \cdot k$ for random vectors of four sizes.

> Run it yourself: `python code/attention_lab.py checks`. Each variance should be close to its $d$. If it grew with $d^2$, our assumption that the terms are independent would be wrong.

## 10. The tool people use

In real models you call PyTorch's [`scaled_dot_product_attention`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.scaled_dot_product_attention.html), often shortened to SDPA (documentation checked 23 December 2026):

```python
y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
```

It computes the same formula, and can pick a faster method that never stores the whole $T \times T$ table (lesson 6.15). It does not return the weights.

Four details cause real bugs:

1. **In SDPA, a boolean mask with `True` means "may read".** In `nn.MultiheadAttention`, `True` in `key_padding_mask` means the opposite: "ignore this token". If you flip a mask by accident, the shapes still fit.
2. **You cannot pass `attn_mask` and `is_causal=True` together.** If you need both padding and causality, combine them into one mask yourself.
3. **`dropout_p` is always applied, even in evaluation mode.** Pass `dropout_p=self.p if self.training else 0.0`.
4. **It already divides by $\sqrt d$.** Do not divide a second time.

The queries may also come from one text, and the keys and values from another. That is **cross-attention**, used in translation to let the output read the input. Our model reads only its own text, which is **self-attention**.

## 11. The experiment: averaging against attention

**The task.** Each row has 8 tokens, and each token holds a name and a value: (name 12, value 7), (name 2, value 4), and so on. The names in a row are all different. A ninth token asks for one of those names, and the model must answer with its value. There are 16 names and 8 values, drawn at random for every row.

**What we compare.** Three models with the same embeddings, the same $W_V$ and the same output layer. `average` reads with equal weights. `scaled` uses attention. `unscaled` uses attention without dividing by $\sqrt d$.

**What averaging can hope for.** The average says which values are in the row, and how often, but not which one belongs to the name. The best it can do is answer with the value seen most often. The script computes the score of that rule directly, next to pure guessing at $1/8$.

**How it stays honest.** The training rows and the 5,000 test rows come from different random seeds, every model sees the same test rows, and each model is trained with three seeds.

> Run it yourself: `python code/attention_lab.py lookup`. It trains 18 tiny models on a CPU. Compare the three scores in each line with the two reference scores at the top.

How to read the result:

- **`average` close to the commonest-value score.** This is the limit we expect. If it scores clearly higher, look for a leak in the task.
- **`scaled` far above `average`.** The head learned to match names.
- **`scaled` no better than `average`.** Give it more steps first (`--steps 4000`), because it has to learn matching before it can gain anything.
- **`unscaled` against `scaled`.** Our reasoning says the division should matter more at $d = 512$ than at $d = 32$. If the two overlap, the optimiser managed to repair the bad start on this task. A deep model may not.

If the gap between two models is about as large as the gap between seeds, use more seeds.

## 12. Where attention breaks

**It ignores order.** In the formulas, the position $j$ is only a label in a sum, and a sum does not care about the order of its terms. In our example, swap tokens 1 and 2. Token 3 has the same scores as before, and its output is again $[1.7587, 1.0]$. After "the dog bit the man, so" and "the man bit the dog, so", the last token of one layer gets the same output.

The mask gives a small hint, because token 1 can read one token and token 3 can read three. [One study](https://arxiv.org/abs/2305.19466) even found that decoders with no position information at all can work. Still, most models are given positions directly, as in the next lesson.

**It only mixes.** The output is a weighted average of values. Attention moves information between tokens, but computes very little with it. [Lesson 6.8](08-transformer-block.md) adds the part that does.

**One head makes one choice.** If "it" needs both the object and the verb, one row of weights gives a blend of the two. Lesson 6.7 fixes this as well.

**The weights are not an explanation.** A high weight tells you where a value was copied from, not what was in it or whether later layers used it. Treat a plot of weights as a hint, and test it by changing the token.

## Exercises

**1. By hand.** Add a fourth token to the example, with $q = k = [0, 1]$ and $v = [0, 4]$. Work out its weights and its output. (Answer: the scores are $[0, 1, 1, 1]/\sqrt 2$. The sum is $1 + 3 \times 2.0281 = 7.0843$, so the weights are $[0.1412, 0.2863, 0.2863, 0.2863]$ and the output is $[1.0,\ 2.004]$.)

**2. Our own model.** Each head in the course's model has $d = 32$. Under the assumptions of section 4, what is the standard deviation of the raw scores? What is it after dividing by $d$ by mistake? (Answer: $\sqrt{32} = 5.66$. Divided by 32 it is $5.66/32 = 0.177$, so the weights start almost equal.)

**3. The wrong direction.** In `attention`, change `softmax(dim=-1)` to `softmax(dim=-2)`. Which checks fail, and why does the leak test notice? (Answer: all three that use `attention`. The rows no longer add up to 1, so it disagrees with PyTorch. Each weight is now divided by a sum over all *readers* of a token, and the last token is one of them, so changing it moves earlier outputs. The set of readers also depends on where a token stands, so the order check fails too.)

**4. Switch attention off.** Which $W_Q$ turns attention into the plain average of the past? What does that tell you about the comparison in section 11? (Answer: $W_Q = 0$. All scores are 0, so all allowed weights are equal. If attention loses to averaging, the cause is training, not that attention cannot express the answer.)

**5. Harder.** In the lookup task, let names repeat within a row, and make the right answer the value of the *latest* match. Predict whether one attention head can do it, using section 12. Then test your prediction.

## Check yourself

<details>
<summary>Your training loss is far lower than you expected, and the generated text is nonsense. What do you test first?</summary>

The causal mask. Change the last token and check that no earlier output moves. A model that can read the next token gets a very low loss and learns nothing useful.
</details>

<details>
<summary>You pass a boolean mask to SDPA with True for the padding tokens. What happens?</summary>

It does the opposite of what you want. In SDPA, True means "may read", so the model reads only the padding.
</details>

## Summary

- Attention is a weighted average of the past. The weights come from dot products between the reader's query and all keys, passed through a softmax.
- Dividing by $\sqrt d$ keeps the softmax away from the flat region where training cannot move it.
- The causal mask goes in before the softmax. Test it by changing the future and checking that the past stays the same.
- Attention does not see order, and one head makes one choice.

**Next: [6.7 Many Heads and Positions: RoPE and Long Context](07-heads-and-rope.md).** We let a token make several choices at once, and tell it where each word stands.

## Further reading

- Vaswani and others, [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) (2017). Section 3.2 is this lesson. Their footnote on the scaling is the derivation in our section 4.
- Kazemnejad and others, [*The Impact of Positional Encoding on Length Generalization in Transformers*](https://arxiv.org/abs/2305.19466) (2023).
