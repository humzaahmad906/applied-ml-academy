# 6.4 From Counts to a Trained Model

In lesson 6.2 we filled a table by counting, and found two walls. A longer past needs $V^k$ rows, far more than any data can fill. And the row for "cat" learns nothing from the row for "dog", however alike the two words behave.

Both walls have the same way out. Stop storing one row of probabilities for each past. Instead, give each token a short list of numbers, a **vector**, and compute the probabilities from the vectors with a function that has far fewer settings than the table. Then fit those settings by gradient descent, the same way that you trained networks in course 5.

This lesson builds that step by step. First we train a table by gradient descent and show that it lands on the counts. Then we shrink it, share it, and give it a longer past. Every later model in this course, the transformer included, is the same recipe with a better function in the middle.

By the end you will be able to:

- explain an embedding as a row lookup, and logits as scores before softmax
- write the next-token loss and take one gradient step on it by hand
- use the starting loss $\ln V$ to catch a broken model before training it
- explain weight tying and what it saves (and, optional, when it fails)
- train a neural next-token model and compare it fairly with the count table

**You need:** lessons 6.2 and 6.3, softmax and its gradient (lesson 2.23), and a PyTorch training loop (lesson 5.6). **Time:** about 3 hours with the lab.

The code is in [`code/neural_bigram_lab.py`](../code/neural_bigram_lab.py).

## 1. The problem

Count the cost of the count table with our tokenizer from lesson 6.3, where $V = 4{,}096$:

| Past | Numbers to store | Can share between tokens? |
|---|---|---|
| 1 token (bigram) | 16,777,216 | no |
| 2 tokens (trigram) | 68,719,476,736 | no |
| 4 tokens | $4{,}096^5 \approx 1.2 \times 10^{18}$ | no |

We need a model whose size does not explode with the length of the past, and where learning about one token helps similar tokens. The idea that does both is old. Bengio and others described it in 2003, in *A Neural Probabilistic Language Model*: learn a vector for each word, and predict from the vectors.

## 2. Three pieces: embedding, logits, softmax

### Embedding: a vector for each token

An **embedding table** is a matrix $E$ with one row for each token, $V$ rows of $d$ numbers. In our models $d = 256$. Token $i$ is represented by row $i$:

$$
e_i = E[i]
$$

That is all an embedding is: a row lookup. You may also see it written as a one-hot vector times $E$. The one-hot vector has a 1 in place $i$ and 0 elsewhere, so the product picks out row $i$. Same result, but a lookup does no multiplications. `nn.Embedding` in PyTorch is exactly this lookup, with a gradient that flows into the rows that were used.

At the start the rows are random. Training moves them. Tokens that are used in similar ways get pushed in similar directions, because the same errors pull on them. That is how "cat" and "dog" can end up near each other, so that what the model learns about one helps the other.

### Logits: one score for each next token

From the vector we must get one score for each of the $V$ possible next tokens. These raw scores are called **logits**. They can be any real number. The simplest way to get them is to multiply by a matrix $W$ with $V$ rows:

$$
z = W e_i \qquad z \in \mathbb{R}^V
$$

Score $z_j$ is the dot product of row $j$ of $W$ with $e_i$. So each possible next token also has a vector, and it scores high when its vector points the same way as the current token's.

### Softmax: scores to probabilities

$$
p_j = \frac{e^{z_j}}{\sum_k e^{z_k}}
$$

All $p_j$ are positive and add up to 1. Adding the same number to every logit changes nothing, because it cancels from top and bottom. Only the differences between logits matter.

## 3. The loss is the one from lesson 6.2

The model gives the true next token $y$ a probability $p_y$. The loss for that prediction is its surprise:

$$
\ell = -\ln p_y = -z_y + \ln \sum_k e^{z_k}
$$

This is **cross-entropy** with the true token as the target. It is exactly the NLL of lesson 6.2. Averaged over a text, it is the log of the perplexity. So the number we train is the number we report, and we can compare a neural model with the count table directly, as long as both use the same tokens.

The gradient with respect to the logits is the one derived in lesson 2.23:

$$
\frac{\partial \ell}{\partial z} = p - \text{onehot}(y)
$$

Every wrong token's logit is pushed down by its probability. The right token's logit is pushed up by $1 - p_y$. When the model is sure and right, both are near zero and the update is tiny.

In PyTorch you never write softmax and log yourself. `F.cross_entropy(logits, targets)` takes the raw logits and the token ids and does both in a way that does not overflow. Passing probabilities instead of logits is a common bug. The code runs, and the loss is wrong.

## 4. The starting loss: a free test

Before training, a well-built model should know nothing. If all logits are equal, every token has $p = 1/V$, and the loss is

$$
\ell_0 = \ln V = \ln 4{,}096 = 8.318
$$

Run one batch through a new model before you train it. The loss should be close to 8.318.

- **Much higher** means the logits start large and spread out, so the model starts out sure and wrong. The usual cause is weights that start too large. Training will spend its first steps undoing that, or may never recover.
- **Much lower** cannot be skill, because random weights know nothing. Either the number is computed wrongly (for example, a sum divided by too many tokens), or the weights are not new. One special case: a tied model that starts out favouring a repeat (the optional part of section 7) starts below $\ln V$ if the target was not shifted.

Other models with an unshifted target still *start* near 8.318, because they have not yet learned to copy. That bug shows a little later, as a loss that falls much too fast (exercise 4).

A small check of the first case. If logits are drawn at random with standard deviation $s$, the expected starting loss grows with $s$, roughly as $\ln V + s^2/2$ for small $s$. With $s = 1$ that is about half a nat above $\ln V$, and with $s = 2$ about two. That is why our models start their weights small, with standard deviation 0.02 or less.

### Where the $s^2/2$ comes from (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Take logits $z_k$ drawn independently with mean 0 and standard deviation $s$. For large $V$, the sum $\sum_k e^{z_k}$ is close to $V$ times the mean of $e^{z}$, which for a normal variable is $e^{s^2/2}$. So $\ln \sum_k e^{z_k} \approx \ln V + s^2/2$. The term $-z_y$ is zero on average. So the expected loss is $\ln V + s^2/2$. (This holds while the largest logit does not dominate the sum, which is true for small $s$ and large $V$.)

## 5. One gradient step by hand

Take the smallest case: two tokens, and a model that is just a table of logits, one row per past token. Look at the row for past token 0, which starts at zero: $z = [0, 0]$.

In the training data, token 0 is followed three times: by 1, 1 and 0.

**Forward.** $p = [0.5, 0.5]$ for all three examples. The mean loss is $\ln 2 = 0.6931$, the starting loss for $V = 2$.

**Gradient.** For each example it is $p - \text{onehot}(y)$:

| Next token | $p - \text{onehot}(y)$ |
|---|---|
| 1 | [0.5, -0.5] |
| 1 | [0.5, -0.5] |
| 0 | [-0.5, 0.5] |

The mean is $[1/6, -1/6]$.

**Step.** With learning rate 1, $z \leftarrow z - \text{gradient} = [-1/6, 1/6]$.

**Forward again.** $p_0 = e^{-1/6} / (e^{-1/6} + e^{1/6}) = 0.4174$, so $p = [0.4174, 0.5826]$. The loss is

$$
-\tfrac{1}{3}\ln 0.4174 - \tfrac{2}{3}\ln 0.5826 = 0.6514
$$

It went down, from 0.6931 to 0.6514.

**Where does it end?** The gradient is zero when $p = [1/3, 2/3]$, which are the counts divided by the row total. The loss there is $-\frac{1}{3}\ln\frac{1}{3} - \frac{2}{3}\ln\frac{2}{3} = 0.6365$. This is the result of lesson 6.2 again, reached from the other side. Counting finds the best table in one pass. Gradient descent walks to the same table, one step at a time.

So why bother? Because counting only works for a table. Gradient descent works for any function we can differentiate. The next steps change the function.

## 6. Shrink it: a bottleneck through d numbers

The learned table has $V^2 = 16{,}777{,}216$ settings. Replace it with an embedding $E$ ($V \times d$) and an output matrix $W$ ($V \times d$). The logit for "$j$ after $i$" is now $w_j \cdot e_i$.

With $d = 256$ that is $2 \times 4{,}096 \times 256 = 2{,}097{,}152$ settings, one eighth of the table. The full table of logits is still there, as the product $W E^\top$, but it can only be a matrix of rank at most $d$ (lesson 2.17). The model must describe each token with 256 numbers. Tokens that behave alike are pushed to share them. That is the sharing that the count table lacked.

The price is that a rank-256 matrix cannot copy every detail of a 4,096 by 4,096 table. Whether that hurts depends on the data, and the lab measures it.

## 7. Weight tying

$E$ gives each token a vector for when it is the input. $W$ gives each token a vector for when it is the output. Why not use the same vector for both? Set $W = E$:

$$
z_j = e_j \cdot h
$$

where $h$ is whatever vector the model computes from the past. This is **weight tying**. Press and Wolf showed in 2016 that the output matrix of a language model is a good embedding in its own right, and that tying the two lowers perplexity ([*Using the Output Embedding to Improve Language Models*](https://arxiv.org/abs/1608.05859)). For us it saves $4{,}096 \times 256 = 1{,}048{,}576$ parameters, 18% of the GPT-2 style model in this course. All the models from lesson 6.8 on use it.

### When tying fails (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Tie the bottleneck model of section 6 directly, with nothing in between, so $h = e_i$. Then the logit for "$j$ after $i$" is $e_j \cdot e_i$. Two problems follow from this one line.

**It is symmetric.** $e_j \cdot e_i = e_i \cdot e_j$. So the score for "u after q" must equal the score for "q after u". Language is not symmetric. " the" is often followed by " cat", and " cat" is almost never followed by " the".

**It favours repeating.** The score for the same token again is $e_i \cdot e_i = \|e_i\|^2$, which is never negative and usually the largest in the row. At random starts with standard deviation 1 and $d = 256$, it is about 256, while other scores are around $\pm 16$. The model starts out sure that every token repeats itself, and the starting loss is far above 8.318. With standard deviation 0.02 the effect is tiny at the start, but nothing stops it from growing.

The fix is to put a function between the lookup and the output, so that $h$ is not $e_i$. Even one layer breaks the symmetry. In a transformer that function is the whole stack of blocks. Tying is a good idea *because* there is always something in between.

## 8. Give it a longer past

Now the step that the table could not take. Look up the vectors of the last $c$ tokens, join them end to end into one vector of $c \cdot d$ numbers, and pass that through a small network:

$$
h = W_2\, \text{GELU}(W_1 [e_{t-c}; \dots; e_{t-1}]), \qquad z = E h
$$

GELU is a smooth version of ReLU (course 5). This is close to the model of Bengio and others (they used tanh), with tying added.

![Four tokens are looked up in the embedding table, joined into one vector of 1,024 numbers, passed through two matrices, and compared with the same table to give one score for each of 4,096 tokens.](../images/first-network.svg)

Follow the sizes: 4 times 256 numbers go in, 256 come out, and the table that read the tokens also scores the next one. This is the first whole language model of the course. The transformer of lesson 6.8 keeps the bottom and the top of this picture. It replaces only the two matrices in the middle.

The parameters grow with $c$ slowly, not as $V^c$:

| Model | Parameters, $V = 4{,}096$, $d = 256$, hidden 1,024 |
|---|---|
| Count table, 1 token of past | 16,777,216 (counts) |
| Window of 1 | 1,048,576 + 262,144 + 262,144 = 1,572,864 |
| Window of 4 | 1,048,576 + 1,048,576 + 262,144 = 2,359,296 |

Going from 1 to 4 tokens of past adds 786,432 parameters. A count table with 4 tokens of past would need $1.2 \times 10^{18}$ cells.

This model still has a fixed window. It cannot use "Lily" from two sentences back unless she is in the last $c$ tokens. And it treats position 1 and position 4 with separate weights, so a word that moves one place looks new. Attention, in lesson 6.6, fixes both.

## 9. Build it

All three models are a few lines each:

```python
class TableLM(nn.Module):
    context = 1
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.zeros_(self.table.weight)
    def forward(self, x):                          # x: [B, 1]
        return self.table(x[:, -1])                # [B, V]

class WindowLM(nn.Module):
    def __init__(self, vocab_size, d_model, context, hidden):
        super().__init__()
        self.context = context
        self.embed = nn.Embedding(vocab_size, d_model)
        self.up = nn.Linear(context * d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        nn.init.normal_(self.embed.weight, std=0.02)
    def forward(self, x):                          # x: [B, context]
        joined = self.embed(x).flatten(1)          # [B, context * d]
        h = self.down(F.gelu(self.up(joined)))     # [B, d]
        return h @ self.embed.weight.T             # [B, V]
```

`TableLM` uses an embedding with $V$ columns, so its "vector" is a whole row of logits. It starts at zero, so its starting loss is exactly $\ln V$. `WindowLM` reuses `self.embed.weight` for the output: that is the tying. The file also has `DirectTiedLM`, the tied model with nothing in between from the optional part of section 7.

The training data is one long list of token ids. A training example is a position $t$: the input is the $c$ tokens before it, and the target is the token at $t$.

```python
def windows(ids, positions, context):
    offsets = torch.arange(-context, 0)
    return ids[positions[:, None] + offsets], ids[positions]
```

For position 10 and context 4, the input is the tokens at 6, 7, 8 and 9, and the target is token 10. This is the shift by one from lesson 6.2, written once and used everywhere. A test that is worth writing: for a tiny list such as `[0, 1, 2, 3, 4, 5]`, check by eye that each input is the four numbers just before its target.

Training picks random positions, takes a step of Adam (lesson 2.21), and lowers the learning rate in a straight line to zero over the run. Every few hundred steps it measures perplexity on the tuning stories. Seeds fix both the starting weights and the positions drawn, so a run can be repeated.

## 10. The lab: does the neural model agree with the counts?

You need the data from lesson 6.2 and the tokenizer from lesson 6.3.

> Run it yourself: `python code/neural_bigram_lab.py data/TinyStories-train.txt data/TinyStories-valid.txt --steps 5000`

Without a GPU, start with `--steps 500 --seeds 1` to see that everything works. The lines for the direct tied model ("tied, nothing between") belong to the optional part of section 7.

**What is compared.** On the same token ids, and the same three piles of text as lesson 6.2 (fit, tune, validate):

1. Count tables with four values of $\alpha$, from `bigram_perplexity`.
2. `TableLM`, a table learned by gradient descent.
3. `DirectTiedLM`, tied with nothing in between (optional).
4. `WindowLM` with 1 and with 4 tokens of past.

The learning rates are settings, chosen once and stated in the code, not tuned on validation. Each neural model is trained with 3 seeds, so you can see how much a result moves by chance.

**How to read each result.**

- **Starting loss.** Every model prints it. All should be close to 8.318. If one is not, stop and find out why before you read anything else.
- **The learned table against the counts.** These are the same model fitted two ways, so they *should* agree. Compare the learned table with the count table at the $\alpha$ that did best on the tuning stories.
  - *Close:* the training loop, the shift and the loss are all correct. This is the main check of the lab.
  - *The learned table is clearly worse:* look at the dev curve. If it was still falling at the end, the model is undertrained. Rare rows get few updates in 5,000 steps. If it fell and then rose, it learned the training pairs too well. That is the zero problem of lesson 6.2 coming back: an unsmoothed table also gives rare pairs too little.
  - *The learned table is clearly better than every count table:* stopping early acts as a kind of smoothing that differs from add-alpha, so a small gain is possible. A large gain means the two did not see the same data. Check that first.
- **Tied with nothing in between (optional).** Read its curve against the window of 1. Section 7 predicts it will be worse. If it is not, ask why the symmetry did not hurt on this data.
- **Window of 1 against the learned table.** Same past, fewer parameters, and a rank of at most 256. If it is about as good, the bottleneck cost little. If it is worse, the table's extra detail was real.
- **Window of 4 against window of 1.** This is the first test in the course of whether more past helps. Compare the gap with the spread over seeds. A gap smaller than that spread is not a result.

## 11. Where it breaks

**The window is fixed.** `WindowLM` with $c = 4$ sees exactly four tokens. "Lily" from two sentences back is out of reach, just as for the bigram. Making $c$ large makes $W_1$ large, $c \cdot d \times$ hidden, and each position still has its own weights.

**Positions do not share.** The weights that read the token at distance 1 are separate from the weights at distance 2. A pattern learned at one distance must be learned again at the other. Attention computes its weights from the tokens themselves, so the same weights work at every distance.

**Training costs more than counting.** The count table needed one pass. The neural table needs thousands of steps to reach the same place. We pay that price for flexibility, not for a better bigram.

**Tying needs care (optional, section 7).** As section 7 showed, tying with nothing in between gives a symmetric model that likes to repeat. With a real network in between it is a good default. The saving matters most when the embedding is a large share of the model, as in ours.

## Exercises

**1. By hand.** Repeat section 5 with learning rate 2 instead of 1. What are the new logits and the new loss? (Answer: logits $[-1/3, 1/3]$, $p_0 = 1/(1 + e^{2/3}) = 0.3392$, loss $-\frac{1}{3}\ln 0.3392 - \frac{2}{3}\ln 0.6608 = 0.63659$, just above the best possible, 0.63651. The step nearly lands on $p = [1/3, 2/3]$.)

**2. The starting loss.** A model has $V = 50{,}257$. What should its starting loss be? (Answer: $\ln 50{,}257 = 10.825$.)

**3. Count parameters.** How many parameters does `WindowLM` have with $c = 8$ and the other settings unchanged? (Answer: $1{,}048{,}576 + 8 \cdot 256 \cdot 1{,}024 + 1{,}024 \cdot 256 = 1{,}048{,}576 + 2{,}097{,}152 + 262{,}144 = 3{,}407{,}872$.)

**4. Break it on purpose.** In `windows`, return `ids[positions - 1]` as the target, so the model is asked for the last input token. Predict the starting and final loss, then run 200 steps and check. (Answer: it still starts near 8.318, because the weights are random, then falls towards zero, because the answer is in the input. A loss that falls this fast is a warning, not a success.)

**5. Untie it.** Give `WindowLM` its own output matrix. Train both versions for the same steps with 3 seeds. Is the difference larger than the spread over seeds? How many parameters did you add? (Answer: one $4{,}096 \times 256$ matrix, 1,048,576.)

**6. Harder: the symmetric model (optional, section 7).** Prove that the logit matrix $E E^\top$ of `DirectTiedLM` is symmetric with no negative eigenvalues. (Answer: $(EE^\top)^\top = EE^\top$, and $x^\top E E^\top x = \|E^\top x\|^2 \geq 0$ for any $x$.) Then find a pair of tokens in TinyStories where $p(b \mid a)$ and $p(a \mid b)$ from the count table are very different, and say why no tied direct model can match both.

## Check yourself

<details>
<summary>What is an embedding, in one sentence?</summary>

A table with one learned vector per token, read by looking up the token's row.
</details>

<details>
<summary>A new model with V = 4,096 starts at a loss of 0.5. What is wrong?</summary>

Not a leak alone: random weights cannot use an answer they are shown. Check how the loss is averaged, and whether trained weights were loaded. If the model is tied and strongly favours repeating its input, check the shift too.
</details>

<details>
<summary>Why does a table trained by gradient descent end up at the counts?</summary>

The gradient for each row is zero exactly when the predicted probabilities equal the share of each next token in the data, which is count divided by row total.
</details>

<details>
<summary>(Optional, section 7.) Why does tying work in a transformer but fail with nothing in between?</summary>

With nothing in between the scores are e_j · e_i, which is symmetric and favours repeating the same token. A network in between computes a new vector from the past, so the scores no longer have to be symmetric.
</details>

## Summary

- An embedding is a row lookup. Logits are one score per next token, and softmax turns them into probabilities.
- The next-token loss is cross-entropy, the same NLL as lesson 6.2, so the trained number is the reported number.
- A new model should start at a loss of $\ln V = 8.318$. Far above means a bad start; far below means a wrong sum or weights that are not new. A leak shows as a loss that falls too fast.
- A table trained by gradient descent finds the counts. Vectors and a network make the model small, let tokens share, and let it see further back.
- Tying the input and output vectors saves 1,048,576 parameters here. (Optional, section 7: it only works with a function in between.)

**Next: [6.5 Word Vectors](05-word-vectors.md).** Our embedding table learned something about words on the way. We train one on purpose, and see what it knows and where it must fail.

## Further reading

- Bengio, Ducharme, Vincent and Jauvin, [*A Neural Probabilistic Language Model*](https://www.jmlr.org/papers/v3/bengio03a.html) (2003). Learned word vectors and a window of past words, the model of section 8.
- Press and Wolf, [*Using the Output Embedding to Improve Language Models*](https://arxiv.org/abs/1608.05859) (2016). Weight tying.
- [PyTorch `cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html). Note that it takes logits, not probabilities.
