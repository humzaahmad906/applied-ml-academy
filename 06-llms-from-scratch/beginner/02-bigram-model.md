# 6.2 Counting: the Bigram Model

A language model answers one question, over and over: given the text so far, what comes next? Everything in this course exists to answer that question a little better.

We start with the simplest model that can answer it at all: a table of counts. No neural network, no training loop. You can check it by hand, and it gives us the score that every later model must beat.

By the end you will be able to:

- turn "what comes next" into a probability for a whole text
- build a bigram model by counting, and prove that counting is the best fit
- repair the zeros in the table, and tune how strongly to repair them
- measure any next-token model with **perplexity**, by hand and in code

**You need:** NumPy arrays (lesson 1.11), conditional probability (lesson 2.9), and logarithms. **Time:** about 2 hours with the lab.

The code is in [`code/bigram_lab.py`](../code/bigram_lab.py).

## 1. The problem

Here is the start of a children's story:

> Once upon a tim

You know the next letter. How would a program know?

The lazy program gives every possible symbol the same chance. With 256 symbols (all the values of one byte), each gets 1/256. That is a real model, just a bad one. It thinks a "z" after "tim" is as likely as an "e". It ignores two things that any pile of English text shows:

1. **Some symbols are more common than others.** "e" is common and "z" is rare.
2. **The next symbol depends on the one before.** After "q" there is nearly always a "u". After a space, "u" is not special at all.

A model that uses only fact 1 is a **unigram** model. A model that uses fact 2 looks at pairs, so it is a **bigram** model. That is the one we build.

A **token** is the unit that a model reads and writes. Here it is a letter or a byte. Lesson 6.3 builds better tokens, and the maths does not change. The set of all possible tokens is the **vocabulary**, and we write its size as $V$.

## 2. The probability of a whole text

A model that predicts the next token also gives a probability to a whole text. The link between the two is the **chain rule of probability**. (It shares its name with the chain rule for derivatives, but it is a different rule.)

For a text of tokens $x_1, x_2, \dots, x_n$:

$$
p(x_1, \dots, x_n) = p(x_1)\; p(x_2 \mid x_1)\; p(x_3 \mid x_1, x_2) \cdots p(x_n \mid x_1, \dots, x_{n-1})
$$

Read $p(x_3 \mid x_1, x_2)$ as "the chance of the third token, given the first two". This is not an approximation. It is the definition of conditional probability, used $n-1$ times. So a program that is perfect at the next token is perfect at whole texts.

The hard part is the condition. The last factor depends on *everything* before it. A table with one row for each possible past of $k$ tokens needs $V^k$ rows. With the 4,096 tokens that we use in this course:

| Tokens of past we keep | Rows in the table | Numbers in the table (rows x 4,096) |
|---|---|---|
| 0 (unigram) | 1 | 4,096 |
| 1 (bigram) | 4,096 | 16,777,216 |
| 2 (trigram) | 16,777,216 | 68,719,476,736 |

The trigram table, at 4 bytes a number, would take about 275 GB. Worse, to fill a row we must *see* that past in our data many times, and nearly all rows would stay empty. So the bigram model pretends that only the last token matters:

$$
p(x_t \mid x_1, \dots, x_{t-1}) \approx p(x_t \mid x_{t-1})
$$

This is a **Markov assumption**. It is false for real language, and section 9 shows how it hurts. The rest of the course removes it without paying for $V^k$ rows.

## 3. Fill the table by counting

Go through the training text once. For each token $a$ and the token $b$ that follows it, add one to a counter $c(a, b)$. Then turn each row into probabilities by dividing by the row total $n_a = \sum_b c(a, b)$:

$$
p(b \mid a) = \frac{c(a, b)}{n_a}
$$

This is common sense. It is also the *best* table, and it is worth seeing why, because in lesson 6.4 a neural network lands on the same answer.

**Best means: the table that gives the training text the highest probability.** This is maximum likelihood (lesson 2.13). Take one row, for one past token $a$, and write $p_b$ for its entries. In the probability of the whole text, the factor $p_b$ appears once for each time $b$ followed $a$. Taking the log turns the product into a sum:

$$
\text{log probability from row } a = \sum_b c(a, b) \ln p_b
$$

We want to push this up while keeping $\sum_b p_b = 1$. Imagine moving a tiny amount of probability from one token to another. Adding a little to $p_b$ gains $c(a,b)/p_b$ per unit, because that is the derivative of $c \ln p$. At the best point no move can help, so this gain must be the same for every token:

$$
\frac{c(a, b)}{p_b} = \lambda \quad\Rightarrow\quad p_b = \frac{c(a, b)}{\lambda}
$$

The entries must add up to 1, so $\lambda = n_a$. That is the counting rule. One pass over the data gives the exact optimum. (Note that $n_a$ counts the times $a$ was *followed by something*. For the last token of the data that is one less than the times it appears, so the code sums the row.)

## 4. The zeros

Train on the tiny text `ababac`. Its pairs are ab, ba, ab, ba, ac. So the table is:

| Past | next a | next b | next c | Row total |
|---|---|---|---|---|
| a | 0 | 2 | 1 | 3 |
| b | 2 | 0 | 0 | 2 |
| c | 0 | 0 | 0 | 0 |

Now ask for `abb`. The pair "bb" has 0/2, so the whole text gets probability zero. We saw two examples of what follows "b" and declared the rest *impossible*. The row for "c" is worse: 0/0, no answer at all. One zero factor makes the whole product zero, however good the other million factors are.

### Add-alpha smoothing

The fix is to pretend that we saw every possible pair a few extra times. Add a small number $\alpha$ to each cell:

$$
p(b \mid a) = \frac{c(a, b) + \alpha}{n_a + \alpha V}
$$

The bottom grows by $\alpha V$ because we added $\alpha$ to each of the $V$ cells in the row. Without that, the row would no longer add up to 1. With $\alpha = 1$ this is called **add-one** or Laplace smoothing.

For our toy table with $V = 3$ and $\alpha = 1$:

| Past | next a | next b | next c |
|---|---|---|---|
| a | 1/6 | 3/6 | 2/6 |
| b | 3/5 | 1/5 | 1/5 |
| c | 1/3 | 1/3 | 1/3 |

No zeros, and the row for "c" now says "I do not know" by giving everything the same chance.

### What alpha really does

Rewrite the formula. Let $\lambda_a = n_a / (n_a + \alpha V)$. Then

$$
p(b \mid a) = \lambda_a \cdot \frac{c(a, b)}{n_a} + (1 - \lambda_a) \cdot \frac{1}{V}
$$

Multiply out to check. So smoothing mixes two models: the counts and the uniform guess. $\lambda_a$ is the trust in the counts, and it grows when the row has been seen often.

This shows a trap: $\alpha V$ depends on the vocabulary. Take a row with $n_a = 100$, where one token followed 50 times. The raw estimate is 0.5.

- With $V = 4{,}096$ and $\alpha = 1$: we added 4,096 made-up counts to 100 real ones. The trust is $100/4{,}196 = 0.024$, and the estimate falls to $51/4{,}196 = 0.012$. We threw the data away.
- With $\alpha = 0.01$: we added 40.96. The trust is $100/140.96 = 0.71$, and the estimate is $50.01/140.96 = 0.355$.

Add-one is fine for three letters and terrible for 4,096 tokens, so $\alpha$ must be tuned. If we later compare a transformer with an add-one bigram, part of the win is only a badly set baseline. **Give the baseline a fair chance, or beating it means nothing.**

## 5. One number for "how good": perplexity

The natural score is the probability the model gives to text it has not seen. Used directly it has two problems. It gets too small: if each token gets 0.1, a text of 400 tokens gets $10^{-400}$, which a 64-bit float stores as exactly zero. And a long text always gets less than a short one. So we add logs and take the mean for each token.

That is the **negative log-likelihood**, or NLL. For one token it is $-\ln p$. Think of it as surprise: $p = 1$ gives 0, and $p = 0.01$ gives 4.6. Over $N$ predictions:

$$
\text{NLL} = -\frac{1}{N} \sum_{t=1}^{N} \ln p(x_t \mid \text{past})
$$

This is the cross-entropy between the text and the model (lesson 2.22), and it is "the loss" that every model in this course is trained to push down. The unit is **nats**, because we use the natural log. A loss in nats is hard to feel, so we undo the log:

$$
\text{perplexity} = e^{\text{NLL}}
$$

Test it on the uniform model. Every surprise is $\ln V$, so the perplexity is $V$. So perplexity 20 means as unsure, on average, as picking from 20 equally likely tokens. Lower is better, and 1 is perfect.

Perplexity is also the geometric mean of $1/p$, which shows how it treats disasters. Take four predictions:

- All four have $p = 0.5$: the perplexity is 2.
- Three have $p = 0.5$ and one has $p = 0.0001$: the product of the $1/p$ values is $2 \times 2 \times 2 \times 10{,}000 = 80{,}000$, and its fourth root is 16.8.

One confident mistake in four took the score from 2 to 16.8. Being sure and wrong costs far more than being unsure.

## 6. Work one out by hand

Train on `ababac` with add-one smoothing, so we use the second table of section 4. Test on `abac`.

The test text has four tokens, but only **three predictions**. Nothing comes before the first "a", so our model has nothing to say about it.

| Prediction | Probability | Surprise $-\ln p$ |
|---|---|---|
| b after a | 3/6 = 0.5000 | 0.6931 |
| a after b | 3/5 = 0.6000 | 0.5108 |
| c after a | 2/6 = 0.3333 | 1.0986 |

The surprises add up to 2.3026. The mean is $2.3026 / 3 = 0.7675$ nats. The perplexity is $e^{0.7675} = \mathbf{2.154}$.

Check: the product of the probabilities is $0.5 \times 0.6 \times 0.3333 = 0.1$, and the cube root of $1/0.1$ is $10^{1/3} = 2.154$.

The uniform model scores 3 here. Better than a guess, but three predictions prove nothing.

## 7. Build it

A dictionary loop works but is slow on tens of millions of tokens. The NumPy trick is to give each pair $(a, b)$ one number, $a \cdot V + b$, its position when you read the table row by row. Then `np.bincount` counts the pairs:

```python
def bigram_counts(ids, vocab_size):
    ids = np.asarray(ids, dtype=np.int64)
    pair_codes = ids[:-1] * vocab_size + ids[1:]
    counts = np.bincount(pair_codes, minlength=vocab_size * vocab_size)
    return counts.reshape(vocab_size, vocab_size)
```

`ids[:-1]` and `ids[1:]` side by side are "this token" and "the next token". You will see this shift by one in every language model you train, and getting it wrong is a common bug. The table for $V = 4{,}096$ holds 16.8 million counts of 8 bytes, about 134 MB. For 100,000 tokens it would be 80 GB, and you would store only the pairs that occur.

The score:

```python
def bigram_nll(counts, ids, alpha):
    ids = np.asarray(ids, dtype=np.int64)
    left, right = ids[:-1], ids[1:]
    vocab_size = counts.shape[0]
    row_totals = counts.sum(axis=1)
    top = counts[left, right] + alpha
    bottom = row_totals[left] + alpha * vocab_size
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.log(top / bottom)

def bigram_perplexity(train_ids, val_ids, vocab_size, alpha=1.0):
    counts = bigram_counts(train_ids, vocab_size)
    return math.exp(bigram_nll(counts, val_ids, alpha).mean())
```

`bigram_nll` keeps the surprise of each token, because the lab groups them by story. Before you trust it, test it on the hand example, with a = 0, b = 1, c = 2:

> Run it yourself: `PYTHONPATH=code python -c "from bigram_lab import *; print(bigram_perplexity([0,1,0,1,0,2], [0,1,0,2], 3))"`

It must agree with section 6. A hand example checked against code beats rereading the code.

A model that gives probabilities can also write. Look up the row of the last token, draw the next one, repeat:

```python
for _ in range(n_tokens):
    row = counts[out[-1]] + alpha
    out.append(int(rng.choice(len(row), p=row / row.sum())))
```

Every language model writes with this loop. Only the step that gives the row changes. Lesson 6.11 picks from the row more cleverly.

## 8. The lab: a baseline on real stories

We use **TinyStories**, short stories in very simple English written by GPT-3.5 and GPT-4 ([dataset page](https://huggingface.co/datasets/roneneldan/TinyStories), checked 23 December 2026, licence CDLA-Sharing-1.0). A small model can learn to write such stories, so the whole course fits on one computer. The training file is about 1.9 GB and the validation file about 19 MB.

```bash
uv pip install numpy huggingface_hub
hf download roneneldan/TinyStories TinyStories-train.txt TinyStories-valid.txt \
    --repo-type dataset --local-dir data
```

Run this from the course folder. The folder `data/` is already in `.gitignore`.

> Run it yourself: `python code/bigram_lab.py data/TinyStories-train.txt data/TinyStories-valid.txt`

**What is compared.** Uniform, unigram, bigram with $\alpha = 1$, and bigram with tuned $\alpha$, on the same validation stories. A token is one byte, plus one id for the end of a story, so $V = 257$.

**How the test stays honest.** There are three piles of text, not two:

1. The first 95% of the training stories fill the table. The script reads 50 MB of them unless you change `--train-mb`.
2. The last 5% choose $\alpha$.
3. The validation file is used once, at the end, for the score.

Picking $\alpha$ on the validation file would make its score a little too good. With one setting that is tiny; with the hundreds of choices behind a real model it is not (lesson 4.3).

**The range.** Tokens in one story are not independent: a story about a dragon says "dragon" many times. So the script redraws whole *stories* with replacement, 1,000 times, and gives the middle 95% of the perplexities. This is the bootstrap of lesson 2.14 with a story as the unit. Redrawing single tokens would give a range far too narrow.

**How to read it.**

- **The uniform row** must say 257. If not, the scoring code is broken.
- **Unigram against uniform** shows what knowing the common bytes is worth. **Bigram against unigram** shows what one token of past is worth.
- **Bigram with $\alpha = 1$ against tuned $\alpha$.** With only 257 tokens and millions of counts, expect little between them. Look at the printed share of pairs that were never seen in training. If it is close to zero, smoothing has almost nothing to repair.
- **The text at the end.** Read it aloud. Pairs of letters should look like English, and whole words should not.

If the bigram is *worse* than the unigram, something is broken: check the shift by one, then that both used the same stories.

**Do it again after lesson 6.3**, which saves a tokenizer with 4,096 tokens:

> Run it yourself: `python code/bigram_lab.py data/TinyStories-train.txt data/TinyStories-valid.txt --tokenizer data/tokenizer.json`

Now smoothing matters, as section 4 predicts, so compare the two bigram rows again. The tuned bigram on 4,096 tokens is **the baseline for the whole course**. A transformer that cannot beat it has learned nothing a table could not.

### Two numbers that you must not compare

Both runs print a perplexity. Do not compare them. Suppose two models give a text exactly the same probability, a total surprise of 12 nats. The text has 12 bytes, or 3 tokens for the second model:

- For each byte: $12/12 = 1$ nat, perplexity $e^1 = 2.7$.
- For each token: $12/3 = 4$ nats, perplexity $e^4 = 54.6$.

Equally good models, perplexities 20 times apart. **Perplexity compares models only if they cut the text the same way.** Lesson 6.20 divides by bytes instead.

## 9. Where it breaks

**It forgets everything but one token.** Read this:

> Lily had a red ball. She loved to play with it. One day, the ball rolled away, and ___

You would say "Lily" or "she", from two sentences back. A bigram sees only "and", and answers with the average of everything that ever follows "and". With infinite data the table becomes the *exact* truth about pairs, and pairs are still not enough. The error comes from the assumption, not the counts.

**A longer past needs more data than exists.** A trigram has 16.8 million rows at $V = 4{,}096$, and each extra token of past multiplies that by 4,096. Most pasts in new text were never seen, so smoothing turns them into a uniform guess. The classic repair is to **back off** to a shorter past, by mixing the tables:

$$
p(c \mid a, b) = \lambda_3\, \hat{p}(c \mid a, b) + \lambda_2\, \hat{p}(c \mid b) + \lambda_1\, \hat{p}(c)
$$

with weights that add up to 1, tuned on held-out text. When add-alpha does not know, it falls back to a uniform guess; this mix falls back to a smaller model that knows something.

**It cannot share what it learns.** This is the deepest problem. Suppose the training text says "the cat sat", "the cat ran" and "the dog sat", but never "the dog ran". You would guess that dogs run too. The table cannot: the rows for "cat" and "dog" are separate lists of numbers, and nothing learned in one reaches the other. To fix this, similar tokens must share numbers, by giving each token a short learned vector. That is lesson 6.4.

| The bigram table is good for | It cannot |
|---|---|
| A baseline that you can trust | Use anything before the last token |
| Checking data and scoring code | Share between similar tokens |
| Finding a model that has learned nothing | Grow to a longer past |

That middle use matters. When your first transformer's loss falls, the bigram tells you whether it learned more than which token follows which.

## Exercises

**1. By hand.** Use the smoothed toy table ($\alpha = 1$). What is the perplexity of the four-token text `abab`? (Answer: the probabilities are 1/2, 3/5 and 1/2. The product is 0.15, and the cube root of 1/0.15 is **1.882**.)

**2. By hand, with a surprise.** Do the same for `acab`. (Answer: c after a is 1/3. The row for "c" was never seen, so a after c is 1/3. b after a is 1/2. The product is 1/18, and the cube root of 18 is **2.621**.) What happens with $\alpha = 0$? (Answer: the row for "c" is 0/0, so there is no answer at all.)

**3. A better score that is not better.** With $\alpha = 0$, `abac` scores the cube root of 4.5, 1.651, beating 2.154. Should we stop smoothing? (Answer: no. Every pair in `abac` was in the training text, so this test never meets a zero. Exercise 2 does.)

**4. Trust.** For $V = 4{,}096$ and $\alpha = 0.01$, how many times must a token be seen before its row gets a trust of at least 0.9? (Answer: $n/(n + 40.96) \geq 0.9$ gives $n \geq 368.64$, so 369 times.)

**5. Build the mix.** Write a byte trigram and mix it with the bigram and unigram as in section 9, with weights tuned on the tuning stories. Does it beat the bigram by more than the range? Read 200 bytes that it writes.

**6. Harder: a paired range.** Change `story_range` to take two lists of surprises and give the range of the *difference* in mean NLL, drawing the same stories for both. Why is it narrower? (Answer: a hard story is hard for both models, so that part cancels. Lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) uses the same idea.)

## Check yourself

<details>
<summary>A model has perplexity 4,096 on a vocabulary of 4,096. What has it learned?</summary>

Nothing. That is the score of a uniform guess. A model can even score worse, if it is confident and wrong.
</details>

<details>
<summary>Would ten times more training text let the bigram use the name "Lily" from two sentences back?</summary>

No. More text makes the counts more exact, but the model only ever looks at the last token. The limit is in the assumption, not in the data.
</details>

<details>
<summary>Why is alpha = 1 fine for 3 tokens and bad for 4,096?</summary>

It adds alpha x V made-up counts to each row. That is 3 in one case and 4,096 in the other, which drowns every row that was not seen many thousands of times.
</details>

<details>
<summary>Someone reports perplexity 12, and yours is 30. Is theirs better?</summary>

You cannot know until you check that the tokenizer and the text are the same.
</details>

## Summary

- A language model gives a probability to the next token. The chain rule turns these into the probability of a whole text, with nothing lost.
- A bigram model keeps one token of past. Counting pairs and dividing by the row total is the exact best fit, so there is nothing to train.
- Smoothing removes the zeros by mixing in a uniform guess. How much it mixes depends on $\alpha V$, so $\alpha$ must be tuned for the vocabulary.
- Perplexity is $e$ to the mean surprise. A uniform guess scores $V$, and it only compares models that use the same tokens.
- The table cannot look further back and cannot share between similar tokens. Those two failures lead to everything that follows.

**Next: [6.3 A Byte-Level BPE Tokenizer](03-bpe-tokenizer.md).** Bytes make long texts, and whole words get stuck on names and emoji. We build the pieces in between.

## Further reading

- Shannon, [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) (1948). Section 3 writes English from letter pairs and word pairs, by hand. It is the origin of this lesson.
- Eldan and Li, [*TinyStories: How Small Can Language Models Be and Still Speak Coherent English?*](https://arxiv.org/abs/2305.07759) (2023). Where our data comes from, and why simple stories suit small models.
- Karpathy, [*Neural Networks: Zero to Hero*](https://github.com/karpathy/nn-zero-to-hero). Lecture 2 builds a bigram model of names with counts.
