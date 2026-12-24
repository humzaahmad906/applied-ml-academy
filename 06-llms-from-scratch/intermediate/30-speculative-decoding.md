# 6.30 Speculative Decoding and Multi-Token Prediction

A large model writes one token, reads all its weights again, and writes the next. Speculative decoding lets a small model guess a few tokens ahead, and the large model checks them all at once. Done right, the text has exactly the same distribution as before, and arrives sooner.

By the end you will be able to:

- write the accept rule, and prove that it does not change the output
- work out how many tokens you get per call of the large model
- decide whether a draft model is worth its cost
- explain multi-token prediction, and how it gives a model its own draft
- test an implementation, for greedy text and for sampled text

**You need:** [lesson 6.12](../beginner/12-kv-cache.md) for the KV cache, [lesson 6.11](../beginner/11-decoding.md) for sampling. **Time:** about 2 hours with the lab.

The code is [`code/speculative_lab.py`](../code/speculative_lab.py). Only its functions were checked, on toy models.

## 1. The problem

To write 128 tokens, a model runs 128 times. Each run reads all the weights from memory and does very little arithmetic with them (lesson [6.28](28-quantised-inference.md)).

Reading a prompt is different. All tokens go through in one run, and the weights are read once. The output has one row of logits for *each* position: what the model expects after token 1, after token 2, and so on. When writing, we normally use only the last.

So if someone hands us a guess for the next four tokens, one run tells us what the large model thinks about all four. **Checking many tokens costs about as much time as writing one**, as long as memory is the limit.

Two names:

- the **target** is the large model whose text we want
- the **draft** is a small, fast model that guesses `k` tokens ahead

### The simple rule, and how it fails

Which guesses do we keep? For greedy text it is easy: keep a guess if it is the token the target would pick, and stop at the first miss.

For sampled text it is not. Say the target gives three tokens the chances $p = [0.6,\ 0.3,\ 0.1]$ and the draft gives them $q = [0.4,\ 0.5,\ 0.1]$. We draw a token from $q$. When do we keep it?

A rule that sounds fair: keep it with chance $p/q$, at most 1. If we reject it, draw a new one from $p$. Follow the numbers:

- Token 1 is drafted with chance 0.4 and always kept, since $0.6 / 0.4 > 1$. Token 2 is drafted with 0.5 and kept with $0.3/0.5 = 0.6$, which makes 0.3. Token 3 is drafted with 0.1 and always kept.
- So a guess is kept with chance $0.4 + 0.3 + 0.1 = 0.8$. In the other 0.2 of cases we draw from $p$.

Token 1 now appears with chance $0.4 + 0.2 \times 0.6 = 0.52$. It should be 0.6. Token 2 appears with $0.3 + 0.2 \times 0.3 = 0.36$ instead of 0.3. The draft's taste leaks into the text. Each sample looks fine. You would only see it by counting.

## 2. The rule that works

The replacement was wrong. After a rejection we must not draw from $p$, but from **what is still missing**:

$$
\text{accept } x \text{ with chance } \min\left(1, \frac{p(x)}{q(x)}\right), \qquad
\text{else draw from } \frac{\max(0,\ p(x) - q(x))}{\sum_y \max(0,\ p(y) - q(y))}
$$

In our example $p - q = [0.2,\ -0.2,\ 0]$. Only token 1 is missing something, so every rejection becomes token 1. Now token 1 appears with $0.4 + 0.2 = 0.6$, token 2 with 0.3, and token 3 with 0.1. That is $p$, exactly.

![Bars for p and q, with the accepted, rejected and missing parts](../images/accept-and-resample.svg)

### The proof

The picture works for any $p$ and $q$. Take one token $x$. There are two ways it can come out.

**It was drafted and kept.** The chance is $q(x) \times \min(1,\ p(x)/q(x)) = \min(q(x),\ p(x))$.

**Something was rejected, and $x$ was the replacement.** The chance that *any* guess is kept is the sum of the first case over all tokens:

$$
\alpha = \sum_y \min(p(y),\ q(y))
$$

So a rejection happens with chance $1 - \alpha$. Now look at the sum under the replacement rule. Since $\max(0, p - q) = p - \min(p, q)$, it adds up to $1 - \alpha$, the same number. They cancel:

$$
(1 - \alpha) \times \frac{p(x) - \min(p(x), q(x))}{1 - \alpha} = p(x) - \min(p(x),\ q(x))
$$

Add the two cases: $\min(p, q) + p - \min(p, q) = p(x)$. The draft has disappeared from the result.

**Several tokens.** At each position, the target's chances depend on the tokens before it. We only get to position 2 if the guess at position 1 was kept, so the text before it is settled. The same proof then holds at position 2, with $p$ and $q$ given that text. By the chain rule (lesson [6.2](../beginner/02-bigram-model.md)), the whole text has the right distribution.

**A free token.** If all `k` guesses are kept, the target's run also gave a row of logits for the position *after* them. We draw one more token from it. So every round gives at least 1 token and at most $k + 1$.

**Greedy** is a special case: $p$ and $q$ are lists with a single 1. The rule becomes: keep if both agree, else take the target's token.

The proof does *not* need a good draft. With a bad one the text is as good, only slower. The rule comes from [Leviathan and others](https://arxiv.org/abs/2211.17192) and [Chen and others](https://arxiv.org/abs/2302.01318).

## 3. How many tokens per round?

The number $\alpha = \sum \min(p, q)$ is the **acceptance rate**. It is 1 when the two models agree fully, and 0 when they share no token. Another way to write it is $1 - \frac{1}{2}\sum |p - q|$. In our example: $1 - 0.5 \times (0.2 + 0.2) = 0.8$.

Suppose every guess is kept with the same chance $\alpha$, no matter what happened before. We always get one token from the target. We get the first guess with chance $\alpha$, the second only if both are kept, so $\alpha^2$, and so on:

$$
\text{tokens per round} = 1 + \alpha + \alpha^2 + \dots + \alpha^k = \frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

With $k = 4$ guesses:

- $\alpha = 0.8$: $(1 - 0.8^5)/0.2 = (1 - 0.32768)/0.2 = 3.36$ tokens
- $\alpha = 0.4$: $(1 - 0.4^5)/0.6 = (1 - 0.01024)/0.6 = 1.65$ tokens

There is a ceiling. Even with endless guessing, $\alpha = 0.8$ gives $1/(1 - 0.8) = 5$ tokens per round.

Real text is not this even. The formula is for planning.

## 4. Is it faster?

Guessing takes time too. Let $c$ be the time of one draft step divided by the time of one target run. A round has `k` draft steps and one target run, so it costs $1 + kc$. Plain decoding gets one token for a cost of 1. So:

$$
\text{speed-up} = \frac{1 + \alpha + \dots + \alpha^k}{1 + kc}
$$

| | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| $\alpha = 0.8$, $c = 0.05$ | 1.71 | 2.22 | 2.80 | 3.09 |
| $\alpha = 0.8$, $c = 0.45$ | 1.24 | 1.28 | 1.20 | 0.94 |
| $\alpha = 0.4$, $c = 0.05$ | 1.33 | 1.42 | 1.37 | 1.19 |
| $\alpha = 0.4$, $c = 0.45$ | 0.97 | 0.82 | 0.59 | 0.36 |

- **It can make things slower.** The last row loses at every `k`.
- **More guesses are not always better.** Each extra guess costs the same and is kept less often.
- **The acceptance rate must be higher than the cost ratio.** With $k = 1$ the speed-up is $(1 + \alpha)/(1 + c)$, which is above 1 only if $\alpha > c$. If one guess does not pay, more will not either, because later guesses are kept even less often.

**Our own models.** The target has 6 layers and 5,868,800 weights. A draft with 2 layers has 2,655,488, because both models need a full token table. If time follows the bytes read, $c = 2{,}655{,}488 / 5{,}868{,}800 = 0.45$. That is a poor ratio. Even with an acceptance rate of 0.8, the best we could hope for is 1.28.

So our model is a good place to *test* the method, and a bad place to profit from it. In the paper by Leviathan and others, the draft was usually about 100 times smaller than the target, and $c$ was below 0.05.

## 5. Build it

The rule itself is short:

```python
def residual(p, q):
    left = (p - q).clamp(min=0)
    return left / left.sum() if left.sum() > 0 else p

def verify(p, q, drafted, rng):
    """p [k + 1, V] from the target, q [k, V] from the draft -> (accepted count, one more token)."""
    for i, token in enumerate(drafted):
        if torch.rand(1, generator=rng).item() * q[i, token] >= p[i, token]:
            return i, draw(residual(p[i], q[i]), rng)
    return len(drafted), draw(p[len(drafted)], rng)
```

"Keep with chance $p/q$" means: draw $u$ between 0 and 1, and keep if $u < p/q$. We write it as $u \times q < p$, so there is no division.

The loop:

```python
while len(ids) < end:
    length = len(ids)
    drafted, q = [], []
    for _ in range(min(k, end - length - 1)):             # leave room for the extra token
        q.append(probabilities(small.read(ids + drafted)[-1], temperature))
        drafted.append(draw(q[-1], rng))
    rows = big.read(ids + drafted)[-(len(drafted) + 1):]  # one call checks all of them
    p = probabilities(rows, temperature)
    accepted, extra = verify(p, q and torch.stack(q), drafted, rng)
    ids += drafted[:accepted] + [extra]
    big.forget(length + accepted)
    small.forget(length + accepted)
```

`big` and `small` are models with a KV cache. `read` feeds only the tokens that the model has not seen yet. Three details matter.

**1. The cache must forget.** The target has read all `k` guesses, so its cache holds keys and values for the rejected ones too. If they stay, the next tokens pay attention to words that are not in the text. `forget` cuts the cache back:

```python
def forget(self, keep):
    if keep < self.seen:
        self.cache = [(k[:, :, :keep], v[:, :, :keep]) for k, v in self.cache]
        self.seen = keep
```

**2. The rows are shifted by one.** The row at the last settled token judges the *first* guess. That is why we take the last $k + 1$ rows, and not the last $k$.

**3. The same settings on both sides.** `p` and `q` must be the exact chances after temperature and any other cut. `q` must also be the list the guess was really drawn from. If the draft uses top-p and `q` does not say so, the proof no longer holds.

### Test it

Greedy text is easy to test: it must be equal to the target's own, token for token. `check` does this for several values of `k`.

But greedy equality says nothing about the replacement rule, because greedy text never needs it. The wrong rule of section 1 would pass. So `check` also builds a toy target with three tokens, whose chances for every three-token text can be worked out exactly. It draws 20,000 texts and compares the counts with those chances. **Write this second test for any sampler you build.**

> Run it yourself: `python speculative_lab.py check` (from `code/`). It needs no data.

## 6. Multi-token prediction

A separate draft model must be found, trained and kept in memory. **Multi-token prediction** (MTP) trains the large model to guess ahead by itself. At each position it learns to predict not only the next token but also the one after it. A 2024 paper by [Gloeckle and others](https://arxiv.org/abs/2404.19737) did this with several output heads side by side. No head knows what the others guessed. That is a weakness. After "I live in", the next two tokens may be "New York" or "San Francisco". Two heads that do not talk to each other can say "New Francisco".

[DeepSeek-V3](https://arxiv.org/abs/2412.19437) makes the guesses in order. One extra block takes two inputs: the hidden state $h_i$ of the main model at position $i$, and the embedding of the *next* token $t_{i+1}$. Then it predicts $t_{i+2}$:

$$
h'_i = M\,[\text{RMSNorm}(h_i);\ \text{RMSNorm}(\text{Emb}(t_{i+1}))], \qquad
\text{logits for } t_{i+2} = \text{Head}(\text{Block}(h'))_i
$$

The brackets join the two vectors, and $M$ brings them back to the normal width. The embedding and the output head are shared with the main model. In code:

```python
class MTPModule(nn.Module):
    def forward(self, hidden, next_token, rope):
        x = torch.cat((self.norm_hidden(hidden), self.norm_token(next_token)), dim=-1)
        return self.block(self.merge(x), rope)[0]
```

The easy mistake is the shift, which `mtp_loss` in the script handles. Take the text "Once upon a time there":

| Position | State has read | Extra input | Main model learns | MTP learns |
|---|---|---|---|---|
| 1 | Once | upon | upon | a |
| 2 | Once upon | a | a | time |
| 3 | Once upon a | time | time | there |

The extra input is the token that the main model is trying to predict. For the MTP block that is not cheating, because its own answer is one step further. If you shift its target by one too few, it only has to copy its input, and its loss drops close to zero. **A very low MTP loss is a bug, not a success.**

The two losses are added, with a weight $\lambda$. If the main loss is 2.0, the extra loss is 2.6 and $\lambda = 0.3$, the total is $2.0 + 0.3 \times 2.6 = 2.78$. DeepSeek-V3 used one extra token, with $\lambda = 0.3$ for the first 10 trillion training tokens and 0.1 for the remaining 4.8 trillion.

**What it costs.** For our modern model, the extra block has 803,328 weights, the matrix $M$ has $256 \times 512 = 131{,}072$, and the two norms have 512. That is 934,912, or 16% more to train. In a model with 60 layers, one more is little.

**What it gives.** During training, each position gives a second signal. The authors' first aim was a better main model, and you may throw the block away afterwards. Or you keep it as a draft.

### The model as its own draft

This is called **self-speculation**. The main model runs, gives $h_i$, and picks $t_{i+1}$. The MTP block takes both and guesses $t_{i+2}$. The next run of the main model checks that guess and, at the same time, gives the token after it.

The accept rule and the proof do not change. The DeepSeek-V3 report states an acceptance rate of 85% to 90% for the second token, and 1.8 times as many tokens per second. That fits our formula: with one guess, a round gives $1 + \alpha$ tokens, so the ceiling is 1.85 to 1.90.

## 7. Other ways to guess

Any source of guesses will do, since the proof covers them all.

| Draft | How it guesses | Choose it when |
|---|---|---|
| Small model | Its own next token | A small model with the same tokenizer exists |
| MTP block | From the target's hidden state | The model was trained with one |
| [Medusa](https://arxiv.org/abs/2401.10774) | Extra heads side by side, several candidates checked as a tree | You can train heads, but not the model |
| [EAGLE](https://arxiv.org/abs/2401.15077) | A small network predicts the target's next hidden state | You can train a small add-on, or find one |
| Copying from the prompt | Looks for the last few words earlier in the text, and copies what followed | The answer repeats the input: summaries, code edits |

The last one needs no model, so $c$ is almost 0, and it pays even at a low acceptance rate. Try it first if your answers quote their input.

One warning. Some tools offer a looser accept rule, such as Medusa's "typical acceptance", which keeps guesses that are likely *enough*. That is faster, but no longer the same distribution. Ask which rule is switched on.

## 8. Another road: fill in the blanks

Everything so far writes from left to right. A **diffusion language model** does not. It is trained to repair a text in which some tokens were covered.

**Training.** Pick a share between 0 and 1 at random, cover that share of the tokens with `[MASK]`, and predict the covered ones. Attention may look both ways. **Writing** starts with blanks only. The model guesses all of them at once, keeps the surest guesses, covers the rest again, and repeats. [LLaDA](https://arxiv.org/abs/2502.09992) trained a model of 8 billion parameters like this from scratch.

Why not keep all guesses in the first pass? Say two blanks follow "I live in", and the truth is "New York" with chance 0.6 and "San Francisco" with 0.4. Each blank gets its own list: New 0.6, San 0.4, and York 0.6, Francisco 0.4. Fill both at once, and the halves do not match in $0.6 \times 0.4 + 0.4 \times 0.6 = 48\%$ of cases. Fill one, look again, then fill the other, and they always match. It is the "New Francisco" problem of section 6. **More tokens per pass means more clashes. More passes means less speed.**

**Blocks.** Newer models write one block of blanks at a time, from left to right ([block diffusion](https://arxiv.org/abs/2503.09573)). Finished blocks go into a KV cache, and the text can have any length.

[DiffusionGemma](https://arxiv.org/abs/2608.00146) (July 2026) was made from a finished left-to-right model, Gemma 4 26B A4B. It works on blocks of 256 tokens. It starts from *random* tokens in place of masks, so a word can still change until its block is done. Its report gives about 20 tokens per pass, and a pass that takes 3.2 times as long on the GPU as a pass for one token. So expect a gain of about $20 / 3.2 \approx 6$ over plain decoding. For one user on one H100 it reports 1,479 tokens per second, against 303 for the starting model with MTP.

The same report shows the price. On the maths test AIME 2026 it scores 69.1, the starting model 88.3. On LiveCodeBench it is 69.1 against 77.1. And from around 32 users at once, the left-to-right model has the higher total throughput, for the reason in section 11.

So keep the difference in mind. Speculative decoding gives you the *same* model, faster. A diffusion model is *another* model, and needs its own quality test. Try one when a single user is waiting and speed matters more than the last points of quality.

## 9. The tools at work

In Transformers, you pass the draft to `generate`:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM-1.7B"
model = AutoModelForCausalLM.from_pretrained(name, dtype="auto")
draft = AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM-135M", dtype="auto")
inputs = AutoTokenizer.from_pretrained(name)("Hugging Face is", return_tensors="pt")

model.generate(**inputs, assistant_model=draft, do_sample=False, max_new_tokens=60)
model.generate(**inputs, prompt_lookup_num_tokens=5, max_new_tokens=60)   # copy from the prompt
```

For models that carry MTP blocks there is `use_mtp=True`. A draft model and MTP work for one text at a time, not for batches ([Transformers docs](https://huggingface.co/docs/transformers/main/en/assisted_decoding)).

For a server, vLLM takes the same choice as a setting ([docs](https://docs.vllm.ai/en/latest/features/speculative_decoding/)):

```bash
vllm serve XiaomiMiMo/MiMo-7B-Base \
    --speculative-config '{"method": "mtp", "num_speculative_tokens": 1}'
```

(Both pages checked 23 December 2026.)

## 10. The lab

**What is compared.** Plain decoding (`k = 0`) against `k` = 1, 2, 4 and 8, with a 6-layer target and a 2-layer draft. Both are trained on the same tokens. Plain decoding runs through the same loop, to be fair.

**On which data.** The first 32 tokens of 50 validation stories, continued by 128 tokens. Once greedy, once at temperature 1.

**Which scores.** Acceptance rate, tokens per target call, and tokens per second. For greedy text it also counts how many continuations differ from the plain ones.

Run it yourself, from `code/`, with the data and tokenizer of lesson [6.10](../beginner/10-training-loop.md) in `../data`:

```bash
python speculative_lab.py train --layers 6 --out ../runs/target.pt
python speculative_lab.py train --layers 2 --out ../runs/draft.pt
python speculative_lab.py lab --target ../runs/target.pt --draft ../runs/draft.pt
```

First look at the texts that differ. It should be none, or very few. One run over five tokens and five runs over one token add numbers in a different order, so the last digits can differ and flip a near tie. One such text is rounding. Many are a bug, most likely in `forget`.

| You see | It means |
|---|---|
| Tokens per call grow with `k`, tokens per second do not | The draft costs too much. Section 4 predicted this for our sizes |
| Tokens per call are above the formula | Easy guesses come in groups: after one is kept, the next is more likely to be kept |
| Tokens per call are below the formula | Guesses further ahead are worse. Use a smaller `k` |
| The acceptance rate falls as `k` grows | Later guesses are only checked when the earlier ones were kept, but all count as proposed. Expected |
| It is slower at every `k` | Compare $\alpha$ at `k = 1` with 0.45. If it is higher, the overhead of the loop is what costs you |

The reported acceptance rate is accepted divided by *proposed*, so the $\alpha$ of the formula is the one at `k = 1`.

## 11. Where it breaks

**1. A busy server.** The method spends spare arithmetic to save reading. With many users in a batch, one read of the weights already serves many tokens, and there is little spare arithmetic. Then rejected guesses take time away from other users. Measure at your real load.

**2. Different tokenizers.** The rule compares $p$ and $q$ token by token, so the two vocabularies must match.

**3. A draft that no longer fits.** You fine-tune the target and keep the old draft. The text stays correct, but the acceptance rate drops, and with it the speed. Log that rate.

**4. Same seed, other text.** Sampled text will not match plain sampling with the same seed, because random numbers are used in a different order. Equal *distribution* is the promise, not equal text.

## Exercises

**1. By hand.** Let $p = [0.5,\ 0.5,\ 0]$ and $q = [0.2,\ 0.3,\ 0.5]$. Find the acceptance rate and the replacement chances. (Answer: $\alpha = 0.2 + 0.3 + 0 = 0.5$. The missing parts are 0.3 and 0.2, so the chances are $[0.6,\ 0.4,\ 0]$.)

**2. Speed.** With $\alpha = 0.9$, $k = 3$ and $c = 0.1$, what is the speed-up? (Answer: $1 + 0.9 + 0.81 + 0.729 = 3.439$ tokens for a cost of 1.3, so 2.65.)

**3. Break it.** Change `residual` to return `p`, the wrong rule of section 1. Which checks should fail, and which cannot notice? (Answer: the hand example and the counting test fail. All greedy tests still pass. `check` stops at the first failure, so remove the hand example to reach the others.)

**4. Harder: a draft without a model.** Write a draft that finds the last two tokens earlier in the text and proposes what followed. It has no real $q$. Use a list with a 1 at the guessed token. What does the accept rule become? (Answer: keep the guess with chance $p$ of that token.) Compare its acceptance rate with the 2-layer draft on stories, and then on a text that repeats itself.

## Check yourself

<details>
<summary>Why does a bad draft not make the text worse?</summary>

The accept rule keeps a guess only as often as the target would have chosen it, and replacements fill in exactly what is missing. A bad draft is rejected more often, so it costs speed and not quality.
</details>

<details>
<summary>Why is it wrong to draw the replacement from p?</summary>

Tokens the draft likes too much have already had their full share through accepted guesses. Drawing from p gives them a second helping.
</details>

<details>
<summary>Your acceptance rate is 0.7 and the server is slower than before. How can that be?</summary>

The cost ratio is too high, k is too large, or the batch is so big that arithmetic is the limit and checking is no longer almost free.
</details>

## Summary

- Checking many tokens takes about as long as writing one, while memory is the limit.
- Accept with chance $\min(1, p/q)$, and replace from $\max(0, p - q)$. The output then follows the target exactly, whatever the draft.
- A round gives $(1 - \alpha^{k+1})/(1 - \alpha)$ tokens for a cost of $1 + kc$. It can only pay if $\alpha > c$.
- Multi-token prediction trains one more block to guess the token after next. It adds a training signal and gives the model its own draft.
- Diffusion models fill many blanks per pass and repair them over several passes. They can be faster, but there is no promise of equal text.
- Test greedy text for equality *and* sampled text by counting.

**Next: [6.31 Project 3: A Small Inference Engine](31-project-inference-engine.md).** You know how a server loads a model, packs its cache, shrinks its weights and guesses ahead. Now build one that serves many requests at once and writes exactly the text that one-at-a-time decoding writes.

## Further reading

- Leviathan and others, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) (2022). Section 3 has the cost formula.
- Chen and others, [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) (2023). The same rule, published soon after.
- DeepSeek-AI, [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437) (2024). Section 2.2 for MTP.
