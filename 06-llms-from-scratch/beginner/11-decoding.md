# 6.11 Choosing the Next Token

The model from lesson 6.10 reads a text and returns 4,096 scores, one for each token that could come next. It does not write anything. *We* write, by choosing one token, adding it to the text, and asking again. The rule for choosing is called **decoding**, and the same model can sound broken or sensible depending on it.

By the end you will be able to:

- explain why always taking the best token leads to loops
- show with a coin why the most likely text is not a typical text
- work out beam search, min-p and the repetition penalty by hand
- say in which order the rules are applied (and, optional, why two programs with the same settings can differ)
- measure repetition, and compare decoders fairly

**You need:** [lesson 6.10](10-training-loop.md). [Lesson 7.3](../../07-llm-applications/beginner/03-reliable-output.md) works out temperature and top-p by hand, and we only recall them here. **Time:** about 2 hours with the lab.

The code is [`code/sampling_lab.py`](../code/sampling_lab.py). The full lab has not been run yet, so this lesson gives no measured results.

```bash
python code/sampling_lab.py check      # small tests, no model needed
```

## 1. The best token, again and again

The obvious rule is to take the token with the highest score every time. This is **greedy** decoding. Try it on the simplest model we have, a bigram table, where the next token depends only on the last one. Suppose these are the most likely followers:

| After | Best next token |
|---|---|
| the | dog |
| dog | and |
| and | the |

Start with "the" and you get: the dog and the dog and the dog and ... forever.

This is no accident of our example. With greedy decoding, the next token is a fixed function of the current one. There are only $V$ different tokens. After at most $V$ steps some token must come back, and from there everything repeats exactly.

A transformer sees more than one token, so the argument is weaker: the text in front of it keeps growing, and the state never repeats exactly. But something else happens. Models learn that text which has repeated will repeat again, as in lists, songs and refrains. [Holtzman and others](https://arxiv.org/abs/1904.09751) (2019) measured this on GPT-2: each time a phrase is repeated, the model gives it a *higher* chance of coming once more. Greedy decoding always takes the most likely token, so once it is in the loop it has no way out.

## 2. Is the most likely text what we want?

Perhaps greedy just searches badly, and the truly most likely text would be good. A coin shows why not.

A coin gives heads with chance 0.6. We throw it 10 times. Which exact sequence is the most likely? Ten heads:

$$
0.6^{10} = 0.0060
$$

Every other sequence is less likely. And yet you would be surprised to see it. Real sequences have about six heads. There are 210 sequences with exactly six, and together they have a chance of 0.25.

So the single most likely sequence is one that almost never happens. Look at it per throw, using $-\ln p$, the surprise:

- ten heads: $-\ln 0.6 = 0.51$ per throw
- a typical sequence: $-(0.6 \ln 0.6 + 0.4 \ln 0.4) = 0.67$ per throw

The most likely sequence is *less surprising than a real one normally is*. Language works the same way. People use an unexpected word every few words, because a sentence with no surprise carries no news. Text chosen for the highest chance is flat and repeats itself, and a better search only finds flatter text.

This gives us a test for later. **Good decoding should produce text about as surprising to the model as real text is.** Not less, and not more.

## 3. Beam search

There are tasks where we do want the most likely text. In translation, the input fixes most of the content, and only a few outputs are right. There, greedy has a different weakness: it cannot see that a good first step may lead to a poor second one.

![A tree with two steps, where the best path starts with the second-best token](../images/beam.svg)

The best first token is A, with 0.5. But after A the best next token has only 0.4, so the pair has $0.5 \times 0.4 = 0.20$. After B, with 0.4, comes a token with 0.9: $0.4 \times 0.9 = 0.36$. Greedy ends with 0.20 and never knew about 0.36.

**Beam search** keeps the best $b$ unfinished texts instead of one. At each step it extends all of them by every token, and keeps the best $b$ of the results. With $b = 2$ it keeps A and B after the first step, and finds 0.36 after the second. With $b = 1$ it is greedy decoding.

We add logarithms instead of multiplying chances, because a product of hundreds of small numbers becomes zero in a computer:

```python
live, done = [(0.0, [])], []
for _ in range(max_new):
    logp = next_logprobs([ids for _, ids in live])                       # [B, V]
    total = logp + torch.tensor([score for score, _ in live]).unsqueeze(1)
    best = total.flatten().topk(min(width, total.numel()))
    grown = []
    for score, flat in zip(best.values.tolist(), best.indices.tolist()):
        row, token = divmod(flat, logp.shape[1])
        ids = live[row][1] + [token]
        (done if token == end_id else grown).append((score, ids))
    live = grown
    if not live:
        break
```

The table `total` has $B \times V$ entries. We flatten it to find the best ones, and `divmod` turns a place in the flat list back into a beam and a token.

### Beams like short texts

Each new token multiplies the chance by something below 1, so a longer text always scores lower. Compare two finished texts:

- one token with chance 0.2: $\ln 0.2 = -1.61$
- six tokens with chance 0.7 each: $6 \ln 0.7 = -2.14$

The short one wins, although every step of the long one was much more certain. The usual repair is to divide by the length: $-1.61$ against $-0.36$, and now the long one wins.

This problem is real. [Stahlberg and Byrne](https://arxiv.org/abs/1908.10090) (2019) searched exactly for the most likely translation of each sentence in a test set. For more than half of the sentences, the model's favourite was the *empty* translation. Ordinary beam search worked better because it failed to find it.

So use a small beam for tasks with nearly one right answer. For stories and chat, section 2 applies: a wider beam searches harder for the wrong thing. It also costs $b$ times as much.

## 4. Sampling, and the long tail

If real text is a *draw* from the distribution, let us draw. Turn the scores $z_i$ into chances with softmax and pick token $i$ with chance $p_i$.

For a perfect model this would be exactly right. Ours is not perfect, and its mistakes gather in the tail. There are thousands of tokens that make no sense at a given place, each with a tiny chance. Suppose they have 2% together (an example value). Over 200 tokens, the chance of picking at least one is

$$
1 - 0.98^{200} = 0.98
$$

Almost every text gets a nonsense token. And the model then has to continue from it.

So we cut the tail. The question is where.

**Temperature** divides the scores by $T$ before the softmax. Below 1 it favours the leaders, above 1 it flattens. It cuts nothing.

**Top-k** keeps the $k$ most likely tokens.

**Top-p** goes down the list until the chances add up to $p$, and drops the rest.

**Min-p** keeps every token with a chance of at least $m$ times the chance of the *best* token.

### Min-p by hand

Four tokens have scores 2, 1, 0 and -1. Softmax gives 0.644, 0.237, 0.087 and 0.032. With $m = 0.1$ the limit is

$$
0.1 \times 0.644 = 0.064
$$

The first three pass, and the last one is out. Share the chances out again and they become 0.665, 0.245 and 0.090.

### When do the rules differ?

Compare them at a place where the model is sure and at one where it is not.

| | Sure: 0.95, 0.03, 0.01, 0.01 | Unsure: ten tokens with 0.10 each |
|---|---|---|
| Top-k, $k = 3$ | keeps 3, two of them poor | keeps 3, drops 7 that are just as good |
| Top-p, $p = 0.9$ | keeps 1 | keeps 9, drops one for no reason |
| Min-p, $m = 0.1$ | keeps 1 | keeps all 10 |

Top-k uses a fixed *count*, and the right count changes at every step. After "Once upon a" there is one good token. After "Her name was" there are hundreds. Top-p and min-p both adapt.

### What min-p really does (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Write the rule with scores. Token $i$ stays if $p_i \ge m\,p_{\max}$. Both chances have the same sum below the line, so it cancels:

$$
\frac{e^{z_i/T}}{e^{z_{\max}/T}} \ge m
\quad\Longleftrightarrow\quad
z_i \ge z_{\max} - T \ln \frac{1}{m}
$$

So min-p keeps every token whose score is within a fixed distance of the best one. For $m = 0.1$ and $T = 1$ the distance is $\ln 10 = 2.30$. Our scores are 0, 1, 2 and 3 below the best, so three stay.

Now look at the $T$ in the formula. At $T = 2$ the distance is 4.61, and all four tokens stay. That is what happens if the temperature is applied *first*. If the cut comes first, the distance is 2.30 whatever the temperature.

| At $T = 2$, $m = 0.1$ | Tokens kept | Chance of the last token |
|---|---|---|
| Temperature first, then cut | 4 | 0.102 |
| Cut first, then temperature | 3 | 0 |

**The same settings, two different samplers.** This is not only theory. In `transformers` the temperature comes before the cuts. In `llama.cpp` it is the last step by default ([options](https://github.com/ggml-org/llama.cpp/blob/master/tools/completion/README.md), checked 23 December 2026). If you move settings from one to the other at a high temperature, you get a different result.

### Is min-p better?

The [paper](https://arxiv.org/abs/2407.01082) that introduced it (ICLR 2025) reports better quality and diversity than top-p, mainly at high temperatures. A [later study](https://arxiv.org/abs/2506.13681) (Schaeffer and others, 2025) went through the same evidence, including the ratings by people, and concluded that it does not support this. When each method got the same amount of tuning, min-p did not come out ahead.

The table above is a sound reason to *like* the rule. It does not prove that readers prefer its texts. Treat min-p and top-p as two reasonable choices, tune each with equal effort, and test on your own task.

## 5. The repetition penalty

A cruder tool against loops is to lower the score of every token that already appeared. The usual rule comes from the [CTRL paper](https://arxiv.org/abs/1909.05858) (2019), which suggested a penalty $\theta$ of about 1.2 with greedy decoding. It divides the score by $\theta$.

Dividing goes wrong for a negative score: $-2 / 1.2 = -1.67$ is *higher* than $-2$, so the token would be rewarded. Libraries therefore use two cases:

$$
z_i \leftarrow
\begin{cases}
z_i / \theta & \text{if } z_i > 0 \\
z_i \times \theta & \text{if } z_i \le 0
\end{cases}
$$

### It depends on something meaningless

Softmax has a useful property: adding the same number to all scores changes nothing. Scores of 2 and 1 give the same chances as -1 and -2. Only the gap counts.

The penalty breaks this. Say both tokens have appeared, and $\theta = 1.25$:

| Scores | After the penalty | Gap | Chance of the first |
|---|---|---|---|
| 2, 1 | 1.6, 0.8 | 0.8 | 0.690 |
| -1, -2 | -1.25, -2.5 | 1.25 | 0.777 |

The two rows describe the *same* prediction (0.731 for the first token), and the penalty treats them differently. Its strength depends on where a model happens to put its zero. So a value that works for one model tells you little about the next.

It also depends on size. With $\theta = 1.2$, a score of 10 loses 1.67, which divides its weight by $e^{1.67} = 5.3$. A score of 2 loses 0.33, which divides it by 1.4. The tokens the model is surest about are hit hardest.

And some tokens *should* repeat. A story about Lily needs "Lily", "the" and the full stop many times. After enough text, the penalty pushes the model away from all of them.

So use it only when you see loops, keep it close to 1, and look at the damage. A loop often has a cause that is worth fixing first: a small or undertrained model, a wrong prompt format, or greedy decoding where sampling would do.

## 6. Put it in one function

```python
def filtered_probs(logits, temperature=1.0, top_k=None, top_p=None, min_p=None,
                   repetition_penalty=1.0, history=()):
    logits = logits.detach().float().cpu().clone()
    if repetition_penalty != 1.0 and len(history) > 0:
        seen = torch.tensor(sorted(set(history)))
        old = logits[seen]
        logits[seen] = torch.where(old > 0, old / repetition_penalty, old * repetition_penalty)
    if temperature == 0:
        return F.one_hot(logits.argmax(), len(logits)).float()

    logits = logits / temperature
    if top_k is not None:
        smallest_kept = logits.topk(min(top_k, len(logits))).values[-1]
        logits[logits < smallest_kept] = -torch.inf
    if top_p is not None:
        probs, order = logits.softmax(-1).sort(descending=True, stable=True)
        before = probs.cumsum(-1) - probs              # total of the more likely tokens
        drop = before >= top_p
        drop[0] = False                                # never drop everything
        logits[order[drop]] = -torch.inf
    if min_p is not None:
        probs = logits.softmax(-1)
        logits[probs < min_p * probs.max()] = -torch.inf
    return logits.softmax(-1)
```

`sample_next` calls this and draws one token with `torch.multinomial`. Four details matter:

- **`clone()`**. Without it, we would change the model's own output.
- **`set(history)`**. A token that appeared five times is punished once.
- **`before`, not the running total.** A token stays if the tokens *above* it do not yet reach $p$. Comparing the total that includes the token itself would drop the one that crosses the line. With $p = 0.5$ and a best token of 0.644, nothing would be left.
- **On the CPU, with its own generator.** The same seed then gives the same draws on every machine, as long as the scores agree.

`python code/sampling_lab.py check` tests each rule on our four scores. It also draws 20,000 tokens and compares how often each one came with its chance. Test every sampler this way: a wrong one still produces fluent text.

## 7. The lab: six decoders

**Compared.** Greedy, greedy with a penalty of 1.2, a beam of 4, plain sampling at temperature 1, top-p 0.9 and min-p 0.1. The model is the one you trained in lesson 6.10.

**Prompts.** The first 32 tokens of 50 validation stories. Each decoder continues each prompt by up to 96 tokens, with the same seed per prompt. One more row, printed first, is the **real story**, the only fair target we have.

**Scores.**

- **Distinct-n:** different n-grams divided by all n-grams. By hand, for the text 1 2 1 2 1 and $n = 2$: the pairs are 12, 21, 12, 21. Two different ones out of four gives 0.5.
- **Loops:** the share of texts that end with one block repeated at least three times.
- **Surprise:** the average $-\ln p$ the model gives to the text at temperature 1, compared with the same number for the real story.

**Keeping it honest.** Distinct-n falls as a text gets longer, because common words come back. So we compare only texts with the full 96 tokens, and print how many there were. If a decoder often ends early, its row rests on a different and smaller group, so say so when you report it.

> Run it yourself: `python code/sampling_lab.py --data-dir data`

Before you look, write down which decoders you expect to be *less* surprising than the real stories, and which more.

| You see | It means |
|---|---|
| Greedy and beam have low surprise, low distinct-4 and many loops | The trap of section 2, on your own model |
| Greedy does not loop | Possible: these stories are simple, and 96 tokens is short. Try longer texts before you conclude anything |
| The penalty removes the loops, but distinct-1 is above the real stories | It pushed out words that should repeat. Read those texts |
| Plain sampling has a higher surprise than the real stories | The tail is being drawn. Cutting should bring it down |
| Top-p and min-p look the same | At these settings they cut nearly the same tokens. This is a normal outcome |

A row close to the real stories in all columns is a good sign, not proof. A text can have perfect statistics and make no sense. So the lab also prints three prompts with all continuations. Read them without looking at the names, and mark the first place where each one goes wrong.

## 8. The tool at work

In `transformers`, the settings go into `generate`:

```python
model.generate(**inputs, max_new_tokens=100, do_sample=True,
               temperature=0.8, top_p=0.9, top_k=0)
```

Two defaults surprise people (read in version 5.27.1):

- `do_sample` is `False`. If you set a temperature and forget `do_sample=True`, you get greedy decoding, with a warning.
- If you do sample, **`top_k` is 50 unless you say otherwise.** Someone who thinks they compare plain sampling with top-p has top-k in both. `top_k=0` switches it off.

A model can also ship its own defaults in `generation_config.json`. `llama.cpp` lists `--top-k 40` and `--min-p 0.05` as its defaults. So write down *all* settings with every result, also the ones you did not set.

Where to start:

| Task | Start with | Why |
|---|---|---|
| Pulling out fields, labels, short facts | Greedy | One right answer, and the same output each time |
| Translation by a model built for it | Small beam, divided by length | Few right answers, and search helps |
| Stories, chat | Temperature 0.7 to 1 with top-p or min-p | Text needs some surprise |
| Many different tries, then pick the best | Temperature near 1 | Equal tries are worth nothing (lesson 6.41) |

## 9. Where it breaks

**1. No end.** If the model never picks `<|endoftext|>`, the text runs until your limit. Always set one. Remember also that a repetition penalty applies to the end token if it is in the history.

**2. Comparing models with different decoders.** A better decoder can hide a worse model. When you compare models, fix the decoder. Better, compare their loss, which needs no decoder at all.

**3. Tuning by reading three samples.** With sampling, three texts differ by luck. Use many prompts and several seeds.

**4. Decoding cannot add knowledge.** It chooses among what the model offers. If every likely token is wrong, no setting will help.

## Exercises

**1. By hand (optional, section 4).** The scores are 3, 1.5, 0.5 and 0, and $T = 1$. Which tokens does min-p keep for $m = 0.1$? And for $m = 0.05$? Use the distance rule. (Answer: the distances are 0, 1.5, 2.5 and 3. For 0.1 the limit is 2.30, so two stay. For 0.05 it is $\ln 20 = 2.996$, so three stay, and the last one is just outside.)

**2. By hand.** After A (0.6), the best next token has 0.5. After B (0.3), it has 0.9. After C (0.1), it has 1.0. Which pair does greedy find, and which does a beam of 2? (Answer: both find A, with $0.30$. B reaches 0.27. A beam does not always change the result.)

**3. A coin again.** Heads has chance 0.8, and you throw 5 times. How likely is the most likely sequence? How likely is exactly one tail? (Answer: $0.8^5 = 0.328$, and $5 \times 0.8^4 \times 0.2 = 0.410$. Five heads is the most likely *single* sequence, but one tail somewhere is more likely.)

**4. Explain.** You run greedy decoding with top-p 0.9 and then with top-p 0.5. What changes? (Answer: nothing. Both keep the best token, and greedy takes it.)

**5. Harder: block repeats.** Write a rule that forbids any token that would complete a 4-gram already in the text. Add it to the lab. Does it stop the loops? Then find a prompt where it does harm. (Hint: names of three or four tokens, and "Once upon a time" said twice.)

## Check yourself

<details>
<summary>Why does a better search not cure flat, repeating text?</summary>

Because the search is not the problem. The most likely text really is flat. Real text is a typical draw, and it contains surprises.
</details>

<details>
<summary>The model is nearly certain of one token. What do top-k 40 and min-p 0.1 do?</summary>

Top-k keeps 39 poor tokens as well. Min-p keeps only those with at least a tenth of the best chance, which is probably just the one.
</details>

<details>
<summary>Two programs use temperature 1.5 and min-p 0.1, with the same model. Why can the texts differ in style? (optional)</summary>

One may apply the temperature before the cut and the other after it. With the temperature first, more tokens pass the cut.
</details>

## Summary

- A model gives chances. The decoder turns them into text, and it can ruin a good model.
- Greedy decoding and wide beams look for the most likely text, which is less surprising than real text and tends to repeat.
- Sampling needs a cut in the tail. Top-k uses a fixed count. Top-p and min-p follow how sure the model is.
- Min-p keeps the scores within a fixed distance of the best one. The order of temperature and cut changes that distance. (Optional, section 4.)
- A repetition penalty is a blunt tool. Its strength depends on the model's zero point.
- Compare decoders with real text, at equal length, on many prompts, and write down every setting.

**Next: [6.12 The KV Cache](12-kv-cache.md).** Our writing loop reads the whole story again for every new token. We will stop that, and prove that the text does not change.

## Further reading

- Holtzman and others, [*The Curious Case of Neural Text Degeneration*](https://arxiv.org/abs/1904.09751) (2019). Top-p, and the measurements behind section 1.
- Stahlberg and Byrne, [*On NMT Search Errors and Model Errors*](https://arxiv.org/abs/1908.10090) (2019). A short paper on what exact search finds.
- Schaeffer and others, [*Min-p, Max Exaggeration*](https://arxiv.org/abs/2506.13681) (2025). Worth reading for how to check a claim about samplers.
- Welleck and others, [*Neural Text Generation with Unlikelihood Training*](https://arxiv.org/abs/1908.04319) (2019). Attacks repetition in training and not in decoding.
