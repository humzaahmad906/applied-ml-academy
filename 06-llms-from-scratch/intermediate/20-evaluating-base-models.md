# 6.20 Evaluating a Base Model

You have two language models. On the same test text, model A reaches a loss of 2.0 per token and model B a loss of 1.6. As perplexity, that is 7.39 against 4.95. B looks clearly better.

But the two models use different tokenizers. A cuts the text into tokens of 4 bytes on average, B into tokens of 3 bytes. Once we correct for that, A is the better model. The usual number pointed at the wrong one.

This lesson is about scores for a **base model**, one that only continues text and has not been trained to follow instructions. There are three traps: the unit you divide by, the rule you score with, and test text that the model has already seen.

By the end you will be able to:

- compare models with different tokenizers in bits per byte
- show how a scoring rule can change the winner of a multiple-choice question
- check test text for overlap with training text, and say what the check misses
- read a benchmark table with the right questions in mind

**You need:** perplexity (lesson [6.2](../beginner/02-bigram-model.md)), a tokenizer (lesson [6.3](../beginner/03-bpe-tokenizer.md)), and ranges and paired tests from [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). **Time:** about 2 hours with the lab.

The code is in [`code/eval_lab.py`](../code/eval_lab.py). For the lab you need the checkpoints of projects [6.13](../beginner/13-project-story-model.md) and [6.19](19-project-modern-model.md).

## 1. The unit matters

The loss is the average surprise per token. In lesson 6.2 we took $e^{\text{loss}}$ and called it perplexity: the model is as unsure as if it chose evenly among that many tokens.

The problem is the words *per token*. A tokenizer with long tokens has fewer of them, and each one carries more text, so each is harder to guess. A tokenizer with short tokens gets many easy guesses.

![The same text cut in two ways. Model A pays more per token and less in total](../images/same-text-two-cuts.svg)

The figure shows the way out. The *total* surprise belongs to the whole text. The text is the same for both models, so the totals can be compared.

### Bits per byte

Let $x_1, \dots, x_T$ be the tokens of the text. The total surprise is

$$
S = -\sum_{t=1}^{T} \ln p(x_t \mid x_1, \dots, x_{t-1})
$$

By the chain rule this is minus the log of the probability of the whole sequence. To compare texts of different lengths, divide by something that no tokenizer can change: the number of bytes in UTF-8. Dividing by $\ln 2$ turns nats into bits:

$$
\boxed{\text{bits per byte} = \frac{S}{n_{\text{bytes}} \cdot \ln 2}}
$$

If you only know the loss per token and the average number of bytes per token, it is the same thing:

$$
\text{bits per byte} = \frac{\text{loss per token}}{\text{bytes per token} \times \ln 2}
$$

### The two models by hand

Take a text of 1,200 bytes.

| | Model A | Model B |
|---|---|---|
| Bytes per token | 4 | 3 |
| Tokens in the text | 300 | 400 |
| Loss per token, in nats | 2.0 | 1.6 |
| Perplexity | $e^{2.0} = 7.39$ | $e^{1.6} = 4.95$ |
| Total surprise | 600 | 640 |
| Bits per byte | $\frac{600}{1200 \times 0.6931} = \mathbf{0.721}$ | $\frac{640}{1200 \times 0.6931} = \mathbf{0.769}$ |

A finds the text less surprising, so A is the better model of this text.

The number also has a direct meaning. A compressor that uses a model's probabilities can store a text in about as many bits as its total surprise. Model A needs $600/0.6931 = 866$ bits, about 108 bytes for a text of 1,200. A byte holds 8 bits, so 0.721 bits per byte is about 9% of the original size. A better language model is a better compressor.

### Four conditions

The comparison is only fair if:

1. **The bytes are the same.** Some tokenizers change the text first, for example by lower-casing it or by replacing rare characters with an "unknown" token. Then the model predicts an easier text than the one you count. The byte-level tokenizer of lesson 6.3 loses nothing.
2. **The context is the same.** A model that sees 2,000 tokens back has an easier job than one that sees 256. If that is part of the comparison, say so.
3. **The cuts are the same.** Long texts are split into windows. At the start of each window the model knows nothing, and pays for it.
4. **Special tokens are treated the same.** Our `<|endoftext|>` is part of the model's input, but it is not in the bytes of the story.

## 2. Build it

The heart of the script is one function. It returns the surprise of every token after the first:

```python
for x, y in batches:
    logits, _ = model(x.to(where))
    nll = F.cross_entropy(logits.float().flatten(0, 1), y.to(where).flatten(),
                          reduction="none")
    out.append(nll.cpu())
```

`y` is `x` shifted by one token. `reduction="none"` matters: the default averages, and averages of batches with different sizes cannot simply be averaged again. We keep each value and add them up at the end. `logits.float()` makes sure that the sum is not done in 16 bits.

Then the score is a single line:

```python
def bits_per_byte(model, ids, n_bytes, device=None):
    return token_nll(model, ids, device).double().sum().item() / (n_bytes * math.log(2))
```

Take `n_bytes` from the text: `len(text.encode("utf-8"))`. A common mistake is `len(text)`, which counts characters. For "café" that is 4, but it has 5 bytes.

**Two quick tests.** A model that gives all 8 tokens of a toy vocabulary the same chance has a surprise of $\ln 8$ for each. If each token is one byte, the score must be exactly 3 bits per byte. And the function must return one value less than there are tokens, because nothing predicts the first.

### A range for the difference

Tokens in one story are not independent: a story about a dragon is hard from start to end. So we redraw whole stories, not tokens. For each story we store the total surprise under A and under B, and its bytes. The bootstrap picks stories at random, with repeats, adds up all three, and takes the difference. This is the paired comparison of lesson 7.5, for a ratio instead of an average.

This range covers the luck of the *test text*, not the luck of *training*. For that you need several seeds, as in [Project 2](19-project-modern-model.md).

## 3. What an average hides

Bits per byte is cheap, needs no labels and moves smoothly. It is the right number for following a training run. But look at what it averages.

A text has 1,000 tokens, and one of them is the year in "The first moon landing was in 1969". A weak model gives it a chance of 0.01, a strong one 0.9. The gain on this token is $\ln(0.9/0.01) = 4.50$ nats. Spread over 1,000 tokens, the loss falls by 0.0045. If the loss was 2.0, it is now 1.9955. You would call that noise, yet the model has learned the fact.

The reverse also happens: a model gets better at spaces and common endings, and the loss falls nicely while no fact was learned. To know whether a model can *do* something, we have to test that thing.

## 4. Multiple choice without instructions

A base model does not answer questions. It continues text. But we can still ask it which continuation it finds most likely. Put the question in front, and compare the surprise of each option.

That sounds like one method. It is at least four. Take this start, with three endings:

> The plane could not land because of the ...

The numbers are invented for this example. "Alone" is the surprise of the option without the sentence before it.

| Option | Tokens | Bytes | Surprise after the sentence | Surprise alone |
|---|---|---|---|---|
| " fog" | 1 | 4 | 3.2 | 12.0 |
| " rain" | 1 | 5 | 2.5 | 7.5 |
| " thick morning clouds" | 3 | 21 | 6.0 | 14.0 |

Now score them. Higher is better:

| Rule | fog | rain | clouds | Winner |
|---|---|---|---|---|
| Sum: minus the surprise | -3.2 | **-2.5** | -6.0 | rain |
| Per token | -3.2 | -2.5 | **-2.0** | clouds |
| Per byte | -0.80 | -0.50 | **-0.29** | clouds |
| Against no context: alone minus after | **8.8** | 5.0 | 8.0 | fog |

One model, one question, three winners.

- **Sum** is the probability of the option. It favours short options, because every extra token costs something.
- **Per token** and **per byte** correct for length, and may correct too much. The later tokens of a long option are often easy to guess, and pull its average down. Per token also depends on the tokenizer again. Per byte does not.
- **Against no context** asks how much *more* likely the sentence makes the option. "Rain" is a common word anywhere, so it gets less credit. [Holtzman et al.](https://arxiv.org/abs/2104.08315) study this rule.

There is a different kind of rule too: print the options with letters, and compare only the chance of the tokens A, B, C and D. All options now have the same length, so the length problem is gone. But the model must link a letter to a text, which a small base model may not manage. And you can let the model *write* an answer and search for the letter in it, which also tests whether it follows the format.

### This happens in public

In 2023 the same models got different scores on the same benchmark, MMLU, a set of multiple-choice questions from 57 subjects. [Hugging Face looked into it](https://huggingface.co/blog/open-llm-leaderboard-mmlu) and compared three programs:

| Model | HELM | EleutherAI harness (January 2023) | Original code |
|---|---|---|---|
| llama-65b | 0.637 | 0.488 | 0.636 |
| falcon-40b | 0.571 | 0.527 | 0.558 |

The original code compared the four letters. HELM let the model write the letter. The harness, at that time, scored the letter together with the full text of the answer. With two of the programs llama-65b wins, with the third falcon-40b does. The harness was changed later.

So **a benchmark score belongs to a model *and* a scoring rule.** Never compare two numbers from different papers until you know that both used the same rule.

### Examples in the prompt

A base model often does better when the prompt shows a few solved questions first. This is **few-shot** prompting. The examples show the format, the kind of answer, and how long it is. That adds more choices: which examples, how many, in what order and layout. [Sclar et al.](https://arxiv.org/abs/2310.11324) changed only the format, not the meaning, and saw accuracy differ by up to 76 points for one model. They recommend reporting a range over several formats.

The least you should do: use the same examples, order and layout for all models, fix the seed, and write all of it down.

## 5. Benchmarks wear out

A test is useful while it separates models. When most models score near the top, the differences that remain are noise, and mistakes in the test itself.

Those mistakes are not rare. [Gema et al.](https://arxiv.org/abs/2406.04127) checked MMLU by hand and estimate that 6.49% of its questions have an error. Suppose that share has a wrong label. A model that knows every true answer would then score only about 93.5%. A model at 95% would have to agree with some of the *mistakes*, which is a reason to worry and not to celebrate.

Do the sum before you trust a small gap. With 1,000 questions and 90% correct, the standard error is $\sqrt{0.9 \times 0.1/1000} = 0.0095$. The 95% range is then about 1.9 points in each direction. A lead of one point means nothing, unless you compare question by question.

## 6. Has the model seen the test?

Pretraining data comes from the web. Many benchmarks are on the web too. If a test question was in the training data, the model may remember the answer. This is **contamination**.

How much does it change? Say the true accuracy is 60%, but 20% of the questions were seen in training and are all remembered. The score is $0.2 \times 1 + 0.8 \times 0.6 = 0.68$. Eight points for nothing.

### Counting shared word runs

The usual check looks for **n-grams**, runs of $n$ words, that appear in both texts. If $n$ is small, everything matches: "once upon a time" proves nothing. If $n$ is large, one changed word hides a copy. The [GPT-3 paper](https://arxiv.org/abs/2005.14165) used up to 13 words, and ignored case and punctuation. We do the same.

By hand, with $n = 3$:

- training: "the cat sat on the mat"
- test: "a cat sat on the rug"

The test has four runs: *a cat sat*, *cat sat on*, *sat on the*, *on the rug*. The second and third are also in the training text. The overlap is $2/4 = 0.5$.

```python
def seen_ngrams(train_stories, wanted, n):
    seen = set()
    for story in train_stories:
        seen.update(gram for gram in ngrams(story, n) if gram in wanted)
    return seen
```

The direction is on purpose. We keep the runs of the small *test* set in memory, and read the large training file one story at a time. The other way round, all runs of the training text would have to fit into memory.

### What this check misses

Take a test question of 20 words that was copied into the training data, with only the tenth word changed. It has $20 - 13 + 1 = 8$ runs of 13 words, starting at words 1 to 8. A run that starts at word $s$ covers the words $s$ to $s + 12$. For every $s$ from 1 to 8, that includes word 10. **All eight runs are broken, and the overlap is zero.** One changed word hides the copy completely.

Rewriting on purpose is stronger still. [Yang et al.](https://arxiv.org/abs/2311.04850) trained a 13B model on reworded test questions. It reached scores comparable to GPT-4 on three benchmarks, and n-gram checks miss such rewording.

So a high overlap is a reason to look, and a low overlap is not a proof that the test is clean. The check also errs in the other direction. In the GPT-3 paper, over 90% of some reading tests was flagged, but only the source passages were in the training data, not the questions.

There are other ways to look:

| Method | Needs | Idea |
|---|---|---|
| Compare flagged and clean questions | the training data | If the flagged ones score much higher, memory may be helping |
| Order test ([Oren et al.](https://arxiv.org/abs/2310.17623)) | probabilities only | A model that never saw the test has no reason to prefer the questions in their published order |
| A new copy of the test ([Zhang et al.](https://arxiv.org/abs/2405.00332)) | people to write it | New school maths questions of the same style and difficulty. Some models dropped by up to 8% |

Your own test set can leak in a slower way. Each time you choose a setting because of its score, a little of the test enters your model. Keep a final set, as in lesson 7.5.

## 7. One model, many languages

A model scores 82 on a test in English, 80 in Spanish, 61 in Hindi and 45 in Yoruba (example values). "67 on average" describes none of them. Report each language, and name the worst.

**Is it the model or the translation?** Suppose a model has 80% in English and would have 80% in Hindi, but 8% of the Hindi questions were spoiled in translation. With four options it guesses those. The score is $0.92 \times 0.80 + 0.08 \times 0.25 = 0.756$. More than four points are gone, and the model did nothing wrong. So let speakers of the language read a sample.

**Is it language or culture?** The authors of [Global-MMLU](https://arxiv.org/abs/2412.03304), which covers 42 languages, found that 28% of the MMLU questions need knowledge tied to a culture. Of those about geography, 84.9% are about North America or Europe. A perfect translation still asks about somebody else's world. For the *language* alone, use a test where every language gets the same passage and question, such as [Belebele](https://arxiv.org/abs/2308.16884), with 122 language variants. Then you can compare question by question.

**Bits per byte does not travel.** Article 1 of the Universal Declaration has 170 bytes in English and 499 in Hindi (lesson 6.3). Say a model is equally surprised by both, 200 bits in total. That is 1.18 bits per byte in English and 0.40 in Hindi. Hindi looks three times easier only because its letters take three bytes. Compare two *models* on the same Hindi text, but never two *languages* this way. For languages, compare the total surprise on texts that say the same.

## 8. Arenas: people as the judge

Chat models are often ranked in an **arena**. A person types a question, sees two answers without names, and picks one. The best known is Arena, which started as [Chatbot Arena](https://arxiv.org/abs/2403.04132). Base models do not usually appear there, but you will often see its numbers when a new model is announced.

The votes become a rating $R$ on the scale of chess, **Elo**. The chance that A beats B is

$$
P(\text{A wins}) = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

This is the Bradley-Terry model, which [lesson 6.25](25-post-training-theory.md) uses to turn choices into a reward, with other units: 400 points are odds of 10 to 1.

**By hand.** A has 1,200 and B has 1,100. Then $10^{-100/400} = 0.562$, and A wins with chance $1/1.562 = 0.64$. Now B wins a vote. The classic update moves each side by a step $K$ times the surprise. With $K = 32$ that is $32 \times 0.64 = 20.5$, so A falls to 1,179.5 and B rises to 1,120.5. Had A won, the move would have been only $32 \times 0.36 = 11.5$.

This update depends on the order of the votes. Models do not get tired between votes, so the arena's makers [switched in 2023](https://lmsys.org/blog/2023-12-07-leaderboard) to fitting all votes at once.

**Read a gap as a win rate.** 100 points means 64 wins in 100. 10 points means 51.4 in 100. To tell that from a coin flip, the 95% range must be no wider than 1.44 points to each side, which takes about $(0.98/0.0144)^2 \approx 4{,}600$ votes between the two. So look at the range, not the rank.

What the number does not say:

- **It is taste, not truth.** Long answers with headings and lists win votes, which is why the arena can also [control for style](https://lmsys.org/blog/2024-08-28-style-control). Lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) deals with judges and their habits, and rates your own versions from pairs.
- **They are other people's questions.** Your users may ask something else.
- **Many tries, one shown.** [A 2025 study](https://arxiv.org/abs/2504.20879) counted 27 private variants that one company tested before a release. The best of many noisy scores is too high.

## 9. The tool people use

The [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) from EleutherAI fixes the prompt, the examples and the scoring rule for many tasks (command form checked on 23 December 2026):

```bash
uv pip install "lm_eval[hf]"
lm-eval run --model hf \
    --model_args pretrained=HuggingFaceTB/SmolLM2-135M \
    --tasks hellaswag,wikitext \
    --num_fewshot 0 --limit 100 \
    --output_path results --log_samples
```

SmolLM2-135M is a small base model with an Apache 2.0 licence. HellaSwag asks for the best ending of a short scene.

- `acc` is our "sum" rule. `acc_norm` divides by the length of the option in *characters*, so it is close to our "per byte". The harness reports both for HellaSwag. Quote the name of the metric with the number.
- `wikitext` reports bits per byte, on Wikipedia articles.
- `--limit 100` is for a quick test of the setup.
- `--log_samples` saves every question and answer. Read some. A strange score is often a broken prompt.

## 10. The lab

All commands run from the course folder. `TOK` is `code/project_story_model/data/tokenizer.json`, saved by [Project 1](../beginner/13-project-story-model.md). The script takes the first 1,000 validation stories, unless you change `--stories`.

### Part 1: project 1 against project 2

> Run it yourself: `python code/eval_lab.py bpb --a A_gpt2:0 --b E_gqa:0 --tokenizer TOK --valid data/TinyStories-valid.txt`

`A_gpt2:0` is the GPT-2-style model with seed 0, and `E_gqa:0` the modern one. Both were trained on the same tokens, so the comparison is fair. The output is the bits per byte of each, and the difference A minus B with its range.

| What you see | What it means |
|---|---|
| The whole range is above zero | The modern model describes these stories better |
| The range contains zero | On this text you cannot tell them apart |
| The whole range is below zero | The older design is better here. Report it |
| The other seeds give another picture | The difference is no larger than the luck of training. Show all seeds |

These two share a tokenizer, so perplexity would name the same winner. Bits per byte earns its place when you compare with someone else's model.

### Part 2: is validation in the training file?

> Run it yourself: `python code/eval_lab.py overlap --train data/TinyStories-train.txt --valid data/TinyStories-valid.txt`

This reads the whole training file in plain Python, so it is slow. `--train-stories 100000` gives a faster first look, but then the overlap can only be too low.

Look at the number of stories with more than 90% of their runs found. These are probably copies. Then read the five examples that the script prints. The stories were [written by GPT-3.5 and GPT-4](https://arxiv.org/abs/2305.07759), so some overlap can come from phrases that such models like to repeat, without any copying. Only reading can tell the two apart.

If there are copies, remove those stories and repeat part 1. If the winner changes, the first result was partly memory.

### Part 3: one model, four rules

> Run it yourself: `python code/eval_lab.py endings --a A_gpt2:0 --tokenizer TOK --valid data/TinyStories-valid.txt`

This mixes the last sentence of each story with the last sentences of three other stories. Guessing gives 25%. The script counts the hits for all four rules of section 4.

If the rules differ clearly, you have seen that a score without its rule means little. If all are near 25%, the model does not use the story to choose the ending. Do not pick the best rule and report only that: with four rules, one of them is always the luckiest.

This is a home-made test with a weakness. A wrong ending often names the wrong character, so a model can succeed by matching names.

## 11. Where it breaks

- **Better bits per byte is not a better assistant.** After post-training (lesson 6.25, later in this level), a model may describe web text *worse* and still be far more useful.
- **The test text decides.** A model trained on stories will beat a much larger one on stories, and lose on code. Always name the text.
- **A base model score is not your product's score.** Test the finished system on your own examples (lesson 7.5).

## Exercises

**1. Convert.** Model C has a loss of 1.5 nats per token and 3.5 bytes per token. Model D has 1.9 and 4.6. Which is better? (Answer: C has $1.5/(3.5 \times 0.6931) = 0.618$ bits per byte, D has 0.596. D is better, though its perplexity is higher.)

**2. Overlap.** Training: "one day a big dog ran home". Test: "one day a small dog ran home". What is the overlap for $n = 2$ and $n = 3$? (Answer: the test has the pairs *one day, day a, a small, small dog, dog ran, ran home*, and 4 of 6 are found. Of its five triples only *one day a* and *dog ran home* are found, so 2 of 5.)

**3. Leaked questions.** A model scores 73%. You find that 10% of the questions were in its training data, and assume that it remembers all of them. What is its true accuracy? (Answer: $0.73 = 0.1 + 0.9a$, so $a = 0.70$.)

**4. Your own rule.** In the table of section 4, change one number so that " fog" wins under "sum" too. What does this change mean? (One answer: a surprise of 2.4 after the sentence. The model now finds fog the most likely ending outright.)

**5. Ratings.** Model A beats B in 75 of 100 votes. How many points apart are they? (Answer: the odds are 3 to 1, and $400 \times \log_{10} 3 = 191$ points.)

**6. Harder.** Extend `overlap` so that it also prints the bits per byte of the flagged and of the clean stories. Use `token_nll`. Why is a lower number for the flagged stories not yet proof of memory? (Answer: flagged stories may simply be easier, because they are made of common phrases. Compare with a model that was trained without them.)

## Check yourself

<details>
<summary>Two models have different tokenizers. Why can you not compare their perplexities?</summary>

Perplexity is per token, and their tokens hold different amounts of text. Compare the total surprise per byte.
</details>

<details>
<summary>A paper reports 5 points more than yours on the same benchmark. What do you ask first?</summary>

How it was scored: which rule, how many examples in the prompt, and which layout. Then the number of questions and the range.
</details>

<details>
<summary>Your 13-gram check finds no overlap. Is the test clean?</summary>

You do not know. One changed word can hide a short copy, and reworded questions are not found at all.
</details>

## Summary

- Perplexity depends on the tokenizer. Total surprise divided by bytes and by ln 2 does not, if text, context and cuts are the same.
- An average over all tokens can hide a new skill completely.
- Multiple-choice scores depend on the scoring rule. In our example three rules gave three winners.
- Word-run overlap finds plain copies and misses changed ones. A zero is not a proof.
- Report each language apart. An arena rating is a win rate among its voters, so turn a gap into a percentage before you trust it.
- Write down the rule, the prompt, the number of questions, the range and the test text with every score.

**Next: [6.21 Scaling Laws](21-scaling-laws.md).** You can now score a base model fairly. Every score so far was for one size and one budget. Next we ask how loss changes when both grow, and how to choose a size for a budget.

## Further reading

All opened on 23 December 2026.

- Hugging Face, [*What's going on with the Open LLM Leaderboard?*](https://huggingface.co/blog/open-llm-leaderboard-mmlu) (2023). The full story behind the MMLU table.
- Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) (2020). Section 4 and appendix C treat contamination with care.
- Yang et al., [*Rethinking Benchmark and Contamination*](https://arxiv.org/abs/2311.04850) (2023). Why string matching is not enough.
