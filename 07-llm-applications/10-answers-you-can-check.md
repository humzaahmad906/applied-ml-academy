# 7.10 Answers You Can Check

We gave a small language model a paragraph about Lake Constance and this question:

> How many bodies of water make up the Obersee?

It answered: "The **Obersee** consists of three bodies of water: the Obersee ("upper lake"), the Untersee ("lower lake"), and a connecting stretch of the Rhine, called the Seerhein ("Lake Rhine")."

That reads well. It is wrong. The paragraph says **Lake Constance** consists of those three. The Obersee is one of them. The paragraph does not answer the question at all, and the model did not say so. (We had not told it that it could.) It copied the nearest sentence and changed the subject.

Search did its job here. The failure is in the last step, where text becomes an answer. In this lesson we make that step checkable.

By the end you will be able to:

- write a RAG prompt that asks for citations your code can verify
- write that check, and say exactly what it misses
- measure the two kinds of error in "I don't know", and choose between them
- test whether the position of a passage changes the answer
- handle two documents that disagree

**You need:** lessons 7.3 and 7.4. **Time:** about 2 hours with the lab.

Every result comes from [`code/answers_lab.py`](code/answers_lab.py), and the raw output is in [`code/results/answers_lab.txt`](code/results/answers_lab.txt). The model is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), with half a billion weights and an Apache 2.0 licence. It is weak, so it fails often, which is useful for studying failures. Do not read its scores as the scores of a large model.

```bash
cd code
pip install torch transformers numpy matplotlib nltk
curl -LO https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
python answers_lab.py dev-v2.0.json --parts checker      # seconds, no model
python answers_lab.py dev-v2.0.json --device cpu --parts refuse --per-kind 60
python answers_lab.py dev-v2.0.json --device cpu --parts position --questions 15
python answers_lab.py dev-v2.0.json --device cpu --parts dates
```

These are small runs, sized for a laptop without a GPU. The ranges are wide, and we say so each time.

## 1. The data

[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) is a set of questions about Wikipedia paragraphs, shared under CC BY-SA 4.0. Its special feature is that many questions **have no answer** in their paragraph. People wrote them to look answerable, like the Obersee one. We need that, because real users ask things your documents do not cover.

We take at most one question per paragraph, so no paragraph is counted twice. When we tune something, we tune on some articles and report on other articles, so no topic is on both sides.

An answer counts as **right** if it contains the expected words. This is strict: "recognized" is marked wrong when the label says "recognised".

## 2. The prompt

A RAG prompt has three parts: the rules, the passages, and the question. Here is the whole function:

```python
def build_prompt(question, passages, may_refuse=True, extra=""):
    rules = ["Answer the question using only the passages below.",
             "Write one short sentence, then the number of the passage you used in square brackets, like [1]."]
    if may_refuse:
        rules.append(f"If the passages do not contain the answer, write exactly: {REFUSAL}")
    if extra:
        rules.append(extra)
    numbered = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, start=1))
    return "\n".join(rules) + f"\n\nPassages:\n\n{numbered}\n\nQuestion: {question}"
```

Each choice has a reason:

- **Number the passages.** Then the model can point at one with a few characters, and code can read the pointer.
- **Use small numbers, not real IDs.** A model can copy `[2]` more easily than `doc-7f3a-0091`. Your code keeps the table that turns 2 back into the real document.
- **Fix the exact words of a refusal.** If the model may refuse in its own words, your code has to guess whether it refused.
- **Put the question last**, next to where the answer starts. We did not test this one.

## 3. Citations that code can check

A **citation** is a pointer from a sentence in the answer to the passage that supports it. An unchecked citation is only decoration, because the model writes `[2]` the same way it writes any other text, and can get it wrong the same way.

For each sentence we can check four things without another model:

1. **Is there a citation at all?**
2. **Does the passage exist?** `[11]` is impossible if we sent 10 passages.
3. **Is every number in the sentence also in that passage?** Dates, prices and counts are the facts that hurt most when they are wrong.
4. **Do the words match?** Take the words of the sentence, without common ones such as "the" and "was". What share of them is in the cited passage? We ask for at least 0.6.

**One worked by hand.** The passage is "The bridge opened in 1912 and is 240 metres long." The model writes: "The bridge opened in 1913 and is 240 metres long [1]."

- There is a citation, and passage 1 exists.
- Without common words, the sentence has six words: bridge, opened, 1913, 240, metres, long. Five are in the passage, so the overlap is $5/6 = 0.83$. That passes.
- The numbers are 1913 and 240. 1913 is not in the passage. **Fail.**

Word overlap alone would have let the wrong year through. That is why numbers get their own rule.

`check_citations(answer, passages)` returns one row per sentence, plus `ok`, which is true only when every sentence passes. A refusal is also `ok`, since it claims nothing.

### What does the check catch?

We can test the checker without any model. Take 614 questions with an answer. For each, take the true sentence from its paragraph, hide the paragraph among nine others from the same article, and add the right citation. Then damage the sentence in a known way and see whether the check flags it.

| What we did to a true sentence | Tested | Flagged | 95% range |
|---|---|---|---|
| Nothing | 614 | 0% | 0 to 1 |
| Removed the citation | 614 | 99.8% | 99 to 100 |
| Cited passage 11 of 10 | 614 | 99.8% | 99 to 100 |
| Cited a different real passage | 614 | 99.7% | 99 to 100 |
| Raised the first number by 1 | 205 | 89.8% | 85 to 93 |
| Swapped the answer for another one | 614 | **19.9%** | 17 to 23 |
| Added "not" | 403 | **0.0%** | 0 to 1 |

A raised number slips through when the new number happens to be somewhere else in the passage. The single miss in rows 2 and 3 is a sentence that starts with a quote, "I don't know in what way", which our code takes for a refusal.

The last two rows are the limit of the method. Here is a sentence that passes:

> In the late 17th century, Robert Boyle proved that air is **not** necessary for combustion [6].

The passage says the opposite. The citation exists, points to the right passage, and nearly every word matches. The sentence is still false. **A citation that exists is not the same as a citation that supports the sentence.** Code that compares words cannot see the difference. Checking support is called **faithfulness**. It needs a reader, either a person or a model used as a judge, and lesson 7.11 builds one.

The model does this by itself too. One question was "What was the population density in 1970?" The model answered "[1] The population density was 4,404.5 people per square mile (1,700.6/km²) in 1970." The passage gives that number for **2010**. The year 1970 appears elsewhere in the same passage, so every number passes, and so does the answer.

So use this check for what it does well. It is instant, free, and catches missing, impossible and misplaced citations. It is a first filter, not proof.

## 4. "I don't know" has two kinds of error

A system that may refuse can fail in two ways:

- **Made-up answer:** there is no answer, and it answers anyway.
- **Needless refusal:** the answer is there, and it says "I don't know".

Push one down and the other tends to go up. A system that always refuses never makes anything up, and is useless. So never report one without the other.

### When should it answer?

Give each error a price. A wrong answer costs $c_w$. A needless refusal costs $c_r$. A right answer, or a right refusal, costs nothing. Let $p$ be the chance that the answer we have is right.

- If we answer, we are wrong with chance $1-p$. The expected cost is $(1-p)\,c_w$.
- If we refuse, we lose a good answer with chance $p$. The expected cost is $p\,c_r$.

Answer when answering is cheaper:

$$
(1-p)\,c_w < p\,c_r
$$

Move everything with $p$ to one side: $c_w < p\,(c_w + c_r)$. So

$$
p > \frac{c_w}{c_w + c_r}
$$

**By hand.** If a wrong answer costs as much as 4 needless refusals, answer only when $p > 4/5 = 0.8$. If both cost the same, answer when $p > 0.5$.

The price is a business decision, not a technical one. Ask for it before you tune anything.

### Where do we get p?

We do not have $p$. We have signals that might rise and fall with it. We test two.

**Signal 1: how sure the model sounds.** A model writes one token at a time, and gives each a probability. Average the logs and take the exponential. If three tokens had 0.9, 0.8 and 0.5, then

$$
\exp\left(\frac{\ln 0.9 + \ln 0.8 + \ln 0.5}{3}\right) = \exp(-0.341) = 0.71
$$

**Signal 2: ask first.** In a separate call, show the passage and the question, and ask "Does the passage contain the answer? Reply with only Yes or No." The signal is the log probability of "Yes" minus that of "No". This costs a second model call.

Neither is a true probability. So we do not compare them with 0.8. We try cut-offs on tuning questions, and keep the one with the lowest cost.

## 5. Measured: wrong answers against needless refusals

We used 60 questions to tune, and 120 from other articles to report: 60 with an answer and 60 without. Ranges are in brackets.

| Prompt | Right | Wrong | Needless refusal | Made up, when there is no answer |
|---|---|---|---|---|
| Not allowed to refuse | 60% (47 to 71) | 40% (29 to 53) | 0% (0 to 6) | **100%** (94 to 100) |
| Told it may refuse | 48% (36 to 61) | 35% (24 to 48) | 17% (9 to 28) | **75%** (63 to 84) |

The first three columns are about the 60 questions that have an answer.

The extra line in the prompt helped, and it was not enough. The model still made something up for 45 of the 60 questions it could not answer. The price was 10 needless refusals. A larger model may do better, but we did not test one here.

### Sounding sure means nothing here

How often does each signal give a higher value to a question that has an answer than to one that has not? A coin flip gives 0.5, and a perfect signal gives 1.

| Signal | Score | 95% range |
|---|---|---|
| How sure the answer sounds | 0.51 | 0.40 to 0.61 |
| Ask first, Yes or No | **0.77** | 0.69 to 0.86 |

The first signal is no better than a coin, as far as we can tell. The reason is in the Obersee answer. Its tokens had a typical probability of 0.95, because the model was *copying a sentence*, and copying is easy. The probability tells you the next word was easy to predict. It does not tell you that the sentence answers the question.

![Made-up answers against needless refusals, for both signals](images/10-refusal-trade.svg)

Each line shows every possible cut-off for one signal. Down and to the left is better. The orange line follows the dotted diagonal, which is what refusing at random gives. The blue line bends away from it. At one point on it, 12% of the answerable questions are refused and 52% of the others get a made-up answer. The prompt alone gave 17% and 75%. We chose that point by looking at the test data, so it is a description, not a promise.

### Now put a price on it

We tuned twice on the 60 tuning questions, choosing between both signals, 41 cut-offs for each, and "refuse everything".

**A wrong answer costs 4 refusals.** The best choice on the tuning questions was to refuse everything. That is not a bug. The rule says answer only above $p = 0.8$, and even when the answer is in the passage this model is right just 60% of the time. No cut-off can fix that. At this price, you need a better model, not a better threshold.

**Both errors cost the same.** Now tuning picked the "ask first" signal. On the 120 test questions:

| System | Average cost, 1:1 |
|---|---|
| Not allowed to refuse | 0.700 |
| Told it may refuse | 0.633 |
| Always refuse | 0.500 |
| **Ask first, with a tuned cut-off** | **0.392** |

The cut-off beats the prompt by 0.24 (range 0.13 to 0.35) and beats always refusing by 0.11 (range 0.03 to 0.19). It cut made-up answers to 12% (range 6 to 22). It also refused 53% of the questions it could have answered (range 41 to 65). Whether that is a good trade depends on who is using it.

An honest note: we planned only the 4:1 price, and added 1:1 after we saw that 4:1 meant refusing everything. The cut-off itself was still chosen on the tuning questions.

> NEEDS RUN: `python answers_lab.py dev-v2.0.json --parts refuse --per-kind 200` for narrower ranges (400 test questions, best on a GPU).

## 6. Does the position of the passage matter?

Search returns a list, and the right passage may be first or seventh. In 2023, [Liu and others](https://arxiv.org/abs/2307.03172) found that models used information best at the start or end of a long input, and worst in the middle. The effect became known as **lost in the middle**. Whether *your* model does this is something to measure.

The test is simple. Take a question, its right passage, and nine wrong ones from the same article, chosen with BM25 so that they look relevant. None of the nine contains the expected answer. Put the right passage first, then second, and so on.

We ran 15 questions through all 10 places. That is 150 answers, but still only 15 questions, so the ranges are very wide:

| Place | Alone | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Right, % | 47 | 27 | 40 | 33 | 27 | 20 | 27 | 33 | 27 | 33 | 47 |

"Alone" means the right passage was the only one. The shaded bands in the figure are the 95% ranges. For place 10 the range is 25 to 70.

![Share of right answers for each place of the right passage](images/10-position.svg)

Compare places using the same 15 questions:

| Comparison | Difference in points | 95% range |
|---|---|---|
| First place minus the middle (4 to 7) | 0 | -18 to +17 |
| Last place minus the middle | +20 | +2 to +42 |
| First place minus last place | -20 | -40 to 0 |

The last place, next to the question, looks best. But we made three comparisons on 15 questions, and the lower end of the range is barely above zero. Treat it as a hint. We cannot say that the first place helps, or that the middle hurts.

> NEEDS RUN: `python answers_lab.py dev-v2.0.json --parts position --questions 100` (all 10 places, best on a GPU). With 100 questions the ranges will be much narrower.

If a larger test on your model shows the same thing, put the best passage where the model reads best, or send fewer passages.

### The citations fell apart

We asked for a citation in every answer. With ten passages, only 4 of the 138 answers that were not refusals passed our check. Reading the output shows why. The model often gave the right fact with no citation. For other questions it wrote only `[1]`, with no sentence at all, even when the right passage was elsewhere. Our prompt says "like [1]", so it may have copied the example.

This matters for how you test. When the right passage sat first, a bare `[1]` counted as correct, and the model seemed to cite the right passage 40% of the time. At places 4, 5, 9 and 10 it was 0%. A test that always puts the right passage first would have hidden the problem. **Shuffle the passages in your citation tests.**

## 7. When two documents disagree

Search is happy to return the 2023 policy and the 2026 policy together. Both match the question.

We wrote 20 short facts, such as "The late payment fee is 15 dollars", and made a second version of each with a different number. Each fact is used 4 times: both values take a turn as the new one, and the new passage is shown first or last. An answer is good if it gives the new value and not the old one.

| What we did | Gives only the new value |
|---|---|
| No dates in the passages | 45% |
| Dates in the passages | 52% |
| Dates, plus the rule "use the one with the latest date" | 42% |
| Code removes the old version first | **98%** |

Without dates, 45% is no surprise, because nothing says which passage is newer. Adding dates changed the result by +8 points (range +1 to +15). Adding a clear rule on top changed it by -10 points (range -22 to +1), so we cannot say it helped, and it may have hurt. With the rule, answers that gave neither number rose from 4 to 18 out of 80. The ones we printed were a bare `[1]`.

Removing the old version in code gained 55 points over the rule (range +41 to +69). Comparing two dates is one line of Python. Do not ask a language model to do it.

In practice:

1. **Store a date and a document ID with every chunk** when you build the index.
2. **When two chunks are versions of the same document, keep the newest.** Do this before the prompt.
3. **When two *different* documents disagree, code cannot know who is right.** Show both to the user, with dates and sources. Do not let the model choose in silence.

Here the code knew that both facts were versions of one document. In real data, knowing that is the hard part.

## 8. In production

**Citations from an API.** Some providers build citations in. For example, [Anthropic's citations feature](https://platform.claude.com/docs/en/build-with-claude/citations) returns the cited text itself with its location, and the documentation says the pointers are guaranteed to be valid (checked 23 December 2026). That removes missing passages and wrong numbers in the pointer. It does not promise that the cited text supports the sentence, so section 3 still applies.

**Forcing the format.** Our model often ignored it. Constrained decoding, from lesson 7.2, can make sure a pointer is always there. It can still be the wrong one.

**What to do when a check fails:**

| Problem | A sensible action |
|---|---|
| No citation, or a passage that does not exist | Ask the model once more, then refuse |
| A number that is not in the passage | Do not show the answer |
| Words do not match | Show it with a warning, or send it to a judge |
| Refusal | Show the best passages anyway, so the user can look |

## 9. Where it breaks

**1. The check needs shared words.** A good answer in different words, or in another language, will be flagged. So will "1.5 million" when the passage says "1,500,000".

**2. Splitting sentences is harder than it looks.** An unusual abbreviation can cut a sentence in half, and one half then has no citation.

**3. The cut-off goes stale.** We tuned it for one model, one prompt and one set of questions. Change any of them and you must tune again.

**4. The mix matters.** Half our questions had no answer. If only 5% of yours do, needless refusals will be a much larger share of your errors. Test with the mix you really have.

## Exercises

**1. By hand.** A wrong answer costs 9 and a needless refusal costs 1. How sure must you be before you answer? (Answer: above $9/10 = 0.9$.)

**2. By hand.** Passage 2 says "The tunnel closed in 1950 after a fire." The answer says "The tunnel closed in 1950 after a flood [2]." Does our check pass it? (Answer: yes. After common words are removed, the words are tunnel, closed, 1950, after, flood. Four of the five match, which is 0.8, and the number is right. The false word gets through.)

**3. Work out the cost.** From the table in section 5, find the average cost at 4:1 for "told it may refuse". (Answer: 45 made up and 21 wrong make 66 errors, so 264. Add 10 needless refusals to get 274. Divide by 120 to get 2.28.)

**4. Catch the "not".** Add a rule that flags a sentence when it contains "not" or "never" and the cited passage does not. Measure it with `--parts checker`. Then find a true sentence that it flags by mistake.

**5. Harder.** The model may be copying `[1]` from our example. Change the example, or show a full sample answer. Choose the best of three prompts on some questions, and report on others.

## Check yourself

<details>
<summary>All your answers have citations, and every citation points to a real passage. Are the answers correct?</summary>

Not necessarily. The passage may not support the sentence. Our word check passed every sentence where we only added "not".
</details>

<details>
<summary>Why is a high token probability a poor sign that the answer is right?</summary>

It says the words were easy to predict. Copying a sentence from the passage is easy to predict, even when the sentence does not answer the question.
</details>

<details>
<summary>Your bot sometimes quotes last year's price. Do you add a rule to the prompt?</summary>

Fix it in code first. Keep only the newest version of each document before you build the prompt.
</details>

## Summary

- Number the passages, ask for the number, and let code check it. That catches missing, impossible and misplaced citations almost every time.
- It does not catch a citation that exists but does not support the sentence. Swapped facts were flagged 20% of the time, and an added "not" never.
- Refusing has two errors. Measure both, and set the balance from what each one costs.
- Telling the model it may refuse cut made-up answers from 100% to 75%. How sure the answer sounded told us nothing. Asking "is the answer in here?" first was a real signal.
- Resolve dates and versions in code, before the prompt.
- Test with the right passage in different places, or a lazy `[1]` will look like a good citation.

**Next: 7.11 Testing a RAG system.** When an answer is wrong, was it the search or the model? We score them apart, build the judge that catches the added "not", and use it to block bad changes.

## Further reading

- Rajpurkar, Jia and Liang, [*Know What You Don't Know: Unanswerable Questions for SQuAD*](https://arxiv.org/abs/1806.03822) (2018). Our dataset.
- Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://arxiv.org/abs/2307.03172) (2023).
- Gao et al., [*Enabling Large Language Models to Generate Text with Citations*](https://arxiv.org/abs/2305.14627) (2023). A benchmark for citation quality.
