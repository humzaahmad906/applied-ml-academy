# 7.9 Answers You Can Check

We gave a small language model a paragraph about Lake Constance and this question:

> How many bodies of water make up the Obersee?

It answered: "The **Obersee** consists of three bodies of water: the Obersee ("upper lake"), the Untersee ("lower lake"), and a connecting stretch of the Rhine, called the Seerhein ("Lake Rhine")."

That reads well, and it is wrong. The paragraph says **Lake Constance** consists of those three. The Obersee is one of them. The paragraph does not answer the question, and the model did not say so. (We had not told it that it could.) It copied the nearest sentence and changed the subject.

The failure is in the last step, where text becomes an answer. This lesson makes that step checkable.

By the end you will be able to:

- write a RAG prompt that asks for citations your code can verify
- write that check, and say exactly what it misses
- measure the two kinds of error in "I don't know" (choosing between them with a price is optional)
- test whether the position of a passage changes the answer
- handle two documents that disagree

**You need:** lessons 7.5 and 7.6. **Time:** about 2 hours with the lab.

Every result comes from [`code/answers_lab.py`](../code/answers_lab.py), and the raw output is in [`code/results/answers_lab.txt`](../code/results/answers_lab.txt). The model is [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), with half a billion weights and an Apache 2.0 licence. It is weak and fails often, which is useful here. Do not read its scores as those of a large model.

```bash
uv pip install torch transformers numpy matplotlib nltk
curl -LO https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
python code/answers_lab.py dev-v2.0.json --parts checker      # seconds, no model
python code/answers_lab.py dev-v2.0.json --device cpu --parts refuse --per-kind 60
python code/answers_lab.py dev-v2.0.json --device cpu --parts position --questions 15
python code/answers_lab.py dev-v2.0.json --device cpu --parts dates
```

These are small runs, sized for a laptop without a GPU, so the ranges are wide.

## 1. The data

[SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) is a set of questions about Wikipedia paragraphs, shared under CC BY-SA 4.0. Many of its questions **have no answer** in their paragraph. People wrote them to look answerable, like the Obersee one. Real users ask such questions too.

We take at most one question per paragraph. We tune on some articles and report on others, so no topic is on both sides.

An answer counts as **right** if it contains the expected words. This is strict: "recognized" fails when the label says "recognised".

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

- **Number the passages.** The model can point at one with a few characters, and code can read it.
- **Use small numbers, not real IDs.** `[2]` is easier to copy than `doc-7f3a-0091`. Your code turns 2 back into the real document.
- **Fix the exact words of a refusal.** Otherwise your code has to guess whether it refused.
- **Put the question last**, next to where the answer starts. We did not test this one.

## 3. Citations that code can check

A **citation** is a pointer from a sentence in the answer to the passage that supports it. Unchecked, it is only decoration, because the model writes `[2]` like any other text and can get it wrong.

For each sentence, code can check four things:

1. **Is there a citation at all?**
2. **Does the passage exist?** `[11]` is impossible if we sent 10 passages.
3. **Is every number in the sentence also in that passage?** Wrong dates, prices and counts hurt most.
4. **Do the words match?** Leave out common words such as "the" and "was". What share of the rest is in the cited passage? We ask for at least 0.6. That limit is a guess that we never tuned.

**By hand.** The passage is "The bridge opened in 1912 and is 240 metres long." The model writes: "The bridge opened in 1913 and is 240 metres long [1]."

- There is a citation, and passage 1 exists.
- Without common words, the sentence has six words: bridge, opened, 1913, 240, metres, long. Five are in the passage, so the overlap is $5/6 = 0.83$. That passes.
- The numbers are 1913 and 240. 1913 is not in the passage. **Fail.**

Word overlap alone would let the wrong year through. So numbers get their own rule.

`check_citations(answer, passages)` returns one row per sentence, plus `ok`, which is true only when every sentence passes. A refusal is also `ok`, since it claims nothing.

### What does the check catch?

This needs no model. Take 614 questions with an answer. For each, take the true sentence from its paragraph, hide the paragraph among nine others from the same article, and add the right citation. Then damage the sentence in a known way and see if it is flagged.

| What we did to a true sentence | Tested | Flagged | 95% range |
|---|---|---|---|
| Nothing | 614 | 0% | 0 to 1 |
| Removed the citation | 614 | 99.8% | 99 to 100 |
| Cited passage 11 of 10 | 614 | 99.8% | 99 to 100 |
| Cited a different real passage | 614 | 99.7% | 99 to 100 |
| Raised the first number by 1 | 205 | 89.8% | 85 to 93 |
| Swapped the answer for another one | 614 | **19.9%** | 17 to 23 |
| Added "not" | 403 | **0.0%** | 0 to 1 |

A raised number slips through when the new number is somewhere else in the passage. The single miss in rows 2 and 3 is a sentence that starts with the quote "I don't know in what way", which our code takes for a refusal.

The last two rows are the limit of the method. This sentence passes:

> In the late 17th century, Robert Boyle proved that air is **not** necessary for combustion [6].

The passage says the opposite. The citation points to the right passage and nearly every word matches, but the sentence is false. **A citation that exists is not the same as a citation that supports the sentence.** Code that compares words cannot see the difference. Checking support is called **faithfulness**. It needs a reader, a person or a model used as a judge, and lesson 7.15 builds one.

The model does this by itself too. Asked "What was the population density in 1970?", it answered "[1] The population density was 4,404.5 people per square mile (1,700.6/km²) in 1970." The passage gives that number for **2010**. The year 1970 appears elsewhere in the passage, so the answer passes.

So the check is a first filter, not proof. It is instant, free, and catches missing, impossible and misplaced citations.

## 4. "I don't know" has two kinds of error

A system that may refuse can fail in two ways:

- **Made-up answer:** there is no answer, and it answers anyway.
- **Needless refusal:** the answer is there, and it says "I don't know".

Push one down and the other tends to go up. A system that always refuses never makes anything up, and is useless. Report both.

### When should it answer? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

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

The price is a business decision. Ask for it before you tune anything.

### Where do we get p? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

We do not have $p$, only signals that might rise and fall with it. We test two.

**Signal 1: how sure the model sounds.** A model writes one token at a time, and gives each a probability. Average the logs and take the exponential. If three tokens had 0.9, 0.8 and 0.5, then

$$
\exp\left(\frac{\ln 0.9 + \ln 0.8 + \ln 0.5}{3}\right) = \exp(-0.341) = 0.71
$$

**Signal 2: ask first.** In a second model call, show the passage and the question, and ask "Does the passage contain the answer? Reply with only Yes or No." The signal is the log probability of "Yes" minus that of "No".

Neither is a true probability, so we do not compare them with 0.8. We try cut-offs on tuning questions and keep the cheapest.

## 5. Measured: wrong answers against needless refusals

We used 60 questions to tune, and 120 from other articles to report: 60 with an answer and 60 without. Ranges are in brackets.

| Prompt | Right | Wrong | Needless refusal | Made up, when there is no answer |
|---|---|---|---|---|
| Not allowed to refuse | 60% (47 to 71) | 40% (29 to 53) | 0% (0 to 6) | **100%** (94 to 100) |
| Told it may refuse | 48% (36 to 61) | 35% (24 to 48) | 17% (9 to 28) | **75%** (63 to 84) |

The first three columns cover the 60 questions with an answer.

The extra line cut made-up answers, but not enough. The model still made something up for 45 of the 60 questions with no answer, and needlessly refused 10 others. We did not test a larger model.

### Sounding sure means nothing here (optional)

> Optional, go deeper. Take one result with you: how sure the model sounds did not tell a good answer from an invented one.

How often does each signal rank a question with an answer above one without? A coin flip gives 0.5, and a perfect signal gives 1.

| Signal | Score | 95% range |
|---|---|---|
| How sure the answer sounds | 0.51 | 0.40 to 0.61 |
| Ask first, Yes or No | **0.77** | 0.69 to 0.86 |

The first signal is no better than a coin, as far as we can tell. Look at the Obersee answer. Its tokens had a typical probability of 0.95, because the model was *copying a sentence*, and copying is easy. The probability says the next word was easy to predict, not that the sentence answers the question.

![Made-up answers against needless refusals, for both signals](../images/refusal-trade.svg)

Each line shows the cut-offs for one signal. Down and to the left is better. The orange line follows the dotted diagonal, which is refusing at random. The blue line bends away from it. At one point on it, 12% of the answerable questions are refused and 52% of the others get a made-up answer. The prompt alone gave 17% and 75%. We chose that point on the test data, so it is a description, not a promise.

### Now put a price on it (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

We tuned twice on the 60 tuning questions, choosing between both signals, 41 cut-offs for each, and "refuse everything". We added that last option after a first run.

**A wrong answer costs 4 refusals.** The best choice on the tuning questions was to refuse everything. That is not a bug. The rule says answer only above $p = 0.8$, and even when the answer is in the passage this model is right just 60% of the time. Neither signal picked out a group of answers safe enough to beat silence. A better signal still could, and so could a better model.

**Both errors cost the same.** Now tuning picked the "ask first" signal. On the 120 test questions:

| System | Average cost, 1:1 |
|---|---|
| Not allowed to refuse | 0.700 |
| Told it may refuse | 0.633 |
| Always refuse | 0.500 |
| **Ask first, with a tuned cut-off** | **0.392** |

Telling the model it may refuse changed the cost by -0.067, against not allowing it (range -0.150 to +0.017). That includes zero, so we cannot tell whether it helped.

The cut-off beats the prompt by 0.24 (range 0.13 to 0.35) and beats always refusing by 0.11 (range 0.03 to 0.19). It cut made-up answers to 12% (range 6 to 22), and refused 53% of the questions with an answer (range 41 to 65). Whether that is worth it depends on your users.

We had planned only the 4:1 price, and added 1:1 after we saw that 4:1 meant refusing everything. The cut-off was still chosen on the tuning questions.

> Run it yourself: `python code/answers_lab.py dev-v2.0.json --parts refuse --per-kind 200` for narrower ranges (400 test questions, best on a GPU).

## 6. Does the position of the passage matter?

Search returns a list, and the right passage may be first or seventh. In 2023, [Liu and others](https://arxiv.org/abs/2307.03172) found that models used information best at the start or end of a long input, and worst in the middle. This is called **lost in the middle**. Measure *your* model.

Take a question, its right passage, and nine wrong ones from the same article, chosen with BM25 so that they look relevant. None of the nine contains the expected answer. Put the right passage first, then second, and so on.

We ran 15 questions through all 10 places. That is 150 answers, but only 15 questions, so the ranges are very wide:

| Place | Alone | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Right, % | 47 | 27 | 40 | 33 | 27 | 20 | 27 | 33 | 27 | 33 | 47 |

"Alone" means the right passage was the only one. The shaded bands in the figure are the 95% ranges. For place 10 the range is 25 to 70.

![Share of right answers for each place of the right passage](../images/position.svg)

Compare places using the same 15 questions:

| Comparison | Difference in points | 95% range |
|---|---|---|
| First place minus the middle (4 to 7) | 0 | -18 to +17 |
| Last place minus the middle | +20 | +2 to +42 |
| First place minus last place | -20 | -40 to 0 |

The last place, next to the question, looks best. But we made three comparisons on 15 questions, and the range starts barely above zero. Treat it as a hint. We cannot say that the first place helps or the middle hurts.

> Run it yourself: `python code/answers_lab.py dev-v2.0.json --parts position --questions 100` (all 10 places, best on a GPU). The ranges will be much narrower.

If a larger test on your model agrees, put the best passage where the model reads best, or send fewer.

### The citations fell apart

With ten passages, only 4 of the 138 answers that were not refusals passed our check. The model often gave the right fact with no citation. Or it wrote only `[1]`, with no sentence, even when the right passage was elsewhere. Our prompt says "like [1]", so it may have copied the example.

When the right passage sat first, a bare `[1]` counted as correct, and the model seemed to cite the right passage 40% of the time. At places 4, 5, 9 and 10 it was 0%. A test with the right passage always first would have hidden this. **Shuffle the passages in your citation tests.**

## 7. When two documents disagree

Search may return the 2023 policy and the 2026 policy together. Both match the question.

We wrote 20 short facts, such as "The late payment fee is 15 dollars", and made a second version of each with a different number. Each fact is used 4 times: both values take a turn as the new one, and the new passage comes first or last. A good answer gives only the new value.

| What we did | Gives only the new value |
|---|---|
| No dates in the passages | 45% |
| Dates in the passages | 52% |
| Dates, plus the rule "use the one with the latest date" | 42% |
| Code removes the old version first | **98%** |

Adding dates changed the result by +8 points (range +1 to +15). Adding a clear rule changed it by -10 points (range -22 to +1), so we cannot say it helped, and it may have hurt. With the rule, answers that gave neither number rose from 4 to 18 out of 80. Those we printed were a bare `[1]`.

Removing the old version in code gained 55 points over the rule (range +41 to +69). Comparing two dates is one line of Python. Do it there.

In practice:

1. **Store a date and a document ID with every chunk** when you build the index.
2. **When two chunks are versions of the same document, keep the newest.** Do this before the prompt.
3. **When two *different* documents disagree, code cannot know who is right.** Show both to the user, with dates and sources. Do not let the model choose silently.

Here the code knew that both facts were versions of one document. In real data, that is the hard part.

## 8. In production

**Citations from an API.** Some providers build citations in. [Anthropic's citations feature](https://platform.claude.com/docs/en/build-with-claude/citations) returns the cited text itself with its location, and the documentation says the pointers are guaranteed to be valid (checked 23 December 2026). That rules out pointers to nothing. It does not promise that the cited text supports the sentence, so section 3 still applies.

**Forcing the format.** Our model often ignored it. Constrained decoding (lesson 7.3) can make sure a pointer is there, but it can still be the wrong one.

**What to do when a check fails:**

| Problem | A sensible action |
|---|---|
| No citation, or a passage that does not exist | Ask the model once more, then refuse |
| A number that is not in the passage | Do not show the answer |
| Words do not match | Show it with a warning, or send it to a judge |
| Refusal | Show the best passages anyway, so the user can look |

## 9. Where it breaks

**1. The check needs shared words.** It flags a good answer in different words or another language. It also flags "1.5 million" when the passage says "1,500,000".

**2. Splitting sentences is hard.** An unusual abbreviation can cut a sentence in half, and one half then has no citation.

**3. The cut-off goes stale (optional, section 5).** We tuned it for one model, one prompt and one set of questions. Change any of them and tune again.

**4. The mix matters.** Half our questions had no answer. If only 5% of yours do, needless refusals will be a much larger share of your errors. Test with your real mix.

## Exercises

**1. By hand (optional, section 4).** A wrong answer costs 9 and a needless refusal costs 1. How sure must you be before you answer? (Answer: above $9/10 = 0.9$.)

**2. By hand.** Passage 2 says "The tunnel closed in 1950 after a fire." The answer says "The tunnel closed in 1950 after a flood [2]." Does our check pass it? (Answer: yes. After common words are removed, the words are tunnel, closed, 1950, after, flood. Four of the five match, which is 0.8, and the number is right. The false word gets through.)

**3. Work out the cost (optional, section 5).** From the table in section 5, find the average cost at 4:1 for "told it may refuse". (Answer: 45 made up and 21 wrong make 66 errors, so 264. Add 10 needless refusals to get 274. Divide by 120 to get 2.28.)

**4. Catch the "not".** Add a rule that flags a sentence when it contains "not" or "never" and the cited passage does not. Measure it with `--parts checker`. Then find a true sentence that it flags by mistake.

**5. Harder.** The model may be copying `[1]` from our example. Change the example, or show a full sample answer. Choose the best of three prompts on some questions, and report on others.

## Check yourself

<details>
<summary>All your answers have citations, and every citation points to a real passage. Are the answers correct?</summary>

Not necessarily. The passage may not support the sentence. Our check passed every sentence where we only added "not".
</details>

<details>
<summary>(Optional, section 5.) Why is a high token probability a poor sign that the answer is right?</summary>

It says the words were easy to predict. Copying a sentence is easy to predict, even when it does not answer the question.
</details>

<details>
<summary>Your bot sometimes quotes last year's price. Do you add a rule to the prompt?</summary>

Fix it in code first. Keep only the newest version of each document.
</details>

## Summary

- Number the passages, ask for the number, and check it in code. That catches missing, impossible and misplaced citations almost every time.
- It does not catch a citation that exists but does not support the sentence. Swapped facts were flagged 20% of the time, and an added "not" never.
- Refusing has two errors. Measure both, and set the balance from what each one costs.
- Telling the model it may refuse cut made-up answers from 100% to 75%. How sure the answer sounded told us nothing. Asking "is the answer in here?" first was a real signal.
- Resolve dates and versions in code.
- Move the right passage around in tests, or a lazy `[1]` will look like a good citation.

**Next: [7.10 A Page for Your Assistant](10-a-page-for-your-assistant.md).** Your test set only holds questions that you thought of. A simple page lets other people ask theirs.

## Further reading

- Rajpurkar, Jia and Liang, [*Know What You Don't Know: Unanswerable Questions for SQuAD*](https://arxiv.org/abs/1806.03822) (2018). Our dataset.
- Liu et al., [*Lost in the Middle: How Language Models Use Long Contexts*](https://arxiv.org/abs/2307.03172) (2023).
- Gao et al., [*Enabling Large Language Models to Generate Text with Citations*](https://arxiv.org/abs/2305.14627) (2023). A benchmark for citation quality.
