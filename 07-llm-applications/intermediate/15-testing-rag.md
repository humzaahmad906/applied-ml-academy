# 7.15 Testing a RAG System

Two teams each test a RAG system on 100 questions. Both get 60 answers right. Now look inside. *(These counts are made up, to show the idea.)*

| | System A | System B |
|---|---|---|
| The evidence reached the model | 62 | 95 |
| ...and the answer was right | 58 | 58 |
| The evidence did not reach the model | 38 | 5 |
| ...and the answer was right anyway | 2 | 2 |
| **Right in total** | **60** | **60** |

System A has a search problem. When the model gets the evidence, it is nearly always right. System B has the evidence almost every time, and the model still fails. One score tells you that something is wrong, not where. In this lesson we take the score apart, and then use the parts to stop bad changes.

By the end you will be able to:

- say whether search, the prompt or the model failed
- split an answer into claims, and score how many the passages support
- check an LLM judge against labels made by a person
- write a gate that blocks a change that makes the system worse

**You need:** lessons 7.5, 7.6 and 7.9. **Time:** about 2 hours, plus the time to label.

The code is in [`code/rag_eval_lab.py`](../code/rag_eval_lab.py). **We have not run its experiments yet.** So this lesson explains how each test works and how to read it, and states no results.

## 1. Four cases, not one score

For every question that has an answer, ask two things. Did the evidence reach the model? Was the answer right?

| | Answer right | Answer wrong |
|---|---|---|
| **Evidence sent** | Working | The model failed |
| **Evidence not sent** | Lucky | Search failed first |

In the "lucky" case, the answer is right although the passage we wanted was not sent. The model may know the fact from its training, or be guessing. Do not count it as a success of your search.

### What would a fix be worth?

Let $s$ be the share of questions where the evidence is sent. Let $a$ be the share of right answers when it is sent, and $b$ when it is not. The total is:

$$
\text{right} = s\,a + (1-s)\,b
$$

With perfect search, $s = 1$ and the score would be $a$. Subtract the old score to get the gain:

$$
a - \big(s\,a + (1-s)\,b\big) = (1-s)(a-b)
$$

**By hand, for system A.** Here $s = 0.62$, $a = 58/62 = 0.935$ and $b = 2/38 = 0.053$. The gain is $0.38 \times 0.882 = 0.335$. Perfect search would take A from 60% to about 94%.

**For system B.** Here $s = 0.95$, $a = 58/95 = 0.611$ and $b = 2/5 = 0.4$. The gain is $0.05 \times 0.211 = 0.011$. Perfect search would take B from 60% to about 61%.

This assumes that the questions search now misses are no harder for the model than the ones it finds. They may be, so do not read the gain as a forecast.

### A third place to fail

Between search and the model, the passages are put into a prompt, and long ones may be cut to fit. Then search looks perfect in your report, but the sentence with the answer was never sent. So we check twice: is the right passage in the search results, and is the expected answer still in the text we **really sent**?

![Each step of a RAG system, and the question that tests it](../images/where-it-fails.svg)

Give each wrong answer to the **first** step that broke. If search missed the passage, do not blame the model for what came after. In the lab, `where_it_failed` does this. Its last step uses the score we build next.

## 2. Faithfulness: is every claim supported?

An answer is **faithful** when the passages we sent support everything it says. In lesson 7.9, our word check never flagged a true sentence with "not" added, because nearly every word still matched. Something has to *read* the claim and the passage.

Faithful does not mean right. If a document is wrong, or about the wrong product, the model can repeat it faithfully. So read this score next to the search score, never alone.

### Split the answer into claims

A **claim** is one statement that can be true or false by itself. Take this passage:

> The bridge opened in 1912 and is 240 metres long.

And this answer: "The bridge opened in 1912, is 240 metres long, and was designed by Anna Berg."

Judged as one piece, it scores 0, although most of it is fine. Split it:

1. The bridge opened in 1912. *Supported.*
2. The bridge is 240 metres long. *Supported.*
3. The bridge was designed by Anna Berg. *Not in the passage.*

$$
\text{faithfulness} = \frac{\text{supported claims}}{\text{all claims}} = \frac{2}{3} = 0.67
$$

We wrote "The bridge" in front of claims 2 and 3. "It is 240 metres long" cannot be judged alone, because nobody knows what "it" is.

There are two ways to split:

- **By sentence, in code.** Free, and always the same. But one false fact makes the whole sentence fail.
- **By a language model.** It can split finer and replace "it" with the name. But it can also drop a claim or invent one.

Our code splits by sentence, because our prompt asks for one. For long answers use a model, and read 20 of its splits first.

**What about a refusal?** "I don't know" makes no claims, so the fraction is $0/0$. If we return 1, a system that refuses everything gets a perfect average. We return `nan` ("not a number") and count refusals separately.

### How the judge works

The judge is a language model with one narrow job. It gets the passages, the question and one claim:

```text
Is every part of the claim stated in the passages, or does it follow directly from them?
Do not use your own knowledge. If the passages say the opposite, or do not say, reply No.
Reply with only Yes or No.
```

"Every part" is there because a half-right claim must fail. "Do not use your own knowledge" is there because we ask what *these passages* say, not what is true. The question is there because a short answer such as "In 1912." means nothing without it.

Then we read the judge's probability for its first word. If "Yes" is more likely than "No", the claim is supported. `supported` does that for each claim, using `yes_score` from 7.9:

```python
def faithfulness(answer, passages, question="", judge=None):
    claims = split_claims(answer)
    if not claims:
        return float("nan")
    return float(np.mean(supported([(c, passages, question) for c in claims], judge or default_judge())))
```

The even split between Yes and No is a choice that we have not tuned. Lesson 7.5 told you to let the judge give its reason first. We skip that, because one word needs only one pass through the model. With a larger judge, try it, and check on your labels whether it helps.

**Judge against exactly what the model was sent**, after any cutting. Otherwise a claim can pass although the model never saw the evidence.

Our default judge is [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), with an Apache 2.0 licence (checked 23 December 2026). It is from the same family as the model that answers, which 7.5 warned about. Try another with `--judge`.

## 3. Test the judge before you use it

A judge prompt that looks sensible proves nothing. We check it in two ways. The second is the one that counts.

### Way 1: damage that we made ourselves

We take true sentences from SQuAD paragraphs and damage each in a known way, as in lesson 7.9. Because we did the damage, we know the right verdict.

| Kind | What a good judge does |
|---|---|
| Nothing changed | Accept |
| "not" added | Reject |
| First number raised by 1 | Reject |
| Answer swapped for another from the same article | Reject |
| True sentence, but its passage is missing | Reject |

The first row matters as much as the others, because a judge that rejects everything is perfect on rows 2 to 5. In the last row the sentence is true, and the correct verdict is still No.

#### The experiment

- **Data:** SQuAD 2.0, up to 100 questions with an answer, each with five passages from the same article. These articles are not used in section 5, so you may improve the judge prompt here.
- **Compared:** the judge, and the word check from 7.9, on the same sentences.
- **Score:** the share flagged for each kind, with its Wilson range, and McNemar's test between the two methods.

> Run it yourself: `python code/rag_eval_lab.py dev-v2.0.json --parts judge`

How to read it:

- **It flags much more "not" than the word check, and accepts most unchanged sentences.** Then it adds something. Use both, with the free check first.
- **It flags a lot in every row, also the first.** It is harsh, not careful.
- **It flags little anywhere.** It says Yes to nearly everything. Try a larger model or a clearer prompt.
- **It is good on numbers and poor on "not", or the reverse.** Report each kind.

Until this has been run, we do not know whether our judge catches an added "not". And there is a limit. Real mistakes look different from ours, and some damage may leave a sentence true by accident. This test can show that a judge is bad, not that it is good on real answers.

### Way 2: labels made by a person

For that, a person must read real answers. The code writes claims to `code/labels/claims_to_label.csv`: at most one per question, from all the systems in section 5, in random order. The judge's verdicts go to a *different* file, so that they cannot influence the person.

**The labelling guide.**

1. Read the claim, then the passages. Use nothing else.
2. Write **1** if every part of the claim is stated in the passages, or follows directly from them. Rewording and simple arithmetic are fine.
3. Write **0** if any part is missing, or if a passage says the opposite, even if you know the claim is true.
4. A supported claim that does not answer the question is still **1**. That is a different score.
5. If a claim makes no sense even with the question, leave the label empty and write a note.
6. After the first 10, read them again. If you disagree with yourself, write down a rule and start over.
7. Do not open the judge's file until you have finished.

**A tiny example, with made-up values.** A person labels 20 claims: 15 supported and 5 not. The judge accepts 14 of the 15, and rejects 3 of the 5.

- They agree on 17 of 20, which is 0.85.
- The judge says "supported" $14 + 2 = 16$ times, or 0.8. The person says it 0.75 of the time. Agreement by luck is $0.75 \times 0.8 + 0.25 \times 0.2 = 0.65$.
- Kappa (lesson 7.5) is $(0.85 - 0.65)/(1 - 0.65) = 0.57$.

The judge caught 3 of the 5 unsupported claims. The Wilson range for that is 23% to 88%, so we know almost nothing about it. If most claims are fine, 100 labels contain only a few bad ones. **Count the unsupported labels, not all labels.** With only a handful, label more.

#### The experiment

- **Data:** up to 100 claims, labelled by one person. Report both facts.
- **Score:** kappa with a bootstrap range, the share of supported claims the judge accepts, and the share of unsupported claims it catches.

> NEEDS LABELS: one person fills in the `label` column of `code/labels/claims_to_label.csv`, following the guide above. The file is written by `python code/rag_eval_lab.py --parts sheet`, after the run in section 5.
>
> Run it yourself: `python code/rag_eval_lab.py --parts agreement`

How to read it:

- **The low end of the kappa range is near zero.** You cannot say the judge is better than luck. Do not report faithfulness yet.
- **It catches few unsupported claims.** Bad answers will look faithful. Use the correction from 7.5, or a better judge.
- **It rejects many good claims.** Good answers will look unfaithful, and real changes will look smaller than they are.

With one person, you measure whether the judge agrees with *that person*. Get a second if you can. If not, label an empty copy a week later and pass it with `--second-sheet`, to see how steady you are.

## 4. A gate for changes

A **gate** runs before a change goes live, and says ship or block. We start from the rule in lesson 7.5: block when the paired range is clearly below zero, or when a must-pass case gets worse.

```python
def gate(old, new, must_pass=(), max_drop=None, rounds=10_000):
    """May this change ship? One score per question, same order, higher is better."""
    old, new = np.asarray(old, float), np.asarray(new, float)
    # (checks for equal length and for NaN are in the file)
    if any(new[i] < old[i] for i in must_pass):
        return False
    _, lo, hi = bootstrap_diff(old, new, rounds=rounds)
    if hi < 0:                                              # clearly worse
        return False
    return max_drop is None or bool(lo > -max_drop)
```

### Two changes by hand

Each of 100 questions passes or fails. The change fixes $f$ questions and breaks $b$. The difference for a question is $+1$, $-1$ or $0$, so the average is $d = (f - b)/n$. Its square is 1 for every fixed or broken question, so the variance is $(f + b)/n - d^2$. The 95% range is about

$$
d \pm 1.96\sqrt{\frac{(f+b)/n - d^2}{n}}
$$

**Change 1** fixes 3 and breaks 13. Then $d = -0.10$. The variance is $0.16 - 0.01 = 0.15$, and $1.96\sqrt{0.15/100} = 0.076$. The range is $-0.176$ to $-0.024$. All of it is below zero. **Block.**

**Change 2** fixes 4 and breaks 9. Then $d = -0.05$. The variance is $0.13 - 0.0025 = 0.1275$, and the half-width is $0.070$. The range is $-0.120$ to $+0.020$. It includes zero. **The gate lets it through**, though the system may be 12 points worse.

(The code uses the bootstrap, so its ends differ a little.)

### "Not clearly worse" is not "safe"

Change 2 shows the weak spot. A small test can prove only large harm, so its gate lets most changes through. A green light then means "we could not tell".

The option `max_drop` turns the question around. With `max_drop=0.05`, the low end of the range has to be above $-0.05$, so the change must *show* that it does not lose 5 points. Change 2 has a low end of $-0.120$, so now it is blocked.

The price is that a small test now blocks good changes too. Use the default for everyday changes, and `max_drop` with a large test for a big step. Choose the limit **before** you see the result.

### Which scores go through the gate?

Run it on each part separately, because in one average a gain in search can hide a loss in faithfulness. But each extra gate is one more chance of a false alarm. When there is no real difference and the test is large, a 95% range lies fully below zero about 2.5% of the time. Five gates give at most about $5 \times 2.5\% = 12.5\%$. So choose a few scores that matter.

Never gate on faithfulness alone. Our lab turns it into a pass or fail for each question, "nothing unsupported", where a refusal passes. Only the "right answer" score catches a system that refuses everything.

## 5. Break it on purpose

To test your tests, break the system in ways you understand, and see which alarm rings. We start with a working system: BM25 over all paragraphs of the SQuAD 2.0 development set, the top 5 passages, the prompt from 7.9, and the same small model. Then we break one thing at a time:

| Break | What we do | What cannot change |
|---|---|---|
| Worse search | Replace BM25 with plain word counting, the weak first try of lesson 7.6 | Nothing is fixed |
| Cut context | Keep only the first 40 words of each passage | The search score |
| Looser prompt | Ask for an answer every time, and drop the rules about using only the passages, citing, and refusing | The search score, and what was sent |

The last column follows from the code, without a run. Search happens before the prompt is written, so if the search score moves in the last two rows, the test has a bug. What the *later* scores do is the open question.

#### The experiment

- **Data:** 200 questions, 100 with an answer and 100 without, from articles that were not used to test the judge. All four systems get the same questions.
- **Scores:** found by search, evidence reached the model, right answer, refused when there is no answer, and nothing unsupported.
- **Compared:** each broken system with the working one, question by question, with bootstrap ranges and McNemar's test. The gate judges each score.
- **Test size:** we draw tests of 25, 50 and 100 questions from the saved answers, and count how often the gate blocks each break. Then we swap old and new at random for each question, so no real difference is left and every block is a false alarm.

> Run it yourself: `python code/rag_eval_lab.py dev-v2.0.json --parts breaks sizes`

How to read it:

- **A break moves the score that belongs to it, and the range is clear of zero.** That test does its job, at this size.
- **A break moves nothing.** Either the test is too small, or the break did no harm. Read the answers to find out.
- **Search gets worse and "nothing unsupported" stays the same.** The model may repeat the wrong passage faithfully, or refuse.
- **The looser prompt gives *more* right answers.** Look at the questions with no answer before you call it better.
- **The gate misses a break at 25 questions and blocks it at 100.** Then 25 is too few.

Three breaks with five scores make 15 comparisons, so one could look clear by luck. And do not read the "nothing unsupported" row until the judge has passed section 3.

## 6. The real tool

[Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/) is an open library with the same score: split into claims, check each, and divide. This follows its documentation (checked 23 December 2026). We have not run it.

```python
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.metrics.collections import Faithfulness

llm = llm_factory("your-judge-model", client=AsyncOpenAI())
scorer = Faithfulness(llm=llm)

result = await scorer.ascore(
    user_input="When did the bridge open?",
    response="The bridge opened in 1912.",
    retrieved_contexts=["The bridge opened in 1912 and is 240 metres long."],
)
print(result.value)
```

`await` works in a notebook. A library does not check the judge for you. Find out what it returns for a refusal, and compare its verdicts with your labels.

Some small models are trained only for this check, such as [MiniCheck](https://arxiv.org/abs/2404.10774). Its authors report GPT-4 accuracy at a much lower cost. Your labels will show if that holds for you.

## 7. Where it breaks

**1. The search label is incomplete.** We count search as right only when it finds the paragraph that the question was written for. Another one may hold the same fact.

**2. "No answer" depends on where you look.** Those SQuAD questions have no answer in *their own* paragraph. Another one might answer them.

**3. The word match is strict, and likes long answers.** A correct answer in other words counts as wrong. A longer answer has more chances to contain the expected words.

**4. The judge changes.** If the provider updates your judge, your scores move although your system did not. Fix the version, and run your labelled file again when it changes.

## Exercises

**1. By hand.** The evidence is sent for 80 of 100 questions, and 60 of those are answered right. Of the other 20, 5 are right. What is the score, and what would perfect search give? (Answer: 65%. Here $a = 0.75$ and $b = 0.25$. The gain is $0.2 \times 0.5 = 0.10$, so 75%.)

**2. By hand.** An answer has four claims. The passages support two, contradict one, and say nothing about the other. What is its faithfulness? (Answer: $2/4 = 0.5$. Contradicted and missing both count as unsupported.)

**3. By hand.** A change fixes 2 of 100 questions and breaks 12. Does the default gate block it? (Answer: yes. $d = -0.10$, the variance is $0.13$, and the range is $-0.171$ to $-0.029$.)

**4. Fool the score.** Write a system that gets perfect faithfulness and is useless. Which other score exposes it? (Answer: one that always copies the first sentence of the first passage. The share of right answers exposes it.)

**5. Harder.** Add a splitter that uses a model and replaces "it" with the name. Compare it with splitting by sentence, on your labelled claims.

## Check yourself

<details>
<summary>Faithfulness is high, and users say the answers are wrong. How can both be true?</summary>

The passages may be wrong, old, or about something else. Look at the search score and the documents.
</details>

<details>
<summary>The gate is green. Is the change safe?</summary>

Not always. The test found no clear harm, which is weak evidence if the test is small. The low end of the range shows how much harm is still possible.
</details>

## Summary

- One score cannot say what to fix. Check search, the text you sent, and the answer, and blame the first step that broke.
- Perfect search is worth about $(1-s)(a-b)$. Work it out before you work on search.
- Faithfulness is the share of claims that the passages support. A faithful answer can still be wrong.
- A refusal has no claims. Count refusals separately.
- Test the judge first, on damage you made yourself and on labels from a person. Count the *bad* claims it catches.
- A gate blocks clear harm. On a small test, a green light only means "we could not tell".

**Next: [7.16 RAG Tools at Work](16-rag-tools.md).** You have built every part by hand. Next we look at the tools that teams use for them, and at the decisions these tools make without telling you.

## Further reading

- Es et al., [*Ragas: Automated Evaluation of Retrieval Augmented Generation*](https://arxiv.org/abs/2309.15217) (2023). Scores for RAG that need no reference answers.
- Min et al., [*FActScore*](https://arxiv.org/abs/2305.14251) (2023). Splitting long text into single facts and checking each one.
- Tang, Laban and Durrett, [*MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents*](https://arxiv.org/abs/2404.10774) (2024).
