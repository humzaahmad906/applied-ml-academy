# 7.5 Build the Test First

You change a prompt. You try five questions. The answers look better, so you ship it. A week later, users complain.

What went wrong? Five questions told you almost nothing, and you had no way to know that. This lesson is about knowing. We build the test *before* the system, and we learn how much we can trust its score.

This lesson comes early for a reason. Every later lesson says "this is better". Here you learn when you are allowed to say that.

By the end you will be able to:

- build a small test set that catches real problems
- say how many examples you need, and what range your score really has
- compare two systems properly
- use an LLM as a judge, and test it first (correcting for its mistakes is optional)

**You need:** basic Python, averages and percentages. **Time:** about 2 hours with the lab.

The numbers come from [`code/testing_lab.py`](../code/testing_lab.py). It uses two search systems that we build in lessons 7.6 and 7.7, called **BM25** and **LSA**. You do not need to know how they work yet. All you need is this: each one answers the same 225 questions, and each question gets a score from 0 to 1.

```bash
python code/testing_lab.py path/to/cranfield-trec-dataset
```

## 1. How wrong can a small test be?

BM25 scores 0.349 on average over all 225 questions. Suppose you had fewer. We picked random smaller sets, 5,000 times each, and looked at the scores:

| Questions in the test | 95% of the scores landed between |
|---|---|
| 10 | 0.201 and 0.506 |
| 25 | 0.259 and 0.449 |
| 50 | 0.286 and 0.414 |
| 100 | 0.312 and 0.387 |

This is **the same system** every time. Nothing changed but the questions. With 10 questions, you could call it terrible or very good, and it would only be luck.

So a score without a range is not a result. Always write both.

## 2. Build the test set

A **test set** is a list of inputs, each with a way to decide if the output is good. Yours should come from four places:

1. **Real use.** Logs, support tickets, emails. This is the best source, because real people ask in ways you would never invent.
2. **Known failures.** Every bug a user reports becomes a test case, forever.
3. **Edge cases.** Empty input, another language, a question your documents cannot answer, two questions in one.
4. **Written by you.** Only to fill gaps. You know the answer already, so your questions come out too easy.

Give every example four things:

```json
{
  "id": "refund-014",
  "input": "i bought it 6 weeks ago can i still send it back",
  "expected": "No. The limit is 30 days.",
  "tags": ["refund", "real-user", "informal"]
}
```

The **tags** matter more than they seem to. An average hides things. A score of 85% can mean 95% on easy questions and 40% on refunds. Report the score for each tag.

**Include questions with no answer.** If every test question has one, you will never notice that your system makes things up when there is not.

**Can an LLM write the questions?** It can help. But if you show it a passage and ask for a question, it reuses the passage's own words. Then even simple keyword search looks great. Ask it to write like a confused customer, check every example yourself, and keep these apart from the real ones with a tag.

### Keep two sets

- **Development set:** look at it every day. Read the failures. Improve things.
- **Final set:** use it rarely, when you need the true number.

Section 6 shows what happens if you only have one.

## 3. Choose how to score

Use the cheapest check that works:

| Check | Good for | Weak point |
|---|---|---|
| Exact match | Labels, IDs, numbers | "30 days" and "thirty days" do not match |
| Rule in code | Valid JSON, the total adds up, contains a link | Only checks what you thought of |
| Known right answer | Search (is the right document in the top 10?) | Someone has to label it |
| LLM as judge | Free text: is it correct, is it supported? | Makes mistakes, needs its own test |
| A person | Everything, and to check the judge | Slow and costly |

Go down the list only when the row above cannot do the job. Many teams start with an LLM judge for things that ten lines of code could check perfectly.

**Pass or fail beats 1 to 10.** What is the difference between a 6 and a 7? Two people will not agree, and neither will the same judge on two days. Ask clear yes or no questions instead: "Does the answer state the 30-day limit?"

## 4. The range around a score

Say 80% of your examples pass. What could the true rate be? For pass or fail, use the **Wilson range**. With $n$ examples, pass rate $p$, and $z = 1.96$ for 95%:

$$
\frac{p + \frac{z^2}{2n} \;\pm\; z\sqrt{\frac{p(1-p)}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}
$$

You may know the simpler version, $p \pm z\sqrt{p(1-p)/n}$. It breaks exactly when you need it. If 20 out of 20 pass, it says 100% plus or minus zero, as if you were certain. Wilson says the true rate is somewhere from 84% to 100%. That is the honest answer.

| Examples | 80% passed means the true rate is about |
|---|---|
| 10 | 49% to 94% |
| 20 | 58% to 92% |
| 50 | 67% to 89% |
| 100 | 71% to 87% |
| 200 | 74% to 85% |
| 500 | 76% to 83% |
| 1,000 | 77% to 82% |

Notice how slowly it shrinks. The range depends on $\sqrt{n}$, so **to halve the range you need four times the examples.**

## 5. Comparing two systems

Usually you do not need the exact score. You need to know: *is B better than A?* That is easier, if you do it right.

**Run both systems on the same questions, and look at the difference for each question.** This is a **paired** comparison.

Why does it help? Some questions are hard for everyone. If you compare two separate averages, that difficulty is noise on both sides. When you subtract question by question, it cancels.

On our data, LSA beats BM25 by 0.054:

| Method | Gain, with its 95% range |
|---|---|
| Compare two averages (unpaired) | 0.054 ± 0.050 |
| **Compare question by question (paired)** | **0.054 ± 0.022** |

Same data, same gain, and a range less than half as wide. To get that without pairing, you would need 5.3 times as many questions. Pairing is free. Always do it.

### How many questions do you need?

It depends on how big a gain you want to see. We ran smaller tests by drawing questions from our 225, and counted how often LSA was a *clear* winner, meaning the whole range was above zero:

| Questions | Clear win found | LSA looked *worse* |
|---|---|---|
| 10 | 22% | 14% |
| 25 | 38% | 5% |
| 50 | 63% | 1% |
| 100 | 89% | 0% |
| 150 | 98% | 0% |

With 10 questions, you would miss a real improvement most of the time. About one time in seven, you would pick the wrong system.

A practical guide:

- **20 to 30 examples:** enough to find big, obvious problems. Start here today.
- **100 to 200:** enough to see medium improvements.
- **500 or more:** needed for small ones.

### Pass or fail comparisons

If each question only passes or fails, throw away the ones where both systems agree. They tell you nothing about which is better. Count the rest:

- **fixed:** A failed, B passes
- **broken:** A passed, B fails

If the systems were equally good, each of these would be a coin flip. So ask how strange your split is for a fair coin. This is **McNemar's test**.

| Fixed | Broken | Chance of a split this uneven by luck |
|---|---|---|
| 12 | 3 | 0.035 |
| 6 | 2 | 0.29 |

12 against 3 is good evidence. 6 against 2 looks like a win and is not one. It happens by luck 29% of the time.

And here is a surprise from our data. Count a question as passed when something relevant is in the top 10. BM25 passes 85.3%. LSA passes 85.3%. Exactly equal, though LSA clearly won before. LSA fixes 11 questions and breaks 11 others. Its real gain is in putting *more* relevant papers in the top 10, and putting them *higher*, and a simple pass or fail cannot see that. **Choose the score that matches what your user cares about**, then look at both lists of questions.

## 6. The trap: trying many things

You try 20 prompts on your 50 test questions and keep the best. It scored higher than the original. Did you improve anything?

We tested this. We made 200 "new versions" of BM25 by adding small random noise to its scores. None of them is a real improvement. On average they are slightly worse, by 0.004. Then we picked the best one, the way people pick prompts:

| Versions tried | Gain on the 50 questions you looked at | Gain on the other 175 |
|---|---|---|
| 1 | -0.003 | -0.004 |
| 5 | +0.004 | -0.004 |
| 20 | +0.008 | -0.004 |
| 100 | +0.011 | -0.001 |

The more useless versions you try, the better the best one looks. On new questions, the gain is gone. You did not find a better system. You found the one that got lucky on your 50 questions.

This is why you keep a final set. Try whatever you like on the development set. Then run the winner **once** on the final set, and report that number.

## 7. LLM as a judge

For free text, code often cannot decide. So we ask another LLM: is this answer correct? It is fast and cheap, and it makes mistakes. **A judge is a system too. Test it before you trust it.**

### Test the judge

Take 100 answers. Grade them yourself. Let the judge grade them too. Then compare.

Do not stop at "how often do they agree". Suppose 80 of your 100 answers are good. A broken judge that says "pass" every single time agrees with you 80% of the time.

**Cohen's kappa** removes the part that is luck:

$$
\kappa = \frac{\text{agreement} - \text{agreement by luck}}{1 - \text{agreement by luck}}
$$

| Judge | Agreement | Kappa |
|---|---|---|
| Always says pass | 80% | 0.00 |
| Makes 12 mistakes in 100 | 88% | 0.62 |

*(These two judges are made up, to show the maths.)*

**Work out the second one by hand.** You pass 80 of 100. The judge also passes 80. By luck, you would both say pass $0.8 \times 0.8 = 0.64$ of the time, and both say fail $0.2 \times 0.2 = 0.04$. Luck gives 0.68. So $\kappa = (0.88 - 0.68)/(1 - 0.68) = 0.62$.

A kappa of 0 is no better than guessing, and 1 is perfect. Get a second person to grade the same 100 as well. If two people only reach 0.6 with each other, do not expect more from a machine. Make the question clearer first.

### Correct its score (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Our second judge passes 92.5% of good answers, and correctly fails 70% of bad ones. Look at what it reports:

| True pass rate | Judge reports |
|---|---|
| 60% | 67.5% |
| 80% | 80.0% |
| 95% | 89.4% |

You improve from 60% to 95%, a gain of 35 points. The judge sees 22. **An imperfect judge makes real improvements look smaller**, and makes a weak system look better than it is.

You can undo this. Let $c$ be the share of good answers it passes, $f$ the share of bad answers it fails, and $r$ the rate it reports:

$$
\text{true rate} = \frac{r + f - 1}{c + f - 1}
$$

Check it: $(0.675 + 0.70 - 1)/(0.925 + 0.70 - 1) = 0.375/0.625 = 0.60$. Correct.

This only works if you know $c$ and $f$, which is one more reason to grade those 100 answers. Both are estimates with ranges of their own, so do not expect the second decimal to mean anything.

### Known habits of LLM judges

| Habit | What happens | Fix |
|---|---|---|
| Position | When comparing two answers, prefers one place, often the first | Ask twice with the order swapped. Count it only if both agree |
| Length | Prefers longer answers, even when they add nothing | Say in the instructions that length does not count, and check it |
| Itself | Tends to prefer text from its own model family | Judge with a different model |
| Politeness | Passes a confident, wrong answer | Give it the correct answer to compare with |

### A judge prompt that works

```text
You check answers from a support assistant.

Question: {question}
Correct answer, written by a person: {expected}
Assistant's answer: {answer}

Decide PASS or FAIL.
PASS only if every fact agrees with the correct answer, and nothing important is missing.
Ignore length, tone and spelling.

Write one sentence saying which fact decided it. Then write PASS or FAIL on its own line.
```

Three choices matter here. It has the correct answer, so it compares and does not have to know. It asks one question, not five. And it gives its reason *before* the decision, so the reason can shape the decision and is not an excuse written afterwards.

### Many versions: from pairs to a rating (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Sometimes no correct answer exists, as with a summary or a friendly reply. Then you show two answers and ask which is better. That brings two new problems.

**The order.** You ask about 100 pairs, always with A first, and the judge picks A 75 times. Now ask again with B first. Say A wins both times on 40 pairs, B wins both times on 25, and on the other 35 the judge simply picked whichever came first. The 75% was $40 + 35$. The honest result is 40 against 25, with 35 ties. *(Made-up numbers.)* This is not a rare fault. In 2023, Zheng et al. (below) gave judges two very similar answers and swapped them. GPT-4 gave the same verdict 65% of the time, and GPT-3.5 46%. Newer judges may be better, so measure yours. Swapping costs only a second call.

**The ladder.** With ten versions there are 45 pairs. A **rating** turns the wins into one number for each version. If A beats B in 2 of 3 games, its odds are 2 to 1. The usual scale, borrowed from chess, writes odds as a gap in points:

$$
\text{gap} = 400 \times \log_{10}(\text{odds})
$$

*By hand.* A beats B 60 times in 90, so the odds are 2 and the gap is 120. B beats C 75 times in 100, so the odds are 3 and the gap is 191. The gaps add up to 311, because the odds multiply: $2 \times 3 = 6$. So the ladder predicts that A beats C in $6/7 = 86\%$ of games, though they never met.

That is a prediction, not a fact. If A really beats C only 55% of the time, one ladder does not describe your versions. Perhaps C is good at one kind of question. Test a few such pairs directly. Real programs fit all the ratings at once with the Bradley-Terry model, which [lesson 7.34](../advanced/34-dpo.md) explains.

Public "arena" boards work this way, with votes from visitors. [Lesson 6.20, section 8](../../06-llms-from-scratch/intermediate/20-evaluating-base-models.md) shows how to read them: how few points separate a winner from a coin flip, and why the best of many private tries is too high (the trap of section 6). And those visitors did not ask your customers' questions. So use a board to pick three candidates, and your own test set to choose.

## 8. Make it automatic

A test you run by hand gets forgotten. Put it where your code goes:

- **On every change:** 30 to 50 fast examples, code checks only. It should take under a minute.
- **Every night:** the full development set, with the LLM judge.
- **Before release:** the final set, compared with the version users have now, question by question.

Do not block a change because the score fell by one point. That is noise, and people will learn to ignore the alarm. Block it when the paired range is clearly below zero, or when a case marked as *must pass* fails.

Always save every output, not just the score. When the number drops, you will want to read what changed.

**LLM answers change from run to run,** even with the same input. If a case sometimes passes, run it five times and record how often. A case that passes 3 times out of 5 is a problem, even if today's run was lucky.

## Exercises

**1. By hand.** You and a judge each pass 90 of 100 answers, and you agree on 84 of them. Work out kappa. (Answer: luck is 0.82, so kappa is 0.11. The 84% sounded good and is nearly worthless.)

**2. Fixed and broken.** Your new prompt fixes 9 questions and breaks 4. Is it better? Use `mcnemar`. (Answer: p = 0.27. You cannot say.)

**3. Plan a test.** You want to know a pass rate near 90% to within about 3 points either way. Use `wilson` to find how many examples you need. (Answer: about 380.)

**4. Your own set.** Pick something you have built. Write 30 examples: 15 from real use, 5 known failures, 5 edge cases and 5 with no answer. Run it. Give the score with its range, and the score for each tag.

**5. Harder.** Using section 6, change the code so the 200 versions contain one that is truly better by 0.02. How often does "pick the best of 20 on 50 questions" find it? How many questions do you need to find it 80% of the time?

## Check yourself

<details>
<summary>Your demo passed 20 out of 20. What can you claim?</summary>

That the true pass rate is probably above 84%. Not that it always works.
</details>

<details>
<summary>Why compare two systems on the same questions?</summary>

Hard questions are hard for both. Subtracting question by question removes that noise, so you need far fewer examples.
</details>

<details>
<summary>You tried 30 prompts, and the best beats the old one by 4 points on your development set. What next?</summary>

Run that one prompt, once, on the final set against the old one. Some of the 4 points is luck from choosing the best of 30.
</details>

<details>
<summary>A judge agrees with people 90% of the time. Is it good?</summary>

You cannot tell yet. If 90% of answers are good, a judge that always says pass gets the same number. Look at kappa, and at how many bad answers it catches.
</details>

## Summary

- A score needs a range. With 10 examples, the range is so wide the score is almost useless.
- Compare systems on the same questions, one by one. It is free, and it cut our range by more than half.
- The best of many tries looks better than it is. Keep a final set and use it rarely.
- An LLM judge must pass its own test before it grades anything.
- Start today with 30 examples. A small honest test beats a big one you never build.

**Next: [7.6 Keyword Search: BM25 from Scratch](06-keyword-search-bm25.md).** We build our first search engine, and use this way of testing on every change we make.

## Further reading

- Zheng et al., [*Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*](https://arxiv.org/abs/2306.05685) (2023). Where the position and length habits were measured.
- Cohen, *A Coefficient of Agreement for Nominal Scales* (1960). The original kappa.
- Dror et al., *The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing* (2018).
