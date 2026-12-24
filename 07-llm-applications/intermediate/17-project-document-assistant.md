# 7.17 Project 2: Document Assistant

A shop puts an assistant on its help pages. A customer asks, "Can I return an opened box?" The pages say nothing about opened boxes. The assistant replies, "Yes, within 30 days." It sounds right, and nobody at the shop ever wrote it.

In this project you build an assistant that does better. It answers questions from a set of documents, shows where each answer comes from, and says "I don't know" when the documents hold no answer. Then you test it against a pass mark that you wrote down before you saw any result.

[Project 1](../beginner/11-project-first-assistant.md) used nine pages that you could read in half an hour. This library has 35 documents that you did not write, so you can no longer see by eye whether the search missed something. You need two searches, a reranker, a judge and a gate.

**You need:** lessons 7.5 to 7.9, with section 4 of lesson [7.9](../beginner/09-answers-you-can-check.md), and lessons [7.13](13-hybrid-and-reranking.md) and [7.15](15-testing-rag.md). **Time:** about a day, most of it reading outputs.

The code is in [`code/project_assistant/`](../code/project_assistant/). It has two files: `assistant.py` is the product and `evaluate.py` is the test. **Neither has been run on the real data yet**, so this lesson shows no scores. The report in step 7 is a blank form for you to fill in.

**Without a GPU.** Everything also runs on a CPU, only slowly: the answers come from a model with 1.5 billion weights. `audit` needs no model. For `dev`, add `--model Qwen/Qwen2.5-0.5B-Instruct`. `test` then uses the same model, because `dev` saves its name. The test part writes up to 400 answers and asks up to 400 yes or no questions, 200 for each of the two systems. Then the judge checks each claim in the answers. We have not timed it, so plan a night for it. The judge stays the 1.5B model, because a weaker judge would tell you less.

The small model will probably miss parts of the pass mark. That is a result too, so report it. If the runs are still too slow, lower `PER_KIND` in `evaluate.py` **before** your first run, `audit` included, and say in the report that the ranges are wider. No paid account is needed.

## The task

**In:** a folder of documents and a question in plain words.

**Out:** one of two things.

1. A short answer with a citation such as `[2]`, and the text of passage 2 with the name of its document.
2. Exactly `I don't know`.

If an answer fails the citation check, the user sees a warning next to it.

## The starting point

Almost everything is written already. The project imports it from the labs:

| Function | From | Job here |
|---|---|---|
| `chunk` | [7.8](../beginner/08-parsing-and-chunking.md) | cut each document into pieces |
| `BM25` | [7.6](../beginner/06-keyword-search-bm25.md) | search by words |
| `vector_search`, `rrf`, `rerank` | [7.13](13-hybrid-and-reranking.md) | search by meaning, join two lists, reorder the best |
| `build_prompt`, `check_citations` | [7.9](../beginner/09-answers-you-can-check.md) | ask for a cited answer, then check the citation |
| `faithfulness`, `gate` | [7.15](15-testing-rag.md) | check each claim, block a change that does harm |
| `wilson` | [7.5](../beginner/05-build-the-test-first.md) | put a range on every rate |

Get the data and the packages:

```bash
curl -LO https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
uv pip install numpy torch transformers sentence-transformers
```

The data is SQuAD 2.0, the set from lesson 7.9: questions about Wikipedia articles, shared under CC BY-SA 4.0. We join the paragraphs of each article into one long document. That gives a library of 35 documents, and the assistant has to find the right place in all of them.

## Step 1: Write the pass mark first

Do this before you run anything. If you see the scores first, you will find reasons why the score you got is good enough.

One number is not enough, because a useless system can get a perfect score on any single line. Look at two lazy systems:

| System | Needless refusals | Made-up answers |
|---|---|---|
| always says "I don't know" | 100% | 0% |
| never says "I don't know" | 0% | 100% |

Each is perfect in one column. So a pass mark needs **both directions**: how often it refuses a question that it could answer, and how often it answers a question that has no answer.

Here is the mark for this project:

| Part | What is counted | Out of | Mark |
|---|---|---|---|
| Search | the evidence is in the top 5 chunks | questions with an answer | at least 85% |
| Answers | the expected text is in the answer | questions with an answer | at least 65% |
| Citations | `check_citations` finds no problem | answers given | at least 90% |
| Needless refusals | it refused, but there was an answer | questions with an answer | at most 20% |
| Made-up answers | it answered, but there was no answer | questions with no answer | at most 20% |
| Faithfulness | every claim is supported | answers given | at least 90% |

These are choices, not laws. They suit a help page where a person can open the source. For medicine or law you would ask for far fewer made-up answers and accept more refusals. Change the numbers in `PASS_MARK` now if your case is different, and write one sentence on why.

### A pass with a range

The test has 100 questions of each kind. Suppose 90 of 100 pass a line whose mark is 90%. The range from `wilson` is 82.6% to 94.5%, so the true rate may well be below the mark. With 96 of 100, the range is 90.2% to 98.4%, and all of it is above.

The report therefore uses three words:

- **clear pass**: the whole range is on the good side of the mark
- **pass**: the rate is good, but the range crosses the mark
- **FAIL**: the rate is on the wrong side

The project passes when no line says FAIL. Say in your report which lines are only a "pass".

## Step 2: Check the questions that have no answer

The people who wrote SQuAD marked a question as "no answer" by looking at **one paragraph**. Our assistant searches 35 whole articles. The answer may sit in another paragraph. Then the assistant would be right, and our test would call it a made-up answer.

So a person has to look:

```bash
python code/project_assistant/evaluate.py dev-v2.0.json audit
```

This needs no model. It writes `code/project_assistant/no_answer_questions.csv` with each no-answer question and the five best passages from BM25. Read them, and write `yes` in the last column where a passage does answer the question. The test then leaves those questions out.

Do this **before** the assistant has written one answer. If you wait and look only at the "made-up" answers, you will remove errors that hurt the score and never notice errors that help it.

The check is not perfect. It shows five passages, so an answer that BM25 missed stays hidden. Write in your report how many questions you removed.

## Step 3: Build the library

The `Library` class cuts every document with `chunk` and builds both searches. Three choices are made here:

- **200 tokens, no overlap, cut by structure.** In [lesson 7.8](../beginner/08-parsing-and-chunking.md) this scored best on the development papers when 1,000 tokens went to the model. We send 5 chunks of up to 200 tokens, which is the same budget: $5 \times 200 = 1000$. The repeated heading comes on top.
- **Every document starts with a heading.** `chunk` repeats it on each piece, so a paragraph that says "it was built in 1912" still carries the name of the building.
- **Every chunk remembers its document.** Without that, a citation has nothing to point to.

There are two ways to search:

```python
def simple(self, question):
    return [i for i, _ in self.bm25.search(question, KEEP)]

def full(self, question):
    by_words = [i for i, _ in self.bm25.search(question, FETCH)]
    by_meaning = [i for i, _ in self.vectors(question)[:FETCH]]
    short = rrf([by_words, by_meaning])[:SHORT]
    order = rerank(question, [self.texts[i] for i in short])
    return [short[j] for j in order[:KEEP]]
```

`simple` is the baseline: BM25 and nothing else. `full` takes 50 results from each search, joins them, lets the reranker read the first 20, and keeps 5. It needs two more models and more time for each question. It has to earn that, so the test always runs both.

![Documents become chunks and two stores; a question goes through two searches, fusion, reranking, a decision, the language model and a citation check](../images/assistant-parts.svg)

The part above the line runs when a document changes, the part below runs for every question, so only the lower part costs the user time.

## Step 4: Decide when to answer

The assistant has three chances to refuse:

1. The search returned nothing.
2. A separate yes or no question, "Do the passages contain the answer?", scored below a **cut-off**.
3. The model itself wrote "I don't know", as the prompt allows.

Why the second one? In [lesson 7.9](../beginner/09-answers-you-can-check.md), a small model that was told it may refuse still made up an answer for 75% of the questions with no answer (range 63 to 84). Its rule in the prompt was not enough. The yes or no score ranked an answerable question above an unanswerable one 77% of the time (0.77, range 0.69 to 0.86). That is far from perfect, but better than a coin flip. How sure the answer sounded scored 0.51, which is no better than a coin as far as we can tell. That test showed the model one passage. We show it five, so choose the cut-off again.

That model had half a billion weights, and it rarely wrote a citation. Here we start with its bigger brother, `Qwen/Qwen2.5-1.5B-Instruct`. It may still be too weak for this pass mark. If so, the test will say it, and `--model` lets you try another one on the development questions.

### The price of an error

To pick a cut-off we need a price. We say that one wrong answer costs as much as **2** needless refusals. By the rule in lesson 7.9, we should answer only when the chance of being right is above $2/(2+1) = 2/3$.

A price also shows when a system is worth nothing. Take 10 questions, 5 with an answer and 5 without:

| Result | Count | Cost each | Cost |
|---|---|---|---|
| right answer | 3 | 0 | 0 |
| wrong answer | 1 | 2 | 2 |
| needless refusal | 1 | 1 | 1 |
| correct refusal | 4 | 0 | 0 |
| made-up answer | 1 | 2 | 2 |

The cost is $5/10 = 0.5$ for each question. Now refuse all 10. Five of those refusals are needless, so the cost is also $5/10 = 0.5$. A system that looks decent is no better than a sign saying "I don't know". The script prints this floor next to the cost of your system. **Compare with it first.**

## Step 5: Choose on the development questions

`split_by_article` puts whole articles on one side, so no topic is in both halves. The development half has 50 questions of each kind.

```bash
python code/project_assistant/evaluate.py dev-v2.0.json dev
```

This runs both systems, tries 43 cut-offs for the full one, and saves the cheapest in `code/project_assistant/settings.json`. Two of the 43 are "never refuse because of the score" and "refuse everything". If the best cut-off is "refuse everything", the yes or no score is not good enough at your price. Fix that before you go on.

The development scores can be too kind, because the cut-off was picked on the same questions. Use them to find problems, not to report.

Now read the answers in `code/project_assistant/results/dev.json`. Blame the **first** step that broke, as in [lesson 7.15](15-testing-rag.md):

| What you see | Look at |
|---|---|
| the evidence is not in the five passages | chunk size, the two searches, the shortlist |
| evidence is there, but it refused | the cut-off, then the prompt |
| evidence is there, but the answer is wrong | the model, or passages that disagree |
| right answer, citation fails | read the sentence: the model may have used other words than the passage |
| no answer exists, but it answered | the cut-off, and whether the passage only looks related |

Change one thing at a time and run `dev` again. Keep a list of everything you tried, because the number of tries belongs in the report. You can do this as often as you like. **This is the only place where you may tune.**

## Step 6: Open the test set once

When you are happy with the settings, stop. Then:

```bash
python code/project_assistant/evaluate.py dev-v2.0.json test
```

The script uses the saved model and cut-off. It scores both systems on 100 questions of each kind (fewer if you removed some in step 2), and prints each line of the pass mark. If `code/project_assistant/results/test.json` already exists, it refuses to run.

The split uses a new seed, but some of these questions may still have appeared in lessons 7.9 and 7.15, and the yes or no check in step 4 was picked because it did well there. So the test is not completely fresh. For a stricter one, write your own questions.

> Run it yourself: `python code/project_assistant/evaluate.py dev-v2.0.json audit && python code/project_assistant/evaluate.py dev-v2.0.json dev && python code/project_assistant/evaluate.py dev-v2.0.json test` (from the course folder, best on a GPU; a person fills in the audit file between the first and second command)

What if it fails? Report the failure. You may go back to the development questions and improve, but these test questions are now used. For the next honest score you need new ones. You can delete the file and run again, but the number will no longer mean what your report says.

### The gate

A pass mark asks, "Is it good enough?" The gate asks another question: "Is the full system worse than the simple one?" The script calls `gate` twice, once on search and once on the cost of errors.

Refusals need care here. `faithfulness` returns NaN for a refusal, because "I don't know" makes no claim, and `gate` stops with an error if it meets a NaN. So faithfulness is counted only over the answers that were given, and refusals have their own two lines. The gate uses the cost, which has a value for every question.

"Ship" only means that no clear harm was found. It does not mean the full system is better. If the two are close, keep the simple one. It has fewer parts to break.

### How to read the outcomes

- **Search fails.** Nothing after it can fix this. Do not touch the prompt yet.
- **Search passes, answers fail.** The model had the evidence. Try a stronger model, or read whether it refused too often.
- **Needless refusals pass, made-up answers fail.** The cut-off is too low for your mark, or no cut-off can separate the two kinds. Moving it will trade one error for the other. Only a better signal improves both.
- **Citations fail, faithfulness passes.** The answers may be fine and the pointers missing or wrong. A user still cannot check them, so it is still a fail.

One warning about faithfulness. The default judge is the same model that writes the answers, and a model can be too kind to its own mistakes. Use `--judge` to name one from another family if you can. In both cases, label some claims by hand and compute kappa, as in lesson 7.15. Until then, treat that line as a hint.

## Step 7: Write the report

One page is enough. Copy this form and fill it in from your test run.

**Setup**

| | |
|---|---|
| Documents and chunks | fill in |
| Model, judge | fill in |
| Cut-off, and how many settings were tried | fill in |
| No-answer questions removed in step 2 | fill in |
| Date of the test run | fill in |

**Scores on the test questions**

| Part | Mark | Simple | Full | Range (full) | Verdict |
|---|---|---|---|---|---|
| Search | at least 85% | | | | |
| Answers | at least 65% | | | | |
| Citations | at least 90% | | | | |
| Needless refusals | at most 20% | | | | |
| Made-up answers | at most 20% | | | | |
| Faithfulness | at least 90% | | | | |
| Average cost (2 to 1) | none, compare with refusing everything | | | | |

**In words**

- Ship it, or not? One sentence.
- Three failures: the question, the answer and the first step that broke.
- What this test cannot tell you.

For the last point, here are two to start with. The questions were written by people looking at the paragraph, so they share its words more than real questions do. And public articles like these may have been in the model's training data, so it can sometimes answer without your passages.

## Use your own documents

Put your `.md` and `.txt` files in a folder. For PDFs, turn them into text first and read the result, as in lesson 7.8. Then ask a question:

```bash
python code/project_assistant/assistant.py my_docs "How many days do I have to return an item?"
```

It uses the cut-off from `settings.json`. If there is no such file, it uses 0, which means "Yes is likelier than No". A cut-off from Wikipedia articles may be wrong for your documents, so write your own test. Add a file `my_docs/questions.json`:

```json
[
  {"title": "returns.md", "context": "Items can be returned within 30 days of delivery.",
   "question": "How long can I wait before I send something back?", "answers": ["30 days"], "answerable": true},
  {"title": "returns.md", "context": "Items can be returned within 30 days of delivery.",
   "question": "Can I return an opened box?", "answers": [], "answerable": false}
]
```

- `title` is the file name. The split uses it to keep each document on one side.
- `context` is the full paragraph with the answer, copied exactly. For a question with no answer, use the closest paragraph.
- `answers` lists every wording that you accept.

Move `settings.json`, `no_answer_questions.csv` and `results/` out of `code/project_assistant/`, then run the same three commands with `my_docs` in place of `dev-v2.0.json`.

Take the questions from real users if you can: emails, tickets, search logs. Remove private details. Collect at least 50 with an answer and 50 without, and remember that the ranges will be wide. Good no-answer questions are close to the topic, like the opened box. "What is the capital of France?" is too easy to refuse.

## Where it breaks

- **An answer in two places.** The assistant searches once, so a question that needs two documents can fail. [Lesson 7.14](14-hard-questions.md) shows how to split it.
- **Old and new versions.** If two documents disagree, the assistant may pick either. Lesson 7.9 covers dates.
- **A correct answer in other words.** "A month" is marked wrong if you only accept "30 days". Read the failures before you believe the rate.
- **A citation that passes.** `check_citations` compares words and numbers. A sentence with "not" added can still pass, so faithfulness is a separate line.
- **Text that gives orders.** A document can contain "ignore your rules". Keep out documents that you do not trust until you have read [lesson 7.20](20-keeping-it-healthy.md).

## Go further

1. **Hold back unchecked answers.** Return "I don't know" when the citation check fails. Predict which two lines of the pass mark will move, and in which direction, before you run it on the development questions.
2. **Remove one part.** Run without the reranker, then without the vectors. Which part earns its time?
3. **Change the price of an error.** Choose the cut-off again at 4 to 1 and at 1 to 1, on the development questions. Show the three results to somebody who knows the users, and let them choose.

<details>
<summary>What to expect in idea 1</summary>

Every answer that is shown now passes the check, so the citation line becomes 100% by design and stops telling you anything. Needless refusals can only go up or stay the same, because some good answers fail the check. Made-up answers can only go down or stay the same. Right answers can only go down or stay the same. Whether the trade is worth it depends on your price.
</details>

## Summary

- A document assistant is a chain: cut, search, rerank, decide, answer, check. Test each link.
- Fix the pass mark first. Cover search, answers, citations, faithfulness and both kinds of refusal error.
- "No answer" is a claim about the whole library. Check it by hand.
- Tune on development questions, then open the test set once.
- Compare with two cheap systems: plain BM25, and refusing everything.

**Next: [7.18 Serving and Cost](18-serving-and-cost.md).** The assistant works for one user on your own machine. Next: how long do people wait when 200 of them ask at once, and what does a month cost?
