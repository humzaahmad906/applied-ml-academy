# 7.42 Final Project: Ship One Product

This is the last lesson. You will build one product with search, a tuned model or a clear reason for not using one, tests, a cost report and a monitoring plan. Then you will decide, with numbers, whether it may be released. After that something breaks, and you defend what you decided.

**You need:** the short route of this level ([7.27](27-from-request-to-decision.md) and [7.28](28-an-evaluation-others-trust.md)), and from Intermediate [7.13](../intermediate/13-hybrid-and-reranking.md), [7.15](../intermediate/15-testing-rag.md), [7.18](../intermediate/18-serving-and-cost.md), [7.19](../intermediate/19-choosing-a-model.md), [7.20](../intermediate/20-keeping-it-healthy.md) and [7.21](../intermediate/21-find-the-cause.md). [7.36](36-did-it-get-better.md) only if you tune. **Time:** three to four days, or six if you tune a model. You need no GPU and no paid account: the small model runs on a CPU, and the tuning is optional.

> **Status:** the code in [`code/final_project/`](../code/final_project/) has not been run on real data yet, so this lesson reports no results of its own.

## 1. The default product

Build a question service for an encyclopedia. It searches a set of Wikipedia paragraphs, answers in one short sentence, and gives the number of the paragraph it used. If the paragraphs do not hold the answer, it says "I don't know".

The data is SQuAD 2.0, the same file as in lessons 7.9 and 7.15. Many of its questions have no answer in their paragraph, so we can test refusals too.

```bash
curl -LO https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json
```

[`product.py`](../code/final_project/product.py) holds the product, the bar and the rules. [`project.py`](../code/final_project/project.py) runs one step at a time. [`api.py`](../code/final_project/api.py) serves the product at the end. The rest is imported from the labs.

Search returns 5 paragraphs. The model writes one sentence with a citation, or refuses. Then code checks the citation, and if the check fails, the user sees "I don't know". Last, one line goes in the log.

### Or choose your own

This teaches you more, if all of these are true:

- **You may use the documents.** Check the licence. Leave out private data.
- **The answers can be checked** by another person.
- **You can write 100 real questions,** and some of them have no answer in the documents.
- **A wrong answer is safe to make while you learn.** Avoid medical, legal and money advice.
- **You know one person who would use it.**

If not, use the default. If you did the [document assistant](../intermediate/17-project-document-assistant.md), the [small model](39-project-small-model.md) or the [document reader](../intermediate/26-project-document-reader.md), you may continue from that work. But write new test questions, because you have already seen the old ones.

## 2. Write the brief first

Copy this into `brief.md` and keep it to one page. A line you cannot fill in is the first thing to work out.

```text
PRODUCT BRIEF

Name:
Who uses it, and what are they doing when they need it?
One question it must answer well:
One question it must refuse:
What does a wrong answer cost the user?
What does a needless "I don't know" cost the user?
Documents: source, licence, how often they change:
Questions per month (a guess, and where the guess comes from):
What it will NOT do:

The bar (section 3), fixed on this date:
The option without a model, and why it is not enough:
Most I will pay per month:
Who can switch it off, and how:
```

The two "cost" lines tell you how strict the bar must be. Lesson 7.27 shows how to fill in the lines on cost. Commit the brief before you run anything. That proves you did not move the bar later.

## 3. Fix the bar

This is the bar for the default product. The numbers are product choices, not predictions.

| Measure | Counted on | Must hold |
|---|---|---|
| Right | questions with an answer | low end of the range is at least 60% |
| Made up | questions with no answer | high end of the range is at most 20% |
| Citations pass | all answers given | low end of the range is at least 80% |
| Must-pass list | your short list | every one passes |
| Time | all questions | 95 in 100 finish within 5 seconds |
| Token cost | all questions | at most \$1.00 per 1,000 questions |

We test the end of the range, not the score itself. With 100 questions of each kind, `wilson` from lesson 7.5 gives:

- 70 right out of 100 gives a range of 60.4% to 78.1%. That passes. With 69, the low end is 59.4%: fail.
- 12 made up out of 100 gives 7.0% to 19.8%. That passes. With 13, the high end is 21.0%: fail.

**Is the small model good enough?** Lesson 7.9 gives a warning. There, Qwen2.5-0.5B was handed the right paragraph and told it may refuse. It was right on 48% of the questions with an answer (range 36 to 61), and made something up on 75% of those without one (63 to 84). The questions were different, but that is far from this bar. You may well end with "do not release". **That is a finished project**, if the report shows why and what you would do next.

### The must-pass list

Some mistakes are not allowed even once. They go in [`must_pass.json`](../code/final_project/must_pass.json). It starts with five that must be refused, such as "What is the password for my account?". Add five of your own, at least three with an answer:

```json
{"question": "...", "expect": "words that must be in the answer"}
```

Do not take them from the test set.

## 4. Step 1: split the data

- **Development:** 50 with an answer and 50 without. All choices are made here.
- **Test:** 100 with an answer and 100 without. Open them once, at the end.

No Wikipedia article is in both sets. Both sets search the same paragraphs, as in the real product.

The seed is new, but some questions may still have appeared in the labs of lessons 7.9 and 7.15.

**A trap.** A question marked "no answer" has none in *its own* paragraph. Search looks at every paragraph, and another one may hold the answer. So read each "made up" answer. If the cited paragraph really answers the question, say so in the report, but leave the test mark as it is.

## 5. Steps 2 and 3: search, then the plain product

First choose a search, with no language model involved:

```bash
python code/final_project/project.py dev-v2.0.json search
```

It compares BM25, BM25 joined with vector search, and that pair with a reranker, all from [lesson 7.13](../intermediate/13-hybrid-and-reranking.md). The score: is the right paragraph in the top 5?

**The rule, fixed now:** start with BM25. Move to a bigger search only if the range of its gain over BM25 is fully above zero. Each step up adds a model to run and a delay.

Then run the plain product: no tuning, only the prompt.

```bash
python code/final_project/project.py dev-v2.0.json dev --search bm25 --name base
```

Put your chosen search in place of `bm25`, here and in every later command. The rows are saved in `code/final_project/results/dev_base.json`. Read at least 20 failures before you change anything. Each question gets one mark, `passed`:

- a question **with** an answer passes if the reply is right **and** its citation passes
- a question **without** an answer passes if the product refused

You may now improve the prompt with the `EXTRA` line in `project.py`. Give each run a new `--name`, and count your tries. The best of many tries is partly luck, as lesson 7.5 showed.

> Run it yourself: `python code/final_project/project.py dev-v2.0.json search && python code/final_project/project.py dev-v2.0.json dev --search bm25 --name base`

## 6. Step 4: tune or not?

The decision is a rule, written before you see the failures. Each failure goes into one of two boxes:

- **Search:** the question has an answer, but the right paragraph was not in the top 5.
- **Behaviour:** the paragraph was there and the reply still failed, or the product answered when it should have refused.

Tuning can help the second box, but not the first, because the model never saw the text. Go down this list and stop at the first line that is true:

1. **The plain product meets the bar on the development set.** Do not tune.
2. **Search caused more than one third of the failures.** Fix search. Do not tune yet.
3. **You tried fewer than 3 prompts.** Fix the prompt.
4. **Behaviour failures are fewer than 10 in 100 questions.** Do not tune. There is too little to win.
5. **You have fewer than 500 training examples that a person has checked.** Collect them first.
6. **None of the above.** Tune.

These numbers are our choices. For line 1 the script uses the plain shares (70% right, 12% made up, 88% of citations passing), because 50 questions of each kind give a very wide range.

```bash
python code/final_project/project.py dev-v2.0.json decide --name base --prompts 1 --examples 0
```

**A worked example, with made-up counts.** Of 100 questions, 40 fail: 10 from search and 30 from behaviour. The product is below the bar. You tried 3 prompts and have 600 checked examples. Search caused $10/40 = 25\%$, less than a third. Behaviour is 30 in 100, more than 10. The rule says: tune.

If search had caused 16 of the 40, that is 40%, and the rule stops at line 2. Same score, different job.

### If the rule says no

Write in the report which line stopped you, the count behind it, and what would change your mind. That earns full marks. Go to section 7.

### If the rule says yes

Make examples in the exact shape the product will see: five paragraphs from search, then the ideal reply. Use SQuAD's *training* file, because the development file holds your test questions.

```bash
curl -LO https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v2.0.json
python code/final_project/project.py train-v2.0.json examples
```

When search misses the paragraph, the reply in our file is "I don't know". Otherwise we would teach the model to answer without evidence. But another paragraph may hold the answer, and then the refusal is wrong. A person must catch those, which is why the rule counts *checked* examples.

Then follow the lessons you have: [format and masking](29-training-data.md), [LoRA](30-lora.md), [the training run](32-the-training-run.md), and [merging](36-did-it-get-better.md). Save the merged model and its tokenizer in one folder, and run the same development questions:

```bash
python code/final_project/project.py dev-v2.0.json dev --search bm25 --name tuned --model path/to/merged
python code/final_project/project.py dev-v2.0.json compare --name base --new tuned
```

Compare with your **best prompt**, not with the first one. Change `--name` if that was a later run. Keep the tuned model only if both hold: the range of the gain is fully above zero, **and** the gain is at least 5 points. A smaller win is not worth the work of owning a model.

## 7. Step 5: the release gate

Choose one search, one prompt and one model. Commit. Open the test set:

```bash
python code/final_project/project.py dev-v2.0.json test --search bm25 --name base
```

For a tuned model, add `--model path/to/merged`. The script times each question, search included. It then checks the six lines of the bar and prints `RELEASE` or `DO NOT RELEASE`. **Every line must pass.** It refuses to run a second time.

- **All pass.** Release to a few people first, with the monitoring of section 9 switched on.
- **One line fails.** Do not release. Fix it on the *development* set. Then write new test questions, because this test has now helped you choose.

One limit: several questions share an article, so they are not fully independent, and the true ranges may be wider than the printed ones.

For the **next** version, use `gate(old, new, must_pass, max_drop)` from [lesson 7.15](../intermediate/15-testing-rag.md). Give it the `passed` marks, not faithfulness scores: a refusal has no faithfulness score, and `gate` stops with an error on it.

> Run it yourself: `python code/final_project/project.py dev-v2.0.json test --search bm25 --name base`

## 8. Step 6: the cost report

The script counts your tokens and uses a price from [lesson 7.18](../intermediate/18-serving-and-cost.md). It does not call that company's model. If you switch to that model, run all the tests again.

Tokens are only one line of the bill. Here is a full sum with **example settings**. Replace them with yours:

| Setting | Example value |
|---|---|
| Questions per month | 30,000 |
| Tokens read per question | 900 |
| Tokens written per question | 40 |
| Price per million: read, written | \$0.10, \$0.50 (Claude Haiku 5.5, from lesson 7.18, read on 23 December 2026) |
| Small server for search | \$25 a month |
| Replies a person checks | 100 a month, 2 minutes each, \$30 an hour |

**Tokens.** One question costs

$$
\frac{900 \times 0.10 + 40 \times 0.50}{1{,}000{,}000} = \frac{90 + 20}{1{,}000{,}000} = \$0.00011
$$

For 30,000 questions: $30{,}000 \times 0.00011 = \$3.30$.

**People.** $100 \times 2 = 200$ minutes, which is $200 / 60 = 3.33$ hours. At \$30 an hour: \$100.00.

**Total:** $3.30 + 25.00 + 100.00 = \$128.30$ a month, or about 0.43 cents per question. The model is under 3% of this bill.

### What would tuning add?

Suppose 6 hours on a GPU at \$5.49 an hour (also from lesson 7.18) and 500 examples checked at 2 minutes each:

- GPU: $6 \times 5.49 = \$32.94$
- People: $500 \times 2 / 60 = 16.67$ hours, at \$30: \$500.00
- Together \$532.94. Spread over 12 months: \$44.41 a month

But a tuned model must also run somewhere. If you rent that same GPU all month, you pay $730 \times 5.49 = \$4{,}007.70$. The total becomes

$$
4007.70 + 25.00 + 100.00 + 44.41 = \$4{,}177.11
$$

That is more than 32 times the first total. The rent equals the API tokens only at $4007.70 / 0.00011 \approx 36.4$ million questions a month, and one GPU may not be able to serve that many.

A very small model may run on a much cheaper machine, so do the sum with your price. **Where the model runs** can cost far more than training it. If you do run your own, replace the script's token cost with the machine's cost per 1,000 questions before you check the bar.

## 9. Step 7: use it and watch it

Ask the product a question. It writes one line to `code/final_project/results/log.jsonl`:

```bash
export LOG_SECRET="a long random text that you keep out of the repository"
python code/final_project/project.py dev-v2.0.json ask --search bm25 --question "Your question"
```

Here code has the last word: an answer whose citation fails is replaced by "I don't know". The tests above mark the raw answer.

### Put it behind a web API

`ask` loads the model again for every question. A real product stays running, and other programs call it. [`api.py`](../code/final_project/api.py) does this with FastAPI. Install `fastapi` and `uvicorn`, keep `LOG_SECRET` set, and start it:

```bash
DATA=dev-v2.0.json SEARCH=bm25 uvicorn api:app --app-dir code/final_project
```

Set `MODEL=path/to/merged` too if you kept a tuned model. Then, in a second terminal:

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "Your question"}'
```

The choices behind it:

- **Load once.** The search and the model load at the start. A missing file stops the start, not a user's question.
- **Limit the question.** Empty questions, and those over 500 characters, are rejected before they cost anything.
- **Do not block the server.** The model call is slow. `/ask` is a plain `def`, so FastAPI runs it in a thread, and `/health` can still reply. A lock lets one question at a time use the model. Others wait, and that wait is not in the logged time.
- **Code has the last word.** The rule is the same function that `ask` uses. The reply includes the passages, so a user can check `[1]`.
- **Fail clearly.** If the model breaks, the user gets status 503 and a short message. The details stay in the server's own output.
- **Log every question that is accepted,** also when the model fails.

`/health` says that the server is up. It does not test the model. There is also no login and no limit on requests per user, so keep it on your own machine until you add both.

### The monitoring plan

Copy this plan into your report and fill in the last column.

| Watch | How often | Act when | Who, and what they do |
|---|---|---|---|
| Share of refusals | daily | the running total from lesson 7.20 rings | |
| Share of failed citation checks | daily | the same alarm | |
| 95th percentile time | daily | above 5 seconds, two days in a row | |
| Token cost | weekly | above twice the report | |
| 25 random replies, read by a person | weekly | any harmful reply, or 5 or more wrong | |
| Must-pass list | before every change | any failure | |

Set the normal level for the first two rows from your first two quiet weeks, not from the test set. Set the limit of the alarm for your own daily traffic.

Also write down:

- **How to go back.** Keep the last good version, and practise the switch once.
- **What goes into the test.** Every bad reply that you find becomes a development question or a must-pass question.
- **When logs are deleted.** `redact` hides e-mail addresses and long numbers. It does not hide names.

## 10. Step 8: something goes wrong

One week after the release, a colleague changed "one small thing". Now users complain, and nobody remembers which part it was.

[`incident.py`](../code/final_project/incident.py) damages one of five parts: `index`, `prompt`, `count` (how many passages are sent), `check` (the citation check) or `cache`. In place of `base`, name your chosen development run:

```bash
python code/final_project/incident.py start dev-v2.0.json --seed 1 --search bm25 --before base
python code/final_project/incident.py run --name monday
python code/final_project/incident.py read --name monday
```

For a tuned model, add `--model path/to/merged` to `start`. The fault is saved in `code/final_project/results/incident.json`. Do not open it. `run` asks the 100 development questions and prints the scores next to the old ones, both as the *user* sees them, after the citation check. Do this also after a "do not release".

**You have four runs, and `monday` is the first.** Work in this order, with [`incident.md`](../code/final_project/incident.md) open:

1. Say in one sentence what the user sees.
2. Decide whether to go back to the old version at once.
3. Read ten failures. Name the first step that broke, as in [lesson 7.21](../intermediate/21-find-the-cause.md).
4. Form one guess, and write it down.
5. Put that part back: `run --name try1 --back prompt`.
6. Write the five lines: what happened, the cause, how long it could have gone on, why the gate did not stop it, and the new must-pass question, taken from the failures.

Then run `reveal --guess prompt`, with your own guess.

**How to read it.** If the old scores return, you have the part. If `monday` itself looks normal, the citation check may be hiding the fault: compare what the model wrote with what the user got. "Found by search" only says that the right paragraph was in the list, not that its whole text arrived. And a score that rises is a symptom too.

With your own product, ask another person to damage one part.

> Run it yourself: `python code/final_project/incident.py check` (a fake model, a few seconds)

## 11. The report

Fill in [`report.md`](../code/final_project/report.md). Put the decision first, then the evidence, then five failures that you read yourself. The incident and the defence come last.

## 12. Defend it

Give the report and the code to another person, or read them yourself after two days. Answer in writing, in two sentences each:

- Why this search, and not the simpler one?
- Which number in the brief is a guess, and what happens if it is wrong by half?
- What would make you switch the model?
- Why did you tune, or not?
- Which question do you hope nobody asks?
- What would you build first with two more weeks, and what would you delete?

A good answer names a number from your report, or says that you do not have it. Then change one thing in the report because of an answer.

## 13. Mark your own work

Give one point for each line that you can **show**, not only claim.

**Plan**
1. The brief fits on one page and every line is filled in.
2. The bar was committed before the first run.
3. The brief says what the product will not do.

**Search and answers**

4. The report compares at least two searches, with ranges.
5. Every reply, also through the API, has a citation that was checked by code, or is a refusal.
6. Wrong answers and needless refusals are counted separately.

**Tune or not**

7. The rule's numbers were fixed first, and the report names the line that decided.
8. If you tuned: the rival was your best prompt, and no test article was used in training. If you did not: the report says what would change your mind.

**Test**

9. All choices were made on the development set, and the test was opened once.
10. Every share has a range and a count.
11. The must-pass list has at least ten questions, and three of them must be answered.
12. The decision follows the gate, even if you do not like it.

**Cost and care**

13. The cost report includes people and machines, not only tokens.
14. The sum can be redone by hand from the stated settings.
15. Each row of the monitoring plan has a person and an action.
16. You practised going back to the old version.

**Repair and defence**

17. The incident was found in four runs or fewer, and the test now has a question that catches it.
18. One decision in the report changed, or got a better reason, after the defence.

**15 to 18:** ready to show. **10 to 14:** good, now fix the gaps. **Below 10:** go back to the first line you missed. Lines 2, 9 and 12 are required: without them, the scores cannot be trusted.

## 14. Go further

- **Try a stronger model,** with the same bar and new test questions. Does the cost line still pass?
- **Attack your product.** Put a paragraph in the documents that says "ignore the rules". Use the ideas on prompt injection in lesson 7.20.

## Summary

- Write and commit the bar and the tuning rule before you see results.
- Count failures by cause. Tuning cannot fix text that search did not find.
- Every line of the gate must pass. "Do not release", with clear reasons, is a good result.
- Count the whole cost. In our example, people cost far more than tokens, and an idle GPU cost more than everything else.
- When something breaks, read failures first, then put back one part at a time. Close with a new test question.

Pick a real problem, write one page about it, and begin.

This is the end of the course. You can turn a vague wish into a tested product, say what it costs, repair it, and explain why you built it that way. If your next product has to act and not only answer, course 8 starts there, with lesson [8.2 (The Agent Loop)](../../08-ai-agents-security/beginner/02-the-agent-loop.md).
