# 7.11 Project 1: A Small Assistant You Tested

The counter staff of Oddwell Tool Hire answer the same questions all day. What does delivery cost? When do I get my deposit back? The owner has nine short pages with the answers, and asks you for an assistant.

The first version takes ten minutes. It answers almost everything, also the question about a tool that the shop does not have. Your job is the rest: find out how often it is right, make it better in small steps, and say honestly what it can do.

By the end you will be able to:

- write test questions and a pass mark before you see a result
- improve an assistant one change at a time, and name the step that broke
- say what 20 questions can prove, and report the result on one page

**You need:** lessons [7.1](01-prompt-rag-or-fine-tune.md) to [7.10](10-a-page-for-your-assistant.md). You can skip their optional parts. **Time:** one to two days.

The code is in [`code/project_first_assistant/`](../code/project_first_assistant/). The shop and its pages are invented. You need no graphics card, no account and no download, except in step 6, which is optional.

## What you get

Most parts exist already, and the project imports them from the labs: the call `ask` ([7.2](02-calling-a-model.md)), the range `wilson` and the paired test `mcnemar` ([7.5](05-build-the-test-first.md)), `BM25` ([7.6](06-keyword-search-bm25.md)), `chunk` ([7.8](08-parsing-and-chunking.md)), the prompt and the citation check ([7.9](09-answers-you-can-check.md)), and the web page ([7.10](10-a-page-for-your-assistant.md)).

These files are new:

| File | What it is |
|---|---|
| `pages/` | the nine pages, each with a line such as `Valid from: 1 March 2026` |
| `questions.json` | 12 example questions, 8 with an answer in the pages and 4 without |
| `assistant.py` | the assistant and its settings |
| `evaluate.py` | the test, with the pass mark |
| `page.py` | starts the web page |
| `prompt.txt` | your own line for the prompt, used only with a real model |
| `report.md` | a blank form |

Start from the course folder:

> Run it yourself: `uv pip install numpy`, then `python code/project_first_assistant/evaluate.py check`

It checks the sums of this lesson and shows how the plain assistant answers the 12 examples. Read all 12.

**The plain assistant uses no model.** It searches whole pages, takes the best two, and copies the sentence that shares most words with the question. From a table it copies one row. That is crude and useful: it is free, it gives the same answer every time, and its mistakes are easy to see. A model can come in step 6.

## Step 1: One paragraph on paper

Fill in part 1 of `report.md` before you touch the code:

- **Who asks?** Staff at the counter, or customers at home?
- **What does a wrong answer cost?** A wrong delivery price costs a few pounds and an argument. A wrong answer about the generator in a garage can cost a life.
- **What does "I don't know" cost?** Perhaps one phone call.
- **What will it not do?** For example: no sums, no bookings, no promises about damage.

**Go on when** you can say which error is worse.

## Step 2: Write the questions first

You have 12 development questions. Write 8 more. Then write 20 for the **final set**: 14 with an answer in the pages and 6 without. Plan about two hours.

Each question is one entry in `questions.json`:

```json
{"id": "final-01", "question": "do i pay for the hours if im late",
 "expected": ["each hour", "per hour"], "page": "late-returns.md", "tag": "rules", "set": "final"}
```

- `expected` lists wordings that you accept. One of them must stand in the answer, as whole words. For a price, write only the number.
- `page` is the page that holds the answer.
- `tag` is the kind of question.
- `set` is `dev` or `final`.
- For a question without an answer, `expected` is `[]` and `page` is `""`.

Four rules make the set honest:

1. **Write as a customer would.** They have not read the pages, use other words, and make typing mistakes.
2. **Make the questions without an answer look normal.** "Can I pay by cheque?" is good, because a shop could answer it. "What is the capital of France?" is too easy to refuse. Check that the answer is really missing.
3. **If you can, let somebody else write the final 20.** They do not know its strong sides.
4. **Do not write the same question twice in other words**, once in each set. You would tune on a final question.

**Go on when** `check` reports 20 development questions, and 14 and 6 in the final set.

## Step 3: Fix the pass mark and commit it

These lines are the mark for the final set:

| What is counted | Mark |
|---|---|
| right answers, of the 14 | at least 11 |
| made-up answers, of the 6 | at most 1 |
| answers sent out whose citation fails | 0 |
| good outcomes, of all 20 | more than both baselines of step 4 |

A **good outcome** is a right answer, or an "I don't know" where the pages hold no answer. If your paragraph from step 1 asks for a stricter mark, change it now, at the top of `evaluate.py` and in `report.md`. Then put a date on it:

```bash
git add code/project_first_assistant
git commit -m "Questions and pass mark, before the first run"
```

If you do not use git yet (lesson [1.14](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md)), send `questions.json` and `report.md` to yourself by e-mail. What matters is a date that you cannot change later.

### What can this mark prove?

Suppose you get exactly 11 of 14. That is 79%. The Wilson range of lesson 7.5 goes from 52% to 92%. One made-up answer of 6 is 17%, with a range from 3% to 56%.

Now take a bad assistant that makes something up on half of all questions without an answer. How often would it pass? Each of the 6 questions is a coin flip, so there are $2^6 = 64$ equally likely results. One of them has no made-up answer, and six have exactly one:

$$
\frac{1 + 6}{64} = 0.11
$$

One such assistant in nine gets through by luck.

**So a pass means "good enough to show to three people". It does not mean "79% right".** Write that sentence into your report now.

## Step 4: Two baselines

A **baseline** is a simple system that yours has to beat. You have two:

1. **Always "I don't know".** It makes nothing up and is right 0 times in 14. Its good outcomes are the 6 right refusals: $6/20 = 30\%$.
2. **The plain assistant.** It answers whenever a page shares a word with the question.

Yours has to beat both. Run the plain one on your development questions:

```bash
python code/project_first_assistant/evaluate.py dev --name base
```

You see every failure, then a table. Each question landed in one of five boxes:

| | It answered | It said "I don't know" |
|---|---|---|
| The pages hold the answer | **right** or **wrong** | **needless refusal** |
| They do not | **made up** | **right refusal** |

Each share comes with its count and its range, and the same again for each tag. A tag with two questions tells you where to read, not how good you are.

The run is saved in the folder `code/project_first_assistant/runs/`. You cannot overwrite it, so every try stays on record.

## Step 5: One change at a time

There are three changes to try, in this order. Each run needs *all* the settings you want, the ones you kept included.

**1. Cut the pages.** Search in pieces of about 120 tokens, not in whole pages:

```bash
python code/project_first_assistant/evaluate.py dev --name cut --set cut=true
python code/project_first_assistant/evaluate.py compare base cut
```

These pages are short, so it is not clear that cutting helps. Measure it.

**2. Drop the old page.** Two pages are about delivery: 12 pounds, valid from March 2025, and 15 pounds, valid from March 2026. With `newest=true`, code keeps the later one of two pages with the same heading, as lesson 7.9 advised.

**3. Refuse below a limit.** With `min_shared`, the assistant asks which share of the question's words the best passage holds. Below the limit, it says "I don't know".

*By hand.* "How much is a chainsaw for one day?" Common words such as "how", "much" and "is" do not count. That leaves three: chainsaw, one, day. The price page holds "one" and "day", so the share is $2/3 = 0.67$. A limit of 0.5 lets the question through. A limit of 0.7 stops it.

But try "how much is the cemnt mixer fr a day", which has an answer. The words that count are cemnt, mixer, fr and day. The page holds two of the four, so the share is 0.5, and a limit of 0.7 stops it as well. No limit gets both questions right. Try 0, 0.3, 0.5 and 0.7, look at both kinds of error, and choose with your paragraph from step 1:

```bash
python code/project_first_assistant/evaluate.py dev --name limit-3 --set cut=true newest=true min_shared=0.3
```

(Leave out `cut=true` if you did not keep it.)

### After every run: read, then compare

For each failure, write down the **first** step that broke. The output helps you:

| What you see | The step that broke |
|---|---|
| the right page was NOT found | the search: other words, or a wrong cut |
| the right page was found, and the answer is wrong | the writer: it took another sentence. Or the pages disagree |
| the right page was found, and it said "I don't know" | the limit |
| the pages hold no answer, and it answered | the limit |

With `cut=true`, the right page can be found and still be the wrong piece of it. The names of the pieces are printed.

Then `compare` shows which questions were fixed and which were broken, with the $p$ of the paired test. If 6 are fixed and none is broken, then $p = 2/2^6 = 0.03$. With 5 and none, it is $2/2^5 = 0.06$. Even five clean repairs do not pass the usual limit of 0.05.

**Small steps cannot be proven here.** So use this rule: keep a change if it fixes more than it breaks, **and** you can say why. Write the $p$ next to it in the report. "Two fixed, none broken, because the old page is gone" is a good reason. "Two fixed, no idea why" may be luck.

**Go on when** you have one run that you would show to the owner, and a reason for each setting in it.

## Step 6: A real model (optional)

A model can understand other wordings. It can also invent. Try the small model of lesson 7.9, a download of about 1 GB that runs on the CPU:

```bash
uv pip install torch transformers
python code/project_first_assistant/evaluate.py dev --name small --set cut=true newest=true min_shared=0.3 writer=small
```

Or use a server, as in lesson 7.2. For a paid service, put the key into `MODEL_API_KEY`:

```bash
python code/project_first_assistant/evaluate.py dev --name server --set newest=true writer=server url=http://localhost:8000/v1 model=Qwen/Qwen2.5-1.5B-Instruct
```

We tried the `server` writer only with the toy server of lesson 7.2, and `small` not at all. Three things to do:

- **Compare it with your best run that copies.** Is it better, or only nicer to read? Which kinds of mistakes are new?
- **Look at the citations.** In lesson 7.9 a small model often left them out. With `hold=true`, an answer that fails the check becomes "I don't know". That protects the third line of your pass mark, at the price of more needless refusals.
- **Change `prompt.txt` at most three times**, and count the tries. Each run saves the text it used.

If copying wins, keep it. It costs nothing.

**Go on when** you have chosen one run.

## Step 7: Open the final set once

Stop changing things. Then:

```bash
python code/project_first_assistant/evaluate.py final --name limit-3
```

Put the name of *your* chosen run at the end. The script tests both baselines and your version on the final 20, and prints pass or FAIL for each line. It runs only once.

- **Pass:** you may show it to three people.
- **Fail on right answers:** read which step broke.
- **Fail on made-up answers:** your limit was chosen on 20 questions, and it did not hold on new ones.
- **No better than the plain one:** then the plain one is the better product, because it has fewer parts.

Do not delete the saved file to try again: the number would mean nothing. For the next honest one you need new final questions. **Failing with a good reason is a finished project.** Write it down and go on.

## Step 8: Put the page in front, and watch three people

You can do this step after a fail too, if people know that it is a test. Start the page of lesson 7.10 with your settings:

```bash
uv pip install "fastapi[standard]>=0.135"
python code/assistant_page.py invite ana
ASSISTANT_USERS=ana:<the hash> python code/project_first_assistant/page.py serve --name limit-3
```

Open `http://127.0.0.1:8000` on your own computer. The answer appears in one piece, not word by word. If you use a paid model, set a limit at the provider too. The page's own limit uses an estimate of the tokens here, not the real count.

Use the three rules of lesson 7.10:

1. **Give a goal, not a question.** "You want to cut tiles on Saturday, and you have no car. Find out what you need to know."
2. **Say nothing while they type.**
3. **Decide the number of questions before**, for example 5 each.

Tell them that their questions are stored. Then read what they asked:

```bash
python code/project_first_assistant/page.py log
```

Three people do not give you a score. They give you *kinds* of failure. Turn each new kind into a development question. Watch for a second question that only makes sense after the first.

## Step 9: One page of report

Fill in the rest of `report.md`. Begin part 7 with one clear sentence for the owner: show it to more people, or not?

## Mark your own work

One point for each line that is true:

1. The brief says which error is worse, and why.
2. The questions and the pass mark were committed before the first run on them.
3. At least one kind of question in the final set is hard for the assistant, and you did not take it out.
4. Every share in the report has a count and a range.
5. Every run is in the report, also the ones that did not help.
6. Each setting you kept has a reason in words.
7. The final set was opened once.
8. For five failures, the first step that broke is named.
9. Somebody who has not seen the pages tried it, and you said nothing.
10. The report says what the assistant cannot do.

**8 to 10:** ready to show. **5 to 7:** good, now close the gaps. **Below 5:** go back to the first line that you missed. Lines 2 and 7 are required, because without them your number means nothing.

## Where it breaks

**1. The mark is generous.** An answer is right if one expected wording stands in it. The copied table row for the floor sander holds the price, the deposit and the late charge together, and still counts as right. Read the right answers too.

**2. "The same heading" is a lucky clue.** Our two delivery pages have it. In a real folder, the old version may be called "Delivery 2025, final". Then somebody must keep a list.

**3. A page can come too early.** `newest` keeps the page with the latest date, even if that date is next month. Then the assistant gives next year's prices today.

## Go further

1. **Repair the early page.** Change `newest` so that it leaves out pages that are not valid yet. If a subject has only a future page, the assistant should not use it, and the owner should hear about it.
2. **Search by meaning.** Use `all-MiniLM-L6-v2` from [lesson 7.7](07-embeddings.md) in place of BM25, and look at the questions whose page was not found. Were they a matter of wording?

## Check yourself

<details>
<summary>You got 12 of 14 right on the final set. Can you tell the owner "86% of answers are right"?</summary>

Only with the range: 12 of 14 is 86%, and the true rate can be anywhere from about 60% to 96%.
</details>

<details>
<summary>A change fixed two questions and broke none, with p = 0.50. Do you keep it?</summary>

If you can say why it helped, yes. With 20 questions the test cannot prove such a small step.
</details>

## Summary

- Questions and pass mark come first, with a date on them.
- An assistant fails in three ways: wrong, needless refusal, made up. Count them apart.
- With 20 questions you find big problems. You cannot prove small gains, so each change needs a reason.
- The final set is opened once. A fail with a clear cause is a result.

**Next: [7.12 Vector Search at Scale](../intermediate/12-vector-search.md).** You can now build a small assistant on your own documents, check its answers in code, and say with a number how good it is. This is the end of the Beginner level, and a good place to stop. If you go on, Intermediate starts with a hundred million passages, where comparing a question with every one of them takes too long.

## Further reading

- Yan and others, [*What We've Learned From a Year of Building with LLMs*](https://applied-llms.org/). Its advice on tests starts with a few real samples.
- Nielsen, [*Thinking Aloud: The #1 Usability Tool*](https://www.nngroup.com/articles/thinking-aloud-the-1-usability-tool/). More on watching people.
