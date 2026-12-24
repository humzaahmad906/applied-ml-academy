# 7.21 Find the Cause

On Monday morning the nightly test of Oddwell's assistant shows 71 right answers in 100. On Friday morning it was 92. In between, three things changed. The handbook pages were cut in a new way. The prompt got a new sentence. And the provider's model got a new version.

A meeting begins. The person who cut the pages is sure that it was the model. The person who wrote the prompt has seen this before, and it was always the search. Everybody defends their own change.

You can end this meeting in an hour, with four test runs.

By the end you will be able to:

- decide whether a drop is real before you look for a culprit
- read a failed answer and name the first step that broke
- find the guilty change by putting back one part at a time
- notice when two changes fail only together
- find one bad release among many with a few runs

**You need:** lessons [7.5](../beginner/05-build-the-test-first.md), [7.15](15-testing-rag.md) and [7.20](20-keeping-it-healthy.md). **Time:** about 2 hours.

The code is in [`code/find_cause_lab.py`](../code/find_cause_lab.py), in plain Python. It holds a toy assistant with faults that we planted, and no language model. So all scores in this lesson are made up, and `check` proves that the sums fit together. At the end it gives you hidden faults to find.

## 1. First stop the harm

Customers are getting wrong prices while you think. So the first question is not "why?" but "can we go back?"

If Friday morning's version is saved as a whole, switch back to it now. That means the pages as they were cut, the prompt, the settings and the model version together. Then look for the cause in peace, on a copy. If you cannot go back, limit the damage: switch off the kind of answer that fails, or send those questions to a person.

Before you switch, make sure that the log of the bad hours is kept. You will need its failures in section 3.

Who decides, who tells the customers, and how to lead such a morning is the subject of lesson [10.28](../../10-mlops/intermediate/28-incidents.md). Here we look for the cause.

## 2. Is it real?

Compare Friday and Monday question by question, as in lesson 7.5. All 100 questions are the same, so count the ones that changed. Here 21 were right and are now wrong, and none went the other way. If nothing had changed, a split of 21 to 0 would come up about once in a million ($2/2^{21}$). This drop is real.

Now suppose Monday had shown 89 and not 71, with 5 questions broken and 2 fixed. Then $p = 0.45$. Before you accuse anybody, **run the same version twice.**

Why would the same version give two scores? Because a model may answer the same question differently, even when nothing changed. The [vLLM documentation](https://docs.vllm.ai/en/latest/usage/reproducibility/) says that it "does not guarantee the reproducibility of the results by default, for the sake of performance" (read on 24 December 2026). Suppose two runs of one version differ on 6 questions. Then a gap of 7 changed questions between two versions tells you nothing.

So do this first: **run Friday's version again, today.** It is the most useful run of all, because it answers two questions at once.

- **It gets about 92 again.** The test is steady, and Friday's version still works. The cause is in something that you changed. Go on.
- **It gets about 71.** Then the old version is broken today as well. No release did this. Something outside changed: a service that is slow, a provider who moved a name to a new model, a page that somebody edited. Putting parts back will find nothing. Go to the log.

## 3. Read ten failures

Do not start with a theory. Take ten of the questions that broke, and read each record from the beginning. For each one, write down the **first** step that broke. What comes after it is only a result. If the search missed the page, do not blame the model for the wrong price.

You need a log that holds each step (lesson 7.20, section 1): the pages found, the pages sent, what the model wrote, what the customer got, and why the model stopped. Then use this table:

| What you see | Where to look | How to test it |
|---|---|---|
| The right page is not among those found | Index, chunks, a filter | Search for the exact words of the page. Is it in the index at all? |
| Found, but not sent | Number of passages, or a cut to make the prompt fit | Count passages and tokens in the text that was really sent |
| Sent, and ignored or misread | Prompt, order of the passages, model | Send only the right passage. Is the answer right now? |
| Right so far, and it stops in the middle | Limit on tokens written | Look at the stop reason. Then ask why the answer got longer |
| The model was right, the customer got something else | Citation check, filter, code after the model | Compare the raw reply with the text on the page |
| An old answer, perfect for last month | Answer cache, or an old copy of a page | Ask again with the cache off |
| "I don't know", and the log shows a timeout | An error that is dressed up as a refusal | Look at errors and times, not at the text |

People often miss the last two rows. A cached answer skips your whole pipeline, so every part looks innocent. And when code catches a timeout and prints a polite "I don't know", your charts count a careful assistant. The search was simply down. Give errors a text and a code of their own.

The lab does this reading in code:

```python
def first_broken(record):
    if is_right(record):
        return None
    if record["cached"]:
        return "cache: an old answer came back"
    if record["stopped"] == "timeout":
        return "error: a call failed and looks like a refusal"
    if record["page"] not in record["found"]:
        return "search: the right page was not found"
    if record["page"] not in record["sent"]:
        return "packing: found, but not sent to the model"
    ...
```

The order matters. A timeout also leaves the list of found pages empty. If you asked for the pages first, you would blame the index for a service that did not answer.

**A failure from the Monday test.** The question is "What is the shelf of the generator?" The log shows five pages found, and the page of the generator is not one of them. The answer names a shelf from another page. First broken step: search. If seven of your ten look like this, you have a strong suspect. The new cuts changed what the search sees. Perhaps the name of the tool now stands in one piece, and the shelf in the next.

Reading takes 20 minutes, and gives you a guess *with a reason*. But it is still a guess. A step that broke is not always the change that caused it. If answers are cut off, the limit may be the same as ever, and the new model writes longer. So now we test.

## 4. Put one part back at a time

Take Monday's version, with everything new. Put **one** old part back, and run the 100 questions. Then take it out again and put back the next one.

With the run from section 2, that makes four:

| Run | Right |
|---|---|
| 1. Friday's version again, all parts old | 92 |
| 2. Monday's version, with the old cuts | 90 |
| 3. Monday's version, with the old prompt | 72 |
| 4. Monday's version, with the old model | 71 |

![Four bars. Only the old cuts bring the score back near Friday's 92](../images/put-one-back.svg)

Monday's own score, 71, is known from the night. The old cuts bring back 19 of the 21 lost points. The old prompt brings back 1, and the old model none. So the cuts did nearly all of it.

What do these runs cost? With Claude Sonnet 5.6 from lesson 7.18, at \$0.0045 a call, 400 calls are \$1.80. No meeting is that cheap.

### Why put back, and not add?

You could also start from Friday and add one new part at a time. Both are fair, and they answer slightly different questions. "Put back" asks: *what would repair today's system?* On a bad Monday, that is what you want to know.

### Two points are still missing

With the old cuts you have 90 and not 92. The other two changes each break a question as well. But look at run 4: the old model repaired nothing. How can the new model be harmful and look innocent?

Its question was also broken by the new cuts. While the cuts are new, that question fails with either model. Only when the cuts are repaired can you see it. **A large fault hides small ones.** So after a repair, look again: what still fails that worked on Friday? One question each is too little to prove anything. Read it, and decide.

> Run it yourself: `python code/find_cause_lab.py table`

It prints this table, the first broken step of every failure, and the example of the next section. Notice that a few failures have nothing to do with Monday. Eight questions failed on Friday as well. When you choose ten failures to read, take only those that were right before.

## 5. The trap: two parts that only fail together

Now a second Monday. The scores at both ends are the same, 92 and 71. You put back the old cuts and get 90. Finished?

You run the other two as well, to be sure:

| Run | Right |
|---|---|
| Friday's version | 92 |
| Monday, with the old cuts | 90 |
| Monday, with the old prompt | 91 |
| Monday, with the old model | 71 |

Putting back *either* the cuts or the prompt repairs almost everything. If you had stopped after the first run, you would have blamed the cuts. A colleague who began with the prompt would have blamed the prompt. Both would have had a table to prove it.

When two single repairs both work, test the **four corners**: each of the two parts old and new, with everything else old.

| | Old prompt | New prompt |
|---|---|---|
| **Old cuts** | 92 | 90 |
| **New cuts** | 91 | 71 |

The new cuts alone cost 1 point. The new prompt alone costs 2. If they had nothing to do with each other, both together would cost about 3. They cost 21. The other 18 points belong to neither of them. They belong to the *pair*.

Now the story makes sense. The new prompt says: "Use the first passage." With the old cuts, the right passage came first. With the new cuts, it often comes second. The model did what it was told. Each change was tested alone, and each passed.

So nobody is guilty, and you have a choice. Put back one of the two today. Then repair the weak point, which is the sentence in the prompt. It depends on something that the prompt cannot see.

Two lessons for the next release:

- **Do not stop at the first repair that works.** Run the others too. They cost pennies.
- **Test what you ship.** If two changes go out together, the test before the release must hold both together.

## 6. When twenty things changed

With three changes you can try each. Suppose there were 16 releases since the last good day, one after the other. Do not test 16. **Cut the list in half.**

Is release 8 good or bad? If it is bad, the fault came in with one of releases 1 to 8. If it is good, it came with 9 to 16. Either way, 8 are left. The next run leaves 4, then 2, then 1. So four runs are enough, because $2^4 = 16$.

**By hand.** Suppose release 11 brought the fault, and you do not know it yet.

1. Run 8: good. So it is one of 9 to 16.
2. Run 12: bad. One of 9 to 12.
3. Run 10: good. 11 or 12.
4. Run 11: bad. It is 11.

This is a **binary search**. For code, git can do it for you: [`git bisect`](https://git-scm.com/docs/git-bisect) "uses a binary search algorithm to find which commit in your project's history introduced a bug" (read on 24 December 2026). Lesson [1.39](../../01-python-software-engineering/advanced/39-when-the-service-breaks.md) shows the commands. The lab has a small version of it:

```python
def bisect(releases, is_good):
    low, high, runs = 0, len(releases) - 1, 0
    while low < high:
        middle = (low + high) // 2
        runs += 1
        if is_good(releases[middle]):
            low = middle + 1
        else:
            high = middle
    return releases[low], runs
```

It needs three things, and with language models none of them comes for free.

**Each release must be saved as a whole.** Git holds your code and perhaps your prompt. It does not hold the index, the settings on a web page, or the model at the provider. If you check out release 8 and it searches today's index, you are testing a mixture that never existed. Lesson [10.35](../../10-mlops/advanced/35-releasing-a-prompt.md) puts prompt, model version, settings and index into one bundle with one name.

**Each verdict must be clear.** Choose the limit before you start. For 92 against 71, take the middle: 82 or more is good. If the answers to 100 questions were independent, a version with a true rate of 71% would reach 82 by luck in less than 1 case in 100. But if the drop was only from 92 to 90, the best limit is 91, and a version with a true 90% reaches that in 45% of the cases. That is almost a coin flip. One wrong verdict sends you into the wrong half, and every later run is wasted. For small drops use more questions, or compare the saved answers question by question.

**The fault must stay once it has come.** If release 6 broke something, 9 repaired it and 13 broke it again, halving finds one of the two, and does not tell you about the other.

After the last step, run the release that you found and the one before it once more. If they differ clearly, you have it.

A release can still hold several changes. Then you are back in section 4, with a much shorter list.

## 7. Close it

The score is back at 92. You are not finished, because the same thing can happen next month. Write five lines while you still remember:

1. **What the customer saw.** "For three days, one answer in five was wrong, mostly shelf numbers and fees."
2. **The cause.** The change, and why it did harm. Not the person.
3. **How we found it.** Which runs, which scores.
4. **Why the test did not stop it.** This is the most useful line. Perhaps the nightly test ran after the release and not before. Perhaps each change was tested alone.
5. **What is different now.** At least one new test case that would have caught it, and a date and a name for anything larger.

"We will be more careful" is not a repair. Nobody was careless on purpose, and next month somebody new is on the team. Ask of each repair: does it work on a day when everyone is tired? A gate that blocks the release does. A promise does not.

For our first Monday, the repair could be: the new cuts go through the gate of lesson 7.15 before they go live, and three of the broken shelf questions become *must pass* cases.

## 8. The lab: find a hidden fault

The lab plants one of six faults. Four parts were changed here: `cuts`, `count` (how many passages are sent), `prompt` and `model`.

> Run it yourself: `python code/find_cause_lab.py mystery 7`

It shows Friday's score and today's. Then you choose:

- `--show 5` prints five failures, with the pages found and sent, the answer, and why it stopped.
- `--back cuts` puts one old part back and prints the score. You can name several, as in `--back cuts prompt`.
- `--reveal` tells you what it was.

Write your guess down **before** each run, in one line: "I think it is the count, because the right page is found and not sent. If I put it back, the score should be near 92." Then a wrong guess teaches you something.

How to read what you see:

- **One part brings nearly everything back.** You probably have it. Did you try the others?
- **Two parts each bring nearly everything back.** Think of section 5.
- **No single part helps.** Put all four back. If the score is still low, the cause is not a release. Read the failures again, and look at the last line of each.
- **A failure does not fit the others.** Some questions failed before Friday too. Do not build a theory on one record.

## 9. Where it breaks

**You change two things at once, to save time.** The score comes back, and you do not know why. Next month you repeat the fault, or keep a needless repair forever.

**The old index is gone.** Somebody rebuilt it in place, and now you cannot run Friday's version. Keep the last good index until the new one has lived for some weeks.

**The log has no version numbers.** Then you cannot tell which answers came from which release, and the first hour goes into finding out.

**The test does not know the problem.** Customers complain, and every version gets 92. The complaints are about questions that are not in your test. Add ten of them, then start with section 2.

**The world changed, not the system.** The tools got new prices, or customers ask about a new product. Friday's version is wrong today as well. The run in section 2 may not show it, because the questions in the test are old too. Look at real questions from this week (lesson 7.20, section 4).

**Agents have longer chains.** When a model takes ten steps with tools, the first wrong step can lie far from the visible error. Lesson [8.8](../../08-ai-agents-security/beginner/08-reading-traces.md) is about reading those.

## Exercises

**1. By hand.** There were 32 releases since the last good day. How many runs do you need? And if each run gives the wrong verdict one time in ten, how likely is it that all of them are right? (Answer: 5, because $2^5 = 32$. All five are right with a chance of $0.9^5 = 59\%$. So test the release you found, and the one before it, again at the end.)

**2. Read the table.** All new gives 60. With the old index it is 61, with the old prompt 60, with the old model 88. What is the cause, and what do you do today? (Answer: the new model. Pin the old version, if the provider still serves it. Then you have until its last day to repair the prompt for the new one, or to choose another model, as in lesson 7.19.)

**3. What next?** All new gives 70, with the old cuts 89, with the old prompt 88. (Answer: two single repairs both work, so run the four corners. You still need new cuts alone, new prompt alone, and both together, each with everything else old.)

**4. Yesterday's price.** A customer gets the price from before the last change. The nightly test passes. Where do you look first? (Answer: at the answer cache. The test calls the assistant directly and does not go through it, so it cannot see an old answer. Check whether the version of the pages is in the cache key, as in lesson 7.20, section 2.)

**5. Harder.** Solve the mysteries with seeds 2, 5, 9 and 19, with as few runs as you can. For each, write down the first thing you looked at, and whether it helped. (There is no fixed answer. Many people find that reading five failures first saves runs.)

## Check yourself

<details>
<summary>Why run Friday's version again, if you have its score?</summary>

It shows whether the test is steady, and whether the old version still works today. If it now fails as well, the cause is not one of your changes.
</details>

<details>
<summary>The log shows an answer that was cut off. Is the token limit the cause?</summary>

It is the first step that broke, and perhaps not the change that caused it. If the limit is the same as before, ask why the answers got longer. A new model or a new prompt can do that.
</details>

<details>
<summary>You put back the old prompt and the score is normal again. Why run the others?</summary>

Because another single repair may work too. Then the two changes fail only together, and blaming the prompt would be half of the truth.
</details>

<details>
<summary>When does halving the list of releases go wrong?</summary>

When a verdict is unclear, when old releases cannot be run as they were, or when the fault came, went and came back.
</details>

## Summary

- Go back first, if you can. Look for the cause afterwards.
- Run the old version again before you blame a change. It tests your test, and it tests the world.
- Read ten failures and name the first step that broke. Look for caches, and for errors that look like refusals.
- Put back one part at a time. If two single repairs both work, test the four corners.
- For a long list, halve it. Each release must be saved as a whole, and each verdict must be clear.
- Close with a new test case, not with a promise.

**Next: [7.22 CLIP: Pictures and Words in One Space](22-clip.md).** So far our products read text. The next lessons bring in pictures and sound, and start with a model that puts photos and sentences in the same space.

## Further reading

- Git, [*git-bisect*](https://git-scm.com/docs/git-bisect). The manual, with the rules for an automatic run.
- vLLM, [*Reproducibility*](https://docs.vllm.ai/en/latest/usage/reproducibility/). The settings that make results repeat, and their limits.
- AWS, [*Content Domain 5*](https://docs.aws.amazon.com/aws-certification/latest/ai-professional-01/ai-professional-01-domain5.html) of its exam for generative AI developers. Task 5.2 lists the faults that this job is expected to find.
