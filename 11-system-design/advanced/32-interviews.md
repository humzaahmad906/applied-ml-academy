# 11.32 The Interview

An interviewer asks: "Our assistant runs out of memory when users paste long documents. What would you do?"

The candidate says: "That is the KV cache. It stores the keys and values of earlier tokens, so that they are not computed again. It grows with the length of the text."

Every word is correct. The answer still earns almost nothing, because nobody asked what a KV cache is. They asked what to do. This lesson is about that gap.

By the end you will be able to:

- answer a technical question with a choice, a sum and a failure, not a definition
- do three common sums, and check them while you speak
- divide 45 minutes of a design round, and lead it
- tell a story from your own work that survives twenty minutes of questions
- say "I don't know", and repair a wrong number, without falling apart

**You need:** lessons [11.1](../beginner/01-from-request-to-design.md) and [11.4](../beginner/04-sums-on-paper.md). **Time:** about 2 hours, then three practice sessions of an hour.

There is no script. Practise with the [question bank](33-question-bank.md). Companies run different rounds, so ask the recruiter which ones you will have. If you have an interview soon, you can take this lesson at any level, as soon as you know those two. Section 5 is for staff and principal roles.

## 1. What a question is really asking

| Form | Example | What they want to see |
|---|---|---|
| **Choose** | "Search or fine-tuning here?" | That you know what each choice costs |
| **Size** | "How many GPUs is that?" | That you can get from a request to a number |
| **Diagnose** | "Offline score up, live test flat. Why?" | That you search in a sensible order |

A definition answers none of them. So use four steps:

1. **State the trade-off.** What do we gain, and what do we pay for it?
2. **Do the sum.** One is enough. It shows which side of the trade-off you are on.
3. **Name the failure.** How does your choice go wrong, and how would you notice?
4. **Say what would change your answer.** This turns an opinion into a decision.

## 2. One question, two answers

Back to the opening. The interviewer adds: "It is an 8-billion-weight model on one GPU. About 40 GB is free for the cache." (Example values.)

**The weak answer:**

> "I would use quantization, and maybe switch to grouped-query attention, because that makes the cache smaller. There is also PagedAttention, or a sliding window."

This is a list of names. Which one first, and how much does it help? One is also a mistake. Grouped-query attention, where several query heads share one set of keys and values, is part of the model. You cannot switch it on in the server. Somebody must change the model and train it again (lesson 6.17, Smaller attention: MQA, GQA, MLA, windows).

**The strong answer:**

> "Let me see how bad it is. Say 32 layers and 8 key-value heads of 128 numbers, two bytes each. That is 131 KB per token, so 40 GB holds about 305,000 tokens, over all users together.
>
> A chat of 2,000 tokens takes 0.26 GB, so about 150 fit. A document of 32,000 tokens takes 4.2 GB, so 9 fit. One paste pushes out sixteen chats.
>
> So first I limit prompt length and written tokens, today, because one user must not stop the others. Then I check that the server gives out memory in small blocks and does not reserve the maximum for everyone. Then I ask what people do with these documents. If they ask one question about a contract, we can search in it and send three pages. If they need the whole text, I store the cache in 8 bits, which halves it, and test quality on long inputs.
>
> The risk is the limit itself. If we cut the text silently, the model answers confidently from half a contract. So we refuse with a clear message, and count how often. If many real users hit the limit, I was wrong about what they need, and I would buy the memory."

All four steps are there. You will not speak this smoothly. The structure carries you when the sentences come out badly.

## 3. Three sums

Learn the *method*, not the results. Say each step aloud and write the units.

### Sum 1: the memory of a conversation

For each token, a model keeps a key and a value (2), in each layer, for each key-value head, with some numbers per head, at some bytes per number:

$$
2 \times 32 \times 8 \times 128 \times 2 = 131{,}072 \text{ bytes per token}
$$

$$
131{,}072 \times 32{,}768 \text{ tokens} = 4{,}294{,}967{,}296 \text{ bytes} \approx 4.29 \text{ GB}
$$

**The trap** is the head count. Such a model often has 32 *query* heads and only 8 *key-value* heads. With 32 you get 17.2 GB, four times too much. If the interviewer says "32 heads", ask which kind. Lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) derives the formula.

### Sum 2: the size of a training run

"How many H100s do we need to train 7 billion weights on 2 trillion tokens in 14 days?"

Training costs about 6 operations per weight and token: 2 forward and 4 on the way back (lesson 6.9, Counting the cost: FLOPs and memory).

$$
6 \times 7 \times 10^{9} \times 2 \times 10^{12} = 8.4 \times 10^{22} \text{ operations}
$$

One H100 does 990 trillion operations a second on paper (lesson 7.18). Assume that a real run reaches 40% of it, and say that this is an assumption. In 14 days, or 1,209,600 seconds, one GPU does

$$
0.4 \times 990 \times 10^{12} \times 1{,}209{,}600 = 4.79 \times 10^{20}
\qquad
\frac{8.4 \times 10^{22}}{4.79 \times 10^{20}} \approx 175 \text{ GPUs}
$$

Now the failure. A run of this size will be interrupted. If 8.3% of the time is lost, as in the example of lesson [11.27](27-training-run.md), we need $175 / 0.917 \approx 191$, so 24 machines of 8. And which input matters most? The 40%. At 30% we need 234 GPUs, so measure that share on a small run first.

### Sum 3: a million documents

Assume 3,000 tokens read and 200 written for each. On 23 December 2026, one small hosted model cost \$0.10 per million tokens read and \$0.50 per million written ([Claude Haiku 5.5](https://platform.claude.com/docs/en/about-claude/pricing), as in lesson 7.18). That is 3,000 million tokens read and 200 million written:

$$
3{,}000 \times 0.10 + 200 \times 0.50 = 300 + 100 = 400 \text{ dollars}
$$

The same page takes 50% off work that can wait, so \$200 overnight.

The strong move is the next sentence: "So the model is not the expensive part." Suppose 1% of the documents need a person for one minute, at an example \$20 an hour. That is 10,000 minutes, 167 hours, about \$3,330. The people cost eight times more than the model. So the question to work on is how to halve that 1%, not how to find a cheaper model.

### Checking while you talk

- **Units.** Bytes per token times tokens leaves bytes. If the units do not cancel, the sum is wrong.
- **Round.** "About 86,000 seconds in a day" is enough.
- **Name the input it hangs on**, as in lesson [11.4](../beginner/04-sums-on-paper.md).

Never present an assumption as something you measured. If you have numbers from your own work, use them, as far as you may share them.

## 4. The design round

Here is a whole round, shortened: **"Show a delivery time for food orders."** The times are a proposal, not a rule.

| Minutes | What you do |
|---|---|
| 0 to 7 | Ask, and write down assumed answers |
| 7 to 12 | Load and size |
| 12 to 20 | The simplest design, with a baseline without a model |
| 20 to 35 | The hard part: two options and a choice |
| 35 to 42 | What breaks, what users see, who acts |
| 42 to 45 | What would change the decision |

### Minutes 0 to 7: questions

> **You:** Who sees this time, and what do they decide with it?
>
> **Interviewer:** The customer, before ordering. It is updated until the food arrives.
>
> **You:** Then there are two products. Before the order it is a promise. After it, it is news. I will concentrate on the promise. Is a late order worse than an early one?
>
> **Interviewer:** What do you think?
>
> **You:** Late is worse. The customer is hungry, and support has to answer. But a time that is too long costs orders. Let me assume that a minute late costs three times as much as a minute early. In real life I would get that from a test.

The candidate has found the real problem: **the two errors do not cost the same.**

### Minutes 7 to 12: sums

> **You:** How many orders?
>
> **Interviewer:** Two million a day.
>
> **You:** Say five estimates for each: 10 million a day, or 116 a second. Food has a strong peak, so I take three times that, 347. If one machine handles an example 200 a second and I use 60% of it, that is 2.9, so three machines and a spare. This is small. Load is not the problem, so I will spend our time on the estimate itself. If the list page also shows a time for 20 restaurants, I must redo this.

The sum decided where the next twenty minutes go.

### Minutes 12 to 20: the simplest design

> **You:** The baseline has no model: a table with the times of the last four weeks, by restaurant and hour. It is also my fallback if the model is down. Then a model. A map service can already estimate the ride, so I would not learn everything from zero. I would predict how far reality is from the simple estimate.

That idea is used in practice: Uber [describes](https://www.uber.com/blog/deepeta-how-uber-predicts-arrival-times/) a model that predicts the difference between its routing engine's estimate and the real arrival. Its training loss can also treat early and late differently (read on 23 December 2026).

### Minutes 20 to 35: the hard part

> **Interviewer:** Your model says 31 minutes on average. Do you show 31?
>
> **You:** No. Take ten past orders like this one: 22, 24, 25, 27, 28, 30, 31, 33, 38 and 52 minutes. They add up to 310, so the average is 31. Now promise one time to all ten.

| We promise | Late orders | Late minutes | Early minutes | Cost |
|---|---|---|---|---|
| 31, the average | 3 | 2 + 7 + 21 = 30 | 30 | 3 × 30 + 30 = 120 |
| **33** | **2** | 5 + 19 = 24 | 44 | 3 × 24 + 44 = **116** |
| 38 | 1 | 14 | 84 | 3 × 14 + 84 = 126 |

The average breaks the promise for three customers in ten. The cheapest of these promises is 33.

There is a rule behind it. Raise the promise by one minute. Each early order costs 1 more, and each late order costs 3 less. That pays until

$$
\text{share on time} = \frac{\text{cost of late}}{\text{cost of late} + \text{cost of early}} = \frac{3}{3 + 1} = 0.75
$$

So promise the time that 75% of such orders meet, the **75% quantile**. In our list, the eighth value is the first that covers at least 75%, and that is 33. Lesson 4.25 (How sure is the forecast?) trains a model that predicts such a point directly.

> **You:** One trap: I cannot take the 75% point of cooking, waiting and riding, and add them. They are rarely all slow in the same order, so I would promise too long. I predict the total.

| | Table by restaurant and hour | Model for the total |
|---|---|---|
| Knows about rain and tonight's queue | No | Yes, if those inputs arrive live |
| New restaurant | No data. Use the area's average | Can use type, area and size |
| Breaks when | The day is unusual | An input is missing or late |

> **You:** I launch the table first, because we need its logs anyway. The model runs next to it. I switch only if it lowers the cost we defined, also in bad weather and for new restaurants.

### Minutes 35 to 42: failures

> **You:** **Missing orders.** Cancelled orders have no arrival time, and many were cancelled *because* they were slow. The model never sees the worst nights. So I report cancellations separately.
>
> **The promise changes the world.** A long time shown means fewer orders and a quieter kitchen. I would vary the time a little for a small random share of customers, to learn what the time itself does.
>
> **Silent drift.** We promised that 75% arrive on time. I can check that every day, for each city. If it falls to 65%, an alarm rings.
>
> **The model is down.** The page shows the table's value, never an empty field.

### Minutes 42 to 45: what would change it

> **You:** If a test shows that early costs as much as late, the promise moves to the 50% point. And if restaurants start to tell us when food is ready, I would drop much of the model.

**Leading without running away.** Say where you are going: "sums now, then the design". If they ask the same thing twice, your answer missed it, so go back. If they change a rule ("now 100 times bigger"), redo the sum and say which box breaks first.

## 5. The principal round

A principal is also asked whether a group of people ended up somewhere better because they were there. No sum shows that. You need a story from your own work.

**It must be yours.** Ready-made stories with impressive savings are easy to find. Learning one by heart is a lie, and also a bad plan: nobody can prepare the twentieth follow-up question about something that never happened. So this course gives you a form, and no story to copy.

| Part | Weak | What is missing |
|---|---|---|
| **1. Situation** | "Our deployment was slow" | How slow, for how many people, and what that prevented |
| **2. Decision** | "We chose a new platform" | Who is "we"? What was the other option, and what did you not know? |
| **3. Agreement** | "I convinced them" | Who was against it, why, and what you changed because of them |
| **4. Result** | "It was a big success" | A number, and what else could explain it |
| **5. What stayed** | "I learned to communicate" | A rule, a document or a habit that others still use |

Lessons [11.25](25-decisions.md) and [11.31](31-influence.md) help with parts 2 and 3.

### An honest share

Suppose the time to launch a model fell from 10 weeks to 6. In the same months, another team made testing faster, which alone saved 1 week. (Example values.) Then the honest form is: "It fell from ten weeks to six. One of those four came from the testing team. Three came from the change I led, with two engineers who built most of it. My part was to start with the slowest team, and to get the four leads to agree."

That is a *stronger* claim than "I cut launch time by 40%", because it shows that you know what caused what. Mark every "we" in your story, and be ready to say who it was.

An employer's customers, revenue and plans are not yours to share. "About a third less" is usually enough.

**Failure stories.** Choose a real one, with a real cost, where *your* judgement was wrong. Which sign did you see and ignore? What do you do differently now? A failure that was secretly a success convinces nobody.

Write four or five stories. Together they should cover a decision with missing information, a disagreement, something that failed, something you stopped, and somebody you helped to grow.

## 6. When you do not know

Reaching your limit is not a failure. Hiding it is. Suppose they ask about a tool that moves the cache between machines:

1. **The limit, plainly.** "I have not used that, and I do not know how it works inside."
2. **What you can reason out.** "My guess is that the network is the limit. A 4,000-token prompt at 131 KB per token is about 0.5 GB. At 10 gigabits a second that takes 0.4 seconds, so I expect it to need a faster network."
3. **How you would find out.** "I would test that before I put it in a design."

Mark the middle part as a guess. If you state it as a fact and the next question breaks it, everything you said before becomes doubtful too.

**Repairing a wrong sum.** Say it at once:

> "I need to correct something. I used 32 heads for the cache, and it should be the 8 key-value heads. So a long document takes 4.3 GB and not 17, and 9 fit and not 2. We do not need a second pool of machines yet."

Three things: what was wrong, the new value, and **what it changes in the design**. If the interviewer finds the mistake, redo the sum before you argue.

## 7. Three practice sessions

Speak aloud, with a clock, to a friend or a recorder.

**Session 1: short questions.** Take ten from the [bank](33-question-bank.md), from at least five sections. Three minutes each, spoken, before you open the answer. Write down which of the four steps you left out.

**Session 2: one design round.** Take a large design question from section 8 of the bank, and the clock from section 4. Halfway through, your partner changes one requirement: ten times the load, or a tenth of the budget. Then compare with the lesson that the question points to.

**Session 3: stories and limits.** Tell two stories in four minutes each. After each one, your partner asks for ten minutes, mostly "who decided that?" and "how do you know?". Then five questions from a section you know badly, to practise section 6.

### Marking guide

Give 0 (missing), 1 (vague) or 2 (clear) points for each line.

| Line | Technical and design | Stories |
|---|---|---|
| 1 | Asked what the answer is for | Size of the situation, in numbers |
| 2 | Named the trade-off, with two real options | Your own decision, and what was unknown |
| 3 | Did a sum that decided something | Who disagreed, and what you changed |
| 4 | Named a failure and how to notice it | A result, with the part that is not yours |
| 5 | Said what would change the answer | What stayed behind |
| 6 | Marked every guess as a guess | No claim that you could not defend |

Below 8 of 12, take the lowest line and practise only that, on five questions. A zero in line 6 fails the session, whatever the total. The points show your progress. They do not predict what a company will decide.

## 8. Before the invitation: work that a stranger can check

Somebody has to invite you first. A list of courses says what you heard. One finished project shows what you can do, if a stranger can check it in five minutes.

**One finished project beats five started ones.** Take a project from this series, for example the [document assistant](../../07-llm-applications/intermediate/17-project-document-assistant.md) or the [final project of course 10](../../10-mlops/advanced/36-final-project.md). Then change the data and the question, so that it is about something you know. The unchanged version shows that you can follow steps.

**The README is the first interview.** Lesson [1.18](../../01-python-software-engineering/beginner/18-packages-and-environments.md) covers how to install and run. For this reader, put these on the first screen:

1. **The problem, in one sentence, with the person who has it.** "A club treasurer types 300 paper receipts a year", not "an end-to-end AI platform".
2. **One drawing** of the parts.
3. **The result next to the simple method**, with the size of the test set and a range. If the simple method won, say so.
4. **One decision:** what you chose, what you did not, and why.
5. **Where it fails**, with a real example.

Do not leave out the last three. They are the steps from section 1 in writing, and they give the interviewer something to ask.

**The five-minute test.** Give the link to somebody who does not know the project. After five minutes, take it away and ask: what is it for, what was hard, how good is it? What they cannot answer is missing from the first screen.

**What must not be in it:** data or code from an employer, keys (also not in old commits), data whose licence forbids it, and numbers that you did not measure. If a coding assistant wrote part of it, say so, and keep only what you can explain line by line. You will be asked.

## 9. Moving into ML from another job

You do not start from zero. Find the likely gap, and choose a project that closes exactly this one.

| You come from | You bring | The gap to check | A project that closes it |
|---|---|---|---|
| Software | Services, tests, reviews | Treating a score like a passing test. Leaks, ranges, a fair baseline ([4.3](../../04-machine-learning/beginner/03-splits-and-leakage.md), [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)) | A small model where the test set is the main work |
| Data science or analysis | Questions, statistics, doubt | The notebook is the end. Services, failures, cost ([10.1](../../10-mlops/beginner/01-a-notebook-is-not-a-product.md), [11.7](../beginner/07-when-parts-fail.md)) | One old analysis as a service that survives a restart and reports drift |
| Data engineering | Pipelines, trust in data | What the model does with the data ([4.11](../../04-machine-learning/beginner/11-scores-thresholds-rare-classes.md), [10.13](../../10-mlops/intermediate/13-point-in-time-join.md)) | Features for a model, correct at the time of each decision |

**Let job ads choose what you learn.** Collect 20 ads that you would really accept. Make a table with one line for each requirement, and count. Learn what stands in at least half of them and is missing from your list. It takes an evening, and it is better than any general list, including ours.

**The nearest door is often inside your own company.** You know its data and its people. Offer to take a piece next to the model: its tests, its data checks, its release. Then you have a true story for section 5.

## 10. Where it breaks

**Four steps as a ritual.** "What does temperature do?" needs one sentence.

**Learned answers.** The bank shows the shape of an answer. If you recite one, the first small change in the question will show it.

**The outcome is noisy.** You can do well and be refused. Write down the questions the same evening, and mark yourself.

## Exercises

**1. Cache.** A model has 48 layers, 4 key-value heads, 128 numbers per head and 2 bytes per number. How much memory does a text of 100,000 tokens take? (Answer: $2 \times 48 \times 4 \times 128 \times 2 = 98{,}304$ bytes a token, so 9.83 GB.)

**2. Training.** How many H100s train 3 billion weights on 1 trillion tokens in 10 days, at 40% of 990 trillion operations a second? (Answer: $1.8 \times 10^{22}$ operations, and $3.42 \times 10^{20}$ for each GPU. That is 52.6, so 7 machines of 8.)

**3. The promise.** In the delivery example, late now costs the same as early. What do you promise? (Answer: the share is $1/(1+1) = 0.5$. Half of the orders took 28 minutes or less, so 28. The late minutes are $2 + 3 + 5 + 10 + 24 = 44$ and the early ones $6 + 4 + 3 + 1 = 14$, together 58. Any value from 28 to 30 costs 58.)

**4. Repair it.** "Would you cache the answers of our support bot?" "Yes, caching saves money and makes it faster." Write a better answer. (One possible answer: "Only where the answer does not depend on who asks. If 30% of 100,000 questions a day are exact repeats, we save 30,000 model calls. The danger is a private answer shown to another customer, so the key holds the customer and the versions of model and prompt. If very few repeat, I would not build it.")

**5. Your own story.** Write one in the five parts, at most 250 words. Next to every number, write how you know it. Cross out what you could not defend.

## Check yourself

<details>
<summary>Your definition was correct, and the interviewer looks disappointed. What did you leave out?</summary>

Probably the decision. Say what you would do, what it costs, how it fails, and what would change your mind.
</details>

<details>
<summary>Why not promise the average delivery time?</summary>

A few very slow orders pull the average up, but it still does not mean "usually on time". In the example it was missed by 3 of 10. The right point depends on what late and early cost.
</details>

## Summary

- A question asks you to choose, to size or to diagnose. A definition does none of these.
- State the trade-off, do a sum, name the failure, and say what would change your answer.
- In a design round, find out early which mistake costs more. Let the sums decide where you spend the time.
- One finished project, with a baseline, a range and a failure on the first screen, gets you more than five started ones.
- Mark guesses as guesses. Correct a wrong sum at once, and say what it changes.

**Next: [11.33 Question Bank](33-question-bank.md).** Now you need questions to practise on. Say each answer aloud before you open ours.

## Further reading

- Beyer and others (editors), [*The Site Reliability Workbook*, chapter 12](https://sre.google/workbook/non-abstract-design/) (2018). Design in rounds: is it possible, can we do better, is it feasible, is it resilient?
