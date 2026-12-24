# 10.21 Shadow: Run It, Do Not Use It

The new model passed every check of lesson [10.16](16-the-model-gate.md). Its score is better, no group of customers got worse, and all tests are green. On its first morning it crashes.

The reason is one customer without a country. In the gate, every row came from old orders, and an old order always has a country. The live service also sees accounts that were opened by phone, where nobody filled in that field. (This story is an example, but the pattern is common.) No test caught it, because nobody knew that such customers existed.

The gate asks questions that you thought of. This lesson is about the others. We let the new model work on real requests, write down what it says, and use none of it.

By the end you will be able to:

- run a new model next to the old one without any effect on users
- compare two models by what they *decide*, not only by their scores
- say what a shadow can show, and what it cannot
- judge both models when the labels arrive, with a range

**You need:** lessons 10.16 and [10.20](20-batch-or-online.md). **Time:** about 2 hours with the lab.

The code is in [`code/shadow_lab.py`](../code/shadow_lab.py). It was tried on a small invented shop only, so this lesson gives no results. The numbers are worked by hand, and example values are marked.

## 1. The idea

The model in use is the **champion**. The new one is the **candidate**. A **shadow** run gives both the same input. The champion's answer is used. The candidate's answer is stored, and nobody acts on it.

![The user waits only for the champion. The candidate works on a copy](../images/shadow.svg)

If the candidate crashes, you find a line in a log. No customer finds anything.

### For a list, it is easy

Our Monday list needs no new machinery. The job scores the same table twice and writes two files:

```python
write_whole(weekly_list(table, champion, 3), "lists/2011-09-05.csv")
write_whole(weekly_list(table, candidate, 4), "shadow/2011-09-05.csv")
```

Two precautions are enough. The second line runs after the first one, so a crash cannot stop the real list. And the second file goes to a folder that the account team never opens. A shadow list with the same name in the same place is not a shadow. It is an accident.

If you only have batch jobs, use this and go to section 4. The next two sections are about live requests, where somebody waits.

## 2. Three rules for a live service

### Rule 1: never make the user wait

The simplest code asks both models, one after the other. Say the champion needs 50 ms and the candidate 200 ms. The user now waits 250 ms for an answer that was ready after 50.

It gets worse. With 250 ms for each request, one worker can handle $1 / 0.25 = 4$ requests per second. At 8 per second, it falls behind by 4 each second, and the queue never ends. The shadow has taken the service down.

So the request hands over a copy and returns. A separate thread does the rest:

```python
def offer(self, prediction_id, row):
    try:
        self.waiting.put_nowait((prediction_id, row.copy()))
    except queue.Full:
        self.dropped += 1
```

`put_nowait` never waits. The queue has a fixed size, and when it is full, we throw the copy away and count it.

Why not a queue without a limit? Do the sum. The candidate handles $1 / 0.2 = 5$ requests per second, and 8 arrive. The queue grows by 3 every second, which is 10,800 in an hour. Each entry holds a row in memory. In the end the memory is full, and the kernel kills the process with the champion inside.

With room for 20 copies, the queue is full after about 7 seconds. From then on, 3 of every 8 copies are dropped. That is a loss of information, not of service. **Report the number of dropped copies.** They are not a random sample: they come from the busy moments, which are the ones you worry about.

### Rule 2: never act

A shadow must not do anything that the world can see. It must not write to the list, send an e-mail, start a payment, or raise a counter that somebody reads as a business number.

This is easy to say about a function that returns a number. It is harder when the candidate is a whole service. If the service writes each request into an "asked about" table, then every customer is now written twice. Give the shadow its own database user with read access only. Then a forgotten write fails and becomes a line in the log.

Even reading has a cost. Two models that each look up features send twice as many reads to the same store.

### Rule 3: never lose track of the pair

To compare, you must know which two answers belong together. The customer number is not enough, because one customer may be asked about five times on one day, with different features.

So the champion's service makes the `prediction_id` **before** the copy is made, and both sides store it. Joining is then one line. If each side made its own id, you would have two logs that cannot be joined.

### What a thread does not protect

`Shadow` catches every error of the candidate:

```python
try:
    record["p"] = float(self.ask(row))
except Exception as error:
    record["error"] = f"{type(error).__name__}: {error}"
```

This handles the missing country. It does not handle everything. If the candidate uses too much memory, the kernel kills the whole process. If it needs a newer library version, it cannot even be loaded next to the champion. And both models share one processor. At 8 requests per second and 50 ms each, the champion keeps a worker 40% busy (lesson 10.20). A candidate that also needs 50 ms makes it 80%. The champion's answers become slower, although it never waits for the shadow.

So the class is right for a first look at a small model. For anything larger, run the candidate as a **separate service** with its own limits, and send it the copies.

If twice the machines cost too much, copy only a part, such as one request in five. You lose rare cases. Section 6 has the sum.

## 3. What do you copy?

There are two choices, and they test different things.

**Copy the features.** The candidate gets the row that the champion used. Every difference between the answers then comes from the model. But you have not tested whether the candidate's service finds the right features by itself.

**Copy the request.** The candidate gets the customer number and looks up its own features. This tests the whole path, including the skew of lesson [10.14](14-training-serving-skew.md). But the two look-ups happen at slightly different times. A new order may arrive in between, and then the answers differ although nothing is wrong.

If the candidate uses new features, there is no choice: copy the request. In that case store the features that each side used. Then you can separate the rows where the inputs differ from the rows where the models disagree.

## 4. Compare before any label exists

For the first 30 days there are no labels. You can still compare a lot.

**Does it run?** Share of copies answered, errors by type, time per answer, share of missing features. This is where the customer without a country shows up.

**Do the scores differ?** Look at the typical gap (the median of the absolute differences) and at the largest one.

**Do the decisions differ?** This matters most, and it does not follow from the scores.

### Scores against decisions, by hand

Six customers, and we call the two lowest.

| Customer | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Champion | 0.10 | 0.20 | 0.22 | 0.50 | 0.70 | 0.90 |
| Candidate 1 | 0.20 | 0.30 | 0.32 | 0.60 | 0.80 | 1.00 |
| Candidate 2 | 0.10 | 0.23 | 0.21 | 0.50 | 0.70 | 0.90 |

Candidate 1 moved every score by 0.10. It still calls A and B, so nothing changes for anyone. Candidate 2 moved two scores by 0.03 or less. It calls A and C. Now B gets no call.

The first one looks alarming on a chart of scores and changes nothing. The second one looks identical and changes half of the list. (If another team uses the chance itself, for example to plan stock, candidate 1 *is* a big change. Know what your users read.)

### Reading an overlap

Take 1,000 customers. Each model picks 100, and 70 names are on both lists. So 30 names left the list and 30 entered. The numbers must be equal, because both lists have 100 places.

Is 70 a lot? Compare with chance. If the candidate picked at random, each of the champion's 100 names would have a chance of $100/1000 = 0.1$ to be picked again. We would expect 10 shared names. So 70 is far from random, and still 30 people get a call they would not have received, and 30 do not get theirs.

**An overlap is not a grade.** An overlap of 100 means that the candidate changes nothing, and then why release it? An overlap of 40 may be a great improvement or a bug. The number only tells you how much to look at.

So look. Read ten customers who entered and ten who left, with their features. You are searching for a pattern: "everybody who entered has zero items per order" is a bug. "Everybody who entered ordered once, long ago" may be the improvement that you wanted.

```python
old = lowest(answered, size)
new = lowest(answered.assign(p=answered["p_new"]), size)
```

One detail in `compare`: both lists are made from the customers that **both** models answered. Otherwise each crash of the candidate would look like a change of opinion. The number of unanswered customers is reported next to it.

## 5. When the labels arrive

Here is the main limit of a shadow. **It shows that the candidate runs, and where it differs. It does not show that it is better.** When the two disagree about a customer, somebody is wrong, and today nobody can say who. If both make the same mistake, they agree perfectly.

For our task, time solves this. After 30 days we know who bought. And because we stored the candidate's answers, we can score both models on the same customers.

Only the customers who changed places matter for the list. The 70 shared names count the same for both. An example with invented numbers:

- 30 names **left** the list. 15 of them bought within 30 days: 50%.
- 30 names **entered**. 9 of them bought: 30%.

We want the list to hold customers who do *not* come back by themselves. So the candidate's choice looks better. For the whole list, the buy-again rate changes by

$$
\frac{9 - 15}{100} = -6 \text{ points}
$$

Is that luck? The difference between the two groups is $30 - 50 = -20$ points. Its standard error, the usual size of a jump caused by luck, is

$$
\sqrt{\frac{0.3 \times 0.7}{30} + \frac{0.5 \times 0.5}{30}} = \sqrt{0.0070 + 0.0083} = 0.124
$$

The 95% range is about $-20 \pm 1.96 \times 12.4$, so from $-44$ to $+4$ points. Zero is inside. A single week cannot decide this, although 20 points looked huge.

More weeks help, but less than you might hope. The same customer is often swapped several weeks in a row, and those are not independent facts. So `judge` adds up the points of each customer over all weeks first, and then resamples **customers**, as in the gate.

### A trap: the champion changes the labels

This works for us because nobody was really called. The data has no calls, as lesson [10.1](../beginner/01-a-notebook-is-not-a-product.md) says. In a real shop, the champion's 100 customers do get a call, and a call may bring them back.

See what this does. Suppose the 30 who left and the 30 who entered are truly alike: 30% of each group would buy without a call. And suppose a call adds 10 points (example values). Only the champion's list was called. So we observe 40% among those who left, and 30% among those who entered.

The candidate seems to be better by 10 points at finding lost customers. In truth the two models are equal. The calls made the champion look bad, and the better the calls work, the worse it looks.

You cannot repair this from the shadow log. You need customers who were not called, chosen at random (lesson [10.27](27-when-to-retrain.md)), or a real experiment (lesson 4.28, Designing an A/B test). Before you trust late labels, ask: **did anybody act on one of the two answers, and could the action change the label?**

## 6. How long should it run?

Long enough to meet the cases that you fear. Suppose a problem appears in 1 of 1,000 requests. The chance that $n$ requests all miss it is $0.999^n$. We want that below 5%:

$$
n = \frac{\ln 0.05}{\ln 0.999} = 2{,}995 \text{ requests}
$$

At 8 per second, that takes little more than six minutes. If you copy one request in five, about half an hour.

So six minutes are enough? Only if every minute is like every other. The customer without a country calls on Monday morning. The large file from the warehouse arrives at the end of the month. The count tells you the minimum. The calendar decides the rest. For most services, choose at least one full week, and include any date that you know to be special.

Then stop. A shadow that nobody reads costs money every day. Write the end date and the questions down before you start:

- At least this share of copies answered (for example 99.9%)
- No type of error that you cannot explain
- At most this many dropped copies
- The 95% waiting time below the limit of lesson 10.20
- Twenty changed decisions read by a person

## 7. The tool: copying at the router

If your services run behind a router such as Istio, on Kubernetes, the router can make the copies. Your code does not change:

```yaml
http:
  - route:
      - destination: {host: chance-service, subset: v3}
        weight: 100
    mirror: {host: chance-service, subset: v4}
    mirrorPercentage: {value: 20.0}
```

This sends all requests to version 3 and a copy of 20% to version 4. The [Istio documentation](https://istio.io/latest/docs/tasks/traffic-management/mirroring/) (read 23 December 2026) calls the copies "fire and forget": the answers are thrown away. It also says that the `Host` header of a copy gets `-shadow` at the end. Lesson 9.23 (Serving on Kubernetes) covers the setup around it.

The router keeps rule 1 for you, since the copies go to another service. Rules 2 and 3 stay your job:

- **The answers are thrown away**, so version 4 must write its own log. Otherwise you ran a shadow and kept nothing.
- **The id must exist before the copy.** The caller, or the router, must put it into a header. If the service makes the id, the two sides get different ones.
- **Version 4 does not know that it is a shadow.** It will do everything that a real service does, including every write. Use a separate setting and read-only rights, and test it.

## 8. The lab

Both parts need the workbook of lesson 10.1. Add `--toy` to try them on an invented shop first.

### Part one: two models, five Mondays

The champion is logistic regression and the candidate is boosting. Both learn from the training weeks. We replay the five Mondays of the test period as if they were live. We only watch here. If you change a model because of what you see, these weeks are no longer a test.

> Run it yourself: `python code/shadow_lab.py weekly`

First cover the lower half of the output, and use only what is known before the labels. How to read it:

- **Answered** should be everybody. A list has no excuse for a missing customer.
- **Shared names.** Compare with chance: 100 times 100, divided by the number of customers that Monday. Does the number jump from week to week? A candidate with a steady 80 is easier to trust than one that goes from 95 to 40.

Now read the lower half, the closed labels:

- **The range is fully below zero.** The candidate finds customers who are less likely to come back by themselves. That is what the list is for.
- **The range includes zero.** The data cannot tell them apart. This is a common result, not a failure of the method. Keep the champion: a change has a cost, and you cannot show a gain.
- **The range is above zero.** The candidate's list is worse.
- **Log loss and the list disagree.** Log loss judges all customers, the list only the edge around place 100. Decide by the one that your users depend on.

### Part two: who waits?

The candidate is made slow (200 ms), and it fails when `is_uk` is missing. We remove that value from 2% of the rows. Both faults are injected.

> Run it yourself: `python code/shadow_lab.py waiting`

It sends 300 requests at 8 per second in three setups and needs a few minutes. Times are counted from the *planned* moment of each request, so a queue cannot hide (lesson 9.7, Running a model service).

- **In line** should be bad in two ways: the waiting time grows during the whole run, and the user gets the candidate's errors.
- **In a queue** should look like "no shadow" for the user. If its slowest answer is worse, the two threads are competing for the processor.
- **Dropped copies.** After the queue is full, expect about 3 of 8. Then set `new_seconds=0.1` in the call and predict the number before you run it.

You are done when you can say, from the output alone, whether version 4 is ready for lesson 10.22, and which questions are still open.

## 9. Where it breaks

**The shadow agrees because it is the champion.** The wrong version was loaded and you compare a model with itself. If all differences are exactly zero, check the version in both logs before you celebrate.

**Users who react.** In our case the input does not depend on the answer. In a chat or a search it does: the user's second question depends on the first answer. The candidate then sees a conversation that the champion led. After the first turn, the comparison is no longer fair.

**The first request after a start.** A cold model answers slowly. Send it a few requests first, or leave the first minute out for both sides.

**The log holds twice the personal data.** Everything that lesson 7.20 ([Keeping it healthy](../../07-llm-applications/intermediate/20-keeping-it-healthy.md)) says about logs applies to the shadow log too. It is the one that people forget to delete.

## Exercises

**1. By hand.** 4,000 customers, two lists of 200, and 150 names are shared. How many entered? How many shared names would you expect by chance?

**2. By hand.** A candidate needs 160 ms per request and has one worker. Requests arrive at 10 per second. How many can it answer per second, what share of copies is dropped in the long run, and which share would you copy to drop none?

**3. By hand.** A fault hits 1 request in 500. How many copies do you need to see it at least once with 95% chance? How long does that take at 2 requests per second?

**4. Find the mistake.** A team shadows a model that decides which customers get a discount. After a month they compare: customers chosen by the champion bought more than those chosen only by the candidate. They keep the champion. What did they forget?

**5. Build.** Extend `compare` so that it reports the overlap separately for UK customers and others. Which group would you check first for the customer without a country, and why can such a customer be missing from both?

<details>
<summary>Answers</summary>

1. 50 entered and 50 left. By chance: $200 \times 200 / 4000 = 10$.
2. $1 / 0.16 = 6.25$ per second. Dropped: $3.75 / 10 = 37.5\%$. Copy less than 62.5%, for example half, which keeps the worker $5 \times 0.16 = 80\%$ busy.
3. $\ln 0.05 / \ln 0.998 = 1{,}497$ copies, so about 12.5 minutes.
4. The champion's customers received the discount, and the others did not. The discount may be the reason they bought. They need a random comparison.
5. If the candidate crashed, the customer has no answer and is removed before the lists are made. So count the unanswered rows per group too, with a third group for "unknown".
</details>

## Check yourself

<details>
<summary>The two models agree on 98 of 100 names. Is the candidate good?</summary>

Unknown. It is similar. If the champion is bad, the candidate is bad in the same way.
</details>

<details>
<summary>Why does the queue have a limit, and what happens when it is reached?</summary>

Without a limit, a slow candidate fills the memory and takes the champion down with it. At the limit, copies are dropped and counted. The user notices nothing.
</details>

<details>
<summary>When can late labels judge both models fairly?</summary>

When nobody acted on either answer, or when the action cannot change the label. If the champion's choice was acted on, its labels are different from what they would have been.
</details>

## Summary

- A shadow gives the candidate real inputs and uses none of its answers. It finds the cases that you did not think of.
- Never make the user wait, never act, and make the id before the copy.
- Compare decisions, not only scores. An overlap tells you how much to look at, not who is right.
- Late labels can judge both models only if nobody's action changed the labels.

**Next: [10.22 A Canary with a Stop Rule](22-canary.md).** The candidate runs, and we understand where it differs. Now some real users get its answers, and we need a rule that says when to stop.

## Further reading

- Istio, [*Mirroring*](https://istio.io/latest/docs/tasks/traffic-management/mirroring/). The copy made by the router, step by step.
- Breck et al., [*The ML Test Score*](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) (2017). A list of checks before and after a release.
