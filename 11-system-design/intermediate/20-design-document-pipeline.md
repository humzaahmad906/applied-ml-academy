# 11.20 Design Case: Ten Million Pages a Day

A team has a plan for the quarter: make the document reader cheaper. They will shrink the model, tune the batches and halve the GPU bill.

Meanwhile, 3% of the pages go to people who check them. That sounds small. With ten million pages a day it is 300,000 pages, and at one minute each it is 5,000 hours of work. Every day.

At the example prices below, all the GPUs together cost \$2,095 a day and the checking costs \$100,000. If the team succeeds, it saves about 1% of the total. Nobody did the sum, because the two bills go to different departments.

By the end you will be able to:

- turn a deadline into a number of machines, and spot a plan that finishes too late
- find the bill that matters before you tune anything
- choose between cheap machines that can be taken away and fixed ones
- build a pipeline in which no page is lost, doubled or stuck
- keep one broken file from stopping the rest

**You need:** lessons [7.27](../../07-llm-applications/intermediate/27-project-document-reader.md), [11.4](../beginner/04-sums-on-paper.md) and [11.7](../beginner/07-when-parts-fail.md). **Time:** about 2 hours.

The code is [`code/pipeline_case.py`](../code/pipeline_case.py). The case is invented, and loads, speeds and prices are example values unless a source is given.

## 1. The request

> "Our customers send us invoices, forms and claims, as scans and phone photos. We need the important fields in our system by the next morning. Today people type them in. It must be correct."

"By the next morning" is a gift, as we will see. "Correct" is a problem, because nothing reads ten million pages without mistakes. We have to ask what a mistake costs.

## 2. Questions and assumed answers

| We ask | Assumed answer | Why it matters |
|---|---|---|
| How many pages, and when? | 10 million a day, evenly from 08:00 to 18:00 | Sets the machines |
| When must results be there? | 06:00 the next day | Allows a queue |
| And pages that a person must check? | By 18:00 the next day | Checkers can work in the daytime |
| What does a wrong value cost? | About \$20 to repair later | Decides which pages to check |
| May the same page come twice? | Yes, senders repeat uploads | Needs a rule |
| How long do we keep the images? | 90 days | Sets storage |

**Out of scope:** what happens with the fields afterwards, and pages that need an answer within seconds. If those exist, they get their own small service, so that a full queue cannot slow them down.

## 3. The sums

### Pages and machines

Ten million pages in 24 hours is $10{,}000{,}000 / 86{,}400 = 116$ a second. Squeezed into an 8-hour window it would be 347.

Suppose one GPU reads 2 pages a second, and we plan to keep it 80% busy. Then each GPU counts for 1.6 pages a second:

- over 24 hours: $115.7 / 1.6 = 72.3$, so **73 GPUs**
- over 8 hours: $347.2 / 1.6 = 217.01$, so **218 GPUs**

The same work needs three times the machines if it must be done in a third of the time. Waiting is worth money, so never promise a faster result than the customer asked for.

### The trap in "24 hours"

73 GPUs look right. Now follow the clock. The first page arrives at 08:00 and the deadline is 06:00. That is 22 hours, not 24. And 73 GPUs need

$$
\frac{10{,}000{,}000}{73 \times 1.6 \times 3{,}600} = 23.8 \text{ hours}
$$

They finish at 07:47, almost two hours late, every single day.

For 22 hours we need 79 GPUs. They finish one minute before the deadline, if nothing ever goes wrong. We want room for trouble, so we plan to finish at 02:00, after 18 hours: $154.3 / 1.6 = 96.5$, so **97 GPUs**, with 4 hours to spare.

![Pages arrive until 18:00, reading is planned to end at 02:00, the deadline is 06:00](../images/pipeline-day.svg)

### Storage

At 200 KB for each image: 2 TB a day, and 180 TB for 90 days. The results are small: at 2 KB a page, 20 GB a day.

### People

Checking 3% at one minute each:

$$
\frac{10{,}000{,}000 \times 0.03 \times 1}{60} = 5{,}000 \text{ hours a day}
$$

With 7 useful hours in a person's day, that is **715 people**. At 0.3% it is 500 hours, or 72 people.

### Money

| | Sum | Dollars a day |
|---|---|---|
| 97 GPUs, 18 hours, cheap machines at \$1.20 | $97 \times 18 \times 1.20$ | 2,095 |
| 73 GPUs, 24 hours, fixed machines at \$3 | $73 \times 24 \times 3$ | 5,256 |
| Checking 3%, at \$20 an hour | $5{,}000 \times 20$ | 100,000 |

Even against the dearer GPU row, which finishes late, the people cost 19 times as much.

So what is one point of checking worth? 1% of the pages is 100,000 minutes, or \$33,333 a day. **Going from 3% to 2.9% saves \$3,333. That is more than the whole bill for the cheap machines.**

This turns the team's plan around. Suppose a larger model needs five times the machines: \$10,476 instead of \$2,095, so \$8,381 more. It pays for itself if it lowers the checked share by $8{,}381 / 33{,}333 = 0.25$ points, from 3% to 2.75%, with no more errors getting through. The *more expensive* model may be the cheap one.

## 4. Work on the big bill

The checking bill is four numbers multiplied:

$$
\text{pages} \times \text{share checked} \times \text{minutes each} \times \text{wage per minute}
$$

Halving any one of them halves the bill. The model changes only one.

**Share checked: ask why pages are sent.** Count the reasons. Here is an example for our 300,000 pages:

| Reason | Pages | What would help |
|---|---|---|
| Photo not readable | 120,000 | ask for a new photo during the upload |
| Sums on the page do not agree | 90,000 | a better reader, or a better check |
| Field missing | 60,000 | first find out if it is missing on the page too |
| Layout never seen before | 30,000 | collect examples, tune the model |

In this example the biggest lever is not a model at all. A blur check in the upload page, while the customer still holds the paper, could remove up to 120,000 checks. That is 2,000 hours, or \$40,000 a day.

**Minutes each: show less.** A checker who gets the whole page must search it. Show the doubtful field, a cut-out of the image and the reason. If that takes 40 seconds instead of 60, the bill falls by a third, or \$33,333 a day.

**Do not simply check less.** You could also move the limit so that fewer pages are sent. That lowers the bill and lets more errors through. When is a check worth it? A check costs one minute, or \$0.33. A wrong page costs \$20 later. So check a page if

$$
p \times 20 > 0.33, \quad \text{that is, if the chance of an error } p > 1.7\%
$$

This assumes that the checker finds every error, and that $p$ is an honest probability. Lesson [11.13](13-design-fraud.md) derives such limits and shows what to do when $p$ is not honest.

**Watch the pages nobody checks.** Send a random sample of the *accepted* pages to a person as well. With 2,000 a day, that is 33 hours, or 5 people. If 1% of them are wrong, the standard error is $\sqrt{0.01 \times 0.99 / 2{,}000} = 0.22$ points, so one day tells you roughly 0.6% to 1.4%. Without this sample, the share that needs checking can fall because the model got better or because it became wrongly confident, and you could not tell which.

## 5. Two options

**Option A: a queue with a deadline, on machines that may be taken away.** Clouds sell unused machines at a discount and take them back when they need them (lesson 9.9 (Renting machines)). Our example price is \$1.20 instead of \$3.

**Option B: fixed machines for a steady flow.** Rented by the month, always there.

To be fair, both must finish at 02:00, so both get 97 GPUs. The fixed ones are paid for 24 hours: $97 \times 24 \times 3 = 6{,}984$ dollars.

| | A: cheap machines, queue | B: fixed machines |
|---|---|---|
| Dollars a day | 2,095 | 6,984 |
| Main risk | many machines vanish at once | a slow day cannot be rescued with more machines |
| Idle after 02:00 | costs nothing | paid for, 6 hours a day |
| Twice the pages tomorrow | add machines, if there are any | cannot |
| What must be built | safe repeats, restarts, an alarm for the deadline | safe repeats, restarts |

Fixed machines crash too, so B needs safe repeats as well. A needs only one more part.

**What does losing a machine cost?** Say each machine is taken away once every 5 hours (example). It loses half a batch, about 16 seconds of work, and a new one needs 3 minutes to start. In 18 hours that is $3.6 \times 196 = 706$ seconds, or 1.1% of the time. Small units of work make interruptions nearly free. A training run is different, because there one lost machine can cost hours (lesson [11.27](../advanced/27-training-run.md)).

The danger is the bad evening when there are *no* cheap machines for hours.

## 6. The choice

**We choose A, with a way out.** It saves \$4,889 a day, or about \$1.8 million a year, and the loose deadline makes it safe. But keep the order in mind: first section 4, then this. The whole saving is worth 0.15 points of checking.

**The way out: the last safe moment.** With $R$ pages left and $H$ hours to the deadline, fixed machines could still finish if we rent

$$
n = \frac{R}{3{,}600 \times H \times 1.6}
$$

*By hand.* At 22:00, 4 million pages are left, and there are 8 hours to go: $4{,}000{,}000 / (3{,}600 \times 8 \times 1.6) = 86.8$, so 87 fixed GPUs. Say our account may rent 110. Then this is the moment to act. At midnight, with nothing done since, it would take $4{,}000{,}000 / (3{,}600 \times 6 \times 1.6) = 115.7$, so 116. Now it is too late.

So work out $n$ every few minutes. When it reaches 80% of what the account is *allowed* to rent, rent them. Being allowed is not the same as getting them (lesson 9.9 again), so ask for the limit early and test the switch once a month.

## 7. No page lost, doubled or stuck

A page passes through these steps: store the image, put a message in the queue, open and check the file, read it with the model, test the result, save it, and then accept it or send it to a person.

![A page goes through store, queue, opening, reading and tests. The result is saved before the message is deleted, and failed pages go to a side queue](../images/document-pipeline.svg)

Every page ends in one of the four places in the last line, and the rest of this section is about keeping that true.

### When do you delete the message?

A worker takes a message, reads the page and saves the result. A queue hides a message while someone works on it, and shows it again if it is not deleted in time. So the order of two small steps decides everything:

| Order | Worker dies in between | Result |
|---|---|---|
| Delete, then work | message gone, no result | page **lost** |
| Work, then delete | result saved, message returns | page done **twice** |

You cannot avoid both by ordering alone. So choose the harmless one: work first, delete after, and make the second time harmless.

### Doing it twice, saving it once

Give each result a key that comes from the page and not from the attempt: document id, page number, reader version. Make the key unique in the table. In Postgres:

```sql
INSERT INTO results (document_id, page, reader_version, fields)
VALUES ('D-1042', 3, 'v7', '{"total": "16.34"}')
ON CONFLICT (document_id, page, reader_version) DO NOTHING;
```

The [Postgres manual](https://www.postgresql.org/docs/current/sql-insert.html) describes this clause: if the row would break the unique key, it is not inserted. (Read on 23 December 2026, like the other pages linked in this lesson.)

**Is a hash of the image a better key?** No. Two customers may send the same blank form, or one customer may honestly file two equal claims. With the hash as the key, the second would silently vanish. "The same message twice" is our problem to hide. "The same page in two documents" is a fact to keep. Use the hash to avoid *reading* the image again, or to ask the sender "did you mean to send this twice?", but still write two rows.

The reader version is in the key so that a new model can read old pages again without destroying what the old one said.

### The time a message stays hidden

*By hand.* A worker takes 64 pages. At 2 a second it needs 32 seconds. Amazon's queue [hides a message for 30 seconds](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-visibility-timeout.html) unless you change it. So all 64 messages come back two seconds before the work is finished, and other workers can take them. The results are still right, thanks to the key. But the GPUs do much of the work twice, and the only sign is that everything is slow. Set the time to several times the length of a batch, and extend it during long work.

### One broken file

Some files crash the program that opens them. The message returns, the next worker takes it, and that one crashes too.

*By hand.* Say 0.1% of the pages are like this: 10,000 a day. Each crash costs a 3-minute restart. With five tries each, that is $10{,}000 \times 5 \times 3 = 150{,}000$ minutes, or **2,500 GPU-hours. The whole plan is $97 \times 18 = 1{,}746$.** One page in a thousand would eat more than all the machines.

Pages also travel in batches. A batch of 64 holds at least one broken page with chance $1 - 0.999^{64} = 6.2\%$, and then 63 healthy pages fail with it. Three rules fix this:

1. **Open files on a cheap processor first**, in a separate process with limits on time and memory. A crash there costs a second, and no GPU.
2. **Count the tries.** After three, move the message to a **side queue** (often called a dead-letter queue). Most queues can do this for you, as [Amazon's does](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/sqs-dead-letter-queues.html).
3. **Retry alone.** A page that has failed once gets a batch of its own. Otherwise healthy pages that keep meeting broken ones run out of tries and land in the side queue too.

The side queue is not a bin. Somebody owns it, looks at it daily, and has an alarm when it grows. Check how long it keeps messages: on that Amazon page, the clock of a standard queue runs from the day the message was *first* sent.

### Count at the end of the day

Every page must be in exactly one place:

$$
\text{received} = \text{accepted} + \text{with a person} + \text{side queue} + \text{still waiting}
$$

If the two sides differ by one page, find that page.

Count documents too. If 0.1% of pages are stuck and a document has 5 pages, $1 - 0.999^5 = 0.5\%$ of documents are incomplete, five times the share of pages. A document with a missing page must say so.

## 8. When parts fail

| What fails | What users see | What the system does | Who acts |
|---|---|---|---|
| Cheap machines vanish | Nothing, if we act in time | Rents fixed ones at the last safe moment | Automatic, on-call is told |
| Queue does not accept messages | Uploads still work | The image is stored first; a job later compares stored images with messages and adds what is missing | On-call |
| A new layout confuses the model | More pages go to people | Alarm on the share sent, for each sender | Model team |
| A bad model release | Results look fine and are wrong | The random sample shows it; go back, then read the affected pages again under a new version | Model team |
| Too few checkers | Checked pages arrive late | Highest values first, and the customer is told which pages wait | Head of checking |
| Database down | Late results | Workers stop taking messages; the queue holds the work | On-call |

The fourth row is the dangerous one. All other failures make noise. This one lowers the bill, because a wrongly confident model sends *fewer* pages to people.

## 9. What would change the decision

- **Results within 15 minutes.** The queue can no longer wait for the night. Pages arrive at $10{,}000{,}000 / 36{,}000 = 278$ a second, so we need 174 GPUs during the day, and we cannot risk losing them. Choose fixed machines for most of the flow.
- **The discount shrinks.** Then compare with normal machines rented by the hour, which you can also give back at 02:00. At \$3 they cost $97 \times 18 \times 3 = \$5{,}238$ a day. At \$2.90 the cheap ones cost \$5,063. A saving of \$175 a day does not pay for the extra part and its risk.
- **10,000 pages a day.** One GPU does this in under two hours. Pay for an API by the page, and spend the time on section 4.
- **A wrong value costs \$2,000.** Then $p > 0.017\%$ is enough for a check, which may be most pages. Ask whether the model should only *prepare* the work for people.
- **Checking falls to 0.03%.** That costs \$1,000 a day, less than the GPUs. Now the team's first plan is the right one.

## 10. The experiment

> Run it yourself: `python code/pipeline_case.py`

The first part prints the sums of this lesson. The second simulates 20,000 pages and 10 workers. Workers crash, some messages come back although the work was saved, and one page in a thousand is broken.

**What is compared.** The full set of rules, and four versions with one rule missing or reversed: delete the message first; add a row each time instead of using a key; no limit on tries; retry in full batches.

**How it stays honest.** Every version gets the same broken pages for the same seed. Five seeds are used, and the table shows the lowest and the highest count.

**How to read the columns.** *Lost*: no result, and not in the side queue. *Doubled*: more than one row. *Late*: after the deadline. *Side*: in the side queue. *Innocent*: healthy pages in the side queue.

- Each missing rule should hurt mainly one column. Before you run it, write down which.
- With no limit on tries, broken pages count as lost, because they are still going round at the end. Look at the late column too. If it stays small, this fleet had enough spare time to hide the problem. Raise `broken` until it shows.
- With all rules, *innocent* may not be zero. A healthy page can be unlucky three times.
- If "all four rules" shows a lost or doubled page, that is a bug and not bad luck.

**What it cannot tell you.** Real crashes come in groups. Before launch, stop real workers at random on a test copy, and do the end-of-day count.

## 11. Where it breaks

- **Tired checkers.** People who see 400 pages a day start to click "correct". Slip in pages with known errors, as in lesson 7.27, and measure how many are found.
- **Corrections that vanish.** Each correction is a labelled example. Store it with the image and the model's answer, or you pay for it and learn nothing.
- **A late surge.** Monday brings a weekend of pages. Size for the worst day you want to survive, and say which day that is.

## Exercises

**1. Another deadline.** Results are due at 04:00, and you want 2 hours to spare. How many GPUs? (Answer: 08:00 to 02:00 is 18 hours again, so 97. The spare time shrank, not the work.)

**2. The smaller model.** A small model halves the cheap GPU bill of \$2,095, and the checked share rises from 3% to 3.1%. Is it cheaper? (Answer: no. It saves \$1,048 and costs \$3,333.)

**3. The last safe moment.** It is 01:00, 1.5 million pages are left, and your account may rent 60 fixed GPUs. Can you still make 06:00? (Answer: $1{,}500{,}000 / (3{,}600 \times 5 \times 1.6) = 52.1$, so 53. Yes, but that is above 80% of 60, so the switch should already have happened.)

**4. Where did it go?** At the end of the day, 10,000,000 pages were received, 9,690,000 accepted, 299,000 are with people, 9,000 are in the side queue and 1,500 are waiting. What do you do? (Answer: they add up to 9,999,500, so 500 are missing. Compare the ids of stored images with the four groups. Look first for messages that were never sent, or deleted before the work.)

## Check yourself

<details>
<summary>Why is "10 million a day divided by 24 hours" the wrong start here?</summary>

Work can only start when pages arrive, at 08:00, and must end by 06:00. That leaves 22 hours, and fewer if you want room for trouble.
</details>

<details>
<summary>Why save the result before deleting the message?</summary>

If the worker dies in between, the page is done again, and the unique key hides that. In the other order the page is lost.
</details>

<details>
<summary>The share of checked pages fell from 3% to 2% overnight. Good news?</summary>

You do not know yet. Either the model improved or it became wrongly confident. Look at the errors in the random sample of accepted pages.
</details>

## Summary

- Work out every bill before you tune one. Here a tenth of a point of checking costs more than all the cheap GPUs.
- Size for the hours between the first page and the deadline, minus room for trouble.
- A loose deadline and small units of work make interruptible machines a good choice. Know the last safe moment to switch.
- Save first, delete after, and let a unique key hide the repeats.
- Count the tries, retry alone, and give the side queue an owner. At the end of the day, every page must be somewhere.

**Next: [11.21 What Does One More Customer Cost?](21-unit-cost.md)** You know the bill for a day of work. Now we ask which customers pay for it.

## Further reading

- [Amazon SQS: at-least-once delivery](https://docs.aws.amazon.com/AWSSimpleQueueService/latest/SQSDeveloperGuide/standard-queues-at-least-once-delivery.html). Why a queue may hand you the same message twice.
- [Amazon EC2: Spot interruption notices](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/spot-instance-termination-notices.html). Two minutes of warning, on a best-effort basis.
