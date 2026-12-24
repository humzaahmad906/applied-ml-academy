# 11.8 Project 1: Design a Website for a Ferry Company

Larkholm Ferries writes to you:

> "Our website dies in every storm. That is the only day when everybody needs it. Can you design us a new one? We do not have much money."

On a storm morning, half the islands ask the same question: does my ferry run?

You will hand in three things:

- `design.md`: two pages, with the eight parts of lesson 11.1
- `my_design.json`: the numbers of your design, which a simulation attacks on five days
- one sentence to the company about what **they** must decide

**You need:** lessons [11.1](01-from-request-to-design.md) to [11.7](07-when-parts-fail.md). No machine learning, no account, nothing to install. **Time:** one to two days.

The code is in [`code/project_ferry/`](../code/project_ferry/). The company is invented, and all its numbers are examples.

| File | What it is for |
|---|---|
| [`brief.py`](../code/project_ferry/brief.py) | the numbers of the company. Do not change them |
| [`my_design.json`](../code/project_ferry/my_design.json) | your numbers. It starts as the old website |
| [`storm.py`](../code/project_ferry/storm.py) | plays five days against your design |
| [`check.py`](../code/project_ferry/check.py) | finds gaps and contradictions, and gives the price |
| [`design.md`](../code/project_ferry/design.md) | the blank form for your two pages |
| [`one_answer.md`](../code/project_ferry/one_answer.md) | one possible design. **Read it last** |

## The brief

**The company.** 3 islands, 6 boats, 48 departures a day with 250 places each. On average 40% are sold, so 4,800 tickets a day.

**A calm day.** 30,000 visitors with 8 requests each.

**A storm morning.** 90,000 people make 20 requests each within one hour. Half of all requests come in the first 15 minutes. 90% ask for the status page, "does my ferry run?", and 10% for something else.

**A program machine** costs \$0.20 an hour. A page that asks the database takes 10 ms of its work, and an answer that is ready in memory takes 0.5 ms. It works on one request at a time. Besides that, it can keep 20 requests open that only wait, for example for a payment.

**The harbour** sends us the status of each ferry every 5 minutes. Sometimes it is silent.

**Payment** goes through another company. It normally takes 1.5 seconds, and 30 on a bad day.

**Text messages.** When a ferry is cancelled, its customers get one. The message company takes 10 a second.

**The summer sale** opens once a year: 6,000 tickets in ten minutes.

**The marks.** A visitor gives up after waiting 2 seconds. On each day, at most 1 in 100 visitors may be refused or give up. After 10 minutes without news from the harbour, no page may still say "runs as planned".

First look at the old website: two machines, every page asks the database, no limits anywhere.

> Run it yourself: `python code/project_ferry/check.py`

It lists the gaps, and the days that fail. Now design a better one.

## Step 1: Ask

Write six questions to the company, with the answers that you assume. Mark them as assumed. Two are given.

| Question | Assumed answer |
|---|---|
| What does a wrong status cost? | "Runs as planned" for a cancelled ferry sends a family to an empty pier in a storm. "We do not know" is much better |
| May the status be 10 seconds old? | Yes, if the page shows the time of the news |

Write four more. A good question has an answer that could change the design.

<details>
<summary>Check yourself: four questions that would do</summary>

- Must people be able to buy tickets during a storm, or only to see the status?
- Who works on the website at six in the morning, and what can they do?
- How early do you know that a storm is coming?
- What should the page say when the harbour does not answer?
</details>

## Step 2: The list of questions, and the data

Now the most useful page of a design ([11.3](03-data-and-calls.md)): what must the system answer? Write six lines. One is given:

| Question or change | Read or change | How often | How old may it be? | Who may ask |
|---|---|---|---|---|
| Does the 07:30 to Skerry run? | read | 900 a second in the storm | at most N seconds. You choose N in step 5 | anyone |

Where you have no number, write "not known, ask".

Then name the tables. For each: what is one row, what is the key, what may never happen? Write out the most important call, with everything that can go wrong.

<details>
<summary>Check yourself: the other lines, and the tables</summary>

Five more lines: which departures have free places, buy a ticket, show my ticket, who is on this ferry (for the crew), and a new status from the harbour, which is a change.

Tables: `departures` (with places and taken), `customers`, `tickets`, `status_messages`. Keep every message of the harbour with its time.

The most important call is buying a ticket. The last place needs one step that checks and changes together. The call needs a request key, because phones lose the network on a pier. A place that is held but not paid must become free again after a time.
</details>

## Step 3: The sums, calm and storm

**Calm.** 30,000 x 8 = 240,000 requests a day. Work out the average for each second, and the peak at three times the average ([11.4](04-sums-on-paper.md)).

**Storm.** Work out all requests of the hour, the average for each second, the rate in the first 15 minutes and the rate after them. Then divide the storm peak by the calm peak.

<details>
<summary>Check yourself</summary>

Calm: $240{,}000 / 86{,}400 = 2.8$ a second, and $8.3$ at the peak.

Storm: $90{,}000 \times 20 = 1.8$ million in one hour, which is 500 a second on average. The first 15 minutes bring 900,000 in 900 seconds, so **1,000 a second**. After that, 900,000 in 2,700 seconds are 333.

$1{,}000 / 8.3 = 120$. The storm is 120 times the peak of a calm day. A plan from the daily average would have bought a single machine.
</details>

## Step 4: Two options

**Option A: every page asks the database.** This one is worked out for you. At 1,000 requests a second and 10 ms each, we need

$$
1{,}000 \times 0.010 = 10 \text{ machines of work}
$$

We use machines to 60% only, so $10 / 0.6 = 16.7$. That is 17, and a spare makes **18 machines**. They cost $18 \times \$0.20 \times 730 = \$2{,}628$ a month.

**Option B: the status is worked out once every few seconds and kept.** A small program asks the database, writes the answer into a store that all machines share, and the status page only reads it. Everything else asks the database as before. Do the same sum: 900 requests a second at 0.5 ms, and 100 at 10 ms.

Also do both sums for a calm day.

<details>
<summary>Check yourself: option B</summary>

$900 \times 0.0005 + 100 \times 0.010 = 0.45 + 1.0 = 1.45$ machines of work. $1.45 / 0.6 = 2.4$, so 3, and a spare makes **4 machines**, \$584 a month.

On a calm day both options need far less than one machine. One and a spare make 2, \$292 a month.
</details>

<details>
<summary>A third idea, after you have finished B</summary>

The status page can be a plain file on a file server or a content network. Then only 100 requests a second reach the program: 1.0 machines of work, $1.0 / 0.6 = 1.7$, so 2 and a spare make **3 machines**, \$438 a month. The price of the file server comes on top. Find out what it is before you compare.
</details>

**Must the storm machines run all year?** Storms are in the forecast. Somebody could start more machines the evening before. Two extra machines for one day cost $2 \times 24 \times \$0.20 = \$9.60$. All year, the same two cost \$292 a month. What do you give up for that saving? This may become your sentence to the company.

**What the sum leaves out.** The database gets 1,000 questions a second in option A, and about 100 in option B. The brief does not say what it can do. Write down how you would find out.

Put both options into one table. The last row is "wins when". With B's four machines, how many requests a second could it carry?

<details>
<summary>Check yourself: when does A win?</summary>

Four machines, with one as the spare, carry $3 \times 0.6 / 0.010 = 180$ requests a second. If a storm never brings more, A costs the same as B, has one part less, and never shows an old copy.
</details>

## Step 5: How old may it be?

With option B, a ferry is cancelled and the page still says "runs" until the next refresh. How many times is the wrong page shown?

- Refreshed every 10 seconds: up to $900 \times 10 = 9{,}000$ views.
- Refreshed every 60 seconds: up to $900 \times 60 = 54{,}000$ views.

Refreshing often costs almost nothing here, because one program does it and not each visitor. Choose your number, and put it into the list of step 2. You cannot reach zero, because the harbour itself reports only every 5 minutes. So what must the page say?

<details>
<summary>Check yourself</summary>

It always shows the time of the news: "Runs as planned. **As of 06:31.**" Use the time at which the harbour sent the message, not the time at which our program last looked.
</details>

## Step 6: The failure plan

Five things will go wrong. One row is given. Fill in the other four, and say in each what **visitors** see.

| What fails | How we notice | What happens by itself | What visitors see | Who acts |
|---|---|---|---|---|
| A ferry day is cancelled, and 2,000 customers must be told | length of the message queue | the messages go through a queue, 10 a second | the page changes at once, the text comes within minutes | nobody, unless the queue stops |
| The store with the status restarts in the middle of the storm, and is empty for a minute | | | | |
| Payment takes 30 seconds | | | | |
| The harbour is silent | | | | |
| One machine dies | | | | |

The sum behind the first row: 20 cancelled departures with 100 tickets each are 2,000 messages. At 10 a second they need 200 seconds, so they go into a queue ([11.2](02-parts-of-a-system.md)).

### The empty store

Each status page now asks the database again. How many machines of work is that? Find a second place for the last answer ([11.7](07-when-parts-fail.md): a fallback must not need the part that failed).

<details>
<summary>Check yourself</summary>

It is option A again: 10 machines of work, for 4 machines. Six out of ten requests are lost, as long as the store is empty.

Let every machine keep the last status it has read in its own memory. When the store does not answer, it shows this copy with its time. The page gets a minute older, and nobody is refused.
</details>

### The slow payment

On the sale day, 6,000 buyers in 600 seconds are 10 a second. How many requests are open at the same time, only to wait for the payment company? Use Little's law ([11.5](05-queues.md)) for 1.5 seconds, for 30 seconds, and for a time limit of 5 seconds. Two machines can keep 40 requests open.

<details>
<summary>Check yourself</summary>

- Normal: $10 \times 1.5 = 15$ open requests. Fine.
- Bad day: $10 \times 30 = 300$. The two machines are full after about 4 seconds, and then nobody can open any page.
- With a time limit of 5 seconds: $10 \times 5 = 50$. Still more than 40.

So payment needs a time limit **and** a largest number of places that it may use. Do not take exactly 15. On a normal sale day 15 are open on average, so there are often more. With 25 there is room, and 15 places stay free for everybody else.
</details>

What does a buyer see who gets no place, or whose time runs out?

<details>
<summary>Check yourself</summary>

"Your ticket is held for 30 minutes. Pay when you get our message."

A time limit says that we stopped waiting, not that the payment failed. The money may have been taken. So ask the payment company about this request key before the buyer pays again.
</details>

### The silent harbour

This is the hardest row. No machine fails and nothing is slow. The page shows an old "runs as planned", and everybody is misled.

The harbour is silent for the first 40 minutes of the storm. Suppose that the page never changes. How many views say "runs as planned" after minute 10, when they no longer may?

<details>
<summary>Check yourself</summary>

Status pages are 90% of the requests. Minutes 10 to 15: $5 \times 60 \times 900 = 270{,}000$. Minutes 15 to 40: $25 \times 60 \times 300 = 450{,}000$. Together 720,000 views.

After a fixed time without news, the page must say "**not confirmed**. Last news at 06:31", with a telephone number. Choose more than 5 minutes, or the warning appears between two normal messages. Above 10 you miss the mark. Also set an alarm on the age of the last message.
</details>

## Step 7: Write the two pages, then let the storm come

Fill in `design.md`. Then put your numbers into `my_design.json`:

| Name | Meaning |
|---|---|
| `machines` | program machines, with the spare |
| `status` | `"database"` for option A, `"stored"` for option B, `"file"` for the third idea |
| `status_seconds` | how old the kept status may get. `null` with `"database"` |
| `own_copy` | `true` if each machine also keeps the last status in its own memory |
| `max_line` | how many requests may wait in line before we refuse. `null` means no limit |
| `payment_timeout_seconds` | after this time we stop waiting for the payment company |
| `payment_workers` | places that payment may use, on all machines together |
| `silent_after_minutes` | without news for this long, the page says "not confirmed" |

`null` is JSON's word for "nothing", Python's `None`. For `max_line`, use the rule of lesson 11.5: patience times rate. Take the rate for the worst case that you want to survive.

> Run it yourself: `python code/project_ferry/storm.py storm`

Then do the same with `calm`, `restart`, `payment` and `harbour`. All but `harbour` run five times, with other random arrivals. Read the lines like this:

- **lost** is the share of requests that were refused, or that waited longer than 2 seconds, so that the visitor gave up. Above 1 in 100 the day fails.
- **slowest 1% wait** is about those who were not refused. Far above 2 seconds, your line is too long.
- **busy** should be near your sum of step 4. If not, find out which of the two is wrong.

What each day tells you. If one fails, repair the design, not the brief:

- **`storm`** tests your sum of step 4.
- **`restart`** empties the shared store for one minute. If `storm` passes and `restart` fails, your design lives only as long as the store does.
- **`payment`** counts the visitors who are **not** paying. It does not show how many buyers get your "held" message.
- **`harbour`** counts the views that mislead people.

**Now two tests that the script does not make for you.**

1. *One machine dies.* Set `machines` one lower, run `storm`, and set it back. Does your spare do its job?
2. *Where does it break?* Go on lowering `machines` until a day fails. Write into part 8 of your design how far it was from there.

At the end, run `check.py` again. It should find no gaps, and all five days should pass.

**What a pass does not prove.** In the simulation all machines share one line, no machine gets slower, nobody presses "reload", and the database always keeps up. Name two of these in your design.

## Step 8: Compare

Show your two pages to one person who has not read the brief. Ask them to tell you what happens to a visitor when the harbour is silent. Change at least one thing.

Now read [`one_answer.md`](../code/project_ferry/one_answer.md). Where yours differs, find the assumption behind it.

Then give yourself one point for each line:

1. The request is there in the company's words.
2. Assumed answers are marked as assumed.
3. The list of questions says how old each answer may be.
4. The calm and the storm sums are both there, with units.
5. The machines include a spare.
6. There are two options, and each has a "wins when".
7. The choice fits in two sentences.
8. Every row of the failure plan says what a visitor sees.
9. Payment has a time limit and a limit on places.
10. The silent harbour is handled.
11. One number is named that would change the decision.
12. A person outside read the pages, and one thing changed.

**10 to 12:** go on. **7 to 9:** repair the gaps first. **Under 7:** read lessons [11.4](04-sums-on-paper.md) and [11.7](07-when-parts-fail.md) again, then try once more.

## Go further (optional)

- **Let a friend be the company.** They change one number of the brief. How much of your design survives?
- **Another crowd.** Write the same two pages for a ticket shop, or for a school page on the day of the exam results. Which one question does everybody ask there?

## Summary

- Find the day on which the system is needed. The average day would have bought one machine.
- If nearly everybody asks the same question, work out the answer once, show its time, and keep a second copy.
- A slow helper gets a time limit and a limit on places. One alone is not enough.
- The worst failure here is quiet: old news that looks new.

**Next: [11.9 Owning a Design, from Draft to Launch](../intermediate/09-owning-a-design.md).** You can now turn a request into a one-page design with sums, two options and a failure plan, and test it before anybody builds it. This is the end of Beginner. You may stop here, or go on to Intermediate, where the design is yours until it runs and long after.
