# 3.40 When Data Breaks: Promises, Alarms and Incidents

Tuesday, 13 January, 09:10. Finance asks: "Why does Leeds show nothing for last week?"

All tasks are green. Yet order 102, Ben's 2500 pence from Leeds, is in the shop and not on the page. The page has been wrong since the morning of the 8th, and two people have already used it: finance copied the total into a forecast, and marketing sent letters to its best customers.

What do you do in the next fifteen minutes? And what should have been agreed months ago, so that you heard it from an alarm and not from finance? (The story is an example.)

By the end you will be able to:

- promise in numbers how fresh and how right a table is, and choose the number by what it is worth
- decide which failures may ring a phone
- lead the first hour of a data incident in the right order
- work out which tables, builds and people a fault has reached
- repair in public, write a review, and choose what to improve from a year of incidents

**You need:** lessons [3.23](../intermediate/23-orchestration-and-backfills.md) (running old days again) and [3.24](../intermediate/24-data-quality-and-contracts.md) (checks). **Time:** about 2.5 hours with the lab.

The code is in [`code/incident_lab.py`](../code/incident_lab.py). It needs only Python.

## 1. What is different about data

When a web page is down, everybody sees it, and when it is up again, the trouble is over. A wrong number behaves differently in three ways.

- **It looks like a right one.** On 7 January the shop sold 3300. The page says 800, a good number for a slow Wednesday.
- **It spreads.** Other tables are built from it. People copy it into spreadsheets and decisions.
- **It stays.** You fix the code at 11:00, and the six wrong mornings are still in the tables.

So "is it working again?" is the wrong question. The right ones are: **since when, how far, and who has used it?**

## 2. A promise in numbers

"The report should be reliable" cannot be kept or broken. These two can:

- **Freshness:** by 08:00 the finance page is complete up to yesterday, on 95 of 100 days.
- **Correctness:** the total on the page is within 0.1% of the shop's own total, every day.

Such a promise is called a **service level objective (SLO)**. A useful one says four things: which table, what is measured, the limit, and on how many days. The place matters most. Measure **at the page**, where the reader is, and not at the job. Our job was on time each night.

How wrong was the page? Paid orders up to 12 January are worth 11600, and without order 102 they are 9100. The page is $2500 / 11600 = 21.6\%$ too low. A comparison with the shop's total would have rung on the first morning.

### How many bad days does it leave?

A promise of 95% allows 5% of days to fail. That allowance is the **error budget**:

$$
\text{bad days allowed} = (1 - \text{target}) \times \text{days}
$$

Over a quarter of 90 days:

| Promise | Bad days allowed |
|---|---|
| 95% | $0.05 \times 90 = 4.5$ |
| 99% | $0.01 \times 90 = 0.9$ |
| 99.9% | $0.001 \times 90 = 0.09$ |

At 99% a single bad day breaks the quarter. At 99.9% you may fail once in about eleven quarters.

### Which number should you choose?

Not the highest one you can imagine. Ask what a bad day costs the reader. Suppose a late page costs finance one hour, £60 (an example). From 95% to 99% you save them $4.5 - 0.9 = 3.6$ late days a quarter, so $3.6 \times 60 = £216$. If the better promise needs a person on call at £400 a quarter, do not buy it.

**What would change my mind:** the page starts to feed something with a deadline. If a late file means that payments to growers miss the bank's closing time, one late day may cost more than a year of duty. The sum is the same, with another number in it.

Correctness may have a stricter target than freshness, because a reader sees that a page is late and acts on one that is wrong. "Every day" is only honest if there is a way to keep it: when the check fails, the page is **not published**. A wrong page becomes a late one.

### What the budget is for

With room left in the budget, release. When it is used up, repairs come first. Google's workbook [says](https://sre.google/workbook/implementing-slos/) that once you exhaust it, or come close, "you should do something in order to restore stability to your system" (read on 24 December 2026). Agree on that something before the first bad day.

## 3. A chain is weaker than its parts

The page needs three steps in a row. Suppose each is on time on 99% of days, and they fail independently. Then all three are on time on

$$
0.99^3 = 97.0\%
$$

of days. With ten steps it is $0.99^{10} = 90.4\%$. For 95% at the end of ten steps, each needs $0.95^{1/10} = 99.5\%$.

The steps are often *not* independent. If the database is down, all of them are late on the same night, and the share of bad nights is lower than the formula says. Only your own record of the page shows how often it really failed.

So promise the end, and measure the end. The [SRE workbook](https://sre.google/workbook/data-processing/) puts it like this: "customers only care about the SLO for the sum of all stages" (read on 24 December 2026).

## 4. What may ring a phone

Lesson [10.26](../../10-mlops/intermediate/26-alarms.md) works out why people stop reading alarms. For data, two events deserve a phone:

1. a promise is about to be broken, while there is still time to act
2. something wrong has been **published**

Everything else goes on a list for the morning.

| What happened | Where it goes | Why |
|---|---|---|
| The page will miss 08:00 | phone | a promise, and you can still act |
| The page differs from the shop by 21.6% | phone, and hold the page | wrong, and people act on it |
| The load failed once, and the retry worked | nowhere, only the log | the reader noticed nothing |
| 14% fewer orders than usual | the list | unusual, perhaps true |

An alarm must be usable by a tired person who did not build the pipeline. Give it four parts: the table, the promise, the readers and the first step.

> **finance_page** will miss **08:00**. Readers: finance, 4 people. First step: open the run of `clean_orders`, look at the first red task.

**One fault, one ring.** If the shop's export is late, 50 tables after it are late too. Ring for the *first* late table in the chain, and attach the list of what comes after it.

## 5. The first fifteen minutes

It is 09:10. The natural reflex is to open the code. Resist it. While you read, somebody else copies the number.

**1. Stop the spread.** Pause everything that publishes from the suspect tables. Then decide what readers see:

| Option | Good when | Bad when |
|---|---|---|
| Leave the page, add a warning on it | the fault touches one part, and you are sure which | you do not know yet how far it goes |
| Show the last good version, with its date | an old number is still useful | people need this week |
| Take the page away | a wrong number costs money today | it hides good parts that others need |

Our last good version was built on 7 January and ends on the 6th. For "last week" it is useless. At 09:15 we know that Leeds is wrong, and not whether London is. So I would take the page away now. *What would change my mind:* a check that shows London and the rest equal to the shop. Then the page can come back with "Leeds is missing" across the top.

A warning in the chat is not on this list. The next reader has not read the chat.

**2. Keep the evidence.** Write down the snapshot numbers of the tables ([3.31](../intermediate/31-table-formats.md)), and copy the raw files and the logs. The first rerun overwrites the proof of what people saw.

**3. Tell the readers.** You do not know the cause, and you do not need it for this. Four lines, sent at 09:25:

> **Leeds sales are missing from the finance page since 7 January.** The totals are too low as well.<br>
> Do not use the page, or any number copied from it since 8 January. We have taken it down.<br>
> If you have already used one, please answer here and say where.<br>
> Next message at 11:00, even if we know nothing new.

The third line finds readers you do not know about. The fourth stops everybody from asking. The cause is missing on purpose: a guess at 09:25 is remembered as a fact.

**4. Now look for the cause.** If there are two of you, one looks and the other writes. Do not repair yet: a quick rerun may destroy the evidence, or publish a second wrong number.

## 6. How far does it reach?

Six tables are involved. (`clean_orders` also reads the order lines and the city from two more sources. They are fine, so we leave them out until the next lesson.)

![clean_orders is wrong since 7 January, and four tables were built from it later](../images/blast-radius.svg)

**What comes after the first bad table?** Follow the arrows forward: `daily_sales`, `customer_ltv` (what each customer has spent so far), `finance_page`, `marketing_list`. **Which of these were built from bad data?** A table that was last built before the fault is still good, and so is one that has read only good builds.

Work it out. Each build at 02:00 holds data up to the day before, so the first build with 7 January in it is that of the 8th.

| Table | Builds since then | Touched? |
|---|---|---|
| `daily_sales`, `finance_page` | each night from 8 to 13 January: 6 | yes |
| `customer_ltv` | Sunday 11 January | yes, 1 build |
| `marketing_list` | Monday 12 January | yes, 1 build |

If the fault had begun on the 11th, Sunday's table would have been clean, because it ends with the 10th. Then Monday's list is clean too, although it was built on the 12th: it reads only Sunday's table. In code:

```python
def blast_radius(lineage, table):
    found = [table]
    for name in found:                       # the list grows while we walk it
        found += [reader for reader in lineage[name] if reader not in found]
    return found

def built_after(lineage, runs, table, first_bad_day):
    touched = {table: [day for day in runs[table] if day > first_bad_day]}
    for name in blast_radius(lineage, table)[1:]:
        starts = [days[0] for source, days in touched.items() if days and name in lineage[source]]
        touched[name] = [day for day in runs[name] if starts and day >= min(starts)]
    return {name: days for name, days in touched.items() if days}
```

> Run it yourself: `python code/incident_lab.py reach`

Change `--since` and see which tables drop out. This is why the *first* bad day is worth more than the cause in the first hour: it decides how much you must repair.

### What cannot be built again

The list says who has spent at least 2000 pence and gets a voucher. Ben spent 2500, and the table says 0. The list can be rebuilt in a minute. The letters left on Monday.

A late voucher to Ben repairs that. Had orders been counted twice, the wrong people would now hold vouchers, and somebody must decide whether to honour them. That is not the data team. So sort what you found into two lists: **tables**, which you rebuild, and **actions**, which you hand to the person who owns them, with the names and the numbers they need.

## 7. Find the cause by halves

You know the first bad day. Now take that one day, and compare the same count at each step:

| Step, for 7 January | Paid orders | Pence |
|---|---|---|
| `orders` | 2 | 3300 |
| `clean_orders` | 1 | 800 |
| `daily_sales` | 1 | 800 |

The first step at which the number drops is the place.

With ten steps, start in the middle. If the fifth is still right, the fault is later. Each look halves what is left, so 4 looks are enough, because $2^4 = 16$ is more than 10.

Then ask *what changed there on that day*. There are three suspects: our **code**, the **data**, or the **sender**. The list of releases shows only the first. On 7 January at 18:00, before that night's load, somebody added a rule to `clean_orders`: drop every order from a city that is not on our delivery list. The list said "Leads".

A release on the right day is a strong hint and not a proof. Run the day once with the old code and once with the new, into a separate copy, and see whether order 102 comes back.

**When the count agrees at every step** and the number is still wrong, the fault came in with the source, or the count cannot see it. Prices in pounds change no count. Compare the sum too, and compare it with somebody outside, such as the payment provider.

## 8. Repair and prove it

1. **Fix the code,** in a small change with a second reader.
2. **Run the touched days again** ([3.23](../intermediate/23-orchestration-and-backfills.md)): `clean_orders` for 7 to 12 January and everything after it, then Sunday's `customer_ltv` and Monday's list. Build into a copy, not over the page.
3. **Compare before and after.** Write down first what should change: Leeds, and nothing else.

| Paid, 5 to 12 January | Before | After |
|---|---|---|
| London | 6700 | 6700 |
| Leeds | 0 | 2500 |
| no city | 2400 | 2400 |
| **Total** | **9100** | **11600** |
| the shop's own total | 11600 | 11600 |

4. **Publish, and show both numbers.** "Leeds was 0 and is 2500. The total was 9100 and is 11600. All other cities are unchanged. If your forecast used 9100, please replace it."

Teams skip the last step, because the page is right now. But finance still has 9100 in a file, and in a month nobody will remember why the two differ. **A silent correction costs trust a second time.**

If a line changes that you did not expect, stop. Either there is a second fault, or the first bad day is earlier than you thought.

## 9. The review

Within a few days, write one page. Lesson [10.28](../../10-mlops/intermediate/28-incidents.md) shows a full one for a model. It carries [no blame](https://sre.google/sre-book/postmortem-culture/), because people who expect punishment stop telling you what happened. Four parts are enough.

**What readers saw.** A page 21.6% too low, on six mornings. One forecast. One letter not sent.

**The times:**

| When | What | Since the one before |
|---|---|---|
| Thu 8 January, 02:00 | first wrong page | |
| Tue 13 January, 09:10 | noticed | 5 days, 7 h 10 min |
| 09:25 | page down, readers told | 15 min |
| 11:40 | repaired and published | 2 h 15 min |

Add it up: 127 h 10 min until somebody noticed, and 2 h 30 min for all the rest. So 98% of the time was spent not knowing. If you repair twice as fast next time, you save about an hour. If a check tells you on the first morning, you save five days. Ask about the longest gap first.

**Why did no check see it?** There was a check on the number of orders. One order of two on a small day looked like a quiet day. Nobody compared the count *before* and *after* cleaning.

**One or two changes, each with an owner and a date.** Here: "Orders received = orders published + orders held, checked before each publish. Owner: data team. By 20 January." This rule from lesson 3.24 would have stopped the page on the first night. Twelve actions would mean that none is done. "Be more careful" is not an action, because nobody can check whether it was done.

## 10. Many incidents, few causes

After a year you have a pile of reviews. Each led to its own small repair, and the number of incidents did not fall. Then stop looking at the last one and sort the pile. An example with 24 incidents:

| Cause | Incidents | Hours wrong or missing, each | Hours in all |
|---|---|---|---|
| a source is late | 9 | 3 | 27 |
| a password ran out | 8 | 2 | 16 |
| our own release | 4 | 20 | 80 |
| a sender changed something | 3 | 40 | 120 |

By number, late sources come first. By hours, three changes by senders cost $120 / 243 = 49\%$ of everything. The two loudest causes together cost $43 / 243 = 18\%$.

Now add the price of the cure, again as examples. A contract that is tested on the sender's side (3.24) takes 10 days and might prevent most of the 120 hours: up to 12 hours saved for each day of work. A reminder before each password runs out takes 1 day and prevents 16. So do the reminder this week, *and* start the talk with the sender. The late sources can wait, unless they wake people at night.

**What would change my mind:** whose hours they are. Three hours without the page that starts the packing may be worse than 40 hours of a wrong chart that is opened once a month. If you know the readers, count hours times readers. And with three incidents in a class, one more or less can move the order.

> Run it yourself: `python code/incident_lab.py year`

Replace the function `_year` by your own list. If you keep no list, start one with four columns: cause, began, noticed, repaired.

## 11. The lab: find the fault against the clock

```
python code/incident_lab.py play --seed 5
```

You get two weeks of small tables and four possible faults. Each look costs five minutes on a clock:

- `--look freshness`: how long each day's data took to arrive
- `--look rows`: paid orders per day at each step, and at the payment provider
- `--look totals`: the same for pence
- `--look lineage`: which table feeds which
- `--look changes`: our own releases, harmless ones included

Then answer with the fault and the first bad day, for example `--answer lost --since 2026-01-10`.

Play three games, with seeds 5, 2 and 9. **Before the second, write down the order in which you will look, and keep to it.**

How to read it:

- **Right fault, wrong day:** you would repair too little.
- **Which look settled most of your games?** Ask what that one compares that the others do not.
- **Did `changes` mislead you?** For two of the four faults the list does not name the cause, because a sender does not write in our list. If you looked there first, you may have suspected something harmless.
- **Is your written order faster than your instinct?** If not, change it.

Life is harder: here there is exactly one fault, it is on your list, and it touches every day.

## 12. Where it breaks

**A promise of 100%.** It is broken on the first bad day and then means nothing.

**A promise that nobody measures.** Write the two numbers for each day into a small table, from a job outside the pipeline. If the pipeline checks itself, it is silent when it does not start (3.23).

## Exercises

**1. A chain.** Five steps are each on time on 98% of days. How often is the end on time, if they are independent? Are they? (Answer: $0.98^5 = 90.4\%$. Often they are not. One bad night on the shared database hits all five, so measure the end.)

**2. The budget.** You promised 97% over 60 days. Two bad days have happened, and a large change is ready. Do you ship it this week? (Answer: $0.03 \times 60 = 1.8$ days, so the room is used up. Repair the causes of the two days first. If the large change *is* that repair, ship it, in small parts.)

**3. The reach.** The fault is in `clean_orders` since 7 January. `customer_ltv` is built on Sundays, last on 11 January. Is it affected? And if the fault began on the 11th? (Answer: yes, because Sunday's build holds the 7th to the 10th. In the second case no, because it ends with the 10th. The next Sunday's build would be.)

**4. The message.** Payments show that every order since 9 January is counted twice on the finance page. The cause is unknown. Write at most four lines. (One answer: "Sales on the finance page are too high since 9 January. Do not use it, or numbers taken from it since the 10th. We have taken it down. If you used one, tell us here. Next message at 11:00.")

**5. Harder.** The repair needs two hours, and the board meets in one. What do you give them? (Answer: the last complete day, with its date. Or the total straight from the shop's database, worked out by hand by one person and checked by another, marked as provisional. Never the wrong page with a comment in the chat. Let the person who presents it choose, and tell them what each option leaves out.)

## Check yourself

<details>
<summary>All jobs finished on time for 90 days. Did you keep your freshness promise?</summary>

You cannot tell. A job can finish on time and load yesterday's file again. Measure at the page: which is the newest complete day at 08:00?
</details>

<details>
<summary>Why tell the readers before you know the cause?</summary>

They can stop using the number now. The cause does not change what they should do.
</details>

<details>
<summary>A table comes after the broken one and is not affected. How?</summary>

It was last built before the fault began, or from tables that were still good, or it does not use the broken column. The first two you see from the build times. The second needs lineage by column, which is the next lesson.
</details>

<details>
<summary>Why show the old number next to the new one?</summary>

Readers have the old one in their files. With both, they can find it and replace it.
</details>

## Summary

- Ask since when, how far and who used it. A repaired pipeline leaves wrong numbers behind.
- Promise freshness and correctness in numbers, at the end of the chain. Choose the target by what a bad day costs the reader.
- First stop the spread, then keep the evidence, then tell the readers, and only then look for the cause.
- The reach is what comes after the first bad table *and* was built from a bad build. What people did with it must be told.
- Most of the harm lies between "began" and "noticed". Sort a year of incidents by hours, and work on the class.

**Next: [3.41 Ownership, Lineage and Privacy Across Teams](41-ownership-lineage-privacy.md).** To find out who had used the wrong number, we had to know who reads what. Next we build that map, column by column, and use it for ownership and for private data.

## Further reading

- Google, [Data Processing Pipelines](https://sre.google/workbook/data-processing/) in the SRE workbook. Freshness, correctness and measuring from end to end.
- Google, [Implementing SLOs](https://sre.google/workbook/implementing-slos/). The error budget, and what to agree on for the day it is gone.
- Google, [Postmortem Culture](https://sre.google/sre-book/postmortem-culture/). How to write a review that people are not afraid of.
- Lesson [11.23](../../11-system-design/intermediate/23-reading-failures.md) reads the public reports of four large failures.
