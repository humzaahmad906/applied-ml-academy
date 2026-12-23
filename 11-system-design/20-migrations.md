# 11.20 Moving a live system

A new system is ready. It is faster and cheaper, and it is right more often. The old one still answers every request, and nobody dares to turn it off.

Moving to it is a job of its own. You must show that the change is safe for each group of users, find everyone who depends on the old output, keep a way back open, and pay for two systems until the end.

By the end you will be able to:

- compare two live systems decision by decision, for each group of users
- say how many cases a group needs before you can call it safe
- write a plan in which every stage has an entry rule, an exit rule and a stop point
- work out when a move pays for itself, and decide halfway whether to go on

**You need:** lesson [7.19](../07-llm-applications/19-did-it-get-better.md) (the range for a paired comparison), and [11.17](17-unit-cost.md) for break-even. **Time:** about 2 hours.

The code is in [`code/parity_lab.py`](code/parity_lab.py). It needs only standard Python.

## 1. The problem

Our example is an invented online shop. Every night, a job gives each customer a risk mark. When an order arrives, the shop reads last night's mark and decides: *ship* the order, *hold* it for a person to check, or *ask* the customer for proof of address.

The nightly mark is old by the time it is used. A stolen account that places six orders in one afternoon looks harmless until midnight. So a team builds a live system that scores each order as it arrives. It compares the two on 10,000 recent orders. The new system is right more often, and the team announces the move.

Two weeks later the sales team is angry. Business customers, who place many orders through several logins, are being held again and again. The new system counts orders for each login. The old one counted them for each company.

The average was true. It hid the damage, because business customers are only 1 order in 20.

## 2. Parity: counting where the two disagree

**Parity** means that the new system can stand in for the old one: its decisions are the same, or the differences are ones you accept. To check it, give both systems the same orders and look at the ones where they disagree.

In the example, 300 of the 10,000 decisions differ. The new system is right in 180 of them, the old one in 90, and neither in 30. So the new system fixed 180 decisions and broke 90. The net gain is $180 - 90 = 90$ orders in 10,000, or 0.9 points.

**You only need the truth for the 300 that differ.** Where both systems decide the same, they are both right or both wrong, and the difference between them is zero. This is what makes the check affordable. A person has to judge 300 orders, not 10,000. The person should not see which system said what.

It has a price. You learn how much *better* the new system is, and not how *good* it is. If both systems ship the same stolen order, this check stays silent.

### The same sum for one group

Now take only the 500 orders from business customers. They lose 7 points, while everyone else gains 1.3:

| Group | Orders | Differ | New right | Old right | Net |
|---|---|---|---|---|---|
| Business | 500 | 60 | 10 | 45 | -35 |
| Everyone else | 9,500 | 240 | 170 | 45 | +125 |
| **All** | **10,000** | **300** | **180** | **90** | **+90** |

Do not ship to business customers.

### Could it be luck?

Lesson 7.19 gives the range for such a comparison. Let $b$ be the decisions that broke, $c$ those that were fixed, and $n$ all cases. Add 0.5 to $b$ and $c$, and 2 to $n$. Then:

$$
\frac{c - b}{n} \;\pm\; \frac{1.96}{n}\sqrt{\,b + c - \frac{(c - b)^2}{n}\,}
$$

For business customers, $b = 45.5$, $c = 10.5$ and $n = 502$:

$$
\frac{-35}{502} \pm \frac{1.96}{502}\sqrt{56 - \frac{35^2}{502}} = -0.070 \pm \frac{1.96 \times 7.32}{502} = -0.070 \pm 0.029
$$

So the loss is between 4.1 and 9.8 points. That is not luck. For all orders together, the same formula gives a gain of 0.6 to 1.2 points.

### A rule for each group

Before you look at any result, choose the loss you could live with. Call it the **margin**. Then use one rule:

> A group may move if the low end of its range is above minus the margin.

With a margin of 1 point, everyone else may move (+1.0 to +1.6), and business customers may not (-9.8 to -4.1).

The rule also stops a group that is simply too small to judge. Suppose 40 orders came from one country, 3 were fixed and 4 broke. The range runs from about -16 to +11 points. The honest answer is "we cannot tell", which is not "safe".

**How large must a group be?** If a share $q$ of decisions differ, about as many in each direction, the half-width is roughly $1.96\sqrt{q/n}$. To bring it under a margin $m$:

$$
n > \frac{1.96^2 \, q}{m^2}
$$

With $q = 5\%$ and $m = 1$ point, that is $3.84 \times 0.05 / 0.0001 \approx 1{,}920$ orders. This only just reaches the margin when the true change is zero, so plan for more. A small group needs a longer comparison, or a person who reads every difference.

**Choose the groups in advance too.** Among 40 groups, one may well look bad by luck. Pick those that matter: large customers, new customers, each country, each way of paying.

## 3. What a difference means

With a model, some outputs will differ even when nothing is wrong. So each difference needs a cause. There are four kinds:

| Kind | Example in our shop | What to do |
|---|---|---|
| Fault in the new system | Orders counted for each login, not each company | Fix it, and compare again |
| Fault in the old system | Night job skips customers who joined after 11 pm | Decide: copy it or fix it (section 7) |
| Wanted change | Six orders in one afternoon now count | Accept it in writing |
| Noise | Two sums rounded in a different order | Find out how large it is, then ignore it |

To measure the noise, compare the old system **with itself**. Send each order through it twice and count the differences. Suppose 40 of 10,000 decisions differ, because some inputs changed in between. Then a new system that differs in 45 is nearly a copy, and one that differs in 300 is not.

Sort the differences by cause, and start with the largest pile. When one cause explains 45 of them, you have one thing to fix.

## 4. The code

`parity` takes one row for each decision, and does this once for "all" and once for the row's group. The truth can stay empty where the systems agree:

```python
c["n"] += 1
if row["old"] == row["new"]:
    continue
if row["truth"] is None:
    raise ValueError("a decision that differs has no truth yet: judge it first")
c["differ"] += 1
if row["new"] == row["truth"]:
    c["fixed"] += 1
elif row["old"] == row["truth"]:
    c["broke"] += 1
else:
    c["neither"] += 1
```

The error is on purpose. If unjudged rows were skipped, the hard cases could drop out without anyone noticing.

> Run it yourself: `python parity_lab.py hand`

It repeats the sums from section 2.

### How often would the check notice?

`power` invents groups for which we know the truth: one with no change, one that is 2 points worse and one that is 7 points worse. For each group size, it repeats the whole check 500 times and counts how often the rule lets the group move.

> Run it yourself: `python parity_lab.py power`

Read the columns in this way:

- **7 points worse.** Every move that is allowed here is a disaster. The share should be close to zero at every size.
- **2 points worse.** Also a mistake, but harder to see. Ask at which size you can rely on the check.
- **No change.** Here a blocked move is the mistake. If a small group is nearly always blocked, you have too little data. If even your largest group is blocked, the margin is too strict for your traffic, and this check alone cannot settle the question.

The simulation treats orders as separate. Real ones are not: one company may place 80 of them. Then the true range is wider.

### Running both systems

`side_by_side` in the same file answers each request with the old system, then tries the new one and records both. An error in the new system is written down and goes no further. If the new system is slow, though, the user waits for it. In a live service, put the second call on a queue.

**The tool.** [Scientist](https://github.com/github/scientist) is GitHub's Ruby library for this job. You wrap the old code in a `use` block and the new code in a `try` block. It runs them in random order, always returns the old result, and reports errors, times and differences. Three pieces of advice from its guide apply in any language (checked on 23 December 2026):

- Start with an experiment in which *both* blocks run the old code, to learn how much noise there is.
- Use it only around code that does not change data. Otherwise, an order could be charged twice.
- It does not protect you from a new system that hangs. Start with a low share of requests.

Lesson 10.17 (Shadow: run it, do not use it) and lesson 10.18 (A canary with a stop rule) cover these two steps for a single model. The rest of this lesson is about the whole move.

## 5. The plan document

This is a full plan for the shop. The company and all numbers are invented.

---

**Move order checks from nightly to live scoring**

**Owner:** lead engineer, risk team. **Approved by:** head of operations, who also holds the switch-off date.

**Why.** The nightly mark is up to 24 hours old. The old system costs $50,000 a month in machines, and failed night runs cost another $25,000 a month of work.

**Done means:** the old job is deleted and its bill is zero. "The new system is live" does not count as done.

**Who uses the output today.** Found from 100 days of access logs on the `customer_risk` table, a search through all code, and a question to every team lead. We chose 100 days so that jobs which run once a quarter show up.

| User | What they read | Decision | Owner |
|---|---|---|---|
| Warehouse app | Mark, for each order | Move to the live service | Warehouse team |
| Support screen | Mark, for each customer | Move | Support tools |
| Finance report, once a quarter | Count of held orders | Move to the order log | Finance data |
| Marketing model | Mark, as an input | Stop: train without it | Marketing data |
| Nightly file for a partner | Full table | Keep, written by the new system | Partnerships |
| Unknown script, every Monday | Full table | Find its owner in month 1 | Lead engineer |

**Order of moves.** Private customers in one small country first: few orders, but every step is used. Then other private customers, country by country. Business customers last, because they differ most and one wrong hold costs most.

| Stage | Enter when | Leave when | Stop if |
|---|---|---|---|
| **1. List the users** (month 1) | Plan approved | Every user has a decision and an owner who agreed | A user cannot move, and keeping them costs more than the saving |
| **2. Side by side** (months 1 to 3) | The new system answers all orders, and nobody sees its answers The group passes the 1-point rule; every pile of 10 or more differences has a written cause every pile of 10 or more differences has a written cause | No group passes by the end of month 3 |
| **3. Small share** (month 4) | Stage 2 passed for this group; the way back was tried twice | Two full weeks at 5% with no alarm | Holds are 1 point above the old system's for 4 hours: switch back without a meeting |
| **4. Full move, by group** (months 4 to 5) | Stage 3 passed for this group | All groups moved, or a group has a written exception | At the end of month 4, the work left is more than 4 months |
| **5. Stop writing the old table** (month 6) | No reads for 14 days, apart from agreed ones | 7 days with no complaint | An unknown user appears: go back to stage 1 for them |
| **6. Delete** (month 6) | Stage 5 passed; a copy is archived | The bill is zero | |

**The way back.** One setting sends a group back to the old system. The old table is still written every night until stage 5, so it is never more than a day old. After stage 5, going back takes about three days.

---

![The six stages of a move, and the point after which there is no quick way back](images/migration-stages.svg)

**The list of users comes first.** A table that anyone can read has readers nobody knows about. Found in month 1, the Monday script is an errand. Found in month 6, it is a broken report.

**The rules came before the results.** In month 3, a tired team with 1.4 points of loss will find reasons why 1.4 is fine. And without a separate "stop if" column, a stage that fails its exit rule simply goes on, month after month.

## 6. What it costs, and when to stop

Five people work on the move, at $20,000 a month each. Running both systems costs $50,000 a month more than running one. That is

$$
5 \times \$20{,}000 + \$50{,}000 = \$150{,}000 \text{ a month}
$$

Six months cost $900,000. When the old system is gone, the shop saves $75,000 a month. So the move has paid for itself after $900{,}000 / 75{,}000 = 12$ months. That clock starts when the old system is *off*. Counted from the first day, it is month 18.

**Now let it be six months late.** Twelve months cost $1.8 million, and paying back takes 24 months. The delay doubled the cost.

As a rule, every month of work needs $150{,}000 / 75{,}000 = 2$ months of savings. When the monthly figures are not constant, use `payback_month` from lesson 11.17.

### The stop point

It is the end of month 4. The team has spent $600,000. Should it go on?

The $600,000 is gone whether you finish or not. This is a **sunk cost**, and it has no place in the decision. Compare what is still to be paid with what you will still get:

- **Two months are left.** They cost $300,000 and bring $75,000 a month. They pay back in 4 months. Go on.
- **Eight months are left.** They cost $1.2 million and pay back in 16 months. That is a real question.

Suppose the company wants its money back within 8 months for work of this kind. Each month left needs 2 months of savings, so the limit is 4 months of remaining work. That is where the stop rule in stage 4 comes from.

Two warnings:

1. **The estimate comes from people who want to finish.** If the last stage took twice its planned time, assume that two planned months may be four.
2. **Stopping is not free.** You may have to move some groups back, or keep the old system healthy for years. Price that too.

### The group that did not pass

Business customers failed in section 2. The shop has two real options:

| | A. Fix, then move | B. Keep the old system for them |
|---|---|---|
| Work now | One more month: $150,000 | None |
| Saving afterwards | $75,000 a month | $45,000 a month, because a smaller old system still costs $30,000 |
| Main risk | The month becomes three | "For now" becomes for ever |

Compare only what differs. In the extra month, A costs $150,000 and also misses the $45,000 that B would already save: $195,000. Afterwards it saves $30,000 a month more than B. So the fix pays back in $195 / 30 = 6.5$ months, inside the limit of 8. The cause is known (count orders for each company), so one month is believable. The choice is A.

A fix of two months would need 13 months, and the choice becomes B, with an end date. So the estimate for the fix is the number to check first.

## 7. Where moves break

**1. The last users never move.** They have reasons: no people, a special contract, or nobody who still knows the code. Decide for each of them. *Help* them, if you can do the work for them in a few days. *Keep* a small adapter, if the need is real, and write down who pays for it. *Switch off* with two warnings and a date, if nobody owns the user. The date only works if someone with enough authority agreed to it at the start.

**2. Copying old bugs.** The old night job skips customers who joined after 11 pm. Must the new system do the same? If you fix it, the systems differ, and other parts may have got used to the old behaviour. If someone depends on the fault, copy it and fix it after the move. Either way, write the decision down with a name and a date.

**3. No way back once data is written in the new form.** Suppose the shop stops writing the old table on the day of the full move. Three weeks later it must go back, and every mark in that table is three weeks old. The switch works, and the decisions are wrong. So keep writing the old form until you are sure, and treat the day you stop as its own stage. Scientist's guide gives the same advice.

**4. Something else changes during the move.** Another team adds a rule to the old system in month 3, and your comparison is worth nothing. Freeze the old system except for urgent repairs. Change one thing at a time in the new one too: move first, then improve.

**5. The new system changes who gets a truth.** A person checks each held order, so we learn whether it was good. A shipped order may tell us only weeks later, if at all. During side-by-side running the *old* system decides which orders are checked. So judge all the differences on purpose, not only those that happened to be checked.

## Exercises

**1. By hand.** On 4,000 orders from new customers, 120 differ: the new system is right in 50, the old one in 64, and neither in 6. Give the net change and its range. May the group move with a margin of 1 point? (Answer: the net is $-14$, or $-0.35$ points. With $b = 64.5$, $c = 50.5$ and $n = 4{,}002$, the range is $-0.35 \pm 0.53$ points, so -0.9 to +0.2. The low end is above -1, so it may move.)

**2. How many orders?** In a group, 2% of decisions differ. Your margin is half a point. How many orders do you need at least? (Answer: $3.84 \times 0.02 / 0.005^2 = 3{,}073$ or so.)

**3. The stop point.** A move costs $80,000 a month and will save $40,000 a month. $500,000 is already spent, and three months are left. In how many months do the *remaining* costs pay back? At which number of remaining months would you stop, if the limit is 10 months? (Answer: $240{,}000 / 40{,}000 = 6$ months, so go on. Each month left needs 2 months of savings, so stop if more than 5 are left.)

**4. Harder.** Change `power` so that orders come in blocks of 20 from one company, and the whole block is fixed, broken or unchanged together. Before you run it, write down what should happen to the "no change" and "2 points worse" columns. (No fixed answer. The formula still thinks that all orders are separate, so its range is too narrow. A group that is worse will slip through more often. The repair is to count companies, not orders.)

## Check yourself

<details>
<summary>Why is it enough to judge only the cases where the two systems differ?</summary>

Where they agree, both are right or both are wrong, so these cases add nothing to the difference. You learn how the systems compare, but not how good either of them is.
</details>

<details>
<summary>The new system is better overall, and one group is clearly worse. What do you do?</summary>

Move the groups that pass. For the group that fails, find the cause, then compare the price of a fix with the price of keeping the old system for them, with an end date.
</details>

<details>
<summary>Why is "stop writing the old table" a stage of its own?</summary>

Up to that day, you can go back at once, because the old data is fresh. Afterwards the old system would decide with old data.
</details>

## Summary

- Compare the two systems decision by decision, and judge only the differences. Do it for each group that matters, because a good average can hide a group that loses.
- A group may move when the low end of its range is above minus the margin. "Cannot tell" means "not yet".
- Each stage needs an entry rule, an exit rule and a stop point, all written before the first result.
- Every month of delay is paid twice: in people, and in a second system. At a stop point, count only the money that is still to be spent.
- The move is done when the old system is deleted.

**Next: [11.21 Learning from other people's failures](21-reading-failures.md).** We read four public failure reports closely, and turn each one into questions that you can ask before your own system fails.

## Further reading

- [GitHub Scientist](https://github.com/github/scientist). Worth reading even if you never write Ruby, above all on noise, writing data and finishing an experiment.
