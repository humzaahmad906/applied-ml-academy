# 3.43 Standards, Reviews and Self-Service

A reviewer writes "please test that the key is unique". It is the ninth time this year. Each time the change goes back and forth, and costs the two people together 30 minutes: $9 \times 30 = 270$ minutes, 4.5 hours.

A program that looks for the test takes 3 hours to write. It would have paid for itself after six comments. (The numbers are an example.)

The nine comments were right. But in one of the nine changes a join repeated rows, and nobody saw it, because they were looking for the missing test.

By the end you will be able to:

- decide which rules a program, a template or a person should keep, and which rule to drop
- review a data change with eight questions, and write comments that contain a number
- let other teams build tables without waiting for you, and say what stays central
- replace a pipeline that nobody understands, or decide to leave it alone

**You need:** lessons [3.20](../intermediate/20-sql-models-and-tests.md), [3.24](../intermediate/24-data-quality-and-contracts.md) and [3.33](../intermediate/33-shipping-a-pipeline.md), and pull requests from [1.17](../../01-python-software-engineering/beginner/17-github-and-pull-requests.md). **Time:** about 2 hours.

The code is in [`code/standards_lab.py`](../code/standards_lab.py). It needs only Python, 3.11 or newer.

## 1. Ten rules at most

A standard takes away decisions that do not matter, so that there is time for those that do. Capital letters in SQL do not matter. Whether each table says what one row is matters every day.

Keep ten rules or fewer, because people follow what they can remember. Each rule needs four answers:

| | Rule: every model names its grain and tests its key |
|---|---|
| **Why?** | A join on a key that repeats turned £116 into £170 ([3.3](../beginner/03-joins.md)) |
| **How is it checked?** | A program reads the first lines of the file |
| **How do I get out?** | One line in the file, with a reason and an end date |
| **When do we drop it?** | When a year of reviews and incidents shows no case |

If you cannot fill in the first row with something that happened, you have an opinion. Leave it out.

The way out matters as much as the rule. Without one, people go around the rule and you do not hear of it. With one, you can count. If five models need the same exception, the rule is wrong.

```sql
-- exception: no_star until 2026-03-01 because the columns are named above
```

After 1 March the checker complains again.

### Bringing a rule into an old project

Your new rule is broken in 300 old files. At 10 minutes each, that is 50 hours for files that work. So do not make the whole project red on the first day. Check only the files that a pull request touches. The files that change often become clean first. Fix an old file at once only if the broken rule can hurt, for example if it shows an address.

## 2. A program, a template or a person

A rule can live in three places:

- **A template** gives the right thing before anybody makes a mistake. It costs the author nothing.
- **A program** finds the mistake in seconds and is never on holiday. Lesson [1.22](../../01-python-software-engineering/intermediate/22-automatic-checks.md) builds one.
- **A person** understands what the numbers mean.

So whatever a program can check, a person should not. Here is the core of ours:

```python
def check_model(text, today=TODAY):
    facts = header(text)                          # the lines such as "-- owner: data"
    sql = re.sub(r"--.*", "", text)
    broken = [name for name, (_, kept) in RULES.items() if not kept(facts, sql)]
    ...                                           # then the exceptions that are still valid
    return broken
```

It has six rules: an owner, a grain, a tested key, no `select *`, no reading of the clock, no production name written into the SQL. It looks at text and does not know SQL. It sees that a test is *named*, not that it runs. The runner of lesson 3.20 does that.

### When is a check worth building?

$$
\text{hours won} = \frac{\text{comments} \times \text{minutes each}}{60} - \text{hours to build} - \text{hours lost to false alarms}
$$

The last part is often forgotten. Suppose 200 changes a year go through the check, it is wrong about 5% of them, and each false alarm costs 15 minutes. That is $10 \times 15 = 150$ minutes, or 2.5 hours. For our nine comments, $4.5 - 3 - 2.5 = -1$. The check loses an hour in the first year. In each later year it wins $4.5 - 2.5 = 2$, so it pays after a year and a half. Without false alarms it wins 1.5 hours in the first year and 4.5 in each later one.

**What would change my mind:** the damage. A rule that protects private data is worth building even if the sum is negative, because one miss can cost more than all the comments.

Do this for your own team: sort the review comments of the last months by topic, and add the minutes.

> Run it yourself: `python code/standards_lab.py comments`

These are made-up reviews. Compare the topic with the most comments and the topic with the most hours. Then decide for each: template, program, person, or not worth a comment at all.

### The lab: what can the checker see?

Twelve small models. Ten have one planted fault, two are clean. Open `MODELS` in the script, cover the word at the end of each entry, and **write down for each model whether a program that reads only text can find the fault.**

> Run it yourself: `python code/standards_lab.py check`

How to read it:

- **Found:** no person should ever write a comment about these again.
- **Missed:** say for each what you would have to *know* to see it. That one order can have two payments. That guests exist. These are the work of a person.
- **The false alarm:** read the model. Is it the model or the rule that should change? You can write an exception, or teach the checker that `select *` from a step in the same file is harmless. Do the sum above first.
- **We chose the faults,** so the share found says nothing about your project.

Some missed ones can be caught when data flows: the total compared with the source (3.20) sees the repeated order.

## 3. Eight questions for a data change

Lesson 1.17 shows how to review code. In a data change, the code can be tidy and the table wrong. So ask eight more questions:

1. **What is one row,** before the change and after it?
2. **Can a join repeat rows?** Which key is unique, and on which side?
3. **Where do NULL and guests go?**
4. **What happens with late rows?** ([3.22](../intermediate/22-incremental-loading-and-cdc.md))
5. **Can it run twice,** and can it run again for an old day? ([3.23](../intermediate/23-orchestration-and-backfills.md))
6. **What does it read, and what does that cost?** ([3.39](39-cost-and-speed-at-scale.md))
7. **Who reads this table,** and do they know? ([3.41](41-ownership-lineage-privacy.md))
8. **How do we go back?** ([3.33](../intermediate/33-shipping-a-pipeline.md))

Answer them with one real order in your hand. Code that an agent wrote goes through the same eight. Its tidy names say nothing about guests ([8.16](../../08-ai-agents-security/intermediate/16-working-with-a-coding-agent.md)).

## 4. One review from start to end

Here is a pull request for `daily_sales`. The model reads `order_totals` from lesson 3.20 (one row for each order, with its value) and takes the city from `customers`.

> **daily_sales: show what we received**<br>
> Finance wants to see the money received next to the sales. Also: a clearer name for the sales column, only the last 30 days because the page is slow, and a small tidy-up of the join. All tests are green.

```diff
 -- grain: one day and city
 -- key: ordered_on, city
 select o.ordered_on,
-       coalesce(c.city, 'no city') as city,
+       c.city,
        count(*) as orders,
-       sum(o.total_pence) as revenue_pence
+       sum(o.total_pence) as sales_pence,
+       SUM(p.amount_pence) as received_pence
 from order_totals o
-left join customers c on c.customer_id = o.customer_id
+join customers c on c.customer_id = o.customer_id
+join payments p on p.order_id = o.order_id
 where o.status = 'paid'
+  and o.ordered_on >= date('now', '-30 days')
 group by 1, 2
```

**Stop here. Take ten minutes and write your own comments.** You need the six orders of the shop: 100 (Ada, London, 5 January, 2900, paid in two parts of 2000 and 900), 101 (Ada, 7 January, 800), 102 (Ben, Leeds, 7 January, 2500), 103 (cancelled), 104 (Ada, 12 January, 3000) and 105 (a guest, 12 January, 2400). There are four faults and one matter of taste.

### Going through the questions

**One row?** Still one day and city. But look at what is *joined*. `order_totals` has one row for each order, and `payments` one for each payment.

**Can a join repeat rows?** Yes. Order 100 has two payments, so it comes twice.

| 5 January, London | Before | After |
|---|---|---|
| orders | 1 | 2 |
| sales | 2900 | 5800 |
| received | | 2900 |

The new column is right here, and the old ones have become wrong.

**Guests?** Order 105 has no customer. The inner join drops it, and 2400 is gone.

Now the total. It was 11600. The change adds 2900 and loses 2400, so it is $11600 + 2900 - 2400 = 12100$. **Two large faults look like one small one,** a difference of 4%.

**Can it run again for an old day?** The model asks the clock. Run 5 January again on 1 March, and it returns no rows for that day, because 30 days before 1 March is 30 January. A load that replaces single days would then empty the 5th. And if the table is built whole each night, the 5th drops out on 5 February, and every sum over the year begins to shrink.

**Who reads it?** The finance page selects `revenue_pence`. Tonight it fails.

**Late rows, cost, going back:** nothing new here.

### The comments

> **Must change.** Order 100 has two payments, so it counts twice here: 5 January shows 2 orders and 5800 in place of 1 and 2900. Could we add up the payments per order first, and then join?

> **Must change.** Order 105 is a guest and has no row in `customers`. With the inner join its 2400 disappear from 12 January. Please keep `left join` and `'no city'`. Shall we add a guest to the test data, since the tests were green?

> **Must change.** With `date('now')` the result depends on the day of the run. If we repair 5 January in March, we get an empty day. Is it the page that is slow, or the table? If it is the page, the filter for 30 days belongs there.

> **Must change.** `finance_page` reads `revenue_pence` and would fail tonight. The new name is better. Can we do it in a pull request of its own: add the new column, move the page, remove the old one (3.33)?

> **Nit:** `SUM` here and `sum` above. No need to change it, a formatter should decide this.

And one more, because it is true: *"Received next to sales is useful. It will show us orders that were paid only in part."*

Each of the four says **what happens**, with a case that the author can check in a minute. Then it **proposes something, or asks**. None says "you".

Each comment begins with how serious it is. Google's guide [recommends this](https://google.github.io/eng-practices/review/reviewer/comments.html), because without a label authors "may interpret all comments as mandatory" (read on 24 December 2026).

**What does our checker say?** It sees one of the four, the clock. That leaves three for you.

The part of the change that remains is small:

```sql
with received as (
    select order_id, sum(amount_pence) as received_pence
    from payments group by order_id
)
...
left join customers c on c.customer_id = o.customer_id
left join received r on r.order_id = o.order_id
```

The second `left join` matters too: a paid order whose payment row comes late would disappear with an inner join.

> Run it yourself: `python code/standards_lab.py review`

Check your own numbers against the second table. In the third, every old column must be as it was, and the new one must add up to 11600.

### Talk, when writing does not help

After two rounds of comments on the same line, call the person, and then write down in the pull request what you agreed. If you still disagree, the owner of the table decides. Lesson [11.31](../../11-system-design/advanced/31-influence.md) is about harder cases, and [11.25](../../11-system-design/advanced/25-decisions.md) about recording what was decided.

## 5. Small changes

This pull request had four ideas in 6 new lines. Google's [guide](https://google.github.io/eng-practices/review/developer/small-cls.html) calls 100 lines usually a reasonable size and 1,000 usually too large (read on 24 December 2026). For data, lines are the wrong measure. **One idea, and one group of readers who notice.**

Here that makes three changes:

1. `received_pence` as a new column. Nobody has to do anything.
2. The new name, in the steps of 3.33: add, move, remove. Finance has to act.
3. Thirty days on the page. Only the page changes.

The first can be live today, without waiting for the other two.

## 6. Let others build

A review helps with one table. Now marketing wants a new one each week, and all of them wait for you.

A **template** starts a new model with the parts that every model needs:

> Run it yourself: `python code/standards_lab.py new weekly_sales marketing "one week and city" "week, city"`

You get a file with owner, grain, key and its two tests. It passes the checker from the first minute, and the catalog page of lesson 3.41 can be built from the same lines. It does not run until the author names a real source. That is on purpose: a template that runs empty is left as it is.

So others can build without a ticket. What stays central? Ask for each thing what breaks *for other people* if a team does it differently:

| Stays central | Why | Left to the team |
|---|---|---|
| shared definitions: customer, order, paid | two teams would show two revenues | tables that only they read |
| private data and its labels | one team's leak is everybody's | which charts they build |
| a limit on cost for each team | one query can use up the month | how they write their SQL |

Lesson [11.28](../../11-system-design/advanced/28-platforms.md) works out when such a platform pays.

### Measure one thing

How many days pass from an idea to a table that people trust? Take five recent tables and split the days. An example:

| Part | Days |
|---|---|
| waiting for an answer: "what counts as active?" | 4.5 |
| writing the model | 1.5 |
| waiting for a review | 6 |
| **Together** | **12** |

If a better template halves the writing, you save 0.75 of 12 days, about 6%. If a second team may review, and the wait falls from 6 days to 2, you save a third. So measure before you build a tool. Here the tool improves the smallest part.

**What would change my mind about self-service:** if nobody in the other team can write SQL, a template gives them a file they cannot fill in. Then build the table with them.

## 7. The pipeline that nobody understands

It is 1,400 lines long, its author has left, and finance needs it each morning. (An example.) In a survey of 1,101 data professionals, 25.4% named old systems and technical debt as their biggest bottleneck, more than any other answer ([2026 report](https://joereis.github.io/practical_data_data_eng_survey/), read on 24 December 2026). They were reached through one community and LinkedIn, so this is no picture of the whole profession.

### First: must it change?

Do the sum. An example: a new version costs 40 days. The old one fails three times a year, one day each. Four changes a year take three days each and would take one, so you lose $4 \times 2 = 8$ days. Together 11 days a year, and $40 / 11 = 3.6$ years until it pays.

I would leave it alone, and spend two days on checks around it. **What would change my mind:** ten planned changes a year, not four. Then the loss is $3 + 10 \times 2 = 23$ days, and it pays in under two years. Or a hard end: its Python version gets no more security fixes, or the last person who can repair it leaves.

### If it must change

1. **Write down what it promises, not what it does.** Which tables, which grain, by when, for whom. The readers tell you which of the 1,400 lines still count.
2. **Put checks around the old one.** Compare its total with the source each day.
3. **Build the new one beside it,** one table at a time.
4. **Run both, and explain every difference** by row, with the function of 3.33. Suppose the old one says 9200 for 5 to 12 January and the new one 11600. The difference is 2400, order 105, the guest. The old one lost guests.
5. **Decide each reason with the owner of the number.** Being right is not enough. Finance has reported without guests for years, and must know from which day the number jumps.
6. **Move the readers one by one,** with a date for each.
7. **Switch the old one off on a day that was announced,** and keep its code and last output. Two pipelines "for safety" are two truths and two bills.

Lesson [11.22](../../11-system-design/intermediate/22-migrations.md) does this for a live system, with the sums for how long to compare.

## 8. Teaching without a course

**Take somebody along to a real fault.** One hour together on last night's broken table shows how you search: which count first, which step next.

**Let the other person decide first.** In a review with a new colleague, ask "What is one row after this join?" and wait. If you name the fault, they repair this one. If they find it, they will look for the next one.

**Write it down at the second time.** The first question gets an answer in the chat. The second time, write the answer where the next person will look, and send the link.

**Give away the approval.** If you approve everything, the work stops when you are on holiday. For each area, name two people. Read their first five *reviews*, and then stop.

## 9. Where it breaks

**Forty rules.** Nobody knows them, and people learn to ignore the red line. Drop those that found nothing in a year.

**The reviewer who rewrites.** The change is right, and the reviewer wants it in their own style. If it is right and clear, approve it.

**The approval in one minute.** "Looks good" for 600 lines. An honest sentence is better: "I checked the joins and the readers, not the dates."

**The template that is never updated.** Forty models come from last year's version, and the rule has changed since. So the rule lives in the checker, and the template only helps you to pass it.

**Green as an argument.** "All tests are green" stood under a change with four faults. Green means that the mistakes you thought of are absent.

## Exercises

**1. By hand.** A comment came 14 times in a year and cost 20 minutes each time. A check takes 6 hours to build. Is it worth it this year? (Answer: $14 \times 20 = 280$ minutes, or 4.7 hours. Not in the first year. If a change to the template takes 20 minutes and avoids most of the comments, do that.)

**2. Program or person?** (a) The key is tested. (b) The grain is the right one. (c) There is no `select *`. (d) The name is clear. (Answer: a program can check the first and the third. It can see that a grain is written down, but not that it is true.)

**3. A better comment.** Rewrite: "This is wrong, use a CTE." (One answer: "Order 100 has two payments, so it counts twice here, 5800 in place of 2900. Could we add up the payments per order first?")

**4. A request.** A team wants to skip the owner rule for a test table. What do you say? (Answer: yes, with an end date after which the table is deleted. If they still use it then, it is no longer a test and needs an owner.)

**5. Harder.** The old and the new pipeline have differed by 0.3% for ten days. The new one is right. Do you switch? (Answer: only when you can explain the 0.3% row by row. It may be two large faults that nearly cancel, as in our review. And only when the readers know that their numbers will move, by how much and from which day.)

## Check yourself

<details>
<summary>Why should a person not check what a program can check?</summary>

Attention is limited, and only a person sees that guests are missing or that a join repeats an order.
</details>

<details>
<summary>What does a good review comment contain?</summary>

What happens, with a real case and a number, then a proposal or a question, and a word on whether it must change.
</details>

<details>
<summary>The total of the new version is 4% higher. Is that a small fault?</summary>

You cannot know from the total. Here it was +2900 and -2400. Compare row by row.
</details>

<details>
<summary>When do you leave an old pipeline alone?</summary>

When it is stable, few changes are asked for, and the new one would need years to pay back. Put checks around it and write down its promise.
</details>

## Summary

- At most ten rules, each with a reason that happened, a check, a way out and an end.
- What a program can check, a person should not. Count hours, not comments, and include the false alarms.
- Review a data change with a real order in your hand: rows, joins, guests, late rows, second run, cost, readers, way back.
- A good comment says what happens, with a number, and proposes something.
- Let others build with a template, keep shared definitions, private data and cost limits central, and measure the days until a table is trusted.
- Before you replace an old pipeline, work out whether it pays. Then explain every difference.

**Next: [3.44 Final Project: One Business, Two Speeds](44-final-project.md).** You write a design and defend it, build the daily warehouse and the live board from the same scans, and then something breaks that no check was written for.

## Further reading

- Google, [What to look for in a code review](https://google.github.io/eng-practices/review/reviewer/looking-for.html) and [How to write code review comments](https://google.github.io/eng-practices/review/reviewer/comments.html).
- Google, [Small CLs](https://google.github.io/eng-practices/review/developer/small-cls.html). Why small changes are reviewed faster and better, and how to split a large one.
- [The 2026 State of Data Engineering Survey](https://joereis.github.io/practical_data_data_eng_survey/). Read how the answers were collected before you quote a number.
