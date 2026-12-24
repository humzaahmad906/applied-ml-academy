# 3.35 From a Vague Request to a Data Design

The head of buying at Mossgate Plants writes one line: "We need real-time stock."

You could start today: send the sales through a stream and draw a screen. The number on the screen would be wrong, as section 2 shows. So first ask what happens with it.

Once a day, at 14:30, a buyer prepares the order for the growers. The order closes at 15:00. That is all.

By the end you will be able to:

- find the decision behind a request for data, and the age and error that it can live with
- check in half a day whether the source can answer the question at all
- compare four ways to load data with sums, and say when each one wins
- write a data design on one page, with the parts that are hard to change later
- say "not this" or "not yet", with a number

**You need:** the [Intermediate](../intermediate/README.md) level or the same experience. For gaps: grain in lesson [3.18](../intermediate/18-star-schemas.md), history in [3.19](../intermediate/19-history-and-as-of.md), incremental loads in [3.22](../intermediate/22-incremental-loading-and-cdc.md), checks in [3.24](../intermediate/24-data-quality-and-contracts.md). **Time:** about 2 hours.

The code is in [`code/design_lab.py`](../code/design_lab.py). It needs only Python. All amounts and rates in this lesson are examples. A **stream** here is a program that runs all day and handles each event as it comes. Lessons 3.37 and 3.38 build one.

## 1. From the request to the decision

Six questions, and the buyer's answers (lesson [11.1](../../11-system-design/beginner/01-from-request-to-design.md) does this for any system):

| Ask | The buyer says | What it does to the design |
|---|---|---|
| Who decides what with it? | "I decide how many of each plant to order." | one number for each plant |
| When? | "At 14:30, on working days. At 15:00 it is too late." | one moment a day |
| How old or how wrong may it be? | "Growers send trays of 6. If I am off by up to 5, I lose or gain one tray at most." | up to 5 plants of error are fine |
| What do you do today? | "I count the 30 plants that worry me. It takes 40 minutes. The rest I guess." | this is the system to beat |
| What does a mistake cost? | "If stock looks too high, I order too little, and we sell out." | a lost sale, about £5 of margin |
| Who owns the source? | "The shop has a database. Deliveries are in the greenhouse's sheet." | two owners at least |

The third answer is the most valuable. What you hear first is "as fresh as possible". Then ask: *if the number were from 14:00, what would you do differently?* If the answer is "nothing", you have found a limit.

And note that the head of buying sent the request, but the buyer decides. Talk to both.

## 2. Look at the source before you design

Half a day in a copy of the source can save weeks. For each table that you may need, find out:

- How many rows are there, how many arrive a day, and how many values are empty?
- What is the *real* key? Test it. Do not believe the name of the column.
- What is the newest row?
- Are rows changed or deleted? One look cannot show it. Save the keys and values today, look again tomorrow, and compare.
- What does each status mean? Does an unpaid order hold a plant back?
- Who can change the table?

Most of this is one function. Its core:

```python
groups = f"SELECT count(*) AS n FROM {table} WHERE {filled} GROUP BY {names}"
different, repeated = db.execute(
    f"SELECT count(*), coalesce(sum(n > 1), 0) FROM ({groups})").fetchone()
newest = {c: db.execute(f"SELECT max({c}) FROM {table}").fetchone()[0]
          for c in columns if c.endswith(("_on", "_at"))}
```

`names` holds the columns that should be the key, and `filled` says that none of them is NULL. If `repeated` is above 0, your key is not a key.

**By hand on the six orders of the shop.** `order_items` has 8 rows. `order_id` has 6 different values, and 2 of them repeat, 100 and 102. `(order_id, line_no)` has 8, and none repeats. So a row is an order line, not an order.

### What we find here

The shop has tables for customers, products, orders, lines and payments. **It does not store stock.** It must be worked out. For one fern:

$$
\underbrace{40}_{\text{last count}} - \underbrace{25}_{\text{sold}} + \underbrace{10}_{\text{delivered}} - \underbrace{3}_{\text{broken}} = 22
$$

So "stock" is four sources, and each has a delay of its own:

| Part | Where it is | When it is known |
|---|---|---|
| Last count | the greenhouse's sheet | after a count by hand, on Sundays |
| Sold | the shop's database | within seconds |
| Delivered | the greenhouse's sheet | when a delivery is unpacked |
| Broken | a paper list | typed in the evening |

Now go back to the screen. A stream of sales alone says $40 - 25 = 15$. The truth is 22. That is 7 off, more than the buyer can accept, however often it is updated. **Fresh and wrong is worse than old and right, because people trust it.**

One limit remains for every tool: today's broken plants are typed tonight. Until then the number is too high by that many, and **they use up part of the 5** before any load has missed a sale.

## 3. Requirements as numbers

The usual design is a load at night, at 02:00. At 14:30 its number is 12.5 hours old. But the buyer does not feel hours. **Turn age into error.**

Suppose a popular fern sells 4 an hour from 08:00 to 18:00, and nothing at night. Between 02:00 and 14:30 the shop was open for 6.5 hours:

$$
6.5 \times 4 = 26 \text{ sales missed}
$$

Stock looks 26 too high, so the order is 26 too small. The limit was 5.

Add one more load at 14:00. It misses half an hour: $0.5 \times 4 = 2$ sales. That passes. A stream misses about 0, and for one order a day in trays of 6, the difference between 2 and 0 changes next to nothing.

But 2 of the 5 are now used, so at most 3 plants may break on the same day.

The load at 14:00 misses 5 sales when the plant sells $5 / 0.5 = 10$ an hour. This is the **switch point**, if nothing breaks. In the same way, the nightly load is good enough for each plant that sells up to $5 / 6.5 = 0.77$ an hour.

**Age counts from the moment the load *read* the source**, not from its end. And a load that is still running helps nobody: if the 14:00 load takes 45 minutes, the newest number at 14:30 is the one from 02:00, and the age is 12.5 hours again. So a promise needs a time and a share: "ready by 14:15 on 95 of 100 working days". Lesson [3.40](40-when-data-breaks.md) says how to choose the share.

## 4. Four options, side by side

| | Age at 14:30 | Sales missed, at 4 an hour | Must run all day | Who is called | Wins when |
|---|---|---|---|---|---|
| **A. Nightly** | 12.5 h | 26 | nothing | somebody in the morning | the decision is made before the shop opens, or the plant is slow |
| **B. Nightly and 14:00** | 0.5 h | 2 | nothing | somebody at 14:05, with 25 minutes left | there is one known moment of decision |
| **C. Count every 10 minutes, on a read copy** | up to 10 min | up to 0.7 | a scheduler and a read copy | somebody, all day | decisions come all day, and one count is cheap |
| **D. Stream** | seconds | about 0 | the log, the job and its state | somebody, day and night | an action must follow within a minute, or one count is too heavy for the source |

**Every option must win somewhere.** If not, take it out of the table.

Here B wins. C would also pass, but it makes 144 counts a day for a number that is read once. For D, the cost sheet of the [final project](44-final-project.md) assumes 8 hours of a person's time each month, against 3 for the count.

### Two cheaper moves that people forget

**Move the load.** On a sale day the fern sells 24 an hour. The load at 14:00 now misses 12. Change the clock before the design: a load at 14:20 misses $24 / 6 = 4$. The price is that there is no time left for a second try.

**Move the decision.** Ask the grower to accept the order at 08:00. Nothing was sold since 02:00, so the nightly load misses 0.

### When to build nothing

Compare with today too (lesson [11.26](../../11-system-design/advanced/26-build-or-buy.md)). The buyer counts for 40 minutes on 250 days a year. At £20 an hour that is

$$
\tfrac{40}{60} \times 20 \times 250 = 3{,}333 \text{ pounds a year}
$$

Building B takes 10 days at £400, so £4,000. Keeping it alive takes half a day a month, £2,400 a year. On time alone, £933 a year is left, and the project pays back after 4.3 years. **For the time alone, do not build it.**

So the case rests on lost sales. To pay back in one year, the design must save $4{,}000 + 2{,}400 - 3{,}333 = 3{,}067$ pounds of lost sales. At £5 each that is 613 plants a year, or about 2.5 on each buying day. Does the buyer's guess cost us 2.5 sales a day? Nobody knows. Section 7 measures it. If the answer is 1 a day, that is £1,250 a year, and the project pays back after $4{,}000 / (933 + 1{,}250) = 1.8$ years. With a rule of one year, the reply is one line: "Your count is good enough. Keep it." So agree on the rule before you measure.

### What would change my mind

- The buyer orders several times a day: C.
- A plant sells more than 10 an hour, on more than a few days a year: load later, then C.
- More than 3 plants often break before 14:30: together with the 2 missed sales that is over the limit, and no load helps. Put a tablet next to the bin.
- A program acts on the number within a minute, with nobody looking: D. But the web shop's "is the last fern still there?" is not such a case. That belongs in the transaction that sells it (lesson [3.36](36-copies-and-choosing-a-database.md)).

## 5. The one-page design

Lesson 11.1 gives eight parts for any system: request, questions and answers, load, sums, options, choice, failure plan, and what would change the decision. Data needs eight more, because it stays after the program has gone:

1. **Grain.** One sentence for each table: "one row is ..."
2. **Source to target.** For each column: from where, by which rule.
3. **Keys and history.** What makes a row unique. Is an old value overwritten or kept?
4. **Late, corrected and deleted rows.** What happens to each of the three.
5. **Checks, and who is told.** And what the reader does in the meantime.
6. **First load and backfill.** How far back, and from what.
7. **Private fields.** Which ones, why, and for how long.
8. **Switch-off.** What tells us to stop, and what must be removed.

The final project uses this form. Here it is for our request.

---

**Stock at 14:00. Design, version 1.** Decided by: head of buying. Reader: the buyer. Owner: data team.

**Request and decision.** "Real-time stock." At 14:30 on working days the buyer decides how many of each plant to order. An error of up to 5 plants is accepted. Out of scope: stock on the web shop, forecasts.

**Choice.** One table in the reporting database, on one machine. One more load at 14:00, ready by 14:15 on 95 of 100 working days. Rejected: nightly (misses 26 sales), a count every 10 minutes and a stream (not needed for one decision a day).

**Grain.** `stock_daily`: one row is one plant on one working day, as known at 14:00.

**Source to target.**

| Column | From | Rule |
|---|---|---|
| `counted`, `counted_at` | greenhouse sheet | newest count, without plants that are sold but not yet sent |
| `sold` | `order_items`, `orders` | sum of `qty` since `counted_at`, without cancelled orders |
| `delivered` | greenhouse sheet | accepted plants since the count, not ordered ones |
| `broken` | evening list | sum since the count, up to yesterday |
| `stock` | the four above | counted - sold + delivered - broken |

**Keys and history.** Key: plant and day. A second run replaces the day. Older days stay as the buyer saw them.

**Late, corrected, deleted.** Each day adds up again from the last count, so a late or corrected row is in tomorrow's number. An order cancelled later goes back into stock. A source row that disappears raises an alarm.

**Checks.** Stock is not below 0. `sold` equals the shop's own sum. Both lists were filled in on the last working day. The count is at most 8 days old. If one fails, the page says "use your own list", and the data team is told at once.

**First load.** Begins with one full count. No backfill: older broken lists were thrown away.

**Private fields.** None. No customer number is copied. Rows are kept for 13 months, to compare with last year.

**Switch-off.** If nobody opens the page for 30 days, we ask, stop the job, and delete one table and one page.

**Look again if** the buyer orders more than once a day, or a plant sells more than 10 an hour.

---

Note two things. **The four parts are stored, not only the result.** When the buyer says "22 cannot be right", you can see which part is wrong.

**"As known at 14:00" is a choice.** Tomorrow we learn that 3 plants broke today. We do not repair today's row, because it shows what the buyer had in front of them. That is the "known then" of lesson 3.19. The true stock at the end of a month, for finance, is another table.

## 6. Doors that do not open again

Some choices can be undone and some cannot (lesson 11.1). In data, these are the hard ones:

| Hard to change later | Why |
|---|---|
| **The grain** | from one row per plant and day you can never get back to hours |
| **A key that others have stored** | their tables, files and notes point at it |
| **History that you did not keep** | yesterday's price is gone, and no money buys it back |
| **An identifier that you handed out** | reuse a number, and two plants share a past |
| **A meaning that you published** | if `stock` first includes reserved plants and later does not, every old chart lies |

The tool, the schedule and the format of an inner table are easy to change. Meetings tend to go to these. **Spend the time on the table above.**

To make a hard one easier:

- **Keep the raw rows** as they arrived. Then you can build again with a better rule or a finer grain.
- **Give things your own key**, and store the source's key next to it.
- **Let people read a view**, not the table. You can change what is behind it.
- **Start to keep history today**, before the project is approved. It is the only part that cannot begin later.

## 7. A thin first version

Build one slice that goes the whole way:

- indoor plants only, about half of the buyer's orders
- one table, one load at 14:00, a plain page
- 10 buying days. The buyer still orders from their own list.
- each day somebody counts 20 plants by hand at 14:30. That gives 200 comparisons with the truth.

**Write down before the start what ends the project.** Afterwards every result looks like a success.

| Question | Stop, unless |
|---|---|
| Is the number right? | at most 5 plants off in at least 190 of 200 comparisons |
| Is it there in time? | ready by 14:15 on at least 9 of 10 days |
| Does it earn anything? | it would have prevented at least 13 lost sales |

The 13 comes from section 4: 2.45 a day for all plants, so 1.23 for half of them, and 12.3 in ten days.

If the first line fails, look at the four parts before you blame the load. **A project that ends after two weeks for a good reason has done its job.** Ten days show whether the design is badly wrong. They will not show you December.

## 8. Three objections that always come

**"A stream is more modern."** It moves the error from 2 plants to 0, and the buyer rounds to 6. Somebody must keep it alive day and night for that. We take it when an action has to follow within a minute.

**"Let us load all the tables while we are there."** Each table needs an owner, checks and an answer to "who may see this?". Say that is half an hour a month. Forty tables are then 20 hours a month, for tables without a question. One exception: if a source *overwrites* values that we will clearly need, copy those columns daily from now on.

**"Can we not just query the shop's database?"** For sales, yes, on a read copy, and for one question on one day that is the right answer. But the database knows one of the four parts. It would say 15 where the truth is 22.

Record the decision with its reason and its "look again if" (lesson [11.25](../../11-system-design/advanced/25-decisions.md)).

## 9. The lab

> Run it yourself: `python code/design_lab.py`

**Part 1, the source.** `source_facts` looks at four tables of the dirty shop. Ask each time: *what would have broken if I had not looked?*

- If a key repeats, what would a join to it do to your sums?
- Compare the newest `ordered_on` with the newest `ordered_at`. What would a load with `WHERE ordered_on > :mark` do? Think of how text is sorted.
- Which table has no time column at all? How would you notice that one of its rows has changed?
- The shop has a table `customer_changes` with moves in 2026. Look at the newest `updated_at` of the customers. Does the column do what its name says?

**Part 2, the options.** The worst age and the worst number of missed sales, for three sales profiles (steady, morning peak, sale day) and two kinds of decision (once at 14:30, or every 15 minutes). The buyer accepts 5. Write down your six choices before you add `--answer`. It names the first option, from cheap to dear, that stays within the limit.

If the answer changes between two profiles, the design depends on a forecast of sales. If it changes with the *decision*, the first meeting mattered more than the tool. Then change `ACCEPTED` or the sales until the stream wins, and say which business would look like that.

## 10. Where it breaks

**The person who asks is not the person who decides.** You get a signature and no users.

**Requirements without numbers.** "Fast" and "always right" cannot fail, so they cannot pass either.

**No way out.** The job runs for years for a page that nobody opens. Lesson [3.39](39-cost-and-speed-at-scale.md) finds such jobs on the bill.

## Exercises

**1. By hand.** Loads run at 02:00 and 11:00. The decision is at 14:30, with 4 sales an hour. What are the age and the missed sales? The buyer accepts 5. At how many sales an hour would this have been enough? (Answer: 3.5 hours and 14. Up to $5 / 3.5 = 1.4$ an hour.)

**2. Four parts of the form.** Write grain, key, late rows and switch-off for "a table of returns". (One good answer: one row is one returned order line. Key: order, line and a return number, because a line of three plants can come back in two parcels. Returns arrive for weeks, so the sale keeps its day and the return has its own. Stop when finance no longer reads it.)

**3. A closing door.** The source overwrites the price of a product. Which door is closing, and what do you do today? (Answer: the history of prices. Start a daily copy of product and price now, or a history table as in 3.19, even before the project is approved.)

**4. Say no.** Marketing wants "all customer data in one table, just in case". What do you answer? (Answer: not yet. There is no decision, and private data without a purpose is a risk that somebody must own. Ask for the first question they want to answer.)

**5. Harder.** The buyer now orders every 15 minutes from a wholesaler with an API. Which option wins, and which source is now the weakest? (Answer: a count every few minutes, or a stream if one count is too heavy for the read copy. The weakest is now the list of broken plants, typed in the evening. At 17:45 it can be a whole day behind.)

## Check yourself

<details>
<summary>"The number must be as fresh as possible." What do you ask next?</summary>

What would you do differently with a number that is 30 minutes older? If nothing changes, you have the limit.
</details>

<details>
<summary>The 14:00 load needs 40 minutes. How old is the number at 14:30?</summary>

12.5 hours. The load has not finished, so the newest number is from 02:00.
</details>

<details>
<summary>Why does the design store the four parts and not only the stock?</summary>

Because a wrong total can then be traced to one source, and the rule can be changed later without losing the history.
</details>

## Summary

- Find the decision, its moment and the error it can accept. Turn hours of age into units of error.
- Look at the source first. The number you were asked to speed up may not exist.
- Each option needs a case in which it wins. Moving the load or the decision is often cheaper than a new system.
- Compare with today. If the sum does not work, build nothing and say what would change that.
- Spend the time on grain, keys, history and meaning. Test a thin slice, with the result that stops it written down first.

**Next: [3.36 Copies of Data, and Which Database to Choose](36-copies-and-choosing-a-database.md).** The design named one database on one machine. Next we look at what can go wrong as soon as there are two copies, and how to choose the database in the first place.

## Further reading

- Malte Ubl, [Design Docs at Google](https://www.industrialempathy.com/posts/design-docs-at-google/). Good on goals that you leave out on purpose, on alternatives, and on when *not* to write a document (read on 24 December 2026).
- Kimball Group, [Four-Step Dimensional Design Process](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/four-4-step-design-process/). A business process first, then the grain, and only then the columns (read on 24 December 2026).
