# 3.34 Project 3: A Daily Pipeline That Survives Failure

Every night the plant shop sends an export of the day. For three days, all goes well. On the fourth night, nothing arrives. On the sixth, the same export arrives twice. On the ninth, somebody has renamed a column, and on the eleventh, all prices are in pounds. And one night your own program is killed halfway through a write.

A script that assumes good nights gives wrong numbers in the morning, and nobody is told. In this project you build a pipeline that stops the bad days, publishes the good ones, and repairs itself when you run it again.

By the end you will be able to:

- join history, incremental loads, task graphs, checks and a table format into one pipeline
- find every day that a late row can change
- test a pipeline by stopping it at every step
- decide when a full rebuild every night is the better design
- ship a change to a pipeline that others read

**You need:** lessons [3.19](19-history-and-as-of.md), [3.22](22-incremental-loading-and-cdc.md), [3.23](23-orchestration-and-backfills.md), [3.24](24-data-quality-and-contracts.md), [3.31](31-table-formats.md) and [3.33](33-shipping-a-pipeline.md). **Time:** about two days.

The code is in [`code/project_pipeline/`](../code/project_pipeline/). `feeds.py` plays the sender, `pipeline.py` is the product, and `check.py` is the test. This lesson gives no results: you fill in the form in section 8. The code needs macOS or Linux, because of a file lock in lesson 3.31.

## 1. The task

**In:** a folder for each day from 2 to 15 March 2026, with `orders.csv`, `order_items.csv` and `customer_changes.csv`. An order can arrive some days late. An order that is cancelled later is sent a second time, with a newer `updated_at`.

**Out:** paid revenue for each day and city, with the city where the customer lived **on the day of the order**. Next to it, a list that says which days are complete.

The planted trouble:

| Day | What happens | What should happen |
|---|---|---|
| 4 | no export | the day waits, the other days go on |
| 6 | sent twice | counted once |
| 8 | one item with quantity 0 | that whole order is held, the rest loads |
| 9 | `unit_price_pence` is now called `price_pence` | the day waits until a person has asked the sender |
| 11 | prices in pounds | the day waits until a correct export comes |
| many | late orders, cancellations, customers who move | the right **old** days change |

## 2. The pass marks, fixed now

| Part | Mark |
|---|---|
| Bad batches | nothing from days 4, 9 and 11 is in the report before the repair |
| Again | running all days a second time changes nothing |
| Crash | stopped at any step and run again, all tables are the same as without the stop |
| Backfill | running days 3 to 5 again changes another day only if late data explains it |
| Truth | after all repairs, each day and city is right to the penny |
| Rebuild | a rebuild from the first day gives the same tables |

The truth comes from `expected` in `feeds.py`. It works out the report with plain dictionaries and shares no code with the pipeline. If it called `build_history` too, a mistake there would be on both sides, and the test would pass.

## 3. The design

Seven tasks run for each day:

| Task | Needs | Writes | Why a second run is safe |
|---|---|---|---|
| `land` | nothing | `raw/<day>/<delivery>/` | a raw folder is never changed; if it is there, skip it |
| `check` | `land` | `checked/<day>.json`, `held/<day>.json` | each file is replaced as a whole |
| `load_orders` | `check` | `orders`, `order_items` | `upsert_newer` |
| `load_changes` | `check` | `customer_changes` | `upsert_newer` |
| `history` | `load_changes` | `dim_customer` | rebuilt in one transaction |
| `facts` | `load_orders`, `history` | `fct_order_items` | whole days replaced in one transaction |
| `report` | `facts` | `report/` | whole days replaced in one snapshot |

The fact table has one row for each order line. It points to `dim_customer`, which holds one row per customer and city with the dates from and to, as in lesson 3.19.

Read the last column again. Every task has **one** reason why a second run does no harm. If you cannot write that reason for a task, the task is not finished.

`run_dag` keeps marks of finished tasks, so why must each task also be safe to repeat? Because a program can stop after the write and before the mark. The mark then says "not done" about work that is done. Marks only save time.

## 4. Build it

### Step 1: keep what arrived

`land` copies the last delivery into `raw/`, first under a temporary name, then with one rename. From here on, nothing reads the inbox.

Keep the raw files, even bad ones. When you find a bug in `check` next month, you can run it again on what really arrived.

Day 6 arrives twice, and we use the last delivery only. This is an agreement with the sender: **a delivery is always the full export of the day.** If a second delivery could be "the rest", our rule would lose the first half.

### Step 2: stop the batch, or hold the order

`check` makes two kinds of decision.

**Stop the whole batch** if the fault is about all rows. The column names must match the contract. And the median ratio of price to catalogue price must lie between 0.5 and 2. For a day in pence, the ratio is close to 1. For the same day in pounds, it is close to $1/100 = 0.01$. The median looks at the middle row, so one strange price cannot stop a day.

**Hold one order** if the fault is about one row. `split_rows` finds the item with quantity 0. We hold the complete order, as in [Project 1](../beginner/12-project-sales-report.md), because an order without one of its lines has a wrong total.

The renamed column is tempting. A program could guess that `price_pence` means `unit_price_pence`. But it could also be the price of the whole line, for all units together. So the day waits, a person asks the sender, and the answer goes into the code as an alias:

```python
AGREED = {"price_pence": "unit_price_pence"}
```

### Step 3: write only what is newer

Suppose an order is sent on day 4 as `paid` and on day 6 as `cancelled`. Day 4 is missing at first, and arrives after day 14. So the pipeline sees the two versions in the wrong order: first `cancelled`, then `paid`.

A plain "replace if the key exists" would bring the cancelled order back to life. `upsert_newer` compares `updated_at` and leaves the newer version alone. Then it makes no difference in which order the days are loaded, and that is what makes a backfill possible.

### Step 4: which days did this batch change?

This is the heart of the project. The task for one **export day** can change several **order days**.

Take the small shop. Before the export of 12 January, the 7th shows 800, because only order 101 has arrived. The export of the 12th brings orders 104 (3000) and 105 (2400), and also order 102 (2500) from the 7th, five days late.

| Order day | Before | After |
|---|---|---|
| 7 January | 800 | $800 + 2500 = 3300$ |
| 12 January | 0 | $3000 + 2400 = 5400$ |

A pipeline that rebuilds only "today" leaves the 7th at 800 for ever. The function `affected` therefore collects all order days in the batch: here the 7th and the 12th.

**A customer who moves changes days as well.** Ada moves to Leeds on 10 January, and this news is in an export that arrives after the 12th was finished. Order 104 must go from London to Leeds, so the 12th must be built again. For each change, `affected` adds the days on or after the move on which that customer ordered.

```python
days = {order["ordered_on"] for order in batch["orders"]}
for change in batch["customer_changes"]:
    days |= {d for d, in self.db.execute(
        "SELECT DISTINCT ordered_on FROM orders WHERE customer_id = ? AND ordered_on >= ?",
        (change["customer_id"], change["changed_on"]))}
```

### Step 5: the bug that only a crash shows

It looks smarter to use the rows that the upsert really changed. Follow it through a crash:

1. `load_orders` writes orders 102, 104 and 105. Three rows changed.
2. The program is killed before `facts`.
3. You run it again. `load_orders` finds that all three rows are there. **Zero rows changed.**
4. `facts` asks which days changed. None. It does nothing, and is marked as done.

The 7th stays at 800, the 12th is empty, and every task is green. On a night without a crash this version is right, so an ordinary test will not find it.

The rule: **a task must work out what to do from its input, not from what an earlier run did.** Our `affected` reads the checked file, which is the same in each run.

### Step 6: publish in one move

`facts` deletes and inserts the affected days inside one transaction. Then `report` calls `Table.overwrite`, which makes one new snapshot. Somebody who opens the report during the write sees the old version, complete. And if a colleague asks why last week's number has changed, `published.read(snapshot)` shows what the report said then.

One trap is left. Day 4 is missing, but one of its orders may come late, inside the export of day 5. The report then shows a little revenue for day 4, and it looks like a very bad day. **A partial day is worse than an empty one**, because it looks like an answer. So the pipeline writes `state.json` next to the report, with `complete` or `incomplete: land failed` for each day. Show it on the same page as the numbers.

## 5. Repair

Day 4 finally arrives, and you run days 3 to 5 again:

```python
pipe.backfill(feeds.DAYS[2:5])
```

`backfill` first removes the marks of those days. Without that, `run_dag` would skip everything that is marked as done. Day 11 shows why this matters: its first delivery landed without trouble, so `land` has a mark. When the correct export arrives as delivery 2, a normal run skips `land`, checks the old file in pounds again, and fails again.

Which days may change? Not only 3, 4 and 5. The missing export can hold a late order from day 2, and a customer who moved on day 4 may have ordered on day 7. So `check.py` works out from the sent files which days the late data explains, and allows only those.

## 6. Test it

> Run it yourself: `python code/project_pipeline/check.py` and then `python code/project_pipeline/check.py crash`. Results go to `code/project_pipeline/out/`, called `out/` below.

The first command plays the 14 days, the repair, the backfill and the rebuild. Errors for days 4, 9 and 11 are planned. Read each line:

- **"good batches only" fails.** A bad batch got through, or a good one was stopped. Compare the list of days with the table in section 1.
- **"again changes nothing" fails.** A task adds where it should replace.
- **"late data explains" fails.** Compare the two printed lists of days. A changed day without an explanation means that you overwrite rows you should not touch.
- **The backfill passes, "right to the penny" fails.** Too few days were rebuilt, or an older version won. Look for a late order, a cancellation or a move.
- **The rebuild differs, but the report is right.** An inner table depends on the order of loading. That will reach the report one day.

The second command tests crashes. The pipeline calls a function `pause()` around its writes. In normal use it does nothing. The test replaces it with a function that stops the program at call number 1, starts a new pipeline in the same folder, and compares all tables with a clean run. Then it does the same for call 2, 3, and so on to the last one.

The crash is an exception of type `BaseException`, so that no `except Exception` can catch it. It behaves like a killed process: the memory is gone, the disk stays. A power cut can also lose the last writes: see [lesson 3.21](21-write-ahead-log-and-isolation.md).

**How the test stays honest.** Build with the standard seed. When all lines pass, use a seed that you have not seen, once: add `--seed 21` to both commands. And check the test itself: put the bug from step 5 into the code on purpose. If the crash test still passes, it is the test that needs work.

### Ship one change

Finance wants the value of **cancelled** orders per day and city, next to revenue. Others already read this report, so its old columns must keep their meaning, their values and their rows.

1. Make a branch. Write down what the change may not alter. Run `check.py` and copy `out/daily` to `out/before`, because the test deletes `out/daily`.
2. Add `cancelled_pence` to the query `REPORT` in `pipeline.py`. The filter on `paid` must move into the sums and the count ([lesson 3.4](../beginner/04-groups-and-ctes.md)).
3. Run both commands again, **without changing `check.py`**.
4. Compare the old columns of the reports in `out/before` and `out/daily`, row by row.
5. The old rows have no value in the new column. Open `out/before` with the new code and `check.AGREED`, and backfill all 14 days. Compare again.
6. Write the pull request: what, why, how you tested it, how to go back.

If `check.py` fails although each number looks right, compare the rows. Which ones are new, and did the readers agree to them? You have to make a choice.

<details>
<summary>The choice (try it first)</summary>

Without the filter, a day and city with only cancelled orders becomes a new row with 0 orders. Readers did not agree to that. `HAVING orders > 0` keeps the old rows, but then some cancelled pence are missing from the report. Say so in the report. Finance finds them in `fct_order_items`, with status `cancelled`.
</details>

**Pass mark:** `check.py` passes unchanged, and your form says how many cancelled pence are not in the report and where they are.

## 7. Would a full rebuild be simpler?

There is a much simpler design. Each night, delete everything and run all days from the raw files. There are no affected days and no backfill. **It is the baseline, and you have to beat it.**

What does it cost? Count one unit for each day that is processed. After 14 nights:

- daily: 14 units
- rebuild: $1 + 2 + \dots + 14 = \frac{14 \times 15}{2} = 105$ units

After a year, it is 365 against $\frac{365 \times 366}{2} = 66{,}795$, which is 183 times as much.

That sounds decisive. It is not. Suppose, as an example, that one unit takes 1 second. The last rebuild of the year then takes 365 seconds, about 6 minutes, at night, when nobody waits. For that price you can drop the hardest part of the code. If one unit takes 5 minutes, the last rebuild takes $365 \times 5 = 1825$ minutes, more than 30 hours, and it no longer fits in a night.

So measure one unit (the script prints both times), multiply by the number of days, and compare with the night that you have. A good middle way is to run the daily version each night, and to rebuild once a week in a second folder and compare. If they differ, you have found a bug before a customer does.

## 8. Write the report

| Part | Standard seed | New seed | Pass? |
|---|---|---|---|
| Good batches only | | | |
| Again changes nothing | | | |
| Places to stop, and how many were wrong | | | |
| Days changed by the backfill, days explained | | | |
| Right to the penny after repair | | | |
| Rebuild gives the same tables | | | |
| Seconds for a rebuild, seconds for one day | | | |
| The shipped change: `check.py` unchanged, old columns equal, cancelled pence that are not in the report | | | |

**In words**

- Daily or rebuild? Give your numbers and one sentence.
- Which order was held (see `held/`), and who should hear about it?
- What did you change after the first crash test?

## Where it breaks

- **Deleted rows.** If the sender deletes an order, no export says so. Lesson 3.22 shows what you need for that.
- **An item removed from an order.** We insert and update items, but never delete one. A corrected order with fewer lines keeps the old line.
- **Two runs at once.** If a slow run is still busy when the next starts, both write. Allow only one run at a time.
- **A real change in prices.** If the shop more than doubles all prices, the median check stops a good day. Someone must update the catalogue first.

## Exercises

**1. By hand.** The export of 9 January contains order 103 (Chloe, 9 January) and the news that Ben moved to York on 6 January. Ben's only order is 102, from 7 January, and it is already loaded. Which days are affected? (Answer: 9 January for the order, 7 January for the move. On the 7th, 2500 goes from Leeds to York, and the total stays 3300.)

**2. A bad batch that got through.** Suppose the prices in pounds had been loaded, and the sender repeats the export with the same `updated_at`. What would an upsert do that replaces only if the new time is strictly later? (Answer: it would refuse the repair, and the wrong prices would stay. The one from lesson 3.22 lets the last row win on equal times.)

**3. The volume check.** Add a rule that stops a day with less than half the median number of orders of the earlier days. What will it do on day 1, and on a public holiday? (Answer: on day 1 there is nothing to compare with, so it must pass. On a quiet holiday it can raise a false alarm. Let it warn, not stop.)

## Check yourself

<details>
<summary>Why are the marks of finished tasks not enough?</summary>

The program can stop after a write and before the mark. The task then runs a second time, so the write itself must be safe to repeat.
</details>

<details>
<summary>Why can a backfill of days 3 to 5 change day 7?</summary>

The missing export said that a customer moved on day 4. Orders after the move belong to the new city, also the ones from day 7.
</details>

## Summary

- Give each task one reason why running it twice is safe.
- Work out the affected days from the batch: the order days, and the days after a customer's move.
- Stop a batch if the fault is in all rows. Hold an order if the fault is in one.
- Stop the program at every step in a test. Some bugs show in no other way.
- Compare with a full rebuild. It may be the better design.

**Next: [3.35 From a Vague Request to a Data Design](../advanced/35-from-request-to-data-design.md).** You can now model, load, test, ship and repair the pipelines of a working data team. This is the end of the Intermediate level, and you may stop here. If you go on, Advanced starts with a request that no code can answer yet: somebody wants "real-time stock".

## Further reading

- [Airflow: best practices](https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html). Its section on creating a task covers safe repeats. Opened on 23 December 2026.
- [SQLite: transactions](https://www.sqlite.org/lang_transaction.html).
