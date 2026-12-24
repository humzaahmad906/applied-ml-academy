# 3.39 Cost and Speed at Scale

The warehouse bill has doubled in a quarter. The data grew by a tenth. In the meeting somebody opens the list of slow queries, points at the one that runs for 40 minutes, and offers to spend the week on it.

That is the wrong query. It is slow, and it runs once a night. (The case is an example, like all amounts here without a link.)

By the end you will be able to:

- split a bill by query, and find the few lines that make most of it
- say in days when a change has paid for itself, with people's time in the sum
- find the one task that decides how long a pipeline takes
- decide what may be deleted, and in which order
- say when to stop saving

**You need:** prices per byte read (lesson [3.29](../intermediate/29-warehouses-and-clusters.md)), query plans ([3.26](../intermediate/26-query-plans-and-joins.md)), Spark ([3.30](../intermediate/30-spark-in-practice.md)) and table formats ([3.31](../intermediate/31-table-formats.md)). **Time:** about 2 hours.

The code is in [`code/cost_lab.py`](../code/cost_lab.py). It needs only Python.

## 1. Split the bill first

The bill names a service, not a cause. The query log names the cause. Take one day. We use 6.25 dollars per TiB read, the [BigQuery price](https://cloud.google.com/bigquery/pricing) of lesson 3.29 (US, checked again on 24 December 2026), and ignore the free first TiB of each month.

| Query | Times a day | GiB each | GiB a day |
|---|---|---|---|
| dashboard, refreshes every 15 minutes | 96 | 50 | 4,800 |
| check every hour, reads the whole table | 24 | 100 | 2,400 |
| nightly full rebuild | 1 | 2,000 | 2,000 |
| analysts' own queries | 20 | 10 | 200 |
| **Sum** | | | **9,400** |

$$
\frac{9{,}400}{1{,}024} \times 6.25 = 57.37 \text{ dollars a day}
$$

The dashboard is 51% of this. The rebuild, the slowest query, is 21%. The check, which nobody mentioned, is 26%.

Each line is a product: **times a day × size of one run × price.** Compare the three factors with those of last quarter. Data that grew by a tenth explains a tenth. If the bill doubled at the same price, look for three things: a query that runs more often, a query that is new, or a query that suddenly reads far more, for example because a filter on the day was lost. Find the day of the jump, and what was released on it.

### In a real log

Every large warehouse keeps such a log. In BigQuery it is the view [`INFORMATION_SCHEMA.JOBS`](https://docs.cloud.google.com/bigquery/docs/information-schema-jobs), with 180 days of history:

```sql
SELECT
  query_info.query_hashes.normalized_literals AS shape,
  ANY_VALUE(user_email) AS one_user,
  ANY_VALUE(query) AS example,
  COUNT(*) AS runs,
  SUM(total_bytes_billed) / POW(1024, 4) * 6.25 AS dollars
FROM `region-us`.INFORMATION_SCHEMA.JOBS
WHERE creation_time >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL 30 DAY)
  AND job_type = 'QUERY'
  AND (statement_type != 'SCRIPT' OR statement_type IS NULL)
GROUP BY shape
ORDER BY dollars DESC
LIMIT 20;
```

We checked the columns against the page on 24 December 2026 and did not run the query. It covers one project in one region, so run it for each. Three things matter in it:

- **Group by shape.** The dashboard asks for a new date every day, so each text is different, and a list of single queries shows 96 small lines. The hash ignores the literals, so they become one large line.
- **Leave out `SCRIPT`.** Such a row repeats the sums of its child jobs, and you would count them twice.
- **Use bytes *billed*.** The page warns that they are empty for tables with row-level access rules. So this list can be too short.

In Snowflake you pay for time. There, [`QUERY_ATTRIBUTION_HISTORY`](https://docs.snowflake.com/en/sql-reference/account-usage/query_attribution_history) gives the credits (the unit you pay in) of each query, with a hash for the shape. It leaves out very short queries and the hours in which the warehouse was idle (checked 24 December 2026). If the sum of the queries is far below the bill, the difference is your first finding (section 7).

## 2. Times, not size

The dashboard shows data that changes once a day, after the nightly load. It computes the same answer 96 times. Compute it once after the load, store the small result, and let the dashboard read that:

$$
95 \times 50 = 4{,}750 \text{ GiB less, or } 28.99 \text{ dollars a day}
$$

Say this takes two days of work at 400 dollars a day. It has paid for itself after $800 / 28.99 = 28$ days.

Now the analysts. Their SQL is ugly, and you could halve what it reads, also in two days. That saves 100 GiB, or 0.61 dollars a day, and pays back after $800 / 0.61 = 1{,}311$ days. **Do not do it.** Ugly is not a cost.

**First ask why the cache did not help.** BigQuery [keeps results for about 24 hours](https://docs.cloud.google.com/bigquery/docs/cached-results) and does not charge when the same query comes again and the tables have not changed. So 96 paid runs are a clue. One common reason is a function such as `CURRENT_TIMESTAMP()` in the text, because then nothing is cached. (Page read on 24 December 2026.) If a date that your program fills in does the same job, the repair takes an hour and not two days. Do not build on it alone: the page says that a cached result can vanish sooner.

## 3. The levers, in order

For each large line, go down this list and stop at the first that works.

| Lever | Question | Risk |
|---|---|---|
| 1. Do not run it | Who reads it? | low, if you ask first |
| 2. Run it less often | How often does the data change? How often does somebody decide? | low |
| 3. Read less | Can it name its columns and its days? | low to middle |
| 4. Keep the result | Do many ask the same? | middle: the stored result can be old |
| 5. A smaller or shorter-lived cluster | What does it do between jobs? | middle: the peak must still fit |
| 6. A better plan, or a rewrite | Where does the plan spend its time? | high: new code, new errors |

The order runs from cheap and safe to dear and risky. Engineers like to start at number 6.

Number 2 is a question for a person, not for a plan. Lesson [3.35](35-from-request-to-data-design.md) asked how old a number may be. Here the same question pays the bill.

## 4. Speed: only one chain counts

Cost adds up. Time does not, because tasks run side by side.

Three loads start together and take 10, 40 and 15 minutes. A report waits for all three and takes 5. The whole takes $40 + 5 = 45$ minutes. This chain is the **critical path** (lesson [3.23](../intermediate/23-orchestration-and-backfills.md)).

- Make the 15-minute load twice as fast. The whole takes 45 minutes. **Nothing happened.**
- Make the 40-minute load faster. Each minute counts, until it reaches 15. The whole takes 20.
- Go below 15, and nothing happens again. Now the other load decides.

The report itself is on *every* chain. Each minute saved there counts, but it has only 5.

So before you tune a task, ask: *is it on the critical path, and how long is the longest chain without it?* The distance between the two is the most that you can win with this task. Then ask whether anybody waits. A report that is ready at 04:45 and is read at 08:00 does not get better at 04:20.

The function needs the finish time of each task and the slowest one before it:

```python
for task in ready:
    slowest = max(deps.get(task, []), key=done.get, default=None)
    before[task] = slowest
    done[task] = minutes[task] + (done[slowest] if slowest is not None else 0)
```

Here `ready` holds the tasks whose inputs are done. Walk back through `before` from the last task to finish, and you have the chain.

**Speed and cost can pull apart.** Say a job takes 60 minutes on 4 machines at 1 dollar an hour each: 4 dollars. On 8 machines it takes 30 minutes, and costs 4 dollars again. Twice the speed was free. On 16 machines it takes 21 minutes, because the shuffle and one large key do not get faster: $16 \times 21/60 = 5.60$ dollars. **Add machines while the price of a run stays flat. Stop when it rises,** unless somebody is waiting for these nine minutes.

## 5. Incremental has a price

The rebuild reads 2,000 GiB each night. That is 12.21 dollars, or about 366 dollars in 30 days. The obvious idea is to load only what changed. Say that reads 100 GiB. We save 1,900 GiB a day, and in a year:

$$
\frac{1{,}900}{1{,}024} \times 6.25 \times 365 = 4{,}233 \text{ dollars}
$$

Now put the people in. Say it takes 6 days to build and test: 2,400 dollars. Late rows, deletes and a second way to be wrong (lesson [3.22](../intermediate/22-incremental-loading-and-cdc.md)) take half a day a month: 2,400 dollars a year. So each year leaves $4{,}233 - 2{,}400 = 1{,}833$ dollars, and the change pays back after 1.3 years.

| | Full rebuild | Only what changed | Full, but only the days that can still change |
|---|---|---|---|
| Reads a day | 2,000 GiB | 100 GiB | in between |
| Wrong rows from last month | gone tomorrow | stay until somebody notices | gone, if they are inside the days |
| Extra code | none | mark, upsert, deletes | one filter, and replace by partition |
| Wins when | the table is small, or logic changes often | the table is large and old rows hardly change | rows arrive late, but never later than a known limit |

At 1.3 years I would leave the rebuild alone and take the dashboard first.

**What would change my mind:** the table grows five times. Then the saving is about 21,000 dollars a year and the upkeep is the same. Or the rebuild no longer finishes before the report is due. Then it is not a question of cost.

The third column is often forgotten, because the discussion is "full or incremental".

## 6. Storage that nobody reads

Storage is cheap for each GiB, and it never stops. BigQuery's page gives 23.552 dollars for one TiB in one month (us-central1, active logical storage, read on 24 December 2026). That is 0.023 dollars per GiB. Three usual suspects:

**Snapshots without an end.** A table of 200 GiB costs 4.60 dollars a month. Rebuild it every night in a table format and keep 90 days of old versions: $200 \times 90 \times 0.023 = 414$ dollars. Keep 7 days: 32.20. Expiry does this (lesson 3.31). Ask first how far back you must be able to go.

**Copies.** Somebody made `orders_backup_final` before a risky change, and nobody dares to delete it.

**Tables without readers.** Here the storage is the small part. A daily job that reads 200 GiB to build a table costs 1.22 dollars a day, so 36.62 in 30 days, against 4.60 to store it. **The build is the cost.**

To find them, compare the list of tables with the tables that appear in the log. In BigQuery that is `referenced_tables`, which stays empty when the answer came from the cache. In Snowflake, [`ACCESS_HISTORY`](https://docs.snowflake.com/en/sql-reference/account-usage/access_history) holds a year of reads, down to the columns. It needs the Enterprise edition (checked 24 December 2026).

One detail decides whether the list is right. **A read by a job that only builds another unused table is not a reader.** Otherwise a dead chain keeps itself alive: table A feeds B, B feeds C, and nobody opens C.

The log also covers only 180 days, but the tax report runs once a year. So the log finds the *question*. A person gives the answer.

Then go in this order:

1. Ask the owner. If there is none, that is a finding too (lesson [3.41](41-ownership-lineage-privacy.md)).
2. **Stop the job.** Do not delete the table. This saves most of the money and can be undone in a minute.
3. Wait for as long as the slowest reader needs to notice, for example until after the end of the quarter.
4. Take away the right to read. If somebody calls, you give it back at once.
5. Delete.

**Keep the raw data where it is the only copy.** It is the one thing that you cannot compute again. But "raw" does not mean "for ever": private data has an end date (lesson 3.41).

## 7. When you pay by the hour

With a cluster or a Snowflake warehouse, the bill counts hours and not bytes. Then a dashboard that asks once more may cost nothing extra, because the machine runs anyway. **Waiting is what you pay for.** Lesson 3.29 worked it out: the same 96 refreshes cost 3.7 credits when the warehouse goes to sleep after a minute, and 48 when nobody set the sleep.

Two things follow:

- **One rare query can keep a machine awake.** A refresh every 5 minutes on a warehouse that sleeps after 10 idle minutes means that it never sleeps. The cheap query is the dear one.
- **A stream job has no nights.** The board of lesson [3.38](38-windows-and-late-events.md) runs 24 hours, although our shop delivers parcels in only 10 of them.

### One big cluster, or one for each job?

Three nightly jobs need 4 machines for one hour each. A machine costs 1 dollar an hour, and a cluster needs 6 minutes to start.

| | Machine-hours | Dollars a night | Wins when |
|---|---|---|---|
| Shared, runs all day | $4 \times 24$ | 96.00 | people need answers all day |
| One for each job | $3 \times 4 \times 1.1$ | 13.20 | jobs must not disturb each other, or need different sizes |
| Shared, starts at night, jobs in a row | $4 \times 3.1$ | 12.40 | jobs are alike, and the last may finish two hours later |

The step from the first row to the others saves 83 dollars. The step between the other two saves 0.80. For 0.80, take the one where a job that eats all the memory hurts only itself, and where each bill has one owner.

## 8. A saving does not last

Say the bill grows by 10% a month. It doubles in $\ln 2 / \ln 1.1 = 7.3$ months. You work hard and cut it by 20%. The growth has eaten that after $\ln 1.25 / \ln 1.1 = 2.3$ months.

So a clean-up needs something that stays. Four guards, from cheap to strict:

1. **Show the cost** next to each scheduled query, in a list that its owner sees. Most waste is made by people who do not know.
2. **An owner for every large table and every schedule.** No owner, no schedule.
3. **A warning per team** when a day costs much more than usual. Lesson [9.28](../../09-cloud-kubernetes/advanced/28-cloud-bills.md) builds the rule.
4. **A limit per query and per day.** In BigQuery, a query with a [maximum of bytes billed](https://docs.cloud.google.com/bigquery/docs/best-practices-costs) that would read more fails without a charge. A [custom quota](https://docs.cloud.google.com/bigquery/docs/custom-quotas) limits a project, or each user, per day. The default for a project is 200 TiB a day. At our price that is 1,250 dollars, so do not wait for it to save you. In Snowflake, a [resource monitor](https://docs.snowflake.com/en/user-guide/resource-monitors) can warn or suspend a warehouse. (Pages read on 24 December 2026.)

A limit is a machine that says no at the worst moment. Give people and scheduled jobs different limits, or an analyst's experiment on the 31st stops the month-end report. In BigQuery that takes two projects, because the user quota is the same for everybody in a project.

And growth alone is not waste. If the shop sells three times as much and the bill doubles, each order became cheaper. Divide by orders before you worry (lesson [11.21](../../11-system-design/intermediate/21-unit-cost.md)).

## 9. When to stop, and when to do nothing

An hour of work costs 50 dollars at our day rate of 400. So leave alone whatever saves less than an hour of work a month: 50 dollars a month, or 1.67 a day. The analysts' queries, at 0.61 a day, are below the line for good.

If the *whole* bill is 60 dollars a month, close this lesson. Look again when it passes 500.

Before you start on a saving, write three lines: what it saves in a year, what it costs with upkeep, and who will be worse off. The third line finds savings that only move the cost. If you stop the shared summary table and five teams each compute it themselves, your bill went down and the company's went up.

After it, check the bill of the next two weeks. A saving that you cannot see there did not happen.

## 10. The lab

> Run it yourself: `python code/cost_lab.py`

The script makes a log of 30 days with a few thousand queries. Three wastes are planted: a refresh far too often, a check that reads everything, and a daily table without readers. It shows the bill by user and by shape, with the runs and the seconds of each, and the three dearest days.

Two traps are planted as well: one very slow and ugly query, and one day that is not like the others.

1. **Name the three largest savings that are worth the work.** For each, write the lever from section 3 and a guess of the days of work. Only then add `--answer`.
2. **Read the ranking.** It takes the saving a day *after* upkeep and says "do it" if the work is paid back within 90 days. The days of work stand in the list `IDEAS`. They are guesses. Put in your own.
3. **Look at the tables without readers.** One of them feeds the other. May you delete both? (Look at which of them you could build again.)
4. **Change the seed:** `--seed 2`, up to 6. If the order of the top ideas changes, their difference was never the point. If one is always at the bottom, you can stop discussing it.
5. **Double the day rate:** `--rate 800`. Which ideas drop off the list? An idea whose saving goes below zero costs more to look after than it brings.

In a real log, the first hour goes into finding out who is behind a service account.

## 11. Where it breaks

**The cached dashboard that shows yesterday as today.** When you store a result, you also store its age. Put "complete up to 12 January" on the page.

**Tuning on a day that was not typical.** A one-time backfill is the largest line of the day and never comes back. Take 30 days, and look at the runs before the dollars.

**A saving that nobody owns.** The schedule was cut to once a day in June. In August somebody sets it back "to test something". You find it in November.

**Counting only the machine.** If a check that reads less also sees less, you saved 14 dollars and lost the alarm. Keep a full check once a week.

## Exercises

**1. By hand.** The hourly check reads only the newest day, 2 GiB in place of 100. What does that save a day? What is left of the bill of 57.37 dollars after this and the dashboard? (Answer: $24 \times 98 = 2{,}352$ GiB, or 14.36 dollars. With 28.99 for the dashboard, 14.03 is left. Two changes took away three quarters of the bill.)

**2. By hand.** Tasks: A takes 20 minutes. B takes 35 and waits for A. C takes 50. D takes 10 and waits for B and C. How long does it all take, and which task do you speed up? (Answer: A and B together take 55, more than C, so the whole takes 65. Speed up A or B, and only by 5 minutes. After that C decides too. D is on every chain, so each minute saved there counts, but it has only 10.)

**3. Decide.** The dashboard is refreshed 96 times a day, and three people open it, in the morning. What do you propose? (Answer: compute it once after the load, let the page read the stored result when it is opened, and show "complete up to". Ask the three whether they would miss anything.)

**4. Decide.** A table costs 3 dollars a month to store and 40 a month to build. Nobody has read it for 90 days. What do you do first? (Answer: tell the owner and stop the build. That is 40 of the 43 dollars, and it can be undone. Delete later.)

**5. Harder.** The engine charges by the hour and not by bytes. Which sums of sections 1 and 2 change? (Answer: all of them. The dashboard may cost nothing extra while the machine is running anyway. Now the idle hours count, and the peak that sets the size of the machine. The new first question is: what keeps it awake, and what would let us take a smaller one?)

## Check yourself

<details>
<summary>The slowest query runs for 40 minutes, once a night. Why may it be the wrong one to tune?</summary>

Cost is times a day, size and price together. A fast query that runs 96 times can cost more. And if nobody waits for the slow one, its time costs nothing.
</details>

<details>
<summary>You made a task twice as fast, and the pipeline takes just as long. Why?</summary>

The task was not on the critical path. A longer chain beside it decides.
</details>

<details>
<summary>An incremental load saves 95% of the bytes. What is missing in this sentence?</summary>

The price of the bytes, the days to build it, the upkeep in each year, and how long a wrong old row now survives.
</details>

<details>
<summary>The log shows no reads of a table for 180 days. May you delete it?</summary>

Not yet. Ask the owner, stop the job that builds it, wait past the yearly reports, take away the right to read, and then delete.
</details>

## Summary

- Split the bill by the shape of the query. Times a day usually matters more than the size of one run.
- Go from "do not run it" down to "rewrite it", and stop at the first lever that works.
- Put people in the sum: days to build, upkeep each year, and the day on which it is paid back.
- Time follows the longest chain. With one task you can win only the distance to the longest chain without it.
- Growth eats savings. Leave owners, visible costs and limits behind, and stop when an hour of work costs more than it saves.

**Next: [3.40 When Data Breaks: Promises, Alarms and Incidents](40-when-data-breaks.md).** A cheap pipeline is no use if its numbers are wrong. Next we promise in numbers how fresh and how right the data is, and deal with the morning when the promise breaks.

## Further reading

- [BigQuery: Estimate and control costs](https://docs.cloud.google.com/bigquery/docs/best-practices-costs). Dry runs, limits and quotas, with the cases in which an estimate is too high.
- [Snowflake: Warehouse considerations](https://docs.snowflake.com/en/user-guide/warehouses-considerations). When a larger machine helps, and what a short sleep time costs you.
