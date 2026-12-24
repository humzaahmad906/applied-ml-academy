# 3.23 Pipelines That Can Run Again

Every pipeline fails at some point. A server restarts, a password expires, a file comes late. The question is what happens next. In a good pipeline you press "run again" and go back to sleep. In a bad one, running it again makes the numbers worse.

By the end you will be able to:

- write a daily load that gives the same result whether it runs once or five times
- build a small task runner that knows what is done, what failed and what must wait
- decide which errors deserve a retry
- fill in or repair a range of past days
- set an alarm that also works when the job never starts

**You need:** transactions and the word "idempotent" from [lesson 3.6](../beginner/06-writing-and-transactions.md), and task graphs from [3.20](20-sql-models-and-tests.md). **Time:** about 2 hours with the lab.

The full code is in [`code/dag_lab.py`](../code/dag_lab.py).

## 1. The problem

Each night Mossgate Plants copies the paid orders of one day into a table called `sales`. For 7 January there are two: order 101 for 800 pence and order 102 for 2500. The day is worth 3300.

The job does three things:

1. Read the orders of the day.
2. Append them to `sales`.
3. Tell the scheduler "I am finished".

One night the rows are written, and then the network drops before step 3. The scheduler never hears from the job, marks it as failed, and tries again. The second try works.

Now `sales` holds four rows for 7 January: 800, 2500, 800, 2500. The day is worth **6600**, and the log ends with a success.

You might say: check first whether the job really failed. But the scheduler cannot know. From outside, "it died before writing" and "it died after writing, before telling me" look the same: silence.

If we never try again, some days will be missing. If we do, some days will be written twice. Trying again is the better choice, but only if writing twice does no harm. We have to build the write that way.

## 2. A write that can be repeated

If you built the pipeline of lesson [3.15](../beginner/15-first-pipeline.md), you know the first way and the day as an argument. Read sections 2 and 3 quickly. New are the row that disappears, and the two examples of a wrong clock.

A step is **idempotent** if doing it twice leaves the same result as doing it once. Appending is not. Here are two ways that are.

### Replace the whole day

Delete everything for that day, then insert the day again, in one transaction:

```python
def replace_day(db, day, rows, stop):
    stop("before write")
    with transaction(db):
        db.execute("delete from sales where day = ?", (day,))
        db.executemany(INSERT, rows)
        stop("mid write")
    stop("after write")
```

(The `stop` calls are for the lab. They let us kill the job at a chosen point.)

The first run for 7 January deletes nothing and inserts 800 and 2500. The second deletes both rows and inserts them again. The day is 3300 both times.

**Why one transaction?** Suppose the delete is saved first and the insert comes after. If the job dies between them, 7 January is empty until somebody runs it again. Before the job started, the day was correct. With both in one transaction, a reader sees the old day or the new day, never the gap.

### Or upsert by key

The other way is the upsert from [lesson 3.6](../beginner/06-writing-and-transactions.md): insert the row, or update it if the `order_id` is already there. It is also safe to repeat. The two differ when a row should **disappear**.

Order 101 is cancelled after the first load. The source now has one paid order for that day, worth 2500. We load 7 January again:

| | Rows for 7 January | Total |
|---|---|---|
| Replace the day | 102 | 2500 |
| Upsert | 101 and 102 | 3300 |

The upsert updated order 102 and did nothing to order 101, because 101 was not in the new data. Nothing told it to delete.

So replace the day when you can read the complete day from the source. Upsert when you receive only the changed rows, and then deletes need their own signal, as in [lesson 3.22](22-incremental-loading-and-cdc.md).

**One danger of replacing.** If the source returns no rows because *it* is broken, you delete a good day and insert nothing. Decide what zero rows means. For a shop that sells every day, stop and ask. [Lesson 3.24](24-data-quality-and-contracts.md) turns this into a proper check.

## 3. The data day is not today

Look at this line, which sits in a great many nightly jobs:

```python
day = date.today() - timedelta(days=1)
```

It works every night until something goes wrong. Two examples by hand:

**A late retry.** The job for 7 January starts at 23:50 on 8 January. Yesterday is the 7th, so that is right. It fails and is tried again at 00:10. Now it is 9 January, and yesterday is the 8th. The job loads the 8th, reports success, and nobody loads the 7th.

**A repair.** On 20 January you find that 5, 7 and 12 January are wrong. You start the job three times. Each time it loads 19 January. The three bad days are still bad.

The mistake is mixing up the **data day**, to which the rows belong, and the **run time**, when the program happens to run.

The data day must be an **input** to the task, given from outside: `load(day)`. Read the clock in one place only, at the very start, to choose the day. Every retry and every repair then uses the day it was given.

The same goes for other hidden inputs. "Read the latest file" gives another answer tomorrow. "Read the file for 7 January" does not.

## 4. A graph of tasks

The real job has more than one step:

- `load_orders` and `load_items` feed `totals`
- `totals` and `load_customers` feed `city_report`

If a plain script stops at the third step, you must work out yourself what is done. So we give the steps names, write down what each one needs, and record what is done for each day.

### By hand

One night `load_items` fails. What happens to the others?

- `load_orders` and `load_customers` do not need it. They run.
- `totals` needs it, so it is **blocked**, and `city_report` needs `totals`, so it is blocked too.

You repair the source and run the same day again. `load_orders` and `load_customers` are already done and are **skipped**. `load_items`, `totals` and `city_report` run.

![First run with one failed task and two blocked ones, then the second run after the repair](../images/dag-failed-then-repaired.svg)

Because "blocked" is not "failed", you see one red task in the morning, not three.

### Ordering by counting inputs

In lesson 3.20 we sorted a graph by visiting parents first. Here is another method, called Kahn's algorithm. Count for each task how many of its inputs are still open:

| Step | load_orders | load_items | load_customers | totals | city_report |
|---|---|---|---|---|---|
| Start | 0 | 0 | 0 | 2 | 2 |
| after `load_orders` | done | 0 | 0 | 1 | 2 |
| after `load_items` | done | done | 0 | 0 | 2 |
| after `load_customers` | done | done | done | 0 | 1 |
| after `totals` | done | done | done | done | 0 |

A task with count 0 is ready. When a task ends, lower the count of each task that reads it. All tasks at 0 could run **at the same time**, and that is why schedulers like this method.

If nothing is at 0 and tasks are left, they are waiting for each other. That is a cycle, and the code refuses to start.

## 5. Build the runner

`order_tasks` does the counting above. The runner uses it:

```python
def run_dag(tasks, deps, day, done, retries=2):
    status = {}
    for name in order_tasks(tasks, deps):
        if (name, day) in done:
            status[name] = "skipped"
        elif any(status[p] in ("failed", "blocked") for p in deps.get(name, ())):
            status[name] = "blocked"
        elif attempt(name, tasks[name], day, retries):
            done.add((name, day))
            status[name] = "ok"
        else:
            status[name] = "failed"
    return status
```

`tasks` maps a name to a function that takes the data day, and `deps` maps a name to the tasks it needs. `done` is a set of `(name, day)`, so each day has its own record. Ours lives in memory. A real runner keeps it in a database, so that it survives a restart, and runs ready tasks side by side.

**Look at the gap.** `done.add` comes after the task has finished. If the process dies between the two, the work is done but not recorded, and the next run repeats it. Could we record first and work second? Then a crash between them leaves a task that is marked done and never ran. That is worse, because nobody will look for it.

So the order must be: work, then record. The gap cannot be removed from the runner, and this is why **every task must be safe to repeat**. The one exception is a task that writes its data and its "done" mark to the same database in one transaction.

### What deserves a retry

The function `attempt` calls the task in a loop and logs each error. With `retries=2` a task gets at most three attempts. Before you allow a retry, ask: *could the same call work in five minutes with no change from us?*

| Retry | Do not retry |
|---|---|
| a lost connection | a missing column |
| a database that is restarting | a wrong password |
| "too many requests" | a bug in our own code |
| a file that is not there yet | a check that found bad data |

A task raises our own exception, `DoNotRetry`, when trying again is useless. The loop then stops at once. A real runner also waits between attempts, longer each time, so that a struggling server gets a rest. Lesson 1.29 builds that, and we leave it out here.

## 6. The lab: stop it everywhere

We load January from the generated shop with three ways of writing: `append_day`, `replace_two_steps` (delete saved first, then insert) and `replace_day`. The first is the baseline.

Each daily load is stopped once, at one of these points:

- before the write
- in the middle of the write
- after the write, with an ordinary error, so the runner retries
- after the write, by a **kill**, before the task is recorded as done. Then we start a new run with the same `done` set

To imitate a kill, the lab raises an exception that `run_dag` does not catch.

All of it is done twice: with an empty table, and with every day already loaded correctly, as in a repair. The score is the number of days whose total differs from the source, counted between the kill and the new run (`while down`) and after the new run (`at end`).

> Run it yourself: `python code/dag_lab.py`

How to read it:

- **Start with the `never` lines for an empty table.** Nothing is stopped there, so all three ways should agree with the source. If they do, appending has no fault you could have noticed in a normal week.
- **Then `at end` for "after write".** This is the story from section 1. A number above 0 means a second run damaged the day.
- **`while down` on an empty table** cannot be 0 if the write never happened. No way of writing can help. That is a case for an alarm.
- **`while down` on a loaded table** separates the two replacing versions. Compare them at "mid write".
- **If two versions score the same on every line,** the extra care of the third one bought nothing, and you should take the simpler one.

The seed is fixed and nothing is sampled, so there is no range to give. A score of 0 covers only the stops we tried, not two copies of the job running at once.

**Do you need any of this?** Rebuilding the whole table every night is idempotent too, and simpler. If the source keeps its history and the rebuild is quick, prefer that.

## 7. Backfills

A **backfill** is running the pipeline for days in the past, because a day was missed, a bug was fixed, or a new table needs its history. If the data day is an input and each write replaces its day, a backfill is a loop:

```python
def backfill(tasks, deps, first_task, days, done):
    result = {}
    for day in days:
        clear(tasks, deps, first_task, day, done)
        result[day] = run_dag(tasks, deps, day, done)
    return result
```

`clear` removes a task from `done`, **and everything after it**. Suppose you clear only `load_items` for 7 January. It brings the corrected items, but `totals` is still marked as done, so it is skipped, and the report keeps the old number.

Five questions to ask before you start a big one:

**1. Does the source still have the past?** The shop database shows orders as they are *now*. An order paid on the 7th may be cancelled since. To get the 7th as it was, you need a copy saved that night. So store each day's raw export untouched before you do anything else.

**2. Which code should run?** You run today's code on old data. If you fixed a bug, that is the point. If the tax rule changed on 1 April, the old days need the old rule, so the rule must depend on the data day.

**3. Do days depend on each other?** Daily totals do not, so they can run in any order. A running balance needs the day before, so run it from the oldest day on, and redo all later days too.

**4. Can the source carry the load?** A year is 365 daily jobs. Limit how many run at once, or you may bring down the shop's own database.

**5. Who will see numbers move?** Compare old and new first, as in [lesson 3.20](20-sql-models-and-tests.md), and tell the people who used the old report.

The last part of the lab repairs January twice, on a pretended 20 February. One task asks the clock for its date, and the other uses the day it is given. Look at how many days are still wrong in each case. Both backfills end without an error.

## 8. When is it late?

An alarm on failure is not enough. If the scheduler itself is down, nothing starts, so nothing fails, and nobody is told. You also need an alarm on **absence**: "the report for 7 January is not there at 06:00".

When should it ring? Work backward from the deadline. Take these example durations: `load_orders` 10 minutes, `load_items` 25, `load_customers` 5, `totals` 15, `city_report` 5.

Everything starts at 05:00, and tasks that can run side by side do. `totals` waits for the slower load, so it runs from 05:25 to 05:40. The report is ready at 05:45. The chain that decides this is `load_items`, `totals`, `city_report`: 25 + 15 + 5 = 45 minutes. It is called the **critical path**.

The report is due at 06:00. Now go backward:

- `city_report` must be done by 06:00
- `totals` must be done by 06:00 minus 5 = 05:55
- `load_items` must be done by 05:55 minus 15 = **05:40**

If `load_items` is not done at 05:40, the report will be late. Ring then, and you have 20 minutes to act or to warn people.

A retry can break the promise. If `load_items` dies at its very end and starts again, it finishes at 05:50 and the report at 06:10. So start earlier, or cut the task into parts that can be retried alone.

The check for absence must run somewhere else, not inside the pipeline it watches.

## 9. In production

### Cron, the baseline

Cron starts a command at a set time. One line is enough:

```
15 2 * * * cd /srv/shop && python daily.py >> daily.log 2>&1
```

This runs at 02:15 each day. Let `daily.py` choose yesterday once at the start, and also accept `--day 2026-01-07` for repairs. With `run_dag` and a table of finished tasks inside, this is a fair solution for a small shop.

Cron itself knows only the time. It has no retries, no dependencies and no record per data day. Starting job B an hour after job A works until A takes 61 minutes.

### Airflow

Airflow is a scheduler that has those things. These facts were checked on 23 December 2026, when the [release notes](https://airflow.apache.org/docs/apache-airflow/stable/release_notes.html) listed 3.4.1 as the newest version. Our five tasks look like this:

```python
from datetime import timedelta
import pendulum
from airflow.sdk import CronDataIntervalTimetable, dag, task

@dag(
    schedule=CronDataIntervalTimetable("0 0 * * *"),
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
)
def daily_sales():
    @task(retries=2, retry_delay=timedelta(minutes=5))
    def load_items(ds=None):
        ...  # replace the rows of day ds

    # load_orders, load_customers, totals and city_report are written the same way

    total = totals()
    [load_orders(), load_items()] >> total
    [total, load_customers()] >> city_report()

daily_sales()
```

`>>` means "before". `ds` is a date as text that Airflow passes in. It is our data day, but only because of the line with the timetable, and this is a trap:

- With a plain cron text such as `schedule="0 0 * * *"`, or `"@daily"`, Airflow 3 by default treats a run as **one moment**. The run that starts at midnight on 8 January has `ds` equal to 8 January, a day that has only just begun.
- With `CronDataIntervalTimetable`, a run covers the **period** that has just ended. The same run has `ds` equal to 7 January, which is what we want.

The [timetable page](https://airflow.apache.org/docs/apache-airflow/stable/authoring-and-scheduling/timetable.html) explains both. Print `ds` in a test run before you trust it.

How our words map to Airflow's:

| Ours | Airflow |
|---|---|
| blocked | `upstream_failed` |
| `DoNotRetry` | `AirflowFailException` |
| `clear` | the Clear button on a task |
| a late alarm | a [deadline alert](https://airflow.apache.org/docs/apache-airflow/stable/howto/deadline-alerts.html) on the whole run |

A backfill is one command, with the limit from question 4 built in:

```bash
airflow backfill create --dag-id daily_sales \
  --from-date 2026-01-05 --to-date 2026-01-12 \
  --reprocess-behavior completed --max-active-runs 3
```

`completed` also repeats days that worked before. With `failed`, only missing and failed days run. Runs can also be [started by data](https://airflow.apache.org/docs/apache-airflow/stable/authoring-and-scheduling/asset-scheduling.html): one pipeline says that it updated a table, and the next one starts. Such runs have no `ds`, so the data day must be passed another way.

Airflow does **not** make your tasks idempotent. Its own [best practices](https://airflow.apache.org/docs/apache-airflow/stable/best-practices.html) tell you to avoid a plain INSERT on a rerun, to read and write a specific partition (for us, one day), and never to use the current time for important work. Those are sections 2 and 3 of this lesson.

**Which one?** Take cron plus a small runner for a few jobs with one owner. Take Airflow when several teams share pipelines, when backfills are common, or when people need to see each task and day on a screen. Somebody has to look after it.

**Dagster**, a rival of Airflow, turns the view around. You declare the [tables and files that should exist](https://docs.dagster.io/guides/build/assets/defining-assets), called assets, and it works out the tasks from them. The questions of this lesson stay the same (page read on 23 December 2026).

## Exercises

**1. By hand.** Tasks: A needs nothing, B needs A, C needs A, D needs B and C, E needs C. B fails. Give the status of each task. After the repair, which ones run?

*Answer:* A ok, B failed, C ok, D blocked, E ok. Then B and D run, and A, C and E are skipped.

**2. Two kinds of repeat.** Which of these are safe to run twice? (a) `update stock set qty = qty - 2`, (b) `update stock set qty = 8`, (c) writing the file `sales-2026-01-07.csv`, (d) writing a file named after the current time.

*Answer:* b and c. With d, a second run leaves two files, and a reader of the folder counts both.

**3. A late order.** Order 106, dated 9 January, arrives on the 12th. The job for the 9th ran long ago. How does the row get into `sales`?

*Answer:* only if the 9th is loaded again. Either reload the last few days every night, or find which days have changed rows and backfill those.

**4. Deadline.** In section 8, `load_customers` grows from 5 to 45 minutes. When is the report ready, and what is the critical path?

*Answer:* `load_customers` ends at 05:45, later than `totals` at 05:40. The report is ready at 05:50. The path is now `load_customers`, `city_report`: 45 + 5 = 50 minutes.

**5. Harder.** Keep `done` in an SQLite table, in the same database as `sales`. Change `replace_day` so that it writes the rows and the done mark in one transaction. What does the same change do for `append_day`, and why is replacing still useful?

*Answer:* with an empty table, a kill after the write no longer doubles the day, because the mark is saved with the rows. The runner must then read the table before each attempt, not only at the start. Replacing is still needed for backfills, where you clear the mark on purpose and the old rows are still there.

## Check yourself

<details>
<summary>Why can a scheduler not know whether a silent job did its work?</summary>

A job that died before writing and one that died after writing look the same from outside. So it must be allowed to repeat the work, and the work must be safe to repeat.
</details>

<details>
<summary>You cleared and reran one task, and the report did not change. Why?</summary>

The tasks after it were still marked as done and were skipped. Clear those too.
</details>

<details>
<summary>All alarms are quiet and the report is missing. How?</summary>

The alarms fire on failure, and nothing failed because nothing started. Add a check, run from somewhere else, that the result exists by a set time.
</details>

## Summary

- A failed job may have done its work. Trying again is right only if the write is idempotent.
- Replace the whole day in one transaction. Use an upsert when you receive only changes.
- Give the data day to the task as an input. Read the clock once, at the start.
- Record a task as done after the work, never before, and retry only what can heal by itself.
- A backfill reruns a task and everything after it.
- Set an alarm for work that is missing, not only for work that failed.

**Next: [3.24 Data Checks and Contracts](24-data-quality-and-contracts.md).** The pipeline now survives crashes. Next we deal with the night when every task is green and the prices are in pounds, not pence.

## Further reading

- [Airflow: Dag runs](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/dag-run.html). Data intervals, the logical date and catching up.
- [Airflow: backfill](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/backfill.html). The options used above, and the dry run that lists the days first.
- [crontab(5)](https://man7.org/linux/man-pages/man5/crontab.5.html). Read the part on clock changes: a job set in the missing hour does not run, and one in the repeated hour runs twice.
