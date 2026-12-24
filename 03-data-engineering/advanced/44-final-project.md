# 3.44 Final Project: One Business, Two Speeds

This is the last lesson of the course. You will build a daily warehouse that people can trust, and a live delivery board from the same scans. Then you will argue whether the live board should exist at all, and handle an incident.

**You need:** [3.18](../intermediate/18-star-schemas.md), [3.19](../intermediate/19-history-and-as-of.md), [3.23](../intermediate/23-orchestration-and-backfills.md), [3.24](../intermediate/24-data-quality-and-contracts.md), [3.31](../intermediate/31-table-formats.md), [3.35](35-from-request-to-data-design.md), [3.38](38-windows-and-late-events.md) and [3.40](40-when-data-breaks.md). **Time:** four to six days.

> **Status:** the code is in [`code/final_project/`](../code/final_project/). Sections 4 to 10 were run once from start to end on 23 December 2026. Section 11 was tried on 24 December. This lesson reports no results, because they belong in your report. It needs macOS or Linux, like the table of lesson 3.31.

## 1. The job

Two people at Mossgate Plants ask for the same number: how many parcels were delivered?

- The owner wants last month by city, correct, and the same tomorrow as today.
- The dispatch lead wants to see this afternoon, now.

The simple answer is two separate programs. Soon the board says 41 for nine o'clock and the report says 44 (example numbers). Nobody knows which is right, so both lose trust.

The two numbers cannot be equal at every moment, because the board had to answer before all the scans were in. The fix is one log, one set of definitions, and a nightly check that **explains every difference**.

![One scan log feeds a slow daily path and a fast hourly path, compared every night](../images/two-speeds.svg)

| File | What it holds |
|---|---|
| [`shop_pipeline.py`](../code/final_project/shop_pipeline.py) | the contract, both paths and the four daily tasks |
| [`project.py`](../code/final_project/project.py) | one command for each step |
| [`prices.json`](../code/final_project/prices.json) | inputs of the cost sheet |
| [`design.md`](../code/final_project/design.md) | the design form |
| [`checks.py`](../code/final_project/checks.py) | your own alarms, with one example |
| [`incident.py`](../code/final_project/incident.py) | plants a fault. **The answers are inside:** do not open it, and do not search the text of `code/` during the incident |
| [`report.md`](../code/final_project/report.md) | the report. Hand it in with `design.md` and `checks.py` |

The rest is imported from the labs. You write the design and your own checks first. Then you run our code, break it, and repair a fault that you have not seen. For a harder project, write the four tasks yourself and use the commands in `project.py` as your tests.

## 2. Decide first who needs it fast

Before you run anything, ask for each number: who looks at it, what do they do, and how many minutes later is too late?

"Watch the board" is not an action. "Phone the driver when no scan has come for an hour" is. With no action, a nightly number is enough.

Then work out how old the live number really is. Our board counts in windows of 60 minutes and waits 30 more for late scans. Take a scan at 09:01. Its window runs from 09:00 to 10:00. The window can close only when a scan from 10:30 or later comes in. So that scan is shown after

$$
10{:}30 - 09{:}01 = 89 \text{ minutes, at the earliest}
$$

A scan at 09:59 is shown after 31 minutes at the earliest. "Live" here means half an hour to an hour and a half old.

Now take a plain query that counts the rows of the current hour every 10 minutes. Its number is at most about 10 minutes old, plus the time the query takes. It is incomplete, but the board can say "so far".

### Write the design before you run anything

All you have is the request in section 1. Fill in [`design.md`](../code/final_project/design.md), the form of lesson 3.35. Where only those two people know the answer, write the question and what you assume. Sections 3 to 9 show our choices. Write yours first, and commit the file or send it to somebody, so that the date can be checked.

Compare four options: nightly only, with a count every ten minutes, with a stream, and one bought tool. When does each win? Promise in numbers how fresh and how right each result is. Say when you would switch the board off.

The form ends with five objections, from "One Postgres can do all of this" to "Next year we have 50 times as many parcels. What breaks first?" **Answer them twice:** now, and at the end, then each with a number from your own run or cost sheet. Keep both versions. If an objection wins, change the design.

## 3. Write down the definitions

**Grain** means: what one row stands for. Write it before the SQL.

| Table | One row is | Time that decides the day |
|---|---|---|
| `fct_orders` | one order | `ordered_on` |
| `fct_scans` | one scan, however often it was sent | `event_time` |
| `dim_customer` | one customer in one city for one period | `valid_from`, `valid_to` |
| `order_rows.json` | one order, as known when it was placed | `ordered_at` |

And one definition for the shared number:

> **Delivered parcels per hour:** the number of different `event_id`s with kind `delivered`, by the hour of `event_time`, in UTC.

Three choices hide in that sentence. "Different" means that a scan sent twice counts once. "`event_time`" means the hour when it happened, not the hour when we heard. "UTC" means that the owner's day in London is shifted by an hour in summer.

The city of an order is the city **on the day of the order**. A customer who moves in February must not change the January report.

## 4. The contract

The delivery company sends scans. The contract says what we accept and what happens to the rest.

| Rule | If it is broken |
|---|---|
| Each scan has exactly our six columns | the whole day stops |
| `kind` is packed, shipped or delivered | the row is set aside |
| `order_id` exists in the orders | the row is set aside |
| `value` is 1 | the row is set aside |
| `event_time` is not after `arrival_time` | the row is set aside |

The last rule matters most on the fast path. A phone whose clock is a year ahead would push the watermark a year forward. Every open window would close, and all later scans would count as late. So **both** paths go through the same function, `check_scans`.

`make` builds the source system and plants four bad scans, one for each row rule. The files in `work/derived/rejected/` must hold those four and nothing else.

> Run it yourself: `python code/final_project/project.py make`, then `python code/final_project/project.py run`

The run covers 1 January to 28 February 2026, one day at a time.

## 5. Four tasks a day

| Task | Waits for | What it does |
|---|---|---|
| `land` | nothing | checks the scans that **arrived** that day and replaces that day in the lake |
| `build` | `land` | builds a new warehouse file, then swaps it in |
| `compare` | `build` | plays the fast path and compares it with the warehouse |
| `order_rows` | `build` | writes one row per order |

We land by arrival day because that set never changes: whatever arrived on the 14th is fixed once the 14th is over. A scan that happened on the 12th and arrived on the 14th lands on the 14th, and the build puts it in its true hour. Yesterday's report may therefore change.

Each task is safe to run twice, for a different reason:

- `land` **replaces** the rows with that `landed_on`. It never appends.
- `build` never edits the live file. It fills `warehouse.new.db`, checks that the money equals the source to the penny, and then calls `os.replace`. A reader sees the old file or the new one, never half of one.
- The two others rewrite small files in the same way.

Building everything again each day sounds wasteful, but no old state can go wrong. Move to a partial build when you have measured that the full one takes too long.

The fast path is a **replay**: each night we send the log through `tumbling` in arrival order and get what the board would have shown. A real stream job keeps its windows in memory and saves them with its position in the log, as in lesson 3.38. Keeping such a job alive is extra work, and it belongs in your cost sheet.

## 6. Make the two paths agree

For each kind and hour there are three numbers: `batch` from the warehouse, `live` from the windows, and `late`, the scans that missed their window. The check is

$$
\text{unexplained} = \text{batch} - \text{live} - \text{late}
$$

**By hand.** Delivered scans, in the order they arrive, with a wait of 30 minutes:

| Scan | Happened | Arrived | What the stream does |
|---|---|---|---|
| A | 09:05 | 09:06 | counts it in the 09 window |
| B | 09:40 | 09:41 | counts it in the 09 window |
| C | 10:35 | 10:36 | counts it in the 10 window; the watermark is now 10:05, so 09 closes with **2** |
| D | 09:50 | 10:50 | too late, goes to the late list |
| B again | 09:40 | 10:55 | dropped, same `event_id` |

The warehouse has A, B and D in hour 09, so batch is 3. Live is 2 and late is 1. Then $3 - 2 - 1 = 0$: explained. If the stream had counted B twice, live would be 3 and unexplained would be $3 - 3 - 1 = -1$. If it had lost D without listing it, unexplained would be 1.

One warning: a double count and a lost scan in the same hour cancel out. Comparing the sets of `event_id`s would catch it.

If any hour is unexplained, the task fails, and so does the day. Explained differences go to `comparison.json`.

### Choose the wait

A longer wait gives fewer late scans and an older board. Choose on January and check on February, so that you do not judge the choice on the data that made it.

> Run it yourself: `python code/final_project/project.py waits --month 2026-01`, then the same with `2026-02`

If 120 minutes barely beats 30, the extra delay buys nothing. If even 120 leaves many scans late, waiting is the wrong tool: show the early number, and let the nightly build correct it. If February looks much worse, say so, and do not choose again.

If you want another wait, change `WAIT_MINUTES` in `shop_pipeline.py` and use `run --again`.

## 7. Kill it

> Run it yourself: `python code/final_project/project.py crash`

The test makes a calm run of five days. Then, for each of eight points, it starts from a fresh copy, kills the program on the third day with `os._exit` (no clean-up), and runs it again. At the end it compares one hash over the lake, the warehouse, the board and the order rows.

`killed=False` means that the stop never happened, so that line proves nothing. `same_result=False` means that a second run is not safe.

**Then break it on purpose.** In `land`, change the condition to `lambda r: False`. Now each run adds its rows without removing the old ones. The test must fail for the points after the lake is written, and pass for `land:start`, where nothing was written yet. Then put the line back.

This does not cover a lost disk, or two programs writing at once.

**Backfill.** Run three old days again and compare the hash:

```bash
python code/final_project/project.py fingerprint
python code/final_project/project.py run --first 2026-01-10 --last 2026-01-12 --again
python code/final_project/project.py fingerprint
```

The two hashes must be equal. The easy mistake is to build the warehouse "up to the day of this run": a backfill of 12 January would then throw away everything after it. The function `landed` avoids that.

## 8. Remove one customer

A customer writes: delete my data. In the EU, [Article 17 of the GDPR](https://gdpr-info.eu/art-17-gdpr/) (read on 23 December 2026) gives people this right, with exceptions, such as when a law requires you to keep the data. Which rows you must keep is a question for a lawyer.

The first defence is to copy less. Our lake and warehouse never receive names or e-mail addresses, because no report needs them.

> Run it yourself: `python code/final_project/project.py remove --customer 17`

The steps:

1. **Search first.** The search must find the customer *before* the removal. A search that never finds anything would also "pass" at the end.
2. **Change the source.** Delete the customer and their moves. Keep the orders, but empty their `customer_id`, so that they look like guest orders. Otherwise the next build brings the person back.
3. **`VACUUM` the database.** SQLite marks deleted rows as free space and does not usually erase them. [Its documentation](https://sqlite.org/lang_vacuum.html) (read on 23 December 2026) says that `VACUUM` cleans out the traces.
4. **Delete `derived/` and rebuild.** Old snapshots go with it. A table format keeps old files on purpose, so a delete in the newest snapshot is not enough (lesson 3.31).
5. **Search again,** in the bytes of every file for the e-mail address, and in every table for the number.

Before and after, run `SELECT city, SUM(value_pence) FROM fct_orders GROUP BY city` on `work/derived/warehouse.db`. The total must stay the same. The cities **will** change, because those orders move to "unknown".

An order number may still lead to a person if another system keeps the link, so this is not full anonymity. And the search sees only this folder, not backups, exports or somebody's laptop.

If your scan log deletes old scans, the lake is the only copy. Then rewrite the lake instead of throwing it away.

## 9. The cost sheet

Every price is an input in `prices.json`. The values there are **examples**. Put in your own and note where each came from.

Take a machine at \$0.20 an hour, a person at \$40 an hour, 30 days in a month, and 50 GB of storage at \$0.02 per GB, which is \$1.00.

- **Nightly only.** The machine works a quarter of an hour a day: $0.25 \times 30 \times 0.20 = \$1.50$. A person spends 2 hours a month: \$80. Total $1.50 + 1.00 + 80 = \$82.50$.
- **Nightly, and a count every 10 minutes.** That is 144 counts a day. At one minute each, 2.4 hours. With the nightly quarter: $2.65 \times 30 \times 0.20 = \$15.90$. A person: 3 hours, \$120. Total \$136.90.
- **Nightly, and a stream.** The stream runs all day: $24.25 \times 30 \times 0.20 = \$145.50$. A person: 8 hours, \$320. Total \$466.50.

Here the stream costs $466.50 - 136.90 = \$329.60$ a month more than the 10-minute count, and most of that, \$200, is people. The hours are the weakest guess in the sheet. Ask at how many hours your decision would change.

> Run it yourself: `python code/final_project/project.py cost`

### Argue it

Write half a page: stream, count every few minutes, or nightly only. Use sections 2 and 6 and the sheet above.

A stream is a good answer when an action must follow within a minute or two, or when one count over the table is too heavy for the source. "Not needed" can earn full marks.

## 10. One row per order, without the future

The last output is for the people who build models. It has one row per order, and one rule: **use only what was known at the moment of the order.**

Four traps:

- **Status.** The orders table holds the status of *today*. "Cancelled" may have been written a week after the order. We leave it out.
- **Earlier orders.** Count orders with `ordered_at` strictly before this one. An order must not count itself.
- **Earlier deliveries.** Use `arrival_time`, not `event_time`. A parcel delivered at 14:00 whose scan arrived at 18:00 was not known at 15:00.
- **City.** `as_of` gives the city on the day of the order, not the present one.

> Run it yourself: `python code/final_project/project.py future`

The test takes each order, throws away everything that came after it, and builds its row again. A row that differs used the future.

To see it work, let `rows_at_order_time` count every earlier order that was *ever* delivered. Then try the smaller mistake: `event_time` in place of `arrival_time`. It touches only orders placed between a delivery and its scan, so expect far fewer rows, perhaps none.

The test has a blind spot. If you add `status`, it reports nothing, because the source keeps only the newest value and both builds read the same one. No test finds a leak in a column that has no history. City has a smaller gap: a move has a date but no time, so we cannot order it against an order on the same day.

Course 4 takes over here, with lesson 4.3 (Splits and leakage). Course 10 does the same for a model in use, in lesson 10.13 (The join that must not see the future).

## 11. Something breaks

The project's own checks will not see this fault. Its two paths read the same source, so both can be wrong together.

**1. Write your checks first.** `check(day, work)` in `checks.py` returns a list of alarm texts for one day. At most five rules, which read only what the pipeline wrote. The example is not enough: what is always true of each result on a good day?

**2. Count the false alarms** of 59 nights without a fault.

> Run it yourself: `python code/final_project/incident.py calm`

With more than two alarms, change the rules now. Then leave `checks.py` alone until the review. Leave `shop_pipeline.py` alone too: `calm` also stores the fingerprint that your repair must reach. If you change the pipeline, run `calm` again.

**3. Plant a fault.** Let somebody else choose the seed, any whole number. If you are alone, take 1.

> Run it yourself: `python code/final_project/incident.py plant --seed 1`

You get a new shop in `code/final_project/incident/shop/`. One fault lasts three days, and every night is green. The command prints your alarms. If none, you only have a call from the owner: "Something looks odd."

**4. Lead the incident,** in the order of 3.40.

- Copy the folder `shop` first, because the repair overwrites the evidence.
- Write the message to the readers *before* you know the cause: four lines.
- Then search. Which results are wrong, from which day to which, and which are right? You may read all of `shop`, source included.
- Write down two possible causes, and look for evidence that separates them.

Do not compare with the healthy shop in `work/`: real life has none. And `plant` replaces the shop, so wait for the review.

**5. Repair it.** The sender delivers a `DAY` again, and you run it again:

```bash
python code/final_project/incident.py resend --first DAY --last DAY
python code/final_project/project.py run --work code/final_project/incident/shop --first DAY --last DAY --again
```

Go **one day at a time, oldest first**: both commands for one day, then both for the next. If you ask for all days at once, `compare` may stop the run. Say why. (The way out: run each day alone, also after a failure, then all once more.)

**6. Score it.**

> Run it yourself: `python code/final_project/incident.py score --help`

You name the source, what happened to its rows, the first and last day (for scans, the day of arrival), and the cause in one sentence. `score` says which parts are right, compares the fingerprint with the calm run, and counts your tries. Hand in `incident/game.json` with the report: it holds them.

**7. Write the review,** one page, as in 3.40. Name **one** change that would have shown the fault earlier. If it is a rule, add it, run `calm` and the same `plant` again, and see when the alarm comes.

<details>
<summary><b>For the person who marks. Do not open this while you are still searching.</b></summary>

`python code/final_project/incident.py answer --seed 1` prints the cause, the days, the evidence and the wrong results. The tries are in `game.json`. `score` cannot read the sentence with the cause, so judge it yourself.
</details>

## 12. Mark your own work

One point for each line that you can **show**.

**Meaning**
1. Every table has its grain in one sentence.
2. "Delivered parcels per hour" is defined once, and both paths follow it.
3. The contract says what stops the day and what is set aside.
4. All four planted scans were set aside, and nothing else was.

**Agreement**

5. Unexplained differences are 0, or each one is listed with its cause.
6. The wait was chosen on one month and checked on another.
7. The warehouse equals the source to the penny.

**Failure**

8. All eight stops were real, and each second run gave the same result.
9. You broke the code on purpose, and the test caught it.
10. A backfill of three old days left the hash unchanged.

**Care**

11. The search found the customer before, and nothing after.
12. The report names the copies that the search cannot see.
13. `future` finds no changed row, and the report names the columns you left out.

**Judgement**

14. The report names a person, an action and a number of minutes.
15. Your cost sheet compares three designs with your own inputs, people included.
16. A stranger rebuilt the project from your notes.

**Design and incident**

17. The design was written before the first run, and each second answer has a number of your own.
18. Your checks gave at most two alarms on the calm days, and that number is in the report.
19. The alarm came on the first or second bad day, or the review names a check that would have, and you tested it.
20. Cause, first and last day are right, and the repaired fingerprint equals the calm one.

**17 to 20:** ready to show. **12 to 16:** good, now close the gaps. **Below 12:** go back to the first line you missed. Lines 5, 8, 11, 17 and 20 are required, because without them nobody should trust the tables.

For line 16, give someone the folder and stay silent. Each question is a missing line in your notes.

## 13. Go further

- **Correct the board.** Keep each window open after it is first shown, and publish a second number.
- **Move one part to a real tool.** Put the log in Kafka, or the lake in Iceberg. Keep `crash` and `future` as your tests.

## Summary

- Two speeds can share one log, one contract and one definition. Explain each difference every night.
- Replace a day, or build a new file and swap it. Prove it by killing the program.
- Removing a person includes the source, old snapshots and unused pages.
- A fast number is worth its cost only if someone acts on it in time.

This is the end of the course. You can design a data system, defend it with your own numbers, and repair it when it breaks. Course 4 starts from here, with lesson 4.2 (What a model has to beat).
