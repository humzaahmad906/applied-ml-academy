# 1.38 Making a Slow Service Fast

A year has passed. 200 people use Spendlog and write 5 purchases a day each, so the table holds 200 × 5 × 365 = 365,000 rows. Then a message comes (an example, like all messages and milliseconds in this lesson):

> **Ben:** The totals take for ever.

A colleague proposes a cache. Another wants a second server. Both could be right. But nobody has measured anything, so nobody knows what "for ever" is, where the time goes, or when we are done.

By the end you will be able to:

- turn a complaint into a number and a target
- find the largest part of a slow request, and work out what a fix can gain before you build it
- make a query read less, and check that with its plan
- say what kept sums, a cache and more workers cost, and when each is worth it
- guard the speed with a test that does not use a clock, and then stop

**You need:** lesson [1.11](../beginner/11-numpy-arrays.md), sections 1 and 2 (profiles, what a fix can gain), [1.26](../intermediate/26-search-stacks-heaps-graphs.md) (halving a sorted list), [1.32](../intermediate/32-a-service-with-a-database.md) and [1.34](../intermediate/34-final-project-spendlog-service.md). **Time:** about 3 hours with the lab.

The code is [`code/slow_service_lab.py`](../code/slow_service_lab.py). It builds the year with made-up purchases and adds a column `person`, which the service of Project 4 does not have yet. Web pages were checked on 24 December 2026.

## 1. Make the complaint a number

Here are 20 requests for totals: 17 took 40 ms, two took 900, and one took 3,000. The mean is

$$
\frac{17 \times 40 + 2 \times 900 + 3000}{20} = \frac{5480}{20} = 274 \text{ ms}
$$

Nobody waited 274 ms. The mean describes no one. So sort the times and count from the fast end:

- The 10th of 20 is 40 ms. Half of the requests took at most this. It is the **median**, or **p50**.
- The 19th of 20 is 900 ms. 95 of 100 requests took at most this. It is the **p95**.

This way of picking a position is called **nearest rank**: multiply the share by the number of values and round up.

```python
def percentile(values, share):
    return sorted(values)[math.ceil(round(share * len(values), 9)) - 1]
```

(The inner `round` removes tiny float errors. In Python, `0.55 * 100` is a little more than 55, and `ceil` alone would make 56 of it.)

Now Ben's message makes sense. Most requests are fine, and some people wait a second or more. Never average the p95 of several hours or servers. Lesson [10.23](../../10-mlops/intermediate/23-the-prediction-log.md) shows why.

### A target, before any work

> 95 of 100 requests for the totals of a month take under 200 ms, with a year of data for 200 people and 4 clients at once, measured on this machine.

It names the share, the time, the amount of data, the load and the place. Leave one out, and two people can measure and both be right. Fix it *now*, because afterwards every result looks good enough, or none does.

Where does 200 come from? From the people who use it, not from what is easy. Ask Ben from which point on it disturbs him, and write down his answer.

## 2. Where does the time go?

The request log of Project 4 has `ms` for each request. It tells you *which* route is slow. Then take one request of that route apart. Say it takes 800 ms:

![The largest part of the request is spent making objects, not reading the table](../images/where-the-time-goes.svg)

| Part | Time |
|---|---|
| read the rows from the table | 300 ms |
| make an `Entry` of each | 420 ms |
| add up | 60 ms |
| the rest: check the request, write the answer | 20 ms |

"Add an index" is the first idea of most people. In this request it can touch only the first part. Even a perfect index, with which reading costs nothing, leaves 800 − 300 = 500 ms. That is 1.6 times faster, and the target is still far away.

If the database adds up, no `Entry` is made and Python adds nothing: 800 − 420 − 60 = 320 ms, 2.5 times faster. This is the sum from lesson 1.11: **what is left when this part is free?** Do it before you build. It takes a minute and can save a week.

Neither of the two reaches 200 ms alone. So we shall need both, or something better.

How do you find the parts in a real program?

1. **A stopwatch around each step**, with `time.perf_counter()`. Good if you know the steps.
2. **`cProfile`** on the function (lesson 1.11), sorted by `tottime`. It also finds steps that you did not think of.
3. **`py-spy`** on the running process, if the slowness shows only there ([the part on running programs](../beginner/11-numpy-arrays.md#which-line-and-a-program-that-is-already-running-optional) in 1.11).

And look at what the log does *not* contain. It measures inside the service. If the log says 40 ms and Ben says three seconds, the time is lost on the way, in his app, or in a line in front of the service. Then no query will help.

## 3. Ask for less

Here is what the route does today. `snapshot()` loads every row for each request, and Python picks the month and adds. We read a year to answer a question about a month.

So compare the ways by the **rows** that each must read. Milliseconds change from machine to machine. Rows do not.

| Way | Rows per request | Rows per day at 2,000 requests |
|---|---|---|
| load all rows, add in Python | 365,000 | 730,000,000 |
| only this month, with an index on `day` | 31,000 | 62,000,000 |
| only this person and month, with an index on (`person`, `day`) | 155 | 310,000 |
| sums kept ready, one row per month and category | 4 | 8,000 |

Work out the middle rows yourself: March has 31 days, so 200 × 5 × 31 = 31,000, and for one person 5 × 31 = 155.

**The third way answers another question.** It gives the totals of one person, not of the whole house. But that is what people want to see. So before you make the big question fast, ask whether anybody needs it. This is often the largest gain, and it needs no clever code.

### What an index does

An **index** is a sorted copy of one or more columns, with a pointer to each row. The database finds the first match by halving, as in lesson 1.26, and then reads its neighbours until the match ends. Lesson [3.25](../../03-data-engineering/intermediate/25-b-tree-indexes.md) shows the inside.

The order of the columns matters. In an index on (`person`, `day`), the 155 purchases of one person in March stand side by side. In an index on (`day`, `person`), March is one block of 31,000 entries, and those of our person are spread all over it. The rule: first the columns that you compare with `=`, then the one with a range.

```sql
CREATE INDEX entry_person_day ON entry (person, day);

SELECT category, SUM(cents) FROM entry
WHERE person = ? AND day >= ? AND day < ?
GROUP BY category
```

### Is the index used?

An index that the query cannot use costs time and gives nothing. So ask the database. Put `EXPLAIN QUERY PLAN` in front of the query, and SQLite [says what it would do](https://www.sqlite.org/eqp.html) without doing it. Look at the first word for each table:

- `SCAN`: it goes through the whole table.
- `SEARCH`: it visits only some of the rows. The index is named behind it, with the columns that it could use.

`USE TEMP B-TREE FOR GROUP BY` may also stand there. The database then collects the groups in a small table of its own. For 155 rows that does not matter.

The usual way to lose an index is to hide the column inside a function. `WHERE substr(day, 1, 7) = '2026-03'` means the same month. But the index is sorted by `day` and not by `substr(day, 1, 7)`, so the plan says `SCAN`. That is one more reason for the two borders from lesson 1.32.

## 4. The price of kept sums

The fourth way reads only 4 rows. Why not take it at once?

Because the truth now stands in two places. A table `month_total` must change **in the same transaction** as the entry:

```python
connection.execute("BEGIN IMMEDIATE")
insert(connection, entry)
connection.execute(
    """INSERT INTO month_total (month, category, cents) VALUES (?, ?, ?)
       ON CONFLICT (month, category) DO UPDATE SET cents = cents + excluded.cents""",
    (month, entry.category, entry.cents),
)
connection.execute("COMMIT")
```

This is not all. You also need:

- **A check that compares.** One query that finds each month and category where the kept sum and the entries disagree (`wrong_sums` in the lab), run every day.
- **A way to count again from the start** (`recount`).
- **An answer for each other way to write.** A correction from food to fun changes two sums. If it moves a purchase to another month, two months change. Next year's import route must know about the table too. Whoever forgets it gets no error, only wrong totals.

| | Query with an index | Kept sums |
|---|---|---|
| Can it be wrong? | no, it reads the entries | yes, if one writer forgets it |
| Work for each write | the index | the index and the sum |
| Extra code | none | a check, a recount, every writer |

**My choice for Spendlog:** the third way, and no kept sums. **What would change my mind:** a page that must add up millions of rows for one answer, measured, after the query has been repaired. Then I would keep sums and run the check every night.

## 5. A cache comes last

A **cache** keeps finished answers for a while. It has the same problem as kept sums, two places for one truth. And often nobody has said how old an answer may be. So answer three questions first.

**How old may it be?** Ann adds a purchase and looks at her totals. If the old total appears, she adds it again. For her own purchases the honest answer is "0 seconds".

**How often would it help?** A cache helps only when the same question comes twice. 200 people who each look at their own month once a day ask 200 different questions. Almost no request finds an answer that is waiting.

**Where does it live?** In the memory of one process, 4 processes have 4 caches. Suppose that Ann does ask twice. The second request reaches the process that knows the answer with a chance of 1 in 4. And clearing the cache in one process leaves the old total in the other three. A shared cache, such as Redis, solves this, and is one more program that can be down.

A cache is right when many people ask the same slow question and an old answer hurts nobody. A price list is a good example. Lesson [11.6](../../11-system-design/beginner/06-caches.md) goes into it.

There is one more danger. A cache in front of a bad query hides it. After each restart the cache is empty, and everybody meets the slow query at the same moment.

## 6. More workers, or a faster query?

Say that each request keeps the processor busy for 800 ms. Then one worker finishes $1 / 0.8 = 1.25$ requests a second.

- **A normal hour** has 1,000 requests, 0.28 a second. The worker is busy for $0.28 \times 0.8 \approx 22\%$ of the time. All is well.
- **On the first of the month** 10,000 come in one hour, 2.78 a second. Each second, $2.78 - 1.25 = 1.53$ more arrive than leave. After ten minutes about $1.53 \times 600 \approx 917$ requests are waiting (with the exact numbers, 1.528 and 600). Then people press the button again, and more arrive.

Ben wrote on the first of the month. On the 15th you would have found nothing.

| | Can do per second | Busy at 2.78 a second |
|---|---|---|
| 1 worker, 800 ms | 1.25 | the line grows without end |
| 4 workers, 800 ms, if each has a processor core of its own | 5 | 56% |
| 1 worker, 20 ms | 50 | 6% |

The faster query beats three more workers. It also leaves room, and it does not send four times as many heavy queries to one database.

And do not plan for 95% busy. Waiting becomes long well before 100%, because requests do not come at even distances. Lesson [11.5](../../11-system-design/beginner/05-queues.md) works that out.

More workers are right when each request is already lean and there are simply many. They are also quick to add, so they can buy you a day while you repair the query. Say aloud that this is what they are for.

## 7. The lab: measure it yourself

First the sums of sections 1 and 6. They need no data:

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest code/slow_service_lab.py percentiles`, then the same with `line`

The next parts need the year. The first one builds it, in a temporary folder, and later ones use it again.

> Run it yourself: the same command with `parts`, then `ways`, `plan`, `writes` and `load`. At the end, `clean` deletes the year.

Before `parts`, write down which part you think is the largest.

| Part | What it does | How to read it |
|---|---|---|
| `parts` | times each step of "load all rows", then shows its profile | behind each step is the time without it. That is the most a repair of this step can gain. Your order may differ from the 800 ms of section 2 |
| `ways` | the four ways, five times each | the rows must be those of section 3. Three house totals must be equal, and the personal ones must equal a plain loop |
| `plan` | the plan of each query, and one with the index forbidden | `SCAN` once, `SEARCH` in the others |
| `writes` | stores 20,000 entries with no index, one, two, and with kept sums, and takes them back | this is the price of sections 3 and 4 |
| `load` | 4 clients at once for each way, 20 requests | compare the p95 with your target, and p50 with "alone" |

**If the ways do not agree, stop.** A fast wrong total is worth nothing. Read these lines before the times.

**What to expect from `load`.** The first way spends much of its time in Python code. Four threads share one Python and take turns (lesson [1.33](../intermediate/33-async-and-streaming.md)), so four clients at once should wait much longer than one alone. In the other ways the work is short, and the difference should be much smaller. If "alone" meets your target and p95 under load does not, you have learned why the target names the load.

Three rules for honest numbers, which the script follows:

1. **Warm up.** The first request reads the file from the disk, the later ones from memory. The script throws the first one away. If your users often meet a cold service, measure that too, and separately.
2. **Several at once.** One request after the other never waits in line.
3. **One change at a time**, on the same data, made from a fixed seed. Otherwise you do not know which change helped.

And what the numbers are **not**: there is no network and no web framework in them. Your laptop is the client and the server at once. 20 requests are few, and their p95 is the second slowest. For a decision, take some hundreds, and send them through the real route. The numbers compare the four ways with each other. They do not promise what Ben will see.

In `writes`, all entries go into one transaction. In the service each purchase has a transaction of its own, and saving that to the disk may cost far more than an index. So measure before you say that an index is "too expensive".

## 8. Keep it fast

In half a year somebody adds a line, and the query reads the whole table again. How would you notice?

A test such as "under 200 ms" is red on a busy day and green on a new laptop. Soon nobody believes it. Test the *reason* for the speed instead: one statement, and no walk through the table.

```python
def test_the_personal_totals_stay_cheap(tmp_path):
    with closing(connect(small_year(tmp_path))) as connection:
        assert count_statements(connection, lambda: one_person(connection, MONTH)) == 1
        steps = plan(connection, PERSON)
        assert any(step.startswith("SEARCH entry") for step in steps)
        assert not any(step.startswith("SCAN entry") for step in steps)
```

It gives the same answer on every machine. `count_statements` is the one from lesson 1.32.

There is a price, and you should know it. SQLite [warns](https://www.sqlite.org/eqp.html) that the text of a plan may change between its versions. So keep such a test for the one or two queries that matter, and look only at the first words. If it turns red after an update of Python, read the plan before you change anything. In other databases, the plan also depends on how full the table is: Postgres may rightly scan a tiny test table (lesson [3.26](../../03-data-engineering/intermediate/26-query-plans-and-joins.md)). There, count the rows that were read, on a table of a fair size.

The clock still has a place: in the log of the running service, where you compare the p95 of this week with the last.

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest pytest -v code/slow_service_lab.py`

## 9. Stop

When the target is met, stop. The next 20 ms may cost as much work as the last 600, and nobody has asked for them. Write a short note into the pull request:

> **Target:** p95 under 200 ms, one year, 200 people, 4 clients.<br>
> **Before:** p50 ..., p95 ... **After:** p50 ..., p95 ... (command, machine, date)<br>
> **Changed:** one query with an index on (`person`, `day`). The plan says `SEARCH`.<br>
> **It costs:** one more index for each write: ... ms for 20,000 entries, measured.<br>
> **Not done:** kept sums, cache, more workers. Look again at a p95 of 150 ms.

The last line is worth the most. It stops the next person from building the cache "to be safe", and it says when the question is open again.

## 10. Where it breaks

- **Measuring with 8 rows.** Every way is fast. Test with a year of data, or with what you expect in a year.
- **Making the 3% part faster.** It is often the part that you know best. Even if it becomes free, 97% remain.
- **An index for each complaint.** Each one takes space and must be changed with every write. An index on (`person`, `day`) also serves queries for `person` alone, so a second one on `person` is waste.
- **Only the page was measured.** The page is faster and saving is slower. Measure both sides.

## Exercises

**1. By hand.** Ten requests took 30, 30, 30, 40, 40, 40, 50, 50, 60 and 2,000 ms. What are the mean, the median and the p95 by nearest rank? What is odd about the p95?

**2. What can it gain?** Reading takes 300 of 800 ms. A new disk makes reading twice as fast. What is the new time, and how many times faster is it?

**3. Capacity.** A request needs 50 ms of processor time. How many workers do you need for 60 requests a second, if none should be more than 60% busy?

**4. Decide.** "Let us add Redis." The p95 is 180 ms, and the target is 200.

**5. Find the lie.** A report says: "The new version is 300% faster." It was measured once, on an empty table. Name three things that you ask for.

<details>
<summary>Answers</summary>

**1.** The sum is 2,370, so the mean is 237 ms. The median is the 5th value, 40 ms. For the p95, 0.95 × 10 = 9.5, rounded up to 10: the 10th value, 2,000 ms. With ten values the p95 is just the slowest one, so a single accident decides it. Collect more.

**2.** Reading falls from 300 to 150, so the total is 650 ms. 800 / 650 ≈ 1.23 times faster.

**3.** Fully busy, one worker does 1 / 0.05 = 20 a second, so 60 a second need 60 × 0.05 = 3 workers. At 60% busy that is 3 / 0.6 = 5 workers, each with a core of its own.

**4.** No. The target is met. Write down the number at which you would look again, and what you would try first. That will be the query, not Redis.

**5.** The size of the data, with a table as full as the real one. Several runs under load, with p50 and p95 before and after. And what it cost the writes. Also ask what "300% faster" means: a quarter of the time, or a third? Give both times instead.

</details>

## Check yourself

<details>
<summary>Why count rows and not only milliseconds?</summary>

Rows are the same on every machine and on every day. They also tell you how the work grows when the table does.
</details>

<details>
<summary>The plan says <code>SEARCH</code>, and the query is still slow. How can that be?</summary>

`SEARCH` says that only some of the rows are visited, not that they are few. The index on `day` finds March quickly and then still reads 31,000 rows.
</details>

<details>
<summary>Kept sums and entries disagree since Tuesday. Which side is right, and what do you look for?</summary>

The entries are right, and the sums can be counted again from them. First look for the writer that forgot the sums, or they will drift again.
</details>

## Summary

- Turn "slow" into p50 and p95, and fix a target with the amount of data, the load and the place.
- Find the largest part. Work out what is left if it becomes free, before you build anything.
- Ask for less: fewer rows, no objects that nobody needs, and the question that people really have.
- Kept sums and caches put the truth in two places. Take them only when a good query is not enough.
- Guard the reason for the speed with a test, write down the numbers, and stop.

**Next: [1.39 When the Service Breaks: Find the Fault](39-when-the-service-breaks.md).** The service is fast on a good day. Next comes a bad day: something is broken, people are waiting, and the log is all you have.

## Further reading

- [EXPLAIN QUERY PLAN](https://www.sqlite.org/eqp.html). All the words that can appear in a plan of SQLite.
- [Query planning](https://www.sqlite.org/queryplanner.html), also from SQLite. Indexes with one and more columns, in pictures.
- [`time.perf_counter`](https://docs.python.org/3/library/time.html#time.perf_counter). The right clock for short times.
- [py-spy](https://github.com/benfred/py-spy). Looks into a running program without a restart or a change in the code.
