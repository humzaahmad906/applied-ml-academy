# 3.38 Windows, Late Events and State

"How many parcels did we deliver between 10 and 11?" In a daily table this is a simple GROUP BY. In a stream it hides a hard question: **when do you know that all the parcels of that hour have arrived?** You never know for sure. This lesson gives a useful answer anyway, and corrects it later.

By the end you will be able to:

- count events in windows by the time they happened, not the time they arrived
- choose a waiting time from data and say what it costs
- restart a job that has a memory, without losing or repeating a count
- compute "how many in the last ten minutes" for a model, without looking into the future

**You need:** offsets and repeated records from [lesson 3.37](37-the-log.md), and time zones from [lesson 3.11](../beginner/11-dates-and-time-series.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/windows_lab.py`](../code/windows_lab.py).

## 1. The problem

A driver of Mossgate Plants delivers 40 parcels between 10:05 and 10:50, in a village without mobile network. The phone stores the scans and sends them all at 13:10.

The simple program counts each scan when it arrives. So the hour from 10 to 11 is 40 parcels too low, and the hour from 13 to 14 is 40 too high. The total for the day is right, so nobody notices.

Every event has two times:

- **Event time:** when it happened. The phone writes it into the scan.
- **Arrival time:** when our program sees it.

A question about the business is nearly always about event time. But at 11:00 the program cannot know that 40 scans are sitting in a phone.

## 2. Three kinds of window

A stream has no end, so a total over "everything" is never finished. We cut time into pieces, called **windows**.

| Window | Meaning | Example |
|---|---|---|
| **Tumbling** | fixed length, one after the other. Each event is in exactly one | parcels per hour |
| **Sliding** | fixed length, starting more often than its length. An event is in several | the last 60 minutes, every 15 minutes: each event is in 4 windows |
| **Session** | activity with no long gap in it. The length is not fixed | one visit to the shop, which ends after 30 quiet minutes |

A window includes its start and not its end. An event at exactly minute 10 belongs to 10 to 20.

To find the tumbling window of an event, subtract the remainder. With 10-minute windows, minute 17 gives $17 - (17 \bmod 10) = 10$, so the window starts at 10.

Sessions have a surprise. Take a gap limit of 6 minutes and events at minutes 3 and 12. The gap is 9, so they are two sessions. Now a late event from minute 8 arrives. The gaps are 5 and 4, and the two sessions become one. **A late event can change how many windows there are.** The rest of the lesson uses tumbling windows.

## 3. The watermark: a guess with a number

We need a rule that says "this window is probably complete". The common one is the **watermark**:

$$
\text{watermark} = \text{highest event time seen} - \text{waiting time}
$$

Read it as a statement: "I do not expect any more events from before this moment." When the watermark reaches the end of a window, the window closes and its result is sent. The clock on the wall is not in this formula. Time moves forward only when events do.

### By hand

Windows of 10 minutes, and a waiting time of 5. Seven events arrive in this order:

| Arrives | Event minute | Value | Highest so far | Watermark | What happens |
|---|---|---|---|---|---|
| 1st | 3 | 2 | 3 | -2 | window 0 to 10 holds 2 |
| 2nd | 8 | 1 | 8 | 3 | holds 3 |
| 3rd | 12 | 4 | 12 | 7 | window 10 to 20 holds 4 |
| 4th | 7 | 3 | 12 | 7 | out of order, but in time: 0 to 10 holds 6 |
| 5th | 17 | 2 | 17 | 12 | 10 to 20 holds 6. Watermark passed 10: **0 to 10 closes with 6** |
| 6th | 9 | 5 | 17 | 12 | its window is closed: **late** |
| 7th | 26 | 1 | 26 | 21 | **10 to 20 closes with 6** |

![The events, and the watermark climbing behind them](../images/watermark.svg)

The 4th event came after minute 12 and was still counted, because of the waiting time. The 6th was too late. The true sum of the first window is $2 + 1 + 3 + 5 = 11$, and we sent 6.

The watermark is **a guess, not a promise**. No waiting time is safe against a phone that stays in a drawer for a week.

## 4. What to do with a late event

You have three choices:

1. **Drop it and count it.** A job that drops silently looks healthy while it loses data.
2. **Correct the result.** Keep the closed window in memory a little longer. When a late event comes, add it and send the row again.
3. **Set it aside** and let a nightly batch job repair the day.

Try the second one. Keep each window 10 minutes longer, so window 0 to 10 is forgotten when the watermark reaches 20. The 6th event arrives at watermark 12. So 5 is added, and a second row is sent: 0 to 10 has 11.

Now there are two rows for one window. In a list they add up to $6 + 11$, for a window that is worth 11. The result must be **written by key**, with the window start as the key, so that the second row replaces the first. That is the upsert of [lesson 3.6](../beginner/06-writing-and-transactions.md).

**Waiting has a price.** A long wait gives fewer late events, but the result comes later and more windows stay in memory. The right wait depends on the use. A screen in the warehouse needs a number now and can be corrected. An invoice to the courier is sent once, so it should come from the nightly batch.

## 5. Build it

The class keeps three things: the highest event time, the open windows, and the ids that it has seen. This is the part that takes an event:

```python
def add(self, event):
    """Take one event. Return (rows to send, late events)."""
    if event["event_id"] in self.seen:
        return [], []
    self.seen.add(event["event_id"])
    t = seconds(event["event_time"])
    start = t - t % self.size
    if self.top is not None and start + self.size + self.keep <= self.top - self.wait:
        return [], [event]
    window = self.windows.setdefault(start, [0, 0, False])
    window[0] += event["value"]
    window[1] += 1
    rows = [self._row(start)] if window[2] else []      # a correction
    self.top = t if self.top is None else max(self.top, t)
    return rows + self._close(self.top - self.wait), []
```

Three details:

- The repeat check comes first. A scan that was sent twice must not be reported as late the second time.
- `self.top` uses `max`, because a watermark never goes back.
- The third field of a window says whether it was sent already.

`tumbling(events, size_s, wait_s)` runs a whole list through this class. It returns the windows and the late events. At the end it closes everything.

**A check you can always do.** Put the late events into their windows. Now you must have exactly the batch count, with each id counted once. The final project uses this check every night.

## 6. State: the job has a memory

The open windows and the ids live in memory. This is the **state** of the job, and it brings two problems.

### It must survive a crash

A **checkpoint** is a copy of the state on disk. After a crash the job loads it and goes on. The important rule: **save the state and the input position together.**

In the example, after the 4th event the state is: window 0 to 10 holds 6, window 10 to 20 holds 4. The next input is the 5th event. We save all of this. The job handles the 5th event, sends "0 to 10 has 6", and crashes during the 6th.

After the restart it loads the checkpoint, reads the 5th event again, gets 6 for window 10 to 20, and closes window 0 to 10 with 6. The state is right.

Now save them separately, and let the crash leave an old state with a new position. The state is from after the 2nd event (0 to 10 holds 3), and the position says "next is the 5th". Events 3 and 4 are never read again. Window 0 to 10 closes with 3, and window 10 to 20 with 2. The right numbers were 6 and 6.

The lab writes both into one file and moves it into place with one rename:

```python
with temporary.open("w") as f:
    json.dump({"position": position, "state": job.state()}, f)
    f.flush()
    os.fsync(f.fileno())
os.replace(temporary, path)
```

**One gap is left.** "0 to 10 has 6" was sent *twice*, before the crash and after it. A checkpoint makes the state right. It does not take back what has left the job. In a table written by key this does no harm. In a list it is a repeat. Flink's documentation [says the same](https://nightlies.apache.org/flink/flink-docs-stable/docs/learn-flink/fault_tolerance/): to have each event count once from end to end, the source must be able to replay, and the output must be transactional or safe to repeat (checked 23 December 2026).

### It must not grow for ever

Only a few windows are open at a time. But the ids of all events pile up. At 200 events per second, seven days of ids are $200 \times 604{,}800 = 120{,}960{,}000$. If one id takes 16 bytes, that is about 1.9 GB, before the memory that the set itself needs.

So ids need an expiry time, and a repeat that arrives after it may be counted twice. Our `tumbling` never forgets an id. That is fine for a year of a small shop, and wrong for a job that runs for ever. Ask of every piece of state: **what removes it?**

## 7. The lab: how long should we wait?

> Run it yourself: `python code/windows_lab.py`

**What is compared.** Waiting times of 0, 5, 30 and 120 minutes, for the number of delivery scans per hour. The baseline is counting by arrival time.

**The data.** `make_events` from the shared shop data. Some scans come out of order, a few come hours later, and a few are sent twice. The delays are invented, so the *result* is about this data only.

**The truth** is the batch count: all events in hand, each id once, sorted into hours by event time.

**How it stays honest.** The rule is fixed before looking: take the shortest wait at which at most 2 in 100 scans come too late. We choose on the events from January to June, and check the chosen wait on the events from July on. A wait is always chosen on the past and used on the future.

**The scores,** for each wait:

- the share of scans that came too late
- the share of hours whose first result was wrong
- the median number of minutes between the end of a window and its result

How to read them:

- The first two should fall as the wait grows, and the third should rise.
- One late scan makes a whole hour wrong, so few late scans can mean many wrong hours.
- Look at the delay with a wait of 0. A window closes only when a *newer* event arrives, and a small shop has quiet times. That part of the delay has nothing to do with your setting.
- If the chosen wait misses more than 2 in 100 from July on, it failed the check. Say so, and do not choose again on the later months.
- If no wait keeps the limit, take a short wait and send corrections.

The second part of the lab stops a job before each of 200 events, starts it again from its checkpoint, and compares the result with a run that was never stopped. The table written by key should be right at every crash point. The plain list should not be.

## 8. A count over the last ten minutes, for a model

So far people read the results. Now a model does. A payment is about to be made, and a fraud model wants to know: **how many attempts did this card make in the last ten minutes?** A number like this, given to a model as input, is called a **feature**. Because it changes with every event, it is a **streaming feature**.

### Why the tumbling window is wrong here

Attempts by one card at 10:00, 10:04, 10:09, and now a new one at 10:12. How many came in the ten minutes before it?

- From 10:02 up to 10:12 there are two: 10:04 and 10:09.
- The tumbling window that contains 10:12 started at 10:10. It holds **zero** earlier attempts.

The model needs a window that ends *now*. So we keep the recent times for each card and count when we are asked:

```python
def add(self, key, t):
    insort(self.times[key], t)                          # events may arrive out of order

def count(self, key, now):
    """Events with now - span <= time < now."""
    times = self.times[key]
    del times[:bisect_left(times, now - self.span)]
    return bisect_left(times, now)
```

`insort` puts a time into a sorted list, and `bisect_left` finds a place in it quickly. The attempt being judged is not counted, because `now` is excluded. You may include it, but do the same in training.

**The memory.** Take 50,000 active cards with 3 attempts each and 8 bytes per time. That is 1.2 MB of times. If a key can have thousands of events, keep one counter per minute instead. The price is accuracy at the old edge, where up to a minute of events is counted wrongly. In both versions, remove keys that have gone quiet. Our small class does not do this.

### No time to wait

A report may wait for late events. A payment cannot, so the model gets the count **as known now**, with late events missing. That is acceptable, if the training data has the same gap. Suppose the attempt of 10:09 was made on a slow line and arrived at 10:13:

| Question at 10:12 | Count |
|---|---|
| What the live job knew | 1 (only 10:04) |
| What a query on event times says a month later | 2 (10:04 and 10:09) |

A training table built with the second query contains facts that nobody had at that moment. The model can look better in the test than it will be in use. The correct query needs both times: `event_time` inside the ten minutes, **and** `arrival_time <= now`. It is the "known then" of [lesson 3.19](../intermediate/19-history-and-as-of.md).

Two ways to get this right:

- **Replay.** Read the log in order of arrival, through the same code that runs live. In the lab `counts_as_known` does this and `counts_with_hindsight` does the careless version. It works for old data and for new ideas, if you stored the arrival time.
- **Write it down.** Save the value that the live model received, next to its prediction. But a new feature has no history until you have waited for it.

Do the second from the first day, and use it to test the first: replay a day and compare the counts with the saved ones. If they differ often, find out why before you train.

See also lesson 4.3 (Splits and leakage), lesson 10.14 (Same name, different number), and lesson 10.31 (Do you need a feature store?), which says when a model needs values this fresh. First test whether a count from last night does nearly as well. It costs much less to run.

## 9. Where it breaks

### A clock in the future

One phone has its year set wrong and sends a scan from 2031. The highest event time jumps to 2031, and it never goes back. Every open window closes at once, and **every event after it is late**. One bad record stops the count without an error.

The cure is a check at the door. `split_future` sets aside each event that is more than two minutes ahead of its arrival, in the quarantine of [lesson 3.24](../intermediate/24-data-quality-and-contracts.md).

### A partition that goes quiet

Each partition gets its own watermark, and the job uses the **lowest**. If one partition has reached minute 26 and another minute 8, with a wait of 5 the watermark is $\min(21, 3) = 3$.

Now the second one goes quiet for the night. Its watermark stays at 3, and no window closes for anybody. Systems have an **idle timeout** for this: a partition without events for some time is left out of the minimum. In Flink SQL it is off [by default](https://nightlies.apache.org/flink/flink-docs-stable/docs/dev/table/config/) (`table.exec.source.idle-timeout`, checked 23 December 2026). The price is that when the partition wakes up and sends old events, they may be late.

Why not one highest time for all partitions together? In a replay, the program may read a whole day from partition 0 before it starts partition 1. Then all of partition 1 would be late.

### Delays that change

A new app version may send scans in groups of 50. Plot the share of late events per day, and choose the wait again when it moves.

## 10. The real tool

Apache Flink does this for large streams. It keeps the state on many machines and takes matching checkpoints of all of them. This is our example in its SQL, checked against the documentation of version 2.4 and not run:

```sql
CREATE TABLE scans (
    event_id   BIGINT,
    event_time TIMESTAMP_LTZ(3),
    `value`    INT,
    WATERMARK FOR event_time AS event_time - INTERVAL '5' MINUTE
) WITH (
    'connector' = 'kafka',
    'topic' = 'scans',
    'properties.bootstrap.servers' = 'localhost:9092',
    'scan.startup.mode' = 'earliest-offset',
    'format' = 'json',
    'json.timestamp-format.standard' = 'ISO-8601'
);

SELECT window_start, window_end, SUM(`value`) AS total
FROM TUMBLE(TABLE scans, DESCRIPTOR(event_time), INTERVAL '10' MINUTES)
GROUP BY window_start, window_end;
```

`WATERMARK FOR` holds the waiting time, and `TUMBLE` cuts the windows. Two things are missing: this query does not remove repeated ids, and late events are [dropped by default](https://nightlies.apache.org/flink/flink-docs-stable/docs/dev/datastream/operators/windows/).

Older examples write `GROUP BY TUMBLE(event_time, ...)`, which is [deprecated](https://nightlies.apache.org/flink/flink-docs-stable/docs/sql/reference/queries/window-agg/).

The count for a model is a window that ends at each row:

```sql
SELECT card_id, attempt_time,
       COUNT(*) OVER (
           PARTITION BY card_id ORDER BY attempt_time
           RANGE BETWEEN INTERVAL '10' MINUTE PRECEDING AND CURRENT ROW
       ) AS attempts_10m
FROM attempts;
```

It includes the current attempt, so it is one higher than our count. It is also complete only after the watermark has passed, so the waiting time is added to the answer.

You may also meet **ksqlDB**, which runs SQL over Kafka topics. Its maker still supports it, but [recommends Flink for new work](https://docs.confluent.io/platform/current/ksqldb/overview.html) (checked 23 December 2026).

### Who answers the screen? Real-time stores

The job writes its windows somewhere, and a screen reads them. If the questions are known, the table in Postgres that you write by key is enough. It becomes hard when thousands of users ask *different* questions about events from a minute ago: my deliveries, by van, for the last six hours. A warehouse takes seconds to answer and charges for each question or minute. Postgres must read too many rows.

**ClickHouse**, **[Apache Druid](https://druid.apache.org/docs/latest/design/)** and **[Apache Pinot](https://docs.pinot.apache.org/)** are made for this. They are column stores (lesson 3.28) that take in a stream all the time, keep rows sorted by the columns you filter on, and can add up **while loading**. That last part has a trap. Suppose ClickHouse keeps totals per hour, and two batches arrive for the hour from 10 to 11, with 30 and 12 scans. Each batch leaves its own small sum. They are joined later, in the background. If you read the row for 10 o'clock too early, you find two rows, 30 and 12. So the query must still [group and add](https://clickhouse.com/docs/materialized-view/incremental-materialized-view): $30 + 12 = 42$. It is the local adding of lesson 3.29 again.

They are weak where Postgres is strong. Druid's own page says that streaming updates of existing records are not supported, and that joining two large fact tables is a poor fit (pages checked 23 December 2026). A scan sent twice is counted twice, unless you plan for it. Use one when many people wait for fresh answers. For ten colleagues with a dashboard, the warehouse is enough.

### Two paths or one: Lambda and Kappa

Section 4 let a nightly batch job repair the live numbers. A system with a fast path and an exact batch path side by side is called the **Lambda architecture**. The reader sees batch results up to last night, plus the stream since then. Its weak point is that every rule exists twice. If "delivered" changes its meaning, someone must change two programs, and the screen jumps at midnight when they disagree.

The **Kappa architecture** keeps only the stream. The name and [the idea](https://www.oreilly.com/radar/questioning-the-lambda-architecture/) come from Jay Kreps (2014). To correct the past, start a second copy of the job with the new code at the beginning of the log, let it write to a new table, and switch the readers when it has caught up. One program, but the log must reach back far enough. Lesson 3.37 worked out 121 GB for 7 days. A full year is $121 / 7 \times 365 \approx 6{,}300$ GB for one copy, and the replay must read all of it.

![Lambda with a stream program and a batch program, and Kappa with one program that is started again from the beginning of the log](../images/lambda-and-kappa.svg)

Lambda pays with two programs, Kappa pays with a long log.

Choose by the size of the correction. If you repair only the last few days, one path with a longer retention is simpler. If finance needs an exact figure from the payment provider anyway, you have a batch path already, so use it to check the stream. The final project does that.

**Do you need it?** A job with state must run day and night, and somebody must repair it. If the board may be ten minutes old, run a scheduled query over the last two days of scans, grouped by event time. It counts late events without any watermark, because it counts everything again. Start there, and move to a stream when the delay costs more than the work.

## Exercises

**1. By hand.** Repeat the table in section 3 with a waiting time of 8 minutes. Which windows close, when, and with what? (Answer: the watermarks are -5, 0, 4, 4, 9, 9, 18. Window 0 to 10 closes after the 7th event with 11, so nothing is late. Window 10 to 20 is still open and holds 6.)

**2. Sliding windows.** Windows are 10 minutes long and start every 5 minutes. In which windows is an event at minute 17? Write `sliding_starts(t, size, step)`. (Answer: 10 to 20 and 15 to 25. Begin at `t - t % step` and go back by `step` while `start + size > t`.)

**3. Forget the ids.** Change `Tumbling` so that it removes an id once the watermark has passed the event's time by `remember_s`. What does the job do with a repeat that comes later? (Answer: it no longer knows it as a repeat. If its window is already forgotten, it is reported as late. If `remember_s` is shorter than the window plus `keep_s`, it can be counted twice. So make it at least that long, and remove repeats again wherever late events are repaired.)

**4. Known then.** A card has attempts (event minute, arrival minute): (1, 1), (5, 14), (8, 9), (13, 13). The model asks at minute 13, before the last attempt is counted. What is the ten-minute count as known then, and with hindsight? (Answer: the range is 3 to 13. As known, only the event of minute 8, so 1. With hindsight, minutes 5 and 8, so 2.)

## Check yourself

<details>
<summary>The watermark is 12. Does that mean no event from before minute 12 will come?</summary>

No. It means that we have decided not to wait for one. An event from minute 9 can still arrive, and then it is late.
</details>

<details>
<summary>Why must the input position be inside the checkpoint?</summary>

The state is the result of all events up to one position. With an older position, events are added again. With a newer one, events are skipped.
</details>

<details>
<summary>A fraud model was excellent in the test and is weak in use. Its best feature is a ten-minute count. What do you check first?</summary>

How the training values were made. If the query used event time only, it counted events that had not arrived when the prediction was needed.
</details>

## Summary

- Count by event time. Counting by arrival moves events into the wrong hour and keeps the total right, so nobody notices.
- The watermark is the highest event time minus a wait. It is a guess. Choose the wait from data, count what comes too late, and write results by key so that they can be corrected.
- Save state and input position together. Decide for each piece of state what removes it.
- A model needs a window that ends now, and training values that contain only what had arrived by then.

**Next: [3.39 Cost and Speed at Scale](39-cost-and-speed-at-scale.md).** A job that waits for late events runs all day, and somebody pays for it. Next we find out where the money goes, and which saving is worth the work.

## Further reading

- Tyler Akidau, [Streaming 101](https://www.oreilly.com/radar/the-world-beyond-batch-streaming-101/) and [Streaming 102](https://www.oreilly.com/radar/the-world-beyond-batch-streaming-102/). The two times, windows and watermarks in depth.
- Akidau and others, [The Dataflow Model](https://www.vldb.org/pvldb/vol8/p1792-Akidau.pdf) (2015). The paper behind these ideas.
- [Flink: Generating watermarks](https://nightlies.apache.org/flink/flink-docs-stable/docs/dev/datastream/event-time/generating_watermarks/), with a section on idle sources.
