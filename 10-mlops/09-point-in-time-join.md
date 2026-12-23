# 10.9 The Join That Must Not See the Future

The pipeline of the last two lessons can now rebuild everything from raw orders. That works while we own the raw data. Then somebody offers us a shortcut: the shop already keeps a customer table, with one row per customer and handy columns such as `last_order` and `spend_90d`. We have old snapshots with labels. We join the two on `customer`, train, and the validation score is the best we have ever seen.

It is also worthless. The customer table holds the values of *today*. Our snapshot of 2 May now says that the customer last ordered on 20 May. The model does not need to predict whether this person bought again. We told it.

By the end you will be able to:

- tell apart when something happened and when your system knew it
- write a join that uses only what was known, in Python, pandas and SQL
- handle rows that arrive late or in the wrong order
- measure how much a careless join flatters your score

**You need:** lesson [10.1](01-a-notebook-is-not-a-product.md) for the snapshots and [10.8](08-when-a-run-fails-halfway.md) for the pipeline around them. **Time:** about 2 hours with the lab.

The code is in [`code/as_of_join_lab.py`](code/as_of_join_lab.py).

## 1. Three ways to join, two of them wrong

Take customer 7. The shop keeps a history of `spend_90d`: each time the number changes, a new row is added.

- On 1 May the value becomes 100. Our system has it the same day.
- On 6 May the customer returns something, and the value falls to 60. The returns desk sends its papers in batches, so our system hears of it on 9 May.

We need this value for three snapshots, on 4, 8 and 10 May.

**The latest value.** Take the last row there is. All three snapshots get 60. The snapshot of 4 May now contains a return that had not happened yet.

**The value by event time.** Take the last row that had *happened* before the snapshot. We get 100, 60, 60. This looks right. But imagine the job really running on 8 May. It reads the table, and the table says 100. The return is still in a tray at the returns desk. A training row with 60 teaches the model from a number that it will never see in that situation.

**The value by known time.** Take the last row that had *arrived* before the snapshot. We get 100, 100, 60. This is what the live job would have read on each of those days.

![Two bars for customer 7. By event time the value changes on 6 May, by known time on 9 May](images/09-two-clocks.svg)

So we need two clocks:

- **Event time:** when it happened in the world.
- **Known time:** when our system could first use it.

Lesson 3.19 (Keeping history) introduced both for reports, under the names valid time and recorded time. A report may choose between them. A training row may not: **filter by known time.** Joining each row with the newest value that was available at that row's own moment is called a **point-in-time join** or **as-of join**. Letting in later information is called **leakage**. Lesson 4.2 (Splits and leakage) shows its other forms.

## 2. Why the second mistake is worse than it looks

The first mistake is loud: a score that is far too good makes people suspicious. The second is quiet: only some rows are wrong, and only by a few days.

How many rows? Suppose a customer's value changes at random moments, $\lambda$ times a day on average, and news takes $d$ days to arrive. A snapshot is wrong if at least one change fell into the last $d$ days before it. For events that come at random at a steady rate, the chance of none in $d$ days is $e^{-\lambda d}$, so

$$
P(\text{wrong}) = 1 - e^{-\lambda d}
$$

With one change every 30 days ($\lambda = 1/30$) and a delay of 3 days:

$$
1 - e^{-3/30} = 1 - 0.905 = 9.5\%
$$

About one row in ten. That would be easy to live with if the rows were chosen by chance, but they are not. They are exactly the customers who did something in the last few days. For a model that asks "will this customer come back soon?", recent activity is likely to be among its most useful information. So the leak sits where the model looks.

The formula also tells you when to stop worrying: if news arrives within a minute, $d$ is tiny and the two clocks are nearly the same.

In use, the damage shows. The model learned to trust "ordered yesterday", but in the live system yesterday's orders are missing. A loyal customer looks quieter than the model expects. That is a form of skew, the subject of lesson 10.10.

## 3. Late, and in the wrong order

There is a trap inside the correct idea. Add a third row to the history of customer 7. A paper order from 3 May was lost in a drawer, and somebody types in on 12 May that the value on 3 May was 40.

| Value | Event time | Known time |
|---|---|---|
| 100 | 1 May | 1 May |
| 60 | 6 May | 9 May |
| 40 | 3 May | 12 May |

What should a snapshot on 15 May get? All three rows are known. The last one to *arrive* says 40. But it describes 3 May, and we already have a newer fact, from 6 May. The right answer is 60.

So the rule has two parts, and each clock has its own job:

1. **Known time decides what you may use.** Keep the rows with `known_time < as_of`.
2. **Event time decides which of them is newest.** Of those rows, take the one with the latest event time.

If two rows have the same event time, the second is a correction of the first. Then the later known time wins.

People often merge these steps into "the last row by known time". On tidy data the result is the same, so no test on tidy data finds the mistake.

### Before, or before and including?

We write `known_time < as_of` and not `<=`. Our snapshot is taken at Monday 00:00, and `snapshot` in lesson 10.1 uses lines with `time < as_of`. An order at exactly 00:00 belongs to the label, not to the features. Whichever sign you choose, use it everywhere. Tools choose for you: `merge_asof` in pandas includes equal times unless you say otherwise.

With whole *days* equal times are common, and then the sign matters a lot. If `known_time` is stored as a date, "9 May" may mean 23:50. A job that ran at 02:00 that night did not have it. Store the time of day, or treat a date as known only from the next day.

## 4. Build it

For one snapshot, we could read the customer's whole history and apply the two rules. That is correct and slow. We would rather use **binary search**: keep the rows sorted by known time, look in the middle, throw away half, and repeat.

But binary search finds the last row by *known* time, which section 3 showed to be wrong. The way out is to clean the history first. A row that arrives when a newer event is already known can never be the answer, on any day. So drop it:

```python
def drop_overtaken(history):
    """Remove each row that was already out of date on the day it arrived."""
    history = history.sort_values(["known_time", "event_time"], ignore_index=True)
    newest_so_far = history.groupby("customer")["event_time"].cummax()
    return history[history["event_time"] >= newest_so_far].reset_index(drop=True)
```

`cummax` is the running maximum: at each row, the largest event time that has arrived so far. For customer 7 the event times in order of arrival are 1, 6 and 3 May. The running maximum is 1, 6, 6. The third row has 3 < 6, so it goes.

After this step, event times never go down as known times go up. So the last row to arrive is also the newest event, and one search answers both rules. The `>=` matters: a correction has the *same* event time as the row it corrects, and must stay.

Now the join itself:

```python
def python_join(snapshots, history):
    """For each snapshot, the newest value among those known before it."""
    times, values = defaultdict(list), defaultdict(list)
    for row in drop_overtaken(history).itertuples():
        times[row.customer].append(row.known_time)
        values[row.customer].append(row.value)
    found = []
    for row in snapshots.itertuples():
        i = bisect_left(times[row.customer], row.as_of)      # how many arrived before as_of
        found.append(values[row.customer][i - 1] if i > 0 else None)
    return found
```

`bisect_left` returns how many known times are strictly smaller than `as_of`. The row just before that position is the answer. If the count is zero, we knew nothing, and the honest result is `None`. Do not fill it with the customer's first later value. That would be the future again.

## 5. The same join with tools

### pandas

`merge_asof` does this search on whole tables:

```python
joined = pd.merge_asof(left, right, left_on="as_of", right_on="known_time",
                       by="customer", allow_exact_matches=False)
```

By default it searches backward, for the last row on the right whose key is less than or equal to the left key. `allow_exact_matches=False` makes that strictly less ([pandas docs](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html), read on 23 December 2026). Four things to know:

- Both tables must be sorted by the time column over the *whole* table, not within each customer.
- It sees one time column on the right. So call `drop_overtaken` first, as our function does. pandas cannot know that you have two clocks.
- The key columns need the same type on both sides. Our orders store `customer` as `Int64`, which allows missing values, and the snapshots as plain `int64`. pandas stops with an error, so the lab changes both to the same type.
- Without the option `tolerance`, a value from two years ago is used without a word. Lesson 10.11 comes back to this.

### SQL that works everywhere

If the history lives in a database, there is no need to clean it first. Write the two rules directly:

```sql
WITH ranked AS (
    SELECT s.row_id, h.value,
           ROW_NUMBER() OVER (PARTITION BY s.row_id
                              ORDER BY h.event_time DESC, h.known_time DESC) AS place
    FROM snapshots s
    LEFT JOIN history h
      ON h.customer = s.customer AND h.known_time < s.as_of
)
SELECT value FROM ranked WHERE place = 1 ORDER BY row_id;
```

You can read both rules in it: the `ON` line decides what we may use, the `ORDER BY` inside the window decides which is newest. The `LEFT JOIN` keeps snapshots without any known value. This form is easy to check, and I would start with it. Its price is the middle step: with 50 snapshots and 200 history rows per customer, it makes up to 10,000 pairs per customer, to keep 50.

### DuckDB

DuckDB has a join made for this:

```sql
SELECT s.row_id, h.value
FROM snapshots s
ASOF LEFT JOIN clean_history h
  ON h.customer = s.customer AND s.as_of > h.known_time;
```

Each row on the left gets one partner at most. One condition is an inequality, all others must be equalities ([DuckDB docs](https://duckdb.org/docs/2.0/sql/query_syntax/from.html), read on 23 December 2026). The table is called `clean_history` for the same reason as before: with one inequality on `known_time`, the join finds the last arrival, so overtaken rows must be gone. The docs do not say which row wins when two arrivals have the same time, so remove such ties yourself.

### How do you know they are right?

The lab builds random histories with long delays, so many rows arrive in the wrong order. Then it compares the plain Python version, pandas and the SQL (in SQLite), row by row, and stops if they differ. The SQL shares no code with the other two, so agreement means something. Replace `drop_overtaken` with a plain sort, and the check fails. Try it: a test that you have never seen fail has proved little.

## 6. Counts and sums over a window

Our features are not single values that somebody stores for us. `spend_90d` is a sum over many lines. The two clocks still have separate jobs:

- event time decides whether a line belongs in the window
- known time decides whether we may count it

Example: a snapshot on 10 May, with a delay that differs from line to line.

| Line | Event time | Known time | Counts for 10 May? |
|---|---|---|---|
| £30 | 20 January | 21 January | no: more than 90 days ago (the window starts on 9 February) |
| £50 | 2 April | 2 April | yes |
| £20 | 7 May | 8 May | yes |
| £80 | 8 May | 11 May | no: it happened, but we did not know |

The feature is 50 + 20 = £70. By event time alone it would be £150.

In code, first remove what was not known, then compute as always:

```python
def known_snapshot(orders, as_of, delay=DELAY):
    """The snapshot as a system would have made it that arrives `delay` late."""
    return snapshot(orders[orders["time"] + delay < as_of], as_of)
```

With a stored column, the condition would be `orders["known_time"] < as_of`. Nothing inside `snapshot` changes, because it takes the data and the moment as arguments and never asks for the current time.

### The label has a known time too

A label says whether the customer bought within 30 days. The last of those purchases also arrives late. With a delay of 3 days, a label is not closed after 30 days but after 33. Check our time line from lesson 10.1:

- The last training label ends on 27 April, so it is known by 30 April. Validation starts on 2 May. Fine.
- The last validation label ends on 29 June and is known by 2 July. The test starts on 4 July. Fine.
- The last test label ends on 31 August and is known by 3 September. The model goes live on 5 September. Fine.

With a delay of 7 days, the last training label would be known on 4 May, two days *after* the first validation snapshot. Then the last training week has to go. Label delay belongs in the gap between training and validation.

## 7. The lab: how much does each join flatter you?

Our data set has one time per line, and no known time. **So we invent a delay of 3 days for every order.** The experiment shows how to measure the problem, not how large it is in this shop.

We change one column only. `days_since_order` is taken from the order history by one of the three joins. All the other features use known time in every version, so any difference comes from the join. For "latest", we pretend that the table was built on 4 July 2011, when all validation labels are closed.

Each of the three models is trained on its own version and gets two scores on the validation weeks:

- **Score in the notebook:** the validation rows are joined in the same way as the training rows. This is what you would report.
- **Score in use:** the validation rows are joined by known time. This is what the live system would really have in its hands.

> Run it yourself: `python as_of_join_lab.py`

It prints the log loss for each version (lower is better), and two ranges for the difference in use against the known-time model. The ranges draw whole customers again, because one customer appears in several weeks.

**How to read it:**

- **"latest", in the notebook.** Expect it to look far too good, because a customer who bought after the snapshot gets a *negative* number of days. The model only has to look at the sign.
- **"latest", in use.** Negative days never occur here, so the rule that the model learned is of no use. Compare the two scores in this row. The distance between them is the lie.
- **"event_time", in the notebook against in use.** The gap shows how much a 3-day leak flatters the score.
- **The range for "event_time minus known_time".** Above zero: the careless join gives a worse model, and the as-of join earns its cost. If the range includes zero, you cannot see harm from this delay on five weeks of data. That is a real outcome, since the other features carry related information. Keep the correct join anyway: it costs little, and the notebook score is honest.
- **"known_time".** Both of its scores must be equal, since the two joins are the same.

Then set `DELAY` to 1, 7 and 14 days, and watch the event-time gap. For more than 5 days, remember the label delay from section 6.

## 8. Where does known time come from?

Often it is simply not there. In order of preference:

**Add a column today.** When a row arrives, your loading job writes the current time next to it, and nobody ever changes it. You cannot repair the past, but in six months you will have six months of history.

**Use what the source left behind.** File names with a date, the time of the load in the pipeline's log, or old versions of the data in the store from lesson [10.4](04-data-versions.md).

**Assume a delay, and be careful.** Measure the delays that you can see now, choose one that covers nearly all of them, and treat every old row as known that much later. For 98 of 100 rows arriving within 2 days and the rest within 5, choose 5. You throw away a little that you really had. The other error, using what you did not have, is worse, because it hides.

**Do not trust `updated_at` blindly.** Many tables hold one time for the last change, whatever changed. If someone corrects a phone number, the whole row looks new. And the old value is gone. For that you need the history tables of lesson 3.19.

## 9. Where it breaks

**The big reload.** The team moves to a new database, and every row gets the known time "Saturday 14:00". The as-of join now returns empty values for all old snapshots. Carry the original known times over. If they are lost, use an assumed delay for the old rows.

**One value, computed from many.** Somebody computes the history again with a corrected exchange rate. The value is now from the future, although its date looks old. A result is known only when all its inputs were.

**Things that are not events.** A customer segment made by clustering, or an average price per product, can be computed from the *whole* data set, including the validation weeks. No join on time can catch this, because the leak is inside the value. Compute such values from the training period only, or again for each snapshot.

**The population.** The list of customers must come from the past as well. If you start from today's customer table, everyone who closed their account is missing from the old snapshots. Our `snapshot` avoids this: it takes its customers from the orders of the 90 days before.

**A join that adds rows.** After an as-of join, the number of rows must be the same as before. Test it in the pipeline.

## Exercises

**1. By hand.** A history has the values 10 (event 1 June, known 2 June), 20 (event 5 June, known 12 June) and 30 (event 8 June, known 9 June). What do snapshots on 4, 10 and 13 June get by known time? And by event time alone? (Answer: 10, 30, 30. On 13 June the value 20 has arrived, but it is about 5 June and 30 is about 8 June. By event time alone: 10, 30, 30 as well, because the late row is always covered by a newer one. For a snapshot on 6 June they differ: 10 by known time, 20 by event time.)

**2. How many rows?** A value changes once every 10 days on average, and news takes 3 days. What share of the snapshots is wrong with an event-time join? (Answer: $1 - e^{-0.3} = 26\%$.)

**3. The label.** News takes 10 days. Our first test snapshot is on 4 July. Which validation snapshots have a label that is known before it? (Answer: a label is known 40 days after its snapshot. 40 days before 4 July is 25 May, so the snapshots of 2, 9, 16 and 23 May are safe. The one of 30 May is not.)

**4. Break the check.** In `drop_overtaken`, change `>=` to `>`. Which kind of row disappears? Do the random tests notice? (Answer: corrections, which have the same event time as an earlier row. In fact `>` drops *every* row, because the running maximum includes the row itself. So the tests fail at once. To drop only corrections, compare with the maximum of the rows *before*. The random histories hold no two equal event times, so they would miss that. Add a case with a correction.)

**5. Harder.** Give each order its own delay: 1 day for most, 10 days for one in ten. Now `orders["time"] + delay` differs from line to line. Change `known_snapshot` and `order_history`, and run the experiment again. Does `drop_overtaken` remove rows now? Under which condition does it? (Answer: yes, if a slow order is followed by a fast one that arrives before it: the second must come less than 9 days after the first.)

## Check yourself

<details>
<summary>Why is filtering on event time not enough?</summary>

A fact can have happened before the snapshot and arrived after it. The live system would not have had it, so a training row must not have it either.
</details>

<details>
<summary>A new feature improves the score a lot. What do you check first?</summary>

Where the value came from on an old snapshot. Pick ten rows, and look up by hand what the system knew on that day. Look for impossible values too, such as a negative number of days.
</details>

<details>
<summary>Your source has no known time. What do you do today?</summary>

Start to record it for every new row. For the old rows, assume a delay that covers nearly all cases you can measure, and write the assumption down.
</details>

## Summary

- Joining current values onto old snapshots gives the model the answer.
- Every fact has two times: when it happened and when you knew it. Training rows must filter by known time.
- Of the rows that were known, take the newest by event time. The last to arrive may be old news.
- Labels arrive late too. Add the delay to the gap between training and validation.
- If you have no known time, start recording it now, and assume a careful delay for the past.

**Next: [10.10 Same Name, Different Number](10-training-serving-skew.md).** Our training rows are now honest. But the live service computes the same features with other code, and gets other numbers.

## Further reading

- pandas, [merge_asof](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html). The examples with trades and prices are clear.
- DuckDB, [AsOf Join](https://duckdb.org/docs/2.0/guides/sql_features/asof_join.html). What the join does, step by step.
- Feast, [Point-in-time joins](https://docs.feast.dev/getting-started/concepts/point-in-time-joins). How a feature store does it. We come back to its default for late rows in 10.11.
