# 4.14 From a Question to a Training Table

The manager of three restaurants, Harbour, Market and Hill, writes to you: "Too many tables stay empty. Predict who does not come." With the message comes an export of old bookings. It has a column `status` with three values: arrived, cancelled, no_show.

A colleague trains a model on `no_show`, and the score is good. The desk phones the people on the list. At the end of the month, most tables that stayed empty had never been on it.

The model answered a question that nobody had asked. Three choices had been made without a word: what one row is, when we look, and what counts as "yes".

By the end you will be able to:

- turn a request into a row, a moment and a label
- say which records become rows, and give each lost record a reason
- choose between label definitions by the decision, not by the score
- compute a person's past as it was known at the moment
- build the same table twice, in pandas and in SQL, and use the two to check each other

New here? The data sets of this course are on [the page of this level](README.md#the-data). The restaurants, their guests and all prices are invented.

**You need:** [leaks and time splits](../beginner/03-splits-and-leakage.md), [grouping and merging in pandas](../../03-data-engineering/beginner/10-group-merge-reshape.md), [dates in pandas](../../03-data-engineering/beginner/11-dates-and-time-series.md), and [`GROUP BY` and `WITH` in SQL](../../03-data-engineering/beginner/04-groups-and-ctes.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/bookings_lab.py`](../code/bookings_lab.py). It was run on 24 December 2026. The lesson does not say what it prints for the large data, because reading that is your part.

## The nine bookings

We use the same nine bookings, all from March 2026, in every section.

| Booking | Guest | Made | For | People | Ended |
|---|---|---|---|---|---|
| 1 | Ada | 2 March 12:00 | Friday 6 March 19:00 | 2 | arrived 19:05 |
| 2 | Ben | 1 March 12:00 | 6 March 19:00 | 4 | no-show, noted at 19:30 |
| 3 | Chloe | 3 March 12:00 | 6 March 19:00 | 2 | cancelled on 5 March 12:00 |
| 4 | Ada | 9 March 12:00 | Friday 13 March 19:00 | 2 | cancelled on 13 March 17:30 |
| 5 | Ben | 8 March 12:00 | 13 March 19:00 | 4 | arrived 19:10 |
| 6 | Dan | 13 March 16:00 | 13 March 20:00 | 3 | arrived 20:00 |
| 7 | Ben | 10 March 12:00 | Friday 20 March 19:00 | 4 | no-show, noted at 19:30 |
| 8 | Ada | 12 March 12:00 | 20 March 19:00 | 2 | arrived 19:00 |
| 9 | Chloe | 15 March 12:00 | 20 March 19:00 | 2 | cancelled on 20 March 11:30 |

We call a line of the export a **record**. A **row** is a line of the training table.

## 1. Start from the action

"Predict who does not come" says nothing about what anybody will do. So ask the manager: *what will you do differently when you have the list?*

The answer: every morning at 10:00 the desk looks at the bookings for that evening and phones some of the guests. If a guest says "sorry, I forgot to cancel", the table goes to the waiting list. That works until 15:00. After that, the people on the waiting list have made other plans.

Now the sentence from [lesson 4.2](../beginner/02-what-a-model-has-to-beat.md) can be finished:

> For each booking of that evening, every day at 10:00, the desk decides whether to phone.

This one sentence holds the row (a booking), the moment (10:00 on the day) and, through the limit at 15:00, the label. More questions to a manager are in [lesson 11.1](../../11-system-design/beginner/01-from-request-to-design.md).

## 2. Which records become rows?

A booking can only be phoned at 10:00 if it is **alive** at 10:00. It must have been made before that, and it must not have been cancelled yet.

![Nine bookings as bars from made to ended. Seven cross the mark at 10:00](../images/alive-at-the-moment.svg)

- **Booking 6** was made at 16:00 on the day itself. At 10:00 it did not exist.
- **Booking 3** was cancelled the day before. At 10:00 there was nobody to phone.

So nine records give seven rows: 1, 2, 4, 5, 7, 8 and 9. Write this down as a **funnel**, a list that starts with all records and gives a reason for each loss:

| | Records |
|---|---|
| in the export | 9 |
| made after the moment | -1 |
| cancelled before the moment | -1 |
| **rows** | **7** |

The numbers must add up. If they do not, records disappeared somewhere, for example in a join.

Does it matter? Train on all nine, and the model learns from two cases that the desk will never see at 10:00. A test on all nine has the same fault: it scores cases that nobody has to decide about.

## 3. Three labels for one wish

The manager wants fewer empty tables. Which rows are a "yes"? Three definitions sound right:

| Label | Yes for | Share |
|---|---|---|
| the status says no-show | 2, 7 | 2 of 7 |
| the guest did not come | 2, 4, 7, 9 | 4 of 7 |
| the table stayed empty: no-show, or cancelled after 15:00 | 2, 4, 7 | 3 of 7 |

- **Booking 4** was cancelled at 17:30. The status says "cancelled", which sounds harmless. But it was too late for the waiting list, and the table was empty.
- **Booking 9** was cancelled at 11:30. The guest did not come, but somebody else sat at the table. The restaurant lost nothing.

The decision needs the third label. The export has no column for it, so you build it from the status, the time and the limit at 15:00, which only the manager could tell you. **The label you need is seldom a column that you have.**

## 4. Why the label decides more than the model

Take an example with 1,000 bookings. 60 are no-shows and 90 are cancelled too late, so 150 tables stay empty. The desk has time for 100 calls. Two lists compete:

| The 100 calls hold | No-shows | Cancelled too late | Empty tables |
|---|---|---|---|
| List A, trained on no-shows | 30 | 10 | 40 |
| List B, trained on "stayed empty" | 22 | 33 | 55 |

Judged by no-shows, A wins with 30 against 22. Judged by what the manager loses, B wins with 55 against 40.

In money: a call costs 2 euros and a table is worth 45 euros. Suppose a call saves one empty table in five.

- A: $40 \times 0.2 \times 45 - 100 \times 2 = 360 - 200 = 160$ euros
- B: $55 \times 0.2 \times 45 - 100 \times 2 = 495 - 200 = 295$ euros

"One in five" is a guess. No table of old bookings can tell you what a call changes. Only a test can, and [lesson 4.28](28-designing-an-ab-test.md) plans one. The *order* of the lists does not depend on the guess, as long as a call helps equally often with both kinds of empty table. That too is an assumption, so write it down.

**A label is always a stand-in for a wish.** Ask of each candidate: who can be a "yes" in real life and a "no" in this column? Here it was the guest who cancels at 17:30. For a case where people were harmed, see [lesson 11.11](../../11-system-design/intermediate/11-learning-from-clicks.md), section 10. If people must read each case and decide the label, [lesson 10.15](../../10-mlops/intermediate/15-labels.md) shows how.

A stand-in should also be simple. Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) (rule 13, read on 24 December 2026) asks for a first goal that is simple, observable and attributable to what the system does. "The guest will be loyal for years" fails this. "The table stayed empty tonight" passes.

## 5. The past of a guest, as it was known

Ben did not come once. Will he do it again? For that we want two columns:

- `past`: how many earlier bookings this guest had whose evening is already over
- `past_empty`: how many of those left the table empty

"Already over" is measured at the moment of the row: 10:00 on the day of the visit. A third column, `days_ahead`, counts the days between making the booking and the evening. Cover the table below and work out the seven rows yourself:

| Booking | Guest | days_ahead | past | past_empty | empty |
|---|---|---|---|---|---|
| 1 | Ada | 4 | 0 | 0 | 0 |
| 2 | Ben | 5 | 0 | 0 | 1 |
| 4 | Ada | 4 | 1 | 0 | 1 |
| 5 | Ben | 5 | 1 | 1 | 0 |
| 7 | Ben | 10 | 2 | 1 | 1 |
| 8 | Ada | 8 | 2 | 1 | 0 |
| 9 | Chloe | 5 | 1 | 0 | 0 |

**The past comes from records, not from rows.** Chloe has `past` = 1 in booking 9. That one is booking 3, which never became a row.

**Another moment gives another past.** When Ben made booking 7, on 10 March, he had one evening behind him. We decide on 20 March, so 2 is right.

**"0 of 0" is not "0 of 5".** Ada in booking 1 is unknown to us. A guest with five good evenings is not. If you turn the two counts into a share, write an empty cell where `past` is 0, and never 0. [Lesson 4.6](../beginner/06-preparing-features.md) shows what to do with the empty cell.

**The easy version leaks.** The quick way is to group the whole table by guest and take the mean. Then Ben gets 2 of 3 in *every* row, his own evening included.

There is a test for this that works for any feature: **delete every record from after the moment, build the row again, and it must not change.** The full version is in [lesson 10.16](../../10-mlops/intermediate/16-the-model-gate.md), section 6. For the same join on large tables, see [lesson 10.13](../../10-mlops/intermediate/13-point-in-time-join.md).

## 6. What did we already do to these guests?

The desk did not wait for your model. Suppose that in November and December it phoned all parties of six or more:

| Parties of six or more | Bookings | Empty |
|---|---|---|
| before November, not phoned | 100 | 22, so 22% |
| November and December, phoned | 200 | 20, so 10% |
| together | 300 | 42, so 14% |

A model sees 14% and learns that large parties are fairly safe. So they fall off the list, nobody phones them, and they go back to 22%.

So ask one more question about every period of your data: **was somebody already acting on this?** Then choose:

- **Leave the treated rows out**, and put them in the funnel with their number. The model then answers "how likely is an empty table if nobody phones?", which is what the desk wants to know at 10:00. The cost: fewer rows, and none at all for large parties in those two months.
- **Keep them with a column** `phoned`, and predict with `phoned` = 0. Then you trust the model to separate the call from everything else that was different in November.

We leave them out. Either way, the desk must have written down whom it phoned.

## 7. The same guest in many rows

Ben has three rows. Must all three be on one side of the split? Ask what will be new when the model is used ([lesson 4.3](../beginner/03-splits-and-leakage.md)). Here the evening is new, and the guests are often known. Ben's earlier evenings are allowed, because we will have them. So we split by time.

**No gap is needed here.** The label is known on the same night. At 10:00 on 1 September, all evenings up to 31 August are closed. When a label takes 30 days, that is different: [lesson 10.1](../../10-mlops/beginner/01-a-notebook-is-not-a-product.md), sections 3 to 5, works out the gap.

**Ranges resample whole weeks.** A storm hits all bookings of an evening together. So we use `paired_range` from [lesson 4.8](../beginner/08-cross-validation.md) with weeks as groups.

## 8. Build it twice

First in pandas. The rows and the label, shortened from the script:

```python
when = b["booked_for"].dt.normalize() + pd.Timedelta(hours=10)      # b: bookings with their events
alive = (b["made_at"] < when) & ~((b["kind"] == "cancelled") & (b["at"] < when))
too_late = b["at"] > b["booked_for"].dt.normalize() + pd.Timedelta(hours=15)
b["empty"] = ((b["kind"] == "no_show") | ((b["kind"] == "cancelled") & too_late)).astype(int)
```

The past is the harder half:

```python
def past(tables, rows):
    """past and past_empty for each row. `rows` needs booking_id, guest and moment."""
    records = tables["bookings"][["booking_id", "guest", "booked_for"]].copy()
    records["was_empty"] = records["booking_id"].map(label(tables, "empty"))
    pairs = rows[["booking_id", "guest", "moment"]].merge(
        records.drop(columns="booking_id"), on="guest")            # each row with all records of its guest
    pairs = pairs[pairs["booked_for"] < pairs["moment"]]           # keep evenings that are over
    counts = pairs.groupby("booking_id")["was_empty"].agg(past="size", past_empty="sum")
    return counts.reindex(rows["booking_id"], fill_value=0).astype(int)
```

- `merge` on the guest pairs each row with *all* records of that guest, the future ones included. The next line removes those.
- A guest without a past has no pairs left and would vanish. `reindex` brings the row back with 0 and 0.

At work the table usually comes from SQL, close to the data. Here is the same table in one query for SQLite, a small database that comes with Python:

```sql
WITH facts AS (
  SELECT b.*, e.at, e.kind,
         date(b.booked_for) || ' 10:00' AS moment,
         CASE WHEN e.kind = 'no_show' THEN 1
              WHEN e.kind = 'cancelled' AND e.at > date(b.booked_for) || ' 15:00' THEN 1
              ELSE 0 END AS empty
  FROM bookings b JOIN events e ON e.booking_id = b.booking_id
)
SELECT f.booking_id, COUNT(p.booking_id) AS past, COALESCE(SUM(p.empty), 0) AS past_empty, f.empty
FROM facts f
LEFT JOIN facts p ON p.guest = f.guest AND p.booked_for < f.moment
WHERE f.made_at < f.moment AND NOT (f.kind = 'cancelled' AND f.at < f.moment)
GROUP BY f.booking_id
```

Read it in three steps:

1. **`facts`** gives every record its moment and its label. SQLite has no type for dates, so times are text such as `2026-03-06 19:00`. [`date()`](https://sqlite.org/lang_datefunc.html) cuts off the time (page read on 24 December 2026), and `||` joins two texts. Texts of this form sort in the order of time, so `<` works. Every time must be written this way.
2. **The `LEFT JOIN`** brings in the guest's earlier evenings, `p`. The time condition stands in `ON`. In `WHERE` it would throw out all guests without a past.
3. **`COUNT(p.booking_id)`** counts matches and gives 0 for none. `COUNT(*)` would give 1, because the row itself is still there. `SUM` over nothing is empty, and `COALESCE` turns that into 0. Many other databases also want `f.empty` in the `GROUP BY`.

Now compare the two tables. Versions written in different ways rarely contain the same slip, so agreement is a strong test. It does not test your *choices*: if you misunderstood the 15:00, both are wrong in the same way.

## 9. The card of the table

Half a page travels with the table, for the colleague who finds it a year from now.

| | Empty tables, version 1 |
|---|---|
| **Decision** | phone the guest or not |
| **Row** | one booking for this evening, alive at the moment |
| **Moment** | 10:00 on the day |
| **Label** | `empty` = 1: no-show, or cancelled after 15:00. Known the same night |
| **Left out** | made after the moment, cancelled before it, phoned by the desk. The number for each is in the funnel |
| **Columns** | `days_ahead`, `party`, `source`, `restaurant`: known when the booking is made. `past`, `past_empty`: evenings that ended before the moment |
| **Not used** | `status`, time of the event, bill: all after the moment |
| **Period** | evenings from 1 September 2024 to 28 February 2026 |
| **Owner** | a name, not a team |

The line "known when" in the columns answers this course's first question: *would I have known this at the moment of the decision?* If you cannot fill it in, the column stays out.

The second question, *what does the simplest honest method score?*, comes next, and it depends on this table too. The share of yes is the simplest prediction, and it was 2, 3 or 4 of 7 depending on the label. So never compare scores across labels.

## 10. The lab

[`code/bookings_data.py`](../code/bookings_data.py) makes about 24,000 bookings over 18 months, as four tables: bookings, events, bills and calendar. Do not read that file below section 1 yet. The world has faults, and you will look for them in the next lesson.

The script first checks the nine bookings against the tables above. Then it does the same work on the large world.

> Run it yourself: `python code/bookings_lab.py`

How to read it:

- **The funnel.** Do the lines add up to the number of records? Which reason is the largest?
- **The three shares.** How far apart are they? The lines below them count the bookings that change sides.
- **pandas against SQL.** Zero differences is what you want. If there are any, do not search in the code first. Take *one* booking that differs, write down its records, and work out the row by hand. Then you know which of the two is wrong.
- **The past without the future.** "True" means that the features of the tested evenings did not change after all later records were deleted. "False" is a leak.

Then move the moment to two days earlier: `python code/bookings_lab.py 2`. **Before you run it**, write down which lines of the funnel will grow and which will shrink.

## 11. Where it breaks

**The status is changed afterwards.** A guest complains, and "no_show" becomes "cancelled" a week later. The export shows only the last value. Your features may then hold values that nobody knew at the time. [Lesson 3.19](../../03-data-engineering/intermediate/19-history-and-as-of.md) shows how to keep old values.

**The moment moves in real life.** The table was built for 10:00, and the desk begins to phone at 12:00. By then booking 9 is cancelled, and new bookings have come in. Ask when the calls are *really* made.

**One word, two labels.** For one team a cancellation at 16:00 is "cancelled", for the other "empty". Put the definition on the card and give it a version.

**A record without an event.** The booking is there, and nobody wrote down how it ended. Is it alive, or lost? The query above drops it silently, because `JOIN` keeps only matches. Ours all have an event. In your data, count first, decide, and put the decision in the funnel.

**The export has a beginning.** In the first weeks everybody has `past` = 0. This means "we have no data yet", and not "new guest". You can leave out the first months as rows and still use them as past.

## Exercises

**1. By hand.** Booking 10: Dan, for 27 March 19:00, made on 20 March at 12:00, cancelled on 27 March at 14:50. Is it a row? Give the label, `past` and `past_empty`.

<details>
<summary>Answer</summary>

It is a row: at 10:00 on 27 March it was made and not yet cancelled. The label is 0, because the table was free before 15:00. `past` is 1, which is booking 6, and `past_empty` is 0.
</details>

**2. By hand.** The desk wants to phone two days earlier, at 10:00. Which of the nine records become rows now, and what is the share of empty tables?

<details>
<summary>Answer</summary>

Eight rows. Booking 3 is alive on 4 March at 10:00, and its label is 0, because it was cancelled long before 15:00 on the day. Booking 6 is still missing. The empty ones are 2, 4 and 7, so the share is 3 of 8.
</details>

**3. Find the faults.** A colleague builds one row per guest, with "share of empty tables last year" as the label, and trains on it. Name two problems.

<details>
<summary>Answer</summary>

Nobody decides anything per guest at 10:00. The desk decides per booking, so the row is wrong. And there is no moment: columns such as the number of bookings are counted over the same year as the label, so they contain the evenings that they should predict.
</details>

**4. By hand.** 150 phoned bookings had 8% empty tables. 50 others, not phoned, had 20%. What rate does a model learn that does not know about the calls? What is the rate without calls?

<details>
<summary>Answer</summary>

12 + 10 = 22 of 200, so 11%. Without calls it is 20%, if both groups are alike. If the desk chose whom to phone, for example the guests it did not trust, they are not alike, and even 20% is a guess.
</details>

**5. Harder.** Write the card for the bank calls of [Project 1](../beginner/13-project-who-to-call.md): row, moment, label, what is not known at the moment, and who is left out.

<details>
<summary>Answer</summary>

Row: one call that is about to be made. Moment: before dialling. Label: the customer opened the deposit. Not known: `duration`, because the call has not happened. Left out: the people whom the bank never called. They are not in the file, and nobody counted them. So the model says something about customers like those the bank chose to call, and not about all customers.
</details>

## Check yourself

<details>
<summary>Why is a booking that was cancelled two days ago not a row, although we know how it ended?</summary>

At the moment of the decision there is nothing left to decide about it. It still counts in the guest's past.
</details>

<details>
<summary>Two label definitions give models with AUC 0.71 and 0.78. Which definition do you take?</summary>

The scores do not help, because they answer two different questions. Take the label that matches what the decision can win or lose.
</details>

<details>
<summary>What does the funnel protect you from?</summary>

From records that disappear without a reason, for example in a join.
</details>

## Summary

- Start from the action. "For each ____, at ____, we decide ____" gives the row, the moment and most of the label.
- Only what is alive at the moment becomes a row. A funnel gives each lost record a reason, and it adds up.
- The label you need is seldom a column. Choose it by the decision, because a better model does not repair the wrong label.
- Build the past from all records, as known at the moment. Delete the future, build again, and compare.
- Note who was already treated, build the table twice, and send a card along with it.

**Next: [4.15 Where Does the Model Fail?](15-where-the-model-fails.md).** The table is right, and the first model beats the simple rule. It is still wrong in places. Guessing at a bigger model is the slow way to find out why.

## Further reading

- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml). Rules 12 and 13 are about the first objective.
- SQLite, [Date and time functions](https://sqlite.org/lang_datefunc.html), with all the formats that it accepts.
