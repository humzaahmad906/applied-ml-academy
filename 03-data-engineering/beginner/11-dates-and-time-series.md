# 3.11 Dates and Time Series

A customer in London orders a fern at half past midnight on 2 July. The database says the order came in on 1 July. Nobody made a mistake, and the daily report is still wrong.

Dates in data hide three questions: whose clock, which edges, and what does an empty day mean? This lesson answers them one at a time.

By the end you will be able to:

- store moments in UTC, and count days on the shop's own clock
- read dates written day first, without guessing
- group a series by day, week or month and know which edge each row falls on
- build a rolling sum over time with two pointers (optional)
- say whether an empty day is zero or unknown
- compute "before this order" without including the order

**You need:** [lesson 3.8](08-dataframes.md) (indexes) and [lesson 3.10](10-group-merge-reshape.md) (grouping). **Time:** about 2 hours with the lab.

The code is in [`code/dates_lab.py`](../code/dates_lab.py). It is written for pandas 3.0. Money is in whole pence.

## 1. The problem: one moment, two days

The order arrives at `2026-07-01T23:30:00Z`. The `Z` at the end means **UTC**, the reference clock that the world's time zones are measured from. In summer, London is one hour ahead, so the customer's clock says 00:30 on 2 July.

If you cut the text after ten characters, you get 1 July. The shop's staff in London say 2 July. Move the example to 30 June, and two monthly reports are wrong. The yearly total stays correct, which is why this error is hard to notice.

There are two different things here:

- A **moment**: a point on the world's timeline. "The payment was made." Everyone agrees when it happened.
- A **local date or time**: what a calendar or a wall clock shows in one place. "Sales on 2 July." It needs a place to mean anything.

The rule that follows: **store moments in UTC, and convert to a local clock only to ask a local question.** "How much did we sell on 2 July?" is a local question.

## 2. Zones and clock changes

An **offset** is a distance from UTC, such as `+01:00`. A **time zone** is a set of rules that says which offset applies when. It has a name, such as `Europe/London`. London's offset is `+00:00` in winter and `+01:00` in summer. So an offset cannot stand in for a zone. If you store only `+01:00`, you cannot know what the clock will say in December.

The rules for the UK are [short](https://www.gov.uk/when-do-the-clocks-change) (checked 23 December 2026). Clocks go forward one hour at 1am on the last Sunday in March, and back one hour at 2am on the last Sunday in October. In 2026 those are 29 March and 25 October.

### Not every day has 24 hours

Work it out for London by turning each midnight into UTC.

| Local midnight | Offset | In UTC |
|---|---|---|
| start of 29 March | +00:00 | 29 March 00:00 |
| start of 30 March | +01:00 | 29 March 23:00 |
| start of 25 October | +01:00 | 24 October 23:00 |
| start of 26 October | +00:00 | 26 October 00:00 |

So 29 March lasts **23 hours**, and 25 October lasts **25**.

Two kinds of local time also go wrong:

- **01:30 on 29 March does not exist.** The clock jumps from 01:00 to 02:00.
- **01:30 on 25 October happens twice**, once at 00:30 UTC and again at 01:30 UTC.

That is the strongest reason to store UTC. Local times without offsets lose information in October, and nothing can bring it back.

### In pandas

A pandas column can know its zone or not. Without one it is called **naive**. Two methods look alike and do different jobs:

```python
orders["at"] = pd.to_datetime(orders["ordered_at"], format="%Y-%m-%dT%H:%M:%SZ", utc=True)
london = orders["at"].dt.tz_convert("Europe/London")
```

- `tz_convert` keeps the moment and changes the clock that shows it. Use it on data that already has a zone.
- `tz_localize` attaches a zone to naive times and keeps the numbers on the clock. Use it when a file has local times and you *know* the place.

By default `tz_localize` raises an error for a local time that does not exist or happens twice. The arguments `nonexistent=` and `ambiguous=` let you choose something else. Comparing a naive time with one that has a zone is also an error, and a useful one: pandas refuses to guess.

### "Tomorrow" is not "in 24 hours"

Take noon in London on 28 March. Add 24 hours and you get 13:00 on 29 March, because one hour of that night was skipped. Add one calendar day and you get noon.

```python
noon + pd.Timedelta(hours=24)     # a length of time
noon + pd.DateOffset(days=1)      # a step on the calendar
```

A refund limit of "24 hours" is the first kind. A daily job at 09:00 is the second.

UTC alone is not enough for **a local time in the future**. A workshop next June at 18:00 in London should stay at 18:00, even if the clock rules change before then. Store the local time with the zone name, and calculate UTC when you need it.

## 3. Reading dates from text

Our own exports use `2026-01-05`: year, month, day, all with leading zeros. That is the ISO 8601 form. It has one reading, and sorting it as text also sorts it by time.

Other files are less kind. What is `05/01/2026`? In London it is 5 January. In New York it is 1 May. The text does not say.

How bad is a wrong guess? A date is ambiguous when both numbers are 12 or less. That is $12 \times 12 = 144$ days of the year. For 12 of them the two numbers are equal, so both readings agree. That leaves $144 - 12 = 132$ days, or 36% of the year, that become a **different valid date**. The rest fail, and failing is better.

Now see how a common shortcut hides the problem:

```python
pd.to_datetime(column, errors="coerce")
```

If the column starts with `05/01/2026`, pandas picks the pattern month, day, year. Every value must then fit it. `13/01/2026` does not, and `errors="coerce"` turns it into `NaT`, the missing value for dates. So days 13 and later become missing, nearly all the others get the wrong date, and no error appears.

`dayfirst=True` looks like the cure, but the [docs](https://pandas.pydata.org/docs/reference/api/pandas.to_datetime.html) warn that it is not strict. In pandas 3.0 it can even read the ISO text `2026-01-05` as 1 May, because it also puts the day first there.

The safe way is to name every pattern that you accept, and to keep what fits none of them:

```python
def parse_dates(text):
    iso = pd.to_datetime(text, format="%Y-%m-%d", errors="coerce")
    day_first = pd.to_datetime(text, format="%d/%m/%Y", errors="coerce")
    parsed = iso.fillna(day_first)
    return parsed, text[parsed.isna() & text.notna()]
```

Here `coerce` is fine, because the function gives back the values that failed. Nothing is hidden.

But why `%d/%m/%Y`? Because of evidence. Values whose first number is above 12 must be day first, and no value should have a *second* number above 12. Even better, compare with another column. In the shop's data, `ordered_at` gives the true day.

## 4. From orders to days

Once a column holds real dates, `.dt` gives its calendar parts: `.dt.year`, `.dt.month`, `.dt.hour`, and `.dt.dayofweek`, where Monday is 0. That is enough for "sales by weekday".

For sales *over time* you need every day in order, which is called a **time series**. Here are the paid orders of [lesson 3.10](10-group-merge-reshape.md), added up by day:

| January | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|
| Paid total | 2900 | 0 | 3300 | 0 | 0 | 0 | 0 | 5400 |

The total is 11600. A plain `groupby` on the date gives only three rows: 5, 7 and 12. `resample` is a group-by that knows the calendar, so it adds the empty ones:

```python
daily = paid.set_index("ordered_on")["value_pence"].resample("D").sum()
```

The index must hold real dates, not text. What goes into the empty days depends on the function. A sum gives 0. A mean gives a missing value, because the average of nothing does not exist.

**`resample` fills gaps only between the first and the last row.** It does not know that January has 31 days. The average of the 8 days above is $11600 / 8 = 1450$. If these were all of January's orders, the average for the month is $11600 / 31 \approx 374$. For full months, bring your own calendar:

```python
calendar = pd.date_range("2026-01-01", "2026-01-31", freq="D")
daily = daily.reindex(calendar, fill_value=0)
```

### Which edge?

A period has two ends, and a row that sits exactly on an edge must go to one side. The convention that causes the least trouble is **closed on the left**: the start belongs to the period, and the end does not. We write it $[\text{start}, \text{end})$. Then periods fit together with no gap and no overlap. So filter January like this:

```python
january = orders[(orders["at"] >= start) & (orders["at"] < next_start)]
```

Compare `at <= "2026-01-31"`. That text means midnight at the *start* of the 31st, so nearly the whole last day is lost.

Pandas uses the left edge for hours, days and month starts. Its defaults differ for weeks and month ends:

| Rule | Period | Label |
|---|---|---|
| `"D"` | one day | that day |
| `"MS"` | one month | first day of the month |
| `"ME"` | one month | last day of the month |
| `"W"` | Monday to Sunday | the **Sunday** at the end |
| `"W-MON"`, with `closed="left", label="left"` | Monday to Sunday | the **Monday** at the start |

5 January 2026 is a Monday. With `"W"`, our first week is labelled 11 January and holds 6200. The second is labelled 18 January and holds 5400. A colleague may label the same weeks 5 and 12 January. Join the two reports on the label, and nothing matches.

That second week holds only one day of data. The first and last periods of a series are often **incomplete**, and a chart then ends with a drop that means nothing. Mark such a period or leave it out.

And convert the clock *before* you group. If the index is in UTC, `resample("D")` makes UTC days. First `tz_convert("Europe/London")`, then `resample`.

## 5. Rolling windows

Daily totals jump up and down. A **rolling window** smooths them: for each day, take the average of that day and a few before it.

On 12 January, what is the average of the last 3 days? There are two honest answers:

![Three calendar days cover 10 to 12 January, three days with orders reach back to 5 January](../images/rolling-windows.svg)

- The last 3 **calendar days** are 10, 11 and 12 January: $(0 + 0 + 5400)/3 = 1800$.
- The last 3 **days with orders** are 5, 7 and 12 January: $(2900 + 3300 + 5400)/3 = 11600/3 \approx 3867$.

The code decides which one you get. `rolling(3)` counts **rows**. On the daily series with zeros, three rows are three days. On a grouped series with gaps, three rows can be any length of time.

`rolling("3D")` measures **time**, so gaps do not stretch it. But try its mean on the series with gaps. On 12 January only one row lies inside the window, so the answer is $5400 / 1 = 5400$, a third number. The window had the right length, but the division used the number of rows.

So for an average per day, fill the calendar first and then use `rolling(3).mean()`. For a **sum** over a stretch of time, `rolling("3D").sum()` is right even with gaps, because an empty day adds nothing.

Also, `rolling(3)` gives a missing value until it has 3 rows. `rolling("3D")` gives an answer from the first row, even though its window reaches back to days before your data starts. Those first answers are too low.

## 6. Build it: two pointers

> Optional, go deeper: the code and the table. Read "The pandas version, and ties" at the end of this section in any case.

Say that we want, for every order, the total of the 7 days before it. The direct way looks at all $n$ orders for each of the $n$ orders. For 5,000 orders that is $5000^2 = 25$ million comparisons.

But from one order to the next, the window only slides forward. Some orders enter at the front and some leave at the back. So keep one running total and two positions:

```python
def rolling_sum(times, values, window, include_now=False):
    totals, total, first, following = [], 0, 0, 0
    for now in times:
        start = now - window
        while following < len(times) and (
                times[following] < now or (include_now and times[following] == now)):
            total += values[following]
            following += 1
        while first < following and (
                times[first] < start or (include_now and times[first] == start)):
            total -= values[first]
            first += 1
        totals.append(total)
    return totals
```

Every order enters once and leaves at most once. That is at most $2n$ steps, or 10,000 instead of 25 million. The times must be sorted, or the method fails without an error.

Follow the five paid orders, on days 5, 7, 7, 12 and 12, with a window of 7 days and `include_now=False`. The window is $[\text{now} - 7, \text{now})$.

| Order | Day | Enters | Leaves | Total before it |
|---|---|---|---|---|
| 100 | 5 | nothing | nothing | 0 |
| 101 | 7 | 100 (2900) | nothing | 2900 |
| 102 | 7 | nothing | nothing | 2900 |
| 104 | 12 | 101 (800), 102 (2500) | nothing | 6200 |
| 105 | 12 | nothing | nothing | 6200 |

On day 12 the window starts at $12 - 7 = 5$. Order 100 is exactly on that edge, and it stays, because the left end is included.

With `include_now=True` the window is $(\text{now} - 7, \text{now}]$. Order 100 now drops out on day 12, and both orders of that day come in: $800 + 2500 + 3000 + 2400 = 8700$. Both windows are 7 days long. They hold different days.

Whole pence keep the running total exact. With decimal numbers, tiny rounding errors could build up.

### The pandas version, and ties

One window leaves out the present moment, the other counts it. For 7 days they are $[\text{now} - 7, \text{now})$ and $(\text{now} - 7, \text{now}]$, so an order exactly 7 days old is only in the first. In pandas, `closed="left"` is our first version and the default, `closed="right"`, is close to the second. Close, but not equal. Orders 104 and 105 have the same time. For the default window, pandas stops at the current **row**, so order 104 does not see order 105. With 7 days, it gets $800 + 2500 + 3000 = 6300$, and order 105 gets 8700. With `closed="left"` this cannot happen, because rows with the same time are all left out.

SQL has the same split between RANGE and ROWS ([lesson 3.5](05-window-functions.md)).

## 7. "Before this order"

*How much did this customer spend in the 7 days before each order?* You might use that to spot good customers, or give it to a model. Take Ada:

| Order | Value | Before, `closed="left"` | Default |
|---|---|---|---|
| 100 | 2900 | 0 | 2900 |
| 101 | 800 | 2900 | 3700 |
| 104 | 3000 | $2900 + 800 = 3700$ | $800 + 3000 = 3800$ |

The default includes the order itself. If you then ask whether past spending predicts the size of an order, the answer is already inside the question. The result looks excellent and is useless in practice, because the order has not happened yet. This is called **leakage**, and lesson 4.2 (Splits and leakage) treats it in full. The rule for this lesson: a value for "before X" may use only rows with a time strictly earlier than X.

For each customer separately, in pandas:

```python
known = paid.dropna(subset=["customer_id"]).sort_values(["customer_id", "at"])
before = (known.groupby("customer_id")
               .rolling("30D", on="at", closed="left")["value_pence"].sum())
```

The first order of each customer has an empty window, so pandas returns a missing value. Is that zero or unknown? If we have all of the shop's orders, a new customer really spent 0 before. But look at orders in early January. Their 30 days reach back into 2025, and our data starts on 1 January. For those, 0 would be a guess. Load the earlier orders, or leave out the first 30 days.

## 8. Zero or unknown?

An empty day has two possible meanings:

- **Zero:** the shop was open, the data arrived, and nobody bought.
- **Unknown:** the file did not arrive, or the website was down.

The order table cannot tell you which. You need a second source, such as a log that says which days were loaded. Then:

```python
daily = daily.where(daily.index.isin(loaded_days))
```

`where` keeps a value if the condition is true and makes it missing otherwise. Pandas leaves missing days out of a mean, so an unknown day no longer pulls the average down.

An example with round numbers: 10 days, 1000 pence a day, and 2 of the days never arrive. As zeros, the average is $8000 / 10 = 800$. As unknown days, it is $8000 / 8 = 1000$. The first invents a fall of a fifth.

Filling a gap with the day before (`ffill`) is a third choice. It suits a **level**, such as a price, which stays the same until something changes it. It does not suit a **flow**. Copying Monday's sales into Tuesday invents money.

## 9. The lab

> Run it yourself: `python code/dates_lab.py` (from the folder `03-data-engineering/`)

It uses the paid orders of `make_shop` for 2026. Each part compares two ways to answer one question.

**Days that do not have 24 hours.** The lab computes the length of every London day of 2026. Check that it finds the two exceptions you worked out by hand, and no more.

**UTC days against London days.** It counts the orders whose day changes, then those whose month changes, and compares monthly totals. Only orders between 23:00 and 24:00 UTC in summer can move. The differences must cancel over the year. If they do not, the code lost an order. `make_shop` spreads orders evenly over day and night, so a real shop may see a different share.

**Three averages.** To get days without orders, the lab keeps every twentieth order and prints the three 7-day averages from section 5 next to each other. Where every day has an order they agree. The more gaps, the further apart they are.

**Three days that never arrived.** It removes 10 to 12 June and computes the June average twice. The gap is the error you make by calling an unknown day zero.

**Rolling sums (the first check is optional, section 6).** It checks the two-pointer version against the slow version on 500 orders, and against pandas for every customer. Both checks should agree exactly. If the pandas check fails, look at ties and at the sorting first. Then compare the average spending before an order, with and without the order itself.

## 10. Where it breaks

**The server's own clock.** `datetime.now()` without a zone uses the local setting of the machine. Write `datetime.now(timezone.utc)`.

**A date column with no owner.** `ordered_on` in our shop is the UTC date. Nothing in the name says so. Write it in the table's description.

**Centred windows.** `rolling(7, center=True)` uses three days after each point. That is fine for a chart of the past, but not for anything you must know on the day.

**Two times per row.** An order can happen on Monday and reach your table on Wednesday. Monday's total then changes after you reported it. [Lesson 3.38](../advanced/38-windows-and-late-events.md) deals with late rows.

## Exercises

**1. By hand.** An order is placed at `2026-10-24T23:15:00Z`. Which day is it in London? And one hour later, at `2026-10-25T00:15:00Z`?

**2. Ties (optional, section 6).** For the five paid orders, work out the 5-day sum with `include_now=True` for each order. What would pandas give with its default?

**3. Count the damage.** A supplier sends day-first dates for all 31 days of January, and your code reads them as month first with `errors="coerce"`. How many become missing, how many are wrong, and how many are right?

**4. Harder.** Write `days_since_last(times)`, which returns for each order the time since the previous *earlier* order. Two orders at the same moment must get the same answer. Use one pass.

<details>
<summary>Answers</summary>

1. London is still at +01:00 for both, since the clocks change at 01:00 UTC on 25 October. The local times are 00:15 and 01:15, both on 25 October.
2. The window is (now - 5, now]. Day 5: 2900. Day 7: $2900 + 800 + 2500 = 6200$ for both orders. Day 12: the window starts after day 7, so $3000 + 2400 = 5400$ for both. Pandas gives 2900, 3700, 6200, 3000 and 5400, because each row does not see the tied row below it.
3. Days 13 to 31 become missing, which is 19. `01/01` is right. The other 11, days 2 to 12, are wrong.
4. Keep two values: the latest time seen, and the latest time *before* that one. When a new time is larger than the latest, move the latest into "before". The answer is now minus "before", and missing for the first moment. Orders with equal times leave both values alone, so they get the same answer.

</details>

## Check yourself

<details>
<summary>What is the difference between rolling(7) and rolling("7D")?</summary>

The first covers 7 rows, whatever time lies between them. The second covers 7 days, however many rows are inside.
</details>

<details>
<summary>Sales show 0 for last Tuesday. What do you check first?</summary>

Whether Tuesday's data arrived. No rows can mean no sales or no file, and only a second source can tell them apart.
</details>

## Summary

- Store moments in UTC. Convert to a named zone before you ask which day it was.
- Local days can have 23 or 25 hours. A calendar day and 24 hours are different steps.
- Name the pattern when you read dates, and keep the values that do not fit.
- Use periods closed on the left. Know the label of your weeks, and watch for incomplete periods.
- `rolling(3)` counts rows and `rolling("3D")` measures time. For an average per day, fill the calendar first.
- "Before this order" means strictly before it: `closed="left"`.
- An empty day is zero only if you know that the data arrived.

**Next: [3.12 Project 1: From Messy Export to a Report You Can Defend](12-project-sales-report.md).** You take the dirty export of the shop and turn it into a report where every penny is accounted for.

## Further reading

All pages opened on 23 December 2026.

- [pandas: time series](https://pandas.pydata.org/docs/user_guide/timeseries.html). The full guide to zones, offsets and `resample`.
- [pandas: windowing](https://pandas.pydata.org/docs/user_guide/window.html). Read the part about `closed`.
- [Python: `zoneinfo`](https://docs.python.org/3/library/zoneinfo.html). How Python finds the zone rules, and what `fold` means for the hour that happens twice.
- [IANA time zone database](https://www.iana.org/time-zones). Where the zone names and rules come from.
