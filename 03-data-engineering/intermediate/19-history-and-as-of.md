# 3.19 Keeping History

On 10 January, Ada moves from London to Leeds and updates her address at Mossgate Plants, our invented shop. The website does the natural thing: it replaces "London" with "Leeds" in her row.

At the end of January somebody opens the sales report by city again. Ada bought plants for 3700 pence while she lived in London. The report now says that London sold nothing at all. No order changed. The past did.

By the end you will be able to:

- decide, for each column, whether a change should replace the old value or be kept
- build a history table and look up the value on any day
- test a history for gaps and overlaps
- tell "what was true then" apart from "what we knew then"
- do the same lookup with SQL, DuckDB, pandas and dbt

**You need:** lessons [3.3](../beginner/03-joins.md), [3.5](../beginner/05-window-functions.md) and [3.18](18-star-schemas.md). **Time:** about 2 hours with the lab.

The code is in [`code/history_lab.py`](../code/history_lab.py).

## 1. What overwriting does to a report

Take the paid orders of customers we know. The guest order is left out here, because it has no city.

| Order | Customer | Date | Value |
|---|---|---|---|
| 100 | Ada | 5 January | 2900 |
| 101 | Ada | 7 January | 800 |
| 102 | Ben | 7 January | 2500 |
| 104 | Ada | 12 January | 3000 |

**With overwriting,** Ada's row says Leeds. All her orders follow her there, including the two from before the move:

- London: 0
- Leeds: 2900 + 800 + 3000 + 2500 = 9200

**With history,** each order goes to the city where the customer lived on that day:

- London: 2900 + 800 = 3700
- Leeds: 2500 + 3000 = 5500

Both add up to 9200. That is why the usual check on the total finds nothing. Money moved between groups, and the sum is the same.

Which one is right? Both answer a real question. "How much did we sell in London?" needs the history. "How much have the people who live in Leeds now ever spent with us?" needs the current city. The trouble with overwriting is that it can answer only the second one, and nobody can bring the first one back.

## 2. Replace, or add a row?

Not every change deserves a history. Decide for each column:

| Change | What to do | Why |
|---|---|---|
| Name was misspelled "Adda" | replace | It was never true. Keeping it helps nobody. |
| New email address | usually replace | No report groups by it, and an old address is personal data you must protect. |
| Moved to another city | add a row | Past sales belong to the old city. |
| Product moved to another category | ask | Should last year's report use last year's categories, or today's? |

A dimension whose values change now and then is called a **slowly changing dimension**. The ways to handle it have numbers, and you will meet them at work:

- **Type 1:** replace the value.
- **Type 2:** add a new row, and close the old one.
- **Type 3:** add a column such as `previous_city`. It remembers one step only, so it suits a single planned change, for example when sales regions are redrawn once.

The rest of this lesson is about type 2.

One rule for the design: only columns that need history should create a new row. If a change of phone number also makes a new version, the table fills up with rows that are equal in every column a report uses.

## 3. One row for each version

Here is Ada, and Ben for comparison:

| customer_id | city | valid_from | valid_to |
|---|---|---|---|
| 1 | London | 0001-01-01 | 2026-01-10 |
| 1 | Leeds | 2026-01-10 | NULL |
| 2 | Leeds | 0001-01-01 | NULL |

A row is valid on a day when

$$
\text{valid\_from} \le \text{day} < \text{valid\_to}
$$

and a NULL in `valid_to` means "still valid". There are three decisions in this small table.

**The end is not included.** The London row ends on 10 January and the Leeds row starts on 10 January. Is the 10th in both? No: `day < valid_to` fails for London on the 10th, so only Leeds matches. The end of one row equals the start of the next, so you can see at a glance that no day is missing.

**The first row starts at the beginning of time.** We know that Ada lived in London on 1 January. We do not know since when. If the row started on 1 January, a December order would match nothing and quietly lose its city. `0001-01-01` says "as far back as anyone asks". It is a choice, and it claims more than we know. Write that down next to the table.

**The current row has NULL at the end.** That is honest, but every condition needs `valid_to IS NULL OR ...`. Many teams write a far date such as `9999-12-31` to avoid this. Both work. Choose one for all tables, because a query written for one gives wrong answers on the other without an error.

### Why BETWEEN is wrong here

`WHERE day BETWEEN valid_from AND valid_to` reads well, and it includes *both* ends. Suppose Ada had ordered for 1000 pence on 10 January. With BETWEEN, that day matches the London row and the Leeds row. The order appears twice, and 1000 becomes 2000.

Our small shop has no order on the 10th, so the wrong query gives the right answer on it. In a real shop this mistake shows up on a few orders a month, and looks like noise.

Some teams keep BETWEEN and store 9 January as the end of the London row. For whole days this works. With timestamps it fails: 15:00 on 9 January is later than `2026-01-09 00:00`, and earlier than the next start. The order falls into a hole of one day.

## 4. Build it

The input has two parts: `customers`, with the city on 1 January, and `customer_changes`, with every later move.

```python
def build_history(customers, changes):
    """One row per customer and city, valid from valid_from up to, not including, valid_to."""
    moves = defaultdict(dict)
    for change in sorted(changes, key=lambda c: (c["changed_on"], c["change_id"])):
        # Two changes on one day: the later change_id replaces the earlier one.
        moves[change["customer_id"]][change["changed_on"]] = change["city"]

    history = []
    for customer in customers:
        customer_id = customer["customer_id"]
        current = {"customer_id": customer_id, "city": customer["city"],
                   "valid_from": START, "valid_to": None}
        for day, city in moves.pop(customer_id, {}).items():
            if city == current["city"]:
                continue                      # nothing changed, so no new row
            current["valid_to"] = day
            history.append(current)
            current = {"customer_id": customer_id, "city": city,
                       "valid_from": day, "valid_to": None}
        history.append(current)
    if moves:
        raise ValueError(f"changes for unknown customers: {sorted(moves)}")
    return history
```

For each customer we hold one open row. A change closes it and opens the next one. Because the same `day` is used for both, a gap or an overlap cannot be built. Three cases need care:

- **Two changes on one day.** Ada picks Leeds, sees that it is a mistake, and picks York. With days as our smallest unit, only one can win, and we take the later `change_id`. Without this rule we would write a row that starts and ends on the same day and is valid never.
- **A change to the same city.** Skip it.
- **A change for a customer who does not exist.** Stop with an error. Dropping it would hide a fault in the source.

The lookup follows the definition word for word:

```python
def as_of(history, customer_id, day):
    """The row that was valid for this customer on this day, or None."""
    for row in history:
        if (row["customer_id"] == customer_id and row["valid_from"] <= day
                and (row["valid_to"] is None or day < row["valid_to"])):
            return row
    return None
```

`as_of(history, 1, "2026-01-07")["city"]` is London, and for `"2026-01-12"` it is Leeds. Comparing dates as text is safe only because they are all written as year, month, day with leading zeros. This function reads the whole list for every lookup. That is fine for a few thousand calls, and the database does better.

### Test the shape

Real histories are often repaired by hand, and then all sorts of things happen. `check_history` tests four rules for each customer: the first row starts at the beginning, exactly one row is current, no row starts before the last one ended, and no row starts after it. The last two are overlap and gap.

They fail in opposite ways. An **overlap** gives two matches, so an order is counted twice. A **gap** gives none, so an inner join loses the order and a left join loses its city.

## 5. The as-of join

To give every order its city, join on the customer *and* on the day:

```sql
SELECT o.order_id, h.city
FROM orders o
LEFT JOIN customer_history h
  ON  h.customer_id = o.customer_id
  AND h.valid_from <= o.ordered_on
  AND (h.valid_to IS NULL OR o.ordered_on < h.valid_to);
```

This is an **as-of join**: match each event with the version that was valid at that moment. If the history has no overlaps, an order can match one row at most. So the row count after the join must equal the number of orders. That is a cheap test, and you should always make it.

**The common mistake** is to join on `customer_id` alone. Ada now has two rows, so each of her three paid orders appears twice. Her 6700 becomes 13400, and the known total goes from 9200 to 15900. A dimension that changes from type 1 to type 2 breaks every old query in this way. Counting is affected too: `COUNT(*)` on the history gives 5 rows for our 4 customers.

So offer readers a view called `customers_now`, with only the rows where `valid_to` is NULL. Most people want exactly that.

### Do the lookup once

In the star of lesson 3.18, each customer had a `customer_key` that we made up. Here it earns its place. Give every *version* its own key, and write the right key into the fact row when you load it. Ada's first two orders point to Ada-in-London, the third to Ada-in-Leeds. Readers join on `customer_key` alone and never see a date condition.

Then the key must not move when the table is built again. A row number does move: one new version in the middle shifts all the later ones, and every fact points at the wrong person. Make the key from `customer_id` and `valid_from`, which stay the same.

### The tools

An as-of join does not need `valid_to`. For each order, take the *last* start on or before the order's day. DuckDB has a join for this:

```sql
SELECT o.order_id, h.city
FROM orders o
ASOF LEFT JOIN customer_history h
  ON h.customer_id = o.customer_id AND o.ordered_on >= h.valid_from;
```

It matches each row on the left with one row on the right at most ([DuckDB docs](https://duckdb.org/docs/2.0/sql/query_syntax/from.html), read on 23 December 2026). In pandas it is `merge_asof`:

```python
found = pd.merge_asof(left.sort_values("ordered_on"), right.sort_values("valid_from"),
                      left_on="ordered_on", right_on="valid_from", by="customer_id")
```

Both tables must be sorted by the time column, and not by customer first. The time column must be a real date or a number, not text ([pandas docs](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html)). Guests give us one more trap: a missing `customer_id` turns the column into decimals, so the lab changes both sides to `Int64`, a whole-number type that allows missing values. The lab needs pandas 3, because older versions often store dates in a form that cannot hold the year 1.

These joins are short, and they ignore `valid_to`. If a customer closed their account in March, the last row *still matches* an order in June. The SQL with both ends gives no match, which is the truth. Use the short form only when each version lasts until the next one starts.

## 6. True then, or known then?

So far the shop heard about each change on the day it happened. Now suppose Ada moved on **6 January** and told the shop on the **12th**.

On 8 January the shop makes its report for the days up to the 8th. The system says London, so orders 100 and 101 are both London:

- London 2900 + 800 = 3700, Leeds 2500.

On the 12th the news arrives. Order 101, from the 7th, was really a Leeds sale. The same report, made again:

- London 2900, Leeds 2500 + 800 = 3300.

Both reports add up to 6200, and both were made without a mistake. Someone holding the two printouts will ask which one is wrong. To answer, you need two kinds of time:

- **Valid time:** when it was true in the world. The 6th.
- **Recorded time:** when our system learned it. The 12th.

![Three timelines of Ada's city, with her orders marked](../images/history-timelines.svg)

Look at order 101 in the lower two bars. The world did not change between them. Our knowledge did.

If you keep both dates on each change, you can rebuild either answer. "What do we know today?" uses all changes. "What did we know on the 8th?" uses only the changes recorded by then:

```python
def history_known_on(customers, changes, day):
    """The history as we would have written it on this day. Needs recorded_on."""
    return build_history(customers, [c for c in changes if c["recorded_on"] <= day])
```

A history with both times is called **bitemporal**. The trick that makes ours so short is that the list of changes is never edited. The history table is only a result, and can be thrown away and built again. If you keep only the finished table and repair it on the 12th, the answer of the 8th is gone.

Which one do you need?

- **A report for managers:** true then. Correct the past, and say when the figures were last corrected.
- **An audit:** known then. "Why did you pay the Leeds driver for one order from the 7th, and not for two?" Because on that day the system said that Ada lived in London.
- **Rows for training a model:** known then. A model that predicts on 8 January cannot use news from the 12th. If it trains on corrected values, it learns from information it will not have. Lesson 10.13 (The join that must not see the future) builds on this.

A late change also costs work. Facts that already carry a `customer_key` point to the old version. After the news of the 12th, look up the key again for Ada's orders from the 6th on. Lesson [3.23](23-orchestration-and-backfills.md) shows how to replace whole days safely.

## 7. Where the changes come from

We had a neat list of changes. Many sources offer only the table as it is now. Then you must notice changes yourself, by looking regularly and comparing.

dbt calls this a **snapshot** (not the same as a snapshot fact table in lesson 3.18):

```yaml
snapshots:
  - name: customers_snapshot
    relation: source('shop', 'customers')
    config:
      schema: snapshots
      unique_key: customer_id
      strategy: check
      check_cols:
        - city
```

At each run, dbt compares `city` with the last saved version. If it differs, the old row gets a `dbt_valid_to`, and a new row is added. The other strategy, `timestamp`, trusts an `updated_at` column in the source, and the docs recommend it when there is a reliable one.

The [dbt docs](https://docs.getdbt.com/docs/build/snapshots) (read on 23 December 2026) are open about the limits, and any tool that compares copies has the same ones:

- **It sees only what is there when it looks.** Ada moves to York in the morning and to Leeds in the afternoon. A nightly run never sees York.
- **It cannot look back.** History starts at the first run. Older orders match no row, unless you decide that the first version also covers the time before it.
- **The dates may be the dates of looking.** If the source has no change date, a move on the 10th that is seen on the 11th gets the 11th. You have recorded time, and not valid time.
- **Deleted rows are ignored by default.** The setting `hard_deletes` changes that.

So start your snapshots *before* anyone asks for history. It is the one table that you cannot build later. To catch every change, read the database's own log, as in lesson [3.22](22-incremental-loading-and-cdc.md).

### The simple alternative

You can also save a full copy of the customers every night, with the date in a column. The as-of join becomes a plain join on customer and day. There are no intervals, so there are no gaps or overlaps to test.

The price is size. For 500 customers, a year of copies is 500 x 365 = 182,500 rows. With 100 moves in the year, as an example, the history table has 500 + 100 = 600. For 500 customers, 182,500 short rows are nothing, and I would take the copies. For fifty million customers I would not. You can always build the intervals from the copies later. You cannot get back a night you did not save.

Old addresses are personal data in either form. When a customer asks to be deleted, every version must go (lesson [3.31](31-table-formats.md)).

## 8. The lab

The lab uses `make_shop`: a year of orders, and customers of whom some move once or twice.

> Run it yourself: `python code/history_lab.py`

**Part 1 checks the history.** The list of problems must be empty.

**Part 2 looks up the city of every order in three ways:** with `as_of`, with SQL and with pandas. They were written separately, so agreement is good evidence. If they differ, look at orders placed on the day of a move first.

**Part 3 compares four joins** by paid revenue per city, next to the true total:

- **Half-open** is the reference. Its sum must equal the true total.
- **Current city only** is the overwriting report. Its sum must also be equal, which shows again that the total proves nothing. Look at the change in each city. People who leave London are partly replaced by people who arrive, so the city totals can look almost right while many single orders are wrong. If the differences are too small to change any decision, overwriting is good enough for this report. That is a fair result.
- **BETWEEN** can be wrong only for orders placed on the day the customer moved. If its sum is the same as the reference, there was no such order. It does not mean that the query is right. Add one order on a move day and try again.
- **customer_id only** counts an order once for each version of its customer. Its sum must be too high if any mover has ordered.

**Part 4 makes some changes arrive late.** The delays are invented: 0, 3, 10 or 30 days. It makes the June report twice, once with what was known on 30 June and once with everything, and counts the paid orders whose city differs. It can even be zero: an order counts only if it was placed after a move that was not yet known on 30 June, and few customers move. Then use longer delays, and see when the number starts to rise. If the number is small, correct the past and add a note. If it is large, close the month a few days later, and wait for the news.

## Exercises

**1. By hand.** Ben moves from Leeds to York on 7 January, and back to Leeds on 12 January. Write his rows. Which city gets order 102, from 7 January? (Answer: Leeds from 0001-01-01 to 2026-01-07, York from 2026-01-07 to 2026-01-12, Leeds from 2026-01-12 to NULL. Order 102 goes to York: the day of the change belongs to the new row.)

**2. The end is spare.** Write a query that works out `valid_to` from `customer_id` and `valid_from` alone. (Answer: `LEAD(valid_from) OVER (PARTITION BY customer_id ORDER BY valid_from)`. The last row of each customer gets NULL, which is what we want.)

**3. Later still.** In section 6, let Ada's real move be on 5 January, again reported on the 12th. What are the two reports for the days up to 8 January? (Answer: made on the 8th, London 3700 and Leeds 2500. Made on the 12th, London 0 and Leeds 2900 + 800 + 2500 = 6200.)

**4. Harder.** Customers can close their account and come back later. Change `build_history` so that a change with `city` set to `"closed"` ends the row and opens no new one. Which rule in `check_history` must change, and which join from section 5 now gives wrong answers? (Answer: gaps are now allowed, and a customer may have no current row. `ASOF JOIN` and `merge_asof` ignore the end, so they still find a city while the account is closed.)

## Check yourself

<details>
<summary>The London total changed, and the grand total did not. What do you suspect?</summary>

A dimension value was replaced, so old orders moved to another group. Compare the breakdown with a saved copy of the old report, and look for customers whose city changed.
</details>

<details>
<summary>Why is the end date not included in the interval?</summary>

Then the end of one row can equal the start of the next. Every moment belongs to exactly one row, for whole days and for timestamps.
</details>

<details>
<summary>A report for March gives another result in May, and no code changed. Is it a bug?</summary>

Perhaps not. Changes about March may have arrived after March. If you store when each change was recorded, you can rebuild the March view and list the differences.
</details>

## Summary

- Replacing a value rewrites past reports, and the total does not show it.
- Decide for each column: replace mistakes, add a row for real changes that reports group by.
- Use `valid_from <= day < valid_to`. Test for gaps, overlaps and one current row.
- An as-of join finds the version valid at the time of the event. The row count must not grow.
- Keep the list of changes with both dates, when it was true and when you learned it. Then you can rebuild any view of the past.

**Next: [3.20 SQL Models You Can Test](20-sql-models-and-tests.md).** We now have tables built from other tables. We put them in order, and test each one.

## Further reading

- Martin Fowler, [Bitemporal History](https://martinfowler.com/articles/bitemporal-history.html) (2021). The two kinds of time, explained with a salary that is corrected later.
- Kimball Group, [Type 2: Add New Row](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/type-2). The other types are linked from the same site.
- dbt, [Snapshots](https://docs.getdbt.com/docs/build/snapshots).
