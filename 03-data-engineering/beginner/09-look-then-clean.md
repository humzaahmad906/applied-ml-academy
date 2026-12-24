# 3.9 Look First, Then Clean

An export from the shop system lands in your folder. Some orders are in it twice, some dates are the wrong way round, some prices are in pounds instead of pence, and nobody tells you. Your job is to turn it into a table other people can rely on.

Cleaning has a bad habit: it always seems to work. Every cleaning command runs without an error, the table gets tidier, and good data disappears along with the bad. So this lesson is mostly about **evidence**: for every row we change or remove, we want to be able to say why.

By the end you will be able to:

- load a file without letting pandas guess, and profile it before changing anything
- choose five plots, and say which fault each one shows
- tell a repeated row from an older version and from a real second order
- decide what to do with a missing value by asking why it is missing
- clean a table so that every input row is accounted for, and score the result

**You need:** [lesson 3.8](08-dataframes.md) and the latest-row idea from [lesson 3.5](05-window-functions.md). **Time:** about 3 hours with the lab.

The code is in [`code/cleaning_lab.py`](../code/cleaning_lab.py). Project 1 in lesson 3.12 uses its function `clean_orders`.

## 1. The problem: two lines that remove real orders

Two calls look like the obvious start:

```python
orders = orders.dropna().drop_duplicates()
```

Try the first one on our six small orders. Order 105 is a guest checkout: somebody bought three cacti without an account, so `customer_id` is empty. `dropna()` removes every row that has **any** empty field. Order 105 is gone, and paid revenue falls from 11600 to 9200 pence. That is 2400 / 11600 = 20.7% of the money.

It gets worse as tables get wider. Suppose a table has 10 columns, and in each one 5% of the values are missing, independently of the others. A row survives only if all 10 are filled:

$$
0.95^{10} = 0.599
$$

Four rows in ten are lost, although each column looks nearly complete. One rarely used column, such as a gift message, is enough to delete almost everything.

`drop_duplicates()` has the opposite weakness. It removes only rows that are equal in every column, so it misses the repeats that matter most, as section 5 shows.

## 2. Load it as text

`read_csv` tries to help. It looks at each column and guesses a type. Every guess can lose something:

| In the file | After guessing | What was lost |
|---|---|---|
| `00451` | 451 | the leading zeros of a product code |
| `7` in a column with gaps | 7.0 | the fact that it is an id |
| `NULL`, as a surname | missing | a customer's name |
| `12.00` next to `1200` | 12.0 and 1200.0 | the way it was written, which is evidence |

So load everything as text, exactly as it stands:

```python
def load_text(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)
```

`dtype=str` stops the guessing of types. It does not stop the guessing of missing values: [the documentation says](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html) that words such as `NULL` and `N/A` are still read as missing. `keep_default_na=False` switches that off, so an empty field becomes an empty piece of text.

Keep the file itself unchanged. All repairs happen in code that reads it. Then you can correct a wrong decision by running again.

## 3. Profile: what is in each column?

A **profile** is a short description of every column, made before any change. Four questions cover most of it:

1. How many fields are blank?
2. How many different values are there? An id column should have as many as there are rows. A status column should have a handful.
3. What are the smallest and largest values?
4. What do the values **look like**?

pandas answers the first three with `value_counts()`, `nunique()` and `describe()`. The fourth is easy to build, and it finds the most. Replace every digit by 9, every run of capitals by `A` and every run of small letters by `a`. `re.sub(pattern, new, text)` does this. In a pattern, `[A-Z]` is any capital letter, `+` means "one or more", and `\d` is any digit:

```python
def shape_of(text):
    text = re.sub(r"[A-Z]+", "A", text)
    text = re.sub(r"[a-z]+", "a", text)
    return re.sub(r"[0-9]", "9", text)
```

By hand: `2026-01-05` becomes `9999-99-99`. `05/01/2026` becomes `99/99/9999`. `London` becomes `Aa`, and `LONDON ` with its hidden space becomes `A `, with the space still there.

Now count the shapes in each column. A date column with thousands of different values collapses to one or two shapes. If there are two, you have found two systems, or two people, writing dates in different ways.

Read the shapes from the rare end. The common shape is how the column is supposed to look. The rare ones are your list of questions.

## 4. Five plots, five faults

A profile looks at one column at a time and forgets the order of rows. Pictures show the rest. Each plot is a question.

**1. Histogram of prices, on a log scale: are there two units?** A histogram has bars that show how many values fall into each range. If some prices are in pounds, they are 100 times too small. On a normal axis they form a thin bar near zero that is easy to miss. On a log10 axis, each step to the right means "10 times as much". So dividing by 100 always moves a value by exactly 2:

$$
\log_{10}(1200) = 3.08 \qquad \log_{10}(12) = 1.08
$$

So a unit mistake appears as a small second hump, 2 steps to the left, with the same shape as the main one.

**2. Bar chart of cities as written: are there several spellings?** Draw the raw values with quotation marks around them. `'LONDON '` and `'London'` then stand on separate lines, and the space can be seen.

**3. Bar chart of the blank share per column: what is missing, and where?** If one column stands out, split it by month. A gap that starts on one day points to a change in the source system, not to careless customers.

**4. Line of orders per day: is a day missing, or loaded twice?** A missing file is a drop to zero. A file loaded twice is a day about twice as high as its neighbours. Fill in days without rows before drawing. Otherwise the line runs straight across the gap and hides it.

**5. Scatter of one source against another: do they agree?** Draw one dot per order. Put the item total of each order on one axis and the payments on the other. Correct orders lie on the diagonal. A point above or below it is a price, a quantity or a payment that needs an explanation.

The fifth is the strongest, because it uses independent evidence.

## 5. Which rows are the same order?

Here are six rows of an export. All ids, statuses and times are already tidy.

| Row | Order | Customer | Day | Status | Updated |
|---|---|---|---|---|---|
| 1 | 200 | 1 | 5 January | paid | 09:00 |
| 2 | 200 | 1 | 5 January | paid | 09:00 |
| 3 | 201 | 2 | 6 January | unpaid | 10:00 |
| 4 | 201 | 2 | 6 January | paid | 11:30 |
| 5 | 202 | 3 | 7 January | paid | 12:00 |
| 6 | 203 | 3 | 7 January | paid | 12:00 |

- Row 2 is an **exact copy** of row 1. Drop one.
- Row 3 is an **older version** of row 4. The order was unpaid, then paid. Keep the newer.
- Rows 5 and 6 are **two real orders**. The ids differ, so the shop says these are two orders.

Four orders are true: rows 1, 4, 5 and 6. Now try the usual calls:

| Call | Rows kept | Number |
|---|---|---|
| `drop_duplicates()` | 1, 3, 4, 5, 6 | 5 |
| `drop_duplicates(subset=["customer_id", "ordered_on", "status"])` | 1, 3, 4, 5 | 4 |
| `drop_duplicates(subset="order_id")` | 1, 3, 5, 6 | 4 |
| newest `updated_at` per `order_id` | 1, 4, 5, 6 | 4 |

Look at the last three lines. All three keep four rows, and only one is right. The second lost a real order and kept both versions of 201. The third keeps the first row it meets, so order 201 is still unpaid and its money is missing from the report. **A correct row count proves very little.**

So a repeat is a question about the key, not about equal values. Which columns say "this is the same order", and which column says "this version is newer"? For us these are `order_id` and `updated_at`. If a table has no such columns, ask the owner of the source.

One case is left: two rows with the same id and the same time, but different values. Nothing in the file says which is true. We keep neither and report both.

## 6. Parse, with a second witness

After the profile we convert text to numbers and dates. The tempting tool is `errors="coerce"`, which turns everything unreadable into a missing value. It is safe only if you count what it did. A new missing value means "I could not read this". That is different from "the source left this empty", and the two must not be mixed. For guest orders the difference is real: a blank `customer_id` is a guest, but `customer_id = "x7"` is a fault.

```python
def parse_id(column):
    """Return whole-number ids, and a mask of values that are there but unreadable."""
    text = tidy_text(column).str.replace(r"\.0$", "", regex=True)
    readable = text.str.fullmatch(r"\d+", na=False)
    return text.where(readable).astype("Int64"), text.notna() & ~readable
```

`tidy_text` cuts spaces from both ends and turns blanks into missing values. The function hands back two things: the ids, and the rows where there was something it could not read.

### Dates

Is `05/01/2026` the 5th of January or the 1st of May? Suppose the file is day-first and we read it month-first. For the 365 days of 2026:

- In each month, days 13 to 31 cannot be a month number. Those 365 - 144 = 221 dates fail, and you notice.
- Days 1 to 12 exist in 12 months, so 12 x 12 = 144 dates can be read either way.
- In 12 of these, such as 03/03, day and month are equal, so nothing changes.
- The other 132 become a **wrong date without any error**. That is 132 / 365 = 36% of the year.

So never let a parser try formats until one fits. Name each format you accept. Our `parse_day` accepts `2026-01-05` and the day-first form with slashes. Everything else is reported. (`dayfirst=True` in pandas is [not strict](https://pandas.pydata.org/docs/reference/api/pandas.to_datetime.html), only a preference.)

Then call a second witness. Every order in the full export also has `ordered_at`, a timestamp from the shop's server that no person has typed. After parsing, the two must name the same day. If they do not, the row is rejected with the reason "ordered_on disagrees with ordered_at". (Here both columns are in UTC. If one were local time, they could differ by a day near midnight. That is [lesson 3.11](11-dates-and-time-series.md).)

### Units

Four values from the price column: 1200, 800, 12.00, 1500. Clearly 12.00 is in pounds. A tempting rule: "below 100 means pounds, so multiply by 100". On the day Mossgate sells a seed packet for 95 pence, it becomes 95 pounds.

Look for evidence instead:

- **The price list.** Is 100 times the value a price that this same product really has? If the product is a fern at 1200, then 12.00 x 100 = 1200 fits. If the product is a seed packet listed at 95, then 9500 fits nothing and the row stays as it is.
- **The payment.** Suppose order 102 arrives with the rose at 15.00 and two pots at 500. As written, that is 15 + 1000 = 1015. The customer paid 2500. With the rose at 1500, the items come to 2500 exactly.
- **The source.** Someone who runs the till system can tell you which version began to write pounds, and on which day.

Prices change during the year, so `clean_items` compares with the price list and with the prices on other order lines of the same product. When a value looks far too small and nothing confirms the repair, the row is rejected with "unit of price unclear". A rejected row is a question for a person. A wrong repair is a false number that nobody will question.

### Spellings

For cities, compare in lower case with the ends trimmed, and map to **one official list** that belongs to the shop. `LONDON ` and ` london` both find `London`. A name not on the list, such as `Ldn`, is reported. It gets an entry in a small table of known spellings after a person has looked at it.

## 7. Why is it missing?

`isna()` tells you that a value is missing. It cannot tell you why, and the right action depends on the reason:

| Reason | Example | What to do |
|---|---|---|
| It does not apply | a guest has no `customer_id` | keep it empty; show "guest" as its own group |
| Not known yet | no delivery date, because the parcel is on its way | keep it empty; it will be filled later |
| It was never asked | Dev's city | keep it empty; show "unknown" |
| It was lost on the way | the field was renamed in the export | repair the source and load again |
| The source leaves out zeros | no refund amount means no refund | fill with 0, if the source confirms it |

Only the last line fills in a value, and it needs a promise from the source.

**Why not fill with the average?** Because it invents certainty. Take three known values, 10, 20 and 30, and two missing ones. The mean is 20, so we write 20 twice. The mean stays 20. But the variance, the average squared distance from the mean, was

$$
\frac{(10-20)^2 + 0 + (30-20)^2}{3} = 66.7
$$

and is now $200 / 5 = 40$. The data looks calmer than it is, and we claim five values though we only ever saw three.

It is also a claim that the missing rows are like the others, and often they are not. If the shop's till fails when an order is large, the missing totals are the large ones, and any average of the rest is too low. So before dropping or filling, compare rows with and without the value. If the two groups differ, the gap itself is information.

Filling values for a model has its own rules: see lesson 4.6 (Preparing features).

## 8. The pipeline: nothing disappears

Now we build `clean_orders`. It returns two tables: the clean rows, and the rejected rows with a `reason`. One rule holds it together:

$$
\text{rows in} = \text{clean rows} + \text{rejected rows}
$$

The core is a column of reasons, empty at first. The first reason a row receives is the one it keeps:

```python
reason = pd.Series(pd.NA, index=raw.index, dtype="string")

def note(mask, text):
    reason.loc[mask & reason.isna()] = text

note(bad_order | parsed["order_id"].isna(), "no readable order_id")
note(parsed.duplicated(keep="first"), "exact copy")

version = parse_stamp(raw["updated_at"])
note(version.isna(), "unreadable updated_at")
alive = reason.isna()
newest = version[alive].groupby(parsed.loc[alive, "order_id"]).transform("max")
older = (version[alive] < newest).reindex(raw.index, fill_value=False)
note(older, "older version")
```

`transform("max")` writes the newest time of each order next to every row of that order, so we can compare row by row. ([Lesson 3.10](10-group-merge-reshape.md) explains `transform`.) The rest of the function checks for versions that disagree, unreadable customers and dates, the second witness, and a missing status.

**The order of the steps matters.** There are two traps:

- *Standardise before you compare.* ` Paid` and `paid` are not equal, so an exact copy would survive the check.
- *Choose the version before you check the date.* Suppose the newest version of an order has an unreadable date. If we removed that row first, the older version would become the newest one left, and an out-of-date order would enter the report. Our way, the order is held back and somebody sees it.

The index of both results is the row number in the export. Anyone can go from a rejected row to the exact line of the file.

### Keep a cleaning log

`cleaning_log` counts the rows for each reason and adds the rows kept. If they do not add up to the input, it raises an error. Add two columns that no program can write: the **evidence** for each rule, and **who confirmed it**. For example: "Prices in pounds, multiplied by 100. Evidence: equals the price list for the same product. Confirmed by the owner of the till export."

## 9. The lab: score the cleaning

In real life you never learn how many faults you missed. Here we can. `make_shop` builds a correct shop, and `make_dirty` damages a copy and keeps `answers`, a record of every planted fault. The cleaning functions never see `answers`. It is used only for scoring.

> Run it yourself: `python code/cleaning_lab.py` (from the folder `03-data-engineering/`)

The script writes the dirty shop to CSV files and loads them as text. It prints a profile, saves the five plots, cleans orders and items, and prints both logs. **Stop at the profile and the plots first.** Write down what you think is wrong before you read the logs.

Then it scores two methods against the correct tables: our functions, and the **baseline**, the simple method we want to beat: `dropna().drop_duplicates()`. For each it counts:

- **lost:** correct rows that are not in the result
- **extra rows:** repeats, or rows that should not exist
- **wrong values:** rows that are there, but with a value that differs from the truth

Then come the planted faults by kind: how many were found, and how many good rows were accused by mistake.

How to read it:

- **"Found" is not enough.** A function that rejects everything finds every fault. Read it next to "lost".
- **Look at who was lost.** Are the baseline's lost rows a random few, or one group of customers? Section 1 tells you what to suspect.
- **If our functions miss a price**, look at the product. Perhaps its true price appears nowhere else, so there was no evidence. Then the honest result is a rejected row, not a repair.
- **If the baseline does as well as ours on a table**, use the baseline there.
- **A perfect score is not proof for real data.** We wrote the cleaning rules knowing which kinds of fault are planted. Real exports have kinds that nobody planned. Exercise 4 adds one.

## 10. Where it breaks

**Rejecting is also a choice.** If one item of an order is set aside, the order total is wrong, and it looks right. Money must be reconciled at the end: rejected rows, with their value, belong in the report.

**Outliers are not errors.** An order for 400 pots may be a typing mistake or a garden centre. A rule such as "remove everything far from the average" deletes your best customer. An unusual value is a reason to look, not a reason to delete.

**The rules get old.** A new date format next month becomes a pile of rejected rows. That is good, because you notice. Watch the *share* of rejected rows on every run. [Lesson 3.24](../intermediate/24-data-quality-and-contracts.md) turns this into automatic checks.

**The best repair is upstream.** If the till writes pounds, your function repairs it for you, and every other team still has the fault. Report it with the row numbers from your log.

## Exercises

**1. By hand.** Rows, as (order, status, updated): (300, unpaid, 08:00), (300, paid, 09:00), (300, paid, 09:00), (301, paid, 10:00), (301, cancelled, 10:00). Which rows are kept, and what is the reason for each of the others? (Answer: one of the two rows (300, paid, 09:00) is kept, and the other is an exact copy. (300, unpaid) is an older version. Both rows of 301 have the same time and different values, so they are rejected as versions that disagree. 1 kept + 4 rejected = 5.)

**2. Find the evidence.** An item says pot, quantity 1, price 5.00. The list price of a pot is 500. The order has one more line, a fern at 1200, and the payment is 1700. Name two independent pieces of evidence for the repair. (Answer: 5.00 x 100 = 500 is the list price, and 500 + 1200 = 1700 is the payment.)

**3. Read a rejected row.** Take one row from the lab for each reason. Find its line in the CSV file. (Hint: labels start at 0 and the file has a header, so label n is line n + 2.) Would you have made the same decision?

**4. Harder.** Plant a new fault: in 1% of orders, `ordered_on` is moved by one month while `ordered_at` stays correct. Predict which reason catches it. Then write a fault that `clean_orders` cannot catch, and say what evidence would be needed. (Answer: the first is caught by "ordered_on disagrees with ordered_at". One that cannot be caught: a wrong but existing `customer_id`. Every field is valid, so you need another source, such as the name on the payment.)

## Check yourself

<details>
<summary>Why is drop_duplicates() on all columns not enough?</summary>

It misses older versions of the same order, because at least one column differs. Repeats must be decided by the key and the version time.
</details>

<details>
<summary>Your cleaned table has exactly the expected number of rows. Is it clean?</summary>

Not necessarily. In section 5, three methods kept four rows and only one kept the right four. Compare values and totals with another source.
</details>

<details>
<summary>What is wrong with "a price below 100 means pounds"?</summary>

It is a guess about size. A real price of 95 pence would be multiplied by 100. Use evidence such as the price list or the payment.
</details>

## Summary

- Load as text, profile, draw, and only then change something.
- Shapes of values and five simple plots show most faults: units, spellings, gaps, double loads and disagreement between sources.
- The same order means the same key. The newest version wins. Equal values under different ids are real orders.
- Repair only with evidence. Without it, reject the row and give the reason.
- Rows in = rows clean + rows rejected, on every run.

**Next: [3.10 Group, Merge and Reshape](10-group-merge-reshape.md).** The tables are clean. Now we combine them, and catch a merge that adds rows before anybody else does.

## Further reading

- pandas, [Working with missing data](https://pandas.pydata.org/docs/user_guide/missing_data.html). How each type stores a gap, and how sums treat it.
- Hadley Wickham, [*Tidy Data*](https://vita.had.co.nz/papers/tidy-data.html) (2014). What a clean table should look like, and five common ways it does not.
