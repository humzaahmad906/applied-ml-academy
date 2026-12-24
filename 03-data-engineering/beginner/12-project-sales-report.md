# 3.12 Project 1: From Messy Export to a Report You Can Defend

Mossgate Plants asks for one page: how much did we sell, where, and who has not paid? You get five CSV files. Three lines of pandas give a number for paid revenue. Then the owner asks, "Why is it lower than what the bank received?"

In this project you build a report that can answer that question. Every penny in the export ends up in one of two places: in the report's database, or in a list of rows set aside, with a reason.

By the end you will be able to:

- turn dirty files into a strict database that refuses bad rows
- prove with control totals that no money was lost on the way
- say which mistakes a control total cannot see
- write a report where every number has a definition

**You need:** lessons 3.2 to 3.11, above all [3.7 on designing tables](07-schema-design.md) and [3.9 on cleaning](09-look-then-clean.md). **Time:** about a day.

The code is in [`code/project_report/`](../code/project_report/). `report.py` is the product. `check.py` is the test. This lesson gives no scores: you fill in the form in section 7.

## 1. The task

**In:** a folder with `customers.csv`, `products.csv`, `orders.csv`, `order_items.csv` and `payments.csv`.

**Out:** a SQLite database and a one-page report with four parts:

| Part | Definition |
|---|---|
| Revenue by month and city | quantity x unit price, over orders with status `paid`, by order date in UTC and the customer's city on file |
| Repeat customers | known customers with two or more paid orders / known customers with at least one |
| Unpaid orders | not cancelled, and the payments add up to less than the items |
| Falling products | products in clearly fewer paid orders in October to December than in July to September |

Write the definitions before the code. "Revenue" could also mean money received, or all orders with the cancelled ones included. Each choice gives a different number.

## 2. Why the short version fails

Take the six small orders from lesson 3.2. The paid ones are worth 11600 pence in total. Now damage the export in three places:

- order 101 (one cactus, 800) is there twice. The older copy differs only in `updated_at`
- the rose in order 102 costs `15.00`, in pounds, where all other prices are in pence
- there is an item for order 999, a fern at 1200, and no order 999

The short version removes exact copies, joins orders to items, keeps `paid`, and adds up:

| Order | Added by the join | Truth |
|---|---|---|
| 100 | 2900 | 2900 |
| 101 | 800 + 800 = 1600 | 800 |
| 102 | 15 + 1000 = 1015 | 2500 |
| 104 | 3000 | 3000 |
| 105 | 2400 | 2400 |
| **Total** | **10915** | **11600** |

The two copies of order 101 differ in one column, so `drop_duplicates()` keeps both. The item of order 999 disappears in the join without a word.

Look at the size of the mistake. One fault adds 800 and another removes $1500 - 15 = 1485$. Together that is $800 - 1485 = -685$. **Faults cancel each other**, so a total that looks reasonable says little about the rows below it.

## 3. The pass marks, fixed now

Write these down before you see a result:

| Part | Mark |
|---|---|
| Money | the export equals the database plus the rows set aside, to the penny |
| Second witness | for each paid order, payments equal items, or the order is explained |
| Faults | each planted fault is repaired or set aside with a reason; none missed |
| Good rows | every order without a fault arrives unchanged |
| Same again | a second run gives the same database |

The marks need each other. A program that rejects everything passes "money" and "faults", because everything is on the list of rejected rows. It fails "good rows".

## 4. Build it

### Step 1: make the export

`check.py` builds the shop, plants the faults and writes the files. Run it from the folder `03-data-engineering/`:

```bash
python code/project_report/check.py
```

The files are in `code/project_report/out/7/exports/`, where 7 is the random seed. The script also knows the true answers, but it never gives them to `report.py`. That separation is what makes the test honest.

Look at the CSV files before you read on, and write down each fault you find.

### Step 2: read everything as text

```python
def read_export(folder):
    return {t: pd.read_csv(Path(folder) / f"{t}.csv", dtype=str) for t in TABLES}
```

If pandas guesses the types, a column with `1200` and `12.0` becomes a column of floats, and the text that showed the difference is gone.

### Step 3: clean the orders

`clean_orders` from lesson 3.9 does this part. It keeps the newest version of each order and returns the other rows with a reason. The older version matters here. In this export, the older versions still say `unpaid`. Keep the wrong copy, and a customer who has paid gets a reminder.

For a day-first date such as `12/01/2026` there is a witness: `ordered_at`, the time of the order, is still correct. Without it, this could be 12 January or 1 December.

### Step 4: find the unit of a price

Which prices are in pounds? "Everything below 100" is tempting, and wrong in both directions. A label may really cost 60 pence, and a large palm at 120 pounds would be read as 120 pence.

We have better evidence: the catalogue. Prices change during the year, but not by a factor of 100. So we try both readings and keep the one that lies between half and twice the catalogue price:

```python
fits = [int(p) for p in (number, number * 100)
        if p == int(p) and catalogue / 2 <= p <= catalogue * 2]
return fits[0] if len(fits) == 1 else None
```

By hand, for the rose with a catalogue price of 1500, so the allowed range is 750 to 3000:

| Text | Read as pence | Read as pounds | Result |
|---|---|---|---|
| `1500` | 1500, fits | 150000, no | 1500 |
| `15.00` | 15, no | 1500, fits | 1500 |
| `150` | 150, no | 15000, no | unclear |

**Can both readings fit?** The two readings differ by a factor of 100. The range from half to twice has a width of $2/0.5 = 4$. Two numbers that are 100 times apart cannot both be inside a range that is 4 wide. With a factor of 10 in each direction they could, because $10 \times 10 = 100$.

`number` is a `Decimal`, Python's type for exact decimal numbers, not a float. As a float, `19.99 * 100` is slightly less than 1999, and `int()` cuts it to 1998. That loses one penny per item, and "to the penny" fails.

### Step 5: set rows aside, and take the whole order

A price that fits neither reading is not repaired. Setting aside only that line is a trap. Take order 102 with the rose unreadable: the order would stay with only its two pots, worth 1000 where the truth is 2500.

So one unclear line holds back the **whole order**: the order, all its items and its payments. The same happens when `clean_orders` rejects an order. Each row goes to the table `rejected`, with its source, its reason, its value if known, and its original text.

Repairs get a record too. The table `cleaning_log` lists each city spelling that was changed, what it became and how often. Somebody who knows the business can check that list in a minute.

A missing city stays empty and appears in the report as `unknown`. Guests appear as `guest`. The first is a hole in our data, the second is a customer without an account.

### Step 6: let the database say no

The cleaned rows go into strict tables. This is part of the schema:

```sql
CREATE TABLE order_items (
    order_id INTEGER NOT NULL REFERENCES orders,
    line_no INTEGER NOT NULL,
    product_id INTEGER NOT NULL REFERENCES products,
    qty INTEGER NOT NULL CHECK (qty > 0),
    unit_price_pence INTEGER NOT NULL CHECK (unit_price_pence > 0),
    PRIMARY KEY (order_id, line_no)) STRICT;
```

Why check again after cleaning? The Python code can have a bug, and the constraints do not share it. [`STRICT`](https://www.sqlite.org/stricttables.html) (SQLite 3.37 or newer) refuses a value like `12.5` in an integer column, and [foreign keys are off by default](https://www.sqlite.org/foreignkeys.html) in SQLite, so the program turns them on for its connection. (Checked on 23 December 2026.)

If a constraint fails, the program stops. You have met a fault that you did not plan for, and a stopped program is cheaper than a wrong report.

The database is built in a second file, `shop.db.new`. Only when it is complete does `os.replace` put it in the place of the old one. If the program stops halfway, the old database is still whole. And each run starts from nothing, so a second run cannot add rows twice.

## 5. Prove it: control totals

A **control total** adds up the same thing on two sides of a process. Every item row has to be somewhere, so:

$$
\text{items in the export} = \text{items in the database} + \text{items set aside}
$$

By hand, with the damaged export from section 2, after the price has been repaired:

- the eight real items are worth 12800, and the item of order 999 is worth 1200. **Export: 14000**
- the database holds the paid orders, 11600, and the cancelled order 103, 1200. **Database: 12800**
- order 999 is set aside. **Set aside: 1200**

And $12800 + 1200 = 14000$. Nothing is lost, and the gap between 14000 and the revenue of 11600 is explained: 1200 cancelled, 1200 without an order.

### What this total cannot see

Both sides of the equation use the same price rule. If the rule reads a price wrongly, it is wrong on both sides, and they still agree.

So we need a **second witness** that never touched the price column: the payments. Order 102 was paid with 2500. Read the rose as 15 pence and the items add up to 1015, which is not 2500. Read it as 1500 and they agree. This works for each paid order separately, so faults in two orders cannot cancel.

Two kinds of mistake get past both checks:

1. **A move between months.** Read `12/01/2026` as 1 December and the 3000 of order 104 goes from January to December.
2. **A move between cities.** Write Leeds for London and the money is still all there.

Totals protect the amount, not the label on it. For labels you need other evidence: `ordered_at` for the date, a list of real cities for the spelling, and a sample of rows compared by eye.

## 6. Two parts of the report that can mislead

### Repeat customers

In the small shop, Ada has three paid orders and Ben has one. Chloe's only order was cancelled, and order 105 belongs to a guest. So the answer is 1 of 2, or 50%.

The guest is left out, but must be mentioned. If Ada orders once without logging in, that order looks like a stranger. This data cannot tell us how often that happens.

### Falling products

> Optional, go deeper: why the limit has a square root in it. The rule, the table and the two warnings are not optional.

Suppose a product was in 40 orders one quarter and in 30 the next. Is it falling? Counts move by themselves, even if nothing changes. For a count of separate, independent orders, the variance is about as large as the count itself (this is the Poisson distribution). The variances of two independent counts add up, so the difference has a standard deviation of about $\sqrt{40 + 30} = 8.4$. A fall of 10 is close to one standard deviation, so it proves nothing.

The report lists a product when the fall is more than two standard deviations:

$$
a - b > 2\sqrt{a + b}
$$

| Before | After | Fall | Limit | Listed? |
|---|---|---|---|---|
| 40 | 30 | 10 | $2\sqrt{70} = 16.7$ | no |
| 40 | 18 | 22 | $2\sqrt{58} = 15.2$ | yes |

We count orders and not units, because three pots in one basket are one decision.

Two warnings belong next to this list. First, we test 30 products. With this limit, a product that has not changed is still listed about 2.3% of the time, just by chance, so we expect $30 \times 0.023 \approx 0.7$ false names. Second, a plant shop has seasons. One year of data cannot separate a season from a decline. Say so.

## 7. Score it and write the report

> Run it yourself: `python code/project_report/check.py` (from the folder `03-data-engineering/`)

The script runs `report.py` twice on the dirty files and compares the database with the true shop. Read its output in this order:

1. **`left unexplained`.** This is true paid revenue, minus the database, minus the orders set aside. Anything except zero is a bug. Find it first.
2. **`missed`.** A number above zero means that a fault of this kind passed without a repair or a reason. Follow one example through `clean`.
3. **`orders with no fault`.** All of them must be right. If some are not, your cleaning does damage.
4. **`set aside`.** Allowed, but it costs. Each order there is missing from the revenue.
5. **`one-liners`.** The short version from section 2, which here also drops rows with holes. If it is close to the truth, remember that faults can cancel.

**How the test stays honest.** You will change your code while you look at seed 7. Your rules may then fit seed 7 only. When you are finished, run a seed that you have never used, once:

```bash
python code/project_report/check.py --seed 21
```

If this one fails and seed 7 passes, a rule was too narrow. Report the failure, repair the rule, and use another new seed for the next score. A new seed gives new rows but the same kinds of fault, so it says nothing about a kind that nobody planted.

Copy this form and fill it in:

| Part | Mark | Seed 7 | New seed | Pass? |
|---|---|---|---|---|
| Item money left unexplained | 0 | | | |
| Payment money left unexplained | 0 | | | |
| Paid orders where payments differ from items | 0, or explained | | | |
| Faults missed, all kinds | 0 | | | |
| Good rows changed or lost | 0 | | | |
| Second run gives the same database | yes | | | |

**In words**

- Paid revenue, and what is not in it.
- Three rows that were set aside, and what you would ask the person who made the export.
- One thing in this report that you would not bet on, and why.

## Where it breaks

- **The catalogue is dirty too.** We trust `products.csv`. If a catalogue price is in pounds, the rule turns every correct price of that product into an unclear one. Many orders set aside for one product is the sign.
- **A new spelling.** `tidy_city` repairs spaces and capitals. "Lodnon" becomes a city of its own. Read the list of cities in the report each time.
- **The city is the city on file.** If Ada moves, all her old orders move with her. [Lesson 3.19](../intermediate/19-history-and-as-of.md) repairs this.

## Exercises

**1. By hand.** The damaged export of section 2 also has a payment of 1200 for order 999. What are the three payment totals: export, database and set aside? (Answer: the six real payments are 11600, so the export has 12800, the database 11600, and 1200 is set aside.)

**2. The range.** A product costs 300 in the catalogue. Which of these can be read, and as what: `3`, `299`, `7.00`, `450`? (Answer: the range is 150 to 600. `3` becomes 300, `299` stays 299, `450` stays 450. `7.00` is unclear: 7 is too low and 700 too high.)

**3. Break the second witness.** Change the price rule: read every text as pence, and drop the range check. `15.00` is then 15. Which control total still agrees, and which one complains? Predict first. (Answer: export against database plus set aside still agrees, because both sides use the same rule. The count of paid orders where payments differ from items rises. A price such as `11.99` is no whole number of pence, so that order is held instead.)

## Check yourself

<details>
<summary>The control total agrees to the penny. Is the report right?</summary>

Not yet. The money is all there, but it can be in the wrong month or city. And if both sides use the same wrong rule, they agree on a wrong amount.
</details>

<details>
<summary>Why hold back a whole order when only one line is unclear?</summary>

Without that line the order's total is wrong, and nothing shows it. An order that is missing with a reason is honest.
</details>

## Summary

- Faults can cancel, so a total that looks normal is no evidence.
- Every row goes to the database or to a list with a reason. Then the money can be reconciled to the penny.
- A control total protects amounts, not labels. Add a witness that does not share your rule.
- Repair only with evidence, and hold the whole order if one line is unclear.
- Build on one seed, and report the score of another.

**Next: [3.13 Getting Data from Files and APIs](13-files-and-apis.md).** In the project, somebody had already put the files in a folder. Now we fetch the data ourselves, and a script that ends without an error has read only the first page.

## Further reading

- [SQLite: STRICT tables](https://www.sqlite.org/stricttables.html) and [foreign key support](https://www.sqlite.org/foreignkeys.html).
- [pandas: `read_csv`](https://pandas.pydata.org/docs/reference/api/pandas.read_csv.html).
