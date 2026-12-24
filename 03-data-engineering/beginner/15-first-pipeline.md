# 3.15 Your First Pipeline

On Monday, somebody at Mossgate Plants, our invented shop, loads the file with all orders. At the very end the program stops with an error about the disk. So they start it again, and this time it finishes. The report now says £232.00.

The truth is £116.00. The first run had already saved its rows before it stopped. The second run saved them again: 11600 pence became 23200.

Starting it again was the natural thing to do. The program should have allowed it. In this lesson you build one that does.

By the end you will be able to:

- split a load into three steps with a clear place between them
- write a step that you can run twice without counting anything twice
- run the pipeline for any day, not only for today
- stop it at every point, and show that a new run repairs it
- give the code a home with settings and a test

**You need:** [lesson 3.6](06-writing-and-transactions.md) (transactions), [lesson 3.9](09-look-then-clean.md) (cleaning), [lesson 3.13](13-files-and-apis.md) (raw files and the shop's API) and [lesson 3.14](14-where-data-lives.md). From course 1: [git](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md) and [tests](../../01-python-software-engineering/beginner/19-tests.md). **Time:** about 2 hours.

The code is in [`code/first_pipeline.py`](../code/first_pipeline.py). It needs only Python and the files of lesson 3.13.

## 1. Script or pipeline?

A **script** gives you a result once. You watch it, and if something looks wrong, you repair it by hand.

A **pipeline** gives the right result again tomorrow, and also after it stopped in the middle. Nobody watches it. The size of the data and the name of the tool do not matter.

So we do not ask only "does it work?". We also ask "what is left behind if it stops here, and what happens when it starts again?".

## 2. Three steps, three places

| Step | Reads from | Writes to | Its job |
|---|---|---|---|
| `land` | the API | **raw**: files, one folder per day | save what the sender said, unchanged |
| `clean` | raw | **clean**: tables `clean_orders` and `clean_items` | types, rules, one row per thing |
| `publish` | clean | **report**: table `daily_sales` | the numbers that people read |

Why not one step that does it all? Suppose the report is wrong. With three places you can walk back: is the clean table wrong too, or already the raw file? With one big step you can only guess.

At work you will hear three words for this. **Extract** is taking the data from the source, **transform** is changing it, and **load** is writing it into the database. **ETL** changes the data before it goes into the database. **ELT** loads it first and changes it there. The order matters less than one habit: **keep the raw data.** Then you can correct a mistake in any later step and build everything again.

## 3. Three rules

**Rule 1. Nobody edits raw.** It is your proof of what the sender said. If a price in it is wrong, correct it in `clean`, where everybody can see the correction. Only `land` writes there, when it fetches a day again.

**Rule 2. Each step reads only the place before it.** `publish` never looks into the raw files, and `clean` never calls the API. If `clean` asked the API again, a second run could see other data than the first, and you could not explain the difference.

**Rule 3. Running a step twice gives the same as running it once.** You know the word from lesson 3.6: the step is **idempotent**. This is the rule that the program in the story broke.

## 4. The day is an argument

Our pipeline works on one day at a time. We tell it which one:

```python
run_day("2026-01-12", base_url, home)
```

It is tempting to write `date.today()` inside a step, since the pipeline will run every day anyway. Do not do it. If you repair 12 January on the 20th, the step would load the wrong day and report success. The day comes from outside, always. [Lesson 3.23, section 3](../intermediate/23-orchestration-and-backfills.md#3-the-data-day-is-not-today) works through two such accidents, if you want to see them now.

Working by day has a second advantage. If one day is wrong, you run that day, and the others are not touched.

## 5. One day by hand

Before we write code, let us load 12 January on paper. The shop has two orders for that day. Ada in London bought for 3000 pence, and a guest bought for 2400. The guest has no city, so we write "unknown":

$$
3000 + 2400 = 5400
$$

Now run it twice, in two ways:

| | INSERT alone | DELETE the day, then INSERT |
|---|---|---|
| after the first run | 5400 | 5400 |
| after the second run | **10800** | **5400** |

In the second way, the first run deletes nothing, because there is nothing to delete. The second run removes its own old rows and writes them again. You may run it a hundred times.

### What if it stops between the two?

The new way has a dangerous moment. After the DELETE and before the INSERT, 12 January is empty. If the program stops there, a correct day is gone.

The answer is in lesson 3.6: put both into **one transaction**. If the program stops before COMMIT, the database takes the DELETE back. A reader sees the old day or the new day, and never the gap.

```sql
BEGIN;
DELETE FROM daily_sales WHERE day = '2026-01-12';
INSERT INTO daily_sales ...;
COMMIT;
```

If you remember one thing from this lesson, remember this pattern.

### Would a key not be enough?

`daily_sales` has the primary key `(day, city)`. With INSERT alone, the second run would stop with an error, because the row for 12 January and London is already there. That is much better than a wrong total. But it does not repair anything: you can no longer run the day again. Use both. The DELETE makes the second run possible, and the key shouts if you ever forget the DELETE.

## 6. Build it

Make a file `my_first_pipeline.py` in the folder `code/`, and write the three steps yourself as you read. `first_pipeline.py` gives you the parts around them, so that you can start at once:

```python
from fetch_lab import fetch_orders, read_orders, split_order
from first_pipeline import connect, raw_folder, report_rows, transaction
```

`raw_folder(day, home)` gives the path of a day's raw folder. `connect(home)` opens the database `shop.db` in the folder `home`, creates the tables if they are missing, and closes it at the end. `transaction(db)` is the BEGIN, COMMIT and ROLLBACK of lesson 3.6 as a `with` block.

### Step 1: land

The hard work was done in lesson 3.13. `fetch_orders` reads every page, compares the count with the total, and writes the manifest last:

```python
def land(day, base_url, home):
    return fetch_orders(base_url, raw_folder(day, home), day)
```

Is it safe to repeat? Yes. It replaces the folder of that day. If it stops halfway, there is no manifest, and the next step refuses the folder.

### Step 2: clean

```python
def clean(day, home):
    orders, items = [], []
    for document in read_orders(raw_folder(day, home)):
        order, lines = split_order(document)
        if order["ordered_on"] != day:
            raise ValueError(f"order {order['order_id']} is not of {day}")
        orders.append(order)
        items += [{**line, "day": day} for line in lines]
    with connect(home) as db, transaction(db):
        db.execute("DELETE FROM clean_items WHERE day = ?", (day,))
        db.execute("DELETE FROM clean_orders WHERE day = ?", (day,))
        db.executemany("INSERT INTO clean_orders ... VALUES ...", orders)
        db.executemany("INSERT INTO clean_items ... VALUES ...", items)
```

(The two INSERT lines are shortened here. Copy them from the file. `executemany` runs an INSERT once for each row, and `{**line, "day": day}` is a copy of the dict with the day added.) Read it in three parts:

- **First read, then write.** `read_orders` checks the manifest and raises an error if a page is missing or changed. All reading is finished before the transaction begins. If a file is bad, the tables have not been touched.
- **An order of another day is an error.** We delete by day. An order of the 11th inside the folder of the 12th would escape that DELETE, so we refuse it.
- **The tables have rules**, as in [lesson 3.7](07-schema-design.md). A status must be one of three words, a quantity must be above zero, and `order_id` is a key. If one row breaks a rule, the whole day is rolled back.

The shop's API sends tidy data, so there is little to clean here. For a messy source, this is the place for everything from lesson 3.9.

### Step 3: publish

```python
def publish(day, home):
    rows = report_rows(day, home)
    with connect(home) as db, transaction(db):
        db.execute("DELETE FROM daily_sales WHERE day = ?", (day,))
        db.executemany("INSERT INTO daily_sales (day, city, orders, sales_pence) "
                       "VALUES (?, ?, ?, ?)", rows)
```

`report_rows` is one query. You could have written it after lesson 3.4:

```sql
SELECT o.day, coalesce(o.city, 'unknown') AS city,
       count(DISTINCT o.order_id) AS orders,
       sum(i.qty * i.unit_price_pence) AS sales_pence
FROM clean_orders AS o JOIN clean_items AS i ON i.order_id = o.order_id
WHERE o.day = ? AND o.status = 'paid'
GROUP BY o.day, coalesce(o.city, 'unknown')
```

The join gives one row per item, so an order with two items appears twice. That is right for the sum and wrong for a plain count. Hence `count(DISTINCT ...)`.

### All three together

```python
def run_day(day, base_url, home):
    land(day, base_url, home)
    clean(day, home)
    publish(day, home)
```

If a step raises an error, the ones after it do not run. So a broken raw file never reaches the report. The report keeps its last good rows.

### Watch one day pass through

Start the shop's API in one terminal, and leave it running:

> Run it yourself: `python code/shop_api.py --port 8103` (from the folder `03-data-engineering/`)

In a second terminal, run only the first step:

> Run it yourself: `python code/first_pipeline.py --day 2026-01-12 --stop-after land`

Open the folder `data/shop/raw/orders/2026-01-12/` and read the page. You see orders 104 and 105 as the API sent them. The last lines on the screen say how much of the day is in each place. Raw has files, clean and report have nothing.

Then use `--stop-after clean`, and then leave the option out. Each time, one more place is filled. Run the last command again. Nothing changes, and that is the point.

## 7. All days by hand

The shop has orders on four days: 5, 7, 9 and 12 January. This is the full report, worked out from the orders and not from the program:

| Day | City | Sales in pence |
|---|---|---|
| 5 January | London | 2900 |
| 7 January | London | 800 |
| 7 January | Leeds | 2500 |
| 12 January | London | 3000 |
| 12 January | unknown | 2400 |

The sum is 11600 pence, the £116.00 from the start. Now test your own file against it. Our script has this table as `BY_HAND`. Put this at the end of your file, and run `python code/my_first_pipeline.py`:

```python
with serve(order_documents(TINY)) as base_url:
    for day in ["2026-01-05", "2026-01-07", "2026-01-09", "2026-01-12"] * 2:
        run_day(day, base_url, "data/mine")
assert sales("data/mine") == BY_HAND
```

`* 2` runs every day twice. `serve` and `order_documents` come from `shop_api`, `TINY` from `shop_data`, and `sales` and `BY_HAND` from `first_pipeline`. No error means that you have built a working pipeline.

Where is 9 January? Its only order was cancelled, so there is nothing to add up, and the day has no row. But a day that was never loaded has no row either. In the report, these two look the same. [Lesson 3.16](16-run-it-every-day.md) separates them, with a small file that says up to which day the report is complete.

## 8. The lab: stop it everywhere

> Run it yourself: `python code/first_pipeline.py`

The lab starts the API itself and works in a temporary folder. In our file, `clean` and `publish` have one more argument, `after`. It is the small hook that you know from `place_order` in lesson 3.6. Normally it does nothing. Here it stops the program at a chosen place.

1. **Four days, twice.** After each run, the report is compared with the table from section 7. The second line must be the same as the first.
2. **Stop at five places, on an empty folder.** The stops are after each step, and also between the DELETE and the INSERT of `clean` and of `publish`. For each stop you see how far the day came, and the total after a new run. That total must be 5400 every time.
3. **The same stops, when the report was already right.** Now ask what a reader sees while the pipeline lies there, broken. It must be the full 11600, also for the stop in the middle of `publish`. If a day is missing there, the DELETE was saved without its INSERT.

Then look at the fault from the beginning:

> Run it yourself: `python code/first_pipeline.py --append`

This version uses INSERT alone, into a table without a key. It loads all four days and then publishes 12 January again. Work out the total before you run it (exercise 1). Notice that it ends without an error.

**What the lab does not show.** We stop the program with an error of our own. If the power fails, no `except` block runs, and the database itself throws away the unfinished transaction. Lesson 3.6, exercise 4, tests that.

## 9. A home for the code

So far the pipeline is one file in a course. If it were yours, it would need a folder that another person can open and understand:

```text
shop-pipeline/
    README.md            what it does, how to run it, whom to ask
    pipeline.py          land, clean, publish, run_day
    settings.py          the address of the API, the folder for the data
    tests/
        test_pipeline.py
    .gitignore           data/ and .env
```

- **Settings in one place.** The address and the folder differ between your laptop and a server. Read them once, at the start, as in [lesson 1.23](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md).
- **No data and no secrets in git.** The folder `data/` can be large and private. Keys go into the environment, or into a `.env` file that git ignores ([lesson 1.14](../../01-python-software-engineering/beginner/14-what-a-commit-stores.md#7-files-that-do-not-belong-in-the-history)).
- **One test.** If you write only one, write this one:

```python
def test_a_day_may_run_twice(tmp_path):
    with serve(order_documents(TINY)) as base_url:
        run_day("2026-01-12", base_url, tmp_path)
        run_day("2026-01-12", base_url, tmp_path)

    assert sales(tmp_path) == {("2026-01-12", "London"): 3000,
                               ("2026-01-12", "unknown"): 2400}
```

`tmp_path` is an empty folder that pytest makes for each test.

## 10. What it cannot do yet

**Late orders.** An order for 7 January reaches the shop's system on the 9th. We loaded the 7th on the morning of the 8th, so we missed it. If somebody tells you, run the 7th again, and the report is right. But somebody has to know. Finding such orders without being told is the subject of [lesson 3.22](../intermediate/22-incremental-loading-and-cdc.md), and running many days again is in [lesson 3.23](../intermediate/23-orchestration-and-backfills.md).

**Starting itself.** You still have to type the command. That is the next lesson.

## 11. Where it breaks

- **Two steps write to one table.** Step A deletes the day and writes London, and step B deletes the day and writes Leeds. The one that runs last wins. Give each table exactly one step that writes it.
- **A step goes back to the source.** `publish` needs the product name and quickly calls the API for it. Now the report depends on the hour at which it ran. Fetch the name in `land`, and pass it on.
- **The same path in five places.** The path of the database is typed into five functions. You change four. The fifth goes on writing to the old file, without any error. Our code has it once, in `connect`.
- **The API is down when you repeat a day.** `land` replaces the raw folder, so the old one is no longer complete if the new fetch fails. The report keeps its rows, because `publish` was never reached. Run the day again when the API is back.
- **The source is empty by mistake.** The API answers "0 orders" for a normal Monday because it is itself broken. Our pipeline would then replace a good day with nothing. Lesson 3.16 adds checks before `publish`.

## Exercises

**1. By hand.** With INSERT alone, days 5, 7, 9 and 12 run once. Then day 12 runs again. What is the total? (Answer: 11600 + 5400 = 17000 pence.)

**2. Stopped halfway.** The program runs 12 January for the first time and stops after `clean`, before `publish`. What does the reader see, and what repairs it? (Answer: a report without 12 January. Run the day again. `land` and `clean` replace what they wrote, and `publish` adds the day.)

**3. Count the cancelled orders.** Add a column with the number of cancelled orders to the report. Which day gets its first row? (Answer: 9 January. It has one cancelled order and sales of 0. Remove the condition on `status` from the WHERE, and use two CASE expressions as in lesson 3.4: one that adds up only paid items, and one that counts only cancelled orders. The count of paid orders needs one too.)

**4. A quick repair.** A price in a raw file is wrong, and a colleague corrects it there by hand. What have they lost? (Answer: the proof of what the sender sent. `read_orders` now refuses the folder too, because the checksum no longer fits. And the correction disappears when the day is fetched again. Correct it in `clean`, with a note that says why.)

**5. Harder.** Write a test that fails if `publish` does its DELETE and its INSERT in two transactions. (Answer: run the day once. Then call `publish` again with a hook that raises an error at `"publish: delete"`, and catch the error with `pytest.raises`. Now read `sales(home)`. The day must still be there. With two transactions the DELETE is already saved, so the day is gone and the test fails. Try it: break `publish` on purpose and watch the test turn red.)

## Check yourself

<details>
<summary>What makes a program a pipeline and not a script?</summary>

It gives the right result again tomorrow, and also after it stopped in the middle, without somebody who watches and repairs it.
</details>

<details>
<summary>Why are DELETE and INSERT in one transaction?</summary>

If the program stops between them, the database takes the DELETE back. Otherwise a day that was correct would be gone.
</details>

<details>
<summary>The report is wrong for one day. Where do you look first?</summary>

Compare the places in order. Is the raw file right? Is the clean table right? The first place that is wrong tells you which step to repair.
</details>

<details>
<summary>Why is the day an argument, and not worked out inside a step?</summary>

So that a repair next week loads the same day as the first run. A step that asks for today's date loads another day each time.
</details>

## Summary

- Raw, clean, report: three places, and one step that writes each of them. When a number is wrong, you can find out where it went wrong.
- Nobody edits raw, and each step reads only the place before it.
- Delete the day and insert it again, in one transaction. Then a second run does no harm.
- The day comes from outside.
- Stop your pipeline everywhere and run it again, before real life does it for you.

**Next: [3.16 Run It Every Day](16-run-it-every-day.md).** The pipeline works when you start it by hand. Next it has to run without you, and somebody has to hear about it when it does not.

## Further reading

- [SQLite: Transaction](https://sqlite.org/lang_transaction.html). What BEGIN IMMEDIATE does, and when a transaction is taken back.
- [The Twelve-Factor App: Config](https://12factor.net/config). One page on why settings do not belong in the code.
- [pytest: temporary folders](https://docs.pytest.org/en/stable/how-to/tmp_path.html). More about `tmp_path`.
