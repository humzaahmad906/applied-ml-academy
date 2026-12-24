# 3.17 Project 2: A Small Daily Pipeline

The owner of Mossgate Plants asks for one page every morning: what did we sell, in which city, and who has not paid in full? The orders come from the shop's API. The payments come once a day as a file.

You know every part of this from the last four lessons. Now you put them together yourself, and then two weeks go wrong in six ways.

By the end you will be able to:

- build a pipeline from two sources, step by step, and test each step
- load the same data twice without counting it twice
- let a bad day wait, and catch up later
- hand over a daily page with a date that is true and a runbook

**You need:** lessons [3.13](13-files-and-apis.md) to [3.16](16-run-it-every-day.md), joins from [3.3](03-joins.md), and the upsert from [3.6](06-writing-and-transactions.md#6-upsert-insert-or-update-if-it-exists). **Time:** about two days.

The code is in [`code/project_small_pipeline/`](../code/project_small_pipeline/). You write `pipeline.py`. `check.py` tests it. `report.md` is the form for the end. It needs only Python, no other packages.

## 1. The task

**In:** the orders of 1 to 14 June 2026 from the API, 20 per page, and a folder called `drop` with the payments files. All data is invented. The morning of one day loads the day before: 2 June loads 1 June.

**Out:** a folder called `home` with these results:

| Result | Content |
|---|---|
| `report.db`, table `daily_sales` | `day, city, orders, sales_pence` |
| `report.db`, table `unpaid` | `order_id, owed_pence` |
| `review.csv` | `day, order_id, city_as_sent`: cities that a person must look at |
| `status.json` | `last_good_day`, and what else you want to say |
| `page.txt` | the page for the owner |
| `raw/` | every file as it came |

Three definitions, fixed before the code:

- **Sales** are quantity x unit price, over orders with status `paid`, by order date and city. An order without a known city counts under `unknown`.
- **Not paid in full** means: the order is not cancelled, and the payments received up to the last good day add up to less than its items. The status does not decide this: an order can say `paid` and still owe money.
- **Last good day** means: this day and all days before it are loaded.

### One order by hand

Take order 102 from the small shop: one rose at 1500 and two pots at 500, together 2500 pence. Suppose that only 1500 pence arrived. Then it owes $2500 - 1500 = 1000$.

Now join its items directly to its payments. The order has two item rows and one payment, so the payment appears in both rows and adds up to $2 \times 1500 = 3000$. So the order looks paid, and nobody asks for the 1000 pence. You will meet this trap in step 4.

## 2. What will go wrong

| When | What happens | What your pipeline should do |
|---|---|---|
| every day | the orders fill more than one page | read all pages, and compare the count |
| 4 June | cities typed as `LEEDS ` and ` leeds`, and one `Lodnon` | the first two are Leeds; the third is `unknown` and goes to `review.csv` |
| morning of 7 June | the payments file of 6 June has fewer rows than its manifest says | let 6 June wait; the next morning the whole file is there |
| morning of 8 June | the program is started twice at the same time | the second one stops and changes nothing |
| morning of 11 June | the payments of 9 June come again, in a file with another name | count no payment twice |
| mornings of 12 and 13 June | the computer is off | an outside check says "late"; on 14 June, three days are loaded |

You know the problems in advance here. At work you do not. So no line of your code should name one of these dates.

## 3. The pass marks, fixed now

1. The results are right to the penny on every morning.
2. A second run of each morning changes nothing.
3. 6 June never appears half.
4. The second program changes nothing.
5. The payments of 9 June count once.
6. On 14 June the page has caught up.
7. The late notice is right on all 14 mornings.
8. Raw files stay as they were when their day was loaded.

And all of this again with a **seed** that you have not used before. A seed is the number from which the script makes its random orders. Another seed gives other orders.

## 4. Build it in seven steps

Open `pipeline.py`. The imports, the function `connect` and most of the tables are there. Nine functions and one table are missing. The last lines, a small command line, are finished too. You need them in section 6. Start the check before you write anything:

> Run it yourself: `python code/project_small_pipeline/check.py` (from the folder `03-data-engineering/`)

It stops at step 1 and says that this step is not written yet. Work like that: write one step, run the check, read what it says. It shows the line in your file, or the first number that differs. `--step 3` checks step 3 alone.

The files of each check stay in `code/project_small_pipeline/out/7/`, in a folder per step. Open them.

There is no finished solution in the folder. If you are stuck, open the hint, and then `code/first_pipeline.py` and `code/daily_run.py`. They have the same shape. Keep a copy of the untouched `pipeline.py`, in case you want to start again.

### Step 1: land the orders

**Write** `land_orders(day, base_url, home)`. It saves all pages of one day in `home/raw/orders/<day>/`, with a manifest.

**Look back at** [lesson 3.15, step 1](15-first-pipeline.md#step-1-land). It is the same function under another name.

### Step 2: land the payments

**Write** `land_payments(day, drop, home)`. The file of 1 June is `payments-2026-06-01.csv`, and its manifest is `payments-2026-06-01.manifest.json`. Sometimes the sender uses more than one file for a day, so take every file whose name begins with `payments-<day>`.

Check each file against its manifest. If all are good, copy the files and their manifests, byte for byte, to `home/raw/payments/<day>/`.

**Look back at** [lesson 3.13, section 4](13-files-and-apis.md#4-a-file-that-is-half-there).

**Think first:** what should happen if there is no file at all? A loop over an empty list does nothing and gives no error.

<details>
<summary>Hint</summary>

`Path(drop).glob(f"payments-{day}*.csv")` finds the files. `path.with_suffix(".manifest.json")` gives the name of the manifest. `read_drop` raises `Incomplete` for a cut file. For an empty list, you raise it yourself. Check all files before you copy the first one.
</details>

### Step 3: clean

**Write** `tidy_city(text)`. It returns the city as it stands in the list `CITIES`, or `None`. Do not guess that `Lodnon` is London. A person should decide that, and the review list asks them.

**Add** the table `clean_payments` to `SCHEMA`, with `payment_id`, `order_id`, `amount_pence` and `paid_on`. Decide what its key is. Read the row for 11 June in section 2 again before you do.

**Write** `clean(day, home)`. It reads the raw files of the day and fills the three clean tables. Keep the city twice: `city` is the tidy one, and `city_as_sent` is exactly what came.

**Look back at** [lesson 3.15, step 2](15-first-pipeline.md#step-2-clean) and [lesson 3.9](09-look-then-clean.md).

<details>
<summary>Hint 1: the payments are text</summary>

`read_drop` gives every field as text. Use `int()` for the two ids and the amount.
</details>

<details>
<summary>Hint 2: orders and payments need different ways to repeat</summary>

An order belongs to the folder of its day, so "delete the day, then insert" works. A payment can come again in the file of another day. So its own number must decide. Insert it, and say with `ON CONFLICT` what happens if the number is already there.
</details>

### Step 4: publish

**Write** `publish(day, home)`. It does three things:

1. It replaces the rows of this day in `daily_sales`.
2. It empties `unpaid` and fills it again from all clean orders and payments.
3. It writes `review.csv` new, from all clean orders whose city was sent but is not known. The first line holds the three column names from section 1. `csv.writer` is in [lesson 1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md).

**Look back at** [lesson 3.15, step 3](15-first-pipeline.md#step-3-publish) for the sales, and at [lesson 3.3, section 5](03-joins.md#5-repairing-the-170) for the unpaid orders.

A guest's order counts under `unknown`, but it is not in `review.csv`, because there is no spelling to look at.

<details>
<summary>Hint 1: the query for unpaid orders</summary>

Use WITH, and make two small results: one row per order with the sum of its items, and one row per order with the sum of its payments. Then join both to `clean_orders`. An order may have no payment at all, so think about which join you need, and what NULL means there.
</details>

<details>
<summary>Hint 2: how many transactions?</summary>

One, around both tables. Otherwise a reader could see the new sales with the old list of debts.
</details>

### Step 5: the same day twice

**Write** `load_day(day, base_url, drop, home)`. It calls the four steps in order. Land both sources before you clean. Then a cut payments file stops the day before any table has changed.

The check runs four days twice and compares. It also stops `publish` in the middle, on purpose, and looks at whether the old day is still there. At the end it loads ten days, with the payments of 9 June in two files.

**Add one check of your own** between `clean` and `publish`: are there as many clean orders for the day as the manifest promises? If not, raise an error. `check.py` does not test this one, so test it yourself: change the number in your code for a moment, and see whether the day stops.

<details>
<summary>Hint: where is the number that the manifest promises?</summary>

`fetch_orders` returns the manifest as a dict, and the number is under `"orders"`. So let `land_orders` return it, and keep it in a variable in `load_day`. Count the rows of the day in `clean_orders` with `SELECT count(*)`.
</details>

### Step 6: the morning

**Write** `run_morning(today, base_url, drop, home)`. In words:

1. Take the lock. If another run has it, return `BUSY`.
2. Read the status. If there is none, `FIRST_DAY` is the first day to load. So the last good day is the day before it.
3. Load each day that is due, the oldest first.
4. If a day fails, write the error to the log, keep the last good day, and stop the loop.
5. Write the status, also after a failure.
6. Return `GOOD` or `FAILED`.

**Look back at** [lesson 3.16, sections 5 to 8](16-run-it-every-day.md#5-one-at-a-time). You may use the helpers that `pipeline.py` imports. You cannot use `run_daily` itself, because it knows nothing about payments.

The check starts a second, real process while your first run waits for the API. That one must find the lock.

<details>
<summary>Hint: the last good day does not move, or moves too far</summary>

Before the loop, keep `last_good` in a variable. Change it only after `load_day` has returned without an error. After an error, do you go to the next day (`continue`) or out of the loop (`break`)?
</details>

### Step 7: late or not, and the page

**Write** `is_late(home, now)`. By 08:00 yesterday should be there. Before 08:00 we expect only the day before yesterday. If there is no status file, the answer is true.

**Write** `write_page(home, last_good)`, and call it in `run_morning` directly before the status is written. The page begins with the day up to which it is complete, in the form `2026-06-03`. After that, the layout is yours: the sales by day and city in pounds, and the orders that are not paid in full. Show no sales after the last good day.

The check reads only the first date on the page. So open `page.txt` yourself. Are pence shown as pounds? Would the owner understand it?

**Look back at** [lesson 3.16, section 8](16-run-it-every-day.md#8-say-what-happened).

## 5. Play the two weeks

When all seven steps pass, the check goes on by itself. It plays the mornings from 2 to 15 June. Now it uses only `run_morning` and `is_late`, and it compares your results with answers that were worked out in another way, without a pipeline.

Read the marks in this order:

1. **"right to the penny".** If this fails, look at the morning that is named. The problem on that date in section 2 is the likely reason.
2. **"payments of 9 June counted once"** and **"6 June never appears half"** name one problem each. Repair these before the first mark.
3. **"a second run changes nothing".** If only this one fails, something adds to a table or a file and does not replace it.
4. **"is_late".** The right answer is "late" on three mornings, not two. On 12 and 13 June the computer is off. On 7 June the program ran, but 6 June had to wait.
5. **"raw files unchanged".** If it fails, one of your steps writes into `raw/` after the day was loaded.

**Then use a new seed, once:**

> Run it yourself: `python code/project_small_pipeline/check.py --seed 21`

A rule may fit only the data of seed 7. If the new seed fails, write that down, repair the rule, and use another number for the next score.

## 6. Write the report

Fill in [`report.md`](../code/project_small_pipeline/report.md). Your results for seed 7 are in `code/project_small_pipeline/out/7/two-weeks/home`. The form asks for two control totals, as in [Project 1](12-project-sales-report.md#5-prove-it-control-totals):

- **Sales, two ways.** Add up `daily_sales`. Then write a few lines of Python that read the raw order pages with `read_orders` and add up the paid orders. The difference must be zero. Save these lines next to `pipeline.py`, and begin with `from pipeline import connect, read_orders`.
- **What people owe.** For all orders that are not cancelled:

$$
\text{items} - \text{payments} = \text{owed}
$$

This works only because in our data nobody pays too much, and nobody pays for a cancelled order.

The last part is a **runbook** of one page. Use the one in [lesson 3.16, section 9](16-run-it-every-day.md#9-one-page-for-the-person-on-duty) as a model. For "Healthy?" and "Run again" you need two commands:

```text
python code/project_small_pipeline/pipeline.py late <home> <now>
python code/project_small_pipeline/pipeline.py run <today> <address of the API> <drop> <home>
```

Try the first one with your folder `home` from above and the time `2026-06-15T08:00`, and then with `2026-06-16T08:00`.

Add one question that is new here: what do you do when the payments file is cut or missing? Give the page to a friend and ask them what they would do on the morning of 7 June.

## 7. What we left out on purpose

- **Orders that arrive days late.** Our API knows every order of a day by the next morning.
- **Prices that are corrected later,** and orders that are cancelled after we loaded them.
- **Customers who move.** The city is the one that the API sends with the order.

No mark would notice any of these. They are the subject of [Project 3](../intermediate/34-project-daily-pipeline.md) in the next level.

## Exercises

**1. The first morning.** On which morning does the page show 6 June for the first time? What does it say one morning earlier? (Answer: on 8 June, after the whole file has come. On 7 June it still says "complete up to 5 June".)

**2. The wrong key.** A classmate remembers the names of the files that they have loaded, and skips a file if its name is known. Otherwise they insert all rows. What goes wrong on 11 June? (Answer: the second copy has a new name, so it is loaded, and all payments of 9 June count twice. An order that was paid in part can then look fully paid and leave the list. The number of the payment is the key, not the name of the file.)

**3. Why wait?** Suppose the whole file for 6 June came only on 9 June. On the morning of 8 June, the data of 7 June is perfect. Why must it wait? (Answer: the page says "complete up to". With 7 June on it and 6 June missing, that sentence would be false.)

## Go further

- **Give it a home.** Put the pipeline into a repository of its own, with a README, your runbook and one test that runs on each push ([lesson 1.22](../../01-python-software-engineering/intermediate/22-automatic-checks.md)).
- **Give it a time.** Write the crontab line for 06:30 into your runbook. Cron does not know today's date, so let `run` work it out when it is left out. You do not have to install the line.
- **A real source.** Fetch the bank holidays from lesson 3.13, exercise 4, and mark them on the page.

## Check yourself

<details>
<summary>The payments file of a day is missing. Why not publish the sales alone?</summary>

The page would say that the day is complete, and the list of unpaid orders would name people who have paid. Missing is not the same as zero.
</details>

<details>
<summary>All marks are green. What do you still not know?</summary>

Whether the pipeline survives a problem that nobody planted, such as a late order or a price in pounds.
</details>

## Summary

- Build one step, test it, and only then write the next one.
- Land everything first. A bad file then stops the day before a table has changed.
- The key of a payment is its number, not the name of the file.
- Add up items and payments separately before you join them.
- A day that waits, with a true date on the page, is better than a day that is half right.

## You have finished the Beginner level

This is a good place to stop. You can now:

- ask a database questions, and notice when a join counts money twice
- clean a messy export and show where every penny went
- fetch data from files and an API, and refuse half of it
- run a small pipeline every day, repair it, and explain it to somebody else

That is useful in a job you already have, for a junior or graduate role, and before the courses on machine learning. You also have two projects to show.

It does **not** make you ready for most jobs with the title "Data Engineer". For this course we read 105 job adverts on 24 December 2026. 37 of them had no word such as Senior or Staff in the title. Of those, 29 named a number of years, and the middle value was 3. Most of the 37 also asked for something that you have not learned here: data models, orchestration, a warehouse or Spark.

Those are the subjects of the [Intermediate level](../intermediate/README.md). Its page has a short check, so that you can see whether you are ready. If a question there is hard, go back to the lesson that it names.

**Next: [3.18 Star Schemas](../intermediate/18-star-schemas.md).** You can now fetch data, clean it, load it safely, run it every day and defend the numbers. This is the end of the Beginner level, and a good place to stop. If you go on, Intermediate starts on a Monday morning with three different revenues for the same six orders.

## Further reading

- [SQLite: UPSERT](https://sqlite.org/lang_upsert.html). What `ON CONFLICT` can do, with examples.
- [Python: `pathlib`](https://docs.python.org/3/library/pathlib.html). See `glob` and `with_suffix` for step 2.
- [Python: Logging HOWTO](https://docs.python.org/3/howto/logging.html). For the log in step 6.
