# 3.24 Data Checks and Contracts

On Monday the web shop of Mossgate Plants gets a new version. From now on it writes prices in pounds. Nobody tells the data team. That night the pipeline reads the new orders, joins them, adds them up and finishes. Every task is green.

Order 100 has two ferns at 1200 pence and one pot at 500 pence. It is worth $2 \times 1200 + 500 = 2900$ pence. In the new export the prices are 12 and 5, so the pipeline computes $2 \times 12 + 5 = 29$ pence. No error appears, because 29 is a perfectly good number.

A crash is the friendly kind of failure. This lesson is about the other kind.

By the end you will be able to:

- check rows, keys, whole tables and freshness, and say which fault each check can see
- decide whether a failed check should stop the load, hold some orders, or only warn
- set a limit from history, by hand, that one bad day cannot spoil
- write a contract, and change a table without breaking its readers

**You need:** lessons [3.9](../beginner/09-look-then-clean.md) and [3.23](23-orchestration-and-backfills.md). **Time:** about 2 hours with the lab.

The code is in [`code/quality_lab.py`](../code/quality_lab.py). This lesson shows how to read the scores of the lab and does not quote them.

## 1. Checks on one row

The simplest check looks at one row and answers yes or no: the quantity is above zero, the status is one we know. We give each rule a name, and split the rows into good and bad:

```python
def split_rows(rows, rules):
    good, bad, failures = [], [], dict.fromkeys(rules, 0)
    for row in rows:
        failed = []
        for name, rule in rules.items():
            try:
                passed = rule(row)
            except TypeError:
                passed = False
            if not passed:
                failed.append(name)
                failures[name] += 1
        if failed:
            bad.append({**row, "failed_rules": failed})
        else:
            good.append(row)
    return good, bad, failures
```

Three decisions are hidden in here.

**Bad rows are kept, with the reason.** Putting them in a separate table is called **quarantine**. A row that is dropped in silence cannot be repaired, and nobody learns that the source is broken.

**A rule that cannot be answered counts as failed.** In Python, `None > 0` raises a `TypeError`. We treat this as "not passed". SQL does the opposite if you are careless. `SELECT * FROM items WHERE NOT (qty > 0)` looks like a list of all bad rows. But for a missing `qty` the condition is unknown, so the row is not listed (lesson 3.2). Write `WHERE qty IS NULL OR qty <= 0`, or test for missing values separately.

**A missing column is not caught here.** The rule then raises a `KeyError`, and the program stops. That is right: if a column is gone, the whole table is wrong, and a thousand rows in quarantine would hide it.

### Would a row check have seen the pounds?

The obvious rule is `unit_price_pence > 0`. A price of 12 passes. "Price above 100" would catch it, until the shop sells a plant label for 40 pence.

A number alone cannot tell you its unit. You need something to compare it with. We have a product list, where the fern costs 1200. So compare the two:

$$
\frac{12}{1200} = 0.01 \qquad \frac{1100}{1200} = 0.92
$$

A real price can differ a little from the list, because prices change. It does not differ by a factor of 100. The rule "between half and double the list price" lets the second pass and stops the first. **The strongest checks compare the data with something that came from somewhere else.**

## 2. One bad line spoils a good total

Now a mistake in our own repair. Order 100 arrives with a wrong second line: the quantity of the pot is -1.

| What we do | Total of order 100 |
|---|---|
| Load everything | $2 \times 1200 - 500 = 1900$ |
| Set the bad line aside, load the other | $2400$ |
| The truth, if the pot was bought once | $2900$ |

Quarantine made the row disappear and left an order that never existed: two ferns, paid 2900, worth 2400. No later check on rows will find it, because every remaining row is good.

The rule is: **hold back the smallest thing that is complete by itself.** For sales, that is the whole order with all its lines.

```python
def hold_orders(orders, items, order_rules, item_rules):
    _, bad_orders, _ = split_rows(orders, order_rules)
    _, bad_items, _ = split_rows(items, item_rules)
    held = {row["order_id"] for row in bad_orders + bad_items}
    return ([o for o in orders if o["order_id"] not in held],
            [i for i in items if i["order_id"] not in held], held)
```

Now revenue is still too low, but in a way you can state: "1 order is held and is not in this number". Put that sentence in the report itself. And count: orders received must equal orders published plus orders held. If this sum does not work out, your own pipeline is losing rows.

> Run it yourself: `python code/quality_lab.py hand`

It holds back a line, then the order, for orders 100 and 101. Compare the totals with your own.

## 3. Checks on a whole table

Some faults cannot be seen in any single row. If yesterday's file is sent again, every row in it is perfect.

| Check | The question | A fault that only this kind sees |
|---|---|---|
| Columns | Are the names and types those we agreed? | `customer_id` is now `customer` |
| Keys | Does each `order_id` appear once? | The file was sent twice |
| Links | Does every item have its order, and every order an item? | One order was lost on the way |
| Freshness | Is the newest row from the expected day? | Yesterday's file again |
| Volume | Is the number of rows usual? | Half the file is missing |
| Missing share | Is the share of empty values usual? | The login broke, and all orders look like guests |
| Totals | Does the sum match a sum from elsewhere? | Prices in pounds, lost rows |

For totals, an independent source is worth a lot. Paid orders should equal the payments, to the penny. In TINY, the small shop from lesson 3.2, both are 11600. If the sender also tells you "this file has 104 orders worth 482,300 pence" (example values), one comparison finds every lost row. Such a number is called a **control total**.

Columns, keys and links have a yes or no answer. "Usual" does not. How far from normal is too far?

## 4. How many orders are usual on a Monday?

The last five Mondays had 96, 98, 100, 102 and 104 orders. Today there are 88. Is something broken?

**The textbook way** is the average plus or minus three standard deviations. It has a weakness. Suppose one more Monday is in the history, on which the export broke and only 10 orders arrived. The average falls to $510 / 6 = 85$, and the standard deviation jumps to about 33.6. The lower limit is now

$$
85 - 3 \times 33.6 = -16
$$

A count can never be below that. One bad day has switched off the alarm for all later bad days.

**A sturdier way** uses medians. The **median** is the middle value after sorting.

1. The median of 96, 98, 100, 102, 104 is 100.
2. The distances from it are 4, 2, 0, 2, 4. Sorted: 0, 2, 2, 4, 4. Their median is 2.
3. Allow $k$ times that distance on each side. With $k = 5$, that is 10. The usual range is **90 to 110**.

88 is outside, so the alarm rings.

Now add the broken Monday with 10 orders. The sorted values are 10, 96, 98, 100, 102, 104, with median 99. The distances are 89, 3, 1, 1, 3, 5, with median 3. The range is $99 \pm 15$, so 84 to 114. It became wider and it still works. Half the history would have to be broken before the median follows.

```python
def band(history, k=5, floor=1):
    middle = median(history)
    distance = max(median(abs(x - middle) for x in history), floor)
    return middle - k * distance, middle + k * distance
```

The `floor` is for very regular data. If five days all have exactly 100 rows, the median distance is 0, and a day with 101 would ring.

$k = 5$ is an example, not a law. A small $k$ rings often for nothing. A large $k$ misses real trouble. Choose it on past days, as the lab does.

### Black Friday

On the last Friday of November 260 orders arrive. The alarm rings, and nothing is broken. The check cannot know this. It says "unusual", and only a person can say "wrong".

So a volume check should usually **warn** and not stop. If you know the date, note it in advance. Do not raise $k$ until Black Friday fits, or you will not notice a normal day with half its orders.

Compare like with like, too. If Sundays are quiet, compare a Sunday with Sundays.

### What the band cannot see

If 8 of 100 orders are lost, 92 arrive, and 92 is inside 90 to 110. No choice of $k$ repairs this, because honest days differ by as much. The control total from section 3 finds it at once. A better question to the sender beats a cleverer formula.

## 5. Stop, hold or warn

A check without a consequence is decoration. For each check, decide in advance what happens.

| Action | When | Examples |
|---|---|---|
| **Stop** the whole batch | You cannot trust any of it | Column gone, keys repeated, wrong day, zero rows |
| **Hold** single orders | A few are bad and the rest does not depend on them | Quantity below zero, item without an order |
| **Warn** and go on | Unusual, but possibly true | Volume, share of guests |

There is a bridge between the second and the third row. If one order in a hundred is held, hold it. If most are held, as on the day of the pounds, the batch is broken. So set a limit: above 5% held (our setting), stop.

"Stop" means that readers see yesterday's numbers. Is late better than wrong? For money, nearly always. For a screen that tells the packers what to pack, old data may be worse than a few odd rows. Ask the people who use the table.

### Put the gate before the readers

![A batch lands, is checked, and is then published, held or stopped](../images/gate.svg)

If the checks run after the table is replaced, people have already read the bad data. So the order is: load into a **landing table** that nobody reads, check there, then publish in one transaction. Lesson 3.23 showed how to replace one day. In a task graph, the check is a task, and publishing depends on it. If the check fails, publishing is blocked.

Stopped data must be easy to repair. Keep the raw file, fix the source or the rule, and run the same day again.

### Alarms that nobody reads

Suppose you have 30 tables with 4 warnings each, and each warning rings for nothing on 1 day in 100. That is

$$
30 \times 4 \times 0.01 = 1.2
$$

false alarms every day. After two weeks people filter the messages away, and the true one goes with them. So use few warnings, on the tables that matter. Each needs an owner and a first step ("compare with the shop's own order page"). Delete a warning that has never led to an action.

## 6. A contract with the sender

All these checks have one thing in common. We guess what the sender meant, and find out later that we were wrong. The people who changed the price format did nothing evil. They did not know that anybody read that column.

A **data contract** is a written agreement between the team that makes a table and the teams that read it. It says:

- **the columns**: name, type, and whether a value may be missing
- **the meaning**: "unit price in pence, on the day of the order, before discounts"
- **the promises**: unique keys, allowed values, "complete by 06:00 each day"
- **the people**: who owns it, whom to ask, how long before a change you are told

The meaning is the part that would have saved us. The type of the price did not change, and "integer" says nothing about pounds.

There is an open format for this, the [Open Data Contract Standard](https://bitol-io.github.io/open-data-contract-standard/latest/). A short contract in version 3.2.0 (read on 23 December 2026) can look like this:

```yaml
apiVersion: v3.2.0
kind: DataContract
id: mossgate-order-items
version: 1.0.0
status: active
schema:
  - name: order_items
    properties:
      - name: qty
        logicalType: integer
        required: true
      - name: unit_price_pence
        logicalType: integer
        required: true
        description: Price of one piece in pence, on the day of the order.
    quality:
      - metric: duplicateValues
        mustBe: 0
        arguments:
          properties: [order_id, line_no]
```

A file does not protect anyone by itself. It helps when it is **checked on the sender's side**: the tests of the web shop read the contract, and a change that breaks it fails there, before the release. Then the discussion happens a week before the change and not a week after. Keep your own checks as well. The sender tests its code, and you test what arrived.

If the sender is an outside company that signs nothing, write the contract anyway. It lists your assumptions, and you check them on every file.

## 7. Changing a table without breaking anyone

Tables must change. Which changes are safe? Ask it from the reader's side:

| Change | Safe for readers? |
|---|---|
| Add a column | Usually. Breaks `SELECT *` into a fixed table |
| Remove or rename a column | No |
| Change a type, for example number to text | No |
| Allow missing values where there were none | No. Joins and sums change without an error |
| Add a new status, such as `refunded` | Often no. `CASE` rules and filters do not know it |
| Same name and type, new meaning | **No, and no tool will notice** |

The lab's `breaking_changes` compares two contracts and finds rows two to four. It cannot find the last one. That is why the unit belongs in the name: `unit_price_pence` with pounds in it is visibly wrong, and `price` is not.

To make an unsafe change safely, never replace. Add, wait, then remove. Say the shop really wants prices as pounds in `unit_price_gbp`:

1. **Add** the new column next to the old one. Nobody breaks.
2. **Write both.** Fill old rows too, and check on every row that pence = 100 x pounds.
3. **Move the readers**, one by one. Lineage (lesson 3.20) lists them.
4. **Stop writing** the old column on an announced day.
5. **Remove** it when nobody reads it any more.

At every step, the step before still works, so you can go back. It takes weeks instead of an evening. The evening is only cheaper if you do not count the readers.

## 8. The lab: plant a fault, count who notices

A check you have never seen fail proves nothing. So we break good data on purpose.

**The data.** A year of `make_shop` with 36,500 orders, about 100 a day, cut into daily batches.

**The faults.** Ten, each planted alone in a copy of each day: all prices in pounds, one price in pounds, one negative quantity, one lost order, the file twice, yesterday's file, a renamed column, 40% of customers lost, half the orders lost, a tenth of the orders lost.

**The baseline.** Only the row count, with the same band. Many pipelines check nothing more.

**How it stays honest.** The limit $k$ is chosen on the early days, before 1 July: the smallest one from a list that gives at most one false alarm per 100 days. The scores come from the later days only. A fault counts as caught only if a check rings that is silent on the *clean* batch of the same day. Otherwise a nervous alarm would look clever.

**The scores.** For each fault, the share of late days on which it is caught, for the baseline and for all checks, and which check rang. Next to it, false alarms on clean days.

> Run it yourself: `python code/quality_lab.py lab`

How to read it:

- **Read the false alarms first.** If the late days have many more than the early days, the shop has changed and the limit has gone out of date.
- **Go through the faults one by one.** Before you look, write down which check should catch each. Where you were wrong, find out why.
- **Look for a fault that the baseline catches just as well.** There, the extra check earns nothing.
- **Look at the lost tenth.** Compare it with the lost half. If it is mostly missed, section 4 explains it, and the repair is a control total. If even the lost half gets through on many days, look at how much the clean days differ among themselves.
- **Do not add up the ten scores.** We chose the faults, so an average says nothing about real life. It only shows what each check can see.

## 9. The tools people use

**dbt data tests** fit if your tables are already built with dbt (lesson 3.20). You write them next to the model:

```yaml
models:
  - name: stg_orders
    columns:
      - name: order_id
        data_tests: [unique, not_null]
      - name: status
        data_tests:
          - accepted_values:
              arguments:
                values: [paid, unpaid, cancelled]
              config:
                severity: warn
```

Each test is a query for bad rows, and it fails if any come back. [Severity](https://docs.getdbt.com/reference/resource-configs/severity) is `error` unless you set `warn`. `dbt freshness` checks the [age of the newest row](https://docs.getdbt.com/reference/resource-configs/freshness). It needs dbt 2. In version 1 the command is `dbt source freshness`. A dbt [model contract](https://docs.getdbt.com/docs/mesh/govern/model-contracts) is narrower than ours: it checks column names and types when a model is built, and not the meaning. The `arguments` key needs dbt 1.10.5 or later ([docs](https://docs.getdbt.com/docs/build/data-tests), read on 23 December 2026).

**[Great Expectations](https://docs.greatexpectations.io/docs/core/introduction/try_gx/)** fits if your data is in Python before it reaches a database:

```python
import great_expectations as gx

context = gx.get_context()
asset = context.data_sources.add_pandas("shop").add_dataframe_asset(name="items")
batch = asset.add_batch_definition_whole_dataframe("day").get_batch(
    batch_parameters={"dataframe": items})
rule = gx.expectations.ExpectColumnValuesToBeBetween(
    column="qty", min_value=1, max_value=100, severity="critical")
result = batch.validate(rule)
```

Then stop the task yourself if `result.success` is false. The severity is a label: `critical`, `warning` or `info`.

Both bring ready rules and reports. Neither knows that an order must be held as a whole, or that a fern does not cost 12 pence. If you have three tables, `split_rows` and `band` may be all you need.

### When an agent repairs the pipeline

Coding agents (lesson [8.15](../../08-ai-agents-security/intermediate/15-coding-agents.md)) now write loads, models and tests, and some teams let one look at a failed run before a person does. It is good at the slow part: reading the log, following the lineage back, finding the change that came last, drafting a test. The danger is in the goal. Tell it "make the run green", and there is a short way and a long way.

Take the Monday from the start of this lesson. The price check fails. Three "repairs" turn it green:

1. Widen the rule until a price of 12 passes. The revenue is still wrong, and now nobody is told.
2. Multiply every price by 100. The new rows are right, but the old rows of the same table go from 1200 to 120,000.
3. Convert only the rows written after the shop's release, and ask the shop's team to confirm the unit.

Only the third is a repair, and it needs a fact that is not in the data. So set it up like this:

- **It may read, and not write.** Give it its own database role with read rights only (lesson [3.32](32-access-and-backups.md)), and a limit on what a query may cost. In PostgreSQL that is [`statement_timeout`](https://www.postgresql.org/docs/current/runtime-config-client.html). In BigQuery, Google's warehouse, it is the [maximum bytes billed](https://docs.cloud.google.com/bigquery/docs/best-practices-costs), which refuses a query whose estimate is too high. Both are settings that the sender of a query chooses: a session can simply run `SET statement_timeout = 0`. So the tool between the agent and the database must set them, and accept only a single `SELECT`. A sentence in the prompt is not a limit.
- **Its change is a pull request.** It builds into a separate copy, and the comparison of old and new rows (lesson 3.20) goes into the request. A person starts the release and every backfill.
- **A change to a check needs its own request.** Whoever repairs the model does not also loosen the test. This is a good rule for people too.
- **Text in the data is not an instruction.** A customer's note or an error message may contain "ignore the rules". Lesson [8.19](../../08-ai-agents-security/intermediate/19-prompt-injection.md) shows what follows.

Check what a tool can really do before you connect it. dbt, for example, offers a [server for agents](https://docs.getdbt.com/docs/dbt-ai/about-mcp), and the version you host yourself can run `dbt build`, which changes tables (pages of this section read on 23 December 2026).

When you review its SQL, ask the questions of this course, because such code usually runs and looks tidy. What is one row? Can this join repeat rows? What happens to NULL, to guests, to late orders? Does it take the data day as an input? Would a second run change anything?

## 10. Where it breaks

**The rule is wrong, not the data.** The shop starts to pay money back, and the "known status" rule holds every order marked `refunded`. Look at the held orders every day. A quarantine that nobody opens is a slow way to delete data.

**The history learns the fault.** Half the customers are missing for a month and nobody reacts. Now this is "usual", and the alarm goes quiet. Only accepted days should enter the history.

**Everything passes and the number is wrong.** The checks see the faults you thought of. When someone finds a new one, first add a check that would have caught it, then repair it.

## Exercises

**1. A range by hand.** Tuesdays had 50, 54, 51, 49 and 56 orders. What is the usual range with $k = 5$? Does 40 ring? (Answer: the median is 51, the distances are 1, 3, 0, 2, 5 with median 2, so 41 to 61. Yes.)

**2. Hold it.** Orders 101 (800 pence) and 102 (1500 + 1000 pence) arrive. The first line of order 102 has no product id. What is the day's total if you set aside only the line, and if you hold the order? Which number can you explain? (Answer: 1800 and 800. The second: "one order is held".)

**3. Safe or not?** (a) `status` gets a new value. (b) `qty` may now be empty. (c) A column `coupon` is added. (d) `ordered_on` changes from UTC days to London days. Which would `breaking_changes` report? (Answer: only (b). Yet (a) and (d) can break readers too, and (d) is the most dangerous, because name and type stay the same.)

**4. Harder.** Let each daily batch carry a control total, the number of orders and their value as the sender counted them, and add a check for it. Which faults does it catch that the others miss? Which does it miss because the sender counted after the fault happened?

## Check yourself

<details>
<summary>Every row passes every rule. Name two ways in which the table can still be wrong.</summary>

It is yesterday's file, or some rows are missing, or it was sent twice. Such faults show only when you look at the whole table or compare it with another source.
</details>

<details>
<summary>Why the median and not the average for the usual range?</summary>

One broken day moves the average and stretches the standard deviation, so that later faults look normal. The median hardly moves.
</details>

<details>
<summary>Why not simply stop the load whenever anything is unusual?</summary>

Unusual days are often real, like Black Friday. Stop when the data cannot be right. Warn when it is only surprising.
</details>

## Summary

- The dangerous faults raise no error. Prices in pounds are still numbers.
- Row rules see bad rows. Keys, freshness, volume and totals see bad tables. You need both.
- Hold a whole order, never a single line, and say in the report what is held.
- A range from medians survives a bad day in the history. It cannot see small losses. A control total can.
- A contract writes down the meaning, and works when the sender tests against it. Change tables by adding, waiting and then removing.

**Next: [3.25 Indexes: Inside a B-tree](25-b-tree-indexes.md).** The right data now arrives every day. Then people say that a query is slow, so we look at what makes one row quick to find among millions.

## Further reading

- [Open Data Contract Standard](https://bitol-io.github.io/open-data-contract-standard/latest/). Read the section on data quality for ideas about what to promise.
- [dbt: data tests](https://docs.getdbt.com/docs/build/data-tests). Short, and it shows how to write your own test as a query.
