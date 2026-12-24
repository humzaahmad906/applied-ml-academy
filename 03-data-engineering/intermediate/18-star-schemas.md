# 3.18 Star Schemas

It is Monday morning at Mossgate Plants, our invented shop. The finance screen says the shop sold £128.00. The sales screen says £116.00. The marketing screen, which shows sales by city, adds up to £92.00. Three people wrote three queries on the same six orders. Each author can defend their number.

By the end you will be able to:

- say what one row of a table means, and use that to predict which sums are safe
- build a fact table and its dimensions from the shop's own tables
- keep guest orders in every report
- split an order-level cost over its lines without losing a penny
- define a metric once, and prove that the new tables agree with the source

**You need:** lessons [3.3](../beginner/03-joins.md), [3.4](../beginner/04-groups-and-ctes.md) and [3.7](../beginner/07-schema-design.md). **Time:** about 2 hours with the lab.

The code is in [`code/star_schema_lab.py`](../code/star_schema_lab.py). It uses only Python and SQLite.

Do you start the course here? The tables of the shop, and five words that we use without explaining them, are on [the page of this level](README.md#the-shop).

## 1. Three right answers

Here are the six orders, with the value of their items in pence:

| Order | Customer | City | Date | Status | Value |
|---|---|---|---|---|---|
| 100 | Ada | London | 5 January | paid | 2900 |
| 101 | Ada | London | 7 January | paid | 800 |
| 102 | Ben | Leeds | 7 January | paid | 2500 |
| 103 | Chloe | London | 9 January | cancelled | 1200 |
| 104 | Ada | London | 12 January | paid | 3000 |
| 105 | guest | none | 12 January | paid | 2400 |

Now the three queries:

- **Finance** added every order: 2900 + 800 + 2500 + 1200 + 3000 + 2400 = 12800.
- **Sales** left out the cancelled order: 12800 - 1200 = 11600.
- **Marketing** also left it out, then joined to customers to get the city. The guest has no customer row, so an inner join dropped order 105: 11600 - 2400 = 9200.

These are two different problems. Finance and sales mean different things by "revenue". That is a missing **definition**. Marketing meant the same as sales and lost a row on the way. That is a trap in the **tables**.

The shop's own tables were designed for a different job. Lesson 3.7 split the data so that each fact is stored once and an order can be saved safely. A report reads many rows at a time and groups them by words such as city and month. We build a second set of tables for that.

## 2. Say what one row is

The first decision is the **grain**: what exactly one row of the table stands for. Write it as a sentence, before you choose any column.

> One row of `fct_order_items` is one line of one order.

The Kimball Group, whose books made this method popular, calls the grain [a binding contract on the design](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/grain/) (page read on 23 December 2026). One column shows why it has to be so strict.

### A column at the wrong grain

Suppose order 100 had a shipping charge of 500 pence. Order 100 has two lines: two Ferns for 2400, and one Pot for 500. Shipping belongs to the order, and our rows are lines. If we copy the charge onto each line, we get:

- line 1: amount 2400, shipping 500
- line 2: amount 500, shipping 500

`SUM(amount)` gives 2900, which is right. `SUM(shipping)` gives 1000, and the customer paid 500.

There are two honest repairs.

**Keep a second table with one row per order.** The sum is right, but you cannot ask for shipping by product category.

**Split the charge over the lines.** You need a rule, and the business must choose it. By value is common. The order is worth 2900, so:

$$
500 \times \frac{2400}{2900} = 413.8 \qquad\qquad 500 \times \frac{500}{2900} = 86.2
$$

In whole pence that is 414 and 86, which add up to 500. Now shipping can be summed over any group of lines. But the 414 is the result of a rule, not something the customer was charged for Ferns. Split by weight and you get another number. Say so in the column's description.

### Rounding loses pennies

Rounding each part by itself worked above by luck. Split 100 pence over three equal lines: each gets 33.33, which rounds to 33, and 3 x 33 = 99. One penny is gone.

The repair is to round every part *down*, count the pennies left over, and give one each to the parts that lost the most. For our order: 413 and 86 make 499, so one penny is left. The first part lost 0.8 and the second lost 0.2, so the first gets it: 414 and 86. For three equal lines, the first line gets the spare: 34, 33, 33.

```python
def allocate(total, weights):
    """Split whole pence by weight. The parts always add up to the total."""
    if not weights:
        raise ValueError("nothing to split over")
    weight_sum = sum(weights)
    if weight_sum == 0:                       # a free order: split evenly
        weights, weight_sum = [1] * len(weights), len(weights)
    parts = [total * w // weight_sum for w in weights]
    by_remainder = sorted(range(len(weights)),
                          key=lambda i: (-(total * weights[i] % weight_sum), i))
    for i in by_remainder[: total - sum(parts)]:
        parts[i] += 1
    return parts
```

`//` divides and rounds down, and `%` gives what was lost in that rounding, so no decimals are involved. The line number breaks ties, so the same order always gives the same split.

### Go as low as you can

The grain also sets which questions can be answered. From lines you can add up to orders, customers or days. From orders you can never get back to products. So start with the smallest event that the source records.

## 3. Facts and dimensions

A report nearly always has the same shape: *some number, by some words*. Paid revenue by city. Items sold by category and month.

- A **fact table** holds events and their numbers: how many, how much. It is long.
- A **dimension table** holds the words used to filter and group: a customer's city, a product's category. It is short and wide.

The fact table holds one key for each dimension. Draw it, and you see why this is called a **star schema**.

![A fact table of order lines in the middle, linked to the customer, product and date dimensions](../images/star-schema.svg)

A query starts at the fact and takes one step to each dimension it needs. Every step goes from many rows to one, so no step can repeat a fact row. The fan-out of lesson 3.3 cannot happen, as long as each key is unique in its dimension.

### Which columns go where

- **`order_id`** is on the fact, with no table of its own. It is needed to count orders.
- **`unit_price_pence`** is on the fact. It is the price on that day.
- **`list_price_pence`** is on the product. It is the price in the catalogue now. The two names must differ, or someone will multiply quantity by the wrong one.
- **`status`** stays on the fact, because one small word does not need a table.

Should `category` get its own table, linked from the product? Lesson 3.7 would say yes, because "indoor" is repeated. A star says no. The dimension is small, a **warehouse** (a database built for reports over many rows) stores a repeated word almost for free (lesson [3.28](28-column-files.md) shows how), and each extra table is another join for every reader. A star with split dimensions is called a **snowflake**. Use it when a dimension is really large.

### Its own key

Each dimension gets a **surrogate key**, a number we invent, such as `customer_key`. The shop's own `customer_id` stays as a normal column. The new key buys two things:

1. We can add rows that the shop does not have. The next section needs one.
2. One customer can have several rows. When Ada moves city, lesson [3.19](19-history-and-as-of.md) needs one row for each version of Ada, and then `customer_id` is not unique any more.

## 4. The guest needs a row

Order 105 has no customer. In the source that is a NULL, and NULL is what broke the marketing report: `NULL = anything` is never true, so an inner join drops the row.

You could tell everyone to write LEFT JOIN, and someone will forget. A better plan is to put an **unknown member** in the dimension: one row with key 0, name "Unknown customer" and city "unknown".

```sql
INSERT INTO dim_customer VALUES (0, NULL, 'Unknown customer', 'unknown');
INSERT INTO dim_customer
SELECT ROW_NUMBER() OVER (ORDER BY customer_id), customer_id, name,
       COALESCE(city, 'not recorded')
FROM customers;
```

When we load the fact, a LEFT JOIN looks up each customer and a miss becomes 0:

```sql
SELECT i.order_id, i.line_no, o.ordered_on,
       COALESCE(c.customer_key, 0), COALESCE(p.product_key, 0),
       o.status, i.qty, i.unit_price_pence, i.qty * i.unit_price_pence
FROM order_items i
JOIN orders o ON o.order_id = i.order_id
LEFT JOIN dim_customer c ON c.customer_id = o.customer_id
LEFT JOIN dim_product  p ON p.product_id  = i.product_id
```

The LEFT JOIN is now written once, by the person who builds the table. The key column in the fact is `NOT NULL`. Every reader can use a plain JOIN, and paid revenue by city becomes London 6700, Leeds 2500, unknown 2400. The parts add up to 11600.

**Two kinds of missing.** Dev is a real customer whose city is NULL. A guest is not a known customer at all. We write "not recorded" for Dev and "unknown" for the guest.

There is a danger here too. A failed lookup also becomes 0. If a bug breaks the lookup tomorrow, every sale moves quietly to "unknown", and the total is still perfect. So watch the share of rows with key 0, and look into a jump.

## 5. A table of days

`dim_date` has one row for each day, with the year, the month and the weekday. Why store what the database can work out?

**Empty days exist.** Our orders run from 5 to 12 January, which is 8 days. Paid orders fell on only three of them: the 5th, the 7th and the 12th. If you group the fact table by date and take the average, you divide by 3 and get 11600 / 3 = 3867 pence a day. Over all 8 days the average is 11600 / 8 = 1450. A fact table cannot show you a day on which nothing happened. A date table can, if you start from it and LEFT JOIN the facts.

**The calendar of the business is not in the database.** Put bank holidays and the start of the financial year in one table, and every report agrees on them.

## 6. Which sums are allowed

Once the grain is fixed, ask of each number: over what may I add it up?

**Additive** numbers can be summed over everything. `amount_pence` and `qty` are additive. Prefer them.

**Semi-additive** numbers can be summed over some dimensions and not over time. Stock is the classic case. Suppose the shop counts its Ferns at the end of each day and finds 10, 8 and 8. The sum, 26, means nothing: there were never 26 Ferns. Useful answers are the last value (8) or the average (26 / 3 = 8.7). Adding up Ferns, Cacti and Roses *on one day* is fine.

**Non-additive** numbers cannot be summed at all: prices, percentages, averages, and counts of different things.

The last one surprises people. Count the paid orders that contain each category:

| Category | Paid orders | Which |
|---|---|---|
| indoor | 3 | 100, 101, 105 |
| outdoor | 2 | 102, 104 |
| supplies | 2 | 100, 102 |

The column adds up to 7, and there are 5 paid orders. Orders 100 and 102 contain two categories, so each is counted twice. A distinct count must be worked out again at each level, from the detail.

The same holds for ratios. Store the top and the bottom, and divide last. The average paid order is 11600 / 5 = 2320. The average of the three city averages is (6700/3 + 2500 + 2400) / 3 = 2378, which gives Ben's single order as much weight as Ada's three.

### Three kinds of fact table

| Kind | One row is | Example | Watch out for |
|---|---|---|---|
| Transaction | one event | an order line | nothing: amounts are additive |
| Periodic snapshot | one thing at the end of one period | stock of one product on one day | do not add up over time |
| Accumulating snapshot | one process from start to end | one order, with columns for packed, shipped and delivered | rows are updated as the order moves on |

Pick by the question. "What did we sell?" needs events. "How much do we have?" needs a snapshot, because rebuilding stock from every past sale is slow. "How long does delivery take?" is easy when both dates are in one row.

## 7. Never join two fact tables

Someone asks for items sold next to money received. Both tables have an `order_id`, so they join them.

Order 100 has 2 lines and 2 payments. The join pairs each line with each payment: 4 rows. Its items now add up to 2 x 2900 = 5800. Over the whole shop, lesson 3.3 worked out the damage: 14500 in items and 17000 in payments, where both should be 11600.

Joining through a shared dimension is worse. Ada has 4 order lines and 4 payments. Joined on the customer, that is 16 rows, and her 6700 becomes 4 x 6700 = 26800.

The safe way is to **add up each fact table by itself, to the same grain, and join the two results**. Each side then has one row per key. Kimball calls this [drilling across](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/drilling-across). The lab's `fan_out` function does it both ways.

Two things must be true for this to work. First, both sides must use the same dimension with the same meaning. A dimension shared by several fact tables is called a **conformed dimension**, and it is what makes separate stars into one warehouse. Second, the grain you add up to must exist on both sides. A payment belongs to an order and not to a line, so "money received by product category" has no true answer in this data.

## 8. One definition for each metric

The star solved marketing's problem. Finance and sales still disagree, because no table can decide whether a cancelled order is revenue. People decide that. The engineer makes them decide once, and puts the answer where every report must use it.

A useful definition for `paid_revenue` says what is added up (`amount_pence`), which rows count (`status = 'paid'`), which date is used (the day of the order, not of the payment), what is not included (shipping, tax and refunds, because this data has none), and who decides (a named person in finance).

And finance's number? It may live under its own name, `ordered_value`. Two numbers with two names are not a conflict.

In code, a definition is data and not a query that people copy:

```python
METRICS = {
    "paid_revenue": {"sql": "SUM(CASE WHEN f.status = 'paid' THEN f.amount_pence ELSE 0 END)"},
    "paid_orders": {"sql": "COUNT(DISTINCT CASE WHEN f.status = 'paid' THEN f.order_id END)"},
    "average_order_value": {"ratio": ("paid_revenue", "paid_orders")},
}
```

`query_metric(db, "average_order_value", by="city")` builds the SQL for any grouping. The ratio names two other metrics, so it is always divided at the level asked for.

By category, `average_order_value` means "money spent in this category, for each order that contains it". Order 100 counts under indoor with 2400, and not 2900. A good definition also lists the groupings that make sense.

A tool that keeps definitions like these and writes the SQL for every dashboard is called a **semantic layer**. In dbt, a tool we meet in lesson [3.20](20-sql-models-and-tests.md), the same metric is written like this:

```yaml
models:
  - name: fct_order_items
    semantic_model:
      enabled: true
    agg_time_dimension: date_key
    columns:
      - name: order_item_id
        entity: {type: primary, name: order_item}
      - name: date_key
        granularity: day
        dimension: {type: time}
      - name: status
        dimension: {type: categorical}
    metrics:
      - name: paid_revenue
        label: Paid revenue
        type: simple
        agg: sum
        expr: amount_pence
        filter: "{{ Dimension('order_item__status') }} = 'paid'"
```

This layout is for dbt 1.12 and later ([docs](https://docs.getdbt.com/docs/build/semantic-models), read on 23 December 2026). Older versions use another one. It needs a single key column, so you would add `order_item_id`, for example the text `100-1`.

With one dashboard, a view with a clear name is enough. The tool starts to pay when several programs that cannot share a view all ask for the same number.

## 9. The lab: does the star tell the truth?

Before anyone uses the star, compare it with the source. This is called **reconciling**. The lab builds the star from `make_shop`, a year of invented orders, and runs three checks:

1. **Row count:** as many fact rows as order lines.
2. **Total value:** the same sum of money.
3. **Value by city:** the same sum in every city, including "unknown" and "not recorded".

The source side of each check never touches the star. Otherwise we would compare the star with itself.

Then the lab builds the star again with one planted mistake at a time:

- **Guests dropped:** JOIN in place of LEFT JOIN to customers.
- **List price used:** quantity x today's catalogue price.
- **Customer lookup broken:** the ids are compared in two formats, so none match.

> Run it yourself: `python code/star_schema_lab.py`

Predict first which check notices which mistake. Then read the output like this:

- **The correct build must pass all three.** If it does not, nothing below it means anything.
- **Guests dropped** removes rows, so the row count should catch it.
- **List price used** keeps every row. Only a check on money can see it, and only if some prices changed during the year. On our six hand-made orders every price equals the list price, so *all three checks pass on a wrong table*. A test on data where nothing changes cannot find a mistake about change.
- **Customer lookup broken** sends every sale to key 0. No row and no penny is lost, so only the check by city can see it.

So a matching total is needed and is not enough. Check the total, and check one breakdown for each dimension.

If the source itself is wrong, the star copies the mistake and everything agrees. Lesson [3.24](24-data-quality-and-contracts.md) checks the source.

The lab then prints each metric in several groupings, joins the fact table to payments in the wrong and the right way, and splits an example shipping charge of 500 pence per order. The split sum must equal the sum charged. See how far rounding one line at a time drifts from it.

## 10. When one wide table is better

There is another school: join everything once, and store **one big table** with one row per order line and the customer, city, product and category in every row.

In a column store this is less wasteful than it looks. Repeated words shrink well, and a query reads only the columns it names (lesson 3.28).

It has three costs:

- **Things without events vanish.** Dev never ordered, so a wide table of order lines shows 3 customers and not 4.
- **A change touches many rows.** Rename a category and every past sale in it must be rewritten. In a star it is a few rows of `dim_product`.
- **A second subject does not fit.** Payments have another grain.

So build the star, and make wide tables *from* it for the people who want them. Sometimes you need neither. For one person, a few thousand rows and one report, query the source tables with care and move on.

### When many systems disagree: Data Vault

A star has another weakness. To build `dim_customer` you must decide what is true *while you load*. Suppose Mossgate opens a second shop, and its till keeps customers of its own. The web shop says that Ada lives in London. In February the till says Leeds. A star has one city column, so somebody writes a rule, say "the web shop wins", and the other value is thrown away. If the rule changes next year, or an auditor asks what the till said, there is nothing to look up.

**Data Vault** is a way to store everything first and decide later. It splits each subject into three kinds of table:

| Kind | Holds | For Ada |
|---|---|---|
| **Hub** | only the business key, one row per thing | customer 1 |
| **Link** | which keys belong together | order 100 and customer 1 |
| **Satellite** | the describing columns, one table per source, a new row for each change | web shop, 1 January: London. Till, 3 February: Leeds |

Every row also carries its source and the time it was loaded. Nothing is updated, only added. So a new system means new satellites, and the tables that exist stay as they are. Both cities are kept, and nobody had to choose.

This needs a business key that both systems share, such as a customer card number. If the till knows Ada under a number of its own, she gets two hub rows, and a further link must say that they are the same person. The vault stores that decision. It does not make it for you.

The choice comes later, in the star that is built **from** the vault. Change the rule, build the star again, and all of the past follows the new rule.

**The price** is the reading. For sales by city in a star you make one join. In a vault you go from the order's satellite (is it paid?) through the link to the customer's satellite, and there you must first pick the right row out of several. Nobody should give such tables to an analyst. You also build and test two sets of tables instead of one.

So count your sources. With one shop system, keep the raw exports and build the star. The vault begins to pay with many systems that describe the same customers, change often, and must be explained to an auditor. The method comes from Dan Linstedt. The [book](https://shop.elsevier.com/books/building-a-scalable-data-warehouse-with-data-vault-2-0/linstedt/978-0-12-802510-9) (2015) has the full rules, and a [Microsoft article](https://techcommunity.microsoft.com/t5/analytics-on-azure-blog/data-vault-2-0-modelling-on-synapse-data-warehouse/ba-p/4003349) discusses its keys.

## Exercises

**1. Pick the grain.** Mossgate wants to report on returns. A customer can send back 1 of the 2 Ferns in order 100 today and the other one next week. Write the grain sentence. (Answer: one row per product line returned in one return event. The order line alone is not enough, because it can be returned twice. The date is the day of the return, and not of the order.)

**2. Split by hand.** Order 102 has lines of 1500 and 1000 and pays 499 for shipping. Split it by value. (Answer: 299.4 and 199.6. Rounded down, 299 and 199 make 498. One penny is left, and the second part lost more, so 299 and 200.)

**3. Add a metric.** Add `items_per_order` to `METRICS` without writing a division yourself. What is it for the paid orders of TINY? (Answer: add `paid_items`, a sum of `qty` for paid rows, and a ratio of it to `paid_orders`. The quantities are 2 + 1 + 1 + 1 + 2 + 2 + 3 = 12, so 12 / 5 = 2.4.)

**4. Harder.** Write a mistake for `FAULTS` that all three checks miss, then write the check that finds it. (One answer: break the product lookup, so that every line gets product key 0. Rows, total and cities all agree. A check of value by category finds it.)

## Check yourself

<details>
<summary>A table has one row per order line and a column with the order's shipping cost. What goes wrong?</summary>

The cost is at the order grain and the rows are at the line grain. An order with three lines counts its shipping three times. Split the cost over the lines, or keep it in a table with one row per order.
</details>

<details>
<summary>Why give guests a row in the customer dimension?</summary>

Then every fact row has a match, so a plain JOIN never drops a sale, and guests show up in reports under their own label. Without the row, each reader must remember a LEFT JOIN.
</details>

## Summary

- Write down what one row is before anything else. Every number in the table must belong to that row.
- Facts hold events and numbers. Dimensions hold the words you group by. Each join goes from many to one, so nothing is counted twice.
- An unknown member keeps guests in every report. Watch its share, because it also hides failed lookups.
- Stock cannot be added up over time. Averages and distinct counts cannot be added up at all.
- Give each metric one definition and one name, and reconcile by total *and* by group.

**Next: [3.19 Keeping History](19-history-and-as-of.md).** Ada moves to Leeds, and last month's London report changes by itself. We give her a second row.

## Further reading

- Ralph Kimball and Margy Ross, *The Data Warehouse Toolkit*, third edition (2013).
- Kimball Group, [Dimensional Modeling Techniques](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/). Short pages on each idea, including [allocated facts](https://www.kimballgroup.com/data-warehouse-business-intelligence-resources/kimball-techniques/dimensional-modeling-techniques/allocated-fact).
