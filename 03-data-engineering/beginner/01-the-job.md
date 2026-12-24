# 3.1 The Job: From Source to Report

It is the evening of Monday 12 January. The owner of a small plant shop looks at a page with one line on it: **Sales, 5 to 12 January: £116.00.** They ask you two things. Where does this number come from? And can I trust it tomorrow?

Answering these two questions is the job of a data engineer. This lesson answers the first, on paper. The rest of the course works on the second.

By the end you will be able to:

- follow a number in a report back to the rows it came from
- name the steps between a source and a report, and what goes wrong at each one
- write a source-to-target mapping, a document that new data engineers are asked for
- ask four questions before you build anything
- say who does what in a data team, and how the work changes with experience

**You need:** Python up to lesson [1.8](../../01-python-software-engineering/beginner/08-files-and-iterators.md). You need no SQL, and this lesson shows none. **Time:** about 1 hour.

The code is in [`code/job_lab.py`](../code/job_lab.py). It needs only Python.

## 1. Follow the number backwards

The shop is called **Mossgate Plants**. We invented it for this course, so we can know the right answer to every question.

When someone buys a plant, on the website or at the till in the shop, a program stores the sale in a **database**. A database keeps data in tables and lets many people read and change it safely. This one holds the first record of each sale, so we call it the **source**.

One of its tables is called `orders`. It has one row for each order:

| order_id | customer_id | ordered_on | status |
|---|---|---|---|
| 100 | 1 | 2026-01-05 | paid |
| 101 | 1 | 2026-01-07 | paid |
| 102 | 2 | 2026-01-07 | paid |
| 103 | 3 | 2026-01-09 | cancelled |
| 104 | 1 | 2026-01-12 | paid |
| 105 | (empty) | 2026-01-12 | paid |

Customer 1 is Ada, 2 is Ben and 3 is Chloe. Order 105 came from a guest, who bought without an account.

The money is in a second table, `order_items`. It has one row for each **line** of an order, as on a till receipt:

| order_id | line_no | product | qty | unit_price_pence |
|---|---|---|---|---|
| 100 | 1 | Fern | 2 | 1200 |
| 100 | 2 | Pot | 1 | 500 |
| 101 | 1 | Cactus | 1 | 800 |
| 102 | 1 | Rose | 1 | 1500 |
| 102 | 2 | Pot | 2 | 500 |
| 103 | 1 | Fern | 1 | 1200 |
| 104 | 1 | Rose | 2 | 1500 |
| 105 | 1 | Cactus | 3 | 800 |

`qty` is the quantity, the number of pieces. Prices are in whole pence. (The real table stores a product number, not a name.)

Now take a pencil. Order 100 is 2 ferns at 1200 and 1 pot at 500. That makes 2900 pence, or £29.00. The others work the same way:

| Order | Sum | Value in pence | Status |
|---|---|---|---|
| 100 | 2 x 1200 + 1 x 500 | 2900 | paid |
| 101 | 1 x 800 | 800 | paid |
| 102 | 1 x 1500 + 2 x 500 | 2500 | paid |
| 103 | 1 x 1200 | 1200 | cancelled |
| 104 | 2 x 1500 | 3000 | paid |
| 105 | 3 x 800 | 2400 | paid |

Leave out the cancelled order and add up the rest: 2900 + 800 + 2500 + 3000 + 2400 = **11600** pence. That is the £116.00 on the page.

So here is the answer for the owner: "It is five paid orders, made of seven lines in the shop's own database. We left out order 103, because it was cancelled." If the owner doubts the number, you can both look at the same rows.

Notice the last sentence of that answer. Somebody had to **decide** that a cancelled order does not count. With it, the sum is 12800 pence, and the arithmetic is just as correct. A number in a report is data plus decisions, and the decisions have to be written down.

## 2. The path from source to report

Six orders you can add up yourself. Six thousand a day need a program. A chain of steps that moves data from one place to another, and changes it on the way, is called a **data pipeline**.

![The data goes from source to raw copy, clean tables and report. The owner's question goes the other way](../images/the-path.svg)

These are its steps:

| Step | What it is for | What goes wrong there | Lesson |
|---|---|---|---|
| **Source** | The place where the data is first written down | Someone changes it, and nobody tells you | [3.13](13-files-and-apis.md) |
| **Extract** | Get the data out of the source | Only a part arrives, and no error is raised | [3.13](13-files-and-apis.md) |
| **Raw copy** | Keep what you received, exactly as it came | It is missing, so you cannot check or start again | [3.15](15-first-pipeline.md) |
| **Clean** | Repair or set aside what is wrong | A repair removes real orders | [3.9](09-look-then-clean.md) |
| **Model** | Arrange the data in tables that fit the questions | Two tables count the same sale differently | [3.18](../intermediate/18-star-schemas.md), next level |
| **Report** | Show people what they need for a decision | Nobody knows what the number means | [3.12](12-project-sales-report.md) |

And the whole chain has to run each day without you. That is lesson [3.16](16-run-it-every-day.md).

**Why keep a raw copy?** Suppose you find in March that your cleaning step has been dropping guest orders since January. With the raw data, you repair the step and run it again. Without it, those orders may be gone, because the source may no longer hold them as they were.

**Why not build the report on the shop's own database?** That database has a job already: it takes orders from customers. A heavy question over years of sales can slow it down while someone is trying to pay. It also shows only how things are now: if Ada moves to Leeds, her old city may simply be overwritten.

You will often meet the letters **ETL**: extract, transform, load. Get the data out, change it (clean and model), and store it where people use it. Some teams load first and transform afterwards, and call it ELT.

## 3. Write it down: a source-to-target mapping

You have just explained £116.00 in words. Next month a colleague asks again, and you are on holiday. So write it down.

A **source-to-target mapping** is a table with one row for each column of the thing you build (the target). It says where each column comes from and what was done to it. The UK government's description of the role lists "document source-to-target mappings" among [the tasks of a data engineer](https://understand-digital-data-roles-skills.service.gov.uk/role/data-engineer), at the first of its four levels (read on 24 December 2026).

Our target is a daily sales report with two columns. This is its mapping:

| Target column | Source | Rule | Example |
|---|---|---|---|
| `day` | `orders.ordered_on` | as it is | order 100: 2026-01-05 |
| `sales_pence` | `order_items.qty`, `order_items.unit_price_pence`, `orders.status` | quantity x unit price, added up over all lines of orders with status `paid` | order 100: 2 x 1200 + 1 x 500 = 2900 pence = £29.00 |

`orders.ordered_on` means the column `ordered_on` in the table `orders`.

- **Source** tells you what to look at when a number is odd. And if the shop wants to rename `status`, you can see which report will break.
- **Rule** holds the decisions.
- **Example** is one case, worked out. A rule can often be read in two ways, an example hardly ever.

A good test: give the mapping to someone who has never seen the report, and ask them for the sales of 12 January. They should get 3000 + 2400 = 5400 pence on their own. If they have to ask you something, the answer belongs in the mapping.

## 4. Four questions before you build

Before you write a mapping, find out what the report should be. People ask for "a sales report", and each has a different picture in mind. Four questions bring it into the open.

1. **Who reads it, and what do they do with it?** A number that changes no decision may not be worth a pipeline.
2. **By when do they need it?** This decides when the pipeline has to run.
3. **What is one row?** One row per day, per order or per product are three different reports. More on this in lesson [3.2](02-tables-and-first-queries.md).
4. **What should happen when the data is late?** Show yesterday's page, or an empty one, or send a message? If you do not ask, your program will decide for you.

For our report, the answers could be these (an example):

| Question | Answer from the owner |
|---|---|
| Who, and what for? | The owner, who orders new plants each morning from what was sold the day before |
| By when? | 08:00, before the call to the grower |
| What is one row? | One day. A day without sales has a row with 0 |
| Late data? | Show the last good page with its date, and say clearly that today's data is missing |

These answers already change the plan. Our mapping takes the day from the orders, so a day without orders would have no row at all. To show a 0, we need a calendar as a second source (lesson [3.4](04-groups-and-ctes.md) builds one). And the 0 must not look like a day whose data never arrived: "we sold nothing" is not "we do not know".

## 5. Who does what

The titles around you sound alike. To tell them apart, ask what each one hands over to the others:

| Role | Hands over |
|---|---|
| **Software engineer** | the shop's website and till, and the database behind them: often your source |
| **Data engineer** | data that arrives on time, is checked, and can be trusted |
| **Analytics engineer** | clean, tested tables with one agreed meaning for words such as "sales" |
| **Data analyst** | an answer to a business question, often as a report |
| **Data scientist** | a forecast, an experiment or a model that learns from the data |
| **Platform engineer** | the servers and tools that all the others work on |

These borders are not fixed. Small teams mix them, and one person may do several of these jobs. So in an advert, read the list of tasks, not only the title.

A data engineer sits between the people who make data and the people who use it. So part of the job is not code: you ask what a column means, explain why a number moved, and write down what was agreed.

## 6. How the job changes with experience

Two organisations describe their levels online: the UK government, on the page linked above, and the software company GitLab, in its [public job descriptions](https://handbook.gitlab.com/job-description-library/marketing/enterprise-data/data-engineer/) (read on 24 December 2026).

**First you build what others designed.** The UK page says that a data engineer "delivers the designs set by more senior members of the data engineering community". GitLab's junior level asks for SQL and for Python or a similar language, builds pipelines from databases and online services, and ships small features alone. Our **Beginner** level leads here: a small pipeline that runs every day, with numbers that you can defend.

**Then you own pipelines.** GitLab's intermediate level asks for experience with code that runs for real users, loading at scale, tools that run pipelines, and data modelling. Now others depend on your work, and you repair it. This is our **Intermediate** level.

**As a senior you decide what to build, set standards and help others.** The UK senior level "designs and leads" the work. GitLab's senior level recommends how systems should be built, and teaches standards while reviewing the code of others. This is our **Advanced** level.

## 7. An honest word on job adverts

We read 105 adverts for data and analytics engineers on 24 December 2026. 37 had no word such as Senior or Staff in the title. 29 of those gave a number of years, and the middle value was 3.

So even an advert without "Senior" often asks for some years of work. This is one sample from one day, and adverts near you may differ. But the Beginner level alone will not be enough for most of these jobs. It is the start of the way, not the end.

Two ways in:

- **A junior or graduate role**, where a company plans to teach you.
- **Data tasks inside a job you already have.** Suppose somebody in your office copies a spreadsheet together by hand every Monday. Turning that into a program is on the UK page's list for the first level: "re-engineer manual data flows to enable scaling and repeatable use".

We cannot promise you a job. But each level ends with a project of your own that you can show and explain line by line, as you did today.

## 8. The lab: ask a program where a number comes from

> Run it yourself: `python code/job_lab.py` (from the folder `03-data-engineering/`)

All commands of this course start from that folder. If your computer does not know `python`, see [Set up once](../README.md#setup).

The tables from section 1 are in [`code/shop_data.py`](../code/shop_data.py), as lists of dicts. First the script compares its results with the sums from this lesson. If one is different, it stops with an `AssertionError`.

```python
def value_of(order_id, items):
    return sum(line["qty"] * line["unit_price_pence"]
               for line in items if line["order_id"] == order_id)

def revenue(orders, items, statuses):
    return sum(value_of(order["order_id"], items)
               for order in orders if order["status"] in statuses)
```

`value_of` is the rule from the mapping, for one order. `revenue` adds up the orders with one of the statuses you give it. So the definition of "sales" is not hidden: you pass it in, as `{"paid"}` or as `{"paid", "cancelled"}`.

A third function, `explain_difference`, answers the question "why are these two numbers different?". It keeps each order that one definition counts and the other does not.

What to look at:

- **Part 1** traces order 100. Find each printed line in section 1. Then change `trace(100)` to `trace(102)`, and work out the value on paper first.
- **Part 2** adds up the orders under two definitions and lists those that only one of them counts. Their values must add up to the gap between the two sums. If they do not, look for lost or repeated rows.
- **Part 3** checks the mapping for empty boxes. Delete the text of one rule in `MAPPING` and run the script again: it now stops at the start, with an error. This check finds an **empty** rule, not a **wrong** one. That takes the example, and a person who reads it.

## 9. Where this breaks

- **A number without a definition.** Two people say "sales" and mean different things: lesson [3.18](../intermediate/18-star-schemas.md) opens with three different revenues for these same six orders.
- **A source that was changed by hand.** Someone corrects a price in the database. Today's report differs from yesterday's, and nothing shows why. With a raw copy of each day, you can compare and find the row.
- **A copy of a copy.** The report reads a spreadsheet, which was filled from an export, which came from another report. Always ask where the data is first written down.
- **A mapping that nobody updates.** The rule in the code changes, and the document does not. People believe it all the same. Change both on the same day.

## Exercises

**1. By hand.** What are the sales on 7 January, and which lines do they come from? (Answer: 800 + 2500 = 3300 pence, £33.00. Line 1 of order 101, and lines 1 and 2 of order 102.)

**2. Find the missing order.** A report by city shows London 6700 and Leeds 2500. That is 9200, not 11600. Which order is missing, and why? (Answer: order 105, because 11600 - 9200 = 2400. A guest has no customer row and so no city.)

**3. Write it.** A third table, `customers`, has the columns `customer_id`, `name` and `city`. The report gets a new column `city`. Write its row in the mapping. (Answer: target `city`; source `customers.city`, found through `orders.customer_id`; rule: the city of the customer who placed the order, and "unknown" if the order has no customer or the customer has no city; example: order 100, customer 1, London, and order 105, no customer, "unknown". One row of the report is now one day **and** one city.)

**4. Ask.** Someone wants "a list of customers who left". Write four questions before you build it. (Answer, for example: What does "left" mean, and after how many days without an order? Who uses the list, and what will they do with it? How often do they need it? May they see names and addresses?)

**5. Harder.** Yesterday the report said 11600. Today it says 12800, for the same days and the same orders. What changed, and what do you tell the owner? (Answer: the definition. The gap of 1200 is order 103, the cancelled one, which now counts. Tell the owner which rule changed, and that no new sale was made. Then ask who decided it, and make mapping and code agree.)

## Check yourself

<details>
<summary>A number in a report is data plus something else. What is the other part?</summary>

Decisions, such as "a cancelled order does not count". Two people can add up the same rows correctly and get different numbers.
</details>

<details>
<summary>Why do you keep a raw copy when you also have a clean version?</summary>

The cleaning step may have a mistake. With the raw data you can repair the step and run it again.
</details>

<details>
<summary>Which four questions do you ask before you build a report?</summary>

Who reads it and what do they do with it? By when? What is one row? What should happen when the data is late?
</details>

<details>
<summary>What is the largest change between a first job and a senior one?</summary>

At first you build what others designed. As a senior you decide what should be built, set the standards for it, and help others to build it.
</details>

## Summary

- A data engineer makes sure that people can trust a number: where it comes from, what it means, and that it will be there tomorrow.
- Data goes from the source to a raw copy, to clean tables, to a report. Each step has its own way to go wrong.
- A source-to-target mapping writes down source, rule and example for every column.
- Before you build, ask who reads it, by when, what one row is, and what happens when the data is late.
- First you build what others designed, then you own pipelines, then you decide what to build.

**Next: [3.2 Tables, Keys and First Queries](02-tables-and-first-queries.md).** Now we open the shop's database and ask it our first questions. One of them quietly leaves out a customer.

## Further reading

- [UK government: Data engineer](https://understand-digital-data-roles-skills.service.gov.uk/role/data-engineer). Four levels, with the tasks and skills of each one.
- [GitLab: Data Engineer](https://handbook.gitlab.com/job-description-library/marketing/enterprise-data/data-engineer/). What one company asks for, from junior to staff.
