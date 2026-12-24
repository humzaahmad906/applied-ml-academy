# 3.41 Ownership, Lineage and Privacy Across Teams

The shop team of Mossgate Plants wants to drop the column `customers.city`. A customer can soon have several addresses, and they will live in a table of their own. The team asks in the chat: "Does anybody still use this?" Nobody answers for a week, so they drop it.

That night three things break. The load of `clean_orders` stops, so finance looks at old numbers. The delivery plan is empty. The letters to customers are not printed.

Nobody ignored the question. The readers did not know that they were readers. **Silence was not an answer.** (The story is an example.)

By the end you will be able to:

- find out from the queries themselves who reads a column, and say what you cannot see
- tell a column whose value is used from one that only decides which rows count
- give tables an owner, and decide which ones to do first
- follow private data through every copy, and say who decides what happens to it
- choose between one central data team and tables owned by many teams

**You need:** lessons [3.20](../intermediate/20-sql-models-and-tests.md) (the graph of models), [3.24](../intermediate/24-data-quality-and-contracts.md), [3.32](../intermediate/32-access-and-backups.md) and [3.40](40-when-data-breaks.md). **Time:** about 2 hours.

The code is in [`code/lineage_lab.py`](../code/lineage_lab.py). It needs only Python, 3.11 or newer.

## 1. Four questions about any table

1. Who owns it?
2. What is one row?
3. Who reads it?
4. Which private data is in it?

Time yourself on a table that you did not build. Suppose the answers take 30 minutes and somebody needs them ten times a week. That is 5 hours a week, most of a working day. If they take 5 minutes, it is 50 minutes.

The second question is lesson [3.18](../intermediate/18-star-schemas.md). We take the others in turn, beginning with the third.

## 2. Lineage of tables, and of columns

Lesson 3.40 used six tables, from `orders` to the finance page and the marketing list. We add the sources that it left out, `customers`, `order_items` and `products`, and three more outputs: `repeat_buyers` (finance), `delivery_plan` and `packing_list` (both delivery). That makes eight queries, written by four teams.

A graph of tables says: three queries read `customers`. If the shop team drops the column `name`, should it talk to all three? `clean_orders` never touches `name`. With tables only, every change looks dangerous to everybody.

With columns, the answer is exact: `name` has two readers, `marketing_list` and `delivery_plan`. And `city` has three.

### Two ways in which a column can matter

This query is the finance page written out in full:

```sql
select c.city, sum(i.qty * i.unit_price_pence) as revenue_pence
from orders o
join order_items i on i.order_id = o.order_id
left join customers c on c.customer_id = o.customer_id
where o.status = 'paid'
group by c.city
```

Go through the columns one by one:

| Column | What it does here | Kind |
|---|---|---|
| `qty`, `unit_price_pence` | their product is added up | direct |
| `city` | is shown, and forms the groups | direct, and indirect |
| `status` | decides which orders count | indirect |
| `order_id`, `customer_id` | decide which rows meet | indirect |

**Direct** means that the value goes into the result. **Indirect** means that the result depends on it, but the value is not in there. The names come from [OpenLineage](https://openlineage.io/docs/spec/facets/dataset-facets/column_lineage_facet/), an open format in which tools exchange lineage. It counts filters, joins, groups and sorting as indirect (read on 24 December 2026).

![Three columns followed from the shop to the finance page. status only decides which rows count](../images/column-lineage.svg)

Do not skip the indirect ones. Suppose the shop starts to use a new status, `refunded`, and order 104 (3000 pence, London) gets it. No column is missing, no type has changed, no query fails. London falls from 6700 to 3700, which may even be what finance wants. But look at `packing_list`. It says `status <> 'cancelled'`, and `refunded` is not `cancelled`. So the warehouse packs two roses that nobody pays for.

Dropping a direct column gives you an error on the first night. **A new value in an indirect column gives you no error at all.** That is the change you should worry about.

## 3. Let the database tell you

How do you find the readers? Asking failed. Searching the code for "city" finds comments, other tables' cities, and nothing for `select *`. But the database must know. To run a query it has to look up each column. SQLite lets us listen: it calls a function of ours, the **authorizer**, for every column a query wants to read. We say yes each time and take notes.

```python
def columns_read(db, sql):
    found = set()

    def note(action, table, column, database, inside):
        if action == sqlite3.SQLITE_READ and column:      # count(*) reports an empty column
            found.add((table, column))
        return sqlite3.SQLITE_OK

    db.set_authorizer(note)
    try:
        db.execute("explain " + sql)
    finally:
        db.set_authorizer(None)
    return found
```

(The version in the file also leaves out SQLite's own tables.) `explain` makes the database plan the query without running it, so this is cheap even for a large table.

`lineage` does this for all eight queries in build order. `readers_of` turns it round and gives the outputs that read one column. `after` adds everything built from those.

**Predict before you run it.** For each change, write down who reads the column, and whether they would get an error:

1. `customers.city` is dropped
2. `customers.name` is dropped
3. `orders.status` gets a new value

> Run it yourself: `python code/lineage_lab.py readers customers.city`, then the same with `customers.name`, `orders.status` and `clean_orders.status`

How to read it:

- **The first list** must change its query. **"Built after those"** is stopped or left with old numbers, although nobody there wrote the word.
- **If you had `packing_list` under `name`,** it reads the name of a *product*. A column is only known by its table and its name together.
- **For `status`, ask about both tables.** `clean_orders` passes the column on, and its readers filter on it. Add up the two lists. None of these queries will fail.

### What it does not see

The method knows the queries that we gave it. State the rest openly, for example "this covers all queries in the repository, and no spreadsheets".

- **Queries outside the list:** a notebook, a text put together from pieces in Python, a report tool with its own SQL. The warehouse's query log finds many of them, because everything has to pass through there.
- **Exports.** After a CSV file leaves, lineage ends.
- **`select *`** reads everything. Treat that reader as a reader of each column.
- **Too much.** Read through a view, this method lists every column that the view uses, even if you ask for one.
- **Too little.** With `join ... using (customer_id)`, SQLite does not report that the join reads `customer_id`, in either table. Write `on` instead. The script tests this limit and the one above.

It also cannot tell direct from indirect. For that a tool has to take the SQL apart. For your most important table, do it by hand once, as in section 2.

## 4. Owners

An owner is a **team**, never one person, because people change jobs. An owner promises four things:

- **the meaning:** what one row is, what counts and what does not
- **freshness and correctness,** in numbers (3.40)
- **notice** before a change that can break a reader
- **an answer** to a question, within a stated time

In dbt a [group](https://docs.getdbt.com/docs/mesh/govern/model-access) names the owner of several models, and a model marked `private` can only be used inside its group. So a team can change its inner tables freely. (This rule holds inside dbt. It is not a right in the database.) An [exposure](https://docs.getdbt.com/docs/build/exposures) writes down a dashboard as a reader of your models, with its owner (both pages read on 24 December 2026).

### Your first hour with 400 tables

You join a company with 400 tables and no owners.

1. **Get the query log of the last 90 days** and count, for each table, who has read it.
2. **Make three short lists:** the ten with the most readers, those with names or addresses in them, and those in last year's incidents (3.40).
3. **Take the three tables that are on more than one list.** Ask the team that writes each one to own it. Bring the list of readers with you, because "eleven people use this" is a better argument than a rule.

And the tables that nobody has read in 90 days? You have two options. *Keep them:* each costs little in storage, and still turns up in every search and every privacy question. *Stop them:* announce a date, stop the job but keep the data, wait, then delete. I would stop them. **What would change my mind:** a yearly report. Ninety days do not contain the tax return. So the wait before deleting should be longer than the longest cycle of the business, often 13 months, unless private data in them has to go earlier.

A table without an owner that *does* have readers is the hard case. `repeat_buyers` in our lab is one: its author has left, and it still runs each night. Give it a date too: "Without an owner by 1 March we stop it." If a reader turns up, talk about ownership with them.

## 5. A catalog that stays true

A **catalog** is the place where the four questions are answered. For each table it holds: owner, grain, columns with a sentence each, promise, private labels, sources, readers, last run.

A catalog that is filled by hand is soon wrong, because two kinds of facts are mixed:

| Fact | Who knows it | Where it should live |
|---|---|---|
| columns, sources, readers, last run | the database and the scheduler | collected by a program each night |
| owner, grain, meaning, promise, purpose | a person | a file next to the query, changed in the same pull request |

Never type what a program can collect. And keep the written part with the code. If a change to the query and a change to its description are two tasks in two tools, the second is not done.

> Run it yourself: `python code/lineage_lab.py page`

It joins both kinds into one page per table. Look at the entry for `repeat_buyers`, and at "read by: people, or nobody".

**Which tool?** With 30 tables, generated pages like ours are enough. Two open tools for more: **[OpenMetadata](https://docs.open-metadata.org/latest/quick-start/local-docker-deployment)** has fewer parts to run, a server, a loading service, a database and a search engine. **[DataHub](https://docs.datahub.com/docs/architecture/architecture)** sends each change of the metadata through Kafka, so other programs can react at once, for example when a private column appears. The price is Kafka (3.37) as one more thing to look after. Take the first unless you need that reaction. (Pages read on 24 December 2026.)

## 6. Private data follows the lineage

Ben asks what you store about him. The shop team looks into `customers` and answers. But his address is also in `marketing_list`, his name is in the delivery plan, and copies of that plan lie in a folder.

You cannot label 400 columns by hand and keep them right. **Label once, at the source, and let the label travel.** We label `name`, `email` and `customer_id` in `customers`, and `customer_id` in `orders`. A customer number is no name, but whoever has the customer table can look it up. That is a pseudonym, not anonymous data (3.32).

Now follow the lines:

- `clean_orders` reads `orders.customer_id` and gives it out under the same name. The label goes with it.
- `daily_sales` reads city, date, status and value. No labelled column, so no label.
- `marketing_list` makes `lower(email)` and calls it `send_to`. The name `email` is gone. The address is not.

A program that follows names would lose the label here. So ours is careful: if a labelled column goes into a query and does not come out under its own name, the program cannot know where it went, and marks **all** columns of the output. A person must then look, and either accept it or clear it with a reason:

```python
private = {column for table, column in line["reads"] if (table, column) in labelled}
if not private or name in cleared:
    continue
lost = private - set(line["columns"])
marked = line["columns"] if lost else [c for c in line["columns"] if c in private]
```

`repeat_buyers` shows why clearing is needed. It counts different customers per month. It reads `customer_id`, and only counts leave the query, so the reason is written down: "only counts per month leave the query".

> Run it yourself: `python code/lineage_lab.py labels`

Before you run it, say for each of the eight outputs whether it carries a label. Then set `CLEARED = {}` in the file and run it again. The difference is what a person has taken responsibility for.

The rule still has a gap. If a query gives out `email` *and* `lower(email) as send_to`, the name `email` comes out, nothing seems lost, and `send_to` gets no label. So look at real values as well (section 9).

**No label does not mean harmless.** `daily_sales` has one row for Leeds on 7 January: 2500 pence. Only one customer lives in Leeds. Whoever knows Ben now knows what he spent. A sum over one person is a fact about that person, so count the people behind each row before you hand such a table out (3.32, section 3). And `packing_list` has an order number, which leads to a person for everybody who can read `orders`. Where you stop is a decision. Write it down.

### Three questions for each label

What is it for? How long do we keep it? Who may see it?

For the European Union, the page for [Article 5 of the GDPR](https://gdpr-info.eu/art-5-gdpr/) says that personal data shall be collected "for specified, explicit and legitimate purposes", be "limited to what is necessary" for them, and be kept in a form that identifies people "for no longer than is necessary". [Article 30](https://gdpr-info.eu/art-30-gdpr/) asks for a record that includes the purposes, the kinds of people and data, the kinds of recipients and, where possible, the time limits for erasure. It has an exception for organisations with fewer than 250 people, with conditions of its own. That exception is changing: a [new text](https://data.consilium.europa.eu/doc/document/PE-49-2026-INIT/en/pdf) with 1,000 people and other conditions was [signed on 16 December 2026](https://oeil.europarl.europa.eu/oeil/en/procedure-file?reference=2025/0130%28COD%29) and was waiting for publication. (All read on 24 December 2026. gdpr-info.eu is an unofficial copy. The official text is on [EUR-Lex](https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679). Other countries have other laws.)

**This is not legal advice, and the decision is not yours.** Whether a purpose is good enough, how long is necessary, and whether a law forces you to keep something are questions for your data protection officer or a lawyer. Your part is the facts without which they cannot decide. Give them a table like this one, with the last column empty:

| Output | Private columns | Used for | Kept today | Decision |
|---|---|---|---|---|
| `marketing_list` | address, name | vouchers | for ever, one file a week | |
| `delivery_plan` | name | the driver's list | for ever, one file a day | |
| `customer_ltv` | customer number | choosing whom to write to | until the next build | |

The second line hides a cost that you *can* work out. One file a day for two years is 730 files. If it is decided that Ben must be erased, somebody must search all of them. If the files go after 30 days, it is 30, and after a month without orders none. So bring a proposal: "The drivers need the plan for one day, and questions come within two weeks. We suggest 30 days." Then let the person who may decide, decide. Erasing somebody from table files is in [3.31](../intermediate/31-table-formats.md). Lineage gives you the list of tables for such a request. Add what it does not see: raw files, exports, logs and backups. A rebuild from an old raw file, or a restore, brings Ben back ([3.32](../intermediate/32-access-and-backups.md), section 6).

The best column is the one that never arrives. `clean_orders` does not take `email`, so nothing built only from it can leak an address.

## 7. Changing a table that others read

Back to `customers.city`. The shop team has three options. The hours are examples:

| Option | Work | Risk |
|---|---|---|
| **Drop it tonight** and repair what breaks | 3 queries, 2 hours each, under pressure: 6 | a day without plan, letters and new numbers |
| **Both for a time:** fill old and new, move the readers, then drop | 3 for writing and checking both, 1 for each of 3 readers: 6 | small, but it takes weeks |
| **Never drop it** | none today | two cities per customer that slowly disagree |

The work is about the same, and the risk is not. I would choose the second. **What would change my mind:** if the column does harm while it exists, for example a private field that should never have been there. Then take away the right to read it today, accept the broken reports, and ask your data protection officer before you delete anything.

The steps are those of [3.33](../intermediate/33-shipping-a-pipeline.md). Lineage adds the first and the last:

1. **List the readers** by column, from the queries and from the query log.
2. **Write to each owner by name:** what changes, what to use instead, until when. "Your `delivery_plan` reads `customers.city`. Please read `addresses.city` by 1 March."
3. **Offer both** until the date.
4. **Watch the reads fall to zero,** in the log and not in the answers. Watch for longer than the slowest reader sleeps. For a monthly report, that is more than 31 days.
5. **Remove it on the announced day.**

If one reader does not react, talk to them. If they still do not move, their manager and yours decide.

For a **new value** in a column there is nothing to offer twice. Send the owner of each indirect reader one question: "From 1 March `status` can be `refunded`. What should `packing_list` do with it?"

## 8. Central, or spread out?

**One central data team** owns every table. It knows the tools, and definitions agree, because the same people write them. But it becomes a queue, and it does not know what "cancelled" means to the shop. Lesson [11.28](../../11-system-design/advanced/28-platforms.md) does the sums for the queue.

**Each team owns its tables.** The people who know the data are responsible for it. But each of them soon has its own `customer`. Is a guest a customer? Is somebody who only ever cancelled?

How bad does that get? If every team defines `customer`, each *pair* of teams may have to explain a difference to the board. Four teams have $4 \times 3 / 2 = 6$ pairs. Ten have $10 \times 9 / 2 = 45$. With one shared definition, there are ten agreements to make, one for each team.

So the usual middle is: teams own their tables, and a small central group owns three things. The **shared ideas** (customer, order, calendar), the **tools**, and a **few rules** that a program can check.

That does not mean one definition for every word. Marketing calls a customer active if they ordered this quarter, finance if they paid this year. Both are right for their work. Give them two names, `customer_ordered_this_quarter` and `customer_paid_this_year`, two owners and a sentence each. **One name with two meanings is the fault,** not two meanings.

**What would change my mind.**

- Fewer than about three teams, or no engineer in them: stay central. An owner who cannot change the table is only a name.
- Requests wait for weeks, and the answers are right when they come: the centre is too small. Add a person before you change the organisation.
- Tables come fast and are wrong, because the meaning lives elsewhere: move the ownership.
- Two reports disagree every month: strengthen the shared ideas first, whichever shape you have.

If you do move, start with one table. How to win agreement is lesson [11.31](../../11-system-design/advanced/31-influence.md).

## 9. Where it breaks

**The owner has left.** The page names a team that no longer exists. Compare the owners with the list of teams each month, by program.

**Labels that nobody checks.** Somebody marks 400 columns in one afternoon. Each quarter, take ten columns *without* a label and look at real values. A free text field such as "note to the driver" holds phone numbers and illnesses.

**Everything is cleared.** Clearing is quicker than thinking. Let a second person approve each entry, with its reason.

## Exercises

**1. By hand.** Which columns are direct and which indirect for "number of paid orders per month"? (Answer: `ordered_on` is direct, it is shown as the month, and it also forms the groups. `status` is indirect. `order_id` is direct if you write `count(order_id)`. With `count(*)` no column is read for the count.)

**2. The label.** A table has `email_hash`, `city` and `orders`. Is the label gone? (Answer: no. The hash is the same for the same person, and whoever has a list of addresses can hash them and compare. See 3.32. By the rule of our program, all three columns are marked until somebody clears them, and here nobody should.)

**3. The first three.** Out of 400 tables, which three get an owner first? (Answer: those on more than one of these lists: most readers, private data, most incidents. Not in alphabetical order.)

**4. The star.** A reader uses `select *` on your table. You drop `coupon`. What can you say? (Answer: nothing certain. The query still runs, and whatever comes after it may miss the column. Treat them as a reader of every column, and ask them to name the ones they need.)

**5. Harder.** Two teams have different definitions of an active customer, and both are right for their work. The head of sales wants one number. Do you force one definition? (Answer: no. Two names, two owners, one sentence each. Then ask what the head of sales decides with the number, and give the one that fits, under its full name.)

## Check yourself

<details>
<summary>You asked in the chat who uses a column, and nobody answered. What do you know?</summary>

Almost nothing. Readers often do not know that they are readers. Look at the queries and the query log, and write to the owners by name.
</details>

<details>
<summary>Which is more dangerous: dropping city, or adding a value to status?</summary>

Adding a value. A dropped column gives an error on the first night. A new value changes numbers and lists without one, because `status` only decides which rows count.
</details>

<details>
<summary>Why does the program mark every column when email becomes send_to?</summary>

It sees that a private column went in, and not under its own name out. It cannot tell which column holds it now.
</details>

<details>
<summary>Who decides how long the delivery plans are kept?</summary>

The person responsible for data protection, or a lawyer, together with the business. You bring the facts: what is in there, what it is used for, how many copies exist, and a proposal.
</details>

## Summary

- Four questions: owner, one row, readers, private data. Make the answers take minutes.
- Follow columns, not only tables. A filter column is in no result and can change every number.
- Let the database list what each query reads, and say what the list does not cover.
- An owner is a team that promises meaning, freshness, notice and answers. Start with tables that have many readers, private data or many incidents.
- Label private data at the source, let the label travel, and remove it only with a written reason. You supply the facts, and somebody else makes the legal decision.

**Next: [3.42 Data for Models and AI Agents](42-data-for-models-and-agents.md).** So far the readers were people. Now a model and an agent read the same tables, and neither of them stops to ask whether a number looks odd.

## Further reading

- [OpenLineage: column lineage](https://openlineage.io/docs/spec/facets/dataset-facets/column_lineage_facet/). The full list of direct and indirect kinds, with an example.
- [dbt: model access](https://docs.getdbt.com/docs/mesh/govern/model-access). It also warns against adding such rules while models still change every week.
- [SQLite: authorizer callbacks](https://www.sqlite.org/c3ref/set_authorizer.html). What the function is told, and what it can refuse.
