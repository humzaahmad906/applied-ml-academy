# 3.14 Where Data Lives: Files, Databases, Warehouses and Lakes

An example. It is noon, and the shop is full. In the office, somebody starts a report over five years of orders. It runs on the same database that the tills use. The report reads every row, the disk is busy, and at the till a customer waits for a sale to be saved.

Nothing is broken. Two different jobs share one machine, and that machine was set up for only one of them.

By the end you will be able to:

- choose between CSV, JSON Lines and Parquet, and say what each one loses
- work out how many bytes a question has to read
- explain what an application database, a warehouse, a lake and a lakehouse are good at
- choose a home for a data set with four questions, and avoid building too much

**You need:** [lesson 3.6](06-writing-and-transactions.md) (transactions), [lesson 3.7](07-schema-design.md) (table design) and [lesson 3.13](13-files-and-apis.md) (raw files). The lab needs PyArrow: [Set up once](../README.md#setup). **Time:** about 1.5 hours with the lab.

The code is in [`code/formats_lab.py`](../code/formats_lab.py).

## 1. Three requests

Mossgate Plants, our invented shop, wants three things:

1. **Change the status** of one order from unpaid to paid, now, while the customer waits.
2. **Add up five years** of sales by city, for the yearly meeting.
3. **Keep the raw answers** of the API from lesson 3.13, and the photos of the plants.

The first touches one row. The second touches millions of rows, but only a few columns. The third is not even a table. Try to name a good home for each one now. We come back to them in section 7.

Two choices are hidden here: the **format**, which is how the bytes are written in a file, and the **home**, the system that keeps the data and answers the questions. We start with the format.

## 2. Four file formats

**CSV** has one line per row, with commas between the values. The names of the columns stand once, at the top.

**JSON** writes the name next to each value, and it can hold lists inside a row. A whole table is often one big list: `[{...}, {...}, {...}]`.

**JSON Lines** puts one JSON value on each line, with no brackets around the file. The rules fit on [one page](https://jsonlines.org/): the text is UTF-8, every line is a valid JSON value, and the usual file ending is `.jsonl` (read on 24 December 2026). You can read such a file one line at a time, and add a row by adding a line.

**Parquet** is a file for programs, not for people. If you open it in a text editor, you see nonsense. It stores the type of each column, and it keeps the values of one column next to each other.

Now the size, by hand. Here are two fields of one order in both text formats:

```text
{"order_id":100,"status":"paid"}
100,paid
```

With the line break at the end, the first is 33 bytes long and the second is 9. For 1,000,000 rows of this length, that is 33 MB against 9 MB. JSON repeats the names in every row. In return, each row may look different: one order can have a gift message, and the next one does not need an empty field for it.

So JSON fits data that arrives from outside, and CSV fits a simple table that a person wants to open. The lab measures Parquet.

## 3. What gets lost on the way

You write a table to a file, and somebody else reads it. Do they get the same values back?

| Value | CSV | JSON and JSON Lines | Parquet |
|---|---|---|---|
| a number, such as `1.0` | text, like everything in CSV | kept as a number | kept, with its exact type |
| empty text or missing | lost, both are nothing between two commas | kept: `""` and `null` | kept |
| leading zeros, as in the code `007` | kept in the file, but lost if the reader guesses types | kept, if it was written as text | kept, if it was stored as text |
| a date | text | text, because JSON has no date type | kept |
| a list inside a row | no rule for it | kept | kept |

The third row causes the most trouble. The file is correct, and the program that opens it "helps". [Microsoft says](https://support.microsoft.com/en-us/office/keeping-leading-zeros-and-large-numbers-1bf7b935-36e1-4985-842f-5dfa51f85fe7) that Excel removes leading zeros by default, and that it turns every digit after the 15th into a zero (read on 24 December 2026). A parcel number with 16 digits then belongs to another parcel. In [lesson 3.9](09-look-then-clean.md#2-load-it-as-text), pandas guessed in the same way, and we read everything as text.

JSON has a weak point too. Python reads a long whole number exactly, but many other programs store all JSON numbers in a form that is exact only up to about 9,000,000,000,000,000. [The JSON standard](https://www.rfc-editor.org/rfc/rfc8259#section-6) warns about this. So send long ids as text.

The rule: **if a program will read the file, use a format that keeps the types.** If you must use CSV, send a note with it that gives the type of each column and the word for "missing".

## 4. By rows or by columns

A file is one long line of bytes. A table has two directions. So somebody must decide what comes first.

**By rows:** all values of order line 1, then all values of line 2, and so on. CSV and JSON Lines work like this, and so do databases such as SQLite and PostgreSQL. To show or change one order, you go to one place.

**By columns:** first all order numbers, then all products, then all quantities. Parquet works like this, and so do warehouses.

Why does it matter? Take 5,000,000 order lines with 5 columns, and say that each value takes 8 bytes:

$$
5{,}000{,}000 \times 5 \times 8 = 200{,}000{,}000 \text{ bytes} = 200 \text{ MB}
$$

For total sales you need two columns, the quantity and the price.

- **By rows,** the two values lie between the others in every row. You read all 200 MB.
- **By columns,** you go to those two columns and read only them: $5{,}000{,}000 \times 2 \times 8 = 80$ MB.

With 50 columns, it is 2,000 MB by rows and still 80 MB by columns.

Now the other side. To save one new order line by columns, you must write into five places. That is why tills do not work this way.

There is a second gain. Values in one column are alike, so they can be stored in less space. How Parquet does this is in [lesson 3.28](../intermediate/28-column-files.md). Here you need only the idea: **rows for changing, columns for adding up.**

## 5. Four homes for data

| Home | Good at | Bad at | Examples |
|---|---|---|---|
| **Application database** | many small changes at once, each one safe, one row at a time | large questions over years of data | PostgreSQL, MySQL, SQLite |
| **Warehouse** | few large questions over many rows | changing single rows all day | BigQuery, Snowflake, Redshift, DuckDB on one machine |
| **Lake** | keeping files of any kind for little money | rules: it does not check what you put in | files in cloud storage, disk space rented over the internet, such as Amazon S3 |
| **Lakehouse** | a lake with real tables on top | being simple: more parts to run | Parquet files with Apache Iceberg or Delta Lake |

An **application database** stands behind a program such as a shop. You used one in lesson 3.6: one order, saved completely or not at all.

A **warehouse** is a database for questions. The data is copied into it, for example once a night. Now the report from the start of this lesson can run at noon, and no till waits for it. The price is that the warehouse is a little behind.

A **lake** is a large, cheap folder. It takes the raw answers, the photos and the logs. The storage behind it is explained in [lesson 9.14](../../09-cloud-kubernetes/intermediate/14-storage.md).

In a plain lake, a table is just a folder of files. If a program stops while it writes, readers see half a table. A **lakehouse** adds small files that say which data files belong to the table right now. [Lesson 3.31](../intermediate/31-table-formats.md) builds one.

![A warehouse with tables inside one system, a lake with plain files, and a lakehouse with files and a list](../images/warehouse-lake-lakehouse.svg)

The lakehouse is the lake in the middle with one thing more, the list. A query asks the list first (1), and then reads only the files that it names (2).

### Words you will hear

- **OLTP**, online transaction processing: many small changes, as at a till. This is the job of the application database.
- **OLAP**, online analytical processing: large questions, as in a report. This is the job of the warehouse.
- **Bronze, silver and gold:** three steps of the same data. Bronze is raw, silver is cleaned, and gold is ready for a report. [Databricks](https://docs.databricks.com/aws/en/lakehouse/medallion) uses these names (read on 24 December 2026). In this course we mostly say raw, clean and report.

These names do not make the data good. A table called "gold" with a wrong join in it is still wrong.

## 6. Choose with four questions

1. **Who changes it, and how many rows at once?** Single rows, all day, by many people: an application database. A whole day at once, by one program: a warehouse or files.
2. **How many rows and columns does a question read?** One row with all its columns: by rows. Millions of rows and three columns: by columns.
3. **Must the original stay?** Then keep the raw files as they came, whatever else you build.
4. **Does it fit on one machine?** Do the sum before you answer: rows x columns x bytes.

The 5,000,000 order lines from section 4 are 200 MB. Every laptop has room for that. For a small company, **SQLite, PostgreSQL or DuckDB on one machine is a fine warehouse.** DuckDB is a database for large questions that runs inside your Python program, like SQLite, but it stores and reads by columns. It can also query Parquet files directly.

Do not build a lake for 2 GB. A cluster, which is a group of machines that work together, costs money and attention every day, and you gain nothing if one machine is quick enough. When one machine is no longer enough is the subject of [lesson 3.29](../intermediate/29-warehouses-and-clusters.md#10-one-machine-or-a-cluster). There are more kinds of databases too, and [lesson 3.36](../advanced/36-copies-and-choosing-a-database.md) compares them.

## 7. The three requests again

**1. Change one status.** The application database. One row, by its key, in a transaction.

**2. Add up five years by city.** Not on the shop's database at noon. Copy the orders to a second place each night and ask there. For this shop, one DuckDB or SQLite file is enough.

**3. Raw answers and photos.** Files in a folder, or in cloud storage if several people need them. Raw answers go into one folder per day, with a manifest, as in lesson 3.13. A photo does not belong in a table. The table keeps the file name.

So one shop has three homes, and copies of the same orders in all of them. That is normal, on one condition: **write down which one is the truth.** Here the shop's database is the truth for orders. The others are copies, and we can build them again.

## 8. Build it: write, read, compare

How do you find out what a format loses? Write the rows, read them back, and compare each value with the one you started from. The type must be the same too, because `7` and `"007"` are not the same code.

```python
def round_trip(rows, path, guess=False):
    write_rows(rows, path)
    back = read_back(path, guess)
    if len(back) != len(rows):
        raise ValueError(f"{len(rows)} rows went in, {len(back)} came out")
    changed = []
    for number, (before, after) in enumerate(zip(rows, back)):
        for column, value in before.items():
            if type(after[column]) is not type(value) or after[column] != value:
                changed.append((number, column, value, after[column]))
    return changed
```

The file ending decides the format. For CSV there are two ways to read: `guess=False` takes everything as text, and `guess=True` lets pandas choose the types.

`write_json_lines` needs one extra decision. `json.dumps` stops with an error at a date, because JSON has no type for it. We pass `default=str`, so a date becomes text. That is a loss, and we chose it.

`write_parquet` uses **PyArrow**, a library for data in columns:

```python
pq.write_table(pa.Table.from_pylist(rows), path)
```

And `two_columns(path)` works out total sales. For Parquet it asks for two columns and leaves the rest on the disk:

```python
table = pq.read_table(path, columns=["qty", "unit_price_pence"])
```

For CSV and JSON Lines it must go through the whole file to find the values.

## 9. The lab

> Run it yourself: `python code/formats_lab.py` (from the folder `03-data-engineering/`)

First the script checks the sums by hand from this lesson. Then come two parts.

**Part 1: seven awkward values.** The code `"007"`, an empty text, a missing value, `1.0`, a date, a list, and a number with 16 digits go through each format. Before you run it, take the table from section 3 and write down which of the seven will change in each case. Compare the two ways to read CSV. Does either of them bring back both the empty text and the missing value?

**Part 2: size and time.** The script writes three tables in each format: the 8 order lines of the small shop, 200,000 generated order lines, and the same 200,000 lines with large random numbers in three columns. For each file you see the size, the time of the first read, and the best of five.

How to read it:

- **Compare the formats inside one table.** Do not compare your times with somebody else's computer.
- **Look at the small shop first.** Parquet stores a description of its columns in every file. With 8 rows, there is little data to pay for that. If CSV is smaller here, that is a real result: for tiny tables, CSV is fine.
- **Then compare the two large tables.** Short texts and values that repeat help Parquet, and random numbers do not repeat. Look at how much each format grows. If Parquet still wins, one reason is that a number with 16 digits takes 16 bytes as text and 8 bytes as a number.
- **First against best.** The first read can be slower, because the computer keeps a file in memory after it was used once. All these files were just written, so this lab says little about a cold disk.

The same library, PyArrow, reads all three formats. So the difference comes from the formats and not from slow Python loops.

## 10. Where it breaks

- **Somebody opens the CSV in Excel, saves it, and sends it on.** The zeros are gone and dates have changed. Keep the original, and let people edit a copy.
- **The lake becomes a folder that nobody dares to delete.** There are files called `orders_new_final2`, and no owner. Give each folder a name, an owner and one sentence about its content.
- **Two copies, and both are called the truth.** Finance uses one and sales uses the other. Name one source, and build the others from it.
- **Too many tiny Parquet files.** One file per order gives you the cost of the format without its gain. Collect at least a day in one file.

## Exercises

**1. By hand.** A table has 2,000,000 rows and 10 columns of 8 bytes. How much does a sum over one column read, by rows and by columns? (Answer: by rows all of it, 2,000,000 x 10 x 8 = 160 MB. By columns 2,000,000 x 8 = 16 MB.)

**2. Find a home.** Where do you put each of these, and why: the basket of a customer who is shopping now, five years of clicks, product photos, today's stock, monthly sales for finance, the raw answers of an API? (Answer: basket: application database, because it changes one row at a time. Clicks: warehouse or lake, many rows and large questions. Photos: lake, they are files. Stock: application database, since two people may want the last fern. Monthly sales: warehouse. Raw answers: lake, or a raw folder.)

**3. Two commas.** A line in a CSV file has `,,` where the city should be. Which two meanings can this have, and what do you do? (Answer: the city is an empty text, or it is missing. The file cannot tell you. Ask the sender, or agree on a word for "missing".)

**4. One list or many lines.** Why is one JSON list with a million orders harder to handle than JSON Lines? (Answer: many programs must load the whole list before they give you the first order. And if the end is cut off, the whole list is invalid. With JSON Lines you read one order at a time, and only the last line is damaged.)

**5. Harder.** A company has 3 GB of orders, twelve people who read reports, and one load per night. A friend suggests a lake, a cluster and a catalog, which is a searchable list of all tables. What do you answer, and what would change your mind? (Answer: one database, or DuckDB with Parquet files, on one machine. 3 GB fits easily, and only one program writes. I would change my mind if the data no longer fits on one machine, if many programs write at the same time, or if many teams need their own tables and rights.)

## Check yourself

<details>
<summary>Why should a yearly report not run on the shop's own database at noon?</summary>

It reads millions of rows and keeps the machine busy, while the tills need quick answers for single rows. Copy the data to a second place and ask there.
</details>

<details>
<summary>A sum needs 2 of 20 columns. Which layout reads less, and how much?</summary>

By columns. If all columns are equally wide, it reads 2 / 20, a tenth of the table.
</details>

<details>
<summary>Which format would you choose for the raw answers of an API?</summary>

The one in which they arrive, usually JSON. Raw means unchanged. You can write Parquet in the next step.
</details>

<details>
<summary>What does a lake not do that a database does?</summary>

It does not check types, keys or rules, and in a plain lake a change of several files is not all or nothing.
</details>

<details>
<summary>The shop's database and the warehouse show different sales. Which one is right?</summary>

The one that you named as the truth, here the shop's database. The warehouse may only be a few hours behind. Check up to which time it was filled.
</details>

## Summary

- CSV loses types and the difference between empty and missing. JSON keeps most of it, but has no dates. Parquet stores the type of each column.
- By rows suits changing one order. By columns suits adding up two columns of five million rows.
- An application database is for small changes, a warehouse for large questions, a lake for files of any kind, and a lakehouse puts tables on a lake.
- Do the sum first. If it fits on one machine, use one machine.
- Copies are normal. Write down which one is the truth.

**Next: [3.15 Your First Pipeline](15-first-pipeline.md).** You can fetch data, and you know where to put it. Now we join the steps into one program that may run twice without counting a sale twice.

## Further reading

- [JSON Lines](https://jsonlines.org/). The whole format on one page.
- [Why DuckDB](https://duckdb.org/why_duckdb). Why a database for large questions can run inside your own program.
- [Databricks: the medallion architecture](https://docs.databricks.com/aws/en/lakehouse/medallion). Bronze, silver and gold, with an example of each.
