# 3.13 Getting Data from Files and APIs

A script asks the shop's API for its orders. It ends without an error and reports sales of £37.00. The number is wrong. The API sends two orders per page, and the script read page one: order 100 with 2900 pence and order 101 with 800, together 3700. All six orders are worth 12800 pence. So 9100 pence are missing, and nothing on the screen is red.

Most mistakes in fetching data look like this. The program does not crash. It simply has less than it should.

By the end you will be able to:

- read a list of pages, and prove that you have all of it
- save every answer as it came, so that you can read it again without asking again
- refuse a file that is only half there
- turn one nested JSON order into rows of two tables
- work out how long a download will take before you start it

**You need:** JSON from [lesson 3.4](04-groups-and-ctes.md#a-list-inside-one-column-json), cleaning from [lesson 3.9](09-look-then-clean.md), and [lesson 1.29](../../01-python-software-engineering/intermediate/29-calling-an-api.md) on calling an API. **Time:** about 2 hours with the lab.

The code is in [`code/fetch_lab.py`](../code/fetch_lab.py). It talks to [`code/shop_api.py`](../code/shop_api.py), a small server that runs on your own computer, so you disturb nobody. The next lessons use both files.

## 1. Four ways data arrives

| Way | Who starts? | What you must agree on |
|---|---|---|
| A **file** that somebody puts in a folder | the sender | when it comes, its format, how you know it is whole |
| An **API**, a web address that answers programs | you | pages, limits, how you know you have everything |
| A **database** that you read | you | which tables, and at what time of day you may read them |
| An **event**, a message sent when something happens | the sender | what one message means, and what happens if it comes twice |

For all four, write down one more thing: the name of a person to ask when it goes wrong.

This lesson does the first two. Reading a busy database is in [lesson 3.22](../intermediate/22-incremental-loading-and-cdc.md), and events are in [lesson 3.37](../advanced/37-the-log.md). You can leave both for later.

## 2. Pages: count what you got

An API does not send a long list in one answer. It sends a **page** and tells you how to ask for the next one. If the list changes while you read, orders can move to another page, and you miss some or see some twice. [Lesson 1.29, section 7](../../01-python-software-engineering/intermediate/29-calling-an-api.md#7-long-lists-come-in-pages) shows how.

Our shop answers `GET /orders?page=1` like this, shortened:

```json
{"page": 1, "pages": 3, "total": 6, "orders": [...]}
```

When should the program stop? Two rules look fine and fail:

- **Stop after page one.** Nobody plans this. It happens because one page was enough in the first test.
- **Stop when a page has fewer orders than you asked for.** This sounds clever: a short page must be the last one. But a server may have a limit of its own. Say there are 230 orders, you ask for 100 per page, and the server never sends more than 50. Page one has 50 orders. That is fewer than 100, so the script stops, with 50 of 230.

A better rule has two parts. Go on until the last page that the API names. Then **compare**: the number of orders you have must equal `total`. If it does not, stop with an error.

```python
if not len(ids) == len(set(ids)) == answer["total"]:
    raise Incomplete(...)
```

`ids` holds all order numbers we received. Why also count `set(ids)`, the different ones? Suppose one order came twice and another one is missing. Then the count is still 6, but only 5 are different.

Some APIs give no total. Then look for another witness, such as a count on a report page, or write down that you could not check.

## 3. Save the answer before you read it

The obvious program fetches a page, takes out the fields it needs, and forgets the rest. Two weeks later you find a bug in the part that takes out the fields. Now you must ask for everything again, and by then the shop may have changed or deleted some orders.

So save each answer first, exactly as it came, and read it afterwards. We call these files **raw**. Give each day its own folder:

```text
raw/orders/2026-01-07/page-0001.json
raw/orders/2026-01-07/manifest.json
```

The **manifest** is a small file that says what should be in the folder: the number of pages, the number of orders, and one **checksum** per file. A checksum is a short fingerprint of the bytes. `hashlib.sha256(data).hexdigest()` gives 64 characters. Change one byte of the file, and the fingerprint is different.

Here is the heart of `fetch_orders`:

```python
while page <= pages:
    query = {"page": page} | ({"day": day} if day else {})
    body = get_bytes(f"{base_url}/orders?{urlencode(query)}")
    path = folder / f"page-{page:04d}.json"
    write_safely(path, body)                         # first save, then read
    files[path.name] = checksum(path)
    answer = json.loads(body)
    ids += [order["order_id"] for order in answer["orders"]]
    pages = answer["pages"]
    page += 1
```

Two small things: `|` joins two dicts, and `{page:04d}` writes 1 as `0001`.

After the loop comes the comparison from section 2. Only if it holds does the program write the manifest. That makes the manifest a promise: **if it is there, everything else is there too.** `is_complete(folder)` checks this promise. The manifest must exist, and the pages in the folder must be exactly the ones it names, with the same checksums.

Nobody edits raw files. If a price in one is wrong, correct it in the code that reads the file. The raw file is your proof of what the sender said. If you fetch the same day again, `fetch_orders` replaces the whole folder. If you want to keep both answers, give the second one a folder of its own.

## 4. A file that is half there

At 06:00 the bank starts to copy a large file into your folder. At 06:01 your program opens it. The file has a name, it can be read, and it ends in the middle. Your program loads what it finds.

Two habits help, and they work together.

**Write under another name, then rename.** The sender writes to `orders.csv.part`. When the last byte is on the disk, it renames the file to `orders.csv`:

```python
with unfinished.open("wb") as f:
    f.write(data)
    f.flush()
    os.fsync(f.fileno())                 # wait until the disk has it
os.replace(unfinished, path)
```

Inside one disk, a rename happens at once or not at all. So a file with the final name is always whole. If the program stops early, only a `.part` file is left, and readers ignore it. We write our own raw pages in the same way, with `write_safely`.

**Send a manifest.** You cannot force a sender to rename. But you can ask for a small second file that says how many rows there are, and the checksum. Then you can check for yourself. By hand: the manifest says 6 rows, and the file has 4. Do you load the 4 and fetch the rest later? No. A report with 4 of 6 orders looks as normal as one with 6. **You wait**, and load nothing.

`read_drop(path, manifest)` does this. It gives you the rows, or it raises `Incomplete`. It checks the number of rows first, because "6 promised, 4 here" is a message that people understand. Then it checks the bytes. A file can have the right number of rows and still be cut in the middle of the last one.

## 5. CSV is not one format

CSV looks so simple that people read it like this:

```python
fields = line.split(",")          # wrong
```

Take the line `102,"Rose, red",1`. It has three fields: an order number, a product and a quantity. `split` gives four pieces, because it also cuts inside the quotes. A field in quotes may even contain a line break. Then one row takes two lines of the file, and counting lines gives the wrong number of rows.

Use the `csv` module of Python, or `read_csv` of pandas. Both know the rules for quotes. But they cannot know three choices of the sender:

| Choice | What you may find | What happens if you guess wrong |
|---|---|---|
| separator | comma, semicolon or tab | the whole row lands in one field |
| encoding, how letters become bytes | UTF-8, or an older one such as Windows-1252 | `é` becomes `Ã©`, or an error |
| header | names in the first line, or none | the first order becomes the column names |

Is there no official rule? [RFC 4180](https://www.rfc-editor.org/rfc/rfc4180) describes the common form: commas, fields in double quotes if they contain a comma or a line break, and a quote inside such a field written twice. But it also says that it does not specify an Internet standard of any kind (read on 24 December 2026). So agree on these three choices with the sender, and write them down.

## 6. One JSON order becomes two tables

An order from the API is **nested**: it has a list of items inside it. A table has no room for a list in a row. So we take it apart, as in [lesson 3.7](07-schema-design.md). Order 100:

```json
{"order_id": 100, "ordered_on": "2026-01-05", "status": "paid",
 "customer": {"customer_id": 1, "city": "London"},
 "items": [
   {"line_no": 1, "product": "Fern", "qty": 2, "unit_price_pence": 1200},
   {"line_no": 2, "product": "Pot",  "qty": 1, "unit_price_pence": 500}]}
```

By hand, it becomes one row in `orders`:

| order_id | ordered_on | status | customer_id | city |
|---|---|---|---|---|
| 100 | 2026-01-05 | paid | 1 | London |

and two rows in `order_items`:

| order_id | line_no | product | qty | unit_price_pence |
|---|---|---|---|---|
| 100 | 1 | Fern | 2 | 1200 |
| 100 | 2 | Pot | 1 | 500 |

Each item row carries the `order_id`. Without it, nobody could say which order the pot belongs to. Check the money: $2 \times 1200 + 1 \times 500 = 2900$, the value of order 100.

`split_order(document)` returns these: one order row and a list of item rows.

### Missing is not the same as null

Order 105 was bought by a guest. The API says `"customer": null`. That means: we know that there is no customer account. Now suppose that the key `customer` is not there at all. That means: they did not say. Perhaps somebody renamed the field yesterday.

`document.get("customer")` gives `None` in both cases, so the difference is lost. If the field is important, ask first:

```python
if "customer" not in document:
    raise ValueError(f"order {document.get('order_id')} does not say who bought it")
customer = document["customer"] or {}            # null: a guest
```

Without this check, a renamed field would turn every customer into a guest, and no error would appear.

Decide this for each field. For the customer, `null` is fine and a missing key is an error. For the city we accept both, because we show "unknown" in either case. That is what `customer.get("city")` does. For the price we accept neither.

## 7. How many calls?

Many APIs have a **rate limit**, a number of calls that you may make per minute. Say it is 60, and you want 5,000 orders.

- **One call per order:** $5000 / 60 = 83.3$ minutes, which is 83 minutes and 20 seconds.
- **A list with 100 orders per page:** $5000 / 100 = 50$ calls. That is less than a minute.

Do this sum before you write the loop. In a test with ten orders, both ways feel fast.

The next saving is to ask only for what is new. Our API takes a day: `/orders?page=1&day=2026-01-07`. Ask each morning for yesterday, and the download stays small however old the shop gets. But an order that arrives late, or changes later, is missed. [Lesson 3.22](../intermediate/22-incremental-loading-and-cdc.md) deals with that.

## 8. Keys and private fields

Most APIs want a **key**, a secret text that shows who you are. The key never goes into the code, because code is copied, shared and stored in git for years. Read it from the environment, as in [lesson 1.23](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md#4-secrets):

```python
key = os.environ["SHOP_API_KEY"]       # stops at once if it is not set
```

Our small server needs no key, because only your own computer can reach it. Do not put a key into a web address: it ends up in every log line that shows the address.

Also leave out fields that you do not need. Our API sends the customer's number and city, but no name and no email address. A name that you never copied cannot leak from your copy.

## 9. What people use at work

- **`httpx` or `requests`** make the call. Our lab uses `urllib` from the standard library, so that you need to install nothing. It has a time limit, but it does not try again. Against a real API, use `get_with_retry` from lesson 1.29.
- **Ready-made connectors.** For well-known sources, somebody has already written the pages, the limits and the retries. dlt is a Python library for this, and there are paid services too. Lesson 3.22 shows how dlt is used.

A connector does not remove your work. You still have to compare counts, keep the raw answers and know whom to call.

## 10. The lab

> Run it yourself: `python code/fetch_lab.py data` (from the folder `03-data-engineering/`)

The script starts the server, runs four tests, and stops the server. It keeps the files in the folder `data/`, so that you can open them. Without the word `data`, it uses a temporary folder. The data is the small shop, with two orders per page. Before you run it, write down what you expect in part 1.

1. **Three ways to stop.** Compare the number of orders and the pence with section 2. The first two rules end without an error. Only the third one can notice that something is missing.
2. **One day, and a day without orders.** 8 January has no orders. Its folder has a page with an empty list and a manifest that says 0, so "nobody bought" is written down. If a folder is missing, we know nothing about that day. This is the difference between zero and unknown from [lesson 3.11](11-dates-and-time-series.md#8-zero-or-unknown).
3. **One byte changes.** The script changes one price in a raw page and asks `is_complete` again. If it still said yes, the checksums would be useless.
4. **A file is cut** in three ways. Read the message for each. Which one would you miss if you only counted rows?

Then open `data/raw/orders/all/page-0001.json` and turn both orders into rows by hand.

You can also look at the API in a browser. This command prints an address, and Ctrl+C stops the server:

> Run it yourself: `python code/shop_api.py`

Try `page=3`, `page=4` and `page=0`. An empty page and an error are different answers. Add `--port 8103` for a fixed address.

## 11. Where it breaks

- **New orders arrive while you read.** The orders move between pages. So ask for a day that is over, not for "now". The comparison with `total` catches many of these cases, but not an order whose status changes while you read.
- **The answer is 200, and the text inside says "error".** Status 200 only means that the server answered. `fetch_orders` therefore checks that the answer has `orders`, `pages` and `total`.
- **A field changes its type.** Yesterday the price was `1200`, today it is `"12.00"`. Raw files survive this, because we store them before we read them. The code that reads them should stop.
- **The sender's day is not your day.** An order at 23:30 in London in July is 22:30 in UTC, and an order at 00:30 is on the day before. Ask which clock the API means ([lesson 3.11](11-dates-and-time-series.md)).
- **The total is wrong too.** If the API counts wrongly, your check passes. Once in a while, compare with another source, such as the money in the bank.

## Exercises

**1. By hand.** There are 230 orders and 50 per page. How many calls do you need, and how many orders are on the last page? (Answer: 5 calls. Four full pages have 200 orders, so the last one has 30.)

**2. Take it apart.** Turn order 102 into rows: Ben (customer 2, Leeds), 7 January, paid, one rose at 1500 and two pots at 500. (Answer: one order row, 102, 2026-01-07, paid, 2, Leeds. Two item rows: 102, 1, Rose, 1, 1500 and 102, 2, Pot, 2, 500. Together 2500 pence.)

**3. One too many.** The manifest says 6 rows, and the file has 7. Do you load it? (Answer: no. Too many is as wrong as too few. An order may be in it twice, or the manifest belongs to another file. Ask the sender.)

**4. A real source.** The UK government publishes its bank holidays at <https://www.gov.uk/bank-holidays.json>, and you need no key. Open it and look at its shape. Save it with `write_safely`, and make one row for each division and date. Why is `date` alone not a key? (Answer: the file has three divisions, `england-and-wales`, `scotland` and `northern-ireland`, and each has its own list of `events` with `title`, `date`, `notes` and `bunting` (read on 24 December 2026). New Year's Day is in all three, so its date appears three times. The key is division and date together.)

**5. Harder.** `fetch_orders` is stopped after page 2 of 3, and then started again. What is in the folder in between, and why is this safe? (Answer: two pages and no manifest, so `is_complete` says no, and nobody loads them. The second run starts again from page 1, writes the pages under the same names, and adds the manifest last.)

## Check yourself

<details>
<summary>Your script read all pages without an error. What do you check before you use the data?</summary>

That the number of different orders equals the total that the API states.
</details>

<details>
<summary>Why is the manifest written last?</summary>

Because its presence says that everything else is there. If it came first, a program that stops halfway would leave a promise that is not true.
</details>

<details>
<summary>Why keep the raw answer if you have already loaded the rows?</summary>

If your code has a bug, you can repair it and read the same answers again. The source may have changed since then.
</details>

<details>
<summary>What is the difference between a missing key and null?</summary>

With `null`, the sender says that there is nothing. With a missing key, the sender says nothing at all, and perhaps the field has a new name. `get` returns `None` for both.
</details>

<details>
<summary>Why is <code>line.split(",")</code> wrong for CSV?</summary>

A comma can be inside a field in quotes, and so can a line break. Only a real CSV reader knows the difference.
</details>

## Summary

- A download can end without an error and still be incomplete. Compare what you have with the total that the source states.
- Save each answer as it came, then read it. Nobody edits raw files.
- Write under another name and rename at the end. Write the manifest last.
- If the numbers do not match, load nothing. More rows are as wrong as fewer.
- One nested order becomes one order row and several item rows, and each item carries the order's key.

**Next: [3.14 Where Data Lives: Files, Databases, Warehouses and Lakes](14-where-data-lives.md).** The raw answers are safe in a folder. Next we ask which data belongs in files, which in a database, and which in a warehouse.

## Further reading

- [RFC 4180](https://www.rfc-editor.org/rfc/rfc4180). The common form of CSV, on a few pages.
- [Python: the `csv` module](https://docs.python.org/3/library/csv.html). See the options for separators and quotes.
- [Python: `os.replace`](https://docs.python.org/3/library/os.html#os.replace). What the rename promises.
