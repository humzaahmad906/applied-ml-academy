# 1.36 An API That Grows

The service works, and now people depend on it. You can edit your own code in a minute, but you cannot edit the phone app of someone who has not updated since spring.

This lesson is about changing a service without breaking old clients, and about what growth brings: files, long lists and slow work.

By the end you will be able to:

- say which changes break a client, and in which direction
- run two versions of an API on top of one set of rules
- write a middleware, and say when a dependency is the better place
- build pages that lose nothing when many rows share a date
- accept a file, answer at once, and do the work afterwards
- say when gRPC or GraphQL is worth the trouble

**You need:** lessons [1.29](../intermediate/29-calling-an-api.md) (pages, idempotency keys), [1.30](../intermediate/30-fastapi-and-validation.md) (models, ASGI) and [1.31](../intermediate/31-protecting-a-service.md) (dependencies). **Time:** about 3 hours with the lab.

The code is [`code/growing_api.py`](../code/growing_api.py). It keeps the purchases in memory and leaves out the keys from lesson 1.31. Facts about tools were checked on 23 December 2026.

## 1. A small change breaks a phone

So far an amount is a text such as `"12.50"`. Everybody assumed euros. Now a user comes home from a trip with dollars, so the amount gets a currency.

The answer had `"amount": "12.50"`. Now it has `"amount": {"value": "12.50", "currency": "EUR"}`.

All our tests pass, because we changed them too. But the app on the phone runs `Decimal(item["amount"])`. It gets a dict and stops.

So first we need to know which changes do harm.

## 2. Which changes break a client?

Look at the two directions apart. The old client sends what it always sent, and breaks if the new server refuses it. It reads what it always read, and breaks if something it needs is gone or has another form.

| Change | In a request | In a response |
|---|---|---|
| add an optional field | safe | safe, if clients ignore unknown fields |
| add a required field | **breaks** | safe |
| remove a field | **breaks**, because we refuse unknown fields | **breaks** |
| change a type | **breaks** | **breaks** |
| optional becomes required | **breaks** | safe |
| required becomes optional | safe | **breaks** |

**A server may ask for less and promise more. It may not ask for more or promise less.**

The first row has a condition. Our server refuses unknown fields, because a misspelled `ammount` should not vanish. A *client* should ignore them, or every addition breaks it. Pydantic does so by default.

The rule fits in a few lines. A shape maps each field name to its type and to whether it must be there:

```python
def response_breaks(old, new):
    problems = []
    for name, (kind, always) in old.items():
        if name not in new:
            problems.append(f"{name}: gone")
        elif kind != new[name][0]:
            problems.append(f"{name}: was {kind}, now {new[name][0]}")
        elif always and not new[name][1]:
            problems.append(f"{name}: may be missing")
    return problems
```

It walks through the *old* fields, because only those can be missed. Its partner `request_breaks` walks through the *new* ones, because only those can be demanded, and then looks for old ones that are no longer accepted. At work, [oasdiff](https://github.com/oasdiff/oasdiff) does this with two copies of `/openapi.json`, for example on each pull request.

**What no tool sees.** The shape can stay the same while the meaning changes: the amount is suddenly without tax, or 50 items per page become 20. Google's [rules for its own APIs](https://google.aip.dev/180) call a changed default a breaking change. Ask of every change: would an old client still reach the same conclusion?

## 3. Two versions, one set of rules

First try to avoid a new version. We could keep `amount` and add a field `currency` beside it. By the table that is safe. By meaning it is not: the old app would add dollars to euros. So we need two versions.

```python
v1 = APIRouter(prefix="/v1", deprecated=True)
v2 = APIRouter(prefix="/v2")
...
app.include_router(v1)
app.include_router(v2)
```

An `APIRouter` is a group of routes with a common start. `deprecated=True` marks them on the `/docs` page.

Do not copy the service. Each repair must then be made twice, and one day it is made once. Keep **one core**, and let each version only translate:

```python
@v1.get("/entries")
def list_entries(limit: Annotated[int, Query(ge=1, le=100)] = 50) -> list[EntryOutV1]:
    euros = [p for p in store.purchases() if p.currency == "EUR"]
    return [EntryOutV1.of(p) for p in euros[:limit]]
```

In the store, every purchase has a currency. A `POST` to version 1 stores `"EUR"`, because that is what the old promise always meant.

**What should version 1 do with a purchase in dollars?** There are three choices, and none is free:

1. Show `"6.50"` like the others. The old app then adds dollars to euros. Its totals are wrong.
2. Convert it. Then the service needs exchange rates, and shows an amount that nobody paid.
3. Leave it out. The old app shows less than there is, but every number it shows is true.

We take the third and write it in the documentation. A new version hides new *shapes* from old clients. It cannot hide new *facts*.

The version can stand in the path or in a header. In the path it is easy to see and to try. [Stripe](https://docs.stripe.com/api/versioning) uses a header with dates as versions. For a small service, take the path.

### Ending a version

1. **Announce it in the answers.** The header [`Deprecation`](https://www.rfc-editor.org/rfc/rfc9745.html) gives the date from which the version is outdated, in seconds since 1970. [`Sunset`](https://www.rfc-editor.org/rfc/rfc8594.html) says when it is expected to stop, as ordinary text.
2. **Count who still calls it.** Log the owner of the key for each call to `/v1`, and write to those people. A header reaches only programs.
3. **Switch it off for an hour first**, on an announced day. Whoever complains had missed the warnings.
4. **Remove it**, and answer 410 ("gone") for a while.

## 4. Middleware: around every request

The two headers belong on every answer of version 1, also on the 404 for a wrong path. No route can do that.

A **middleware** wraps the whole application. It sees each request on its way in and each answer on its way out. You can build one from nothing. In lesson 1.30, the server calls an application with `scope`, `receive` and `send`. So a middleware is an application that holds another one:

```python
class OldVersionNotice:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/v1/"):
            await self.app(scope, receive, send)
            return

        async def send_with_notice(message):
            if message["type"] == "http.response.start":
                notice = [
                    (b"deprecation", b"@1798761600"),
                    (b"sunset", b"Thu, 01 Jul 2027 00:00:00 GMT"),
                ]
                message = {**message, "headers": [*message["headers"], *notice]}
            await send(message)

        await self.app(scope, receive, send_with_notice)
```

The inner application gets our `send` instead of the real one. When it starts its answer, the message passes through our hands, and we add two headers. The body passes untouched. (`async` and `await` are the subject of lesson [1.33](../intermediate/33-async-and-streaming.md).)

You add it with `app.add_middleware(OldVersionNotice)`. FastAPI also has a shorter form, where `call_next` runs everything inside:

```python
@app.middleware("http")
async def add_time(request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Seconds"] = f"{time.perf_counter() - start:.3f}"
    return response
```

**The last one added is the outermost.** Each new middleware wraps what is already there. Add `A`, then `B`, and a request passes `B`, `A`, the route, `A`, `B`. So add the one that must see everything, such as logging, last.

**An unexpected error passes through.** If a route raises, `call_next` raises too, and the lines after it do not run. FastAPI makes the plain 500 in a layer outside yours. So your header is missing on exactly that answer, and a log line belongs in `finally`.

**Middleware or dependency?** Use a middleware for what concerns all requests: ids, times, headers. Use a dependency for chosen routes: keys, rights, limits. A key check in a middleware must recognise protected routes by their path, and the next route somebody adds may not fit the pattern.

## 5. Models inside models

Version 2 describes money as its own model, and uses it wherever money appears:

```python
class Money(Strict):
    value: str = Field(max_length=12)
    currency: Literal["EUR", "GBP", "USD"]

class ReceiptLine(Strict):
    category: Category
    amount: Money
    note: Note = ""

class ReceiptIn(Strict):
    day: date
    lines: list[ReceiptLine] = Field(min_length=1, max_length=50)
    total: Money
```

`Strict` is our own base model. It sets `extra="forbid"`, as in lesson 1.30. `Literal` allows only the listed texts. `Category` and `Note` carry the limits from lesson 1.30. `Money` also has the validator for amounts and a property `cents`, both left out here.

If the amount in the second line is `"-2.30"`, the 422 says where, as a path:

```text
["body", "lines", 1, "amount", "value"]
```

Positions count from 0. A form can mark exactly that box.

A rule about several fields goes into a validator for the whole model. It runs when the parts are already correct:

```python
@model_validator(mode="after")
def lines_add_up(self):
    found = sum(line.amount.cents for line in self.lines)
    if found != self.total.cents:
        raise ValueError(f"the lines add up to {format_cents(found)}, not {self.total.value}")
    return self
```

Lines of 4.20 and 2.30 make 420 + 230 = 650 cents. A total of `"6.60"` is refused, and nothing is stored. (The script first checks that all amounts have the same currency. Otherwise this sum would add dollars to euros.)

**Two traps.** `extra="forbid"` is not passed down: a strict model with a loose one inside accepts unknown fields in the inner one. That is why all three inherit from `Strict`. And give every list a `max_length`, or one request can carry a million lines.

## 6. Pages, from the server's side

In lesson 1.29 you *read* pages with a cursor. Now we make them. `/v1/entries` returns a bare list, and turning a list into an object with a cursor breaks clients. So **give every list pages from the first day**.

Users want the newest purchase first. The first idea is to use the last day as the cursor. Take our eight purchases, numbered as they were stored:

| Number | 8 | 7 | 6 | 5 | 4 | 3 | 2 | 1 |
|---|---|---|---|---|---|---|---|---|
| Day in March | 20 | 14 | 9 | 8 | 5 | 2 | 2 | 1 |

With pages of 3, page one is 8, 7, 6 and page two is 5, 4, 3. It ends on day 2. Page three asks for days *before* the 2nd and gets only number 1. **Number 2 is lost**, because it shares its day with number 3. With "on or before the 2nd", number 3 comes twice instead.

The position must be unique, so add the number: page two ends at `(2 March, 3)`. Python compares tuples from left to right, so the number counts only if the days are equal. Then `(2 March, 2)` is smaller than `(2 March, 3)`, and page three is 2 and 1.

```python
def newest_page(purchases, limit, after=None):
    ordered = sorted(purchases, key=position, reverse=True)
    rest = [p for p in ordered if after is None or position(p) < after]
    page = rest[:limit]
    return page, position(page[-1]) if len(rest) > limit else None
```

`position(p)` gives the pair of day and number. The function returns the page and the position where it ends. There is a next page only if more than `limit` are left, otherwise the position is `None`.

With a database there is a second reason against offsets. To skip rows, it must first read them. Reading 50,000 rows in pages of 100 with offsets touches $100 \times (1 + 2 + \dots + 500) = 12{,}525{,}000$ rows. With a cursor and a fitting index it is about 50,000. Lesson [3.25](../../03-data-engineering/intermediate/25-b-tree-indexes.md) shows such an index.

**The cursor is not a secret.** In lesson 1.29 you treated it as a sealed ticket. That is a rule for polite clients, not a lock. We write the position as JSON, then in base64url, and anyone can read or change that. So check it when it comes back, and never put a right inside, such as "may see all users". We also put the filter in, so a cursor made for `category=food` and sent with another category gets a 422 instead of a strange page.

## 7. Receiving a file

A user wants to import a year of purchases as a CSV file from the bank. JSON holds text, so the bytes of a general file must first become base64. In lesson 1.31, three bytes became four characters, so 900,000 bytes need 1,200,000 characters, all in memory at once.

The format `multipart/form-data` sends the bytes as they are. It cuts the body into parts with a line that occurs nowhere else:

```text
--x7Qm
Content-Disposition: form-data; name="file"; filename="bank.csv"
Content-Type: text/csv

2026-03-22,food,4.00
--x7Qm--
```

FastAPI reads it when you ask for an `UploadFile`:

```python
@v2.post("/imports", status_code=202)
def start_import(file: UploadFile, tasks: BackgroundTasks, response: Response) -> ImportOut:
    data = file.file.read(MAX_IMPORT_BYTES + 1)
    if len(data) > MAX_IMPORT_BYTES:
        raise HTTPException(status_code=413, detail="the file is too large")
```

We ask for one byte more than we allow. If we get it, the file is too large.

**This check comes later than it looks.** Before your function starts, the whole upload has been received. Small files wait in memory, larger ones in a temporary file. So the check protects your memory, but not the disk. That limit must stop the receiving itself: [`max_body_size`](https://fastapi.tiangolo.com/advanced/request-body-limits/) on the app or on one route (from FastAPI 0.164), or the server in front. FastAPI sets no limit by itself.

**Believe nothing about the file.** The name and the type were written by the client. A name can be `../../settings.py`, so never use it as a path. The type may say `text/csv` for anything. The test is whether you can read it as CSV. [OWASP's page on uploads](https://cheatsheetseries.owasp.org/cheatsheets/File_Upload_Cheat_Sheet.html) has the full list.

**All or nothing.** `parse_import` reads every line before anything is stored. If you stored the lines before a bad one, the user would repair the file, send it again, and have them twice.

**The same file twice.** Two equal bus tickets are two purchases, but two equal bank files are almost surely one file sent twice. So we keep the hash of each file, and give back the first job if the hash is known.

## 8. Work after the answer

A large import may take longer than a client wants to wait. So we answer 202 ("accepted") with an address where the client can ask for the state:

```python
    job, is_new = store.open_job(data)
    if is_new:
        tasks.add_task(run_import, store, job, data)
    response.headers["Location"] = f"/v2/imports/{job.number}"
    return ImportOut.of(job)
```

`BackgroundTasks` is a list of calls. FastAPI runs them after the answer has been sent, one after the other. We pass the bytes, not the file object, so it does not matter when the framework closes the file.

![The import runs after the answer, and a restart in between loses it](../images/work-after-the-answer.svg)

After the answer, you lose three things.

**Nobody receives the error.** If the task raises, that shows only in your log, and the tasks after it do not run. So the result must be *stored*:

```python
def run_import(store, job, data):
    try:
        entries, problems = parse_import(data)
        if problems:
            store.fail(job, problems)
        else:
            store.finish(job, entries)
    except Exception:
        logger.exception("import %d broke", job.number)
        store.fail(job, ["internal error"])
```

This is one of the few right places for `except Exception`. Without it, a job could say "waiting" for ever.

**A restart loses the work.** The tasks live in the memory of one process. If it ends before the task does, the import is gone, although the client was told "accepted".

**The task still uses the server.** A plain `def` task runs in the same group of threads as your routes. Many long tasks leave no thread for requests.

So choose by one question: **what happens if this work never runs?**

| Answer | Use |
|---|---|
| the client's result is wrong or missing | do it before the answer |
| a small loss, such as a missing log line or a cache that is not filled | `BackgroundTasks` |
| somebody misses it | a stored job and a separate worker |

For the last row, save the file and a row "waiting" in a database *before* you send 202. This is the outbox of lesson [1.35](35-design-before-code.md), with a file in place of a mail. Another process works on waiting rows. After a crash the row is still there. The job may then run twice, so it must be harmless to repeat. Lesson [9.16](../../09-cloud-kubernetes/intermediate/16-queues-and-functions.md) shows queues for this. Our import belongs there too. The lab keeps it in memory to stay short.

## 9. When is gRPC or GraphQL worth it?

### gRPC: many small calls between your own services

JSON repeats every field name in every message. **gRPC** describes messages and calls in a file, and creates client and server code from it:

```protobuf
message Amount {
  int32 cents = 1;
  string currency = 2;
}
```

The numbers after `=` are not values. They stand for the names on the wire. Encode only `cents` with the value 1250, by the [published rules](https://protobuf.dev/programming-guides/encoding/):

- The first byte is the field number times 8, plus a code for the type, 0 for whole numbers: $1 \times 8 + 0 = 8$, written `08`.
- The value is cut into groups of 7 bits, lowest first. $1250 = 9 \times 128 + 98$, so the groups are 98 and 9. The first gets 128 added, to say "more follows": $98 + 128 = 226$, written `E2`. The last stays 9, written `09`.

So the message is `08 E2 09`, 3 bytes. The JSON `{"cents":1250}` has 14.

You may rename a field, because the name is not sent. You may **never use a number again**, because old programs would read the new value as the old field.

You also get deadlines for each call, and [streams in both directions](https://grpc.io/docs/what-is-grpc/core-concepts/). The price: you cannot read a message with your eyes. And a web page cannot speak it directly. [gRPC-Web](https://github.com/grpc/grpc-web) normally needs a proxy in between and cannot stream from the browser to the server.

### GraphQL: many different screens on the same data

A phone wants three fields of an entry, and the website wants twenty from four kinds of things. With **GraphQL** the client sends a query that lists the fields it wants, and the answer has that shape:

```graphql
{ entries(first: 50) { day amount category { name limit } } }
```

The client's freedom becomes the server's work. For this query, a simple server fetches the 50 entries with one query, then the category of each entry with one more: $1 + 50 = 51$ queries. This is the **N+1 problem** of lesson [1.32](../intermediate/32-a-service-with-a-database.md). Collecting the 50 names and asking once makes it 2, but [you must build that in](https://graphql.org/learn/performance/). Limits are harder too, because one request may ask for eight items or for eight million. You need [limits on depth and page size](https://graphql.org/learn/security/). And an answer can contain data *and* errors.

| Your situation | Choose |
|---|---|
| outside clients, a few screens, a small team | HTTP with JSON |
| many calls between services you own, in several languages | gRPC |
| several apps whose needs change every week, and a team for the server | GraphQL |

## 10. The lab

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest pytest -v code/growing_api.py`

Read these results first:

- `test_required_means_opposite_things_in_the_two_directions`: the mirror from section 2.
- `test_a_cursor_with_only_the_day_loses_one` and `test_pages_split_a_day_without_losing_anything`: the wrong cursor and the right one, on the same eight purchases. The second tries every page size from 1 to 9, because some sizes hide the fault.

The test client waits until the background task has ended, so it cannot show "after the answer". Use a real server:

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest code/growing_api.py`, then `curl -i -F "file=@bank.csv" http://127.0.0.1:8000/v2/imports` with a small file of your own, `bank.csv`, with lines such as `2026-03-22,food,4.00`

The answer has a `location` line. Ask for that address: `curl http://127.0.0.1:8000/v2/imports/1`.

Now add `import time` at the top of the script and `time.sleep(10)` at the start of `run_import`. Restart the server and send the file again. The 202 should come at once, and the state should stay "waiting" for ten seconds. Then stop the server during the wait (press Ctrl-C twice, because the first press may let running work finish), start it again, and ask for the import.

Last, call `curl -i http://127.0.0.1:8000/v1/nothing`. If the notice is on the 404 too, you have seen what a middleware does and a route cannot.

## Exercises

**1. Judge.** Which changes break an old client? (a) A note in a request may now have 300 characters instead of 200. (b) A page has 20 items by default instead of 50. (c) An answer gets a new field `shop`. (d) The category comes back as `Food` instead of `food`.

**2. By hand.** You read our eight purchases, newest first, in pages of 4. After page one, somebody stores number 9 with the day 2 March. What are pages two and three? What if number 9 has the day 21 March?

**3. Write.** A colleague may change `EntryOutV1` by accident. Write a test that uses `response_breaks` to stop that. Where does the old shape come from?

<details>
<summary>Answers</summary>

**1.** (a) Safe: the server asks for less. (b) Breaks, although no field changed. A client that never looked for a second page now misses items. (c) Safe for clients that ignore unknown fields. (d) Breaks by meaning: a client that compares with `"food"` finds nothing.

**2.** Page one is 8, 7, 6, 5 and ends at (8 March, 5). After it come 4 (5 March), then 9, 3, 2 (all 2 March, highest number first), then 1. Page two is **4, 9, 3, 2** and page three is **1**. With the day 21 March, number 9 belongs before page one, so this reading does not see it.

**3.**

```python
def shape(model):
    return {
        name: (str(field.annotation), field.is_required())
        for name, field in model.model_fields.items()
    }

PROMISED = {
    "day": ("<class 'datetime.date'>", True),
    "category": ("<class 'str'>", True),
    "amount": ("<class 'str'>", True),
    "note": ("<class 'str'>", True),
}

def test_version_1_is_frozen():
    assert response_breaks(PROMISED, shape(EntryOutV1)) == []
```

The old shape must be fixed values. Computed from the present model, it would always fit.

</details>

## Check yourself

<details>
<summary>Why may a server add a field to an answer but not to the required part of a request?</summary>

An old client can ignore an extra field. It cannot send a field it has never heard of.
</details>

<details>
<summary>A background task raises an error. Who is told?</summary>

Only your log. The client already has its answer, so the task must store its result.
</details>

## Summary

- A server may ask for less and promise more. A changed meaning breaks a client without any changed field.
- Versions translate, the core decides. Announce the end of a version, count its users, then remove it.
- A middleware wraps all requests. A dependency guards chosen routes and hands them a value.
- Page from the first day, with a cursor on a unique position.
- Work after the answer can be lost. If somebody would miss it, store the job first.

**Next: [1.37 Changing Old Code Safely](37-changing-old-code.md).** A new version is the easy half. Behind it sits old code that nobody dares to touch, and you have to change that too.

## Further reading

- [FastAPI: Bigger applications](https://fastapi.tiangolo.com/tutorial/bigger-applications/) and [Middleware](https://fastapi.tiangolo.com/tutorial/middleware/).
- [Google AIP-180](https://google.aip.dev/180) (compatibility) and [AIP-158](https://google.aip.dev/158) (pages).
