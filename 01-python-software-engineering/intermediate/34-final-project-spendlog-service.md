# 1.34 Project 4: Spendlog, the Service

Spendlog runs on your laptop, and so does its file. Now two people want to add purchases, one of them from a phone script with a bad connection. In this project you put the package from [lesson 1.24](24-project-spendlog-package.md) behind a web API. You make three promises: no write is lost, no write is stored twice, not even after a restart, and strangers cannot write.

By the end you will be able to:

- put a web service around a package without touching its rules
- share one file between many requests, and say where that stops working
- make a write safe to repeat
- swap the file for a database without touching a route
- hand over a service with tests, checks, and an honest list of its limits

**You need:** lesson [1.24](24-project-spendlog-package.md) and lessons [1.28](28-how-a-request-travels.md) to [1.33](33-async-and-streaming.md). **Time:** three to four days.

The finished service is in [`code/project_service/`](../code/project_service/).

## 1. The task

| Route | What it does | Key needed? |
|---|---|---|
| `GET /health` | says that the process answers | no |
| `GET /entries` | lists entries, with a filter and in pages | no |
| `POST /entries` | adds one entry | yes |
| `GET /totals` | totals, and for one month also the limits | no |
| `GET /export` | streams the whole file as CSV | no |

The command `spendlog spending.csv` must still work as before. The service gets three new modules beside `core.py`, `settings.py` and `cli.py`:

- `store.py` owns the file. It knows nothing about the web.
- `service.py` holds the routes. It never opens the file itself.
- `client.py` calls the service from another program.

In the last pull request a fourth one, `db_store.py`, takes the place of `store.py`.

In the picture, an arrow means that the upper module uses the lower one. No arrow points upwards: the rules in `core.py` do not know that a web service exists. (Two arrows are left out: `client.py` and `db_store.py` also use `core.py`.)

![The modules of spendlog: the service uses the rules, the settings and a store, and only a store leads to the data](../images/spendlog-modules.svg)

Follow the arrows from `service.py`: it reaches the data only through a store, so no route changes when the file becomes a database.

Reading needs no key because the service listens only on `127.0.0.1`, your own machine. What people spend is private, so before anyone else can reach it, extension 1 is not optional.

## 2. The pass mark, fixed now

Seventeen acceptance tests, in words. Start each one from the eight lines in `spending.csv`.

| # | Do this | Right behaviour |
|---|---|---|
| 1 | Clone, `uv sync --locked`, `uv run pytest`, open a pull request | All succeed, and all checks on GitHub are green |
| 2 | Run the command on the file | The same text as in lesson 1.24 |
| 3 | `GET /health` | 200 |
| 4 | `GET /totals?month=2026-03`, food limit 40.00 | All 130.00, food over by 5.00 |
| 5 | `GET /entries?category=food&limit=2`, then follow the cursor | Two entries, then two more, then no cursor |
| 6 | `GET /entries?limit=0` | 422 |
| 7 | `POST` without a key, then with a wrong one | 401 both times, the same text, file unchanged |
| 8 | `POST` a good entry with the key | 201, and one clean line more in the file |
| 9 | `POST` the amount `-500`, then the day `0`, then the day `2026-02-30` | 422 each time, file unchanged |
| 10 | The same `POST` twice with one `Idempotency-Key`, then another entry with that key | One line stored, then 422 |
| 11 | `GET /export` | The same bytes as the file |
| 12 | Put a bad line in the file, then start | The service refuses to start and names the line |
| 13 | A client whose first two replies get lost | One entry stored |
| 14 | 20 writes at the same moment | 20 entries, none lost, none twice |
| 15 | Search the history and the logs | No key and no note anywhere |
| 16 | With the database: `POST` with a key, stop the service, start it, the same `POST` again | One entry stored |
| 17 | With the database and `--workers 2`: 20 writes at the same moment | 20 entries, none lost, none twice |

## 3. Six pull requests

Each one has its own tests and leaves `main` working.

### Pull request 1: the reading routes

Start with `create_app(settings)` and the `GET` routes. The file must exist and be readable before the first request, so the lifespan function reads all of it once. A broken line then stops the start, while you are looking at the terminal.

**Pages.** The cursor is a position in the file, counted *before* filtering. In our eight lines, food is at positions 1, 3, 5 and 8. With a limit of 2:

| Request | Positions looked at | Returned | Next cursor |
|---|---|---|---|
| `after=0` | 1 to 5 | 1 and 3 | 3, because 5 showed that there is more |
| `after=3` | 4 to 8 | 5 and 8 | none |

In [lesson 1.29](29-calling-an-api.md), deleting an item between two pages made a client miss one. That cannot happen here, because entries are only added at the end and a position never changes. If you add a delete route one day, each entry needs an id of its own.

**The export.** The file may be large, so we stream it in pieces, as in lesson 1.33. But someone may add an entry while a slow client is still downloading. If we held the lock for the whole download, one slow client would block all writers. So we hold it only for a moment, to note how long the file is:

```python
with self._lock:
    size = self.path.stat().st_size
return self._pieces(size)
```

Then we send exactly that many bytes. Since the file only grows at the end, those bytes never change.

### Pull request 2: the writing route

FastAPI runs our `def` routes in threads, so two requests can be inside `add` at once. We already avoid the worst mistake, which is to read the whole file, add a line in memory and write everything back. If two threads do that, both read 8 lines, both write 9, and one entry is gone. We only append.

Appending is still not enough, because we *check* before we write. Here are two threads, A and B, that carry the same request with the same key `k1`. The client sent it twice, because the first answer was late:

| Moment | Thread A | Thread B | Lines in the file |
|---|---|---|---|
| 1 | Has `k1` been seen? No | | 8 |
| 2 | | Has `k1` been seen? No | 8 |
| 3 | appends | | 9 |
| 4 | | appends | 10 |
| 5 | remembers `k1` | remembers `k1` | 10 |

The purchase is stored twice. The check and the write must be one step that nobody can enter halfway. A **lock** gives us that:

```python
with self._lock:
    if key is not None and key in self._done:
        if self._done[key] != entry:
            raise KeyReused
        return
    append_entry(self.path, entry)
    if key is not None:
        self._done[key] = entry
```

Now B waits at the first line until A has finished, finds `k1`, and writes nothing. The route returns the same answer both times.

If the key comes back with a *different* entry, the client has a bug. We answer 422, as the [draft standard for this header](https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/) asks (checked on 23 December 2026).

`append_entry` also checks before it writes: if you typed the last line by hand without pressing Enter, it adds a line end first. Reading takes the lock too, so nobody sees half a line.

**One process only.** The lock and the dict `_done` live in the memory of one process. Start two, and each has its own. The table above then happens again, between processes. So we start with `--workers 1`. Write it out, because uvicorn otherwise reads the number from the variable `WEB_CONCURRENCY` if it is set. Pull request 6 removes this limit.

The memory is also gone after a restart. If the service stores an entry and restarts before the client has its answer, the repeated request is stored again. The README should say so. A database can store the entry and the key in one step that happens completely or not at all. That is pull request 6.

**The body.** `EntryIn` is the model from [lesson 1.30](30-fastapi-and-validation.md) with exercise 3 solved. Without that, Pydantic would read the day `0` as 1 January 1970 and we would store it.

### Pull request 3: settings and logs

`ServiceSettings` adds two values that have no default: the path of the data file and the hash of the key. A missing one stops the start. If a missing hash meant "no key needed", a typing mistake in a variable name would open the service.

Each request writes one line with an id, the method, the path, the status and the time. The id goes back to the client in the header `X-Request-ID`. We do not log keys, bodies or notes. There is one more leak: uvicorn's own access log shows the full address, with everything after the `?`. So we start with `--no-access-log` and use our own line, which has only the path.

**What does the health check prove?** That the process runs and can answer. It does not read the file, so it says "ok" even if the disk is full or someone broke a line by hand. Many systems restart a program whose health check fails, and a restart does not repair a broken file. To learn whether the data can be read, ask `GET /totals`.

### Pull request 4: a client that tries again

`client.py` uses the growing waits from lesson 1.29. The detail that matters is *where* the key is made:

```python
headers = {"Idempotency-Key": str(uuid.uuid4())}
send(client, "POST", "/entries", json=body, headers=headers, sleep=sleep)
```

The key is made once, and `send` repeats the same request with the same key. If you make the key inside the loop, every try looks like a new purchase, and no error will tell you.

In `test_client.py`, a pretend network passes each request to the real app and then throws the first replies away. The service has stored the entry, and the client does not know it. A test that loses the *request* would not cover this case.

### Pull request 5: the checks

The workflow is the one from lesson 1.24. The tests need no server, because `TestClient` calls the app directly. It is built on `httpx`, and [Starlette now prefers its successor `httpx2`](https://starlette.dev/testclient/) and calls plain `httpx` deprecated (checked on 23 December 2026).

Then try your gate, as in 1.24: remove the line `with self._lock:` from `add` on a branch. Do the tests notice?

<details>
<summary>Think first, then read</summary>

Maybe not every time. Threads collide only if they are switched at the wrong moment. A green test with 20 threads is weak evidence that a lock is right. A red one is strong evidence that it is wrong. So the lock needs an argument, such as the table above, and not only a test.
</details>

### Pull request 6: the store moves into a database

Why only now? The package already had a file, and the command reads it. So we first made the service work with what there was. Now we change one thing, and the tests tell us whether a route noticed. At work it often goes the same way.

**The same four methods.** `db_store.py` has a class `DbStore` with `open`, `snapshot`, `add` and `export`, and it raises the same `KeyReused`. Inside is what [lesson 1.32](32-a-service-with-a-database.md) taught: a connection for each call, `BEGIN IMMEDIATE` before the check, the entry and its key in one transaction, and `user_version` for the tables. There is no lock and no dict.

**One setting chooses.** `SPENDLOG_STORE` is `file`, the default, or `sqlite`. `SPENDLOG_DATA_FILE` then names the database. In `service.py`, only the import and the line that makes the store change.

**The same tests, twice.** Give the fixture `settings` two parameters, and every test of a route runs once for each store. Until now some of these tests read the CSV file. Let them ask `GET /export` instead, which works for both. If a test of a route must know which store it has, the border between the modules is in the wrong place.

**Move the data.** Stop the service first, so that nobody writes during the move:

> Run it yourself: `uv run python -m spendlog.db_store data/spending.csv data/spendlog.db`

It shows the rows and cents of both sides, and ends with 1 if they differ in any day or category. For our file, both sides must say 8 and 13000. Keep the CSV file. It is your way back.

**The export must give the same bytes.** Write it with the `csv` module and `lineterminator="\n"`, because the module otherwise ends each line with two characters. Lines that you typed by hand may change their form: `3` becomes `3.00`. `DbStore` notes the highest id at the start, where the file store notes the length. It then opens a new connection for each piece, because the server may ask for the next piece from another thread.

Now start with `--workers 2` and do tests 16 and 17.

**A question to end with.** Which of your tests would still be green if `add` wrote the entry and the key in two transactions?

<details>
<summary>Think first, then read</summary>

All of them, except one that stops between the two writes. So write that one. In the finished service, the test puts a trigger on the table `request_key`, a rule in the database that refuses every new row. Then it checks that the entry is not there either.
</details>

## 4. Run it and hand it in

> Run it yourself: `uv run pytest`, then start the service as the README says, and in a second terminal `SPENDLOG_KEY=<your key> uv run python tools/parallel_writes.py`

Use a copy of your data file, because the script adds 20 entries. All 20 stored, none lost and none twice is a pass. Some lost: look for a place that writes without the lock. Some twice: look at where the client makes its key. A 401: you may have given it the hash instead of the key.

### The report

Fill it in from a fresh clone.

| Test | Pass or fail | Evidence (command, test name or link) |
|---|---|---|
| 1. Fresh clone, green checks | | |
| 2. Command unchanged | | |
| 3 to 6. Reading | | |
| 7 to 9. Writing | | |
| 10. Idempotency key | | |
| 11. Export | | |
| 12. Broken file | | |
| 13. Lost replies | | |
| 14. Parallel writes | | |
| 15. No secrets | | |
| 16 and 17. Restart and two processes | | |
| Known limits, in your own words | | |

### Grading guide

| Part | Points | Full points when |
|---|---|---|
| Acceptance tests | 51 | 3 points for each of the 17, with evidence |
| Boundaries | 15 | `core.py` imports nothing from the web, and `service.py` never opens the file |
| Tests | 15 | Each refusal has a test that also checks that the file is unchanged |
| History | 10 | Six pull requests, each with a reason in the description |
| Honesty | 9 | The README names what each store loses at a restart, which one needs a single process, and who can read |

A loss in test 14 or a key in the history fails the project, whatever the sum says.

## 5. What breaks first with ten times more users?

Take example numbers: 20 people, each adding 5 entries and asking for totals 10 times a day.

After a year the file has $20 \times 5 \times 365 = 36{,}500$ lines. Every request for totals reads all of them. With $20 \times 10 = 200$ requests a day, that is

$$
200 \times 36{,}500 = 7{,}300{,}000 \text{ lines read per day}
$$

Now 200 people, for a year:

$$
2{,}000 \times 365{,}000 = 730{,}000{,}000 \text{ lines read per day}
$$

Ten times more people make **a hundred times** more work, because there are ten times more requests and each one reads a file that is ten times longer. Expect trouble in this order:

1. **Trust.** It breaks before any machine does. There is one key, so you cannot say who added an entry, and you cannot take the key from one person without taking it from all. Everybody sees everybody's spending. Each person needs a key and a view of their own. Then look for a request key together with its person, or two people could share one by accident.
2. **Reading.** Each request reads the whole file, as shown above.
3. **The lock.** While one request reads, all others wait. The longer the file, the longer the queue.
4. **One process.** A second one would help with the queue, but our lock and our keys do not work across two.
5. **One disk.** If it dies, everything is gone. This is true today as well.

Pull request 6 repairs numbers 3 and 4. Number 2 is still open: `snapshot` loads every row, from a file or from a table. Lesson [1.38](../advanced/38-making-a-slow-service-fast.md) measures that and repairs it.

## 6. Extensions

They get harder. The first two have full answers.

**1. A key for reading.** Only people with a key may read. `/health` stays open. *Hint:* you can attach a dependency to each route, or to a group of routes. Which is safer when someone adds a route next year?

<details>
<summary>Worked answer</summary>

Attach it to a group. Then a new route is closed unless someone opens it on purpose:

```python
private = APIRouter(dependencies=[Depends(require_key)])

@private.get("/totals")
def show_totals(...): ...

app.include_router(private)
```

Import `APIRouter` from `fastapi`, move the four routes onto `private`, and leave `/health` on `app`. Call `include_router` after the routes are defined.

In the tests, give `TestClient` the key for all requests, with `headers={"X-API-Key": KEY}`. Add one test that goes through all four private routes without a key and expects 401 from each. `tools/parallel_writes.py` needs the key for reading back too.

</details>

**2. A rate limit.** Put the token bucket from [lesson 1.31](31-protecting-a-service.md) before the writing route: 5 places, 1 per second. Predict what happens to test 14 before you run it. *Hint:* follow the 20 clients second by second.

<details>
<summary>Worked answer</summary>

Copy `TokenBucket`, make one in `create_app` with its own lock, and add a dependency that raises 429 with `Retry-After`. The client must learn too: add 429 to `RETRY_STATUS`, and wait at least as long as `Retry-After` says.

Now follow test 14. At second 0, 20 requests arrive and 5 pass. The other 15 are told to come back after 1 second. They all do, together, and find one token. The client tries 4 times:

| Second | Requests | Pass | Stored so far |
|---|---|---|---|
| 0 | 20 | 5 | 5 |
| 1 | 15 | 1 | 6 |
| 2 | 14 | 1 | 7 |
| 3 | 13 | 1 | 8 |

Then 12 clients give up. The limit did its job and the clients did theirs, but the two settings do not fit together. 20 writes need at least $20 - 5 = 15$ seconds after the start, so the clients must be willing to wait that long, or the bucket must have 20 places.
</details>

**3. An id for the 500.** When a route fails with an unexpected error, the answer has no `X-Request-ID`, just when a user needs it most. Add it. *Hint:* the middleware sees the exception pass by. Return a plain 500 that contains the id and nothing about the error, and log the error with `logger.exception`.

**4. Keys do not live for ever.** The table of keys grows by one row for each write that carries a key. Decide how long a key must be remembered, and delete the older ones. *Hint:* the client gives up after four tries, so minutes are enough for it. And a phone that was switched off for a night? You need a new column, so you need a new migration.

**5. Totals in memory.** With the file store, keep the totals up to date, so that `GET /totals` does not read the file. *Hint:* update them inside the same lock as the append. What happens when someone edits the file by hand while the service runs?

## Check yourself

<details>
<summary>The health check says ok, and every request for totals gives a 500. Is the health check wrong?</summary>

No. It promises only that the process answers. The file may hold a bad line. Restarting would not repair that, so the check should not ask for it.
</details>

## Summary

- The rules did not change. The service, the command and the client all use the same `core.py`.
- A check followed by a write must be one step. A lock does that inside one process. A transaction does it for every process that uses the database.
- A lost reply looks like a failure and is not one. One key for all tries makes the repeat harmless.
- Look for work that grows with users *and* with data.

**Next: [1.35 Design Before Code: Where the Lines Go](../advanced/35-design-before-code.md).** You can now build, test, protect and run a small service, and say where it stops working. This is the end of Intermediate. You may stop here, or go on to Advanced, where the request is vague, the code is old, and other people depend on what you change.

## Further reading

- [FastAPI: bigger applications](https://fastapi.tiangolo.com/tutorial/bigger-applications/). Routers and groups of routes.
- [uvicorn: settings](https://uvicorn.dev/settings/). Workers, access log and limits.
- [threading.Lock](https://docs.python.org/3/library/threading.html#lock-objects). What the lock does and does not promise.
