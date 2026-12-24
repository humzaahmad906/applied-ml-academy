# 1.32 A Service with a Database

The service from the last lesson writes lines to a file. Suppose it also remembers idempotency keys in a dict, as the practice server of [lesson 1.29](29-calling-an-api.md) does. A phone sends "food, 3.00, tea" with a key. The service stores the line, and is restarted before it has answered.

The phone sends the same request again, with the same key, as we taught it. But the new process has an empty dict and has never seen that key. The tea is now bought twice.

In this lesson the entries and the keys move into a database, and they get there together or not at all.

By the end you will be able to:

- store a request and its key so that a crash at any point does no harm
- move data from a file into a table, and prove that nothing was lost
- use a database from many threads and several processes
- change a table that already holds data, once on every copy
- see when a page sends a hundred queries where one would do

**You need:** lessons [1.29](29-calling-an-api.md) (idempotency keys), [1.30](30-fastapi-and-validation.md) and [1.31](31-protecting-a-service.md). From course 3 you need [3.2](../../03-data-engineering/beginner/02-tables-and-first-queries.md) (tables and queries), [3.3](../../03-data-engineering/beginner/03-joins.md) (joins), [3.4](../../03-data-engineering/beginner/04-groups-and-ctes.md) (groups) and [3.6](../../03-data-engineering/beginner/06-writing-and-transactions.md) (transactions), about 8 hours together. If you write SQL with joins and groups and know what a transaction is, skip them. **Time:** about 3 hours with the lab.

The code is [`code/service_db_lab.py`](../code/service_db_lab.py). It uses SQLite, a database that lives in one file and comes with Python.

## 1. Two writes, one crash

Could we write the keys to a second file? Then a restart would not forget them. But now each request makes two writes, and the program can stop between them. Work out what is stored after the phone has sent its repeat:

| It stops after | Two writes, entry first | Two writes, key first | One transaction |
|---|---|---|---|
| nothing | the repeat stores it: once | once | once |
| the first write | the entry is there, the key is not: **stored twice** | the key is there, the entry is not: the repeat hears "done", **purchase lost** | nothing was saved, the repeat stores it: once |
| both writes | once | once | once |

The middle row decides. Neither order of the two writes is safe. In the last column there is no "between": a transaction saves both rows or neither, as [lesson 3.6](../../03-data-engineering/beginner/06-writing-and-transactions.md) showed.

The phone cannot tell whether the service stopped before the commit or after it, and it does not need to. It sends the request again, and the result is one entry.

## 2. The tables

```sql
CREATE TABLE entry (
    id       INTEGER PRIMARY KEY,
    day      TEXT NOT NULL,
    category TEXT NOT NULL CHECK (category <> ''),
    cents    INTEGER NOT NULL CHECK (cents > 0),
    note     TEXT NOT NULL DEFAULT ''
) STRICT;

CREATE TABLE request_key (
    key      TEXT NOT NULL PRIMARY KEY,
    entry_id INTEGER NOT NULL REFERENCES entry (id)
) STRICT;
```

- **Whole cents**, as everywhere in Spendlog. The database can add them up without rounding.
- **Days as text**, always in the form `2026-03-01`. The year comes first, then the month, then the day, each with a fixed number of digits. So the order of the texts is the order of the days.
- **`STRICT`** makes SQLite check the types. Without it, SQLite would accept the text `abc` in `cents`.
- **The primary key on `key`** means that one key can be stored only once, whoever writes.

Do the rules of `spendlog_core.py` move into the table? No. How to read "12.50", and which message a person gets, stay in Python. The table repeats only the two or three rules that must hold *whoever writes*: our service, next year's import, or a colleague who repairs a row by hand. How to choose them is the subject of [lesson 3.7](../../03-data-engineering/beginner/07-schema-design.md).

## 3. Move the data, and prove it

The move itself is a loop: read the CSV with `read_entries`, insert each entry, all in one transaction. If line 5 is broken, nothing is moved, and you can repair the line and start again.

How do you know that everything arrived? You compare **control totals**: numbers worked out on both sides, in two different ways. Python adds up the file, the database adds up the table. For our eight purchases:

- 8 rows and 13000 cents
- home 6400, food 4500, fun 1500, transport 600

Which faults would these numbers miss? Say a mistake drops the bus on 2 March (300 cents, transport) and stores the bus on 9 March (300 cents, transport) twice. The count is still 8, the sum is still 13000, and even transport is still 600. Only a comparison **per day** shows it. So the lab compares rows and cents for each day and category:

```python
connection.execute("BEGIN IMMEDIATE")
try:
    for entry in read_entries(path):
        insert(connection, entry)
    expected = file_totals(read_entries(path))
    if control_totals(connection) != expected:
        raise ValueError("the table and the file differ, nothing was moved")
    connection.execute("COMMIT")
except BaseException:
    roll_back(connection)
    raise
```

The comparison stands *before* the commit. A wrong move is therefore never saved. It also protects you from a common accident: if you start the import twice, the second run finds 16 rows where the file has 8, and takes its work back.

## 4. Store the entry and the key

(The version in the file has one more argument, a hook that lets the lab stop it after a step.)

```python
def add_entry(connection, entry, key=None):
    connection.execute("BEGIN IMMEDIATE")
    try:
        found = stored_under(connection, key) if key else None
        if found is None:
            entry_id = insert(connection, entry)
            if key:
                connection.execute(
                    "INSERT INTO request_key (key, entry_id) VALUES (?, ?)", (key, entry_id)
                )
        elif found != entry:
            raise KeyReused(key)
        connection.execute("COMMIT")
    except BaseException:
        roll_back(connection)
        raise
    return found is None
```

`stored_under` joins the two tables and returns the `Entry` that this key stored, or `None`. So we have the three cases of lesson 1.29: a new key, a known key with the same content, and a known key with other content, which the service answers with 422.

**Why `BEGIN IMMEDIATE`?** A plain `BEGIN` takes the right to write only at the first `INSERT`. Two requests with the same key could then both look and both find nothing, and one of them fails when it wants to write. `BEGIN IMMEDIATE` takes the right to write **before** the check. Whoever comes second waits at that line, and looks only when the first has finished. "Is this key new?" and "store it" have become one step, for all processes that open this file.

The primary key on `request_key` is the second defence. If someone later writes a route that forgets the check, the database refuses the second row, and the whole transaction is rolled back.

**Why `BaseException`?** Ctrl-C is not an ordinary `Exception`. We want the rollback in that case too, and we raise the error again at once. `roll_back` first asks whether a transaction is still open, because SQLite ends it by itself after some errors.

If the process is killed, none of our `except` lines run. That is fine: the next connection throws the unfinished change away. [Lesson 3.21](../../03-data-engineering/intermediate/21-write-ahead-log-and-isolation.md) explains how.

## 5. A connection for each request

A program talks to the database through a **connection**. How long should one live?

A first idea is one connection for the whole service. It fails at once. By default, Python lets an SQLite connection be used [only by the thread that made it](https://docs.python.org/3/library/sqlite3.html), and raises `ProgrammingError` in any other thread. FastAPI [runs `def` routes in a pool of threads](https://fastapi.tiangolo.com/async/). Your route may run in a different thread each time.

A second idea is a dependency, as in lesson 1.31, that opens the connection and hands it to the route. FastAPI runs a `def` dependency in the same pool, but nothing promises that it is the same *thread* as the route's. This is worse, because it may work in your tests and fail with a 500 one day.

Some advise `check_same_thread=False`. That only switches the check off. Two threads can then use one connection, and one transaction, at the same moment.

The simple answer: open it inside the function that uses it, and close it there.

```python
@app.post("/entries", status_code=201)
def post_entry(new: EntryIn, idempotency_key: ... = None) -> EntryOut:
    entry = new.to_entry()
    with closing(connect(path)) as connection:
        add_entry(connection, entry, idempotency_key)
    return EntryOut.from_entry(entry)
```

`closing` comes from `contextlib` and calls `close()` at the end of the block. Do not write `with connect(path) as connection:` instead. It looks the same, but it commits or rolls back and [does **not** close](https://docs.python.org/3/library/sqlite3.html). Opening an SQLite file is cheap. Section 10 comes to databases where opening is not.

The function that opens has three settings:

```python
def connect(path):
    connection = sqlite3.connect(path, timeout=10, isolation_level=None)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection
```

`isolation_level=None` means that we send `BEGIN` and `COMMIT` ourselves. A `PRAGMA` is a setting of SQLite. This one makes it check `REFERENCES`, which is [switched off by default](https://www.sqlite.org/foreignkeys.html) and must be switched on again for each connection. The `timeout` needs a section of its own.

## 6. Two processes, one file

Lesson 1.31 warned about a second process: each has its own memory, so its own lock and its own dict. The database file is shared, and its lock works between processes. When two writers come together, the second waits.

![Two processes with their own memory share one database file. Process 1 holds the write lock and process 2 waits](../images/service-on-a-database.svg)

What must be shared lies in the file, because nothing in the memory of one process is seen by the other.

`timeout=10` says for how long: 10 seconds, where Python's default is 5. After that, you get an `OperationalError` with the words "database is locked".

Is 10 seconds enough? Take 20 writers who arrive together, and see what one transaction costs:

- Each holds the lock for **5 milliseconds**. The last one waits for the 19 before it: 19 × 5 = 95 milliseconds. Nobody notices.
- Each holds it for **2 seconds**. The last one would wait 19 × 2 = 38 seconds. It gives up after 10, and so do most of the others.

(The real wait is a little longer: SQLite has no queue, and those who wait try again after short pauses.)

Only the time *inside* the transaction changed. So **nothing slow belongs between `BEGIN` and `COMMIT`**: no call to another service, no mail, no large calculation. Prepare first, then open the transaction. Lesson [1.35](../advanced/35-design-before-code.md) returns to this with a mail server.

## 7. The table changes

Next month, an entry gets a currency. One line of SQL is enough:

```sql
ALTER TABLE entry ADD COLUMN currency TEXT NOT NULL DEFAULT 'EUR'
```

But there are many copies of this database: yours, your colleague's, the server's, a new one for each test. Each needs the same change, exactly once.

A change of the tables that is written down and run by a program is called a **migration**. You need two things: a list of statements that only grows, and one number in each file that says how many of them it has seen. SQLite keeps [a free number for you](https://www.sqlite.org/pragma.html#pragma_user_version), `user_version`, which starts at 0.

```python
def migrate(connection, statements=MIGRATIONS):
    done = 0
    while True:
        connection.execute("BEGIN IMMEDIATE")
        try:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            missing = version < len(statements)
            if missing:
                connection.execute(statements[version])
                connection.execute(f"PRAGMA user_version = {version + 1}")
            connection.execute("COMMIT")
        except BaseException:
            roll_back(connection)
            raise
        if not missing:
            return done
        done += 1
```

By hand: the list has 3 statements, and this copy is at version 1. The first round runs `statements[1]`, which is number 2, and writes 2. The next runs number 3 and writes 3. The last round finds nothing to do. A new, empty file starts at 0 and runs all three.

The statement and its number are in one transaction, for the reason you know from section 1. And because the version is read after `BEGIN IMMEDIATE`, two processes that start together cannot both run number 2.

**Never edit a statement that has run somewhere.** That copy will not run it again, so it now differs from the others, and nothing says so. To correct number 2, write number 4.

The `PRAGMA` line builds SQL with an f-string, because a pragma takes no `?`. It is safe only because `version + 1` is our own number and never comes from outside.

At work, a tool does this. For projects that use SQLAlchemy it is usually [Alembic](https://alembic.sqlalchemy.org/en/latest/). It works in the same way: a series of files, and a note in the database of how far it has come. Removing or renaming a column while old code still runs needs more steps: see [lesson 3.33](../../03-data-engineering/intermediate/33-shipping-a-pipeline.md).

## 8. One question, not a hundred

Here are the totals per category, written the way one would in Python:

```python
names = connection.execute("SELECT DISTINCT category FROM entry").fetchall()
return {
    name: connection.execute(
        "SELECT SUM(cents) FROM entry WHERE category = ?", (name,)
    ).fetchone()[0]
    for (name,) in names
}
```

One query for the list, then one for each category. With our 4 categories that is 1 + 4 = 5. With 200 categories it is 201. This is called the **N+1 problem**. The database can answer in one:

```sql
SELECT category, SUM(cents) FROM entry GROUP BY category
```

On your laptop you hardly notice, because SQLite runs inside your program and a query does not travel. Now put the database on another machine, 2 milliseconds away there and back. 201 queries wait 201 × 2 = 402 milliseconds. One query waits 2.

With four categories, a clock will not show you the problem. Count the statements instead. `set_trace_callback` calls a function for each statement that SQLite runs, and `count_statements` in the lab uses it. That number is the same on a slow day and on a fast one.

## 9. A month without surprises

With `day <= '2026-03-31'` you need to know how long March is. To avoid that, ask for everything from the first day of the month up to, but not including, the first day of the next:

```sql
WHERE day >= '2026-03-01' AND day < '2026-04-01'
```

`month_range` works out the two days. The only special case is December, where the next month is January of the next year: `2026-12-01` and `2027-01-01`. This form also lets the database use an index on `day`: see [lesson 3.25](../../03-data-engineering/intermediate/25-b-tree-indexes.md).

The two days go into the query as `?`, and the database gets them separately from the SQL. **Never build SQL by joining texts.** Exercise 3 shows what happens otherwise. A `?` can stand only for a value, never for the name of a table or column.

## 10. When is SQLite no longer enough?

[Its makers say](https://www.sqlite.org/whentouse.html) where the border is (checked 24 December 2026): any number of readers at the same time, but only one writer at any instant. If many writers must work at once, or the data is on another machine than the program, they advise a client and server database.

For many teams that is **Postgres**. What changes?

- **It is a program of its own.** It needs an address, a password (lesson 1.23) and somebody who looks after it.
- **Many can write at once.** There is no `BEGIN IMMEDIATE`. Now the primary key on `request_key` does the main work: the second insert of the same key waits for the first, and is then refused. Your code must treat that refusal as "somebody else has stored it".
- **Connections are expensive to open.** Each needs a network connection, a login and memory on the server. So a service keeps some open and lends them out. This is a **pool**.

A pool needs a sum. Say 4 processes with 20 connections each: 4 × 20 = 80. Someone adds two processes for a busy week: 6 × 20 = 120. The usual limit of a Postgres server is [100 connections](https://www.postgresql.org/docs/current/runtime-config-connection.html) (same date). It refuses the rest, just when you wanted more room. So multiply before you add a process.

The rest of this lesson stays true.

You will also meet an **ORM**, such as SQLAlchemy. It lets you work with Python objects and writes much of the SQL for you. It can also send a query when you only touch an attribute in a loop, and then N+1 is back without a line of SQL in sight. So learn to log the queries that it sends.

## 11. The lab

The lab works on the eight purchases, in a temporary folder that it deletes. Before each part, write down what you expect.

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest code/service_db_lab.py crash`, then the same with `move`, `restart`, `two` and `count`.

| Part | What it does | How to read it |
|---|---|---|
| `move` | imports the file, migrates again, imports again | compare with section 3. The second import must be refused |
| `crash` | stops a request after each step, repeats it, and counts the tea | nine lines, one for each cell of the table in section 1. Any number but 1 is damage |
| `restart` | the same request before and after a restart, with keys in a dict and in a table | two entries mean that the key was forgotten |
| `two` | two processes, each writing 50 entries with the same 50 keys | 50 new entries is right. 100 would mean that they do not see each other's keys. A number between means that the check and the write are not one step |
| `count` | counts the statements of both ways in section 8 | compare with 1 + 4 and 1 |

`crash` also stops the two bad versions. If those never lost or doubled anything, the stop would not work, and the good result would prove nothing.

`two` is weaker evidence. The two processes must meet at the wrong moment, and a lucky run looks like a correct program. Change `BEGIN IMMEDIATE` in `add_entry` to `BEGIN` and run it several times. You may see an error, or you may see nothing wrong. So rely on the argument of section 4, and use the test as a second opinion.

The lab does not show a real power cut, or a database on another machine.

The tests are in the same file:

> Run it yourself: `uv run --with "fastapi[standard]" --with pytest pytest -v code/service_db_lab.py`

## 12. Where it breaks

**`:memory:` in tests.** SQLite can keep a database in memory, and many examples do so. But [each new connection to `:memory:` gets its own empty database](https://www.sqlite.org/inmemorydb.html). We open one per request, so the second request finds no tables. Use a file in `tmp_path`.

**A database shared between tests.** One test adds an entry, the next counts nine rows and fails, but only when both run. Make a new file for each test.

**The database file in git.** It changes with every write, git cannot merge it, and it holds what people spent. Put `*.db` into `.gitignore` before the first commit.

**A copy made with `cp` while someone writes.** It [may hold half of a change](https://www.sqlite.org/howtocorrupt.html) and be damaged. Use a tool that knows about transactions: `connection.backup` in Python, or `VACUUM INTO` in SQL. And only a backup that you have restored is a backup, as [lesson 3.32](../../03-data-engineering/intermediate/32-access-and-backups.md) says.

**A key table that never shrinks.** Decide how long a repeat may take to arrive, and delete older keys. For that you need a column with a time, so a migration.

## Exercises

**1. Predict.** The process dies after `INSERT INTO request_key` and before `COMMIT`. What is in the two tables? What does the repeat do?

**2. By hand.** A copy is at version 2, and the list has 4 statements. Number 3 succeeds and number 4 fails. Which number does the file hold? What happens at the next start?

**3. Repair.** A route contains `f"SELECT * FROM entry WHERE category = '{category}'"`. Which harmless category breaks it? Which request is not harmless?

**4. Write.** Add `delete_entry(connection, entry_id)`. What must happen to the key? What happens if a late repeat of the old request arrives afterwards?

**5. Decide.** 60 people use one server and write about 2,000 entries a day. SQLite or Postgres? What would change your mind?

<details>
<summary>Answers</summary>

**1.** Neither row is there, because nothing was committed. The repeat finds no key and stores both. One entry.

**2.** It holds 3. Number 3 was committed together with its number, and only number 4 was rolled back. The next start tries number 4 again and nothing else. Until you repair the statement, the service will not start, which is better than running with the wrong tables. You may edit number 4 only if it has not succeeded on any other copy.

**3.** `children's`: its apostrophe ends the text too early, and the query is a syntax error. And `x' OR '1'='1` turns the condition into `category = 'x' OR '1'='1'`, which is true for every row, so the caller gets everybody's lines. This is called SQL injection. The repair is `WHERE category = ?` with `(category,)`.

**4.** In one transaction, first delete the row in `request_key`, then the entry. In the other order the foreign key refuses. But now the service has forgotten the key, so a late repeat stores the entry again, and what the user deleted comes back. A better way is to keep both rows and mark the entry as deleted, with a new column `deleted_at`. Then every query must leave out the marked rows. That is the price.

**5.** SQLite is enough. A day has 86,400 seconds, so 2,000 writes are one every 43 seconds on average. Even if all 60 people write in the same second, at 5 milliseconds each the last one waits about 0.3 seconds. Two things would change that: a second machine that must write to the same data, or a rule that the service must go on when this one machine fails.
</details>

## Check yourself

<details>
<summary>Why not store the entry first and the key in a second transaction?</summary>

A stop between them leaves an entry without its key. The repeat then looks new and is stored again.
</details>

<details>
<summary>What does <code>BEGIN IMMEDIATE</code> do that a lock in Python cannot?</summary>

It works for every process that opens the file. A `threading.Lock` lives in the memory of one process.
</details>

<details>
<summary>Row count and total are equal on both sides of a move. Is it complete?</summary>

Not surely. A lost row and a doubled row of the same amount cancel out. Compare per day and category too.
</details>

## Summary

- An entry and its idempotency key belong in one transaction. Then a crash at any point is repaired by sending the request again.
- After moving data, compare control totals in small groups, before the commit.
- Open a connection where you use it, close it there, and do nothing slow inside a transaction.
- Change tables with a list that only grows and a number in each database.
- Count queries, not milliseconds. One `GROUP BY` replaces a loop of queries.

**Next: [1.33 Async and Streaming](33-async-and-streaming.md).** The data is safe now. Next you learn what the server does while it waits, and how to send an answer piece by piece.

## Further reading

- [Python: sqlite3](https://docs.python.org/3/library/sqlite3.html). Read the part on transaction control, and the one on using the connection in a `with` block.
- [SQLite: appropriate uses](https://www.sqlite.org/whentouse.html). Short and honest about its own limits.
- [Alembic](https://alembic.sqlalchemy.org/en/latest/). The tutorial makes two migrations step by step.
