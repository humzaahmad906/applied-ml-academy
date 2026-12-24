# 3.22 Loading Only What Changed

Mossgate Plants keeps its orders in a shop database. The reports run on a copy. At first a job copies the whole table every night. Then people want fresher numbers, and somebody has the obvious idea: every order has an `updated_at` column, so read only the rows that are newer than last time.

The new job is fast and never fails. Weeks later the finance team finds orders in the shop that are not in the copy, and nobody can say since when.

By the end you will be able to:

- show, second by second, how "newer than last time" loses an order
- write a load that can read the same row twice without harm
- copy deletes, and stop an old change from bringing a deleted row back
- choose between a full copy, a cursor and the database's own log

**You need:** transactions and upserts ([lesson 3.6](../beginner/06-writing-and-transactions.md)) and the write-ahead log ([lesson 3.21](21-write-ahead-log-and-isolation.md)). **Time:** about 2 hours with the lab.

The code is in [`code/loading_lab.py`](../code/loading_lab.py). This lesson tells you how to read the scores of the lab and does not quote them.

## 1. The job that loses orders

The highest `updated_at` we have already copied is called the **mark** or the **cursor**.

```sql
SELECT * FROM orders WHERE updated_at > :mark
```

After each load, the mark moves to the newest `updated_at` that was read. This is **incremental loading**: moving only the difference.

Now follow two orders on 12 January. Order A is written and committed at once. Order B takes its stamp, then waits five seconds for the payment company before it commits.

![Order B gets its time stamp before the load and commits after it](../images/late-commit.svg)

| Time | What happens | Mark |
|---|---|---|
| 09:59:58 | B gets `updated_at` = 09:59:58, not committed | |
| 10:00:00 | A gets 10:00:00 and commits | |
| 10:00:01 | The load sees A. It cannot see B, because B is not committed | 10:00:00 |
| 10:00:03 | B commits, still saying 09:59:58 | 10:00:00 |
| next load | Asks for rows after 10:00:00. B says 09:59:58 | 10:00:00 or later |

B is never read. The mark has passed it.

The mistake is an assumption: that rows **become visible in the order of their time stamps**. They do not. The stamp is taken when the work starts, and the row appears when it commits. In Postgres, `now()` gives the [start time of the current transaction](https://www.postgresql.org/docs/current/functions-datetime.html), so a slow transaction always carries an old stamp.

**Would a counter be safer?** People often use an increasing number instead, such as an automatic id. The same thing happens. In Postgres the number comes from a [sequence](https://www.postgresql.org/docs/current/functions-sequence.html), and it is taken when the row is inserted, not when the transaction commits. If order 501 commits before 500, a load that saves "501" never reads 500.

## 2. Three more ways to miss a change

**Somebody forgets the column.** The web shop sets `updated_at`. A repair script, typed by hand on a Friday, does not. The row changed and its stamp did not, so the copy stays stale. A **trigger**, a piece of SQL that the database runs by itself on each changed row, can set the column and closes this hole.

**Rows that are deleted.** The query cannot return a row that is not there, so the copy keeps the order for ever. Some teams set a `deleted_at` column instead of deleting. This **soft delete** works as long as every program follows it.

**Time stamps that are not written the same way.** Text is compared letter by letter. Suppose one program writes `2026-01-12T10:00:00Z` and another adds fractions, `2026-01-12T10:00:00.5Z`. The second is half a second later. As text it comes *earlier*, because the full stop sorts before the letter Z. Use one format, or a real time type.

A cursor also sees only the latest state. If an order goes from unpaid to paid to refunded between two loads, the copy sees "refunded" and never knew "paid".

## 3. The first repair: read a little too much

If a stamp can be a few seconds old when its row appears, start reading a few seconds earlier. This is an **overlap**. With 5 seconds, the next load asks for rows after 09:59:55. It finds B, at 09:59:58. It also finds A again. If the load appends rows, A's money now counts double. So the overlap needs a write that can be repeated without harm, which lesson 3.6 called **idempotent**.

### The write must also know what is newer

Lesson 3.6 showed that a plain upsert can put an old row over a new one, and compared the time stamps inside the write. Here is that idea for any table, with two refinements:

```python
def upsert_newer(db, table, key, rows, version="updated_at"):
    rows = list(rows)
    if not rows:
        return 0
    if any(row[version] is None for row in rows):
        raise ValueError(f"a row has no {version}, so it cannot be put in order")
    columns = list(rows[0])
    others = [c for c in columns if c != key]
    db.execute(f"CREATE UNIQUE INDEX IF NOT EXISTS {table}_{key}_unique ON {table} ({key})")
    sql = f"""
        INSERT INTO {table} ({", ".join(columns)})
        VALUES ({", ".join(":" + c for c in columns)})
        ON CONFLICT ({key}) DO UPDATE
        SET {", ".join(f"{c} = excluded.{c}" for c in others)}
        WHERE excluded.{version} >= {table}.{version}
          AND ({" OR ".join(f"{table}.{c} IS NOT excluded.{c}" for c in others)})"""
    with db:                                   # commit at the end, undo on an error
        return db.executemany(sql, rows).rowcount
```

- **The unique index.** `ON CONFLICT` needs a [uniqueness rule](https://sqlite.org/lang_upsert.html) to notice that the row is already there. If the table already holds a key twice, creating the index fails, and you want to know that.
- **`>=` and not `>`.** This is the first refinement. Our stamps have whole seconds. If an order changes twice in one second, both versions carry the same stamp, and `>` would ignore the second for ever.
- **`IS NOT`.** This is the second. With `>=` alone, reading A again would count as a change. This part skips rows that are equal in every column, and `IS NOT` also compares missing values correctly (lesson 3.2). So a repeat returns 0.
- **`with db`.** All rows or none. A crash in the middle leaves the old state and the old mark.

The names go straight into the SQL text. A `?` cannot stand for a table name. So `table` and `key` must come from your own code and never from a file or a user.

One weakness is left. If two *different* rows carry the same stamp, the last to arrive wins, right or wrong. Section 5 brings a better version number.

### Where to keep the mark

If the mark lives in a separate file, there are two things to save, and a crash can fall between them. Mark first, and the rows are lost. Rows first, and they are read again, which our upsert allows. So: **rows first, mark second**. The lab asks the copy itself, with `SELECT max(updated_at) FROM orders`. Then the rows and the mark cannot disagree.

### How long should the overlap be?

Longer than the longest transaction. Nobody knows that number: it is five seconds until a big import runs for ten minutes. But a long overlap costs reading. Say the shop changes 2 rows a second, and the load runs every 5 minutes with an overlap of 300 seconds (example values). Each load reads $2 \times 300 = 600$ rows again. There are 288 loads in a day, so that is $600 \times 288 = 172{,}800$ extra rows. Reading is usually cheaper than losing, so be generous. But an overlap does nothing for forgotten stamps or deletes.

## 4. The baseline: copy everything

Look again at the job we started with. A full copy has none of these problems. Late commits arrive with the next copy, forgotten stamps do not matter, and deleted rows disappear. If yesterday's copy was wrong, tonight's repairs it.

The cost: our invented shop has 5,000 orders. Once a night, that is 5,000 rows. Every five minutes, it is $5{,}000 \times 288 = 1{,}440{,}000$ rows a day. So size **times** how often you load decides, not size alone.

Delete and insert in one transaction, so that nobody sees an empty table. And check the row count first: if a fault makes the source return zero rows, a full copy will faithfully delete everything ([lesson 3.24](24-data-quality-and-contracts.md)).

Even if you load by cursor, keep a full comparison as a weekly task. It can tell you that the copy is wrong:

```sql
SELECT order_id, status, updated_at FROM shop.orders
EXCEPT
SELECT order_id, status, updated_at FROM reports.orders;
```

This lists rows that are missing or different in the copy. Turn the halves around to find rows that should be gone.

## 5. The better source: the list of changes

A cursor looks at the *result* and guesses what happened. But the database already writes down what happened, in the write-ahead log of lesson 3.21. Reading that log to feed a copy is **change data capture**, or CDC.

| Problem of the cursor | Why the log does not have it |
|---|---|
| Late commit | B's change is handed over when B commits. Postgres applies decoded changes in [commit order](https://www.postgresql.org/docs/current/logicaldecoding-streaming.html) |
| Forgotten `updated_at` | The log records the change, whoever made it |
| Deletes | A delete is an entry like any other |
| States in between | Each change has its own entry |

Each entry also has a **position**, its place in the log. Later changes have higher positions, so the position is the better version number we were missing.

### A change that comes back from the dead

The reader of the log saves how far it got. If it crashes before saving, it reads some entries again. The Postgres documentation [says so](https://www.postgresql.org/docs/current/logicaldecoding-explanation.html): after a crash, recent changes can be sent again, and the client is responsible for handling that.

Order 7 has three entries: 1 inserts it, 2 updates it, 3 deletes it. Then entry 2 arrives a second time.

**First try: a delete removes the row.**

| Arrives | Action | Row in the copy |
|---|---|---|
| 1 insert | add | unpaid |
| 2 update | newer, replace | paid |
| 3 delete | remove the row | none |
| 2 again | no row with this key, so insert it | **paid** |

The order is back. The version it should be compared with was deleted together with the row.

**Second try: a delete leaves a marker.** We keep the key and its last position, and set `deleted = 1`. Such a marker is called a **tombstone**.

| Arrives | Action | Row in the copy |
|---|---|---|
| 1 insert | add | unpaid, position 1 |
| 2 update | $2 \geq 1$, replace | paid, position 2 |
| 3 delete | $3 \geq 2$, mark | deleted, position 3 |
| 2 again | $2 < 3$, ignore | deleted, position 3 |

Reports read the copy through a view with `WHERE deleted = 0`. Remove old tombstones only when no entry that old can arrive again. A tombstone must not keep personal data: ours holds the key, the position and nothing else.

## 6. Build it

We cannot read SQLite's log in a simple way, so we use a stand-in: triggers (section 2). Ours write into a table called `changes`:

```sql
CREATE TRIGGER orders_update AFTER UPDATE ON orders BEGIN
    INSERT INTO changes (deleted, order_id, customer_id, status, updated_at)
    VALUES (0, NEW.order_id, NEW.customer_id, NEW.status, NEW.updated_at);
END;
CREATE TRIGGER orders_delete AFTER DELETE ON orders BEGIN
    INSERT INTO changes (deleted, order_id) VALUES (1, OLD.order_id);
END;
```

`NEW` is the row after the change and `OLD` the row before it. The column `position` is an automatic number. The trigger runs inside the same transaction as the change, so both are saved or neither is.

Applying the changes needs no new code. It is the same upsert, with the position as the version:

```python
def load_changes(source, copy, repeat=0):
    last = copy.execute("SELECT max(position) FROM orders").fetchone()[0] or 0
    rows = fetch(source, "SELECT * FROM changes WHERE position > ? ORDER BY position",
                 (last - repeat,))
    upsert_newer(copy, "orders", "order_id", rows, version="position")
    return len(rows)
```

A delete arrives as a row with `deleted = 1` and empty values, and wins like any other newer version. `repeat` reads some entries again on purpose, to imitate a crash.

**Where the stand-in is weaker than a log.** In SQLite only one transaction writes at a time, so positions follow the commits. In Postgres many write at once, so a change table there has the hole from section 1 again. The real log does not.

**Many changes in one batch.** Our code applies entries one by one. A warehouse usually applies a batch with one `MERGE` statement. If the batch holds two changes for order 7, both match the same row, and the statement can fail or give a wrong result. Reduce the batch to the last position per key first, with the `ROW_NUMBER` pattern from [lesson 3.5](../beginner/05-window-functions.md). And test for a delete before you test for an update, because in a `MERGE` the first matching branch wins.

### The same write as one MERGE

`MERGE` compares two tables and says what to do with each pair. Here is `upsert_newer` for a whole batch, in PostgreSQL:

```sql
MERGE INTO orders AS t
USING (
    SELECT * FROM (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY position DESC) AS n
        FROM batch) AS b
    WHERE n = 1                                        -- the newest change per order
) AS s
ON t.order_id = s.order_id
WHEN MATCHED AND s.position > t.position THEN
    UPDATE SET status = s.status, deleted = s.deleted, position = s.position
WHEN NOT MATCHED THEN
    INSERT (order_id, status, deleted, position)
    VALUES (s.order_id, s.status, s.deleted, s.position);
```

**By hand.** The copy holds order 7 at position 3 and order 8 at position 9. The batch holds order 7 at 11 (paid) and 14 (deleted), order 8 at 6 (unpaid), and order 9 at 12 (paid). The inner query keeps 7 at 14, 8 at 6 and 9 at 12. Order 7 matches and 14 > 3, so it is marked as deleted. Order 8 matches, but 6 is older than 9, so no branch fits and nothing happens. Order 9 has no partner and is inserted.

Without the inner query, order 7 would match twice. PostgreSQL [stops with an error](https://www.postgresql.org/docs/current/sql-merge.html) in that case (checked 23 December 2026). That is the friendly outcome.

**The dangerous branch.** `WHEN NOT MATCHED BY SOURCE THEN DELETE` removes every row of the copy that is not in the batch. With a full copy as the source, that is what you want. With a batch of changes it empties the table: the copy has 5,000 orders, the batch mentions 3, and at least 4,997 are deleted. "Not in this batch" means "not changed", not "gone".

And two `MERGE` statements at the same moment can both find that order 9 is missing and both insert it. Keep the unique index, so that the second one fails.

> Run it yourself: `python code/loading_lab.py hand`

Check that order B is missing without the overlap and present with it, and that the repeated entry at position 2 changes no rows.

## 7. Starting: a snapshot, then the changes

A log does not reach back to the first day, because databases remove old parts of it. So you begin with a copy of the whole table, a **snapshot**, and continue with the changes. The shop keeps working while you copy. Which position do you continue from?

Suppose the log is at position 40 when the copy begins, and at 42 when it ends. Order 7 changed at 41, after the copy had already passed it. Order 9 changed at 42, before the copy reached it.

- **Note the position after the copy (42).** We continue with 43. The change to order 7 at 41 is lost, without an error.
- **Note the position before the copy (40).** We continue with 41. Order 7 gets its change. Order 9 is changed to a state it already has. No harm.

So: **position first, then the copy, then everything after that position.** Store the snapshot rows with position 40, and `upsert_newer` handles the rest. A row can go back to an older state while it catches up, so do not publish the copy before it has passed 42.

![A snapshot at position 40 and the changes 41 and 42 from the log meet in one step that writes the copy](../images/cdc-path.svg)

Two paths lead to one copy, and the position decides which row wins.

It is the overlap idea again: between a gap and a repeat, choose the repeat.

## 8. The lab: four ways through the same day

**The data.** 5,000 orders from `make_shop`, then 2,000 random changes over one day: new orders, updates and deletes. Every method loads every 5 minutes, at the same moments, and once more after the last change. So what is wrong at the end is lost and not just late.

**The methods.** Full copy (the baseline), a plain cursor, the cursor with overlaps of 5 and 300 seconds, and the change table.

**The troubles, one at a time.** A day without trouble. A day when 5% of the transactions take 10 to 120 seconds. A day when 5% of the updates forget `updated_at`. A day with 5% deletes. Then all three. Running them apart shows which trouble hurts which method. The shares are settings, not facts about real shops.

**The scores.** Compared with the shop at the end: *missing* rows, *stale* rows (present but different), *extra* rows (deleted in the shop), and the rows read during the day.

> Run it yourself: `python code/loading_lab.py lab`

How to read it:

- **Look at the day without trouble first.** All methods should agree with the shop. If one does not, the lab has a bug and the other days mean nothing.
- **Slow transactions.** Compare the plain cursor with the two overlaps. The overlap of 5 seconds is shorter than every slow transaction here. Does it still catch some? Think about where the mark stands when they commit.
- **Forgotten stamps and deletes.** Ask whether the longer overlap helps at all. A wider net does not catch what carries no new stamp.
- **Rows read.** The full copy pays here. Change `every` to 86,400 in `play_day` and compare again. If the full copy no longer reads much more than the others, it wins, because it is the simplest.

## 9. Sending a message as well: the outbox

The shop itself has a related trap. When an order is paid, the shop must save it *and* tell the warehouse. The simple code commits to the database, then sends a message. If the program stops in between, the order is paid and nobody packs it. Turn the steps around, and a message goes out for an order that was never saved.

So write only to the database. The message goes into a table, the **outbox**, in the same transaction as the order:

```python
def place_order(db, order_id):
    with db:
        db.execute("INSERT INTO orders VALUES (?, 'paid')", (order_id,))
        db.execute("INSERT INTO outbox (kind, body) VALUES (?, ?)",
                   ("order_paid", json.dumps({"order_id": order_id})))
```

A second program reads the outbox, sends each message, and marks it as sent.

Some texts say this delivers each message exactly once. It does not. The sender can stop after sending and before marking, and then it sends again. What the outbox promises is that **the state and the messages agree in the end**, with possible repeats. So each message carries an id, and the receiver drops ids that it has already handled. [Lesson 3.37](../advanced/37-the-log.md) builds that side.

> Run it yourself: `python code/loading_lab.py outbox`

It stops the sender between the two steps. Compare the received messages with the list after dropping repeated ids.

### When the list of changes is the truth: event sourcing

So far the table was the truth and the list of changes came from it. You can turn that around. In **event sourcing** a program saves only what happened, and works out the present state by adding it up. Take the stock of Ferns:

| Event | Change | Stock |
|---|---|---|
| received from the grower | +10 | 10 |
| sold | -2 | 8 |
| broken in the store | -1 | 7 |
| returned by a customer | +1 | 8 |

A table with `stock = 8` cannot say how it got there. A change log is not enough either: it says that 8 became 7, and not that a pot broke. The events hold the **reason**. A bank account works the same way: the balance is the sum of its entries.

Three rules follow:

- **Events are never edited.** If the breakage was typed by mistake, add an event "breakage cancelled, +1".
- **Readers get their own table.** Adding up a year of events for every page view is slow. So a program keeps a normal table up to date from the events, and that table can always be built again. Separate models for writing and for reading have the name **CQRS**.
- **Old events stay for ever**, so your code must still read the format of three years ago, and names and addresses belong outside, with only an id in the event.

It also removes the trap of this section, since saving the state and saving the message are one write. But it is a large step. Microsoft's [guide to the pattern](https://learn.microsoft.com/en-us/azure/architecture/patterns/event-sourcing) says that ordinary data management is sufficient for most systems (read on 23 December 2026). Use it for the part where the history *is* the business, such as stock or payments, and keep normal tables elsewhere.

## 10. The tools people use

**[Debezium](https://debezium.io/documentation/reference/stable/connectors/postgresql.html)** reads the logs of databases such as Postgres and usually writes the changes to Kafka, a server that keeps lists of messages for many readers (lesson [3.37](../advanced/37-the-log.md)). Each event has an `op` field (`c` create, `u` update, `d` delete, `r` read during the snapshot), the row `before` and `after`, and the position in `source`, called `lsn` for Postgres. Three things to know, from its documentation and from Postgres (read on 23 December 2026):

- **`before` may hold only the key.** With the default Postgres setting (`REPLICA IDENTITY DEFAULT`), updates and deletes carry the old values of the primary key columns only. `FULL` gives the whole row.
- **Expect repeats.** After a crash it can send recent events again. It also sends a tombstone after each delete, a message with a key and no value.
- **A stopped reader can fill the shop's disk.** Postgres keeps the log for a reader until the reader has confirmed it. By default there is [no limit](https://www.postgresql.org/docs/current/runtime-config-replication.html) to how much is kept (`max_slot_wal_keep_size = -1`). Set a limit and an alarm. Past the limit the reader loses its place and needs a new snapshot, but the shop stays up.

Debezium can also read an outbox table, with its [outbox event router](https://debezium.io/documentation/reference/stable/transformations/outbox-event-router.html).

**[dlt](https://dlthub.com/docs/general-usage/incremental/cursor)** is a Python library for the cursor method. It keeps the mark and does the upsert:

```python
@dlt.resource(primary_key="order_id", write_disposition="merge")
def orders(updated_at=dlt.sources.incremental("updated_at", lag=300,
                                              initial_value="2026-01-01T00:00:00Z")):
    yield from read_orders(since=updated_at.last_value)
```

`read_orders` is your own function. `lag` is the overlap, [in seconds](https://dlthub.com/docs/general-usage/incremental/lag) for a time column. `merge` is the upsert. The library does not know how long your transactions are, or that somebody deletes rows.

### Which one?

| Situation | Choose |
|---|---|
| The table is small, or loaded once a day | Full copy |
| Large, never deletes, `updated_at` set by a trigger, minutes of delay are fine | Cursor with a generous overlap, plus a weekly comparison |
| Deletes matter, every state matters, or seconds matter | The database's log |
| You can reach only a web API | Cursor. You have no log to read |

## 11. Where it breaks

**The source is restored from a backup.** Its log positions or time stamps may jump back. The copy is now "newer" than the source and ignores every change. Take a new snapshot.

**A column is added in the source.** `SELECT *` picks it up and the insert fails, which is better than losing it in silence. Lesson 3.24 is about agreeing on such changes.

## Exercises

**1. By hand.** The mark is 14:20:00. Order C has the stamp 14:19:30 and commits at 14:20:10. The loads run at 14:20:05 and 14:25:05, and no other order changes. Is C found with an overlap of 20 seconds? With 60? (Answer: with 20 the load asks for rows after 14:19:40, so no. With 60 it asks for rows after 14:19:00, so yes.)

**2. Follow the versions.** The copy holds order 7 at position 12. These entries arrive: 11 (paid), 14 (deleted), 13 (refunded). What does `upsert_newer` return each time? (Answer: 0, then 1, then 0. The order stays deleted.)

**3. Harder.** Change the lab so that a full comparison once a day repairs the cursor's copy. How many rows does this read in total, compared with the change table? What can still be wrong between two comparisons?

## Check yourself

<details>
<summary>Why keep a marker for a deleted row?</summary>

It remembers the last position for that key. Without it, a repeated older change finds no row to compare with, and inserts the deleted order again.
</details>

<details>
<summary>Does an outbox send each message exactly once?</summary>

No. It makes sure that a message exists if and only if the change was saved. The sender can stop after sending and before noting it, so the receiver must drop repeated ids.
</details>

## Summary

- "Newer than last time" assumes that rows appear in the order of their stamps. They appear in the order of their commits.
- An overlap repairs late commits if it is longer than the longest transaction. It cannot see deletes or forgotten stamps.
- Rows will arrive twice. `upsert_newer` makes repeats harmless and refuses older versions.
- The database's log has the right order, the deletes and a perfect version number.
- A full copy is the baseline. It repairs itself, and for small tables it is often the right answer.

**Next: [3.23 Pipelines That Can Run Again](23-orchestration-and-backfills.md).** One load is now safe to repeat. Next we join many tasks into one pipeline, and make the whole thing safe to repeat.

## Further reading

- Kleppmann, *Designing Data-Intensive Applications* (2017). Chapter 11 has a clear section on change data capture and on keeping two systems in step.
- [Postgres: logical decoding](https://www.postgresql.org/docs/current/logicaldecoding-explanation.html). How a database hands its log to a reader.
- [SQLite: UPSERT](https://sqlite.org/lang_upsert.html). The exact rules of the statement we built on.
