# 3.21 Crashes and Two People at Once

In [lesson 3.6](../beginner/06-writing-and-transactions.md) we wrote BEGIN and COMMIT and trusted the database with the rest. It promised that a committed order survives a power cut, and that nobody sees half an order.

A short recap: everything between BEGIN and COMMIT is one **transaction**. It happens completely or not at all. If you have not used one before, do lesson 3.6 first.

This lesson shows how a database keeps those promises, and where they are smaller than most people think.

By the end you will be able to:

- explain why a database writes every change to a log first
- build a small store that recovers from a crash at any byte
- spot a lost update and a write skew in ordinary code
- choose between a single statement, a lock, and a stricter isolation level

**You need:** [lesson 3.6](../beginner/06-writing-and-transactions.md), and reading and writing files in Python. **Time:** about 2.5 hours with the lab.

The code is in [`code/wal_lab.py`](../code/wal_lab.py). It needs only Python.

## 1. The problem: a disk stops in the middle

A database keeps its tables in a file, cut into blocks of a fixed size called **pages**. To change one row, it changes the page in memory and writes the page back.

Postgres [usually writes 8,192 bytes at a time](https://www.postgresql.org/docs/current/wal-reliability.html), while a disk sector is often 512 bytes (checked 23 December 2026). So one page is $8192 / 512 = 16$ sectors. If the power fails after 9 of them, the page on disk is 9 parts new and 7 parts old. This is a **torn page**.

An order also touches several pages: orders, items and stock. Even if each one is written perfectly, the power can fail between them.

The simple method, "write the change into the file", therefore has two faults:

1. It overwrites the only good copy. If the write stops halfway, both the old and the new version are gone.
2. Nothing on the disk says whether the whole transaction was finished.

## 2. The idea: write it down first

Before you move anything on the shelves, write in a notebook what you are about to do. If you are interrupted, read the notebook.

A database does this with a **write-ahead log**, or WAL, a file that only grows at the end:

1. Add a record of each change to the log.
2. Add a **commit record**.
3. Force the log to disk. Only now tell the user "saved".
4. Change the real data pages later, when it suits.

The old data is never at risk, because steps 1 to 3 do not touch it. And "was it finished?" has a simple answer: the commit record is there, or it is not.

After a crash, the database reads the log from the start and repeats the changes of every transaction that has a commit record. This is called **redo**. Changes without a commit are ignored.

It is also faster than it looks. A transaction that changes five pages in five places needs only one forced write, at the end of one file.

### Work it by hand

Fern stock is 10 in the data file. This is the log when the power fails:

| # | Record |
|---|---|
| 1 | T1 begin |
| 2 | T1 set stock = 8 |
| 3 | T1 commit |
| 4 | T2 begin |
| 5 | T2 set stock = 5 |

![A log with one committed and one unfinished transaction, and what recovery does with each](../images/wal-recovery.svg)

T1 has a commit, so we set the stock to 8. T2 has none, so we skip it. **Recovery gives 8.** The buyer in T2 was never told "saved".

What if the power fails again *during* recovery? We start over, set the stock to 8 a second time, and it is still 8.

That works because the record holds the **new value**, not the difference. Suppose record 2 said "take 2 off". If the data page had already been written with 8, the redo would make it 6. Replaying twice from 10 would also give 6. This is idempotence from lesson 3.6 again, now inside the database. (Real databases may log smaller changes, but then each page has to remember which log records it already contains.)

## 3. What "on disk" means

When Python runs `f.write(data)`, the data is probably not on the disk. It passes through three places:

| Where the bytes are | Moved on by | Lost if the program dies | Lost if the power fails |
|---|---|---|---|
| Python's buffer | `f.flush()` | yes | yes |
| The operating system's memory | `os.fsync(f.fileno())` | no | yes |
| The disk | | no | no |

Python's documentation [asks for both calls, in this order](https://docs.python.org/3/library/os.html#os.fsync). A log without `fsync` passes every test in which you kill the program, and can lose "saved" orders in a real power cut.

`fsync` is slow compared with writing to memory, because it has to wait for the device. That is why loading rows in batches is quicker than committing each one. When many small transactions run together, Postgres can [cover several of them with one fsync](https://www.postgresql.org/docs/current/wal-intro.html).

Even the disk can mislead you, because some drives report "done" while data is still in their own cache. On macOS, SQLite has a separate setting, [`PRAGMA fullfsync`](https://sqlite.org/pragma.html#pragma_fullfsync), for a stronger kind of sync. It is off by default. (Pages checked 23 December 2026.)

## 4. Build it

Our store keeps names and values, such as `fern` and `8`. One program writes at a time, so records do not need a transaction number.

### A record that knows whether it is whole

The last record in the log may itself be cut off. So each record carries its length and a **checksum**, a number calculated from its bytes. If the bytes change, the number almost surely no longer fits.

```python
HEADER = struct.Struct(">II")          # length of the body, CRC-32 of the body

def encode(record):
    body = json.dumps(record).encode()
    return HEADER.pack(len(body), zlib.crc32(body)) + body

def read_records(data):
    pos = 0
    while pos + HEADER.size <= len(data):
        length, crc = HEADER.unpack_from(data, pos)
        body = data[pos + HEADER.size:pos + HEADER.size + length]
        if length == 0 or len(body) < length or zlib.crc32(body) != crc:
            return
        pos += HEADER.size + length
        yield json.loads(body), pos
```

Why `length == 0`? After a crash a file can end in a run of zero bytes, when it had grown but its content had not arrived. Eight zeros read as "length 0, checksum 0", and the CRC-32 of nothing is 0. So the checksum *matches*. Without that small test, the reader accepts an empty record and then fails to parse it.

### Recovery

```python
def recover(data, start=None):
    state, waiting, safe_end = dict(start or {}), {}, 0
    for record, end in read_records(data):
        if record["op"] == "begin":
            waiting = {}
        elif record["op"] == "set":
            waiting[record["key"]] = record["value"]
        elif record["op"] == "commit":
            state.update(waiting)
            waiting, safe_end = {}, end
    return state, safe_end
```

Changes sit in `waiting` until we meet the commit. Everything after `safe_end`, the end of the last commit, is unfinished or torn.

When the store opens, it recovers and then **cuts the log at `safe_end`**. Suppose we left the torn bytes there and added new transactions behind them. At the next start the reader would stop at the old torn record and never reach the new commits, although they are on disk.

### Commit

```python
def commit(self, changes):
    self.log.write(encode({"op": "begin"}))
    for key, value in changes.items():
        self.log.write(encode({"op": "set", "key": key, "value": value}))
    self.log.write(encode({"op": "commit"}))
    self._sync()                     # flush, then fsync
    self.state.update(changes)
```

If `_sync` raises an error, for example because the disk is full, do not carry on with this store. You no longer know what is in the file. Close it, open it again, and let recovery decide.

### Checkpoint

Without care, the log grows for ever. A **checkpoint** moves the state into the data file and empties the log. The order matters:

1. Write the full state to a *new* file and `fsync` it.
2. Rename it over the old data file with `os.replace`. Readers find the old file or the new one, never a mix. Sync the folder as well, so that the new name survives.
3. Only then empty the log.

What if we crash between 2 and 3? The new data file is in place and the old log is still there. Recovery replays the whole log on top of it. The records hold final values, so we end in the same state. Swap steps 2 and 3, and a crash between them loses everything since the last checkpoint.

## 5. The lab: cut the log at every byte

> Run it yourself: `python code/wal_lab.py`

**What is tested.** The lab commits three transactions and keeps the bytes of the log. Then it pretends that the power failed after byte 0, after byte 1, and so on to the end. For each cut it runs the recovery.

**What counts as right.** It is not enough to get *some* sensible state. For each cut we know exactly which transactions were completely on disk, so there is one right answer: the state after the last of them. The lab also runs recovery a second time on top of the first result, which must change nothing.

We test every possible cut, so there is no luck involved and no range to report.

**The comparison.** `recover_without_commits` applies every whole record at once. The checksum protects it from torn records, but it does not wait for the commit.

**How to read it.** `wrong` and `wrong when replayed twice` must both be 0. If not, print the first cut that fails, and look at which record it falls in. The last number counts the cuts at which the version without the commit rule shows a state that never existed for any user. It should be above 0. If it is 0, the test transactions are too simple to reveal the mistake, for example because each one makes a single change.

**What it cannot show.** A cut file is a tidy crash, where everything before the cut is perfect. The lab does not test whether `fsync` works on your disk, and it does not test damage in the *middle* of the log. If an old record goes bad, our reader stops there, and silently drops all later commits. A real system should raise an alarm in that case.

## 6. Two people at once

Now nobody crashes. Two buyers simply arrive together. There are 10 ferns. Ada buys 2 and Ben buys 3, so 5 should be left. The program reads the stock, calculates in Python, and writes the result:

| Time | Ada's program | Ben's program | Stock |
|---|---|---|---|
| 1 | reads 10 | | 10 |
| 2 | | reads 10 | 10 |
| 3 | writes 10 - 2 = 8 | | 8 |
| 4 | | writes 10 - 3 = 7 | **7** |

The stock says 7. If Ben writes first, it says 8. It never says 5. One sale has disappeared, which is why this is called a **lost update**. No error appears, and it needs two people close together in time, so ordinary tests miss it.

**Isolation** is the promise about what transactions see of each other. The perfect version is called **serializable**: the result is the same as if the transactions had run one after another, in some order. Either order gives 5. Since 7 and 8 match no order, this result is not serializable.

Perfect isolation costs waiting or repeated work, so databases also offer weaker levels, and often a weaker one is the default.

### Four ways to fix the lost update

**1. Let the database do the sum.**

```sql
UPDATE stock SET on_hand = on_hand - 3
WHERE product_id = 10 AND on_hand >= 3;
```

Reading and writing are now one statement. In Postgres, Ben's UPDATE waits for Ada's to finish, [then looks at the new version of the row](https://www.postgresql.org/docs/current/transaction-iso.html), checks the WHERE again and continues from 8. The result is 5. Use this whenever the change fits in one statement. Then check `rowcount`, as in lesson 3.6.

**2. Lock the row first.** If you need Python in between, say so when you read:

```sql
BEGIN;
SELECT on_hand FROM stock WHERE product_id = 10 FOR UPDATE;
-- decide in Python, then UPDATE
COMMIT;
```

Ben's SELECT waits until Ada commits. The price is waiting. There is also the danger of a **deadlock**: Ada holds the fern and wants the pot, while Ben holds the pot and wants the fern. Neither can go on. Postgres notices and stops one of them. Avoid it by always locking in the same order, for example by product number. (SQLite has no FOR UPDATE.)

**3. Notice the conflict and start again.** With the level REPEATABLE READ, Postgres refuses the second write with an error. The program must then repeat the *whole* transaction, including the read.

**4. Check a version yourself.** Write `UPDATE ... WHERE product_id = 10 AND version = 7`. If `rowcount` is 0, somebody was faster, so read again. This works even when a person looks at a form for ten minutes between reading and saving, when no lock should be held.

## 7. Snapshots, and what they miss

Many databases keep several versions of a row, so that readers need not wait. When a transaction starts, it gets a **snapshot**: it sees everything that was committed by then, and nothing later. A long report sees one consistent moment while sales go on.

Here is the core of our toy version. `versions` holds `(time, value)` pairs for each key.

```python
def read(self, tx, key):
    tx["read"].add(key)
    if key in tx["writes"]:
        return tx["writes"][key]
    return [value for time, value in self.versions[key] if time <= tx["start"]][-1]

def commit(self, tx, check_reads=False):
    watched = set(tx["writes"]) | (tx["read"] if check_reads else set())
    for key in watched:
        if self.versions[key][-1][0] > tx["start"]:
            raise Conflict(key)
    self.now += 1
    for key, value in tx["writes"].items():
        self.versions[key].append((self.now, value))
```

At commit we ask: has anybody changed a key that I am writing, since I started? If so, refuse. That stops the lost update, because both buyers write the same key.

### Write skew

Now a rule about two rows. Somebody with a key must always be on duty at the shop. Ada and Ben are both on duty, and both want to go home:

| Time | Ada | Ben |
|---|---|---|
| 1 | counts keyholders on duty: 2 | |
| 2 | | counts keyholders on duty: 2 |
| 3 | "one will remain", sets **Ada** off duty | |
| 4 | | "one will remain", sets **Ben** off duty |
| 5 | commits | commits |

Nobody is on duty. Each transaction was correct alone. They wrote *different* rows, so the check for write conflicts finds nothing. This is **write skew**: each decision rests on something that the other one changed. In any one-after-another order, the second person would have counted 1 and stayed.

The repair in our toy store is `check_reads=True`. It also asks whether anything I *read* has changed. Why is that enough here? If all that I read is still the same at commit, then my transaction would have done exactly the same had it started and finished in this very moment. So it fits into a one-after-another order.

The lab runs both versions. Without the check, look for 0 on duty and nothing refused. With it, one person should be refused and one should remain. Our toy only watches keys that it read. It would miss a *new* row that somebody adds, such as a third keyholder. Real databases need extra work for that.

### The levels in Postgres

From the [Postgres documentation](https://www.postgresql.org/docs/current/transaction-iso.html), checked 23 December 2026:

| Level | You see | Read in Python, then write | Write skew |
|---|---|---|---|
| READ COMMITTED (default) | what was committed when each *statement* began | can lose an update | possible |
| REPEATABLE READ | one snapshot for the whole transaction | error, start again | possible |
| SERIALIZABLE | one snapshot, and dangerous patterns are watched | error, start again | error, start again |

First, the default allows the lost update, so BEGIN and COMMIT alone did not save Ben's sale. Second, the two stricter levels report errors in normal use. If your code cannot repeat a transaction, do not turn them on. The level names differ in meaning between databases, so read the page for yours.

## 8. The real thing: SQLite

SQLite's default is the opposite trick, a **rollback journal**. It saves the *old* pages in a second file, then changes the database file directly. After a crash it puts the old pages back. The other method is what we built, and you turn it on once per database file:

```sql
PRAGMA journal_mode = WAL;
```

SQLite then appends whole changed pages to a file ending in `-wal`, each with a checksum. It runs a checkpoint when that file [reaches about 1,000 pages](https://sqlite.org/wal.html). Readers can go on while one writer works. There is still only one writer at a time.

One setting deserves care. In WAL mode with `PRAGMA synchronous = NORMAL`, SQLite does not sync at every commit. The file stays healthy, but [a power cut can take back the last commits](https://sqlite.org/pragma.html#pragma_synchronous). That is fine for a cache and wrong for payments. `FULL` keeps them.

### Two kinds of BEGIN

A plain `BEGIN` does not reserve anything. If your first statement is a SELECT, you become a reader with a snapshot. When you later try to write, and somebody else has committed in the meantime, SQLite refuses with "database is locked" (its code is `SQLITE_BUSY_SNAPSHOT`). Repeating the UPDATE will not help, because your snapshot is still old. You must roll back and begin again.

`BEGIN IMMEDIATE` takes the writer's turn at the start. If somebody else has it, you wait *before* you have read anything. Then you read fresh values. Use it for every transaction that will write. That is why the function `place_order` from lesson 3.6, which saves an order and takes the plants out of stock, uses it.

The lab lets the two buyers meet in a real SQLite file in four ways:

| Method | What to look for |
|---|---|
| read, then write, without a transaction | the final stock is not 5, and there is no error |
| one statement | 5, no error |
| `BEGIN` | B gets an error at its *write*, starts again, and the stock is right |
| `BEGIN IMMEDIATE` | B gets an error at its *BEGIN*, starts again, and the stock is right |

We set `timeout=0`, so that you see the error at once. Normally Python [waits up to five seconds](https://docs.python.org/3/library/sqlite3.html#sqlite3.connect) for a lock.

SQLite's developers fixed a rare fault in March 2026 that could [damage a WAL database](https://sqlite.org/wal.html#walresetbug) when two connections write or checkpoint at the same instant. It is fixed from version 3.51.3, with fixes for some older versions. Check yours with `python -c "import sqlite3; print(sqlite3.sqlite_version)"`. (SQLite pages checked 23 December 2026.)

## 9. Where it breaks

**The log is not a backup.** It protects against a crash. It does not protect against a broken disk or a DELETE without WHERE.

**Forgotten transactions.** A report that stays open for hours holds on to an old snapshot. In SQLite the checkpoint cannot finish, and the `-wal` file grows.

**Copying the file.** If you copy only `shop.db` while its `-wal` file holds newer commits, the copy lacks them. Use the database's own backup command.

**Retries that all come back together.** Programs that fail and retry at once collide again. Lesson 1.29 (Calling an API that fails) shows how to spread them out.

## Exercises

**1. By hand.** The data file has stock 20. The log holds: T1 begin, T1 set 18, T2 begin, T2 set 15, T2 commit, and then the power fails. The records carry transaction numbers. What is the stock after recovery? (Answer: 15. T2 has a commit. T1 has none and is ignored.)

**2. By hand.** Stock is 10. Three programs each read 10, then sell 1, 2 and 4 and write their own result. Which final values are possible, and which is right? (Answer: 9, 8 or 6, depending on who writes last. The right one is 3.)

**3. Break the store.** Remove the line `self.log.truncate(safe_end)`. Write a test in which this loses a committed transaction. (Answer: commit once, append half a record by hand, open the store, commit again, close, and open it once more. The second commit is missing.)

**4. Flip bytes.** Instead of cutting the log, change one byte at a time and recover. What must be true of every result, and what can no longer be true? (Answer: each result should be a committed state, but not always the latest one. Damage in an early record also hides the good commits after it.)

**5. Harder.** Give `SnapshotStore` a test for the lost update: two buyers read 10 and write 8 and 7. Then write a `run_again(db, work)` function that repeats `work` after a `Conflict`, at most five times. Check that the final stock is 5. Why must `work` contain the read?

## Check yourself

<details>
<summary>Your store survives <code>kill -9</code> in every test. Is it safe against a power cut?</summary>

Not proven. When only the program dies, the operating system still has the bytes and writes them. Only `fsync` protects against losing power.
</details>

<details>
<summary>Two web requests read a counter, add 1 in Python and save, each inside BEGIN and COMMIT in Postgres. Is that safe?</summary>

No. At the default level both can read the same value, and one update is lost. Use `SET n = n + 1`, a lock with FOR UPDATE, or a stricter level with a retry.
</details>

<details>
<summary>Why does a snapshot not prevent write skew?</summary>

Both transactions read the same old state and then write different rows. No row is written twice, so there is no write conflict to notice.
</details>

## Summary

- Write changes to a log, add a commit record, force it to disk, and only then say "saved".
- Recovery replays what has a commit and drops the rest. Logging new values makes the replay harmless.
- Read, calculate and write is a lost update waiting to happen. Prefer one UPDATE statement.
- A snapshot gives readers a steady view, but it allows write skew. Only a serializable level, or a lock on what you read, stops that.
- Stricter levels report conflicts, so your code must be able to repeat the whole transaction.

**Next: [3.22 Loading Only What Changed](22-incremental-loading-and-cdc.md).** A database writes every change to a log first. Next we use such a log to copy only what changed, and find out how "rows newer than last time" loses orders without an error.

## Further reading

- [SQLite: Write-Ahead Logging](https://sqlite.org/wal.html).
- [SQLite: Atomic Commit](https://sqlite.org/atomiccommit.html). The rollback journal, step by step.
- [PostgreSQL: Transaction Isolation](https://www.postgresql.org/docs/current/transaction-iso.html).
- [Berenson and others, *A Critique of ANSI SQL Isolation Levels*](https://arxiv.org/abs/cs/0701157) (1995).
