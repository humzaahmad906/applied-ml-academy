# 3.31 Table Formats: Files That Act Like a Table

A database protects you when a program stops halfway, or when two people write at once (lessons [3.6](../beginner/06-writing-and-transactions.md) and [3.21](21-write-ahead-log-and-isolation.md)). Then we moved the data into folders of Parquet files, because they are cheap and many tools can read them. We lost that protection on the way.

A **table format** gives it back. It is a set of rules for small extra files that say which data files belong to the table right now. Apache Iceberg and Delta Lake are the two best-known ones. We will build a small one, break it on purpose, and use it to answer a question that catches many teams: when we delete a person, is the person really gone?

By the end you will be able to:

- explain how a snapshot lets people read while others write
- commit a change with one atomic step, and say why two writers also need a check
- choose between copy-on-write and merge-on-read
- keep a table healthy with compaction and expiry
- remove a person's data from every file, and check it

**You need:** transactions (lesson 3.6) and column files (lesson [3.28](28-column-files.md)). **Time:** about 2 hours with the lab.

The code is in [`code/snapshots_lab.py`](../code/snapshots_lab.py). It needs only Python, on macOS or Linux.

## 1. The problem: reading a folder that is changing

Mossgate Plants keeps its orders in a folder of 10 files. A nightly job corrects some orders by writing new files and deleting the old ones. It has replaced 5 of the 10 when the finance report starts.

The report lists the files, then reads them. Depending on the moment, it can see

- 5 new files and 5 old ones, so half the corrections are missing
- a new file **and** the old file it replaces, so those orders count twice
- a file in the list that is gone when it tries to open it, so it crashes

The crash is the best of the three, because somebody notices. And if the job itself dies at that point, the folder stays half changed.

The fault is that **the folder listing is the definition of the table.** Anything that appears in the folder is in the table, finished or not. We need another definition.

## 2. The idea: a list of files, and one pointer

Three rules fix it.

1. **Data files never change.** To change a row, write a new file.
2. **A table is a list of files, not a folder.** The list is written down in a small metadata file. One such list is a **snapshot**: the whole table at one moment.
3. **One pointer names the current metadata.** Moving that pointer is the commit.

A writer can now take all the time it needs. It writes data files and new metadata, and no reader knows about them. Then it moves the pointer, in one step that either happens or does not. That is called an **atomic** step.

A reader looks at the pointer once, at the start, and uses that list until it is done. If a commit comes in the middle, the reader finishes on the old snapshot, whose files are all still there. It never waits and never sees a mixture.

### Work one out by hand

File A holds orders 1 to 100. That is snapshot 1. We add orders 101 to 200 in file B, which gives snapshot 2. Then a customer asks us to delete order 150.

File B cannot change. So we write a new file B' with the other 99 rows of B, and make a new list:

| Snapshot | Files | Rows |
|---|---|---|
| 1 | A | 100 |
| 2 | A, B | 200 |
| 3 | A, B' | 199 |

![Three snapshots that share files, with the pointer on snapshot 3](../images/snapshots-and-files.svg)

File A was never copied. Snapshots share the files that did not change, so a new snapshot costs only what is new.

Snapshot 2 still exists, so we can ask what the table looked like before the delete. This is called **time travel**. After a bad job, you can go back to the last good snapshot. It is not a backup: snapshots share files, so losing file A damages all three.

The price is on disk: A, B and B' hold $100 + 100 + 99 = 299$ rows for a table of 199.

## 3. Two ways to delete one row

What we did is **copy-on-write**: copy the file without the row. Reading stays simple and writing is expensive. Suppose data files are 512 MiB, and today's 200 corrections fall into 200 different files. Then we rewrite

$$
200 \times 512\ \text{MiB} = 102{,}400\ \text{MiB} = 100\ \text{GiB}
$$

to change 200 rows.

The other way is **merge-on-read**. Keep B as it is, and add a small note: "in B, position 49 is deleted". Positions count from 0, so order 101 is at 0 and order 150 at $150 - 101 = 49$. Snapshot 3 is then A, B and the note. Every reader must read B and skip position 49.

| | Copy-on-write | Merge-on-read |
|---|---|---|
| Cost of a small change | rewrite whole files | write a small note |
| Extra cost of a read | none | read the notes and skip rows |
| Good for | a few large batches, many readers | many small changes |

If a table is changed once a night and read all day, choose copy-on-write. If it gets changes every minute, as from the change capture of lesson [3.22](22-incremental-loading-and-cdc.md), merge-on-read saves a lot of rewriting. But the notes pile up, and reading gets slower until somebody cleans up.

## 4. Two writers at once

Snapshot 3 is current. Writers X and Y both read the pointer and see 3. Both prepare a snapshot 4 with their own new file:

- X builds `A, B', X1` and moves the pointer
- Y builds `A, B', Y1` and moves the pointer

Each step was atomic, and X's orders are gone. There is no error, and both writers were told that they succeeded. This is the lost update of lesson 3.21 in a new place. **An atomic move is not enough. It must be "move the pointer to mine, but only if it still points at the version I started from".**

So Y's move must fail. Y then looks at the new snapshot 4 and tries again with `A, B', X1, Y1` as snapshot 5. Its file Y1 is already written and can be used again, so the second try is cheap.

This is **optimistic** control: work without a lock, check at the end, and repeat if somebody was faster. It suits big tables, where commits are rare and the work before them is long.

**Can Y always try again?** It depends on what Y was doing:

- **Appending** is safe. Y's rows are right whatever X added.
- **Replacing or deleting rows** may not be. Y decided what to change by reading snapshot 3. If X has since added a row that Y should have replaced, Y must do its work again.
- **Compaction**, which merges small files, can go ahead if all the files it merged are still in the table. [Iceberg's page on reliability](https://iceberg.apache.org/docs/latest/reliability/) gives this example.

When two jobs change the same table, find out what your tool checks for each kind of write.

## 5. Build it

Our table is a folder with `data/` for rows (as JSON lines, to keep the code short), `meta/` for metadata, and a file `current` that holds the name of the newest metadata file. Every change ends in the same method:

```python
def _commit(self, change, base=None):
    """Add a snapshot. change turns the current file list into the new one."""
    with self._locked():
        snapshots = self.metadata()["snapshots"]
        current = snapshots[-1] if snapshots else {"id": 0, "files": []}
        if base is not None and current["id"] != base:
            raise Conflict(f"built on snapshot {base}, current is {current['id']}")
        new_id = current["id"] + 1
        snapshots.append({"id": new_id, "files": change(current["files"])})
        self._swap({"snapshots": snapshots})
        return new_id
```

The slow part, writing data, happens before this and outside the lock. The lock covers only the short part: read the current version, check it, write the metadata, move the pointer. Without it, somebody could commit between the check and the move.

`append` gives no `base`, because it can go on top of any version. `overwrite`, `delete` and `compact` name the snapshot they read, and start again on a `Conflict`. (That is stricter than the compaction rule above, and simpler.)

`_swap` moves the pointer like this:

```python
write_file(temporary, name)
os.replace(temporary, self.pointer)
```

[`os.replace`](https://docs.python.org/3/library/os.html#os.replace) puts one file in the place of another, in one atomic step. A reader finds the old name or the new one, never half a name. `write_file` flushes to disk first, for the reason we met in lesson 3.21: a pointer must not survive a power cut that its target did not.

In copy-on-write, a file without any matching row goes into the new list as it is:

```python
for entry in files:
    live = self._live(entry)
    stay = [row for row in live if not where(row)]
    if len(stay) == len(live):
        kept.append(entry)              # untouched files are reused
        continue
    if stay:
        kept.append(self._write_data(stay))
```

`table.overwrite(rows, where)` removes the old rows for which `where(row)` is true and adds the new ones, in **one** commit. A pipeline can replace a day with it, and run it twice without harm:

```python
table.overwrite(day_rows, where=lambda r: r["ordered_on"] == "2026-01-07")
```

## 6. The lab

> Run it yourself: `python code/snapshots_lab.py`

**Part 1: stop the writer at every step.** The table holds 100 rows. A second process adds one row, and is killed without any clean-up at one of four moments. Cover the right-hand columns and predict them first:

| The writer dies after | A reader sees | Left on disk |
|---|---|---|
| half a data file | old table | a broken file nobody mentions |
| the data file | old table | a good file nobody mentions |
| the new metadata | old table | unused data and metadata files |
| the pointer moved | new table | the old metadata |

The script stops with an error if a reader ever sees anything but the full old table or the full new one.

The last case hides a trap. The change **is** saved, but the writer died before it could say so. A scheduler sees a failed job and runs it again. With `append` the rows are now in the table twice, and the format cannot know that you did not want that. Use `overwrite` for a day, as in lesson [3.23](23-orchestration-and-backfills.md).

**Part 2: two writers.** First without the lock. Writer 1 is about to move the pointer when writer 2 commits its own row. Then writer 1 moves the pointer. Look at which order ids are left. Then, with the lock, two processes make 20 commits each at the same time. All 40 rows should be there, and the last snapshot should be number 40. If you see fewer, the check and the move are not one step.

**Part 3: a deleted person.** This searches every byte in the folder for one email address. Section 8 explains it.

## 7. Keeping the table healthy

Three jobs must run regularly, and somebody must own them.

**Compaction** merges small files. A job that commits one file a minute makes $60 \times 24 = 1{,}440$ files a day, and $1{,}440 \times 365 = 525{,}600$ a year. Each must be listed and opened, whatever its size. Merging each finished day into one file leaves 365. Compaction also applies the notes from merge-on-read. The rows before and after must be the same, which makes a good test.

**Expiry** forgets old snapshots, and then removes the files that only they used. If we expire snapshots 1 and 2 of our example, we compare their files with those of snapshot 3:

$$
\{A, B\} - \{A, B'\} = \{B\}
$$

Only B may go. After this you cannot travel back to snapshot 2, and a report that is still reading it fails. So keep snapshots longer than your longest query runs, and as long as you may need to undo a bad job.

**Removing orphans** deletes files that no snapshot mentions, such as those left by the crashes in the lab. But a writer that is still working has also written files that no snapshot mentions yet. To the clean-up they look the same. So only remove orphans that are older than any job can run. Iceberg waits 3 days by default, and [its maintenance page](https://iceberg.apache.org/docs/latest/maintenance/) warns that too short a time might corrupt the table.

## 8. Is the deleted person really gone?

A customer asks you to erase their data. In the European Union this is a right under [Article 17 of the GDPR](https://gdpr-info.eu/art-17-gdpr/), with conditions and exceptions. (What applies to you is a question for a lawyer.) You run a `DELETE`, and the customer no longer appears in any query. Now look at the files.

**With copy-on-write**, B' does not contain order 150. But B still does, because snapshot 2 needs it. Anyone who asks for snapshot 2 gets the row back. It is gone only when snapshot 2 has expired **and** B has been removed.

**With merge-on-read** it is worse. The *current* snapshot is made of A, B and a note. You can expire every old snapshot and row 150 stays, because file B is still in use. You must first rewrite B without the row, and only then expire the snapshots that use the old B.

So the order matters:

1. delete the rows
2. rewrite the files that held them (copy-on-write has already done it)
3. expire every snapshot from before step 2
4. remove orphans, since a crashed job may have left a copy
5. search the files, and keep the result

Part 3 of the lab does a merge-on-read delete, then expires, compacts and expires again. After each step it lists the files that still contain the address. Before you run it, say after which step the list should become empty. If you chose the first expiry, read the paragraph on merge-on-read again.

Two more places are easy to forget.

**The metadata itself.** To skip files, formats store the smallest and largest value of a column for each file. If a column holds email addresses, a real address may be written there. It goes only when the old metadata goes.

**Everything outside the table.** Raw exports, tables built from this one, backups, logs, message queues, old versions kept by the storage service. No table format knows about them, so you need a list of every place personal data goes. One design makes it shorter: keep names, emails and addresses in one small table, and only a customer number everywhere else.

## 9. When the columns change

Files never change, but tables do. Suppose file A was written with a column `city`, and later somebody renames it to `town`. If the format matches columns **by name**, file A has no `town`, and all old rows show an empty value.

The opposite is worse. Drop `city`, and a month later add a new column `city` that means the delivery city. By name, the old files fill it with the old values. There is no error, and the data is wrong.

So Iceberg gives each column a number, and a new column always gets a new one:

| Step | Table says | File A says | Reading A gives |
|---|---|---|---|
| start | 3 = `city` | 3 = `city` | the values |
| rename | 3 = `town` | 3 = `city` | the values, under the new name |
| drop, then add | 7 = `city` | 3 = `city` | empty, which is correct |

No data file is rewritten. Whether a change is fair to the people who use the table is a matter for lesson [3.24](24-data-quality-and-contracts.md).

## 10. The real tools

[Iceberg's specification](https://iceberg.apache.org/spec/) uses the same ideas with more levels. In versions 1 to 3, a metadata file lists the snapshots, each snapshot has a **manifest list**, and that names **manifests**, which list data files with their statistics. A small commit writes a new manifest and reuses the others, where our toy copies the full list each time. A query can skip a whole manifest without opening it.

Versions 1, 2 and 3 are complete. Version 4 is still a draft (checked 25 December 2026). In that draft, one **root manifest** for each snapshot takes the place of the manifest list. It may name data files directly, so a small commit can do without a separate manifest. Version 2 brought deletes of single rows. In version 3, new notes about deleted positions are **deletion vectors**, compact bitmaps with at most one for each data file.

The pointer usually lives in a **catalog**, a service that swaps it with exactly our check. A renamed file, as in our toy, is not enough in shared storage: the specification calls that scheme unsafe in object stores and has deprecated it. So choosing Iceberg also means choosing a catalog.

### Which catalog?

A catalog does three jobs. It knows the names of all tables, it moves the pointers, and it is the natural place to decide who may open what. The second job has a consequence: **a table must have exactly one catalog that moves its pointer.** Register the same files in two, and each checks only its own. Both writers of section 4 then succeed, and the table has two histories.

Ask first which engines must *write*. Iceberg defines a [REST protocol](https://iceberg.apache.org/rest-catalog-spec/), so that any engine can speak to any catalog that follows it. Some you will meet (checked 23 December 2026):

- **[Apache Polaris](https://polaris.apache.org/)**: open source, speaks the REST protocol, and you run it yourself.
- **[AWS Glue Data Catalog](https://docs.aws.amazon.com/glue/latest/dg/catalog-and-crawler.html)**: nothing to run, and Athena, EMR and Redshift read their table definitions from it. A natural choice inside AWS.
- **Unity Catalog** of Databricks: also [speaks the REST protocol](https://docs.databricks.com/aws/en/external-access/iceberg). Read the table on that page before you decide. Outside engines can write to its managed Iceberg tables, but only read its Delta tables.

Changing the catalog later means that every job must learn a new address, so choose it with more care than the format.

In Spark, erasing a person from a merge-on-read table looks like this, with commands from [Iceberg's procedures page](https://iceberg.apache.org/docs/latest/spark-procedures/). The time must be later than the rewrite:

```sql
DELETE FROM cat.shop.orders WHERE customer_id = 42;

CALL cat.system.rewrite_data_files(
  table => 'shop.orders',
  options => map('delete-file-threshold', '1'));

CALL cat.system.expire_snapshots(
  table => 'shop.orders',
  older_than => TIMESTAMP '2026-12-23 10:00:00',
  retain_last => 1);
```

Look at the option in the middle. By default the rewrite picks files by their size, by how many there are, or when at least 30% of their rows are deleted. A large file with one deleted row may meet none of these, so the rewrite could leave the person in the file without any error. That is why step 5, the search, is not optional.

**Delta Lake** solves the same problems with other parts:

| | Iceberg | Delta Lake |
|---|---|---|
| Merge small files | `rewrite_data_files` | `OPTIMIZE` |
| Rewrite files with deleted rows | the same, with the option above | `REORG TABLE ... APPLY (PURGE)` |
| Remove old files | `expire_snapshots`, 5 days by default | `VACUUM`, 7 days by default |

(Defaults from the page above and the [Delta utility page](https://docs.delta.io/latest/delta-utility.html), checked 23 December 2026.) To choose, ask which one all your engines can **write**, not only read, and who will run the catalog and the clean-up.

### Two more: Hudi and DuckLake

**Apache Hudi** starts from a different question: *where is order 150?* In section 3, a change to 200 orders first has to find the 200 files that hold them. The smallest and largest values help only if the files are sorted by order. If they are not, every file is a suspect. Hudi keeps an [index](https://hudi.apache.org/docs/indexes) from each record key to its group of files, so it goes straight there. The price is that the index must be stored and kept up to date with every write. It is worth a look when changes to single rows arrive all day long, as from change capture.

**DuckLake** questions the small metadata files. A catalog already needs a database to move the pointer safely, so why not keep the whole list of files there? In DuckLake the data stays in Parquet, and [all metadata is in SQL tables](https://ducklake.select/manifesto/). A commit is an ordinary database transaction. That also covers several tables at once, which our design cannot do (section 11). For one person the database can be a DuckDB file, and for a team [PostgreSQL is advised](https://ducklake.select/docs/stable/duckdb/usage/choosing_a_catalog_database). You must back up that database: without it, the Parquet files are a pile with no list. The stable version was [1.1](https://ducklake.select/docs/stable/) on 23 December 2026, which needs DuckDB 2.0 or later. It is young, so check that every engine you use can read it.

![Iceberg 1 to 3 with a chain of small files, the draft of version 4 with a root manifest, and DuckLake with tables in a SQL database](../images/where-the-list-lives.svg)

The bottom row never changes: the formats differ only in where they keep the list.

**Do you need one at all?** Often not. If one job writes and the data fits on one machine, DuckDB or Postgres gives you transactions with less to maintain. If you only ever add daily files, a plain partitioned folder may do. Take a table format when several tools must read and write the same large table, or when you must change rows in it.

## 11. Where it breaks

**Somebody works around the format.** A colleague copies a file into `data/`, and nothing happens, because no list mentions it. Or they delete an "old" file to save space, and the current snapshot can no longer be read. Everyone must go through the format.

**Changes across tables.** In our design a snapshot covers one table. If a job updates orders and then items, a reader can see new orders with old items. Let readers wait until the job has marked the day as complete.

## Exercises

**1. By hand.** Files A, B and C hold 100 rows each. You delete one row in B and one in C with copy-on-write, in one commit. How many files are on disk, how many rows do they hold, and which files can go once the older snapshots expire? (Answer: 5 files, A, B, C, B' and C', with $300 + 99 + 99 = 498$ rows. B and C can go.)

**2. By hand.** The same delete with merge-on-read. How many rows are in the data files, and which can go after expiry? (Answer: 300, and none. The current snapshot still uses A, B and C.)

**3. Two writers.** Snapshot 7 holds files P and Q. Writer X deletes a row in Q with copy-on-write. Writer Y compacts P and Q into R. Both started from 7, and X commits first. May Y commit R? (Answer: no. Q is no longer in the table, and R still contains the deleted row. Y must start again from P and Q'.)

**4. Add rollback.** Write `Table.rollback(snapshot)`. Make it a **new** snapshot with the old file list. Why is that safer than removing the later ones? (Answer: nothing is lost, and the rollback can itself be undone.)

**5. Harder.** Change `compact` to the looser rule of section 4: commit if every file it merged is still in the table with the same deleted positions, and keep files added meanwhile. Test it with an append in the middle, using `hook`.

## Check yourself

<details>
<summary>A reader started before a commit. What does it see, and why?</summary>

The old snapshot, completely. It read the pointer once and uses that list. Files never change, and the old ones stay until expiry.
</details>

<details>
<summary>Moving the pointer is atomic. Why can a commit still be lost?</summary>

Two writers can start from the same version, and the second list replaces the first. The move must also check that the pointer still names the version the writer started from.
</details>

<details>
<summary>You deleted a customer with merge-on-read and expired all old snapshots. Is the data gone?</summary>

No. The current snapshot still uses the old data file and only skips the row. Rewrite the file, expire the snapshots from before the rewrite, then search the files.
</details>

## Summary

- In a plain folder, the listing defines the table, so readers can see half a change.
- A table format makes the table a list of files that never change. Moving one pointer is the commit.
- The move must check the starting version, or one of two writers is lost.
- Copy-on-write makes writing expensive. Merge-on-read makes reading expensive, until you compact.
- A deleted row stays on disk until its file is rewritten, the old snapshots have expired and the old file is removed.

**Next: [3.32 Who May See It, and Getting It Back](32-access-and-backups.md).** You can now change a table and go back to an older version of it. Next we decide who may read the data, and make sure that we can get it back when it is gone.

## Further reading

- [Apache Iceberg specification](https://iceberg.apache.org/spec/). Read the overview and the part on optimistic concurrency.
- [Delta Lake: deletion vectors](https://docs.delta.io/latest/delta-deletion-vectors.html). Says plainly that deleted data can remain in old files, and how to remove it.
