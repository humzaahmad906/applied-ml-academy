# 3.33 Shipping a Pipeline

Here is an example. On Friday at 17:00 somebody corrects a column name directly in the running job. `total` was a poor name, `sales_pence` is a good one, and the code is right. On Monday the sales report is empty, because the report still reads `total`.

Nobody kept Thursday's version, so there is nothing to compare with. And nobody knows which nights ran with which code.

The new name was not the mistake. The mistake was that a change went from one head straight into the numbers that others read. This lesson is about the way in between.

By the end you will be able to:

- keep development and production apart, with the same code in both
- put four gates before a merge, and say which fault each gate can see
- rename a column while other people go on reading the table
- find the days that ran with a bad version, and repair them
- write a release that one person can take back

**You need:** models and tests ([3.20](20-sql-models-and-tests.md)), loads that can run again ([3.23](23-orchestration-and-backfills.md)) and contracts ([3.24](24-data-quality-and-contracts.md)). From course 1: pull requests ([1.17](../../01-python-software-engineering/beginner/17-github-and-pull-requests.md)), tests ([1.19](../../01-python-software-engineering/beginner/19-tests.md)) and automatic checks ([1.22](../../01-python-software-engineering/intermediate/22-automatic-checks.md)). **Time:** about 2 hours with the lab.

The code is in [`code/ship_lab.py`](../code/ship_lab.py). It needs only Python and SQLite.

## 1. Same code, other settings

**Production** is the place whose tables other people read. **Development** is the place where you may break things. If the two run different code, a test in one says nothing about the other. So they run the same code and differ only in their settings:

```python
SETTINGS = {
    "dev": {"database": "dev.db", "folder": "out/dev",
            "password_from": "SHOP_DEV_PASSWORD", "hosts": None},
    "prod": {"database": "prod.db", "folder": "out/prod",
             "password_from": "SHOP_PROD_PASSWORD", "hosts": ("jobs-1",)},
}
```

The settings hold the *name* of an environment variable, never the password ([lesson 1.23](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md)). An `if env == "prod"` inside the job gives you two programs again, and one of them is never tested.

**Only the job writes to production.** Not a laptop, not a person with a good reason. Then every change of the data comes from code that is in git. A small check at the start stops the honest mistake, a terminal that still has yesterday's settings:

```python
def refuse_laptop(chosen, host):
    if chosen["hosts"] is not None and host not in chosen["hosts"]:
        raise PermissionError(f"{chosen['env']} settings on {host}: only the job may write there")
```

It is a reminder and not a lock, because anybody can delete two lines. The lock is that your own role may not write there, and that the production password is not on your laptop ([lesson 3.32](32-access-and-backups.md)).

**What does development read?** A full copy of production looks attractive, and it puts the addresses of all customers on every laptop. Use invented data, or a sample in which the private columns are masked. Invented data has one more advantage: you can plant the odd cases, such as the guest, the cancelled order and the order with two payments.

## 2. Four gates before a merge

Our job writes one row for each day and city into `daily_sales`, with the columns `day`, `city`, `orders` and `total`. It replaces one day at a time. A change to it passes four gates. Each one sees something that the others cannot.

**Gate 1: static checks.** Read the code without starting it. Can Python parse it, and is every name known? This takes seconds.

**Gate 2: tests on a tiny shop.** Run the job on the six orders of our small shop. We know the answer by hand:

| Day | City | Orders | Total |
|---|---|---|---|
| 5 January | London | 1 | 2900 |
| 7 January | Leeds | 1 | 2500 |
| 7 January | London | 1 | 800 |
| 12 January | London | 1 | 3000 |
| 12 January | guest | 1 | 2400 |

The sum is $2900 + 2500 + 800 + 3000 + 2400 = 11600$. The cancelled order of 9 January has no row. The gate also checks the **promised columns**: the list of names that the contract of the table gives to its readers. A new column is fine. A missing one is a complaint.

**Gate 3: the same day twice.** Run each day once in one database and twice in another. The two tables must be equal. This tests the promise of lesson 3.23 and needs no expected numbers.

**Gate 4: a shadow run.** Let the old and the new code run on the same *real* days. They write to two different places, and only the old one is read. Then compare the two results row by row.

The comparison is the most useful function of this lesson. In short:

```python
def compare_runs(old, new, key):
    left = {tuple(row[k] for k in key): row for row in old}
    right = {tuple(row[k] for k in key): row for row in new}
    columns = [c for c in old[0] if c not in key]
    return {
        "only_old": sorted(left.keys() - right.keys()),
        "only_new": sorted(right.keys() - left.keys()),
        "changed": sorted(k for k in left.keys() & right.keys()
                          if any(left[k][c] != right[k].get(c) for c in columns)),
        "difference": {c: sum(r.get(c) or 0 for r in new) - sum(r[c] or 0 for r in old)
                       for c in columns},
    }
```

The version in the script also stops if the key repeats, because a dictionary would hide that. The columns of the *old* rows decide: an added column is not reported, a dropped one is, in every row.

**By hand.** Suppose the shop's system writes order 104 as `PAID`. The old code compares `LOWER(status)` with `'paid'`, and the new code was "tidied" to `status = 'paid'`. The old run has all five rows. In the new run, London on 12 January is missing, because order 104 was its only order. So `only_old` has one key, `only_new` and `changed` are empty, and the difference of the totals is $8600 - 11600 = -3000$.

If one row is 500 too high and another 500 too low, the difference is 0. Read the lists of rows first and the totals second, as in lesson 3.20.

## 3. Which gate sees what?

Here are six changes that somebody might propose. Cover the right column, and write down for each one the **first** gate that stops it.

| Change | Stopped by |
|---|---|
| a Python name that does not exist | gate 1 |
| a wrong column name inside an SQL string | gate 2 |
| a join on a key that repeats | gate 2 |
| a published column gets a new name | gate 2, the promised columns |
| INSERT without DELETE | gate 3 |
| `status = 'paid'`, but real data also has `PAID` | gate 4 |

**The wrong column.** To Python, SQL is a piece of text. Gate 1 cannot look inside, and gate 2 finds the mistake because the database does.

**The join.** The change joins `payments`. Order 100 has two payments, 2000 and 900, so its items count twice. London on 5 January becomes $2 \times 2900 = 5800$. Gate 2 sees it only because the tiny shop has such an order.

**The new name.** The test database is created from the new code, so the table has the new column and the insert works. Only the list of promised columns knows that somebody reads the old name.

**INSERT without DELETE.** One run gives the right five rows. Two runs give ten. Gate 1 runs nothing, gates 2 and 4 run each day once, and none of them sees it. A key on `(day, city)` in the table would turn the silent doubling into an error, but also only on the second run.

**PAID.** The tiny shop was written by us, and we did not know that such rows exist. Only real data knows.

### The change that no gate sees

Suppose sales are counted on the day of the order, and finance means the day of the payment. The code does what we wanted, the tests expect what we wanted, the second run agrees with the first, and the old code had the same idea. All four gates are green. **A gate compares the code with what we believe.** Only a person who uses the number can say that the belief is wrong. So show them ten rows before you ship.

## 4. The checks in CI

A gate that a person must remember is not a gate (lesson 1.22). So the first three run on every pull request:

```yaml
name: pipeline
on: pull_request
permissions:
  contents: read
jobs:
  gates:
    runs-on: ubuntu-latest
    timeout-minutes: 10
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@1db35dd8eee11c5894872e0b383ae6c406cf738d # v10.4.0
        with:
          version: "0.14.0"
      - run: uv sync --locked                          # fixed versions
      - run: uv run ruff check                         # gate 1
      - run: uv run pytest                             # gate 2
      - run: uv run python code/ship_lab.py check v1   # the double run, in memory
```

We wrote this file from the documentation and have not run it. [Lesson 1.22](../../01-python-software-engineering/intermediate/22-automatic-checks.md) explains every line: the permissions, the long numbers behind `@`, `--locked`, and how to make the check *required*. The last line is the only new one. In your project it calls your own double run. It ends with exit code 1 if a gate complains, and that is all GitHub looks at. In the lab, gate 1 is a small check of our own that stands in for `ruff`.

**In a dbt project** (lesson 3.20) the CI job builds into a schema of its own (a named group of tables), and only what changed and what comes after it:

```bash
dbt build --select "state:modified+" --defer --state path/to/prod/artifacts
```

`state:modified` compares your project with [the manifest of an earlier version](https://docs.getdbt.com/reference/node-selection/methods), which you give with `--state`. The `+` adds everything downstream, and `--defer` reads the unchanged parents from production. We read this on 24 December 2026 and did not run it.

**Where does gate 4 run?** Not on a normal CI machine. It needs real rows, and the code in a pull request can do anything with the rows it gets. Run it next to production, with a role that may read the raw tables and write only to a `shadow` schema, after a person has read the code.

On GitHub you can put this behind an **environment**. An environment can [ask for an approval](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) before a job starts, allow only certain branches, and hold secrets that only its own jobs can read. Check your plan before you rely on it (read on 24 December 2026). In a private repository, environments and their secrets need Pro, Team or Enterprise. Asking for an approval needs more: on Free, Pro and Team it works only in public repositories.

## 5. What do we ship?

We ship one **image**: the code together with the exact versions of Python and all packages. Lessons [9.5](../../09-cloud-kubernetes/beginner/05-container-from-scratch.md) and [9.6](../../09-cloud-kubernetes/beginner/06-images.md) show what is inside. What the gates tested is then what runs at night. Otherwise a new release of a package can change your numbers while your code stands still.

The image has a version: the name of the **commit** it was built from. Each run writes it down, next to the day it loaded:

```python
with db:
    load(db, day)
    db.execute("INSERT INTO run_log VALUES (?, ?, ?)", (day, code_version, finished_at))
```

The log entry is in the **same transaction** as the data. Otherwise a crash between the two leaves a day whose version nobody knows. If one run rewrites several days, because an order came late, write one entry for each of them. Section 7 shows what this is worth.

## 6. Code and table never change in the same second

Back to the good idea of Friday: `total` should be called `sales_pence`. However fast you are, there is a moment between the change of the code and the change of the table. What happens in it?

| | Table has `total` | Table has `sales_pence` |
|---|---|---|
| **Old code** | works | fails |
| **New code** | fails | works |

If you change the code first, you stand in the lower left corner. If you change the table first, you stand in the upper right. There is no order that avoids both. The same table is true for each reader, and you do not control when the readers change.

The way out is a third state of the table, with **both columns**. Old code works with it, and so does new code. So we take small steps, and in each of them everything that runs can meet everything that exists:

![Add the new column, fill both, move the readers, remove the old column](../images/deploy-order.svg)

1. **Add** the column `sales_pence`. The old job goes on writing `total`, and the new column stays empty.
2. **Fill both.** Release a job that writes both columns. *Then* fill the old rows with `sales_pence = total`, and check that the two are equal in every row.
3. **Move the readers**, one after the other. Lineage (lesson 3.20) tells you who they are.
4. **Remove.** When nobody has read `total` for a while, release a job that no longer writes it. After that, drop the column.

The order inside step 2 matters. If you fill the old rows first and release the job a day later, the night in between is written by the old job, and its rows are empty in the new column. A reader who has moved then sees missing sales.

You know this rule from [lesson 3.24](24-data-quality-and-contracts.md), section 7: add, wait, remove. It also protects you from your own release, because **at every step the version before still works**. You can go back at any time, until the column is dropped.

The four steps are the price of having readers. If you are the only reader, stop the job, change both, and start it again.

For moving a whole system in this way, see [lesson 11.22](../../11-system-design/intermediate/22-migrations.md).

## 7. Going back

Code goes back in minutes: start the image of the commit before. **Data does not go back with it.** The rows that the bad version wrote are still there, and the old code will not touch them, because for the scheduler these days are done.

Suppose a wrong rule ran for three nights. Then:

1. Put the old code back, so that tonight is right.
2. Ask the log which days the bad version wrote.
3. Run these days again with the good version.
4. Compare with the source, and tell the readers which numbers have changed.

If one day takes 20 minutes, step 3 takes $3 \times 20 = 60$ minutes. For a fault that was found after 90 days it is 1800 minutes, 30 hours. Practise the repair once on a quiet day.

Step 2 is one query. It has a trap:

```sql
SELECT day FROM run_log r
WHERE code_version = ?
  AND r.rowid = (SELECT MAX(rowid) FROM run_log WHERE day = r.day)
ORDER BY day
```

The log keeps every run. Without the second condition, a day that you have already repaired is still in the list. What counts is the **newest** run of each day. When the list is empty, you are finished.

All this works only because the day is an argument and the write replaces the whole day (lesson 3.23), and because the raw data is still there. A pipeline that appends, or that throws its input away, cannot be repaired by going back.

### Servers and tables as code

The pipeline also needs a database, a storage bucket and rights. If somebody creates them by clicking, you have Friday's problem again: no second version, no review. **Terraform** and similar tools keep them in text files that go through the same pull request ([lesson 9.11](../../09-cloud-kubernetes/beginner/11-infrastructure-as-code.md)). The passwords stay out of these files and live in a store for secrets ([9.15](../../09-cloud-kubernetes/intermediate/15-secrets-and-keys.md)).

## 8. A quiet release

Four habits make a release boring, which is what you want:

- **Small.** One idea in each pull request. If the shadow run shows a difference, there is one possible reason, not five.
- **Watched.** One named person looks at the first run in production: did it finish, are the row counts usual, does the total agree with the source?
- **Not on Friday at five.** Release when the people who can repair it will be there for the next runs.
- **The way back is written down** before the merge.

A description for the pull request can be this short:

```text
What:    daily_sales gets the column sales_pence. total stays.
Why:     finance asked for the unit in the name.
Tested:  gates 1 to 3 in CI. Shadow run on 14 days: no old value changed.
Readers: sales report, finance sheet. Both keep working.
Back:    release the commit before. The new column may stay, nobody reads it yet.
```

Without the last line, the change is not ready.

A model has more to release than code: the data it was trained on, too. That is [lesson 10.18](../../10-mlops/intermediate/18-ci-cd-for-models.md).

## 9. The lab

The lab has three parts. "Real days" are 14 days of the larger generated shop, in which one paid order in 40 says `PAID`.

> Run it yourself: `python code/ship_lab.py`

**Gates.** The good version and the six changes of section 3 meet all four gates. How to read it:

- **The good version must be silent everywhere.** If a gate complains about it, its other complaints mean nothing.
- **Compare the first gate that complains with your own column.** Later gates often complain too, for example because the job does not start at all.
- **Look at "no delete" under the shadow gate, and at "strict status" under the tests.** Silence there is not a mistake in the gate. It shows what this gate cannot see.
- **Do not count how many of six were caught.** We chose the changes, so that number says nothing about your next change.

**Deploy.** First, three versions of the job (old, both, new) try to write to three states of the table. Look for the state that no version fails on. Then the rename is played in small steps, one day after each. Look at the number of empty rows before the fill, and explain which nights they come from.

**Repair.** A bad version is live for three nights out of ten. The lab goes back, asks `days_of` for the days, and runs them again. At the end, the table must equal the one of a run that never had the fault.

## 10. Where it breaks

**Green for the wrong reason.** The test data has no guest, no cancelled order and no double payment. The gates are green, and say nothing about these cases. Whenever a fault gets through, add a row to the tiny shop that would have shown it.

**The shadow run reads tables that move.** The old code runs at 02:00 and the new code at 03:00, and in between 40 orders arrived. Let both read the same snapshot ([lesson 3.31](31-table-formats.md)), or days that are closed.

**The old column stays for ever.** Step 4 is nobody's favourite. New readers then choose the wrong one. Put a date and a name on the removal when you do step 1.

**The repair at night.** The job fails at 03:00, and somebody edits it on the server. The report is right in the morning. The next release brings the old code back, and with it the fault. Even a repair at night must reach git, as a pull request with a fast review.

## Exercises

**1. Remove a column.** The table has a column `note` that the job fills and two reports read. In which order do you change job, table and reports? Why? (Answer: first the reports stop reading it, then the job stops filling it, then the column is dropped. In any other order something uses a column that is empty or gone.)

**2. Three rows.** The shadow run shows 3 changed rows of 40,000. Do you ship? (Answer: explain the three first. If they are the rows for which the change was made, ship, and write it into the pull request. If nobody can say why they changed, do not.)

**3. Repair.** A bad version ran for 3, 4 and 5 March. On 6 March somebody ran 4 March again with the good version. Which days does `days_of` return? What are all the steps? (Answer: 3 and 5 March, because the newest run of the 4th is good. Go back to the good code, list the days, run them again, compare with the source, and tell the readers which numbers changed.)

**4. The full copy.** A colleague tests with a complete copy of production on a laptop, "because it is the most realistic". Name two problems. (Answer: private data is now on a machine without the rights and policies of the database, and the copy is out of date tomorrow. Use invented or masked rows, with every odd case planted.)

**5. Harder.** Add a fifth gate that stops a change which makes the job ten times slower. Which number do you compare, and why not seconds? (Answer: the rows or bytes that the job reads, on the same data. Seconds depend on the machine and on what else it is doing, so the gate would ring for nothing.)

## Check yourself

<details>
<summary>Why can gate 1 not find a wrong column name in a query?</summary>

The query is a string for Python. Only the database knows which columns exist, so the query must run at least once.
</details>

<details>
<summary>Why is there no safe order for a rename in one step?</summary>

Code and table change at different moments. Old code with the new table fails, and new code with the old table fails too. With both columns in the table, each version works.
</details>

<details>
<summary>You have put the old code back. Why are the numbers still wrong?</summary>

The rows of the bad nights are still in the table. These days must run again, and the version in the run log says which ones they are.
</details>

## Summary

- Development and production run the same code with other settings. Only the job writes to production.
- Static checks, tests on a tiny shop, the double run and the shadow run each see faults that the others miss. No gate sees a definition that everybody has wrong.
- Store the commit with every day you load, in the same transaction.
- Rename in small steps: add, fill both, move the readers, remove. Until the last step you can go back.
- Code goes back in minutes. Data must be run again, so know how long that takes.

**Next: [3.34 Project 3: A Daily Pipeline That Survives Failure](34-project-daily-pipeline.md).** You will build a pipeline for two weeks of exports that go wrong in several ways, and then ship a change to it.

## Further reading

- [GitHub: managing environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments). Approvals, limits on branches, and secrets for one environment.
- [dbt: node selector methods](https://docs.getdbt.com/reference/node-selection/methods). The part on `state` shows how to build only what changed.
