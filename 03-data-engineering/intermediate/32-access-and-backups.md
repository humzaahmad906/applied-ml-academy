# 3.32 Who May See It, and Getting It Back

Mossgate Plants now runs its shop software for other garden centres too. All of them share one database. A freelancer must write a sales report by Friday. To save time, they get the owner's password.

At 14:30 they mean to delete their test rows, and run a `DELETE` for shop 2 on the real table. There was a backup job. Nobody has ever restored from it.

(The story is an example. Section 7 has a real one.)

Nobody had asked two questions. *Why could a report writer delete orders, or see them for every shop?* And *how do we get back to 14:29?* The first is about access, the second about backups. A mistake you did not prevent is one you must undo.

By the end you will be able to:

- work out what a role may really do, and grant less
- let the database separate customers who share a table
- say what a masked column, a hash and a pseudonym still give away
- compute how much data you can lose and how long a restore takes
- restore to a chosen minute, and test a backup

**You need:** lessons [3.6](../beginner/06-writing-and-transactions.md), [3.21](21-write-ahead-log-and-isolation.md) and [3.24](24-data-quality-and-contracts.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/access_lab.py`](../code/access_lab.py). It needs only Python. Access to cloud services is lesson [9.10](../../09-cloud-kubernetes/beginner/10-identity.md). Here we stay inside the database, with Postgres as the example. We read its manual (version 19) on 23 December 2026 and did not run the commands.

## 1. Roles: name the job, not the person

A **role** is a name that can own things and hold rights. A person logs in as a role. A role can also be a group that others belong to.

Give rights to groups that describe a job. When Eva changes teams, you change one membership, not forty grants. (To keep this short, `orders` stores its value in a column here. `public` is a **schema**: in Postgres, a named group of tables inside one database.)

```sql
CREATE ROLE reader;
CREATE ROLE analyst;
CREATE ROLE eva LOGIN;
GRANT USAGE ON SCHEMA public TO reader;
GRANT SELECT (order_id, shop_id, ordered_on) ON orders TO reader;
GRANT SELECT (value_pence) ON orders TO analyst;
GRANT reader TO analyst;
GRANT analyst TO eva;
```

**What may Eva do?** Follow the memberships and collect. From `analyst`: the value. From `reader`: number, shop and date. Together that is four columns of one table, only to read. There is no `DELETE` in the list, so `DELETE` is refused. Nobody had to forbid it. **What is not granted is not allowed.**

The code is the same walk:

```python
def rights(role):
    found, waiting, seen = set(), [role], set()
    while waiting:
        name = waiting.pop()
        if name in seen:
            continue
        seen.add(name)
        found |= GRANTS.get(name, set())
        waiting += MEMBER_OF.get(name, [])
    return found
```

Rights only add up. No membership takes something away. So look at the sum, not at the last grant.

### Three traps

**Taking back a column.** Somebody grants `SELECT` on the whole table and then revokes it for the column `phone`. The phone stays readable. The manual [says so](https://www.postgresql.org/docs/current/sql-grant.html): a right on the table is not touched by an operation on a column. Grant the columns you want instead.

**The next table.** `GRANT SELECT ON ALL TABLES` covers the tables that exist today. For later ones there is [`ALTER DEFAULT PRIVILEGES`](https://www.postgresql.org/docs/current/sql-alterdefaultprivileges.html). It only affects tables created by the role you name in it. Think before you use it: next month's table may hold salaries.

**The owner.** The role that creates a table owns it, and an owner can always give the rights back to itself. So the web shop should not log in as the owner. Use one role that changes tables, only in releases, and another for the running program.

One rule covers most of this: **give each program and person the smallest set of rights that lets them do their job, and an end date if the job has one.** For the freelancer that is `SELECT` on a few columns until Friday, on a follower, a second copy of the database that repeats every change and only answers reads (lesson [3.36](../advanced/36-copies-and-choosing-a-database.md)).

## 2. Rows: one table, many shops

A grant speaks about tables and columns. It cannot say "only the rows of shop 2". The garden centres that share our tables are called **tenants**. The usual way to separate them is a condition in every query:

```sql
SELECT * FROM orders WHERE shop_id = 2;
```

This works until one query lacks it. Say the program has 150 queries, and each is right with a chance of 99%, independently of the others (example values). The chance that *all* are right is

$$
0.99^{150} = 0.22
$$

The mistake raises no error. Shop 2 simply sees the sales of shop 1, a rival.

So move the condition to the one place that every query passes: the database. This is **row-level security**.

```sql
ALTER TABLE orders ENABLE ROW LEVEL SECURITY;
ALTER TABLE orders FORCE ROW LEVEL SECURITY;

CREATE POLICY own_shop ON orders
  USING      (shop_id = current_setting('app.shop')::int)
  WITH CHECK (shop_id = current_setting('app.shop')::int);
```

`USING` decides which existing rows can be seen, changed or deleted. `WITH CHECK` decides which rows may be written. If you leave `WITH CHECK` out here, Postgres uses the `USING` rule for both.

For each request the server opens a transaction and sets the shop from the login:

```sql
BEGIN;
SELECT set_config('app.shop', '2', true);   -- true: only for this transaction
SELECT * FROM orders;                       -- now only shop 2
COMMIT;
```

The `true` matters. Programs share a small pool of connections. A setting that outlives the transaction is still there when the next shop gets the same connection. If somebody forgets the setting, the query fails with an error, which is the better failure. (Lesson [8.21](../../08-ai-agents-security/intermediate/21-permissions-and-approval.md) limits an agent in the same way.)

### Where it leaks

From the manual's page on [row security](https://www.postgresql.org/docs/current/ddl-rowsecurity.html):

- **Superusers and roles with `BYPASSRLS` skip all policies.** The table's owner does too, unless you write `FORCE`. If your test runs as the owner without it, the test passes and proves nothing.
- **Several policies are joined with OR.** Add a second policy "support may see open orders", and rows matching *either* one are visible. More policies normally mean more access.
- **The setting is only as safe as the SQL.** Whoever can run SQL of their own on the connection can also call `set_config` with another shop. The policy catches a forgotten filter. It does not stop injected SQL (lesson [3.2](../beginner/02-tables-and-first-queries.md)). For people who write their own queries, use one role per shop and compare with `current_user`.
- **Unique keys look at all rows.** If `email` must be unique across all shops, shop 2 gets an error when it adds a customer whom shop 1 already has. It has just learned something. Make the key (`shop_id`, `email`).
- **Views** normally run with the rights and policies of their owner. Create them `WITH (security_invoker = true)` if the reader's own policies should count ([manual](https://www.postgresql.org/docs/current/sql-createview.html)).

### How far apart?

| | Shared tables, `shop_id` | One schema per tenant | One database per tenant |
|---|---|---|---|
| One forgotten filter | shows other rows, unless a policy stops it | often fails | cannot reach others |
| A change to a table | once | once for each tenant | once for each tenant |
| Restore *one* tenant | pick rows out of a copy | restore a schema | restore a database |
| A report over all | one query | a union over all | an export |

With 5,000 small shops, 5,000 databases mean 5,000 upgrades for each new column. With 10 hospitals, one database each may be the only thing the contract allows. You can also mix the two. Whatever you choose, write a test that logs in as each tenant and asks for the rows of the others.

## 3. Hide the value, keep the use

The report writer needs sales by city, not phone numbers. Ask first: *does this copy need the column at all?* A column that is not there cannot leak. If something must stay, there are three steps, and they are often confused.

**Masking** shows less of a value: `*** 0101`. A view can do it, and some warehouses do it [when the query runs, depending on who asks](https://docs.snowflake.com/en/user-guide/security-column-ddm-intro). The real value is still in the table, for others.

**A pseudonym** replaces the value by a code, always the same one, so joins and counts still work.

**Anonymous** means that nobody can get back to the person with means they are likely to use.

### Why a plain hash is not enough

The tempting pseudonym is a hash of the phone number. A hash cannot be calculated backwards, but nobody needs to. Suppose the numbers begin with 07 and have 9 more digits. There are only

$$
10^9 = 1{,}000{,}000{,}000
$$

of them. A computer that hashes 10 million per second (an example value) has tried all of them in 100 seconds. Then every "secret" code can be looked up.

The repair is a hash with a secret key, called an **HMAC**:

```python
hmac.new(key, phone.encode(), hashlib.sha256).hexdigest()
```

Without the key, the list cannot be made. So the key must not lie beside the data or in the code (lesson [9.15](../../09-cloud-kubernetes/intermediate/15-secrets-and-keys.md)). The other way is a random code for each person and a small, well-guarded table that links the two.

### Who is it anyway?

Even perfect codes leave the other columns. Six people without names:

| Town | Born | Plan |
|---|---|---|
| York | 1980 | basic |
| York | 1980 | plus |
| York | 1991 | basic |
| Leeds | 1980 | plus |
| Leeds | 1980 | basic |
| Leeds | 1964 | plus |

By town alone, each group has 3 people. By town and birth year, the groups have 2, 1, 2 and 1. So two people stand alone. A neighbour who knows "York, born 1991" now also knows the plan. With all three columns, *everybody* is alone.

So count the smallest group before you hand out a table, and use ten-year steps or whole regions if it is too small. Even that is no proof: if all people in a group have the same plan, the group gives it away. A promise you can prove is in lesson [8.33](../../08-ai-agents-security/advanced/33-privacy.md).

The law draws the same line. In the GDPR, [recital 26](https://gdpr-info.eu/recitals/no-26/) says that data which can be linked to a person with additional information is still personal data. Ask a lawyer what applies to you.

## 4. Two numbers to agree on

Now it is 14:30, and the rows are gone. A follower does not help, because it has copied the `DELETE` too. We need a backup. Which kind depends on two numbers that the *business* must choose:

- **Recovery point objective (RPO):** how much work may be lost, measured in time.
- **Recovery time objective (RTO):** how long it may take until the shop runs again.

### How much is lost, by hand

A backup starts each night at 02:00 and takes 60 minutes. It holds the state of 02:00. What is the worst moment to crash? Not 01:59. It is 02:59 the *next* night. The new backup is not finished, so the last good one is from 02:00 the day before. The loss is 24 hours and 59 minutes.

$$
\text{worst loss} \approx \text{time between backups} + \text{time to make one}
$$

Making full copies more often soon gets expensive. Section 5 saves the *changes* instead.

### How long it takes, by hand

Example values: a database of 200 GB, copied back at 100 MB per second. The copy alone needs $200{,}000 / 100 = 2{,}000$ seconds, about 33 minutes. Add the rest:

| Step | Minutes |
|---|---|
| Notice, and decide to restore | 30 |
| Copy the base backup | 33 |
| Repeat 12.5 hours of changes, at ten times real speed | 75 |
| Check, and switch over | 20 |
| **total** | **158** |

That is 2 hours and 38 minutes. If somebody promised one hour, you now know before the bad day that it is false. The table also shows what to improve. With a base backup every 6 hours, there are never much more than 6 hours of changes to repeat, so the third line falls to about 36 minutes at worst (a little more, because the newest backup may not be finished).

## 5. Back to 14:29

Lesson 3.21 built the parts. A database writes every change to a log before it touches the tables. So keep two things:

1. a **base backup**: a copy of the whole database from one moment
2. **every log file since then**, copied to another place as soon as possible

To restore, start from the base and repeat the log, but stop before the mistake. This is **point-in-time recovery**.

![A base backup and the log after it, replayed until just before the mistake](../images/restore-to-a-moment.svg)

In our small version, the log holds a minute and a change:

```python
def restore(base, log, until):
    db = copy_of(base)
    for minute, sql, values in log:
        if BASE_MINUTE < minute <= until:
            db.execute(sql, values)
    return db
```

**The log must have no gap.** If one file from 09:00 is missing, you can get to 09:00 and not a minute further, even if you have all later files.

**You must know the minute.** If you only know "after lunch", restore to an early moment, look, and go a little further. Postgres can pause at the target for this.

**Never restore on top of the damaged database.** Between 14:30 and now, other shops have taken real orders. Restore to a *second* machine. Then copy only the lost rows of shop 2 back, in one transaction. Keep the damaged one until all is checked. Only it has the newest orders.

### In Postgres

```bash
# postgresql.conf on the running server:
#   archive_mode = on
#   archive_command = 'test ! -f /mnt/archive/%f && cp %p /mnt/archive/%f'
#   archive_timeout = 60
pg_basebackup -D /mnt/base/2026-12-23 --checkpoint=fast
```

To restore, copy the base backup into an empty data folder on the second machine, set these values, create an empty file `recovery.signal` there, and start the server:

```bash
#   restore_command = 'cp /mnt/archive/%f %p'
#   recovery_target_time = '2026-12-23 14:29:00+00'
```

The steps are from the manual's page on [continuous archiving](https://www.postgresql.org/docs/current/continuous-archiving.html). `archive_timeout` limits how old unsaved changes can get on a quiet day. The archive must be on another machine, best in another account.

`pg_dump` is a different tool. It writes out one database as it was at one moment, which is good for a small shop. There is no log to continue from, so you cannot go to 14:29. It also leaves out the roles, which [`pg_dumpall` saves](https://www.postgresql.org/docs/current/app-pgdump.html). Many teams use a tool such as [pgBackRest](https://pgbackrest.org/) (actively maintained: version 2.60.2 came out on 21 December 2026), or the managed database of their cloud. Then your job is to know its settings and to test it.

## 6. Where the backup lives

**Who can delete it?** If the same login can delete the database and the backups, one mistake or one stolen password removes both. The US agency CISA [advises](https://www.cisa.gov/stopransomware/ransomware-guide) keeping backups offline and testing them, because many attackers look for backups they can reach and destroy them first. Use another account, with rights to add and not to delete.

**How long do you keep it?** If you keep 7 days and somebody notices the mistake on day 10, it is gone. Choose the time from how late mistakes are found. Older copies can be further apart, for example one a month.

**It is a full copy of everything you protect.** Grants, policies and masks are worth nothing if the backup is readable. Encrypt it, and keep the key somewhere else. If the key burns with the database, there is no backup.

**Deleted people come back.** You erased a customer on Monday, and on Friday you restore Sunday. The person is there again. Keep a list of erased customer numbers outside the database, and run it again after each restore. And let old backups expire.

**Losing a whole region** is lesson [9.39](../../09-cloud-kubernetes/advanced/39-losing-a-region.md).

## 7. Only a restore counts

On 31 January 2017 an engineer at GitLab, late at night, emptied the data folder on the wrong server, the primary. [Their own report](https://about.gitlab.com/blog/postmortem-of-database-outage-of-january-31/) describes what came next. The daily `pg_dump` backups were not in their bucket. The job had been failing, because its version did not fit the server. The e-mails about the failure had been rejected by the mail system, so nobody knew. Another kind of snapshot was not switched on for the database servers. They were saved by a snapshot that an engineer had happened to take about 6 hours before for another purpose. Changes from 17:20 to midnight were lost. Why had nobody tested the backups? The report says: because nobody was responsible for it.

How do you know that a backup is good? Each check sees more than the one before:

| Check | What still gets through |
|---|---|
| The job said "success" | it wrote nothing, or to the wrong place |
| The file is there | it is empty, or cut off |
| It opens | it is last month's |
| The newest row is recent | rows are missing |
| Counts and sums match numbers noted earlier | errors that were already in the source |

The last useful check is the **control total** of lesson 3.24. At a fixed time each day, write down the orders and the sum per shop, *outside* the database. After a restore to that time, compare.

There is a trap in the fourth line. If row policies apply to the backup role, it could save one shop only, and the file looks perfect. By default `pg_dump` [stops with an error](https://www.postgresql.org/docs/current/app-pgdump.html) in this case. Do not switch that off.

Make the test a job, not an intention: each week, restore the newest backup to an empty machine, run the checks, write down the minutes it took, and delete the machine. Those minutes are your real recovery time. Lesson [10.28](../../10-mlops/intermediate/28-incidents.md) does the same drill for a model.

## 8. The lab

> Run it yourself: `python code/access_lab.py`

SQLite has no roles, but it can ask a function of ours before it reads a column. That function is our guard, for teaching only.

**Rights.** Two roles try four statements. Work out on paper what each may do before you look. `DELETE` must be refused for both.

**Tenants.** Three queries run for each shop, and one of them lacks the filter. We count rows that belong to somebody else. With the filter in each query, only the forgetful one should leak. With the filter in the database, all must be 0, and asking the table directly must be refused.

**Names.** It tries all 10,000 numbers of a toy phone book against two kinds of code. For the plain hash, expect every number to be found again. For the keyed one, none. Then it counts the groups from section 3.

**Restore.** One day with an order every five minutes and the `DELETE` at 14:30. It restores to *every* minute from 02:00 to 20:00 and compares with what the live shop held at that minute. The number of wrong minutes must be 0. Then compare the restore to 14:29 with the one to the end of the log: shop 2 should be complete in only one of them.

At the end, six backups go through four checks: a good one, a missing one, an empty one, one cut in half, an old one, and one that holds a single shop. For each bad one, note the first check that notices it. (SQLite opens the empty file without complaint, because to SQLite it is a valid empty database.)

**What the lab cannot show.** It has one writer and no disk trouble, and it repeats SQL statements, while a real log holds changes to pages.

## 9. Where it breaks

**Everybody is admin "for now".** Nobody asks to lose a right. List all roles and members every quarter, and remove what nobody can explain.

**Copies outside the rules.** A CSV export on a laptop has no policy. Neither has a test system filled with real customers. Use invented data there.

**Too tight.** If people cannot do their work, they share a password that can. Make the right way quick to ask for.

## Exercises

**1. By hand.** `packer` may read `order_id` and `customer_id` of orders, and `customer_id` and `phone` of customers. Ola is in `packer` and in `analyst` from section 1. What can Ola find out that neither job needs? (Answer: how much each customer spends, with their phone number. `analyst` gives the value, and `packer` gives the link to the customer.)

**2. Loss.** Log files are copied every 5 minutes, and a copy takes 1 minute. What is the worst loss? What is it if the machine and the archive are in the same room, and the room burns? (Answer: just under 6 minutes. In the fire, everything since the last copy that is somewhere else.)

**3. Time.** 500 GB, copied at 250 MB per second, 4 hours of changes at eight times real speed, and 25 minutes for everything else. Does it fit a target of 90 minutes? (Answer: $500{,}000 / 250 = 2{,}000$ s, about 33 minutes. The changes take 30 minutes. Together 88. It fits on paper, with 2 minutes to spare.)

**4. Harder.** In the lab, lose the log entry for minute 500. Restore to minute 499 and to 869 and compare with the truth. Then change `restore` so that it *notices* the gap and stops. (Hint: give each entry a number. Why is stopping better than going on?)

## Check yourself

<details>
<summary>You enabled row-level security, and your test as the table's owner sees all rows. Is the policy broken?</summary>

Probably not. Owners skip policies unless the table has `FORCE ROW LEVEL SECURITY`, and superusers always do. Test with the role that the program uses.
</details>

<details>
<summary>All phone numbers were replaced by SHA-256 hashes. May the file go to a partner as anonymous data?</summary>

No. There are few enough phone numbers to hash them all and look each code up. And even with a secret key, the other columns may point to one person.
</details>

## Summary

- Rights add up over all memberships. Grant few, to groups named after a job, and never let programs run as the owner.
- Put the separation of tenants in the database, and test it with the program's own role.
- A mask hides, a pseudonym links, and neither is anonymous. Plain hashes of short values can be looked up.
- Work out the worst loss and the length of a restore on paper, and agree on both with the business.
- A base backup plus an unbroken log takes you to any minute. A follower does not.
- You have a backup when you have restored it and the numbers matched.

**Next: [3.33 Shipping a Pipeline](33-shipping-a-pipeline.md).** The data is safe from the wrong reader and from a broken disk. The next danger is our own change to the code, on a Friday afternoon.

## Further reading

- [PostgreSQL: Row Security Policies](https://www.postgresql.org/docs/current/ddl-rowsecurity.html). Read the examples to the end. They include a leak.
- [GitLab: Postmortem of the database outage of January 31](https://about.gitlab.com/blog/postmortem-of-database-outage-of-january-31/) (2017). An honest account.
