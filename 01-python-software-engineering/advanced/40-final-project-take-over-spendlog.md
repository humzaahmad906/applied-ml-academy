# 1.40 Final Project: Take Over Spendlog

A housing group of 200 people uses Spendlog (an example, like all people and dates in this lesson). The colleague who ran it moved to another team last Friday, in the middle of a change. This is what they told you at the door:

> "Everybody can see everybody's purchases. Each person should see only their own. I added a column for the person and filled it, but I did not finish. The totals are slow. And 60 phones still have the old app, so please do not break it. You have one week."

In Project 4 you built a service that nobody used yet. Here people use it while you change it.

By the end you will be able to:

- take over a half-changed service, and move its data in steps that survive being stopped
- give each person a view of their own while an old app goes on working
- prove speed and correctness with numbers that another person can repeat
- defend what you did, and what you decided not to do

**You need:** lessons [1.35](35-design-before-code.md) to [1.39](39-when-the-service-breaks.md), and the service of [1.34](../intermediate/34-final-project-spendlog-service.md) with its database. Your own is fine if it has the same tables. If not, take [`code/project_service/`](../code/project_service/). **Time:** four to six days.

## 1. What you get

Copy the service into a repository of your own. Then build the data, in a folder outside the course:

> Run it yourself: `uv run code/project_takeover/make_takeover.py year ~/spendlog-takeover`

| File | What is in it |
|---|---|
| `spendlog.db` | the tables of lesson [1.32](../intermediate/32-a-service-with-a-database.md) with a year of purchases, 365,000 rows, and the new column `person` |
| `people.csv` | 200 people, `p001` to `p200`, with the hash of a key for each |
| `service.env` | the settings for this database |

Keep an untouched copy of `spendlog.db`. Start the service from *your* repository:

> Run it yourself: `uv run --env-file ~/spendlog-takeover/service.env uvicorn --factory spendlog.service:app_from_env --workers 1 --no-access-log`

The old app is a script, [`old_client.py`](../code/project_takeover/old_client.py). You may read it, but not change it:

> Run it yourself: `uv run code/project_takeover/old_client.py http://127.0.0.1:8000`

**One key or many?** You start where Project 4 ended: one shared key for writing, and reading is open to everybody who reaches the service. You end where the service of lesson 1.39 already was: one key for each person, and nobody reads without one. The practice keys are easy to guess: `practice-p017` for `p017`, and `practice-shared` for the old app.

**The state of the column `person`:**

| Rows | State |
|---|---|
| 363,763 | right |
| 37 | the name has a capital letter, or a space at the end |
| 1,200 | empty: the old app does not send the person, and the old route does not fill it |

Together 365,000. Of the 1,200 empty rows, 1,180 have a request key that begins with the person, such as `p017-...`. The other 20 have no key at all. The table of keys goes back only four days, and 60 people × 5 purchases × 4 days = 1,200. So each day brings about 300 more.

## 2. The six parts

| Part | Time | What you hand in |
|---|---|---|
| A. Take over | half a day | a map of the service, a first measurement, the design note |
| B. Own key, own view | 1 to 2 days | the data repaired, version 2 of the routes, the old app still working |
| C. Fast enough | 1 day | your target, numbers before and after, a test that guards them |
| D. The bad day | half a day | the cause, the proof, the repair, a playbook page |
| E. A review | half a day | your comments on a colleague's change |
| F. Hand over | half a day | five decisions, each with a number |

Do not start with C because it is fun. Meanwhile everybody still reads everybody's notes.

### Part A: take over

Change nothing yet. Write down:

1. **The map.** Which modules, which tables, who calls which route, and with what key? Read `old_client.py` for that. Which routes does it *not* use?
2. **The difference between the database and the code.** Ask both for the version of the tables. In SQLite, that is `PRAGMA user_version`. In the code, it is the length of `MIGRATIONS`. They do not agree. What will `migrate` do with the next statement that you add?
3. **A first measurement** of the totals, through the real route, with the rules of lesson [1.38](38-making-a-slow-service-fast.md).
4. **The control totals**, so that you can later prove that nothing got lost:

> Run it yourself: `uv run code/project_takeover/check.py totals ~/spendlog-takeover/spendlog.db --save ~/spendlog-takeover/before.json`

Then write the design note of lesson 1.35, on one page. For each step, say what works afterwards and how you go back.

### Part B: own key, own view

So that the checks can look, four things are fixed. All else is your decision.

- The table stays `entry`, with its present columns, and the owner is in `entry.person`.
- `GET /v2/entries` takes `month`, `limit` and `after`, and answers with `items` and `next_cursor`, as `/entries` did.
- `GET /v2/totals` takes `month` and has the same fields as `/totals`.
- Both need a person's own key in `X-API-Key`. `/v2` never answers the shared key.

Version 2 needs a way to write too. The old app keeps `POST /entries` and `GET /totals` until you end them.

**The rows without a person.** The three groups need three answers. For the 20 rows that belong to nobody, only one answer is wrong: to guess. And before you trust the beginning of a request key, test the rule where you know the answer. 2,800 other rows have a key *and* a person.

**The old app writes while you move.** If you repair the rows first and the route later, new empty rows appear in between, about 300 a day. Which order leaves no gap?

**The move may be stopped.** So write it as a command that works in small transactions and can be started again at any point.

> Run it yourself: `uv run code/project_takeover/check.py kill ~/spendlog-takeover/spendlog.db "uv run --project ~/my-spendlog python ~/my-spendlog/move.py {db}"`

Use your own paths. The check runs your command once on a copy. Then it takes six fresh copies, ends the command at six different moments, starts it again, and compares every row with the first result. It does not touch your database. If it says that no stop left the data half moved, it has proved little. Take smaller steps, or say why one transaction is right for you.

### Part C: fast enough

Write the target before you touch anything, as in lesson 1.38: which share, which time, how much data, how many at once, on which machine. Then measure through the route, at least some hundreds of requests, with the keys of different people.

Two routes give totals now. `/v2/totals` is about one person and needs 155 rows for March. The old `/totals` is about the house and needs 31,000. The old app still calls it. So it is part of your target, or your note says why not.

### Part D: the bad day

Some weeks after your week, the service shows wrong totals. In this second, smaller set of data, somebody has added kept sums (section 4 of lesson 1.38) in the table `month_total`.

> Run it yourself: `uv run code/project_takeover/make_takeover.py incident ~/spendlog-bad-day`

You get `ledger.db`, `service.log`, `changes.txt` and `messages.txt`. No request ended with a 500. Work as in lesson 1.39. Find three numbers:

- the **day** on which the first purchase was stored without its sum. That is the day of the writing, not the day on the purchase
- how many **entries** are missing in the sums
- how many **cents** that is

> Run it yourself: `uv run code/project_takeover/check.py incident --day 2027-01-31 --entries 1 --cents 100`, with your numbers in place of these

It tells you only which of the three are right. The program of that week is not in the folder, so say in words what you would change in it. Repair the data in a copy. Then write a check that is red on the broken copy and green on the repaired one, and a playbook page for it.

### Part E: a review

A colleague wants to send each person a mail with the totals of the month. Read [`monthly-mail.patch`](../code/project_takeover/review/monthly-mail.patch), about 100 lines. Do not repair it. Five faults were planted. Write comments, the most harmful first: what will happen, and to whom? Mark small points as small.

### Part F: hand over

Answer five questions. Each answer needs one number of your own, one option that you rejected, and one fact that would change your mind.

1. What happens to the 20 rows?
2. How long does the old app live, and who tells its users?
3. Kept sums, or not?
4. One database file, or a database server?
5. What did you decide *not* to do this week?

## 3. The pass mark, fixed now

| # | Do this | Right behaviour |
|---|---|---|
| 1 | `check.py totals` before and after the move | the same rows and cents, except what your note explains |
| 2 | `p017` asks for entries and totals | their own, all of them, each once |
| 3 | `p017` asks for `p018` in the address, or brings a cursor of `p018` | their own data or a refusal, never somebody else's |
| 4 | `old_client.py` after each merged step, and with `--times 20` while the move runs | works |
| 5 | reading `/entries` or `/export` without a key, or with the shared one | ended, and ended *first*, because it shows everybody's notes |
| 6 | `check.py kill` | the same rows as without the kill |
| 7 | `check.py plan` with your query for one person and month | `SEARCH` by person and day. In a test of your own: one statement, 155 rows for `p017` in March |
| 8 | your speed target, with 200 people and a year | met, with p50 and p95 before and after |
| 9 | `check.py rows` | the database itself refuses an owner that does not exist |
| 10 | `check.py incident` | day, entries and cents are right |
| 11 | your check for the bad day | red on the broken copy, green after the repair |
| 12 | your review | the five faults, the most harmful first |

Tests 2, 3 and 5 are one command, with your service running:

> Run it yourself: `uv run code/project_takeover/check.py views ~/spendlog-takeover/spendlog.db http://127.0.0.1:8000`

Run it once before you begin. Most lines should be `BAD`.

`old_client.py` stores a purchase of 1.00 on 4 January 2027 in each round, so test 1 will show that day. And `check.py plan` does not know whether your service really sends this query.

### Grading guide

| Part | Points | Full points when |
|---|---|---|
| Acceptance tests | 48 | 4 points for each of the 12, with the command and its result |
| Design note | 12 | one page, with rejected options, numbers, and what you will not do |
| Order and way back | 12 | every step leaves a working service, and says how to undo it |
| Measurements | 10 | another person can repeat them from your text |
| Review | 8 | each comment names the damage and who has it |
| Five decisions | 10 | 2 points each: number, rejected option, what would change your mind |

If one person can see the data of another, the project has failed, whatever the sum says.

Without GitHub, make a branch for each step, merge it yourself, and write the reason into the merge commit. What you lose is a second pair of eyes.

## 4. Where it breaks

- **One large pull request on the last day.** Nobody can review it, and there is no way back to the middle.
- **A repair by hand in the database.** It worked, and nobody can repeat it.
- **A filter in the route only.** One new route without the filter, and everybody sees everything. Let the store demand the person as an argument, so that forgetting it is an error.
- **A right inside a cursor.** The cursor says where to go on. Only the key says whose rows.
- **A request key that is shared between people.** In Project 4, a key is unique for the whole service. If two people happen to send the same key and the same purchase, the second one is not stored, and nobody is told. Look for the key together with the person.

## 5. Worked answers

Try each part first. There is more than one good solution, so compare the reasons.

<details>
<summary>Part A: what is wrong with the versions?</summary>

The database is at version 3, and the list in the code has 2 statements. Your colleague added the column by hand and never put it into the list. If you now add a statement of your own, it becomes number 3. `migrate` believes that number 3 has run, and skips it without an error.

So the first pull request adds the colleague's statement to the list, word for word, as number 3: `ALTER TABLE entry ADD COLUMN person TEXT NOT NULL DEFAULT ''`. On this database nothing happens. An empty one, as in your tests, gets the same table.
</details>

<details>
<summary>Part B: an order of steps, with reasons</summary>

| Step | Why here | Way back |
|---|---|---|
| 1. The list knows version 3 | otherwise the next statement is skipped | the old version |
| 2. End `GET /entries` and `GET /export` | they show private notes to everybody, and the old app uses neither. The price: nobody has a list until step 7, so tell people | the old version, but do not |
| 3. A table `person` with id and key hash, filled from `people.csv`, with one more row, `unassigned`, that has no key | the next step needs to know who exists | the old version, which never looks at it |
| 4. The old `POST` fills the column: the beginning of the request key if that person exists, otherwise `unassigned` | from now on no new empty row appears | the old version. Then repair again |
| 5. Repair the old rows | the number of empty rows can now only fall | none is needed: only wrong values were changed. Keep the copy |
| 6. The database demands a known person | only now can no old row and no old route break the rule | drop the rule *before* you go back behind step 4 |
| 7. The index and the `/v2` routes with own keys | before step 5, people would miss some of their purchases | remove the routes. The old app never used them |
| 8. The old app: headers `Deprecation` and `Sunset`, a count of its users, a date | it needs a replacement first | move the date |

**The gap.** With step 5 before 4, about 300 empty rows a day come back. With step 6 before 4, the old app gets a 500 for each purchase.

**How does the database demand it?** You can build a new table with `REFERENCES person (id)`, copy everything and rename it, in [these steps](https://www.sqlite.org/lang_altertable.html). They belong in one transaction, but `migrate` runs one statement at a time. Or you add two [triggers](https://www.sqlite.org/lang_createtrigger.html), one for `INSERT` and one for `UPDATE OF person`, which refuse a person who is not in the table. I would take the triggers, because each is one statement. They do not look at old rows, so first count that no bad one is left.

**What is the beginning of a request key worth?** It is a claim by the app. Everybody with the shared key can write any name there. Use it to file a purchase. Never use it to decide who may read.
</details>

<details>
<summary>Part B: the three groups of rows</summary>

Count first. On the untouched copy, the three queries must give 37, 1,180 and 20. (Each round of the old app adds one to the second number.)

```sql
SELECT COUNT(*) FROM entry WHERE person <> '' AND person <> lower(trim(person));

SELECT COUNT(*) FROM entry JOIN request_key ON request_key.entry_id = entry.id
WHERE entry.person = '';

SELECT COUNT(*) FROM entry
WHERE person = '' AND id NOT IN (SELECT entry_id FROM request_key);
```

Test the rule on the 2,800 rows where both are known. This must give 0:

```sql
SELECT COUNT(*) FROM entry JOIN request_key ON request_key.entry_id = entry.id
WHERE entry.person <> '' AND entry.person <> substr(request_key.key, 1, 4);
```

Then tidy the 37, fill the 1,180, and give the 20 to `unassigned`, in this order. Take a hundred rows in each transaction. Each `UPDATE` chooses only rows that are still wrong, such as `WHERE person = ''`. So a second run finds nothing to do.

For `p017` in March, 153 rows are right at the start, and 2 have an untidy name. After the repair there are 155, five for each of 31 days.
</details>

<details>
<summary>Part D: the way to the cause</summary>

**How large?** Compare the kept sums with the entries, for each month and category, as `wrong_sums` does in lesson 1.38. All eight pairs differ, and always in the same direction: the sums are too small. Together 510,916 cents are missing. Something is not counted.

**Which entries?** A normal purchase has a row in `request_key`. 211 entries have none. But their cents add up to 537,120, which is 26,204 too many. Look at their ids. 202 of them stand in six blocks without a gap, each block with one person. The other 9 stand alone. The six blocks add up to exactly 510,916 cents, and they fit in every month and category.

**Since when?** Six blocks, and the log has six `POST /imports` with 201. The first is on **5 February 2027**. The one on 4 February got a 422 and stored nothing. The days *on* the purchases go back to January, because a bank file holds old purchases.

**The cause:** release 3.1.0 brought the kept sums, and release 3.2.0 two days later a new route that writes entries. The route forgot the sums.

**What would prove you wrong?** Missing cents that belong to no import. The new disk of 10 February came later than the first wrong sum, so it is not the cause.

**Stop it, then repair it.** Switch the import off. Then count the sums again from the entries, in one transaction. Then let the import add to the sums in the transaction that stores its entries.

**The check:** `wrong_sums` must be empty, once a day. It would have been red the next morning.
</details>

<details>
<summary>Part E: the five faults, in my order</summary>

1. **The category goes into the SQL as text.** "`only` was typed by a person in the app and becomes a part of the query. A category with a quote in it, such as `kid's things`, stops the run for everybody after them. A crafted one can switch off the condition on the person, and we would mail them the purchases of others. Please pass all values with `?`."
2. **Mails are sent inside the write transaction.** "`BEGIN IMMEDIATE` holds the only write lock until the last mail is out. If a mail takes one second, that is 200 seconds, and each purchase gives up after 10. And if the run stops at mail 150, `mail_sent` is rolled back, and the next run sends 150 mails again. Could we store the mails as rows first and send them afterwards, as in the outbox of 1.35?"
3. **`except Exception: pass`.** "If the mail server refuses a mail, nobody is told, and we store it as sent. So it is never tried again. Please mark only what was sent, and log the rest."
4. **The test cannot fail.** "It checks only that nothing was raised, and the code swallows the errors of the server. I made the `Collector` raise an error, and the test stayed green. Please check the address and the text of the mail, and one case in which sending fails."
5. **One query for each person.** "1 + 200 = 201 queries. One query with `GROUP BY person, category` does it. With an index and once a month this is small, so it need not stop the merge."

*Nit:* one function name is very long.

You may put 2 before 1, if you argue with the damage.
</details>

<details>
<summary>Part F: one sample decision</summary>

**What happens to the 20 rows?** They belong to `unassigned`, a person without a key. They still count in the totals of the house, so the control totals stay equal. I ask each of the 60 users of the old app which purchase of the last four days they miss, and show the rows to nobody. After a month, the rest stays where it is.

*Number:* 20 of 365,000 rows, all from the last four days and all from 60 people.<br>
*Rejected:* giving each row to the person with the most similar purchases. One wrong row shows a private purchase to a stranger.<br>
*What would change my mind:* a second source that names the person, such as a log of the old app.
</details>

## 6. Extensions

1. **A person leaves the group.** Export everything about them, then delete it. Find each place where their data still is. Think of the request keys, the copies and the logs. See lesson [3.41](../../03-data-engineering/advanced/41-ownership-lineage-privacy.md).
2. **Move to a database server without a stop.** Write only the plan: which steps, how you compare the two sides, and until when you can go back. See lesson [11.22](../../11-system-design/intermediate/22-migrations.md).
3. **A second worker.** Start the service with `--workers 2`. What breaks first? Guess, then test it with your own load.

## Check yourself

<details>
<summary>Why must the old route fill the column before you repair the old rows?</summary>

Otherwise it goes on making empty rows after the repair has finished. First stop the source, then clean up.
</details>

<details>
<summary>The control totals are equal before and after. What does that not prove?</summary>

That each purchase belongs to the right person. The totals count days and categories, not owners.
</details>

## Summary

- Before you change a service, find out where its database and its code disagree.
- First close the hole, then stop the source of bad rows, then repair, then demand. Each step has a way back.
- A move that may be stopped at any point works in small transactions and chooses only what is still wrong.

This is the end of course 1. You can take over a service, change it without breaking its users, and defend each decision with your own numbers. For systems with many services, go on to [course 11](../../11-system-design/README.md). For the data behind them, go to [course 3](../../03-data-engineering/README.md).

## Further reading

- [ALTER TABLE](https://www.sqlite.org/lang_altertable.html) in SQLite. What it can change, and the steps for everything else.
- [CREATE TRIGGER](https://www.sqlite.org/lang_createtrigger.html), with `RAISE`, the way a trigger refuses a row.
