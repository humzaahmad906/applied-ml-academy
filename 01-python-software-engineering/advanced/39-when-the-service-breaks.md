# 1.39 When the Service Breaks: Find the Fault

Monday, 11:38. Three messages have come in (*example*, like all numbers and people in this lesson):

> **Ann:** I cannot add anything.<br>
> **Ben:** Works for me.<br>
> **Cara:** Since when is it so slow?

The health check says ok. You have the log, a list of today's changes, and people who wait. If you now open the code and look for something odd, you will find something odd, and lose an hour.

This lesson gives you an order for that hour. Leading a group of people through an incident is the subject of lesson [10.28](../../10-mlops/intermediate/28-incidents.md).

By the end you will be able to:

- say within minutes how large a fault is, whom it hits, and since when
- decide whether to try a quick step first or to search first, with a sum
- write down ideas that can be proved wrong, and pick the check that separates them
- find one bad change among many with `git bisect`
- notice a fault that raises no error at all

**You need:** lessons [1.23](../intermediate/23-settings-secrets-logs.md) (logs), [1.28](../intermediate/28-how-a-request-travels.md) (status codes), [1.32](../intermediate/32-a-service-with-a-database.md) (the write lock) and [1.34](../intermediate/34-final-project-spendlog-service.md) (the service). **Time:** about 2.5 hours with the lab.

The code is in [`code/break_lab.py`](../code/break_lab.py) and [`code/make_bisect.sh`](../code/make_bisect.sh).

**The service this morning.** It is Spendlog from Project 4, a little older. It keeps its entries in SQLite. Each person has a key of their own, as in lesson 1.31, and needs it for reading too. Only `/health` is open. The log is written to another disk than the data.

## 1. How large, for whom, since when?

Is it one person with a bad connection, or everybody? In the last hour the log has 1,200 requests, and 84 of them ended with a 500. That is 7%, which sounds small.

Now split the same 84 by route:

| Route | Requests | Failed | Share |
|---|---|---|---|
| all `GET` | 1,110 | 0 | 0% |
| `POST /entries` | 90 | 84 | 93% |
| together | 1,200 | 84 | 7% |

Nearly nobody can write. **Always split before you judge:** by route, by status, by minute, and by person if the log knows the person.

The split also explains Ben, who only looked at his totals.

**Since when?** Take the 84 failures alone and look for the first one: 10:42. Before it, 6 writes in four minutes worked, about 1.5 a minute. After it, 84 writes in 56 minutes failed, again 1.5 a minute. So all writes fail since 10:42, and not 93% of them.

**What does one failure stand for?** The log counts requests, not purchases. If each person pressed the button four times, 84 failures are 21 purchases. Say "84 failed tries" until you know more.

**And Cara?** One slow answer at 10:20, before the first failure, and none like it since. Keep it for later.

Write each thing down with its time: "10:42 first failed `POST`." Later you will not remember what you saw and what you guessed.

## 2. Stop the damage before you understand it

The [troubleshooting chapter](https://sre.google/sre-book/effective-troubleshooting/) of Google's book on running services makes stopping the harm the first priority, and finding the cause the second (checked on 24 December 2026). You have four kinds of step:

| Step | Helps when | Costs |
|---|---|---|
| go back to the last version | it began with a release | the old version must be able to read what the new one wrote ([3.33](../../03-data-engineering/intermediate/33-shipping-a-pipeline.md)) |
| switch one part off | one part hurts the others | that part is gone |
| restart | something in memory or a lock is stuck | it **destroys evidence** |
| do nothing yet | the damage is small and does not grow | you must say so aloud, with a time to look again |

If you restart, first save the log and take one look inside the running process with `py-spy dump` ([lesson 1.11](../beginner/11-numpy-arrays.md)). It shows where each thread is waiting. After the restart nobody can know.

### Try first, or search first?

Someone says: "Just go back to yesterday's version." It takes 5 minutes. You think that finding the cause takes about 40. Let $p$ be the chance that going back helps.

- Search first: 40 minutes.
- Try first: 5 minutes, and if it did not help, 40 more. On average $5 + (1 - p) \times 40$.

Trying first is better if $5 + 40 - 40p < 40$, so if $p > 5/40$, which is 1 in 8. With 1.5 failed writes a minute, a try costs about 8 more failures, and a search costs 60.

**What would change my mind:**

- *It cannot be undone.* Then the sum is wrong, because the bad case costs more than 5 minutes.
- *It destroys the evidence.* Then the search afterwards takes longer than 40.
- *It cannot help.* Here the release came at 11:05 and the first failure at 10:42. The cause cannot come after its effect, so $p$ is about 0. Do not go back.

## 3. What changed?

It worked at 10:41, so something touched it. There are five places to look: a release, a setting, the data, the load, and time itself (a certificate that ran out, the first day of a month).

Your list for today:

| Time | Change |
|---|---|
| 08:00 | the backup copy runs every half hour (before: once a night) |
| 09:30 | the list of keys was tidied up, old entries removed, service restarted |
| 10:40 | the job that writes the yearly export was moved from the night to the day |
| 11:05 | release 2.4.0: shorter filter code, new text on the help page |

One falls away, because it came later. Three stand before 10:42, and the last of them only two minutes before. That makes it a good suspect. **It does not make it the cause.**

If you have no such list, start one next week. Three of these four lines are not releases.

## 4. Let each idea predict something

"Maybe the database has a problem" explains everything, so no check can prove it wrong. A useful idea also says what you would *not* see.

Write the ideas in a table:

| Idea | `POST` | `GET` | In time | Duration of the failed ones |
|---|---|---|---|---|
| the disk is full | all fail with 500 | fine | from one moment on | short |
| something holds the write lock | some fail with 500 | fine | comes and goes | as long as the timeout |
| a key was removed | 401 for some people | 401 for the same people | from the change on | short |
| the new release has a fault | depends on the change | depends | from the release on | any |

Now look for the cell that **differs**, and check that one first. "`GET` is fine" fits the first two rows equally, so it does not help you choose between them. The time does: every write since 10:42 has failed, without a gap. The duration does too: a waiting request takes seconds, and a full disk answers at once. Both leave only the first row.

Then go to the thing itself. `df -h` shows how full each disk is. The error text in the log says `database or disk is full`, which is [SQLite's code 13](https://www.sqlite.org/rescode.html). The new export job had filled the disk within two minutes.

If there is an error text, read it first. But "timeout" can have many causes, and two of the four mornings in the lab have no error text at all.

### Before you act, try to prove yourself wrong

Ask: **what would I see if I were wrong?** If the disk were not the cause, `df -h` would show free space, or the failures would have begun before the disk was full. Look for exactly that.

Now stop the damage: pause the export job, and move its half-written file to another disk. Do not delete it, because it is evidence. One `POST` of your own must then give 201, and the next ones in the log too.

## 5. Halve the search

If no idea is good enough, do not collect more. Cut the space in two, as in [lesson 1.7](../beginner/07-errors-and-debugging.md). There are three directions.

**In time.** When was the last good request? Our service writes its line when a request *ends*. A line at 10:30:14 with `ms=10003.0` belongs to a request that started at 10:30:04. For a slow fault, subtract the duration before you compare with the list of changes.

**Along the way of one value.** Is the amount right in the table? In the answer of the service? On the phone? You follow one value, as in [lesson 1.20](../beginner/20-reading-code-you-did-not-write.md).

**In the history.** Version A was good, version B is bad, and 16 commits lie between them, B included. Suppose that commit 11 is guilty, which you do not know:

| Test | Commit | Result | Still possible | How many |
|---|---|---|---|---|
| | | | 1 to 16 | 16 |
| 1 | 8 | good | 9 to 16 | 8 |
| 2 | 12 | bad | 9 to 12 | 4 |
| 3 | 10 | good | 11, 12 | 2 |
| 4 | 11 | bad | 11 | 1 |

Four tests, because $2^4 = 16$. For 100 commits it is seven, because $2^6 = 64$ is too few and $2^7 = 128$ is enough. Small commits pay off here: at the end you read only one.

### `git bisect`

Git does the bookkeeping. You name a bad and a good version, and git checks out the middle:

```bash
git bisect start main good        # first the bad one, then the good one
git bisect run uv run check_filter.py
git bisect reset                  # back to where you were
```

Here `good` is a tag on the last good version. The script `check_filter.py` answers with its exit code: [0 means good, 1 to 127 means bad, and 125 means "I cannot test this one"](https://git-scm.com/docs/git-bisect) (checked on 24 December 2026).

Three traps:

1. **A crash counts as bad.** Python ends with 1 after any exception. If an old version fails for another reason, git blames the wrong commit. So catch that case and exit with 125.
2. **The check is part of the history.** If the script is inside the commits, git changes it while it jumps around. Keep it out of them: untracked, or in another folder.
3. **The fault comes only sometimes.** Say that a bad version fails in half of the runs. One run then calls it good with a chance of 1/2, and git goes the wrong way. Run it ten times and call it bad if any run fails. The chance of missing it is $(1/2)^{10}$, about 1 in 1,000.

First ask whether the *old* version fails today too. If it does, the cause is outside the code, and bisecting finds nothing. That was so on our Monday: the export job was moved in a schedule.

## 6. The fault without an error

The worst fault has status 200. Suppose the pages of the service are cut by day alone, the mistake from [lesson 1.36](36-an-api-that-grows.md). Read our eight purchases, newest first, in pages of 3:

| Page | Purchases | Cents |
|---|---|---|
| 1 | 8, 7, 6 | 640 + 1500 + 300 = 2440 |
| 2 | 5, 4, 3 | 2130 + 6400 + 480 = 9010 |
| 3 | 1 | 1250 |
| together | seven of eight | 12700 |

The route `/totals` says 13000. The bus ticket of 2 March, 300 cents, is missing. No alarm on errors or on speed can see this.

Two things can:

**Compare two ways to the same number.** The sum of all pages must equal the totals. Run it once an hour on a real account. It finds faults that you have not thought of, because it knows nothing about their cause.

**Count something that should be about the same every day.** For example, how many entries arrive in an hour, or how many lists come back empty. Suppose that 2 of 100 lists are normally empty and after a release it is 60. You do not need to know why in order to stop and look. The price is false alarms, for example on a holiday. So let such a number send a message, not wake a person. Lesson [10.26](../../10-mlops/intermediate/26-alarms.md) is about alarms.

Our log has only the path, the status and the time. It cannot answer "how many items?".

## 7. After the repair

Now three small jobs, while you still remember.

**A test that is red on the broken version.** Write it, then run it against the *old* code. For a fault in the code, you already have it: it is the check that you gave to `git bisect`.

**One line that would have told us earlier.** On our Monday, 56 minutes passed until somebody looked. Compare two proposals:

- *Log the free space every ten minutes.* Say that 12,000 MB were free, and the export writes 100 MB a second. The disk is full after 120 seconds, between two lines. This helps only against a disk that fills slowly.
- *Ring when 5 writes in a row have failed.* At 1.5 writes a minute this takes a little over 3 minutes, so it rings before 10:46. That is 52 minutes earlier, or $52 \times 1.5 = 78$ failed tries fewer. And it works for many causes.

Take the second. Then repair the cause where it is: the job should ask, before it starts, whether its file will fit.

**A playbook page.** One page for each alarm, so that a tired colleague can start without you:

> **Writes fail in a row**<br>
> **What people see:** saving gives an error, reading works.<br>
> **Check:** `df -h` on the data disk. Then the last error text in `service.log`.<br>
> **Stop it:** pause the export job. Move its unfinished file to another disk.<br>
> **Repair:** run the job at night, with a check for free space before it starts.<br>
> **Tell:** everyone who uses the service: "Saving failed from ... to .... Please enter those purchases again."<br>
> **Last happened:** 23 March 2026, 56 minutes.

The review with the whole team is in lesson [3.40](../../03-data-engineering/advanced/40-when-data-breaks.md).

## 8. The lab: four mornings

The script writes the signals of a broken morning: `service.log` in the format of Project 4, `changes.txt` and `messages.txt`. There are four cases. The list of changes is always the same, and **in each case only one change is guilty**. Do not read the function `make` in the script yet, because it holds the answers.

Case 1 is the Monday that you have just read. Use it to learn the commands:

> Run it yourself: `uv run code/break_lab.py make 1 ~/spendlog-incident-1`

> Run it yourself: `uv run code/break_lab.py count ~/spendlog-incident-1 route status --since 10:38`

This is the table of section 1. Then find the first failure and the error text:

```bash
uv run code/break_lab.py count ~/spendlog-incident-1 minute --status 500
grep OperationalError ~/spendlog-incident-1/service.log | sort | uniq -c
```

`slow` shows p50 and p95 for each ten minutes: 50 and 95 of 100 requests took at most this long. `grep` looks for four digits before the point, and finds Cara's request:

```bash
uv run code/break_lab.py slow ~/spendlog-incident-1 --route "GET /totals"
grep 'ms=[0-9][0-9][0-9][0-9]' ~/spendlog-incident-1/service.log
```

Compare the two for 10:20. If p95 does not move, you see what it leaves out.

Now cases 2, 3 and 4, each in a new folder. For each one, write four lines **before** you open the answer:

1. How large, for whom, since when?
2. The cause, in one sentence.
3. What would prove me wrong, and did I look for it?
4. The first step that stops the damage, and one line that the log should have had.

<details>
<summary>Answer to case 2</summary>

No status is odd. The messages say that lists are empty while the totals are right. `slow --route "GET /entries"` shows it: after 11:05 the p50 falls far below its old value, and p95 stays. More than half of the lists are suddenly much *faster*, because there is nothing to read or send.

**Cause:** release 2.4.0. "Shorter filter code" lost the step that turns the category into small letters. The app sends `Food`, and the table holds `food`. Ben types `food`, so it works for him.

**What would prove you wrong:** the p50 falls before 11:05, or `category=Food` and `category=food` give the same list.

**Stop it:** go back to the last version. **Missing line:** the number of items in each answer. It gives away nothing private.
</details>

<details>
<summary>Answer to case 3</summary>

Some writes fail with `database is locked`, and each of them took a little over 10,000 ms. Counted by minute, they stand in groups that start at every full and half hour and last about three minutes. Reading is fine. The p50 of the writes hardly moves, and p95 jumps.

**Cause:** the backup copy, since 08:00. It holds the write lock for about three minutes. A writer waits up to its timeout of 10 seconds and gives up. A writer that comes in the last ten seconds waits and succeeds, so you may also find slow writes with 201. This is [SQLite's code 5](https://www.sqlite.org/rescode.html): only one connection may write at a time.

**What would prove you wrong:** failures between the groups, or a group after the copy has been paused.

**Stop it:** run the copy once a night again. To repair it, copy with [`Connection.backup`](https://docs.python.org/3/library/sqlite3.html#sqlite3.Connection.backup) in small steps (`pages=100`), so that writers get their turn in between. **Missing line:** start and end of each copy, in the same log.
</details>

<details>
<summary>Answer to case 4</summary>

There is no 500. But since shortly after 09:30, about one request in twenty gets a 401, on `GET` and on `POST`. Before, there was none.

**Cause:** when the list of keys was tidied up, one key was removed that is still in use. Cara's old tablet has it.

**What would prove you wrong:** 401 before 09:30, or 401 for people whose key is still in the list.

**Stop it:** put the hash of that key back, if you know that it belongs to Cara. Then make a new key for the tablet and remove the old one on an agreed day. Somebody must be called. **Missing line:** the owner of the key for each request, never the key.
</details>

### Find the commit

Case 2 ended at a release. The second script builds a small repository with a tag `good` and 16 later commits:

> Run it yourself: `bash code/make_bisect.sh ~/git-practice/bisect`, then `cd ~/git-practice/bisect`

Read `check_filter.py` first. Then predict the number of tests, and run the three `git bisect` commands from section 5. When git names a commit, read it with `git show` and that id. Why did the change look harmless?

## 9. Where it breaks

- **Repairing the first odd thing.** Cara's slow request was odd, and had nothing to do with the fault.
- **Two people, two changes, one minute.** It works again, and nobody knows why. One person changes things, and says so before.
- **A repair without proof.** "I restarted it, and it looks fine" is also true between two groups of case 3. Say what you would see if it had *not* worked, and wait long enough to see it. There, that means past the next half hour.
- **Asking who, not what.** After that question, people stop telling you what they did at 10:40.

## Exercises

**1. Split.** Another service had 600 requests and 30 failures. Its log also has the address of the client. 28 of the failures come from one address, which sent 40 requests. What is broken?

**2. Halve.** Between the last good release and the present bad one there are 40 commits, the last one included. How many tests at most?

**3. Write** a playbook page for "database is locked" with six lines.

**4. Judge.** A review ends with: "The cause was human error." What is missing?

**5. Decide.** A step takes 15 minutes and helps with a chance of 1 in 4. You expect to find the cause in 30 minutes. Try first, or search first?

<details>
<summary>Answers</summary>

**1.** For this address, 28 of 40 fail: 70%. For all others, 2 of 560: about 0.4%. The service works for nearly everyone. Look at this client first: its key, its version, what it sends.

**2.** Six. $2^5 = 32$ is less than 40, and $2^6 = 64$ is more.

**3.** One possible page:

> **What people see:** saving hangs for ten seconds and then fails. Reading works.<br>
> **Check:** count the 500s by minute. Do they come in groups? Which job runs then?<br>
> **Stop it:** pause that job. Do not delete the files beside the database.<br>
> **Repair:** shorter transactions, or a copy that does not hold the write lock.<br>
> **Tell:** the owner of the job, and the people whose entries failed.<br>
> **Last happened:** date, and for how long.

**4.** Why the mistake was possible, why nothing caught it, and what will be different. In case 4: nobody could see which keys were still in use. A sentence that ends at a person changes nothing.

**5.** Trying first takes $15 + 0.75 \times 30 = 37.5$ minutes on average, searching first takes 30. So search. The limit is $15/30$, a chance of one half.

</details>

## Check yourself

<details>
<summary>A change was made two minutes before the first failure. What do you know?</summary>

That it is a suspect, and that later changes are not. For more, it must predict something that the other ideas do not, and you must look.
</details>

<details>
<summary>Your check for <code>git bisect run</code> crashes on an old version. What does git conclude?</summary>

That the version is bad, because Python ends with 1. Exit with 125 when a version cannot be tested.
</details>

## Summary

- Count, then split by route, person and time. An average over all requests can describe nobody.
- Stop the damage first. A quick step that can be undone is worth a try if its chance is higher than its time divided by the time of the search.
- An idea must predict something that the others do not. Check that cell first, and ask what would prove you wrong.
- Halve in time, along the way of a value, and in the history. `git bisect` needs four tests for 16 commits.
- Some faults are green. Compare two ways to the same number.

**Next: [1.40 Final Project: Take Over Spendlog](40-final-project-take-over-spendlog.md).** You can design a change, make it safely, make it fast, and find out why it broke. The last project asks for all four, on a service that other people already use.

## Further reading

- [Effective Troubleshooting](https://sre.google/sre-book/effective-troubleshooting/), from Google's book *Site Reliability Engineering*. Ideas and tests.
- [git bisect](https://git-scm.com/docs/git-bisect). Also `skip`, and words other than "good" and "bad".
- [SQLite result codes](https://www.sqlite.org/rescode.html). What "busy" and "full" mean exactly.
