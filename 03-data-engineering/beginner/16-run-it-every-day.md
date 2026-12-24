# 3.16 Run It Every Day

An example. One person at Mossgate Plants starts the pipeline every morning. Then they go on holiday. On Monday 12 January the owner opens the sales page, and it still ends at 7 January.

Nothing on the page is red. The numbers look normal. Four days are missing, and nobody can see it.

In this lesson the pipeline learns to run alone, to catch up, and to make noise when it cannot.

By the end you will be able to:

- show on the report up to which day it is complete
- write a schedule for cron, and avoid the usual reasons why it fails there
- keep two runs from working at the same time
- catch up on missed days, and stop at the first day that is not good
- notice that a job never started

**You need:** [lesson 3.15](15-first-pipeline.md). From course 1: [the shell](../../01-python-software-engineering/beginner/13-the-shell.md) and [logs](../../01-python-software-engineering/intermediate/23-settings-secrets-logs.md#5-why-print-is-not-a-log). **Time:** about 2 hours.

The code is in [`code/daily_run.py`](../code/daily_run.py). It puts a shell around `land`, `clean` and `publish` from the last lesson.

## 1. Put the date on the report

Start with the cheapest repair. Write one line at the top of the page:

```text
Complete up to Wednesday 7 January 2026.
```

On Monday the owner reads this line and calls you. No other check costs so little, because every reader does it for you.

The date must be true. It is not the time at which the program ran. It is the **last good day**: the last day for which this day and all days before it were loaded and checked. The sections below keep that promise.

The line also answers the question from lesson 3.15. A day without a row, up to the last good day, had no paid orders. A day after it is simply not known yet.

## 2. A schedule

Linux and macOS have a small program called **cron**. It wakes up every minute and starts the commands that are due. Its list is the **crontab**. Each line has five fields for the time, and then the command:

```text
┌ minute (0-59)
│ ┌ hour (0-23)
│ │ ┌ day of the month (1-31)
│ │ │ ┌ month (1-12)
│ │ │ │ ┌ day of the week (0-7, 0 and 7 are Sunday)
30 6 * * *   command
```

A star means "every". Read from left to right:

- `30 6 * * *` is minute 30, hour 6, every day: 06:30 each morning.
- `0 7 * * 1` is minute 0, hour 7, on day 1 of the week: Mondays at 07:00.
- `*/15 * * * *` is every 15 minutes.

`crontab -e` opens your list, and `crontab -l` shows it. Windows has the Task Scheduler, where you choose the same things in a window.

GitHub can start a program on a schedule too, with the workflows from [lesson 1.22](../../01-python-software-engineering/intermediate/22-automatic-checks.md). Its [documentation](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule) names some limits (read on 24 December 2026). A run can be delayed at busy times, and some may be dropped. The times are in UTC unless you set a time zone. And in a public repository, the schedule is switched off after 60 days without activity.

## 3. It works in my terminal, but not in cron

You test the command, it works, you put it into the crontab, and nothing happens. Cron does not start your command in your terminal, so three things are different:

| In your terminal | In cron | What to do |
|---|---|---|
| you are in the folder of the project | another folder, usually your home folder | `cd` to the full path first |
| `PATH` is long, so `python` is found | `PATH` is often much shorter | write the full path of Python |
| variables from your shell are set | they are not | pass options, or read settings from a file |

There is a fourth: you see the output, and here nobody does. Send it to a file. All together, in one line:

```text
30 6 * * * cd /full/path/03-data-engineering && /full/path/.venv/bin/python code/daily_run.py run --home data/daily >> data/daily/run.log 2>&1
```

`>>` adds to the end of the file, and `2>&1` sends errors to the same place. The folder `data/daily` must exist before the first run. Otherwise the shell cannot open the log file, and Python never starts. So make the first run by hand.

`command -v python` tells you the full path of your Python. And one trap: in a crontab the character `%` [means a line break](https://man7.org/linux/man-pages/man5/crontab.5.html), unless you write `\%`.

Do not put this line into your own crontab now. Our API only runs while you keep it open.

## 4. When the clock changes

In London, the clock goes back one hour on 25 October 2026. The time 01:30 comes twice that night. On 28 March 2027 it goes forward, and 01:30 does not exist ([lesson 3.11](11-dates-and-time-series.md#2-zones-and-clock-changes)).

What does cron do with a job at 01:30? The [manual of one common version](https://man7.org/linux/man-pages/man5/crontab.5.html) says that a time that does not exist never matches, and that a time that comes twice starts the job twice (read on 24 December 2026). Other versions differ.

You can avoid the whole question: **do not choose a time between 01:00 and 03:00**, or run the computer's clock in UTC. Our job at 06:30 is safe. And if it does run twice one day, lesson 3.15 made that harmless.

## 5. One at a time

One morning the API is slow. Somebody becomes impatient and starts a second run by hand. Now two programs fetch the same day into the same folder. One deletes the files that the other is about to read.

So the program takes a **lock** before it does anything: a small file that means "busy".

```python
try:
    lock = open(path, "x", encoding="utf-8")
except FileExistsError as error:
    raise AlreadyRunning(path.read_text(encoding="utf-8")) from error
```

The mode `"x"` creates the file and fails if it is already there. Why not ask first with `path.exists()`? Because two programs can both ask, both hear "no", and both go on. With `"x"`, looking and creating are one action, and only one program can win. You know this from the unique key in [lesson 3.6](06-writing-and-transactions.md#5-running-it-twice).

At the end, the program deletes the file. We write this as a context manager, `with one_at_a_time(path):`, so that the lock also goes away after an error.

### The lock that nobody holds

If the power fails or the program is killed, nobody deletes the file. The next morning the program sees the lock and stops, and so it does every morning after that.

So write into the lock **who** holds it and **since when**: the number of the process and the start time. A normal run takes minutes. If the lock is more than two hours old, the program logs an error that asks for a person.

It does not delete the old lock by itself. Perhaps the other run is still alive and only very slow. A person can check that in a minute, and then delete the file. The day itself is safe to run again.

## 6. Catch up

The simple program loads yesterday. If it missed four mornings, it loads one day and leaves a hole.

A better program asks: what is the last good day, and what is today? Everything in between is due.

```python
def days_to_run(last_good, today):
    day, end = date.fromisoformat(last_good), date.fromisoformat(today)
    days = []
    while (day := day + timedelta(days=1)) < end:
        days.append(day.isoformat())
    return days
```

(`:=` stores the new day and compares it in the same line.)

By hand: the last good day is 7 January, and today is the 12th. So 8, 9, 10 and 11 January are due. The 12th is not, because it is not over. If you loaded it at 06:30, you would get a few orders of the early morning and call the day complete.

`today` is an argument here as well. The program reads the clock in one place, at the very start, and it reads the shop's clock and not that of the computer.

**Oldest first, and stop at the first failure.** Suppose the 9th fails, and the 10th and 11th would work. Should they go on the page? Then the page would show days up to the 11th, with a hole in the middle, and "complete up to 11 January" would be false. So the later days wait. The page says 8 January, which is honest. The next run starts again with the 9th.

## 7. Four checks before the page

A run without an error is not yet a good day. After `clean` and before `publish`, `check_day(day, home)` asks four questions. It returns a list of problems, and an empty list is good.

1. **Is the raw folder complete?** The manifest is there, and all checksums fit.
2. **Is every order there once?** The order numbers in raw and in `clean_orders` are the same, and none is there twice.
3. **Does the money agree?** The rows for the report add up to the same total as the paid items. A join that drops or doubles rows is caught here.
4. **Are there any orders at all?** If there are none, did the source itself say "zero"?

The fourth needs care. **A missing file and a file with no rows are two different things.** On 8 January our shop had no orders. The API answered, and its total was 0. That is knowledge: nobody bought anything. We publish the day as empty and go on. If the API does not answer, we know nothing, so the day fails and waits.

If a check fails, `publish` is not called. The page keeps what it had:

```python
problems = check_day(day, home)
if problems:
    raise CheckFailed("; ".join(problems))
publish(day, home)
```

These checks compare the pipeline with itself. They do not see that a price arrived in pounds and not in pence, or that Monday has half as many orders as usual. [Lesson 3.24](../intermediate/24-data-quality-and-contracts.md) goes on from here.

## 8. Say what happened

Nobody watches the program, so it must leave three things behind.

**A log**, with a line for each step and each day, and the full error if one fails. It is for the person who repairs.

**An exit code**, for the program that started it. 0 means good. Ours uses 1 when a day failed, and 3 when another run is active.

**A status file**, for everybody else:

```json
{"last_good_day": "2026-01-11",
 "finished_at": "2026-01-13T06:30:09+00:00",
 "message": "2026-01-12 failed: Incomplete: ..."}
```

Here is the heart of the run:

```python
for day in days_to_run(last_good, today):
    try:
        load_day(day, base_url, home, after)
    except Exception as error:
        log.exception("%s failed", day)
        message, code = f"{day} failed: {type(error).__name__}: {error}", FAILED
        break
    last_good = day
    message = f"loaded up to {day}"
write_page(home, last_good)
write_status(home, last_good, message)
```

Usually you should not catch every `Exception`. Here it is right, because this is the outermost place. Whatever goes wrong, we want it in the log and in the status.

The status comes **last**, like the manifest in lesson 3.13. If the program is killed before that line, the status names an older day. The next run loads a few days again, and that does no harm. The other way round, the status would promise a page that was never written.

### Who tells you that it never started?

If the computer is off, nothing runs. So nothing fails, no log line is written, and no message is sent. **A job that never started cannot complain.**

So something **outside** must ask, at a fixed time: is yesterday on the page?

```python
def is_late(status, now, due="08:00"):
    if status is None:
        return True
    missing_nights = 1 if now.time() >= time.fromisoformat(due) else 2
    expected = now.date() - timedelta(days=missing_nights)
    return date.fromisoformat(status["last_good_day"]) < expected
```

By hand: it is 9 January, 08:00, and the status says 7 January. Yesterday was the 8th, so the page is late. At 06:40 on the same day it is not late, because the run may still come. Before 08:00 we expect only the day before yesterday, the 7th.

Computer off, API down, old lock: one question catches them all.

"Outside" means on another computer. If both run on one machine and the machine is off, both are silent. [Lesson 10.26](../../10-mlops/intermediate/26-alarms.md) is about good alarms.

## 9. One page for the person on duty

One day it breaks while you are asleep, or on holiday. Write a page for the person who gets the message. It is called a **runbook**. Here is the one for our pipeline:

```text
DAILY SALES PAGE
What it does   Every day at 06:30 it loads the orders up to yesterday.
Healthy?       python code/daily_run.py late --home data/daily
Why not?       Read "message" in data/daily/status.json, then the end of run.log.
Run again      python code/daily_run.py run --home data/daily
               This is always safe. It loads every day that is due.
One old day    the same, with --day 2026-01-07
Old lock       Check that no daily_run.py is active. Then delete data/daily/run.lock.
API is down    Call the shop's system team. Wait. Do not edit files in raw/.
Page wrong     Tell the owner first, then look for the reason.
Call           [name and number], from 08:00 to 18:00
```

Test it: give it to somebody who has never seen the pipeline. Every question is a missing line.

## 10. The lab: a week in January

> Run it yourself: `python code/daily_run.py data/daily_lab` (from the folder `03-data-engineering/`)

The date is an argument, so nobody has to wait. The lab plays the mornings from 8 to 13 January, and checks each result itself. It needs a new or empty folder, and it keeps the files there.

1. **8 January.** The first run loads the 5th, 6th and 7th.
2. **Four mornings without a start.** Each day at 08:00 the outside check must say "late". The pipeline itself says nothing at all.
3. **Monday the 12th, 09:00.** The run catches up. In the middle, a second program starts. It must end with exit code 3 and leave the status as it was. Notice 8 January: zero orders, and published as an empty day.
4. **A raw page is cut** after it landed. The day must fail, and the page must stay at 11 January.
5. **The API does not answer.** Compare this with 8 January in part 3. Both times there are no orders, but only one of them is knowledge.
6. **An old lock.** The program must refuse and leave the lock there. When a person has removed it, the day loads.
7. **7 January again.** The last good day must not move back to the 7th. The sum of the page is 11600 pence, as in lesson 3.15.

Then open `status.json`, `page.txt` and `run.log`. Is the reason for the failed day clear from the log?

### Be the scheduler yourself

Start `python code/shop_api.py --port 8103` in one terminal. In another, play the first two mornings:

> Run it yourself: `python code/daily_run.py run --home data/daily --today 2026-01-08 --first-day 2026-01-05`

> Run it yourself: `python code/daily_run.py late --home data/daily --now 2026-01-09T08:00`

`--first-day` is needed only once, because there is no status file yet. Now stop the API with Ctrl+C and run the 9th (`--today 2026-01-09`). Read the page and the status. Start the API and run it again. You have just repaired a pipeline.

## 11. Where it breaks

- **The alarm lives on the same machine as the job.** One power cut, and both are silent.
- **The laptop sleeps at 06:30.** Cron does not make up for a missed start. The next run catches up, but only when it comes. Use a computer that is always on. On a Linux server, a timer can start a missed run later ([lesson 9.3](../../09-cloud-kubernetes/beginner/03-remote-work.md#5-logs-and-timers)).
- **The log grows until the disk is full,** and then the pipeline stops because of its own log. Delete old logs, for example after 30 days.
- **A check warns every day.** After two weeks nobody reads it, and the real warning goes past as well. Repair the cause, or remove the check.
- **The status file is lost.** Without it, the program cannot know where to start. Ours stops and asks for `--first-day`. A program that quietly starts with yesterday would leave a hole.

Cron knows only the time. It does not know that one job needs the result of another, and it does not try again after an error. Tools that do are called orchestrators, and [lesson 3.23](../intermediate/23-orchestration-and-backfills.md) builds a small one.

## Exercises

**1. Read the schedule.** What do `15 5 * * 1-5` and `0 */6 * * *` mean? (Answer: 05:15 from Monday to Friday. And at minute 0 of every sixth hour: 00:00, 06:00, 12:00 and 18:00.)

**2. By hand.** The last good day is 27 February 2026, and today is 2 March. Which days run? (Answer: 28 February and 1 March. 2026 has no 29 February, and 2 March is not over.)

**3. Only a header.** The file for Sunday is there, but it has only the line with the column names. What do you do? (Answer: look at the manifest. If it says zero rows, it is a day without orders, and you publish it as empty. Without a manifest you cannot know, so ask the sender.)

**4. The old lock.** The lock is six hours old, and its process is gone. What do you check before you delete it? (Answer: that no run is active, also under another process number, and how far the last one came, in the log. Then delete the lock and start again. The day may safely run twice, because of lesson 3.15.)

**5. Harder.** The job starts at 06:30 and takes 10 minutes. When should the outside check ring? A colleague sets it to 06:41, and it rings every other week. What is wrong? (Answer: choose a time that leaves a person enough time to act before somebody needs the page, for example 08:00. A limit of 06:41 rings on normal days that are a little slow, and people learn to ignore it.)

## Check yourself

<details>
<summary>What does "complete up to 7 January" promise?</summary>

That 7 January and every day before it were loaded and checked. It says nothing about when the program ran.
</details>

<details>
<summary>9 January fails, but 10 January would work. Why not publish the 10th?</summary>

The page would have a hole, and its date would no longer be true. The later days wait until the 9th is repaired.
</details>

<details>
<summary>Why can the pipeline not send the message "I did not start"?</summary>

Because it is not running. Something outside, best on another computer, must notice that the page is late.
</details>

<details>
<summary>Why is the status file written last?</summary>

If the program stops earlier, the status names an older day, and some work is done twice without harm. If it were first, it could promise something that never happened.
</details>

## Summary

- Write "complete up to" on the page. It is the cheapest check there is.
- Cron starts your command in another folder and with other settings. Use full paths and a log file.
- A lock keeps two runs apart. If it is old, a person decides.
- Load every day that is due, oldest first, and stop at the first bad one. Zero orders and no answer are not the same.
- Something outside must ask whether the page is late.

**Next: [3.17 Project 2: A Small Daily Pipeline](17-project-small-daily-pipeline.md).** You have all the parts. In the project you put them together, for two weeks of data with six planted problems.

## Further reading

- [crontab(5)](https://man7.org/linux/man-pages/man5/crontab.5.html). All the forms of the five fields, with examples.
- [GitHub: the schedule event](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows#schedule). How to run a workflow at a fixed time, and its limits.
- [Python: `open`](https://docs.python.org/3/library/functions.html#open). The modes, `"x"` among them.
