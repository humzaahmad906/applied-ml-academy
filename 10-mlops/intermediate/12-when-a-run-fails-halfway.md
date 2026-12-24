# 10.12 When a Run Fails Halfway

It is Monday morning. The job that writes the call list has died after 50 of 100 customers. Somebody starts it again, and it finishes. On Tuesday the account team rings: some customers were called twice, and they are not happy.

Every job dies at some point. This lesson builds one that you can start again without thinking. For ordinary data, lesson 3.23 (Pipelines that can run again) did this. A model adds new ways to go wrong: a file with half a model in it, features from last week, and a second run that picks *other customers* because the model changed in between.

By the end you will be able to:

- decide which failures deserve a retry, and work out what a retry gains
- write a file that is either whole or not there
- give a rerun the same date, data and model as the first run
- fill in missed weeks without calling anyone about old news
- prove it by killing the job at every possible moment

**You need:** the runner from [lesson 10.11](11-a-pipeline-that-skips-work.md). **Time:** about 2 hours with the lab.

The code is [`code/reruns_lab.py`](../code/reruns_lab.py).

## 1. The problem: the same Monday, twice

The first version of our job appended its lines to one big file, `calls.csv`:

```python
with open("calls.csv", "a") as f:
    for line in lines:
        f.write(line + "\n")
```

It died after 50 lines. The second run did not know that, so it added all 100. Now the file holds 150 lines for this Monday, and the first 50 customers are in it twice.

A colleague repairs it: one file per Monday, opened with `"w"`, so that a second run starts from an empty file. And because nobody wants to redo old weeks, the job skips each Monday whose file exists. Now it dies after 50 lines again. The file for this Monday exists, with 50 customers in it. The next run sees the file and skips the week. **Nobody ever calls the other 50, and no error is shown.**

The second version is worse. Double calls are noticed on Tuesday. Missing ones are not noticed at all.

![A kill after 50 lines, then a restart: appending gives 150 lines, writing directly leaves 50, renaming gives 100](../images/reruns-three-ways.svg)

## 2. First question: should we try again at all?

Lesson 3.23 gave the test: *could the same call work in five minutes, with no change from us?* A lost connection could. A missing column could not. Lesson 1.29 (Calling an API that fails) built the growing waits. Here we ask what retries gain.

Say our weekly run has six steps, and each fails 5% of the time (example values). The run works only if all six work:

$$
1 - 0.95^6 = 1 - 0.735 = 26\%
$$

One week in four fails. Now let each step try once more. If the two attempts fail independently, a step fails with chance $0.05 \times 0.05 = 0.0025$:

$$
1 - 0.9975^6 = 1.5\%
$$

What if we retry the *whole run* once, not the step? Then both runs must fail: $0.265 \times 0.265 = 7.0\%$. That is nearly five times as many as with retried steps. **Retry the smallest part that failed.** With the cache of lesson 10.11 this is almost free: start the run again, and finished steps are skipped.

### The word that carries the sum

That word is *independently*. Split the 5% into two kinds: 1% are passing faults, such as a dropped connection, and 4% last longer than our wait, such as a wrong password or a bug. A retry removes nearly all of the first kind and none of the second:

$$
0.04 + 0.01 \times 0.01 = 0.0401 \qquad 1 - 0.9599^6 = 22\%
$$

So the same retry that seemed to bring 26% down to 1.5% brings it to 22%. Before you add a third attempt, look at your last ten failures and count how many would have passed by themselves. If only two would, more retries will not help.

For models there is one failure that you must never retry: **a check that said no.** If the data check of [lesson 10.6](../beginner/06-data-checks.md) finds a broken week, or the gate of [lesson 10.16](16-the-model-gate.md) refuses a model, that is an answer, not an accident. Retrying a training run with another seed until the gate opens is the same as picking the luckiest of many runs, the mistake of [lesson 10.4](../beginner/04-tracking-experiments.md).

## 3. Whole or not there

We want a file that has only two states: finished, or absent. Write to another name, then rename:

```python
def write_rename(folder, as_of, lines, plug):
    final = list_path(folder, as_of)
    part = final.with_suffix(f".{os.getpid()}.part")
    with open(part, "w") as f:
        for line in lines:
            f.write(line + "\n")
            plug()
        f.flush()
        os.fsync(f.fileno())
    plug()
    os.replace(part, final)
    plug()
```

(The `plug()` calls are for the lab. They mark the moments at which we may kill the job.)

- [`os.replace`](https://docs.python.org/3/library/os.html#os.replace) is **atomic** on Linux and macOS: anyone who looks sees the old state or the new one, never something between. If a file with the final name is already there, it is replaced.
- The two names must be on the same file system. So put the part file in the same folder, not in `/tmp`.
- `os.fsync` asks the system to push the contents to the disk before the rename. It matters when the machine loses power, not when only the program dies.
- The process number in the name keeps two running jobs out of each other's part file.

Lesson 3.23 kept a separate record of finished days, and a crash could fall between the work and the record. Here the finished file **is** the record, so there is no gap.

Object stores such as S3 have no rename, but they do not need it. Amazon's guide says that an update to a single key is atomic: a reader gets the old data or the new data, never part of it ([Amazon S3 guide](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html#ConsistencyModel), read on 23 December 2026). There are no atomic updates *across* keys. So if your result is three files, write a small fourth file last, which names them, and let readers start there.

### Half a model

A cut-off call list looks short. A cut-off model may look perfect.

If a crash cuts the file itself, loading it usually gives an error. The dangerous case is training that saves properly and stops early. Boosting adds one tree after another. Say you want 200 trees and save the model after every 20, so that a crash does not cost everything. The job dies after tree 40. The file `model.joblib` now holds a healthy model with 40 trees. It loads, it predicts, and its chances look normal. Only the scores are a little worse, and nobody knows why.

Two rules prevent it:

1. **A checkpoint and a finished model have different names.** Save `model.checkpoint` while you train. The name `model.joblib` appears once, by rename, after the last tree. Lesson 5.6 (Modules, data and the training loop) shows what else a checkpoint needs.
2. **Check it before the rename.** Our classifier counts its rounds. With early stopping off, as in `shop_lab.py`, this must hold:

```python
assert model[-1].n_iter_ == 200, "training stopped early"
```

## 4. A rerun needs the same three things

A whole file is not enough. The second run must also make the *same* list. That needs the same date, the same data and the same model.

### The date is an argument

If the job calls `now()`, a Monday job restarted on Wednesday makes a list for Wednesday. As in lesson 3.23, we pass the date in. The job never asks what day it is.

### The data as it was

`snapshot(orders, as_of)` uses only lines from before `as_of`. That is good, but it does not freeze anything. On Wednesday the order table may contain a Sunday order that arrived late. The rerun sees it, and a customer drops off the list. Two answers:

- If **no list for that Monday was ever finished**, use the newer data. Nobody saw the old result.
- If **a list was handed out**, it is history. Keep the file, and do not make it again without a reason you can write down.

[Lesson 10.13](13-point-in-time-join.md) gives this a proper name, known time.

There is a mirror image of this problem: **stale features**. The features job runs at 01:00 and writes `features.parquet`. The scoring job starts at 02:00 and reads it. One night the first job fails. The second reads last week's file and makes a complete, tidy, wrong list. Every customer who has not ordered since has a `days_since_order` that is seven too low. Starting one job an hour after another is not a dependency. So put the date in the file name, and check what is inside:

```python
assert (rows["as_of"] == as_of).all(), "features from another week"
```

### The model of that day

Ordinary data work has nothing like this. The Monday run uses the model that is the current one, the **champion**. It dies at 00:20. At 09:00 the team promotes version 2. At 11:00 somebody restarts the job. It asks for the champion, and gets version 2.

What does that do? Suppose the lists of the two versions share 70 of 100 customers (example value), and the team had already called 40 people from a first copy of the list. When the new list replaces it, about 30% of those 40, so 12 people, were called and are in no file. If one of them complains, you cannot say why they were chosen.

The rule: **ask which model was champion at the date of the list, not which one is champion now.**

```python
def champion_at(history, when):
    return [version for time, version in history if time <= when][-1]
```

This works only if every change of champion is kept with its time. The registry in [lesson 10.17](17-the-registry.md) keeps such a history, and its `resolve_at` answers this question. We also write the version into each line of the list, so the file explains itself.

What if version 1 was the *reason* for the trouble? Then you do want the new model. That is a decision, not a rerun: give the list its own name, and write down who decided ([lesson 10.28](28-incidents.md)).

## 5. A scheduler in ten lines

Now the scheduler. It has one job: find the Mondays that are due and not finished, and make them, oldest first.

```python
def fill(way, rule, make_list, folder, now, plug):
    for as_of in mondays(FIRST, min(now, LAST)):
        if not is_done(way, folder, as_of):
            version = champion_at(HISTORY, as_of if rule == "at the date" else now)
            WRITERS[way](folder, as_of, make_list(as_of, version), plug)
```

(`way` and `rule` let the lab compare the bad versions with the good one.)

It remembers nothing and looks only at the folder. So it does not matter why a Monday is missing: a crash, a dead server, or a job that never started. The next call fixes it.

This also changes how you schedule. "Run at 00:00 on Monday" has one chance a week. Call `fill` **every hour** instead. In most hours it finds nothing to do. After a crash, the next hour repairs it, and nobody gets up.

Two warnings:

- **It will repeat a bad week every hour.** If the job fails because of a bug, it fails 24 times a day. Raise one alarm for the missing list, not one for each attempt ([lesson 10.26](26-alarms.md)).
- **Two copies may overlap** if a run takes longer than an hour. With `write_rename` this wastes work but damages nothing: both make the same file, and the last rename wins.

## 6. Late lists and backfills

Suppose the server was down for three weeks. `fill` now makes three lists. Should the team call 300 people?

No. A list from three weeks ago describes customers as they were three weeks ago. Some have bought since. So making a list and *using* it are two decisions:

```python
def to_call(folder, now, max_age_days=3):
    due = mondays(FIRST, now)[-1]
    path = list_path(folder, due)
    return path if path.exists() and now - due <= pd.Timedelta(days=max_age_days) else None
```

The team only ever gets the newest list, and only while it is fresh. The three days are our choice: ask the people who use the list. Old lists are still worth making, because we can score them when their labels close.

Notice also that the team *fetches* the list. The job does not *send* it. If a job sends an email and dies before it can note that, a rerun sends it again. If you must send, give the message a fixed identity such as `calls-2011-05-16`, so that the receiver can drop the second copy.

### A backfill with a new model

A **backfill** makes results for past dates. With models there are two reasons to do it. Keep them apart:

| | Repair | Replay |
|---|---|---|
| Question | What should have been in the files? | What would the new model have done? |
| Model | the champion of each date | the new one |
| Where it goes | the empty place | another folder, never the real one |

A replay has a trap of its own. You train version 2 today, on everything up to today, and use it to make lists for May. Its scores in May are wonderful, because it has seen what those customers did in May.

An honest replay uses only a model that could have existed on that date. Work it out for the list of Monday 2 May 2011. A training row may be used when its 30 days are over:

- 2 May minus 30 days is 2 April, a Saturday.
- The last Monday on or before it is 28 March. Its label closed on 27 April.
- The next Monday, 4 April, closes on 4 May. Too late.

So the newest training snapshot is **28 March**, and that is where the training weeks of our time line end. The function `last_closed_monday` in the lab does this sum for any date.

## 7. The lab: kill it everywhere

To test that a job works *after dying*, we have to kill it on purpose.

The lab lives through the five validation Mondays with an invented history: version 1 (logistic regression) is champion at the start, and version 2 (boosting) is promoted on Monday 16 May at 09:00, nine hours after that week's list was due. An object called `Plug` counts every moment at which the job could die, and raises `Killed` at the ones we choose. The day after a kill, the job is started again.

`Killed` is a `BaseException`, so that no `except Exception:` in the job can survive it. A real job could not.

Four versions are compared:

1. append to one file
2. write directly under the final name
3. write and rename, using the champion of *now*
4. write and rename, using the champion *at the date*

Each goes through two tests. In the first, the month is lived once for **every single moment**, with one kill there. In the second, 300 months get **three random kills** each, for trouble that needs more than one. The final files must be the same, line by line, as those of a month without any kill.

> Run it yourself: `python code/reruns_lab.py --toy` for an invented shop, or `python code/reruns_lab.py` with the real data

How to read it:

- All four versions agree when nothing is killed. The script checks this and stops if it is false. So quiet tests would never show you a difference.
- For each version you see how many months were damaged, and the kind of damage: `too long` is double calls, `too short` is missing ones, `other model` is a list from the wrong version.
- Compare versions 3 and 4 with care. Only a kill in the week of 16 May can separate them. That is what a rare fault looks like: version 3 can pass most tests, and most months.

**What does zero prove?** In the first test, a zero is complete: every place where one kill can happen was tried. In the second, it is a sample. If the true share of damaged months were 1%, the chance to see none in 300 would be $0.99^{300} = 4.9\%$. So zero in 300 says "probably below 1%", not "never". And neither test covers a full disk, a power cut or two copies running at once.

## 8. The tool: Prefect

Prefect is a scheduler that you write as plain Python (free licence, version 3). A **task** is a step with retries. A **flow** is a function that calls tasks. This uses the functions of our lab, with `model_for`, `read_orders` and `list_lines` standing for your own code:

```python
from pathlib import Path

import pandas as pd
from prefect import flow, task
from prefect.schedules import Cron
from reruns_lab import Plug, list_path, mondays, write_rename

START = pd.Timestamp("2026-11-30")      # the first Monday of the job, an example

def passing(task, task_run, state):
    """Retry only faults that can go away by themselves."""
    try:
        state.result()
    except (ConnectionError, TimeoutError):
        return True
    except Exception:
        return False
    return False

@task(retries=2, retry_delay_seconds=[60, 600], retry_condition_fn=passing)
def fetch(as_of: str):
    return read_orders(before=as_of)

@task
def write(orders, as_of: str, folder: str):
    day = pd.Timestamp(as_of)
    write_rename(folder, day, list_lines(orders, day, model_for(day)), Plug())

@flow
def fill_weeks(folder: str = "lists"):
    Path(folder).mkdir(exist_ok=True)
    for day in mondays(START, pd.Timestamp.now()):
        if not list_path(folder, day).exists():
            as_of = f"{day:%Y-%m-%d}"
            write(fetch(as_of), as_of, folder)

if __name__ == "__main__":
    fill_weeks.serve(name="call-lists", global_limit=1, pause_on_shutdown=False,
                     schedule=Cron("0 * * * *", timezone="Europe/London"))
```

What each part does, from the Prefect pages on [retries](https://www.prefect.io/docs/v3/how-to-guides/workflows/retries), [schedules](https://www.prefect.io/docs/v3/how-to-guides/deployments/create-schedules) and [serving a flow](https://www.prefect.io/docs/v3/how-to-guides/deployment_infra/run-flows-in-local-processes), read on 23 December 2026:

- `retry_condition_fn` gets the failed state and says whether to try again. This is section 2 as code. Without it, a missing column is tried three times.
- `serve` starts a process that waits for work. `0 * * * *` means every full hour.
- By default, stopping that process pauses the schedule, so after a restart nothing would run. `pause_on_shutdown=False` prevents it.
- `global_limit=1` allows one run at a time.

You get a page that shows each run, its log and its failures, and retries that you did not write. You do **not** get the date as an argument, the rename, the model of that day or the rule for old lists. Without those, a scheduler only repeats your mistakes on time.

**Do you need it?** For one weekly list, a cron line that calls `fill` every hour, plus an alarm for a missing file, is a fair answer. Move to a scheduler when several people must see what ran, or when jobs wait for each other.

## 9. Where it breaks

- **Training that is not repeatable.** Rerun a training step without a fixed seed, and you get another model under the same name. Give each trained model a new version, and never train again just to fill a gap in the lists.
- **A list that is finished and wrong.** The file exists, so `fill` never touches it. To repair it, first move the bad file away, by hand, with a note. Do not delete it: it says what the team really saw.

## Exercises

**1. By hand.** A run has four steps. Each fails 10% of the time, independently. How often does the run fail with no retry, and with one retry for each step?

*Answer:* $1 - 0.9^4 = 34.4\%$. With one retry a step fails with chance 0.01, so $1 - 0.99^4 = 3.9\%$.

**2. Which model?** Version 5 is champion from 1 June, version 6 from 14 June at 10:00. On 14 June at 15:00 you undo the change, so version 5 is back. The list of Monday 14 June, 00:00, was never made. On 16 June you run `fill`. Which version makes it? And if the list had been due on 14 June at 12:00?

*Answer:* version 5 for 00:00, as it was champion then. For 12:00 it is version 6, although it was withdrawn later. If version 6 was harmful, that is a case for a decision, not for the rule.

**3. Spot the gap.** A job writes `scores.csv` with a rename, then `list.csv` with a rename, and skips a week if `scores.csv` exists. It dies between the two. What happens, and what is the smallest repair?

*Answer:* the scores exist, so the week is skipped, and the list is never made. Test for the *last* file, `list.csv`. The scores are then made again, which is safe.

**4. Harder.** Add late data to the lab. Let one Sunday order arrive on Wednesday, so that `make_list` depends on `now` as well. Which of the four versions now differ from the undisturbed month after a kill? Is that a fault?

*Answer:* all can, version 4 too, when the kill comes before the list is finished and the restart after the order arrives. By section 4 that is no fault, because no list was handed out. If you need the same list, save each Monday's rows first, with a rename, and make the list from that file.

## Check yourself

<details>
<summary>Why is a list with 50 names worse than a list with 150?</summary>

The short one looks finished. Jobs that skip existing files will never repair it, and nobody misses the other 50. Double names are noticed.
</details>

<details>
<summary>A retry should have cut failures from 26% to 1.5%, but they are still at 22%. What happened?</summary>

The sum assumed that attempts fail independently. Most of your faults last longer than the wait, or are bugs. Read them before you add attempts.
</details>

<details>
<summary>The Monday job is restarted on Wednesday, after a promotion. Which model should it use?</summary>

The one that was champion on Monday. Otherwise the restart changes who is on the list, and the record no longer explains the calls already made.
</details>

## Summary

- Retry passing faults only, and retry the smallest part. A check that says no is an answer.
- Write to another name, check, then rename. The finished file is the only record you need.
- A checkpoint is not a model. Never let the two share a name.
- A rerun needs the same date, the same data and the model of that date.
- Look for what is missing and fill it. Make old lists for the record, but never hand them out.
- Kill the job on purpose, at every moment, and compare with a run that nobody disturbed.

**Next: [10.13 The Join That Must Not See the Future](13-point-in-time-join.md).** We asked which model we had on Monday. Now we ask the same of every single value: what did we *know* on Monday?

## Further reading

- [Python: `os.replace`](https://docs.python.org/3/library/os.html#os.replace). The promise about atomic renames, and when it does not hold.
- [Prefect: retries](https://www.prefect.io/docs/v3/how-to-guides/workflows/retries). Delays, random extra waiting time and conditions.
