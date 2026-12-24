# 10.8 Run It Every Monday

Monday, 09:05. The account team calls: there is no list. You are on holiday, and the laptop that makes the list is closed in a drawer.

On Thursday a colleague finds your script and makes a list, "with the same program and the same model". It holds other names than Monday's list would have held.

The list has to be there every Monday, also without you. And when it should not go out, somebody has to know why.

By the end you will be able to:

- write a job that takes the Monday as an input and can run twice without harm
- hold a list when the week's orders look broken
- write a file so that nobody ever reads half of it
- go back to the previous model by changing one line
- notice a Monday on which nothing ran

**You need:** lessons [10.2](02-from-model-to-monday-list.md) and [10.6](06-data-checks.md). [Lesson 3.16 (Run It Every Day)](../../03-data-engineering/beginner/16-run-it-every-day.md) shows how to start a program by the clock, and why such a program often fails. It helps, but the lab works without it. **Time:** about 2 hours with the lab.

The code is [`code/every_monday.py`](../code/every_monday.py). It was tried on the invented shop only, so this lesson does not tell you what the real orders will say.

## 1. Which Monday?

Why did Thursday's list hold other names? Take the customer from lesson 10.1, with orders at noon on days 3, 40 and 95. The Monday is day 91. Suppose the job asks the computer for today's date and builds the features for that day:

| The job runs on | `days_since_order` | `orders_90d` | What went wrong |
|---|---|---|---|
| day 91, Monday | 50 | 2 | nothing |
| day 94, Thursday | 53 | 1 | the window moved, and lost the order of day 3 |
| day 96, Saturday | 0 | 2 | it knows the order of day 95, which nobody knew on Monday |

Check the second row. On day 94 the window covers days 4 to 93, so only day 40 is left. From noon on day 40 to the start of day 94, 53 full days have passed.

The Saturday row is the worst. If you judge that list later, it looks clever, because it has seen part of the answer.

So **the Monday is an input of the job, and never "today"**. We write `--date 2011-05-02`, and the job builds the features for that Monday, whenever it runs. That lets you repair an old Monday. Without `--date`, the job takes the newest Monday that has begun:

```python
def monday_of(moment):
    day = pd.Timestamp(moment).normalize()
    return day - pd.Timedelta(days=day.dayofweek)
```

`dayofweek` is 0 for a Monday and 3 for a Thursday. On Thursday 12 May 2011 this gives 12 - 3 = 9 May. So your colleague would have got Monday's list.

## 2. The job, step by step

| Step | If it fails |
|---|---|
| 1. Take the orders from before Monday 00:00 | no list, no status |
| 2. Load the model in use | no list, no status |
| 3. Check the last week of orders | the list is **held**, and the status says why |
| 4. Compute the features and the chances | no list, no status |
| 5. Write the file with all chances, then the list | perhaps a list, but no status |
| 6. Write the status, **last** | no status |

The **status** is a small JSON file for each Monday: the state, the model, the number of names, the problems, and the time at which the job finished. Because it is written last, it exists only if everything before it worked. So "no status" always means the same thing: this Monday is not done.

Everything lies in one folder:

```text
data/weekly/
    models/first/          from lesson 10.2
    in_use.txt             the name of the model in use
    in_use_log.txt         every change of it, with the reason
    chances/2011-05-02.csv all customers
    lists/2011-05-02.csv   the 100 to call
    status/2011-05-02.json what happened
```

## 3. Hold

Before the job makes a list, it checks the week with `check_orders` from lesson 10.6. The answer is a list of sentences. If it is empty, the list goes out, and the state is `sent`. If not, the state is `held`, and the sentences are in the status.

(Our job sends no mail. `sent` means that the list lies in `lists/`, where the team takes it from.)

**A held Monday has no list file,** not even one with a warning in it. At 09:00 somebody in a hurry opens what is there. If an older try left a list for this Monday, the job deletes it.

### Compared with what?

Lesson 10.6 gave the rule: compare with the data that the model learned from. The card of the model has the date, `labels_closed`: 27 April 2011. But look at our first Monday, 2 May. Its week begins on 25 April, two days *before* that date. If the reference went up to 27 April, the first days of the week would be compared with themselves. The check would complain that their invoices "are already in the reference".

So the reference ends at the earlier of the two dates:

```python
def check_week(orders, monday, labels_closed):
    end = min(monday - WEEK, pd.Timestamp(labels_closed))
    return check_orders(last_week(orders, monday), orders[orders["time"] < end], until=monday)
```

For 2 May that is 25 April. For 9 May the week starts on 2 May, so the reference ends on 27 April.

### A healthy week can ring

The week before 2 May 2011 is not an ordinary one. Monday 25 April was Easter Monday, and Friday 29 April was an [extra bank holiday](https://www.thegazette.co.uk/notice/L-59637-1268656) in England, Wales and Northern Ireland (read on 24 December 2026). If the shop was closed on that Friday, the check may say: "Usual trading days without any line: Friday." We do not know whether it does.

It will not name the Monday. `check_orders` looks from the first day *with* a line to the end of the batch, so a gap at the start of a week only makes the week look shorter. Monday 2 May and Monday 30 May were bank holidays too, and are just as easy to miss. So look yourself at the first date in the week.

If it rings, a person has two ways on:

- **The data is broken.** Get it repaired, and start the job again for the same Monday.
- **The data is right, and the week was special.** Release the list, with a reason:

```bash
python code/every_monday.py run --date 2011-05-02 --release "bank holiday on Friday 29 April, the shop was closed"
```

The reason is saved in the status, next to the sentences that it answers. With an empty reason, the list stays held.

Always run the job without `--release` first, and read every sentence. A bank holiday explains a missing Friday, but not prices that are 100 times too high.

## 4. What does the team get instead?

The honest minimum is a message with three parts: there is no list today, this is the reason, and this is when you will hear from me again.

If the calls matter, there is a stand-in. Last Monday's list was made from good data. The customers at places 101 to 200 were not on it. So take them:

```python
last = pd.read_csv("data/weekly/chances/2011-05-09.csv")
stand_in = last[last["rank"].between(101, 200)]
```

This works only because the job saves the chances of **all** customers, and not just the 100 names. That is the file `chances/2011-05-09.csv`:

| Column | Meaning |
|---|---|
| `customer` | the customer number |
| `chance` | the chance from the model in use |
| `base` | the chance from the four numbers on the card |
| `rank` | 1 is the lowest chance |
| `on_list` | 1 if the customer is on the list, else 0 |

Tell the team that these names are a week old, and that some of the customers may have ordered since. In lesson 10.9 we need the same file to judge the lists.

Which stand-in is safe depends on the fault. [Lesson 10.28](../intermediate/28-incidents.md) compares five.

## 5. Twice is the same as once

You are not sure whether the job ran this morning. You start it again. What should happen?

- The status says `sent`: the job changes nothing and tells you so. The team may have called half of the names already.
- The status says `held`: the job tries again. Perhaps the data has been repaired.
- There is no status: the job does the whole work. If an earlier try crashed, its files are replaced.

```python
before = read_status(home, monday)
if before and before["state"] == "sent":
    return before
```

## 6. Never half a list

The program writes the list line by line and dies after 60 of 100 names. A colleague opens the file. The team calls 60 people, and nobody ever learns of the other 40.

The cure is two lines. Write everything into a file with another name, and rename it when it is complete:

```python
unfinished = path.with_suffix(".tmp")
unfinished.write_text(text, encoding="utf-8")
os.replace(unfinished, path)
```

If the program dies while it writes, there is a `2011-05-02.tmp`, and nobody opens that. The file `2011-05-02.csv` is either whole or not there. The [Python documentation](https://docs.python.org/3/library/os.html#os.replace) says that a successful `os.replace` is atomic, a requirement of the POSIX standard that Linux and macOS follow. Atomic means that it happens in one step. The call may fail if the two names are on different file systems, so the unfinished file lies in the same folder (read on 24 December 2026).

In lesson 10.2 we wrote the list directly. The job does it this way for every list and status. [Lesson 10.12](../intermediate/12-when-a-run-fails-halfway.md) kills such a job at every possible moment and looks at what is left.

## 7. The model in use, and the way back

Which model makes the list? The job could take the newest folder. Then a model would go into use only because somebody saved it.

So we say it in one small text file. `in_use.txt` holds one word: the name of a folder in `models/`. To change it:

```bash
python code/every_monday.py use second --why "a trial of the tree model"
```

The command first tries to load the model. If the card does not fit, nothing changes. Then it writes the new name, and adds a line to `in_use_log.txt`: when, from which model to which, and why.

Now `second` turns out to be bad. The way back is the same command:

```bash
python code/every_monday.py use first --why "strange names on the list of 30 May"
```

You do not train anything, and you copy no files. It works because the folder `first` is still there, exactly as it was. That is why a name is used only once.

What about a list that `second` has already sent? It stays as it is. Its status says which model made it. The way back changes the next Monday, not the last one.

[Lesson 10.17](../intermediate/17-the-registry.md) does the same for a team, with versions and rights.

## 8. By the clock

Until now, you start the job. Lesson 3.16 explains **cron**, the small program that starts commands at fixed times, and the traps with folders and paths. For our job, the line would be:

```text
15 0 * * 1 cd /full/path/10-mlops && /full/path/10-mlops/.venv/bin/python code/every_monday.py run >> data/weekly/run.log 2>&1
```

That is every Monday at 00:15. The 15 minutes give the last orders of Sunday time to arrive. There is no `--date`, so the job takes the Monday that has just begun.

We have not tried this line, and you should not install it now. Our orders end in December 2011, so a job of this week would find no lines and hold the list.

### A job that did not run cannot say so

The laptop is closed, so cron does not run. The job does not start, so it cannot fail. Everything is quiet, just as on a good Monday.

So ask from outside:

```bash
python code/every_monday.py missing --from 2011-05-02 --until 2011-05-30
```

This lists the Mondays without a status. It finds a job that never started, and also one that crashed on the way. It does not list a held Monday, because that one has a status and a reason.

**Somebody else than the job must ask this question.** It can be a second timer on another computer, or a person with a note in the calendar for Monday at 08:30. If the same laptop runs both, both are silent together.

For such a second program, `run` and `missing` end with the exit code 0 if all is well, and with 1 if a person should look: a held list, a crash, a missing Monday.

## 9. The rehearsal

You now play the five Mondays of May 2011. All commands run from the folder `10-mlops/`. You need the model `first` from lesson 10.2. If you have no workbook, add `--toy` to every `use`, `run` and `missing`, and train with `--toy` as well.

> Run it yourself: `python code/every_monday.py hand`

This checks the table of section 1. Then choose the model:

> Run it yourself: `python code/every_monday.py use first --why "the first model"`

**1. The first Monday.**

> Run it yourself: `python code/every_monday.py run --date 2011-05-02`

| What you see | What to do |
|---|---|
| `sent` | Open the status and the list. The list must be the same as the one from lesson 10.2 |
| `held`, with a sentence about missing days or few lines | Look at a calendar for 2011. If a holiday explains *every* sentence, release the list with that reason |
| `held`, with another sentence | Look at those lines in the orders before you decide |

**2. Twice.** Run the same command again. The list must not change. Compare the time of the file.

**3. The next Monday.** Run 9 May. Leave out 23 May for now.

**4. A broken week.** From Thursday on, the prices of this week arrive in pence:

> Run it yourself: `python code/every_monday.py run --date 2011-05-16 --fault pence`

It should be held. Is the sentence clear enough for a colleague who has never seen this program? Look into `lists/`: there must be no file for 16 May. Write the message to the team, in three sentences. Then the shop "repairs" its data. Run the Monday again without `--fault`, and read the status.

If the week is *not* held, that is a finding too. Go back to section 7 of lesson 10.6.

**5. Another model, and back.** Save a second one, use it for 30 May, and go back:

```bash
python code/monday_list.py train --name second --kind boosting
python code/every_monday.py use second --why "a trial of the tree model"
python code/every_monday.py run --date 2011-05-30
python code/every_monday.py use first --why "the trial is over"
```

Read `in_use_log.txt`. Would a colleague understand what happened?

**6. What is missing?** Run `missing` from 2 to 30 May. It must name the Monday that you left out. Run that Monday now, late, and ask again. Lesson 10.9 needs all five.

> The whole rehearsal on the invented shop, with a test after each step: `python code/every_monday.py check`

## 10. Where it breaks

**The check is switched off.** It rang on three holidays, and somebody got tired of it. Write the holidays into the calendar before they come. If it rings on many ordinary Mondays, go back to lesson 10.6 and find out what has changed.

**`--release` becomes a habit.** If every held list is released within a minute, you have no check, only an extra step. Count the releases in the status files once a month, and read the reasons.

**Two starts in the same minute.** Both see no status, and both do the work. They also write to the same `.tmp` file. Lesson 10.12 deals with this.

**Another time zone.** The shop is in the UK, and the server's clock runs in another zone. At 00:15 on the server, it may still be Sunday in the shop, and orders are still coming in. The Monday belongs to the shop, so set the job to the shop's time.

**The orders change later.** The job can make an old Monday again only if the orders before that Monday are still the same. Late lines and corrections change the past. [Lesson 10.13](../intermediate/13-point-in-time-join.md) shows how to ask what was known at the time.

## Exercises

**1. By hand.** A customer orders at noon on days 10, 70 and 97. The Monday is day 100. Give `orders_90d`, `orders_30d` and the full days since the last order. Then do the same for a job that uses "today" and runs on day 102. (Answer: on Monday 3, 2 and 2. The windows cover days 10 to 99 and days 70 to 99. Two days later it is 2, 1 and 4, because the windows start on days 12 and 72.)

**2. The order of the files.** Why is the status written last? What does a Monday look like if the job crashed after the list was written? (Answer: the status promises that everything before it is done. After such a crash there is a list, but no status. `missing` shows this Monday, and a second run writes the same list again. If the status came first, it could say `sent` when there is no list, and no later run would repair it.)

**3. Friday is missing.** The week before 2 May rings with "Usual trading days without any line: Friday." What do you do, and what do you not do? (Answer: look at the calendar. 29 April was a bank holiday. If that explains it and there is no other sentence, release the list with that reason. Do not loosen the rule: in an ordinary week, a missing Friday is a real fault.)

**4. Harder: who asks?** `missing` can be forgotten too. Who should ask, and how would they learn that the asking has stopped? (There is no single right answer. Each timer that watches another timer can stop as well. A good solution ends with a person who *expects* a message every Monday, also when all is well: "2 May: sent, 100 names". If the message does not come, they notice.)

## Check yourself

<details>
<summary>Why is the date an input of the job, and not "today"?</summary>

The features depend on the day. A job that runs late would use another window and may know orders from after the Monday. With the date as an input, a late run makes the list that Monday should have had.
</details>

<details>
<summary>What does <code>held</code> protect?</summary>

The people on the phones, and the customers. There is no file from which somebody could call by mistake, and the status says why.
</details>

<details>
<summary>What does the way back need?</summary>

The old model, unchanged under its old name, and one file that says which model is in use. It needs no training.
</details>

<details>
<summary>Why can the job not report that it did not run?</summary>

Because it is not running. Somebody or something else must ask whether each Monday has a status.
</details>

## Summary

- The Monday is an input. A late run then makes the same list as a run on time.
- Check the week before you make the list. If it looks broken, hold the list and say why. A person can release it with a reason.
- Write a file under another name, then rename it. Write the status last. Then a second start does no harm.
- One line says which model is in use. The way back is the same command with the old name.
- A job that did not run is silent. Something outside must ask.

**Next: [10.9 Was the List Right?](09-was-the-list-right.md).** The list arrives on time, week after week. Nobody has asked yet whether the names on it were the right ones.

## Further reading

- Python, [`os.replace`](https://docs.python.org/3/library/os.html#os.replace). The one call that keeps half a list out of sight.
- [Lesson 3.16 (Run It Every Day)](../../03-data-engineering/beginner/16-run-it-every-day.md). Timers, paths, locks, and a page for the person on duty.
