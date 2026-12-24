# 10.10 Project 2: Six Mondays

For six weeks you look after one model, alone. It is Monday 2 May 2011, and the first delivery of orders has arrived. The account team waits for its list.

Every Monday brings a new delivery. One of the six is broken, and nobody tells you which one. On another Monday a colleague hands you a model and says: "This one is better. Please use it from today." After the last Monday, the team lead wants half a page: what went out, and was it any good?

Project 1 proved that somebody can make your model again. This one proves that you can keep a model in use.

**You need:** lessons [10.2](02-from-model-to-monday-list.md), [10.3](03-the-same-result-twice.md), [10.6](06-data-checks.md), [10.8](08-run-it-every-monday.md) and [10.9](09-was-the-list-right.md). **Time:** one to two days.

The code is in [`code/project_six_mondays/`](../code/project_six_mondays/). It was tried on the invented shop only, so this lesson does not tell you what the real orders will say.

## The task

**In:** one trained model, and one delivery of orders for each Monday from 2 May to 6 June 2011.

**Out:** a list for every healthy Monday, a reason for every held one, a score sheet, and half a page to the team lead.

| File | Who writes it | What it does |
|---|---|---|
| `feed.py` | given | brings the deliveries, and hides what is wrong with them |
| `job.py` | **you** | your job |
| `check.py` | given | tests your job on six other Mondays |
| `report.md` | a form, **you** fill it in | the pass mark, the six weeks, the half page |
| `solution/job.py` | given | one possible solution. Open it afterwards |

`feed.py` makes three folders next to these files. `inbox/` holds the deliveries. `out/` is the home of your job, with the same folders as in lesson 10.8. `hidden/` holds the answers, so do not look into it.

## The start

All commands run from the folder `10-mlops/`. The path of the project is long, so give it a short name. Do this again in each new terminal:

```bash
P=code/project_six_mondays
python $P/feed.py start
```

This needs the workbook in `data/`. It trains the model `first` and draws the faults by chance. **No workbook?** Type `python $P/feed.py start --toy` for the invented shop, and add `--size 20` to every `run` and `look` below.

To begin again later, delete `hidden/`, `inbox/` and `out/` by hand, and keep your `job.py`.

## Step 1: Write the pass mark first

Open `report.md`. Before the first Monday, decide what would be good enough. Three lines are fixed: no list from a broken delivery, no list from a model that you have not looked at, and no Monday without a status.

Two lines are yours. How far below the rate of all customers must your lists be? And when would you go back to the four numbers?

Do a sum before you choose. With 100 names and a rate of 40%, luck alone moves one list by $1.96 \times \sqrt{0.4 \times 0.6 / 100} = 0.096$, almost 10 points either way. So "2 points better than all customers" is not a mark that one list can prove. Say what you will ask of the five closed lists *together*.

Why now? In July you will have seen the numbers, and any mark that you choose then will fit them.

## Step 2: Write the job

Start from the job that you know:

```bash
cp code/every_monday.py $P/job.py
```

It must understand these four commands. `check.py` uses exactly these names:

| Command | What it does |
|---|---|
| `job.py run --date D --orders FILE --home FOLDER` | makes or holds the list of one Monday, from one delivery. Also takes `--size 20` and `--release "why"` |
| `job.py look NAME --date D --orders FILE --home FOLDER` | compares the lists of the model in use and of the model `NAME` for one Monday. Writes no file. Also takes `--size 20` |
| `job.py use NAME --why "..." --home FOLDER` | changes the model in use, and adds a line to the log |
| `job.py sheet --today D --orders FILE --home FOLDER` | prints the score sheet, and saves it as `sheet.csv` in `FOLDER` |

What you have to change:

1. **The path.** `job.py` lies one folder deeper than the scripts it imports from. Put these lines before the imports from the course:

   ```python
   import sys
   from pathlib import Path
   sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
   ```

2. **The functions.** You now have two copies of `run`, `use` and `check_week`. If you repair one of them next month, the other stays broken. So delete them from your copy, and import them from `every_monday`. Keep only the part with the commands.
3. **The orders.** They come from the file in `--orders`: `pd.read_parquet(args.orders)`. `run` already cuts off everything from Monday 00:00 on. That is why you can make an old Monday from a later delivery.
4. **`look`.** This one is new. For one Monday, make the list of the model in use and the list of the other model. Print the average of `days_since_order` on each list, and one line of the form `shared: 57` with the number of names that are on both.
5. **`sheet`.** `sheet` from `was_it_right.py` does the work. Print the table, and save it as `sheet.csv` with `write_whole`. Keep the names of the columns, and leave the cells of an open row empty.

Take out what you do not need: `--fault`, `--toy`, `hand`, `check` and `missing`. `every_monday.py missing --home` still works for your folder.

Then test:

```bash
python $P/check.py
```

`check.py` plays six Mondays of the invented shop in a folder of its own. It breaks one delivery, offers a model, goes there and back, releases a held list, repeats Mondays, and compares every list with the right one. It names each test that failed. It takes about a minute, and it does not look at your own six weeks.

Go on when all tests pass. If you are stuck for more than an hour, read one function of the solution, close it, and write your own.

## Step 3: Decide what the team gets on a held Monday

Decide it before it happens. On the day itself, somebody will be on the phone.

| The team gets | Good | Bad |
|---|---|---|
| nothing, and a message | honest, and no wrong call | 100 calls are not made |
| the next 100 names of last Monday | good data, and nobody has called these people | the names are a week old |
| the list anyway | everybody is happy today | wrong customers are called, and nobody trusts the next list |

The second row needs one more thought. Some of these people may have ordered in the last week. Can you take them out? It depends on the fault:

- **Prices in pence.** The orders are there, and only the price is wrong. So you know who has ordered, and you can remove them.
- **The orders of Sunday are missing.** You can remove those who ordered up to Saturday. The buyers of Sunday stay on the list, and you cannot see them. Say so in the message.

Here is the stand-in, with an example date:

```python
import pandas as pd

folder = "code/project_six_mondays"
last = pd.read_csv(f"{folder}/out/chances/2011-05-02.csv")
new = pd.read_parquet(f"{folder}/inbox/2011-05-09/orders.parquet")
since = new[(new["time"] >= "2011-05-02") & ~new["cancelled"]]
waiting = last[(last["on_list"] == 0) & ~last["customer"].isin(since["customer"].dropna())]
stand_in = waiting.head(100)
```

The file is sorted by rank, so `head(100)` takes the next names in line. Save a stand-in in a folder of its own, never in `lists/`. It is not the list of that Monday, and the sheet must not judge it as if it were.

Write your choice and your reason into the report.

## Step 4: Play the Mondays

First put the model into use:

```bash
python $P/job.py use first --why "the first model" --home $P/out
```

Then, for each Monday from 2 May to 6 June, get the delivery and run the job:

```bash
D=2011-05-02
python $P/feed.py deliver --date $D
python $P/job.py run --date $D --orders $P/inbox/$D/orders.parquet --home $P/out
```

After each Monday, before you go on:

1. Read the status, and not only the word `sent`.
2. If the list was sent, open it. Would you call these people?
3. If it was held, read the sentences, and then the lines of the orders that they speak about. What happened, in your own words? Write the message to the team. Make the stand-in, if you chose one.
4. Fill in the row of the report. Do it now, because on 6 June you will not remember 9 May.

The next delivery is whole again, and it also holds the repaired lines of the old week. So the Monday that you held can be made later.

**With the real orders, a healthy week may ring too.** The week before 2 May had two bank holidays in it, and 2 May and 30 May were bank holidays too (lesson 10.8). Read the sentence and look at the lines. Then either release the list with a reason, or keep it held. Both are fine if the report says why. So your six weeks may have more than one held Monday.

**It can also happen that a broken week does not ring.** Nobody has tried the checks on these weeks of the real orders. If a list looks strange although the check was silent, trust your eyes and write it down.

## Step 5: The offered model

The delivery of 16 May brings a folder `new_model/` and a `note.txt`. Stop before you run the job for that Monday.

A model file can run code when it is opened (lesson 10.2). This one comes from a colleague in your own team, so you may open it. For a file from outside, the project would end here.

Read the note, then the card in `new_model/model.json`, and compare the card with that of `first`. Does the card support what the note says?

Now give the model a place next to the first one, and look at both lists for the same Monday:

```bash
D=2011-05-16
cp -r $P/inbox/$D/new_model $P/out/models/new_model
python $P/job.py look new_model --date $D --orders $P/inbox/$D/orders.parquet --home $P/out
```

You cannot know yet which list is *right*. The answers come in 30 days. But two numbers tell you a lot today:

| What you see | What it means |
|---|---|
| Nearly all names are shared | The new model changes little. It can wait until somebody has shown that it is better |
| Some names are shared, and both lists have customers who were silent for a long time | Two reasonable opinions. Ask the colleague how the score was measured, and on which weeks |
| Almost no name is shared | At most one of the two can be right. Do not send the new list |
| The new list is full of people who bought last week | Something is wrong. A list of people who have just bought is not a list of people who are leaving |

Decide, and write one friendly sentence to the colleague: what you saw, and what you need before you can use the model.

## Step 6: Drill the way back

You decided about the model. Use it now for one minute, on purpose, **without making a list**:

```bash
python $P/job.py use new_model --why "drill, no list is sent" --home $P/out
python $P/job.py use first --why "the drill is over" --home $P/out
```

Why practise this? One day you will need the way back while people wait. Then you want to know that it works, and how long it takes. Look at `in_use.txt` and at the last lines of `in_use_log.txt`.

Only now run the job for 16 May. Its status must say `first`.

## Step 7: Go to 4 July

You have played the last Monday, 6 June. How many of your lists can you judge on that day? Only the one of 2 May, which closed on 1 June. So wait, and go to 4 July:

```bash
D=2011-07-04
python $P/feed.py later
```

This delivery holds all orders before 4 July. **First make the Monday that you held,** from this delivery:

```bash
python $P/job.py run --date 2011-05-09 --orders $P/inbox/$D/orders.parquet --home $P/out
```

(9 May is an example. Put in yours. If you held a healthy week because of a holiday, the check rings again: add `--release` with the reason.) Nobody can be called from this list any more. We make it so that the sheet is complete: what would the model have said if the data had been right? Mark it in the report as "made too late to be called".

Then the sheet:

```bash
python $P/job.py sheet --today $D --orders $P/inbox/$D/orders.parquet --home $P/out
```

Five rows must be closed: the list of 30 May closed on 29 June. The list of 6 June closes on 6 July, so its row must be empty. Read the closed rows as in lesson 10.9, and compare them with your pass mark from step 1. Do not change the mark now.

4 July is also our first test Monday (lesson 10.1). We only use orders from before it, so this project does not look at the test weeks.

## Step 8: Half a page to the team lead

The last part of `report.md` is for a person who makes phone calls. They do not know what a log loss is, and they do not need to. Write five short parts:

1. **What went out.** How many lists, and for which Mondays.
2. **What was held, and why.** One sentence for the reason, one for what they got instead.
3. **How good the lists were.** Out of 100 names, how many bought on our lists, and how many of all customers? Say in the same sentence how far luck can move this.
4. **What you cannot say.** There is always something. For example: nobody was called in this data, so you do not know whether a call helps.
5. **What you will do next.** Keep the model, go back to the four numbers, or wait until a date.

Give the page to somebody who does not know the project. Ask them to tell you in their own words what it says. If they get it wrong, change the page. If you have nobody, read it yourself after a night's sleep, and look for the one sentence that a team lead would misunderstand.

Now, and not before, look at what was hidden:

```bash
python $P/feed.py open
```

<details>
<summary>What was wrong with the offered model? Open this after your report is done</summary>

It learned with the answers turned round: 1 for a customer who stayed away, and 0 for one who bought. So it gives the chance of *not* buying, and its lowest numbers belong to the best customers.

Every number lies between 0 and 1, and nothing crashes. The card says "chance to buy again", because it was filled in by the same function as every card. The card can be wrong like anything else. It says what somebody meant to do. It also shows the same training weeks as `first`, although the note speaks of more weeks.

A good score proves little here. If the colleague tested the model with the same turned answers, the score looks fine. Only the list showed it, to somebody who looked at the names.
</details>

## How this shows that you can do the work

| Skill | From lesson | Where it shows |
|---|---|---|
| A model with a card, used by another program | 10.2 | the folder `models/`, and your job |
| The same result twice | 10.3 | a second run changes nothing |
| Noticing broken data | 10.6 | the held Monday |
| Hold, release, go back | 10.8 | the status files and the log |
| Judging a list honestly | 10.9 | the sheet, and your words about luck |

Give yourself one point for each line that you can *show* to somebody:

1. The pass mark was written before the first Monday.
2. The job takes the Monday as an input.
3. A second run changes nothing.
4. The broken Monday was held.
5. The message to the team says why, in one sentence.
6. The stand-in was chosen with a reason.
7. Both lists were compared before a decision about the new model.
8. The offered model made no list.
9. The way back was used, and it is in the log.
10. The sheet has no number for an open list.
11. The report says how far luck can move the rate of 100 names.
12. The report names one thing that you cannot know.

**10 to 12 points:** you can look after one model. **7 to 9:** close the gaps. **Below 7:** do the rehearsal of lesson 10.8 again, then come back. Lines 4 and 8 are required, whatever the sum is.

## Where it breaks

- **You expected the fault.** You knew that one delivery was broken, so you read every status with care. In real life nobody tells you, and the 40th quiet Monday is the dangerous one.
- **Six weeks are few.** They all lie in May and June. The sheet says nothing about November, when the shop is busy.
- **You were the only judge.** You built the job, held the list and wrote the report.
- **Two faults are not all faults.** Try `no_customer` in lesson 10.6 to meet one that is harder to see.

## Go further

1. **Play it again** with new hidden faults. The second time, measure the minutes from the delivery to the message for the team.
2. **Six real weeks.** Take a small file of your own that changes every week, and run a job on it each Monday.
3. **A message for `held`.** Let a second program read the status files every Monday, and write one line to you, also when all is well. Lesson 10.8 says why that program must not be the job.

## Check yourself

<details>
<summary>Why can you make the held Monday from a later delivery, without seeing the future?</summary>

The job cuts off all orders from that Monday 00:00 on before it does anything else. What is left is what should have been known on that Monday.
</details>

<details>
<summary>You had no answers yet on 16 May. How could you still refuse a model?</summary>

By looking at its list. If it shares almost no names with the list in use and is full of people who have just bought, it cannot be a list of people who are leaving. That needs no labels.
</details>

<details>
<summary>Why must the stand-in not go into the folder <code>lists/</code>?</summary>

The files there are the lists of the model for that Monday. A stand-in comes from older chances. If the two are mixed, nobody can say later who was called and why.
</details>

## Summary

- One model in use needs a job, a check, a way to hold, a way back and a score sheet. You have now used all of them together.
- Decide the pass mark and the stand-in before you need them.
- Look at the list of a new model before it goes into use. A card and a score are only what somebody says.
- Practise the way back on a quiet day.
- A report for the team says what went out, how much is luck, and what you do not know.

**Next: [10.11 A Pipeline That Skips Work](../intermediate/11-a-pipeline-that-skips-work.md).** You can now put one small model to work: rebuild it, run it every week, hold a broken list, go back to the old model and say how good the lists were. This is the end of the Beginner level, and a good place to stop. If you go on, Intermediate starts with a script that takes 19 minutes, whatever you change.
