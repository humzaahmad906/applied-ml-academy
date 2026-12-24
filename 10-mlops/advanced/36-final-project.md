# 10.36 Final Project: Ready for Monday

One model runs every Monday, and you know every screw in it. Now the shop asks for a second one.

The stock planner wants to know how much money the known customers will spend in the next 30 days. The sales team wants 50 names: the customers who will probably spend the most, for a personal message. (The shop and its orders are real. The planner and the sales team are our invention.)

The model itself is an afternoon of work. This project is about everything around it. You are done when **somebody who has never spoken to you** can rebuild the model, get through a Monday on which something is broken, and find out who approved it.

**You need:** the Advanced lessons before this one, and projects [10.7](../beginner/07-project-rebuild.md), [10.19](../intermediate/19-project-pipeline.md) and [10.29](../intermediate/29-project-bad-month.md). If you started the course at Advanced, read those three first and run the first command of each: this project uses their code. **Time:** about three days, plus half a day of a stranger's time.

The code in [`code/final_project/`](../code/final_project/) was tried on a small invented shop only, never on the real data, so this lesson reports no results.

| File | What it holds |
|---|---|
| `task.py` | what is special about this model: label, models, baseline, score, gate |
| `project.py` | one command for each step, built from the labs of this course |
| `settings.json`, `statement.json` | the settings of the model, and the words that only people can write |
| `brief.md`, `stranger.md`, `report.md` | three forms |

## 1. Choose your model

**The default** uses the orders you already have. The rows and features are those of lesson 10.1. Only the label is new: pounds spent in the 30 days after the Monday.

**Or bring your own.** You learn more, if all of this is true:

- The data has a clear licence, and nothing private in it.
- Every record has a **date**, and there is at least a year of them.
- The label closes after a known time, such as 30 days.
- You can name one person who would use the answer, and the day on which they need it.
- A wrong answer does little harm while you learn.

Then rewrite `task.py` and keep its names. Lesson [10.34](34-one-way-in.md) explains these names. `python code/way_in_lab.py check code/final_project/task.py` tries your file with ten tests before you train anything real. You will also need your own version of three things that know the shop: `snapshot`, `check_orders` and the hidden faults. The ten tests know it too: give `way_in_lab.py` your own orders and your own `TODAY`.

Fill in `brief.md` and commit it before the first run. Two lines come from lessons [10.30](30-from-request-to-model-design.md) and [10.33](33-cost-and-switching-off.md): the day on which you will know whether the model helps, and what a year of it costs.

## 2. Pick a score that wants the right thing

This is the one new idea in the project, and it decides whether the model is any use.

Ten customers. In the next 30 days, six spend nothing, three spend £100 each, and one wholesaler spends £1,700. The total is £2,000, so the mean is £200. The middle value, the median, is £0.

Suppose we must give everybody the same estimate. Which is better, 0 or 200?

**The average absolute error** says:

- Estimate 0: the errors add up to $3 \times 100 + 1{,}700 = 2{,}000$, so 200 per customer.
- Estimate 200: they add up to $6 \times 200 + 3 \times 100 + 1{,}500 = 3{,}000$, so 300 per customer.

So 0 wins. And a planner who adds up ten zeros orders nothing. The absolute error is smallest at the **median**, and with many zeros the median is useless for a total.

**The squared error** is smallest at the mean, which is what a total needs. But look at who decides. With the estimate 200, the wholesaler alone adds $1{,}500^2 = 2{,}250{,}000$ to a sum of 2,520,000. That is 89%. One customer steers the whole model.

**The Poisson deviance** lies in between. For a true value $y$ and an estimate $m$:

$$
d(y, m) = 2\left(y \ln\frac{y}{m} - y + m\right), \qquad d(0, m) = 2m
$$

Where is it smallest, if everybody gets the same $m$? Take the derivative of the sum and set it to zero:

$$
\sum_i 2\left(1 - \frac{y_i}{m}\right) = 0 \quad\Rightarrow\quad m = \text{mean of the } y_i
$$

So it also asks for the mean. Now the example with $m = 200$:

- six customers with 0: $6 \times 400 = 2{,}400$
- three with 100: $3 \times 2 \times (100 \ln 0.5 + 100) = 3 \times 61.4 = 184$
- the wholesaler: $2 \times (1{,}700 \ln 8.5 - 1{,}500) = 4{,}276$

Together 6,860, and the wholesaler's part is 62%. Still large, but the others now have a voice. The scikit-learn guide [confirms](https://scikit-learn.org/1.8/modules/model_evaluation.html) that this score asks for the expected value (read 23 December 2026). Both models in `task.py` learn with it.

The number itself means nothing to a planner. So the gate also reports two others:

- **The total:** the sum of the estimates divided by the money really spent. 1.00 is perfect.
- **The money captured:** what our 50 names spent, divided by what the best possible 50 names spent.

For the second one the script prints a rival that needs no model: sort the customers by past spend. If the model does not beat it, the sales team needs a sorted table, not a model.

**Two choices inside the label.** It counts orders that are later returned, because nobody knows on Monday what will come back. And one huge order that is cancelled the next day counts too. Look at the ten largest labels in your training rows before you train. Write in the brief whether you keep them.

## 3. Fix the bar

| Part | Mark |
|---|---|
| Beats the baseline | the whole range of the change in deviance is below zero |
| Total | between 0.80 and 1.25 times the real one |
| UK and other customers | neither group is clearly worse by more than 2% |
| Rebuild | a stranger gets the same estimates, within $10^{-9}$, on the same machine |
| Surprise | the stranger sends no list with broken data |
| Approval | the stranger finds who said yes, for any date you name |

The baseline is the mean spend of similar customers in the training rows: four groups by days since the last order, times three groups by past spend. The ranges come from drawing whole customers, as in [lesson 10.16](../intermediate/16-the-model-gate.md).

The first three numbers are choices. Ask what a total that is 25% too high would cost the planner, and change `TOTAL_BAND` **now** if the answer hurts.

## 4. The stations

Put the workbook in the folder `data/` of the course, as in lesson 10.1. Create your own `pyproject.toml` and `uv.lock` in `code/final_project/`, as in [project 1](../beginner/07-project-rebuild.md), and add `scipy`, which the canary lab needs. The stranger will install from them. You can work in the environment of the course.

### Build

```bash
python code/final_project/project.py build --today 2011-07-04 --why "first try"
```

`--today` sets the clock. The run sees nothing from later. It stores the raw file under its hash, checks the newest week, trains, judges and tracks.

The weeks follow from the date. The gate uses the five newest Mondays whose labels are closed, and training ends early enough that no training label reaches into them. For 4 July:

- The newest closed Monday is 30 May, because 30 May plus 30 days is 29 June. So the gate weeks are 2 to 30 May: the validation weeks of lesson 10.1.
- The last training label must close before 2 May. The snapshot of 28 March closes on 27 April. The next one, 4 April, closes on 4 May: too late.

Try settings on this date as often as you like, and give each try a `--why`. Then commit, and open the test weeks **once**:

```bash
python code/final_project/project.py build --today 2011-09-05 --why "release" --register
```

On 5 September, the same rule gives the gate weeks 4 July to 1 August: our frozen test. The script tells you how many earlier runs used the same gate weeks. For this one the answer should be 0.

`build` stops before training if a rule for the newest week is broken, and it has no switch to go on. Look at the lines first. If the week is healthy and the limit is too tight, change the limit in `check_orders` (lesson [10.6](../beginner/06-data-checks.md)) in its own commit, with your reason.

If the gate says no, that is a result too. Report it, and offer the planner the baseline. `promote` will refuse this model. You can still practise the other stations with a model from the development weeks: register it with `--today 2011-07-04`, use that date for its record, and say in the report that this is practice.

### Record, approve, promote

Fill in `statement.json` as in [lesson 10.32](32-the-model-record.md). Then:

```bash
python code/final_project/project.py record 1 --today 2011-09-05
python code/final_project/project.py approve 1 --name "Sam" --role owner --today 2011-09-05
python code/final_project/project.py promote 1 --who you --why "passed the gate" --today 2011-09-05
```

`record` lists what is missing, and `promote` refuses until nothing is. Your own approval does not count for a promotion that you run, so find a real second person. Running `record` again deletes the approvals, because they covered the old text.

### The weekly job

```bash
python code/final_project/project.py monday --date 2011-09-05
```

It writes one list and one line per customer in the prediction log. A second run for the same date changes nothing. If a rule is broken, an estimate cannot be used, or the total jumps by more than a factor of 1.5, the list is **held**. A person can release it with a name and a reason, and both are saved next to the list.

Run the five Mondays up to 3 October.

### Retrain, shadow, canary

On 3 October, build a second version with newer data (`--register`), and record and approve it. Then let both answer:

```bash
python code/final_project/project.py shadow --old 1 --new 2 --dates 2011-10-03 --today 2011-10-03
python code/final_project/project.py monday --date 2011-10-10 --candidate 2 --share 0.1
```

The shadow shows whether version 2 runs, and how much its list differs. It cannot say which one is better, because no label of that week is closed. Repeat it with `--today 2011-11-07`, and the script judges the closed week.

The canary gives version 2 to a tenth of the customers. What does the stop rule of [lesson 10.22](../intermediate/22-canary.md) prove here? Less than it seems. After 77 clean answers it says `promote`. With an example of 1,500 customers, a tenth is 150, so one Monday is enough. But those 150 answers come from one job on one file. If the file is fine, they are all fine together. The rule assumes independent answers, and these are not. So the canary tests the **path**: loading, scoring, writing, logging. Whether the estimates are good must come from the gate and the closed weeks.

Promote version 2, and then go back once with `undo`, before you need it.

## 5. Leave one thing out

Your project must miss one part of this course **on purpose**, with a reason. This is harder than adding one.

Here is a worked decision. **Should this model have a feature store?** (The hours and prices are examples.)

| | |
|---|---|
| What it gives | features in milliseconds, for many readers at once |
| Who needs that here | nobody: one job reads them, once a week |
| What it costs | 16 hours to build, 2 hours a month to look after |
| In the first year | $16 + 12 \times 2 = 40$ hours, at £40 an hour: £1,600 |
| What we lose without it | nothing today: training and the weekly job call the same `snapshot` function |
| What would change my mind | a second service that needs the same features while a user waits |

The last line is the important one. "We do not need it" is an opinion. "We need it when this happens" is a decision that somebody can check next year.

Good candidates: a feature store, a service, the canary, automatic retraining. Bad candidates: checks, the way back, the record. Leaving those out saves time only until the first bad Monday.

## 6. The stranger

Everything so far could work only because *you* know where things are. Now test that.

Write a README of one page: what this is, how to install it, how to rebuild the champion, what to do on Monday, what to do when a list is held, and who to call. Then hide a fault:

```bash
python code/final_project/project.py surprise
```

This picks one data fault from project 4 and one start date. It also moves the old lists aside, so that the ten Mondays can be played from the start. You do not know the answer either.

Give a person the repository, your `work/` folder and `stranger.md`. They need Python, not machine learning. Then comes the hard part: **sit on your hands.** Do not answer questions. Write each one down. A question is a hole in the README.

Their six tasks are on the sheet. For these two, know what a good result looks like:

- **The rebuild.** `python code/final_project/project.py rebuild 1` finds the run, takes the data from the store by its hash, trains again and compares every estimate. It warns if the code is not the code of that run. A careful stranger then goes back to the right commit. On another machine a tiny difference may appear ([lesson 10.3](../beginner/03-the-same-result-twice.md)). Note its size, and do not raise the tolerance to hide it.
- **The bad Monday.** The job may hold the list by itself. That is half of the answer. Does the stranger find out *why*, and do they know what to send instead? A good README names the stand-in, for example the last good list in `work/lists/`. If it says only "check the alarm", they will use `--release`. Nobody repairs the data in this drill, so all later Mondays stay held.

At the end, look at the fault with `surprise --open`.

> Run it yourself: the commands above in this order, then fill in `report.md`. Read the gate's reasons before its verdict.

### How to read the outcome

- **The stranger did it all, with no question.** Rare. Check that they really worked alone.
- **They stopped at the installation.** The most useful failure. Repair the README, and give it to a *new* stranger. The first one knows too much now.
- **They released a broken list.** Do not blame them. Read the message that they saw and ask what it told them to do.
- **No alarm came, and the list was wrong.** Your checks have a gap. Write the rule, and try it on the quiet weeks first.
- **They could not say what the model must not be used for.** Then the record exists, but nobody reads it. Put the line in the README and at the top of the list.

## 7. Mark your own work

One point for each line that you can **show**.

**Plan**
1. The brief and the bar were committed before the first run, with a yearly cost and a day on which you will know.
2. You can say in one sentence why the score fits the decision.
3. The ten largest labels were looked at, and the choice is written down.

**Model**

4. The test weeks were opened once, and the report says how many settings were tried before.
5. The report compares with the baseline and with "sorted by past spend".
6. The change has a range, and the range comes from customers.

**Machinery**

7. One command goes from raw data to a judged model.
8. A second run of the same Monday changes nothing.
9. The promotion was refused at least once, and you kept the message.
10. You went back to the old version and forward again.

**Watching**

11. Every alarm has one owner and one first step.
12. The report says what the shadow and the canary could **not** show.

**Handing over**

13. The stranger rebuilt the model without asking.
14. The stranger sent no list with broken data, and wrote an incident note.
15. The stranger found who approved the model on your date.
16. One part is left out, with a reason and a sign that would change your mind.

**13 to 16:** ready for Monday. **9 to 12:** good, now repair the gaps. **Below 9:** go back to the first line you missed. Lines 13 to 15 are required, because they are the pass mark.

## 8. Go further

- **Join the two models.** A customer with a low chance to return and a high past spend is worth a call first. How would you order the list, and how would you test the order?
- **Give the planner a range.** One total is not enough to order stock. Use the forecast ranges of lesson 4.25 (How sure is the forecast?).
- **Let somebody else bring the third model.** They write only `task.py`. Which of your commands did they need to change? Each one is a hole in the shared way of lesson [10.34](34-one-way-in.md).

## Summary

- The score decides what the model wants. With many zeros, the absolute error asks for the median, and a total needs the mean.
- One rule for the dates gives you the development weeks, the frozen test and every later retrain.
- A canary in a weekly batch tests the path, not the quality.
- Leave something out, and write down what would change your mind.
- "It works" means that it works for a person who cannot ask you.

The first lesson began with a notebook that only one person could run. Now give your model to somebody else, and take a Monday off.

This is the end of the course. You can say what a model needs before it is built, put it to work, keep it honest, and hand it to somebody who has never met you. Course 11 starts from here, with lesson 11.1 (From a Vague Request to a Design).
