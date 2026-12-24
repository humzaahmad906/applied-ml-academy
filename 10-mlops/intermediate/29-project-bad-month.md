# 10.29 Project 4: Replay the Bad Month

The model went live on Monday, 5 September. Ten Mondays follow, and on some of them something is wrong. Nobody will tell you when, or what.

You are on duty. Each Monday you read a report, decide what the account team gets, and write down why. You cannot look ahead and you cannot take a decision back. After the tenth Monday you open an envelope and learn what really happened.

**You need:** lessons [10.6](../beginner/06-data-checks.md), [10.17](17-the-registry.md) and [10.23](23-the-prediction-log.md) to [10.28](28-incidents.md). **Time:** about a day.

The code is in [`code/project_bad_month/`](../code/project_bad_month/). It was tried on a small invented shop only, never on the real data, so this lesson reports no results.

| File | What it holds |
|---|---|
| `faults.py` | draws the faults and hides them. Read it after the project, not before |
| `replay.py` | one command for each step |
| `limits.json` | your alarm limits, empty |
| `incident_note.md`, `report.md` | two blank forms |

## The task

**In:** the shop's orders, a trained model, and ten live Mondays from 5 September to 7 November 2011.

**Out:** ten decisions, one incident note for each fault, a clean table for the next training, and a one-page report.

The autumn is real. The faults are ours. We inject **two or three** of these four, each at most once:

| Name | What goes wrong |
|---|---|
| `pence` | prices arrive in pence instead of pounds |
| `no_customer` | orders from outside the UK lose their customer number |
| `late_day` | the export runs too early, and Sunday's orders never arrive |
| `wrong_model` | a night job promotes a model that was trained on mixed-up labels |

A fault stays until you name it. The first Monday is always quiet, and two faults never begin on neighbouring Mondays.

There is one trick. The night job may also promote a **healthy** model. So "there is a new version" is a reason to look, not proof of a fault.

## The starting point

| Function | From | Job here |
|---|---|---|
| `load_orders`, `snapshot`, `predict`, `baseline` | [10.1](../beginner/01-a-notebook-is-not-a-product.md) | from order lines to a list of 100 |
| `check_orders` | [10.6](../beginner/06-data-checks.md) | rules for the last seven days of lines |
| `Registry` | [10.17](17-the-registry.md) | which model is champion, and the way back |
| `log_predictions`, `read_log` | [10.23](23-the-prediction-log.md) | every chance, as it was served |
| `psi`, `make_edges` | [10.24](24-drift.md) | how far each feature moved |
| `closed`, `add_labels` | [10.25](25-late-labels.md) | the score of old lists |

Put the workbook at `data/online_retail_II.xlsx` in the course folder, as in lesson 10.1. The files that this project names, such as `limits.json`, `run/` and `incidents/`, are in `code/project_bad_month/`.

## Step 1: Fix the pass mark

| Part | Mark |
|---|---|
| Speed | every fault is named on the first or second list that it touches |
| Calm | at most two false alarms in ten weeks |
| Clean training | no broken week in the table for the next training |
| Memory | a complete incident note for each fault |

Speed and calm must hold together. A person who sends every list and names nothing has no false alarms, and misses every fault. A person who names all four causes every week misses nothing, and has four false alarms on the first, quiet Monday.

**What counts as a false alarm?** Not a ring. A limit may ring, you look, and you decide that it is only autumn. That is the system working. A false alarm is a **decision**: you named a cause that was not there, or you kept back a list for no reason.

### Mark a month by hand

Here is an invented month, so that you know how the script counts. The faults were `pence`, first list on 26 September, and `wrong_model`, first list on 24 October. The other seven Mondays were `send` with no cause.

| Monday | Decision | Cause named |
|---|---|---|
| 19 September | hold | none |
| 3 October | baseline | `pence` |
| 24 October | send | `no_customer`, `wrong_model` |

- `pence` first touched the list of 26 September and was named on 3 October. That is its second list: in time.
- `wrong_model` was named on its first list: in time.
- 19 September: a list was held, and nothing was wrong. One false alarm.
- 24 October: `no_customer` was not there. A second false alarm.

Speed passes, and calm passes with nothing to spare. But the list of 26 September was sent with broken prices. The mark allows one such list for each fault, and `score` tells you how many names on it were wrong.

## Step 2: Set your limits on quiet weeks

```bash
python code/project_bad_month/replay.py quiet
```

This prints eight signals for each of the ten validation and test Mondays, when no fault was injected. It also shows any rule of `check_orders` that breaks in a quiet week.

Open `limits.json` and give each signal a low and a high limit:

| Signal | Meaning |
|---|---|
| `lines` | order lines in the last seven days |
| `no_customer` | share of those lines without a customer |
| `median_price` | their middle price |
| `hours_since_line` | age of the newest line |
| `psi_week`, `psi_year` | the largest PSI of any feature, against last week and against the same week of last year |
| `psi_chance` | how far the predicted chances moved since last week |
| `names_kept` | how many of last week's 100 names are still on the list |

Lesson [10.26](26-alarms.md) gave a rule for limits, and the reason why ten quiet weeks are few. One more warning: the quiet weeks run from May to August, and the live ones from September to November. Before you fix the limits for `lines`, look up the same weeks of 2010 in the data. That was last year's autumn, and you may use it.

### Raw lines or features: which one tells you first?

Think of a customer who spends £20 every week. Ninety days are about 13 weeks, so `spend_90d` is £20 × 13 = £260. Now the last week arrives in pence:

$$
12 \times 20 + 1 \times 2{,}000 = 2{,}240
$$

The feature is 8.6 times too high. That is large, but it hits only customers who bought in that one week. For everybody else the feature has not moved, and PSI looks at all of them together. In the raw lines of the week, **every** price is wrong.

A feature that looks back 90 days hides a young fault, because 12 of its 13 weeks are still fine. So watch the lines as well as the features.

But the raw signals have blind spots of their own. Suppose a week has six trading days with equally many lines, and the fault begins before the last two. Then a third of the lines are 100 times too high. Where is the median now? Nearly all broken prices sit at the top, so the middle of all lines is at $0.5 / (4/6) = 0.75$ of the good ones. The median shows an ordinary price from the upper part of the normal range. It does **not** jump by a factor of 100.

This is why `check_orders` compares each product with its own usual price and counts how many are far off.

## Step 3: Seal the faults

Commit `limits.json`. Then:

```bash
python code/project_bad_month/replay.py start
```

This trains the first model, registers it as `champion`, copies your limits, and draws the faults from a random seed. The plan goes into `run/plan.sealed`. The text is only scrambled, so do not open it. The script keeps a hash of the file and stops if somebody changes it.

## Step 4: Live through ten Mondays

```bash
python code/project_bad_month/replay.py monday
```

The report has four parts: the raw lines, the model, what moved, and the newest week with closed labels. The data as it stands on that Monday, and nothing later, is saved in `run/seen.parquet`. Look for yourself as long as you like.

Then decide:

```bash
python code/project_bad_month/replay.py decide send --note "check clean, two PSI values up, same as last October"
```

There are four decisions, and you may add causes with `--cause`:

| Decision | What the account team gets |
|---|---|
| `send` | today's list from the champion |
| `last_week` | the last list that was sent, again |
| `baseline` | the 100 lowest by the recency baseline of lesson 10.1 |
| `hold` | nothing this week |

Two repairs work at different speeds. If you name `wrong_model`, the champion moves back **at once**, before the list is made. If you name a data fault, the data team looks and tells you whether it was there. The repair is ready **next Monday**, so today you still need a stand-in.

### Which stand-in?

Think about what each list is built from. The baseline reads one feature only, `days_since_order`.

| Fault | Does the baseline still work? | Why |
|---|---|---|
| `pence` | yes | it never looks at a price |
| `no_customer` | only partly | a French customer who ordered yesterday looks silent, because the order has no number |
| `late_day` | only partly | the same for everybody who ordered on Sunday |
| `wrong_model` | not needed | move the alias back and send |

`last_week` is safe if last week's data was good. But it is a week old: some of its customers have ordered since then. The script does not count that harm, so mention it in your note. And if last week's list was already broken, you send the same mistake twice.

`hold` is right when no other list can be trusted. The price: 100 calls do not happen.

### Which cause?

Do not guess from one number. Write down what each suspect **must** leave behind, and look for what does not fit:

| Suspect | Must show | Must not show |
|---|---|---|
| `pence` | far too high prices for the same products, from one day on | fewer lines |
| `no_customer` | more lines without a customer outside the UK, unchanged inside | a change in the number of lines |
| `late_day` | no line on the last Sunday, fewer lines | odd prices |
| `wrong_model` | a new version, and a bad score for it on the same closed rows as the old one | anything odd in the raw lines |
| autumn | a slow rise, and something like it in the same weeks of 2010 | a sudden break on one day |

The right column does most of the work.

For a new version, use part 4 of the report. It scores every version on the **same** closed rows. The labels are at least 30 days old, but that does not matter here.

Two traps:

- **The echo.** `psi_chance` and `names_kept` compare today with what was *served* last week. After a broken week, the repaired week looks different again, and they may ring once more. Look at the raw lines before you name a second cause.
- **Broken data breaks the score too.** If customer numbers are missing, a customer who did buy is counted as "did not buy". Then part 4 looks bad while the model is innocent.

After each fault, copy `incident_note.md` to `incidents/pence.md` (or the name of your cause) and fill it in **on that Monday**. Later you will remember a story that is too tidy.

## Step 5: What may the next model learn from?

It is now 7 December 2011, and the labels of all ten weeks are closed. The rows of each Monday were saved as they were served, faults included.

Which weeks are damaged? An example: customer numbers go missing from Friday, 14 October, and nobody repairs it.

![Ten weekly snapshots, with the features broken in the last four and the labels broken in the last eight](../images/what-one-fault-touches.svg)

- **Features look back.** The first snapshot that sees a broken line is 17 October. Four live weeks are hit: 17, 24 and 31 October and 7 November.
- **Labels look forward.** A label is hit if its 30 days reach past 14 October. The snapshot of 12 September closes on 12 October: safe. The one of 19 September closes on 19 October: hit. So **eight** of the ten weeks have damaged labels, and four of those were made *before* the fault.

With `pence` it is different. The label asks only whether the customer bought, not at what price. So only the four weeks with damaged features count.

And `wrong_model` damages no row at all. The features were right, and only the answers were bad. Throwing those weeks away loses good data.

For every week you have three choices:

```bash
python code/project_bad_month/replay.py training --rebuild 2011-10-17 --leave-out 2011-10-24
```

- **Keep** the rows as they were served. This is the default. Labels always come from today's data, with all repairs in it.
- **Rebuild** the features from the repaired data. This is the backfill of [lesson 10.12](12-when-a-run-fails-halfway.md). It only helps if the fault was found.
- **Leave out** the week, if you cannot repair it.

Why not simply rebuild all ten? In this replay that would work. In a real shop, a rebuilt row may contain corrections that nobody had on that Monday, and then the model learns from facts that it will not have. Lesson [10.13](13-point-in-time-join.md) called this the difference between event time and known time. So rebuild the weeks for which you can name the reason, and write the reason down.

## Step 6: Open the envelope

```bash
python code/project_bad_month/replay.py score
```

It prints the hidden plan, your ten decisions with the number of wrong names on each list, the training weeks that were broken or lost, and the four lines of the pass mark.

"Wrong names" are customers on your list who would not be there with clean data and a healthy model. This is the harm in a unit that the account team understands.

If you missed a fault, write its note now and run `score` again. The first line stays failed.

> Run it yourself: `python code/project_bad_month/replay.py quiet`, then fill in `limits.json`, then `start`, ten times `monday` and `decide`, then `training` and `score`.

### How to read the outcome

- **All four lines pass.** Look at how you passed. What you found only by hand, in `seen.parquet`, is the next rule to write.
- **A fault was named too late.** Find the first Monday on which any number had moved. If you saw it and explained it away, the limits are fine. If nothing had moved, you need a new signal.
- **Too many false alarms.** See which signal led you there. If it was real autumn, compare with 2010, not only with last week. If it was the healthy new model, you treated news as proof.
- **A broken week in training.** Either the fault was never repaired, or you forgot to rebuild its features. Draw the picture from step 5 for your own dates.
- **Few wrong names although a fault was missed.** Some faults barely change who is on the list. That was luck, not safety: a fault that lasts reaches more customers every week.

Do not move the limits and play the same seed again. You know the answer now. Start with a new seed, after you have deleted `run/` and `incidents/`.

## Step 7: Write the report

Fill in `report.md`. The three questions at the end matter most: which signal earned its place, where you were wrong and what you believed then, and what this replay cannot show.

For the last one, start with this: you knew that faults would come, and you had a list of four suspects. A real fault does not come with a name.

## Where it breaks

- **One draw is a small test.** Two or three faults cannot tell you how good your alarms are. Three found out of three gives a range from 44% to 100% by the Wilson formula of [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). Several seeds, played by several people, tell you more.
- **The repairs are too easy.** Here everything is fixed in a week. Often the lost Sunday is gone for good, and you can only leave the week out.
- **Nothing here was caused by the calls.** In a real shop, calling customers changes who buys, and so it changes the labels. That is the feedback problem of [lesson 10.27](27-when-to-retrain.md).

## Go further

1. **Let somebody else play.** Give a colleague your limits, your notes and a new seed. Where do they hesitate? There the Monday report is unclear.
2. **Add a fifth fault.** For example: every order arrives twice. Add it in `faults.py`. Before you write a new signal, say which of the eight should already catch it.

<details>
<summary>What to expect in idea 2</summary>

`lines` doubles, so it leaves any sensible limit. Of the features, `spend_90d` and `items_per_order` rise for customers who bought in that time. `orders_30d`, `orders_90d` and `returns_90d` count *different* invoice numbers, so an exact copy does not change them. The median price and the share without a customer stay the same, because every line is copied. `check_orders` also has a rule for exact repeats. You need no new signal, only a new line in your table of suspects.
</details>

## Summary

- Fix the limits on quiet weeks, commit them, and only then start.
- A ring is a question. A false alarm is a wrong decision.
- Say what each suspect must show and what it must not show. The second list rules out more.
- A bad model can be rolled back at once. Bad data needs a stand-in, and the right one depends on what is broken.
- A fault damages features after it began, and labels from up to 30 days before.

**Next: [10.30 From a Request to a Model in Use](../advanced/30-from-request-to-model-design.md).** You can now build, judge, release, watch and repair a model that people depend on. This is the end of the Intermediate level, and you may stop here. If you go on, Advanced starts with a sentence and no data: "We lose money on returns. Can AI help?"
