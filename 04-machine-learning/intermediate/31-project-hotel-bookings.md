# 4.31 Project 3: Which Bookings Will Fall Through?

Two hotels lose money on rooms that stay empty at the last minute. The manager sends you a file with a column `is_canceled` and writes: "37% cancel. Tell us which ones."

Train on that column with all the others, and the score is wonderful and the list useless. Most of those bookings were cancelled weeks before anybody would have called, and some columns were filled in when the story was over.

Here nobody gives you the row or the label. You choose them, defend them, find out where your model fails, read a test, and end with one recommendation in euros.

**You need:** lessons [4.14](14-question-to-training-table.md), [4.15](15-where-the-model-fails.md), [4.17](17-explanations-and-fairness.md) and [4.27](27-predicting-is-not-changing.md) to [4.30](30-ab-test-traps.md). From Beginner: [4.3](../beginner/03-splits-and-leakage.md), [4.8](../beginner/08-cross-validation.md) and [4.10](../beginner/10-gradient-boosting.md) to [4.12](../beginner/12-calibration.md). **Time:** about two days.

The code is in [`code/project_bookings/`](../code/project_bookings/). Each step was tried on 24 December 2026, only to check that it works. This lesson does not say what came out, because reading that is the project.

## The task

**In:** what a hotel knows about a booking on the day when it makes its call list.

**Out:**

1. a list of bookings to call, and a rule for who is on it
2. an honest score for that list, against two simple rules
3. a recommendation: should the hotels call, whom, and what is it worth?

The bookings are real. The prices and the test of the calls are **examples**, made up for this lesson: a call costs 3 euros, and a room that stays empty costs 80.

## The data

The file holds 119,390 bookings of two hotels in Portugal, a resort hotel in the Algarve and a city hotel in Lisbon. The arrivals run from 1 July 2015 to 31 August 2017. It comes from Nuno Antonio, Ana de Almeida and Luis Nunes, "Hotel booking demand datasets", *Data in Brief* 22 (2019), [doi 10.1016/j.dib.2018.11.126](https://doi.org/10.1016/j.dib.2018.11.126), under CC BY 4.0. There is an open copy at [PMC6297060](https://pmc.ncbi.nlm.nih.gov/articles/PMC6297060/). We use [this public copy](https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-02-11) of the data, one CSV of 17 MB with a list of the columns.

```bash
uv pip install numpy pandas scipy scikit-learn statsmodels
mkdir -p data
curl -L -o data/hotels.csv https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-02-11/hotels.csv
```

| File | What it is |
|---|---|
| `choices.py` | your choices. The values in it are what a team in a hurry would do |
| `hotel.py` | loads the file, builds the rows, and holds `KNOWN`, the table of the columns |
| `project.py` | runs one step at a time |
| `desk_test.py` | makes the invented test. Read only the text at the top |
| `report.md` | the blank report |

## Step 0: The plan, before any run

Open `report.md` and write down, today, without a number from the file:

1. **The decision.** Who does what, when they have the list?
2. **The moment.** How many days before arrival do they look at it?
3. **The row.** Which bookings can still be called at that moment?
4. **The label.** What counts as "fell through"? Which case would the label get wrong?
5. **The simplest rule** that a person at the desk could use without a model.
6. **The stop.** What result would make you say "do not call"?

For the moment there is no right answer, only a price on each side. Two days before arrival, an empty room is hard to sell again. Thirty days before, many guests do not know yet whether they will come. Choose a number and give the reason. If you cannot decide, take 7.

### What a call must achieve

A call costs 3 euros and an empty room costs 80. So a call pays if it lowers the chance of an empty room by more than

$$
\frac{3}{80} = 0.0375
$$

which is 3.75 points.

Suppose that a call saves a share $s$ of the rooms that would stay empty. For a guest with probability $p$ it then wins $80 \times s \times p$. It pays when

$$
p > \frac{3}{80\,s}
$$

- If a call saves one room in three, the threshold is $3 / (80/3) = 0.1125$, so 11.25%.
- If it saves one in four, it is $3 / 20 = 0.15$, so 15%.

**The threshold needs a number that no table of old bookings holds.** The file cannot tell you $s$, because it does not say whom the hotels called. That is why step 7 exists.

Commit the plan before you go on.

## Step 1: Look at the file

> Run it yourself: `python code/project_bookings/project.py audit`

It prints the shares in the raw file, the number of exact repeats, and how well each column *alone* ranks `is_canceled`. Read three things.

**Columns that know too much.** Two columns were written after the end. Which ones are they, and how do they show? A leak does not always score 1, so look at the middle of the list too.

**`KNOWN` has open places.** For six columns, `hotel.py` has a "?" where the time should be. Fill in one of three answers: "at booking", "may change" or "after the end". The model step refuses to start before that.

The authors took the values from the hotels' change log *as they stood on the day before arrival*. Your moment is earlier. A booking that was changed three days before arrival shows you the new value, and at your moment you would have seen the old one. The authors also add a word of caution near the end of the paper, about what hotels often learn only at check-in. Read it first.

Then decide for each doubtful column, and put the names that you do not trust into `DROP` in `choices.py`. To keep one, you need a reason why its value was the same at your moment. "It improves the score" is not a reason. That is what a leak does.

One check helps: if a value *never* appears among the cancelled bookings, ask who writes it, and when. The columns that `hotel.py` has already marked as "may change" are yours to decide too.

And even if the hotel knew the guest's `country`, would you call people because of it ([lesson 4.17](17-explanations-and-fairness.md))? Take a position in the report.

**Exact repeats.** Many rows are equal in every column. They may be copies, or the ten rooms of one group. The file has no customer number, so nobody can tell. Decide, and write it down. Ten equal rows can fall through together, and that is one event, not ten. So every range is drawn from whole weeks.

## Step 2: From bookings to rows

Set `DAYS_BEFORE` to the number from your plan.

> Run it yourself: `python code/project_bookings/project.py rows`

The file has dates without a clock. The script puts the moment in the **evening**: a booking made on that day is on the list, and a booking cancelled on that day is not. The calls follow the next morning.

Expect far fewer rows than in the file, and a far smaller share than 37%. Your job is to explain why, line by line, to somebody who believed the 37%.

**Now the label.** The step prints the share of yes for three definitions:

| `LABEL` | Yes for |
|---|---|
| `is_canceled` | the column of the file |
| `no_show` | only guests who did not come and did not cancel |
| `fell_through` | cancelled after the moment, or no-show |

Two of the three shares will be equal. What has the funnel done to that column? Then ask what your label does *not* see. Think of booking 9 in lesson 4.14. The file has no column that says whether a room was sold again. Write this weakness into the report now.

**Now the split.** Set `SPLIT` in `choices.py`. With "time", the parts are:

| Part | Arrivals | Used for |
|---|---|---|
| train | up to 31 October 2016 | fit rules and models |
| choosing | from November 2016 to 28 February 2017 | compare, read errors, repair |
| locked | from March to 31 August 2017 | once, at the end |

Between two parts lies a gap of `DAYS_BEFORE` days. With 7, the choosing part starts with arrivals on 8 November. The list for that day is made on the evening of 1 November. By then you know how the arrivals of 31 October ended. Without the gap, the model would have seen bookings whose end nobody knew yet.

Say in the report why "random" is wrong here ([lesson 4.3](../beginner/03-splits-and-leakage.md)).

The table by month stops at the end of February 2017, because the later months are locked. Note whether the shares stand still.

## Step 3: Two simple rules

> Run it yourself: `python code/project_bookings/project.py rules`

1. **Base rate.** Every booking gets the same probability.
2. **Group rate.** The share of yes for each combination of hotel, market segment and time between booking and arrival, counted on the training part. Groups with fewer than 50 rows get the base rate.

The second rule fits on one page, and the desk could use it tomorrow. It is your real rival.

**The main number.** The staff can call one booking in ten. So for each arrival week we take the 10% with the highest probability and ask:

> Which share of all bookings that fell through is on the list?

A random list reaches about 10%. In truth the desk makes a list every evening. The week is a simplification: write it down.

Know the ceiling too. In a week where more than one booking in ten falls through, even a perfect list cannot hold them all.

## Step 4: Two models

> Run it yourself: `python code/project_bookings/project.py model`

It fits a logistic regression and boosting on the training part, and compares both with the group rate on the choosing weeks. `paired_range` gives the difference in the main number, with whole weeks as groups. Here **above zero is better**, because we count bookings that were found and not losses.

How to read the outcomes:

- **A model reaches nearly everything.** Do not celebrate. Some column knows the end. Go back to step 1.
- **Better than the group rate, range above zero.** Remove your doubtful columns one at a time and run it again. If the gain hangs on one of them, it is worth as much as your reason for that column.
- **Better, but the range includes zero.** These weeks cannot show that the model helps. The group rate is then a serious candidate.
- **Not better.** This is a real result. Say so, and go on: step 5 may show why.

Compare the log loss and "expected" as well: a good list can have wrong probabilities. Write down how many versions you have tried.

## Step 5: Where does it fail?

> Run it yourself: `python code/project_bookings/project.py errors --model logistic`

or with `boosting`. The step uses `worst`, `beside` and `slice_report` from [lesson 4.15](15-where-the-model-fails.md). Work in the same order:

1. Read the 50 worst rows and give each one a word. `days_to_end` is the number of days from arrival to the last status, so -3 means "cancelled three days before". The model must not see it.
2. Read the 50 random rows with the same words.
3. Look at rows with a probability very close to 0 or 1. Can anybody be that sure about a guest? Which column pushed the model there?
4. Look for rows that are equal. How many independent mistakes do you see?
5. Go through the slices. Mark a large gap between expected and real that also has a story.

Then make **one** repair. Write it into `my_columns` in `choices.py`. The function returns the table, for example `table.assign(alone=(table["adults"] == 1).astype(int))`. This shows only the form.

A new name adds a column. An existing name replaces that column, for example with a version that has no extreme values. The function receives the whole table, forbidden columns included, so ask about every column that you touch: *would I have known this at the moment?*

Run the step again. At the end it now prints the change in log loss and in the main number, each with a range. Keep the repair only if one of them is clearly better and the other is not clearly worse. If you throw it away, set `my_columns` back, and keep the line in the report.

## Step 6: Open the locked months, once

Choose the model and the version. If your best candidate is the group rate, choose the model that came closest: the step prints the group rate beside it, and your recommendation may still be the rule.

> `python code/project_bookings/project.py locked --model logistic`

or `boosting`. The step writes `code/project_bookings/results/locked_model.json` and refuses to run a second time. Read three things.

**The main number** for the group rate, the first model and your last version.

**Expected and real, month by month.** Add up the probabilities of a month and you get the number of bookings that the model expects to fall through. Compare it with the real count. A column "after repair" shows the same after the sigmoid repair of [lesson 4.12](../beginner/12-calibration.md), learned on the choosing weeks only. Which direction is the error? Is it one bad month or all of them? Does the repair go far enough?

**Who would be called, by probability alone?** Here the error costs money. An example: the model gives 100 guests a probability of 0.12. The threshold is 0.1125, so all 100 are called, for 300 euros.

| | Would stay empty | Saved, one in three | Worth | Result |
|---|---|---|---|---|
| The model is right | 12 | 4 | 320 euros | +20 euros |
| Only half as many are real | 6 | 2 | 160 euros | -140 euros |

For a list of a fixed length, only the order counts. For a threshold in money, the probability must be true. So compare "their real share" with "cut" in the table. If the share is below the cut, that rule loses money on the average call.

Now decide: a list of fixed length, or a threshold? And what must be measured again, and how often?

## Step 7: The desk tried it

Suppose that the desk tries the calls on 12,000 bookings with a high probability. For each one a coin decides: a call, or no call. **This test is invented**, and the real hotels never ran it.

Three measures were written down for each booking:

| Measure | 1 means |
|---|---|
| `fell_through` | this guest did not come, for whatever reason |
| `empty_night` | nobody slept in the room: a no-show, or a cancellation that came too late |
| `cancelled` | this guest cancelled, and another guest took the room |

**Choose the main measure before you open the test. Write down why.** Go back to the decision in your plan and to the 80 euros. Then set `MAIN_MEASURE` in `choices.py`. The script refuses to start without it, and saves your first choice in a file.

> Now run: `python code/project_bookings/project.py calls`

Read it in this order:

1. **The split.** Is the p-value of the 50/50 check above the limit from [lesson 4.30](30-ab-test-traps.md)? If not, stop.
2. **Your main measure,** with its range.
3. **The other two.** Do all three tell one story? If they do not, explain what happens to a guest who is called.
4. **The 12 slices.** Before you write "do not call this group", count how many slices you looked at.

If you now wish you had chosen another measure, do not change it quietly. Name both in the report, and why.

## Step 8: Decide

Turn the effect into money. If the calls lower the share of empty rooms by $d$, one call earns

$$
80\,d - 3 \text{ euros}
$$

An example: with $d$ = 5 points, plus or minus 1.5, the gain is $80 \times 0.05 - 3 = 1$ euro per call. The range goes from $80 \times 0.035 - 3 = -0.20$ to $80 \times 0.065 - 3 = 2.20$ euros. The effect is clearly above zero, and the *gain* is not.

Then write **one sentence**: call or do not call, whom, how many a day, and what it is worth with a range.

The test had bookings with a high probability. If your list reaches further down, to guests who would have come anyway, a call saves less there.

Fill in the rest of `report.md`. The last part answers three questions for the engineer who will run this:

- **What must be ready every morning, from which data, and by when?** See [lesson 10.1](../../10-mlops/beginner/01-a-notebook-is-not-a-product.md).
- **When may a new model replace this one?** [Lesson 10.16](../../10-mlops/intermediate/16-the-model-gate.md).
- **Which two numbers should somebody watch?** Step 6 should have given you one of them. [Lesson 10.24](../../10-mlops/intermediate/24-drift.md).

## Mark your own work

One point for each line:

1. The plan was committed before the first run.
2. **The funnel adds up, with a reason for each step.**
3. **Each doubtful column has a decision and a reason.**
4. The split is by time, with a gap, and the report says why.
5. Both simple rules stand in the table beside the model.
6. The main number fits what the desk can do.
7. The errors were read with random rows beside them.
8. There is one repair with a range, kept or thrown away.
9. The locked part was opened once.
10. The difference between expected and real is noticed and explained, with its price.
11. **The measure of the test was chosen before the test was opened, and it is tied to money.**
12. The recommendation has a range and says what would change your mind.

**10 to 12:** ready to show. **7 to 9:** close the gaps. **Below 7:** go back to the first line that you missed. Lines 2, 3 and 11 are required, whatever the total.

A model that does not beat the group rate costs you no point. Hiding it does.

## What this project cannot tell you

Whether the hotels already called. If the staff phoned some of these guests between 2015 and 2017, the file shows the share *after* those calls. [Lesson 4.14](14-question-to-training-table.md), section 6, shows what that does to a model.

## Notes to open after the report

<details>
<summary>Only when your report is written: the six columns</summary>

The paper says that hotels often do not know the correct nationality of a guest before check-in, and that guests often change the number of people, the length of the stay or the type of room at check-in or during the stay. So `country` is a serious suspect. A model may then learn whose entry was corrected, and that means who arrived.

`required_car_parking_spaces` behaves in the same way. A value that never appears among cancelled bookings was probably written when the car was there. `assigned_room_type` can differ from the reserved type because of how the hotel runs its rooms, and nobody tells us on which day. `booking_changes` counts up to check-in or cancellation, by the paper's own description. `total_of_special_requests` can grow until the day before arrival. `deposit_type` is worked out from payments made before arrival or cancellation, so a late payment changes it.

None of this proves a leak in each single row. It means that you cannot show what the value was at your moment. If you kept one of them with a clear reason and said what the score is without it, that counts as a good answer. At work, you would ask for the change log itself.
</details>

<details>
<summary>Only when your report is written: the test of the calls</summary>

A call does two things. Some guests who would have forgotten to come do come, or say so in time. Others are reminded that they wanted to cancel, and cancel now. For the hotel both are good, because the room can be sold again.

The invented data was built with these chances:

| | Not called | Called |
|---|---|---|
| empty night | 18% | 12% |
| cancelled in time, room sold again | 6% | 14% |
| fell through, both together | 24% | 26% |

If you chose `fell_through`, the calls seem to do harm: two points more. You would stop a good idea. But the 80 euros are lost only when the room is empty, and that falls by 6 points. The gain is $80 \times 0.06 - 3 = 1.80$ euros per call. With about 6,000 bookings in each group, the standard error is $\sqrt{0.18 \times 0.82/6000 + 0.12 \times 0.88/6000} = 0.0065$, so the range is about 6 plus or minus 1.3 points, and 0.8 to 2.8 euros.

`cancelled` fails in the other direction. It would praise a call that makes guests cancel who would have come.

Look at your label from step 2 again. It has the same weakness, because it counts a room that was sold again as a loss.

And the slices: the effect was built to be the same in all 12. Whatever looks like harm in one of them is luck.
</details>

## Summary

- The share in the raw file is not the share that you can act on. The moment decides which bookings are rows and how rare a yes is.
- A file can show values from later than your moment. Find out when each column was written, and defend or drop it.
- A list of fixed length needs only the right order. A threshold in money needs true probabilities, and they go out of date.
- Choose the measure of a test by what costs money, before you open the test.
- End with one sentence, a range, and what would change your mind.

**Next: [4.32 The Number That Decides](../advanced/32-the-number-that-decides.md).** You can now carry a question from raw bookings to a decision, and defend each step on the way. This is the end of the Intermediate level, and a good place to stop. If you go on, Advanced starts with seven wins in a row, and a year that hardly moved.

## Further reading

- Antonio, de Almeida and Nunes, [Hotel booking demand datasets](https://doi.org/10.1016/j.dib.2018.11.126) (2019). Section 2 and the word of caution at its end (read on 24 December 2026).
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml). Rule 1: do not be afraid to launch without machine learning.
