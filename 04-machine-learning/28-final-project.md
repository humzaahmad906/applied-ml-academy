# 4.28 Final Project: Predict, Forecast, Decide

This is the last lesson of the course. One shop asks you three questions. You get its data, and the data has problems in it that nobody will point out to you. You will check it, build three small systems, make three decisions, and write one report. Only then do you open the file with the truth.

**You need:** lessons [4.2](02-splits-and-leakage.md), [4.10](10-scores-thresholds-rare-classes.md), [4.11](11-calibration.md), [4.15](15-testing-a-forecast.md), [4.19](19-forecast-ranges.md) and [4.22](22-designing-an-ab-test.md) to [4.27](27-uplift.md). **Time:** about two days.

The code is in [`code/final_project/`](code/final_project/). It has not been run as a whole yet, so this lesson reports no results.

## 1. The shop

The shop is invented. It sells a subscription that renews once a year. Today is Monday 30 November 2026, and the owner asks:

1. **Predict.** Which customers will leave at their next renewal, so that we can call them?
2. **Forecast.** How many support workers do we need on each of the next 28 days?
3. **Decide.** Who should get our retention offer?

The three questions look alike. They are not. The first needs a good probability, and the second a good range. The third asks what an action *changes*, and no prediction can answer that alone ([lesson 4.21](21-predicting-is-not-changing.md)).

| File | What it is |
|---|---|
| `world.py` | builds the data; `make_world(seed)` returns a dict of tables |
| `choices.py` | the settings that you change |
| `project.py` | runs one step at a time |
| `report.md` | the blank report |
| `truth.py` | the answers |

**Do not open `truth.py` or read the code of `world.py` until your report is finished.** You need neither: the first step prints the list of columns.

### The tables

| Table | One row is | Goes with |
|---|---|---|
| `customers` | a customer, 30 days before the yearly renewal | question 1 |
| `support_daily` | a day, with the number of support contacts | question 2 |
| `test_a` | a customer in the first offer test, planned 50/50 | question 3 |
| `test_b` | a customer in the second offer test, planned 50/50 | question 3 |
| `campaign` | a customer from last year, when support staff chose who got the offer | question 3 |

That is what the shop told you. Checking it is your job.

## 2. Write the plan first

Before you run anything, write half a page and commit it. For each question:

```text
The decision, and who makes it:
What is known at the moment of the decision:
The simplest plan, without a model:
The cost of each kind of mistake:
What result would make me choose the simple plan:
```

The example costs are fixed in `choices.py`, and three sums follow from them. Do them by hand now, because they tell you what each system must deliver.

**Calls.** A call to a customer who would have stayed costs \$12 of work. A leaver whom nobody called costs \$36. From lesson 4.10, a call pays when the probability of leaving is above

$$
\frac{12}{12 + 36} = 0.25
$$

This works only if a predicted 0.25 means 25 in 100. So the model must be calibrated, not just good at ranking.

**Staff.** One contact too many for the team costs 4, and one contact of unused room costs 1. From lesson 4.19, plan for the quantile

$$
\frac{4}{4 + 1} = 0.8
$$

So we do not staff for the forecast. We staff for a level that is enough on 80 days out of 100. One worker answers 40 contacts a day. If that level is 330 contacts, we need $330/40 = 8.25$, so 9 people.

**Offer.** An offer costs \$5. It pays for the customers whose margin over the next 90 days rises by more than \$5 *because of the offer*. If a customer brings \$60 when they stay, the offer must raise the chance of staying by $5/60 = 0.083$, or 8.3 points.

## 3. Step 1: audit

```bash
cd 04-machine-learning/code/final_project
pip install numpy pandas scipy statsmodels scikit-learn
python project.py audit
```

This prints when each column becomes known, the first rows of each table, and five checks. The script gives you numbers, and you draw the conclusion.

**When is each column known?** Read the list slowly. For each column, ask the question of this course: *would I have known this at the moment of the decision?*

**Check 1, rows per customer.** The shop says that a row is a customer. Is it? If one customer has several rows, two things go wrong. A random split can put the same person on both sides. And every range comes out too narrow, because the same evidence is counted more than once.

**Check 2, each column alone.** The script ranks the leavers with one column at a time and gives the AUC. A value far from 0.5 in either direction is useful, and a value far beyond all the others is suspicious. Go back to the list and read when that column is known.

**Check 3, contacts over time.** Eight blocks of 13 weeks. Is the level steady? If not, think about what that does to a long average, and to a model that can only repeat values it has seen.

**Check 4, the arms.** For each offer table you see the size of the two arms, the p-value of a 50/50 split, and the means of the columns from before the offer. An example of the sum behind the p-value: a test planned 50/50 with 10,000 people has arms of 5,200 and 4,800. Then

$$
\chi^2 = \frac{(5200 - 5000)^2}{5000} + \frac{(4800 - 5000)^2}{5000} = 8 + 8 = 16
$$

The usual 5% limit is 3.84, so this split is broken. Remember what lesson 4.24 said: when people are missing from one arm, you do not know *which* people, and similar averages in the other columns do not bring them back.

**Check 5, the size of the tests.** The shop cared about a rise from 75% to 78% of customers who stay. With 5% two-sided and 80% power:

$$
\frac{7.849 \times (0.75 \times 0.25 + 0.78 \times 0.22)}{0.03^2}
= \frac{7.849 \times 0.3591}{0.0009} \approx 3{,}132 \text{ people per arm}
$$

Were the tests large enough for the average effect? And what about a *smaller group* inside a test?

Now set your choices in `choices.py`. The values in it are what a team in a hurry would do. Write each change in the report, with the check that made you do it.

> Run it yourself: `python project.py audit`

<details>
<summary>Stuck? How many problems are there?</summary>

Five: two in `customers`, one in `support_daily`, and one in each of two offer tables. `choices.py` has settings for four of them. The fifth is a matter of choosing the right method in step 3.
</details>

## 4. Step 2: who will leave?

With a time split, the twelve months of renewals are used in this order:

| Months | Used for |
|---|---|
| 1 to 5 | fit the two models |
| 6 and 7 | correct their probabilities (lesson 4.11) |
| 8 and 9 | choose the model and the threshold |
| 10 | nothing |
| 11 and 12 | locked |

Why is month 10 empty? We learn 30 days after the snapshot whether a customer left. The answers of month 10 arrive while month 11 is already being scored. A real system would not have them all in time, so we do not use them.

> Run it yourself: `python project.py leave`

You get the cost per 1,000 rows of three plans without a model (call everybody, call nobody, call whoever had a support ticket in the last 30 days) and of two models, logistic regression and boosting.

**How to read it:**

- **Compare with the best simple plan,** not with the worst one.
- **Compare the two thresholds.** One is found on the data, and the other is the 0.25 from the costs. If they are far apart, either the probabilities are off, or the cost curve is flat and the best point is mostly luck.
- **An AUC close to 1 is a warning.** People are rarely that easy to predict. Go back to the audit.
- **If the models are close, take the logistic one.** It is easier to explain and to keep running.

Try the default choices first, then your own. The gap between the two scores is what the problems in the data were worth. Put it in the report.

When you are done choosing, open the locked months, once:

```bash
python project.py leave --locked logistic
```

It gives the cost against the best simple plan, with a range that resamples whole weeks. Below zero is good. Two months hold only nine or ten weeks, so treat the range as rough. Next come the number of leavers you expected (the sum of the probabilities) against the real number, and the reliability table.

If the range contains zero, use the simple plan, and say so.

**One thing to notice.** The \$36 for a missed leaver assumes that a call would have kept that customer. Nothing in this table can show it, because nobody recorded any calls. This belongs in the report under "what the data cannot tell". So does the way to find out: call a random half of the list.

## 5. Step 3: how much support?

> Run it yourself: `python project.py staff`

Three methods forecast 28 days at a time, from 13 starting points: last week repeated, the mean of all earlier values for the weekday, and `growth`. The last one fits a straight line to the *logarithm* of the contacts, plus one level per weekday. A straight line in the logarithm means growth by the same percentage each day.

For each method you see the MAE, the MASE, and the truth minus the forecast for week 1, 2, 3 and 4.

- **Look at those four numbers before the MAE.** If they are positive and get larger, the method falls behind more the further it looks. Random misses would be on both sides of zero.
- **A MASE below 1 does not mean "better than last week repeated".** Compare the two methods directly, as lesson 4.15 explained.

You may add a method to `METHODS`: a function of the history and the number of days. If you try the boosting model from [lesson 4.18](18-boosting-for-forecasts.md), let it predict a ratio, because a tree cannot predict above the values in its leaves.

### From a forecast to a team

The past errors tell us how much to add. The script stores each error as a **share of the forecast**, because an error of 20 contacts means more at a level of 200 than at 350. It does this separately for each week ahead.

With 13 starting points and 7 days, each week ahead has 91 past errors. For the 0.8 quantile we take the one at rank

$$
\lceil (91 + 1) \times 0.8 \rceil = \lceil 73.6 \rceil = 74
$$

when they are sorted from low to high. If the 74th error is +10% and the forecast is 300, we plan for 330 contacts, which is the 9 people from section 2.

For a two-sided 80% range we do the same with the errors *without* their sign, and use the result on both sides.

Then open the last 84 days, once:

```bash
python project.py staff --locked growth
```

You get your method next to "last week", the share of days inside the 80% range, the daily cost of both staff plans, and the plan for the next 28 days. There are only three starting points in the locked part. That is enough to catch a bad method, and not enough to prove a small gain. If the range holds far fewer than 80% of the days, do not hide it: say how much extra room you would add until you know why.

## 6. Step 4: who gets the offer?

Three tables could answer this. Look at all three, by changing `EXPERIMENT`, and then decide which ones you may believe. A larger table, or a nicer result, is no reason. *How each person came to get the offer* is.

> Run it yourself: `python project.py offer`

For a test, the script first gives the average effect of the offer: on the share who stayed, on the margin in dollars, and on the margin again with CUPED. The CUPED column is `margin_before`, which is allowed because it was fixed before the offer. The two dollar estimates should be close, and the second range should not be wider.

Compare the average effect in dollars with the \$5 cost. This settles "give it to everybody".

Then come three policies, each against giving the offer to nobody:

- **everybody**
- **risk:** the customers most likely to leave without an offer
- **effect:** the customers whose predicted gain from the T-learner is above \$5

"Risk" reaches about as many people as "effect", so you compare two rankings, not two budgets. Helping those who are about to leave feels right. But a high risk is not the same as a large effect: some people will leave whatever you do.

The models learn on 40% of the test. You choose on the next 20%, and the last 40% is locked:

```bash
python project.py offer --locked effect
```

| What you see | What to decide |
|---|---|
| "effect" beats nobody and everybody, both ranges above zero | use it, and keep a random 10% without the policy so that you can check it later |
| "effect" beats nobody, but not "risk" | the ranking by effect is not proven; take the plan that is easier to run |
| the range against nobody contains zero | no offers for now; say how large a new test would have to be |
| "everybody" is as good as "effect" | give it to everybody, without a model |

For the `campaign` table the script gives the raw difference and stops. Nobody knows what chance each customer had of getting the offer. You could estimate those chances and adjust, as in [lesson 4.25](25-causes-without-an-experiment.md). Before you try, ask what the support staff knew that is *not* in the table.

## 7. Write the report

Fill in [`report.md`](code/final_project/report.md). Put the three decisions first, in words that the owner can act on. For example:

> "Call the customers above a probability of 0.25. We expect this to cost X less per 1,000 customers than calling everybody (range Y to Z)."

Then the problems in the data, then one table for each question, and last what the data cannot tell. Every number needs a range, or a sentence that says why it has none.

Commit the report. **Now you may open the truth:**

```bash
python project.py truth
```

It refuses to run until all three locked steps are done. It lists the planted problems, the true effect in each group of customers, and the true gain of each policy next to the best one possible.

Fill in the last section of the report without changing anything above it:

1. Which problem did you miss, and which check would have shown it?
2. Did your ranges contain the true gains? One miss is normal, and several are not.
3. How far is your policy from the best possible one? That gap is the price of learning from limited data.

### If you opened the locked data too early

Change `SEED` in `choices.py`: this makes a new shop with the same rules and new customers. Move the `results` folder away, start again from the audit, and mention it in the report. With real data you would have to wait for new months.

## 8. Mark your own work

One point for each line that you can **show**.

**Data**
1. The plan and the costs were committed before the first run.
2. All five problems are in the report, each with the check that showed it.
3. The report compares the score before and after the repairs.

**Predict**

4. Every model stands beside the best plan without a model.
5. The probabilities were checked, not only the ranking.
6. The threshold was chosen without the locked months.

**Forecast**

7. Errors are given by week ahead, and any drift is explained.
8. The range was checked on locked days: how many it held, and how wide it was.
9. The forecast became a number of people, using the costs.

**Decide**

10. The report says which offer tables you refused, and why.
11. The policy is compared with nobody, everybody and risk, with ranges.
12. The decision follows the range, even when the result is dull.

**Honesty**

13. Each locked part was opened once, or the report says otherwise.
14. At least one thing that the data cannot tell, with a way to find out.
15. The part written after the truth is separate, and names what you missed.

**12 to 15:** ready to show to someone else. **8 to 11:** good, now close the gaps. **Below 8:** return to the first line you missed. Lines 4, 10 and 13 are required, because without them the other numbers cannot be trusted.

## 9. Go further

- **Try five seeds.** Repeat your final choices in five new shops. How often does each policy win? This shows how much of your result was luck, which a single shop never can.
- **Plant a sixth problem** in a copy of `world.py`, and give it to a friend.
- **Use real data.** Take a question from your own work. The plan in section 2 stays the same. Only the truth file will be missing.

## Summary

- Three questions, three tools: a calibrated probability, a tested range, and a randomised test.
- Check the data before the model. Ask when each column was known, what one row is, and how each person came to be treated.
- Put a plan without a model beside every model. If the model does not win clearly, use the plan.
- Costs turn a prediction into a decision, and they belong in the plan, not at the end.

This is the end of the Machine Learning course. The next one, Deep Learning, Vision and Reinforcement Learning, replaces the columns that you made by hand with features that a network learns by itself. The habits stay the same: a baseline, an honest split, and a range.
