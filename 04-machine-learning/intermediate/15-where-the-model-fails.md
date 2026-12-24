# 4.15 Where Does the Model Fail?

The first model for the three restaurants beats the simple rule, but only by a little. In the meeting there are three ideas: a bigger model, more data, more columns. Each costs a week.

All three are guesses. An afternoon with the mistakes tells you which week is worth it. Sometimes it tells you that all three ideas are wrong, because the label is.

By the end you will be able to:

- read single mistakes without fooling yourself
- compare groups of rows by what the model adds, not by the raw error
- compare expected with real counts, and find a missing column that way
- tell five causes of mistakes apart
- repair one thing, and prove that it helped

**You need:** the table of [lesson 4.14](14-question-to-training-table.md), [log loss](../beginner/05-logistic-regression.md), learning curves from [lesson 4.7](../beginner/07-overfitting-and-regularization.md), and [calibration](../beginner/12-calibration.md). From [lesson 4.8](../beginner/08-cross-validation.md) we use `paired_range`: it takes the loss of two models on the same rows and gives the mean difference with a 95% range. **Time:** about 2.5 hours with the lab.

The code is in [`code/errors_lab.py`](../code/errors_lab.py). It was run on 24 December 2026. This lesson does not give away what it prints. All numbers in sections 2 to 8 are examples, made up to show the sums.

## 1. Five places where a mistake can come from

The model said 4%, and the table stayed empty. Why?

1. **The label is wrong.** The guest was there, and somebody wrote down that they were not.
2. **The row should not exist.** The booking was already cancelled at 10:00, or the desk had phoned.
3. **A column is missing or broken.** Something kept the guests away, and the table does not contain it.
4. **The model cannot draw the shape.** The columns hold the answer, but only as a pair, and the model adds up single columns.
5. **It is luck.** A guest who always comes had a flat tyre. Nothing could have told us.

Each has its own repair. **A bigger model repairs only the fourth.** It cannot use a column that is not there, and if you give it wrong labels, it learns them more exactly.

## 2. Read the worst rows

Start with single rows. The log loss of one row is minus the log of the probability that the model gave to what happened:

- it said 0.02 and the table stayed empty: $-\ln 0.02 = 3.91$
- it said 0.30 and the table stayed empty: $-\ln 0.30 = 1.20$

A few rows can carry much of the total. Take 1,000 rows with a mean loss of 0.40, so 400 in total. If 20 of them have a loss of 3.9 each, they make 78. That is 2% of the rows and 19.5% of the loss.

So sort by loss and read the top 50. Open the other records of the same booking: the event, the bill, the guest's history, the calendar. Records from *after* the moment are allowed here. You are looking for the reason, not training on it.

Write **one word per row**, then count the words. An example:

| Word | Among the 50 worst |
|---|---|
| bill exists, status says no-show | 21 |
| large party from a hotel | 12 |
| concert evening at Harbour | 9 |
| nothing to see | 8 |

The first line is not a mistake of the model. The guest came, ate and paid. The label is wrong.

### Read 50 random rows beside them

You see 9 concert evenings among 50 rows and think: "concerts!" But how many of *all* bookings are for concert evenings? If it is 9 in 50 as well, you have found nothing.

So read 50 random rows with the same words. A word that is common in the worst list and rare in the random one is a lead.

There is a second reason. **The worst list attracts wrong labels.** Such a row looks like a big surprise, so it moves to the top. The worst list tells you *that* wrong labels exist. Only the random list tells you *how many*.

Wrong labels are common. [Northcutt, Athalye and Mueller](https://arxiv.org/abs/2103.14749) looked at the test sets of ten well-known data sets, and estimate that at least 3.3% of the labels are wrong on average (read on 24 December 2026).

### What the worst list cannot show

The largest losses belong to rows that the model called *safe*. Suppose it gives a group 0.12, and 30% of them stay empty. That is a serious fault. But each surprise there costs only $-\ln 0.12 = 2.12$, and rows at 0.04 cost 3.22. The group may never reach the top 50. For faults like this we need groups.

## 3. Slices: compare with what a constant would score

A **slice** is a group of rows that you score on its own: phone bookings, Sundays, new guests. An example with 1,000 rows:

| Slice | Rows | Mean loss | Total loss |
|---|---|---|---|
| web | 900 | 0.30 | 270 |
| phone | 100 | 0.80 | 80 |
| all | 1,000 | 0.35 | 350 |

![Phone bookings are 10% of the rows and 23% of the loss](../images/share-of-loss.svg)

The phone slice is 10% of the rows and carries 80 of 350, which is 23% of the loss.

Is the model bad at phone bookings? Not necessarily. A slice where half of the tables stay empty is harder to predict than one where nearly none do.

So ask this course's second question for each slice: *what does the simplest honest method score here?* For log loss, the best constant is the base rate of the slice itself. Its loss is $-(q \ln q + (1-q) \ln(1-q))$, where $q$ is the share of empty tables. We call the part that the model removes the **skill**:

$$
\text{skill} = 1 - \frac{\text{loss of the model}}{\text{loss of the base rate}}
$$

| Slice | Share empty | Loss of its base rate | Loss of the model | Skill |
|---|---|---|---|---|
| A | 0.50 | 0.693 | 0.60 | 1 - 0.60/0.693 = 13% |
| B | 0.10 | 0.325 | 0.32 | 1 - 0.32/0.325 = 2% |

By the raw error, A looks twice as bad as B, and you would spend your week there. By skill, the model has understood something about A and almost nothing about B.

Skill can be below zero. Then the model is worse than one number for the whole slice. The next section shows how that happens.

One warning. The base rate of a slice comes from the very rows that we score, so the constant has looked at the answers. With a few hundred rows this hardly matters. With 12 rows, it makes the constant look better than any honest rule.

## 4. Expected against real

The sharpest question to a slice costs one addition. **Add up the probabilities. That is the number of empty tables the model expects.** Compare it with the number that you got.

Example: 100 hotel bookings with a mean probability of 0.12. The model expects 12 empty tables. There were 30.

Could that be luck? If each booking is a coin with chance 0.12, the count moves by about one standard deviation of

$$
\sqrt{100 \times 0.12 \times 0.88} = 3.2
$$

The gap is 18, which is about 5.5 standard deviations. That is not luck. These rows share something that the model does not know.

This is the calibration of [lesson 4.12](../beginner/12-calibration.md), with one change. There we grouped the rows by their probability. Here we group them by who they are. A model can be calibrated over all rows, and still be too high in one slice and too low in another.

The two results lead to different work:

- **Expected and real differ.** Look for a column or a pair of columns that marks it.
- **Expected and real agree, and the skill is still low.** The level is right, but inside the slice all rows look alike to the model. You need a column that separates them, or it is luck.

The formula treats rows as independent. Bookings of one evening are not, so luck makes larger gaps than it says. Take 2 standard deviations as a hint and 4 or 5 as a finding.

## 5. Many slices, many false finds

Cut the data in 30 ways, and one slice will look odd by chance alone. The sum for this is in [lesson 10.16](../../10-mlops/intermediate/16-the-model-gate.md), section 4. Three habits help:

1. **Write the list of slices before you look.** Take groups for which there is a reason. Google's guide [Good Data Analysis](https://developers.google.com/machine-learning/guides/good-data-analysis) says that you must slice when things are likely to work differently across groups (read on 24 December 2026).
2. **Demand a large gap** and a decent number of rows. Our script leaves out slices with fewer than 50.
3. **Confirm on other weeks.**

Then ask for the story. "Tuesdays at Market" with a gap of 2.2 and no explanation is a note for later. "Concert evenings at Harbour, because the street is closed" is something you can check with one phone call.

## 6. Which repair?

| What you see | Likely cause | Try |
|---|---|---|
| another record contradicts the label | wrong label | repair by a rule, for **all** rows |
| expected and real differ in one slice | a missing column, or a pair that the model cannot build | the column, the product of two columns, or [trees](../beginner/09-trees-and-forests.md) |
| rows seen in training good, new rows bad | too flexible, too few rows, or the world changed | [lesson 4.7](../beginner/07-overfitting-and-regularization.md), after a look at the slices by month |
| seen and new rows equally bad | too simple, or the columns say no more | a better column first, then a stronger model |
| equal rows, different answers | luck | stop, and put the range into the decision |

The third line is easy to misread. If something new began last month, a wrong label for example, then the new weeks score worse although the model is not too flexible.

### Why a pair needs help

Suppose that bookings from hotels are fine, and large parties are fine, but large parties *from hotels* often stay away. A logistic regression has one weight for "hotel" and one for "large". It adds them. If it raises both to fit the pair, it is wrong for all small hotel bookings and all other large parties, and there are many more of those. So it leaves both low.

You can hand it the pair as its own column: 1 if both are true, 0 otherwise. A tree can ask "hotel?" and then, below it, "five or more?", and build the pair without help, if it has enough such rows. This is the only one of the finds in the table of section 2 for which a stronger model is an answer.

A new column must pass the old question: *would I have known this at the moment?* A concert is in the calendar months before. The bill is not known at 10:00. It may repair the label, and it may never be a feature.

## 7. Repair the label by a rule

You found bookings with a bill and the status "no_show". How do you correct them?

Not one by one from the worst list. Write a rule: *if a bill exists, the guest came.* Then apply it to **all** rows, training and test, also where the model was right.

Why so strict? Correct only the rows where the model was wrong, and each correction turns a mistake into a hit. None ever turns a hit into a mistake. The score must rise, even for a model that knows nothing.

The rule has its own errors. A guest who paid without a bill stays a "no-show". Write that down.

Two things change with the labels:

- **The past changes too.** `past_empty` was counted from the same wrong records. So correct the events and build the table again, instead of patching the one column.
- **Old and new scores no longer compare.** The exam is different. Score the *old* model again on the *new* labels, and compare from there ([lesson 10.16](../../10-mlops/intermediate/16-the-model-gate.md), section 9).

Do not be surprised if the largest drop in loss comes from the corrected exam, with the same old model. That is not progress of the model. It shows how many of its mistakes never happened.

## 8. Prove it

Make one repair at a time. Compare it with the version before, on the **development weeks**: weeks that the model did not train on and that you may look at often. Use `paired_range` with whole weeks as groups. A range fully below zero says that the repair helped.

A real repair can look tiny. Example: the overall loss falls by 0.006. The concert slice holds 4% of the rows. If nothing else changed, the loss inside the slice fell by

$$
0.006 / 0.04 = 0.15
$$

Small over all evenings, and large on the evenings when Harbour has empty tables. **Report both numbers.**

**Every look uses up the development weeks a little.** After ten repairs you have chosen the ten that fit these weeks, luck included ([lesson 4.8](../beginner/08-cross-validation.md)). So the last weeks stay locked. You open them once, at the end, for the last version against the first.

## 9. Write it down

End the afternoon with one table, one line per finding. The first line is an example:

| What | Rows | Cause | Repair | Change in loss, range | Decision |
|---|---|---|---|---|---|
| concert evenings at Harbour | 4% | missing column | join the calendar | -0.006 (-0.010 to -0.002) | keep |
| | | | | | |

Add the finds without a repair as well: "Tuesdays at Market, gap 2.2, no story, look again in March". A colleague can check this page, argue with it and continue from it.

## 10. Build it

The slice report is a `groupby` and the two ideas of sections 3 and 4:

```python
def slice_report(y, p, names, min_rows=50):
    """One line per slice. `names` holds the slice of each row. Slices under min_rows are left out."""
    rows = pd.DataFrame({"name": np.asarray(names), "y": np.asarray(y, dtype=float),
                         "p": np.asarray(p, dtype=float), "loss": row_loss(y, p)})
    rows["spread"] = rows["p"] * (1 - rows["p"])
    groups = rows.groupby("name")
    out = pd.DataFrame({"rows": groups.size(), "share": groups["y"].mean(), "loss": groups["loss"].mean()})
    rate = out["share"].clip(1e-6, 1 - 1e-6)
    out["base_loss"] = -(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))   # best constant for this slice
    out["skill"] = 1 - out["loss"] / out["base_loss"]
    out["share_of_loss"] = groups["loss"].sum() / rows["loss"].sum()
    out["expected"], out["real"] = groups["p"].sum(), groups["y"].sum()
    out["gap_in_sd"] = (out["real"] - out["expected"]) / np.sqrt(groups["spread"].sum())
    return out[out["rows"] >= min_rows].sort_values("gap_in_sd", key=abs, ascending=False)
```

- `spread` is $p(1-p)$ for each row. Its sum is the variance of the count, also when the rows have different probabilities.
- `clip` keeps the logarithm finite in a slice where nobody or everybody is a yes.

Beside it there are `row_loss`, `worst` and `beside` (the random rows), a few lines each. You will use all four again in [Project 3](31-project-hotel-bookings.md).

## 11. The lab

The data are the 24,000 bookings of lesson 4.14, with phoned rows left out. The model is a logistic regression on `days_ahead`, `party`, `past`, the share of empty tables in the past, the restaurant, the source and the weekday. It trains on evenings up to 31 August 2025. September to November are the development weeks. December to February are locked.

> Run it yourself: `python code/errors_lab.py check`, then `python code/errors_lab.py`

The first command checks the sums of this lesson. The second prints the 50 worst rows, 50 random rows and five lists of slices. The columns `status`, `bill` and `concert` are for you to read. The model does not see them.

Do this in order:

1. Is the model better than the constant, and by how much?
2. Read the worst rows, one word each, and count. Then the random rows with the same words.
3. Go through the slices. Mark those with a large gap **and** a possible story.
4. **Write down your three findings**, each with a cause from section 1 and a repair, before you go on.

> Then run: `python code/errors_lab.py repair`

It makes three repairs, one after the other. Each is compared with the version before it, on the repaired labels.

- **The first line gives two losses for the same model**, on the labels as written and on the repaired ones. The distance between them is what the wrong labels cost you on paper.
- **Range below zero:** the repair helped. Look at the change inside its slice as well.
- **Range that includes zero:** these weeks cannot show a gain. For a new column, that means it stays out, even if it was your idea. A label repair stays in all the same. You do not keep a label because it scores well, you keep it because it is true.

Only when you are finished, and only once:

> `python code/errors_lab.py locked`

If the gain is smaller here than in the development weeks, that is normal, because you chose on those. If the range includes zero, say so in the report.

## 12. Where it breaks

**You open the locked weeks "only to understand".** After that they are development weeks, and you have no honest number left.

**You repair what is easy to see.** Three odd rows with a funny story stick in the mind. Count first.

**A slice of 12 rows gets a rule of its own.** There, 3 empty tables instead of 1 are no news.

**The score improves and the list does not.** The desk phones 100 guests. If the repair changes probabilities from 0.03 to 0.05, the loss may fall and the same 100 are phoned. Compare the lists too.

**A slice is made of people.** "Guests from this country stay away more often" may be true and still be no reason to treat them differently. [Lesson 4.17](17-explanations-and-fairness.md) is about that.

**Nobody tells the source.** If the staff write down the wrong status, tell them. To notice when the data change again, see [lesson 10.24](../../10-mlops/intermediate/24-drift.md).

## Exercises

**1. By hand.** Slice C has 20% empty tables and a loss of 0.45. Slice D has 40% and a loss of 0.64. Which one has the model understood better?

<details>
<summary>Answer</summary>

C. The base rates score 0.500 and 0.673. The skill is 1 - 0.45/0.500 = 10% for C and 1 - 0.64/0.673 = 5% for D.
</details>

**2. By hand.** A slice has 400 rows. The model expects 36 empty tables, and there are 51. Is that luck? And if it is the worst of 30 slices?

<details>
<summary>Answer</summary>

The mean probability is 0.09, so the standard deviation is about $\sqrt{400 \times 0.09 \times 0.91} = 5.7$. The gap of 15 is 2.6 of them. For one slice that you chose before looking, luck gives such a gap, in either direction, in about 0.88% of cases. For the worst of 30 independent slices it is $1 - 0.9912^{30}$, about 23%. So this is a note, and no finding yet. Check it on other weeks.
</details>

**3. Think.** 21 of the 50 worst rows have a wrong label. Are 42% of all labels wrong?

<details>
<summary>Answer</summary>

No. The list was chosen by large loss, and wrong labels tend to have a large loss. The random rows give you the share.
</details>

**4. Think.** A colleague corrects the labels only in rows where the model was wrong. What happens to the score?

<details>
<summary>Answer</summary>

It rises, also for a useless model. Rows where the model agrees with a wrong label stay as they are, because nobody looked at them.
</details>

**5. Harder, in the lab.** Replace the first model by boosting and leave the columns as they are: `python code/errors_lab.py --model boosting`, then `repair --model boosting`. For which of the three findings should the repair be worth less than before, and why?

<details>
<summary>Answer</summary>

The pair of hotel and large party. Trees can build it from two questions, so the extra column brings little that is new. How much of the pair they catch depends on how many such rows they have seen, so a gap may remain in the slice. The concert cannot be found by any model, because no column holds it. And the wrong labels stay wrong: boosting changes nothing about what the staff wrote down.
</details>

## Check yourself

<details>
<summary>Why do you read random rows beside the worst ones?</summary>

To know what is normal. Only the random rows show how frequent something is.
</details>

<details>
<summary>A slice has twice the loss of the others. Is the model bad there?</summary>

Not necessarily. Compare with the loss of the slice's own base rate. A slice with more empty tables has a higher loss for every method.
</details>

<details>
<summary>In a slice the model expects 40 and there are 41, and the skill is near zero. What do you look for?</summary>

A column that separates the rows inside the slice. The level is right already. If there is no such column, it is luck.
</details>

<details>
<summary>You repaired the labels, and the loss of the old model fell from 0.52 to 0.45. Did the model improve?</summary>

No. It is the same model on a corrected exam. A repair of the model is measured against 0.45.
</details>

## Summary

- A mistake has one of five causes: wrong label, wrong row, missing column, a shape the model cannot draw, or luck. A bigger model repairs only one of them.
- Read the worst rows with random rows beside them. The worst list attracts wrong labels and cannot show how frequent they are.
- Judge a slice by skill against its own base rate, and by expected against real counts. Demand large gaps, because you look at many slices.
- Repair labels by a rule for all rows, and score the old model again.
- One repair at a time, with a range over whole weeks. Report the gain overall and inside the slice, and open the locked weeks once.

**Next: [4.16 Support Vector Machines and Kernels](16-support-vector-machines.md).** Sometimes the repair is another kind of model. Trees cut the data into boxes. There is another way to bend a border, and it starts from the points that are hardest to separate.

## Further reading

- Google, [Good Data Analysis](https://developers.google.com/machine-learning/guides/good-data-analysis). Read "Look at examples" and "Slice your data".
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml), rule 26: look for patterns in the measured errors, and create new features.
- Northcutt, Athalye and Mueller, [Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks](https://arxiv.org/abs/2103.14749) (2021).
