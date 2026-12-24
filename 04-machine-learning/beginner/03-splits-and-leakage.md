# 4.3 Splits and Leakage

A bank phones its customers to sell a savings product. It wants a model that says who is worth calling. The old calls are in a table, with one column for the answer, yes or no, and about twenty columns to predict it from.

One of those columns is `duration`: how long the last call took, in seconds.

It is a very good clue. People who hang up after ten seconds do not buy anything. A sale takes time to talk through.

Now try to use that model. It is 9 in the morning and you have a list of names. Whom do you call first? The model asks for the length of a call that has not happened. By the time you know it, you also know the answer.

This is **leakage**: the model learned from something that will not be available when it has to predict. Nothing crashes. The only sign is a score that is too good.

By the end you will be able to:

- split data into train, validation and test, and say what each part is for
- recognise five kinds of leak, and pick the split that reveals each one
- write a time split with a gap, and a split that keeps people together
- join a history table without looking into the future

**You need:** [lesson 4.2](02-what-a-model-has-to-beat.md), NumPy, and a little pandas. **Time:** about 2 hours with the lab.

## 1. Why we split at all

A model can score well in two ways. It can find a pattern, or it can remember the rows. On the rows it learned from, you cannot tell the two apart.

The extreme case is a lookup table that stores every training row with its label. It can be perfect on those rows and has nothing to say about a new one. So a score on training rows is not evidence, and we hold rows back. One held-back set is enough if you train exactly one model and never change it. If you try ten versions and keep the best, the held-back rows have helped to choose it. We need three parts:

| Part | Used for | How often |
|---|---|---|
| **Training** | the model learns its numbers | as often as you like |
| **Validation** | you choose: which model, which settings, which threshold | many times |
| **Test** | the final estimate of how good the choice is | once |

### Why choosing spoils a score

Take two "models" that both flip a coin, and a held-back set of only two rows. The true accuracy of each is 0.5. One model gets 0, 1 or 2 rows right with chances 1/4, 1/2 and 1/4.

Now keep the better of the two and report its score:

- The best score is 1 unless both models miss at least one row: $1 - (3/4)^2 = 7/16$.
- The best score is 0 only if both get nothing right: $(1/4)^2 = 1/16$.
- Otherwise it is 0.5, with chance $8/16$.

On average the reported score is $7/16 \times 1 + 8/16 \times 0.5 = 11/16 \approx 0.69$. Nothing was learned. We only picked the winner, and part of what makes a winner is luck.

With more rows the effect is smaller, and with more versions it is larger ([lesson 4.8](08-cross-validation.md)). The rule: **the rows you chose with cannot also be the rows you report.** If a test result makes you change the model, that test set has become a validation set.

## 2. Which rows go where

More training rows usually give a better model. More test rows give a narrower range around its score. Shares such as 60, 20 and 20 percent are a habit and not a law. Check that the test part has enough of the *rare* cases: 1,000 rows with 10 buyers say very little about buyers.

*How* you pick the rows matters more than how many. The test should copy the situation in which the model will be used. So ask: **what will be new when the model is used for real?**

| New in real use | Split | Example |
|---|---|---|
| Only the row | random | sorting one fixed pile of scanned forms |
| The time | by time | next month's calls |
| The person, shop or machine | by group | a model for patients it has never met |
| Both | by time, then drop groups that are on both sides | new customers next year |

Most models are trained on the past and used on the future, so a random split is often the wrong one.

A random split can also be unlucky with a rare class. A **stratified** split keeps the share of each class about equal on both sides: `train_test_split(..., stratify=y)` in scikit-learn. It helps against bad luck and does nothing against leaks.

![A random split mixes old and new rows, a time split keeps the test at the end](../images/splits-on-a-timeline.svg)

## 3. Five leaks

### Leak 1: a column from the future

`duration` is this kind. Others look more innocent:

- `number_of_support_calls`, counted up to today instead of up to the day of the prediction
- `account_closed_reason`, which is filled in only for people who left

They often come from a table that was **overwritten**. A customer table shows how things are *now*. The row from last March has been updated since then, and no column says so.

**The test:** for each column, write down when its value was filled in. If that is later than the moment of prediction, or if nobody knows, the column stays out.

### Leak 2: the same person on both sides

Five customers have two rows each, so there are 10 rows. The two rows of one customer are nearly the same, with the same label. We put 8 random rows in training and 2 in the test.

Take one test row. Where is its twin? Of the 9 other rows, 8 are in training. So the chance that the model has already seen this person, with the answer, is **8/9**.

What does that do to a score? Suppose the labels are pure coin flips, so nobody can predict them. The model finds the most similar training row and copies its label. With the twin in training (8/9), it is always right. Without it (1/9), it is right half of the time:

$$
\frac{8}{9} \times 1 + \frac{1}{9} \times \frac{1}{2} = \frac{17}{18} \approx 0.94
$$

An accuracy of 94% on labels that cannot be predicted. The model recognised people and learned nothing about them.

Now split by customer: four customers in training and one in the test. The chance of a twin is **0**, and the expected accuracy drops to the true value, 0.5.

The same thing happens with several scans of one patient, several photos of one product, or one text that was copied with a changed word.

What if the model really will be used on people it knows? Then a twin from the *past* is allowed, because you will have it. A time split keeps those and removes only the twins from the future.

### Leak 3: the future on the training side

Split a year of sales at random, and Monday and Wednesday are in training while Tuesday is in the test. The model only has to fill a hole between two days it knows. In real use, there is no Wednesday yet.

This leak needs no bad column. Every feature can be honest, and the training *rows* still carry news from later: that prices rose, that a crisis began, that people started to say yes. So train on the older rows and test on the newer ones.

### Leak 4: preparation fitted on all rows

Many preparation steps learn numbers from the data. **Scaling** subtracts the mean of a column and divides by its standard deviation (its typical distance from the mean). Whose mean?

Take three training values 2, 4 and 6 and one test value, 20.

| | Mean | Standard deviation | The test value becomes |
|---|---|---|---|
| Fitted on training rows | 4 | $\sqrt{8/3} = 1.63$ | $(20-4)/1.63 = 9.8$ |
| Fitted on all rows | 8 | $\sqrt{200/4} = 7.07$ | $(20-8)/7.07 = 1.7$ |

With the honest numbers, 20 is wildly unusual, which is true: training never saw anything like it. With the leaked numbers it looks ordinary. The test value helped to build the ruler that measures it.

With many rows and a mean that hardly moves, this leak is often small. It becomes large when the preparation step looks at the **labels**. The scikit-learn guide on [common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) shows this with 200 rows, 10,000 random columns and labels that have nothing to do with them. Choosing the 25 "best" columns on all rows and then splitting gives an accuracy of 0.76. Splitting first gives 0.5, which is the truth (checked 2026-12-23).

The cure: **split first, then fit everything on the training part only.** A scikit-learn `Pipeline` does this for you. It ties the preparation and the model together, so `fit` touches only the rows you give it. [Lesson 4.6](06-preparing-features.md) builds one.

### Leak 5: choosing on the test set

This is section 1 again: the threshold, the settings, the number of rounds or the final model was picked because it did well on the test. It is hard to see, because the code can be perfect. Write down each time the test rows are opened.

### Which check shows which leak?

| Leak | What shows it |
|---|---|
| Column from the future | the list of when each column is known. **No split shows it** |
| Same person on both sides | score of a random split against a group split |
| Future rows in training | the same test rows, with and without later rows in training |
| Preparation on all rows | reading the code: every `fit` must come after the split |
| Choosing on the test | fresh rows |

The first line is the important one. If `duration` is in the training rows, it is in the test rows too, whichever way you split. Splits test for bad *rows*. Only a person who knows how the data came about can test for bad *columns*.

This is not a beginner's problem. [Kapoor and Narayanan](https://reproducible.cs.princeton.edu/) collected reviews that found leakage across 30 scientific fields, affecting 648 papers (checked 2026-12-23).

## 4. Joins that respect the date

Leak 1 often enters through a join. Customer 7 has two entries in the balance history:

| Known on | Balance |
|---|---|
| 1 March | 200 |
| 12 March | 950 |

We decided about this customer on 10 March. Joining on the customer number and keeping the latest entry gives 950, a number that did not exist for two more days. The right value is 200: the last one known *before* the decision. This is a join **as of** a date.

In pandas this is `merge_asof` ([documentation](https://pandas.pydata.org/docs/reference/api/pandas.merge_asof.html), checked 2026-12-23):

```python
rows = pd.merge_asof(
    decisions.sort_values("decided"),
    history.sort_values("known_on"),
    left_on="decided", right_on="known_on", by="customer",
    direction="backward", allow_exact_matches=False,
)
```

- `direction="backward"` takes the last entry at or before the decision. The other two options, `forward` and `nearest`, can both return the future.
- `allow_exact_matches=False` refuses an entry with the same date. If you store only days and not hours, you cannot know which came first, so the careful choice is to leave it out.
- Both tables must be sorted by time.

Use the date when the value became **known**, not the date it is **about**. The sales total for March is about March, but it is known in April. Joined to a decision on 10 March, it brings in three weeks of future. Lesson 3.19 (Keeping history) teaches how to store tables so that this question has an answer.

## 5. Labels that arrive late

A time split still has a hole at the border.

Suppose we predict on 1 June, and the label is "leaves within 30 days". For a customer seen on 20 May, the label is known on 19 June. On 1 June nobody has it. If the training rows run up to 31 May, the last 30 days of them carry labels from the future.

So we leave a **gap**: drop the training rows whose labels were not complete when the test begins. Here that means training on customers seen up to 1 May. The gap is at least as long as the label takes to arrive. The gap costs you the freshest rows, and the score may fall. In real use you would not have them either.

## 6. Build it

The splits return *positions*, so they work on any array or table. This is from [`code/leakage_lab.py`](../code/leakage_lab.py):

```python
def time_split(n_rows, test_share=0.2, gap=0):
    """Rows must already be in time order. `gap` rows before the test are dropped."""
    n_test = round(n_rows * test_share)
    first_test = n_rows - n_test
    if n_test < 1 or gap < 0 or first_test - gap < 1:
        raise ValueError("no rows left for train or test")
    return np.arange(first_test - gap), np.arange(first_test, n_rows)


def group_split(groups, test_share=0.2, seed=SEED):
    """Send every row of one group to the same side."""
    names = np.unique(groups)
    n_test = math.ceil(len(names) * test_share)
    test_names = np.random.default_rng(seed).permutation(names)[:n_test]
    in_test = np.isin(groups, test_names)
    return np.flatnonzero(~in_test), np.flatnonzero(in_test)
```

- `time_split` cannot check that the rows are sorted by time, because it only gets a number. Sort first.
- `gap` counts **rows**, not days. If there are 40 rows a day, a gap of 30 days is 1,200 rows. If the number per day varies, cut by date instead.
- `group_split` draws *customers*, not rows. If one customer has half of all the rows, the test share can be far from 20%.

For three parts, split twice:

```python
rest, test = time_split(n_rows, 0.2)
train, valid = time_split(len(rest), 0.25)     # a quarter of 80% is 20%
```

This works because `rest` starts at row 0, so positions inside it are positions in the full table.

**The library versions.** `GroupShuffleSplit` does the group split. Its `test_size` is a share of the groups, not of the rows ([documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupShuffleSplit.html), checked 2026-12-23). `TimeSeriesSplit` makes several time splits in a row, and has a `gap` that also counts rows ([documentation](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html), checked 2026-12-23). The script checks that its last fold equals ours, and that neither group split puts anyone on both sides. Copy that last check into every project:

```python
assert not set(groups[train]) & set(groups[test])
```

## 7. The lab

**The data.** [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) from UCI, licence CC BY 4.0. The file `bank-additional-full.csv` has 41,188 rows, ordered by date from May 2008 to November 2010 (page checked 2026-12-23). Unpack it into `data/`. The rows carry no full date, so we split by position.

**The score.** We use **AUC**: pick one buyer and one non-buyer at random, and ask how often the model gives the buyer the higher score. 0.5 is guessing and 1 is perfect order. [Lesson 4.11](11-scores-thresholds-rare-classes.md) explains it in full. The simple rule to beat is "call the people who said yes in an earlier campaign first".

**The model** is logistic regression, which gives each row a probability. You build it yourself in [lesson 4.5](05-logistic-regression.md). Here it is only a tool. It is never tuned, so we need no validation part.

**Three experiments:**

1. **The leaking column.** The model with and without `duration`, on a random split and on a time split.
2. **The same exam.** Experiment 1 cannot tell what the random split alone is worth, because its two test sets hold different rows, and one may be harder. So we fix the test rows: every second row of the last 20%. One model trains on the first 80%. The other trains on the same number of rows, but some of them are the *other* half of the last 20%, the neighbours of the test rows. Only the training rows differ, so the gap is the value of having seen the future.
3. **Twins.** 1,000 invented customers with two nearly equal rows each, and a coin flip as label. The model copies the label of the nearest training row, on a random split and on a group split.

**The range.** For experiments 1 and 2 the script gives each difference in AUC on the same test rows, with a 95% range. Neighbouring calls were made in the same weeks, so they are not independent. So the script resamples blocks of 500 rows instead of single rows.

> Run it yourself: `python code/leakage_lab.py data/bank-additional-full.csv`

**How to read it.**

- **With against without `duration`.** A range above zero on *both* splits means that the time split did not catch the leak. This gap is the size of the false promise. The honest score is the one without the column, even if it is lower.
- **Random against time, without `duration`.** Look at the share of buyers in each test set first. If it differs a lot, the customers or the times changed, and part of any gap comes from that.
- **The same exam.** Range above zero: later rows helped, so a random split flatters this model. Range around zero: for this model on this data, the peek was worth little. A more flexible model may still use the peek better.
- **Without `duration` against the simple rule,** on the time split. Only this comparison says whether the model is worth having. If its range includes zero, keep the rule.
- **Twins.** The group split should give about 0.5, since the labels are coin flips. For the random split you can work out what to expect: 1,600 of the 1,999 other rows are in training, so the chance of a twin is about 0.80, and the expected accuracy is $0.80 + 0.20/2 = 0.90$. If the group split is far from 0.5, look for a bug in the split.

**One thing this file cannot tell you.** It has columns about the economy, among them two that a [description of the columns](https://docs.1010data.com/MachineLearningExamples/BankMarketingDataSet.html) calls quarterly indicators (checked 2026-12-23). Was each figure already published on the day of the call? Figures about a quarter usually come out after it. The file does not say. We keep the columns and write the doubt down.

## 8. Where it breaks

**A time split does not repair a leaking column.** People move to a time split, see a good score and feel safe.

**One test period is one sample.** The last 20% may contain a holiday or a crisis. With a time split you cannot draw it again. [Lesson 4.21](../intermediate/21-testing-a-forecast.md) uses many cuts instead of one.

**Dropping too much.** A strong column is not guilty because it is strong. Last year's purchases may predict this year's very well, and they are known in time.

### When a score looks too good

1. Train with one column at a time. If a single column does nearly all the work, find out when and by whom it is filled in.
2. Count the groups that appear on both sides of the split.
3. Take ten real rows and rebuild the features by hand, as they were on the day of the decision. Differences are leaks.

## Exercises

**1. By hand.** Four customers have 3 rows each, 12 rows in total. We put 9 random rows in training. Take one test row. What is the chance that at least one of its two siblings is in training? And with a split by customer?

<details>
<summary>Answer</summary>

There are 11 other rows, of which 9 are in training and 2 in the test. Both siblings are in the test with chance 2/11 × 1/10 = 1/55. So at least one is in training with chance 54/55 = 0.98. With a split by customer it is 0. More rows per person make the leak worse.
</details>

**2. Known or not?** You predict at the time of booking whether a hotel guest will cancel. Judge each column: price per night, days until arrival, room number assigned at check-in, number of earlier cancellations by this guest, final bill.

<details>
<summary>Answer</summary>

Price and days until arrival are known. The room number is not: it exists only for guests who arrived, so an empty cell gives the answer away. Earlier cancellations are fine if they are counted up to the booking, and a leak if they are counted up to today, since they may then include this one. The final bill is known after the stay, so it is a leak.
</details>

**3. The gap.** The label is "pays late within 60 days", and payments reach your table 5 days after they are made. The test begins on 1 September. What is the last day from which you may take training rows?

<details>
<summary>Answer</summary>

A label needs 60 + 5 = 65 days. It must be complete by 31 August, the last day before the test. Count back 65 days: 31 days takes you to 31 July, another 31 to 30 June, and 3 more to 27 June.
</details>

**4. Harder, in code.** Write `date_split(dates, test_start, gap_days)`, which returns training and test positions from an array of dates instead of a number of rows. Test it on days with different numbers of rows.

<details>
<summary>Answer</summary>

```python
def date_split(dates, test_start, gap_days):
    start = np.datetime64(test_start)
    last = start - np.timedelta64(gap_days, "D")
    return np.flatnonzero(dates < last), np.flatnonzero(dates >= start)
```

The rows need not be sorted.
</details>

## Check yourself

<details>
<summary>You move from a random split to a time split and the score stays high. Is the model free of leaks?</summary>

No. A column from the future is in both parts, so no split shows it. Check when each column becomes known.
</details>

## Summary

- Train to learn, validate to choose, test once to report. Choosing on a set spoils its score, even with models that know nothing.
- Pick the split by asking what will be new in real use: the row, the time, the person, or both.
- There are five leaks: a column from the future, the same person twice, future rows in training, preparation fitted on all rows, and choosing on the test.
- No split reveals a leaking column. Only the date on which it became known does.
- Join as of the decision, and leave a gap as long as the labels take to arrive.

**Next: [4.4 Linear Regression](04-linear-regression.md).** We have a bar to beat and an honest way to test. Now we fit a line, and learn to read its weights.

## Further reading

- scikit-learn, [Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html). Short, with the random-columns example in code.
- Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://reproducible.cs.princeton.edu/) (*Patterns*, 2023).
- Kaufman, Rosset, Perlich and Stitelman, *Leakage in Data Mining: Formulation, Detection, and Avoidance* (2012).
