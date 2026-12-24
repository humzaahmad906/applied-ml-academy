# 10.14 Same Name, Different Number

The notebook has a feature called `spend_90d`: what a customer bought in the last 90 days, minus what was cancelled. Another team builds the live service. They read the name, and write one clean line of SQL that adds up the purchases of the last 90 days. Nobody mentions cancellations, because nobody thinks of them.

Every test is green. The service returns a number, the model returns a chance, and the list goes out each Monday. The number is simply not the one that the model was trained on.

This is **training-serving skew**: the same feature, for the same customer at the same moment, has one value in training and another in use. No error appears. The model gets a wrong input and gives a confident answer.

By the end you will be able to:

- name the four usual sources of skew, and recognise each one
- build a check that compares served features with recomputed ones, row by row
- decide how many rows such a check needs
- choose between sharing code, testing two versions, and training on logged features

**You need:** lessons [10.1](../beginner/01-a-notebook-is-not-a-product.md) and [10.13](13-point-in-time-join.md), and the sigmoid from lesson 2.6. **Time:** about 2 hours with the lab.

The code is in [`code/skew_lab.py`](../code/skew_lab.py).

## 1. What one missing minus does

A customer buys for £120, then for £80, and cancels the second order.

- Training sees 120 + 80 − 80 = **£120**.
- The service sees 120 + 80 = **£200**.

Take a tiny logistic model with a weight of 0.004 per pound and nothing else. The chance of buying again is $1/(1 + e^{-z})$:

- Training: $z = 0.004 \times 120 = 0.48$, a chance of **61.8%**.
- Service: $z = 0.004 \times 200 = 0.80$, a chance of **69.0%**.

Seven points, from a model that has nothing wrong with it. Look at the direction too. The shop calls the 100 customers with the *lowest* chance. The mistake makes everyone who cancels look more loyal, so they drop off the list. These may be exactly the customers who need a call. Skew is rarely random noise. It hits one kind of customer, in one direction.

Retraining does not help. The new model is trained on correct values again, and gets wrong ones again.

## 2. Four sources

### Two pieces of code

This is our story. Two people write one idea twice, and the name hides the difference. Is the first day included? Do guests count? Is a cancelled order still an order? Every definition holds a dozen such choices, and each is a chance to differ.

### Different freshness

Training uses the value at Monday 00:00. The service reads a table that was filled on Saturday night, so Sunday is missing. The code can be the same to the last letter. Lesson 10.13 showed one form of this, orders that arrive late. An old table does the same to *all* features at once.

### Defaults for missing values

What happens when there is no value? Training code often drops the row or fills in the median. A service must answer, so somebody writes `features.get("days_since_order", 0)`.

Zero is a harmless number for `returns_90d`. For `days_since_order` it means "bought today", the best sign there is. A customer about whom we know nothing now looks like the most active one in the shop. And `is_uk = 0` does not mean "unknown". It means "lives abroad".

### Different versions of a tool

The same formula can give different numbers in two libraries. Three small examples that you can check in a minute:

- **Rounding.** Python's `round(2.5)` gives 2, because it goes to the even neighbour ([docs](https://docs.python.org/3/library/functions.html#round)). SQLite's `ROUND(2.5)` gives 3.
- **Standard deviation.** For the values 1 and 3, NumPy's `std` divides by $n$ and gives 1. The pandas version divides by $n - 1$ and gives 1.414.
- **Missing values.** For one missing value and a 3, the `sum` of a pandas Series skips the gap and gives 3. NumPy's `sum` gives "not a number".

The model file is part of this. scikit-learn says that loading a model that was saved with another version is not supported, and that it may give unexpected results ([docs](https://scikit-learn.org/stable/model_persistence.html), read on 23 December 2026). The environment has to travel with the model, as in lessons [10.3](../beginner/03-the-same-result-twice.md) and [10.17](17-the-registry.md).

## 3. Why a chart does not show it

The usual idea is to compare distributions: draw the training values of a feature and the live ones, and see if they look alike. Lesson [10.24](24-drift.md) does this, and it is useful for another question. For skew it is weak. Take three customers:

| Customer | Training value | Served value |
|---|---|---|
| A | 10 | 20 |
| B | 20 | 30 |
| C | 30 | 10 |

Both columns hold 10, 20 and 30. The average, the spread and the chart are the same, and *every single row is wrong*. This happens in real life when a join goes wrong and customers get each other's values.

The opposite happens too. The distribution moves because it is Christmas, and every row is right.

**Drift** asks: has the world changed since training? **Skew** asks: do two computations of one fact agree? The second has an exact answer, so do not settle for a statistical one. Take the row that was served, compute the same row again with the training code, and compare the two numbers.

## 4. Build the check

We need two tables with the same columns:

- **Served:** the features that the model really received, written down at that moment. Lesson [10.23](23-the-prediction-log.md) builds this log, and its `read_log` returns a table in the right form.
- **Recomputed:** the same customers and moments, through `snapshot` from lesson 10.1, some days later.

### When are two numbers equal?

Not when their last digits agree. Adding the same prices in another order can change the last digit, as lesson 10.3 showed. We allow a small difference:

$$
|a - b| \le \text{abs\_tol} + \text{rel\_tol} \cdot |b|
$$

The relative part grows with the size of the number. For a spend of £50,000 and a relative tolerance of one in a million, it allows 5 pence. The absolute part takes over near zero, where a relative tolerance allows almost nothing. Two missing values count as equal. One missing and one present counts as different, because that is a fault.

```python
def differs(served, again, rel_tol=1e-6, abs_tol=1e-6):
    """True where two numbers are not equal within the tolerance, or one is missing."""
    served, again = served.astype(float), again.astype(float)
    return ~np.isclose(served, again, rtol=rel_tol, atol=abs_tol, equal_nan=True)
```

Resist the wish to raise the tolerance until the check is quiet. A large tolerance hides the small faults, and small faults are often the first sign of a wrong definition.

### The report

```python
def skew_report(served, again, features=FEATURES):
    """Compare logged features with recomputed ones, row by row."""
    both = served.merge(again, on=KEYS, how="outer", suffixes=("_served", "_again"),
                        indicator="found", validate="one_to_one")
    matched = both[both["found"] == "both"]
    lines = []
    for name in features:
        a, b = matched[name + "_served"], matched[name + "_again"]
        bad = differs(a, b)
        gap = (a.astype(float) - b.astype(float))[bad]
        lines.append({"feature": name, "rows": len(matched), "different": int(bad.sum()),
                      "share": bad.mean(), "median gap": gap.median()})
    counts = both["found"].value_counts()
    return pd.DataFrame(lines), {"only served": int(counts["left_only"]),
                                 "only recomputed": int(counts["right_only"])}
```

Three choices are worth a look.

**The outer join.** An inner join keeps only the customers on both sides. If the service forgot 200 customers, the check would be perfect for all the others and say nothing. So we count the rows that appear on one side only.

**One line per feature.** "3% of all values differ" helps nobody. "`spend_90d` differs for 24 rows in 100, all others for none" points to one line of SQL.

**The median of the gap, over the wrong rows only.** Its sign and size are clues:

| What you see | Look for |
|---|---|
| One feature wrong, always too high or always too low | a different definition |
| All time-based features wrong, `days_since_order` off by a fixed number | an old table |
| Wrong rows hold 0 or another round number | a default for missing values |
| Tiny gaps in nearly every row | rounding, or a number stored with fewer digits |
| Nearly everything wrong, no pattern | rows joined to the wrong customer |
| A few recent customers wrong, none a month later | late data |

## 5. Late data is not a bug in the service

The last line of that table needs care. On Monday the service computed `orders_30d = 2`. On Wednesday an order from Sunday arrives. On Friday the check computes 3 and calls it a mismatch.

The service did nothing wrong. It used all that was known. The *check* used the future, exactly the mistake of lesson 10.13. So recompute with the lines that were known at the time: `known_snapshot(orders, as_of)` instead of `snapshot(orders, as_of)`.

Both comparisons are useful, and they answer different questions:

- **Against what was known then:** is the service correct? Any mismatch is a fault to repair.
- **Against what we know now:** how much does lateness cost us? A mismatch here is no bug. If there are many, train on known-time rows, or run the job later in the day.

If you skip the first and see mismatches every week, people learn that the check always complains. Then it is worth nothing on the day it is right.

## 6. How many rows must you check?

For a weekly list, check every row. A few thousand customers cost seconds. For a service with millions of requests, check a sample. How large?

If a fraction $s$ of the rows is wrong, a random sample of $n$ rows misses all of them with chance $(1 - s)^n$. With $s = 2\%$ and $n = 200$:

$$
0.98^{200} = 0.018
$$

So 200 rows find such a fault at least once, 98 times in 100. Turn it around: if 200 rows show no mismatch, how large could the share still be? We look for the $s$ with $(1 - s)^{200} = 0.05$, which gives $s = 1 - 0.05^{1/200} = 1.5\%$. A handy short form is $3/n$, here also 1.5%, because $\ln 0.05$ is close to $-3$.

Two warnings:

- **Rare kinds of customer need their own sample.** If only 1 customer in 200 comes from Norway and all of them are wrong, the overall share is 0.5%. Draw 200 rows from each group that matters.
- **For skew, one mismatch is enough.** This is not a survey. The two numbers should be equal by definition, so one wrong row is a reason to open the code. The share tells you how urgent it is.

## 7. The lab: four services

The lab trains the model on the training weeks. Then it lets four "services" compute the features for the five validation weeks:

1. **Same function.** The service calls `snapshot`. The control.
2. **SQL copy.** `spend_90d` comes from real SQL (run in SQLite) with the condition `quantity > 0`, a natural way to say "only sales". Cancelled lines have a negative quantity, so they vanish.
3. **Last week's table, zeros if missing.** All features are seven days old. A customer who was not in the table gets zeros.
4. **Orders arrive 3 days late.** The invented delay of lesson 10.13.

For each one it prints the skew report, the harm in log loss with a range over customers, and how many of the 100 names on each Monday's list change.

> Run it yourself: `python code/skew_lab.py`

**How to read it:**

- **The control must show zero everywhere.** If not, the check itself has a fault. Repair that first. A check that cannot be quiet cannot warn.
- **SQL copy.** Only `spend_90d` may differ, and every gap must be positive, since leaving out a subtraction can only make the spend larger. The share of wrong rows should be close to the share of customers with a cancellation.
- **Last week's table.** Customers who ordered nothing during the week should show a gap of exactly −7 in `days_since_order`. Someone who did order shows another number. Look for the customers with zeros, and think about what the model believes of them.
- **Late orders.** Look at "only recomputed": customers whose only order in 90 days was so recent that the live system had never heard of them. They get no prediction at all, and no comparison of features can show that.

**Then compare the size of the skew with the harm.** They need not agree. A feature can be wrong in many rows and hardly matter, because the model gives it little weight. If the range for the harm includes zero, five weeks do not show that this fault costs anything in log loss. Fix it anyway. The next model may lean on that feature, and nobody will remember.

Look at the names on the list as well. Log loss is an average over all customers, and the shop acts on 100 of them. A fault can leave the average almost untouched and still send the team to other people.

## 8. How to prevent it

### One function

The best repair is to have one definition. Our weekly job can call the same `snapshot` that made the training rows. Then the first source of skew is gone. Put the function in a small package with a version number, let training and service both import it, and store the version with the model.

Preparation inside the model belongs here too. Our `train_model` returns a scikit-learn *pipeline*, with the scaling inside. If the scaling were a separate step in the notebook, somebody would have to write it again for the service, with the right averages.

### Two versions with the same answers

Sometimes one function is not possible. Training runs in a warehouse on millions of rows, and the service is written in another language. Then write down a few tiny cases with answers that you worked out by hand, and run them against *both* versions on every change. These are called **golden cases**. The lab has one, with the two purchases from section 1:

```python
expected = {"days_since_order": 21, "orders_30d": 1, "orders_90d": 2, "spend_90d": 120,
            "returns_90d": 1, "items_per_order": 10, "is_uk": 1}
```

The shared function passes, and the SQL copy fails on `spend_90d`. That would have stopped our story on its first day, before any customer was involved. Good golden cases are the awkward ones: a cancellation, an order at exactly midnight, a customer with no country, a purchase exactly 90 days ago.

Work out the answers by hand. If you copy them from the output of one version, you test only that the second repeats the mistakes of the first.

### Train on what was served

The third way turns the problem around. Save the features at the moment of serving, and use those rows for the next training. Whatever the service computes, right or wrong, the model learns from the same numbers that it will get. Google's guide to ML engineering recommends this in its rule 29 ([Rules of ML](https://developers.google.com/machine-learning/guides/rules-of-ml), read on 23 December 2026).

It has a price. A new feature has no history, so you wait weeks or months before you can train on it. A mistake in the service is also saved into your training data, and when you repair it, the old rows no longer fit. So use it together with the skew check, not in place of it.

| | One function | Golden cases | Train on logged features |
|---|---|---|---|
| Stops two definitions | yes | mostly | yes, in effect |
| Stops old or late values | no | no | yes, if lateness stays the same |
| New feature usable at once | yes | yes | no |
| Works across languages | rarely | yes | yes |

For our shop I would take one function, because one Python job does everything. I would add a handful of golden cases, since they cost an hour, and run the skew check after each Monday's list, since it also finds what the first two cannot.

## 9. Where it breaks

**Both sides share the mistake.** The check compares two computations. If the shared function is wrong, both are wrong and they agree perfectly. Skew checks find differences, not errors. For errors you need golden cases, and the data checks of lesson [10.6](../beginner/06-data-checks.md).

**The log is written too early.** A service logs the features, then fills in the defaults, then calls the model. The log looks clean, and the model saw something else. Log the exact values that go into `predict`, on the line before the call.

**The raw data was changed.** Somebody corrects old orders. The recomputed values now differ from the served ones, for good reasons. Recompute from the saved version of the data (lesson [10.5](../beginner/05-data-versions.md)), or soon after serving.

**The function was changed.** You improve `snapshot` in June and compare it with values served in May. Every row differs. Store the version of the feature code next to each prediction, and recompute with that version.

**The checker has no owner.** A report that nobody reads finds nothing. Lesson [10.26](26-alarms.md) decides which numbers deserve an alarm. A mismatch against known-time values is a good candidate, because its normal rate is zero.

## Exercises

**1. By hand.** A customer has purchases of £50, £70 and £90, and the first one was cancelled. What do training and the SQL copy see? With the weight 0.004, what are the two chances? (Answer: 160 and 210. $z$ is 0.64 and 0.84, so 65.5% and 69.8%.)

**2. Name the source.** The report shows: `days_since_order` differs in all rows with a gap of +1, everything else is equal. What do you suspect? (Answer: the service rounds up or counts calendar days, and training counts full days. An old table would give a *negative* gap and would touch other features too.)

**3. Sample size.** You want to be 95% sure to catch a fault that hits 1 row in 100. How many rows do you need? (Answer: about $3/0.01 = 300$. Exactly, $\ln 0.05 / \ln 0.99 = 298.07$, so 299.)

**4. A better default.** What would you send to the model for a customer who is not in the table? Give two choices and a drawback of each. (Answer: a missing value, if the model was trained with rows of that kind, otherwise its answer means nothing. Or no model at all: use the baseline and mark the row as a fallback, which needs a second path that must be tested.)

**5. Harder.** Add a fifth service that gives each customer the `spend_90d` of the next customer in the table. Compare the average and the spread of the feature on both sides, then run `skew_report`. Which one notices? (Answer: the average and spread stay the same within a week, because the same numbers are only handed round. The row check reports nearly every row.)

## Check yourself

<details>
<summary>What is the difference between skew and drift?</summary>

Skew: two computations of the same fact disagree. It is a fault, and its normal rate is zero. Drift: the world has changed since training. The values can all be correct.
</details>

<details>
<summary>The skew check shows mismatches for customers with very recent orders. Is the service broken?</summary>

Perhaps not. The orders may have arrived after the prediction. Recompute with only the lines known at that moment. If the mismatches disappear, it was late data.
</details>

<details>
<summary>Why do we log features and not only the prediction?</summary>

Without the inputs you cannot tell a wrong model from a wrong input. With them you can recompute each value and compare.
</details>

<details>
<summary>Training and service use the same function. Can there still be skew?</summary>

Yes. The function can get older or incomplete data, a default can be filled in afterwards, or a library can have another version.
</details>

## Summary

- Skew is one feature name with two values. Nothing crashes, and it usually hits one kind of customer in one direction.
- It comes from two pieces of code, different freshness, defaults for missing values, and different versions.
- Compare served and recomputed values row by row. Charts of distributions can look perfect while every row is wrong.
- Recompute with what was known then, or late data will look like a bug.
- Prefer one shared function. If you need two, test both on the same golden cases.

**Next: [10.15 Labels: Guides, Agreement and Active Learning](15-labels.md).** The features are now equal in training and in use. Next we look at the other half of each row. Many labels are made by people, and people disagree.

## Further reading

- Martin Zinkevich, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml). Rules 29 to 37 are about skew, from teams that met it often.
- scikit-learn, [Model persistence](https://scikit-learn.org/stable/model_persistence.html). What a saved model needs around it, and what to store with it.
