# 10.25 Is It Still Right?

The model has been live for seven weeks. Somebody finally draws the chart that everybody wants: for each Monday list, the share of customers who bought again, and the log loss. For the first three lists it looks fine. Then it falls off a cliff. The last list is the worst of all.

The team is about to roll back. Then a colleague asks when the last list was made. "A week ago." And how long do we give a customer to buy? "30 days."

The chart counted everyone who had not bought *yet* as someone who did *not buy*. The model did not collapse. The labels were not finished.

By the end you will be able to:

- score a live model with closed labels only, and say what that costs in time
- use an early label without mixing it up with the real one
- estimate the score before any label exists, and say exactly when that estimate is blind
- read the three signals together

**You need:** lessons [10.1](../beginner/01-a-notebook-is-not-a-product.md), [10.23](23-the-prediction-log.md) and [10.24](24-drift.md), and lesson 4.12 (Can you trust the probability?). **Time:** about 2.5 hours.

The code is in [`code/late_labels_lab.py`](../code/late_labels_lab.py). It was tried on small made-up tables and on the invented shop in `shop_lab.py`. It has not been run on the real workbook, so no results from it appear here.

## 1. The cliff, by hand

Suppose that 40% of all customers buy within 30 days, week after week, and that nothing ever changes. To keep the sum simple, suppose also that their purchases are spread evenly over the 30 days. After 10 days, a third of the buyers have bought:

$$
0.40 \times \frac{10}{30} = 13.3\%
$$

Today is a Monday, and the last five lists are 35, 28, 21, 14 and 7 days old. The careless chart shows:

| Age of the list | 35 days | 28 | 21 | 14 | 7 |
|---|---|---|---|---|---|
| Buyers so far | 40% | 37.3% | 28% | 18.7% | 9.3% |

A smooth, terrible decline, and next Monday it will look the same, one step to the right. That is a good way to recognise this mistake: **the cliff is always at the right edge, and it moves with today's date.**

The log loss is hurt as well, and not in the same way for everyone. Take a perfect model with two groups of the same size. For one it says 0.8, for the other 0.2, and both are true. When the labels are closed, each group has a log loss of

$$
-(0.8 \ln 0.8 + 0.2 \ln 0.2) = 0.500
$$

After 10 days only $0.8/3 = 26.7\%$ and $0.2/3 = 6.7\%$ have bought:

- the 0.8 group: $-(0.267 \ln 0.8 + 0.733 \ln 0.2) = 1.240$
- the 0.2 group: $-(0.067 \ln 0.2 + 0.933 \ln 0.8) = 0.316$

The average is **0.778**. A model that says 0.5 to everybody gets 0.693. So a perfect model looks worse than one that knows nothing. Notice also that the 0.2 group looks *better* than it is. If your model mostly gives low chances, the open labels can flatter it, and then nobody asks questions.

## 2. Closed labels only

The rule comes from lesson 10.1: a row counts only when its window is over. At launch we applied it to the training data. Now we need it every day, because "today" keeps moving.

```python
def closed(log, now, days=30):
    return log[log["as_of"] + pd.Timedelta(days=days) <= now].copy()
```

The list of Monday 26 September looks at the 30 days up to, but not including, 26 October. So it closes on Wednesday 26 October at 00:00, and not a day before.

Then the label itself. It must be the same definition that trained the model: an uncancelled purchase in the window, start included, end not included.

```python
def add_labels(log, orders, days=30):
    buys = orders[~orders["cancelled"] & orders["customer"].notna()]
    times = {c: np.sort(t.to_numpy()) for c, t in buys.groupby("customer")["time"]}
    never = np.array([], dtype="datetime64[ns]")
    label = []
    for customer, start in zip(log["customer"], log["as_of"]):
        t, end = times.get(customer, never), start + pd.Timedelta(days=days)
        first = np.searchsorted(t, np.datetime64(start), side="left")
        label.append(int(first < len(t) and t[first] < np.datetime64(end)))
    return log.assign(label=np.array(label, dtype=int))
```

For each customer we sort the purchase times and jump to the first one at or after the start. If it lies before the end, the label is 1. A second definition written by another team, in SQL, for the dashboard, is lesson [10.14](14-training-serving-skew.md) again, this time for labels. Test yours: on the old test weeks, `add_labels` must agree with the labels from `make_rows`, row by row.

`add_labels` cannot know whether a window is over. It gives an open row a 0 without complaint. So the order is always `closed` first, then `add_labels`.

### The clever shortcut that is wrong the other way

A colleague has an idea. "If a customer *has* bought after 10 days, their label is certainly 1. Why wait? Use all closed rows, plus the open rows that already have a purchase."

Each of those labels is correct. The collection is not. Take 1,000 closed rows with 400 buyers, and 1,000 rows that are 10 days old, 133 of them known buyers. The shortcut has

$$
\frac{400 + 133}{1{,}000 + 133} = 47\%
$$

The true rate is 40%. From the young list we took only buyers. **Whether a row is in the score must not depend on its label.** The age of the list is a fair reason. "We already know the answer" is not.

### When data arrives late

Our window closes after 30 days, but Sunday's orders may reach the table on Tuesday (lesson [10.13](13-point-in-time-join.md)). On the day of closing, some late buyers still look like non-buyers. If your data can be two days late, score with `closed(log, now, days=32)` and keep the label itself at 30 days.

## 3. The price of waiting

Closed labels are honest and slow. Suppose something breaks for the list of Monday 26 September:

- its labels close on 26 October
- by then the lists of 26 September and of 3, 10, 17 and 24 October have all gone out
- that is five lists, or 500 calls, before the first honest score of the fault

And one closed week is one noisy number. You may need two or three before you believe it.

So we want something faster, and there are two ideas: a **label that closes sooner**, and an **estimate that needs no label**. Both are weaker than the real score. The art is to know in which way each is weaker.

![Three signals for one list: an estimate on day 0, an early label on day 7, the true score on day 30](../images/three-signals.svg)

## 4. An early label

After 7 days we know who bought within 7 days. That is a closed label too, for a *different question*. We must not score the model against it directly: the model says "0.8 within 30 days", and it is not wrong if only 30% of those customers buy in the first week.

But we have history. The model scored the validation and test weeks, and those are long closed. So we can look up: **among old customers with a similar chance, what share bought within 7 days?** Then we ask whether the new week behaves like that.

**By hand**, with two groups and example values. In the old weeks, 30% of the high group bought within 7 days, and 4% of the low group. The new list has 600 customers in the high group and 1,400 in the low one. We expect

$$
600 \times 0.30 + 1{,}400 \times 0.04 = 180 + 56 = 236 \text{ early buyers}
$$

We count 190. Is that bad luck? Each customer is a yes or no with a known chance, so the variances $np(1-p)$ add up:

$$
\sigma = \sqrt{600 \times 0.30 \times 0.70 + 1{,}400 \times 0.04 \times 0.96} = \sqrt{126 + 53.8} = 13.4
$$

$$
z = \frac{190 - 236}{13.4} = -3.4
$$

That is a lot. On day 7, and not on day 30, we know that this list behaves differently from the old ones.

Why split by chance at all, and not compare the total share of early buyers with the old total? Because the crowd changes. If this list simply has more low-chance customers, fewer early buyers are *expected*, and the model already said so. The split takes that out. It is the same thought as "when only the mix changes" in lesson [7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md).

`early_check` does this with five groups of equal size, cut at the chances in the old weeks.

**What it assumes, and where that fails:**

- **The timing is stable.** It assumes that a 30-day buyer is as likely as before to buy in the *first* week. Before Christmas people may order earlier. Then the early label rises, and the 30-day label does not. A public holiday in the first week does the opposite.
- **Customers act one by one.** The formula for $\sigma$ treats them as independent. A snowstorm, a holiday or a sale hits everyone at once, so real weeks jump more than 13.4. Check it: compute $z$ for each quiet old week, using the other weeks as history. If those values already run from −3 to +3, then −3.4 is not a surprise. Set the limit from them, not from a textbook.

How early is early? A shorter window tells you sooner and holds fewer buyers, so it is noisier. It is also further from the real question. Choose the shortest window whose result on old weeks went along with the closed score. For us 7 days is a starting value and not a finding.

## 5. An estimate with no labels at all

On day 0 we have only the chances. Suppose for a moment that every chance is *true*: among customers with 0.8, eight in ten buy. A model with this property is called **calibrated** (lesson 4.12). Then we can compute what score to expect.

**Accuracy, by hand.** Four customers get 0.9, 0.8, 0.3 and 0.6. We say "will buy" at 0.5 or above. The first is right with chance 0.9, the second with 0.8. For the third we say "will not buy", which is right with chance 0.7. The fourth: 0.6.

$$
\frac{0.9 + 0.8 + 0.7 + 0.6}{4} = 0.75
$$

We expect 75% accuracy, and nobody has bought anything yet. In papers this is called **average confidence**. A [2024 study](https://arxiv.org/abs/2407.08649) shows that, under general assumptions of which calibration is the key one, it is right on average, and that it often does as well as more complicated estimates.

**Log loss.** Our score works the same way. With chance $p$ the customer buys and costs $-\ln p$. Otherwise they cost $-\ln(1-p)$. The expected loss is

$$
-\left[p \ln p + (1-p)\ln(1-p)\right]
$$

which you know as the entropy from lesson 2.22. For our four customers: 0.325, 0.500, 0.611 and 0.673. The average is **0.527**.

```python
def expected_log_loss(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)).mean())
```

**Buyers.** The simplest one of all: add up the chances. $0.9 + 0.8 + 0.3 + 0.6 = 2.6$ buyers expected out of four. This is also the easiest to check later.

### What the estimate can see

It moves when the *customers* move. If November brings many customers with chances near 0.5, the expected loss goes up, and rightly so: these people are hard to predict. That is a real drop in quality, and the estimate shows it on the first day.

### What it can never see

Look at the formula again. It contains $p$ and nothing else. It asks the model how good the model is.

Take the two groups from section 1, with chances 0.8 and 0.2. A competitor opens, and from now on only half of the 0.8 group buys. The features are the same, so the chances are the same, and the estimate still says 0.500. The truth:

- the 0.8 group: $-(0.5 \ln 0.8 + 0.5 \ln 0.2) = 0.916$
- the 0.2 group, unchanged: 0.500
- average: **0.708**, worse than saying 0.5 to everyone

The estimate did not move at all. This is the changed relation of lesson 10.24, and **no method that uses only features and predictions can see it.** Tools that promise "performance without labels" are under the same rule. They can correct for a changed crowd. They cannot know that the same crowd now acts differently.

The same blindness covers a model that was too sure of itself from the start. If it says 0.95 where 0.80 is true, the estimate comes out too good. So check it first on weeks where you have both: the estimate and the true score. The script does this for the ten weeks before launch.

## 6. Reading the three together

| Day 0: estimate | Day 7: early label | Day 30: true score | What it suggests |
|---|---|---|---|
| Normal | Normal | Normal | Nothing. Write it down and go on |
| Worse | Normal | Close to the estimate | The crowd got harder. The model knows it. Compare with the baseline before you worry |
| Normal | Bad | Bad | The relation changed. Retraining may help, once there are enough *new* closed rows (lesson [10.27](27-when-to-retrain.md)) |
| Normal | Bad | Normal | The timing moved, or luck. Look at the calendar |
| Jumps suddenly | Any | Any | Suspect the data first: a fault upstream (lesson 10.24) |

Read it as a list of suspects. It is no proof. A fault in the prices, for example, can also produce the third row.

On day 30, ask three questions of the true score:

1. **Is it worse than the estimate made on day 0?** If the loss is clearly higher than expected, the chances were not true. Compare the average chance with the buy rate: 45% promised and 38% bought is a sentence that everyone in the shop understands.
2. **Is the model still better than the baseline, on these rows?** A bad week is often bad for every method. If December is hard for everybody, the model may still be the best thing you have. This is the paired comparison of lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). Without it, you replace good models in bad weeks.
3. **How wide is the range?** Within one Monday each customer appears once, so we can resample rows. Over several Mondays the same customers return, and then we must resample customers.

And draw the chart by the date of the *prediction*, not the date when the label arrived. A fault in the list of 26 September should stand at 26 September. Leave the open lists empty, with the word "open". An empty space is honest, and it stops the next person from drawing the cliff.

## 7. The experiment

The script trains the model on the training weeks and prints, for the ten validation and test weeks, the estimate next to the true score with its range. Then it plays the live weeks **day by day**, from 5 September to 7 December. On each day it uses only orders from before that day. It prints a line whenever a list is scored (estimate), turns 7 days old (early label), or closes (true score, and the gain over the recency baseline with a 95% range). At the end it draws the wrong chart on purpose, for 24 October.

> Run it yourself: `python code/late_labels_lab.py`

How to read it:

- **First the weeks before launch.** Is the estimate inside the range of the true score? If it is too low week after week, the model is too sure, and you must not trust the estimate in the live weeks either. Repair the chances first (lesson 4.12).
- **Then the live weeks.** The autumn is a real change of season. Watch whether the early label leaves its usual range, and whether the closed score then agrees. If the early label rings and the closed score is fine, you have met the timing problem.
- **The gain over the baseline** is the number that decides. If its range includes zero in week after week, the model does not earn its place in those weeks, whatever the loss itself says.
- **The wrong chart.** Compare the lists marked OPEN with the same lists in the closed lines, once they close. The difference is only the calendar.

Now the case the estimate cannot see. This change is **injected**: from 10 October, a random half of all customers never buys again.

> Run it yourself: `python code/late_labels_lab.py leavers`

- **Compare the estimate with the first run.** On 10 October it must be identical, because no feature has changed yet. Later it may move a little, as `days_since_order` grows for the customers who left. That is drift that follows the damage.
- **Find the first early label that reacts, and the first closed score.** Count the days between them. That is what the early label is worth. Remember that lists made *before* 10 October are hit too, because part of their 30 days lies after it.
- **Half of all customers is a brutal change.** Set `share` to 0.1 in `leavers` and see which signals still notice. If none does, you have learned how large a change can hide in your shop. Write that down for lesson [10.26](26-alarms.md).

## 8. Where it breaks

**Your action changes the label.** The team calls the 100 lowest. Some return because of the call, and the model looks wrong about exactly the customers where it was useful. In our data nobody was called, so the replay is free of this. In a real shop it is not. Lesson 10.27 keeps a small group uncalled for this reason.

**You see labels only for some.** A bank that refuses a loan never learns whether it would have been paid back. The closed rows are then not a fair sample of all rows, and waiting longer does not help.

**One total for everyone.** The model may work for UK customers and fail for the rest, and the total hardly moves. Score the slices that the gate uses (lesson [10.16](16-the-model-gate.md)), with ranges, because small slices jump a lot.

**Two versions in one chart.** If version 5 went live in October, a chart by date mixes two models. Group by `version`, which is one more reason to log it.

**The repaired line is scored.** After a repair, the log has two lines for the same customer and Monday (lesson 10.23). Decide which one you judge before you look at the result.

## Exercises

**1. The cliff.** 60% of customers buy within 30 days, spread evenly. What does the careless chart show for lists that are 21 and 6 days old? (Answer: 42% and 12%.)

**2. Dates.** A list is made on Monday 3 October. On which day can you score it, if orders can arrive up to three days late? (Answer: the window closes on 2 November at 00:00. With three more days: 5 November.)

**3. Early label.** History says 20% early buyers in the high group and 5% in the low one. The new list has 500 and 1,000 customers. You see 120 early buyers. Is that unusual? (Answer: expected $100 + 50 = 150$. $\sigma = \sqrt{500 \times 0.2 \times 0.8 + 1{,}000 \times 0.05 \times 0.95} = \sqrt{80 + 47.5} = 11.3$. So $z = -2.7$. Unusual if customers act one by one. Compare with the $z$ values of your quiet weeks before you act.)

**4. Expected accuracy.** Chances 0.95, 0.55, 0.10 and 0.40, cut at 0.5. What accuracy do you expect? Later it turns out that only the first customer bought. What was the real accuracy? (Answer: $(0.95 + 0.55 + 0.90 + 0.60)/4 = 0.75$. Real: the first, third and fourth are right, so 0.75 as well. With four customers, that agreement proves nothing.)

**5. Harder.** Change `early_check` so that it returns a range for the expected count, by resampling the old *weeks*, not the customers. Compare its width with the $\sigma$ of the formula. What does the difference tell you? (Hint: the formula knows only luck between customers. Weeks also differ as a whole.)

## Check yourself

<details>
<summary>Your quality chart falls at the right edge every single week. What is the first thing to check?</summary>

Whether open rows are counted as "no". If the fall moves along with today's date, it is the calendar and not the model.
</details>

<details>
<summary>Why not add the open rows whose customers have already bought? Their label is certain.</summary>

Then a row is included because of its label. You add only buyers, and the buy rate comes out too high. Choose rows by age alone.
</details>

<details>
<summary>The estimate without labels has been steady for two months. What does that prove?</summary>

That the model's own chances have not moved. If customers with the same features now act differently, the estimate stays the same. Only labels can show it.
</details>

<details>
<summary>The log loss of the last closed month is 10% worse. Do you replace the model?</summary>

First compare with the baseline and with the estimate on the same rows. If everything got worse together, the month was hard. Replace the model when something else is better on the same closed rows.
</details>

## Summary

- An open label is not a "no". Score a list only when its window is over, and pick rows by age, never by what you know about them.
- The honest score is 30 days late. In our shop that is five lists.
- An early label answers a different question. Compare it with what the same chances gave in old weeks, and mind the calendar.
- The estimate without labels asks the model about itself. It sees a changed crowd and is blind to a changed relation.
- Judge the closed score against the estimate and against the baseline, on the same rows.

**Next: [10.26 Alarms People Still Read](26-alarms.md).** We now have seven features, a prediction, two partners, an early label and a late one, every single week. If each of them can ring, somebody will soon switch them all off.

## Further reading

- Kivimäki et al., [*Confidence-based Estimators for Predictive Performance in Model Monitoring*](https://arxiv.org/abs/2407.08649) (2024). When average confidence works, and proof of why.
- Garg et al., [*Leveraging Unlabeled Data to Predict Out-of-Distribution Performance*](https://arxiv.org/abs/2201.04234) (2022). A stronger estimate, and a discussion of its limits.
- Białek et al., [*Estimating Model Performance Under Covariate Shift Without Labels*](https://arxiv.org/abs/2401.08348). A method for the case where the crowd changes and the relation does not.
