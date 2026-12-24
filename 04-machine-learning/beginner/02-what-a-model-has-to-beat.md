# 4.2 What a Model Has to Beat

A bakery orders dough every evening for the next day. Someone builds a model that predicts how many loaves will sell, and reports: "It is off by 5 loaves a day on average."

Is that good?

Here are the real sales of five days: 2, 3, 3, 4 and 18. Now ignore the model and write "3" on every order form. The errors are 1, 0, 0, 1 and 15. That is 17 loaves over five days, or 3.4 a day. A sticky note beats the model.

The report left out the number that gives "5" a meaning: what the simplest honest method scores on the same days.

By the end you will be able to:

- describe a prediction problem as rows, features, a label and a moment of prediction
- pick the best constant guess for a given error, and prove why it is best
- choose a baseline that is hard to beat, and compare a model with it fairly
- say when no model is the right answer
- write a one-page problem statement

**You need:** [lesson 4.1](01-the-job.md), basic NumPy, averages, and derivatives (lesson 2.5, Derivatives). **Time:** about 2 hours with the lab.

Two questions start here and return in every lesson of this course:

1. **Would I have known this at the moment of the decision?**
2. **What does the simplest honest method score?**

## 1. What machine learning is, on a table

**Machine learning** means that a program finds rules such as "on Saturday order more" from past examples. The examples nearly always sit in a table:

| Date | Weekday | Offer on bread | Loaves sold |
|---|---|---|---|
| 2 March | Monday | no | 21 |
| 3 March | Tuesday | yes | 29 |

- A **row** is one case we predict for. Here that is one day in one shop.
- A **feature** is something we know about the case before we predict. Weekday and offer are features.
- The **label** is what we want to predict. Here it is loaves sold.

A **model** is a function that takes the features of a row and returns a guess for its label. **Training** means choosing that function from rows where the label is already known.

Predicting an amount, such as loaves, is **regression**. Predicting a category, such as "will leave" or "will stay", is **classification**.

### The row is a decision

"One row per what?" is the first question to settle. If the file has one row per receipt and we train on that, the model learns to predict the size of a receipt, and nobody orders dough for a receipt.

A good test is to finish this sentence: *"For each ____, at ____, we decide ____."* For each shop and day, at 18:00 on the evening before, we decide how many loaves to bake. If you cannot finish the sentence, there is no prediction problem yet.

## 2. The moment of prediction

The second blank in that sentence is the **moment of prediction**: the time when the model must answer. Only what is known by then may be a feature.

For the bakery, at 18:00 on the evening before:

| Column | Known at 18:00? |
|---|---|
| Weekday of tomorrow | yes |
| Offer for tomorrow | yes, if it is planned ahead |
| Tomorrow's weather | no, but a forecast exists, so use the forecast |
| Number of customers tomorrow | no |

The last row is the dangerous one. In an old table the number of customers sits right next to the loaves sold, with no sign that it arrived a day too late. A model with that column can look excellent on old data, but on the real evening the cell is empty.

This mistake is called **leakage**, and the whole of [lesson 4.3](03-splits-and-leakage.md) is about it. For now, take one habit: write the moment of prediction down *before* you open the data.

## 3. The simplest prediction: one number

Without any features, you must give the same guess $c$ every time. Which number is best?

It depends on how you count errors. Two ways are common. For $n$ rows with labels $y_1, \dots, y_n$:

$$
\text{MAE} = \frac{1}{n}\sum_{i=1}^{n} |y_i - c|
\qquad\qquad
\text{MSE} = \frac{1}{n}\sum_{i=1}^{n} (y_i - c)^2
$$

**MAE**, the mean absolute error, is the average size of a miss. **MSE**, the mean squared error, squares each miss first, so one miss of 10 counts as much as a hundred misses of 1.

### Squared error wants the mean

Call the sum of squares $S(c) = \sum (y_i - c)^2$. At its lowest point the slope is zero. The derivative is

$$
S'(c) = -2\sum_{i=1}^{n} (y_i - c) = -2\left(\sum y_i - nc\right)
$$

Set it to zero and you get $nc = \sum y_i$, so

$$
c = \frac{1}{n}\sum y_i
$$

which is the mean. The second derivative is $2n$, which is positive, so this is a lowest point and not a highest one.

The middle step, $\sum (y_i - c) = 0$, says that the misses above and below cancel out exactly. The mean is the balance point of the data, and a point far out pulls hard.

### Absolute error wants the median

The absolute value has a corner, so we count points instead of taking a derivative.

Stand at some guess $c$ that is not exactly on a data point, and move it a tiny step $h$ to the right. Every point on your left is now $h$ further away. Every point on your right is $h$ closer. So the total error changes by

$$
h \times (\text{points on the left} - \text{points on the right})
$$

If there are more points on the right, moving right helps. If there are more on the left, you went too far. You stop where the two sides are equal, and that is the **median**, the middle value of the sorted data.

Only the count on each side matters, and not *how far away* the points are. So one enormous order cannot drag the median away.

### Work it out by hand

Our five days: 2, 3, 3, 4, 18. The mean is $30/5 = 6$. The median is the third value in order, which is 3.

| Guess | Absolute misses | MAE | Squared misses | MSE |
|---|---|---|---|---|
| mean, 6 | 4, 3, 3, 2, 12 | 24/5 = **4.8** | 16, 9, 9, 4, 144 | 182/5 = **36.4** |
| median, 3 | 1, 0, 0, 1, 15 | 17/5 = **3.4** | 1, 0, 0, 1, 225 | 227/5 = **45.4** |

Each one wins on its own score. No day sold close to 6. The day with 18 pulls the mean there.

![Five values on a line, with the median at 3 and the mean pulled out to 6](../images/mean-and-median.svg)

### So which error should you use?

Ask what a miss costs.

- If a miss of 10 costs ten times as much as a miss of 1, use absolute error. Each extra loaf costs the same to throw away.
- If large misses hurt far more than small ones, squared error is closer.
- If you need totals to be right, prefer the mean. With a guess of 3 per day, our five days get 15 loaves in total, and the real total was 30. Medians do not add up. Means do.
- If too much and too little cost different amounts, neither is right. You then want a guess above or below the middle on purpose. [Lesson 4.25](../intermediate/25-forecast-ranges.md) works that out.

The choice of error also decides what your *model* learns. Trained with squared error, it aims at the mean for rows like this one. Trained with absolute error, it aims at the median. If you train on one and report the other, you may blame the model for doing exactly what you asked.

### The same idea for categories

For yes-or-no labels, write yes as 1 and no as 0. The mean of the labels is then the share of yes, called the **base rate**. By the proof above, the base rate is the constant with the lowest squared error.

Take four customers, one of whom leaves: 1, 0, 0, 0. The base rate is 0.25. Its squared error is $(0.75^2 + 3 \times 0.25^2)/4 = 0.75/4 = 0.1875$. A model whose probabilities score worse than 0.1875 on these rows knows less than someone who can count.

If you count correct yes-or-no answers instead, the best constant is the most common class. Here "nobody leaves" is 75% correct and finds nobody who leaves. [Lesson 4.11](11-scores-thresholds-rare-classes.md) is about why that score is so often the wrong one.

## 4. Better baselines

A **baseline** is a simple method that you compare against. The best constant is the lowest bar, and often too low to be useful.

Here are two weeks of a shop, showing only Mondays and Saturdays:

| | Monday | Saturday | Monday | Saturday |
|---|---|---|---|---|
| Sold | 4 | 14 | 6 | 16 |

In the third week the shop sells 5 on Monday and 17 on Saturday. Compare two rules built from the first two weeks:

- **Constant.** The mean is $40/4 = 10$. The errors are 5 and 7, so the MAE is 6.
- **Weekday mean.** Monday gets $(4+6)/2 = 5$ and Saturday gets $(14+16)/2 = 15$. The errors are 0 and 2, so the MAE is 1.

Now a model arrives with an MAE of 2. Against the constant it looks great: it removed two thirds of the error. Against the weekday mean it is twice as bad. Only the second comparison matters, because the shop owner already knows that Saturday is busy.

So ask: **what would a sensible person do without a model?**

| Situation | Sensible baseline |
|---|---|
| Any amount | mean or median, whichever fits the error |
| Amounts with obvious groups | mean or median per group (weekday, shop, product) |
| Amounts over time | the last known value, or the same day last week |
| Yes or no | base rate, or base rate per group |
| A process that already runs | whatever is done today, including a person's guess |

If a planner fills in the order today, the planner is the baseline. Save their numbers before you start.

### One number for the comparison

A **skill score** puts the baseline into the result:

$$
\text{skill} = 1 - \frac{\text{error of the model}}{\text{error of the baseline}}
$$

Skill 1 is perfect, 0 is no better than the baseline, and a negative value is worse. The model from the start of the lesson has skill $1 - 5/3.4 = -0.47$ against the median.

Always name the baseline. In the Monday and Saturday example, the same model has skill $1 - 2/6 = 0.67$ against the constant and $1 - 2/1 = -1$ against the weekday mean.

## 5. The workflow

Every project in this course follows the same order.

1. **State the decision.** What is a row, when do we predict, what do we do with the answer?
2. **Choose the error** from the cost of being wrong, before you see any result.
3. **Set rows aside** that no method may learn from. For anything with a date, keep the latest ones, because the model will be used on later days.
4. **Score the baselines** before any model exists, so you cannot be tempted to pick a weak one.
5. **Train the simplest model that could work.**
6. **Compare on the same rows, with a range**, as [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) shows. Read the largest misses one by one.
7. **Decide.** Use it, improve it or stop.

## 6. When no model is the right answer

Rule 1 of Google's [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml) is "Don't be afraid to launch a product without machine learning" (checked 2026-12-23). Five common reasons:

- **Nothing would change.** If the bakery's contract fixes the delivery at 40 loaves a day, a perfect forecast changes nothing.
- **The rule is already known.** Tax on a bill is a formula. There is nothing to learn.
- **There are no labels, or the wrong ones.** If a shop sells out at noon, the till shows what was *sold* and not what people *wanted*. A model trained on it learns to keep running out.
- **The question is about a change.** "Who will leave?" is a prediction. "Would a discount make them stay?" is a question about cause, and an accurate prediction does not answer it. The lessons from [4.27](../intermediate/27-predicting-is-not-changing.md) on do.
- **The gain is too small.** This one needs a sum.

Suppose each loaf of error costs 2 (all the numbers here are examples). The baseline has an MAE of 3.4 and a hoped-for model reaches 3.0. The gain is $0.4 \times 2 = 0.8$ per day, or $0.8 \times 365 = 292$ per year. If the model takes five days of work at 400 a day, it costs 2,000 to build. It pays back after $2000/292 = 6.8$ years. For one shop, keep the sticky note. For 200 shops with the same gain, it pays back in under two weeks.

Do this sum *before* you build anything, with a perfect model that has an error of zero. If even that does not pay, stop.

## 7. Build it

The baselines are a few lines of NumPy. This is from [`code/baselines_lab.py`](../code/baselines_lab.py):

```python
def best_constant(y, error):
    return float(np.mean(y)) if error == "squared" else float(np.median(y))


def weekday_table(weekday, y, summary=np.mean):
    return np.array([summary(y[weekday == day]) for day in range(7)])
```

`weekday_table` returns seven numbers, one for each weekday. To predict a list of days, use the weekdays as positions: `table[day_test]` picks the right number for every test day at once.

Two details matter. Both functions get **training rows only**, because a baseline can cheat like any other method. And if a group never appears in training, its mean is `nan`, so with rare groups you must catch that case and use the overall constant.

**The library version.** scikit-learn has `DummyRegressor` with the strategies `mean`, `median`, `quantile` and `constant` ([documentation](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html), checked 2026-12-23), and `DummyClassifier` for categories. Both ignore the features:

```python
dummy = DummyRegressor(strategy="median").fit(X_train, y_train)
prediction = dummy.predict(X_test)
```

Why use a class to compute a median? Because it has the same `fit` and `predict` as every real model, so the same evaluation code scores both. The script stops if our constants and the library's disagree.

## 8. The lab: does a model earn its place?

We generate 60 weeks of demand for one bakery. Because we make the data, we know the truth.

**The world.** Each weekday has its own usual demand, from 20 on Monday to 55 on Saturday. On one day in five, chosen at random, there is an offer that raises the expected demand by 30%. It is planned a week ahead, so it is known in time. Sales vary around the expected value by chance. On about 3% of days there is also a bulk order of 80 extra loaves that nobody could have seen coming.

**The methods.** The mean and the median know nothing about the day. The weekday mean and weekday median know the weekday. The linear model knows the weekday and the offer: it adds a number for one to a number for the other ([lesson 4.4](04-linear-regression.md)). The last method, "true mean", uses the numbers that made the data.

That last one is the **floor**. It knows the true average of every day and still misses, because the rest is chance. On average, no model can do better in squared error.

**How the test stays honest.** The first 48 weeks are for training and the last 12 weeks are the test. All methods share the same training and test days, and are scored with both MAE and MSE. For the linear model against the weekday mean, the script takes the difference in error on each day, averages it per week, and gives a 95% range by drawing whole weeks again at random. This is the bootstrap from lesson 2.14 (Confidence intervals and the bootstrap).

> Run it yourself: `python code/baselines_lab.py`

**How to read it.**

- **Mean against median.** The median aims at MAE and the mean at MSE, so they may disagree about which is better. On new days that is not certain, since the proof was about the days you fitted on.
- **Linear model against weekday mean.** If the whole range is below zero, the offer column earned its place. If the range includes zero, these 12 weeks cannot tell, so keep the simple table.
- **MAE and MSE may give different verdicts here.** Squared error is mostly about the few days with bulk orders. If its range is wide, a handful of days is making the decision. Look at them.
- **Anything against the floor.** If the linear model is already close to the true mean, a stronger model has little left to find. If a method is far *better* than the floor in MSE, be suspicious: it may have seen something it should not have.

Then change the world. Set `OFFER_EFFECT = 1.0`, so that the offer does nothing, and run it again. Now the linear model has a useless extra column, and an honest test should usually find no clear gain.

## 9. Where it breaks

**A baseline that uses the future.** Take sales of 10, 10 and 10 in the training days and 20 and 20 in the test days. The honest constant is 10, with a test MAE of 10. If someone computes the mean over all five days, they get $70/5 = 14$, and the "baseline" scores 6. It has already seen the answers. A real model with an MAE of 8 would then lose to a rule that nobody could have used.

The same happens with "same as yesterday". If the dough is ordered two days ahead, yesterday's sales do not exist yet when you decide. The honest version is "same as the last day we knew when we ordered".

**A baseline that is too weak.** Comparing with the overall mean when everybody knows about Saturdays makes any model look good. When you read someone else's result, look for the best simple rule they did *not* mention.

**Different rows.** "The planner was off by 6 last year, and the model is off by 5 this spring." Spring may simply be easier. Score both on the same rows.

## 10. The one-page problem statement

Write this before you write code, so that someone who cannot program can argue with it. A filled example:

> **Decision.** For each shop and day, at 18:00 on the evening before, we decide how many loaves to bake.
>
> **Label.** Loaves customers asked for on that day. We only have loaves *sold*, so days when the shelf was empty early are marked.
>
> **Known at 18:00.** Weekday, planned offers, public holidays, sales up to yesterday. **Not known:** the real weather, tomorrow's customers, today's final sales.
>
> **Error.** MAE in loaves, because each loaf thrown away or missed costs about the same.
>
> **Baselines.** The weekday median of the last eight weeks, and the number a person writes down today.
>
> **Test.** The last 12 weeks, untouched until the end.
>
> **Worth it if.** The error falls by at least 2 loaves per shop and day against the better baseline, and the whole range is below zero.
>
> **We stop if.** A perfect forecast would save less than it costs to build.

The last two lines do the most work. Written after you have seen the score, they tend to agree with it.

## Exercises

**1. By hand.** Five days had 0, 0, 1, 0 and 9 returns. Find the mean and the median, and the MAE and MSE of each. Which one would you put in a plan for the total number of returns next week?

<details>
<summary>Answer</summary>

The mean is 10/5 = 2 and the median is 0.

Mean: absolute misses 2, 2, 1, 2, 7, so the MAE is 14/5 = 2.8. Squared misses 4, 4, 1, 4, 49, so the MSE is 62/5 = 12.4.

Median: absolute misses 0, 0, 1, 0, 9, so the MAE is 2.0. Squared misses 0, 0, 1, 0, 81, so the MSE is 82/5 = 16.4.

For a total, use the mean. The median would plan for zero returns.
</details>

**2. In code.** Add a method to the lab that predicts "the same weekday last week". When the dough is ordered on the evening before, is it honest? Do you expect it to beat the weekday mean in this world?

<details>
<summary>Answer</summary>

It is honest, because last week's sales are known. For the test days it is `y[cut - 7:-7]`. In this world it should do worse on average. It rests on one noisy day instead of 48, and it repeats last week's bulk orders and offers. Where the level drifts it can win, because it forgets the old days.
</details>

**3. Harder.** Write the one-page problem statement for a decision in your own work or life. Ask someone to find a column that would not be known in time.

## Check yourself

<details>
<summary>A model beats the mean of all training rows. Is it useful?</summary>

You cannot tell yet. Compare it with what a sensible person would do without it, such as a mean per weekday or today's process, on the same rows.
</details>

<details>
<summary>"No machine fails this week" is right 98% of the time. What is the base rate of failure?</summary>

2%. A model that is also right 98% of the time has shown nothing yet.
</details>

## Summary

- A prediction problem needs a row, features, a label and a moment of prediction. If you cannot say what is decided, and when, there is nothing to predict yet.
- The best constant depends on the error: the mean for squared error, the median for absolute error, the base rate for probabilities.
- An error has no meaning alone. Report it next to the best simple rule, on the same rows, with a range.
- Do the sum with a perfect model first. If that does not pay, stop.

**Next: [4.3 Splits and Leakage](03-splits-and-leakage.md).** We said that some rows must be set aside. There are many ways to do that and still let the answers through.

## Further reading

- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml). Read rules 1 to 4 now.
- scikit-learn, [Metrics and scoring](https://scikit-learn.org/stable/modules/model_evaluation.html). Has a table of which error aims at the mean, the median and other targets.
