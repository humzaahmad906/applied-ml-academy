# 10.1 A Notebook Is Not a Product

An online shop wants to know which customers are drifting away. Someone builds a model in a notebook: a year of data, one row per customer per week, a random split into 80% training and 20% test. The score looks very good.

Look at one customer in that split. Her row from Monday 6 June landed in training. Her row from Monday 13 June landed in the test. She did not order in between, so the two rows are nearly the same. The answer we want to predict is "does she buy in the next 30 days?", and those two periods of 30 days share 23 days. The model has almost seen the answer.

The score is too good, nothing crashed, and nobody will find out until the model is in use. This course covers the way from that notebook to a model that people can rely on every Monday. We start with a clear decision, rows that respect time, and a simple rule to beat.

By the end you will be able to:

- turn a vague wish into a prediction with a moment and a deadline
- build rows from raw orders without looking into the future
- say why a gap must separate training from validation, and how long it is
- decide with an honest score whether a model is worth shipping

**You need:** pandas, lesson 4.2 (What a model has to beat) and lesson 4.3 (Splits and leakage). **Time:** about 2 hours with the lab.

## 1. What a notebook hides

A notebook is a good place to think. It is a bad place for the only copy of a model.

- **Cells run in any order.** Say one cell holds `price = price * 100`, to turn pounds into pence. Run it twice and every price is 100 times too high, while the page still shows one line of code.
- **The decision is missing.** The notebook ends with a score. Who uses the prediction, on which day, and for what?
- **It has only seen a tidy past.** In real use, data comes every week, sometimes late or in the wrong unit, and the answer arrives a month later.

## 2. The shop and the decision

### The data

We use **Online Retail II**: every invoice line of a UK online shop that sells gifts, from 1 December 2009 to 9 December 2011. That is 1,067,371 lines in one Excel file. Daqing Chen published it in the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) under the licence CC BY 4.0, DOI [10.24432/C5CG6D](https://doi.org/10.24432/C5CG6D) (page read 23 December 2026). Many customers are wholesalers, the page says.

Each line is one product on one invoice: invoice number, product code, quantity, time, price in pounds, customer number, country. If the invoice number starts with "c", the invoice is a **cancellation**.

### The decision

"Find customers who are leaving" is a wish. We need a sentence with no holes in it:

> Every Monday at 00:00, for each customer who bought something in the last 90 days, predict the chance that they buy again in the next 30 days. The account team calls the 100 customers with the lowest chance.

The shop and its orders are real. The account team and its calls are our invention, and so are the faults that we will inject later in the course.

| Part | Question it answers | What goes wrong without it |
|---|---|---|
| Every Monday at 00:00 | When must the prediction exist? | You use Tuesday's data for a Monday list |
| Bought in the last 90 days | For whom? | People who left a year ago fill the list |
| Buy again | What counts as the event? | One team counts cancelled orders, another does not |
| Next 30 days | By when do we know the answer? | "Will return some day" can never be checked |
| Calls the 100 lowest | What happens with the number? | You improve a score that nobody uses |

The last row matters most. There is time for 100 calls, so on Monday only the *order* of the customers counts. We still want honest chances, because later lessons use them to estimate quality before the answers arrive (lesson 10.25).

One limit has to be said now. No calls happened in this data. We can check whether the customers on the list really stayed away. We can **never** learn from it whether a call would have brought them back. See lesson 4.27 (Predicting is not changing) and lesson 4.35 (Who should get it?).

## 3. A snapshot: freeze the moment

Pick one Monday. Imagine a photo of the order table taken at 00:00. Everything on the photo may be used to predict. That photo is a **snapshot**, and its moment is called `as_of`.

- **Features** come from before `as_of`: the 90 days `[as_of - 90 days, as_of)`.
- **The label** comes from after it: 1 if there is a purchase in `[as_of, as_of + 30 days)`, else 0.

`[` includes the moment, `)` leaves it out. So an order at exactly 00:00 on Monday belongs to the label, and no order is ever on both sides.

### One customer by hand

Count days from 1. A customer orders in the morning of day 3, day 40 and day 95. We take a snapshot on day 91 at 00:00.

- **Orders in 90 days:** the window covers days 1 to 90, so we see days 3 and 40. That makes 2.
- **Orders in the last 30 days** (days 61 to 90): 0.
- **Days since the last order:** the calendar difference is 91 - 40 = 51. The order came at, say, 10:00, so 50 full days and 14 hours have passed. Our code counts full days, so it says 50. Either choice is fine, as long as every part of the system makes the same one (lesson 10.14).
- **Label:** the next 30 days are days 91 to 120. Day 95 is inside, so the label is 1.
- **When do we know it?** A 1 can show early, here on day 95. A 0 is certain only when all 30 days are over, at 00:00 on day 121.

From day 121 on, we say **the label is closed**. Until then, "has not bought yet" and "did not buy" look the same in the table.

Could you use the 1s early and wait only for the 0s? No. On day 100 you would hold every customer who bought quickly and none of those who stayed away. Take a row when its label is closed, or not at all.

### The features

The features are few and plain, so that you can recompute each one by hand:

| Feature | Meaning, over the 90 days before `as_of` |
|---|---|
| `days_since_order` | full days since the last purchase |
| `orders_30d`, `orders_90d` | number of different invoices, cancellations not counted |
| `spend_90d` | pounds bought, minus pounds cancelled |
| `returns_90d` | number of cancelled invoices |
| `items_per_order` | pieces bought, divided by orders |
| `is_uk` | 1 if the latest purchase was from the United Kingdom |

`spend_90d` can be negative: a customer cancels a large order that was made before the window began. That is what we would really know on that Monday.

## 4. Why the random split lies

**The labels overlap.** The label of 6 June covers 6 June to 5 July. The label of 13 June covers 13 June to 12 July. They share 23 of 30 days. An order on 20 June makes both labels 1.

> Optional, go deeper: how strong is this trick? You can jump to **The features work like a name tag**.

How often do two neighbours agree? Take an invented customer who buys at a steady random rate, with a 50% chance to buy in any 30 days. The chance of no purchase in a period of $d$ days is then $0.5^{d/30}$.

- Both labels are 0 when nothing happens for $30 + 7 = 37$ days: $0.5^{37/30} = 0.425$.
- Each label alone is 0 with chance 0.5. So the chance that both are 1 is $1 - 0.5 - 0.5 + 0.425 = 0.425$.
- They agree with chance $0.425 + 0.425 = 0.85$.

So anyone who can look up last week's row is right 85% of the time, for a customer who is a pure coin flip. For two labels at least 30 days apart, the same sum gives $0.25 + 0.25 = 0.50$, and the trick is worthless.

**The features work like a name tag.** To look up last week's answer, the model must find the matching row, and it has no customer number. But if nothing entered or left her 90 days between the two Mondays, `spend_90d` is the same number down to the penny, and so are `orders_90d` and `items_per_order`. A flexible model such as boosted trees can cut out a tiny region around that exact spend, and store its label there. (Our model puts at least 20 rows in every end leaf by default. That weakens the trick, but one customer often fills many of those rows alone.) Logistic regression has one weight per feature and cannot store single customers. So the leak favours the flexible model, and a random split can make you *choose the wrong model*.

**Would it be enough to keep each customer on one side?** That is a **group split**. It removes the name tag, but not time: the model could still learn from autumn 2010 to predict spring 2010. It also tests on people the model has never seen, while on a real Monday we know many of them. The honest test copies real use: learn from the past, predict the next weeks.

## 5. The gap

So we split by time. Train on the Mondays before some date, validate on the Mondays after it. One more trap waits at the border.

Validation starts on Monday 2 May 2011. May we train on the Monday before, 25 April? Its features are in the past, but its label is open until 25 May. If we use it, the model learns from purchases in the very weeks on which we test it.

![A label may be used for training only if its 30 days end before validation starts](../images/closed-labels.svg)

The rule: **the last training label must be closed when the next part begins.**

- 28 March + 30 days = 27 April. Before 2 May, so this Monday may be used.
- 4 April + 30 days = 4 May. Two days too late.

So the last training Monday is 28 March, and four Mondays (4, 11, 18 and 25 April) are used by nobody. They are the gap. A model that predicts 90 days ahead would lose 12 Mondays.

The gap exists in real life too. On any Monday, the newest row a model can learn from is at least 30 days old, however fast your computers are. This comes back in lesson 10.27, on retraining.

### The frozen time line

These dates hold for the whole course.

| Use | Snapshots | Count | Last label closes |
|---|---|---|---|
| Train | 2010-03-01 to 2011-03-28 | 57 | 2011-04-27 |
| Validation | 2011-05-02 to 2011-05-30 | 5 | 2011-06-29 |
| Test, frozen | 2011-07-04 to 2011-08-01 | 5 | 2011-08-31 |
| Live replay | 2011-09-05 to 2011-11-07 | 10 | 2011-12-07 |

- The first snapshot is exactly 90 days after the data begins. On an earlier Monday, "0 orders" could simply mean "no data".
- We *choose* on validation: features, settings, kind of model. We *report* on the test, once per finished candidate.
- The live weeks play the part of the future. The model goes live on 5 September 2011. We open these weeks in lesson 10.23, and nobody tunes on them. In Beginner you rehearse with May and June 2011.

## 6. A score, and something to beat

### Log loss

We score chances with **log loss**. For each row, take minus the natural logarithm of the chance that the model gave to what really happened. Then average.

Two customers. The model says 0.8 for the first, who buys. It says 0.3 for the second, who does not, so it gave 0.7 to what happened.

$$
\frac{-\ln 0.8 - \ln 0.7}{2} = \frac{0.223 + 0.357}{2} = 0.290
$$

Lower is better. Always saying 0.5 scores $\ln 2 = 0.693$. Being sure and wrong is expensive: 0.99 for a customer who stays away costs $-\ln 0.01 = 4.6$. Lesson 2.22 (Entropy, cross-entropy and KL) explains where the score comes from.

Next to it we report a number that the account team understands: the **buy-again rate among the 100 lowest** of each Monday. On a good list this rate is low. Read it next to the rate of all customers, or it means nothing.

### The honest baseline

Is 0.55 a good log loss? That depends on the customers. So we compare with a rule that any shop owner would accept: people who bought recently tend to buy again.

Put each customer into one of four buckets by days since the last order: 0 to 6, 7 to 29, 30 to 59, and 60 to 89. For each bucket, take the buy-again rate in the *training* rows. If 700 of 1,000 training rows in the first bucket bought again (example values), everybody in that bucket gets 0.70.

This is a real model with four numbers in it. A learned model has to pay for its extra machinery with a better list.

**If the model does not clearly beat the baseline, ship the baseline.** You still get a product: a list, on time, every Monday. Checks, logs and alarms work just as well around four numbers.

One weakness: if more than 100 people sit in the lowest bucket, the baseline cannot say which 100 to call. Our code then goes by customer number. A model can win on the list simply by sorting *within* that bucket.

### How sure are we?

A score needs a range (lesson 7.5, [Build the Test First](../../07-llm-applications/beginner/05-build-the-test-first.md)). The usual bootstrap draws rows at random. Here that would be wrong. The same customer appears in up to five validation weeks, and neighbouring rows mostly agree. Treat them as independent and the range comes out too narrow. So we draw **customers**, and take all of a customer's rows each time.

## 7. Build it

All of this is in [`code/shop_lab.py`](../code/shop_lab.py). The other lessons import it, so read it once from top to bottom.

### Reading the orders

`load_orders` returns one row per invoice line, in time order. Three choices in it deserve a word:

- **Two spellings of the column names are accepted,** because the UCI page and published copies differ (`InvoiceNo` and `Invoice`, for example).
- **Sheets that overlap in time.** If one sheet ends after the next begins, some lines may be there twice. The function cuts the earlier sheet where the later one starts, and reports how many lines each has in that period. If the two numbers differ a lot, the sheets disagree, and you must decide which one to trust.
- **Lines without a customer are kept.** We cannot use them for our rows, but their *share* is a sign of health (lesson 10.6).

### The snapshot

The heart of the function is its first filter:

```python
seen = orders[(orders["time"] < as_of) & (orders["time"] >= as_of - WINDOW)
              & orders["customer"].notna()]
```

Everything after this line works with `seen` and never with `orders`. You can test that: remove all orders from `as_of` on and call `snapshot` again. The result must be identical.

The rest is counting per customer. A customer with no order in the last 30 days is missing from the grouped result, so the code fills in 0.

### The label

`make_rows` calls `snapshot` for each Monday of a split and adds the label: is there an uncancelled purchase of this customer in the next 30 days?

Before that, it compares the last order in the data with the end of the 30 days, and raises an error if the data ends too early. Without this check, an open label would silently become a 0, and the newest weeks would look full of lost customers.

### The model

`train_model` returns a scikit-learn pipeline: a scaled logistic regression, or `HistGradientBoostingClassifier`, a fast form of the boosted trees from lesson 4.10 (Gradient boosting). If you have not met boosted trees, treat this one as a stronger model with the same two calls, `fit` and `predict`.

The second one hides a trap. With its default `early_stopping="auto"`, it sets aside 10% of the rows, **at random**, as soon as there are more than 10,000 of them, and stops adding trees when the score on them no longer improves ([documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html), read 23 December 2026). With our rows, that is the random split again, hidden inside the library. So we set `early_stopping=False`, and choose the number of trees on the validation weeks.

## 8. The experiment

Put `online_retail_II.xlsx` from the UCI page into the folder `data/` of this course (make it if it is not there). [Set up once](../README.md#setup) lists the packages.

```bash
python code/shop_lab.py --toy     # an invented shop, to see that everything works
python code/shop_lab.py           # the real one
```

**What is compared.** Two ways of testing the same three predictors (baseline, logistic regression, boosting). In the *random split*, 20% of the rows of the training weeks are held out at random. In the *time split*, the models learn from all training weeks and are scored on the five validation weeks.

**How the comparison stays honest.** The two tests score different weeks, with a different share of buyers. So do not compare their log losses directly: an easier month helps everybody. Compare the **gain over the baseline inside each test**. The baseline has only four numbers and can store nobody.

The script also shows the share of scored rows whose customer has a training row less than 30 days away. In the time split it must be exactly zero. If it is not, the gap is wrong.

> Run it yourself: `python code/shop_lab.py`

**How to read it.**

| What you see | What it means |
|---|---|
| Boosting gains much more in the random split than in the time split | The leak at work. The time split has the number to believe |
| The order of the two models flips | The random split would have made you ship the wrong one |
| Both tests agree | The leak did little here. Keep the time split anyway: you could not know this before you looked |
| The range of the gain includes zero in the time split | No clear win over four numbers. Ship the baseline |
| Log loss improves, the rate in the lowest 100 does not | The model is better in the middle, where nobody is called. The team would notice no difference |

If the rate in the lowest 100 falls from 24% to 21% (example values), three calls in 100 no longer go to someone who would have come back anyway. Is that worth the extra work?

The test weeks stay closed until you have one candidate.

## 9. Where this breaks

**One month of May is not a year.** A model that is good in May may be poor in November, when a gift shop is busy. Our range covers *who* we looked at, not *when*.

**The file is history, not a live feed.** In a live system, Sunday's cancellation might reach the table only on Tuesday. A snapshot built today for last Monday then contains things that nobody knew last Monday. Lesson 10.13 separates when it happened from when we knew.

**The model changes the world it learned from.** Some customers will come back because of the call, and next year's data says that they return by themselves (lesson 10.27).

**The sentence can be wrong.** Maybe 30 days is too short for a wholesaler who orders every quarter. Show the team a list from an old Monday before you improve any score.

## Exercises

**1. By hand.** A customer orders on days 10, 70 and 135, each time at noon. Take a snapshot on day 100 at 00:00. Give `orders_90d`, `orders_30d`, full days since the last order, the label, and the day it closes. (Answer: the window covers days 10 to 99, so days 10 and 70 are visible. `orders_90d` = 2. The last 30 days are days 70 to 99, so `orders_30d` = 1. From noon on day 70 to the start of day 100 there are 29 full days. The label covers days 100 to 129, so it is 0, and it closes at 00:00 on day 130.)

**2. Move the horizon.** The team wants to predict 60 days ahead. Validation still starts on 2 May 2011. What is the last Monday you may train on? (Answer: the label must be closed by 2 May, so the snapshot may be at most 3 March. The last Monday before that is 28 February 2011, which closes on 29 April.)

**3. Harder: test for the future.** Write a test that takes 20 random Mondays, calls `snapshot` on all orders and on the orders before that Monday, and demands equal results. Then add a leak on purpose: take the country from the customer's last order in the whole file. Does your test catch it? (Answer: only if some customer orders from another country after one of the 20 Mondays. Then the full file gives the later country and the cut file the earlier one. If few customers ever change country, the test can pass although the leak is there. So test on a small invented table too, in which one customer moves after the Monday. A test finds a leak only when the leak changes a number.)

## Check yourself

<details>
<summary>Why can a random split be wrong even if no feature looks into the future?</summary>

Neighbouring rows of one customer are nearly identical, and their labels share most of the 30 days. The leak is in the split.
</details>

<details>
<summary>How long is the gap between training and validation, and why?</summary>

As long as the label horizon, rounded up to the next snapshot, so that the last training label is closed.
</details>

<details>
<summary>The model beats the baseline by 0.004 in log loss, with a range from -0.002 to 0.010. What do you ship?</summary>

The baseline. The range includes zero, and four numbers are much cheaper to run and to repair.
</details>

## Summary

- A model needs a decision around it: when, for whom, what counts, by when we know, and who acts.
- Features come from before `as_of`, the label from after it. A row may be used only when its label is closed. That creates a gap of one horizon between training and validation.
- With weekly rows, a random split lets a flexible model look up last week's answer. Split by time, and read the gain over the baseline.
- If the model does not clearly beat four numbers by recency, ship the four numbers.

**Next: [10.2 From a Model to a Monday List](02-from-model-to-monday-list.md).** We know the decision, the dates and the score. Now we put a trained model into a file, and another program makes the list for one Monday.

## Further reading

- Chen, D., [Online Retail II](https://doi.org/10.24432/C5CG6D). The data set, with a short description of each column.
- Google, [Rules of Machine Learning](https://developers.google.com/machine-learning/guides/rules-of-ml). Read rules 1, 4 and 33 now.
- Kapoor and Narayanan, [Leakage and the Reproducibility Crisis in ML-based Science](https://arxiv.org/abs/2207.07048) (2022). They find leakage in 17 fields, affecting 329 papers.
