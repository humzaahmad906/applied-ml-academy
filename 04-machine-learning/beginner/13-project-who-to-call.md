# 4.13 Project 1: Who Should We Call?

A bank sells a savings product by phone. Every call takes a person's time, and most people say no. The manager asks: "Can a model tell us who to call?"

A data scientist trains one and reports an AUC of 0.8. The manager asks the next question: "So how much money is that?" There is no answer. Maybe calling everybody would earn more.

In this project you give the answer in money. You compare a model with calling everybody, calling nobody and a rule that fits in one sentence. You write down what counts as a win before you see a result, and you open the test rows once.

**You need:** lessons 4.2 to 4.12. **Time:** about a day.

The code is in [`code/project_calls/`](../code/project_calls/). `calls.py` is the product and `evaluate.py` is the test. **It has not been run on the real data yet**, so this lesson shows no scores. The report at the end is a blank form for you.

## The task

**In:** what the bank knows about a customer before the call.

**Out:** call, or do not call.

We use two example prices: a call costs **5**, and a sale is worth **100**. Then there are two situations:

- **Case A, enough staff.** You may call as many people as you like.
- **Case B, little staff.** The customers arrive in lists of about 206 people, and there is time for 25 calls from each list. The test has 40 lists, so that is 1,000 calls.

Why 25 from each list, and not the best 1,000 of the whole test? Because on Monday you cannot see next month's customers. Picking the best 1,000 from the whole period would use the future.

## The starting point

The project imports what you built:

| Function | From | Job here |
|---|---|---|
| `time_split` | [4.3](03-splits-and-leakage.md) | cut the rows in time order |
| `make_preprocessor` | [4.6](06-preparing-features.md) | missing values, scaling, one-hot |
| `paired_range` | [4.8](08-cross-validation.md) | a range for the difference in profit |
| `best_threshold` | [4.11](11-scores-thresholds-rare-classes.md) | check the cut on validation rows |
| `brier`, `reliability_table` | [4.12](12-calibration.md) | check the probabilities |

The data is [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) from UCI, under CC BY 4.0. We use `bank-additional-full.csv`: 41,188 rows, ordered by date, from May 2008 to November 2010 (page checked 2026-12-23). Unpack it into `data/`.

```bash
uv pip install numpy pandas scikit-learn scipy
```

## Step 1: Write the pass mark first

### Where the cut comes from

If you call somebody who buys with chance $p$, you expect $100p - 5$. That is above zero when

$$
p > \frac{5}{100} = 0.05
$$

To use the formula from lesson 4.11, name the two mistakes with care. A useless call loses 5. A missed buyer does **not** lose 100. It loses 95, because the call would have cost 5. So the cut is $5/(5 + 95) = 0.05$, the same answer. With 100 in place of 95 you would get $5/105 = 0.048$.

### How much can a model win at all?

Do this sum before you train anything. Take 1,000 customers of whom 80 buy (an example).

| Policy | Calls | Buyers reached | Profit |
|---|---|---|---|
| call nobody | 0 | 0 | 0 |
| call everybody | 1,000 | 80 | $8{,}000 - 5{,}000 = 3{,}000$ |
| model 1 | 500 | 70 | $7{,}000 - 2{,}500 = 4{,}500$ |
| model 2 | 500 | 55 | $5{,}500 - 2{,}500 = 3{,}000$ |
| perfect model | 80 | 80 | $8{,}000 - 400 = 7{,}600$ |

Model 2 finds 69% of the buyers with half of the calls. That sounds useful, and it earns exactly as much as calling everybody.

Why? Against "call everybody", a model earns money only by leaving people out. Each non-buyer it skips saves 5. Each buyer it skips loses 95:

$$
\text{gain} = 5 \times \text{skipped non-buyers} - 95 \times \text{skipped buyers}
$$

One lost buyer eats the savings from $95/5 = 19$ skipped non-buyers. Model 2 skipped 475 non-buyers and 25 buyers, and $475 = 19 \times 25$. The gain is zero.

The formula also gives a ceiling. Even a perfect model cannot gain more than 5 for each non-buyer. If the share of buyers rises to 30%, the ceiling is $700 \times 5 = 3{,}500$ for 1,000 customers, while calling everybody already earns $30{,}000 - 5{,}000 = 25{,}000$. **When many customers buy, there is little left for a model to do.** So in case A, "call everybody" is a serious rival.

Case B is different. The order of the list decides which 25 calls you make, so a good ranking can be worth much more.

### The mark

The score is **profit per 1,000 customers** on the test rows. The model has to beat three baselines, in each case separately:

1. **Call nobody.** Profit 0.
2. **Call everybody.** In case B this means 25 random people from each list.
3. **The simple rule.** Look only at how the last campaign ended for this customer (`poutcome`: success, failure, or no earlier campaign). For each of these, count the share of buyers in the past, and use that share as $p$.

| Verdict | Meaning |
|---|---|
| **clear pass** | more profit than every baseline, and every 95% range of the gain is above zero |
| **pass, but a range includes zero** | more profit than every baseline, but at least one gain may be luck |
| **FAIL** | some baseline earned at least as much |

A FAIL is a proper end to this project, if you report it.

If your prices differ, change them in `calls.py` **now**.

## Step 2: Choose the columns and look

### The leak checklist

Go through every column and ask: *would I have known this at the moment of the decision?* The [column notes](https://search.r-project.org/CRAN/refmans/nlpred/html/bank.html) are copied from UCI (checked 2026-12-23).

| Column | Known before the call? | Decision |
|---|---|---|
| `age`, `job`, `marital`, `education`, `default`, `housing`, `loan` | yes, if the bank's records were filled in before | keep |
| `contact`, `day_of_week` | yes, you choose the phone and the day | keep |
| `pdays`, `previous`, `poutcome` | yes, they describe earlier campaigns | keep, and turn 999 in `pdays` into "missing" |
| `duration` | **no**, it is the length of this call | drop |
| `campaign` | partly, see below | drop |
| `month` | yes, but it says little | drop |
| five economic columns | we do not know when each number was published | drop |

Two of these need a reason.

**`campaign`** counts the calls to this customer in this campaign, and it includes the last one. You do know how often you have called. But the file describes only the *last* call. The calling stops when somebody buys. So a low count can mean "said yes early", and part of the answer hides in the number. Lesson 4.11 kept it. Here we are stricter.

**`month`** looks harmless. But from May 2008 to November 2010, each month occurs only two or three times, and even less often in the training part. The model would learn "that one spring went well", not "spring is good".

One more leak: **is the same person in two parts?** The file has no customer number, so we cannot test it. Write that in the report.

### The split

The rows are in time order, and `time_split` is used three times:

| Part | Rows | Used for |
|---|---|---|
| train | 21,088 | fit the two models |
| calibration | 5,272 | repair the probabilities |
| validation | 6,590 | choose the model, check the cut |
| test | 8,238 | the final answer, once |

Each part is later than the one before it, as in real life, where a model is always used after it was trained.

> Run it yourself: `python code/project_calls/evaluate.py data/bank-additional-full.csv look`

It prints the share of buyers in twelve pieces of time, and the share of missing values in each column. The test part stays closed.

**Read the shares from top to bottom.** If they stay level, the past is a fair guide. If they rise or fall a lot, a model trained on the early rows will say probabilities that are too low or too high later on. The cut at 0.05 then falls in the wrong place. A rising share also makes "call everybody" harder to beat.

## Step 3: Fit four candidates

Logistic regression is the simple model. Gradient boosting can find combinations that nobody wrote down. Each comes raw and calibrated:

```python
raw = make_model(name).fit(X.iloc[train], y[train])
repaired = CalibratedClassifierCV(FrozenEstimator(raw), method="sigmoid")
repaired.fit(X.iloc[calibration], y[calibration])
```

- `FrozenEstimator` keeps the trained model as it is, so the calibration rows only teach the repair.
- The preparation sits **inside** the pipeline. The medians, the scaling and the list of jobs come from the training rows only.
- Boosting runs with `early_stopping=False`. With more than 10,000 rows, scikit-learn would switch it on by itself and hold back a random tenth of the training rows. With data in time order that check is too kind ([lesson 4.10](10-gradient-boosting.md)), so we fix the number of trees.

In case A, calibration can change the profit, because the cut needs a true probability. In case B it hardly can. The sigmoid repair normally keeps the order of the customers, so the top 25 stay the same people. Only the rule "never call below 0.05" can change something.

## Step 4: Turn probabilities into calls

Case A is one comparison. Case B works list by list:

```python
def call_best(p, blocks):
    p, blocks = np.asarray(p, float), np.asarray(blocks)
    call = np.zeros(len(p))
    for b in np.unique(blocks):
        rows = np.flatnonzero(blocks == b)
        room = min(BLOCK_CALLS, len(rows))
        border = np.sort(p[rows])[::-1][room - 1]
        above, tied = p[rows] > border, p[rows] == border
        call[rows] = above + tied * (room - above.sum()) / tied.sum()
    return call * (p > CUT)
```

The simple rule knows only a few different values, so many customers have the same $p$. The line with `tied` handles that. Suppose 10 people are above the border and 100 are tied at it. There are 15 places left, so each tied person gets $15/100 = 0.15$ of a call. That is the *average* result of drawing 15 of them by lot.

In "call everybody", all 206 are tied, so each gets $25/206$ of a call.

Then `profit` counts the money, row by row. A buyer who is called gives $+95$, a non-buyer who is called gives $-5$, and nobody else changes anything.

## Step 5: Choose on validation

> Run it yourself: `python code/project_calls/evaluate.py data/bank-additional-full.csv dev`

This prints the profit of all baselines and candidates in both cases, takes the best candidate for each case, and saves the names in `choice.json`. Then it checks the probabilities. Read them in this order:

1. **Mean $p$ against the share of buyers.** If the mean is far too low, the model leaves out people who are worth a call.
2. **The cheapest cut.** `best_threshold` searches the cut that would have been best on these rows. If it lies close to 0.05, the probabilities do their job. If it lies far away, they are off, or there is little data near the cut. It is a check only. We keep 0.05, because it comes from the prices, while the searched cut is fitted to one stretch of time.
3. **The reliability table.** Most of the decision happens in the lowest bin, from 0 to 0.1, because the cut is inside it.

You may go back and change things here: other columns, other settings, a longer calibration part. Write down each try. The best of many tries looks better than it is, as in lesson 4.8, and the number of tries belongs in the report.

Look at the size of the gain too. If boosting earns only a little more than logistic regression, the simpler model may be the better choice. If you overrule the script, change `choice.json` by hand **before** step 6.

## Step 6: Open the test once

> Run it yourself: `python code/project_calls/evaluate.py data/bank-additional-full.csv test`

The script fits the models again, with the same data and the same seed, and scores the chosen one on the last 8,238 rows. It writes `test_result.json`, and refuses to run a second time.

For each baseline it gives the gain with a 95% range. The range comes from `paired_range`, which draws whole lists again and again, and not single customers. Customers in one list were called around the same time, so they are not independent, and single rows would give a range that is too narrow. Neighbouring lists may still be alike, so even this range can be somewhat narrow.

One honest warning: lessons 4.3, 4.11 and 4.12 used the last rows of this file for their tests too. If you ran those labs, you have already seen something about these rows.

### How to read the outcomes

- **Clear pass in both cases.** Check the leak list again, then report the gain with its range.
- **FAIL in A against "call everybody", pass in B.** This would fit the sum in step 1. The advice is: use the model only when staff is short.
- **FAIL against the simple rule.** The last campaign says nearly everything that the other columns know. Ship the rule.
- **Good on validation, FAIL on test.** Compare the share of buyers in both. If it moved, the probabilities went out of date. If it did not, you may have tried too many versions.
- **A range that includes zero.** You do not know yet. Say so.

If it fails, do not repair the model and test again on the same rows. They are used up.

## Step 7: Write the report

Copy this form. One page is enough.

**Setup**

| | |
|---|---|
| Price of a call, value of a sale | fill in |
| Columns used, columns dropped and why | fill in |
| Versions tried on validation | fill in |
| Chosen model, case A and case B | fill in |
| Share of buyers: train, validation, test | fill in |
| Date of the test run | fill in |

**Profit per 1,000 customers on the test**

| Policy | Case A | Gain of the model (range) | Case B | Gain of the model (range) |
|---|---|---|---|---|
| call nobody | | | | |
| call everybody | | | | |
| simple rule | | | | |
| chosen model | | none | | none |
| Verdict | | | | |

**In words**

- What should the bank do? One sentence for each case.
- Which leak worried you most, and what did you do about it?
- What can this test not tell you?

## What this test cannot tell you

**A high score does not mean that the call caused the sale.** Some customers would have opened the account anyway, at the counter. The model finds people who *buy after a call*. Maybe the people with the highest scores need the call least. The file cannot settle this, because it has no customers who were left alone. You would need a test in which a random group gets no call. [Lesson 4.27](../intermediate/27-predicting-is-not-changing.md) starts there, and [lesson 4.35](../advanced/35-uplift.md) asks who changes because of the call.

**The file shows only people who were called.** If the bank chose them with care, the scores may not hold for the customers it never tried.

**One row is not the whole cost.** The row describes the last call, and some customers got several. We charge 5 per row, so the true cost is higher.

**It is an old and unusual time.** The calls ran from 2008 to 2010, at one bank in Portugal. The authors of the data write that their calls, collected from 2008 to 2013, include [the effects of the financial crisis](https://doi.org/10.1016/j.dss.2014.03.001).

**Is it fair?** The model uses age and marital status. Whether you may choose customers by those depends on your country and your product. Ask before you ship.

## Go further

1. **Other prices.** Run `dev` with a sale worth 25. The cut becomes $5/25 = 0.2$. Before you run it, say which baseline gets weaker.
2. **Add the economic columns.** They may help, because they follow the time. Say what you must find out about them before you could use them in real life.

<details>
<summary>What to expect</summary>

**1.** "Call everybody" gets weaker. It now makes a loss whenever fewer than 20% buy. "Call nobody" stays at 0 and becomes a serious rival. Skipping a buyer now loses only $25 - 5 = 20$, the savings from 4 skipped non-buyers.

**2.** You need the day when each number was published, not the period it describes. A quarterly number that comes out weeks after the quarter was not known during the quarter. The model may also use these columns as a calendar, and meet values in the test that it never saw in training.
</details>

## Summary

- Turn the score into money: profit per 1,000 customers, against calling nobody, everybody, and a one-sentence rule.
- The cut comes from the prices: call when $p > 5/100$. A missed buyer costs 95, not 100.
- Against "call everybody", one lost buyer eats the savings of 19 skipped non-buyers.
- Split by time, choose on validation, open the test once, and draw the range from whole lists.
- A buyer who was called is not proof that the call worked.

**Next: [4.14 From a Question to a Training Table](../intermediate/14-question-to-training-table.md).** You can now take one table and one question, build a model, test it honestly, and say in money what it is worth. This is the end of the Beginner level, and a good place to stop. If you go on, Intermediate starts one step earlier: nobody hands you the table.

## Further reading

- Moro, Cortez and Rita, [*A data-driven approach to predict the success of bank telemarketing*](https://doi.org/10.1016/j.dss.2014.03.001) (2014). The study behind this data.
- [Cost-sensitive thresholds in scikit-learn](https://scikit-learn.org/stable/auto_examples/model_selection/plot_cost_sensitive_learning.html). A worked example where the cost depends on the amount.
