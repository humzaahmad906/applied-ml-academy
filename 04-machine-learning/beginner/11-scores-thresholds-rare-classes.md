# 4.11 Scores, Thresholds and Rare Classes

A shop has 1,000 customers, and 50 of them will leave next month. Your model flags 100 customers. Of those, 40 really leave. Somebody else's "model" is one line of code: nobody leaves.

Your model gets 930 customers right, so its accuracy is 0.93. The one-line model gets 950 right, so its accuracy is 0.95. By accuracy, doing nothing is better.

*(The customers and costs in this lesson are made-up examples.)*

Accuracy counts every error as equal, and here they are not. So we put a price on each kind of error, and let the price decide.

By the end you will be able to:

- work out precision, recall, F1, ROC AUC and average precision by hand
- say which of them can mislead you when positives are rare
- derive the best threshold from two costs
- explain what class weights, undersampling and SMOTE do to a probability

**You need:** [logistic regression](05-logistic-regression.md), [honest splits](03-splits-and-leakage.md) and [paired differences](08-cross-validation.md). **Time:** about 2 hours with the lab.

The code is in [`code/thresholds_lab.py`](../code/thresholds_lab.py). **We have not run its experiment**, so this lesson states no results from it.

## 1. Four counts

A yes or no decision can end in four ways. "Positive" means the class we look for, here "leaves". It does not mean good.

| | Really leaves | Stays |
|---|---|---|
| **Flagged** | 40 true positives (TP) | 60 false positives (FP) |
| **Not flagged** | 10 false negatives (FN) | 890 true negatives (TN) |

A **false positive** is a false alarm. A **false negative** is a miss.

**Precision** asks: of those we flagged, how many were right?

$$
\text{precision} = \frac{TP}{TP + FP} = \frac{40}{100} = 0.40
$$

**Recall** asks: of those who really leave, how many did we catch?

$$
\text{recall} = \frac{TP}{TP + FN} = \frac{40}{50} = 0.80
$$

The one-line model has recall $0/50 = 0$. Its precision is $0/0$, which has no answer.

**Never report one of the two alone.** Flag everybody, and recall is 1. Flag only the single most obvious customer, and precision will probably be 1.

### F1: a compromise with a hidden opinion

**F1** is the harmonic mean of the two. It stays low if either one is low:

$$
F_1 = \frac{2 \times 0.40 \times 0.80}{0.40 + 0.80} = \frac{0.64}{1.20} = 0.533
$$

If you put the counts back in, it becomes $2TP/(2TP + FP + FN)$. A false alarm and a miss carry the same weight. That is rarely true of your business. When you can name the costs, use the costs.

## 2. The score and the decision are two things

A classifier does not say "leaves". It gives a number, such as 0.4. The decision comes from a **threshold**: flag everyone whose number is at least $t$. Most libraries use 0.5 in `predict`, and nothing about your problem chose that 0.5.

Take five customers, sorted by score:

| Score | 0.9 | 0.6 | 0.4 | 0.3 | 0.1 |
|---|---|---|---|---|---|
| Leaves? | yes | no | yes | no | no |

![Five customers on a line by score, with a low and a high threshold](../images/threshold.svg)

Move the threshold down, one customer at a time:

| Threshold | Flagged | TP | FP | Precision | Recall |
|---|---|---|---|---|---|
| 0.9 | 1 | 1 | 0 | 1.00 | 0.5 |
| 0.6 | 2 | 1 | 1 | 0.50 | 0.5 |
| 0.4 | 3 | 2 | 1 | 0.67 | 1.0 |
| 0.3 | 4 | 2 | 2 | 0.50 | 1.0 |
| 0.1 | 5 | 2 | 3 | 0.40 | 1.0 |

When the threshold falls, recall can only rise or stay the same. Precision usually falls, but not always: from 0.6 to 0.4 it rose, because the next customer was a real one.

So there are two questions. *Does the model put the right people at the top?* That is **ranking**. *Where do we cut?* That is the **threshold**.

## 3. Judging the ranking

### ROC AUC is a count of pairs

Pick one customer who leaves and one who stays. Did the model give the first one the higher score? **ROC AUC** is the share of all such pairs that the model puts in the right order. A tie counts as half.

In our example the positives have 0.9 and 0.4, and the negatives have 0.6, 0.3 and 0.1. That makes $2 \times 3 = 6$ pairs:

- 0.9 beats 0.6, 0.3 and 0.1: three right
- 0.4 beats 0.3 and 0.1, but loses to 0.6: two right

$$
\text{AUC} = 5/6 = 0.833
$$

A random order gets half the pairs right: 0.5.

**Why is it called an area?** The ROC curve plots recall (also called the true positive rate) against the **false positive rate**, $FP/(FP + TN)$, the share of negatives that are flagged by mistake. Walk down the sorted list. A positive moves you up by $1/2$, because there are two of them. A negative moves you right by $1/3$ and adds a strip. The strip's height is the share of positives that score higher than this negative. So adding the strips is the same as counting the pairs. Here the first negative (0.6) has one of two positives above it, and the other two have both:

$$
\tfrac{1}{3} \times \tfrac{1}{2} + \tfrac{1}{3} \times 1 + \tfrac{1}{3} \times 1 = \tfrac{5}{6}
$$

### What ROC hides when positives are rare

Suppose that at some threshold a model catches 80% of the positives and wrongly flags 10% of the negatives. That is one point on the ROC curve. Put it to work in two places:

| | Positives | Negatives | TP | FP | Precision |
|---|---|---|---|---|---|
| Balanced | 500 | 500 | 400 | 50 | $400/450 = 0.89$ |
| Rare | 100 | 9,900 | 80 | 990 | $80/1{,}070 = 0.075$ |

The ROC point is the same in both rows. The working day is not. In the second case, more than 92 of every 100 alarms are false.

Both axes of ROC are shares *within* one class, so it does not see how large the classes are.

### The precision-recall curve

This curve plots precision against recall for each threshold. Precision does feel the flood of negatives.

**Average precision** (AP) puts the curve into one number. Go down the list, and each time recall rises, add that rise multiplied by the precision at that point:

$$
AP = \sum_n (R_n - R_{n-1})\,P_n
$$

In our table, recall rises twice: to 0.5 at precision 1, and to 1.0 at precision 2/3.

$$
AP = 0.5 \times 1 + 0.5 \times \tfrac{2}{3} = 0.833
$$

It equals the AUC here by coincidence.

**The baseline is the share of positives.** If you flag at random, you flag positives and negatives in the proportion they exist. With 5% positives, random flags have a precision of about 0.05 at every recall. So an AP of 0.30 is six times the baseline when 5% are positive, and worse than the baseline when 40% are. Always write the positive share beside it.

## 4. Put a price on errors

Say a false alarm costs 5 (a discount sent to someone who was staying anyway), and a miss costs 50 (a lost customer). The opening example becomes:

| Policy | Errors | Cost |
|---|---|---|
| The model | 60 false alarms, 10 misses | $60 \times 5 + 10 \times 50 = 800$ |
| Flag nobody | 50 misses | $50 \times 50 = 2{,}500$ |
| Flag everybody | 950 false alarms | $950 \times 5 = 4{,}750$ |

The model with the *lower* accuracy costs less than a third of doing nothing. Keep both simple policies in every report, because your model has to beat the better one.

### The best threshold, derived

Take one customer whose true chance of leaving is $p$. We have two choices.

- **Flag.** With chance $1 - p$, a false alarm. Expected cost: $(1-p)\,c_{FP}$.
- **Do not flag.** With chance $p$, a miss. Expected cost: $p\,c_{FN}$.

Flag when the first is smaller:

$$
(1-p)\,c_{FP} < p\,c_{FN}
\quad\Longrightarrow\quad
c_{FP} < p\,(c_{FP} + c_{FN})
\quad\Longrightarrow\quad
p > \frac{c_{FP}}{c_{FP} + c_{FN}}
$$

With our costs, the threshold is $5/55 = 0.091$. Not 0.5. Flag a customer with a 10% chance of leaving, although they will most likely stay. Flagging costs $0.9 \times 5 = 4.50$, and ignoring costs $0.1 \times 50 = 5.00$.

Only the *ratio* of the costs matters, so "a miss is about ten times as bad" is enough. And 0.5 is right in one case only: when both errors cost the same.

**When right decisions also have a price.** Start from the extra cost of each error, compared with the right decision for the same person. Say a call costs 5 and a sale is worth 100. For someone who will not buy, calling is 5 worse than not calling. For someone who would buy, *not* calling is $100 - 5 = 95$ worse. So the threshold is $5/(5 + 95) = 0.05$. You will use this in [project 1](13-project-who-to-call.md).

### Formula or search?

The formula has a condition: $p$ must be a real probability. When the model says 0.09, about 9 in 100 such people must really leave. Lesson [4.12](12-calibration.md) checks that.

A second way does not need it: try every threshold on validation data, and keep the cheapest. If all scores are twice too high, the search finds a higher threshold.

But a search can be fooled by luck. In our five-customer example, the costs are 50, 55, 5, 10 and 15 for the thresholds 0.9, 0.6, 0.4, 0.3 and 0.1, and 100 for flagging nobody. The search picks 0.4. The formula says 0.091, which flags all five. Five customers cannot settle it.

The search needs no calibration, but it needs many positives in the validation data, and a new search when the costs change. Use both. If they disagree a lot although you have many positives, suspect the probabilities.

**Never choose the threshold on the test set.** That is one of the leaks from lesson 4.3.

### When the limit is people, not money

Sometimes the team can handle 100 cases a week, and that is all. Then sort by score and take the top 100. Only the order matters. Report **precision at 100**: the share of those 100 that are real.

One check remains. If the 100th person has a probability *below* the cost threshold, stop earlier.

## 5. Weights and resampling: what they really do

### Class weights multiply the odds

A **class weight** $w$ means: count each positive row $w$ times in the loss. Think of a large group of customers with the same features, where a share $q$ is positive. The model gives them all the same $p$. The weighted log loss per customer is

$$
L = -\big[w\,q \ln p + (1-q)\ln(1-p)\big]
$$

Set the derivative to zero:

$$
\frac{w\,q}{p} = \frac{1-q}{1-p}
\quad\Longrightarrow\quad
\frac{p}{1-p} = w \times \frac{q}{1-q}
$$

The left side is the odds the model learns. The right side is the true odds times $w$. So the weights multiplied all the odds by the same number. The *order* of the customers did not change.

**By hand.** With 5% positives, `class_weight="balanced"` in scikit-learn gives a positive row $950/50 = 19$ times the weight of a negative one. A customer with a true chance of 0.05 has odds $0.05/0.95 = 1/19$. After weighting, the odds are 1, so the model says **0.5**. A customer with a true chance of 0.2 has odds 0.25, which become 4.75, so the model says $4.75/5.75 = 0.83$.

A threshold of 0.5 on the weighted model flags exactly the people whose true chance is above 0.05. **You could have done the same with the plain model and a threshold of 0.05**, and kept your probabilities.

It also shows which costs hide inside "balanced": a miss is worth 19 false alarms, because of the class sizes. Your real costs had no say in it.

### Undersampling does the same, with less data

**Undersampling** drops negatives at random until the classes are equal. Keeping a share $\beta$ of the negatives multiplies the odds by $1/\beta$, just like a weight of $1/\beta$. The probabilities shift in the same way, and you have thrown rows away. Lesson 4.12 shows how to undo the shift.

**Oversampling** copies positives. For the loss, 19 copies of a row are one row with weight 19. But if you copy first and split later, the same person sits in both training and validation.

### SMOTE invents rows

**SMOTE** ([Chawla et al.](https://arxiv.org/abs/1106.1813)) does not copy. It takes a positive row, picks one of its nearest positive neighbours, and makes a new row at a random point on the line between them.

**By hand.** One customer is (age 30, 2 calls) and a neighbour is (age 40, 4 calls). With the random number 0.3, the new "customer" is $30 + 0.3 \times 10 = 33$ years old with $2 + 0.3 \times 2 = 2.6$ calls. Nobody makes 2.6 calls. With one-hot columns it gets stranger: 30% plumber, 70% teacher. For such tables, the imbalanced-learn library has [a separate version, `SMOTENC`](https://imbalanced-learn.org/stable/references/generated/imblearn.over_sampling.SMOTENC.html).

SMOTE also assumes that everything between two positives is positive. And it shifts the probabilities, as every rebalancing does.

If you try it, resample **inside the training folds only**, after the split. Validation and test data must look like the real world. And compare it with a plain model whose threshold was chosen properly, not with one cut at 0.5.

### So are weights useless?

No. The argument above assumes a model that can fit every group freely. Real models cannot. A straight line must choose where to be wrong, and weights make it care more about the region with the positives. Trees choose different cuts when the weights change. So a weighted model *can* rank better, or worse. That is a question for an experiment. Start with the plain model and a threshold from costs, and add weights if they win.

## 6. Build it

`total_cost` and `best_threshold` are short, and later lessons import them:

```python
def row_costs(y, p, threshold, cost_fp, cost_fn):
    y, flag = np.asarray(y) == 1, np.asarray(p) >= threshold
    return cost_fp * (flag & ~y) + cost_fn * (~flag & y)

def total_cost(y, p, threshold, cost_fp, cost_fn):
    return float(row_costs(y, p, threshold, cost_fp, cost_fn).sum())

def best_threshold(y, p, cost_fp, cost_fn):
    candidates = np.append(np.unique(p), np.inf)
    costs = [total_cost(y, p, t, cost_fp, cost_fn) for t in candidates]
    best = int(np.argmin(costs))
    return float(candidates[best]), costs[best]
```

- Only the scores that occur need to be tried. Between two neighbouring scores, the flags stay the same.
- Infinity is a candidate too. It flags nobody, so the search can tell you that the best use of the model is not to use it.
- On a tie, `argmin` takes the first, so the lowest threshold wins.
- `row_costs` keeps one cost per row, which we need for a paired range later.

For ROC AUC, `roc_auc` does not compare every pair in a loop. It sorts the negatives once, and looks up how many lie below each positive. The file's `check()` compares our scores with scikit-learn on made-up data with many ties, because ties are easy to get wrong.

## 7. At work

In scikit-learn, use `roc_auc_score(y, p)`, `average_precision_score(y, p)` and `precision_recall_curve(y, p)` (documentation checked 23 December 2026).

- Pass **probabilities** (`predict_proba(X)[:, 1]`), not the output of `predict`. With yes and no as scores, the AUC describes one threshold only.
- `precision` and `recall` are one element longer than `thresholds`. The library adds a last point (precision 1, recall 0) with no threshold.
- `average_precision_score` is the sum from section 3.

`TunedThresholdClassifierCV` searches the threshold with cross-validation. Its default goal is balanced accuracy, the mean of the recall of both classes, so give it your own cost as `scoring`. For data with dates, also pass your own split as `cv`.

## 8. The lab: three ways to train, one bill

**Data.** [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) from UCI, licence CC BY 4.0: phone calls by a bank, and whether the customer opened a deposit. Save `bank-additional-full.csv` in `data/`. The page says that its 41,188 rows are ordered by date, from May 2008 to November 2010.

**Columns.** We leave out `duration`, the leak from lesson 4.3. We also leave out the five economic columns. They move with the calendar, and we do not know on which day each number was published. We also leave out `pdays`, which uses 999 for a missing number of days. `previous` and `poutcome` already say how earlier campaigns went. We keep `campaign` and `month` to stay simple: all three ways of training see the same columns, so the comparison is fair. For a real system both are doubtful, and lesson [4.13](13-project-who-to-call.md) drops them.

**Split.** By time: the first 60% to train, the next 20% to choose thresholds, the last 20% to test.

**Compared.** Logistic regression trained in three ways: plain, `class_weight="balanced"`, and undersampled to equal classes. Each gets three thresholds: 0.5, the formula (0.091), and the cheapest on validation. The baselines are to call nobody, to call everybody, and to call only people who bought in an earlier campaign.

**Score.** Cost per 1,000 customers on the test rows, with example costs of 5 for a wasted call and 50 for a missed buyer. Each policy is compared, row by row, with "plain, threshold from validation". The 95% range from `paired_range` resamples blocks of 200 neighbouring rows, because calls made in the same days are alike.

> Run it yourself: `python code/thresholds_lab.py data/bank-additional-full.csv`

**First look at the shares of positives** in the three parts. If the test share is far from the training share, the world moved, and a threshold from the past is in doubt.

**Then the average predicted probability.** Section 5 says that it should be far higher for the weighted and undersampled models. If it is not, suspect the code.

**Then the costs:**

- **At 0.5, weighted beats plain, but with thresholds from validation the range includes zero.** Then we see no sign that the weights did more than move a threshold. Keep the plain model.
- **Weighted beats plain also with chosen thresholds, and the range is clear of zero.** Then the weights improved the ranking. Look at average precision: it should agree.
- **The formula does badly for the weighted model.** Expect this. The formula needs real probabilities, and weighting broke them.
- **The formula and the search differ a lot for the plain model.** Then its probabilities are off, or the base rate moved. That is the subject of 4.12.
- **"Call everybody" or "call old buyers" is as cheap as the best model.** Say so.

The table has many rows, so one could look good by luck. Our main comparison, chosen in advance, is weighted against plain, both with thresholds from validation.

## 9. Not whether, but when: customers who are still here (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

"Leaves next month" needs a yes or no for every row. Often you want to know *how long* people stay, and many have not left yet. Here are six customers (made up):

| Customer | A | B | C | D | E | F |
|---|---|---|---|---|---|---|
| Months seen | 2 | 3 | 4 | 5 | 6 | 8 |
| Left? | yes | not yet | yes | not yet | yes | not yet |

B joined three months ago and is still here. We know that B stays *more* than 3 months, and nothing else. Such a row is called **censored**.

What share is still here after 6 months? Two simple answers fail:

- **Count "not yet" as staying.** Three of six left, so 50%. Too high: we did not watch B and D for 6 months.
- **Drop B and D.** Of A, C, E and F, only F is left, so 25%. Too low: we removed two people *because* they had not left.

**The repair** is to use each person for as long as we saw them. At every month in which somebody leaves, ask what share of the people *still under watch* stayed, and multiply:

- month 2: six under watch, one leaves: $5/6 = 0.833$
- month 4: four under watch (A left, B is out of sight): $0.833 \times 3/4 = 0.625$
- month 6: two under watch: $0.625 \times 1/2 = 0.3125$

So about 31% stay longer than 6 months. This is the **Kaplan-Meier** estimate, and the subject is called **survival analysis**. In Python, [lifelines](https://lifelines.readthedocs.io/en/latest/Quickstart.html) does it, with a range:

```python
from lifelines import KaplanMeierFitter

kmf = KaplanMeierFitter().fit(months_seen, event_observed=left)
kmf.survival_function_, kmf.confidence_interval_
```

**With features.** The chance of leaving in a month, for someone who is still here at its start, is called the **hazard**. You can learn it with what you know: make one row per customer *per month under watch*, with the label "left in this month", and fit a logistic regression with the month as a feature. Keep all rows of one customer on the same side of a split. The classic tool is the **Cox model** (`CoxPHFitter`), where each feature multiplies the hazard by a fixed factor.

**The assumption.** People who drop out of sight must be like those who stay under watch. That is plausible when they simply joined later. It fails if you lose track of customers *because* they are about to leave.

## 10. Where it breaks

**1. Costs differ per person.** The derivation then holds for each person. Say a false alarm costs 5 and a miss costs what the customer spends:

| | Chance of leaving | Spends | Own threshold | Decision |
|---|---|---|---|---|
| A | 0.08 | 200 | $5/205 = 0.024$ | Flag |
| B | 0.15 | 20 | $5/25 = 0.20$ | Do not flag |

One shared threshold of 0.091 does the opposite in both rows.

**2. The base rate moves.** Then precision, average precision and cost change, even if the model ranks as well as before. Compare models on the same rows, never across months.

**3. A miss you never see.** If only flagged customers are checked, you learn about false alarms and never about misses. Check a small random sample of the unflagged ones too.

**4. A flag is not a rescue.** Our cost of 50 for a miss assumes that a flagged customer is saved. That is rarely so. Knowing whom you can *change* is another problem, for lessons [4.27](../intermediate/27-predicting-is-not-changing.md) and [4.35](../advanced/35-uplift.md).

## Exercises

**1. By hand.** A model flags 40 of 2,000 parcels. 30 of them are really damaged, and 60 parcels are damaged in all. Give precision, recall, F1 and accuracy. (Answer: $30/40 = 0.75$; $30/60 = 0.5$; $0.75/1.25 = 0.6$. There are 10 false alarms and 30 misses, so accuracy is $1960/2000 = 0.98$. "Nothing is damaged" has 0.97.)

**2. By hand.** Positives score 0.8, 0.5 and 0.3. Negatives score 0.5 and 0.2. What is the ROC AUC? (Answer: 0.8 wins 2 pairs. 0.5 wins 1 and ties 1, which is 1.5. 0.3 wins 1. So $4.5/6 = 0.75$.)

**3. By hand.** Checking a payment costs 4. Missing a fraud costs 196. What is the threshold? A weighted model was trained with $w = 49$. Where should its threshold be? (Answer: $4/200 = 0.02$. The odds at the cut are $1/49$, and times 49 they are 1, so the threshold is 0.5.)

**4. Harder.** Change `best_threshold` so it accepts one `cost_fn` per row. A single threshold on $p$ is no longer the best rule. Which number should you sort by, if a false alarm always costs 5? (Answer: each person has their own rule, $p\,v > (1-p) \times 5$. So sort by $p\,v - 5(1-p)$, the expected gain of a flag, and flag when it is above zero.)

## Check yourself

<details>
<summary>Two models have the same ROC AUC. Can one be much better at the top of the list?</summary>

Yes. AUC gives every pair the same weight, also pairs far down the list that nobody will ever call. Compare precision at the number of cases you can handle.
</details>

<details>
<summary>Balanced class weights raised recall from 0.3 to 0.8. Did the model improve?</summary>

You cannot tell. Weights raise all the probabilities, so more people pass the same threshold. Compare the ranking, or compare the costs after each model has its own threshold.
</details>

## Summary

- Precision, recall and accuracy come from four counts. With rare positives, accuracy rewards doing nothing.
- ROC AUC is the share of pairs in the right order, and it does not see class sizes. Average precision does, and its baseline is the share of positives.
- Flag when $p > c_{FP}/(c_{FP} + c_{FN})$. This needs real probabilities. Otherwise, search the threshold on validation data.
- Class weights multiply the odds. Undersampling does the same with fewer rows. Often they only move the threshold, and they spoil the probabilities.
- When some people have not left *yet*, do not count them as staying and do not drop them. Use each for as long as you saw them. (Section 9, optional.)
- Always show the cost of flagging nobody and of flagging everybody.

**Next: [4.12 Can You Trust the Probability?](12-calibration.md)** Our formula needs a 0.09 that means 9 in 100. Now we check it, and repair it.

## Further reading

- Elkan, [*The Foundations of Cost-Sensitive Learning*](https://cseweb.ucsd.edu/~elkan/rescale.pdf) (2001). Recommends what we did here: train on the data as it is, and decide from the estimated probability.
- Saito and Rehmsmeier, [*The Precision-Recall Plot Is More Informative than the ROC Plot*](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0118432) (2015).
- scikit-learn, [*Tuning the decision threshold*](https://scikit-learn.org/stable/modules/classification_threshold.html).
