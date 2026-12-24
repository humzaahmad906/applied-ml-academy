# 10.24 Did the Data Move?

A dashboard compares every feature of this Monday with the training data. All seven are red. The team stops the list, spends two days looking, and finds nothing wrong. It is November, and people shop for Christmas. The model had handled that well.

A month later all seven are green, and half of the foreign customers are missing from the table.

(Both stories are examples. By the end of this lesson you can work out by hand how each one happens.) The word for moving data is **drift**. Measuring it is easy. Knowing what the number means is the work.

By the end you will be able to:

- work out PSI and KS by hand, and say what each one misses
- say how much PSI you get when nothing has changed at all
- choose what to compare this week with
- decide whether a move matters to the model

**You need:** lesson [10.23](23-the-prediction-log.md), and lesson 2.15 (Is it luck? Permutation tests). **Time:** about 2.5 hours.

The code is in [`code/drift_lab.py`](../code/drift_lab.py). It was tried on small made-up tables and on the invented shop in `shop_lab.py`. It has not been run on the real workbook, so no results from it appear here.

## 1. Three things can move

- **The inputs.** More customers with one order, fewer with five. The model sees a different crowd.
- **The predictions.** The average chance falls from 45% to 38%. This happens when inputs move in a way that the model cares about.
- **The relation between them.** A customer with exactly the same features now buys less often, because a competitor has opened. This is called **concept drift**.

The first two can be measured on Monday morning, from the log of lesson 10.23. The third cannot, because it needs the label. All seven features can sit perfectly still while the relation changes, and then this whole lesson sees nothing. That is why the next lesson exists.

So a drift check answers one modest question: **does this week look like the weeks I compare it with?** It does not answer "is the model still good?".

## 2. PSI

### By hand

Cut a feature into bins, and compare the share of rows in each bin. Let $p_i$ be the share in the reference and $q_i$ the share now. The **population stability index** is

$$
\text{PSI} = \sum_i (q_i - p_i)\,\ln\frac{q_i}{p_i}
$$

Take three bins of `days_since_order`, with example shares:

| Bin | Reference $p$ | Now $q$ | $q - p$ | $\ln(q/p)$ | Product |
|---|---|---|---|---|---|
| 0 to 6 days | 0.5 | 0.4 | −0.1 | −0.223 | 0.0223 |
| 7 to 29 days | 0.3 | 0.3 | 0 | 0 | 0 |
| 30 days or more | 0.2 | 0.3 | 0.1 | 0.405 | 0.0405 |

The sum is **0.063**. Notice two things. No product can be negative: if a share falls, both factors are negative. And the same change of 10 points counted nearly twice as much in the smaller bin, because 0.2 to 0.3 is a bigger change *relative to* where it started.

If you know lesson 2.22 (Entropy, cross-entropy and KL), split the product:

$$
\sum q_i \ln\frac{q_i}{p_i} + \sum p_i \ln\frac{p_i}{q_i} = \text{KL}(q\,\|\,p) + \text{KL}(p\,\|\,q)
$$

So PSI is the KL divergence measured in both directions and added. It gives the same number if you swap the two weeks.

### Where to cut

Take the limits from the **reference** only, usually at its deciles, so that each bin holds about a tenth of the reference rows. If each week is cut at its own deciles, every bin holds a tenth in both weeks, all shares agree, and PSI is always close to zero. The check can then never ring, and nobody notices.

Deciles fail on features with few values. If 90% of the customers have no returns, nearly every decile is 0. So `make_edges` cuts *between* the values when there are at most ten of them, and uses deciles otherwise, without repeated limits.

### The empty bin

Suppose a bin held 5% of the reference and is empty now. Then $\ln(0/0.05)$ is minus infinity. A common repair replaces zero with a tiny number. Look at what the choice of that number does:

| Zero is replaced by | This bin adds |
|---|---|
| 0.000001 | $0.05 \times \ln(0.05/0.000001) = 0.54$ |
| 0.0001 | $0.05 \times \ln(0.05/0.0001) = 0.31$ |

A popular rule says that a PSI above 0.25 is a serious move. Here one empty bin rings that alarm alone, and how loudly depends on a constant that somebody typed in without thinking.

We add half a row to every bin, on both sides. The repair then depends on how much data there is, as it should. With 200 rows, no row in a bin is weak evidence, and half a row in about 205 is a share of 0.0024. The bin adds $0.05 \times \ln(0.05/0.0024) = 0.15$. With 100,000 rows, an empty bin is strong evidence, and the same rule makes it count for more.

```python
def psi(reference, current, edges):
    old, new = bin_counts(reference, edges), bin_counts(current, edges)
    used = (old + new) > 0                         # a bin that is empty on both sides says nothing
    p, q = ((c[used] + 0.5) / (c.sum() + 0.5 * used.sum()) for c in (old, new))
    return float(((q - p) * np.log(q / p)).sum())
```

`bin_counts` gives missing values a bin of their own. This matters: if you drop them first, a feature that is suddenly 40% missing can look unchanged.

## 3. PSI when nothing has changed

Take two random halves of the same customers. Nothing moved, but the shares will not agree exactly, so PSI is above zero. How far above?

If $q$ is close to $p$, then $\ln(q/p) \approx (q-p)/p$, and

$$
\text{PSI} \approx \sum_i \frac{(q_i - p_i)^2}{p_i}
$$

(Check with our example: $0.01/0.5 + 0 + 0.01/0.2 = 0.07$, near the exact 0.063.)

Both shares are now estimates, from $n$ reference rows and $m$ new ones. A share estimated from $n$ rows has variance $p(1-p)/n$. The variances of two independent samples add, so the average squared gap is $p_i(1-p_i)(1/n + 1/m)$. Divide by $p_i$ and add up over $B$ bins:

$$
\text{average PSI} \approx \left(\frac1n + \frac1m\right)\sum_i (1 - p_i) = (B-1)\left(\frac1n + \frac1m\right)
$$

because the shares add up to 1. With 10 bins and 200 rows on each side:

$$
9 \times \left(\frac{1}{200} + \frac{1}{200}\right) = 0.09
$$

**Nothing changed, and PSI is 0.09 on average.** The popular rule "0.1 is a warning" sits right on top of the noise. The sum of squares follows a chi-square curve with $B-1$ degrees of freedom, scaled by $1/n + 1/m$. For 9 degrees, 95% of that curve lies below 16.9. That gives a limit for every size:

| Rows on each side | Average PSI, no change | 95% of quiet weeks are below |
|---|---|---|
| 200 | 0.09 | 0.17 |
| 1,000 | 0.018 | 0.034 |
| 5,000 | 0.0036 | 0.0068 |

By the same curve, about 35% of quiet weeks with 200 rows pass 0.1. With 5,000 rows, a PSI of 0.03 is far beyond luck, and the rule calls it "stable".

The fixed limits are wrong in both directions. This is known: a [2018 thesis on PSI](https://scholarworks.wmich.edu/dissertations/3208/) works out its distribution, and a [later paper](https://arxiv.org/abs/2307.11878) says that fixed limits call for a new model too often in small samples and not often enough in large ones. So always give the number of rows next to a PSI. And split with care: a slice of 80 customers will look as if it drifts every week.

## 4. KS and a permutation test

PSI depends on where you cut. The **Kolmogorov-Smirnov statistic** (KS) needs no bins. For any value $x$, take the share of each sample that is at or below $x$. KS is the largest gap between the two shares.

**By hand.** The old values are {1, 2, 3}, the new ones {4, 5, 6}. At $x = 3$, all of the old sample is at or below, and none of the new. The gap is $1 - 0 = 1$, the largest possible.

```python
def ks(a, b):
    a, b = np.sort(np.asarray(a, float)), np.sort(np.asarray(b, float))
    x = np.concatenate([a, b])
    return float(np.abs(np.searchsorted(a, x, side="right") / len(a)
                        - np.searchsorted(b, x, side="right") / len(b)).max())
```

Did the data move? Ask what luck can do. If both samples come from the same source, any split of the six numbers into two groups of three was equally likely. There are $\binom{6}{3} = 20$ splits. Two of them give a gap of 1: the one we saw, and its mirror image. So

$$
p = \frac{2}{20} = 0.10
$$

The largest KS possible, and you still cannot say that anything moved. There is too little data.

With more data you cannot list all the splits, so `permutation_p` shuffles 1,000 times and counts. It works for any statistic, PSI too, and you do not need a formula.

### The opposite problem

With enough rows, everything is "significant". For large samples, the 5% limit of KS is about $1.36\sqrt{(n+m)/(nm)}$. With 100,000 rows on each side:

$$
1.36 \times \sqrt{\frac{200{,}000}{10^{10}}} = 0.006
$$

If the share of customers below some value moves by 0.7 points, the test rings. Nobody should get up for that.

So a p-value and a PSI answer different questions. The p-value asks: *could this be luck?* The PSI, or the KS value itself, asks: *how big is it?* You want both to say yes before you look, and the second one matters more as the data grows.

### The rows are not independent

The shuffle assumes that every row is a separate draw. Ours are not, in two ways:

- **This Monday against last Monday.** Most customers are in both snapshots, with nearly the same features. The two weeks agree more than two random groups would, so quiet weeks give smaller values than the test expects. It rings too rarely.
- **This Monday against all 57 training weeks.** One customer can fill 57 reference rows. The reference looks huge and contains far fewer different people. The test thinks that it knows the reference very exactly, and rings too often.

You can use one snapshot as the reference instead of all of them. But the cleanest answer is to skip the theory: compute the number for your own quiet weeks, look at how much it jumps, and put the limit above that. Lesson [10.26](26-alarms.md) does it.

## 5. Compare with what?

The same Monday can be calm or alarming, depending on its partner.

**The training data.** This asks the right question for the model: has it seen customers like these? But the training rows cover a whole year mixed together. One November week will always differ from the average of a year.

**Last week.** This is good at sudden breaks. It is nearly blind to slow ones. Suppose a feature has two bins, 50% and 50%, and one point moves each week. After one week the shares are 49 and 51:

$$
0.01 \times \ln\frac{0.50}{0.49} + 0.01 \times \ln\frac{0.51}{0.50} = 0.0004
$$

After ten weeks they are 40 and 60:

$$
0.1 \times \ln\frac{0.50}{0.40} + 0.1 \times \ln\frac{0.60}{0.50} = 0.0405
$$

The move is ten times as large, and PSI is a hundred times as large, because small moves enter squared. So a check against last week sees 0.0004 every week, for ever, while the feature walks away.

Last week also forgets. If a fault stays, then after some time both weeks contain it, and the chart returns to green with the fault still inside.

**The same week last year.** This removes the season, which is the main reason for red dashboards in a shop. We go back 52 weeks, not one calendar year, so that a Monday meets a Monday. The weak point: you need the old data, computed with *today's* feature code, and last year must have been a normal year.

We use the last two together. Each answers a different question: "did something break?" and "is this normal for the time of year?".

![Three partners for one Monday: training weeks, last week, and the same week last year](../images/compare-with-what.svg)

## 6. Does it matter?

Now the two stories from the start.

**A large PSI and no harm.** Our model is one tree with one split: did the customer spend more than £300? We cut spending into four bins with limits at 300, 600 and 1,000, a quarter of the reference in each. In November the shares are 0.25, 0.10, 0.15 and 0.50. The good customers spend more:

$$
0 + 0.15\ln\frac{0.25}{0.10} + 0.10\ln\frac{0.25}{0.15} + 0.25\ln\frac{0.50}{0.25} = 0.137 + 0.051 + 0.173 = 0.36
$$

That is far above every popular limit. But the share above £300 is 75% in both cases, and no prediction changed.

**A tiny PSI and real harm.** Foreign customers were 8% of the rows. A fault in the export removes half of them, and now they are about 4%:

$$
0.04 \times \ln\frac{0.96}{0.92} + 0.04 \times \ln\frac{0.08}{0.04} = 0.0017 + 0.0277 = 0.029
$$

Every rule of thumb calls this stable. Half of the foreign customers are gone, and none of them can get a call.

So the size of a move says little about the size of the damage. When a feature is red, go through these questions in order:

1. **Is it a fault?** Look at 20 raw rows. Prices in pence, a missing country, a day without orders. A fault is repaired at its source, never with a new model.
2. **Did the predictions move too?** Compute PSI on the predictions themselves. If the features moved and the predictions did not, the model probably does not use what changed.
3. **Did the decisions move?** How many of this week's 100 would have been on the list if this one feature had kept last week's values?
4. **Are the counts right?** Rows, countries, customers. For the second story, a plain row count per country beats every drift statistic.

Only after that comes "is the model worse?", and drift cannot answer it. **A red feature is a reason to look. It is not proof of harm, and it is never a reason to retrain by itself.** Lesson [10.27](27-when-to-retrain.md) shows what happens if you do.

## 7. Pictures, text and embeddings

PSI needs a column. A photo of a broken mug has none, and neither has an e-mail. Work from cheap to clever.

**First, make columns.** For pictures: width, height, average brightness, sharpness, file size. For text: number of words, language, share of words that the training texts never used. Then use everything above. Many real faults show up here: a new phone with larger photos, or a form that cuts messages after 200 letters.

**Then use an embedding.** A fixed network turns each picture or text into a vector (lesson 7.7, [Embeddings](../../07-llm-applications/beginner/07-embeddings.md)). Two obvious checks on these vectors are poor:

- *One PSI for each number of the vector.* With 384 numbers and a 5% false alarm rate, you expect $384 \times 0.05 = 19$ red ones when nothing has changed. And nobody can say what number 212 means.
- *The distance between the two averages.* Say the reference is the two points $(1, 0)$ and $(-1, 0)$, and the new week is $(0, 1)$ and $(0, -1)$. Both averages are $(0, 0)$, so the distance is zero, and every single point is new.

**Better: let a classifier try to tell the weeks apart.** Label each reference vector 0 and each new one 1. Train a small model on half of them, and score the other half. The score is the ROC AUC (lesson 4.11): the chance that a new item gets a higher score than an old one.

*By hand.* Two held-out old items score 0.2 and 0.6, two new ones 0.4 and 0.9. Of the four pairs, the new item is higher in three. So the AUC is 0.75. If the weeks are alike, expect 0.5.

```python
def told_apart(reference, current, seed=0):
    x = np.vstack([reference, current])
    y = np.r_[np.zeros(len(reference)), np.ones(len(current))]
    x_fit, x_out, y_fit, y_out = train_test_split(x, y, test_size=0.5, stratify=y, random_state=seed)
    model = RandomForestClassifier(200, min_samples_leaf=5, random_state=seed).fit(x_fit, y_fit)
    return float(roc_auc_score(y_out, model.predict_proba(x_out)[:, 1]))
```

Noise counts here too. With $n$ old and $m$ new held-out items and no change, the AUC jumps around 0.5 with a standard deviation of about $\sqrt{(n + m + 1)/(12nm)}$. For 200 and 200 that is 0.029, so 0.55 is no news. With 5,000 and 5,000 it is 0.0058, and 0.55 is far beyond luck. In a [comparison of methods on pictures](https://arxiv.org/abs/1810.11953), the best one was simpler: run a trained classifier on both weeks, and compare its *outputs* with a statistical test. That is the check on predictions from section 6.

The classifier has a second use. **Look at the 20 new items it is most sure about.** They show you what is new: another language, a dark photo, a new product.

Four traps:

- **It finds everything, also what does not matter.** A new way to compress photos can give an AUC near 1 while your model works as before. Ask the questions of section 6.
- **The embedding model must stay the same.** Update it, and everything has "moved". Store its version with the vectors, and compute both weeks with one version.
- **One customer must not be on both sides of a split.** Otherwise the classifier recognises people and not weeks. Split by customer.
- **It sees new texts, not new meanings.** If "sick" starts to mean "great", the same words give the same vectors. Only fresh labels show that (lesson [10.15](15-labels.md)).

> Run it yourself: `python code/drift_lab.py vectors`

It draws invented vectors: one pair of weeks without a change, and one pair with equal averages and another spread. Compare the distance between the averages with the AUC, in both cases.

## 8. The experiments

**Quiet samples.** This is a simulation. It draws two samples from the same curve, 2,000 times for each size, and compares the PSI values with the formula of section 3.

> Run it yourself: `python code/drift_lab.py noise`

If the average is close to the formula, you can trust the formula for that size. Look hardest at the smallest size, where the approximation has least to stand on. Then read the last column: how often would the rule "0.1 is a warning" wake you for nothing?

**The shop.** For every Monday, the script computes PSI for the seven features and for the prediction, against last week and against 52 weeks before. It does this four times:

- the ten validation and test weeks, before launch: this shows what quiet looks like
- the ten live weeks as they were, a real autumn
- the live weeks with the **injected** fault `"pence"`: from 26 September, all prices are 100 times too high
- the live weeks with the **injected** fault `"no_customer"`: from the same day, orders from outside the UK lose their customer number

> Run it yourself: `python code/drift_lab.py weeks`

How to read it:

- **Start with the quiet weeks.** The largest value there, for each feature, is your first idea of a limit. If a feature jumps a lot even here, it cannot be a good alarm.
- **Then the real autumn.** Is it calmer against last year than against last week? If so, the season explains the move. If it is red against both, something is new this year. That can be growth and no fault at all.
- **`"pence"`:** the snapshot of 26 September only uses orders *before* that day, so the fault cannot show yet. Look from 3 October on. `spend_90d` looks back 90 days, so each week more customers have a wrong value. Does the check against last week stay red, or does it calm down while the fault is still there?
- **`"no_customer"`:** first look at `rows_now`, then at `is_uk`. Foreign customers do not vanish at once. They get no new orders, so they leave one by one as their last known order passes 90 days. If PSI on `is_uk` stays low for many weeks, you have the second story of section 6 on real data.
- **The column `p`.** Compare it with the feature that is broken. A broken feature with a quiet `p` is still a fault, and luck that it did no harm.

We look at eight columns and two partners every week. By chance alone, something will be red often. Lesson 10.26 counts how often.

## 9. At work: Evidently

[Evidently](https://docs.evidentlyai.com/metrics/preset_data_drift) is a free Python library that draws this report. This is the form in its documentation, read on 23 December 2026 (version 0.7.23):

```python
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

columns = DataDefinition(numerical_columns=FEATURES[:-1] + ["p"], categorical_columns=["is_uk"])
now = Dataset.from_pandas(this_week, data_definition=columns)
then = Dataset.from_pandas(last_year, data_definition=columns)

result = Report([DataDriftPreset(method="psi")]).run(now, then)     # current first, reference second
result.save_html("drift.html")
```

Three details decide whether the report tells you the truth:

- **The order.** `run` takes the current data first. Swap them, and the wrong week becomes the baseline.
- **The default method depends on the size.** If you do not choose, numerical columns get a KS test up to 1,000 rows and a distance (Wasserstein, limit 0.1) above that. The [table of methods](https://docs.evidentlyai.com/metrics/customize_data_drift) lists it. So a shop that grows from 990 to 1,010 customers changes its alarm without anyone deciding it. Fix the method and the limit yourself. The default limit for PSI is 0.1, and you know from section 3 what that is worth.
- **Missing values.** The documentation says that the drift check drops them. Check the missing share separately.

The report is good for looking at a red week with colleagues. For the check itself, thirty lines of your own code that you understand are not a bad choice.

## 10. Where it breaks

**Two features move together.** Orders go up and items per order go down, each only a little. Every feature alone looks fine, and the combination is new to the model. One way to see it: the classifier of section 7, on the plain feature table. If it cannot beat guessing on held-out customers, the weeks look alike, combinations included.

**The reference contains the fault.** If the training data had prices in pence for two weeks, the comparison calls that normal.

**The model changes the data.** Our team calls customers, some of them return, and `days_since_order` moves. This drift is the product working.

**A new feature version.** Someone repairs `returns_90d`, and it goes red the same day. Write releases on the same chart, or you will hunt your own repair.

## Exercises

**1. PSI by hand.** The shares go from 0.2, 0.5, 0.3 to 0.3, 0.5, 0.2. What is PSI? Swap the two weeks and compute it again. (Answer: $0.1\ln 1.5 + 0 + 0.1\ln 1.5 = 0.081$. The same after the swap.)

**2. Noise.** You compare 500 new rows with 10,000 reference rows, in 10 bins. What PSI do you expect without any change, and where is the 95% limit? (Answer: $1/500 + 1/10{,}000 = 0.0021$. Times 9 is 0.019. Times 16.9 is 0.035.)

**3. KS.** Old values {1, 2, 3, 4}, new values {3, 4, 5, 6}. What is KS? (Answer: at $x = 2$ the shares are 0.5 and 0. At $x = 4$ they are 1 and 0.5. The largest gap is 0.5.)

**4. Which partner?** A supplier renames half of its products on one day. The number of different products per customer doubles and stays there. What do "last week" and "last year" show over the next six months? (Answer: last week rings around the change and then goes quiet, because both weeks have it. Last year stays red for a full year. One tells you when, the other that it is still there.)

**5. Harder.** Use `permutation_p` with PSI on two snapshots that lie one week apart, and then on a snapshot split at random into two halves of customers. Repeat over the ten quiet weeks. How often is the p-value below 0.05 in each case, and why do they differ? (Hint: the random halves share no customer. Section 4 says in which direction the first case should err.)

## Check yourself

<details>
<summary>PSI is 0.12 for a slice with 150 customers on each side. What do you do?</summary>

First work out the noise: $9 \times 2/150 = 0.12$. This is exactly what no change looks like. Do nothing, or use fewer bins and more weeks.
</details>

<details>
<summary>All features are quiet. Can you tell the team that the model is fine?</summary>

No. The relation between features and label may have changed, and only labels can show that. A small group may also be broken without moving a total.
</details>

<details>
<summary>Why must the bin limits come from the reference and stay fixed?</summary>

If each week is cut at its own deciles, every bin holds a tenth by construction. The shares always agree, and the check can never ring.
</details>

## Summary

- PSI adds up relative changes of bin shares. KS is the largest gap between two running shares. Neither knows what the model uses.
- With nothing changed, PSI is about $(B-1)(1/n + 1/m)$. Fixed limits such as 0.1 ignore this.
- Size and luck are two questions. Small samples hide real moves, and huge ones make every move "significant".
- Last week finds breaks and forgets them. Last year removes the season. Use both.
- A large PSI can be harmless, and a tiny one can hide a lost group. Check for a fault, then the predictions, then the list.

**Next: [10.25 Is It Still Right?](25-late-labels.md)** Drift cannot tell us whether the model still works. The labels can, but they arrive 30 days late, and the obvious chart of them is wrong.

## Further reading

- Yurdakul, [*Statistical Properties of Population Stability Index*](https://scholarworks.wmich.edu/dissertations/3208/) (2018). Where the noise of PSI is worked out in full.
- Potgieter et al., [*The Population Resemblance Statistic*](https://arxiv.org/abs/2307.11878) (2023, revised 2025). Why fixed limits fail, and one alternative.
- SciPy, [`ks_2samp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html). The same KS value with a ready p-value, for independent rows.
