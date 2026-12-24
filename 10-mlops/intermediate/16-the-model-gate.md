# 10.16 Is the New Model Good Enough?

You trained a new model. Its overall score is higher than the old one's, so you put it live. A month later, the people who look after small customers say the list has become useless for them.

Both statements can be true at once. Here is how, with made-up numbers. Of 100 customers, 90 are regular ones and 10 are small. **Accuracy** is the share of customers for whom the model was right.

| Group | Share | Old accuracy | New accuracy |
|---|---|---|---|
| Regular | 90% | .80 | .82 |
| Small | 10% | .50 | .36 |

$$
\text{old} = .9 \times .80 + .1 \times .50 = .770 \qquad
\text{new} = .9 \times .82 + .1 \times .36 = .774
$$

The average went up. The small customers lost 14 points, and the average hid it, because they are few.

In this lesson we build a **gate**: a function that looks at the old model and the new one, and answers yes or no, with reasons. No model goes live without passing it.

By the end you will be able to:

- turn "good enough" into a rule with a margin and a range
- say what a slice with few customers can and cannot tell you
- write tests for the behaviour of a model, not only for its score
- name a fault that every score check misses, and catch it another way

**You need:** the shop, its snapshots and its splits from [lesson 10.1](../beginner/01-a-notebook-is-not-a-product.md), and ranges and paired comparison from [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). **Time:** about 2 hours with the lab.

The code is in [`code/gate_lab.py`](../code/gate_lab.py). It has been tried on a small invented shop only.

## 1. First try: ship it if the score is better

The obvious rule is this:

```python
if new_score < old_score:      # log loss: lower is better
    ship(new_model)
```

It fails in three ways.

1. **It listens to luck.** Two models that are equally good never get exactly the same score. On one set of rows the new one wins, on the next set it loses. This rule ships about half of all changes that do nothing.
2. **It sees one number.** The table above passes.
3. **It believes the rows.** If the rows themselves are wrong, a broken model can get a wonderful score. See section 6.

## 2. The right question: is it *not worse*?

We often replace a model only because the data has moved on. We want fresh knowledge without a loss, and expect no jump in quality.

So "prove that it is better" is too strict: an equal model would hardly ever pass. "Show no clear sign of being worse" is too loose. With 20 rows nothing is ever clear, so everything passes. **A gate must not reward you for testing on less data.**

The useful question sits between the two. Choose the largest loss that you are willing to accept, called the **margin**. Then ask the new model to *rule out* a loss of that size.

For each row, take the difference:

$$
d = \text{log loss of the new model} - \text{log loss of the old model}
$$

Below zero is good for the new model. This is the paired comparison from lesson 7.5: both models answer the same rows, so hard customers cancel out. Take the average of $d$ and a 95% range around it. Then:

- **fine:** the top of the range is below the margin. A loss as big as the margin is ruled out.
- **worse:** the whole range is above zero, and the average is above the margin.
- **undecided:** everything else. The data cannot tell.

![Three ranges against zero and the margin](../images/three-verdicts.svg)

Statisticians call the first rule a **non-inferiority test**. Overall, only "fine" opens our gate. With too little data the range is wide, its top is over the margin, and the gate stays shut.

### One example by hand

The margin is 0.010. The average of $d$ is 0.002. The new model looks a little worse. The standard error, which is the typical size of the luck in that average, is 0.003. The range is about

$$
0.002 \pm 1.96 \times 0.003 = -0.004 \text{ to } 0.008
$$

The top, 0.008, is below 0.010: **fine**.

Now take the same average with fewer customers, and a standard error of 0.006. The top is $0.002 + 0.012 = 0.014$: **undecided**. Same score, less evidence, no release.

### What does the margin cost?

A wide margin lets bad models in. A narrow one keeps good models out. How often?

Say that the new model is *truly equal* to the old one, and the standard error is 0.004. It passes if the average of $d$ comes out below

$$
0.010 - 1.96 \times 0.004 = 0.0022
$$

That is $0.0022 / 0.004 = 0.54$ standard errors above zero. A normal curve has 71% of its area below that point. So **an equally good model is refused 29% of the time.**

And a model that is truly worse by the full margin? It passes only when luck puts the average 1.96 standard errors too low, which is about 2.5% of the time.

To let the equal model through 80% of the time, the standard error must shrink. The gap between 0 and 0.010 must hold $1.96 + 0.84 = 2.80$ standard errors, so the standard error must be at most $0.010 / 2.80 = 0.0036$. You get there with more customers, or with a wider margin.

So the margin is a business decision, made **before** you see the score. Our 0.01 on the log loss is a choice for a lesson, not a standard. To choose your own, make an old model worse on purpose, by adding noise to its answers, and look at its lists. At which loss would the account team complain? The margin goes below that point.

One more danger. If every release may lose 0.01, ten releases may lose 0.10, each with a green light. So keep one old model as a fixed reference, and compare with it a few times a year.

## 3. Rows are not customers

A row in our data is one customer on one Monday. The validation weeks hold five Mondays, so a loyal customer appears up to five times, with nearly the same features and an overlapping label.

How much does it matter? Take the extreme case: every customer has 5 rows, and the five differences are identical. We count $n$ rows, but we have only $n/5$ independent facts. The standard error depends on the square root of that number, so the true one is

$$
\sqrt{5} = 2.24
$$

times larger than the one we would compute from rows.

The repair is to draw customers, not rows. The **bootstrap** makes many new versions of the data by drawing with replacement (lesson 2.14, Confidence intervals and the bootstrap). We draw a customer and take all of their rows along:

```python
def customer_range(diff, customers, rounds=ROUNDS, seed=0):
    diff = np.asarray(diff, dtype=float)
    codes, names = pd.factorize(np.asarray(customers))
    total = np.bincount(codes, weights=diff)       # sum of differences per customer
    count = np.bincount(codes)                     # rows per customer
    rng = np.random.default_rng(seed)
    means = np.empty(rounds)
    for i in range(rounds):
        pick = rng.integers(0, len(names), len(names))
        means[i] = total[pick].sum() / count[pick].sum()
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)
```

The two `bincount` lines boil each customer down to a sum and a row count, so one round is a few quick additions. We divide by the *drawn* row count, because a round that draws busy customers has more rows.

This range covers luck in **which customers** we looked at. It does not cover luck in **which weeks**. All five Mondays lie in one spring. If the shop behaves differently in autumn, no resampling will say so.

## 4. Slices

A **slice** is a group of rows that you score on its own: customers outside the UK, new customers, large ones. The table at the top is the reason.

Take groups for which a loss would matter to somebody, and groups where the data is thin or different. In our shop, `is_uk` is a natural first one. Write the list down before you look at the scores.

The strict rule from section 2 does not work for slices. A small slice has a wide range, so it is often "undecided", and the gate would hardly ever open. So we treat slices differently:

| | fine | undecided | worse |
|---|---|---|---|
| Overall | pass | **block** | **block** |
| A slice | pass | pass, but shown | **block** |

This compromise has a price. A small group can get worse while the gate only says "undecided". A person should read that, and watch the group after release.

**More slices, more false alarms.** Suppose nothing changed, and each slice has a 2.5% chance to look clearly worse by luck. With 10 independent slices:

$$
1 - 0.975^{10} = 0.22
$$

So more than one release in five would be flagged for nothing. That is why a slice needs two things before it blocks: a range above zero, **and** an average loss above its margin. It is also why ten well-chosen slices beat a hundred.

If a slice matters and is too small, collect more weeks before you decide, or join it with a similar group. Do not widen the margin until it passes.

## 5. Behaviour: what must be true of any good model

A score says little about *what the model does*. So we also test behaviour, with small questions that have a clear answer. The idea was worked out for language models in a paper called [CheckList](https://aclanthology.org/2020.acl-main.442/), and it fits any model. Three kinds are useful.

### Known cases

Two invented customers. One ordered 2 days ago and has 12 orders in 90 days. The other placed a single small order 85 days ago. The model must give them a clearly higher chance, in our code by at least 0.10. That number is our choice too. Check it against your current model before it may block a release.

We compare two customers and do not demand "the loyal one gets above 0.9". A fixed level would break each time the shop has a quiet season.

### Directions that must hold

If a customer stays silent for two weeks longer and nothing else changes, their chance should not go up.

This test has a trap, because the features belong together. Take a customer with an order 20 days ago and `orders_30d = 1`. Add 14 days: now it is 34 days since the last order, *and* there is one order in the last 30 days. Such a customer cannot exist, and an answer to an impossible question means nothing.

So we only take customers for whom the change is possible: no order in the last 30 days, and still inside the 90-day window afterwards.

```python
able = rows[(rows["orders_30d"] == 0) & (since >= 30) & (since + days < 90)]
later = able.copy()
later["days_since_order"] = later["days_since_order"] + days
move = float(np.mean(predict(model, later) - predict(model, able)))
```

We test the *average* move, and allow 0.01 in the wrong direction. A tree model makes small steps up and down, so single customers can move the wrong way by a hair. If a direction must hold for everyone, build it into the training with [`monotonic_cst`](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html).

**Be careful with such rules.** "More silence means a lower chance" sounds like a law of nature. It is an assumption about this shop. A wholesaler who orders every 60 days has a *higher* chance of ordering in the next 30 days on day 55 than on day 20. "More orders should raise the chance" is an assumption too: a customer who just bought for the whole season may need nothing. Before you turn a belief into a gate, check it in the training data.

### Changes that must not matter

Some changes must leave the answer exactly the same:

- the order of the rows
- the customer number, which is not a feature
- whether a customer is scored alone or in a batch with others

These sound too silly to test. But a feature like "spend divided by the average spend of this batch" breaks the third one, and gives nonsense when one customer is scored at a time.

### Speed and shape

Finally: one finite number between 0 and 1 for each row, inside a time limit. We take the best of three timings, because another program can slow one of them down.

## 6. The model that is too good

Now the third problem. The gate believes the rows.

Imagine that somebody rewrites the feature code and makes one mistake: `orders_30d` counts the 30 days **after** the Monday, not before. Those are exactly the days of the label. A customer who buys in them has `orders_30d` above zero and a label of 1. Everyone else has 0 and 0. The feature *is* the answer.

A model trained on such rows can learn one rule: "above zero means yes". If the validation rows come from the same broken code, that rule is always right, and the loss is close to zero in every slice.

This is a **leak**: information from the future inside the features. On a live Monday the next 30 days have not happened yet, so the feature is zero for everybody, and such a model says "no" to everyone, with great confidence.

**The score looks perfect, because it is computed from the poisoned rows.** More rows or a stricter margin do not help. The slices and the range use the same rows.

What does help is a test of the *data path*. The features for a Monday may only use lines from before that Monday. So delete all later lines, build the features again, and compare. If anything changed, the code looked into the future:

```python
def sees_the_future(make_snapshot, orders, as_of):
    as_of = pd.Timestamp(as_of)
    full = make_snapshot(orders, as_of)
    cut = make_snapshot(orders[orders["time"] < as_of], as_of)
    keys = ["customer"] + FEATURES
    full = full[keys].sort_values("customer").reset_index(drop=True)
    cut = cut[keys].sort_values("customer").reset_index(drop=True)
    return not full.equals(cut)
```

It needs no model and no label. It has one blind spot. If a value was *changed* later, such as a corrected price stored under the old date, the cut does not remove it. For that you need the time at which the value became known, as in [lesson 10.13](13-point-in-time-join.md).

Two more signs help:

- **Suspicion.** Treat a very large gain as a fault until someone has explained it.
- **Impossible rows.** With this leak, some customers have more orders in 30 days than in 90. A rule like "`orders_30d` is at most `orders_90d`" belongs in the checks of [lesson 10.6](../beginner/06-data-checks.md).

## 7. Put the gate together

```python
def gate(old_model, new_model, rows, slices=("is_uk",), seed=0):
    reasons = check_output(new_model, rows)
    if reasons:                                    # nothing else can be measured
        return {"passed": False, "reasons": reasons, "scores": {}}
    reasons += check_known(new_model)
    reasons += check_direction(new_model, rows)
    reasons += check_invariance(new_model, rows, seed)
    ...
    return {"passed": not reasons, "reasons": reasons, "scores": scores}
```

The missing middle does the comparison from sections 2 to 4, overall and per slice. Three decisions in it are worth a look:

- **It only decides.** Putting a model live is the job of the registry in the next lesson.
- **The very first model has no predecessor.** Then `old_model` is `None`, and the new model is compared with the recency baseline, stored in `rows["baseline"]`. Here "not worse" is not enough. A model costs work every week, so it must *beat* the simple rule: the top of the range must be below zero.
- **It reports the decision score too.** `rate_among_lowest` is the share of the 100 lowest customers who bought anyway. Those calls went to people who were not leaving, so lower is better. It is noisy with 100 customers per Monday, so we show it and do not gate on it.

**Which rows does the gate get?** Closed rows that *neither* model has seen. And if you use the same rows for release after release, you slowly pick models that suit those rows, as with the many settings in [lesson 10.4](../beginner/04-tracking-experiments.md). In a running system, new labels close each week, and the gate can use the newest ones, as in [lesson 10.27](27-when-to-retrain.md).

## 8. The experiment: which test catches which fault?

A gate that has never refused anything is untested. So we feed it one good model and four bad ones. The old model is logistic regression, and all of them are scored on the validation weeks. We leave the test weeks alone, because here we study the gate and not the model. The bad ones are trained on (1) shuffled labels, (2) the leak from section 6, (3) spend in pence, although they are served pounds, and (4) only the last two weeks.

> Run it yourself: `python code/gate_lab.py`

Before you run it, write down which check you expect to catch each bad model. Then read the results:

- **The good model passes.** The new recipe does no harm that you would care about. If it is blocked as "undecided", look at the width of the range: the data may be too small for this margin. If it is "worse", then boosting does not beat a simpler model here. Keep logistic regression.
- **Bad 1** has learned nothing but the average. Expect the known case to complain as well as the score.
- **Bad 2 is scored twice.** First on rows built by its own broken code. If it passes there, you have seen the failure this lesson warns about. Then on honest rows, where it should collapse. The last lines show what `sees_the_future` says about both feature functions.
- **Bad 3 may pass, or nearly.** It saw spend values 100 times too large, so every real customer looks poor to it. If the other features carry most of the information, the loss hardly moves. A pass here means that the *score* cannot see the fault. A comparison of ranges can, because spend in training was 100 times higher. We store those ranges with the model in the next lesson.
- **Bad 4** has seen little data. If it is blocked, look at which check did it. If it passes, you may not need a year of history.

## 9. Look after the gate itself

A gate is a measuring instrument. After a year it may measure the wrong thing, and nobody will notice, because it still says yes and no.

### Do gains on paper reach the shop?

We gate on the log loss. The shop wants customers who come back. We *hope* that one leads to the other. Check it: each time a new model gets a live test against the old one (lesson 4.28, Designing an A/B test), write down two numbers, the gain offline and the gain live.

**By hand.** Five releases, with example numbers, sorted by the offline gain:

| Release | Offline gain (log loss) | Live gain (points) | Live rank | Rank difference |
|---|---|---|---|---|
| A | 0.002 | 0.3 | 2 | 1 |
| B | 0.004 | 0.1 | 1 | 1 |
| C | 0.005 | 0.6 | 4 | 1 |
| D | 0.008 | 0.4 | 3 | 1 |
| E | 0.010 | 0.9 | 5 | 0 |

The **rank correlation** squares the differences, which add up to 4 here, and compares them with the number of releases $n$:

$$
1 - \frac{6 \times 4}{n(n^2 - 1)} = 1 - \frac{24}{120} = 0.8
$$

1 means the same order, 0 means no relation. Is 0.8 proof? Five releases can be ordered in 120 ways, and 8 of them give 0.8 or more. Luck alone does this 7% of the time. So keep the list for years, and do not judge after three releases.

Expect surprises. A [paper from 2019](https://doi.org/10.1145/3292500.3330744) looked at about 150 models of a travel site. We could not open the paper itself. A [detailed summary of it](https://blog.acolyer.org/2019/10/07/150-successful-machine-learning-models/) reports that a better model did not always bring more business value. Common reasons:

- **The decision did not change.** If the new model calls 97 of the same 100 customers, a better loss cannot do much.
- **There is nothing left to win.** The customers who can be brought back are already called.
- **The score is not the goal.** It rewards good chances for everyone, and the shop uses only the 100 lowest.

One caution: you only test live what already won offline. That cuts off the bad half of the picture, and makes the relation look weaker than it is.

If the relation stays near zero over many releases, do not tune the margin. Change the score.

### Changing the test rows

New kinds of customers arrive, so the rows must change from time to time. Look at what happens to the numbers. The live model has a loss of 0.50 on 900 rows. You add 100 harder rows, where its loss is 0.80:

$$
\frac{900 \times 0.50 + 100 \times 0.80}{1000} = 0.53
$$

The model did not change, and its score got worse. Next week a new model scores 0.52 on the new rows. Next to the old 0.50 it looks worse than the live model. Next to 0.53 it is better.

- **Give each set of rows a version**, for example its data key from lesson [10.5](../beginner/05-data-versions.md), and write it beside every score. Never compare scores across versions.
- **After a change, score the live model and your fixed reference again.** Start a new line in the chart there.
- **Add rows, and do not remove the hard ones.** If a label is wrong, repair it by the rules of lesson [10.15](15-labels.md), and call that a new version too.
- **Name one owner**, and count how often the rows were used. A set that has judged 40 candidates has helped to choose them.

## 10. Where it breaks

- **People widen the margin when a model fails.** Keep the margins in the code, so that a change shows up in a pull request with a name on it.
- **People try again.** A team can train with new seeds until one passes. That is picking a lucky winner. One recipe, one try.
- **It looks at the past.** If the world has just changed, both models may be bad, and "not worse" says little. Lessons 10.23 to 10.26 are about noticing that.
- **It measures predictions, not effect.** Whether a call brings a customer back needs an experiment, as in lesson 4.28 (Designing an A/B test).
- **It is offline.** The live system adds missing values, other versions and time pressure. That is why shadow and canary follow in lessons [10.21](21-shadow.md) and [10.22](22-canary.md).

## Exercises

**1. Three verdicts.** The margin is 0.010. Decide for each: (a) average 0.004, range 0.001 to 0.007. (b) average 0.001, range −0.012 to 0.014. (c) average 0.015, range 0.006 to 0.024.

<details>
<summary>Answer</summary>

(a) Fine. The model is clearly a little worse, since the range is above zero, but a loss of 0.010 is ruled out. (b) Undecided: the top is above the margin, and the range contains zero. (c) Worse: the whole range is above zero, and the average is above the margin.
</details>

**2. Plan the data.** Your standard error is 0.006 with 1,000 customers. The margin is 0.010, and an equal model should pass 80% of the time. About how many customers do you need?

<details>
<summary>Answer</summary>

The standard error must be $0.010/2.80 = 0.0036$. It must shrink by $0.006/0.00357 = 1.68$, and it shrinks with the square root, so you need $1.68^2 = 2.8$ times as many customers: about 2,800.
</details>

**3. An impossible customer.** You write a direction test: "add one order to `orders_90d`, and the chance must not fall". Which other features must change too?

<details>
<summary>Answer</summary>

One more order brings money and items, so `spend_90d` must rise, and `items_per_order` may change. The order also has a date. If it lies in the last 30 days, `orders_30d` rises, and `days_since_order` may fall. The safest way is not to edit features at all. Add an invoice to the *orders*, and let `snapshot` build the features.
</details>

**4. Write one.** Add a check that blocks a gain which is too good. Which limit do you choose, and what should happen when it fires?

<details>
<summary>Answer</summary>

For example: `if overall["new"] < 0.5 * overall["old"]: reasons.append("gain too large: look for a leak")`. The limit is a judgement: go well beyond your past honest improvements. When it fires, a person checks the feature code and runs `sees_the_future`. If the gain is real, they write down why and approve this one model.

A weak leak gives a modest gain and slips under this limit. `sees_the_future` still finds it, because it compares features and not scores.
</details>

## Check yourself

<details>
<summary>Why does "undecided" block the overall score but not a slice?</summary>

Overall we have the most data, so we can demand proof. A small slice can almost never prove anything, so the same demand would block every model. The price is that a real loss in a small group may only show up as "undecided".
</details>

<details>
<summary>A new model removes 95% of the loss, in every slice, with a narrow range. What do you do?</summary>

Look for a leak. Rebuild the features with all later data deleted. A score on poisoned rows cannot reveal the poison.
</details>

## Summary

- An average can rise while a group gets much worse. Score the groups that matter.
- Choose a margin first. Then ask the new model to rule out a loss of that size. Too little data is a no.
- Draw customers, not rows, for the range.
- Behaviour tests ask what the model does: known cases, directions, and changes that must not matter. Directions are assumptions, so check them.
- A leak passes every score check. Test the data path by deleting the future.

**Next: [10.17 The Registry](17-the-registry.md).** The model passed. Now we need a place to keep it, a way to say "this one is live", and a way back.

## Further reading

- Ribeiro et al., [*Beyond Accuracy: Behavioral Testing of NLP Models with CheckList*](https://aclanthology.org/2020.acl-main.442/) (2020). Behaviour tests, worked out for language.
- Breck et al., [*The ML Test Score*](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) (2017). A list of tests for the whole system around a model.
- scikit-learn, [HistGradientBoostingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingClassifier.html), for `monotonic_cst`. Pages checked on 23 December 2026.
