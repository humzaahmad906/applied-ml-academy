# 4.35 Who Should Get It?

A shop wants to send vouchers. It has a good model of who is likely to buy, so it sends the vouchers to the people at the top of that list. Sales in that group are high.

But those people were going to buy anyway. The shop paid for vouchers and got almost nothing back. The model answered "who will buy?" when the question was "**who will buy because of the voucher?**"

This second question is about **uplift**: the change in the outcome that the treatment causes, for a given kind of person. In this lesson we estimate it, check it, and turn it into a decision.

By the end you will be able to:

- explain why the likeliest buyers can be the worst people to treat
- build a T-learner, which predicts an effect from two ordinary models
- check predicted effects without ever seeing one person's true effect
- estimate what a targeting rule is worth, from a randomised test you already have

**You need:** [4.10](../beginner/10-gradient-boosting.md) (boosting), [4.27](../intermediate/27-predicting-is-not-changing.md) (two possible outcomes) and [4.29](../intermediate/29-reading-an-ab-test.md) (ranges for a difference). **Time:** about 2 hours with the lab.

The code is in [`code/uplift_lab.py`](../code/uplift_lab.py). It has not been run yet, so this lesson reports no results from it.

## 1. The problem, with numbers

Here is an invented shop with 300 customers, 100 of each kind. A sale is worth \$20 to the shop. A voucher costs \$1 to send, whether or not the person buys.

| Group | Buys without a voucher | Buys with a voucher | Effect |
|---|---|---|---|
| New | 0.20 | 0.30 | +0.10 |
| Loyal | 0.80 | 0.80 | 0.00 |
| Easily annoyed | 0.15 | 0.10 | -0.05 |

The gain from sending one voucher is the effect times the value of a sale, minus the cost:

- New: $0.10 \times 20 - 1 = +\$1$
- Loyal: $0.00 \times 20 - 1 = -\$1$
- Easily annoyed: $-0.05 \times 20 - 1 = -\$2$

Now compare four plans:

| Plan | Sum | Gain against sending nothing |
|---|---|---|
| Everyone | $100 \times 1 - 100 \times 1 - 100 \times 2$ | -\$200 |
| The 100 likeliest buyers (loyal) | $100 \times (-1)$ | -\$100 |
| The 100 with the largest effect (new) | $100 \times 1$ | +\$100 |
| Nobody | | \$0 |

Now the ordinary A/B test. The average effect is $(0.10 + 0 - 0.05)/3 = 0.0167$. That is worth $0.0167 \times 20 = \$0.33$ per person, and a voucher costs \$1. So the test says "do not send vouchers", and as an answer about *everyone* that is right. Yet there is a plan that makes money. The average hid it.

The response model does worse than doing nothing, although it is not a bad model. It puts loyal customers first, exactly as asked.

![Chance of buying with a voucher against chance without one](../images/likely-or-persuadable.svg)

## 2. What we can and cannot learn

Use the notation of lesson 4.27. $Y(1)$ is what a person does with the voucher, and $Y(0)$ what the same person does without it. We see only one of them. So $Y(1) - Y(0)$ is never in the data, and there is no label to train on.

We can still ask a smaller question: what is the **average** effect among people who look like $x$?

$$
\tau(x) = E[\,Y(1) - Y(0) \mid X = x\,]
$$

This is called the **conditional average treatment effect**, or CATE. ("Conditional" means "for people with these features".) In a randomised test, a coin chose who got the voucher. So among people with the same $x$, those with and without a voucher differ only by luck, and

$$
\tau(x) = E[\,Y \mid X = x,\ \text{treated}\,] - E[\,Y \mid X = x,\ \text{not treated}\,]
$$

Both terms on the right are ordinary predictions. We can learn each of them from data. **The coin does the causal work, and the models only fill in the averages.** Without it, we are back in [lesson 4.33](33-causes-without-an-experiment.md).

The features in $x$ must be known *before* the voucher was sent. "Opened the voucher e-mail" is not allowed: only treated people can do it.

### A limit that better models do not remove

People are often sorted into four types: those who buy only with a voucher, those who always buy, those who never buy, and those whom the voucher drives away. But we cannot say which type a given person is.

Take the new customers: 20 in 100 buy without a voucher, 30 in 100 with one. Two stories fit:

- The voucher wins 10 people and loses none.
- The voucher wins 30 people and loses all 20 who would have bought.

Both give 0.20 and 0.30, so no test of this kind can tell them apart. We learn the net effect for a group. So say "people like this gain 10 points on average", never "this person is persuadable".

## 3. Two ways to predict an effect

### One model: the S-learner

Train a **s**ingle model on everybody, with the treatment as one more column. To predict an effect, ask it twice, once with the column set to 1 and once set to 0, and subtract:

```python
model.fit(np.column_stack([X, treated]), y)
effect = (model.predict(np.column_stack([X_new, np.ones(n)]))
          - model.predict(np.column_stack([X_new, np.zeros(n)])))
```

It uses all rows for one model, which is good when data is short. Its weakness is that the treatment column is often a weak one. In our shop, going from new to loyal moves the chance of buying by 60 points, while the voucher moves it by 10 at most. Trees split on what lowers the error most, so small trees may hardly touch the treatment column. A model that never splits on it predicts an effect of exactly zero for everyone.

### Two models: the T-learner

Train **t**wo models, one on the treated rows and one on the untreated rows, and subtract. Now the treatment cannot be ignored:

```python
def t_learner(X, treated, y, X_new):
    X, treated, y = np.asarray(X), np.asarray(treated), np.asarray(y)
    with_it = new_model().fit(X[treated == 1], y[treated == 1])
    without = new_model().fit(X[treated == 0], y[treated == 0])
    return with_it.predict(np.asarray(X_new)) - without.predict(np.asarray(X_new))
```

`new_model()` returns the boosting model from lesson 4.10, with small trees and at least 50 rows in each leaf. It is a regressor, even though `y` is 0 or 1. With squared error, the best prediction is the mean, and the mean of a 0/1 column is a probability. The same function then also works when `y` is money.

The T-learner has its own weakness. Each model makes mistakes, and **the mistakes do not cancel when we subtract**. Suppose the true effect is 0.10 for everyone, but only 5% of people were treated. The model for the small arm must be cruder than the other one. Where it smooths over a bump that the other model follows, the difference looks like an effect that depends on $x$. It comes from the sample sizes, not from the customers.

The **X-learner** was made for that case, where one arm is much larger than the other. Its paper, in the reading list, also reports that no learner of this family is best everywhere. With a 50/50 test, start with the T-learner.

### Inside the X-learner

Say that 5% of the people got a voucher, and the true effect is 0.10 for everyone. There are three kinds of customer. The large untreated arm is learned well. The small treated arm allows only a crude model, which gives everyone the average, 0.40:

| Kind | True, without | True, with | Model without | Model with | T-learner |
|---|---|---|---|---|---|
| 1 | 0.20 | 0.30 | 0.20 | 0.40 | +0.20 |
| 2 | 0.50 | 0.60 | 0.50 | 0.40 | -0.10 |
| 3 | 0.20 | 0.30 | 0.20 | 0.40 | +0.20 |

The T-learner invents a difference between the kinds. The X-learner takes three more steps.

1. **Guess an effect for each person**, using the model of the *other* arm. For a treated person: what they did, minus what the "without" model predicts. On average this is $0.30 - 0.20$, $0.60 - 0.50$ and $0.30 - 0.20$, so 0.10 for every kind. For an untreated person: what the "with" model predicts, minus what they did. That repeats the mistakes above: 0.20, -0.10, 0.20.
2. **Fit a model to these guesses** in each arm. The treated arm is still small, but the effect is now a simple thing to learn. Here it is flat.
3. **Mix the two**, with the chance of treatment $e$ as the weight on the *untreated* arm's model: $\tau = e\,\tau_0 + (1 - e)\,\tau_1$.

With $e = 0.05$, kind 1 gets $0.05 \times 0.20 + 0.95 \times 0.10 = 0.105$, and kind 2 gets $0.05 \times (-0.10) + 0.95 \times 0.10 = 0.09$. Nearly right, from the same crude model.

```python
def x_learner(X, treated, y, X_new, treat_prob):
    X, treated, y, X_new = np.asarray(X), np.asarray(treated), np.asarray(y), np.asarray(X_new)
    t, c = treated == 1, treated == 0
    with_it, without = new_model().fit(X[t], y[t]), new_model().fit(X[c], y[c])
    effect_t = new_model().fit(X[t], y[t] - without.predict(X[t]))
    effect_c = new_model().fit(X[c], with_it.predict(X[c]) - y[c])
    return treat_prob * effect_c.predict(X_new) + (1 - treat_prob) * effect_t.predict(X_new)
```

**When it does not help.** The gain comes from an effect that is simpler than the outcome. If the effect itself has a complicated shape, the small arm cannot learn it this way either. To try it, set `TREAT_PROB = 0.05` in the script, use `x_learner` in `experiment` (it needs `TREAT_PROB` as its last argument), and compare the policies as in section 6. EconML has it as [`XLearner`](https://www.pywhy.org/EconML/_autosummary/econml.metalearners.XLearner.html).

## 4. Why effects are harder than predictions

How many people do we need to see the effect in *one* group? Take new customers, with rates 0.20 and 0.30, and $n$ people per arm. As in lesson 4.29, the variances of the two arms add up:

$$
\text{SE} = \sqrt{\frac{0.20 \times 0.80 + 0.30 \times 0.70}{n}} = \sqrt{\frac{0.37}{n}}
$$

We want a 95% range of plus or minus 5 points, so that an estimate of 10 points just clears the break-even of 5. Set $1.96 \times \text{SE} = 0.05$:

$$
n = \frac{0.37 \times 1.96^2}{0.05^2} = \frac{0.37 \times 3.842}{0.0025} \approx 569
$$

So 569 people per arm **for this one group**. With ten groups of this kind you need about ten times as many.

There is a second problem. We rank the groups and pick the top, and that favours groups that were lucky. Suppose five groups all have a true effect of zero, and each estimate has a standard error of 0.03. The largest of five independent normal draws lies on average 1.16 standard errors above the mean. So the best-looking group will show about $1.16 \times 0.03 = 0.035$, and its true effect is zero. This is the "segment that won" from [lesson 4.30](../intermediate/30-ab-test-traps.md).

The cure is the same as always: choose on one half of the data, and measure on the other half.

**Why the learning half always looks good.** Imagine labels that are pure noise, and two models flexible enough to remember some of their own rows. The treated model gives a high prediction near treated people who happened to buy. The other model gives a low prediction near untreated people who happened not to buy. So the top of the ranking fills up with *treated buyers* and *untreated non-buyers*. Measured there, on the same rows, the effect looks large. Nothing real was found.

## 5. Checking a ranking

With no true effect per person, accuracy and RMSE cannot be used. But we can measure the average effect of any *group*, because each group contains treated and untreated people.

### Buckets

Sort the judging half by predicted effect and cut it into five equal parts. In each part, measure treated minus untreated with `diff_in_rates` from lesson 4.29. Two things to look for:

- **Order.** Does the measured effect fall from the first bucket to the last?
- **Size.** Is it close to the predicted effect? The rule in section 6 uses the size, so a right order is not enough.

### The Qini curve

Buckets depend on where you cut. The **Qini curve** walks down the ranking one person at a time and counts extra sales so far. After $k$ people, let $n_T$ and $n_C$ be the treated and untreated people seen, and $s_T$ and $s_C$ their sales:

$$
Q(k) = s_T - s_C \cdot \frac{n_T}{n_C}
$$

The fraction scales the untreated group to the size of the treated group.

**By hand.** Eight people, sorted by predicted effect, highest first:

| Rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Voucher | yes | no | yes | no | yes | no | yes | no |
| Bought | 1 | 0 | 1 | 0 | 0 | 1 | 0 | 1 |

After every second person the two arms have the same size, so the fraction is 1:

- after 2: $1 - 0 = 1$
- after 4: $2 - 0 = 2$
- after 6: $2 - 1 = 1$
- after 8: $2 - 2 = 0$

Over all eight, the voucher did nothing: two sales in each arm. But the first half gained 2 and the second half lost 2. The average hides that, and the curve shows it. (With eight people it could be pure luck. This shows the sum, not evidence.)

A random ranking would follow, on average, the straight line from 0 to the end point. The area between the curve and that line is one number for the ranking. Here the line is flat at 0. Using only these five points, each step is a quarter of the people, and the area is $0.25 \times (1 + 2 + 1) = 1$.

Programs may scale this area differently, so compare two areas only if the same function made them, on the same people. And an area is not money.

## 6. What is a rule worth?

A **policy** is a rule that says, for each person, treat or do not treat. An old 50/50 test can tell us its value *before* we use it. For about half of the people in the test, the coin happened to do what our policy would have done. We throw away the others, and count each match twice to make up for them.

Let $W$ be what the coin chose and $\pi(x)$ what the policy wants. Let $c$ be the cost of treating. The estimate is

$$
\hat V = \frac{1}{n}\sum_i \left[ \frac{\mathbf{1}\{W_i = \pi(x_i)\}\; Y_i}{P(W_i = \pi(x_i))} - c\,\pi(x_i) \right]
$$

**Why is it right on average?** Take a person whom the policy wants to treat, and let the chance of treatment be $e$. The first term is $Y(1)/e$ with chance $e$, and 0 otherwise. Its average is $e \times Y(1)/e = Y(1)$, which is what this person would do under the policy. The same works for a person the policy leaves alone, with $1 - e$. It is the weighting of lesson 4.33, but here we *know* the chance, because we set the coin.

**By hand.** Four people from a 50/50 test, a sale worth \$20, a voucher costing \$1. The policy treats A and B.

| Person | Policy | Coin | Money from sales | Term |
|---|---|---|---|---|
| A | treat | treated | 20 | $20/0.5 - 1 = 39$ |
| B | treat | not | 0 | $0 - 1 = -1$ |
| C | leave | not | 20 | $20/0.5 = 40$ |
| D | leave | treated | 20 | $0$ |

The value is $(39 - 1 + 40 + 0)/4 = 78/4 = 19.5$ dollars per person. The cost counts for B too: under the policy, B *would* get a voucher.

Now "treat everyone" on the same four: A gives 39, B and C give -1, D gives 39. That is $76/4 = 19$. And "treat nobody": only B and C match, giving 0 and 40, so $40/4 = 10$.

In code:

```python
def policy_scores(y, treated, treat_prob, policy, cost):
    y, treated, policy = np.asarray(y, float), np.asarray(treated), np.asarray(policy).astype(int)
    chance = np.where(policy == 1, treat_prob, 1 - treat_prob)
    return (treated == policy) * y / chance - cost * policy
```

`policy_value` is the mean of these scores. We keep one score per person for a good reason: to compare two policies, subtract their scores person by person and put a range on the mean difference. Where the policies agree, the difference is exactly zero and adds no noise. This is the paired comparison of [lesson 4.8](../beginner/08-cross-validation.md).

### The rule itself

Treating pays when the effect times the value of a sale is above the cost:

$$
\tau(x) \times \text{value} > \text{cost}
\qquad\Rightarrow\qquad
\tau(x) > \frac{1}{20} = 0.05
$$

If the outcome is already money, compare the predicted effect directly with the cost. With a budget for 1,000 vouchers, send them to the 1,000 largest gains, and stop earlier if the gain falls below zero.

## 7. The experiment

The lab makes a randomised voucher test with 40,000 people and the three groups of section 1. The models do not see the group. They see the number of orders, whether the person has switched off marketing mail, the months since joining, and a column of pure noise. We made the data, so we know the true gain of every policy.

One half is for learning, the other for judging. Five policies compete: nobody (the baseline), everybody (needs no model), the top third by response, the top third by uplift, and everyone whose predicted uplift is above the cost. The two "top third" policies send the same number of vouchers, so their difference is due to the ranking alone.

Then the lab does it all again in a **second world, where the effect is 0.10 for everybody**. There, each voucher gains $0.10 \times 20 - 1 = \$1$, whoever gets it. No ranking can help. The right plan is to send one to everyone.

> Run it yourself: `python code/uplift_lab.py`

Read it in this order.

**1. The two bucket tables.** If the effects fall more steeply on the learning half than on the judging half, the gap is what the models memorised. Only the judging half counts.

**2. The policies in the first world.** Look at the range of the gain against nobody.

- *Fully above zero:* the test supports this policy.
- *Contains zero:* you do not know yet. More data, or no vouchers.
- *Fully below zero:* it loses money, even if sales in the treated group look great.

The last column holds the true gain, which you never have in real life. Does the range contain it?

**3. Uplift against response.** If the range of the difference contains zero, the ranking by effect has not earned its extra work.

**4. The second world.** The T-learner will still give different numbers to different people, because it always does. Compare "uplift above cost" with "everybody". Every person whom the uplift rule leaves out costs \$1 here: the price of a model where none was needed.

**A model of effects always returns a ranking, even when there is nothing to rank.** You find out only by judging it on fresh randomised data.

## 8. The tools people use

**EconML** (MIT licence, with parts from scikit-learn under BSD) has the learners of this lesson and several others. Its `TLearner` takes any scikit-learn regressor:

```python
from econml.metalearners import TLearner

est = TLearner(models=new_model())
est.fit(bought, treated, X=X)          # outcome first, then treatment
effect = est.effect(X_new)
```

With the same base model, the two should agree up to rounding.

> Run it yourself: `python code/uplift_lab.py --econml`

The script gives the largest difference. If it is not close to zero, look at the order of the arguments first.

The next step is `CausalForestDML` in `econml.dml`. A **causal forest** picks its splits by looking for differences in the *effect*, not in the outcome, and comes with ranges for its estimates. Set `discrete_treatment=True` for a yes-or-no treatment. Use it when you need a range per kind of person. It is harder to explain than two boosting models.

Whichever you use, judge it with sections 5 and 6. (EconML pages checked on 23 December 2026, when the newest release was 0.17.1.)

## 9. Where it breaks

**Small groups.** The ranges in a bucket table are wide, and the ranking under them is noisy. Then compare only one or two groups that you named before the test.

**Data that was not randomised.** If the sales team chose who got the voucher, the two models learn the team's choices as well as the effect. Nothing in the output warns you. Keep choosing by coin for a small random share of customers, so that you can always learn and judge again.

**Costs that depend on the outcome.** Our voucher cost \$1 to *send*. Many discounts cost money only when they are *used*, and then people who would have bought anyway are the expensive ones. Exercise 2 works this out.

**The wrong finish line.** A voucher may only move a purchase from next month to this month. Choose a window long enough to see the dip afterwards. People also get used to vouchers, so test again from time to time.

**Fairness.** A column may stand in for age or home area. Look at who gets the offer, not only at the gain.

## Exercises

**1. Another value.** In the shop of section 1, a sale is now worth \$8. Who should get a voucher? (Answer: nobody. The break-even effect is $1/8 = 0.125$, and the largest effect is 0.10. New customers would give $0.8 - 1 = -\$0.20$ each.)

**2. A discount paid only by buyers.** The voucher is free to send, but takes \$5 off the sale. Work out the gain per person for each group. (Answer: the gain is effect × 20 minus 5 × the chance of buying with a voucher. New: $2 - 1.50 = +\$0.50$. Loyal: $0 - 4 = -\$4$. Easily annoyed: $-1 - 0.50 = -\$1.50$. Loyal customers are now the worst choice by far.)

**3. A policy by hand.** Use the four people of section 6. What is the value of the policy that treats only D? (Answer: A was treated but should not be: 0. B matches: 0. C matches: 40. D matches: $40 - 1 = 39$. The mean is $79/4 = 19.75$.)

**4. An uneven coin.** In a test, 20% of people were treated. A policy treats everyone. What weight does each matching person get, and what does that do to the range? (Answer: $1/0.2 = 5$. Only one person in five counts, each five times, so the range is much wider than in a 50/50 test. To judge "treat" rules well, treat enough people in the test.)

**5. Harder.** Write an S-learner with the same base model and add it to the policies in the lab. Then lower the number of people to 4,000. Which should suffer more, and why? (Hint: each T-learner model sees half of the rows, while the S-learner's trees may skip the treatment column. Judge both by the paired difference in policy scores.)

## Check yourself

<details>
<summary>A model predicts very well who will buy. Why is it a poor guide for vouchers?</summary>

It ranks people by the outcome, not by the change in the outcome. The likeliest buyers often buy anyway, so a voucher changes little.
</details>

<details>
<summary>Nobody ever sees a person's true effect. How can we still check predicted effects?</summary>

In groups. In a randomised test, each group contains treated and untreated people who differ only by luck. So we can measure the group's average effect and compare it with the prediction, on rows that the model has not seen.
</details>

## Summary

- Target the people whom the treatment **changes**, not the people with the best outcome.
- In a randomised test, an effect for people like $x$ is the difference of two ordinary predictions. The T-learner fits them separately, and the S-learner uses one model.
- Check with buckets, the Qini curve and, above all, `policy_value`, on rows that were not used for learning.
- Treat when the effect times the value is above the cost. Always compare with "nobody" and "everybody".
- A model of effects always gives a ranking. Sometimes there is nothing to rank.

**Next: [4.36 Bayesian Models: Keeping the Whole Belief](36-bayesian-models.md).** Some groups in a test hold only a few people, and their rates jump around. A Bayesian model keeps the whole belief, and lets small groups borrow from large ones.

## Further reading

- Künzel, Sekhon, Bickel and Yu, [Meta-learners for Estimating Heterogeneous Treatment Effects using Machine Learning](https://arxiv.org/abs/1706.03461). S-, T- and X-learners compared.
- Wager and Athey, [Estimation and Inference of Heterogeneous Treatment Effects using Random Forests](https://arxiv.org/abs/1510.04342). The causal forest and its ranges.
- Surry and Radcliffe, [Quality Measures for Uplift Models](https://www.stochasticsolutions.com/pdf/kdd2011late.pdf). Where the Qini measure comes from and what it means.
- [EconML](https://github.com/py-why/EconML), and its [`TLearner` page](https://www.pywhy.org/EconML/_autosummary/econml.metalearners.TLearner.html).
