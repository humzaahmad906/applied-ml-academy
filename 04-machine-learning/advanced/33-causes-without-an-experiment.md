# 4.33 Causes Without an Experiment

A hospital looks at its records. Of 100 patients who got a new drug, 33 died. Of 100 who did not get it, 18 died. Should it stop using the drug?

Doctors gave it mostly to the sickest patients, who die more often with or without it.

A randomised test would settle this. A coin does not care who is sick (lesson 4.27). But often there was no coin, or flipping one would be wrong. This lesson shows what records can still tell you, and exactly what you have to believe for the answer to be right.

By the end you will be able to:

- draw your assumptions as a small graph, and read from it which columns to adjust for
- remove a known difference between two groups in two ways, by hand and in code
- check balance and overlap
- say how strong a hidden cause would have to be to overturn your result

**You need:** [lesson 4.27](../intermediate/27-predicting-is-not-changing.md) (two possible outcomes, selection bias), [lesson 4.4](../beginner/04-linear-regression.md) and [lesson 4.5](../beginner/05-logistic-regression.md). **Time:** about 2 hours with the lab.

The code is in [`code/adjustment_lab.py`](../code/adjustment_lab.py). It makes its own data.

## 1. The raw comparison is wrong

Here are the same 200 patients (made up for this lesson), split by how sick they were on arrival.

| | With the drug | Without the drug |
|---|---|---|
| Severe | 32 of 80 died (40%) | 10 of 20 died (50%) |
| Mild | 1 of 20 died (5%) | 8 of 80 died (10%) |
| **Everyone** | **33 of 100 (33%)** | **18 of 100 (18%)** |

Among severe patients, the drug group did better by 10 points. Among mild patients, by 5. Yet in the bottom row the drug looks 15 points *worse*.

The bottom row compares two different mixtures. The drug group is 80% severe, the other group 20%. This is Simpson's paradox from [lesson 4.30](../intermediate/30-ab-test-traps.md). In records, **somebody or something chose the treatment**, and the reason for the choice is often linked to the outcome. A thing that affects both, like severity, is called a **confounder**.

## 2. Fix 1: compare like with like

If severity is the problem, hold it still. Compare severe with severe, and mild with mild. Then combine the two. We ask: *what if all 200 patients got the drug, against none of them?* Among the 200 there are 100 severe and 100 mild, so each group gets half:

$$
0.5 \times (-10) + 0.5 \times (-5) = -7.5 \text{ points}
$$

The drug lowers deaths by 7.5 points. This is called **standardisation**. In symbols, with $Z$ for severity, $T$ for treatment and $Y$ for the outcome:

$$
\text{effect} = \sum_z P(Z = z)\,\big(E[Y \mid T = 1, Z = z] - E[Y \mid T = 0, Z = z]\big)
$$

### Why is that a causal effect?

Each person has two possible outcomes, $Y_1$ with the treatment and $Y_0$ without it, and we only see one of them (lesson 4.27). Take the severe patients who got the drug. We see their $Y_1$. We want $Y_1$ for *all* severe patients. The step from one to the other needs an assumption:

> Among patients with the same severity, who got the drug had nothing to do with how they would have done.

Then the severe patients with the drug are a fair sample of all severe patients, so

$$
E[Y \mid T = 1, Z = z] = E[Y_1 \mid Z = z]
$$

The same goes for $Y_0$. Averaging over $z$ gives the average effect. All of it rests on that one sentence, often called **no unmeasured confounding**.

### Seeing and doing

There is a short way to write this difference, from Judea Pearl. $P(Y \mid T = 1)$ is the chance among people we **saw** with the treatment. $P(Y \mid do(T = 1))$ is the chance if we **gave** it to everybody. For the hospital:

- Seeing: $P(\text{death} \mid \text{drug}) = 0.8 \times 0.40 + 0.2 \times 0.05 = 0.33$
- Doing: $P(\text{death} \mid do(\text{drug})) = 0.5 \times 0.40 + 0.5 \times 0.05 = 0.225$

The death rates are the same in both lines. Only the weights differ. Seeing uses the mix of patients who *got* the drug, $P(z \mid T = 1)$. Doing uses the mix of *all* patients, $P(z)$:

$$
P(Y \mid do(T = t)) = \sum_z P(Y \mid T = t, Z = z)\,P(Z = z)
$$

This is called the **back-door formula**. It holds only if $Z$ is the right set of columns, which is the subject of section 4. In a randomised test, seeing and doing are the same, because the coin gives both groups the same mix.

### Whose effect?

"The effect" depends on who you average over:

- **Everyone** (half severe): 7.5 points.
- **Those who got the drug** (80% severe): $0.8 \times 10 + 0.2 \times 5 = 9$ points.
- **Those who did not** (20% severe): $0.2 \times 10 + 0.8 \times 5 = 6$ points.

"Was it worth giving?" asks for the second. "Should we give it to the rest?" asks for the third.

## 3. Fix 2: weight the people

With age, income, history and city, there are more combinations than people, and most cells of the table would be empty. A second way to get 7.5 survives this. A mild patient with the drug is rare, because only 20 of 100 mild patients got it. That one person has to speak for five. A severe patient with the drug is common, 80 of 100, and speaks for only 1.25.

So give each person a weight: **one divided by the chance of getting what they got.**

| | Chance | Weight | Deaths | Weighted deaths |
|---|---|---|---|---|
| Severe, drug | 0.8 | 1.25 | 32 | 40 |
| Mild, drug | 0.2 | 5 | 1 | 5 |
| Severe, no drug | 0.2 | 5 | 10 | 50 |
| Mild, no drug | 0.8 | 1.25 | 8 | 10 |

With the drug: $(40 + 5)/200 = 0.225$. Without it: $(50 + 10)/200 = 0.300$. The difference is $-0.075$, the same 7.5 points.

Why the same? In the drug group, 80 severe patients at 1.25 count as 100, and 20 mild patients at 5 count as 100. Half severe, like the whole hospital. The other group is too. **The weights built two groups with the same mix**, which is what a coin flip would have given us on average.

This is **inverse probability weighting**. The chance of being treated, given what we know about a person, is called the **propensity score**, written $e(z) = P(T = 1 \mid Z = z)$.

### Why it works

Take people with the same $z$. A share $e(z)$ of them is treated. Count each treated person's outcome $1/e(z)$ times:

$$
E\left[\frac{T\,Y}{e(Z)} \,\Big|\, Z = z\right] = \frac{e(z)\; E[Y_1 \mid Z = z]}{e(z)} = E[Y_1 \mid Z = z]
$$

The share that shrank the group cancels with the weight that grows it back. Average over $z$ and you have the mean of $Y_1$ for everybody. The first step used the same assumption as before.

### One number is enough

Rosenbaum and Rubin proved in 1983 that people with the same propensity score have, on average, the same mix of all the columns behind it. So you do not need to match on 20 columns at once.

In practice you estimate the chance, usually with logistic regression: the label is "was treated", and the features are the confounders. The outcome plays no part. So build and check the weights before you look at any result, and you cannot adjust the model until you like the answer.

A propensity model with a very high AUC is **not** good news. It means that few treated people have a fair match among the untreated.

### Matching: find each person a partner

The score has a second use. For each treated person, find the untreated person with the closest score, and compare the two. This is **propensity score matching**. An example with made-up numbers:

| Treated: score, outcome | Closest untreated: score, outcome | Gap |
|---|---|---|
| 0.80, 12 | 0.78, 10 | 2 |
| 0.60, 9 | 0.55, 8 | 1 |
| 0.30, 7 | 0.33, 4 | 3 |

The mean gap is 2. A fourth untreated person, with score 0.10 and outcome 2, is nobody's partner and drops out. The raw gap would have been $28/3 - 24/4 = 3.33$.

- **Whose effect?** We looked for partners of the *treated*, so this is the effect on those who got it.
- **Set a largest distance.** A treated person without a close partner is left out, and your answer is then about the rest. Say how many you lost.
- **Check balance afterwards** (section 5). Equal scores promise a similar mix on average, not in each pair. King and Nielsen [argue](https://www.cambridge.org/core/journals/political-analysis/article/abs/why-propensity-scores-should-not-be-used-for-matching/94DDE7ED8E2A796B693096EB714BE68B) that matching on the score can even make balance worse, and advise matching on the columns themselves.
- **Do not use the plain bootstrap** for its range. It is [not valid in general](https://www.econometricsociety.org/publications/econometrica/2008/11/01/On-the-Failure-of-the-Bootstrap-for-Matching-Estimators) for matching.

Pairs are easy to explain and to look at. Weighting uses everybody, and we use it from here on.

## 4. Which columns?

"Adjust for everything we have" sounds safe. It is not. Some columns repair the comparison and some break it, and the data cannot tell you which. So draw how you think the world works. Each column is a box, and an arrow means "directly affects". Three small shapes cover most cases.

![Three graphs. A confounder points to both treatment and outcome. A mediator sits between them. A collider is pointed to by both.](../images/three-shapes.svg)

**Confounder: adjust for it.** Severity points at the drug and at death. So there is a second route from drug to death, up into severity and down again: a **back door**. Holding severity still closes it.

**Mediator: leave it out.** A new feature makes people use the app more, and more use makes them spend more. Usage is *how* the feature works. Compare only people with equal usage, and you throw away that part of the effect.

**Collider: leave it out.** Here both arrows point *in*. This one surprises people, so let us count.

### A collider by hand

Take 400 people. Half have a new feature, by coin flip. Half have a slow phone. The two are unrelated, so there are 100 people in each combination. A person writes to support if they have the feature (they have questions), or a slow phone (they are annoyed), or both.

Now someone studies only those who wrote in:

| | Slow phone | Good phone | Share with a slow phone |
|---|---|---|---|
| Has the feature | 100 | 100 | 50% |
| No feature | 100 | 0 | 100% |

Here the feature seems to protect against slow phones, by 50 points. That is nonsense. People without the feature needed another reason to write in, and the only one was a slow phone.

We created that link by choosing whom to look at. Nobody typed a collider into a regression. They just used "customers who answered the survey", or "users still active today". **A filter is an adjustment.**

### A working rule

For each column, ask *when was it set?*

- **Fixed before the treatment, and may affect both sides:** adjust for it.
- **Fixed before, affects only the outcome:** adding it is fine, and often makes the range narrower.
- **Fixed before, affects only who gets treated:** leave it out. It removes no bias, makes the weights more extreme, and can make the harm from a hidden cause worse.
- **Could have been changed by the treatment:** leave it out.

This is the question of the whole course again: *would I have known this at the moment of the decision?* It is a good default, not a proof: some columns from before the treatment are colliders too.

## 5. Two checks before you look at the result

### Is there overlap?

If every severe patient got the drug, no method can say how one would do without it. In weighting, this hole shows up as a chance near 0 or 1 and a weight that explodes: a chance of 0.01 means one person speaks for 100. The requirement is called **overlap**: everybody must have had a real chance of either option.

The **effective sample size** says how many equally weighted people a weighted group is worth:

$$
n_{\text{eff}} = \frac{\left(\sum w\right)^2}{\sum w^2}
$$

For the drug group: the weights add up to $80 \times 1.25 + 20 \times 5 = 200$, and their squares to $80 \times 1.5625 + 20 \times 25 = 625$. So $n_{\text{eff}} = 200^2/625 = 64$. The 100 patients do the work of 64.

When the price is too high, drop the people who had almost no chance of one side, and say that your answer is now about the rest. Or say that the data cannot answer. Capping large weights is steadier but lets some bias back in, so report it.

### Did the weights work?

Check that the groups now look alike. For each column, compare the means of the two arms, in units of that column's spread:

$$
\text{gap} = \frac{\bar{x}_{\text{treated}} - \bar{x}_{\text{untreated}}}{\sqrt{(s_1^2 + s_0^2)/2}}
$$

Compute it before and after weighting, with the unweighted spread below the line both times. After weighting it should be near zero for every confounder. People often use 0.1 as the limit, by habit. If a column stays out of balance, the model is often too simple: it may lack a square or an interaction.

## 6. Build it

Weighting needs little code:

```python
def propensity(X, treated):
    model = LogisticRegression(C=np.inf, max_iter=1000).fit(X, treated)
    return model.predict_proba(X)[:, 1]


def inverse_weights(treated, chance):
    return np.where(treated == 1, 1 / chance, 1 / (1 - chance))


def weighted_effect(y, treated, weights):
    t, c = treated == 1, treated == 0
    return np.average(y[t], weights=weights[t]) - np.average(y[c], weights=weights[c])
```

`C=np.inf` turns the penalty off. We write for scikit-learn 1.8. The [current documentation](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html) (version 1.10, checked on 2026-12-23) replaces `C` with `alpha`, where `alpha=0` means no penalty.

`np.average` divides by the sum of the weights in each arm, not by the number of people. In the hand example both are 200. With estimated chances the sum of the weights is usually steadier, because a huge weight then appears above and below the line.

The other common method is a **regression** (`regression_effect` in the script): fit the outcome on the treatment and the confounders together, and read the coefficient of the treatment. The two fail in different places:

| | Regression | Weighting |
|---|---|---|
| You must get right | How the confounders affect the **outcome** | How they affect the **choice** |
| Poor overlap | Fills the hole with a straight line and does not tell you | Huge weights, which you can see |
| If the effect differs between people | One coefficient is an average with weights you did not choose | You choose: everyone, or the treated |

Run both. If they disagree clearly, suspect one of the two models. If they agree, you still have the assumption from section 2 to defend. **Doubly robust** methods combine the two and stay right if either model is right.

For a range around the estimate, use the bootstrap from lesson 2.14 (Confidence intervals and the bootstrap): draw people with replacement and repeat *everything*, including the propensity model.

### The same thing with a library

[DoWhy](https://github.com/py-why/dowhy) (MIT licence, version 0.14 on 2026-12-23) goes through the steps in order: state the causes, ask whether the effect can be found, estimate it, then try to break it.

```python
model = CausalModel(data=data, treatment="treated", outcome="spend",
                    common_causes=["activity", "budget"])
estimand = model.identify_effect(proceed_when_unidentifiable=True)
estimate = model.estimate_effect(
    estimand, method_name="backdoor.propensity_score_weighting")
```

By default its weighting clips every chance to the range 0.05 to 0.95. Our script turns that off, to compute the same thing as our own function. `proceed_when_unidentifiable=True` tells it to go on even though a hidden cause is possible. The person who says "go on" is you.

DoWhy also has **refuters**. One shuffles the treatment column and estimates again, and the effect should drop to about zero. This finds bugs. It does not find a missing confounder.

> Run it yourself: `python code/adjustment_lab.py dowhy`

The two estimates should agree closely. If they do not, compare the settings first.

## 7. The lab: six estimates of one known effect

Real records never show the true answer, so we generate shoppers. Each one decides whether to switch on a new feature.

- `activity` and `budget` are confounders. Both raise the chance of using the feature, and both raise spending.
- The feature adds 1.2 to spending directly. It also adds 1 to `usage`, which adds 0.8. So the **total effect is $1.2 + 0.8 = 2$**.
- `survey` is a score affected by the feature and by spending. It is a collider.

The script makes 200 such worlds and estimates the effect in six ways. For each it prints the mean, the **bias** (the mean minus 2) and the **spread** between worlds. More data shrinks the spread. It does not shrink the bias.

> Run it yourself: `python code/adjustment_lab.py lab`

- **Raw gap.** Shoppers who choose the feature would have spent more anyway, so expect it to be too high.
- **Regression and weights with both causes.** Both should have a bias near zero, because this world obeys their assumptions. If the weighted version has a larger spread, that is the price of weighting.
- **Plus the mediator.** It should land near 1.2, not 2. That is the part that does not go through usage.
- **Plus the collider.** A correct, strongly related column makes the answer worse. In a prediction task it would *improve* the score.
- **Budget hidden.** Bias comes back. Compare it with the raw gap to see which part `activity` could remove.

The second half repeats this with `pull = 3`, where the two causes almost decide who uses the feature. Overlap is now poor. If the weighted estimate has a much larger spread, or a bias, you see what a few huge weights do. Regression may look calm, because our world really is a straight line. In real data you would not know that.

Then look at the checks:

> Run it yourself: `python code/adjustment_lab.py balance`

Find the block with weights built from `activity` alone. `activity` should be balanced. The script also prints `budget`, a row you would not have in real life, and there a gap should remain. **A perfect balance table says nothing about the columns you do not have.**

## 8. The cause you did not measure

You cannot detect a hidden cause, but you can ask how strong it would have to be. This is a **sensitivity analysis**.

Suppose a hidden factor adds $\gamma$ to everyone's outcome, and after all your adjusting it is still $\delta$ more common in one arm. It then fakes an effect of

$$
\text{bias} = \gamma \times \delta
$$

To explain away the drug's 7.5 points, some factor would have to be more common among patients *without* the drug, at the same severity. If it raised the risk of death by 25 points, it would need to be 30 points more common there, since $0.25 \times 0.30 = 0.075$.

Now you have a question for a doctor. Is there a factor of that size that doctors saw and nobody wrote down, such as a patient too weak to take any drug? If nobody can think of one half that strong, the result deserves some trust.

## 9. A coin you did not flip: instruments

Sometimes a hidden cause is certain, and there is still a way: something random that pushes people towards the treatment and does nothing else. It is called an **instrument**.

Say a shop sends a random half of its customers an invitation to try a feature. Among those invited, 70% use it. Among the rest, 20% do. Comparing users with non-users is confounded. Comparing invited with not invited is fair, because the *invitation* was a coin flip. Say invited customers spend 2 more on average.

Only 50 people in 100 changed what they did because of it. If the invitation works only through the feature, those 50 carried the whole difference:

$$
\frac{2}{0.70 - 0.20} = \frac{2}{0.5} = 4
$$

The feature adds 4 for the people who respond to the invitation. It says nothing about the others.

**Two-stage least squares** (2SLS) is the same idea as two regressions. Stage 1 predicts the treatment from the instrument: 0.70 for invited customers, 0.20 for the rest. Stage 2 regresses spending on that *prediction*. Spending rises by 2 while the prediction rises by 0.5, so the slope is again 4. You need this form when there are confounders to add (put them in both stages) or several instruments. Let a library do it, such as `IV2SLS` in [linearmodels](https://bashtage.github.io/linearmodels/iv/examples/using-formulas.html): the ranges from a second regression done by hand are wrong, because it treats the prediction as the real treatment.

An instrument needs four things:

1. **It is as good as random.** Here we flipped the coin.
2. **It moves the treatment.** You can check this: 70% against 20%.
3. **It has no other route to the outcome.** If the invitation itself reminds people to shop, the 4 is wrong. You cannot test this from the data.
4. **It pushes nobody the other way.**

Weak instruments are dangerous. Suppose a small side route adds 0.1 to spending. With a push of 50 points, that adds $0.1/0.5 = 0.2$ to the answer. With a push of 2 points, it adds $0.1/0.02 = 5$, more than the effect itself.

## 10. Where this breaks

- **The reason for the choice was never recorded.** Ask the people who chose how they decided.
- **No overlap.** The rule was strict ("all customers above 1,000 got it"). Then adjusting cannot work, although comparing people just above and just below the line can.
- **The start is not the same.** To start a treatment, people had to still be there. Decide for every person on which day the clock starts, and use only columns from before that day.

If you can still run a randomised test, even a small one, do that first.

## Exercises

**1. By hand.** A shop has 100 loyal and 300 new customers. Loyal: 56 of 80 with a coupon bought, and 12 of 20 without. New: 9 of 60 with a coupon bought, and 24 of 240 without. Work out the raw gap, and the effect for everyone and for coupon holders. (Answer: raw $65/140 - 36/260 = 0.464 - 0.138 = 32.6$ points. Loyal: $70 - 60 = 10$ points. New: $15 - 10 = 5$ points. Everyone: $(100 \times 10 + 300 \times 5)/400 = 6.25$ points. Coupon holders: $(80 \times 10 + 60 \times 5)/140 = 7.86$ points.)

**2. Weights.** In exercise 1, what weight does a new customer with a coupon get? What is the effective size of the coupon group? (Answer: the chance is $60/300 = 0.2$, so the weight is 5. For loyal customers it is 1.25. The sum is $80 \times 1.25 + 60 \times 5 = 400$, the sum of squares $125 + 1{,}500 = 1{,}625$, so $400^2/1{,}625 = 98.5$ out of 140.)

**3. Sort the columns.** You want the effect of a training course on salary one year later. Decide for each: school grades before the course, job title six months after the course, the distance from home to the course, and "still answers our emails". (Answer: grades are a likely confounder, so adjust. The job title is a mediator. Distance might serve as an instrument, so do not adjust. Answering emails can be affected by both the course and the salary, so it is a collider, and a table of only people who answer has already adjusted for it.)

**4. Harder.** Estimate the effect in one world by regression on `activity` alone. Predict the bias first with section 8. (Answer: budget adds 2 per unit, so the bias is 2 times the budget gap that is left between the arms at equal activity.)

## Check yourself

<details>
<summary>What exactly must be true for adjustment or weighting to give the causal effect?</summary>

Among people with equal values of the columns you adjust for, who got treated must have nothing to do with how they would have done. Everybody needs a real chance of both options, and one person's treatment must not affect another.
</details>

<details>
<summary>Your propensity model has an AUC of 0.99. Is that good?</summary>

No. Treated and untreated people hardly overlap, so a few people will carry huge weights.
</details>

## Summary

- In records, somebody chose the treatment. If the reason also affects the outcome, the raw gap can even point the wrong way.
- Comparing like with like, and weighting by one over the chance, both rebuild a fair mixture.
- Draw the graph first. Adjust for confounders. Leave out anything the treatment could have changed.
- Check overlap and balance before you look at the result.
- Everything rests on one sentence you cannot test: nothing important is missing. Say how strong a missing cause would have to be.

**Next: [4.34 Difference in Differences](34-difference-in-differences.md).** Sometimes you cannot name the hidden cause, but you know it does not change over time. Then the past of each group can stand in for it.

## Further reading

- Hernán and Robins, [*Causal Inference: What If*](https://miguelhernan.org/whatifbook). Free to download.
- Rosenbaum and Rubin, [*The Central Role of the Propensity Score in Observational Studies for Causal Effects*](https://www.stat.cmu.edu/~ryantibs/journalclub/rosenbaum_1983.pdf) (1983). The paper behind section 3.
