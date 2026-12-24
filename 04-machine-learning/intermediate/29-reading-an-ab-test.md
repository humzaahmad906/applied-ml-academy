# 4.29 Reading an A/B Test

The test is over. Of 5,000 people who saw the old page, 500 bought something: 10.0%. Of 5,000 who saw the new page, 540 did: 10.8%. Someone has already posted "+8%!".

Should you ship the new page? The simple method is to pick the bigger number. It has a flaw: it always finds a winner. Give both groups the same page and one of them still ends up a little ahead, because it holds different people.

The better question is: which true effects could have produced these numbers, and what would we do for each of them?

By the end you will be able to:

- put a range around a difference in rates or in means, by hand
- turn that range into a decision, using the smallest effect worth having
- tell "no useful effect" from "not enough data"
- use CUPED to get a narrower range from the same people, and know which column would break it

**You need:** lesson [4.28](28-designing-an-ab-test.md) (planning the test), and what a range and a p-value mean (lessons 2.14 and 2.15). **Time:** about 2 hours with the lab.

The code is in [`code/ab_analysis_lab.py`](../code/ab_analysis_lab.py). Its data is generated with a true effect that we choose, so you can check each method.

## 1. How much does a difference wobble?

Take one group first. Each person either buys (1) or does not (0). If the true rate is $p$, one such value has variance $p(1-p)$. The average of $n$ independent people has variance $p(1-p)/n$.

Now subtract two groups. They hold different people, so their errors are independent, and an error in either one can push the difference away from the truth. So the variances **add up**:

$$
\text{Var}(\hat p_B - \hat p_A) = \frac{p_A(1-p_A)}{n_A} + \frac{p_B(1-p_B)}{n_B}
$$

The square root of this is the **standard error**. It is the typical distance between the difference you see and the true one. For our numbers:

$$
\frac{0.10 \times 0.90}{5000} + \frac{0.108 \times 0.892}{5000} = 0.0000180 + 0.0000193 = 0.0000373
$$

The square root is 0.0061, or 0.61 percentage points. Gaps of that size appear when nothing is going on, and ours is 0.8.

### The 95% range

With thousands of people, the difference follows a normal curve closely, and 95% of a normal curve lies within 1.96 standard errors of its middle. So the range is

$$
0.80 \pm 1.96 \times 0.61 = -0.40 \text{ to } +2.00 \text{ points}
$$

True effects from a loss of 0.40 points to a gain of 2.00 all fit this data reasonably well. "95%" describes the method: over many tests, about 95% of such ranges contain the true effect. The lab checks exactly this.

### The p-value

The p-value asks a narrower question: *if the two pages were equally good, how often would we see a gap at least this big?*

If they are equally good, there is only one rate, and the best guess for it uses everybody: $1040/10000 = 0.104$. This is the **pooled** rate. The standard error becomes

$$
\sqrt{0.104 \times 0.896 \times \left(\tfrac{1}{5000} + \tfrac{1}{5000}\right)} = 0.0061
$$

and the gap is $z = 0.008/0.0061 = 1.31$ standard errors (using the unrounded value). A gap this large, in either direction, has $p = 0.19$.

The test pools the groups because it assumes equal rates. The range must work for any effect, so it does not. Near the border the two can therefore disagree. Call such a result "borderline", and do not pick the version that says yes.

### Points or percent?

0.8 points is the **absolute** change. 8% is the **relative** change, 0.8 divided by 10.0. It is the same result, and one sounds ten times better. Always write the unit, and give the range too: here roughly -4% to +20%.

## 2. From a range to a decision

To decide, you need one more number: the **smallest useful effect**, the smallest gain that would pay for the change. You choose it before the test (lesson 4.28). Suppose it was 1 point. Now there are two lines to compare the range with:

![Six ranges compared with zero and the smallest useful effect](../images/reading-a-range.svg)

| The range is | It tells you | Usual decision |
|---|---|---|
| All above the smallest useful effect | Real and big enough | Ship |
| Above zero, on both sides of the useful line | Real, but maybe too small | Ship if the change is cheap to keep. Otherwise test more people |
| Above zero, all below the useful line | Real and too small | Stop, unless it costs nothing |
| On both sides of zero, reaching past the useful line | Almost nothing | You need more data. You may not claim a win *or* a failure |
| On both sides of zero, all below the useful line | If there is a gain, it is not worth it | Stop. This is a real answer |
| All below zero | Harm | Do not ship |

Our range, -0.40 to +2.00, is row four.

Rows four and five both have $p > 0.05$, so "not significant" covers both. They are opposite results. Row five says "we looked carefully and there is nothing here for us". Row four says "we did not look carefully enough".

We could have seen this coming. In lesson 4.28, seeing a move from 10% to 11% needed 14,749 people per group. This test had 5,000.

The standard error shrinks with $\sqrt n$. Suppose we had 20,000 people per group, four times as many, and saw the same two rates. The standard error halves to 0.305 points, and the range becomes $0.80 \pm 0.60$, or +0.20 to +1.40. Now it is row two: real, perhaps too small.

The p-value mixes the size of the effect with the amount of data. The range keeps them apart.

One warning: if you decide to continue *because of what you saw*, the 95% no longer holds. Lesson 4.30 shows how badly that goes, and how to plan for it.

### Guardrails use the other end of the range

A **guardrail** is a number that must not get worse, such as the crash rate or refunds. You do not need to prove a gain. You need to rule out a loss larger than you can accept, so look at the bad end of the range. If purchases were only a guardrail in our test, and we had agreed to accept a loss of at most 0.5 points, then a bad end of -0.40 passes. With 0.2 points it fails, even though the estimate is positive.

So "the crash rate did not change significantly" is no comfort by itself. A tiny test rarely finds significant harm.

## 3. Averages: Welch's method

A rate gives its own variance, $p(1-p)$. For money or minutes, you must estimate the variance from the data. Use one value **per person**, with zero for people who spent nothing.

The standard error has the same shape as before, with the sample variances $s^2$:

$$
\text{SE} = \sqrt{\frac{s_A^2}{n_A} + \frac{s_B^2}{n_B}}
$$

Because $s^2$ is itself an estimate, small samples need a multiplier above 1.96. It comes from the t distribution and depends on the **degrees of freedom**: roughly, how much data went into the variance. Welch's formula is

$$
\text{df} = \frac{(v_A + v_B)^2}{\frac{v_A^2}{n_A - 1} + \frac{v_B^2}{n_B - 1}}, \qquad v = \frac{s^2}{n}
$$

**Work one out by hand,** with five people per group:

| | Values | Mean | $s^2$ | $v = s^2/5$ |
|---|---|---|---|---|
| A | 2, 4, 6, 8, 10 | 6 | 40/4 = 10 | 2.0 |
| B | 3, 6, 9, 12, 15 | 9 | 90/4 = 22.5 | 4.5 |

- The difference is 3, and $\text{SE} = \sqrt{6.5} = 2.55$.
- $\text{df} = 6.5^2/(2^2/4 + 4.5^2/4) = 42.25/6.0625 = 6.97$.
- For 6.97 degrees of freedom the multiplier is 2.367, not 1.96.
- The range is $3 \pm 2.367 \times 2.55$, or -3.03 to +9.03.

B's average is 50% higher and we still know almost nothing. With thousands of people the multiplier is back at 1.96.

### Why not the ordinary t-test?

The older version pools the two groups into one shared variance. Say A has 900 people with SD 10, and B has 100 people with SD 30. Welch gives $\sqrt{100/900 + 900/100} = 3.02$. The pooled variance is dominated by the large, calm group: $(899 \times 100 + 99 \times 900)/998 = 179.4$, so its standard error is $\sqrt{179.4 \times (1/900 + 1/100)} = 1.41$, less than half the true uncertainty. When the variances are equal, Welch costs almost nothing, so always use it.

### When a few people hold most of the money

Spending has a **heavy tail**: most people spend nothing, and a few spend a lot. With 1,000 people per group and an average of 10, one order of 5,000 in B adds 5 to its average: a 50% "lift" made by one person.

The normal curve still fits the *average* once $n$ is large enough, but that can be far more people than you have. Your options:

- **Cap** the values, for example at 500 per person. You miss an effect among big spenders.
- Measure a **rate**: did the person buy at all? You miss people buying *more*.
- **Collect more people**, which costs time.

If you cap, pick the cap from *old* data, before the test. Do not simply delete large orders as "outliers": if the treatment caused them, you have deleted the effect.

Two groups of equal size give some protection: both averages lean the same way, and most of the lean cancels in the difference. With a 90/10 split it does not.

### One row per person

If you gave the treatment to people, analyse people. Many page views from one person are not independent, so counting them separately makes the range too narrow (lesson 4.28). Add up each person's rows first. If you need a ratio such as clicks per view, use the bootstrap over *people* (lesson 2.14), or the formula in the delta method paper listed at the end.

## 4. CUPED: a narrower range from the same people

Some people spent 100 last month and will spend about 100 this month, whatever page they see. Others spend 2. This spread makes the range wide, and it has nothing to do with the treatment. But we *knew* much of it before the test began. If B happened to get more big spenders, last month's data shows it, and we can correct for it. This is **CUPED**, short for "controlled experiment using pre-experiment data".

### Deriving it

Let $Y$ be a person's outcome during the test, and $X$ something about them from before the test. The best choice is usually the same measure in an earlier period. Build an adjusted outcome, with a number $\theta$ that we may choose:

$$
Y' = Y - \theta\,(X - \bar X)
$$

where $\bar X$ is the average over **both** groups together.

**Does this damage the estimate?** The difference between the groups becomes

$$
\Delta_{Y'} = \Delta_Y - \theta\,\Delta_X
$$

$X$ was fixed before the coin was flipped, so the treatment cannot have changed it. On average over all possible coin flips, $\Delta_X$ is zero. So the estimate still aims at the true effect, for *any* fixed $\theta$. (Estimating $\theta$ from the same data adds a small error, which disappears as the sample grows.)

**Which $\theta$ gives the least noise?** The variance of the adjusted outcome is

$$
\text{Var}(Y') = \text{Var}(Y) - 2\theta\,\text{Cov}(Y, X) + \theta^2\,\text{Var}(X)
$$

This is a parabola in $\theta$. Set its derivative to zero: $-2\,\text{Cov}(Y,X) + 2\theta\,\text{Var}(X) = 0$. So

$$
\theta = \frac{\text{Cov}(Y, X)}{\text{Var}(X)}
$$

That is the slope of a line fitted to $Y$ against $X$, as in lesson [4.4](../beginner/04-linear-regression.md).

**How much noise is left?** Put this $\theta$ back in:

$$
\text{Var}(Y') = \text{Var}(Y) - \frac{\text{Cov}(Y,X)^2}{\text{Var}(X)} = \text{Var}(Y)\,(1 - r^2)
$$

where $r$ is the correlation between $X$ and $Y$. That one factor tells you if CUPED is worth it:

| Correlation $r$ | Variance left | Width of the range | 10,000 people do the work of |
|---|---|---|---|
| 0.3 | 0.91 | 0.95 | about 11,000 |
| 0.8 | 0.36 | 0.60 | about 27,800 |
| 0.9 | 0.19 | 0.44 | about 52,600 |

The last column is $10{,}000/(1 - r^2)$.

You can find $r$ before the test: correlate two past periods of the same length.

### Work one out by hand

Four people prove nothing, but they show the arithmetic:

| Person | Group | Before, $x$ | During, $y$ | $x - 5$ | $y - 6$ | $y' = y - 1.1(x - 5)$ |
|---|---|---|---|---|---|---|
| 1 | A | 2 | 3 | -3 | -3 | 6.3 |
| 2 | B | 4 | 4 | -1 | -2 | 5.1 |
| 3 | A | 6 | 8 | 1 | 2 | 6.9 |
| 4 | B | 8 | 9 | 3 | 3 | 5.7 |

- The sum of the products is $9 + 2 + 2 + 9 = 22$. The sum of $(x-5)^2$ is $9 + 1 + 1 + 9 = 20$. So $\theta = 22/20 = 1.1$.
- **Raw difference:** B has $(4 + 9)/2 = 6.5$ and A has $(3 + 8)/2 = 5.5$. B looks better by 1.0.
- **Adjusted difference:** B has 5.4 and A has 6.6. B looks *worse* by 1.2.

The formula $\Delta_Y - \theta\,\Delta_X$ agrees: B's people had 2 more before the test (6 against 4), so $1.0 - 1.1 \times 2 = -1.2$. B's lead came from who was in it.

The noise fell too. The squared deviations of $y$ add up to 26, and those of $y'$ to 1.8. The theory agrees: $r^2 = 22^2/(20 \times 26) = 0.931$, and $26 \times (1 - 0.931) = 1.8$.

### The column that breaks it

Everything above rests on one fact: the treatment did not touch $X$. Now use a column measured *during* the test, such as pages viewed, because it correlates so nicely with spending. Suppose the new page raises spending by 2, and also raises pages viewed by 1.5. With $\theta = 0.8$, the adjusted difference aims at $2 - 0.8 \times 1.5 = 0.8$. More than half of a real effect is gone. The range is narrow, looks convincing, and surrounds the wrong number.

It is the question from lesson [4.3](../beginner/03-splits-and-leakage.md) again: *would I have known this at the moment of the decision?* Here that moment is the coin flip. Past spending, country and last month's device are allowed. Anything after the flip is not.

**New people have no past.** Do not drop them: you would then answer a question about old customers only. Give them any constant for $X$, such as the average, and add a second column that says "no history". Two columns need a regression, which comes next.

## 5. Build it, then use the library

The functions in the lab file follow the formulas directly. This one is CUPED:

```python
def cuped(y, x):
    centred = x - np.mean(x)
    theta = np.sum(centred * (y - np.mean(y))) / np.sum(centred**2)
    return y - theta * centred
```

Pass both groups in **one** call, then split the result. If you call it once per group, each group is centred on its own average. The correction $\theta\,\Delta_X$ disappears, and you are left with the raw difference and a range that is too narrow for it.

Then use `diff_in_means` on the adjusted values. At work, use tested libraries. The script compares the first three with our functions:

| Need | Call |
|---|---|
| p-value for two rates | `proportions_ztest([x_b, x_a], [n_b, n_a])` in statsmodels |
| Range for two rates | `confint_proportions_2indep(x_b, n_b, x_a, n_a, method="wald")` |
| Welch test and range | `scipy.stats.ttest_ind(b, a, equal_var=False)`, then `.confidence_interval()` |
| CUPED with one or more columns | a regression of `y` on `treated` and the columns from before the test |

The first three return the first group minus the second, so put B first. And statsmodels uses the `newcomb` method by default for the range, which behaves better than our simple formula for small groups and rare events. Keep that default. We ask for `wald` only to check our own code. ([Documentation](https://www.statsmodels.org/stable/generated/statsmodels.stats.proportion.confint_proportions_2indep.html), checked 2026-12-23.)

The last row in code, with `import statsmodels.api as sm`:

```python
X = sm.add_constant(np.column_stack([treated, x_before, no_history]))
model = sm.OLS(y, X).fit(cov_type="HC1")
```

The coefficient of `treated` is the adjusted effect. `cov_type="HC1"` lets the spread differ between people, as Welch does. Do not read the other coefficients as effects.

## 6. The lab: does the range keep its promise?

The lab repeats 2,000 tests. Each has 1,000 people per group, an outcome with SD 8, and a true effect of exactly 1. For every test it builds the Welch range with and without CUPED, for a weak link with the past ($r = 0.3$) and a strong one ($r = 0.8$). It reports:

- **estimate:** the average of the 2,000 estimates. If it is not close to 1, the method is **biased**: it aims at the wrong place.
- **coverage:** the share of ranges that contain the true effect. The promise is 0.95.
- **width:** the average width. Narrower is better, but only if coverage holds.

> Run it yourself: `cd code && python ab_analysis_lab.py`

**How to read coverage.** It is a rate from 2,000 tries, so it wobbles too. Its standard error is $\sqrt{0.95 \times 0.05/2000} = 0.0049$. Anything from about 0.94 to 0.96 is fine.

**How to read the CUPED rows.** The theory says the width should shrink to 0.95 of the raw width for $r = 0.3$, and to 0.60 for $r = 0.8$. If coverage stays near 0.95 as well, the gain is free. If you see hardly any gain at $r = 0.3$, nothing is broken: a weak link with the past is the case where CUPED does not help.

**Then the broken row.** Here the treatment also raises $x$ by 1. With $r = 0.8$ and equal spreads, $\theta$ is close to 0.8, so by our formula the estimate should aim near $1 - 0.8 = 0.2$. Look at coverage and width together: nothing in a single test would have warned you.

**The heavy tail part** draws both groups from the same very skewed distribution, so the true difference is 0. It compares 500 against 500, 900 against 100, and 45,000 against 5,000. If coverage is lower for the 90/10 split than for equal groups, you are seeing the lean that no longer cancels. The third row asks whether more people repair it. Coverage *above* 0.95 means a range wider than it needs to be: safe, but wasteful.

## 7. Write the result down

For our test, a short report could say:

> **New checkout page, 10,000 people, planned end date.** The split was as designed (5,000 and 5,000). Purchases: 10.0% old, 10.8% new. Difference +0.8 points, 95% range -0.4 to +2.0. We needed at least +1.0. The test cannot tell a small loss from a large gain. Decision: keep the old page, and rerun with 15,000 people per group if the page is still worth it.

Check things in the same order: first the split (if it is wrong, stop, see lesson 4.30), then the main metric, then the guardrails, then decide.

## 8. Where this breaks

- **The range covers luck, nothing else.** If the new page loses the records of slow phones, the range is narrow and wrong.
- **An average can hide opposite effects,** such as a gain for new customers and a loss for old ones. See lesson [4.35](../advanced/35-uplift.md).
- **A winner is usually smaller than it looks.** Results that end clearly above zero mostly had luck on their side. Expect the real gain to be smaller, most of all when the test was small.

## Exercises

**1. By hand.** Old page: 900 of 10,000 buy. New page: 960 of 10,000. Work out the 95% range. The smallest useful effect is 1 point. Which row of the table is it? (Answer: the difference is 0.60 points and the standard error 0.41, so the range is -0.20 to +1.40. Not enough data.)

**2. More people.** Now 4,500 of 50,000 against 4,590 of 50,000, with the same smallest useful effect. (Answer: difference 0.18 points, standard error 0.18, range -0.18 to +0.54. It stays below 1 point: no useful gain.)

**3. Allowed or not?** Which of these may be used as $X$: (a) spending last month, (b) minutes on the site during the test, (c) country at sign-up, (d) whether the person opened the new feature? (Answer: a and c, which were fixed before the treatment could act. b and d were not.)

**4. Break it.** In `coverage_lab`, call `cuped` separately for each group instead of once for both. Predict what happens to the average estimate, the width and the coverage. Then run it. (Answer: the average estimate stays close to 1, because the raw difference is unbiased. The width stays as narrow as with proper CUPED. Coverage drops, because the estimate still wobbles like the raw one while the range claims it does not.)

## Check yourself

<details>
<summary>Why does CUPED not bias the result, even if x has little to do with y?</summary>

The coin flip came after x was fixed, so the groups have the same x on average. If x is unrelated to y, theta is near zero and nothing much happens.
</details>

<details>
<summary>With 10 million users, a change has p = 0.0001 and a range of +0.01 to +0.03 points. Ship it?</summary>

It is almost certainly real, and probably too small to matter. Compare it with the smallest useful effect, not with zero.
</details>

## Summary

- A difference has a standard error: add the variances of the two groups and take the root.
- Compare the range with **two** lines: zero, and the smallest useful effect you chose before the test.
- "Not significant" can mean "nothing useful here" or "not enough data". The range tells them apart.
- For averages, use Welch, with one row per person.
- CUPED leaves $1 - r^2$ of the variance. Use only what was known before the coin flip.

**Next: [4.30 How A/B Tests Go Wrong](30-ab-test-traps.md).** Everything here assumed that you looked once, at one number, in groups that were split correctly. We now break each of those.

## Further reading

- Deng, Xu, Kohavi and Walker, [*Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data*](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf) (2013).
- Deng, Knoblich and Lu, [*Applying the Delta Method in Metric Analytics*](https://arxiv.org/abs/1803.06336) (2018).
