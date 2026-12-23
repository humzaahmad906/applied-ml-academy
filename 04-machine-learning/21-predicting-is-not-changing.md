# 4.21 Predicting Is Not Changing

You have a model that predicts which customers will leave. It is accurate and well calibrated, and it says that customers who use the planner feature leave far less often. Your manager reads that and asks: "So should we give the planner to everyone?"

The model cannot answer. It learned who leaves in the world as it is, and the question is about a world where we have changed something. This lesson is about the gap between those two, and about the simplest tool that closes it: a coin.

By the end you will be able to:

- tell a prediction question from a "what if we change it" question
- write an effect as the gap between two possible outcomes, and say why nobody can see both
- split a simple comparison into a real effect and a selection bias
- explain, with a proof small enough to do by hand, why random assignment works
- name two things that a coin does not fix: people who affect each other, and people who skip their treatment

**You need:** averages, and expected values from lesson 2.19 (Expectation, variance and covariance). **Time:** about 2 hours with the lab.

## 1. A correct model and a wrong decision

Here is an invented shop where we know everything. It has 1,000 customers. Of these, 400 are heavy users of the product, and 10% of them leave in a month. The other 600 are light users, and 30% of them leave. And **the planner does nothing.** Heavy users simply like to try features, so more of them have switched it on.

| | Use the planner | Leave | Do not use it | Leave |
|---|---|---|---|---|
| Heavy users | 300 | 30 | 100 | 10 |
| Light users | 60 | 18 | 540 | 162 |
| **Total** | **360** | **48** | **640** | **172** |

A model that sees only the planner column learns two rates:

- planner users leave at $48/360 = 13.3\%$
- other customers leave at $172/640 = 26.9\%$

Both numbers are right, and they really do help you guess who will leave.

Now switch it on for everyone. A hopeful reading says that all 1,000 customers will then leave at 13.3%, so about 133 leave, not 220. That would be 87 customers saved. In truth 220 leave, exactly as before. Forcing the planner on light users does not turn them into heavy users.

Nothing was wrong with the data or the score. The error is in the step from *"people with X do Y"* to *"giving people X makes them do Y"*.

### Which kind of question is it?

Some decisions need only a prediction. Kleinberg and co-authors [give a neat pair](https://harris.uchicago.edu/files/inline-files/AER%20policy%20prediction%20problems%20may%202015.pdf) (checked 2026-12-23). Should I take an umbrella? I need to know whether it will rain. Should we pay for a rain dance? Now I need to know whether dancing *causes* rain.

So ordering stock for next week needs a prediction (lesson [4.19](19-forecast-ranges.md)). Giving everyone a new feature, or choosing who gets a voucher (lesson [4.27](27-uplift.md)), needs an effect.

A quick test: *does my action try to change the thing I am predicting?* If yes, a prediction is not enough.

## 2. Two outcomes, and you see one

Take one person and one yes or no action. We call the action the **treatment**, a word from medicine. That person has two **potential outcomes**:

- $Y(0)$: what happens if they do not get the treatment
- $Y(1)$: what happens if they do

The effect on that person is $Y(1) - Y(0)$. Here are four people. The outcome is tasks finished in a week, so higher is better.

| Person | $Y(0)$, without | $Y(1)$, with | Effect |
|---|---|---|---|
| A | 8 | 9 | 1 |
| B | 7 | 8 | 1 |
| C | 3 | 4 | 1 |
| D | 2 | 3 | 1 |

This table is a fantasy. A real data set can never contain it. If A gets the feature, we see the 9 and the 8 never happens. The statistician Paul Holland called this the **fundamental problem of causal inference**. It is a missing data problem in which exactly half of the outcomes are always missing. More rows do not help, because each new row is also half empty.

So we give up on the single person and ask for the **average treatment effect**, or ATE:

$$
\text{ATE} = E[Y(1)] - E[Y(0)]
$$

$E$ means the average over everybody. Here it is $6 - 5 = 1$. The first average is over a world where all are treated, the second over a world where none are. We never see either world, but an average can be estimated from a fair sample.

## 3. What the simple comparison really measures

Suppose people choose for themselves. A and B are keen, so they switch the feature on. C and D do not. We see 9, 8, 3 and 2, and we do what everybody does:

$$
\frac{9 + 8}{2} - \frac{3 + 2}{2} = 8.5 - 2.5 = 6
$$

The true effect is 1. Where did the other 5 come from?

Let $T = 1$ mean "treated". The simple comparison is

$$
E[Y(1) \mid T = 1] - E[Y(0) \mid T = 0]
$$

It takes the *treated* outcome of one group and the *untreated* outcome of **another** group. To split it, subtract and add the same number, $E[Y(0) \mid T = 1]$. It means: what the treated people would have done *without* the treatment.

$$
\underbrace{E[Y(1) \mid T{=}1] - E[Y(0) \mid T{=}1]}_{\text{effect on the treated}}
\;+\;
\underbrace{E[Y(0) \mid T{=}1] - E[Y(0) \mid T{=}0]}_{\text{selection bias}}
$$

The first part compares the same people in two worlds. That is a real effect. The second part compares two groups of people in the *same* untreated world. It only asks whether the groups were different to begin with. We call it **selection bias**.

Put our numbers in:

- Effect on the treated: $8.5 - 7.5 = 1$. A and B would have scored 8 and 7 anyway.
- Selection bias: $7.5 - 2.5 = 5$. A and B were already better than C and D.

And $1 + 5 = 6$. In the shop the effect is 0, so the whole gap between 13.3% and 26.9% is selection bias.

Three things follow from this formula.

**More data does not remove the bias.** With a million people like these four, the answer is a very precise 6.

**The bias can point either way.** Suppose we offer help to customers who are struggling. The helped group then starts out worse, the bias is negative, and useful help can look harmful. Lesson [4.25](25-causes-without-an-experiment.md) works through a drug where exactly this happens.

**You cannot compute the bias from the data.** It contains $E[Y(0) \mid T=1]$, and those are the outcomes that never happened. You can argue about it, or make it zero by design.

### When the effect differs between people

"Effect on the treated" is not always the ATE. Suppose that the feature gives keen people +3 and the others +1, that half of all people are keen, and that only keen people choose it. The effect on the treated is 3. The effect of giving it to everyone is $0.5 \times 3 + 0.5 \times 1 = 2$. Always ask: *an average over whom?*

## 4. Let a coin decide

Selection bias is there because the thing that decides who is treated (being keen) also affects the outcome. So let something decide that has nothing to do with the outcome: a coin, or a random number.

Pick two of our four people at random. There are six possible picks, all equally likely:

| Treated | Mean of the treated, $Y(1)$ | Mean of the others, $Y(0)$ | Estimate |
|---|---|---|---|
| A, B | 8.5 | 2.5 | 6 |
| A, C | 6.5 | 4.5 | 2 |
| A, D | 6 | 5 | 1 |
| B, C | 6 | 5 | 1 |
| B, D | 5.5 | 5.5 | 0 |
| C, D | 3.5 | 7.5 | -4 |

Add the last column: $6 + 2 + 1 + 1 + 0 - 4 = 6$. Divide by six picks and the mean is exactly **1**, the true effect.

![The same four people when two choose the treatment and when a coin picks two](images/21-one-outcome-seen.svg)

### Why it comes out exactly right

It is not a lucky example. In the table, every person is treated in three of the six picks and untreated in the other three. Now the general case. Take $N$ people and treat $n$ of them, chosen at random. Each person is treated with chance $n/N$. The mean of the treated group adds up $Y(1)/n$ over the people who were picked. Averaged over all picks, it is

$$
\sum_{i=1}^{N} \frac{n}{N} \cdot \frac{Y_i(1)}{n} = \frac{1}{N}\sum_{i=1}^{N} Y_i(1)
$$

That is the average of $Y(1)$ over **everybody**, including the people we did not treat. The $n$ cancels, and the same argument works for the untreated group. Subtract the two and you have the ATE.

Notice what the proof did not use. It never asked whether people were keen, rich or tired. It used one fact only: every person had the same chance. This is why a coin beats a clever model here. A model can correct for differences you recorded. A coin also handles the rest.

### Right on average, and far off once

You do not get to run all six picks. You get one. With bad luck it is C and D, and you report -4 for a feature that helps everyone.

So "random" does not mean "the two groups are equal". It means that the differences between them are luck and not a pattern, and luck has a size we can work out. The squared distances from 1 are 25, 1, 0, 0, 1 and 25. Their mean is $52/6 = 8.67$, and the square root is 2.94. That is the typical error of this tiny test, about three times the effect it is looking for.

A formula saves you from listing every pick. Let $S^2$ be the variance of the people's outcomes, divided by $N - 1$. If the effect is the same for everyone, the variance of the estimate is

$$
\frac{S_1^2}{n_1} + \frac{S_0^2}{n_0}
$$

Check it. The values 8, 7, 3 and 2 have mean 5 and squared distances 9, 4, 4 and 9, so $S_0^2 = 26/3 = 8.67$. Adding 1 to everybody does not change the spread, so $S_1^2$ is the same. With two people in each group: $8.67/2 + 8.67/2 = 8.67$. It matches the list. (If the effect differs between people, the true variance is a little smaller, so the formula is the careful choice.)

The group sizes are on the bottom. With 200 similar people per group, the typical error falls from 2.94 to $\sqrt{8.67/200 + 8.67/200} = 0.29$. A coin removes the bias at any size. Only numbers remove the noise. Lesson [4.22](22-designing-an-ab-test.md) works out how many you need.

### A cheap improvement: pair first, then flip

Before the test, A and B look alike, and so do C and D. So flip one coin inside each pair. Now only four picks are possible: A and C, A and D, B and C, B and D. Their estimates are 2, 1, 1 and 0. The mean is still 1, and the two extreme answers, 6 and -4, can no longer happen. The mean squared error drops from 8.67 to $(1 + 0 + 0 + 1)/4 = 0.5$.

This is called **blocking** or stratifying. It works only with facts known *before* the test. It helps most when you have few units, such as 20 cities.

## 5. What to ask of a comparison somebody shows you

Before you trust "people with X have more Y", ask how each person came to be in their group. There are four common stories:

1. **X causes Y.** The one everybody hopes for.
2. **Y causes X.** People who stay for a year have had a year to discover the feature.
3. **Something else causes both.** Heavy users try features, and heavy users stay. This third thing is called a **confounder**.
4. **You looked at a filtered set.** If your data only holds people who finished sign-up, a feature that drives weak users away early will look good on those who remain.

If the answer is "they chose" or "a salesperson chose", expect selection bias. If it is "a random number", you are nearly done.

A column in a model has the same problem. A coefficient or a feature importance describes how the prediction moves when the column moves. It does not say what happens when you change that column in the world.

## 6. Build it

We make the data ourselves, so we can keep both outcomes and check every claim. The core of [`code/potential_outcomes_lab.py`](code/potential_outcomes_lab.py) is short:

```python
def difference(y, treated):
    treated = np.asarray(treated, dtype=bool)
    return y[treated].mean() - y[~treated].mean()


def observe(y0, y1, treated):
    return np.where(treated, y1, y0)


def coin_flip(n, rng):
    treated = np.zeros(n, dtype=bool)
    treated[rng.permutation(n)[: n // 2]] = True
    return treated
```

`observe` is the fundamental problem in one line: it takes two full columns and hands back one. `coin_flip` shuffles the people and treats the first half, so the groups have equal size and every split is equally likely.

The people have a hidden trait, engagement, between 0 and 1:

```python
def make_people(n, rng):
    engagement = rng.random(n)
    y0 = 2 + 6 * engagement + rng.normal(0, 1, n)
    y1 = y0 + 0.5 + engagement
    return engagement, y0, y1
```

Engagement lifts the outcome without any treatment, and it also makes the treatment work a little better. A second function, `choose_for_themselves`, lets people opt in with chance $1/(1 + e^{-s(\text{engagement} - 0.5)})$. The strength $s$ controls self-selection. At 0 everyone has a chance of one half. At 8, a person with engagement 1 has a chance of $1/(1 + e^{-4}) = 0.98$, and a person with engagement 0 has 0.02.

### The library version

Many teams compute the difference with a [regression](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.OLS.html), because the same line can later take extra columns:

```python
slope = sm.OLS(y, sm.add_constant(coin.astype(float))).fit().params[1]
```

With one column of 0s and 1s, the best straight line passes through the mean of each group. Its slope is therefore the difference between the means. The script prints both so you can compare them. Regression only does the arithmetic. It does not make a comparison causal: on self-chosen groups it gives the same biased 6.

## 7. The lab

> Run it yourself: `python potential_outcomes_lab.py`

Run it from the `code/` folder. You need NumPy and statsmodels, and there is nothing to download. After the six picks and the regression check come three experiments. In each, the score is the **error**: the estimate minus the true effect for those same people. We repeat it many times and report the mean error (the bias) and the range that holds the middle 95% of the errors (the noise).

**Lab 1: turn up self-selection.** There are 2,000 people per round, and the strength is 0, 2, 4 or 8. Both methods see the same people. Watch the two mean errors.

- At strength 0, choosing *is* a coin flip, so neither method should show a clear bias.
- The error of "people choose" should then move in one direction. Nothing should push the coin flip.
- The script also checks that the naive number equals the effect on the takers plus the bias. This is algebra, so any gap beyond rounding is a bug.

**Lab 2: change the size.** Only coin flips now, with 4 up to 1,024 people. Each step has four times as many people. The mean error should stay near zero at every size. The range should roughly halve at each step, because the error shrinks with the square root of the size. Find the smallest test whose errors are nearly all smaller than the effect, about 1.

**Lab 3: people who ignore the offer.** Read the next section first.

## 8. Where it breaks

### People who skip their treatment

You assign 100 people to get the new feature and 100 to go without. Of the first 100, only 60 ever open it. Do not compare "those who used it" with the rest.

Suppose 60 people in every 100 are keen. They finish 10 tasks without the feature and 12 with it. The other 40 finish 4 tasks and never open it.

- **Offered group:** $(60 \times 12 + 40 \times 4)/100 = 8.8$
- **Not offered:** $(60 \times 10 + 40 \times 4)/100 = 7.6$

**Compare as assigned:** $8.8 - 7.6 = 1.2$. This answers an honest question: what happens if we *offer* this to everyone? It is $60\% \times 2$, the true gain of 2 thinned out by the people who never opened it.

**Compare users with everyone else:** the users average 12. Everyone else is 40 people at 4 and 100 people at 7.6, so $920/140 = 6.57$. The gap is 5.43, far above the true 2. Selection bias is back, because opening the feature was a choice.

The rule: **analyse people in the group the coin gave them, whatever they did next.** The usual name is *intention to treat*. Lesson 4.25 shows an honest way to get the effect on the people who really used it. Here it gives $1.2/0.6 = 2$.

Lab 3 repeats this with random people. The first line is scored against the effect of the offer, the second against the effect on users. Read each mean error against zero.

### People who affect each other

So far A's outcome depended only on A's treatment. Often that is false. Take a delivery app with 100 drivers and 200 jobs a day. A new button lets a driver grab jobs faster. You give it to 50 random drivers. They get 3 jobs each and the others get 1 each: $50 \times 3 + 50 \times 1 = 200$. The test reports a gain of 2 jobs per driver. Then you give it to everyone, and there are still 200 jobs for 100 drivers. The average is 2, as before. The true effect of the launch is **zero**. The button only moved jobs from one group to the other.

The coin was perfect, but the test changed the untreated group, so it no longer shows a world without the button. This is called **interference**. Expect it wherever people share something: a market, a stock of goods, a budget, a chat, a queue. The repair is to randomise whole groups that do not touch each other, such as cities or teams. That costs precision, and lesson 4.22 shows how much.

### Beyond the test

A coin makes the comparison fair *inside* the test. It does not promise the same effect next year or in another country. And sometimes you may not flip a coin at all: you cannot assign people to smoke. Lessons 4.25 and [4.26](26-difference-in-differences.md) teach methods that lean on assumptions in place of randomness.

## Exercises

**1. By hand: who chose?** Use the four people from section 2, but now C and D choose the feature. Work out the simple comparison, the effect on the treated and the selection bias. (Answer: treated mean $(4 + 3)/2 = 3.5$, untreated mean 7.5, so the comparison says -4. The effect on the treated is 1 and the bias is $2.5 - 7.5 = -5$.)

**2. By hand: effects that differ.** Change $Y(1)$ to 11 for A, and leave the rest as it was. What is the ATE? What is the mean of the six estimates? (Answer: the effects are 3, 1, 1, 1, so the ATE is 1.5. A is treated in three picks, and each of those estimates rises by $2/2 = 1$: they become 7, 3 and 2. The others stay 1, 0 and -4. The sum is 9 and the mean is 1.5.)

**3. By hand: look inside the groups.** In the shop of section 1, compare planner users with others *inside* the heavy group, and then inside the light group. What do you see, and why could you do this here but not always? (Answer: 30/300 and 10/100 are both 10%. 18/60 and 162/540 are both 30%. Inside each group the gap is gone. It works because we recorded the one thing that drove the choice.)

**4. Harder.** Write a paired version of `coin_flip` that sorts people by engagement, takes neighbours as pairs, and flips a coin inside each pair. Compare its range with the plain coin in Lab 2. (What to look for: it should be narrower, because engagement drives the outcome. Pairs made from a column that has nothing to do with the outcome would gain nothing.)

## Check yourself

<details>
<summary>Your churn model has an excellent AUC, and "uses the planner" is its strongest column. What does that say about giving everyone the planner?</summary>

Nothing by itself. It says that planner users leave less often. They may be a different kind of customer. To learn more, assign it at random.
</details>

<details>
<summary>What is selection bias, in one sentence?</summary>

It is the difference that would exist between the two groups even if nobody had been treated.
</details>

<details>
<summary>Randomisation gave you groups with slightly different average ages. Did it fail?</summary>

No. It promises balance on average over many tests, not in every single one. A small difference is expected, and the range around your result allows for it. A difference far too large to be luck points to a bug in the assignment (lesson [4.24](24-ab-test-traps.md)).
</details>

## Summary

- A prediction tells you what will happen in the world as it is. A decision to change something needs an effect.
- Each person has two possible outcomes and shows one.
- A simple comparison equals the effect on the treated plus the selection bias. In our example, $6 = 1 + 5$.
- Random assignment gives everyone the same chance, so the estimate is right on average, without knowing what makes people differ. One small test can still be far off.
- Compare people as assigned. Watch for people who affect each other.

**Next: [4.22 Designing an A/B test](22-designing-an-ab-test.md).** The coin removes the bias. Now we work out how many people it takes before the noise is small enough to see the effect you care about.

## Further reading

- Holland, *Statistics and Causal Inference* (Journal of the American Statistical Association, 1986). Where the "fundamental problem" is stated.
- Hernán and Robins, [*Causal Inference: What If*](https://miguelhernan.org/whatifbook). Chapters 1 and 2 cover this lesson with more care.
- Kleinberg, Ludwig, Mullainathan and Obermeyer, [*Prediction Policy Problems*](https://harris.uchicago.edu/files/inline-files/AER%20policy%20prediction%20problems%20may%202015.pdf) (2015). Umbrellas and rain dances.
