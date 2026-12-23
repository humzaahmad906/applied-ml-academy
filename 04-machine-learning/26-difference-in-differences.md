# 4.26 Difference in Differences

A delivery company launches a new app in city A. In the quarter before the launch, a customer there placed 20 orders on average. In the quarter after it, 26. Did the app add 6 orders?

Winter came in the same months, and people order more in winter. So you look at city B, which did not get the app. It had 33 orders after the launch, against 26 in city A. Did the app *cost* 7 orders?

Both comparisons are wrong, each in its own way. Put together, they can give a good answer.

By the end you will be able to:

- derive the method from a simple model, and work it out by hand
- check its main assumption on earlier data, and say what that check cannot show
- get the same number from a regression, with a range you can defend
- say when one treated city is not enough, and what synthetic control adds

**You need:** [lesson 4.25](25-causes-without-an-experiment.md), [lesson 4.3](03-linear-regression.md), and [lesson 4.23](23-reading-an-ab-test.md) for ranges. **Time:** about 2 hours with the lab.

The code is in [`code/did_lab.py`](code/did_lab.py). It makes its own data. The numbers in the examples are made up.

## 1. Two wrong comparisons

| Orders per customer | Before | After | Change |
|---|---|---|---|
| City A (gets the app) | 20 | 26 | +6 |
| City B (does not) | 30 | 33 | +3 |

**Before against after, in city A: +6.** This mixes the app with everything else that changed in those months: the season, prices, a holiday.

**A against B, after the launch: -7.** This mixes the app with everything that was always different between the cities. City B ordered more long before the app existed.

Lesson 4.25 would say: measure what makes the cities different, and adjust for it. But could you list all of it? You do not need to, if you believe one thing: whatever makes the cities different, **it stays the same over time.** Then the "before" column already contains it.

## 2. Subtract twice

City B shows what the season did: +3. If city A had not got the app, we guess that it would also have gone up by 3, from 20 to 23. It went to 26. So the app added

$$
(26 - 20) - (33 - 30) = 6 - 3 = 3
$$

![Two lines for two cities. A dashed line shows city A rising by the same amount as city B. The gap to the real city A is the effect.](images/26-parallel-paths.svg)

The first subtraction removes what is always different between the cities. The second removes what changed for everyone. The name is **difference in differences**, often written DiD.

### Why it works

Write the average outcome of city $g$ at time $t$ as three parts:

$$
Y_{gt} = \underbrace{a_g}_{\text{city}} + \underbrace{b_t}_{\text{time}} + \underbrace{\tau D_{gt}}_{\text{app}}
$$

$D_{gt}$ is 1 when the city has the app at that time, and 0 otherwise. $\tau$ (tau) is the effect we want. Now subtract:

- City A, after minus before: $(a_A + b_1 + \tau) - (a_A + b_0) = (b_1 - b_0) + \tau$. The city part is gone.
- City B, after minus before: $(a_B + b_1) - (a_B + b_0) = b_1 - b_0$. The city part is gone here too.
- One minus the other: $\tau$. The time part is gone.

We never measured $a$ or $b$. They cancelled. That is the strength of the method: a hidden cause does no harm if it is fixed for each city, or if it hits all cities equally.

Look at what the model does *not* contain: something that changes over time in one city only. If a competitor left city A in the week of the launch, that sits exactly where $\tau$ sits, and no subtraction will separate the two.

Also, we rebuilt the missing path of city A only. So 3 is the effect where the app was launched. City B might react differently.

## 3. The assumption: parallel paths

Everything rests on one sentence:

> Without the launch, the treated city would have changed by the same amount as the other city.

This is called **parallel trends**. The cities may sit at different *levels*. They must have the same *change*.

You cannot test it, because nobody saw city A without the app after the launch. But you can look at whether it was true earlier.

### A placebo launch

Suppose we also have the period before "before":

| | Earlier | Before | Change |
|---|---|---|---|
| City A | 18 | 20 | +2 |
| City B | 27 | 30 | +3 |

Pretend that the launch happened between these two. The method gives $2 - 3 = -1$. There was no app, so the right answer is 0. This is a **placebo test**.

The paths were not quite parallel. City A was falling behind by 1 each period. What now? If you believe that it would have kept falling behind at that pace, the app added $3 - (-1) = 4$, not 3. But that is a new assumption, and one earlier step is thin evidence for it. Report both.

With many periods, plot the gap between treated and untreated cities, period by period, against its value just before the launch. This is called an **event study**. Before the launch the gap should wander around zero. After it, you see whether the effect comes at once, grows, or fades.

**A placebo test can fail you in both directions.** If it finds a gap, you have a warning. If it finds none, that may only mean that you have too little data to see one. "No significant difference before the launch" is the same mistake as reading "not significant" as "no effect" (lesson 4.23). So look at the range of the placebo. If a slope hidden inside it could produce your whole result, the test has not helped you.

### Parallel in what?

Here is a trap that no plot will show you. Look at the same four numbers as growth rates. City B grew by 10%, from 30 to 33. If city A had also grown by 10%, it would have reached 22, not 23. Then the app added 4, not 3.

Both paths cannot be parallel at once. Equal steps in orders and equal steps in percent are different claims whenever the cities start at different levels. Taking logarithms, a common habit, silently picks the second.

So choose before you see the result, and give a reason. If the season adds a similar *share* everywhere, as it often does with sales, use logs. If each customer adds a similar amount, use the plain numbers. The closer the starting levels, the less it matters, so choose comparison cities that look like the treated one.

## 4. The same number from a regression

A regression gives the same estimate and handles many cities and weeks. Use a column for "city A", one for "after", and one for both together:

$$
Y = 30 - 10 \cdot \text{cityA} + 3 \cdot \text{after} + 3 \cdot (\text{cityA} \times \text{after})
$$

Check it against the table. City B before: 30. City B after: $30 + 3 = 33$. City A before: $30 - 10 = 20$. City A after: $30 - 10 + 3 + 3 = 26$. The last coefficient is the effect.

With many cities and weeks, give each city its own constant and each week its own constant:

$$
Y_{gt} = a_g + b_t + \tau D_{gt} + \text{noise}
$$

This is **two-way fixed effects**. You do not need all those columns to compute it. If every city has every week, you can subtract each city's mean and each week's mean from both $Y$ and $D$, and then fit one slope (you add the overall mean back once, because it was subtracted twice):

```python
def remove_means(a):
    return a - a.mean(axis=1, keepdims=True) - a.mean(axis=0, keepdims=True) + a.mean()

d, r = remove_means(D), remove_means(y)       # one row per city, one column per week
beta = (d * r).sum() / (d ** 2).sum()
```

If all treated cities start in the same week, `beta` equals the four-average answer exactly.

Leave out any column that the app itself can change, such as the number of active users (lesson 4.25).

## 5. The range is the hard part

Say you have 40 cities and 20 weeks: 800 rows. You do not know 800 things. The city constant removes what is *always* high in city 7. It does not remove a good spell: a mild winter there lifts many weeks together. Those rows repeat each other.

Let any two weeks of one city after the launch share a correlation $\rho$ that the constant did not remove. The variance of the mean of $n$ weeks is

$$
\frac{\sigma^2}{n}\,\big(1 + (n - 1)\rho\big)
$$

Take $n = 10$ and $\rho = 0.5$. The bracket is $1 + 9 \times 0.5 = 5.5$, so the true range is $\sqrt{5.5} = 2.35$ times as wide as the one you get by treating the weeks as independent.

More weeks of the same spell do not save you. As $n$ grows, the variance goes to $\rho\sigma^2$, not to zero. More *cities* do.

Bertrand, Duflo and Mullainathan showed how bad this gets. They took real wage data for US states, about 20 years of it, and gave random states a law that never existed. The usual method found a "significant" effect of these invented laws, at the 5% level, [up to 45% of the time](https://ideas.repec.org/p/nbr/nberwo/8841.html) (checked on 2026-12-23).

There are two good repairs.

**1. Cluster by city.** Keep the estimate, change the range. The plain formula squares each row's error and adds them up. The clustered one first adds up `d * error` *inside* each city, and then squares. If a city's errors all point the same way, the sum is large, and the range grows. If they cancel, it does not.

```python
city_sums = (d * left).sum(axis=1)                    # left = r - beta * d
variance = fix * (city_sums ** 2).sum() / (d ** 2).sum() ** 2
```

`fix` is a small correction for a limited number of cities. For the range we use the t distribution with (cities - 1) degrees of freedom, not rows.

**2. One number per city.** For each city, compute the mean after minus the mean before. Now you have 40 numbers, 20 treated and 20 not. Compare the two lists with the Welch range from lesson 4.23. The repeated weeks are gone, because you averaged them away. Start with this one when all launches are on one date.

**Cluster at the level where the treatment was given.** If the app is launched by city, cluster by city, even if you have a row for every customer.

### With few cities

The clustered range needs many cities to be right. With few of them (one well-known paper says [5 to 30](https://ideas.repec.org/p/nbr/nberte/0344.html)), it tends to be too narrow. With two cities, one treated and one not, there is no honest range at all. Add a private shock $s_g$ to each city after the launch, and the method returns

$$
\tau + (s_A - s_B)
$$

One number, and two unknown things inside it. Any range you compute from the customers in those cities says how well you know the two averages. It says nothing about $s_A - s_B$. Report the 3, say that it rests on two cities, and do not print a p-value.

## 6. The lab

The script generates 40 cities over 20 weeks, 20 of them treated from week 10. The true effect is 1. Treated cities are larger, and all cities share a season. There are three worlds:

1. **Parallel paths, fresh noise.** Every week's noise is new.
2. **Diverging paths, fresh noise.** Treated cities gain an extra 0.05 per week, launch or no launch.
3. **Parallel paths, noise with memory.** A good week is likely to be followed by another good week. The amount of noise in a single week is the same as in world 1.

In each of 1,000 panels per world, it computes a plain range, a clustered range, and the one-number-per-city range. It prints the bias, how often the 95% range contains the truth, and the mean width. A 95% range should contain the truth about 95% of the time. Much less means that it promises too much.

> Run it yourself: `python did_lab.py lab`

How to read it:

- **World 1.** All three should be near 0.95. This checks the code.
- **World 2.** You can predict the bias. The mean week after the launch is 10 weeks later than the mean week before, so the drift adds $0.05 \times 10 = 0.5$, half of the true effect. No type of range repairs that. A narrower range only makes you more certain of the wrong number.
- **World 3.** Bias should be near zero again, because memory does not move the average. Look at the plain range: if it contains the truth far less often than 95%, you see the false alarms of the wage study. The other two should be wider and closer to 0.95.

So there are two separate failures. **Diverging paths put the estimate in the wrong place. Noise with memory leaves it in the right place, with a range that is too narrow.** Clustering fixes only the second.

Now shrink the number of cities:

> Run it yourself: `python did_lab.py groups`

This repeats world 3 with 4, 8, 20 and 40 cities. Watch where the clustered range starts to fall below 95%. Watch the width too. With 4 cities, the one-number-per-city range compares two numbers with two numbers. If it is uselessly wide, that is the truth about your data.

Then try the placebo launch:

> Run it yourself: `python did_lab.py placebo`

It drops everything from the real launch on, and pretends that the app came in week 5. In the world with a drift of 0.05, the placebo is expected to be $0.05 \times 5 = 0.25$. Is zero inside its range? If so, the test missed a drift that adds half the effect to your answer. With a drift of 0.3, the placebo is expected to be 1.5, which is easier to see.

### The library version

In practice, use `statsmodels`:

```python
model = smf.ols("y ~ treated + C(city) + C(week)", data=table)
fit = model.fit(cov_type="cluster", cov_kwds={"groups": table["city"]}, use_t=True)
```

`treated` is $D$: 1 only for treated cities after the launch. Do not forget `use_t=True`. For clustered errors the [default is the normal distribution](https://www.statsmodels.org/stable/generated/statsmodels.regression.linear_model.RegressionResults.get_robustcov_results.html), which gives a range that is too narrow with few cities.

> Run it yourself: `python did_lab.py statsmodels`

It prints our estimate and range next to the library's. They should match, except for rounding.

## 7. When cities start at different times

Real launches come in waves: city A in March, city C in May. The same regression, with $D$ switching on at a different week for each city, can go badly wrong. Say nothing else changes over time, and the effect *grows*: 2 in the first period, 4 in the second.

| | Period 0 | Period 1 | Period 2 |
|---|---|---|---|
| Early city (starts in period 1) | 10 | 12 | 14 |
| Late city (starts in period 2) | 10 | 10 | 12 |

What did the launch do in the late city? It added 2. But compare it with the early city between periods 1 and 2: $(12 - 10) - (14 - 12) = 0$. The method says "no effect", because the early city was still rising *from its own launch*. A city that already has the app is a bad stand-in for a city without it.

The big regression mixes comparisons like this one into its average. [Goodman-Bacon](https://ideas.repec.org/p/nbr/nberwo/25018.html) showed that it averages all such two-group comparisons, and that it is biased when effects change over time.

The repair is a rule: **compare a new city only with cities that do not have the app yet.** Estimate the effect separately for each starting date, and then average. [Callaway and Sant'Anna](https://arxiv.org/abs/1803.09015) worked this out, and the R package [`did`](https://bcallaway11.github.io/did/) does it.

## 8. Only one treated city: synthetic control

If you have one treated city and many others, picking one by hand invites you to pick the one that gives the answer you like.

**Synthetic control** builds the comparison instead: a weighted mix of untreated cities that follows the treated city closely *before* the launch. The weights are zero or more, and add up to 1.

By hand: the treated city had 14, 16, 18 before the launch. Donor P had 10, 12, 14. Donor Q had 20, 22, 24. Neither is close. But $0.6P + 0.4Q$ gives $6 + 8 = 14$, then $7.2 + 8.8 = 16$, then $8.4 + 9.6 = 18$. A perfect fit. After the launch, P has 15 and Q has 26, so the mix has $0.6 \times 15 + 0.4 \times 26 = 19.4$. The treated city has 23. The estimated effect is $23 - 19.4 = 3.6$.

How do you judge it?

- **By the fit before the launch.** If no mix follows the treated city there, for example because it is larger than every donor, stop. If the fit is good over a *long* period, that is real evidence. With many donors and only a few periods, a good fit is easy to get by luck. That is overfitting (lesson 4.6).
- **By placebo cities.** Pretend that each donor was the treated one, and repeat everything. If your city's gap is the largest of 20, luck would give that 1 time in 20. With 5 donors, the best you can ever say is 1 in 6.

The well-known example is California's tobacco programme of 1988. [Abadie, Diamond and Hainmueller](https://www.hks.harvard.edu/publications/synthetic-control-methods-comparative-case-studies-estimating-effect-californias-0) built a synthetic California from other states. They estimated that by 2000, yearly cigarette sales were about 26 packs per person lower than they would have been.

`synthetic_weights` in our script finds the weights with a general optimiser from SciPy. `python did_lab.py hand` repeats the sums above.

## 9. Where this breaks

- **The launch was a reaction.** The team chose city A *because* orders had just dropped there. Unusual drops tend to recover by themselves, and the method calls the recovery an effect. Always ask why this city, and why now.
- **Something else happened in the same week, in the same city.** Often it is the advertising for the launch. You then measure app plus advertising.
- **The other city was touched too.** Drivers move from B to A because A is busier. B falls, and the effect in A looks too large.
- **People saw it coming.** If customers wait for the new app, orders fall just before the launch. "Before" is then too low. Leave out the last weeks before the launch.
- **The people changed.** If the app brings many new light users, orders per customer can fall although nobody orders less. Follow the same customers, or count total orders.

If you can still choose where to launch, choose by lottery among many cities. Then the coin gives you parallel paths, on average, and you no longer have to hope for them.

## Exercises

**1. By hand.** Treated: 40 before, 52 after. Control: 50 before, 56 after. One period earlier, they had 38 and 47. Compute the effect, the placebo, and the effect if paths are parallel in percent. (Answer: $12 - 6 = 6$. The placebo is $2 - 3 = -1$. The control grew by 12%, so the treated group would have reached $40 \times 1.12 = 44.8$, and the effect is 7.2.)

**2. How much too narrow?** You have 8 weeks after the launch, and any two of them share correlation 0.25. By what factor is the plain range of a city's mean too narrow? (Answer: $1 + 7 \times 0.25 = 2.75$, and $\sqrt{2.75} = 1.66$.)

**3. Mix the donors.** The treated city had 13 and 15. Donor P had 10 and 12, donor Q 20 and 22. After the launch, P has 13, Q has 25, and the treated city 20. Find the weights and the effect. (Answer: 0.7 and 0.3. The mix after the launch is $9.1 + 7.5 = 16.6$, so the effect is 3.4. Two periods are far too few to trust it.)

**4. Shuffle the cities.** Take one panel with memory 0.8. Give the "treated" label to 20 random cities, 1,000 times, and compute the one-number-per-city effect each time. Where does the real one fall? (Hint: remove the true effect from `y` first, and check that the result then looks ordinary. This is a permutation test, lesson 2.26 (Is it luck? Permutation tests).)

**5. Harder.** Build a panel with two waves, in weeks 6 and 12, and an effect that grows by 0.2 each week. Fit the two-way regression. Then do one DiD per wave, using only cities without the app. Compare both with the true mean effect.

## Check yourself

<details>
<summary>What do the two subtractions remove?</summary>

The first removes everything that is always different between the groups. The second removes everything that changed equally for both.
</details>

<details>
<summary>Your placebo test shows no significant gap before the launch. Are the paths parallel?</summary>

You do not know. Ask whether a slope inside the placebo's range could explain your result. Even perfect earlier paths do not prove what would have happened later.
</details>

<details>
<summary>You have 2 cities and 500,000 customers. How sure can you be?</summary>

Very sure of the two averages, and not sure of the effect. A shock in one city after the launch looks exactly like the app.
</details>

<details>
<summary>Does clustering fix diverging paths?</summary>

No. It changes the width of the range, not the estimate.
</details>

## Summary

- Subtracting twice removes fixed differences between groups and shocks they share. In the example the app added 3 orders, not 6 and not -7.
- It needs parallel paths. Earlier periods can cast doubt on that. They cannot prove it.
- Decide between plain numbers and percent before you see the result.
- Rows from one city repeat each other. Cluster by city, or use one number per city.
- With launches in waves, compare only with cities that do not have the app yet.

**Next: [4.27 Who should get it?](27-uplift.md)** So far we asked what a treatment does on average. Now: for whom is it worth the money?

## Further reading

- Cunningham, [*Difference-in-Differences*](https://mixtape.scunning.com/09-difference_in_differences), a chapter of his online book. Longer, with code.
- Card and Krueger, [*Minimum Wages and Employment*](https://ideas.repec.org/p/nbr/nberwo/4509.html) (1993 working paper). A famous use: 410 fast food restaurants in New Jersey and Pennsylvania, before and after New Jersey raised its minimum wage.
- Bertrand, Duflo and Mullainathan, [*How Much Should We Trust Differences-in-Differences Estimates?*](https://ideas.repec.org/p/nbr/nberwo/8841.html) (2004).
