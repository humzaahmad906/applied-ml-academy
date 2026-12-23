# 4.22 Designing an A/B Test

An example team sells online. 10% of visitors buy something. They have a new checkout page and hope that it lifts sales to 11%. They get 5,000 visitors a week, so they run a test for two weeks, see no clear difference, and drop the new page.

They made their mistake before the first visitor arrived. Even if the new page really did lift sales to 11%, their test had only about a 37% chance of noticing. Nobody had worked that out. In this lesson we work it out first.

By the end you will be able to:

- choose a main metric, a few guardrails and the smallest effect worth finding
- derive the sample size formula and use it by hand
- pick what to randomise, and count correctly when people come in groups
- turn a sample size into weeks, and say what to do when it is too many
- check a test plan with a simulation before spending any traffic

**You need:** lesson [4.21](21-predicting-is-not-changing.md) (why we randomise), and the standard error from lesson 2.20 (Samples and the central limit theorem). **Time:** about 2 hours with the lab.

## 1. Decide what would change your mind

An A/B test compares two groups that a random number put together. Group A gets the old version and group B the new one. Before any statistics, write down four things.

**The change and the promise.** "Let's see if it does better" cannot fail, so it cannot teach you anything. Write: "The one-page checkout raises the share of visitors who buy, by at least 1 point."

**One main metric.** This is the number that decides. It should move within the test, be close to what you really want, and be hard to win by accident. Yearly income per customer is far too slow. Clicks are fast, but a confusing page also collects clicks. The share of visitors who buy is a fair middle. Choose *one*. With ten metrics, one often goes up by luck (lesson [4.24](24-ab-test-traps.md)).

**A few guardrails.** These are numbers you do not hope to improve but refuse to damage, such as refunds, page speed or contacts to support. Give each one a limit: "contacts to support may not rise by more than 1 point".

**The smallest effect worth having.** Say the new checkout costs 26,000 in its first year, a sale earns 10, and the shop has 260,000 visitors a year. It pays for itself with 2,600 extra sales, and $2{,}600/260{,}000$ is 1 point. So we plan to find 1 point. (All of these are example numbers.)

People often fill in the lift they *expect* here. That is a different number. If you expect 3 points and plan for 3, you will probably miss a useful 1.

## 2. Two ways to be wrong

You will end with "there is a difference" or "I cannot tell". Each can be a mistake.

- **False alarm.** Nothing changed, and you announce a win or a loss. The accepted chance of this is called $\alpha$ (alpha). The usual choice is 5%.
- **Miss.** The effect is real, and you cannot tell. The chance of *not* missing it is the **power**. The usual choice is 80%, which still misses one real effect in five.

The grey curve holds the results you could get when nothing changed. The blue curve holds the results when the planned effect $d$ is real. We announce a difference beyond the cut-off.

![Two bell curves with a cut-off: the false alarm area and the missed effect area](images/22-two-errors.svg)

Move the cut-off to the right and there are fewer false alarms and more misses. With a fixed number of people you can only trade one error for the other. To shrink both, make the curves narrower, and that takes more people.

## 3. The sample size formula

Say $n$ people in each group, with true rates $p_A$ and $p_B$. One person's yes or no has variance $p(1-p)$. The variance of a mean is that divided by $n$, and the variances of two independent groups add up. So the standard error of the difference is

$$
SE = \sqrt{\frac{V}{n}}, \qquad V = p_A(1-p_A) + p_B(1-p_B)
$$

Now place the cut-off with two demands.

**Few false alarms.** The cut-off must be $1.960$ standard errors above 0. Beyond that lies 2.5% of the grey curve, and there is another 2.5% on the negative side.

**Few misses.** 80% of the blue curve must lie above the cut-off. That curve is centred on $d = p_B - p_A$, so the cut-off must be $0.842$ standard errors *below* $d$.

Both describe the same point, so $d$ is the sum of the two distances:

$$
d = (1.960 + 0.842)\,SE
$$

Put in $SE = \sqrt{V/n}$, square both sides and solve for $n$:

$$
n = \frac{(1.960 + 0.842)^2 \; V}{d^2} = \frac{7.849\,V}{d^2} \quad \text{people in each group}
$$

(The two rounded numbers give 7.851. The full decimals give 7.849.)

### Work it out by hand

From 10% to 11%:

- $V = 0.10 \times 0.90 + 0.11 \times 0.89 = 0.09 + 0.0979 = 0.1879$
- $d^2 = 0.01^2 = 0.0001$
- $n = 7.849 \times 0.1879 / 0.0001 = 14{,}749$ in each group, rounded up

Together that is 29,498 people. For a lift to 12%, $V = 0.1956$ and $d^2 = 0.0004$, so $n = 3{,}839$. Twice the effect needs about a quarter of the people, because $d$ is squared. The other direction is the painful one: **to find half the effect, you need about four times the people.**

### What the two-week test could see

Now the example team. Two weeks give 10,000 visitors, so 5,000 in each group.

- $SE = \sqrt{0.1879/5000} = 0.00613$, or 0.61 points
- The cut-off is at $1.960 \times 0.613 = 1.20$ points
- The true lift of 1 point sits $1/0.613 = 1.63$ standard errors from zero, which is $0.33$ *below* the cut-off

The part of the blue curve above the cut-off, the power, is 37%.

There is a second problem. The test only announces a win when it measures more than 1.20 points. The truth is 1. So **every win that it announces is too big.** Small tests do not only miss effects. When they do find one, they exaggerate it. Gelman and Carlin call this a Type M error, M for magnitude. If a small test ever shows you a wonderful lift, expect less after launch.

### Averages in place of rates

For money or minutes, the variance is no longer $p(1-p)$. Use the variance $\sigma^2$ from past data, so $V = 2\sigma^2$. With a standard deviation of 30 and a smallest useful gain of 1, $n = 7.849 \times 2 \times 900/1 = 14{,}128$ in each group. The standard deviation is squared too, so a few very large buyers make a test expensive.

### Guardrails need people as well

A guardrail asks a different question: "can I rule out a rise above the limit?" We look in one direction only, so 1.960 becomes 1.645, and $(1.645 + 0.842)^2 = 6.18$. Suppose 5% of visitors contact support, the limit is 1 point, and the new page truly changes nothing. Then $n = 6.18 \times 2 \times 0.0475/0.0001$, or about 5,870 in each group. Our 14,749 covers that. With a limit of half a point it needs four times that, about 23,500, and then the *guardrail* sets the size of the test. A guardrail that is too noisy to see damage protects nothing.

## 4. From people to weeks

At 5,000 visitors a week, 29,498 people take $29{,}498/5{,}000 = 5.9$ weeks. Run for **six full weeks**. Whole weeks matter because weekend buyers may differ from weekday buyers, and a test of ten days counts some weekdays twice and others once.

There is a catch in "5,000 a week". The formula counts *people*. If 2,000 of the 5,000 visitors in later weeks have been here before, each later week adds only 3,000 new ones. Six weeks then give $5{,}000 + 5 \times 3{,}000 = 20{,}000$ people, not 30,000. You need $(29{,}498 - 5{,}000)/3{,}000 = 8.2$ more weeks after the first, so ten in total. Count *different* people in your own logs.

Fix the end date before you start, and look at the result once, at the end. Looking daily and stopping at the first good day breaks the 5% promise. Lesson 4.24 shows how badly, and how to plan early looks properly.

### When it takes too long

Do not simply run the test anyway. The honest options:

1. **Count only the people who could notice.** If the change is on the checkout page, a visitor who never gets there adds only noise. Say 25% of visitors reach it, and 40% of those buy. That is the same 10% overall, and the same lift of 1 point overall is now 40% to 44%. So $V = 0.24 + 0.2464 = 0.4864$ and $n = 7.849 \times 0.4864/0.0016 = 2{,}387$ people who reach checkout. That takes $2{,}387/0.25 = 9{,}548$ visitors in each group, not 14,749. The condition: the change must not affect *who reaches* the page.
2. **Use what you knew before the test** to remove noise. This is CUPED, in lesson [4.23](23-reading-an-ab-test.md).
3. **Test a bolder change.** Bigger effects are far cheaper to find.
4. **Choose a metric closer to the change**, if there is good reason to think that it leads to the one you care about.
5. **Do not test.** Decide by judgement and say so. That beats a test that will probably end in "cannot tell".

An uneven split makes things worse. Giving B only 10% of the traffic limits the damage of a bad page, but it needs $1/(4 \times 0.9 \times 0.1) = 2.8$ times as many people in total as an even split.

## 5. What do you flip the coin for?

The thing you assign is the **unit**. The usual choice is a person.

- **Page view or visit.** You get many more units, but one person may see the old page on Monday and the new one on Tuesday. Use it only for changes that nobody can notice or remember.
- **Person.** The default. The same person always sees the same version.
- **Group:** a team, a school, a city. You need this when people affect each other, as with the drivers in lesson 4.21.

**Analyse by the unit you assigned.** The formula assumes that every row is a fresh piece of evidence. If you assign people and count page views, or assign teams and count people, it is not.

### The price of groups

Suppose you sell to companies and assign whole teams of $m = 20$ people. Colleagues resemble each other. Let $\rho$ (rho) be the correlation between two people in the same team. The total of one team is a sum of $m$ values. Its variance has $m$ terms of $\sigma^2$, plus one term of $\rho\sigma^2$ for each ordered pair of colleagues, and there are $m(m-1)$ of those. Divide by $m^2$ to get the variance of the team's mean:

$$
\frac{m\sigma^2 + m(m-1)\rho\sigma^2}{m^2} = \frac{\sigma^2}{m}\,\bigl[1 + (m-1)\rho\bigr]
$$

Without $\rho$ it would be $\sigma^2/m$. The part in brackets is the **design effect**: how many times more people you need.

By hand, with $\rho = 0.05$: $1 + 19 \times 0.05 = 1.95$. The plan grows from 14,749 to 28,761 people in each group, or 1,439 teams. A correlation of 0.05 sounds like nothing, and it nearly doubles the test.

What if you ignore it? The true standard error is $\sqrt{1.95} = 1.40$ times the one you compute. Your cut-off of 1.96 is really $1.96/1.40 = 1.40$, and a test of *nothing* then raises an alarm about 16% of the time, not 5%.

Bigger teams do not help much either. As $m$ grows, the number of teams you need falls towards $14{,}749 \times \rho$, about 738, and never below it. **It is the number of groups that counts.** Two cities with a million people each are still close to two pieces of evidence.

## 6. Build it

The core of the planning code, from [`code/ab_design_lab.py`](code/ab_design_lab.py):

```python
def sample_size(p_a, p_b, alpha=0.05, power=0.8):
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_power = stats.norm.ppf(power)
    variance = p_a * (1 - p_a) + p_b * (1 - p_b)
    return math.ceil((z_alpha + z_power) ** 2 * variance / (p_b - p_a) ** 2)


def power_of(p_a, p_b, n, alpha=0.05):
    se = math.sqrt((p_a * (1 - p_a) + p_b * (1 - p_b)) / n)
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    shift = (p_b - p_a) / se
    return float(stats.norm.cdf(shift - z_alpha) + stats.norm.cdf(-shift - z_alpha))
```

`ppf` turns a share into a number of standard errors, and `cdf` goes the other way. `power_of` is the same formula read backwards. Its second term is the tiny chance of a significant result in the *wrong* direction. A third function, `smallest_lift`, takes the traffic you have and returns the smallest effect you could find. If that is larger than the effect worth having, go back to section 4.

Assigning people is one more small function:

```python
def assign(unit_id, experiment, share_b=0.5):
    digest = hashlib.sha256(f"{experiment}:{unit_id}".encode()).hexdigest()
    position = int(digest[:12], 16) / 16**12
    return "B" if position < share_b else "A"
```

A **hash** turns text into a number that looks random but is always the same for the same text. So a returning visitor gets the same version without any list to store. The experiment's name is part of the text for a reason. Without it, the same people would land in group B of *every* test, and the effects of an old test would leak into the next one.

### The library version

At work, use a tested library. `statsmodels` solves for whichever value you leave out:

```python
effect = proportion_effectsize(0.11, 0.10)
NormalIndPower().solve_power(effect_size=effect, alpha=0.05, power=0.8,
                             ratio=1.0, alternative="two-sided")
```

The answer should be close to ours but not equal. The library measures the effect as the gap between $2\arcsin\sqrt{p_B}$ and $2\arcsin\sqrt{p_A}$, a scale on which the variance hardly depends on the rate. Other calculators use other approximations. A difference of a few people is harmless, because your guess of the 10% is far less exact than that. A difference of a factor of two is not. Look for one of these: total against per group, one-sided against two-sided, or a relative lift read as points. For averages, use `TTestIndPower`, with the gain divided by the standard deviation as the effect.

## 7. The lab: test the plan

> Run it yourself: `python ab_design_lab.py`

Run it from the `code/` folder. You need NumPy, SciPy and statsmodels, and nothing to download. The script prints the plan, ours beside the library's, and then plays 10,000 tests for each setting on made-up visitors whose true rates we know. A test counts as significant when the difference is more than 1.96 standard errors from zero. Each share comes with its own 95% noise. For 10,000 tests that is about 0.4 points around 5%, and 0.8 points around 80%.

**Lab 1: no effect.** Both groups buy at 10%, so every significant result is a false alarm. The share should be near 5% for the small test *and* for the large one. A small test does not raise more false alarms. What it lacks is the power to find real effects.

**Lab 2: a real lift of 1 point.** Now significant results are good. Compare the share with the plan: about 37% for 5,000 people in each group, and about 80% for the planned size. If the planned size falls clearly short of 80%, the formula or the code is wrong. Then read the two mean lifts. Over *all* tests the mean should be near 1 point at both sizes. Over the significant ones it should be higher, and much more so for the small test. That is the exaggeration from section 3.

**Lab 3: teams.** There is no effect. We assign 200 teams of 20 people to each group, and the correlation inside a team is 0.001, 0.05 or 0.2. The same data is analysed twice: as if all the people were independent, and with one number per team in a Welch t-test. Here there are 2,000 tests per setting, so the noise is about 1 point around 5%. With almost no correlation both should be near 5%. As $\rho$ grows, the first should climb, to around the 16% we worked out for 0.05. The second should stay near 5%.

## 8. Where it breaks

### Points and percent

"A 10% lift" can mean 10% to 11% (relative) or 10% to 20% (absolute). With a starting rate of 2%, a relative lift of 10% means 2.0% to 2.2%, and that needs about 80,700 people in each group. Read as 10 *points*, 2% to 12%, the formula gives 99. Always write both rates, never only the lift.

### Power after the fact

A test ends without a clear result, and somebody computes its power using the lift that was *measured*. "The power was only 18%, so there may be a real effect." This says nothing new. Put the measured lift in place of $d$ and the power depends only on how many standard errors it is from zero, and so does the p-value. A result exactly on the cut-off always gets a power of about 50%. A weaker result always gets less. Hoenig and Heisey (2001) explain why this cannot rescue an unclear test. Use power before the test, with the effect you *care about*. Afterwards, look at the range (lesson 4.23). And if the plan gave only 37% power, as in our example, "not significant" never means "no effect".

### A starting rate that was a guess

If the true rate is 12% and not 10%, a lift of 1 point needs 17,166 people in each group, not 14,749. Take the rate from recent data for the same kind of visitor and the same season, and plan with a little room.

### Changing the plan halfway

A new main metric, a new end date or a fixed bug in B makes it a different test. Start again under a new name.

## 9. The plan on one page

Fill this in before the start and share it.

| | Example |
|---|---|
| Change | One-page checkout |
| Main metric | Share of visitors who buy within the test |
| Starting rate, and where it comes from | 10%, last eight weeks |
| Smallest effect worth having | 10% to 11% |
| False alarms, power | 5% two-sided, 80% |
| Unit, and how it is assigned | Person, hash of account or cookie |
| Size and length | 14,749 in each group, six full weeks |
| Guardrail | Contacts to support: a rise of 1 point is ruled out |
| If clearly better, and the guardrail holds | Launch |
| If clearly worse, or the guardrail breaks | Keep the old page |
| If unclear | Keep the old page and write down the range |

If the last three rows all lead to the same action, you do not need the test.

## Exercises

**1. By hand.** Your rate is 5% and you want to find a rise to 6%. How many people do you need, and how long does it take with 5,000 new people a week? (Answer: $V = 0.0475 + 0.0564 = 0.1039$, so $n = 7.849 \times 0.1039/0.0001$, about 8,155 in each group. That is 16,310 in total, or 3.3 weeks, so run four.)

**2. By hand.** The team wants 90% power for 10% to 11%. The number for 90% is 1.282 in place of 0.842. How many weeks now? (Answer: $(1.960 + 1.282)^2 = 10.51$, times $1879$ gives about 19,750 in each group. That is 39,500 in total, 7.9 weeks, so eight.)

**3. By hand.** You assign families of 4 people, with $\rho = 0.3$. What is the design effect, and how many families does each group need for the 10% to 11% plan? (Answer: $1 + 3 \times 0.3 = 1.9$, so 28,024 people, or 7,006 families.)

**4. Find the mistake.** "We assigned 40 shops to A or B and had 60,000 customers in each group, four times what the calculator asked for. The result is significant." What do you ask? (Answer: the unit is the shop, so there are 40 units, not 120,000. With 3,000 customers per shop, even $\rho = 0.01$ gives a design effect of $1 + 2{,}999 \times 0.01 = 31$. Compare the 20 shop averages of A with the 20 of B.)

**5. Harder.** Change `simulate` so that A and B can have different sizes. Keep 29,498 people in total and give B 10% of them. Predict the power with a formula first. (Answer: $SE = \sqrt{0.09/26{,}548 + 0.0979/2{,}950} = 0.00605$, so the lift is 1.65 standard errors, 0.31 below the cut-off. The power is about 38%, against 80% for an even split.)

## Check yourself

<details>
<summary>What does 80% power mean, exactly?</summary>

If the true effect is exactly the one you planned for, 80 of 100 such tests would give a significant result. It is not the chance that your result is true.
</details>

<details>
<summary>Why does halving the effect need four times the people?</summary>

The noise shrinks with the square root of the number of people. To halve the noise, you need four times as many.
</details>

<details>
<summary>A tiny test shows a huge, significant win. What do you expect after launch?</summary>

A smaller effect. A small test can only announce results that are large, so its wins are exaggerated.
</details>

## Summary

- Write the plan first: one main metric, guardrails with limits, the smallest effect worth having, and what you will do for each result.
- People in each group: $n = 7.849\,V/d^2$ for 5% false alarms and 80% power. From 10% to 11% that is 14,749.
- Half the effect needs four times the people. A test that is too small misses real effects and exaggerates those it finds.
- Assign the same unit every time, and analyse by that unit. For groups, the number of groups is what counts.
- Run for whole weeks and count different people, not visits.

**Next: [4.23 Reading an A/B test](23-reading-an-ab-test.md).** The test is over and the numbers are in. We turn them into a range and a decision, and learn how to get a narrower range from the same people.

## Further reading

- Kohavi, Tang and Xu, *Trustworthy Online Controlled Experiments* (2020). A practical book on metrics, units and guardrails.
- Hoenig and Heisey, [*The Abuse of Power*](https://ideas.repec.org/a/bes/amstat/v55y2001mfebruaryp19-24.html) (2001). Why power computed after the test adds nothing.
- Gelman and Carlin, [*Beyond Power Calculations*](https://sites.stat.columbia.edu/gelman/research/published/PPS551642_REV2.pdf) (2014). How small tests exaggerate.
- [statsmodels: `NormalIndPower.solve_power`](https://www.statsmodels.org/stable/generated/statsmodels.stats.power.NormalIndPower.solve_power.html). The call used above.
