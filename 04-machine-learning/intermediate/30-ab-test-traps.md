# 4.30 How A/B Tests Go Wrong

A team wants to check its testing system. It shows **the same page** to both groups. This is called an **A/A test**. Nothing should win, except for the 5% of false alarms that we accept.

They open the dashboard every morning. On day 9 it says $p = 0.03$. They stop, and announce that A beats A.

The formulas of lesson [4.29](29-reading-an-ab-test.md) are not to blame. The 5% assumes that you look once, at one number, in two groups that were split as planned. This lesson breaks each part, shows how large the damage is, and gives the repair and its price.

By the end you will be able to:

- explain why looking every day makes false wins common, and plan safe early looks
- judge many metrics at once with Bonferroni and Benjamini-Hochberg
- find a broken split with one small sum, and know why you must then stop
- recognise a novelty effect, Simpson's paradox and a lucky segment

**You need:** lesson 4.29, and p-values from lesson 2.15. **Time:** about 2 hours with the lab.

The code is in [`code/ab_traps_lab.py`](../code/ab_traps_lab.py).

## 1. Peeking

A test statistic $z$ says how many standard errors the difference is from zero. With no true effect, $|z|$ passes 1.96 in 5% of tests. That holds for **one** look.

$z$ keeps moving while the test runs. If you stop at the first moment it passes 1.96, you ask "was it *ever* above the line?", and that happens more often.

**See it with two looks.** Split the test into two halves with the same number of people. Each half gives its own $z$, and the two halves are independent. The $z$ for all the data together is

$$
z = \frac{z_1 + z_2}{\sqrt 2}
$$

The sum of two independent numbers with variance 1 has variance 2. Dividing by $\sqrt 2$ brings it back to 1.

Now suppose the first half gives $z_1 = 2.1$ and the second gives $z_2 = -0.5$:

- The team that peeks sees $2.1 > 1.96$ at half time, stops, and reports a win.
- The team that waits gets $(2.1 - 0.5)/\sqrt 2 = 1.13$. No win.

The same people, and two different reports. The first team stopped at its luckiest moment, so it never saw the luck run out.

How often does this happen? The two looks share data, so the chance is not simply 5% + 5%. Working out the area under the two linked normal curves gives 8.3% for two looks. For five equally spaced looks it is 14.2%. The function `exact_false_alarm` in the lab does this calculation. It keeps growing with every look you add. With unlimited patience, a peeker *always* finds a win in the end, whatever the truth is.

**Peeking also exaggerates.** You stop when the estimate is high, so the reported gain is too large even when the effect is real.

## 2. Looking early, safely

"Never look" is bad advice. You must look, because a broken page should be stopped within the hour. There are three honest ways to do it.

### Watch for harm, not for wins

Check crashes, errors and the split as often as you like, and stop if something is clearly broken. False alarms then cost you a good idea now and then. They never put a bad page live. Agree on the limits before the start.

### Plan a few looks

Decide before the start how many looks there will be, and make each one stricter, so that the *total* chance of a false alarm stays at 5%.

**Bonferroni** is the simplest rule. The chance that at least one of $K$ things happens is never more than the sum of their chances. So with $K$ looks, give each look $0.05/K$. For 5 looks that is 0.01 each, which means $|z| > 2.576$. This is stricter than needed, because it ignores that the looks share data.

Two rules use that shared data and spend exactly 5%. These limits are for five equally spaced looks:

| Look | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Bonferroni | 2.576 | 2.576 | 2.576 | 2.576 | 2.576 |
| Pocock | 2.413 | 2.413 | 2.413 | 2.413 | 2.413 |
| O'Brien-Fleming | 4.562 | 3.226 | 2.634 | 2.281 | 2.040 |

Pocock uses one limit for all looks. O'Brien-Fleming uses $2.040/\sqrt{k/5}$ at look $k$: nearly impossible to pass at the start, and close to the usual 1.96 at the end.

![The z needed at each look under three rules](../images/stopping-limits.svg)

Which one? Think about what an early stop gives you. Early estimates are noisy, and a short test misses whole weeks. **O'Brien-Fleming is a good default.** It stops early only for something dramatic, and gives up almost nothing at the final look. Choose Pocock when each extra day is expensive.

**What it costs.** From lesson 4.28, the number of people grows with $(z_{\text{limit}} + 0.842)^2$ for 80% power. Compare the final limits:

- One look: $(1.960 + 0.842)^2 = 7.85$.
- O'Brien-Fleming, last look: $(2.040 + 0.842)^2 = 8.31$, or about 6% more people.
- Bonferroni with 5 looks: $(2.576 + 0.842)^2 = 11.68$, or about 49% more.

These count only the last look. The earlier ones can also find the effect, so the real cost is lower. And only the *largest* possible test grows. On average you may use fewer people, because good results stop early.

### Ranges that are always valid

What if you want to look at any time, with no plan? Methods for that are called "always-valid p-values" or "confidence sequences". Only the idea matters here.

Imagine a gambler who bets against the claim "there is no effect". They start with 1 euro, and the bets are fair *if the claim is true*. In a fair game, the chance that your money *ever* reaches 20 euros is at most 1 in 20, however long you play and whenever you stop. So if it does reach 20, you may reject the claim at the 5% level, at that moment. "Ever" is part of the promise, so peeking does no harm.

The price is a wider range at every single moment than the ordinary one. If you need no early stop, the ordinary range is better. If your tool shows a live result all day and people will act on it, use this kind. Ask the supplier one question: "does your 95% hold if I stop whenever I like?"

## 3. Many numbers at once

Peeking is many looks in time. Testing many metrics is the same trap sideways.

Test 20 independent metrics on an A/A test. Each one has a 95% chance of staying quiet. All of them stay quiet with chance $0.95^{20} = 0.36$. So the chance of at least one "significant" result is

$$
1 - 0.95^{20} = 0.64
$$

It does not matter if they are metrics, countries, button colours or versions of the page. Scrolling through a dashboard until something is green is a test of everything you scrolled past.

**The best repair is not a formula.** Name one main metric before the start. It alone decides, at the full 5%. Guardrails can stop the launch. Everything else gives ideas for the next test.

When you really must judge many numbers, there are two promises to choose from.

**Bonferroni: probably no false win at all.** Use $0.05/m$ for $m$ tests. With 20 metrics each one needs $p < 0.0025$, so many real effects are missed. Use it when a single false win is expensive.

**Benjamini-Hochberg: few false wins among those you keep.** It limits the *expected share* of false ones among your wins to 5%. This suits a first screening, where every win gets a second test anyway.

### Benjamini-Hochberg by hand

Sort the p-values. Compare the one at rank $i$ with $0.05 \times i/m$. Find the **last** one that is under its limit, and keep it and everything before it. Six metrics:

| Rank | p-value | Limit $0.05 \times i/6$ | Under? |
|---|---|---|---|
| 1 | 0.001 | 0.0083 | yes |
| 2 | 0.008 | 0.0167 | yes |
| 3 | 0.020 | 0.0250 | yes |
| 4 | 0.040 | 0.0333 | no |
| 5 | 0.060 | 0.0417 | no |
| 6 | 0.300 | 0.0500 | no |

Keep the first three. Plain $p < 0.05$ would keep four. Bonferroni, with 0.0083 for all, would keep only two.

Why does the limit grow with the rank? Suppose you keep everything below some value $t$. Metrics with no effect have p-values spread evenly between 0 and 1, so at most about $m \times t$ of them fall below $t$. If you kept $i$ in total, the false share is about $m t/i$. Ask for this to be at most 0.05 and you get $t = 0.05 \times i/m$. That is the rule.

The word "last" matters. Take 0.020, 0.024, 0.030 and 0.200. The limits are 0.0125, 0.025, 0.0375 and 0.05. The first value is *over* its limit, but the third is under, so all of the first three are kept. Code that stops at the first failure keeps none.

The promise holds for independent tests, and also for the common kind of dependence where metrics rise and fall together. It fails if you first drop the metrics that looked boring.

## 4. The split is wrong

You planned 50/50. The logs show 51,200 people in A and 48,800 in B. Is that close enough?

Use the **chi-square** check: for each group, take the difference from what you expected, square it, divide by what you expected, and add up.

$$
\chi^2 = \frac{(51200 - 50000)^2}{50000} + \frac{(48800 - 50000)^2}{50000} = 2 \times 28.8 = 57.6
$$

With two groups, a fair split passes 3.84 only 5% of the time. 57.6 is not bad luck. This is called a **sample ratio mismatch**, or SRM. For 5,080 against 4,920, which looks similar (50.8%), the sum is $2 \times 80^2/5000 = 2.56$. That is normal. You cannot judge a split by eye: the same percentage can be fine in a small test and impossible in a large one.

```python
def srm_pvalue(counts, shares):
    counts = np.asarray(counts, dtype=float)
    expected = counts.sum() * np.asarray(shares, dtype=float)
    chi2 = np.sum((counts - expected) ** 2 / expected)
    return float(stats.chi2.sf(chi2, len(counts) - 1))
```

Run this for every test, and raise the alarm at a strict limit such as $p < 0.001$. With 5%, one healthy test in 20 would be stopped, and people would learn to ignore it.

### Why you may not analyse it anyway

"Only 2% of the people are missing, so the result is off by 2% at most." This is wrong, because the missing people are not a random 2%.

Work through an example. There is no true effect: 50,000 people in each group, and 5,000 buyers in each. But B's page is heavier, and on slow phones it crashes before the visit is logged. 2,000 people vanish from B, none of them buyers.

- A: $5000/50000 = 10.0\%$.
- B: $5000/48000 = 10.4\%$.

The range for the difference is +0.04 to +0.80 points. It does not include zero. A page that crashes has "won", *because* it crashes. The split gives it away: 50,000 against 48,000, where we expected 49,000 each, gives $2 \times 1000^2/49000 = 40.8$.

This happens in practice. Microsoft's MSN site tested a carousel with 16 cards against 12, and the report showed that people clicked *less*. B was also missing people. The most active readers in B had clicked so much that a filter took them for robots and removed them. With them back, the result turned around, and the feature was shipped. The same paper found a mismatch in about 6% of Microsoft's experiments over a year ([Fabijan et al., 2019](https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf), checked 2026-12-23).

### Finding the cause

Weighting the groups back to 50/50 does not help, since you do not know *who* is missing. You have to find the leak. Follow the path of a person through the system, and count both groups at every step:

1. **Assignment.** Does the coin work? Are people who come back put in the same group?
2. **Delivery.** Does one version redirect, load slowly or crash?
3. **Logging.** Does one version send its events later, or lose them?
4. **Processing.** Do robot filters or table joins remove more people from one group?
5. **Analysis.** Did you select people by something the treatment changes, such as "opened the new menu"?

Then compare the split per browser, per country and per day. After the repair, start the test again with new people.

## 5. Effects that change with time

People click a new button because it is new. That is a **novelty effect**: a gain that fades. The opposite also exists. Regular users are slower at first, because their habits no longer fit, and the early loss disappears.

Suppose the gain is 3.0 points in week one, 1.5 in week two and 0.5 in week three. The average over the test is $5.0/3 = 1.67$ points. If you ship because of 1.67, you may live with 0.5 or less.

To see it, plot the effect against **days since each person first saw the change**, not against the calendar date. Any calendar date mixes people on their first day with people on their twentieth. Draw the range at each point as well: a falling line through five noisy points proves nothing.

Comparing new and returning users helps too. New users have no old habit to break, so if only returning users show the effect, suspect novelty. If you cannot run longer, say in the report that the effect may fade.

Do not simply throw away the first week *after* seeing that it spoils the result. If you expect a learning period, write it in the plan.

## 6. Simpson's paradox

A cautious team starts B with 10% of the visitors on Friday, and moves to 50% on Saturday:

| | A: buyers / people | B: buyers / people |
|---|---|---|
| Friday | 900 / 9,000 = 10% | 110 / 1,000 = 11% |
| Saturday | 250 / 5,000 = 5% | 300 / 5,000 = 6% |
| **Together** | 1,150 / 14,000 = **8.2%** | 410 / 6,000 = **6.8%** |

B is better by 1 point on each day, and worse by 1.4 points in total. This is **Simpson's paradox**. No number is wrong. Saturday visitors buy less, and most of B's people came on Saturday, so B's total is pulled down by the *day*, not by the page.

The rule: if the split changed during the test, never add up the raw counts. Compare within each period and then average the differences, weighted by the number of people. Here both differences are 1 point, so the answer is +1 point. Simpler still, count only the days with the final split.

In a test with a constant random split, both groups have the same mix of days, countries and phones, up to luck. So if you see the paradox there, check the split first. Without randomisation it is a constant danger: see lesson [4.33](../advanced/33-causes-without-an-experiment.md).

## 7. The groups touch each other

Lesson [4.27](27-predicting-is-not-changing.md) showed **interference**: one person's treatment changes another person's result. No check in this lesson finds it. The split is perfect and the p-value is small, and the answer is still wrong.

First ask in which direction it pushes:

- **People compete** for the same couriers, stock or budget. The treated gain partly by taking from the others, so the test shows **too much**.
- **People help each other**, as in a chat or with invitations. The untreated gain a little too, so the test shows **too little**.

**How to measure it.** Randomise twice, a [two-stage design](https://economics.sas.upenn.edu/node/10497). First give each *city* a share of treated people by chance: nobody, half or everybody. Then, in the "half" cities, flip a coin for each customer. Say the treatment is a free delivery offer, and the orders per 100 customers are (example values):

| City gets | Customers with the offer | Customers without it |
|---|---|---|
| nobody | | 10 |
| half | 13 | 8 |
| everybody | 11 | |

- The usual A/B test sees only the middle row: $13 - 8 = +5$.
- The customers without the offer lost $8 - 10 = -2$, because the couriers were busy elsewhere. That is the interference, measured.
- A launch moves a city from the first row to the last: $11 - 10 = +1$.

The decision needs the +1. The test inside one city said five times as much.

**With only one city,** you can switch the whole city between A and B in blocks of time, chosen by chance. This is a **switchback** test. It has its own leak: couriers who are busy at the end of a B block are still busy at the start of the next A block. So make the blocks long compared with this carry-over, and leave out the first part of each. [Bojinov, Simchi-Levi and Zhao](https://arxiv.org/abs/2009.00148) work out good designs for a given carry-over.

**The price.** Your evidence is now the number of cities or time blocks, not the number of customers. Analyse with one number per city or block, as in lesson [4.28](28-designing-an-ab-test.md). So do this when people really share something, and not for the colour of a button.

## 8. The lab

> Run it yourself: `cd code && python ab_traps_lab.py`

**Part 1, peeking.** 20,000 tests per rule, with 1, 5 and 20 looks, and with fixed, Bonferroni, Pocock and O'Brien-Fleming limits. Each rule meets two worlds: one with no effect, and one with the effect that a single look would find 80% of the time. The four columns:

- **alarms:** wins when there is nothing to find. It should be 0.05 or less. Compare 5 looks at 1.96 with the 14.2% from section 1. With 20,000 tests, a rate near 0.05 is only known to about ±0.003.
- **found:** wins when the effect is real. This is the price. Compare each safe rule with the single look. If a rule finds clearly fewer, its test must be larger.
- **people:** the average share of the planned people that was used. A low number is the *benefit* of stopping early.
- **claimed:** the average estimate among the wins, divided by the truth. Above 1 means exaggerated. Even the single look exaggerates, because we select the wins.

Do not read "found" for the rules that always use 1.96 as a success. They find more real effects for the same reason that they raise more false alarms.

**Part 2, many metrics.** 20 metrics, of which 4 truly moved. "Any false" is what Bonferroni promises to limit, and "false share" is what Benjamini-Hochberg promises to limit. Bonferroni should keep both promises and pay with missed effects. If the two find almost the same number of real effects, the effects are so strong that you may take the stricter rule.

**Part 3, missing people.** No true effect, and B loses 0%, 1%, 2% or 5% of the people who did not buy. "Fake wins" should be about 0.025 in the first row, because only the lucky side of the 5% counts. Watch which column rises first. If fake wins rise before the split alarm does, then a quiet alarm does not prove that nobody is missing. A small loss of the *right* people can slip through.

## 9. Where this breaks: the segment that won

The overall result is flat. Someone splits it by country, age and phone. In one group the new page wins with $p = 0.03$. "Let us launch it for them!"

With 12 segments and no effect anywhere, the chance of at least one such win is $1 - 0.95^{12} = 0.46$. The story that explains it ("of course, young people like it") is always easy to write afterwards.

There is a second mistake inside the first. Suppose the effect is 2.0 points in group X and 0.5 in group Y, each with a standard error of 0.9. X is significant ($z = 2.2$) and Y is not ($z = 0.6$). Does the page work better in X? Test the **difference**: it is 1.5, with a standard error of $\sqrt{0.9^2 + 0.9^2} = 1.27$, so $z = 1.18$. There is no good evidence that the groups differ at all. *"Significant here and not there" is not the same as "different here and there."*

What to do with a segment that looks good: write it down as an idea, and run a new test on that segment only. Lesson [4.35](../advanced/35-uplift.md) searches for such groups in a planned way, with separate data for finding and for checking.

One more limit: the repairs in this lesson do nothing about a metric that measures the wrong thing.

### A page to fill in before the start

- main metric, smallest useful effect, number of people, end date
- the looks: how many, when, and with which limits
- guardrails, and the loss that stops the test
- planned segments, if any, and how you correct for them
- the split check, and who is called when it fails

## Exercises

**1. Peek by hand.** Two equal halves give $z_1 = 1.5$ and $z_2 = 1.6$. Who reports a win, the peeker or the patient team? (Answer: at half time 1.5 is below 1.96, so nobody stops. Together: $3.1/\sqrt 2 = 2.19$. Both report a win at the end. The peeker wins whenever the patient team does, and sometimes when it should not.)

**2. Is the split fine?** You planned 90/10 and got 9,150 and 1,100. (Answer: 10,250 people, so you expected 9,225 and 1,025. $75^2/9225 + 75^2/1025 = 0.61 + 5.49 = 6.10$. That is $p = 0.014$. It is odd, but not under 0.001: look into it.)

**3. Benjamini-Hochberg.** Five p-values: 0.004, 0.012, 0.035, 0.038, 0.60. Which do you keep at 5%? And with Bonferroni? (Answer: the limits are 0.01, 0.02, 0.03, 0.04, 0.05. The third fails and the fourth passes, so keep the first four. Bonferroni needs 0.01 and keeps one.)

**4. Untrustworthy A/A.** Your system has run 200 A/A tests, one look each, and 24 had $p < 0.05$. Is that luck? (Answer: you expect 10, with a standard deviation of $\sqrt{200 \times 0.05 \times 0.95} = 3.1$. 24 is 4.5 of those too many. A likely cause is counting visits as if they were people, see lesson 4.28.)

**5. Harder.** Add a rule to the lab that peeks 20 times, but only from look 10 onwards, always at 1.96. Before you run it, guess if its false alarms are closer to those of 10 looks or of 20.

## Check yourself

<details>
<summary>May you look at a running test?</summary>

Yes, for harm and for a broken split. To *claim a win* early, you need limits that were planned for it, or an always-valid method.
</details>

<details>
<summary>The split check fails, but the result is just what everyone hoped for. What now?</summary>

Do not report it. The people who are missing are probably not random, and they alone can create such a result. Find the leak and start again.
</details>

<details>
<summary>What is the difference between what Bonferroni and Benjamini-Hochberg promise?</summary>

Bonferroni limits the chance of even one false win. Benjamini-Hochberg limits the expected share of false ones among the wins you keep, so it allows some, and finds more real effects.
</details>

<details>
<summary>A test at p = 0.06 is extended by one week, and ends at p = 0.04. Is that a win at the 5% level?</summary>

No. The extension depended on the result, so this was a second look. Two looks at 1.96 give more than 5% false alarms.
</details>

## Summary

- 5% holds for one look at one number. Two looks make it 8.3%, five make it 14.2%, and 20 separate metrics make it 64%.
- Plan your looks. O'Brien-Fleming limits cost little and still allow an early stop for something dramatic.
- Name one main metric. For the others, use Benjamini-Hochberg to screen, and Bonferroni when one false win is expensive.
- Check the split first. If it is broken, the result is not "slightly off", it is unusable.
- If people share something, randomise cities or blocks of time. A test inside one group can show too much or too little.
- A segment that won is an idea for the next test.

**Next: [4.31 Project 3: Which Bookings Will Fall Through?](31-project-hotel-bookings.md)** You can build a table, repair a model and read a test. Two hotels lose money on bookings that fall through, and now you do all three for them.

## Further reading

- Evan Miller, [*How Not To Run an A/B Test*](https://www.evanmiller.org/how-not-to-run-an-ab-test.html) (2010). A short, clear page on peeking.
- Johari, Pekelis and Walsh, [*Always Valid Inference: Bringing Sequential Analysis to A/B Testing*](https://arxiv.org/abs/1512.04922) (2015). The theory behind live dashboards.
- Fabijan et al., [*Diagnosing Sample Ratio Mismatch in Online Controlled Experiments*](https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf) (2019).
