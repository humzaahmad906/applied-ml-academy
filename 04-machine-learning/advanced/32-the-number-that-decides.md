# 4.32 The Number That Decides

An example team launched seven changes this year. Each one won its A/B test. The seven gains add up to about 17%.

At the end of the year the shop takes about 3.5% more orders than at the start.

Nobody lied, and no test was broken. The team chose a number, chose the winners by that number, and then added up the winners. This lesson is about choosing the number, and about what you may say once it has chosen for you.

By the end you will be able to:

- separate the goal, the deciding number, the guardrails and the offline score
- check with past tests whether a fast number may stand for a slow goal
- say why the model with the better AUC can be the worse choice
- write the decision down before the test starts
- correct a sum of wins, and measure the true one

**You need:** A/B tests from lessons [4.28](../intermediate/28-designing-an-ab-test.md) to [4.30](../intermediate/30-ab-test-traps.md), scores and lists from [4.11](../beginner/11-scores-thresholds-rare-classes.md), and decisions from [4.2](../beginner/02-what-a-model-has-to-beat.md). **Time:** about 2.5 hours with the lab.

New here? The shop is on [the page of this level](README.md#the-shop).

The code is in [`code/metrics_lab.py`](../code/metrics_lab.py). Its data is invented, so that we know the truth.

## 1. Four numbers with four jobs

| Number | Its job | Example in the shop |
|---|---|---|
| **Goal** | what the company really wants. Slow and noisy | profit from a customer over a year |
| **Deciding number** | what one test decides on, within weeks | share of customers who come back within 14 days |
| **Guardrails** | what must not get worse | refunds, complaints, waiting time |
| **Offline score** | what a model is chosen by, before any person sees it | AUC, log loss, hits in the first 100 |

Many quarrels about models are quarrels between two of these four.

Google's *Rules of Machine Learning* tells such a story under [rule 39](https://developers.google.com/machine-learning/guides/rules-of-ml) (read on 24 December 2026). Alice adds a feature. The log loss falls, and in the live test more people install apps. Then somebody points out that the number of daily users fell by 5%. The model is not launched. Two numbers said yes, and a third one said no.

So when two people disagree, first ask: *which of the four are you talking about?*

## 2. What makes a number fit to decide?

A deciding number needs four properties:

1. **It moves when the goal moves.** Otherwise you decide about something else.
2. **It moves enough to be seen** with the people you have.
3. **It is ready in time.** A yearly profit is ready in a year.
4. **It is hard to improve without doing good.** Section 10 comes back to this.

The second one is a sum. Lesson 4.28 gave the people per group for an average, $7.849 \times 2\sigma^2/d^2$, so

$$
n = \frac{15.7 \times \text{variance}}{\text{effect}^2}
$$

Suppose a good change gives +0.01 orders per customer, and also brings one more customer in a hundred back.

- **Orders per customer** have a standard deviation of 1.5, so the variance is 2.25. You need $15.7 \times 2.25/0.01^2 = 353{,}250$ people per group.
- **Coming back** has a rate of 40%, so the variance is $0.4 \times 0.6 = 0.24$. You need $15.7 \times 0.24/0.01^2 = 37{,}680$.

The second number needs 9.4 times fewer people. With two groups, one test takes 75,360 people, and the other 706,500 of the shop's million customers. That is why teams like the fast number.

But that is property 2 only. A number that stands for another one is called a **proxy**. Is this one allowed to decide? That is a question about property 1, and you can check it.

## 3. Check the stand-in with past tests

Take old tests in which you know both numbers: the fast one from the first weeks, and the slow one from much later. Eight of them, as an example:

| Test | Fast | Slow |
|---|---|---|
| 1 | +2.0 | +1.0 |
| 2 | +1.5 | +0.8 |
| 3 | +1.0 | -0.2 |
| 4 | +0.5 | +0.4 |
| 5 | -0.5 | -0.6 |
| 6 | -1.0 | -0.3 |
| 7 | +3.0 | +1.2 |
| 8 | -0.4 | +0.1 |

**How often do they agree?** Both have the same direction in 6 of 8. Only tests 3 and 8 differ.

**What would the fast number have earned?** This is the better question, because it weighs the mistakes. Launch whatever has a positive fast number: tests 1, 2, 3, 4 and 7. They bring $1.0 + 0.8 - 0.2 + 0.4 + 1.2 = 3.2$ of the slow number. The best possible choice also skips test 3 and takes test 8, and brings 3.5. So the fast number would have earned $3.2/3.5 = 91\%$ of what was there.

**Could it be luck?** Suppose the fast number is a coin. The chance that it agrees in six, seven or eight of eight tests is

$$
\frac{28 + 8 + 1}{2^8} = \frac{37}{256} = 14.5\%
$$

That is far too often to call the proxy proven. Keep adding rows to the table.

In code, the check is short:

```python
def proxy_check(fast, slow):
    fast, slow = np.asarray(fast, dtype=float), np.asarray(slow, dtype=float)
    same = int(np.sum(np.sign(fast) == np.sign(slow)))
    return {
        "tests": len(fast),
        "same direction": same,
        "earned": float(slow[fast > 0].sum()),
        "best possible": float(slow[slow > 0].sum()),
        "chance by luck": float(stats.binom.sf(same - 1, len(fast), 0.5)),
    }
```

Two cautions.

**The same people make both numbers.** Suppose a change does nothing, but by luck group B got more keen shoppers. They come back more often in the first weeks, and they spend more over the year. Both numbers go up together. A table of such tests shows a proxy that works, made of pure noise. The repair: split the people of each old test into two random halves. Take the fast number from one half and the slow number from the other. Luck in one half says nothing about luck in the other, so any agreement that remains comes from the changes.

**A proxy belongs to a kind of change.** Eight tests of page layouts say little about a discount. A discount brings people back this month *because* it takes money from later months. Write next to the table which kinds of change are in it.

The best proxy also [depends on the size of the new test](https://arxiv.org/abs/2309.07893). And you can combine several early numbers [into one index](https://www.nber.org/papers/w26463) for a long-term effect. That works if they carry *everything* the change does to the late number. This is the assumption to attack.

**What would change my mind about a proxy?** One expensive disagreement. Six cheap agreements do not pay for one launch that lost a lot.

## 4. The offline score is a proxy too

You choose a model on old rows, long before a test. Its score stands for the deciding number, which stands for the goal.

Take ten customers, sorted by each model, best first. Three of them are a "yes". There is time for **two** calls.

| Place | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Model A | no | no | **yes** | **yes** | **yes** | no | no | no | no | no |
| Model B | **yes** | **yes** | no | no | no | no | no | no | no | **yes** |

AUC counts pairs (lesson 4.11). There are $3 \times 7 = 21$ pairs of a yes and a no.

- **A:** each yes stands before five of the seven no's: 15 of 21, so AUC 0.71.
- **B:** the first two each beat all seven, the last one beats none: 14 of 21, so AUC 0.67.

A has the better AUC. Now make the two calls. A finds nobody, and B finds two.

AUC is not wrong. It answers "how good is the order *everywhere*?", and the desk only uses the top. So choose the offline score that is **closest to the decision**: hits in the first two for a list of two calls, the bill at your threshold when each case is decided alone.

The price: hits among the first two use very few rows, so this score jumps around. If it cannot tell two models apart, let a calmer score such as the log loss choose, and say so.

Then check the offline score as you checked the proxy in section 3. For each model that got a live test, write down the offline gain and the live gain. If a better offline score does not go with a better live result, change the score, not the model. Lesson [10.16](../../10-mlops/intermediate/16-the-model-gate.md), section 9, does this for a series of releases.

## 5. Guardrails

A deciding number says what you want. A guardrail says what you will not pay for it.

**Too many alarms.** You have five guardrails, and each one rings when it is worse at the 5% level. Suppose a change harms nothing, and the five are independent. The chance that at least one rings is

$$
1 - 0.95^5 = 22.6\%
$$

More than one harmless change in five is stopped, and soon people argue every alarm away. Keep the list short.

**Too little evidence.** "Refunds did not rise significantly" can mean that they did not rise, or that the test was too small to see it. So agree on a **margin** before the test, the largest harm you accept: "refunds may rise by at most 0.3 points, and the *whole range* must stay below that". Now a small test has a wide range and fails. Lesson 10.16, section 2, derives this rule and what it costs.

With a range of -0.1 to +0.2 points, the guardrail holds. With -0.2 to +0.5 it does not, although the change may be harmless.

## 6. Decide before you look

You now have a deciding number and guardrails with margins. The combinations are few, so write down all of them:

| Deciding number | Guardrails | We will |
|---|---|---|
| range above zero | all inside the margin | launch |
| range above zero | one reaches past it | not launch, find the cause, test again |
| range includes zero | all inside | not launch, unless the change makes something simpler or cheaper: say what |
| range includes zero | one reaches past it | not launch |
| range below zero | any | stop, and write down what we learned |

The person who decides signs it **before** the test. Not the analyst: the person with the budget.

If the change costs money to keep, replace "zero" in the first rows by the smallest useful effect from lesson 4.28.

Why sign it? Because after the test somebody wants an exception. "Refunds are just over the margin, but look at the orders!" Perhaps the margin is wrong. Then change it for future tests, not for this one.

In the third row, "we keep it, because it removes 2,000 lines of code" is a good reason. "It is slightly positive" is not.

## 7. Ratios lie when the bottom moves

A shop measures orders per visit.

- Before: 100 orders from 1,000 visits, 0.100.
- After: 96 orders from 900 visits, 0.107.

The rate rose by 7%, and the shop has 4% fewer orders. The change drove away 100 visits, mostly of people who only looked.

A ratio has two ways to go up. So divide by something that **the change cannot move**. In a test that is the number of people you assigned: the coin fixed it. Orders per assigned person falls here, as it should. For any other ratio, report the top and the bottom on their own beside it.

The same trap hides in "revenue per active user" and "satisfaction of those who answered".

## 8. Why winners shrink

Back to the seven wins. Give the example team a simple world: **every** change truly brings +0.5%, and the result of each test has a standard error of 1%. (In our shop, a customer spends 20 euros with a standard deviation of 30. A standard error of 1%, or 0.20 euros, takes 45,000 people per group: $30 \times \sqrt{2/45{,}000} = 0.20$. So this is no bad test.)

You launch when the result is above 1.96. The truth is 0.5, so a change needs at least 1.46 of good luck to be launched.

What do the launched ones show on average? For a normal curve, the mean of the part above a cut is known. With $a = 1.96 - 0.5 = 1.46$:

$$
0.5 + \frac{\varphi(a)}{1 - \Phi(a)} = 0.5 + \frac{0.137}{0.072} = 2.4
$$

$\varphi$ is the height of the normal curve at $a$, and $1 - \Phi$ the area to its right.

So seven launches show $7 \times 2.4 = 16.8\%$, and bring $7 \times 0.5 = 3.5\%$. That is our team.

![Seven launched changes: the tests show 2.4 percent on average, each truly brings 0.5](../images/claimed-and-true.svg)

Lesson 4.30 told you that a single winner is exaggerated. What follows is worse: **the errors of the winners all point the same way, so a sum does not cancel them. It collects them.**

The area 0.072 says something else. Only 7% of these tests win, so seven launches took about 97 tests. The other 90 changes were just as good, and were thrown away.

**Three cures.**

1. **Repeat the important ones.** A second test of a launched change was not selected by luck, so its result is fair.
2. **Shrink the estimate.** Suppose your past tests tell you that true effects are around 0.5 and differ by about 0.5 (a standard deviation). Your new result is 2.4 with a standard error of 1. Pull it towards 0.5, with a weight that compares real differences with noise:

$$
w = \frac{0.5^2}{0.5^2 + 1^2} = 0.2 \qquad 0.5 + 0.2 \times (2.4 - 0.5) = 0.88
$$

Tell the owner 0.9%, not 2.4%. Lesson [4.36](36-bayesian-models.md) shows where such a weight comes from.
3. **Measure the sum in one go.** That is the next section.

## 9. A group that gets nothing

"3.5% more than at the start of the year" is a weak measurement too. The market, the season and the prices moved as well. Our example is cleaner than life.

A better way: hold back 5% of the people from **all** changes for half a year. This is a **holdout**. At the end, compare them once with the other 95%.

With 1,000,000 customers, 20 euros each and a standard deviation of 30, half the width of the 95% range is

$$
1.96 \times 30 \times \sqrt{\frac{1}{50{,}000} + \frac{1}{950{,}000}} = 0.27 \text{ euros}
$$

That is 1.35% of 20. A true gain of 3.5% is clearly visible, and a claim of 17% is clearly refuted. You need no correction for winners, because this comparison was not selected.

It also counts what single tests cannot: two changes that each win alone and get in each other's way.

**The price.** 5% of the people wait for good things for half a year. If the changes bring 3.5%, they are worth $50{,}000 \times 20 \times 0.035 = 35{,}000$ euros at most, and less in truth, because the changes arrive one after the other. The old version must also stay alive that long. So set an end date, and never hold back a repair of safety or law.

**When would I not do it?** With few customers. With 20,000 people the range is $\pm 9.5\%$, and you would pay for an answer that says nothing. Then repeat the two launches that matter most.

## 10. A number that is paid for gets gamed

Pay a call centre by calls per hour, and the calls become short. Pay writers by clicks, and the headlines become loud. A model does the same: it finds the cheapest way to raise its score.

For each deciding number, ask: **how could I raise it tomorrow without helping anybody?** For "customers who come back within 14 days", I could split one parcel into two and make them log in to follow it. The answer is your next guardrail: messages to support, or orders per person.

Lesson [11.11](../../11-system-design/intermediate/11-learning-from-clicks.md), section 10, shows a health program that ranked patients by cost and not by illness, and whom that harmed.

## 11. The sheet

One page per number. Here is one for the shop, with example entries:

| | |
|---|---|
| **Name** | Back in 14 days |
| **Exact definition** | Share of *assigned* customers with at least one visit on days 1 to 14 after assignment. Staff accounts are left out |
| **Stands for** | Profit per customer over a year |
| **Evidence** | 8 old tests, 6 with the same direction, 91% of the possible gain. Page changes only, no discounts |
| **Guardrails** | Refunds (+0.3 points at most), orders per assigned customer |
| **How to game it** | Reasons to log in that help nobody |
| **Owner** | One name |
| **Next check** | In six months, or after five new tests |

"Exact definition" takes the longest. Who counts, what counts as a visit, from which hour?

This page is what a senior person leaves behind. Models are replaced more often than numbers.

## 12. The lab: a year whose truth we know

> Run it yourself: `python code/metrics_lab.py check`

This repeats the main sums above and stops at the first one that does not hold.

> Run it yourself: `python code/metrics_lab.py`

This plays 200 tests in two worlds. In the first, every change brings 0.5%. In the second, half the changes bring 1% and the others nothing. Before you run it, write down for each world which share of the claimed sum you expect to be true.

How to read it:

- **Claimed sum against true sum.** In the first world the claimed mean should be near 2.4, with some luck, because there are few launches.
- **Launched, does nothing.** Only the second world can have these. Expect about $100 \times 0.025 = 2.5$, beside about $100 \times 0.17 = 17$ that work.
- **True mean.** If it is higher in the second world, the tests did some choosing there: launched changes are better than the average change.

> Run it yourself: `python code/metrics_lab.py holdout`

The same two years, with 5% held back. Compare three lines: the sum of the wins, the group held back, and the truth. If the truth lies inside the range of the holdout, the method did its job. In one year of twenty it will not. The claimed sum should lie far outside it. The script simply adds the effects, so it cannot show changes that disturb each other.

## 13. Where it breaks

- **The number is changed in the middle of the test.** "Orders look flat, let us use visits." Now luck chooses the number too.
- **Everybody has a favourite.** With ten numbers on the page, one is often green. One decides. The others may give ideas.
- **The number is right for other people.** "Orders in the first week" works for new customers. For old customers it measures habit.
- **The proxy was checked three years ago.** The product, the prices and the customers have changed. That is why the sheet has a date.

## Exercises

**1. By hand.** Spending per person has a standard deviation of 30. How many people per group do you need for an effect of 0.60? (Answer: $15.7 \times 900/0.36 = 39{,}250$.)

**2. Good or bad?** A test has the same number of people in both groups. The old page: 480 orders from 6,000 visits. The new page: 500 orders from 6,900 visits. (Answer: the rate falls from 0.080 to 0.072, but there are 20 more orders. The new page brought more visits. Decide on orders per assigned person, with a range: 20 more of 480 may well be luck.)

**3. Your answer?** "Six of eight past tests agree, so the proxy is proven." (Answer: a coin does that in 14.5% of cases. Ask how much the fast number would have earned, which kinds of change are in the table, and whether both numbers came from the same people. Then collect more tests.)

**4. Winners.** The true effect is 1, the standard error is 1, and you launch above 1.96. What do the launched tests show on average? Is the exaggeration larger or smaller than for a true effect of 0.5? (Answer: $a = 0.96$, so $1 + 0.252/0.169 = 2.5$, which is 2.5 times the truth. For 0.5 it was 2.4, almost five times the truth. The smaller the true effect, the larger the lie.)

**5. Harder.** You may hold back only 1% of the 1,000,000 customers. Can you see a gain of 3.5%? (Answer: $1.96 \times 30 \times \sqrt{1/10{,}000 + 1/990{,}000} = 0.59$ euros, or 3.0%. The standard error is 1.5%, so 3.5% is 2.3 of them. The range excludes zero in about 64% of cases. You will often see something, and rarely know how much. With 5% the range was 1.35%.)

## Check yourself

<details>
<summary>What is the difference between the deciding number and the goal?</summary>

The goal is what the company wants, and it is slow and noisy. The deciding number is ready within weeks and stands for the goal. That it does so is a claim, and it needs evidence.
</details>

<details>
<summary>A proxy agreed with the slow number in most old tests. Why may that still be noise?</summary>

Both numbers come from the same people. Lucky groups raise both, also when the change does nothing. Take the fast number from one half of the people and the slow one from the other.
</details>

<details>
<summary>Why does adding up the wins of a year give too much?</summary>

You kept the results that were high, and part of "high" was luck. Those errors all point upwards, so they add up and do not cancel.
</details>

## Summary

- Goal, deciding number, guardrails and offline score have four different jobs. Ask first which one a quarrel is about.
- A fast number may decide only if past tests show that it leads to the slow one. Count what it would have earned, not only how often it agreed.
- Choose the offline score closest to the decision, and check it against live results.
- Sign the table of decisions before the test, with a margin for each guardrail, and divide by people you assigned.
- Winners shrink. Repeat them, shrink them, or hold back a group and measure the sum once.

**Next: [4.33 Causes Without an Experiment](33-causes-without-an-experiment.md).** With the right number and a fair coin, the answer is clear. Sometimes you cannot flip a coin at all. We look at what can still be said, and at what you have to assume to say it.

## Further reading

- Google, [*Rules of Machine Learning*](https://developers.google.com/machine-learning/guides/rules-of-ml). Rule 13 on a simple first goal, and rule 39 on launch decisions.
- Tripuraneni et al., [*Choosing a Proxy Metric from Past Experiments*](https://arxiv.org/abs/2309.07893) (2023).
- Athey, Chetty, Imbens and Kang, [*The Surrogate Index*](https://www.nber.org/papers/w26463) (2019). Several early outcomes together, and what must be true for that to work.
