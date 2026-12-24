# 4.37 Bandits: Learn While You Choose

A shop has three banners for a sale that lasts one week. An A/B test would show each banner to a third of the visitors. When it has an answer, the sale is almost over, and most visitors have seen a banner that was not the best.

Could we move visitors to the better banner while we are still learning? A method that does this is called a **bandit**. The name comes from slot machines, once called one-armed bandits.

By the end you will be able to:

- measure the price of learning, called regret, by hand
- explain why always taking the best so far can fail for ever
- build epsilon-greedy, UCB and Thompson sampling, and say what each one assumes
- choose a banner per kind of visitor
- decide between a bandit and an A/B test
- estimate from old logs what a new rule would have earned

**You need:** [4.28](../intermediate/28-designing-an-ab-test.md) to [4.30](../intermediate/30-ab-test-traps.md) (A/B tests) and [4.35](35-uplift.md) (the value of a policy). Section 5 uses the belief about a rate from [lesson 4.36](36-bayesian-models.md). **Time:** about 2.5 hours with the lab.

The code is in [`code/bandit_lab.py`](../code/bandit_lab.py).

## 1. The price of learning

An **arm** is one of the choices, here a banner. A **round** is one visitor. The **reward** is what we get, here 1 for a click and 0 for none. We only see the reward of the arm we showed. What the other banners would have done stays unknown, as in [lesson 4.27](../intermediate/27-predicting-is-not-changing.md).

Say the true click rates are 0.05 for A, 0.04 for B and 0.02 for C. We do not know them.

**By hand.** We show each banner to 1,000 visitors. We expect $50 + 40 + 20 = 110$ clicks. Had we shown A to all 3,000, we would expect 150. The 40 missing clicks are the **regret**. We can also count them per arm: the gap to the best arm, times how often we showed it.

$$
\text{regret} = \sum_{\text{arms}} \Delta_a \, n_a = 0 \times 1000 + 0.01 \times 1000 + 0.03 \times 1000 = 40
$$

Here $\Delta_a$ is the gap and $n_a$ the number of times shown. In real life you never know the regret, because you do not know the best arm. It is a tool for comparing methods in a simulation.

## 2. The simple method: take the best so far

**Greedy** shows each arm once and then always the arm with the best mean. Take two arms with true rates 0.6 and 0.5.

- A is tried once and fails. The chance is 0.4.
- B is tried once and succeeds. The chance is 0.5.

This happens with a chance of $0.4 \times 0.5 = 0.2$. Now A has the mean 0. B's mean can fall, but after one success it can never reach 0. So greedy shows B **for ever**, and loses 0.1 per visitor. After 100,000 visitors that is 10,000 clicks, because of one unlucky visitor.

Greedy never goes back to check. A wrong *high* opinion corrects itself, because we keep showing that arm. A wrong *low* one never does.

So a good method must both **exploit**, which means use what it knows, and **explore**, which means try what it is unsure about.

## 3. Epsilon-greedy: explore a little, always

With a small chance $\varepsilon$, show a random arm. Otherwise show the best so far. (Lesson [5.13](../../05-deep-learning-vision-rl/beginner/13-q-learning.md) uses the same rule to train an agent.)

**By hand.** With $\varepsilon = 0.1$ and our three banners, a random visitor costs on average $(0 + 0.01 + 0.03)/3 = 0.0133$ clicks. In 1,000 rounds there are 100 random visitors, so we lose 1.33 clicks per 1,000 rounds. It is not much, but it goes on for ever, also when we have long been sure.

Also, the random tries are spread evenly. C gets as many as B, even after 5,000 views have shown that C is poor.

You can lower $\varepsilon$ over time, but too fast and you are back at greedy. The next two methods get the right pace from the data.

## 4. UCB: give every arm the benefit of the doubt

Write down, for each arm, not the mean but the **highest rate that is still believable**. Then show the arm where this number is largest. This is called an **upper confidence bound**, UCB.

An arm gets a high number either because it is good, or because we know little about it. Both are reasons to show it.

How high is still believable? For rewards between 0 and 1, Hoeffding's inequality says that the chance of the true rate lying more than $w$ above the mean of $n$ tries is at most $e^{-2nw^2}$. UCB1 wants this chance to shrink as $t^{-4}$ in round $t$. Solve $e^{-2nw^2} = t^{-4}$:

$$
2nw^2 = 4 \ln t \quad\Rightarrow\quad w = \sqrt{\frac{2 \ln t}{n}}
$$

**By hand.** After $t = 100$ rounds, $\ln 100 = 4.605$.

- A was shown 70 times, with mean 0.60. Its doubt is $\sqrt{9.21/70} = 0.363$, and its score is 0.963.
- B was shown 30 times, with mean 0.50. Its doubt is $\sqrt{9.21/30} = 0.554$, and its score is 1.054.

![Two bars: A has the better mean, B has the larger mean plus doubt](../images/guess-plus-doubt.svg)

So B is shown next. Its $n$ grows and its doubt shrinks. Meanwhile $\ln t$ grows slowly, so an arm that was left alone is tried again one day. This avoids the trap of section 2.

### How often is a bad arm shown?

If all the bounds hold, a bad arm's mean is at most its true rate plus $w$. Its score is then at most its true rate plus $2w$. The best arm's score is at least its true rate. So the bad arm can win only while $2w$ is at least the gap $\Delta$:

$$
2\sqrt{\frac{2 \ln t}{n}} \ge \Delta \quad\Rightarrow\quad n \le \frac{8 \ln t}{\Delta^2}
$$

Every show costs $\Delta$, so the regret of this arm is at most about $8 \ln t / \Delta$. It grows only with the *logarithm* of time. The full proof is in [Auer, Cesa-Bianchi and Fischer](https://homes.di.unimi.it/~cesabian/Pubblicazioni/ml-02.pdf), with the same 8.

**Now put in our numbers.** For B the gap is 0.01. After 20,000 visitors, $8 \times 9.903 / 0.0001$ is about 792,000 shows. That is far more than all our visitors, so the limit promises nothing yet. UCB1 assumes nothing except rewards between 0 and 1, so it must allow for much more noise than clicks at 5% have. For small click rates it explores far too much.

## 5. Thompson sampling: act on one possible world

Keep a full belief about each rate, and not only a mean. Lesson 4.36 shows how: start from Beta(1, 1), where every rate is equally likely. After $s$ clicks and $f$ views without a click, the belief is Beta($1 + s$, $1 + f$).

**Thompson sampling** then does this for each visitor:

1. Draw one rate at random from each arm's belief.
2. Show the arm with the largest draw.
3. Update that arm's belief with the result.

```python
def thompson(wins, shown, t, rng):
    return rng.beta(1 + wins, 1 + shown - wins).argmax(axis=1)
```

There is no dial for exploring. If two beliefs overlap a lot, the draws often swap places and both arms are shown. When they have moved apart, the worse arm hardly ever wins. Each arm is shown as often as we believe that it is the best one.

**By hand.** Take the trap of section 2. A failed once, so its belief is Beta(1, 2) with mean $1/3$. B has not been shown, so its belief is Beta(1, 1), any rate from 0 to 1 with equal chance. How often does A's draw win? If A's draw is $a$, then B's draw is below it with chance exactly $a$. So on average A wins with a chance equal to its mean, $1/3$. One failure makes A less likely but does not rule it out.

[Chapelle and Li](https://papers.nips.cc/paper_files/paper/2011/hash/e53a0a2978c28872a4505bdb51db06dc-Abstract.html) compared Thompson sampling with other methods on simulated and real data. They found it very competitive. It fits clicks better than UCB1, because the Beta belief knows that a rate near 5% has little noise. **Start with it** when the reward is yes or no.

## 6. A different banner for different people

Phone users may like another banner than computer users.

| | Banner A | Banner B |
|---|---|---|
| Phone | 0.06 | 0.02 |
| Computer | 0.02 | 0.05 |

If half the visitors use a phone, the best single banner is A, with $(0.06 + 0.02)/2 = 0.04$. Choosing by device gives $(0.06 + 0.05)/2 = 0.055$. A bandit that ignores the device can never get past 0.04.

A bandit that uses what it knows about the visitor is called a **contextual bandit**. The simplest one runs a separate bandit for each group. That works for two groups. With device, country, hour and age there are thousands, and each has to learn from zero.

### Share between groups with a model

**LinUCB** ([Li and others](https://arxiv.org/abs/1003.0146)) uses one ridge regression per arm ([lesson 4.7](../beginner/07-overfitting-and-regularization.md)). The visitor is a vector $x$. The score is again a guess plus a doubt:

$$
\text{score} = x^\top \theta + \alpha \sqrt{x^\top A^{-1} x},
\qquad A = I + \sum x x^\top, \quad \theta = A^{-1} \sum r\,x
$$

The sums go over the past visitors who saw this arm, and $r$ is the reward.

**By hand**, with a single feature. The arm was shown once, for $x = 2$, with reward 2. Then $A = 1 + 2^2 = 5$ and $\theta = 4/5 = 0.8$. Take $\alpha = 1$.

- A new visitor with $x = 1$: guess 0.8, doubt $\sqrt{1/5} = 0.447$.
- A new visitor with $x = 3$: guess 2.4, doubt $\sqrt{9/5} = 1.342$.

The second visitor lies further from what we have seen, so the doubt is larger. (The class `LinUCB` in the script does this for many features.)

### The link to uplift

In lesson 4.35 we asked who should get a voucher. That is a bandit with two arms: *send* and *do not send*. Make the reward the money: value of the sale minus the cost of the voucher. If "do nothing" is not among the arms, the bandit will find the best voucher and never notice that no voucher would be better.

## 7. A bandit or an A/B test?

They answer different questions. The test asks "how much better is it, and how sure are we?" The bandit asks "what should I show now?"

**The cost of a test, by hand.** Our sale has 20,000 visitors. We test for 6,000, so 2,000 per banner, and then show the winner. The test loses $2{,}000 \times 0.01 + 2{,}000 \times 0.03 = 80$ clicks. It may also pick the wrong banner. The standard error of A minus B is $\sqrt{(0.0475 + 0.0384)/2{,}000} = 0.0066$, so the true gap of 0.01 is about 1.5 standard errors, and B wins by luck in about 6% of the tests. That costs $0.06 \times 0.01 \times 14{,}000$, about 9 clicks more. In total we lose about 89 of 1,000 possible clicks.

If the winner then stays for a million visitors, 80 clicks are nothing. What matters is to choose well.

| | A/B test | Bandit |
|---|---|---|
| The choice lives | for months | for days, or arms come and go |
| You need | a size of the effect with a range | the best result along the way |
| The result comes | days or weeks later is fine | soon |
| Several metrics | natural | must become one reward |

News headlines, short campaigns and hundreds of variants suit a bandit. A new checkout page, a price or anything that is hard to undo needs a test.

### Why the bandit's own numbers mislead

You cannot read a bandit's click rates as if it had been a test, for two reasons.

**Unlucky arms stay unlucky.** Take an arm with a true rate of 0.5 and this rule: try it once, and try it a second time only if it worked.

- Fails at once, chance $1/2$: measured rate 0.
- Works, then fails, chance $1/4$: 0.5.
- Works twice, chance $1/4$: 1.

The average measured rate is $0 + 0.125 + 0.25 = 0.375$, not 0.5. A bad start is never repaired. [Nie and others](https://arxiv.org/abs/1708.01977) show that this pull downwards is general for data collected in such a way.

**The mix changes over time.** Suppose A and B are *equally good*: 4% on weekdays and 8% at the weekend. On weekdays each gets 1,000 visitors. Then the bandit leans towards B, by luck, and at the weekend A gets 200 and B gets 1,800.

- A: $(40 + 16)/1{,}200 = 4.7\%$
- B: $(40 + 144)/2{,}800 = 6.6\%$

B looks much better and is not. It is Simpson's paradox from lesson 4.30, and here the bandit *caused* it.

The usual repair is to keep a small share of visitors, say 10%, outside the bandit, with equal shares for all arms at all times. That group gives you clean numbers.

## 8. When the answer comes late

A click takes seconds, but a purchase may take days.

**Not yet is not no.** Suppose 10% of the people who see an offer buy, and 4 in 10 buyers do so on the first day. If you count everyone else as a "no" tonight, a new offer shows $0.10 \times 0.4 = 4\%$. An old offer with a true rate of 8% shows nearly its full 8%. The better, newer offer looks half as good and is dropped. So fix a waiting time, for example 7 days, and count a visitor as shown only when that time is over.

**Decisions without news.** While you wait, nothing changes. UCB has no randomness, so it shows nearly everyone the same arm until the next result arrives. Thompson sampling draws again for each visitor and keeps spreading its choices, even if you update the beliefs only once an hour.

**When the world moves.** Beliefs from a million old visitors take very long to change. If tastes shift, forget on purpose: multiply all counts by, say, 0.99 every day. The total then settles at about $1/(1 - 0.99) = 100$ days of data.

## 9. Test a new rule on old logs

Can last month's log tell you what a new rule would have earned? In lesson 4.35 we did this with a 50/50 test: `policy_scores` counted each matching person twice. With uneven chances, each match counts one over its **own** chance:

$$
\hat V = \frac{1}{n} \sum_i \frac{\mathbf{1}\{\text{shown}_i = \text{wanted}_i\}\; r_i}{p_i}
$$

This is called **inverse propensity scoring**, IPS. Here $p_i$ is the chance that the *old* system had of showing what it showed.

**By hand.**

| Visitor | Shown | Chance | Click | New rule wants | Term |
|---|---|---|---|---|---|
| 1 | A | 0.8 | 1 | A | $1/0.8 = 1.25$ |
| 2 | A | 0.8 | 0 | B | 0 |
| 3 | B | 0.2 | 1 | B | $1/0.2 = 5$ |
| 4 | B | 0.2 | 0 | A | 0 |

The estimate is $6.25/4 = 1.56$ clicks per visitor, which is impossible. The method is right on average, but with few rows and small chances it is wild.

How many rows do we really have? A common measure is $(\sum w)^2 / \sum w^2$ over the weights of the matches: $6.25^2/(1.25^2 + 5^2) = 39.06/26.56 = 1.5$. Print this number beside every such estimate.

**Do not simply average the matching rows.** Suppose 70% of visitors use a phone and the old system showed A to 90% of everybody. The new rule wants A for phones (rate 0.06) and B for computers (rate 0.15). Its true value is $0.7 \times 0.06 + 0.3 \times 0.15 = 0.087$. Among the matches, $0.7 \times 0.9 = 0.63$ of all visitors are phones and only $0.3 \times 0.1 = 0.03$ are computers. Their plain average is $(0.63 \times 0.06 + 0.03 \times 0.15)/0.66 = 0.064$. Few computers were shown B, so they hardly count.

**Doubly robust** ([Dudík and others](https://arxiv.org/abs/1103.4601)) adds a model. Take the model's prediction for the wanted arm. If that arm was shown, add the model's miss divided by $p$. Say the model predicts 0.10, the visitor clicked and $p = 0.2$. The term is $0.10 + (1 - 0.10)/0.2 = 4.6$. Without a match, the term is just the prediction. The average comes out right if *either* the model *or* the chances are right.

What the log needs:

- **The chance, written down when the choice was made.** You cannot work it out later. For Thompson sampling it has no simple formula, so draw 1,000 times and count. [Lesson 11.11](../../11-system-design/intermediate/11-learning-from-clicks.md) lists the rest.
- **Some chance for every arm.** If B was never shown to computers, no formula can say how it would have done. Greedy and UCB make choices without chance, so their logs cannot be used this way. A floor, such as 2% for each arm, keeps the log useful.

Use the estimate to choose which rule deserves a live test. It does not replace the test.

## 10. The lab

The visitors are made up, so we know the true rates and can count the regret. Each method runs 200 times with 20,000 visitors.

> Run it yourself: `python code/bandit_lab.py check`, then `python code/bandit_lab.py` (less than a minute)

**1. Regret.** You see the mean and the range that holds 80% of the runs. The baseline is equal shares for ever.

- *Greedy:* look at the range, not at the mean. If it is very wide, some runs fell into the trap of section 2 and others were lucky.
- *Test, then the winner:* compare the mean with the 89 of section 7.
- *UCB1:* section 4 predicts trouble. How close is it to equal shares?
- *Thompson:* see whether its whole range lies below the test's mean.

**2. Measured rates.** The mean measured rate of each banner, beside the truth. The banners that were dropped early should be measured too low.

**3. Two groups.** The gap between "blind" and "one per group" is the value of knowing the device.

**4. Late clicks.** Each click arrives 2,000 visitors late. Compare each method with its own line in part 1. While greedy waits for the first news it must choose at random, so the delay gives it a free test. The last line counts late clicks as "no", the mistake of section 8.

**5. The old log.** Three estimates of the new rule, beside its true value of 0.087. The plain average should miss it. For the other two, see whether the range holds the truth, and which range is narrower.

**What the lab leaves out.** Rates never change here, and visitors do not influence each other.

## 11. The tools people use

For trying out ideas, [MABWiser](https://fidelity.github.io/mabwiser/quick.html) has all the methods of this lesson:

```python
from mabwiser.mab import MAB, LearningPolicy

bandit = MAB(arms=["A", "B", "C"], learning_policy=LearningPolicy.ThompsonSampling())
bandit.fit(decisions=shown, rewards=clicks)          # what was shown, and 0 or 1
arm = bandit.predict()
bandit.partial_fit(decisions=[arm], rewards=[1])     # one more result
```

`LearningPolicy.LinUCB(alpha=1.0)` also takes `contexts`. This snippet has not been run. The newest release on PyPI was 2.7.4, from August 2024 (checked 2026-12-23).

[Vowpal Wabbit](https://vowpalwabbit.org/docs/vowpal_wabbit/python/latest/tutorials/python_Contextual_bandits_and_Vowpal_Wabbit.html) is made for contextual bandits with many features (release 9.11.9 in September 2026). Each training row carries `action:cost:probability`, so it asks for exactly the chance of section 9. Note the word *cost*: it wants small numbers, so a click is -1 and not 1.

For a few banners, you need neither: the function of section 5 and two counts per arm are enough.

## 12. Where it breaks

**The reward is not the goal.** A bandit pushes hard towards whatever you count. If you count clicks, the loudest banner wins. Choose the reward with care, as in lesson 4.28, and watch guardrails too.

**The choice changes the future.** A bandit assumes that today's choice does not affect tomorrow's visitor. If too many offers tire people out, that is false. Then you need the methods of [lesson 5.12](../../05-deep-learning-vision-rl/beginner/12-values-and-bellman.md).

**Exploring on people.** Every try is a real person who gets something that may be worse. For a banner that is fine. For credit, health or safety, it needs a review and strict limits.

## Exercises

**1. Regret.** The rates are 0.10, 0.08 and 0.03. The arms were shown 700, 200 and 100 times. What is the regret, and what would equal shares have cost? (Answer: $200 \times 0.02 + 100 \times 0.07 = 11$. Equal shares: $333.3 \times 0.09 = 30$.)

**2. UCB by hand.** At $t = 200$ ($\ln 200 = 5.298$), A was shown 150 times with mean 0.40, and B 50 times with mean 0.25. Which is next? (Answer: A scores $0.40 + \sqrt{10.597/150} = 0.666$. B scores $0.25 + \sqrt{10.597/50} = 0.710$. B is next.)

**3. Old log.** Use the table of section 9. A second rule always wants A. What does IPS say, and what do you get if you divide by the sum of the matching weights instead of by 4? (Answer: rows 1 and 2 match, so $1.25/4 = 0.31$. The weights sum to 2.5, so $1.25/2.5 = 0.5$. The second version can never leave the range from 0 to 1.)

**4. Choose.** A team wants to use a bandit to pick between two prices for a yearly subscription. Name two reasons against it. (Answer: the result that matters, whether people stay after a year, comes far too late. The price will live for a long time, so the size of the effect matters more than sales lost in the test.)

**5. Harder.** Let banners A and C swap their rates after 10,000 rounds, and add a version of Thompson sampling that multiplies all counts by a factor just below 1 in each round. Compare factors such as 0.9999 and 0.999. (Hint: the memory is about 1 divided by 1 minus the factor, so 10,000 and 1,000 rounds. A short memory reacts faster, and explores more.)

## Check yourself

<details>
<summary>After a week with a bandit, B shows 6.6% and A shows 4.7%. May you report that B is better by 1.9 points?</summary>

No. The shares changed over time, so the two groups saw different days, and an arm that was dropped early is measured too low. Use a group with fixed equal shares, or weights from logged chances.
</details>

## Summary

- Regret is the gap to the best arm times how often you showed the other one. A good method shows bad arms less and less.
- Greedy can get stuck. Epsilon-greedy explores blindly, UCB explores where the doubt is large, and Thompson sampling shows each arm as often as it may be the best.
- With information about the visitor, choose per visitor, and include "do nothing" as an arm.
- Use an A/B test for a choice that lives long and needs a number. Use a bandit when the choice is short-lived and the result comes quickly.
- Log the chance of every choice. Then old data can judge new rules, within wide limits.

**Next: [4.38 Deep Learning for Forecasts](38-deep-learning-for-forecasts.md).** One more tool, for one special case: thousands of related series. It needs lessons 5.2 to 5.6, and nothing later in this course needs it. You may go straight on to lesson 4.40 and come back.

## Further reading

- Russo, Van Roy, Kazerouni, Osband and Wen, [*A Tutorial on Thompson Sampling*](https://arxiv.org/abs/1707.02038). Also covers a changing world.
- Li, Chu, Langford and Wang, [*Unbiased Offline Evaluation of Contextual-bandit-based News Article Recommendation Algorithms*](https://arxiv.org/abs/1003.5956). How to replay a whole learning method on a random log.
