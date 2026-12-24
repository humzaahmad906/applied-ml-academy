# 11.13 Design Case: Payment Fraud, and Why Ads Need True Probabilities

A payment company trains a new fraud model. On the test set it sorts payments better than the old one. It goes live, and within a month the losses from fraud go *up*.

Nothing is wrong with the order of the scores. But the new model was trained on fresh data, and most customers had not yet reported their stolen cards. So it learned that fraud is rarer than it is. It says 2% where the truth is 5%, and the system lets the payment through.

This is an example, but the trap is real. In lesson 11.12 only the order of the scores mattered. Here the number itself decides, so it has to be true.

By the end you will be able to:

- turn costs into a rule with three actions: allow, check, block
- say what to do when more payments need checking than people can check
- find and repair probabilities that are wrong because labels arrive late
- plan for the hour in which the model is not there
- explain why an ad auction breaks when click predictions are wrong

**You need:** lessons [11.4](../beginner/04-sums-on-paper.md) and [11.7](../beginner/07-when-parts-fail.md), and from course 4 lesson 4.11 (Scores, thresholds and rare classes) and lesson 4.12 (Can you trust the probability?). **Time:** about 2 hours with the lab.

The code is [`code/fraud_case.py`](../code/fraud_case.py). The company, its costs and its machine speeds are examples.

## 1. The request

> "Fraud is eating our margin. Build an AI that stops it. But do not annoy good customers, and the payment must not get slower."

## 2. Questions and assumed answers

| Question | Assumed answer |
|---|---|
| What does a missed fraud cost? | \$80 on average: we pay the money back |
| What does it cost to block a good customer? | \$5: a lost sale now and then, and a support call |
| Is there anything between yes and no? | Yes. The payment is held and a person checks it, for \$2 |
| How many people can check? | 20, with 160 checks a day each. The \$2 includes their pay |
| How fast must we answer? | 100 ms for allow, hold or block |
| When do we learn the truth? | When the customer complains. Often weeks later |
| Must we explain a block? | Yes, to our own support team |

Nobody will know the number in the second row. Ask for a low, a middle and a high value, and see if the design changes.

Holding a payment works for an online order, because the parcel can wait. In a shop, "check" would mean asking the customer to confirm in their bank's app.

## 3. The load

Ten million payments a day are 116 a second. We plan for three times that, 347 a second. About 0.1% are fraud: 10,000 a day. Without any protection they cost $10{,}000 \times 80 = \$800{,}000$ a day.

## 4. The sums

### Two actions

Let $p$ be the chance that a payment is fraud. Allowing it costs $80p$ on average. Blocking it costs $5(1-p)$, because we only pay if the customer was good. Block when that is cheaper:

$$
5(1-p) < 80p \quad\Rightarrow\quad p > \frac{5}{85} = 5.9\%
$$

Not 50%. One missed fraud costs as much as 16 blocked good customers.

### Three actions

A check costs \$2, whatever $p$ is. For now, say the reviewer is always right.

- Check in place of allow when $80p > 2$, so above $2/80 = 2.5\%$.
- Block in place of check when $5(1-p) < 2$, so above $60\%$.

| Chance of fraud | Allow | Check | Block | Cheapest |
|---|---|---|---|---|
| 1% | \$0.80 | \$2 | \$4.95 | Allow |
| 10% | \$8 | \$2 | \$4.50 | Check |
| 70% | \$56 | \$2 | \$1.50 | Block |

![Expected cost of the three actions against the chance of fraud](../images/three-actions.svg)

Automatic blocking moves from 5.9% up to 60%.

### A reviewer who makes mistakes

Now the reviewer sees only a share $r$ of the frauds. A check costs $2 + (1-r)\,80p$. With $r = 0.8$ that is $2 + 16p$:

- against allow: $80p > 2 + 16p$, so $p > 2/64 = 3.1\%$
- against block: $5(1-p) < 2 + 16p$, so $p > 3/21 = 14.3\%$

The lower limit hardly moves. The upper one falls from 60% to 14.3%. So if you do one measurement in this whole project, find out how often your reviewers are right. Mix some known cases into their queue.

### The amount matters

\$80 is an average. If the payment is $a$ dollars, the lower limit is $2/a$: 10% for a \$20 payment, 0.2% for a \$1,000 one. The model gives $p$, the payment gives $a$, and the decision uses both.

### What a real model does

Suppose the model catches 80% of the fraud and raises a false alarm on 0.5% of good payments.

- Fraud caught: $10{,}000 \times 0.8 = 8{,}000$
- False alarms: $9{,}990{,}000 \times 0.005 = 49{,}950$
- Alarms that are right: $8{,}000 / 57{,}950 = 13.8\%$

Now compare what we could do with those 57,950 alarms. Each row includes the 2,000 missed frauds, \$160,000.

| Do this with every alarm | Extra cost | Total a day |
|---|---|---|
| Nothing at all, no model | | \$800,000 |
| Block | $49{,}950 \times 5 = \$249{,}750$ | \$409,750 |
| Check | $57{,}950 \times 2 = \$115{,}900$ | \$275,900 |

Blocking saves about half the money. Of the rest, the good customers we block cost more than the fraud we miss.

Checking is better still, but $57{,}950 / 160 = 362.2$, so it needs 363 people. We have 20.

### Machines are the small part

- **Scoring.** With 500 payments a second for one machine (example), 60% use and a spare: $347 / 300 = 1.2$, so 2, plus 1 is 3 machines. At \$1 an hour, \$2,190 a month.
- **Counters.** 40 million cards with 30 counters of 8 bytes: 9.6 GB, before the overhead of the store.
- **Records.** 10 million payments of 2 KB are 20 GB a day. Two years in three copies are 43.8 TB.
- **People.** 3,200 checks at \$2 are \$6,400 a day, about \$192,000 in 30 days.

The people cost almost 90 times as much as the scoring machines. So the main design question is which 3,200 payments they look at.

## 5. When the queue is full

The usual answer is to sort by score and take the top. That is wrong here. A payment at 90% is not worth a check, because blocking it costs only 50 cents.

Ask what a check **saves**, compared with the best we could do without it. Below 5.9% we would allow, so it saves $80p - 2$. Above it we would block, so it saves $5(1-p) - 2$.

| Chance of fraud | 2.5% | 4% | 5.9% | 20% | 40% | 60% |
|---|---|---|---|---|---|---|
| A check saves | \$0 | \$1.20 | \$2.71 | \$2 | \$1 | \$0 |

The best payments to check are those near the line between allow and block, not the most suspicious ones.

So with too few people, shrink the band from both sides. Say we only make checks that save at least $g$ dollars:

$$
\text{low} = \frac{2 + g}{80}, \qquad \text{high} = 1 - \frac{2 + g}{5}
$$

With $g = 1$, check from 3.75% to 40%. With $g = 2$, from 5% to 20%. Raise $g$ until exactly 3,200 payments a day fall in the band. Payments below the band are allowed and those above are blocked.

You can read $g$ as **the price of a place in the queue**, and it answers a management question. If today's $g$ is \$1, then one more reviewer makes 160 checks that save about \$1 each *after* paying for the check. That is up to \$160 a day of profit for one hire. When $g$ is near zero, stop hiring.

In the code, `decide` does this by picking the payments with the largest saving:

```python
def gain_of_check(p):
    c = costs(p)
    return min(c["allow"], c["block"]) - c["check"]
```

Live payments arrive one at a time, so you cannot sort the whole day. Work out $g$ from yesterday, and move it during the day as the queue grows or shrinks.

## 6. Labels that arrive late

### What goes wrong

A payment counts as good until somebody complains. For Visa and Mastercard, one payment company [gives cardholders' time limit](https://docs.adyen.com/risk-management/understanding-disputes/dispute-timeframes) as 120 days from the payment, and longer when delivery comes later (checked 23 December 2026).

So last week's fraud is mostly still marked "good". Say that 40% of it has been reported so far. A model trained on that week learns

$$
\hat{p} = 0.4\,p
$$

The order is perfect, and every number is 2.5 times too low. Now apply the limit for a check. The system acts at $\hat{p} = 2.5\%$, which is a true chance of $2.5 / 0.4 = 6.25\%$. Everything between 2.5% and 6.25% is allowed without a look. A payment at 5% costs \$4 on average when a check costs \$2.

No measure of order, such as AUC, can see this.

### Find it

Compare predictions with what happened, group by group. This is the reliability table of lesson 4.12. Use payments old enough that nearly all complaints are in. An example:

| The model said | Payments | Frauds it expected | Frauds that came |
|---|---|---|---|
| about 1% | 20,000 | 200 | 500 |
| about 4% | 1,000 | 40 | 100 |
| about 20% | 100 | 20 | 50 |

Every group is off by the same factor of 2.5, so this is a wrong level, not a wrong order.

Is the last row luck? By chance alone, a count of $n$ events moves by at most about $\sqrt{n}$, so with two such steps 50 is $50 \pm 14$. Twenty is far outside.

With fraud at 0.1%, ten groups of equal width are useless: nearly all payments fall in the first. Put the borders near the limits where you act, such as 1%, 2.5%, 6% and 60%.

### Repair it

1. **Wait.** Train on payments older than the reporting time. The numbers are right, but the model has never seen last month's tricks.
2. **Divide.** If you know that 40% is reported after one week, divide by 0.4. This is only right if all kinds of fraud are reported at the same speed. A large payment may be noticed sooner than a small one.
3. **Learn on new data, repair on old data.** Train on recent payments. Then fit a small correction from its scores to the truth on older, complete ones. Lesson 4.12 builds this correction, called calibration. Our script uses the Platt version, with a slope and a shift, because fraud is rare.

The reviewers give a label the same day. But they only see payments that the model found suspicious, so their cases are not a fair sample. [Dal Pozzolo and others](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf) studied this on more than 75 million real card payments. They train one model on the reviewers' cases and another on the late, complete labels, and then combine the two.

### Blocked payments have no label

If we block a payment, we never learn if it was fraud. The next model is trained without it, and a wrong block repeats itself forever.

So let a small random part through, only below a limit such as \$50, and write down the chance you used. Say we block 1,000 payments a day and 70% are truly fraud. Letting 5% through means 50 payments. About 35 of them cost up to \$50, or \$1,750 a day, and 15 good customers save us \$75. In training, each of these payments counts 20 times, because it stands for 20.

## 7. Two options

**Design A.** Fixed rules, then boosted trees on numbers about this payment, card, device and shop.

**Design B.** Design A, plus a graph. Cards, devices and addresses are points, and a line joins two that were used together. A model reads the area around each payment.

One stolen card looks normal. Thirty cards from one device in an hour do not, and only the connections show it.

| | A: rules and trees | B: adds a graph |
|---|---|---|
| Finds | Odd payments | Also groups of normal-looking payments |
| Lookups for one payment | A handful of counters | Two steps with 50 neighbours each: $1 + 50 + 2{,}500 = 2{,}551$ |
| At 347 payments a second | A few thousand | About 885,000 a second |
| Explaining a block | "9 cards on this device today" | Harder |
| Danger in training | Counters that include the future | The same, and harder to see |

Is B worth it? If it raised the catch from 80% to 83% with the same false alarms, that is 300 frauds, or \$24,000 a day. Three engineers at \$20,000 a month cost \$2,000 a day. So a small gain pays, *if it is real*.

A graph built today knows which cards turned out to be stolen. Test an old payment against it, and the answer is already in the graph. It must be rebuilt as it was known at the moment of each payment. Lesson 10.13 (The join that must not see the future) covers this.

### What the graph model adds, by hand

[Lesson 5.42](../../05-deep-learning-vision-rl/advanced/42-networks-on-graphs.md) builds such networks. The core is one step, repeated: each point takes the average of its neighbours and mixes it with its own value. Here we do it with one number and fixed weights. A real model uses many numbers and learns the weights.

Card X is new and looks normal: 0.02. It was used on a device with three other cards. Two look normal, 0.02 each, and one was reported as stolen, 1.0.

- The device takes the average of its four cards: $(3 \times 0.02 + 1)/4 = 0.265$.
- X takes half of its own value and half of the device's: $0.01 + 0.1325 = 0.14$.

X is now seven times as suspicious, although nothing about X itself has changed. (This is a signal for the model, not yet a true chance.)

Two things break it, and both can be seen in the same sum:

- **Busy points.** The "device" is the wifi of a large hotel, with 1,000 cards, one of them stolen: $(999 \times 0.02 + 1)/1{,}000 = 0.021$. The signal is gone. The other way round, one stolen card must not make 999 guests suspects. Leave out points with too many neighbours, or give them little weight.
- **Hiding.** The group uses 40 normal-looking cards on its device: $(43 \times 0.02 + 1)/44 = 0.042$, and X falls to 0.03. Averages can be thinned out on purpose. [Dou and others](https://arxiv.org/abs/2008.08692) call this camouflage, and choose which neighbours to listen to. A plain count, "stolen cards on this device", is not thinned out.

That count is a graph feature in a table, and it belongs in design A. So the fair test for B is not "graph against no graph". It is B against A *with* such counters, on the same past days. A cheap middle way: let the graph model run at night, and give its score for each device to the trees as one more column.

## 8. The choice

**Build A, and put the cheapest part of the graph into it as counters.** "Different cards on this device in the last 24 hours" is one step in the graph, and costs one lookup. Lesson 3.38 (Windows, late events and state) shows how to keep it.

Run the full graph every night, without a time limit, to find groups that are already active and block their devices. Compare B with A on past data, and buy the live version only if the gain survives an honest rebuild.

| Step inside the 100 ms | Limit |
|---|---|
| Network | 10 ms |
| Fetch counters, all at once | 25 ms |
| Rules | 5 ms |
| Model and calibration | 15 ms |
| Decide with amount and queue price, write it down | 15 ms |
| Reserve | 30 ms |
| **Total** | **100 ms** |

![A payment passes counters, rules, a model and a decision within 100 ms, while the graph, the reviewers and the labels work outside this time](../images/fraud-path.svg)

Everything inside the frame has a limit in milliseconds, and everything that needs longer was moved out.

Store the score, the inputs, the version, the limits and the action for each payment. Without them nobody can explain a block next month.

### People who fight back

Some of the "users" of this system study it.

- **Do not teach them.** Give the same short message for every block. Tell the support team the reason, not the caller.
- **Limit attempts** for each card, device and address. Small test payments come before large ones.
- **Expect decay.** Retrain on a schedule.
- **Let rules be fast.** A person can add a rule in minutes. Give each rule an owner and an end date.

## 9. The failure plan

What should happen if the score does not arrive in time? Take one bad hour with $10{,}000{,}000 / 24 = 416{,}667$ payments, of which 417 are fraud:

- **Block everything:** $416{,}250 \times 5 = \$2.08$ million.
- **Allow everything:** $417 \times 80 = \$33{,}360$.

"Block when unsure" feels safe, and costs 62 times as much. But allowing everything becomes known quickly. If fraud rises above 5.9% of payments, the sum turns around. So we use a simple rule set that needs no live counters: allow known cards on known devices up to \$50, and ask everyone else to confirm.

| What fails | What customers see | What the system does | Who acts |
|---|---|---|---|
| Counters late or missing | Some extra confirmations | Safe rules with the \$50 limit. Never fill in zero | On-call person, now |
| Model down | The same | The same | On-call person, now |
| Queue full | Nothing | Queue price $g$ rises, the band shrinks | Head of review, same day |
| Nobody reviews at night | Longer holds | After 2 hours, allow or block, whichever is cheaper | Automatic |
| New kind of attack | Nothing | Alarm on jumps by shop, country and card group. Emergency rule | Fraud analyst, now |

Why never zero? "No payments on this card today" is the sign of a calm card, and the model will trust it.

## 10. What would change the decision

| If we learn that | Then |
|---|---|
| A wrong block costs \$40, not \$5 | Blocking starts to pay at $40/120 = 33\%$. Checks get much more valuable, so hire |
| Reviewers see only half the frauds | A check costs $2 + 40p$. The band runs from 5% to $3/45 = 6.7\%$. Train them before you build more |
| Most losses come from a few groups | Build B sooner |

## 11. The same number in an ad auction

A web page has one free place, and advertisers bid for a click. The page earns money only if somebody clicks, so an ad is worth **bid × click chance**:

- Ad A: bid \$2, click chance 1%, worth $0.020$
- Ad B: bid \$0.50, click chance 5%, worth $0.025$

B wins, with a quarter of the bid. Now let the click predictions be wrong in two ways. Both keep the order of the click chances, so AUC does not change at all.

**Every prediction is halved.** A is worth 0.010 and B 0.0125. B still wins. But the page has a lowest price, a **floor** of 0.015. Both ads now fall below it, and the place stays empty. We lose 0.025 for nothing.

**Every prediction is one point too high.** A is $2 \times 0.02 = 0.040$ and B is $0.5 \times 0.06 = 0.030$. A wins. Its true worth is 0.020, so we lose a fifth of the income. The same error of one point doubles A's small chance and lifts B's by only a fifth.

So here is the rule for any design:

| What you do with the score | What must be right |
|---|---|
| Show the top 10 | The order |
| Compare it with a limit made of money | The number, near the limit |
| Multiply it by a bid or an amount | The number, everywhere |
| Add it up to plan staff or stock | The average |

Fraud with amounts and ads are both in the third row. So check the reliability table before each release, next to the measure of order, and stop the release if it is off.

## 12. The lab

> Run it yourself: `python code/fraud_case.py`

**Part 1** makes payments whose true chance of fraud is known. It compares four ways to decide: block or allow with the true chances; the same with a review queue; the queue with late labels, so every chance is multiplied by 0.4; and the queue with those numbers repaired. The repair is learned on one simulated day and scored on another. Costs use the true chances, not lucky draws, and we report the mean, lowest and highest over 10 seeds.

- *Late labels cost more than true chances.* That gap is the price of a wrong level with a perfect order.
- *Repaired is close to true.* The correction works. A gap that remains comes from the shape: a slope and a shift cannot copy "times 0.4" exactly for large chances.
- *Repaired is no better than late.* Look at the reliability table that is printed first. With few frauds the fit is noise.
- *The queue changes little.* It holds only 3.2 checks for 10,000 payments. Raise `SLOTS_PER_PAYMENT` and see when more people stop helping.

**Part 2** runs made-up auctions with true, halved and shifted predictions. Compare the true worth of the ads shown and the places left empty. Raise the floor and see which error suffers.

In the lab reviewers never err, all payments have the same amount, and nobody fights back. Use it to understand the rules, not to predict your savings.

## Exercises

**1. New costs.** A missed fraud costs \$200, a wrong block \$10, a check \$4. Find the three limits. (Answer: block or allow turns at $10/210 = 4.8\%$. Check from $4/200 = 2\%$ to $1 - 4/10 = 60\%$.)

**2. Never check.** Below which amount is a check never worth it, with a \$5 block and a \$2 check? (Answer: the band closes when $2/a = 0.6$, so at \$3.33.)

**3. The price of a place.** With the costs of section 4, today's $g$ is \$0.50. Where is the band, and what does one more reviewer bring a day? (Answer: from $2.5/80 = 3.1\%$ to $1 - 2.5/5 = 50\%$. Up to $160 \times 0.50 = \$80$.)

## Check yourself

<details>
<summary>The model has a better AUC and the losses rise. What do you look at first?</summary>

The level of the predictions. Compare expected and real fraud in groups, on payments old enough to be fully reported. AUC only sees the order.
</details>

<details>
<summary>Why not send the most suspicious payments to the reviewers?</summary>

At 90%, blocking costs 50 cents and a check costs \$2. A check saves most where allow and block cost about the same, near 5.9%.
</details>

## Summary

- Costs give the limits. With \$80, \$5 and \$2: allow below 2.5%, check to 60%, block above.
- When people are the limit, check where a check saves most. The price of a place in the queue tells you when to hire.
- Labels arrive late, so fresh training data makes fraud look rare. The order stays right and the decisions go wrong.
- When the model is missing, use simple rules with a limit on the amount. Blocking everyone is the most expensive choice.
- If a score is multiplied by money, the number must be true, not only the order.

**Next: [11.14 Design Case: a Credit Decision, and a Model in a Clinic](14-design-credit-and-health.md).** A blocked card can be freed with a phone call. A refused loan or a missed alarm cannot, so these two cases ask for more than a good score.

## Further reading

- Dal Pozzolo, Boracchi, Caelen, Alippi and Bontempi, [Credit Card Fraud Detection: a Realistic Modeling and a Novel Learning Strategy](https://boracchi.faculty.polimi.it/docs/2017_FraudsTNNLS.pdf) (2017). Late labels and limited reviewers, on real payments.
- [Fraud Detection Handbook](https://fraud-detection-handbook.github.io/fraud-detection-handbook/Chapter_3_GettingStarted/BaselineModeling.html). Code, with a delay between training and test.
- He et al., [Practical Lessons from Predicting Clicks on Ads at Facebook](https://ai.meta.com/research/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/) (2014). Calibration in a real ad system.
