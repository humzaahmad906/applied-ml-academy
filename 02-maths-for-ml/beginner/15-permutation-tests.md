# 2.15 Is It Luck? Permutation Tests

You split your test data into five groups, one for each month. The new model beats the old one in four of them. The gains, in points, are

> 2, 1, 3, -1, 2

Four wins out of five. The average gain is 1.4 points. Somebody says "it wins almost everywhere, ship it".

Now ask a colder question. Suppose the new model is no better at all. How often would luck alone give a result this good? If the answer is "often", the four wins tell us little.

This question has an exact answer, and you can find it with a pencil. By the end you will be able to:

- compute a p-value by listing cases, for two groups and for pairs
- write a test that works on any amount of data
- say what a p-value is not
- count how many false wins you get when you try many ideas, and correct for it

**You need:** lesson [2.9](09-probability-and-bayes.md) (Bayes) and [2.14](14-confidence-intervals.md) (ranges). **Time:** about 2 hours with the lab.

The code is in [`code/tests_lab.py`](../code/tests_lab.py). It needs `numpy` and `scipy`.

## 1. The boring explanation

Every test starts with a boring explanation, called the **null hypothesis**: nothing is going on. We do not believe it. We take it seriously for a moment, to see what it predicts.

For two models, the boring explanation is: **the labels "old" and "new" mean nothing.** Both models are equally good, and any gap comes from the luck of the data.

That sentence is stronger than it looks. If the labels mean nothing, we may *swap* them, and the new result is exactly as likely as the one we saw. So we can do this:

1. Choose one number that measures the gap.
2. List every way to swap the labels.
3. Compute the number for each.
4. Ask in what share of the cases the gap is **at least as big as ours**.

That share is the **p-value**. A small one says: if nothing were going on, a gap like this would be rare. This is a **permutation test**. Ronald Fisher used the idea in the 1930s, when listing the cases by hand was the hard part.

## 2. Two separate groups, by hand

Three users try the old search page and take 1, 2 and 3 minutes. Three *other* users try the new page and take 4, 5 and 6 minutes. The means are 2 and 5. The gap is 3 minutes. Is the new page slower?

If the page made no difference, these six people would have taken 1, 2, 3, 4, 5 and 6 minutes whichever page they got. Only chance decided who saw which page. So list every way to pick three of the six for the old page. There are

$$
\binom{6}{3} = \frac{6 \times 5 \times 4}{3 \times 2 \times 1} = 20
$$

ways, all equally likely. The gap depends only on the sum of the first group, so we sort the 20 by that sum:

![Counts of the 20 splits by the sum of the first group. Only one split has the sum 6 and only one has the sum 15.](../images/twenty-splits.svg)

Our data is the split with sum 6, at the far left. Only one other split has a gap as big: 4, 5, 6 in the first group, the same gap in the other direction. So 2 of 20 are at least as extreme, and

$$
p = \frac{2}{20} = 0.1
$$

This is the *cleanest result possible* with three against three. Every old time is below every new time. And still luck does it one time in ten. With so few people, no result can be convincing. You know this before you collect a single number.

**Why count both ends?** Because we would also have been impressed by a big gap the other way. This is a **two-sided** test. If you count only one end, you get 0.05. That is allowed only if you decided on the direction before you saw the data. Choosing it afterwards halves every p-value for free, and it is easy to do by accident.

## 3. Pairs, by hand

Back to the five months. Here the data is **paired**: both models were tested on the same month. It would be wrong to mix January's score of one model with May's score of the other. If the labels mean nothing, we may only swap *within* a month.

Swapping old and new within a month turns a gain of 2 into a gain of -2. So a swap is a **sign flip**. Each of the five signs can go either way, which gives $2^5 = 32$ patterns, all equally likely if the models are equal.

Our total is $2 + 1 + 3 - 1 + 2 = 7$. How many patterns have a total of 7 or more? Forget the signs for a moment: the sizes are 2, 1, 3, 1, 2, and they add up to 9. If we make some of them negative, the total drops by twice their size. To stay at 7 or more, the negative sizes may add up to at most 1. So:

- no minus sign at all: total 9, one pattern
- a minus on one of the two 1s: total 7, two patterns

That is 3 patterns. By symmetry, 3 more have a total of -7 or less. So

$$
p = \frac{6}{32} = 0.1875
$$

If the models are equal, luck gives a result this strong almost one time in five. Four wins out of five is weak evidence.

### The floor

What is the best that five pairs can do? If all five gains are positive, only two patterns are as extreme: all plus and all minus. So $p = 2/32 = 0.0625$. **Five pairs can never get below 0.0625**, however large the gains are. If your rule says "p below 0.05", five months of data can never pass it. With six pairs the floor is $2/64 = 0.031$.

In general the floor is $2/2^n$. Work it out before you plan a test.

### Why the kind of swap matters

In lesson 2.14, models A and B had these points on five tasks:

| Task | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| A | 2 | 4 | 6 | 8 | 10 |
| B | 3 | 5 | 6 | 10 | 11 |

As pairs, the gains are 1, 1, 0, 2, 1. The total is 5, and only patterns where all four nonzero gains have the same sign reach it. The zero can have either sign. That makes $2 \times 2 = 4$ patterns of 32, so $p = 0.125$.

Treated as two separate groups, there are 252 ways to split the ten numbers, and 174 of them give a gap at least as big. So $p = 0.69$. The easy and hard tasks drown the gain, because the swap mixes them.

There is a puzzle here. In lesson 2.14 the t range for these gains was 0.12 to 1.88, which leaves out zero. Yet this test says 0.125. Which is right? Both, under their own assumptions. The t range assumes a bell curve, and that assumption does a lot of work when there are five numbers. The sign flip assumes only that the labels could be swapped, and pays for it with a high floor. When the two disagree like this, the honest summary is "promising, needs more data".

## 4. What a p-value is not

The definition again: the share of results at least as extreme as ours, **if the boring explanation is true**. Almost every mistake drops the "if".

**It is not the chance that the models are equal.** That would turn the condition around, the mistake from lesson 2.9. Let us count, with example numbers. A team tries 100 ideas. Suppose 10 really help, and the test finds 8 of those 10. Of the 90 useless ideas, 5% get $p \le 0.05$ by luck, which is 4.5 on average.

So the team celebrates about 12.5 ideas, and 4.5 of them are useless. That is **36%**, not 5%. If fewer of the ideas were good to begin with, it would be worse. The p-value cannot know how good your ideas usually are.

**It is not the size of the gain.** Take 10,000 pairs with a mean gain of 0.1 points and a standard deviation of 3. The standard error is $3/100 = 0.03$. The gain is 3.3 standard errors from zero, so p is about 0.001. The range is 0.04 to 0.16 points. It is surely not zero, and nobody would notice it.

**A large p is not proof of "no difference".** Our five months gave $p = 0.1875$. The t range for the same gains is $1.4 \pm 1.88$, so -0.5 to 3.3 points. The data fits a small loss, and it fits a gain of three points just as well. "Not significant" means "we could not tell". To say that two models are *the same*, you need a narrow range around zero. We do that in lesson 2.31.

The American Statistical Association published [a statement on p-values](https://www.stat.berkeley.edu/%7Ealdous/Real_World/ASA_statement.pdf) in 2016 that makes all three points. So **always report three things together**: the size of the gain, its range, and p.

## 5. Two ways to be wrong

If you turn the p-value into a decision, you need a limit, called $\alpha$ ("alpha"). Often it is 0.05. That number is a habit and not a law. Then there are two mistakes:

| | We say "real gain" | We say "cannot tell" |
|---|---|---|
| **Models are equal** | false alarm (type I) | right |
| **New model is better** | right | missed gain (type II) |

The permutation test controls the first one, and we can see why. If the models are equal, all 32 patterns are equally likely, and ours is a random one of them. How often is $p \le 0.0625$? Only when we land on one of the 2 most extreme patterns, so in $2/32 = 0.0625$ of cases. The same argument works for every limit: the patterns with $p \le \alpha$ can never be more than a share $\alpha$ of all patterns. So the share of false alarms is **at most $\alpha$**. We did not need a bell curve or a large sample.

What about the second mistake? The chance to find a real gain is called **power**. It grows with more data, with a larger gain and with less noise. A stricter limit lowers it. You cannot make both mistakes rare without more data. Lesson 4.28 (Designing an A/B test) shows how to compute the amount.

## 6. Many ideas, many false wins

You try 20 new prompts. None of them helps. You test each at 0.05. What is the chance that at least one looks like a win?

Each useless idea stays quiet with chance 0.95. If the tests are independent, all 20 stay quiet with chance $0.95^{20} = 0.358$. So

$$
P(\text{at least one false win}) = 1 - 0.95^{20} = 0.642
$$

Almost two times in three, you find a "winner" among 20 useless ideas. If you report only the winner, nobody can see the problem, and maybe you do not see it yourself.

### Bonferroni

The simplest repair: with $m$ ideas, test each at $\alpha/m$. Here that is $0.05/20 = 0.0025$. Why does this work? The chance that at least one of several things happens is never more than the sum of their chances:

$$
P(\text{at least one false win}) \le \underbrace{\frac{\alpha}{m} + \dots + \frac{\alpha}{m}}_{m \text{ times}} = \alpha
$$

This is true even if the tests are *not* independent, which is good, because 20 prompts tested on the same questions are not.

The price is power. With pairs, the floor $2/2^n$ must get below 0.0025, so you need at least 10 pairs before *any* result can count ($2/1024 = 0.00195$). A better way is often to use fresh data: pick the best idea on one set, then test that single idea once on another. Then there is one test, and nothing to correct.

### Looking too early

The same problem has a second form. You check the test every day and stop as soon as it says "win".

Here is the smallest case. Two equal models meet in pairs, and each win is a fair coin toss. You look after 6 pairs, and again after 12.

- After 6: a win for either side needs 6 of 6. The chance is $2/64 = 0.031$.
- After 12: it needs at least 10 of 12 for one side. The chance is $2 \times (66 + 12 + 1)/4096 = 0.039$.
- Both happen together with chance $2 \times \frac{1}{64} \times \frac{22}{64} = 0.011$, because after 6 of 6 you need at least 4 of the next 6.

Each look alone is safely under 0.05. But you stop at either, so the chance of a false alarm is $0.031 + 0.039 - 0.011 = 0.059$. With two looks we already broke the promise, and each new look adds more. Fix the number of examples before you start. Lesson 4.30 (How A/B tests go wrong) covers ways to look early that keep the promise.

## 7. Write it

With 5 pairs there are 32 patterns. With 15 there are 32,768, which a computer lists at once. With 100 there are more than $10^{30}$. So above 15 pairs we draw patterns at random:

```python
def sign_flip_test(diff, rounds=10_000, seed=0):
    diff = np.asarray(diff, float)
    n = len(diff)
    slack = 1e-9 * np.abs(diff).sum()
    seen = abs(diff.sum()) - slack
    if n <= 15:
        signs = np.array(list(itertools.product((1, -1), repeat=n)))
        return float(np.mean(np.abs(signs @ diff) >= seen))
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0, rounds, 1000):
        size = min(1000, rounds - start)
        signs = rng.choice((-1.0, 1.0), size=(size, n))
        count += int(np.sum(np.abs(signs @ diff) >= seen))
    return (count + 1) / (rounds + 1)
```

Each row of `signs` is one pattern, so `signs @ diff` gives the totals of all patterns in one matrix product. We compare totals instead of means, because dividing everything by $n$ does not change which one is larger. Three details matter:

- **"At least as big" includes equal.** Our own pattern must count. If you write `>` by mistake, five gains in a row get $p = 0$.
- **`slack`.** With decimals, $0.1 + 0.2$ and $0.3$ differ in the last digit, and equal totals may look unequal. The slack lets them count as equal.
- **Plus one, above and below.** Suppose none of the 10,000 random patterns reaches our total. $0/10000$ would say "impossible", but we know one pattern that reaches it: our own. So we count it too, and the smallest answer is $1/10001$. Leaving it out makes p-values too small, as [Phipson and Smyth](https://arxiv.org/abs/1603.05766) show in *Permutation P-values Should Never Be Zero*.

The script also has `two_group_test(a, b)` for separate groups. It lists all splits if there are at most 20,000, and shuffles at random otherwise.

### At work

SciPy has [`permutation_test`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html) (page checked on 23 December 2026):

```python
from scipy import stats

def mean_gap(a, b, axis):
    return np.mean(b, axis=axis) - np.mean(a, axis=axis)

stats.permutation_test((diff,), np.mean, permutation_type="samples", n_resamples=np.inf)
stats.permutation_test((a, b), mean_gap, permutation_type="independent", n_resamples=9999)
```

`"samples"` with one array flips signs, and `"independent"` mixes two groups. Setting `n_resamples=np.inf` asks for every pattern, so use it only for small data. It also adds one above and below when it draws at random. For two sides it doubles the smaller end, while we count both ends. For sign flips these agree. For two groups of *different* sizes they can differ a little.

If each example only passes or fails, the gains are 1, 0 and -1, and zeros change nothing. The sign-flip test then becomes McNemar's test from [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md).

## 8. The lab

> Run it yourself: `python tests_lab.py` (from `02-maths-for-ml/code/`, no data to download)

First it checks every hand result of sections 2 and 3, with our code and with SciPy. If one is wrong, it stops with an error. Then it does something you can only do with invented data: it creates models that are **exactly equal**, tests them many times, and counts the false alarms. Every "win" it reports is a mistake, by design.

**Part 1: one honest test.** Twelve pairs, one test at 0.05. The share should be near 0.05. There are 1,000 repeats, so the standard error is $\sqrt{0.05 \times 0.95/1000} = 0.007$. A share a little above 0.05 is noise. A share of 0.08 would point to a bug.

**Part 2: five looks.** The same, but we look after 20, 40, 60, 80 and 100 pairs and stop at the first win. Compare with part 1. The gap is the price of impatience.

**Part 3: twenty ideas.** The share of rounds with at least one win among 20 useless ideas, first at 0.05 and then at 0.0025. Compare the first with 0.642. It can be lower: with 10 pairs the p-value moves in steps of $2/1024$, so each test may have a little less than 5% false alarms. If the second share is near or below 0.05, Bonferroni keeps its promise.

This lab cannot show you power, because there is never a real gain. Exercise 5 adds one.

## 9. Where it breaks

**Rows that cannot be swapped.** The test is only as good as the claim "these labels could be swapped". Ten photos of one person are the usual trap. If the person is unlucky for the new model, all ten gains are negative together, and flipping them one by one creates patterns that could never happen. The p-value comes out far too small. Flip the ten signs **together**: add up the gains of each person, and test one number per person. Data in time order has the same problem.

**It tests "the same", not "the same mean".** For two groups, the boring explanation is that both come from *one* distribution. If the new page has the same mean but a much larger spread, that is already false, and the test can give a small p-value for this reason. For pairs, the claim is that a gain and a loss of the same size are equally likely.

**A choice made after looking.** The groups, the score, the direction, the rows you removed as "strange": each choice made after seeing the result is a hidden extra test. No formula can correct for tests you do not report. Write the plan first.

**The wrong question.** A test can say that a gain is not luck *on data like this*. It cannot say that the data looks like your users.

## Exercises

**1. By hand.** The gains on four pairs are 3, 1, 2, 2. Compute p. Could any four gains reach 0.05? (Answer: all are positive, so $p = 2/16 = 0.125$. That is also the floor for four pairs, so no.)

**2. By hand.** Two users of the old page take 1 and 4 minutes, two users of the new page 3 and 6. List the splits and give p. (Answer: there are 6 splits, with first sums 4, 5, 7, 7, 9, 10. The total is 14, so equal groups have sum 7. Ours is 5, a distance of 2. The sums 4, 5, 9 and 10 are at least 2 away. $p = 4/6 = 0.67$.)

**3. Correct for many.** You test 8 ideas on 9 pairs each. Give the Bonferroni limit for 0.05. Can any of them pass? (Answer: $0.05/8 = 0.00625$. The floor is $2/512 = 0.0039$, so yes, but only if nearly everything points one way.)

**4. Read a report.** "The new model is not significantly worse ($p = 0.3$), so we can switch." What is missing? (Answer: the size of the difference and its range. With few examples, a serious loss can also give $p = 0.3$.)

**5. Add a real gain.** Change `false_alarms` so that every pair gets a true gain of 0.5 added. The share of wins is now the power. Predict what happens with 12, 24 and 48 pairs, then run it. (Answer: the power goes up with the number of pairs. The noise in the mean falls like $1/\sqrt n$, while the gain stays at 0.5. For 24 and 48 the function uses random flips, so lower `rounds` to keep it fast.)

**6. With a pencil.** Write five gains of your own, four positive and one negative. Choose them so that p is as small as possible. (Answer: make the negative one the smallest in size, for example 5, 5, 5, 5, -1. Only "all plus" and "minus on the 1" reach the total, and their mirrors, so $p = 4/32 = 0.125$.)

## Check yourself

<details>
<summary>Say what p = 0.03 means, without the words "chance of being wrong".</summary>

If the labels meant nothing, 3% of the ways to swap them would give a gap at least as big as ours. It says nothing direct about how likely it is that the labels mean nothing.
</details>

<details>
<summary>When do you flip signs, and when do you mix groups?</summary>

Flip signs when both models were tested on the same examples. Mix groups when different people or examples were used on each side, with no natural partner.
</details>

<details>
<summary>You tried 20 prompts and one has p = 0.02. What do you do?</summary>

With 20 tries, a p-value like that is no surprise. The Bonferroni limit is 0.0025. Test that one prompt again, once, on new examples.
</details>

## Summary

- A p-value is a count: in what share of label swaps is the gap at least as big as ours, if the labels mean nothing?
- For two groups, mix the rows. For pairs, flip the signs. The wrong choice can hide a gain or invent one.
- Small data has a floor. Five pairs can never go below 0.0625.
- Twenty useless ideas give a false win 64.2% of the time. Correct the limit, or test the winner on new data.
- Give the size, the range and p. A large p means "cannot tell", not "the same".

**Next: [2.16 Project 1: Is the Blood Test Worth It?](16-project-blood-test.md)** You have all the parts now. In the project you fit two models with your own gradient, and decide whether a blood test tells you enough to be worth taking.

## Further reading

- Wasserstein and Lazar, [*The ASA's Statement on p-Values: Context, Process, and Purpose*](https://www.stat.berkeley.edu/%7Ealdous/Real_World/ASA_statement.pdf) (2016). Six short principles.
- Phipson and Smyth, [*Permutation P-values Should Never Be Zero*](https://arxiv.org/abs/1603.05766) (2010).
- Fisher, *The Design of Experiments* (1935). The chapter on tea tasting is the classic example of listing all cases.
