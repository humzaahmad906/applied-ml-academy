# 2.12 Samples and the Central Limit Theorem

Your model gets 80 of 100 test examples right. A week later a colleague tests the same model on 100 fresh examples and gets 74. Has something broken?

Probably not. Nothing changed except which examples were picked. This lesson shows how much a score moves from that alone, why more data helps so slowly, and why 1,000 rows are sometimes worth only 182.

By the end you will be able to:

- derive the standard error, and use it on an accuracy
- prove that an average settles down as the sample grows
- state the central limit theorem with its conditions, and say when it fails
- check whether a sample is big enough for a bell curve
- find the real sample size when rows belong to groups

**You need:** the variance of a sum from [lesson 2.11](11-expectation-and-variance.md), and the normal distribution from [lesson 2.10](10-distributions.md). **Time:** about 2 hours with the lab.

The code is in [`code/sampling_lab.py`](../code/sampling_lab.py).

## 1. The problem

Somewhere there is a true accuracy: the score on every example the model could ever meet. That whole collection is the **population**. We cannot test on all of it, so we take a **sample** and score that.

The simple method is to treat the sample score as the truth. Then the next sample says 74%, and the team spends a day looking for a bug that is not there.

The missing idea is this: **the score is itself a random variable.** Draw another sample and you get another score. So it has a mean, a spread and a shape. We take them in that order.

Give each example the value 1 if the model is right and 0 if it is wrong. The accuracy is the average of those values:

$$
\bar{X} = \frac{X_1 + X_2 + \dots + X_n}{n}
$$

So whatever we learn about averages applies to accuracy. It also applies to an average loss, an average waiting time, and the gradient of a mini-batch in [lesson 2.21](../intermediate/21-momentum-and-adam.md).

We assume two things for now. The examples are **independent**: knowing one result tells you nothing about the next. And they come from the **same distribution**: the population does not change while we draw. Section 6 shows what happens without the first one.

## 2. The mean and the spread of an average

Let each value have mean $\mu$ and variance $\sigma^2$.

**The mean.** Expectations always add up, so

$$
E[\bar{X}] = \frac{n\mu}{n} = \mu
$$

The sample average is right on average.

**The spread.** For independent values the covariances are zero, so variances add too. Dividing by $n$ divides the variance by $n^2$:

$$
\text{Var}(\bar{X}) = \frac{1}{n^2}\,(\sigma^2 + \dots + \sigma^2) = \frac{n\sigma^2}{n^2} = \frac{\sigma^2}{n}
$$

Take the square root:

$$
\text{SE} = \frac{\sigma}{\sqrt{n}}
$$

This is the **standard error**: the standard deviation of the average. Do not mix up the two. The standard deviation $\sigma$ says how far *one example* is from the mean, and more data does not make it smaller. The standard error says how far *the average* is from the truth, and more data does.

### Check it on two examples

Say the model is right 80% of the time and we test only two examples. The score can be 0, 0.5 or 1:

| Score | Chance | Distance from 0.8 | Squared | Chance x squared |
|---|---|---|---|---|
| 0 | 0.2 x 0.2 = 0.04 | -0.8 | 0.64 | 0.0256 |
| 0.5 | 2 x 0.8 x 0.2 = 0.32 | -0.3 | 0.09 | 0.0288 |
| 1 | 0.8 x 0.8 = 0.64 | 0.2 | 0.04 | 0.0256 |

The variance adds to 0.08. One example alone has variance $p(1-p) = 0.8 \times 0.2 = 0.16$. Half of that is 0.08, as the formula says.

### What it means for a score

For right or wrong answers, $\sigma = \sqrt{p(1-p)}$. At $p = 0.8$ that is $\sqrt{0.16} = 0.4$. So:

| Test examples | Standard error |
|---|---|
| 100 | 0.4 / 10 = 4 points |
| 400 | 0.4 / 20 = 2 points |
| 10,000 | 0.4 / 100 = 0.4 points |

**Four times the data halves the error.** From 100 to 400 examples you pay for 300 labels and win 2 points. To win the next point, you pay for 1,200 more.

Now the 80 and the 74. Two separate samples each have a variance of $4^2 = 16$, and the variance of a difference of independent numbers is the sum, 32. The standard error of the difference is $\sqrt{32} \approx 5.7$ points. We saw a difference of 6, about one standard error. That happens all the time with a model that has not changed.

In real life we do not know $p$, so we put the measured score in its place. This works well unless the score is close to 0 or 1, or $n$ is small. If 50 of 50 pass, it says that the error is zero, which is silly. [Lesson 2.14](14-confidence-intervals.md) repairs that.

## 3. Averages settle down: the law of large numbers

The standard error goes to zero as $n$ grows. Does that prove that the average ends up near $\mu$? Almost. We need to turn "small spread" into "large misses are rare". Two short steps do it.

**Step 1.** Let $Y$ be a random variable that is never negative, and $c$ a positive number. The outcomes where $Y \ge c$ each add at least $c$ to the expectation, and the others add at least 0. So $E[Y] \ge c \cdot P(Y \ge c)$, or

$$
P(Y \ge c) \le \frac{E[Y]}{c}
$$

In words: if the average income in a room is 30, at most a third of the people can have 90 or more.

**Step 2.** Use it on the squared miss, $Y = (\bar{X} - \mu)^2$. Its expectation is the variance, $\sigma^2/n$. A miss of at least $\varepsilon$ is the same as $Y \ge \varepsilon^2$:

$$
P(|\bar{X} - \mu| \ge \varepsilon) \le \frac{\sigma^2}{n\,\varepsilon^2}
$$

This is **Chebyshev's inequality**. Whatever $\varepsilon$ you choose, the right side goes to zero as $n$ grows. So the average gets as close to the truth as you like, with a chance as near to 1 as you like. That is the **law of large numbers**.

**By hand.** At 80% accuracy, how likely is a score that is 10 points or more off, with 100 examples? At most $0.16/(100 \times 0.01) = 0.16$. To push the limit down to 5% you need $n = 0.16/(0.05 \times 0.01) = 320$.

Chebyshev is careful, because it knows nothing about the shape. A bell curve would put the chance for 100 examples at about 1.2%, not 16%, since 10 points is 2.5 standard errors. Section 4 earns us the right to use that smaller number.

**What the law does not say.** It does not say that luck evens out. If a fair coin shows 10 heads in a row, the next 990 flips are expected to give 495 heads, not fewer. The total is then 505 of 1,000. The extra heads were never paid back, only watered down.

## 4. The shape: the central limit theorem

Roll one die. All six results are equally likely, so the picture is flat. Average two dice. There is one way to get an average of 1 (1 and 1), and six ways to get 3.5 (1 and 6, 2 and 5, and so on). With three dice there is still one way to get 1, but 27 ways to get a total of 10.

![Exact chances for the average of one, two and three dice](../images/dice-averages.svg)

An extreme average needs every value to be extreme in the same direction. A middle one can be made in many ways, because highs and lows cancel. That is where the bell comes from. The **central limit theorem** says it happens for nearly any starting shape:

> Let the values be independent, from the same distribution, with a finite variance $\sigma^2$. Then, as $n$ grows, the distribution of $(\bar{X} - \mu)/(\sigma/\sqrt{n})$ gets closer and closer to the standard normal distribution.

Read it slowly, because it is often quoted wrongly.

- It is about **averages** (and sums), not about the data. Collect a million waiting times and they stay as skewed as they were.
- It has three conditions: independent, same distribution, finite variance. Sections 6 and 7 break two of them.
- It says "as $n$ grows". It does not say how large $n$ must be. Section 5 does.

What do we gain? A normal variable is within 1.96 standard deviations of its mean 95% of the time. So a score is within 1.96 standard errors of the truth about 95% of the time. For 80% on 100 examples that is 7.8 points, so we can say "about 72% to 88%". Lesson 2.14 explains what such a range promises.

### Why the starting shape is forgotten

> Optional, go deeper: the paragraph that starts with "Now add $n$ independent values". Read the definition of skewness before it and the formula after it. Section 5 uses both.

A full proof needs more tools than we have, but one step shows how it works. Measure how lopsided a distribution is with its **skewness**:

$$
\text{skew}(X) = \frac{E[(X-\mu)^3]}{\sigma^3}
$$

The cube keeps the sign, so a long tail to the right gives a positive number. A normal distribution has 0.

Now add $n$ independent values and call their distances from the mean $d_1, \dots, d_n$. Multiply out $(d_1 + \dots + d_n)^3$. Any term that contains some $d_i$ only once has expectation 0, because $E[d_i] = 0$ and independence lets us split the product. In a cube, that leaves only the terms $d_i^3$. So the top grows like $n$. The standard deviation of the sum is $\sigma\sqrt{n}$, so the bottom grows like $n^{3/2}$:

$$
\text{skew}(\bar{X}) = \frac{n\,E[d^3]}{n^{3/2}\sigma^3} = \frac{\text{skew}(X)}{\sqrt{n}}
$$

(Dividing by $n$ to get the average does not change skewness, because it has no units.) The lopsidedness of the data fades like $1/\sqrt{n}$. Other features of the starting shape fade too, and only the mean and the variance survive.

## 5. "30 is enough" is not a rule

You will often read that the theorem works from $n = 30$. The last formula shows why no single number can be right.

Take a rare event: 1 request in 100 fails. You check 30 requests. What does the theorem promise?

**By hand.** The chance of seeing no failure at all is $0.99^{30} \approx 0.740$. So 74% of the time your average is exactly 0. A distribution with three quarters of its weight on one point is not a bell.

Use the normal formula anyway and see what comes out. The standard error is $\sqrt{0.01 \times 0.99/30} \approx 0.018$. The range is $0.01 \pm 1.96 \times 0.018$, from about -2.6% to 4.6%. A negative failure rate is a clear sign that the method does not fit.

Skewness explains it. For a yes or no value it is $(1 - 2p)/\sqrt{p(1-p)}$:

| Data | Skewness of one value | Skewness of the average, $n = 30$ |
|---|---|---|
| Fair coin | 0 | 0 |
| Accuracy at 80% | -1.5 | -0.27 |
| Waiting times (exponential) | 2 | 0.37 |
| 1 in 100 event | 9.85 | 1.80 |

At $n = 30$, the average of rare events is almost as lopsided as a single waiting time. Suppose you decide to accept a skewness of 0.2 (our choice for this example, not a law). Then you need $n = (9.85/0.2)^2 \approx 2{,}425$ requests for the rare event, and $(1.5/0.2)^2 \approx 56$ examples for the accuracy.

A quick check for yes or no data is to count what you expect of each kind. With 30 requests at 1 in 100, you expect 0.3 failures. No bell curve comes out of that.

## 6. The condition people break: independence

You test a face detector on 1,000 photos: 100 people with 10 photos each. It passes 80%. The formula gives $0.4/\sqrt{1000} \approx 1.3$ points. That is far too small.

If the detector fails on one photo of a person, it will often fail on their other photos too. The rows are correlated. So go back to the variance of a sum, and keep the covariances this time.

Take groups of $m$ rows. Inside a group each pair has correlation $\rho$. Different groups are independent. The sum over one group has $m$ variances and $m(m-1)$ covariances of $\rho\sigma^2$:

$$
\text{Var}(\text{group sum}) = m\sigma^2 + m(m-1)\rho\sigma^2 = m\sigma^2\,\bigl(1 + (m-1)\rho\bigr)
$$

There are $n/m$ independent groups, so we add that many, and divide by $n^2$:

$$
\text{Var}(\bar{X}) = \frac{\sigma^2}{n}\,\bigl(1 + (m-1)\rho\bigr)
$$

The bracket is called the **design effect**. It says how many times larger the variance is than the simple formula claims. Divide $n$ by it to get the **effective sample size**: the number of independent rows that would tell you as much.

**By hand.** With $m = 10$ and $\rho = 0.5$ the design effect is $1 + 9 \times 0.5 = 5.5$. So 1,000 photos are worth $1000/5.5 \approx 182$. The real standard error is $0.4/\sqrt{182} \approx 3.0$ points, more than twice what we claimed.

- With $\rho = 0$ the design effect is 1. With $\rho = 1$ it is $m$: ten copies of one photo count as one.
- **More photos per person soon stop helping.** With 100 people and $\rho = 0.5$, the effective size can never pass $100/0.5 = 200$, even with a million photos each. A hundred new people help much more.

You will meet this often: many questions about one document, many sentences by one writer, many frames of one video. Groups also matter when you split data: lesson 4.3 (Splits and leakage).

### The simple repair: one number per group

You do not need to know $\rho$. Average inside each group first. The group averages are independent, so the ordinary formula works on *them*.

**By hand.** Four people, five photos each. Correct: 5, 5, 1 and 1. The score is 12 of 20, or 0.6.

- Counting photos: $\sqrt{0.6 \times 0.4/20} \approx 0.110$.
- Counting people: the averages are 1, 1, 0.2 and 0.2. Each is 0.4 from the mean 0.6. The variance with $n - 1$ is $4 \times 0.16/3 \approx 0.213$, so the standard deviation is 0.462, and the standard error is $0.462/\sqrt{4} \approx 0.231$.

The error doubled, and it is the honest one. Four people is very few, so do not multiply it by 1.96. Lesson 2.14 has a better number for tiny samples. Note that each group now has the same weight. If group sizes differ a lot, that is not the same as the score per photo.

## 7. When the average never settles

The third condition was a finite variance. Some distributions have tails so heavy that the variance is infinite, or not defined at all. The famous example is the **Cauchy distribution**. You can make it by dividing one standard normal number by another. When the bottom number is near zero, the result is huge.

For Cauchy data, the average of 1,000 values is spread exactly as widely as a single value. More data does not help. The [NIST handbook](https://www.itl.nist.gov/div898/handbook/eda/section3/eda3663.htm) says the same: 1,000 points give no better estimate of the mean than one point, because the mean is undefined. (Checked on 23 December 2026.) Every so often one new value is so large that the average jumps.

Real data has milder versions: waiting times with a few enormous values, money per customer, a ratio whose bottom can be close to zero. A finite variance saves the theorem in principle, but the $n$ you need may be far more than you have.

Two warning signs:

- the average changes a lot when you remove the single largest value
- the measured standard deviation keeps growing as you collect more data

Then use a number that a few extreme values cannot move, such as the **median**, the middle value. For Cauchy data the median does settle. If you need a total, for example money, the median will not do. Report the average and show the largest values next to it.

## 8. The lab

The code that finds the honest error is short:

```python
def effective_size(n, group_size, rho):
    """How many independent rows are n rows in equal groups worth?"""
    return n / (1 + (group_size - 1) * rho)


def group_standard_error(values, groups):
    """Standard error of the mean of the group means (equal group sizes)."""
    means = np.array([values[groups == g].mean() for g in np.unique(groups)])
    return means.std(ddof=1) / np.sqrt(len(means))
```

**The data** is drawn from distributions that we choose, so the truth is known. The script compares each formula with the spread of 5,000 repeated samples, not with another formula.

> Run it yourself: `python code/sampling_lab.py`

**Table 1: four populations.** Flat, skewed, rare (1 in 100) and Cauchy, for samples of 1 to 1,000. Read it column by column:

- *Standard deviation of the means against* $\sigma/\sqrt{n}$. These should agree for the first three, at every $n$. This formula needs no bell curve.
- *Skewness against skew/$\sqrt{n}$.* It should fade at the predicted rate. The measured value is noisy, so look for the trend.
- *Share within 1.96 standard errors.* The target is 0.95. See how soon each population gets near it. At $n = 1$ and with rare events, a number close to 0.95 can be an accident of the few possible values, so read it together with the skewness.
- *Cauchy.* The script prints the width of the middle half of the means, because a standard deviation would be meaningless. In theory the width is 2 at every $n$.

**Table 2: groups.** 100 people, 10 photos each, correlation 0.5 inside a person, true rate 80%. We compare two ways to get the error: counting photos and counting people. Look at how often each range holds the true rate. A good method comes out near 0.95. Far below means false confidence. If the two come out the same, check that the correlation is really there.

**What the lab does not show.** Real data does not tell you its population or its $\rho$.

## 9. Where it goes wrong at work

**1. A biased sample.** If your test examples are the ones that were easy to label, the score is off by a fixed amount. The standard error does not contain that amount, and more examples of the same kind do not remove it. In the words of lesson 2.11, a larger $n$ cuts the variance, not the bias. The same goes for old test data when the users have changed.

**2. Not an average.** The maximum, the 99th percentile and the best of 20 runs do not follow this theorem. For many other statistics the bootstrap in lesson 2.14 helps, though not for the maximum.

**3. Comparing separate samples when you could compare the same one.** For two models, use the same examples and look at the difference for each one. The hard examples then cancel. [Lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) shows the effect.

**4. Stopping when it looks good.** The formula assumes that you fixed $n$ in advance. If you add examples until the score looks right, you chose the luck. Lesson 4.30 (How A/B tests go wrong) returns to this.

Before you report a score, ask: what is one independent unit here, a row, a person or a document? How many do I have? What is the standard error with *that* number?

## Exercises

**1. By hand.** A model scores 90% on 225 independent examples. What is the standard error? How many examples do you need for 1 point? (Answer: $\sqrt{0.9 \times 0.1} = 0.3$, and $0.3/15 = 0.02$, so 2 points. For 1 point you need 4 times as many, 900.)

**2. Is it a change?** Yesterday 52 of 100 users clicked, today 60 of 100 other users. Use $\sigma = 0.5$ for both. (Answer: each day has a standard error of 5 points, and the difference has $\sqrt{50} \approx 7.1$. A difference of 8 is about 1.1 standard errors. You cannot call it a change.)

**3. Skewness.** Your event happens 1 time in 50. How large must $n$ be before the skewness of the average is 0.2? (Answer: $(1 - 0.04)/\sqrt{0.02 \times 0.98} = 0.96/0.14 \approx 6.86$. Then $n = (6.86/0.2)^2 \approx 1{,}176$.)

**4. Find the real sample size.** A question answering system is tested on 600 questions: 30 documents with 20 questions each. The correlation inside a document is 0.3, and the score is 80%. Find the effective size and the honest standard error. You can pay for 600 more questions. Do you write them about the same 30 documents or about 30 new ones? (Answer: the design effect is $1 + 19 \times 0.3 = 6.7$, so the size is $600/6.7 \approx 90$ and the standard error $0.4/\sqrt{90} \approx 4.2$ points, not 1.6. With the same documents, $m = 40$ and the size is $1200/12.7 \approx 94$. With new ones it is $1200/6.7 \approx 179$. Take new documents.)

## Check yourself

<details>
<summary>What is the difference between the standard deviation and the standard error?</summary>

The standard deviation is the spread of single values. The standard error is the spread of the average of $n$ values, $\sigma/\sqrt{n}$. More data shrinks only the second one.
</details>

<details>
<summary>"We have a million rows, so the data is normal by the central limit theorem." What is wrong?</summary>

The theorem is about the average, not about the rows. A million skewed rows are still skewed.
</details>

<details>
<summary>Does the formula for the standard error need a bell curve?</summary>

No. It needs independent values with a finite variance. The bell curve is only needed to turn the standard error into a statement such as "95% of the time".
</details>

## Summary

- A score is an average of random values, so it moves from sample to sample. Its spread is $\sigma/\sqrt{n}$: 4 points at 80% on 100 examples.
- Four times the data halves the error. Chebyshev turns that into the law of large numbers.
- Averages of independent values with a finite variance approach a normal distribution. How fast depends on the skewness, so "30 is enough" is not a rule.
- Rows in groups count for less than they seem. Divide by $1 + (m-1)\rho$, or use one number per group.
- A standard error knows nothing about a biased sample.

**Next: [2.13 Maximum Likelihood](13-maximum-likelihood.md).** So far we asked how good an estimate is. Now we ask where estimates come from, and why squared error is the right loss for one kind of noise and the wrong one for another.

## Further reading

- [Seeing Theory](https://seeing-theory.brown.edu/), Brown University. Draw samples from different shapes and watch the averages.
- [Design effect](https://en.wikipedia.org/wiki/Design_effect), Wikipedia. The formula from section 6, which goes back to Leslie Kish, and versions for other ways of sampling.
