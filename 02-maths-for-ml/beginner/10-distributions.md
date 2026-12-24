# 2.10 Random Variables and Distributions

A service receives 2 requests a second on average. So we build it to handle 2 a second. Under the simplest model of random arrivals, it is overloaded in 32.3% of all seconds.

The average was right, but not enough. To choose a capacity we need to know how often 3, 4 or 5 requests arrive together, and for that we need a **distribution**: the full list of what can happen and how likely each case is.

By the end you will be able to:

- read a mass, a density and a cumulative curve, and not mix them up
- derive the binomial and the Poisson formula from a story about how data arise
- choose a distribution for a new problem and defend the choice
- draw samples from any distribution with one uniform random number, the step that picks a language model's next token
- notice when the chosen distribution is wrong

**You need:** [lesson 2.9](09-probability-and-bayes.md) and the number $e$ from [lesson 2.6](06-chain-rule-exp-log.md). **Time:** about 2 hours with the lab.

The code is in [`code/distributions_lab.py`](../code/distributions_lab.py). It needs NumPy and SciPy.

## 1. Two ways to describe chance

A **random variable** is a number that depends on chance: requests in the next second, the time until the next one, the class of the next image. We write it with a capital letter, $X$. A small letter, $x$ or $k$, is one value it may take.

It is **discrete** if you can list the values (0, 1, 2 requests), and **continuous** if it can be anything in a range (a wait of 0.2 seconds, or 0.2031).

### Mass, for values you can list

The **probability mass function** gives each value its probability, $P(X = k)$. No probability is negative, and together they add to 1. For "at most 2 requests", add the masses of 0, 1 and 2.

### Density, for a range

For a continuous variable that plan fails. The chance of waiting *exactly* 0.2 seconds, with endless zeros behind the 2, is 0.

We use a **density** $f(x)$ instead. Density is probability **per unit of $x$**, just as a population density is people per square kilometre. To get a probability, take the area under the curve over a range. The whole area is 1.

Example: a job starts at a random moment in the next half hour, with no moment preferred. Measure time in hours, from 0 to 0.5. The density is flat, and the area must be 1:

$$
f \times 0.5 = 1 \quad\Rightarrow\quad f = 2
$$

A density of 2 is not a mistake. **A density may be larger than 1. A probability may not.** The chance of starting between 0.1 and 0.2 hours is an area: $2 \times 0.1 = 0.2$.

Now measure the same time in minutes. The range is 30 wide, so the density is $1/30$. The number changed with the unit, but the chance for those six minutes is still $6 \times 1/30 = 0.2$. When you see a density, ask for the unit.

### The cumulative curve, for both

The **cumulative distribution function** answers "at most":

$$
F(x) = P(X \leq x)
$$

It climbs from 0 to 1 and never goes down. It makes ranges easy: $P(a < X \leq b) = F(b) - F(a)$, because the rows up to $b$, without the rows up to $a$, are the rows between them. For "more than", use $1 - F(x)$.

Reading the curve backwards gives a **quantile**. The value $x$ where $F(x) = 0.99$ is the 99th percentile. Capacity questions are quantile questions: which number is enough 99% of the time?

## 2. Yes or no, and one of many

**Bernoulli.** One yes or no: the user clicks or does not. It has one setting, $p$, the chance of yes. We code yes as 1 and no as 0:

$$
P(X = 1) = p, \qquad P(X = 0) = 1 - p
$$

**Categorical.** One pick from $K$ options, with probabilities $p_1, \dots, p_K$ that add to 1. An image classifier outputs one of these for each image. A language model outputs one for each step, with an option for every token it knows.

The numbers we give to categories are only names. If cat is 0, dog is 1 and car is 2, the average of a cat and a car is not a dog.

## 3. Count the yeses: the binomial

A model is right with probability 0.3 on each hard question. It gets 10 questions. What is the chance that exactly 3 are right?

We need two assumptions: the questions are **independent**, and each has the **same** chance. Now count.

**Step 1: one order.** Take the case where the first 3 are right and the other 7 are wrong. Independent events multiply:

$$
0.3^3 \times 0.7^7 = 0.027 \times 0.08235 = 0.0022236
$$

**Step 2: any order.** Any other order with 3 right and 7 wrong has the same factors, so it has the same chance. How many orders are there? Choose places for the 3 right answers: 10 ways for the first, 9 for the second, 8 for the third. But the same three places can be chosen in $3 \times 2 \times 1 = 6$ sequences, so divide:

$$
\binom{10}{3} = \frac{10 \times 9 \times 8}{3 \times 2 \times 1} = 120
$$

**Step 3: add them.** The orders cannot happen together, so their chances add up: $120 \times 0.0022236 = 0.2668$.

With letters, for $k$ successes in $n$ tries:

$$
P(X = k) = \binom{n}{k}\,p^k\,(1-p)^{n-k}
$$

This is the **binomial distribution**. "3 out of 10" is the most likely count here, and it still happens only about 27% of the time. A score on a small test moves a lot by luck alone.

**When not to use it.** If the 10 questions are about the same document, a model that misreads the document fails many of them together. Very high and very low counts are then more common than the formula says.

## 4. Count arrivals: the Poisson

Back to the service. Requests arrive at 2 a second on average. There is no fixed number of tries, so what is $n$?

Cut the second into $n$ tiny slots, so small that two requests never share one. Each slot has a chance of $2/n$ to hold a request, so the average stays $n \times 2/n = 2$. If the slots are independent, the count is binomial. Then let $n$ grow.

**Start with zero requests.** All slots are empty:

$$
P(X = 0) = \left(1 - \frac{2}{n}\right)^n
$$

| $n$ | 10 | 100 | 1000 |
|---|---|---|---|
| $(1 - 2/n)^n$ | 0.1074 | 0.1326 | 0.1351 |

It settles. To see where, take the log: $n \ln(1 - 2/n)$. For a tiny $x$, $\ln(1 - x) \approx -x$, because the slope of $\ln$ at 1 is 1. So the log goes to $n \times (-2/n) = -2$, and

$$
P(X = 0) = e^{-2} = 0.1353
$$

**Now any count.** Write $\lambda$ (lambda) for the average. Put $p = \lambda/n$ into the binomial and group the parts:

$$
P(X = k) = \frac{\lambda^k}{k!} \times
\underbrace{\frac{n(n-1)\cdots(n-k+1)}{n^k}}_{\to\ 1} \times
\underbrace{\left(1 - \frac{\lambda}{n}\right)^{n}}_{\to\ e^{-\lambda}} \times
\underbrace{\left(1 - \frac{\lambda}{n}\right)^{-k}}_{\to\ 1}
$$

Here $k! = k \times (k-1) \cdots 1$. The second part has $k$ factors on top and $k$ below, and each pair gets close to 1 when $n$ is huge. The last part is a number close to 1, raised to a fixed power. What remains is the **Poisson distribution**:

$$
P(X = k) = \frac{\lambda^k e^{-\lambda}}{k!}
$$

It has a single setting, the average. The story behind it: many chances for an event, each one tiny, all independent, with a steady rate.

### The capacity question

With $\lambda = 2$, start from $e^{-2} = 0.1353$. Each step to the next $k$ multiplies by $2/k$:

| Requests | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Probability | 0.1353 | 0.2707 | 0.2707 | 0.1804 | 0.0902 | 0.0361 |

A service that handles $c$ requests a second is overloaded when more than $c$ arrive. For $c = 2$ this is $1 - (0.1353 + 0.2707 + 0.2707) = 0.323$, the number from the start of the lesson.

| Capacity | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|
| Seconds with overload | 32.3% | 14.3% | 5.3% | 1.66% | 0.45% |

To stay under 1% we need a capacity of 6, three times the average. (We ignore requests left over from the second before. Lesson 11.5, Why busy systems get slow, adds the queue.)

## 5. Continuous shapes

**Uniform.** Flat between $a$ and $b$, like the job in section 1. The density is $1/(b-a)$.

**Exponential.** The waiting time in the Poisson story. You wait longer than $t$ seconds exactly when no request arrives in $t$ seconds. The average count in that time is $\lambda t$, so

$$
P(\text{wait} > t) = e^{-\lambda t}, \qquad F(t) = 1 - e^{-\lambda t}
$$

**Normal.** The bell curve, with a centre $\mu$ (mu) and a width $\sigma$ (sigma, the *standard deviation*, defined in lesson 2.11):

$$
f(x) = \frac{1}{\sigma\sqrt{2\pi}}\,\exp\left(-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2\right)
$$

Read it from the inside out:

- $z = (x - \mu)/\sigma$ counts how many widths $x$ is from the centre.
- $-z^2/2$ inside the exponential makes the curve symmetric, and makes it fall faster and faster as you move out.
- The factor in front makes the area 1. If $\sigma$ doubles, the curve is twice as wide, so it must be half as high.

The normal fits when a value is the **sum of many small, separate effects**, none of them in charge. Lesson 2.12 shows why. About 68.3% of the area lies within one $\sigma$ of the centre, 95.4% within two and 99.7% within three. Those shares hold for the normal curve only.

Its cumulative curve has no simple formula, so we use `scipy.stats.norm.cdf`.

**A common mistake.** Subtracting the mean and dividing by $\sigma$ is called standardising. It moves and stretches the axis. It does **not** make data normal: a lopsided column stays lopsided.

## 6. Choose by how the data arise

Do not start with a histogram and a list of names. Start with the story that made the numbers:

| How the data arise | Distribution | First thing to doubt |
|---|---|---|
| One yes or no | Bernoulli | Is $p$ the same for everyone? |
| One of $K$ options | Categorical | Are the options complete? |
| Yeses in a fixed number of tries | Binomial | Are the tries independent? |
| Events in a stretch of time, steady rate | Poisson | Is the rate steady? |
| Time until the next such event | Exponential | The same |
| No value in a range preferred | Uniform | Are the ends right? |
| Sum of many small effects | Normal | Does one effect dominate? Can it be negative? |
| Product of many small factors | Log-normal: its log is normal | Are there zeros? |

A defence of a choice has three sentences: the story, the assumption you trust least, and the check you did. For example: "Tickets per hour, so Poisson. I doubt the steady rate, because mornings are busier. So I fitted each hour of the day separately and compared the busiest hours with the formula."

Check the part that matters for the decision. A curve can match the middle of the data very well and be badly wrong about the busiest 1%.

## 7. Drawing samples

### Categories

A model has written "the cat sat on the" and gives these chances for the next token: mat 0.5, sofa 0.2, floor 0.2, roof 0.1.

Lay the options end to end on a line from 0 to 1. Each gets a stretch as long as its probability. Throw a uniform number $u$ at the line, and take the option it lands on.

![Four words laid end to end on a line from 0 to 1, with u = 0.62 landing on the second](../images/inverse-sampling.svg)

The ends of the stretches are the running totals: 0.5, 0.7, 0.9, 1.0. For $u = 0.62$, the first total above it is 0.7, so we pick "sofa". This works because $u$ lands in a stretch of length 0.2 exactly 20% of the time.

```python
def pick_category(probabilities, u):
    cumulative = np.cumsum(probabilities)
    cumulative = cumulative / cumulative[-1]
    return np.searchsorted(cumulative, u, side="right")
```

Two details are easy to get wrong:

- **Rounding.** The running total may end at 0.9999999 instead of 1. A $u$ above that would fall off the end and give a token that does not exist. Dividing by the last total makes it exactly 1, and NumPy's `random()` never returns 1 itself.
- **`side="right"`.** It returns the first total strictly **above** $u$. NumPy can return exactly 0. If the first token has probability 0, its total is also 0, and `side="left"` would then pick a token that can never happen.

This is the step that picks a language model's next token when it *samples*. How its scores become probabilities, and what temperature does, is in lesson 2.23. In PyTorch the step is [`torch.multinomial`](https://docs.pytorch.org/docs/2.16/generated/torch.multinomial.html), and in NumPy it is `rng.choice` with `p`.

### Any distribution

The running total was the cumulative curve. So the rule is general: **draw a uniform $u$, and find the $x$ where $F(x) = u$.** Write that $x$ as $F^{-1}(u)$.

Why does it work? Suppose $F$ is continuous and always rising. We need the chance that our sample is at most $x$:

$$
P(F^{-1}(u) \leq x) = P(u \leq F(x)) = F(x)
$$

The first step applies $F$ to both sides, which keeps the order because $F$ rises. The second is true because a uniform number falls below 0.7 exactly 70% of the time.

For the exponential, solve $u = 1 - e^{-\lambda t}$ for $t$:

$$
e^{-\lambda t} = 1 - u \quad\Rightarrow\quad t = -\frac{\ln(1 - u)}{\lambda}
$$

With $\lambda = 2$ and $u = 0.5$, $t = 0.693/2 = 0.347$ seconds. So half of all gaps are shorter than 0.347 seconds, although the average gap is 0.5 seconds. Random arrivals look clumped, even when nothing causes the clumps.

## 8. The formulas in code

```python
def poisson_pmf(k, rate):
    return math.exp(k * math.log(rate) - rate - math.lgamma(k + 1))
```

We work in logs and take `exp` once at the end. `math.lgamma(k + 1)` is $\ln(k!)$. Computed directly, $k!$ is too large for a normal floating point number once $k$ passes 170.

At work, use [`scipy.stats`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.poisson.html). The names are the same for every distribution:

| Method | Gives |
|---|---|
| `pmf` or `pdf` | mass or density |
| `cdf` | $P(X \leq x)$ |
| `sf` | $P(X > x)$, often more accurate far out than `1 - cdf` |
| `ppf` | the quantile, which is $F^{-1}$ |

So `stats.poisson.sf(2, 2)` is the overload for a capacity of 2. Check the settings. The exponential takes `scale`, which is $1/\lambda$ and not $\lambda$. The uniform takes a start and a **width**, not a start and an end.

## 9. The lab: does the Poisson capacity hold?

> Run it yourself: `python code/distributions_lab.py`

After the checks, the script tests the two samplers. It lays exponential gaps end to end, counts the arrivals in each second, and prints their shares beside the Poisson formula. If the two columns are close, you have seen that gaps and counts are two views of one process.

Then comes the experiment.

**What is compared.** Two rules for choosing a capacity, with a target of at most 1% of seconds in overload:

- **Poisson rule:** measure the average on day 1, and take the 99% quantile of a Poisson with that average.
- **Observed rule:** take the 99% quantile of the counts on day 1, with no distribution at all.

**On which data.** Two kinds of simulated traffic with the same average of 2 a second. The steady kind always has a rate of 2. The bursty kind picks a rate for each minute: 1 a second in 80% of minutes, and 6 in the other 20%. The average is $0.8 \times 1 + 0.2 \times 6 = 2$.

**How it stays honest.** The capacity is chosen on day 1 and the overload is measured on day 2. Both rules see the same two days. The score is the average overload over 200 repeats, with the range that holds the middle 95% of them.

**How to read it.**

- On steady traffic, both rules should meet the target. With a full day of data the Poisson rule has no advantage to show. Its strength is a short record.
- On bursty traffic, look at whether the range for the Poisson rule includes 1%. If the whole range is above it, the model has failed, and more data will not repair it.
- Compare the capacities too. If the observed rule needs more, that is the real price of bursts.
- The observed rule can miss too, because day 2 has a different number of busy minutes.

## 10. Where it breaks

### Bursts

We can work out the bursty case by hand. Use the Poisson formula for each kind of minute and mix them with the law of total probability from lesson 2.9. For a capacity of 5:

- quiet minutes, rate 1: more than 5 requests in 0.06% of seconds
- busy minutes, rate 6: more than 5 requests in 55.4% of seconds

$$
0.8 \times 0.0006 + 0.2 \times 0.5543 = 0.111
$$

Overload 11.1% of the time, where the Poisson with the same average says 1.66%. That is almost 7 times as much, and it comes in whole bad minutes.

There is a quick test. For a Poisson, the *variance* (the average squared distance from the mean, lesson 2.11) equals the mean. Divide the variance of your counts by their mean. Near 1 agrees with a steady rate. Well above 1 means bursts. Then find the reason, such as the time of day or one large customer, and model each group separately. If you cannot find it, the [negative binomial](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.nbinom.html) has one more setting for the extra spread.

### A normal curve for something that cannot be negative

Suppose response times have a mean of 100 ms and a standard deviation of 80 ms. A normal model says this about times below zero:

$$
z = \frac{0 - 100}{80} = -1.25, \qquad P(X < 0) = 0.106
$$

It claims that 10.6% of requests finish before they start. That is also a warning about the high end: data like this usually have a long tail to the right, so the model may call very slow requests rarer than they are. Take logs and look again, or use the observed percentiles.

If the mean were 100 and the standard deviation 5, zero would be 20 widths away and the same model would do no harm. The question is not "is it exactly true?" but "is it wrong where I use it?"

### The setting is only an estimate

We used $\lambda = 2$ as if we knew it. In real work it comes from a sample, and next month may differ. Work out the overload for a few rates around your estimate before you decide.

## Exercises

**1. Density.** A sensor error is uniform between -0.1 and 0.1 volts. What is the density? What is the chance that the error is above 0.05?

<details>
<summary>Answer</summary>

The range is 0.2 wide, so the density is 5. The area from 0.05 to 0.1 is $5 \times 0.05 = 0.25$.
</details>

**2. Sampling.** With the four tokens of section 7, which ones do $u = 0.05$, $u = 0.7$ and $u = 0.93$ pick? Ignore rounding.

<details>
<summary>Answer</summary>

"mat", "floor" and "roof". For $u = 0.7$, the first total strictly above it is 0.9, not 0.7.
</details>

**3. Sharing.** Ten independent services each get 2 requests a second and each can handle 4. Someone suggests one shared service that handles 40. The sum of independent Poisson counts is again Poisson. Compare the overload with `stats.poisson.sf`, then find how small the shared service can be with the same overload as before.

<details>
<summary>Answer</summary>

Each small service is overloaded 5.3% of the time. The shared one has a rate of 20, and more than 40 arrive about 0.0025% of the time. A shared capacity of 28 gives 3.4%, and 27 gives 5.2%, so 27 does the work of 40. But if all ten are busy at the same moment, sharing gains far less.
</details>

**4. Pick and defend.** Choose a distribution for each, and name the assumption you trust least: (a) correct answers of a model on 200 separate questions; (b) crashes per week of one server; (c) the number of tokens in a user's message; (d) which of 5 support teams gets a ticket.

<details>
<summary>Answer</summary>

(a) Binomial with $n = 200$. Doubt independence: are any questions about the same source? (b) Poisson. Doubt the steady rate: one crash may cause the next. (c) None of the simple ones is safe. It is a positive count with a long tail, so try the log-normal as a rough model, or use the observed percentiles. (d) Categorical. Doubt that the shares are the same each week.
</details>

## Check yourself

<details>
<summary>What is the link between the binomial and the Poisson?</summary>

Cut time into very many slots, each with a tiny chance, and keep the average fixed. The binomial becomes a Poisson.
</details>

<details>
<summary>Your request counts have a mean of 50 and a variance of 400. What does that tell you?</summary>

The ratio is 8, far above 1. The rate is probably not steady, so a Poisson would promise too little overload. Look for groups with different rates.
</details>

## Summary

- An average does not tell you how often you will be far from it. A distribution does.
- Mass is a probability. Density is probability per unit, and only its area is a probability.
- Binomial: yeses in a fixed number of independent tries. Poisson: the same with endless tiny tries at a steady rate.
- Choose by how the data arise, then doubt the weakest assumption and check the part your decision depends on.
- To sample from any distribution, draw a uniform number and read the cumulative curve backwards.

**Next: [2.11 Expectation, Variance and Covariance](11-expectation-and-variance.md).** We squeeze a distribution into a few numbers, and find out when averaging two models helps.

## Further reading

- [Probability for Computer Scientists, Poisson Distribution](https://chrispiech.github.io/probabilityForComputerScientists/en/part2/poisson/). The same derivation at a slower pace.
- [NIST gallery of distributions](https://www.itl.nist.gov/div898/handbook/eda/section3/eda366.htm). Shapes and formulas for many more distributions.
