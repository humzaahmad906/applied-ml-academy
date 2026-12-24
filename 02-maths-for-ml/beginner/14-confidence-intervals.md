# 2.14 Confidence Intervals and the Bootstrap

You test a model on 50 images. It gets all 50 right. Somebody asks how sure you are, so you use the textbook formula: the score plus or minus 1.96 standard errors. It answers **100% plus or minus 0**. After fifty images, the formula claims that the model will never fail.

It cannot know that. A model that fails once in every hundred images passes a test of 50 more often than not, because $0.99^{50} = 0.605$.

By the end you will be able to:

- say what a 95% range means, and what it does not mean
- derive the Wilson range for a pass rate and work it out by hand
- put a range on the mean of a few numbers, and on the difference between two models
- write the bootstrap in ten lines, and say when it fails

**You need:** lesson [2.10](10-distributions.md) (binomial), [2.11](11-expectation-and-variance.md) (variance) and [2.12](12-sampling-and-clt.md) (standard error). **Time:** about 2 hours with the lab.

The code is in [`code/intervals_lab.py`](../code/intervals_lab.py). It needs `numpy` and `scipy`.

## 1. What does "95%" promise?

The model has a **true rate** $p$: the share it would get right if we could test it on every image of this kind. We never see $p$. We see $\hat p$ ("p hat"), the share it got right on our $n$ test images. That is an **estimate**. A **confidence interval**, or range, is two numbers computed from the data, one below and one above the estimate.

Now imagine a hundred teams. Each draws its own test set and computes a range for the same model with the same recipe. The ranges differ, because the images differ. The true rate does not move.

![Eight ranges from eight test sets around one fixed true rate. One of them misses it.](../images/ranges-move.svg)

A recipe is a **95% recipe** if, in the long run, 95% of the ranges it produces contain the truth. That share is called its **coverage**. In the sketch, most ranges cross the line and one does not. The team that got the bad one has no way to see it.

So the 95% belongs to the recipe, not to the one range on your desk. Is that just word play? A small game shows it is not.

### A game with a hidden number

I think of a whole number $\theta$. I toss a fair coin twice. Each time, I show you $\theta + 1$ for heads and $\theta - 1$ for tails. You must name $\theta$. Your recipe is:

- if the two numbers differ, say the one in the middle
- if they are the same, say that number minus 1

How often are you right? The numbers differ half of the time, and then you are always right, because one is $\theta - 1$ and the other $\theta + 1$. They are the same half of the time, and then you are right only if both tosses were heads, which is half of those cases. Together: $0.5 \times 1 + 0.5 \times 0.5 = 0.75$. This is a 75% recipe.

Now I show you 6 and 8. Are you 75% sure of your answer? No. You are certain: it is 7. And if I show you 8 and 8, you are not 75% sure either. It is a coin flip between 7 and 9.

The 75% is true for the recipe over many games. In one game, the data can tell you more, or less. The same holds for a 95% range. You may read it as "values of $p$ that fit the data well". "There is a 95% chance that the true rate is in here" is not what was computed. To say that, you need a starting belief about $p$ and Bayes' rule, as in lesson [2.9](09-probability-and-bayes.md).

## 2. The simple range

Lesson 2.12 gave us two facts. The standard error of a pass rate is $\sqrt{p(1-p)/n}$. And for large $n$, the estimate $\hat p$ follows a bell curve around $p$. A bell curve has 95% of its mass within 1.96 standard deviations of the middle. We write $z = 1.96$. So about 95% of the time

$$
|\hat p - p| \le z\sqrt{\frac{p(1-p)}{n}}
$$

The right side contains $p$, which we do not know. The simple range takes a shortcut and puts $\hat p$ in its place:

$$
\hat p \;\pm\; z\sqrt{\frac{\hat p(1-\hat p)}{n}}
$$

**By hand.** 45 of 50 are right, so $\hat p = 0.9$. The standard error is $\sqrt{0.9 \times 0.1 / 50} = 0.0424$. Times 1.96 this is 0.083. The range is **81.7% to 98.3%**.

That looks sensible. Now put in $\hat p = 1$. The standard error is $\sqrt{1 \times 0 / 50} = 0$, and we get the silly answer from the start of the lesson. The shortcut is to blame. It used the *estimate* to guess how noisy the estimate is. When the estimate happens to be 100%, it concludes that there is no noise.

### How bad is it, exactly?

For a pass rate we can compute the coverage with a sum, because there are only $n + 1$ possible results.

Take a true rate of 0.95 and 20 images. By the binomial formula, all 20 pass with chance $0.95^{20} = 0.358$. In that case the simple range is "100% plus or minus 0", and it misses 0.95. So **the "95%" range already fails 35.8% of the time**, before we look at any other result.

What about the rest? With 16, 17, 18 or 19 right, the range contains 0.95. With 15 right it runs from 56.0% to 94.0% and just misses, and with fewer it misses too. The four good cases have chances 0.013, 0.060, 0.189 and 0.377. They add up to 0.639. The recipe says 95% and delivers about 64%.

The function `coverage` in the script does this sum for any recipe, any $n$ and any $p$. There is no randomness in it.

## 3. The Wilson range

Edwin Wilson published the repair in 1927. Do not take the shortcut. Go back to the line before it and ask: **for which values of $p$ is our result not surprising?** Keep every such $p$. The ends of the range are the values where the distance is exactly $z$ standard errors:

$$
(\hat p - p)^2 = z^2\,\frac{p(1-p)}{n}
$$

Here $p$ is the unknown and the noise is computed from $p$ itself. This is an equation of degree two, so we can solve it. To keep it short, write $c = z^2/n$. Then:

$$
\hat p^2 - 2\hat p\,p + p^2 = c\,p - c\,p^2 \qquad \text{(open both brackets)}
$$

$$
(1 + c)\,p^2 - (2\hat p + c)\,p + \hat p^2 = 0 \qquad \text{(bring everything to the left)}
$$

The school formula for $a p^2 + b p + d = 0$ gives

$$
p = \frac{(2\hat p + c) \pm \sqrt{(2\hat p + c)^2 - 4(1+c)\hat p^2}}{2(1+c)}
$$

Open the part under the root: $4\hat p^2 + 4\hat p c + c^2 - 4\hat p^2 - 4c\hat p^2 = 4c\,\hat p(1 - \hat p) + c^2$. Divide top and bottom by 2 and put $c = z^2/n$ back:

$$
p = \frac{\hat p + \dfrac{z^2}{2n} \pm z\sqrt{\dfrac{\hat p(1-\hat p)}{n} + \dfrac{z^2}{4n^2}}}{1 + \dfrac{z^2}{n}}
$$

[Lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) uses this formula for test scores.

### By hand

**45 of 50.** $z^2 = 3.8416$, so $c = 3.8416/50 = 0.0768$.

- Middle: $(0.9 + 0.0384)/1.0768 = 0.8715$
- Half: $1.96 \times \sqrt{0.0018 + 0.000384}/1.0768 = 1.96 \times 0.04674/1.0768 = 0.0851$

The range is **78.6% to 95.7%**. The simple range was 81.7% to 98.3%. Wilson sits lower, and it is not symmetric around 90%. That is right: there is more room below 90% than above it.

**50 of 50.** With $\hat p = 1$ the equation becomes $(1+c)p^2 - (2+c)p + 1 = 0$, which factors into $(p - 1)\big((1+c)p - 1\big) = 0$. So the upper end is 1 and the lower end is

$$
\frac{1}{1 + c} = \frac{n}{n + z^2} = \frac{50}{53.84} = 0.929
$$

The range is **92.9% to 100%**. Remember the short form: if everything passed, the lower end is $n/(n + 3.84)$. For 20 of 20 it is 83.9%.

### What the formula is doing

Look at the middle. Let $x$ be the number of passes, so $\hat p = x/n$. Multiply top and bottom by $n$:

$$
\text{middle} = \frac{x + z^2/2}{n + z^2} \approx \frac{x + 1.92}{n + 3.84}
$$

It is the pass rate you would get after adding about two passes and two fails that never happened. In lesson [2.13](13-maximum-likelihood.md) a prior belief acted in the same way.

```python
def wilson(good, n, z=1.96):
    p, c = good / n, z * z / n
    middle = (p + c / 2) / (1 + c)
    half = z * math.sqrt(p * (1 - p) / n + c / (4 * n)) / (1 + c)
    return middle - half, middle + half
```

**Is Wilson perfect?** No. For a true rate of 0.95 and $n = 20$, the sum gives a coverage of 0.925. That is under 95%, though far better than 0.639. The coverage moves up and down as $n$ and $p$ change, because the number of passes jumps in whole steps.

## 4. The mean of a few numbers

A pass rate has only passes and fails. Often each example gives a score instead, such as seconds or points. For the mean of $n$ such values, the simple range is $\bar x \pm 1.96\, s/\sqrt n$, where $s$ is the sample standard deviation (dividing by $n - 1$).

But $s$ is an estimate too. With five values, it is sometimes far too small by luck, and then the range is far too narrow.

William Gosset worked out the repair in 1908, writing as "Student". If the values come from a bell curve, then $(\bar x - \mu)/(s/\sqrt n)$ does not follow a bell curve. It follows a wider shape, the **t distribution**, with one setting called the degrees of freedom, $n - 1$. We replace 1.96 with a larger number:

| Values $n$ | 5 | 10 | 30 | 100 |
|---|---|---|---|---|
| Use instead of 1.96 | 2.776 | 2.262 | 2.045 | 1.984 |

**By hand.** Five values: 2, 4, 4, 5, 10.

- Mean: $25/5 = 5$
- Squared distances from the mean: $9 + 1 + 1 + 0 + 25 = 36$
- $s = \sqrt{36/4} = 3$, and the standard error is $3/\sqrt5 = 1.342$
- Half: $2.776 \times 1.342 = 3.72$

The range is **5 ± 3.72**, so 1.28 to 8.72. With 1.96 it would have been 5 ± 2.63. For five values from a bell curve, a range with 1.96 has a coverage of only 87.8%.

By 100 values the difference hardly matters. And with five values, the promise leans on the bell curve assumption, which five values cannot check.

## 5. The bootstrap

Now you need a range for the median, or for a score that rates a list of search results, such as nDCG. There may be no simple formula.

In 1979 Bradley Efron described a way around this. We would like to draw new test sets from the world and watch the score change. We cannot. But our sample is the best picture of the world that we have. So **draw new samples from the sample**:

1. Draw $n$ rows from your $n$ rows, **with replacement**. Some rows appear twice or three times, others not at all.
2. Compute the score on this new set.
3. Do this 10,000 times.
4. Sort the results. Cut off the lowest 2.5% and the highest 2.5%. What is left is the range.

Why with replacement? Without it, $n$ draws from $n$ rows give the same rows back every time, and the score never changes.

### By hand, with every possible draw

Take three values: 2, 4, 9. There are $3 \times 3 \times 3 = 27$ possible draws, all equally likely.

Take the **median** (the middle value). It is 2 if at least two of the three draws are a 2. All three are a 2 in 1 draw. Exactly two are a 2 in $3 \times 2 = 6$ draws. So the median is 2 in 7 of 27 draws. In the same way it is 9 in 7 of 27. In the remaining 13 it is 4. No theory was needed.

Now the **mean**, where we can compare with a formula. One draw from $\{2, 4, 9\}$ has mean 5 and variance $(9 + 1 + 16)/3 = 8.667$. A mean of three draws has variance $8.667/3 = 2.889$, by lesson 2.11. So the bootstrap says that the standard error is $\sqrt{2.889} = 1.70$.

The formula from section 4 uses $n - 1$: $s^2 = 26/2 = 13$, and $\sqrt{13/3} = 2.08$. The bootstrap is **smaller**, by the factor $\sqrt{(n-1)/n}$. For three values that is 0.816, for five 0.894, and for 100 it is 0.995.

So with many rows the bootstrap agrees with the formula, and it still works where no formula exists. With few rows it is too sure of itself.

### The code

```python
def bootstrap(values, statistic=np.mean, rounds=10_000, seed=0):
    values = np.asarray(values)
    n = len(values)
    rng = np.random.default_rng(seed)
    results = [statistic(values[rng.integers(0, n, n)]) for _ in range(rounds)]
    low, high = np.percentile(results, [2.5, 97.5])
    return float(low), float(high)
```

Two details matter:

- `rng.integers(0, n, n)` picks **row numbers**. If `values` is a table, whole rows move together.
- `rounds` is not your sample size. More rounds make the two cut-off points steadier. They do not make the range narrower. For that you need more rows.

This is the **percentile** version, the simplest one. It assumes that the rows are **independent** and that they look like the data you care about.

## 6. Two models on the same examples

Usually you want to know if B beats A. Both were tested on the same five tasks and got these points:

| Task | 1 | 2 | 3 | 4 | 5 | Mean |
|---|---|---|---|---|---|---|
| A | 2 | 4 | 6 | 8 | 10 | 6 |
| B | 3 | 5 | 6 | 10 | 11 | 7 |
| B minus A | 1 | 1 | 0 | 2 | 1 | 1 |

**The wrong way.** Treat them as two separate groups. The variances are 10 for A and 11.5 for B. For independent groups, variances add, so the standard error of the gap is $\sqrt{10/5 + 11.5/5} = \sqrt{4.3} = 2.07$. With about 8 degrees of freedom we use 2.306, and the range is $1 \pm 4.78$.

**The right way.** Take the difference on each task. The differences 1, 1, 0, 2, 1 have mean 1 and squared distances $0 + 0 + 1 + 1 + 0 = 2$. So $s = \sqrt{2/4} = 0.707$, the standard error is $0.707/\sqrt5 = 0.316$, and the range is $1 \pm 2.776 \times 0.316 = 1 \pm 0.88$. That is 0.12 to 1.88, all of it above zero.

Same numbers, and a range five times narrower. Why? From lesson 2.11:

$$
\text{Var}(B - A) = \text{Var}(A) + \text{Var}(B) - 2\,\text{Cov}(A, B)
$$

Task 5 is easy for both models and task 1 is hard for both. The scores rise and fall together, so the covariance is large, and we subtract it twice. The first method ignored that term. The second is called a **paired** comparison:

```python
low, high = bootstrap(scores_b - scores_a)
```

People often draw the range of A and the range of B, see that they overlap, and say "no difference". That does not follow. **Compute the range of the difference.**

## 7. The lab

> Run it yourself: `python code/intervals_lab.py` (no data to download)

The script first checks the hand sums of this lesson and stops with an error if one is wrong. Then come three experiments. In each, we choose the truth ourselves, so we can count how often a range contains it.

**Part 1: pass rates.** It prints the exact coverage of both formulas for several $n$ and $p$. A fair recipe is near 0.95. Look first at small $n$ with a true rate near 1. Do not expect Wilson to win every row. Where the two are close, the simple formula is good enough.

**Part 2: skewed data.** It draws values that are mostly small with a few large ones, like waiting times, and compares the t range with the bootstrap at 5, 20 and 100 values. If both are well under 0.95 at five values, that is the lesson: no method rescues five skewed values. If the bootstrap is lower than t there, remember the factor $\sqrt{(n-1)/n}$.

**Part 3: rows that belong together.** Forty people give ten photos each. We compute the range twice, once drawing photos and once drawing people. If only the second is near 0.95, you see the first problem of section 8.

Parts 2 and 3 repeat each experiment 400 times, so their shares have noise too. The standard error of a share near 0.95 is $\sqrt{0.95 \times 0.05/400} = 0.011$.

## 8. Where ranges break

**Rows that belong together.** Ten photos of one person are not ten independent rows. Every method so far assumes independent rows, so it gives a range that is too narrow. In lesson 2.12, 1,000 rows in groups of ten, with correlation 0.5 inside a group, were worth about 182.

The bootstrap has an easy repair: **draw the unit that is independent**. Put each person in one row of a table and draw rows:

```python
table = scores.reshape(people, photos_per_person)   # one row per person
low, high = bootstrap(table)
```

A person is now in or out with all ten photos. The same goes for sentences from one document and frames from one video.

**The maximum.** Bootstrap the largest of 50 values. A new draw can never contain anything larger than the largest value you have seen, so no part of the range lies above it. And how often does a draw contain that value at all? It is missing from one pick with chance $49/50$, and from all 50 with chance $(49/50)^{50} = 0.364$. So 63.6% of the 10,000 results are the same number. The method needs a score that changes smoothly when the data change a little, such as a mean or an error rate.

**A difference that is always zero.** If two models agree on every example, all differences are 0, every draw gives 0, and the bootstrap reports a range from 0 to 0. This is the "100% plus or minus 0" mistake again. [Lesson 7.36](../../07-llm-applications/advanced/36-did-it-get-better.md) shows a formula that repairs it.

**The wrong data.** All ranges in this lesson measure one thing: the luck of which rows you drew. If all your photos were taken in daylight, the range says nothing about night. If the labels are wrong, the range is a precise statement about wrong labels.

**Choosing after looking.** If you try 20 versions and give the range of the best one, the range is centred on a lucky number. More on this in the next lesson.

## 9. At work

SciPy has all of this:

```python
from scipy import stats

stats.binomtest(45, 50).proportion_ci(method="wilson")
stats.t.interval(0.95, df=4, loc=5, scale=3 / 5**0.5)
stats.bootstrap((diff,), np.mean, method="percentile", rng=0)
```

Two warnings from the documentation, checked on 23 December 2026. The default of [`proportion_ci`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html) is not Wilson but an "exact" method (Clopper-Pearson), so name the method you want. And [`stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) uses a version called BCa by default, which corrects the percentile range for bias and skew. So its numbers will differ a little from ours.

When you report, give four things: the score, the range, the number of independent units, and the method. For example: "90%, 95% Wilson range 78.6 to 95.7, 50 images".

## Exercises

**1. No failures yet.** A model made 0 dangerous mistakes in 30 tests. What is the upper end of the Wilson range for its mistake rate? (Answer: by the same algebra as "all passed", it is $z^2/(n+z^2) = 3.84/33.84 = 11.4\%$. Zero in 30 is not proof of safety.)

**2. By hand.** Differences on four examples are 1, 3, 2, 2. Give the 95% t range. The number for four values is 3.182. (Answer: the mean is 2, $s = \sqrt{2/3} = 0.816$, the standard error is 0.408, and the range is $2 \pm 1.30$.)

**3. Wrong unit.** A test has 600 questions about 12 documents, 50 for each. Which rows do you draw in the bootstrap, and is the range likely to be wider or narrower than when you draw questions? (Answer: draw documents. It is wider if questions about the same document tend to pass or fail together.)

**4. What does it not mean?** Your range for the accuracy is 78.6% to 95.7%. Mark each sentence true or false. (a) 95% of images are scored between these values. (b) If we repeat the test many times, 95% of the results land in this range. (c) The recipe catches the true rate in about 95% of tests. (d) A model with a true rate of 80% could easily give this result. (Answer: a is false, single images are right or wrong. b is false, new ranges and results centre on the truth, not on your estimate. c is true. d is true, because 80% is inside.)

## Check yourself

<details>
<summary>Does a 95% range hold the truth with a chance of 95%?</summary>

The recipe does, over many repeated tests. One finished range either holds it or not.
</details>

## Summary

- A 95% range comes from a recipe that catches the truth in 95% of repeated tests. The 95% describes the recipe, not one range.
- The simple range for a pass rate breaks near 0% and 100%. With $n = 20$ and a true rate of 0.95 it catches the truth only 64% of the time.
- Wilson keeps every $p$ for which the result is not surprising. If all $n$ pass, its lower end is $n/(n + 3.84)$.
- The bootstrap draws new samples from your sample. It works for almost any smooth score, needs independent rows, and is too sure of itself when rows are few.
- For two models, compute the range of the paired difference.

**Next: [2.15 Is It Luck? Permutation Tests](15-permutation-tests.md).** We turn the question around: if the new model were no better at all, how often would we see a gain like this?

## Further reading

- Wilson, [*Probable Inference, the Law of Succession, and Statistical Inference*](https://doi.org/10.1080/01621459.1927.10502953) (Journal of the American Statistical Association, 1927).
- Brown, Cai and DasGupta, [*Interval Estimation for a Binomial Proportion*](https://doi.org/10.1214/ss/1009213286) (Statistical Science, 2001). For small samples it recommends Wilson or one other method (Jeffreys).
- Efron, [*Bootstrap Methods: Another Look at the Jackknife*](https://doi.org/10.1214/aos/1176344552) (Annals of Statistics, 1979).
