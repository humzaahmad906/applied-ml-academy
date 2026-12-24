# 4.36 Bayesian Models: Keeping the Whole Belief

A chain has 500 shops. Head office sorts them by the share of visitors who buy, and sends a prize to the top five. The winners all have a rate of 100%. They also all had one or two visitors last week.

The bottom five are tiny shops too. The list does not show who is good. It shows who is small, because a rate from two visitors can be anything.

The rate alone hides how little we know. A **Bayesian model** keeps the whole belief: every possible rate, and how plausible each one is.

By the end you will be able to:

- turn a starting belief and some counts into a new belief, by hand
- say what a credible range promises, and what a confidence interval promises
- let small groups borrow from large ones, by an amount that the data chooses
- write a Metropolis sampler and check whether you may trust it
- describe a belief about a whole curve with a Gaussian process

**You need:** lessons [2.9](../../02-maths-for-ml/beginner/09-probability-and-bayes.md), [2.10](../../02-maths-for-ml/beginner/10-distributions.md), [2.13](../../02-maths-for-ml/beginner/13-maximum-likelihood.md) (section 7) and [2.14](../../02-maths-for-ml/beginner/14-confidence-intervals.md). **Time:** about 3 hours with the lab.

The code is in [`code/bayes_lab.py`](../code/bayes_lab.py). All shops are made up.

## 1. From one number to a curve

A shop has a true rate $p$, the chance that a visitor buys. Before we see data, we know something about shops: around 20% is normal. Write that as a curve over all values of $p$, the **Beta distribution**:

$$
\text{Beta}(\alpha, \beta): \quad f(p) \propto p^{\alpha - 1}(1-p)^{\beta - 1}
$$

The sign $\propto$ means "equal up to a constant". The constant makes the area 1, and it does not move the shape.

Now $k$ of $n$ visitors buy. By Bayes' rule, the new belief is proportional to prior times likelihood:

$$
p^{\alpha-1}(1-p)^{\beta-1} \times p^{k}(1-p)^{n-k} = p^{\alpha+k-1}(1-p)^{\beta+n-k-1}
$$

That is a Beta curve again, $\text{Beta}(\alpha + k,\ \beta + n - k)$. **The update is only counting.** Buyers go to the first number, the others to the second. A prior that keeps its form like this is called **conjugate**.

Lesson 2.13 used the same product and kept only its highest point. Here we keep the curve. Two facts about it:

$$
\text{mean} = \frac{\alpha}{\alpha+\beta}, \qquad \text{variance} = \frac{\text{mean} \times (1 - \text{mean})}{\alpha + \beta + 1}
$$

The sum $\alpha + \beta$ is the **strength**: the number of imagined visitors that the belief is worth.

**By hand.** Take the prior $\text{Beta}(2, 8)$: mean 0.2, worth 10 visitors. Then 3 of 5 visitors buy.

- New belief: $\text{Beta}(5, 10)$.
- Mean: $5/15 = 0.333$. The plain rate is 0.6, and five visitors are not enough to believe it.
- Variance: $0.333 \times 0.667/16 = 0.0139$, so the standard deviation is 0.118.

Tomorrow, 1 of 4 buys. Start from $\text{Beta}(5, 10)$ and get $\text{Beta}(6, 13)$. Taking all nine visitors at once gives the same.

### What the curve can answer

One number answers one question. A curve answers any question about $p$:

- **Is the rate above 25%?** The area above 0.25 is 0.742. So: 74%.
- **Will the next visitor buy?** Average $p$ over the belief: 0.333.
- **Will the next two both buy?** Average $p^2$. Since $E[p^2] = \text{variance} + \text{mean}^2$, this is $0.0139 + 0.1111 = 0.125$.

The last answer is not $0.333^2 = 0.111$. If the first one buys, the shop is probably a good one, and that makes the second purchase more likely. Whoever plugs in one best number loses this effect, and is too sure about anything that depends on several visitors.

## 2. Credible and confident

Cut 2.5% off each end of $\text{Beta}(5, 10)$ and you have 0.128 to 0.581. This is a 95% **credible interval**. It means what most people think a confidence interval means: *given the prior and the data, the rate lies in here with a chance of 95%.*

Lesson 2.14 said that you may not read a confidence interval like that. The two make different promises:

| | Confidence interval | Credible interval |
|---|---|---|
| Fixed | the true rate | the data you saw |
| Varies | the data you might have seen | the rates you think possible |
| 95% belongs to | the recipe, over many tests | this one range |
| Needs | no prior | a prior |

Remember the game of 2.14: a hidden number, and two tosses that show it plus 1 or minus 1. The recipe was right 75% of the time, but after seeing 6 and 8 you were certain of 7. A Bayesian starts with "all whole numbers are equally likely", applies Bayes' rule, and gets 100% for 7. After 8 and 8 it is 50% for 7 and 50% for 9. The credible answer uses what *these* data say.

**The numbers are often close.** With 50 right of 50 and the flat prior $\text{Beta}(1, 1)$, the belief is $\text{Beta}(51, 1)$. Its area up to $x$ is $x^{51}$, so the lower end of the 95% range solves $x^{51} = 0.025$, which gives 0.930. The Wilson range of 2.14 began at 0.929. With much data and a mild prior, the two meet.

**The price is the prior.** The 95% is only as good as the belief you started with. So write the prior down, and try a second reasonable one. If the decision changes, the data have not settled the question, and that is worth reporting.

## 3. Many groups: borrow from the others

Back to the shops. There are three ways to estimate their rates:

- **No pooling:** each shop alone. Two buyers of two visitors is 100%. That is the list that went wrong.
- **Complete pooling:** one rate for all. Small shops are safe, and real differences are gone.
- **Partial pooling:** each shop has its own rate, but all rates come from one common curve.

The third one is a **hierarchical model**, a model with levels:

$$
p_j \sim \text{Beta}(\alpha, \beta), \qquad k_j \sim \text{Binomial}(n_j, p_j)
$$

If we know $\alpha$ and $\beta$, each shop is the update of section 1. With $s = \alpha + \beta$, its mean can be written as

$$
\frac{\alpha + k_j}{s + n_j} = w_j\,\frac{k_j}{n_j} + (1 - w_j)\,\frac{\alpha}{s}, \qquad w_j = \frac{n_j}{n_j + s}
$$

It is a mix of the shop's own rate and the common mean. The weight depends on how many visitors the shop has compared with $s$. You have met this: it is the smoothing of target encoding ([lesson 4.6](../beginner/06-preparing-features.md)), with $s$ as the number of pretend rows. There, we picked that number. Now the data can tell us.

### Learn the strength from the shops

The observed rates differ for two reasons: the shops really differ, and luck. Let $\tau^2$ be the variance of the true rates. With $n$ visitors in each shop, luck adds the average of $p(1-p)/n$. Since $E[p^2] = \tau^2 + \mu^2$, the average of $p(1-p)$ is $\mu - \mu^2 - \tau^2$. So

$$
\text{variance of the observed rates} = \tau^2 + \frac{\mu(1-\mu) - \tau^2}{n}
$$

**By hand.** Say many shops with 20 visitors each have a mean rate of 0.2, and their rates have a variance of 0.012.

- Then $0.012 = \tau^2 + (0.16 - \tau^2)/20$, so $0.95\,\tau^2 = 0.004$ and $\tau^2 = 0.00421$. Two thirds of the spread was luck.
- A Beta curve has $\tau^2 = \mu(1-\mu)/(s+1)$, so $s + 1 = 0.16/0.00421 = 38$, and $s = 37$.
- The common curve is $\text{Beta}(7.4,\ 29.6)$.

Now apply it to four shops of different sizes:

| Shop | Own rate | Belief, mean |
|---|---|---|
| 2 of 2 | 1.000 | 9.4/39 = 0.241 |
| 0 of 5 | 0.000 | 7.4/42 = 0.176 |
| 8 of 20 | 0.400 | 15.4/57 = 0.270 |
| 120 of 400 | 0.300 | 127.4/437 = **0.292** |

![Four shops pulled towards the common average, the small ones most](../images/pulled-to-the-middle.svg)

The big shop with 30% now leads, and the shop with 100% is third. If the shops hardly differed, $\tau^2$ would be near 0, $s$ huge, and everybody would get the common mean. If they differed a lot, $s$ would be small, and each shop would mostly speak for itself.

This shortcut treats 37 as a fact. With 500 shops that is fine. With eight, 37 could as well be 10 or 200, and the ranges come out too narrow. The full answer puts a prior on $\mu$ and $s$ too. Then no simple formula is left, and we need another way to handle a belief.

## 4. Sampling: walk around in the belief

For most models we can compute the *height* of the posterior at any point, as prior times likelihood, but not the constant that makes its area 1. With ten unknowns, a grid of 100 steps each has $100^{10}$ points.

The way out: do not compute the curve, **draw samples from it**. With thousands of draws, the mean is their average, and "above 25%" is the share of draws above 0.25.

The **Metropolis** method draws with a walk. Stand at a point $x$ with height $h(x)$.

1. Propose a random step to $y$, with steps in both directions equally likely.
2. If $h(y) \ge h(x)$, go there.
3. If not, go there with chance $h(y)/h(x)$. Otherwise stay, and **count $x$ again**.

**By hand.** For $\text{Beta}(5, 10)$ the height is $h(p) = p^4(1-p)^9$. We stand at 0.3 and propose 0.4:

$$
\frac{h(0.4)}{h(0.3)} = \left(\frac{0.4}{0.3}\right)^4 \left(\frac{0.6}{0.7}\right)^9 = 3.160 \times 0.2497 = 0.789
$$

Draw a uniform number. Below 0.789 we move, otherwise we stay. From 0.4 to 0.3 we would always move. The unknown constant would stand above and below the line, so it cancels. That is the whole trick.

**Why does it give the right curve?** Suppose many walkers are already spread out in proportion to $h$. Take two points with $h(x) > h(y)$. The flow from $x$ to $y$ is proportional to $h(x) \times \frac{h(y)}{h(x)} = h(y)$. The flow back is $h(y) \times 1$. They are equal for every pair, so the crowd keeps its shape. And if steps can reach every region, a walker that starts elsewhere ends up spread like the crowd.

```python
for i in range(steps):
    there = here + rng.normal(0, width, len(here))
    new_height = log_density(there)
    if np.log(1 - rng.random()) < new_height - height:
        here, height, accepted = there, new_height, accepted + 1
    path[i] = here
```

We work in logs, because the product of many small likelihoods rounds to 0. The line `path[i] = here` stands *outside* the `if`. Saving only the moves is a common bug: the refusals are what makes high places count more.

For the shops, the walk needs only two numbers, $\mu$ and $s$, because each shop's own rate can be averaged out with a formula. We walk in the log-odds of $\mu$ and the log of $s$, so that no step can leave the allowed range. Then for every draw of the two, section 3 gives the shops.

## 5. May you trust the walk?

A sampler always returns numbers. Three things go wrong.

**It has not arrived.** The first steps depend on the start. Throw them away (the **warm-up**).

**It is stuck.** Start several walks far apart. If they have forgotten their starts, they agree. **R-hat** measures it: compare the variance *within* the walks with the variance you get when you include the gaps between them.

By hand, with two far too short walks: 1, 2, 3 and 5, 6, 7. Each has variance $W = 1$. The means are 2 and 6, with variance 8. With $n = 3$ steps:

$$
\hat R = \sqrt{\frac{\frac{n-1}{n}W + 8}{W}} = \sqrt{0.667 + 8} = 2.94
$$

Near 1, the walks look alike. At 2.94 they live in different places.

**It moves too slowly.** Neighbouring draws are alike, so 10,000 draws are worth fewer. If the correlation between draws $t$ steps apart is $\rho_t$, the **effective sample size** is

$$
\text{ESS} = \frac{\text{draws}}{1 + 2(\rho_1 + \rho_2 + \dots)}
$$

If $\rho_t = 0.9^t$, the sum in the bracket is $0.9/0.1 = 9$, so 10,000 draws are worth $10{,}000/19 = 526$.

The step width decides. Tiny steps are nearly always accepted and get nowhere. Huge steps are nearly always refused.

[Vehtari and others](https://arxiv.org/abs/1903.08008) recommend at least four walks, an R-hat below 1.01 and an effective size above 400. They use an improved R-hat, which also notices walks with the same mean and different widths. Ours does not.

These checks cannot prove success. If all walks miss the same region, they agree perfectly. So also **test the code on a belief you know**, such as $\text{Beta}(5, 10)$, before you use it on one you do not.

They also say nothing about the *model*. For that, draw rates from the posterior, simulate new data from each, and compare with the real data. If real shops have far more zeros than any simulated chain of shops, the model is wrong, however well it was sampled.

## 6. A belief about a curve: Gaussian processes

So far the unknown was a rate. Now it is a whole function. You bake test cakes at a few temperatures, each test costs a day, and you want to guess the quality in between, with a range.

A **Gaussian process** starts from one statement: *values at nearby points are alike.* A **kernel** says how alike, for example

$$
k(a, b) = \exp\left(-\frac{(a-b)^2}{2\ell^2}\right)
$$

This is the covariance (lesson 2.11) of the curve's values at $a$ and $b$. Before any data, each value has mean 0 and variance 1. The **length** $\ell$ says how far "nearby" reaches.

**One measurement, by hand.** With $\ell = 1$ we measure $f(0) = 2$. What about $f(1)$? The covariance is $c = e^{-0.5} = 0.6065$. Split $f(1)$ into $c \cdot f(0)$ and a rest $r = f(1) - c\,f(0)$. The covariance of $r$ with $f(0)$ is $c - c \times 1 = 0$. For normal values that means independent, so the measurement says nothing about $r$, and $r$ keeps mean 0 and variance $1 - c^2$. So

$$
\text{mean} = 0.6065 \times 2 = 1.213, \qquad \text{variance} = 1 - 0.6065^2 = 0.632
$$

Close to the measurement we would be nearly sure. At a distance of 5, $c$ is almost 0, and the belief is back at mean 0 and variance 1. **It knows where it does not know.**

**Many measurements.** Let $K$ hold the kernel between all measured points, plus the noise variance on its diagonal, and let $\mathbf{c}$ hold the kernel between them and the new point:

$$
\text{mean} = \mathbf{c}^T K^{-1} \mathbf{y}, \qquad \text{variance} = 1 - \mathbf{c}^T K^{-1} \mathbf{c}
$$

With $f(0) = 2$ and $f(2) = 0$, the point 1 has $\mathbf{c} = (0.6065, 0.6065)$, and the two measured points have $k(0, 2) = e^{-2} = 0.1353$. By symmetry both get the weight $0.6065/1.1353 = 0.534$. The mean is $0.534 \times 2 = 1.068$ and the variance $1 - 2 \times 0.6065 \times 0.534 = 0.352$. The second measurement made us surer.

A good use is choosing the **next experiment**: measure where the range is widest, or where a high value is still possible. Tools that tune the settings of an expensive model often work this way.

The price: $K$ has a row for every measurement, and solving with it takes time that grows with $n^3$. Ten times the rows is a thousand times the work. So this is a method for tens to a few thousand rows and few columns.

## 7. The tools at work

For Gaussian processes, use scikit-learn. It finds the length by maximum likelihood, and `WhiteKernel` learns the noise:

```python
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel

model = GaussianProcessRegressor(RBF() + WhiteKernel(), normalize_y=True, n_restarts_optimizer=5)
mean, sd = model.fit(X, y).predict(X_new, return_std=True)
```

Its default noise is almost zero, so without that kernel the curve is forced through every noisy point. With it, `sd` includes the learned noise: it is the spread of a new *measurement*, wider than our belief about the curve itself.

For everything else, use a language for such models, for example PyMC. You write the story of the data, and it does the sampling:

```python
import arviz as az
import pymc as pm

with pm.Model():
    mean = pm.Deterministic("mean", pm.math.sigmoid(pm.Normal("m", -1.5, 1)))
    strength = pm.Deterministic("strength", pm.math.exp(pm.Normal("log_s", 3, 1)))
    rate = pm.Beta("rate", alpha=mean * strength, beta=(1 - mean) * strength, shape=len(n))
    pm.Binomial("bought", n=n, p=rate, observed=yes)
    idata = pm.sample(chains=4, random_seed=0)
az.summary(idata, ci_prob=0.95)
```

`observed` marks the data. The table shows mean, 95% range, R-hat and effective size for each unknown. (Written for PyMC 6 and ArviZ 1, [current on 23 December 2026](https://pypi.org/project/pymc/). We have not run this block.)

PyMC does not walk blindly. Its sampler, NUTS, uses the slope of the log height to make long moves that are still accepted, so it copes with hundreds of unknowns. It also warns about **divergences**: places where the belief is too sharply curved to follow. Do not ignore them. In models with levels, a typical cause is that the spread between groups may be near zero. The [PyMC guide](https://www.pymc.io/projects/examples/en/latest/diagnostics_and_criticism/Diagnosing_biased_Inference_with_Divergences.html) shows the usual repair, which writes each group as "mean plus spread times a standard normal".

**When is it worth it?** When you have many small groups, real knowledge from before, few expensive measurements, or a decision that needs the whole range. With a million rows and one prediction per row, boosting with a calibration check is simpler.

## 8. The lab

> Run it yourself: `python code/bayes_lab.py`

It first tests the code against every sum above, and our Gaussian process against scikit-learn. Then:

**Part 1: is 95% true?** It draws 20,000 shops from $\text{Beta}(7.4, 29.6)$, shows each 20 visitors, and counts how often the credible range holds the true rate. It does so for three priors: the one that made the shops, a flat one, and one that is sure of 50%. The first must land near 0.95, because then the prior is simply true. For the others, look at the width and the error as well as the count.

**Part 2: three step widths** on $\text{Beta}(5, 10)$, whose mean and spread we know. For each, read the accepted share, R-hat and effective size, and guess from these alone which one to trust. Then look at the mean and check your guess.

**Part 3: pooling.** Sixty shops with 2 to 400 visitors, in 20 made-up worlds, sampled with the walk of section 4. It compares three estimates with the true rates, for small and large shops apart. If partial pooling is no better than the shops' own rates in the *large* ones, that is no failure: there is little to borrow. The shops here do come from one Beta curve, so this is a friendly test.

**Part 4: the next measurement.** A Gaussian process chooses six points by itself, with a length that is too short, sensible or too long. Look at the error, and at how much of the true curve lies in the 95% band. A small band in the wrong place is the dangerous case.

## 9. Where it breaks

**1. A prior that shuts a door.** Where the prior is zero, the posterior is zero, whatever the data say. A narrow prior in the wrong place does nearly the same.

**2. Groups that are not alike.** Partial pooling assumes that you could swap the shops' names without knowing it. If ten of them are airport shops, they get pulled towards the street shops. Give the airports their own mean.

**3. Fair on average, unfair to one.** The pulled estimates have a smaller error over all shops. A truly brilliant tiny shop is still told that it is ordinary, until it has more visitors. Remember this when a score decides about people ([lesson 4.17](../intermediate/17-explanations-and-fairness.md)).

**4. Rows that belong together.** If one family of five counts as five visitors, the belief gets too narrow. Bayes does not repair a wrong likelihood.

## Exercises

**1. By hand.** The prior is $\text{Beta}(1, 4)$, and 4 of 15 buy. Give the new belief, its mean and its standard deviation. (Answer: $\text{Beta}(5, 15)$, mean 0.25, variance $0.1875/21 = 0.00893$, standard deviation 0.094.)

**2. By hand.** With $\text{Beta}(7.4, 29.6)$, which shop has the higher mean: 3 of 3, or 30 of 100? (Answer: $10.4/40 = 0.26$ and $37.4/137 = 0.273$. The second.)

**3. By hand.** Shops with 50 visitors each have a mean rate of 0.5 and a variance of rates of 0.005. What do you conclude? (Answer: luck alone gives $0.25/50 = 0.005$. So $\tau^2 = 0$: no sign of real differences. Pool completely.)

**4. By hand.** A walk on $h(p) = p^4(1-p)^9$ stands at 0.4 and proposes 1.2. What happens? (Answer: the belief is 0 outside 0 to 1, so the ratio is 0. It stays, and 0.4 is counted again.)

**5. Harder.** Rank the four shops of section 3 by the chance that their rate is above 0.35, not by the mean. Use `stats.beta(a, b).sf(0.35)`. Why does the order change? (Answer: 8 of 20 leads with 9.2%, then 2 of 2 with 6.4%, 0 of 5 with 0.5%, and 120 of 400 with 0.45%. The big shop has the best mean, but we know it well enough to rule out 0.35. Little data leaves room for surprises.)

## Check yourself

<details>
<summary>R-hat is 1.00 for every unknown. Is the result right?</summary>

The walks agree with each other. They may all miss a region, and the model itself may be wrong. Test the sampler on a known belief, and compare simulated data with real data.
</details>

## Summary

- With a Beta prior, the update is counting: buyers to $\alpha$, the others to $\beta$. The belief answers any question about the rate.
- A credible range speaks about this case and needs a prior. A confidence range speaks about the recipe.
- Partial pooling pulls small groups to the common mean, and the data choose how hard.
- Metropolis needs only ratios of heights. Check it with several walks, R-hat, effective size and a case you know.
- A Gaussian process is a belief about a curve. It is wide where you have not measured.

**Next: [4.37 Bandits: Learn While You Choose](37-bandits.md).** A test spends weeks on the worse choice. With a belief about each choice, you can move people away from the worse one while you are still learning.

## Further reading

- Morey and others, [*The Fallacy of Placing Confidence in Confidence Intervals*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4742505/) (2016). More games like the one in section 2.
- [*A Primer on Bayesian Methods for Multilevel Modeling*](https://www.pymc.io/projects/examples/en/latest/generalized_linear_models/multilevel_modeling.html). Pooling with real radon data in PyMC.
- Rasmussen and Williams, [*Gaussian Processes for Machine Learning*](https://gaussianprocess.org/gpml/) (2006). Free online. Chapter 2 has the algorithm that our code follows.
