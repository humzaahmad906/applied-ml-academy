# 2.13 Maximum Likelihood

Squared error, absolute error, log loss. They are often taught as a menu. In fact each one is the same idea applied to a different story about how your data got noisy. The idea is called **maximum likelihood**: choose the settings that make the data you saw as unsurprising as possible.

By the end you will be able to:

- write down the likelihood of a small dataset and find its top by hand
- derive squared error, absolute error and log loss, each from a story about noise
- explain what a prior does, and why it behaves like extra data
- spot the cases where maximum likelihood gives a confident and silly answer

**You need:** derivatives and logarithms ([2.5](05-derivatives.md), [2.6](06-chain-rule-exp-log.md)), distributions ([2.10](10-distributions.md)), expectation and variance ([2.11](11-expectation-and-variance.md)). **Time:** about 2 hours with the lab.

The code is in [`code/likelihood_lab.py`](../code/likelihood_lab.py).

## 1. The problem

A courier made three trips on the same route. They took 1, 2 and 9 hours. You need one number $m$ to quote for the next trip.

Choose the $m$ with the smallest total error. But error measured how? Try the two usual ways:

| Guess $m$ | Sum of squared errors | Sum of absolute errors |
|---|---|---|
| 2 | $1 + 0 + 49 = 50$ | $1 + 0 + 7 = 8$ |
| 4 | $9 + 4 + 25 = 38$ | $3 + 2 + 5 = 10$ |

Squared error prefers 4, the mean. Absolute error prefers 2, the median. Each is the best possible under its own rule, as we will prove.

So who is right? The two rules disagree about the 9. Squared error treats it as strong evidence that trips are longer than we thought. Absolute error treats it as a bad day.

So the disagreement is about how trips behave. We must say what we believe about the noise. Likelihood turns such a belief into a loss.

## 2. Likelihood

Take something simpler first. A model is given 10 test questions and passes 7. Each question has the same unknown chance $p$ of a pass, independent of the others. What is $p$?

If $p = 0.5$, the chance of one exact order of 7 passes and 3 fails is $0.5^7 \times 0.5^3 = 0.000977$. If $p = 0.7$, it is $0.7^7 \times 0.3^3 = 0.002224$. The data is about 2.3 times as likely under the second value.

We can do this for any candidate:

$$
L(p) = p^7 (1-p)^3
$$

This is the **likelihood** of $p$. It asks: if $p$ were the truth, how probable is the data I have?

| Candidate $p$ | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| $L(p) \times 1000$ | 0.977 | 1.792 | 2.224 | 1.678 | 0.478 |

**Maximum likelihood** picks the candidate at the top. The answer is called the **maximum likelihood estimate**, or MLE.

**The formula is the same, but a different thing varies.** In lesson 2.10 we fixed $p$ and asked about different data. Those probabilities add up to 1. Here the data is fixed, because it has already happened, and $p$ varies. These values need not add up to 1. So $L(0.7)$ is *not* the chance that $p$ is 0.7. It is the chance of the data if $p$ is 0.7. Swapping the two is the mistake of the fraud alarm in lesson [2.9](09-probability-and-bayes.md).

**Constant factors do not matter.** Without the order, "7 of 10" gets a factor of 120, the number of possible orders. It multiplies every candidate equally, so the top stays put.

## 3. Take the log, then find the top

With independent data, the likelihood is a product with one factor per example. On a computer that fails. Take $0.5^{1100}$, the chance of 1,100 fair coin flips in one exact order. The smallest positive number that a 64-bit float can hold is about $4.9 \times 10^{-324}$, which is $0.5^{1074}$. So the product becomes exactly 0. With enough data that happens for *every* candidate, and there is no top left to find.

The logarithm fixes it. $\ln$ always increases, so the top stays at the same $p$. And it turns a product into a sum:

$$
\ln(0.5^{1100}) = 1100 \times \ln 0.5 = -762.5
$$

A sum is also easy to differentiate one example at a time, so a training step can read only a few rows (lesson [2.21](../intermediate/21-momentum-and-adam.md)).

### Derive 0.7

Let $k$ be the number of passes and $n$ the number of questions. The **log-likelihood** is

$$
\ell(p) = k \ln p + (n-k)\ln(1-p)
$$

The derivative of $\ln p$ is $1/p$. The derivative of $\ln(1-p)$ is $-1/(1-p)$, by the chain rule. At the top the slope is zero:

$$
\frac{k}{p} - \frac{n-k}{1-p} = 0
$$

Multiply both sides by $p(1-p)$, which is allowed because $p$ is strictly between 0 and 1:

$$
k - kp = np - kp
\quad\Rightarrow\quad
\hat p = \frac{k}{n}
$$

The hat means "estimate".

A zero slope could also be a bottom (lesson [2.8](08-gradient-descent.md)), so check the second derivative. It is $-k/p^2 - (n-k)/(1-p)^2$, which is negative everywhere. There is one top and we found it.

Put numbers in:

- at $p = 0.7$: $7 \ln 0.7 + 3 \ln 0.3 = -2.497 - 3.612 = -6.109$
- at $p = 0.5$: $10 \ln 0.5 = -6.931$

The gap is 0.823, and $e^{0.823} = 2.28$, the ratio from section 2. **A difference of log-likelihoods is the log of a ratio.** The raw value means little by itself.

That was a lot of calculus for 0.7. The gain is that the same steps work when intuition fails: write the chance of one example, multiply, take logs, find where the slope is zero.

## 4. Bell-shaped noise gives squared error

Back to the courier. Story one:

> Each trip takes $m$ hours plus noise, and the noise follows a normal distribution with mean 0 and standard deviation $\sigma$.

The density of one trip $x_i$ is, from lesson 2.10,

$$
\frac{1}{\sqrt{2\pi\sigma^2}} \exp\left(-\frac{(x_i-m)^2}{2\sigma^2}\right)
$$

The density can stand in for a probability. The chance of landing in a tiny window of width $w$ is about density times $w$, and $w$ is the same for every candidate, so it drops out.

Take the log. The log undoes the exp:

$$
\ln(\text{density}) = -\tfrac12\ln(2\pi\sigma^2) - \frac{(x_i-m)^2}{2\sigma^2}
$$

Add up over $n$ trips:

$$
\ell(m, \sigma) = -\frac n2 \ln(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_i (x_i-m)^2
$$

$m$ appears only in the last sum, with a minus sign in front. So the largest $\ell$ comes with the smallest $\sum_i (x_i-m)^2$. **Squared error is maximum likelihood under bell-shaped noise with one fixed spread.** The value of $\sigma$ does not move this top.

**The best $m$.** Set the slope to zero: $\sum_i (x_i - m) = 0$, so $m = \frac1n\sum_i x_i$. The mean. For the courier, $12/3 = 4$.

**The best spread.** Write $v = \sigma^2$ and $S = \sum_i(x_i-m)^2$. The parts with $v$ are $-\frac n2 \ln v - \frac{S}{2v}$. Set the slope in $v$ to zero:

$$
-\frac{n}{2v} + \frac{S}{2v^2} = 0 \quad\Rightarrow\quad \hat v = \frac Sn
$$

For the courier that is $38/3 = 12.67$. It divides by $n$, not $n-1$. See section 9.

**Nothing changes when $m$ is a model.** Replace $m$ by a prediction $\hat y_i$ that depends on weights and inputs. The same algebra says: to maximise the likelihood, minimise $\sum_i(y_i-\hat y_i)^2$. So the line with the smallest squared misses, which gradient descent found in lesson [2.8](08-gradient-descent.md), is the maximum likelihood line under this story. You may still use squared error when the noise is not normal, but the line is then no longer the *most likely* fit.

## 5. Pointed noise gives absolute error

Story two:

> Most trips are close to $m$, but a very long one is not that strange.

The **Laplace distribution** describes this. Its density is a pointed tent with heavier tails than the bell:

$$
\frac{1}{2b}\exp\left(-\frac{|x_i - m|}{b}\right)
$$

$b$ sets the width. Take logs and add up:

$$
\ell(m,b) = -n\ln(2b) - \frac1b \sum_i |x_i-m|
$$

The same argument applies. The best $m$ makes $\sum_i|x_i-m|$ smallest. **Absolute error is maximum likelihood under Laplace noise.**

**The best $m$ is the median.** Move $m$ to the right by a tiny step. Every point on the left gets further away by that step, and every point on the right gets closer by it. So the slope of the sum is (points on the left) minus (points on the right). It is zero when the two sides balance, and that is the definition of the median. For 1, 2, 9 it is 2. The 9 could be 90 and the answer would not move.

![Two noise shapes above, and the loss that each one becomes after taking minus the log](../images/noise-to-loss.svg)

A bell falls off so fast that an error of 5 spreads is almost impossible, so the squared loss does a lot to avoid one. The tent has thicker tails, so its loss grows only in a straight line.

### Who was right about the courier?

Give each story its best settings and compare the log-likelihoods:

- **Bell:** $m = 4$, $\hat v = 12.67$. Since $S/\hat v = n$, the total is $-\frac32(\ln(2\pi \times 12.67) + 1) = -8.065$.
- **Laplace:** $m = 2$, and the same kind of step gives $\hat b = 8/3$, the average distance. The total is $-3(\ln(2\times 8/3) + 1) = -8.022$.

The gap is 0.043, a ratio of 1.04. The data barely prefers the second story. Three trips cannot tell you the shape of the noise. You need more of them, or knowledge of the route. If rare road closures cause the long trips, the pointed story fits.

Also ask what the number is for. If you pay by the hour for a hundred trips, you want the mean. If you want a time that is met on half of the trips, you want the median.

## 6. Yes-or-no data gives log loss

Story three: each example has a label $y_i$ that is 1 or 0, and its own chance $p_i$ of being 1, given by the model.

The chance of the label we saw is $p_i$ if $y_i = 1$ and $1-p_i$ if $y_i=0$. One expression covers both cases, because a power of zero gives 1:

$$
p_i^{\,y_i}(1-p_i)^{1-y_i}
$$

Take the log, add up, and put a minus in front so that smaller is better:

$$
-\ell = -\sum_i \big[\, y_i\ln p_i + (1-y_i)\ln(1-p_i) \,\big]
$$

This is **log loss**, also called binary cross-entropy. It is section 2 with a different coin for each example.

**By hand.** Three emails with labels spam, not spam, spam. The model says 0.9, 0.2 and 0.6 for spam. The chances it gave to what really happened are 0.9, 0.8 and 0.6.

- Likelihood: $0.9 \times 0.8 \times 0.6 = 0.432$
- Loss: $0.105 + 0.223 + 0.511 = 0.839$, or 0.280 per email

### The recipe

A minus log-likelihood is called a **negative log-likelihood**, or NLL. The whole method is one line: *write the chance of one example, take minus the log, average over the examples.*

| Story about one example | Loss, after dropping constants |
|---|---|
| Prediction plus bell-shaped noise, same spread everywhere | $(y-\hat y)^2$ |
| Prediction plus Laplace noise, same width everywhere | $\lvert y-\hat y\rvert$ |
| A yes or no with chance $p$ | $-y\ln p-(1-y)\ln(1-p)$ |
| One of $K$ classes with chances $p_1,\dots,p_K$ | $-\ln p_{\text{right class}}$ |
| A count with Poisson rate $\lambda$ | $\lambda - y\ln\lambda$ |

You will derive the last row in exercise 3. The fourth row trains classifiers and language models (lesson [2.22](../intermediate/22-entropy-and-cross-entropy.md)).

When someone proposes a loss, ask which story it tells. Squared error on spam labels says that a label is a number with bell-shaped noise around it, which is a strange belief.

## 7. A prior: imagined data

A model passes 3 questions out of 3. The formula $k/n$ gives $\hat p = 1$: it can never fail. Nobody believes that after three questions.

If you know something beforehand, you have to add it. A **prior** is a curve $\pi(p)$ that says how believable each value was before the data arrived. By Bayes' rule, belief after the data is proportional to prior times likelihood. A handy prior for a chance is

$$
\pi(p) \propto p^{a}(1-p)^{b}
$$

because the product keeps its shape:

$$
p^{a}(1-p)^{b} \times p^{k}(1-p)^{n-k} = p^{k+a}(1-p)^{(n-k)+b}
$$

This is exactly the likelihood of $k+a$ passes and $(n-k)+b$ fails. So we already know the top:

$$
\hat p = \frac{k+a}{n+a+b}
$$

**The prior acts like $a$ extra passes and $b$ extra fails that you imagined before you started.** With one of each, 3 of 3 becomes $4/5 = 0.8$. Picking the top of prior times likelihood is called the **MAP** estimate, for "maximum a posteriori".

The prior fades as data arrives. With 300 of 300, it gives $301/302 = 0.997$.

> Optional, go deeper: the rest of this section. It explains the penalties of lesson [4.7](../../04-machine-learning/beginner/07-overfitting-and-regularization.md) and the priors of lesson [4.36](../../04-machine-learning/advanced/36-bayesian-models.md).

**The same trick gives weight penalties.** Suppose the courier's $m$ is itself drawn from a normal distribution around 0 with spread $\tau$. The prior adds $-m^2/(2\tau^2)$ to the log-likelihood. Turn it into a loss and multiply by $2\sigma^2$:

$$
\sum_i (x_i-m)^2 + \frac{\sigma^2}{\tau^2}\, m^2
\quad\Rightarrow\quad
\hat m = \frac{\sum_i x_i}{n + \sigma^2/\tau^2}
$$

If $\sigma = \tau$, the courier estimate is $12/4 = 3$. It is as if there had been a fourth trip, of 0 hours. For a model's weights this is the squared penalty known as ridge or L2. Its strength is a ratio: how noisy the data is against how large you expect the weights to be. Course 4 uses it. A prior is a real claim, so it can be wrong. "Around 0 hours" is a poor belief about trips.

## 8. Build it

The simplest method tries every candidate:

```python
def grid_best(log_likelihood, candidates):
    values = np.array([log_likelihood(c) for c in candidates])
    return candidates[np.argmax(values)]
```

With 100 candidates each, three unknowns already need a million tries. Real models need the slope.

**Which variable do we climb in?** If we step in $p$ directly, a step can land at 1.03, and the log of a negative number is undefined. So we climb in a **score** $s$ that may be any number, and set $p = \sigma(s)$, the sigmoid function of lesson 2.6, not a spread.

From lesson 2.6, $dp/ds = p(1-p)$. By the chain rule:

$$
\frac{d\ell}{ds} = \left(\frac kp - \frac{n-k}{1-p}\right)p(1-p) = k(1-p) - (n-k)p = k - np
$$

The fractions cancel. What is left is *passes seen minus passes expected*. Divide by $n$ to get the average, and the climb is one line:

```python
def ascend(passes, n, lr=1.0, steps=200, prior=0):
    passes, n = passes + prior, n + 2 * prior
    s = 0.0
    for _ in range(steps):
        s += lr * (passes / n - sigmoid(s))
    return sigmoid(s)
```

**By hand.** Start at $s = 0$, so $p = 0.5$. The slope is $0.7 - 0.5 = 0.2$, and the new score is 0.2, which gives $p = 0.550$. The next slope is 0.150, the score becomes 0.350, and $p = 0.587$. The steps shrink as $p$ nears 0.7.

We add the slope because we want the top. Libraries subtract the slope of the NLL, which is the same step. We average, so the learning rate does not have to change when $n$ does.

This slope, "seen minus expected", comes back in lesson [2.23](../intermediate/23-softmax.md) with many classes.

## 9. Where it breaks

**1. Small data gives extreme answers.** With 3 of 3, the slope is $1 - p$, which is positive for every score. The climb never ends. The same happens to a classifier whose classes can be separated perfectly. A prior gives it a place to stop.

**2. The variance comes out low.** The MLE for the variance divides by $n$. Let $\mu$ be the true mean and $\bar x$ the sample mean. Write $x_i - \mu = (x_i-\bar x) + (\bar x-\mu)$ and square. The cross terms add up to zero, which leaves:

$$
\sum_i (x_i-\bar x)^2 = \sum_i (x_i-\mu)^2 - n(\bar x-\mu)^2
$$

On average the first term on the right is $n\sigma^2$ and the second is $n \times \sigma^2/n = \sigma^2$. So the expected sum is $(n-1)\sigma^2$, and the MLE is on average $\frac{n-1}{n}\sigma^2$. With $n = 5$ it reports 80% of the true variance.

**3. Copies count as evidence.** We multiplied because the examples were independent. If ten rows are one photo saved ten times, the formula still counts ten pieces of evidence (lesson [2.12](12-sampling-and-clt.md)).

**4. The story is wrong.** Maximum likelihood finds the best settings *within* your story. Fit a bell to data with two humps and you get the best bell, perhaps centred where there is no data at all.

**5. A bigger model always looks better.** If a model can copy a simpler one and then adjust further, its best likelihood on the same data cannot be lower. Compare models on data that neither has seen.

**6. There may be no top.** See exercise 4.

## 10. At work

For standard distributions, SciPy has a `fit` method:

```python
from scipy import stats

mu, sigma = stats.norm.fit(times)        # location, spread
centre, b = stats.laplace.fit(times)     # location, width
total = stats.norm.logpdf(times, loc=mu, scale=sigma).sum()
```

The [`fit` documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.rv_continuous.fit.html) (checked 23 December 2026) says that the default method is maximum likelihood, that the result may be only a local top, and that `floc` and `fscale` hold a parameter fixed. Use `logpdf`, never `np.log(pdf(x))`, because the density of a far point can round to zero before you take the log. And `norm.fit` returns the spread that divides by $n$.

In larger models, the loss function *is* the NLL and the optimiser is the climb. Training a language model on text is maximum likelihood on next tokens. It asks for a high chance of the training text, not for true or helpful text.

## 11. Lab: does the right story pay?

Should the noise decide between mean and median? Test it where the truth is known.

- **Data:** simulated samples from four populations. Normal noise, Laplace noise, normal noise where one point in ten has a spread ten times as large, and a skewed population (exponential with mean 1).
- **Compared:** the mean and the median, both as guesses for the true mean.
- **Score:** squared error of the guess, averaged over 5,000 repeats, for samples of 5, 25 and 101.
- **Keeping it honest:** both methods see the same samples. So we take the difference on each sample, with a 95% range for its average.

> Run it yourself: `python code/likelihood_lab.py`

First write down who should win in each row. For the outlier row, think about what one far point does to a mean.

**How to read it.** A negative difference means that the median had the smaller error.

- *The range lies below zero:* the median is the better guess for this population and size.
- *The range lies above zero:* the mean is better. That is the price of guarding against outliers that were not there.
- *The range crosses zero:* these repeats cannot separate them.

Then follow the median's error in the skewed rows as the sample grows. This population has mean 1 and median $\ln 2 = 0.693$. So the median settles on a value we did not ask for, and its squared error heads for $(1-0.693)^2 = 0.094$ instead of 0. More data does not fix that.

The script also prints the "3 of 3" estimate after more and more steps, and the average variance estimate next to the $\frac{n-1}{n}$ from section 9.

## Exercises

**1. By hand.** A model fails 2 of 8 tests. Find the MLE for the pass rate and its log-likelihood. Then add one imagined pass and one fail. (Answer: $6/8 = 0.75$. $6\ln 0.75 + 2\ln 0.25 = -1.726 - 2.773 = -4.499$. With the prior, $7/10 = 0.7$.)

**2. Two instruments.** A precise scale reads 10 with a spread of 1. A cheap one reads 13 with a spread of 2. Both have bell-shaped noise around the true weight $m$. Find the most likely $m$. (Answer: minimise $(10-m)^2 + (13-m)^2/4$. The slope is zero when $(10-m) + (13-m)/4 = 0$, so $m = (10 + 3.25)/1.25 = 10.6$. Unequal spreads turn into weights of one over the variance.)

**3. Counts.** A page gets $y$ clicks an hour, and you model the count as Poisson with rate $\lambda$: the chance is $\lambda^y e^{-\lambda}/y!$. Derive the loss for one hour, then the best $\lambda$ for the counts 2, 3 and 7. (Answer: minus the log is $\lambda - y\ln\lambda + \ln y!$, and the last part has no $\lambda$. For the total, the slope is $3 - 12/\lambda = 0$, so $\lambda = 4$, the mean.)

**4. From a story to a loss.** You predict house prices, and large houses have larger errors. So the noise is bell-shaped with its own spread $\sigma_i$ for each house, and the model predicts both $\hat y_i$ and $\sigma_i$. Derive the loss. Why must $\ln\sigma_i$ stay? What happens if the model fits one house exactly? (Answer: the loss for one house is $\ln\sigma_i + (y_i-\hat y_i)^2/(2\sigma_i^2)$. Without the first part, the model would make every $\sigma_i$ huge and pay nothing. If $\hat y_i = y_i$, the second part is zero, and the loss falls without limit as $\sigma_i$ goes to 0. The likelihood has no top. In practice, put a floor under $\sigma_i$.)

## Check yourself

<details>
<summary>Is the likelihood of p = 0.7 the chance that p is 0.7?</summary>

No. It is the chance of the data if p were 0.7. To talk about the chance of a value of p, you need a prior as well.
</details>

<details>
<summary>What does a prior do when you have a million examples?</summary>

Almost nothing, if it is a mild one. A million real examples outweigh a few imagined ones. But if a prior calls a value impossible, no data can bring it back.
</details>

## Summary

- The likelihood is the chance of the data you have, seen as a function of the settings you do not know. Maximum likelihood picks the settings at the top.
- A loss is a story about noise. The bell gives squared error, the Laplace tent gives absolute error, and a yes-or-no label gives log loss.
- A prior behaves like imagined data. It matters when you have few examples and fades when you have many.
- The method trusts your story and your claim of independence completely.

**Next: [2.14 Confidence Intervals and the Bootstrap](14-confidence-intervals.md).** You can fit a model and say why its loss fits the data. Now somebody asks how sure you are of its score. It got 50 out of 50, and the usual formula answers: 100%, plus or minus 0.

## Further reading

- Kevin Murphy, [*Probabilistic Machine Learning: An Introduction*](https://probml.github.io/pml-book/book1.html) (2022). A free draft is on the page.
- David MacKay, [*Information Theory, Inference, and Learning Algorithms*](https://www.inference.org.uk/itprnn/book.html). Free to download.
