# Homework: Module 08, Probability & Statistics for ML

One block per lesson. Read the lesson first, then do the task.

## 01. Probability Basics

Lesson: [01-probability-basics.md](01-probability-basics.md)

A medical test is positive for 90% of people who have a disease and for 10% of people who don't. Suppose 5% of the population has the disease. Simulate 1,000,000 people in NumPy: assign each a disease status, then a test result based on the rates above. Filter to the people who tested positive, and compute the fraction of them who actually have the disease. Is it higher or lower than you expected? (You'll return to this exact setup when we reach Bayes' theorem.)

## 02. Random Variables and Distributions

Lesson: [02-random-variables-and-distributions.md](02-random-variables-and-distributions.md)

Use `rng.binomial(n=20, p=0.5, size=100_000)` to simulate the number of heads in 20 coin flips, repeated 100,000 times. Print the fraction of runs that produced exactly 10 heads, and the fraction that produced 15 or more. Then increase n to 200 and rerun. As n grows, what shape does the histogram of head counts start to resemble? (Keep that observation in mind for the Central Limit Theorem module.)

## 03. Expectation and Variance

Lesson: [03-expectation-and-variance.md](03-expectation-and-variance.md)

Generate 100,000 samples from `rng.normal(loc=100, scale=15, size=...)` (a classic IQ-style distribution). Compute the sample mean and standard deviation and confirm they're close to 100 and 15. Then compute the fraction of samples above 130 (two standard deviations up). Does it match the roughly 2.5% you'd expect from the 95%-within-two-sd rule? Finally, try `ddof=0` versus `ddof=1` on a tiny sample of just 5 points and see how much the variance estimate changes.

## 03b. Covariance, Correlation, and Confidence Intervals

Lesson: [03b-covariance-correlation-and-intervals.md](03b-covariance-correlation-and-intervals.md)

Generate two related variables: `x = rng.normal(0, 1, 500)` and `y = x + rng.normal(0, scale, 500)`, and watch the correlation fall as you crank `scale` from 0.1 up to 5 — this shows noise washing out a relationship. Next, build `y = x**2` and confirm the correlation is near zero even though the relationship is perfect; plot it to see why. Finally, take a small sample of 30 numbers, bootstrap 10,000 resampled means, and compare the percentile CI you get against the standard-error formula mean ± 1.96 × (s/√n). How close are they? Now shrink the sample to 10 points and watch the interval widen.

## 04. Bayes' Theorem

Lesson: [04-bayes-theorem.md](04-bayes-theorem.md)

Redo the medical example but make the disease common: set the prior P(disease) to 0.30 instead of 0.01, keeping sensitivity 0.99 and false positive rate 0.05. Compute P(disease | positive) both by hand and by simulation. How much more informative is a positive test when the disease is common? Then, starting from your new posterior, apply a second positive test and see where two positives land you.

## 05. Sampling and the Central Limit Theorem

Lesson: [05-sampling-and-clt.md](05-sampling-and-clt.md)

Pick a wildly non-normal population — try `rng.exponential(scale=1.0, size=n)`, which is heavily right-skewed. For each sample size n in {2, 10, 50, 200}, draw 50,000 samples, compute their means, and print the mean and standard deviation of those sample means. Confirm two things: the standard deviation shrinks like 1/√n, and the distribution of means looks more and more symmetric as n grows. If you can, plot a histogram at n = 2 and n = 200 to watch the bell emerge.

## 06. Estimation and Maximum Likelihood

Lesson: [06-estimation-and-mle.md](06-estimation-and-mle.md)

Simulate 200 flips of a coin with a true p of 0.35 using `rng.random(200) < 0.35`. Count the heads. Then, over a grid of candidate p values from 0.01 to 0.99, compute the log-likelihood of your observed head count using `scipy.stats.binom.logpmf`, and find the p that maximizes it. Confirm it matches heads/200. Bonus: repeat the whole experiment 1,000 times and look at the spread of your MLE estimates — that spread is the estimator's variance, and it should shrink if you raise the number of flips.

## 06b. Information Theory

Lesson: [06b-information-theory.md](06b-information-theory.md)

Take the logits `[1.0, 2.0, 0.5, 0.1]` and a true class of 1. Compute the softmax probabilities with numpy (remember to subtract the max first), then compute the cross-entropy loss as −log of the true class probability. Now nudge the logit for class 1 upward to `3.0` and recompute — watch the loss drop as the model grows more confident in the right answer. Finally, build a full true distribution `p = [0, 1, 0, 0]` and confirm that −Σ p log q gives you the exact same number as the one-line collapse. If you have PyTorch installed, feed the same raw logits into `torch.nn.CrossEntropyLoss()` with target `torch.tensor([1])` and check that it matches your by-hand value.

## 07. Hypothesis Testing Basics

Lesson: [07-hypothesis-testing.md](07-hypothesis-testing.md)

Simulate an A/B test with *no real effect*: both variants convert at exactly 10%. Draw 1,000 users per variant with `rng.random(1000) < 0.10`, and compute the difference in conversion rates. Repeat this 10,000 times and look at the distribution of differences — it should center on zero but spread out by chance. Now count what fraction of these "no-effect" experiments show a difference large enough to look impressive (say, one variant beating the other by 2 percentage points or more). That fraction is how often pure noise would fool you — a visceral demonstration of why thresholds and sample sizes matter.
