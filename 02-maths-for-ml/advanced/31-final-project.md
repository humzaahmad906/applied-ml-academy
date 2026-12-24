# 2.31 Final Project: Which Model Do We Ship?

You have two models that read handwritten digits. Somebody has to choose one, write down why, and put their name under it. This time it is you.

- **Model A** is the softmax classifier of [lesson 2.24](../intermediate/24-project-classifier.md). It reads all 64 pixels.
- **Model B** is the same classifier, but it reads 20 PCA scores ([lesson 2.26](26-pca.md)) in place of the pixels.

At the end you have a one-page report that another person could check.

**You need:** lessons 2.26, [2.24](../intermediate/24-project-classifier.md), [2.14](../beginner/14-confidence-intervals.md) and [2.15](../beginner/15-permutation-tests.md). **Time:** about a day, most of it thinking and writing.

The code is in [`code/final_project.py`](../code/final_project.py). It has not been run on the digits yet, so this lesson shows no scores. The report form is blank on purpose. You need `numpy`, `scipy` and `scikit-learn`.

## 1. Is B really the smaller model?

The sales talk for B is short: it trains $20 \times 10 + 10 = 210$ numbers, and A trains $64 \times 10 + 10 = 650$. So B is three times smaller, right?

Follow one image through B. First subtract the mean image $\mu$ and take the 20 scores, $s = V(x - \mu)$. $V$ is (20, 64), one direction per row. Then apply the layer, with $W_B$ of shape (10, 20):

$$
z = W_B\,V(x - \mu) + b_B = \underbrace{(W_B V)}_{(10,\,64)}\,x + \underbrace{(b_B - W_B V \mu)}_{(10,)}
$$

One map after another is one map, as in lesson [2.3](../beginner/03-matrices-as-maps.md). **B is a linear layer on 64 pixels, with 650 numbers, just like A.** You can ship it in that form, and it costs exactly the same to run. If you ship it in two steps, you must also carry $V$ and $\mu$, which is more, not less.

**Check it by hand** with two pixels and one direction. Let $V = [0.6, 0.8]$, $\mu = [5, 3]$, $W_B = [2]$, $b_B = 1$ and $x = [7, 4]$.

- In two steps: $x - \mu = [2, 1]$, the score is $1.2 + 0.8 = 2$, and $z = 2 \times 2 + 1 = 5$.
- In one step: the weights are $[1.2, 1.6]$ and the bias is $1 - (6 + 4.8) = -9.8$. Then $z = 8.4 + 6.4 - 9.8 = 5$.

### Then what is B?

B is A **with a limit**. Every row of its pixel weights is a mix of the 20 directions in $V$. A may use any row of 64 numbers.

It is tempting to say "B has lower rank". That is not the point. A (10, 64) matrix never has a rank above 10, for A or for B. The limit is on *where the rows may point*, not on how many independent rows there are.

One more fact, and we can compare the two exactly. The rows of $V$ are perpendicular and have length 1, so $VV^T = I$. The penalty on the pixel weights is then

$$
\sum (W_B V)^2 = \text{trace}(W_B V V^T W_B^T) = \sum W_B^2
$$

So B pays the same penalty in both forms. In the hand example: $1.2^2 + 1.6^2 = 4 = 2^2$.

That gives a prediction you can test. For the same penalty $\lambda$, everything B can do, A can also do, at the same objective. So **on the training images, A's best objective can never be worse than B's.** If B can win at all, it wins on *new* images, because the limit stopped it from learning accidents in the training set. The question of this project is therefore not about size. It is: **does the limit help accuracy on new images, and by how much?**

## 2. Write the rule first

Do this now, before you run anything. Once you have seen a score, you will find reasons to like it.

The number we decide on is the accuracy of B minus the accuracy of A on the test images, with its 95% range from the paired bootstrap. We also need a **margin**: the loss that we could live with. Here it is **1 point**, which is one more wrong answer in 100 images.

![Four example ranges: above zero, below zero, above minus the margin, and too wide.](../images/decision-rule.svg)

Go through this table from the top and stop at the first line that fits:

| The 95% range | We say | We do |
|---|---|---|
| lies above 0 | B is better | ship B, in its merged form |
| lies below 0 | B is worse | ship A |
| crosses 0, but stays above -1 point | B is not worse by more than 1 point | ship A, unless you wrote down another reason to want B |
| anything else | cannot tell | ship A, and say what data would settle it |

Why does A win the last two lines? A is simpler. It has no PCA step to fit, store and keep in step with the classifier. A tie goes to the simpler model. If you have a real reason to prefer B, for example another system already uses the 20 scores, write it down now. After the test it no longer counts.

The rule uses the range. The p-value from the sign-flip test goes in the report as a second look, but it does not decide.

### Can this test answer the question?

Our test set will have 450 images. Suppose the models are truly equal and disagree on $D$ images, half in each direction. From section 5 below, the range is about $\pm 1.96\sqrt{D}/450$. With $D = 20$ that is $\pm 1.95$ points, wider than the margin. To get under 1 point you need $\sqrt D \le 0.01 \times 450/1.96 = 2.30$, so $D \le 5$.

So if the two models disagree on 20 images, a perfect tie will end as "cannot tell". For the same share of disagreements, about 1,700 test images would bring it down to 1 point. It is better to know this before the test.

## 3. Derive B's gradient, then check it

You derived the gradient of A in lesson 2.24. With $\Delta = \frac{1}{n}(P - Y)$ of shape (n, 10), images as rows, and penalty $\frac{\lambda}{2}\sum W^2$:

$$
G_W = \Delta^T X + \lambda W, \qquad G_b = \Delta^T \mathbf{1}
$$

where $\mathbf 1$ is a column of $n$ ones. Now do it for B. Its input is $X_B = (X - \mathbf{1}\mu^T)V^T$, of shape (n, 20). Put that in the same formula:

$$
G_{W_B} = \Delta^T (X - \mathbf{1}\mu^T)V^T + \lambda W_B
$$

$$
= \Delta^T X V^T - (\Delta^T \mathbf{1})(V\mu)^T + \lambda W_B \qquad \text{(open the bracket)}
$$

Let $W = W_B V$ be the merged weights. Then $\lambda W_B = \lambda W V^T$, because $VV^T = I$. So the first and last terms join into $(\Delta^T X + \lambda W)V^T$:

$$
\boxed{G_{W_B} = G_W V^T - G_b\,(V\mu)^T}
$$

Check the shapes: $(10, 64)(64, 20)$ is $(10, 20)$, and $(10, 1)(1, 20)$ is $(10, 20)$.

Read it in words. When training is finished, $G_b = 0$, and what is left is $G_{W_B} = G_W V^T$: **B feels A's gradient only along the 20 directions.** At B's best point that part is zero. The other 44 directions may still have a slope that A could follow. That slope is exactly what the limit takes away. It may be useful signal, or it may be noise. No algebra can tell you which. Only new images can.

> Run it yourself: `python code/final_project.py check`

This uses small random numbers and no digits. It checks the merge, the penalty, the gradient of B against small nudges, the boxed formula, and the hand example of section 5. If something is wrong, it stops with an error. Do not go on until it passes.

## 4. Split, fit and tune

**The split.** 898 images for training, 449 for validation, 450 for the test, with the same share of each digit in all three. We use a new seed. Still, this test set is not quite fresh: every image was already in some part of the split in lesson 2.24. Write that in the report.

**PCA sees training rows only.** The mean and the 20 directions are learned from data, so they are part of the model. If you fit PCA on all 1,797 images, no error appears, and B has quietly seen the test images. A has not, so the comparison would no longer be fair. Lesson 4.3 (Splits and leakage) has more traps of this kind.

**Equal budgets.** Each model tries the same 12 settings: three learning rates times four penalties, 500 steps each. The lowest validation loss wins. If one side gets more tries, you compare budgets and not models. The number 20 is fixed. If you also want to try 10 and 40 directions for B, then B gets three times as many tries, so give A a finer grid of the same size.

> Run it yourself: `python code/final_project.py tune`

It prints all settings for both models and saves the choice in `final_project_results/choice.json`. Before you go on, look at three things:

1. **The prediction of section 1.** Compare the training objective of A and B at the same penalty. Is A's the lower one? If B's is lower, A has not finished in 500 steps. PCA scores can give descent an easier valley than raw pixels do. Then B may win because it *trains faster*, which is a different claim from "the limit helps". Raise `STEPS` for both, and tune again.
2. **The edge of the grid.** If the chosen value is the largest or smallest one tried, extend the grid for both models. Only a penalty of 0 has nothing below it.
3. **A large gap on validation.** It is no reason to skip the test. These images were used for choosing, so their scores are a little too kind.

You may repeat this step. Write down how often.

## 5. The test, by hand first

Here is a complete decision on **invented numbers**, so that you can do the sums before you see real ones. Say that out of 450 images:

| | B right | B wrong |
|---|---|---|
| **A right** | 424 | 6 |
| **A wrong** | 14 | 6 |

**Each model alone.** A has $430/450 = 95.6\%$, Wilson range 93.2% to 97.1%. B has $438/450 = 97.3\%$, range 95.4% to 98.5%. The ranges overlap. From lesson 2.14 you know that this does not settle anything.

**The difference.** Give each image $+1$ if only B is right, $-1$ if only A is right, and 0 otherwise. The mean is $(14 - 6)/450 = 0.0178$. The mean of the squares is $20/450 = 0.0444$, so

$$
\text{variance} = 0.0444 - 0.0178^2 = 0.0441, \qquad \text{standard error} = \sqrt{0.0441/450} = 0.0099
$$

The normal range is $1.78 \pm 1.96 \times 0.99 = 1.78 \pm 1.94$ points. That is **-0.16 to 3.72**.

**The p-value.** The 430 zeros do not matter. If the models are equal, each of the 20 others is a fair coin. The chance of 6 or fewer on one side, doubled, is

$$
p = 2 \times \frac{1 + 20 + 190 + 1140 + 4845 + 15504 + 38760}{2^{20}} = \frac{120920}{1048576} = 0.115
$$

**The decision.** The range crosses 0, so we may not say "B is better". Its lower end, -0.16, is above -1, so the third line of the table fits: B is not worse by more than 1 point. We ship A, unless a reason for B was written down before.

Notice how uncomfortable this is. B looks 1.8 points better, and we ship A. That is the rule doing its job. You may write in the report that B is promising and deserves a larger test.

## 6. Open the test set once

> Run it yourself: `python code/final_project.py test`

The script trains both models with the saved settings, merges B into one layer, and tests both on the same images. It writes `report.json` with everything the form below asks for. If that file exists, it refuses to run again.

It uses 10,000 bootstrap rounds for the range and the sign-flip test for p. With 450 images it draws random flips, so on the invented example p would land near 0.115 and not exactly on it.

### How to read each outcome

- **B is better.** The limit helped. The 44 directions that B cannot use probably carried more accidents than signal, for this amount of training data. With more training images the effect may shrink, because A would learn fewer accidents.
- **B is worse.** The directions with little variance still told digits apart. That is the warning of lesson 2.26: most variance is not the same as most useful.
- **Not worse by more than the margin.** You ruled out a serious loss. You did *not* show that the models are equal. The upper end says how much better B might still be.
- **Cannot tell.** Report the range, and the number of images you would need. From section 2: the number grows with the square, so half the width needs four times the images.

If both models agree on every image, the range is 0 to 0 and means nothing. Lesson 2.14 explains why.

If they disagree on only a handful of images, the bootstrap is too sure of itself. Take 4 images that only A gets right and none that only B gets right. The range then usually lies just below 0, while the sign flips give $p = 2/2^4 = 0.125$. The rule still decides, because you wrote it first. But say in the report that the evidence is thin.

### Look at the misses

The script also draws every image that **both** models get wrong. Look at each one. Would you have read it correctly?

- If you would not either, the label or the image is the limit, and no linear model will fix it.
- If you read it at once, ask what a linear layer cannot see. Each weight belongs to one fixed pixel. A digit that is shifted by one pixel looks like a different input. Course 5 (Deep Learning, Vision and RL) starts from this problem.

These images do not change the decision. Both models fail on them, so they add zeros to the difference. They tell you what to build next.

## 7. The report

One page. Copy this form and fill it in.

**Before the test** (date: ______)

| | |
|---|---|
| Margin, and why | |
| Reason to prefer B if tied, or "none" | |
| Settings tried for A / for B | |
| Chosen for A (rate, penalty) | |
| Chosen for B (rate, penalty) | |
| Training objective of A against B at the same penalty | |

**After the test** (date: ______)

| | Result | 95% range | Method |
|---|---|---|---|
| Accuracy of A | | | Wilson |
| Accuracy of B | | | Wilson |
| B minus A | | | paired bootstrap |
| Only A right / only B right | | none | count |
| p-value | | none | sign flips |

**Decision:** We ship ______, because line ______ of the rule applies.

**What both models miss:** ______

**What this test cannot tell:** ______

### Limits you must mention

1. **Writers.** The digits come from 13 people, and the [data page](https://scikit-learn.org/stable/datasets/toy_dataset.html) (checked on 23 December 2026) lists no column that says who wrote what. So one person's digits are almost surely in both training and test. The scores say little about a stranger's handwriting. And images by one writer are not independent, so the true range is probably wider than yours.
2. **One split.** Another seed gives other training images and another answer. Our range covers the luck of the *test* images only.
3. **One small dataset.** "PCA helps" or "PCA hurts" is a statement about 898 training images of size 8 by 8.

### Marking list

- [ ] The rule and the margin were written before the test, and the rule was followed
- [ ] The report says that B has 650 numbers when merged, and does not sell it as smaller
- [ ] The gradient of B is derived line by line, with shapes, and `check` passes
- [ ] PCA was fitted on training rows only
- [ ] Both models had the same number of tries, and the number is given
- [ ] The test set was opened once
- [ ] The difference has a range from paired data, not from two overlapping ranges
- [ ] No sentence says "the same" where the data says "cannot tell"
- [ ] All three limits are there

## Going further

**1. Another split.** Change `SEED`, give the results folder a new name, and repeat for ten seeds. How much does the difference move? Then somebody suggests a t range over the ten differences. What is wrong with it? (Answer: the ten splits share most of their images, so the ten numbers are not independent, and the range comes out too narrow. Report the spread as a description, without a 95% claim.)

**2. The other extreme.** What happens to B with all 64 directions? (Answer: $V$ is then a full turn of the axes, the limit is gone, and at the same penalty B's best objective equals A's. Any gap that remains comes from descent that has not finished. This is a good test of your code.)

## Summary

- PCA followed by a linear layer is one linear layer. B trains 210 numbers, but it is a model of 650 numbers with a limit.
- Fix the rule, the margin and the budgets before the test. Check beforehand whether the test is large enough to answer.
- Decide on the paired difference and its range. "Not worse by more than 1 point", "the same" and "cannot tell" are three different things.
- A report states what the test cannot tell. Here that is above all the handwriting of new people.

This is the end of the course. You can take a model apart with matrices, train it with a gradient you derived, check the maths of a paper, and say how sure you are of a result. Course 3 (Data Engineering) looks at where the data comes from. Course 4 (Machine Learning) builds models on it, and you will use this decision rule again and again.

## Further reading

- [Lesson 7.36, *Did it get better?*](../../07-llm-applications/advanced/36-did-it-get-better.md) The same decision for a tuned language model, with a repair for the case where nothing changed.
- Dietterich, [*Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms*](https://doi.org/10.1162/089976698300017197) (Neural Computation, 1998). Why repeated splits give false alarms.
