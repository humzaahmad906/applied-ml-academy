# 2.24 Project 2: A Classifier and Its Gradient Checker

A wrong gradient rarely crashes. The shapes fit, the loss falls for a while, and the model ends up a bit worse than it should. You blame the data, and the bug stays.

So in this project you first build a tool that catches wrong gradients, then a classifier for handwritten digits whose gradient has passed it.

By the end you will have:

- a gradient checker that you can point at any loss
- a classifier in plain NumPy, with every line of its maths derived by you
- a one-page report that compares it with two simple methods and one library

**You need:** [2.7](../beginner/07-gradients.md), [2.20](20-matrix-chain-rule.md), [2.8](../beginner/08-gradient-descent.md) and [2.23](23-softmax.md). **Time:** half a day.

The code is in [`code/classifier_project.py`](../code/classifier_project.py). It has not been run for this lesson, so there are no scores here. You fill them in. It needs NumPy, SciPy and scikit-learn.

## 1. The task

The data is the **digits** set inside scikit-learn: 1,797 small images of the digits 0 to 9. Each is 8 by 8 pixels, and each pixel is a whole number from 0 to 16. We read an image as one row of 64 numbers and divide by 16, so every value lies between 0 and 1.

The model is **softmax regression**: one linear layer, then softmax.

$$
Z = XW^T + b, \qquad L = \underbrace{\frac{1}{n}\sum_i -\ln p_{i,y_i}}_{\text{cross-entropy}} + \underbrace{\frac{\lambda}{2}\sum W^2}_{\text{penalty}}
$$

$X$ is (n, 64), one image per row. $W$ is (10, 64), one row of weights per digit. $b$ is (10,), and the scores $Z$ are (n, 10).

That is $10 \times 64 + 10 = 650$ numbers to learn.

The penalty pulls the weights towards 0. Section 6 shows what goes wrong without it. We do not apply it to $b$, which only shifts the scores. Lesson 4.5 (Logistic regression) covers this model as a tool for real problems.

## 2. The gradient on paper

Lesson 2.23 gave the gradient of the mean loss at the scores, $\Delta = \frac{1}{n}(P - Y)$. Lesson 2.20 took such a $\Delta$ back through a linear layer. The penalty adds the slope of $\frac{\lambda}{2}w^2$, which is $\lambda w$, for each weight:

$$
G_W = \Delta^T X + \lambda W, \qquad G_b = \text{column sums of } \Delta
$$

Check the shapes: $(10, n)$ times $(n, 64)$ is $(10, 64)$, the shape of $W$.

### One step by hand

Two classes, two examples, no bias, no penalty: $x = [1, 2]$ with label 1, and $x = [2, -1]$ with label 0.

With two classes only the gap between the two rows of $W$ matters, so work with that gap, $w$. The chance of class 1 is $\sigma(w \cdot x)$, and the gradient is the mean of $(p - y)x$.

**Start at $w = [0, 0]$.** Both chances are 0.5. The loss is $\ln 2 = 0.693$. The errors $p - y$ are $-0.5$ and $0.5$:

$$
g = \tfrac{1}{2}\big(-0.5\,[1, 2] + 0.5\,[2, -1]\big) = \tfrac{1}{2}[0.5, -1.5] = [0.25, -0.75]
$$

**Take a step with learning rate 1.** Now $w = [-0.25, 0.75]$. The scores are $-0.25 + 1.5 = 1.25$ and $-0.5 - 0.75 = -1.25$. Each has the right sign, and each example has loss $\ln(1 + e^{-1.25}) = 0.252$.

**The same step with two rows.** Our code keeps both rows. Row 1 has gradient $[0.25, -0.75]$ and row 0 has the opposite. A learning rate of 0.5 moves each row half as far, but in opposite directions, so the gap moves by the full $[-0.25, 0.75]$. The script checks that `fit` with `lr=0.5` and one step gives exactly this gap.

## 3. Milestone 1: the checker

From lesson 2.7 we have `numeric_gradient`, which nudges each weight up and down. It is slow but hard to get wrong. Our derived gradient is fast and easy to get wrong. The checker compares them:

```python
def check(f, grad, w):
    exact, numeric = grad(w), numeric_gradient(f, w)
    if exact.shape != w.shape:
        raise ValueError(f"gradient has shape {exact.shape}, weights have {w.shape}")
    scale = np.maximum(1, np.maximum(np.abs(exact), np.abs(numeric)))
    return float(np.max(np.abs(exact - numeric) / scale))
```

**Why divide?** An error of 0.001 is nothing when the slope is 5,000 and serious when it is 0.002. So we compare large slopes by share.

**Why the 1 in the scale?** When both slopes are nearly 0, a pure share compares rounding noise with rounding noise, and a correct gradient can look terrible. With the 1, small slopes are compared by plain difference. The price: if *all* your slopes are tiny, say $10^{-8}$, even a completely wrong gradient passes. Look at the size of the gradient too.

**Why the largest error?** In an average over 640 weights, one wrong entry almost disappears.

**What counts as a pass?** From lesson 2.5, central differences have an error that shrinks like $h^2$, here $10^{-10}$ times some constant. Rounding adds roughly $10^{-16}/h = 10^{-11}$. We take **$10^{-6}$** as the pass mark, far above both, and far below the damage a real bug does.

### Test the tool: four planted bugs

A checker that always says "fine" is worse than none. So we hand it wrong gradients:

| Bug | What the code returns |
|---|---|
| Missing $1/n$ | the sum over the batch, not the mean |
| Wrong sign | $-G_W$ |
| Forgotten penalty | $\Delta^T X$ without $\lambda W$ |
| Transposed | $G_W^T$ |

**Before you run it, answer this: which of the four would a shape test catch?**

On the digits, only the last one: (64, 10) is not (10, 64). If $W$ is square, none of the four. The script uses 4 classes and 4 features on purpose, so all the shapes look right.

> Run it yourself: `python code/classifier_project.py check`

The first table has one row for the correct gradient and one for each bug. The first number is the error at random weights. The correct version must be under $10^{-6}$ and every bug must be above it.

The last column repeats the check at $W = 0$. Compare the row "forgotten penalty" in both columns. At $W = 0$ the missing term $\lambda W$ is 0, so the bug cannot be seen there. This is the main trap in gradient checking: **the place where you check can hide the bug.** Two more:

- With one example in the batch, a missing $1/n$ is invisible, because $1/1 = 1$.
- With $\lambda = 0$, every mistake in the penalty is invisible.

So check at random weights, with several different examples, and with every term switched on.

## 4. Milestone 2: two free checks

The gradient can pass while the loss itself is wrong, because the checker only asks whether the two agree. The same command runs two checks that need no nudging.

**The starting loss.** With all weights at 0, every digit gets a chance of 1/10. So the loss must be $\ln 10 = 2.303$, whatever the images are. If it is not, look for a bug in the loss or the labels before you train.

**Learn 20 images by heart.** Take 20 images, switch the penalty off and train. The loss should fall towards 0. Why should this be possible? We have 64 numbers per image and only 20 images. If the 20 rows are independent (lesson 2.17), then for each digit we can solve $Xw = t$ for *any* 20 targets $t$. So we can give the right class a high score on every image. If the loss stays high, suspect the learning rate, the labels or the update.

## 5. Milestone 3: train and tune

Now `fit`, the whole training loop:

```python
def gradients(W, b, X, y, l2):
    D = score_gradient(X @ W.T + b, y)          # (n, classes), already divided by n
    return D.T @ X + l2 * W, D.sum(axis=0)


def fit(X, y, classes, lr=0.5, steps=500, l2=1e-3):
    W, b = np.zeros((classes, X.shape[1])), np.zeros(classes)
    for _ in range(steps):
        G_W, G_b = gradients(W, b, X, y, l2)
        W = W - lr * G_W
        b = b - lr * G_b
    return W, b
```

**Is it safe to start from zeros?** Here, yes. The loss is convex (lesson 2.23), so there is no bad valley to start in. With hidden layers, starting from zeros fails, as course 5 shows.

**An invariant.** The entries of $p - y$ add to 0 for each image, so each column of $\Delta^T X$ adds to 0 over the ten digits. We start at 0, and the penalty only shrinks the weights. So each column of $W$ must add to 0 after every step, up to rounding. The script checks it. This also settles the free direction of lesson 2.23: of all weights with the same predictions, we get the ones that add to 0.

### The split

We split the images into 60% training, 20% validation and 20% test. The split is **stratified**: each part gets about the same share of every digit. That gives 1,077, 360 and 360 images.

- Training images set $W$ and $b$.
- Validation images choose the learning rate and the penalty.
- Test images are used once, at the end. Lesson 4.3 (Splits and leakage) explains why this matters so much.

> Run it yourself: `python code/classifier_project.py tune`

It tries three learning rates and four penalties, each for 500 steps. We choose by the lowest **validation loss**, not by accuracy. One image out of 360 is 0.28 points of accuracy, so many settings will tie or differ by an image or two. The loss uses how sure the model is on every image, so it separates settings better.

How to read the table:

- **The training objective is larger at a higher learning rate, or is `nan`.** The step was too long, as in lesson 2.8.
- **It keeps getting lower as the learning rate grows.** The smaller rates have not finished in 500 steps.
- **The best setting is at the edge of the grid.** Extend the grid in that direction before you decide. Only a penalty of 0 has nothing below it.

## 6. Why the penalty is there

Go back to the two examples of section 2. After one step both were on the right side. Now multiply $w = [-0.25, 0.75]$ by a number $c$. The scores become $1.25c$ and $-1.25c$, and the loss is $\ln(1 + e^{-1.25c})$:

| $c$ | 1 | 2 | 4 |
|---|---|---|---|
| Loss | 0.252 | 0.079 | 0.007 |

Every increase helps, for ever. When a linear model can separate the training data perfectly, **the loss has no lowest point**. The weights grow as long as you train, and the chances go to 0 and 1. The predicted classes stay the same. The model only becomes more sure, including on new images that it gets wrong.

With a penalty, growing costs something: $\frac{\lambda}{2}|w|^2$ rises with $c^2$ while the gain in loss fades. So there is exactly one best $W$. Without one, stopping early quietly does the same job.

## 7. Milestone 4: the test

Write down your chosen values. Then open the test set once:

> Run it yourself: `python code/classifier_project.py test --lr 0.5 --l2 0.001` (with your own two values)

If you change something after seeing the result, you need new test images.

### What we compare with

**1. The most common class.** Always answer with the most common digit in the training set. This is the floor.

**2. The nearest class average.** Average the training images of each digit, and give a new image the label of the closest average. Now expand the distance to average $\mu_k$:

$$
|x - \mu_k|^2 = |x|^2 - 2\,\mu_k \cdot x + |\mu_k|^2
$$

$|x|^2$ is the same for every class, so it cannot change the winner. The closest average is the class with the highest $\mu_k \cdot x - \frac{1}{2}|\mu_k|^2$. **That is a linear classifier** with $W_k = \mu_k$ and $b_k = -\frac{1}{2}|\mu_k|^2$. It has the same 650 numbers as our model, filled in by averaging instead of by descent. So this comparison asks: what did descent buy us?

**3. scikit-learn's `LogisticRegression`** with the same penalty. This checks our work. Version 1.8 [minimises](https://scikit-learn.org/1.8/modules/linear_model.html) the mean loss plus $\frac{1}{2}\sum W^2$ divided by $nC$, where $C$ is its setting. We use $\frac{\lambda}{2}\sum W^2$. The two are equal when

$$
C = \frac{1}{n\lambda}
$$

With $n = 1077$ and $\lambda = 0.001$, that is $C = 0.929$. (From version 1.10 on, `C` is [deprecated](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html). Use `alpha` $= 1/C = n\lambda$ there.) Pages read on 23 December 2026.

### Read the result

First look at the two **training objectives**. Both programs minimise the same function.

- *Nearly equal:* your loss, gradient and penalty agree with a well-tested library.
- *Ours is a little higher:* we stopped before the bottom. Try more steps and see whether the gap closes.
- *You chose a penalty of 0:* the training loss may have no lowest point (section 6). Then the library goes on much further than we do, the gap can be large, and it says nothing about our code.
- *Ours is clearly lower:* the library stopped early, or the penalties do not match.

Then look at **accuracy**. The script prints the standard error from [lesson 2.12](../beginner/12-sampling-and-clt.md). As an example value, a model that is right 90% of the time on 360 images has a standard error of $\sqrt{0.9 \times 0.1 / 360} = 0.0158$. Two such errors on each side make a range of about 3 points each way. So:

- If your model beats the nearest average by many points, descent has earned its place.
- If the two are within a few points, you cannot tell from this table. Say that. All models saw the same images, so a paired comparison can do better. [Lesson 2.15](../beginner/15-permutation-tests.md) builds one.
- If the nearest average wins and your training objective is fine, report that.

Last, look at the table of true digits against answers. Large numbers off the diagonal show which digits get mixed up.

## 8. What this test cannot tell you

**Writers.** The digits come from 13 people. The [description of the data](https://scikit-learn.org/stable/datasets/toy_dataset.html) says that it is a copy of the test part of a larger set, and it lists no column that says who wrote what. So our random split almost surely puts the same person's digits on both sides. For a stranger's handwriting the model may do worse, and this data cannot tell us how much. This belongs in your report.

**The standard error has the same weakness.** It assumes 360 independent images. Images by one person are alike, so the real uncertainty is probably larger.

## 9. The report

Copy this and fill it in.

**Checks**

| Check | Expected | Yours |
|---|---|---|
| Correct gradient, largest error | below $10^{-6}$ | |
| Bugs caught at random $W$ | 4 of 4 | |
| Bug missed at $W = 0$, and why | | |
| Starting loss | 2.303 | |
| Loss after learning 20 images | near 0 | |

**Choices, made on validation data**

| | Tried | Chosen | At the edge of the grid? |
|---|---|---|---|
| Learning rate | 0.1, 0.5, 1.0 | | |
| Penalty | 0, 0.0001, 0.001, 0.01 | | |

**Test set, 360 images, opened once**

| Method | Right | Accuracy | Standard error |
|---|---|---|---|
| Most common class | | | |
| Nearest average | | | |
| Ours | | | |
| scikit-learn, same penalty | | | |

**In words:** What did descent buy over plain averaging? Which two digits are mixed up most, and what do those images look like? What can this test not say?

### Marking list

- [ ] $G_W$ and $G_b$ derived on paper, with shapes
- [ ] All four bugs were caught, and you can say why $W = 0$ hides one
- [ ] Learning rate and penalty were chosen without the test set
- [ ] The limit about writers is stated
- [ ] No claim that one method is better when the difference is within the noise

## Exercises

**1. A fifth bug.** Someone also applies the penalty to $b$ in the gradient, but not in the loss. Will `check` on $W$ find it? (Answer: no. The gradient of $W$ is still right. You must check $b$ separately, at a $b$ that is not 0. The script does so.)

**2. Harder: how large may the learning rate be?** Lesson 2.8 says that a rate is safe below 2 divided by the largest curvature. Find a bound on that curvature. (Answer: for a direction $v$ of length 1, the curvature at the scores is the variance of the numbers $v_i$. Their range is at most $\sqrt 2$, and a variance is at most a quarter of the squared range, so at most 1/2. Through the layer, this is multiplied by at most the mean squared length of an input row, counting the bias as an input of 1. Pixels lie between 0 and 1, so that is at most 65, and the curvature is at most $32.5 + \lambda$. A rate below $2/32.5 = 0.06$ is safe for any images. For images that are not all ink, larger rates can work: put the mean squared length of your own rows in place of 65.)

## Summary

- Check a gradient against small nudges before you train. A matching shape proves almost nothing.
- Test the checker with bugs you planted. Check at random weights, with several examples and every term switched on.
- When the data can be separated, the loss without a penalty has no lowest point. A penalty gives it exactly one.
- The nearest class average is a linear classifier too, and a fair opponent.

**Next: [2.25 SVD from Scratch](../advanced/25-svd.md).** You can now derive the gradient of a layer and its loss, prove that your code has it right, and train with it. This is the end of the Intermediate level, and you may stop here: courses 5 and 6 build on this maths. If you go on, Advanced starts with a large table and one question: what is the best small copy of it?

## Further reading

- [CS231n, *Learning*](https://cs231n.github.io/neural-networks-3/). A practical guide to gradient checks and to the checks before training.
- [scikit-learn, linear models](https://scikit-learn.org/1.8/modules/linear_model.html). The exact function that the library minimises.
- [UCI, *Optical Recognition of Handwritten Digits*](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits). The full data set, with 30 other writers in its training part.
