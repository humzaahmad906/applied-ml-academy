# 2.12 The Chain Rule, Exp, Log and Sigmoid

A model that answers yes or no can be completely wrong and still learn almost nothing from its mistake. The data and the code are fine. The loss is the wrong one, and the slope shows it.

To find that slope we need one new rule, for functions inside other functions, and the slopes of three functions that appear all over machine learning: exp, log and sigmoid. We derive all of them.

By the end you will be able to:

- find the slope of a chain of functions by multiplying slopes
- explain what is special about the number $e$, and derive the slope of $\ln x$
- derive the slope of the sigmoid without notes
- say why yes/no models are trained with log loss, and not with squared error
- write a log loss that survives extreme scores

**You need:** [lesson 2.11](11-derivatives.md). **Time:** about 2 hours with the lab.

The code is in [`code/exp_log_lab.py`](code/exp_log_lab.py).

## 1. The problem

A spam filter gives each email a **score** $z$, which can be any number. A high score means "spam" and a low score means "not spam". To turn the score into a probability, we use the **sigmoid** function:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

It gives 0.5 at $z = 0$, comes close to 1 for large scores, and close to 0 for very negative ones. Here $e \approx 2.718$ is a fixed number that we will meet properly in section 3.

Now an email arrives that *is* spam, so its label is 1. The model gives it a score of -8. The probability is $\sigma(-8) = 0.000335$. The model is almost certain, and wrong.

Lesson 2.11 used the squared error, so let us use it here: $(\sigma(z) - 1)^2$. The loss is 0.9993, close to the worst possible value of 1. But its slope at $z = -8$ is

$$
-0.00067
$$

The sign is right: raise the score. The size is the trouble. If training moves the score by the size of the slope, then at this slope it takes about $1/0.00067 \approx 1{,}500$ steps to raise the score by a single point. The worse the model is, the less it learns.

There is another loss for the same task, $-\ln \sigma(z)$. At the same score its slope is **-0.99966**, about 1,500 times larger. We derive both numbers in section 6.

## 2. The chain rule

The squared error above is a chain. The score goes into the sigmoid, and the result goes into the square. In general, $x$ goes into $g$ and gives $u = g(x)$. Then $u$ goes into $f$ and gives $y = f(u)$. How does $y$ react to $x$?

Use the prediction form from lesson 2.11. A small change $\Delta x$ changes $u$ by about

$$
\Delta u \approx g'(x)\,\Delta x
$$

That change in $u$ then changes $y$ by about

$$
\Delta y \approx f'(u)\,\Delta u \approx f'(u)\,g'(x)\,\Delta x
$$

Divide by $\Delta x$ and let it shrink. The errors in both predictions shrink faster than $\Delta x$ itself, so they vanish, and we get the **chain rule**:

$$
\frac{dy}{dx} = f'(u)\,g'(x) = \frac{dy}{du}\cdot\frac{du}{dx}
$$

In words: **slopes multiply along a chain.** If $u$ moves 3 times as fast as $x$, and $y$ moves 2 times as fast as $u$, then $y$ moves 6 times as fast as $x$.

One detail causes many mistakes. The outer slope $f'$ is taken at $u$, the value that arrives there. It is not taken at $x$.

**Check it on something we know.** In lesson 2.11 the loss was $(2w - 6)^2$, and we multiplied it out to find the slope $8w - 24$. Now use the chain instead:

- inner: $u = 2w - 6$, with slope 2
- outer: $u^2$, with slope $2u$
- together: $2u \cdot 2 = 4(2w - 6) = 8w - 24$

It is the same answer without multiplying out. At $w = 1$, $u = -4$ and the slope is $-8 \cdot 2 = -16$.

A longer chain just has more factors, one slope for each step.

## 3. Exp: the function that is its own slope

Take a function like $2^x$, where the variable is in the exponent. The power rule does not apply here, because it is for $x^n$ with a fixed $n$. So go back to the definition, for any base $a > 0$:

$$
\frac{a^{x + h} - a^x}{h} = \frac{a^x a^h - a^x}{h} = a^x \cdot \frac{a^h - 1}{h}
$$

We used $a^{x+h} = a^x a^h$. The second factor has no $x$ in it. So the slope of $a^x$ is $a^x$ itself, times a constant that depends only on the base. Here is that constant, estimated with $h = 0.001$:

| Base $a$ | $(a^h - 1)/h$ |
|---|---|
| 2 | 0.6934 |
| 3 | 1.0992 |
| 2.71828... | 1.0005 |

For base 2 it is below 1 and for base 3 above 1. Somewhere between them is a base for which the constant is exactly 1. **That base is what we call $e$**, about 2.71828. (The table shows 1.0005 and not 1 because $h$ is small but not zero.) So

$$
\frac{d}{dx} e^x = e^x
$$

The height of the curve is also its steepness. We use $e$ for this reason only: every other base drags a constant along.

With the chain rule we get the version you will meet most often. For $e^{kx}$ the inner slope is $k$, so the slope is $k e^{kx}$. For example $e^{-z}$ has slope $-e^{-z}$. Forgetting that minus sign is the most common mistake in this lesson.

Exp is useful in machine learning for two reasons. Its result is always positive, whatever goes in. And it turns sums into products, since $e^{a+b} = e^a e^b$.

## 4. Log: the way back

The **natural logarithm** $\ln x$ undoes exp. It answers the question "$e$ to which power gives $x$?" So for every $x > 0$

$$
e^{\ln x} = x
$$

This equation is enough to find the slope of $\ln$. Take the slope of both sides. On the left there is a chain: the outer function is exp, the inner one is $\ln x$. On the right the slope of $x$ is 1:

$$
e^{\ln x} \cdot \frac{d}{dx}\ln x = 1
\quad\Rightarrow\quad
x \cdot \frac{d}{dx}\ln x = 1
\quad\Rightarrow\quad
\frac{d}{dx}\ln x = \frac{1}{x}
$$

This assumes that $\ln$ has a slope at all. It does, because its curve is the curve of exp mirrored in the diagonal, and exp is never flat.

We can now name the constant from section 3. Write $a = e^{\ln a}$, so $a^x = e^{x \ln a}$. By the chain rule its slope is $a^x \ln a$. The constants in the table were estimates of $\ln 2 = 0.6931$ and $\ln 3 = 1.0986$.

Two properties make the log useful in losses:

- **It turns products into sums:** $\ln(ab) = \ln a + \ln b$. The probability of many independent events is a product of many small numbers. Its log is a plain sum. Lesson 2.21 builds on this.
- **It punishes small probabilities hard.** If the model gave the right answer a probability $p$, then $-\ln p$ is 0 for $p = 1$ and grows without limit as $p$ goes to 0. Its slope is $-1/p$, which is huge when $p$ is tiny.

## 5. Sigmoid and its slope

Now the sigmoid, as a chain with three links:

| Step | Function | Its slope |
|---|---|---|
| 1 | $a = e^{-z}$ | $-e^{-z}$ |
| 2 | $u = 1 + a$ | $1$ |
| 3 | $\sigma = 1/u$ | $-1/u^2$ |

Multiply the three slopes. The two minus signs cancel:

$$
\sigma'(z) = -\frac{1}{u^2}\cdot 1 \cdot (-e^{-z}) = \frac{e^{-z}}{(1 + e^{-z})^2}
$$

Split it into two fractions:

$$
\sigma'(z) = \frac{1}{1 + e^{-z}} \cdot \frac{e^{-z}}{1 + e^{-z}}
$$

The first one is $\sigma$. The second one is $1 - \sigma$, because

$$
1 - \frac{1}{1 + e^{-z}} = \frac{1 + e^{-z} - 1}{1 + e^{-z}} = \frac{e^{-z}}{1 + e^{-z}}
$$

So the result is

$$
\boxed{\;\sigma'(z) = \sigma(z)\,(1 - \sigma(z))\;}
$$

**How large can it get?** Write $s$ for $\sigma$. The slope is $s - s^2$, and we want its highest point. Its derivative with respect to $s$ is $1 - 2s$, which is zero at $s = 0.5$ and goes from positive to negative there. So the top is at $s = 0.5$, that is $z = 0$, where the slope is $0.5 \times 0.5 = 0.25$. Everywhere else it is smaller. When $s$ is close to 0 or 1, one of the two factors is close to 0. We say that the sigmoid is **saturated**: it hardly reacts to its input.

One more fact will be useful. Multiply the top and bottom of $e^{-z}/(1 + e^{-z})$ by $e^z$ and you get $1/(e^z + 1)$, which is the sigmoid of $-z$. So

$$
1 - \sigma(z) = \sigma(-z)
$$

## 6. Two losses, two slopes

Now we can explain section 1. The label is 1, and we write $\sigma$ for $\sigma(z)$.

**Squared error.** The chain is score, sigmoid, minus one, square:

$$
\frac{d}{dz}(\sigma - 1)^2 = 2(\sigma - 1)\cdot\sigma(1 - \sigma)
$$

The part $2(\sigma - 1)$ says how wrong we are. But it is multiplied by the slope of the sigmoid. When the model is very wrong, $\sigma$ is close to 0, and it pulls the whole product down to nothing. For very negative scores $\sigma \approx e^z$, so the slope is about $-2e^z$. Each extra point in the wrong direction makes it another 2.7 times weaker.

**Log loss.** The chain is score, sigmoid, minus log:

$$
\frac{d}{dz}\left[-\ln\sigma\right] = -\frac{1}{\sigma}\cdot\sigma(1 - \sigma) = -(1 - \sigma) = \sigma - 1
$$

The $1/\sigma$ from the log cancels the $\sigma$ from the sigmoid. What remains is simply **prediction minus label**. When the model is completely wrong, the slope is close to -1. When it is right, the slope is close to 0.

![Both losses for a label of 1: the log loss keeps falling at the left, the squared error is flat there](images/log-loss-and-squared-error.svg)

**What if the label is 0?** Then the probability of the right answer is $1 - \sigma(z) = \sigma(-z)$, so the loss is $-\ln\sigma(-z)$. This is the same function with $-z$ inside, so the chain rule gives an extra factor of -1: the slope is $-(\sigma(-z) - 1) = 1 - \sigma(-z) = \sigma(z)$. Again it is prediction minus label. One formula covers both cases:

$$
\frac{dL}{dz} = \sigma(z) - y
$$

### Work one out by hand

Take label 1 and score $z = -2$. We need $e^{2} = 7.389$:

- probability: $\sigma = 1/(1 + 7.389) = 0.1192$
- slope of the sigmoid: $0.1192 \times 0.8808 = 0.1050$

| | Loss | Slope |
|---|---|---|
| Squared error | $0.8808^2 = 0.7758$ | $2 \times (-0.8808) \times 0.1050 = -0.1850$ |
| Log loss | $-\ln 0.1192 = 2.1269$ | $0.1192 - 1 = -0.8808$ |

At -2 the log loss already pulls about 5 times harder. Repeat the steps with -8 and you get the two slopes from section 1.

**One link further.** The score itself comes from weights. For $z = wx + b$, the slope of $z$ with respect to $w$ is $x$, so $dL/dw = (\sigma - y)\,x$. With $x = 4$, $w = -2$, $b = 0$ and label 1, the score is -8 and the slope for $w$ is $-0.99966 \times 4 = -3.9987$. The slope for $b$ is -0.99966, because $z$ moves one for one with $b$.

### Ten sigmoids in a row

Slopes multiply along a chain, and a sigmoid's slope is never above 0.25. Put the output of one sigmoid into the next, ten times. Even if each of them sits at its best point, the slope of the whole chain is at most

$$
0.25^{10} \approx 0.00000095
$$

That is less than one in a million. In a real network there are weights between the sigmoids, and they can make the product larger or smaller, but the danger is real. It is called the **vanishing gradient**. Lesson 5.5 (Keeping signals alive) deals with it.

The log loss rescues only the *last* sigmoid, because the log sits directly on top of it.

## 7. Code that survives large scores

The obvious code follows the formula:

```python
p = 1 / (1 + np.exp(-z))
loss = -np.log(p)
```

Try it on $z = -800$. The true loss is about 800, a perfectly normal number. But the code first needs $e^{800}$. The largest `float64` is about $1.8 \times 10^{308}$, which is roughly $e^{709.8}$. So $e^{800}$ becomes infinity, $p$ becomes 0, and the log of 0 is minus infinity. The loss is infinite, and the next steps of training can turn it into `nan`, "not a number".

A common patch is to keep $p$ away from zero, for example at least $10^{-7}$. The infinity is gone, but so is the slope. Every score below about -16 now has the same loss, $-\ln 10^{-7} = 16.1$, so the loss is flat there. We are back to a very wrong model that learns nothing.

The real cure is to **simplify first and code second**. Put the two steps together on paper:

$$
\ln\sigma(z) = \ln\frac{1}{1 + e^{-z}} = -\ln(1 + e^{-z})
$$

For $z \ge 0$ this is safe, because $e^{-z}$ is at most 1. For negative $z$, take $e^{-z}$ out of the bracket:

$$
-\ln(1 + e^{-z}) = -\ln\left(e^{-z}(e^{z} + 1)\right) = z - \ln(1 + e^{z})
$$

Now $e^z$ is at most 1 as well. Both cases fit in one line:

$$
\ln\sigma(z) = \min(z, 0) - \ln\left(1 + e^{-|z|}\right)
$$

Check it at $z = -2$: $-2 - \ln(1 + 0.1353) = -2 - 0.1269 = -2.1269$. That matches section 6. At -800 the second part is practically 0 and the answer is -800.

```python
def log_sigmoid(z):
    return np.minimum(z, 0) - np.log1p(np.exp(-np.abs(z)))


def sigmoid(z):
    return np.exp(log_sigmoid(z))


def log_loss(z, y):
    return -(y * log_sigmoid(z) + (1 - y) * log_sigmoid(-z))


def log_loss_slope(z, y):
    return (1 - y) * sigmoid(z) - y * sigmoid(-z)
```

Three details:

- `np.log1p(x)` computes $\ln(1 + x)$. With a tiny $x$, such as $e^{-40}$, the sum $1 + x$ rounds to exactly 1 and its log is 0. `log1p` avoids that sum and keeps the small value.
- For label 0 we use `log_sigmoid(-z)`, not `np.log(1 - sigmoid(z))`. From a score of about 37, $\sigma(z)$ rounds to exactly 1 in `float64`, and $1 - 1$ is 0. In `float32` this already happens at about 17, a score that a real model can reach.
- The slope is $\sigma(z) - y$, written without a subtraction of two nearly equal numbers. For label 1 it is $-\sigma(-z)$.

The script checks the numbers from the text, checks each derived slope against a central difference, and compares `log_sigmoid(z)` with NumPy's own `-np.logaddexp(0, -z)`. [`logaddexp(a, b)`](https://numpy.org/doc/stable/reference/generated/numpy.logaddexp.html) computes $\ln(e^a + e^b)$, and $e^0 = 1$, so the two should agree.

### What people use at work

You rarely write this yourself. SciPy has [`scipy.special.expit`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.expit.html) for the sigmoid and [`log_expit`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_expit.html) for its log. PyTorch has [`BCEWithLogitsLoss`](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html), which takes scores and not probabilities. (A **logit** is another name for such a score.) Its page says it is more stable than a sigmoid followed by the separate loss `BCELoss`. All three pages were checked on 23 December 2026.

This also brings a classic bug. If you apply a sigmoid yourself and *then* call the loss that expects scores, the sigmoid is applied twice. Nothing crashes. But the second sigmoid only sees numbers from 0 to 1, so the final probability can never go below 0.5 or above 0.731. If a yes/no model refuses to become confident, look for this first.

## 8. The lab: which loss gets out of the hole?

The lab starts with one example of label 1 and a bad score. It then repeats "subtract rate times slope from the score" until the score passes 0, and counts the steps. It does this for both losses, from three starts (-2, -4 and -8), each with the same three rates (0.1, 1 and 10). A run stops after 100,000 steps.

> Run it yourself: `python exp_log_lab.py`

Giving both losses the same grid of rates keeps the comparison fair. With only one rate, you could not tell whether a loss is bad or whether the rate just did not suit it.

How to read the table:

- **Go down the starts at a fixed rate.** For the log loss the slope is never above 1 in size, so at the rates 0.1 and 1 the count should grow roughly in line with the distance. At rate 10, one step may be enough. For the squared error it should explode, because each extra point costs about 2.7 times more steps.
- **Go across the rates.** A larger rate cuts the steps for both. So you *can* partly rescue the squared error with a huge rate, for one start. But a data set has examples at many scores at once and they share one rate. A rate that suits the example at -8 may be far too large for one near 0.
- **Compare the losses at the start -2.** The gap should be much smaller there. If your model never gets very wrong, the choice of loss matters less. At $z = 0$ the slopes are -0.25 and -0.5, only a factor of 2, and a different rate would hide that.

This is one score and not a model. It shows how the slopes behave. It does not show which loss gives better accuracy on real data.

The second table compares the obvious code with the stable code at extreme scores. Look for `inf`, and for losses of exactly 0 where the stable version still has a small positive number.

## 9. Where it breaks

**Wrong labels.** The log loss pulls with nearly full force on every example that it gets very wrong. If the label itself is wrong, that force pushes the model in the wrong direction, and it never lets go. The squared error on a sigmoid gives up on such examples. So the strength of the log loss is also its weak point. When a few examples have a huge loss, read them before you train longer.

**The slope can look fine while the loss is broken.** $\sigma(z) - y$ stays between -1 and 1 even when the obvious loss code returns infinity. A training run can continue while the loss you log is useless. Test the loss at extreme scores too.

**A log needs a positive input.** $\ln 0$ and $\ln(-1)$ do not exist as ordinary numbers. If you take the log of a count that may be 0, use `np.log1p`, and remember that this is $\ln(1 + x)$ and no longer $\ln x$.

**Exp makes differences large.** Adding 1 to a score multiplies $e^z$ by 2.7, and adding 10 multiplies it by about 22,000. When an exp appears in your code, ask what its largest possible input is. With many classes the same problem returns, and [lesson 2.23](23-softmax.md) solves it in the same way.

## Exercises

**1. Short chains.** Find the slopes of $e^{-2x}$, $\ln(5x)$ and $\ln(x^2 + 1)$. (Answer: $-2e^{-2x}$; $\frac{1}{5x} \cdot 5 = \frac{1}{x}$; $\frac{2x}{x^2 + 1}$. The second is the same as for $\ln x$, because $\ln(5x) = \ln 5 + \ln x$ and $\ln 5$ is a constant.)

**2. The other label.** The label is 0 and the score is 3. Find the probability, the log loss and its slope. (Answer: $\sigma(3) = 0.9526$. The loss is $-\ln(1 - 0.9526) = 3.049$. The slope is $0.9526 - 0 = 0.9526$, positive, so the score must go down.)

**3. Where does the squared error pull hardest?** For label 1, find the $\sigma$ and the score at which its slope is steepest. (Answer: with $s = \sigma$, the size of the slope is $2s(1-s)^2$. By the product rule the derivative of $s(1-s)^2$ is $(1-s)^2 - 2s(1-s) = (1-s)(1-3s)$, which is zero at $s = 1/3$. Then $e^{-z} = 2$, so $z = -\ln 2 = -0.693$. The slope there is $-8/27 = -0.296$. Below that score, being more wrong means learning less.)

**4. Softplus.** The function $\ln(1 + e^z)$ is called softplus. Find its slope, and write a version that works at $z = 1000$. (Answer: $\frac{1}{1 + e^z} \cdot e^z = \sigma(z)$. Softplus is $-\ln\sigma(-z)$, so the stable form is $\max(z, 0) + \ln(1 + e^{-|z|})$, which gives 1000 at $z = 1000$.)

**5. Blank page.** Close the lesson. Derive the slope of the sigmoid, then the slope of $-\ln\sigma(z)$. Test both at $z = \ln 3$ without a calculator. (Answer: the derivations are in sections 5 and 6. At $z = \ln 3$, $e^{-z} = 1/3$, so $\sigma = 3/4$. The slope of the sigmoid is $3/4 \cdot 1/4 = 3/16$. The slope of the log loss is $-1/4$.)

## Check yourself

<details>
<summary>In the chain rule, at which value do you take the slope of the outer function?</summary>

At the value that arrives there, which is the output of the inner function.
</details>

<details>
<summary>Why does squared error on a sigmoid learn so slowly when the model is very wrong?</summary>

Its slope contains the slope of the sigmoid, which is close to 0 for extreme scores. In the log loss, the 1/sigma from the log cancels that factor.
</details>

<details>
<summary>A colleague fixes an infinite loss by clipping the probability at 1e-7. What did they lose?</summary>

The slope. Every score below about -16 now has the same loss, so the most wrong examples no longer teach the model anything. Computing the log of the sigmoid directly from the score avoids the problem.
</details>

## Summary

- Slopes multiply along a chain, each taken at the value that arrives at that step.
- $e$ is the base for which $e^x$ is its own slope. The slope of $\ln x$ is $1/x$.
- The slope of the sigmoid is $\sigma(1 - \sigma)$. It is never above 0.25 and almost 0 for extreme scores.
- With log loss, the slope with respect to the score is prediction minus label. With squared error it fades exactly when the model is most wrong.
- Simplify on paper before you code. Compute losses from scores, not from probabilities.

**Next: [2.13 Gradients: slopes in many directions](13-gradients.md).** So far we moved one number at a time. A model has many weights, and we want the best direction for all of them at once.

## Further reading

- [OpenStax, *Calculus Volume 1*, section 3.6](https://openstax.org/books/calculus-volume-1/pages/3-6-the-chain-rule). The chain rule with an informal proof and many exercises. Free.
- [SciPy, `log_expit`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_expit.html). A short page that shows how the obvious formula fails at both ends.
