# 2.5 Derivatives

A model has a number inside it that is wrong. You can measure how bad the result is, but the measurement alone does not say whether the number should go up or down. A **derivative** answers that. It tells you which way to move, and how strongly the result will react.

By the end you will be able to:

- explain a derivative as the slope that chords settle on
- derive the slopes of $x^2$, $x^3$ and $1/x$, and the sum and product rules
- say what a slope of zero does and does not tell you
- estimate a slope with code, and defend the step size you picked

**You need:** school algebra and basic Python with NumPy. **Time:** about 2 hours with the lab.

The code is in [`code/derivatives_lab.py`](../code/derivatives_lab.py).

## 1. The problem

Take the smallest model there is: one weight $w$, and the prediction is $wx$. We have one training example, $x = 2$ with the right answer $y = 6$. We measure the mistake with the squared error:

$$
L(w) = (wx - y)^2 = (2w - 6)^2
$$

$L$ is called the **loss**. A lower loss is better. You can see that $w = 3$ is perfect, but pretend you cannot. Start at $w = 1$. The prediction is 2 and the loss is $(2 - 6)^2 = 16$. What should we try next?

The simplest method is to guess at random. Guess $w = 0.4$, and the loss is $(0.8 - 6)^2 = 27.04$, which is worse. Guess $w = 2.2$, and it is $(4.4 - 6)^2 = 2.56$, which is better.

Each guess only tells us "better" or "worse" at that one place. Guessing also gets hopeless as weights are added. Ten values for each of ten weights is $10^{10}$ tries.

We want something smarter. While we stand at $w = 1$, we want to know: **if I increase $w$ a little, does the loss go up or down, and how fast?**

## 2. The slope between two points

For a straight line, "how fast" is the **slope**:

$$
\text{slope} = \frac{\text{change in output}}{\text{change in input}}
$$

Our loss is a curve, so its steepness is different at each place. But we can still pick two points on it and take the slope of the straight line that joins them. That line is called a **chord**.

Start at $w = 1$, where the loss is 16, and take a step $h$ to a second point:

| Step $h$ | $L(1 + h)$ | Change in $L$ | Slope of the chord |
|---|---|---|---|
| 1 | 4 | -12 | -12 |
| 0.5 | 9 | -7 | -14 |
| 0.1 | 14.44 | -1.56 | -15.6 |
| 0.01 | 15.8404 | -0.1596 | -15.96 |
| -0.1 | 17.64 | 1.64 | -16.4 |

The last row steps to the left. The slopes close in on -16 from both sides. But a pattern is not a proof, so let us do it for any $h$:

$$
\begin{aligned}
L(1 + h) &= (2(1 + h) - 6)^2 = (2h - 4)^2 = 4h^2 - 16h + 16 \\
\frac{L(1 + h) - L(1)}{h} &= \frac{4h^2 - 16h}{h} = 4h - 16
\end{aligned}
$$

The chord's slope is exactly $4h - 16$. As $h$ shrinks, $4h$ vanishes and -16 remains.

![Chords from one point of the loss curve, turning towards the tangent as the second point moves closer](../images/derivative-chords.svg)

The line that the chords turn into is the **tangent**. It has the same steepness as the curve at our point.

## 3. The limit, and why we need it

Why not set $h = 0$ at the start? Because the chord needs two different points. With $h = 0$ the fraction is $0/0$, which has no value.

The way out is a **limit**. We do not ask what the fraction is at $h = 0$. We ask which number it gets close to when $h$ gets close to 0. "Close" has a strict meaning: name any tolerance, however small, and there is a distance from zero below which every $h$, positive or negative, keeps the fraction within that tolerance.

Test this on our example. You demand that the slope is within 0.001 of -16. The gap is $|4h|$, so any $h$ with $|h| < 0.00025$ will do. Every smaller tolerance has an answer too. So the limit is -16.

In the algebra we cancelled $h$. That was allowed because $h$ was not zero. Only then did we let it shrink.

Now the definition. The **derivative** of $f$ at $x$ is

$$
f'(x) = \lim_{h \to 0} \frac{f(x + h) - f(x)}{h}
$$

if that limit exists. It is also written $\frac{df}{dx}$. The second form reminds you of the units: if $f$ is in dollars and $x$ in hours, the derivative is in dollars per hour.

### The same thing as a prediction

Turn the definition around. If the fraction is close to $f'(x)$ for small $h$, then

$$
f(x + h) \approx f(x) + f'(x)\,h
$$

This is the form to remember for machine learning. The slope **predicts** what a small change will do. At $w = 1$ it says that adding 0.01 to $w$ changes the loss by about $-16 \times 0.01 = -0.16$. The table shows the true change, -0.1596. For a big step the prediction is bad. With $h = 1$ it says -16 and the truth is -12.

## 4. The rules, derived

We use the limit once for a few building blocks, then combine them.

### Powers

For $f(x) = x^2$:

$$
\frac{(x + h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h \;\to\; 2x
$$

For $f(x) = x^3$, multiply out the bracket first:

$$
\frac{(x + h)^3 - x^3}{h} = \frac{3x^2h + 3xh^2 + h^3}{h} = 3x^2 + 3xh + h^2 \;\to\; 3x^2
$$

For $f(x) = 1/x$, with $x$ not zero, put the two fractions over one bottom:

$$
\frac{1}{h}\left(\frac{1}{x + h} - \frac{1}{x}\right)
= \frac{1}{h}\cdot\frac{-h}{x(x + h)}
= \frac{-1}{x(x + h)} \;\to\; -\frac{1}{x^2}
$$

All three follow one pattern, the **power rule**: the derivative of $x^n$ is $n x^{n-1}$. Check it on $1/x = x^{-1}$: it gives $-1 \cdot x^{-2}$, which matches.

Two simple cases complete the set. A constant never changes, so its slope is 0. And $f(x) = x$ rises by $h$ for each step $h$, so its slope is 1.

### Sums and constant factors

The change in $f + g$ is the change in $f$ plus the change in $g$. Divide by $h$ and let it shrink:

$$
(f + g)' = f' + g'
$$

This small rule matters a lot. The loss of a data set is a sum over its examples, so its slope is the sum of the slopes of the examples.

If you multiply $f$ by a constant $c$, each change is multiplied by $c$ too, so $(cf)' = c f'$.

### Products

It is tempting to say that the slope of $f \cdot g$ is $f' \cdot g'$. Test that on $x \cdot x$. It would give $1 \cdot 1 = 1$, but we know that the answer is $2x$. So we have to derive it.

Let $f$ change by $\Delta f$ and $g$ by $\Delta g$ when $x$ moves by $h$. The new product is

$$
(f + \Delta f)(g + \Delta g) = fg + g\,\Delta f + f\,\Delta g + \Delta f\,\Delta g
$$

Take away the old product $fg$ and divide by $h$:

$$
g\,\frac{\Delta f}{h} + f\,\frac{\Delta g}{h} + \frac{\Delta f}{h}\,\Delta g
$$

The first two parts go to $g f'$ and $f g'$. In the last part, $\Delta f / h$ goes to $f'$ while $\Delta g$ goes to 0, so it disappears. (A function that has a slope at a point cannot jump there, so its change must shrink to 0 with $h$.) That leaves the **product rule**:

$$
(fg)' = f'g + fg'
$$

The product rule gives the power rule for every whole number, one step at a time. For example $x^4 = x^3 \cdot x$, so its slope is $3x^2 \cdot x + x^3 \cdot 1 = 4x^3$.

## 5. Back to the weight

Multiply out the loss and use the rules on each part:

$$
\begin{aligned}
L(w) &= (2w - 6)^2 = 4w^2 - 24w + 36 \\
L'(w) &= 4 \cdot 2w - 24 + 0 = 8w - 24
\end{aligned}
$$

| $w$ | Loss | Slope $8w - 24$ | What it says |
|---|---|---|---|
| 1 | 16 | -16 | going right lowers the loss, and fast |
| 2 | 4 | -8 | still go right, but it is less steep |
| 3 | 0 | 0 | flat |
| 4 | 4 | 8 | going right raises the loss, so go left |

The **sign** of a slope gives the direction: to lower the loss, move against it. The **size** says how strongly the loss reacts to a small change. It does not say how far away the bottom is, and [lesson 2.8](08-gradient-descent.md) is about choosing the length of the step.

Here we can go straight to the answer. Ask where the slope is zero: $8w - 24 = 0$ gives $w = 3$, the perfect weight.

### Zero slope is a clue, not a proof

If a smooth function has its lowest point somewhere inside its range, the slope there must be zero. If it were not, a small step against the slope would go lower. But the reverse is false. All three of these have slope 0 at $x = 0$:

| Function | Slope | At $x = 0$ |
|---|---|---|
| $x^2$ | $2x$ | a bottom |
| $-x^2$ | $-2x$ | a top |
| $x^3$ | $3x^2$ | neither: it rises, goes flat, and rises again |

To tell them apart, look at the slope on each side. Negative then positive is a bottom. Positive then negative is a top. The same sign twice is neither.

The derivative of the derivative, the **second derivative** $f''$, gives a quicker test. For our loss $L''(w) = 8$. It is positive, so the slope is always growing, and a flat point can only be a bottom. If $f''$ is zero at the flat point, this test cannot decide.

Even a true bottom may be only the lowest place nearby.

## 6. Slopes by computer

Suppose you derived a slope and want to know whether it is right. Go back to the definition and use a small $h$:

$$
\text{forward: } \frac{f(x + h) - f(x)}{h}
\qquad
\text{central: } \frac{f(x + h) - f(x - h)}{2h}
$$

The central version steps the same distance both ways. These are called **finite differences**, because $h$ is small but never reaches zero.

### Which is better? Work it out by hand

Take $f(x) = x^3$ at $x = 2$. The true slope is $3 \cdot 2^2 = 12$. Use $h = 0.1$:

- $2.1^3 = 9.261$, $2^3 = 8$ and $1.9^3 = 6.859$
- forward: $(9.261 - 8)/0.1 = 12.61$
- central: $(9.261 - 6.859)/0.2 = 12.01$

The central version is 61 times closer. To see why, use the expansions

$$
\begin{aligned}
(2 + h)^3 &= 8 + 12h + 6h^2 + h^3 \\
(2 - h)^3 &= 8 - 12h + 6h^2 - h^3
\end{aligned}
$$

Forward gives $12 + 6h + h^2$, so its error is $6h + h^2$. For central, subtract the second line from the first. The $6h^2$ parts are the same on both sides, so they cancel. We are left with $(24h + 2h^3)/2h = 12 + h^2$, an error of only $h^2$.

This holds for smooth functions in general. Near a point, a smooth function can be written as

$$
f(x + h) = f(x) + f'(x)h + \tfrac{1}{2}f''(x)h^2 + \tfrac{1}{6}f'''(x)h^3 + \dots
$$

This is its **Taylor expansion**. Put it into both formulas. The forward error starts with $\frac{1}{2}f''(x)h$ and the central error with $\frac{1}{6}f'''(x)h^2$.

### So make h as small as possible?

> Optional, go deeper: the sums in this part. Read the first two paragraphs and the last one, which starts with "This is an estimate". Section 9 needs only those.

Only on paper. A `float64`, NumPy's normal number type, keeps about 16 significant digits. After each operation the result is rounded to the nearest number it can store. The relative error of that is at most $u = 2^{-53} \approx 1.1 \times 10^{-16}$.

That sounds harmless. But with a tiny $h$, $f(x+h)$ and $f(x-h)$ are nearly equal. When we subtract them, the leading digits cancel, and what remains is mostly the rounding error. Then we divide by a tiny number, which makes that error large. This is called **cancellation**.

Now put a size on it. For $x^3$ at 2, both values are close to 8, so each can be off by about $8u \approx 8.9 \times 10^{-16}$. In the worst case the two errors add up. Divided by $2h$, that gives a rounding error of about $R/h$ with $R = 8.9 \times 10^{-16}$. So the total error of the central version is roughly

$$
E(h) = \underbrace{h^2}_{\text{from the formula}} + \underbrace{\frac{R}{h}}_{\text{from rounding}}
$$

The first part wants a small $h$ and the second wants a large one. Where is the best place between them? We want the bottom of a function, so take the derivative, using the rules for $h^2$ and $1/h$, and set it to zero:

$$
E'(h) = 2h - \frac{R}{h^2} = 0
\quad\Rightarrow\quad
h = \sqrt[3]{R/2} \approx 7.6 \times 10^{-6}
$$

For the forward version the errors are about $6h$ and $2R/h$. That gives $h = \sqrt{2R/6} \approx 1.7 \times 10^{-8}$.

At these best points, forward gets to an error of about $2 \times 10^{-7}$, central to about $2 \times 10^{-10}$.

This is an estimate. For example, we ignored that $x + h$ is itself rounded. Keep the rule: **for central differences in `float64`, start with $h$ near $10^{-5}$ when $x$ and $f$ are of ordinary size.**

## 7. The code

```python
def forward(f, x, h):
    return (f(x + h) - f(x)) / h


def central(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)
```

The script first checks the sums in this lesson with `np.isclose`, which allows a small rounding difference, and stops with an error if one disagrees. The important check compares the formula with an estimate that does not use it:

```python
for w in (1.0, 2.0, 3.0, 4.0):
    assert np.isclose(loss_slope(w), central(loss, w), atol=1e-6)
```

We test four places, because a wrong formula can be right at one point by luck. For example $-16w$ is correct at $w = 1$. The `atol` setting is a fixed tolerance. We need it at $w = 3$, where the slope is 0 and a relative tolerance would allow almost nothing.

### What people use at work

For a short formula, use the rules on paper. To check a slope you derived, use central differences. For a careful estimate without a formula, SciPy has `scipy.differentiate.derivative`. It makes the step smaller again and again until the answer settles. According to its [documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.differentiate.derivative.html) (checked 23 December 2026), the `error` it returns is the change between the last two rounds. So it is a sign of trust, not a guarantee.

For millions of weights, use automatic differentiation, as in PyTorch. It applies the exact rules from this lesson to each operation in the program, so it has no $h$ to choose. Lesson 5.3 (A gradient engine from scratch) builds it.

## 8. The lab: find the best step yourself (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The lab takes $x^3$ at $x = 2$, where the true slope is exactly 12. It tries $h = 10^{-1}, 10^{-2}, \dots, 10^{-15}$ and writes the error of both versions for each step.

> Run it yourself: `python code/derivatives_lab.py`

The true answer comes from the power rule, not from the code we are testing, so the test is honest. Before you run it, write down where you expect the smallest error in each column.

How to read the table, from the top down:

- **The errors fall steadily.** Here the formula error is in charge. Each row has an $h$ ten times smaller. So the forward error should fall about 10 times per row, and the central error, which goes with $h^2$, about 100 times.
- **The errors stop falling and begin to rise.** Rounding has taken over. The turn should come earlier for central, near $10^{-5}$, than for forward, near $10^{-8}$.
- **The rise is not smooth.** One row can be lucky with its digits. Choose $h$ from the overall shape, not from one good row.
- **The last rows are useless.** Just above 2, the numbers that `float64` can store are about $4.4 \times 10^{-16}$ apart. With $h = 10^{-15}$, the step that is really taken is two of these gaps, or $8.9 \times 10^{-16}$. The step alone is off by 11%.

If the central column is no better than the forward one in the top rows, look for a mistake, such as dividing by $h$ in place of $2h$. In the bottom rows, central has no real advantage.

## 9. Where it breaks

**Corners.** Take $f(x) = |x|$ at 0. A step to the right gives $h/h = 1$. A step to the left gives $|{-h}|/(-h) = -1$. The two sides never agree, so there is no limit and no derivative. Central differences hide this: $(|h| - |{-h}|)/2h = 0$, a neat answer to a question that has none.

It also goes wrong *near* a corner. At $x = 10^{-6}$ the true slope of $|x|$ is 1. With $h = 10^{-5}$ the two points are on different sides of the corner:

$$
\frac{1.1 \times 10^{-5} - 0.9 \times 10^{-5}}{2 \times 10^{-5}} = 0.1
$$

This matters in practice, because the common activation function ReLU, $\max(0, x)$, has such a corner. If one check fails and the rest pass, see whether that input is within $h$ of a corner before you blame the formula.

**Steps.** Accuracy counts correct answers. Move a weight by a tiny amount and usually no answer flips. So its slope is 0 almost everywhere, which gives no direction, and it jumps when an answer flips. This is why we train on a smooth loss and only *report* accuracy.

**Large inputs.** Near $x = 10^{16}$ the numbers in `float64` are 2 apart, so $x + 10^{-5}$ is $x$ again, and the estimate is 0. When $x$ is large, scale the step with it: $h = 10^{-5} \times \max(1, |x|)$.

**Low precision.** In `float32` the rounding error is about 500 million times larger. A step of $10^{-5}$ is then far too small. Check in `float64`.

**Random functions.** If $f$ gives a different answer on each call, for example because it picks random rows, then that noise is divided by $2h$. Fix the seed so that both calls make the same choices.

## Exercises

**1. From the definition.** Find the slope of $f(x) = 3x^2 + 2x$ without using any rule. Then give its value at $x = 2$. (Answer: the chord's slope is $6x + 3h + 2$, so $f'(x) = 6x + 2$, and at 2 it is 14.)

**2. Two examples.** Add a second training example, $x = 1$ with $y = 1$. Now no weight is perfect. Find the best one and its loss. (Answer: $L = (2w - 6)^2 + (w - 1)^2$, so $L' = 8w - 24 + 2w - 2 = 10w - 26$. The slope is zero at $w = 2.6$, where the loss is $0.64 + 2.56 = 3.2$. The two examples' slopes there, -3.2 and 3.2, cancel.)

**3. Flat points.** Where is $x^3 - 3x$ flat, and what kind of point is each? Is either one the lowest or highest value of the whole function? (Answer: $3x^2 - 3 = 0$ at $x = -1$ and $x = 1$. At -1 the slope goes from positive to negative, so it is a top with value 2. At 1 it is a bottom with value -2. Neither is the extreme of the whole function, which falls and rises without end.)

**4. Low precision (optional, needs the sums in section 6).** Repeat the estimate of the best central step for $x^3$ at 2, now with `float32`, where $u = 2^{-24}$. Then change the lab to `float32` and compare. (Answer: $R = 8u \approx 4.8 \times 10^{-7}$, so $h = \sqrt[3]{R/2} \approx 0.006$. Make sure that both $x$ and $h$ are `np.float32`, or NumPy may do the sums in higher precision.)

**5. Choose h and defend it (optional, needs the sums in section 6).** You want the slope of $x^4$ at $x = 1$ with central differences. Derive the error of the formula, add the rounding error, and find the best step. Would you accept $h = 10^{-5}$? (Answer: the estimate is $4 + 4h^2$. The values are close to 1, so the rounding error is about $u/h$ with $u = 1.1 \times 10^{-16}$. Setting $8h - u/h^2 = 0$ gives $h = \sqrt[3]{u/8} \approx 2.4 \times 10^{-6}$. At $10^{-5}$ the total is about $4 \times 10^{-10}$, on a slope of 4. That is good enough for any gradient check, so yes.)

## Check yourself

<details>
<summary>The slope of the loss at your weight is -16. What do you do, and what do you still not know?</summary>

Increase the weight, because the loss falls in that direction. You do not know how far to go.
</details>

<details>
<summary>A colleague uses h = 1e-14 "to be more exact". What goes wrong?</summary>

The two function values are almost equal, so subtracting them leaves mostly rounding error, and dividing by a tiny h makes that error large. For central differences in float64, about 1e-5 is a better start.
</details>

## Summary

- A derivative is the number that the slopes of ever shorter chords settle on. It predicts the effect of a small change: $f(x + h) \approx f(x) + f'(x)h$.
- Powers: $x^n$ has slope $nx^{n-1}$. Sums add up. For products, $(fg)' = f'g + fg'$.
- For our loss the slope is $8w - 24$. Its sign gives the direction, and it is zero at the best weight.
- A slope of zero can be a bottom, a top or neither.
- On a computer, a large $h$ gives a formula error and a small $h$ gives a rounding error. For central differences, start near $10^{-5}$.

**Next: [2.6 The Chain Rule, Exp, Log and Sigmoid](06-chain-rule-exp-log.md).** Real models have many steps, one inside the other. We find the slope through all of them, and see why the wrong loss can stop a very wrong model from learning.

## Further reading

- [OpenStax, *Calculus Volume 1*](https://openstax.org/details/books/calculus-volume-1). Free. Chapter 3 covers derivatives.
- [The Python tutorial on floating point](https://docs.python.org/3/tutorial/floatingpoint.html). Why 0.1 is not stored exactly.
- [CS231n notes, gradient checks](https://cs231n.github.io/neural-networks-3/). Step size, precision and corners.
