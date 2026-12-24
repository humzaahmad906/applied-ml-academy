# 5.16 Keeping Signals Alive

A network can have correct code, a correct gradient and good data, and still learn nothing, because of the random numbers it started from. In this lesson we work out how large those numbers should be.

By the end you will be able to:

- show why equal starting weights make a wide layer useless
- predict the size of a signal after any number of layers, on paper
- derive the He and Xavier rules, and a rule for an activation you have not seen before
- say which training problems a good start fixes, and which it does not

**You need:** backpropagation from [lesson 5.3](../beginner/03-gradient-engine.md), a network with matrices from [lesson 5.4](../beginner/04-many-classes.md), and variance from lesson 2.11 (Expectation, variance and covariance). **Time:** about 2 hours, plus the training runs.

The code is [`code/signals_lab.py`](../code/signals_lab.py). Its `check` has been run, the training has not. The packages are in the [set-up of the course](../README.md#setup).

> Run it yourself: `python code/signals_lab.py check` repeats the hand sums, with no download.

## 1. The problem

Small random weights sound like a safe start. Take ten linear layers, each 100 units wide. Draw every weight at random around zero, with a spread (standard deviation) of 0.01. Send in a signal whose numbers have a size of about 1.

What comes out? Each output of a layer is a sum of 100 products, each with a random sign. Such a sum grows with the *square root* of the number of terms, not with the number itself, because many terms cancel. So one layer multiplies the size by about

$$
\sqrt{100} \times 0.01 = 0.1
$$

Ten layers multiply it by $0.1^{10} = 10^{-10}$. The last layer receives almost nothing.

With a spread of 1, each layer multiplies by 10, and ten layers give $10^{10}$.

That is what makes depth hard. The same small error in every layer is raised to the power of the depth.

![Three starts: a signal that fades, keeps its size, or blows up](../images/signal-size.svg)

*A drawing of the idea, not a measurement. We want the middle row, in both directions.*

## 2. Why not start at zero, or all equal?

Take a tiny network with one input, two hidden ReLU units and one output, without biases:

$$
h_1 = \text{ReLU}(w_1 x), \quad h_2 = \text{ReLU}(w_2 x), \quad o = v_1 h_1 + v_2 h_2, \quad L = (o - y)^2
$$

Start with equal weights: $w_1 = w_2 = 0.5$ and $v_1 = v_2 = 1$. The input is $x = 2$ and the target is $y = 4$.

- Forward: $h_1 = h_2 = 1$, so $o = 2$ and $L = 4$.
- The slope at the output is $2(o - y) = -4$.
- For each $v$: slope times $h$, so $-4 \times 1 = -4$. Both the same.
- For each $w$: slope times $v$ times $x$, so $-4 \times 1 \times 2 = -8$. Both the same.

With a learning rate of 0.01, both $w$ become 0.58 and both $v$ become 1.04. The two units were equal before the step, and they are equal after it. The next step starts from the same position, so they stay equal forever. They are **clones**. A layer of 500 clones can compute no more than a layer with one unit.

This is the **symmetry** problem. Nothing in the gradient can tell the units apart, so the start must. That is the only job of the randomness.

All zeros is worse. Then $h = 0$, so the slope for each $v$ is zero. And $v = 0$, so the slope for each $w$ is zero too. Only an output bias could still move.

**Biases may start at zero.** Random weights already make the units different.

So we need random weights with mean zero. One choice is left: how far should they spread?

## 3. How a layer changes the size of a signal

### Measure size with the mean square

We need one number for "how large are the values in this layer". Take the average of the squares, $E[h^2]$. This is called the **second moment**. Its square root is the **root mean square** (RMS), which is a typical size.

Why not the variance? The variance measures the spread around the mean. After a ReLU the mean is not zero, and the next layer multiplies the *whole* value by its weights, mean included. The second moment is the quantity that gets passed on. Many explanations say "variance" here, and with ReLU that is wrong. An example follows in a moment.

### The linear part

One unit of the next layer computes

$$
z = w_1 h_1 + w_2 h_2 + \dots + w_n h_n
$$

Here $n$ is the number of inputs of the layer, called **fan-in**. The weights are independent, with mean 0 and variance $\sigma^2$. The bias is zero. Now square $z$ and take the average over the random weights.

The square contains two kinds of terms:

- **Mixed terms** such as $2 w_1 w_2 h_1 h_2$. The weights are independent with mean zero, so $E[w_1 w_2] = 0 \times 0 = 0$. All mixed terms vanish.
- **Squares** such as $w_1^2 h_1^2$. Each gives $\sigma^2 h_1^2$.

What is left is

$$
E[z^2] = \sigma^2 (h_1^2 + \dots + h_n^2) = n\,\sigma^2\,E[h^2]
$$

So the *size* of the signal is multiplied by $\sqrt{n}\,\sigma$, as in section 1. We assumed nothing about the $h$ values. They may be all positive, like raw pixels.

### The ReLU part

ReLU turns negative values into zero. The weights are symmetric around zero, so $z$ is as likely to be $+2$ as $-2$. ReLU therefore throws away half of the total square:

$$
E[\text{ReLU}(z)^2] = \tfrac{1}{2} E[z^2]
$$

Check it with four values, $-2, -1, 1, 2$:

| | Values | Mean | Second moment | Variance |
|---|---|---|---|---|
| Before ReLU | -2, -1, 1, 2 | 0 | (4+1+1+4)/4 = 2.5 | 2.5 |
| After ReLU | 0, 0, 1, 2 | 0.75 | (1+4)/4 = 1.25 | 1.25 - 0.5625 = 0.6875 |

The second moment is exactly halved. The variance is not: $0.6875 / 2.5 = 0.275$.

### Both parts together

One layer of weights and ReLU changes the second moment by

$$
E[h_{\text{new}}^2] = \frac{n\,\sigma^2}{2}\,E[h_{\text{old}}^2]
$$

## 4. The way back

The gradient has to travel back through the same matrices.

Let $\delta$ be the slope of the loss at the values $z$ of one layer. Lesson 5.4 showed the backward step: multiply by the transposed weights, then by the slope of the activation. For one unit:

$$
\delta_{\text{old}} = \text{ReLU}'(z)\,(w_1 \delta_1 + w_2 \delta_2 + \dots + w_m \delta_m)
$$

It is the same kind of sum. But it runs over the $m$ units that this unit *feeds*, called **fan-out**. The slope of ReLU is 1 for half of the units and 0 for the other half, so again half of the square is lost:

$$
E[\delta_{\text{old}}^2] = \frac{m\,\sigma^2}{2}\,E[\delta_{\text{new}}^2]
$$

This step needs one more assumption: that the slopes coming back do not depend on the weights they pass through. That is only roughly true.

So the forward pass asks for $n\sigma^2/2 = 1$ and the backward pass asks for $m\sigma^2/2 = 1$. If the layer is square, both are the same. If not, you cannot have both.

### What the weights receive

The gradient of a weight is the slope at its output times the value at its input, $\delta \times h$. Now go back to the ten linear layers with a factor of 0.1. Take layer 4 and a loss slope of size 1 at the end.

- The signal arriving at layer 4 has passed three layers: $0.1^3$.
- The slope arriving at its output came back through layers 10 to 5, which is six layers: $0.1^6$.
- The product is $0.1^9$.

Now layer 9: the signal is $0.1^8$, the slope is $0.1^1$, and the product is again $0.1^9$. **Every layer gets a gradient of about $10^{-9}$.** People often say that "the first layers get the smallest gradient". That is true when the forward signal keeps its size and only the slopes shrink, as with sigmoid activations. With a start that is too small, both directions shrink, and the whole network is stuck at once. The two cases look different in a table of gradient sizes per layer, which we use in [lesson 5.18](18-broken-training.md).

## 5. Two rules

### He, for ReLU

Set the forward factor to 1:

$$
\frac{n\,\sigma^2}{2} = 1 \quad\Rightarrow\quad \sigma^2 = \frac{2}{n}
$$

This is **He initialisation**, also called Kaiming initialisation, after the first author of the [2015 paper](https://arxiv.org/abs/1502.01852). The 2 is there for one reason: ReLU removes half of the square, so the weights must double it.

For a width of 100: $\sigma^2 = 2/100 = 0.02$, and the spread is $\sqrt{0.02} = 0.141$.

**What if fan-in and fan-out differ?** Use fan-in, and look at what happens to the way back. Take three layers in a row that go from 400 to 200 to 100 units. With $\sigma^2 = 2/n$, a layer from 400 to 200 multiplies the backward square by $\frac{m}{n} = \frac{200}{400} = 0.5$. The next one gives $\frac{100}{200} = 0.5$. Together they give 0.25, which is just $\frac{100}{400}$: the middle width has cancelled. The total backward factor is always the last width divided by the first. It does not grow with depth, so either choice is fine.

### Xavier, for activations with a slope near 1

Without ReLU there is no factor of a half. The forward pass wants $n\sigma^2 = 1$ and the backward pass wants $m\sigma^2 = 1$. **Xavier initialisation**, also called Glorot initialisation ([2010](https://proceedings.mlr.press/v9/glorot10a.html)), takes the middle:

$$
\sigma^2 = \frac{2}{n + m}
$$

This 2 comes from averaging $n$ and $m$. It has nothing to do with the 2 in the He rule. For a square layer the rule is simply $1/n$, so half of He.

It suits tanh, which is close to a straight line with slope 1 near zero. Tanh squeezes larger values a little, so PyTorch recommends an extra factor on the spread, a **gain**, of $5/3$.

### Compare them on paper

A width of 100, ReLU, 30 layers, an input of size 1. The factor for the size is $\sqrt{100\,\sigma^2/2}$.

| Spread | Factor per layer | Size after 30 layers |
|---|---|---|
| 0.01 | 0.0707 | $0.0707^{30} \approx 3 \times 10^{-35}$ |
| 0.1 (Xavier) | 0.707 | $2^{-15} \approx 0.00003$ |
| 0.141 (He) | 1 | 1 |
| 0.2 | 1.414 | $2^{15} = 32{,}768$ |

Xavier is only a factor of 1.4 away from He. In 30 layers that becomes a factor of about 30,000.

### A rule for any activation

Let $z$ be a normal random number with mean 0 and variance 1, and let $c = E[f(z)^2]$ for your activation $f$. The factor per layer is then $n\,\sigma^2 c$, so

$$
\sigma^2 = \frac{1}{n\,c}
$$

For a straight line $c = 1$, and for ReLU $c = \frac{1}{2}$. For any other function, draw a million values of $z$ and average $f(z)^2$. For smooth functions such as GELU, $c$ is only right when the signal really has size 1, because these functions treat small and large inputs differently. ReLU does not: doubling the input doubles the output, so its rule works for every size.

## 6. Build it

The two rules are one line each:

```python
def he_std(fan_in):
    return math.sqrt(2 / fan_in)


def xavier_std(fan_in, fan_out):
    return math.sqrt(2 / (fan_in + fan_out))
```

Now a test bench in NumPy. It sends a random batch forward, then sends a made-up slope of size 1 backward. The shape of `h` is `(batch, width)`:

```python
for W in weights:
    inputs.append(h)
    z = h @ W
    mask = (z > 0) if relu else np.ones_like(z)
    h = z * mask
    masks.append(mask)
    forward.append(rms(h))

slope = rng.normal(size=h.shape)
for W, x, mask in zip(reversed(weights), reversed(inputs), reversed(masks)):
    slope = slope * mask                       # back through ReLU
    backward.append(rms(slope))
    weight_grad.append(rms(x.T @ slope / batch))
    slope = slope @ W.T                        # back through the matrix
```

The mask is stored on the way forward because the slope of ReLU depends on the sign that $z$ had at that moment. `x.T @ slope` has the same shape as the weight matrix, and it is the weight gradient of lesson 5.4.

> Run it yourself: `python code/signals_lab.py sizes`

It prints the three sizes at layers 1, 10, 20 and 30, for five settings. Compare the last row of each block with the table in section 5. Then look at the weight gradient with a spread of 0.01. Is it flat, as section 4 predicts? The He numbers should wander around 1 rather than sit on it (section 9).

### In PyTorch

```python
nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
nn.init.zeros_(layer.bias)
```

`kaiming_normal_` uses fan-in unless you pass `mode="fan_out"`.

**What does PyTorch do if you do nothing?** The [documentation of `nn.Linear`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Linear.html) (checked 23 December 2026) says that weights and biases are drawn evenly from $-1/\sqrt{n}$ to $1/\sqrt{n}$. An even draw from $-a$ to $a$ has variance $a^2/3$, so here $\sigma^2 = \frac{1}{3n}$. Put that into the ReLU factor:

$$
\frac{n}{2} \cdot \frac{1}{3n} = \frac{1}{6}
$$

The size is multiplied by $\sqrt{1/6} = 0.41$ in every layer. The part of the signal that comes from the input shrinks by $0.41^{20} \approx 10^{-8}$ in 20 layers. The default start is not made for deep plain ReLU networks.

There is a twist. The default biases are *not* zero, and every layer adds fresh ones. So the numbers do not fade to zero. They settle at a size set by the biases alone, which is the same for every image. The sizes look healthy, while the network has lost the input. That is why our lab also measures how much the output of a layer **differs between images**.

## 7. The last layer is special

No ReLU follows the output layer, so nothing is halved there, and a gain of 1 is enough. Its scale also decides how the first loss looks. With ten classes and small logits, the softmax gives each class about 0.1, and the loss starts near $\ln 10 = 2.303$. Large random logits mean that the untrained network is already certain, and mostly wrong. Say that the right class has a logit 8 below the largest one. Then the loss on that image is at least 8. The first steps are then spent on taking back opinions that came from nowhere.

Many people start the output layer smaller still. That is safe, because this factor is applied once and not raised to a power.

## 8. The experiment

**Network.** 784 pixels in, 19 hidden layers of 100 units with ReLU, 10 outputs. No normalisation and no shortcuts, which would hide the effect.

**Three starts:**

| Start | Weights | Biases |
|---|---|---|
| Small | normal, spread 0.01 | 0 |
| Default | what `nn.Linear` does | what `nn.Linear` does |
| He | He for hidden layers, gain 1 for the last | 0 |

**Data.** Fashion-MNIST: small grey pictures of clothes in ten classes. We keep 5,000 of the 60,000 training images for validation. The functions `fashion_loaders` and `fit` come from [lesson 5.6](../beginner/06-training-loop.md). `fit` is a training loop with a validation score after each pass.

**A fair test:**

- Each start gets the same four learning rates. The winner is picked by validation loss, separately for each start.
- The chosen rate is then used with five new seeds. A seed changes the weights and the order of the batches, not the data split.
- The test images are used only for these final runs.
- We use plain gradient descent. Adam divides each gradient by its own typical size ([lesson 5.15](15-optimisers.md)), so it would partly hide a gradient that is too small. Exercise 4 looks at that.

> Run it yourself: `python code/signals_lab.py`

Before training, it prints for each layer the size of the output ("signal"), how much it differs between images ("between"), and the size of the weight gradient.

**How to read the results.**

- *The small start.* By section 3, the signal shrinks by 0.07 per layer. The weights get no usable gradient, and only the output bias can learn. The classes are equally common, so if the theory is right, the loss stays near 2.303 and accuracy near 10%.
- *The default start.* If "between" is tiny and "signal" is not, you are seeing the twist from section 6. The loss may stay flat, or be flat for a while and then fall.
- *He.* The columns should have no trend across layers. Even so, a good start is not always enough.
- *He against default with small differences.* Look at all five scores of each start. If the two groups overlap, five seeds cannot separate them.

If He does not win, report that. The derivation promises sizes at the start, not a score.

## 9. Where it breaks

**It is a promise about step zero only.** After the first update, the weights are no longer independent random numbers with the spread you chose. [Lesson 5.17](17-normalisation.md) adds layers that correct the size at every step.

**It is true on average, and your network is one draw.** With ReLU and the He rule, the squared size is multiplied by 1 per layer only *on average*, with a random error. For a layer of $n$ units the relative variance of that error is $5/n$. (For a normal $z$ with variance 1, $E[z^4] = 3$, so ReLU leaves $3/2$. Dividing by the squared mean $(1/2)^2$ gives 6, and subtracting 1 gives 5.) At a width of 100, that is a spread of $\sqrt{0.05} = 0.22$ per layer. The errors of 30 layers add up in the logarithm, to about $\sqrt{30 \times 0.05} = 1.2$ for the squared size. So one seed may end three times higher in squared size and another three times lower. Wide layers wander less.

**It keeps the size, not the content.** Two different images can both have signals of size 1 at layer 30, and still look nearly the same as each other. In a plain ReLU network, different inputs slowly become more alike with depth.

**Shortcuts change the sum.** In a residual network ([lesson 5.19](19-residual-networks.md)), each block computes $h + F(h)$. If $F$ keeps the size and is unrelated to $h$, the second moment *doubles* in every block. After 20 blocks that is $2^{20}$, about a million. One answer is to start the last layer of each block at zero, so that each block first passes its input through.

## 10. In production

1. **Shallow network, or one with normalisation layers:** the default of the library is usually fine.
2. **Deep plain ReLU network, or a new layer on a pretrained model:** set the start yourself.
3. **A known architecture:** use the start from the paper or the reference code. For example, [torchvision's ResNet](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py) uses the He rule with `mode="fan_out"` for its convolutions, and offers `zero_init_residual` for the last normalisation in each block (checked 23 December 2026).
4. **A custom layer:** this is where mistakes happen. `nn.Parameter(torch.randn(n, n))` has a spread of 1, so with ReLU it multiplies the size by $\sqrt{n/2}$. With $n = 512$ that is 16 per layer.

Test every new network with one batch before you train it. Print the sizes per layer, forward and backward, and look for a trend.

## Exercises

**1. By hand.** A ReLU network has layers of 512 units. What spread does the He rule give? What does a layer multiply the size by if you use 0.05 instead, and what is left after 20 layers? (Answer: $\sqrt{2/512} = 0.0625$. The factor is $0.05/0.0625 = 0.8$, and $0.8^{20} = 0.0115$.)

**2. Derive a rule.** Leaky ReLU keeps positive values and multiplies negative ones by 0.2. Find $c$ and the spread for a width of 100. (Answer: positive values keep half of the square, and negative ones add $0.5 \times 0.2^2 = 0.02$. So $c = 0.52$, $\sigma^2 = 1/(100 \times 0.52) = 0.0192$, and the spread is 0.139.)

**3. Break the symmetry another way.** In the network of section 2, keep $w_1 = w_2 = 0.5$ but set $v_1 = 1$ and $v_2 = 0.5$. Work out all four gradients for $x = 2$, $y = 4$. Do the units stay clones? (Answer: $o = 1.5$ and the slope is $-5$. Both $v$ get $-5$. The $w$ get $-10$ and $-5$. They separate, because one difference anywhere is enough to start.)

**4. Harder.** Repeat the experiment with Adam and its own four rates. Before you run it, write down what you expect for the small start. (Hint: Adam's first step ignores the size of the gradient, unless it is far below Adam's constant $\epsilon$ of $10^{-8}$.)

## Check yourself

<details>
<summary>Why must weights be random, but not biases?</summary>

Equal units receive equal gradients and stay clones. Random weights already make every unit different, so the biases can start at zero.
</details>

<details>
<summary>Where does the 2 in the He rule come from?</summary>

ReLU sets the negative half of the values to zero, which removes half of the second moment. Twice the weight variance makes up for it.
</details>

<details>
<summary>All layers have a gradient of about 1e-9. Is this the classic vanishing gradient of early layers?</summary>

No. There the early layers have much smaller gradients than the late ones. The same tiny size in all layers points to a start that is too small, where the forward signal and the backward slope both shrink.
</details>

<details>
<summary>The activations have a healthy size in layer 20, but the network does not learn. What do you check?</summary>

Whether they differ between inputs. With random biases, the size can be healthy while every image gives the same values.
</details>

## Summary

- Equal weights make clones. Randomness breaks the symmetry, and that is its only purpose.
- A layer with ReLU multiplies the second moment by $n\sigma^2/2$. Depth turns any factor other than 1 into a power.
- He: $\sigma^2 = 2/n$ for ReLU. Xavier: $\sigma^2 = 2/(n+m)$ for activations with a slope near 1. Both come from setting one factor to 1.
- Look at three things per layer: the size of the signal, its difference between inputs, and the size of the gradient.
- The rules hold at step zero, on average, for plain networks.

**Next: [5.17 Normalisation Layers](17-normalisation.md).** A good start does not last. We add layers that put the size right at every step, and meet a new bug that comes with them.

## Further reading

- Glorot and Bengio, [*Understanding the difficulty of training deep feedforward neural networks*](https://proceedings.mlr.press/v9/glorot10a.html) (2010).
- He and others, [*Delving Deep into Rectifiers*](https://arxiv.org/abs/1502.01852) (2015). Section 2.2 has the derivation, forward and backward.
- Schoenholz and others, [*Deep Information Propagation*](https://arxiv.org/abs/1611.01232) (2016). For readers who want the theory of section 9.
- [PyTorch `nn.init`](https://docs.pytorch.org/docs/2.16/nn.init.html). All rules, with their gains.
