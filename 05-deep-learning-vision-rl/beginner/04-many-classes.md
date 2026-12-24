# 5.4 A Classifier for Many Classes

A photo shows a digit, and we want to know which one. We already have a neuron that answers yes or no. So the obvious plan is to use ten of them: "is it a 0?", "is it a 1?", and so on.

Then a messy 3 comes in. The neuron for 3 says 0.95, the one for 8 says 0.88, and the one for 5 says 0.92. All three say yes. What do you report? And how sure are you?

The neurons never heard of each other. In this lesson we make them share one decision, work out the slopes for a whole batch at once as matrices, and train a network on data that no straight line can split.

By the end you will be able to:

- turn any list of scores into chances that add up to 1, without overflow
- derive the slope "chance minus truth" and use it for a batch
- write the shape of every matrix in the backward pass, and catch mistakes from the shapes alone
- train and check a network with nothing but NumPy
- recognise the two classic mistakes: softmax applied twice, and labels with the wrong shape

**You need:** lessons 5.2 and 5.3, and matrix products from lesson 2.3 (A matrix is a map). **Time:** about 3 hours with the lab.

The code is in [`code/softmax_lab.py`](../code/softmax_lab.py). The packages are in the [set-up of the course](../README.md#setup).

## 1. The problem

The scores behind the three answers above were 3, 2 and 2.5. A sigmoid turns each into a chance on its own:

$$
\sigma(3) = 0.953, \qquad \sigma(2) = 0.881, \qquad \sigma(2.5) = 0.924
$$

They add up to 2.76. If exactly one answer can be right, that makes no sense. The sum should be 1.

Training has the same problem. Each neuron gets its own loss, and none of them is told that a gain for "3" must be a loss for "5".

Separate sigmoids are not always wrong. If several answers can be true together, such as tags on a photo ("beach", "dog", "sunset"), they are the right tool. **Use separate sigmoids when labels can be true together. Use softmax when exactly one is true.**

## 2. Scores to chances: softmax

Let the network give one score per class, $z_1, \dots, z_K$. These raw scores are the **logits**. We need positive numbers that add up to 1. The exponential makes anything positive, and dividing by the total fixes the sum:

$$
p_k = \frac{e^{z_k}}{\sum_j e^{z_j}}
$$

This is **softmax**. For the logits $(2, 1, 0)$, the exponentials are 7.389, 2.718 and 1, and their sum is 11.107. So the chances are $(0.665,\ 0.245,\ 0.090)$.

Two facts to keep:

- **Only differences count.** Add 100 to every logit. Each exponential is multiplied by $e^{100}$, on the top and the bottom, and nothing changes.
- **With two classes, it is the sigmoid.** Divide the top and bottom of $e^{z_1}/(e^{z_1} + e^{z_0})$ by $e^{z_1}$ and you get $\sigma(z_1 - z_0)$. You have not learned a new model, only the general form of the old one.

### The loss

As in lesson 5.2, the loss is minus the log of the chance given to what really happened. If the right class is $c$:

$$
L = -\ln p_c
$$

For $(2, 1, 0)$ with class 0 right, the loss is $-\ln 0.665 = 0.408$. With class 2 right, it is $-\ln 0.090 = 2.408$. Being sure and wrong is expensive.

One number is worth knowing by heart. A network that knows nothing gives every class the chance $1/K$, so its loss is $\ln K$. For 3 classes that is 1.099, and for 10 classes 2.303. If the first loss of a run is far above that, the network starts out sure of itself for no reason.

### The slope

Put softmax into the loss. The log and the exponential cancel on top:

$$
L = -z_c + \ln \sum_j e^{z_j}
$$

Take the derivative for one logit $z_k$. The first part gives $-1$ if $k$ is the right class, and 0 otherwise. The second part gives $e^{z_k}/\sum_j e^{z_j}$, which is $p_k$. Together:

$$
\frac{\partial L}{\partial z_k} = p_k - y_k
$$

Here $y_k$ is 1 for the right class and 0 for the others. A label written like that, as a row of zeros with a single 1, is called **one-hot**. Lesson 2.23 (Softmax and its gradient) takes this derivative more slowly.

For our example with class 0 right, the slopes are $(0.665 - 1,\ 0.245,\ 0.090) = (-0.335,\ 0.245,\ 0.090)$. The step goes against the slope, so the right score goes up and the others go down, the more so if they had a high chance. The three add up to zero. **What one class gains, the others lose.** That is the link that the ten separate neurons were missing.

### Keep it in range

The formula has a practical problem. Give it logits of 1000, 999 and 998. The largest 64-bit number is about $e^{709}$, so $e^{1000}$ becomes infinity, and infinity divided by infinity is `nan`. In 32-bit it already happens near 89.

The fix is the first fact above. Only differences count, so subtract the largest logit from all of them. We get $(0, -1, -2)$, which has the same chances as $(2, 1, 0)$. Now the largest exponential is $e^0 = 1$. The others may become so small that they turn into 0, but that does no harm to the sum.

There is a second trap at the other end. If a chance is so small that it is stored as 0, its log is minus infinity. So we never compute the chance and then its log. We go straight to the log of the chance:

$$
\ln p_k = (z_k - m) - \ln \sum_j e^{z_j - m}, \qquad m = \max_j z_j
$$

```python
def log_softmax(logits):
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))

def cross_entropy(logits, y):
    return -log_softmax(logits)[np.arange(len(y)), y].mean()
```

`logits` has one row per example, and `y` holds class numbers. The square brackets pick, from each row, the column of its right class. `keepdims=True` keeps the maximum as a column, so that each row loses its own maximum.

## 3. A batch is a matrix

Our engine in lesson 5.3 handled one number at a time. Now we handle a **batch**: $N$ examples together, one per row. Our network has $D$ inputs, $H$ hidden units and $K$ classes:

$$
Z_1 = X W_1 + \mathbf{b}_1, \qquad A = \text{ReLU}(Z_1), \qquad Z_2 = A W_2 + \mathbf{b}_2
$$

The biases are added to every row. For 300 points with 2 inputs, 64 hidden units and 3 classes:

| | Shape | In our case |
|---|---|---|
| $X$ | $N \times D$ | $300 \times 2$ |
| $W_1$ and $\mathbf{b}_1$ | $D \times H$ and $H$ | $2 \times 64$ and 64 |
| $Z_1$ and $A$ | $N \times H$ | $300 \times 64$ |
| $W_2$ and $\mathbf{b}_2$ | $H \times K$ and $K$ | $64 \times 3$ and 3 |
| $Z_2$ | $N \times K$ | $300 \times 3$ |

That makes $128 + 64 + 192 + 3 = 387$ parameters.

### Backward through a matrix product

Call the gradient of the loss for $Z_2$ by the name $G$. It has the same shape as $Z_2$, one slope per logit. We want the slope for a single weight $W_{jk}$, which connects hidden unit $j$ to class $k$. That weight appears in the logit of class $k$ for *every* example $n$:

$$
Z_{nk} = \sum_j A_{nj} W_{jk} + b_k
$$

Its local slope there is $A_{nj}$. Multiply along the path, and add where paths meet, over all examples:

$$
\frac{\partial L}{\partial W_{jk}} = \sum_n A_{nj}\, G_{nk}
$$

This sum is exactly one entry of a matrix product: column $j$ of $A$ with column $k$ of $G$. The same argument for the bias, and for $A$ itself, gives three rules:

$$
\frac{\partial L}{\partial W} = A^{\mathsf T} G \qquad\quad
\frac{\partial L}{\partial \mathbf{b}} = \sum_n G_n \qquad\quad
\frac{\partial L}{\partial A} = G\, W^{\mathsf T}
$$

That is all of backpropagation for a linear layer. ReLU works on each number alone, so its rule is to multiply by 1 where the unit was on, and by 0 where it was off.

### The whole backward pass

The loss is the *mean* over the batch, so each example counts for $1/N$. Let $P$ hold the chances and $Y$ the one-hot labels. From the loss to the first layer:

| Step | Formula | Shapes |
|---|---|---|
| Logits | $G_2 = (P - Y)/N$ | $N \times K$ |
| Second weights | $A^{\mathsf T} G_2$ | $(H \times N)(N \times K) = H \times K$ |
| Second bias | sum of $G_2$ over the rows | $K$ |
| Hidden values | $G_2 W_2^{\mathsf T}$ | $(N \times K)(K \times H) = N \times H$ |
| Hidden scores | $G_1 = G_2 W_2^{\mathsf T}$, set to 0 where $Z_1 \le 0$ | $N \times H$ |
| First weights | $X^{\mathsf T} G_1$ | $(D \times N)(N \times H) = D \times H$ |
| First bias | sum of $G_1$ over the rows | $H$ |

You do not have to memorise this. **A gradient always has the shape of the thing it belongs to.** You have $A$, which is $N \times H$, and $G_2$, which is $N \times K$. You need something of shape $H \times K$. When all the sizes are different, there is only one way to multiply them. That is a good reason to test with a batch size, a hidden size and a number of classes that all differ. If two of them are equal, a wrong product can still fit.

### A batch of two by hand

Take two hidden units, three classes and two examples:

$$
A = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}, \qquad
W_2 = \begin{pmatrix} 2 & 1 & 0 \\ 0 & 0 & 0 \end{pmatrix}, \qquad
\mathbf{b}_2 = 0
$$

**Forward.** The logits are $(2, 1, 0)$ for the first example and $(0, 0, 0)$ for the second. Say class 0 is right for the first and class 2 for the second. The losses are 0.408 and $\ln 3 = 1.099$, and the mean is 0.753.

**Slopes for the logits.** Chance minus truth, divided by 2:

$$
G_2 = \frac{1}{2}\begin{pmatrix} -0.335 & 0.245 & 0.090 \\ 0.333 & 0.333 & -0.667 \end{pmatrix}
= \begin{pmatrix} -0.167 & 0.122 & 0.045 \\ 0.167 & 0.167 & -0.333 \end{pmatrix}
$$

**Slopes for the weights**, $A^{\mathsf T} G_2$. The first unit was 1 for the first example and 0 for the second, so its row is just the first row of $G_2$. The second unit was 2 and 1, so its row is twice the first row plus the second row:

$$
\begin{pmatrix} -0.167 & 0.122 & 0.045 \\ -0.168 & 0.411 & -0.243 \end{pmatrix}
$$

Every row adds up to zero. That must be so, because every row of $G_2$ does. It is a free test for your code.

**Slopes for the hidden values**, $G_2 W_2^{\mathsf T}$. For the first example: $2 \times (-0.167) + 1 \times 0.122 = -0.212$ for unit 1, and 0 for unit 2, whose outgoing weights are all zero. For the second: $2 \times 0.167 + 0.167 = 0.5$, and 0.

Now ReLU. In the second example, unit 1 had the value 0, so it was off. The slope of 0.5 is blocked there. Only the first example will teach that unit's incoming weights.

## 4. Build it

A network is a list of layers, each a weight matrix and a bias. The forward pass keeps the input of every layer, because the table says that the backward pass will need it:

```python
def forward(layers, x):
    inputs = []
    for i, (w, b) in enumerate(layers):
        inputs.append(x)
        x = x @ w + b
        if i < len(layers) - 1:
            x = np.maximum(0, x)
    return x, inputs
```

There is no ReLU after the last layer. Logits must be free to be negative.

```python
def backward(layers, logits, inputs, y):
    g = softmax(logits)
    g[np.arange(len(y)), y] -= 1            # chance minus one-hot
    g /= len(y)
    grads = []
    for i in reversed(range(len(layers))):
        w, _ = layers[i]
        grads.append((inputs[i].T @ g, g.sum(axis=0)))
        if i > 0:
            g = (g @ w.T) * (inputs[i] > 0)
    return grads[::-1]
```

Compare it with the table, line by line. We never build the one-hot matrix. Subtracting 1 in the right column does the same. And `inputs[i] > 0` tells us which units were on, because the input of layer `i` is what came out of the ReLU before it.

The loop does not care how many layers there are. Two or twenty, it is the same code. With *one* layer, it is a plain linear classifier, which is the baseline we want.

Training uses all 300 points at each step. Lesson 5.15 shows what changes with small random batches.

### Is it correct?

Do not trust your own matrix maths. We use the referee from lesson 5.3: nudge every parameter, in 64-bit, and compare. Then a second opinion: copy our weights into PyTorch and compare its slopes with ours.

```python
net = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3)).double()
loss = nn.CrossEntropyLoss()(net(x), y)
loss.backward()
```

> Run it yourself: `python code/softmax_lab.py check`

The largest relative error against nudging should be small in the sense of lesson 5.3. The differences with PyTorch should be of the size of rounding in 64-bit, since both compute the same formula.

Three things about the PyTorch version:

- [`nn.CrossEntropyLoss`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html) expects **raw logits**. It does the log-softmax inside. Do not add a softmax layer.
- The labels are class numbers, shape `(N,)`, type `int64`. They are not one-hot rows and not decimals. It also accepts a row of chances per example, which is useful when labels are mixed on purpose.
- [`nn.Linear`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Linear.html) stores its weights as (outputs, inputs), the transpose of ours. If you copy weights between the two and forget this, a square layer accepts them without a word.

## 5. The lab

We need data that a linear model cannot split. The **spiral** has three classes. Each is an arm that starts near the centre and curls outward by 4 radians, about two thirds of a full turn. The arms are wound around each other, so no straight line can keep one apart from the others.

> Run it yourself: `python code/softmax_lab.py spiral`

It compares two models, over five seeds:

- **Linear:** one layer, 2 inputs to 3 logits.
- **Network:** 64 hidden ReLU units in between.

The test is kept honest in four ways:

- Training, validation and test points are drawn separately: 100, 100 and 300 per arm.
- Both models get the same four learning rates and the same number of steps. The rate is picked by validation loss, never on the test set.
- Each seed changes both the data and the random start.
- The majority baseline is printed too. The classes are balanced, so it is one third.

The score is accuracy on the test points. Both models answer the same points, so we look at the difference on each point and take a bootstrap range of the mean (lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).

How to read it:

- **Linear above one third:** expected. The average point of an arm is not the centre, so a linear model finds some signal. It is a better baseline than the majority.
- **The whole range of the difference above zero, for every seed:** the hidden layer helps on this data.
- **A range that includes zero:** look at the *training* accuracy of the network. If that is low as well, it has not been trained long enough, or the rate is wrong. If it is high and the test accuracy is low, the network has learned the noise (lesson 5.7).
- **The best rate is the largest or the smallest one tried:** then the best value may lie outside the list. Extend it, for both models.

The angles also contain random noise, so near the borders a point can sit on the wrong side by chance. Do not expect 100%.

## 6. Where it breaks

**Softmax twice.** You put a softmax at the end of the network, and then use a loss that applies another one. Nothing crashes. The loss even goes down. But the second softmax receives numbers between 0 and 1, and such small differences give flat chances. Take our $(0.665,\ 0.245,\ 0.090)$ and apply softmax again: $(0.451,\ 0.296,\ 0.253)$. The loss for class 0 is now 0.797, not 0.408.

There is a clear sign. Suppose the network is perfect and hands over $(1, 0, 0)$. The best chance it can get is $e/(e + 2) = 0.576$, so the loss can never go below 0.551. With $K$ classes the floor is

$$
\ln\left(1 + \frac{K - 1}{e}\right)
$$

which is 1.461 for ten classes. **A ten-class loss that sticks just above 1.46 while accuracy looks fine is almost a signature of this bug.**

**Labels with an extra dimension.** Suppose `y` has the shape $(N, 1)$ and not $(N,)$. Then `logp[np.arange(N), y]` does not pick $N$ numbers. The two index arrays stretch against each other, and you get $N \times N$ of them: the loss of every example with every label. In our batch of two, that gives $(0.408 + 2.408 + 1.099 + 1.099)/4 = 1.253$, and not 0.753. No error appears. That is why the function in the script checks the shape first and stops.

**Huge logits.** If you see `nan`, look for a softmax written by hand, or a `log` of a softmax. Use the library's log-softmax or its combined loss.

**Sum and mean.** If you forget to divide by $N$, the slopes are $N$ times larger. With a batch of 300, a rate of 0.1 acts like 30. Use the mean, so that the rate does not depend on the batch size.

**A chance is not a promise.** Softmax always gives numbers that add up to 1, even for a photo of a chair shown to a digit classifier. It has no way to say "none of these". And a network that says 0.99 may be right far less often than that. Lesson 4.12 (Can you trust the probability?) shows how to test it.

## Exercises

**1. By hand.** The logits are $(1, 1, 0)$ and class 2 is right. Compute the chances, the loss and the slopes. (Answer: $e/(2e + 1) = 0.422$ twice, and 0.155. The loss is 1.862. The slopes are 0.422, 0.422 and -0.845.)

**2. The starting loss.** A new model with 100 classes starts with a loss of 9. What should it be, and what do you look at first? (Answer: $\ln 100 = 4.605$. The logits are too large at the start, so check the size of the first weights and of the inputs.)

**3. Shapes only.** A network goes from 784 inputs to 128 to 10, with a batch of 32. Write down the shape of $G_1$ and of both weight gradients, and which matrices you multiply for each. (Answer: $G_1$ is $32 \times 128$. First weights: $X^{\mathsf T} G_1$, $784 \times 128$. Second: $A^{\mathsf T} G_2$, $128 \times 10$.)

**4. Two equal sizes.** Change the script so that $N = H = K = 3$, and use $G_2 A$ by mistake where $A^{\mathsf T} G_2$ belongs. Does Python complain? Does the gradient check? (Answer: Python does not, because $3 \times 3$ fits either way. The gradient check does.)

**5. Prove a claim.** Set the sizes to `(2, 64, 3)` but remove the ReLU from `forward` and from `backward`. Compare it with the linear model on the spiral. What does lesson 5.2 predict? (Answer: both can express exactly the same functions, so the scores should be close. They need not be equal, because the path of training differs.)

**6. Harder.** Replace the 64 hidden units by two hidden layers of 16. How many parameters is that? Tune the rate again before you compare. (Answer: $2 \times 16 + 16 + 16 \times 16 + 16 + 16 \times 3 + 3 = 371$, close to the 387 of the wide one. Which wins is for your lab to say.)

## Check yourself

<details>
<summary>When do you use separate sigmoids, and when softmax?</summary>

Separate sigmoids when several labels can be true at the same time. Softmax when exactly one is true.
</details>

<details>
<summary>Why may you subtract the largest logit from all of them?</summary>

Softmax depends only on differences between logits. Subtracting the same number from all of them changes nothing in the result, but the largest exponential becomes 1, so nothing overflows.
</details>

<details>
<summary>What is the slope of the loss for a logit?</summary>

The chance of that class minus 1 if it is the right class, and minus 0 if not. With a mean over the batch, divide by the batch size.
</details>

<details>
<summary>You forgot the formula for the gradient of W in Z = A W. How do you find it again?</summary>

It must have the shape of W, inputs by outputs. You have A (examples by inputs) and G (examples by outputs). The only product that fits is A transposed times G. Then check it by nudging.
</details>

<details>
<summary>A ten-class model reaches good accuracy, but its loss never goes below 1.47. What do you suspect?</summary>

Softmax applied twice. The floor in that case is 1.461.
</details>

## Summary

- Softmax makes the classes share one decision. Its loss is minus the log chance of the right class, and it starts near $\ln K$.
- The slope for the logits is chance minus one-hot. Compute log-softmax directly, after subtracting the largest logit.
- For a linear layer, the three backward rules are $A^{\mathsf T} G$, the sum of $G$ over the rows, and $G W^{\mathsf T}$. A gradient has the shape of the thing it belongs to.
- Check every slope by nudging, with sizes that all differ.
- The dangerous mistakes are silent: softmax twice, and labels of shape $(N, 1)$.

**Next: [5.5 Tensors, Shapes and Shape Errors](05-tensors-and-shapes.md).** We move from our own code to PyTorch, and start with the mistakes that raise no error at all.

## Further reading

- Stanford CS231n, [*Putting it together: Minimal Neural Network Case Study*](https://cs231n.github.io/neural-networks-case-study/). The same path from a linear model to a network, on a similar spiral.
- Goodfellow, Bengio and Courville, [*Deep Learning*, chapter 6](https://www.deeplearningbook.org/contents/mlp.html). Output units, and backpropagation in matrix form.
- PyTorch documentation: [`CrossEntropyLoss`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.CrossEntropyLoss.html). Read what it expects as input and as target.
