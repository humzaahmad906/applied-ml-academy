# 5.1 One Neuron and What It Cannot Do

Here is a task with four examples. The input is two numbers, each 0 or 1. The answer should be 1 when exactly one of them is 1. It is called **XOR**, short for "exclusive or".

A logistic regression can train on it for a year and still be wrong. The reason fits in four lines of algebra, and it is why neural networks have layers.

By the end you will be able to:

- prove that no single neuron can solve XOR
- take one training step for a neuron by hand
- build a two-layer network that solves XOR, using a pencil
- say why a layer without an activation function adds nothing
- explain why a network that *can* solve a problem may still fail to learn it

**You need:** lesson 2.15 (Gradient descent and the learning rate) and lesson 4.4 (Logistic regression). **Time:** about 2 hours with the lab.

The code is in [`code/neuron_lab.py`](code/neuron_lab.py). It uses NumPy, and PyTorch only to check our sums.

```bash
cd code
pip install numpy torch
```

## 1. The problem

| | $x_1$ | $x_2$ | Label |
|---|---|---|---|
| A | 0 | 0 | 0 |
| B | 0 | 1 | 1 |
| C | 1 | 0 | 1 |
| D | 1 | 1 | 0 |

A linear model computes a **score** from the inputs:

$$
z = w_1 x_1 + w_2 x_2 + b
$$

The **weights** $w_1$ and $w_2$ say how much each input counts. The **bias** $b$ is the score when both inputs are zero. The model answers 1 when $z > 0$ and 0 when $z < 0$.

Put the four examples in, one at a time. To get all four right we need:

$$
\begin{aligned}
\text{A:}\quad & b < 0 \\
\text{B:}\quad & w_2 + b > 0 \\
\text{C:}\quad & w_1 + b > 0 \\
\text{D:}\quad & w_1 + w_2 + b < 0
\end{aligned}
$$

Add B and C: $w_1 + w_2 + 2b > 0$. Now add A and D: $w_1 + w_2 + 2b < 0$.

The same number would have to be above zero and below zero. So no choice of weights works. More data, more time or a better optimiser would not help, because the answer is not among the things this model can say.

On paper, $z = 0$ is a straight line. The two points with label 1 sit on opposite corners of a square, and so do the two with label 0. No straight line can put one pair on each side.

## 2. One neuron

A **neuron** is that linear score followed by one more function:

$$
a = g(z), \qquad z = \mathbf{w} \cdot \mathbf{x} + b
$$

$g$ is the **activation function**. We will meet three. The first is the **sigmoid**, which turns any score into a number between 0 and 1:

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

A neuron with a sigmoid is exactly logistic regression. Read its output $p$ as the chance that the label is 1. The score before the sigmoid is called the **logit**.

To train it we need a loss. For a yes or no label $y$, the **cross-entropy** is

$$
L = -\big[\,y \ln p + (1 - y)\ln(1 - p)\,\big]
$$

It is small when the neuron gives a high chance to what really happened. Written with the logit, it becomes $L = \ln(1 + e^z) - y z$. The derivative of the first part is $\sigma(z)$, so

$$
\frac{\partial L}{\partial z} = p - y
$$

The slope is the prediction minus the truth. If the neuron says 0.73 and the truth is 0, the push is 0.73. If it is nearly right, the push is nearly zero.

The weights come one step further back. Nudge $w_1$ by a little, and $z$ moves by $x_1$ times that. So by the chain rule:

$$
\frac{\partial L}{\partial w_i} = (p - y)\, x_i \qquad\qquad \frac{\partial L}{\partial b} = p - y
$$

An input of zero gives its weight no push, because that weight had no part in the answer.

### One step by hand

Take $\mathbf{x} = (2, 1)$, $\mathbf{w} = (1, -1)$, $b = 0$, and the true label $y = 0$.

- Score: $z = 1 \times 2 - 1 \times 1 + 0 = 1$.
- Prediction: $p = \sigma(1) = 0.731$. The neuron leans to "yes", and it is wrong.
- Loss: $-\ln(1 - 0.731) = 1.313$.
- Slopes: $p - y = 0.731$, so $\partial L/\partial \mathbf{w} = (1.462,\ 0.731)$ and $\partial L/\partial b = 0.731$.

Now move against the slopes with a learning rate of 0.1:

$$
\mathbf{w} = (1 - 0.146,\ -1 - 0.073) = (0.854,\ -1.073), \qquad b = -0.073
$$

Try the same example again. The score is $2 \times 0.8538 - 1.0731 - 0.0731 = 0.561$, and the loss falls to $1.013$.

Check that move in another way. Each weight changed by $-0.1 \times 0.731 \times x_i$, and it is multiplied by $x_i$ again in the score. So the score moved by $-0.1 \times 0.731 \times (2^2 + 1^2 + 1) = -0.439$, and $1 - 0.439 = 0.561$. The last 1 is the bias. Inputs count *squared*: an input a hundred times larger pushes the score ten thousand times harder. That is one reason we scale inputs before training.

### What does it do on XOR?

We know it cannot win. What does it settle on? Start at $\mathbf{w} = (0, 0)$, $b = 0$. Every prediction is 0.5, so the errors $p - y$ for A, B, C, D are $0.5, -0.5, -0.5, 0.5$.

- Slope for $w_1$, which only sees C and D: $-0.5 + 0.5 = 0$.
- Slope for $w_2$, which only sees B and D: $-0.5 + 0.5 = 0$.
- Slope for $b$, which sees all four: $0.5 - 0.5 - 0.5 + 0.5 = 0$.

Every slope is zero. The loss of a logistic regression has a single valley (lesson 4.4), so a flat place is the bottom. **The best a neuron can do on XOR is to say "50%" to everything**, with a loss of $\ln 2 = 0.693$. When a yes/no model on balanced data sits at 0.693, it has learned nothing from its inputs.

## 3. Add a layer

The way out is to give the last neuron better inputs. Compute some new numbers from $x_1$ and $x_2$ first, and draw the line through *those*.

The new numbers are called **hidden** values, because they are neither the input nor the output. Our second activation function will do the work. **ReLU** (rectified linear unit) keeps positive numbers and turns negative ones into zero:

$$
\text{ReLU}(z) = \max(0, z)
$$

Take two hidden neurons that both add up the inputs. One of them has a bias of -1:

$$
h_1 = \text{ReLU}(x_1 + x_2) \qquad\quad h_2 = \text{ReLU}(x_1 + x_2 - 1)
$$

$h_1$ counts how many inputs are on. $h_2$ stays at zero until both are on. The output subtracts the second one twice: $o = h_1 - 2 h_2$.

| | $x_1, x_2$ | $h_1$ | $h_2$ | $h_1 - 2h_2$ | Label |
|---|---|---|---|---|---|
| A | 0, 0 | 0 | 0 | 0 | 0 |
| B | 0, 1 | 1 | 0 | 1 | 1 |
| C | 1, 0 | 1 | 0 | 1 | 1 |
| D | 1, 1 | 2 | 1 | 0 | 0 |

All four are right. See what the hidden layer did to the points:

![The four XOR points before and after the hidden layer](images/01-hidden-space.svg)

B and C now sit on the same spot, and D has moved to $(2, 1)$. In these coordinates one straight line does the job. **A hidden layer learns new coordinates in which the last, linear, step is enough.** That is still true for a network with a hundred layers.

The output here is 0 or 1. To feed it to a sigmoid we want a logit: negative for no, positive for yes. Use $10(h_1 - 2h_2) - 5$. The logits become $-5, 5, 5, -5$, and the chances 0.007 and 0.993.

### Without the bend, nothing happens

Take the same network and leave out ReLU:

$$
h_1 - 2h_2 = (x_1 + x_2) - 2(x_1 + x_2 - 1) = 2 - x_1 - x_2
$$

The four outputs are 2, 1, 1, 0. That is a plain linear model again, and it fails. This is always so. Write two layers with weight matrices $W_1$ and $W_2$:

$$
W_2 (W_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (W_2 W_1)\,\mathbf{x} + (W_2 \mathbf{b}_1 + \mathbf{b}_2)
$$

The product $W_2 W_1$ is just one matrix. A hundred linear layers are one linear layer that costs a hundred times more. The activation function is the part that stops the matrices from melting together.

### What the bends add up to

Our network only looks at the sum $s = x_1 + x_2$, so we can draw it as a curve in $s$. It climbs with slope 1 from $s = 0$. At $s = 1$ the second unit switches on and takes away slope 2, so it goes down with slope -1. The result is a tent with its top at $s = 1$.

This is how to think about ReLU networks. With one input, **each hidden unit adds one possible bend**, at the place where its own score crosses zero. The output weight says how sharply it bends. With enough bends you can follow any smooth curve over a fixed range, as closely as you like.

With two inputs, each unit adds a *fold* along a line. With more inputs, the fold runs along a flat surface. The idea does not change.

## 4. Which activation?

Training pushes a slope backwards through every activation, so the slope matters as much as the value. The third function is **GELU**, which is common in transformer models:

$$
\text{GELU}(z) = z\,\Phi(z)
$$

$\Phi(z)$ is the chance that a normal random number (mean 0, spread 1) falls below $z$. For a large $z$ that chance is nearly 1, so GELU gives back $z$. For a very negative $z$ it is nearly 0. In between, it is a ReLU with a smooth corner.

| $z$ | Sigmoid | slope | ReLU | slope | GELU | slope |
|---|---|---|---|---|---|---|
| -3 | 0.047 | 0.045 | 0 | 0 | -0.004 | -0.012 |
| -1 | 0.269 | 0.197 | 0 | 0 | -0.159 | -0.083 |
| 0 | 0.500 | 0.250 | 0 | none | 0 | 0.500 |
| 1 | 0.731 | 0.197 | 1 | 1 | 0.841 | 1.083 |
| 3 | 0.953 | 0.045 | 3 | 1 | 2.996 | 1.012 |

Check one yourself. $\Phi(1) = 0.841$, so $\text{GELU}(1) = 1 \times 0.841$.

Read the slope columns:

- **Sigmoid** never has a slope above 0.25, and almost none far from zero. Put ten in a row and the activations alone multiply the signal by at most $0.25^{10}$, about one millionth. Lesson 5.5 is about that problem. Use the sigmoid at the *output*, when you want a chance for a yes or no question. Avoid it in hidden layers.
- **ReLU** passes the slope through unchanged when it is on. It costs one comparison. When it is off, it passes nothing. At exactly zero there is no slope, and libraries use 0.
- **GELU** still passes a little slope for most negative scores, so a unit that is off can come back. It costs more to compute. Its slope is zero at about $z = -0.75$, where the curve has its lowest point, -0.17.

For a small network, start with ReLU. In a published architecture, keep the activation it was built with. For the output layer, the *task* decides: a sigmoid for yes or no, nothing at all for predicting a number, and softmax for one class out of many (lesson 5.3).

## 5. Build it

One neuron, with one example per row in `x`:

```python
def loss_from_logit(z, y):
    return np.logaddexp(0, z) - y * z

def neuron_gradient(x, y, w, b):
    error = sigmoid(x @ w + b) - y
    return x.T @ error / len(x), error.mean()

def train_neuron(x, y, rate=0.5, steps=3000, seed=0):
    rng = np.random.default_rng(seed)
    w, b = rng.normal(size=x.shape[1]), 0.0
    for _ in range(steps):
        dw, db = neuron_gradient(x, y, w, b)
        w, b = w - rate * dw, b - rate * db
    return w, b
```

`np.logaddexp(0, z)` is $\ln(e^0 + e^z)$, which is our $\ln(1 + e^z)$, computed without ever forming a huge $e^z$. The line `x.T @ error` adds up $(p - y)x_i$ over all examples, one sum per weight.

To *train* a network with a hidden layer, we need slopes for the first layer's weights too. We do not have a good method yet, so the lab uses a slow one that is easy to trust (`nudge_gradient`). It nudges one weight up a little, measures the loss, nudges it down, measures again, and divides the difference by the distance.

Our XOR network has nine parameters: four weights and two biases in the hidden layer, then two weights and one bias. That is 18 loss computations per step, which is fine. For a million weights it is hopeless, and lesson 5.2 starts right there.

### The same thing in PyTorch

At work you would write the network like this:

```python
net = nn.Sequential(nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 1))
loss_fn = nn.BCEWithLogitsLoss()
```

`nn.Linear(2, 2)` is one layer: two inputs, two neurons, a weight matrix and a bias vector. `BCEWithLogitsLoss` is our cross-entropy. Its name says that it wants the *logit*, so do not put a sigmoid in front of it. If you do, the code runs, but the sigmoid is applied twice.

The first lab copies our pencil weights into this network, to compare the outputs with our table. It also lets PyTorch compute the slopes for the step in section 2.

> Run it yourself: `python neuron_lab.py hand`

Compare the printed slopes with 1.462, 0.731 and 0.731. If they differ, one of us has the maths wrong.

## 6. The lab

### Can one neuron do it?

We make 100 points around each of the four corners, with a little random spread, and label them in two ways. With **AND**, only the corner $(1, 1)$ is a yes. With **XOR**, B and C are. The test points are drawn separately from the training points.

> Run it yourself: `python neuron_lab.py neuron`

It prints the accuracy on the test points for five seeds, with a 95% range (lesson [7.3](../07-llm-applications/03-build-the-test-first.md)), next to the **majority baseline**: the score you get by always giving the most common label. That is 0.75 for AND, because three corners out of four are a no, and 0.5 for XOR.

- **AND well above 0.75:** the neuron, the slopes and the loop work. This is your control. If it fails, there is a bug, and the XOR result means nothing.
- **XOR:** a line can get three corners out of four, so an accuracy up to about 0.75 is possible by luck of the start and the noise. Look at the weights as well. The sums in section 2 say they should be pulled towards zero.
- **XOR close to 1:** something is wrong. We proved it cannot happen for points close to the corners. Look for test labels made by the wrong rule.

### Does a network that can solve it also learn it?

Two hidden units are enough, as our pencil showed. So let us start from random weights and see how often training finds such a solution.

> Run it yourself: `python neuron_lab.py starts`

For 1, 2, 4 and 8 hidden units it trains 200 networks on the four corners. They differ only in their random start. The score is the share of networks that end with all four answers right. There is no test set here, on purpose. We are not asking about new data. We are asking whether training can find an answer that we know exists.

The learning rate is picked for each size from the same three values, on 50 other starts, so the 200 stay fair.

How to read it:

- **1 unit** must score zero. It is a second control, and exercise 4 asks you to prove it.
- **2 units below 100%** means that some starts got stuck, although a solution exists. The last number tells you how many of the failures had fewer than two working units.
- **More units, higher share:** width bought easier training, not a new ability. If the ranges overlap, you cannot say that from this lab.
- **2 units at 100%:** the problem in section 7 did not appear with these settings. That is a valid result too.

## 7. Where it breaks

**A network that can do it may not learn it.** Here is a start you can check by hand. Give both hidden units the weights $(-1, -1)$ and the bias 0. Their scores on A, B, C, D are $0, -1, -1, -2$. ReLU turns all of them into 0.

So the hidden values are zero for every example. The output is only its own bias, the same for all four. Worse, the slope of ReLU is zero here, so nothing is passed back to the hidden weights. They will not move in the next step, or in any later step. Only the output bias learns, and it learns to say 50%.

This is a **dead ReLU**: a unit that is off for every example. It stays dead, because it can only change through the slope it blocks. One dead unit out of two is already enough to make XOR impossible.

A unit can also die during training. Suppose it has weights $(1, 1)$ and bias 0, and a slope of 3 arrives for the example $(1, 1)$. With a learning rate of 1, the weights become $(-2, -2)$ and the bias -3. Now it is off for all four points, for good. One step that was too large killed it. The usual cures are a smaller learning rate, spare units, a better start (lesson 5.5), or an activation such as GELU that leaks some slope.

**"It can represent anything" is a weak promise.** You will read that a network with one hidden layer can copy any smooth function. That says such weights *exist*. It does not say that training will find them, or how many units you need.

**A straight line may be all you need.** Then a hidden layer only adds cost and more ways to fail. Fit the linear model first. It is your baseline, and sometimes it is the answer.

## Exercises

**1. By hand.** Find weights and a bias for one neuron that computes AND: a positive score for $(1, 1)$ only. (One answer: $\mathbf{w} = (1, 1)$, $b = -1.5$. The scores are $-1.5, -0.5, -0.5, 0.5$.)

**2. One step the other way.** Repeat the step of section 2 with the true label $y = 1$. Which way do the weights move, and why is the push smaller? (Answer: $p - y = -0.269$, so the slopes are $(-0.538, -0.269)$ and $-0.269$. The weights go up. The neuron was already leaning to "yes", so there is less to correct.)

**3. Three inputs.** The label is 1 when an odd number of three inputs is on. Extend the tent to $s = x_1 + x_2 + x_3$. (Answer: $\text{ReLU}(s) - 2\,\text{ReLU}(s - 1) + 2\,\text{ReLU}(s - 2)$ gives 0, 1, 0, 1 for $s = 0, 1, 2, 3$.)

**4. Harder.** Prove that a network with *one* hidden ReLU unit cannot solve XOR. (Answer: the output is $v\,\text{ReLU}(t) + c$ with $t = \mathbf{w} \cdot \mathbf{x} + b$. As $t$ grows, this never goes down if $v > 0$, and never goes up if $v < 0$. So the output is above zero on one side of some value of $t$, and a fixed value of $t$ is a straight line. We are back in section 1.)

**5. In code.** Change `network` to use GELU and run the `starts` lab again. Before you run it, write down what you expect for two units, and why.

## Check yourself

<details>
<summary>What does the hidden layer add that a neuron does not have?</summary>

New coordinates. It moves the points so that the last step, which can only draw a straight line, can separate them. For XOR it puts both "yes" points on the same spot.
</details>

<details>
<summary>A colleague stacks five linear layers with no activation function and calls it a deep network. What is it?</summary>

One linear layer. The product of five matrices is one matrix. It cannot solve anything that a linear model cannot.
</details>

<details>
<summary>Your yes/no model on balanced data has a loss of 0.693 and does not move. What does that tell you?</summary>

It says 50% to everything, because ln 2 = 0.693. Either the inputs carry no usable signal for this model, or no slope reaches the weights, for example because the units are dead.
</details>

<details>
<summary>Why can a dead ReLU not repair itself?</summary>

Its output is zero for every example, and so is its slope. The slope is the only thing that could change its weights. It can only come back if an earlier layer changes the inputs it receives.
</details>

## Summary

- A neuron is a weighted sum, a bias and an activation function. Alone, it can only split the inputs with a straight line, so XOR is out of reach.
- For the sigmoid with cross-entropy, the slope at the score is prediction minus truth. Multiply it by the input to get the slope for a weight.
- A hidden layer moves the points to new coordinates. Without an activation function, all layers collapse into one.
- ReLU is a good first choice for hidden layers. Its weak spot is the dead unit.
- Being able to represent a solution is not the same as learning it. Test training from many random starts.

**Next: [5.2 A gradient engine from scratch](02-gradient-engine.md).** Nudging nine weights was easy. We build the method that gets the slope of a million weights in one backward pass.

## Further reading

- Goodfellow, Bengio and Courville, [*Deep Learning*, chapter 6](https://www.deeplearningbook.org/contents/mlp.html). It solves XOR with the same two hidden units, then goes much further.
- Hendrycks and Gimpel, [*Gaussian Error Linear Units*](https://arxiv.org/abs/1606.08415) (2016). Where GELU comes from.
- [TensorFlow Playground](https://playground.tensorflow.org/). Pick its exclusive-or data set, and add and remove hidden units in the browser.
- PyTorch documentation: [`BCEWithLogitsLoss`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.BCEWithLogitsLoss.html) and [`GELU`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.GELU.html).
