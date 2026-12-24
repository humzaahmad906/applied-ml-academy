# 5.3 A Gradient Engine from Scratch

In lesson 5.2 we trained a small network by nudging each weight and watching the loss. For nine weights that is fine. A small image network has 79,510. One training step would need 159,020 runs of the network, and training needs thousands of steps.

There is a method that gets all 79,510 slopes from one run forward and one run backward. It is called **backpropagation**, and it is the reason large networks can be trained at all. In this lesson we build it in about 50 lines, and then we build the test that tells us whether to believe it.

By the end you will be able to:

- draw the graph of a calculation and find every slope by hand
- write an engine that does the same for any formula
- say why the backward direction is the cheap one when there is one loss
- check a gradient, and choose a sensible nudge for the check
- add a new operation to the engine

**You need:** lesson 5.2, and the chain rule from lesson 2.6 (The chain rule, exp, log and sigmoid). **Time:** about 3 hours with the lab.

The code is in [`code/autograd_lab.py`](../code/autograd_lab.py). The packages are in the [set-up of the course](../README.md#setup).

## 1. The problem

The honest way to find a slope is to try it. Move one weight up by a small $h$, run the network, move it down by $h$, run it again:

$$
\frac{\partial L}{\partial w} \approx \frac{L(w + h) - L(w - h)}{2h}
$$

This is called a **central difference**. It works for any function and needs no calculus. Now count. Take a network with 784 inputs, 100 hidden units and 10 outputs:

$$
784 \times 100 + 100 + 100 \times 10 + 10 = 79{,}510 \text{ parameters}
$$

Two runs for each one makes 159,020 runs for a single step.

Nearly all of that work is repeated. Nudge a weight in the last layer, and the whole first layer is computed again, with the same result as before. We should compute the shared parts once and keep them.

## 2. Break the formula into small steps

Start with a formula you could do in your head:

$$
f = ab + a, \qquad a = 2, \quad b = 3
$$

A computer does it in two steps: $m = ab = 6$, then $f = m + a = 8$. Draw each number as a dot, with an arrow to every number made from it. That drawing is the **computation graph**.

Each step is so small that its slopes are easy. These are the **local slopes**: how much the result of *one* step moves when *one* of its inputs moves.

- For a sum $m + a$, both local slopes are 1.
- For a product $a \times b$, the slope for $a$ is $b$, and the slope for $b$ is $a$.

Now go backwards. For each number, we ask how much $f$ changes when that number changes. Call this its **gradient**.

- $f$ itself: 1.
- $m$: reaches $f$ with local slope 1, so $1 \times 1 = 1$.
- $b$: reaches $m$ with local slope $a = 2$, so $1 \times 2 = 2$.
- $a$: has **two** ways to reach $f$. Directly, with slope 1. And through $m$, with slope $b = 3$, so $1 \times 3 = 3$.

If you move $a$, both effects happen at once, so we add them: $1 + 3 = 4$. Check with calculus: $\partial f/\partial a = b + 1 = 4$, and $\partial f/\partial b = a = 2$.

That is the whole method, in two rules:

1. **Multiply along a path.** That is the chain rule.
2. **Add where paths meet.** A number used twice has two effects.

The second rule is the one people forget when they write this for the first time.

## 3. A small network by hand

Now a network with one input, one hidden ReLU unit, one output and a squared error:

$$
h = \text{ReLU}(w_1 x + b_1), \qquad o = w_2 h + b_2, \qquad L = (o - y)^2
$$

Take $x = 2$, $w_1 = 0.5$, $b_1 = 1$, $w_2 = 3$, $b_2 = -1$ and the target $y = 4$.

**Forward.** $w_1 x = 1$, then $1 + 1 = 2$. ReLU keeps it, so $h = 2$. Then $w_2 h = 6$, $o = 6 - 1 = 5$, and $L = (5 - 4)^2 = 1$.

**Backward.** Start at the loss with 1, and walk to the left:

| Number | Local slope | Gradient |
|---|---|---|
| $o$ | $2(o - y) = 2$ | $1 \times 2 = 2$ |
| $b_2$ | 1 | $2 \times 1 = \mathbf{2}$ |
| $w_2 h$ | 1 | $2 \times 1 = 2$ |
| $w_2$ | $h = 2$ | $2 \times 2 = \mathbf{4}$ |
| $h$ | $w_2 = 3$ | $2 \times 3 = 6$ |
| $w_1 x + b_1$ | 1, because ReLU is on | $6 \times 1 = 6$ |
| $b_1$ | 1 | $6 \times 1 = \mathbf{6}$ |
| $w_1 x$ | 1 | $6 \times 1 = 6$ |
| $w_1$ | $x = 2$ | $6 \times 2 = \mathbf{12}$ |

![Values and slopes for the small network](../images/graph.svg)

Look at what we did *not* do. The gradient at $h$ is 6, and both $w_1$ and $b_1$ used it. We did not go back to the loss for each of them. In a wide network, hundreds of weights share one such number.

Look also at what we needed: $h$ for the slope of $w_2$, and $x$ for the slope of $w_1$. These are values from the forward run. So the forward run must keep them. That is why training needs far more memory than only using a network.

**Check one by nudging.** Move $w_1$ to 0.51. Then $h = 2.02$, $o = 5.06$ and $L = 1.06^2 = 1.1236$. Move it to 0.49. Then $h = 1.98$, $o = 4.94$ and $L = 0.94^2 = 0.8836$. The central difference is

$$
\frac{1.1236 - 0.8836}{0.02} = 12
$$

## 4. Why backward?

You could also walk forward. Start at one input and carry its slope along with its value. For $f = ab + a$, start with "$a$ moves by 1, $b$ stays":

| | Value | Slope if $a$ moves | Slope if $b$ moves |
|---|---|---|---|
| $a$ | 2 | 1 | 0 |
| $b$ | 3 | 0 | 1 |
| $m = ab$ | 6 | $1 \times 3 + 2 \times 0 = 3$ | $0 \times 3 + 2 \times 1 = 2$ |
| $f = m + a$ | 8 | $3 + 1 = 4$ | $2 + 0 = 2$ |

The answers are the same. This is **forward mode**. It keeps nothing in memory, because the slopes travel together with the values. But each column is a separate walk, one for every input. The backward walk, **reverse mode**, gave us both slopes at once.

- Forward mode costs one walk per **input**.
- Reverse mode costs one walk per **output**.

Training has millions of inputs (the weights) and one output (the loss). So we go backward. If you had two inputs and a thousand outputs, forward mode would be the cheap one.

Where does the saving come from? Think of layers as matrices of slopes. Say 1,000 inputs go to 100 hidden values, then to 100 more, then to one loss. By the chain rule we need the product

$$
\underbrace{J_3}_{1 \times 100}\;\underbrace{J_2}_{100 \times 100}\;\underbrace{J_1}_{100 \times 1000}
$$

The order of multiplying does not change the answer, but it changes the work. An $a \times b$ matrix times a $b \times c$ matrix takes $abc$ multiplications.

- **From the loss side** (backward): $1 \times 100 \times 100 = 10{,}000$, then $1 \times 100 \times 1000 = 100{,}000$. Together 110,000.
- **From the input side** (forward): $100 \times 100 \times 1000 = 10{,}000{,}000$, then $1 \times 100 \times 1000 = 100{,}000$. Together 10,100,000.

Backward is about 92 times cheaper, because it always carries one row, never a full matrix.

How much does a backward run cost, compared with a forward run? Every step in our engine has at most two inputs. So going back through it takes at most two multiplications and two additions, whatever the size of the network. **All slopes together cost a small, fixed number of forward runs.** That number does not grow with the number of weights.

## 5. Build the engine

We need a number that remembers how it was made. Each `Value` stores its result, and for each parent the local slope:

```python
class Value:
    def __init__(self, data, parents=()):
        self.data = float(data)
        self.grad = 0.0
        self.parents = parents          # ((parent, local slope), ...)

    def __add__(self, other):
        other = as_value(other)
        return Value(self.data + other.data, ((self, 1.0), (other, 1.0)))

    def __mul__(self, other):
        other = as_value(other)
        return Value(self.data * other.data, ((self, other.data), (other, self.data)))

    def relu(self):
        return Value(max(0.0, self.data), ((self, 1.0 if self.data > 0 else 0.0),))
```

`as_value` turns a plain number into a `Value`, so that `x + 1` works. Subtraction is adding a negative. Powers and `exp` are in the script.

When Python computes `a * b + a`, it calls these methods and the graph builds itself. Nobody has to draw it.

The backward walk is short:

```python
    def backward(self):
        order = inputs_first(self)
        for node in order:
            if node.parents:            # leaves keep their old slope, results do not
                node.grad = 0.0
        self.grad = 1.0
        for node in reversed(order):
            for parent, slope in node.parents:
                parent.grad += slope * node.grad
```

The last line holds both rules from section 2. The `*` multiplies along the path. The `+=` adds where paths meet. Write `=` there, and `a` in our first example gets 3 or 1, depending on which path comes last, but never 4.

### The order matters

A node may pass its gradient on only when its gradient is complete. Here is what goes wrong otherwise. Take $x = 1$, $h = 2x$, $f = h + h^2$. The true slope is $(1 + 2h) \times 2 = 10$.

$h$ is used twice, once directly and once through $h^2$. Suppose we visit $h$ as soon as the first message arrives. Its gradient is 1 at that moment, and it sends $1 \times 2 = 2$ to $x$. Then the message through $h^2$ arrives and brings $h$ to 5. Too late, because $h$ has been visited already. $x$ stays at 2 and not at 10.

So we first list all nodes with every parent before its children, and then walk that list from the end. This is called a **topological order**:

```python
def inputs_first(root):
    order, seen, stack = [], set(), [(root, False)]
    while stack:
        node, parents_done = stack.pop()
        if parents_done:
            order.append(node)
        elif node not in seen:
            seen.add(node)
            stack.append((node, True))
            stack.extend((parent, False) for parent, _ in node.parents)
    return order
```

Each node goes on the stack with a note. "Not done" means: first deal with my parents, then come back. "Done" means that all parents are in the list, so the node can follow. A function that calls itself would be shorter, but Python stops such functions after about a thousand levels, and a long sum of `Value`s is deeper than that.

### Add an operation

To teach the engine something new, you need two things: the result, and one local slope per parent. For the exponential, $e^z$ is its own slope:

```python
    def exp(self):
        out = math.exp(self.data)
        return Value(out, ((self, out),))
```

You do not touch `backward`. It never knows which operation it walks through. That is why a library with hundreds of operations can have one engine.

Always follow a new operation with a check against nudging, at several random points. A wrong slope gives no error message. The network just learns badly.

### The same thing in PyTorch

PyTorch does what our engine does, on whole tensors:

```python
w1 = torch.tensor(0.5, requires_grad=True)
...
loss = (w2 * torch.relu(w1 * x + b1) + b2 - y) ** 2
loss.backward()
w1.grad
```

`requires_grad=True` marks a **leaf**: a number that you made, and whose slope you want.

One thing is different. For tensors, storing all local slopes would be absurd. A layer with 100 inputs and 100 outputs has 10,000 weights. The table of every output against every weight has $100 \times 10{,}000 = 1{,}000{,}000$ entries, and nearly all are zero, since each weight touches one output. So each operation stores its *inputs* and a rule: "given the gradient of my result, here is the gradient of each input". We write such rules for matrices in lesson 5.4.

> Run it yourself: `python code/autograd_lab.py hand`

It computes both of our examples with the engine, by nudging and with PyTorch. Compare all three with the bold numbers in section 3.

## 6. How big should the nudge be?

The nudge is our referee, so we should know how good it is. It makes two errors, and they pull in opposite directions.

**The curve bends.** A central difference draws a straight line through two points on a curve. Write both points as a Taylor series:

$$
f(x \pm h) = f \pm h f' + \frac{h^2}{2} f'' \pm \frac{h^3}{6} f''' + \dots
$$

Subtract and divide by $2h$. The $f''$ terms cancel, which leaves $f' + \frac{h^2}{6} f'''$. So the error shrinks with $h^2$. If you nudge in one direction only, $f''$ does not cancel, and the error shrinks only with $h$.

Try $f = x^3$ at $x = 2$, where the true slope is 12, with $h = 0.1$. One-sided: $(2.1^3 - 2^3)/0.1 = (9.261 - 8)/0.1 = 12.61$. Central: $(9.261 - 6.859)/0.2 = 12.01$. The second error is 61 times smaller.

**The computer rounds.** Each result carries a relative error of about $\varepsilon$: roughly $2 \times 10^{-16}$ for 64-bit numbers and $10^{-7}$ for 32-bit. We subtract two nearly equal numbers and divide by a tiny $h$, so this error becomes about $\varepsilon |f| / h$. It *grows* when $h$ shrinks.

The total is about $\frac{h^2}{6}|f'''| + \frac{\varepsilon |f|}{h}$. Take the derivative for $h$, set it to zero, and you get

$$
h^3 = \frac{3\,\varepsilon\,|f|}{|f'''|}
$$

When $f$ and $f'''$ have a similar size, the best nudge is near $(3 \times 2 \times 10^{-16})^{1/3} \approx 10^{-5}$ for 64-bit numbers. For 32-bit it is near $(3 \times 10^{-7})^{1/3} \approx 7 \times 10^{-3}$. That is almost a thousand times larger, and even then the result is far less exact. **So check gradients in 64-bit.**

### The lab

The lab takes $f(x) = x^2 e^x$ at 50 random points, where we know the true slope, and tries nudges from $10^{-1}$ down to $10^{-12}$. It prints the middle relative error for three methods: one-sided and central in 64-bit, and central in 32-bit.

> Run it yourself: `python code/autograd_lab.py nudge`

Read each column from top to bottom:

- **While $h$ is large**, dividing $h$ by 10 should divide the central error by about 100, and the one-sided error by about 10. This is the Taylor argument.
- **Then each column turns** and gets worse again. Find the turning point, and compare it with the two estimates above, which are for the central columns. The one-sided column turns at a much smaller nudge, near $10^{-8}$, because its first error is about $\frac{h}{2}|f''|$ and falls more slowly.
- **At the bottom of the 32-bit column**, the nudge is so small that $x + h$ is stored as $x$. The difference is zero, and the error is 100%.

If the central column does not beat the one-sided one at $h = 0.01$, suspect the code, not the maths.

The second lab times both methods on networks from 20 to 320 parameters, counted in forward runs, and compares their slopes.

> Run it yourself: `python code/autograd_lab.py cost`

The claim to test is in section 4. The engine column should stay roughly level while the network grows, and the nudge column should grow with the number of parameters. Timings on a busy computer jump around, so look at the trend. If the engine column grows as well, the claim fails for this code, and you should find out why.

To compare two slopes $a$ and $n$, use the relative error $|a - n| / (|a| + |n|)$. A difference of 0.001 is tiny next to 50 and huge next to 0.002. As a guide, the Stanford [CS231n notes](https://cs231n.github.io/neural-networks-3/) say that above $10^{-2}$ the gradient is probably wrong, and that at $10^{-7}$ or less you should be happy (checked 2026-12-23). They divide by the larger of the two slopes and not by the sum. That changes the result by a factor of two at most, so the guide still works.

## 7. Where it breaks

**A second backward adds up.** Compute $f = ab + a$ again and call `backward()` again, without clearing. Now `a.grad` is 8 and `b.grad` is 4, twice the right answer. The leaves keep their old slopes, and the `+=` adds to them. PyTorch does the same, on purpose: its documentation says that `backward` [accumulates gradients in the leaves](https://docs.pytorch.org/docs/2.16/generated/torch.Tensor.backward.html). It lets you split a large batch into parts. But you must clear the slopes before every new step, and nothing warns you if you forget. Lesson 5.6 opens with this bug.

**The corner of ReLU.** Set $b_1 = -1$ in our network, so that the score is exactly 0. The engine says the slope for $w_1$ is 0. Nudging says about -30. Neither is a bug. The slope is 0 on the left of the corner and -60 on the right, and nudging gives the average of the two. PyTorch [also uses 0 here](https://docs.pytorch.org/docs/2.16/notes/autograd.html), by a rule for functions with corners. The same thing happens when a score is *near* zero and the nudge crosses it. If a few weights fail the check in a ReLU network, look at their scores first, or check with a smooth activation.

**A stale graph.** The graph is a record of one forward run. If you change `w1.data` and call `backward()` on the old loss, you get slopes for the old weights. Build the graph again at every step.

**A passed check proves less than you think.** It says that the slopes belong to the function you *wrote*. If you wrote the wrong loss, its slopes will be perfectly right.

**Our engine is a teaching tool.** Every single number is a Python object. Real engines keep the same idea and work on whole tensors. When you write your own tensor operation in PyTorch, check it with [`torch.autograd.gradcheck`](https://docs.pytorch.org/docs/2.16/generated/torch.autograd.gradcheck.gradcheck.html). It uses nudges, and its documentation warns that it will likely fail with anything less precise than 64-bit.

## Exercises

**1. By hand.** Compute $f = (a + b)(b + 1)$ at $a = 1$, $b = 2$, and both slopes, by walking the graph. (Answer: $f = 9$. The slope for $a$ is $b + 1 = 3$. $b$ has two paths: $3 + 3 = 6$.)

**2. One step.** In section 3, take one step with a learning rate of 0.001. The slopes predict a drop of $0.001 \times (12^2 + 6^2 + 4^2 + 2^2) = 0.2$. How much does the loss really drop? (Answer: the new weights are 0.488, 0.994, 2.996 and -1.002. Then $h = 1.97$, $o = 4.900$ and $L = 0.810$, a drop of 0.190. The slope is only exact for a tiny step.)

**3. Break the engine.** Remove the loop that sets `node.grad = 0.0`. Call `backward()` twice on the *same* `f` from section 2. What are the slopes of `a` and `b`? (Answer: 11 and 6, not 8 and 4. In the second pass, $m$ still holds 1 from the first and becomes 2. So $a$ gets $1 + 2 \times 3 = 7$ more, and $b$ gets $2 \times 2 = 4$ more.)

**4. Add an operation.** Add `sigmoid` to `Value` and check it at five random points. (Answer: the result is $s = 1/(1 + e^{-z})$ and the local slope is $s(1 - s)$. At $z = 1$ that is 0.197.)

**5. Harder.** Write a class `Dual` for forward mode. It holds a value and a slope, and supports `+` and `*`. How many runs do you need for the four slopes of section 3? (Answer: four, one for each weight or bias. The product rule is `Dual(a.v * b.v, a.s * b.v + a.v * b.s)`.)

## Check yourself

<details>
<summary>Why do we add gradients where two paths meet?</summary>

The number has an effect along each path. Moving it a little causes both effects at once, so the total change is their sum.
</details>

<details>
<summary>Why does training use reverse mode and not forward mode?</summary>

Reverse mode costs one walk per output, and training has one output, the loss. Forward mode costs one walk per input, and there are as many inputs as weights.
</details>

<details>
<summary>What does reverse mode need that forward mode does not?</summary>

Memory. It must keep the values of the forward run until the backward run has used them.
</details>

<details>
<summary>Your gradient check gets worse when you make the nudge smaller. Is your gradient wrong?</summary>

Not necessarily. Below a certain size, rounding takes over, and its error grows as the nudge shrinks. Try a nudge near 0.00001 with 64-bit numbers.
</details>

<details>
<summary>What do you have to write to add an operation to the engine?</summary>

Its result and one local slope for each input. The backward walk stays the same. Then check it against nudges.
</details>

## Summary

- Break a formula into small steps. Multiply local slopes along a path, and add where paths meet.
- Going backward from one loss gives every slope for the price of a few forward runs. Nudging needs two runs per weight.
- The price is memory: the forward values must be kept.
- Check gradients with a central difference, in 64-bit, with a nudge near $10^{-5}$. Expect trouble at the corners of ReLU.
- Gradients add up between backward runs until you clear them.

**Next: [5.4 A Classifier for Many Classes](04-many-classes.md).** One number at a time is slow. We write the backward pass for whole batches, as matrices, and train a network on data that no line can split.

## Further reading

- Karpathy, [micrograd](https://github.com/karpathy/micrograd). A tiny engine in the same spirit, with a small neural network library on top.
- Olah, [*Calculus on Computational Graphs*](https://colah.github.io/posts/2015-08-Backprop/). Forward and reverse mode in pictures.
- Baydin and others, [*Automatic Differentiation in Machine Learning: a Survey*](https://arxiv.org/abs/1502.05767). How this differs from nudging and from symbolic maths.
- Rumelhart, Hinton and Williams, [*Learning Representations by Back-propagating Errors*](https://www.nature.com/articles/323533a0) (1986). The short paper that made the method known.
