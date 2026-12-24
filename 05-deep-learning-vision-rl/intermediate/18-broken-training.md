# 5.18 When Training Goes Wrong

A normal bug stops the program and names a line. A bug in training usually does neither. The code runs, and the result is a bit worse than it should be, or useless. This lesson gives you a fixed order of cheap checks, and for each common fault one check that *proves* it.

By the end you will be able to:

- find where a NaN was born, instead of hiding it
- test a new training script in minutes, before the long run
- clip gradients correctly, and notice when clipping covers up a wrong learning rate
- match five common faults to the check that proves each one

**You need:** the training loop of [lesson 5.6](../beginner/06-training-loop.md), signal sizes from [lesson 5.16](16-signals-and-initialisation.md) and dropout from [lesson 5.7](../beginner/07-overfitting.md). **Time:** about 2 hours, plus the training runs.

The code is [`code/broken_training_lab.py`](../code/broken_training_lab.py). Its `check` has been run, the training has not. The packages are in the [set-up of the course](../README.md#setup).

> Run it yourself: `python code/broken_training_lab.py check` repeats the hand sums, with no download.

## 1. The loss becomes NaN

After some hundred steps the loss prints `nan` ("not a number"). The usual advice is to lower the learning rate. You divide it by ten and the run survives. A longer run may still die in the same way. Here is one possible cause. Someone wrote the loss by hand:

```python
loss = -torch.log(torch.softmax(logits, dim=1)[rows, labels]).mean()
```

The formula is right. Now one image gets logits $(110, 0)$, and the right class is the second one. Its probability is about $e^{-110} \approx 1.7 \times 10^{-48}$. The smallest positive number that `float32` can hold is about $1.4 \times 10^{-45}$, so the computer stores 0. Then:

- $\ln 0 = -\infty$, so the loss is infinite.
- On the way back, the slope of $-\ln p$ is $-1/p$, which is infinite. The softmax multiplies it by $p = 0$. Infinity times zero is not defined, so the result is NaN.
- The optimiser adds NaN to the weights, and every later output is NaN.

A lower learning rate makes the logits grow more slowly, so this takes longer to happen. The mistake is still there. The stable log-softmax of [lesson 5.4](../beginner/04-many-classes.md), which `F.cross_entropy` uses, never computes that zero. For the same logits it gives a loss of 110, which is large, correct and finite.

So the first rule is: **find the cause before you turn a knob.**

### Where was it born?

Any sum or product with a NaN is NaN, so it spreads. That also makes it possible to trace.

![How a NaN spreads from its source](../images/nan-spreads.svg)

1. **Check the input.** One missing value in the data is enough. `images.isfinite().all()` answers it.
2. **Check the forward pass.** Go through the layers from the input. The *first* layer with a bad output is the source. Our function `first_bad_layer` does this with hooks, small functions that PyTorch calls after each layer.
3. **If the forward pass is clean, check the gradients.** They are computed from the loss backwards. The bad layer *nearest to the loss* is the source.

PyTorch can do step 3 for you. Inside `with torch.autograd.detect_anomaly():`, a backward pass that creates a NaN raises an error and shows the forward line that belongs to it. The [documentation](https://docs.pytorch.org/docs/2.16/autograd.html) warns that it slows the program down.

The usual sources are: the logarithm of 0, a division by 0, $e^x$ with $x$ above 88.7 in `float32`, and the square root at 0. There, the forward value is fine, but the slope $1/(2\sqrt{x})$ is infinite.

## 2. The checks, in order

Most faults do not end in NaN. For those, go through this list from the top. Each check assumes that the ones before it passed.

### Check 1: look at one batch

Take the batch from the loader, just before it enters the model. Print the shape, the type, the smallest and largest value and ten labels. Then *draw* some images with their labels as titles.

This finds images scaled twice (all values below 0.004), a wrong channel order, labels that start at 1, and labels that belong to other images.

For the last fault there is also a number. Compute the average image of each class. If the labels mean anything, the ten averages differ clearly. If the labels are random, the averages are nearly equal. Our function `label_signal` measures how far apart the averages are and divides that by the same measure with labels shuffled on purpose. **Around 1 means that the labels have no more to do with the images than chance.** (This works for small centred pictures, not for photos.)

### Check 2: the starting loss

An untrained classifier should have no opinion. With ten classes it should give each a probability near 0.1, and the loss is

$$
-\ln 0.1 = \ln 10 = 2.303
$$

Compute this number for your task before you run anything. For 37 classes it is $\ln 37 = 3.611$.

- **Much higher:** the untrained model is confident and wrong. Look at the scale of the last layer (lesson 5.16).
- **Much lower:** the model already knows something. Is the label among the inputs?
- **Close:** good, but it proves little. As we will see, all our five faults pass this check.

### Check 3: fit one batch

Take 32 images and train on *only these*, again and again. A working network has far more weights than it needs to learn 32 answers by heart, so the loss should go close to zero.

Two details matter:

- **Switch dropout off** with `model.eval()`. Otherwise the loss stays above zero for a harmless reason. Gradients work as usual in evaluation mode.
- **Look for two equal images with different labels.** They put a floor under the loss that no network can pass.

If the check fails, the fault is in the model, the loss or the update, and you can search with a run of a few seconds. If it passes, the learning machinery works. It does **not** say that the labels are right: a network can learn 32 random labels too.

### Check 4: does the loss fall as much as promised?

This check tests the learning rate. The gradient makes a promise. For a small step of plain gradient descent, $\Delta w = -\eta g$, the loss should change by

$$
g \cdot \Delta w = -\eta\,\|g\|^2
$$

So take one step, measure the real fall of the loss on the *same* batch, and divide it by the promised fall $\eta \|g\|^2$. We call this the **drop ratio**.

What should it be? Take the bowl $L = \frac{1}{2}aw^2$ with $g = aw$. After a step, $w$ becomes $(1 - \eta a)w$. The real fall is

$$
\tfrac{1}{2}aw^2\left(1 - (1 - \eta a)^2\right) = \eta a^2 w^2 \left(1 - \tfrac{\eta a}{2}\right)
$$

The promised fall is $\eta a^2 w^2$, so the ratio is

$$
1 - \frac{\eta a}{2}
$$

With $a = 4$:

| Rate | Ratio | Meaning |
|---|---|---|
| 0.01 | 0.98 | the promise is kept |
| 0.25 | 0.5 | the step lands exactly at the lowest point |
| 0.4 | 0.2 | jumps to the other side, still gets lower |
| 0.6 | -0.2 | the loss *rises*: too long |

A negative ratio on the same batch means that this step is too long, here and now.

The check also works the other way. Make the rate very small. The ratio must come close to 1. If it does not, the gradient does not belong to this loss, and you should run the gradient check of [lesson 5.3](../beginner/03-gradient-engine.md). (Go too small, and rounding in `float32` spoils the result. A hundredth of your usual rate is a sensible try.)

The ratio changes during training, because the loss surface has steep and flat places. Measure it at the start and again later. With Adam, use $g \cdot \Delta w$ with the real step as the promise.

### Check 5: sizes per layer

For each weight matrix, print the size of the weights, the size of the gradient, and the size of one update divided by the size of the weights. The patterns are those of lesson 5.16:

- *Gradients get smaller towards the input:* they vanish on the way back.
- *All layers equally tiny:* the start was too small.
- *Exactly zero in one layer:* it is dead, or it is not connected to the loss.
- *`None`:* the layer was never used, or a `detach` cut it off.

The third column says how fast a layer moves. The [Stanford course notes](https://cs231n.github.io/neural-networks-3/) give a rough guide of about 0.001 (checked 23 December 2026). That is a guide, not a law. A layer that moves 100 times slower than its neighbours is a clearer signal.

### Check 6: the curves

Only now start the real run.

| Training loss | Validation loss | First idea |
|---|---|---|
| Does not fall | Does not fall | back to checks 1 to 5 |
| Falls | Falls, then rises | overfitting, [lesson 5.7](../beginner/07-overfitting.md) |
| Falls | Never good | the two sets are prepared differently, or the mode is wrong |
| Jumps up and down | Jumps | rate too high, or uncleared gradients |
| Higher than validation | Lower | often harmless: dropout is on in training and off in scoring |

The curves come last because they cost the most and are the least precise. Several faults share one picture.

## 3. Gradient clipping

Sometimes one unusual batch gives a gradient many times longer than normal. **Clipping** puts a limit on the length of the step.

Put all gradients of the model into one long list and compute its length, the **norm**. If it is above a limit $c$, multiply every gradient by the same number:

$$
g \leftarrow g \cdot \frac{c}{\|g\|} \quad\text{if } \|g\| > c
$$

**By hand.** The gradient is $(3, 4, 12)$. Its length is $\sqrt{9 + 16 + 144} = 13$. With $c = 6.5$ we multiply by 0.5 and get $(1.5, 2, 6)$. The direction is the same.

The other way is to clip each value on its own at 6.5. That gives $(3, 4, 6.5)$. Only the third number has shrunk, so the direction has changed, by about 15 degrees. That is why clipping by norm is the usual choice. It was [proposed](https://arxiv.org/abs/1211.5063) for networks that read long sequences, where gradients can explode.

```python
def clip(parameters, max_norm):
    parameters = list(parameters)
    norm = gradient_norm(parameters)
    if not math.isfinite(norm):
        raise FloatingPointError(f"gradient norm is {norm}")
    if norm > max_norm:
        for p in parameters:
            if p.grad is not None:
                p.grad.mul_(max_norm / norm)
    return norm
```

If one gradient is NaN, the norm is NaN too, and scaling would spread it to *every* gradient. So we check first. Clipping cannot repair a NaN. PyTorch's [`clip_grad_norm_`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.utils.clip_grad_norm_.html) has the option `error_if_nonfinite=True` for this, and it is off by default.

The call goes between `loss.backward()` and `optimizer.step()`. It returns the norm **before** clipping. Log that number in every run.

### Clipping can hide a wrong rate

Take the bowl again with $a = 4$, start at $w = 1$, and use a rate of 0.6. The limit for this bowl is $2/a = 0.5$, so without clipping the weight grows without end. Now clip the gradient to a length of 1:

| Step | $w$ | Gradient $4w$ | After clipping | New $w$ |
|---|---|---|---|---|
| 1 | 1 | 4 | 1 | 0.4 |
| 2 | 0.4 | 1.6 | 1 | -0.2 |
| 3 | -0.2 | -0.8 | -0.8 | 0.28 |
| 4 | 0.28 | 1.12 | 1 | -0.32 |
| 5 | -0.32 | -1.28 | -1 | 0.28 |

From here it jumps between 0.28 and -0.32 forever. The curve looks like a model that has reached its limit. In truth the step is too long, and clipping has turned a loud fault into a quiet one.

So choose the limit from data. Train for a few hundred steps without clipping, look at the norms, and set the limit above the usual values, so that it acts only on rare batches. Then log *how often* it acts. If it acts at nearly every step, it has become a second learning rate that you did not choose.

## 4. Five faults, and what proves each

We now apply the checks to five faults that all run without an error. For each: what happens, what it looks like, and which check settles it.

### Fault 1: the learning rate is too high

**What happens.** Each step lands higher than it started. **Looks like:** a loss that jumps, or grows, or gets stuck near 2.303 when a huge step has pushed all ReLU units to zero.

**Proof:** a negative drop ratio on one batch, while the ratio at a tiny rate is close to 1. The second half shows that the gradient is right and only the step is wrong.

### Fault 2: the labels are shuffled

**What happens.** Images and labels were put in order separately, for example by sorting one list and not the other. **Looks like:** the training loss stays near 2.303, or falls slowly later, when the network begins to learn answers by heart. The validation score stays near 10%.

Checks 2 to 5 all pass.

**Proof:** a label signal near 1, and your own eyes on twenty images.

### Fault 3: gradients are not cleared

**What happens.** PyTorch *adds* new gradients to the old ones. Without `zero_grad()`, each step uses the sum of all gradients since the start. Follow it on the bowl with $a = 1$, a rate of 0.1 and $w = 1$:

| Step | Gradient now | Sum | New $w$ |
|---|---|---|---|
| 1 | 1 | 1 | 0.9 |
| 2 | 0.9 | 1.9 | 0.71 |
| 3 | 0.71 | 2.61 | 0.449 |
| 4 | 0.449 | 3.059 | 0.143 |
| 5 | 0.143 | 3.202 | -0.177 |

At step 5 we pass the lowest point at almost full speed, because the sum still holds all the old gradients. The weight swings to the other side, comes back, and never settles. It is momentum without a brake. **Looks like:** a good start, then a loss that swings or explodes.

**Proof:** send the same batch through the training step twice with a learning rate of 0. Nothing has changed, so the gradient must have the same length. If the second is exactly twice the first, gradients are being added. We call this ratio **gradient growth**. Note that the drop ratio looks healthy here, because the very first step is correct.

### Fault 4: softmax twice

**What happens.** The model ends with a softmax, and `F.cross_entropy` applies another one. Suppose the model is perfectly sure and right. It passes on a 1 and nine zeros. The loss is

$$
-\ln\frac{e^1}{e^1 + 9e^0} = \ln\left(1 + \frac{9}{e}\right) = 1.461
$$

A perfect answer still costs 1.461. For an answer that is completely wrong, the right class gets a 0 and another class the 1: $\ln(e + 9) = 2.461$. Whatever the model does, the loss lies between these two values.

**Looks like:** a slow run that flattens at a rather high level. The accuracy may be decent, and that is why this fault survives in real code.

**Proof:** when you fit one batch, the loss cannot go below $\ln(1 + (C-1)/e)$ for $C$ classes. A second proof: the outputs of the model add up to 1 in each row. Logits have no reason to do that.

### Fault 5: scoring without evaluation mode

**What happens.** The training is healthy. Only the measurement is wrong: dropout still removes units while you score, and BatchNorm still uses the batch ([lesson 5.17](17-normalisation.md)). **Looks like:** a validation score that is too low and changes when you repeat it.

**Proof:** score the same images twice, the second time in two halves, and compare the outputs. We print the largest difference as **disagreement**. In evaluation mode it is rounding error. Repeating catches dropout, and splitting catches BatchNorm.

The opposite mistake is to call `model.eval()` for scoring and never go back to `model.train()`. Then dropout is off for the rest of the training.

### The table to keep

| Fault | Start loss | One batch | Drop ratio | The proof |
|---|---|---|---|---|
| Rate too high | near 2.303 | fails | **negative** | drop ratio, large and tiny rate |
| Labels shuffled | near 2.303 | passes | healthy | **label signal near 1** |
| Not cleared | near 2.303 | swings | healthy | **gradient growth of 2** |
| Softmax twice | near 2.303 | **stops above 1.46** | healthy | the floor under one batch |
| No evaluation mode | near 2.303 | passes | healthy | **disagreement above rounding** |

This table is what our reasoning predicts, and the lab tests it. The starting loss finds none of the five.

## 5. The experiment

**Setup.** A network with two hidden layers and dropout, on 10,000 Fashion-MNIST images, trained with plain gradient descent for five passes. One healthy run, then five runs with one fault each. The network, the images and the seed are the same. The checks run on copies of the untrained model.

> Run it yourself: `python code/broken_training_lab.py`

**How to read it.** For each run, first read only the checks and write down your verdict. Then look at the curve. Last, look at the line "scored correctly at the end", which always uses the right loss and evaluation mode.

- *Does each check pick out its own fault, and stay quiet for the other four?*
- *Compare the curves for a high rate and for uncleared gradients.* Can you tell them apart without the proofs?
- *For softmax twice,* compare its accuracy with the healthy run, not its loss. The two losses use different rulers. If the harm is small, report a small harm.
- *For the missing evaluation mode,* compare the printed validation score with the correct score at the end. The gap is the error of the measurement. The model itself should be about as good as the healthy one.

It is better to do this blind:

> Run it yourself: `python code/broken_training_lab.py mystery 7`

This prints the report without the name of the fault. Write down your answer *and your proof*, and compare with `reveal 7`. Then try other numbers. A run can also be healthy.

## 6. Where it breaks

**Two faults at once.** After each repair, start again from check 1, and change one thing at a time.

**A fault that is not in this list.** Then compare with something that works. Start from a small network and a known data set, and change one part at a time towards your real setup. The step where it breaks contains the fault.

**Rare faults.** One broken image in a million does not show up in the first batch. Log the loss and the gradient norm at every step, and save the row numbers of any batch with an extreme value. Then you can run exactly that batch again.

**Passing all checks is not success.** They do not show a leak between training and test rows, or a test set that is easier than real life. For faults that are typical for language models, such as wrong masks and lost end tokens, see [lesson 7.33](../../07-llm-applications/advanced/33-the-training-run.md).

In daily work, put checks 2 and 3, gradient growth and disagreement into your test suite as small tests on made-up data. They run in seconds on a CPU. [Project 5.21](21-project-trainer.md) asks for that.

## Exercises

**1. By hand.** A model has two weight matrices. The first has a gradient of length 6, the second of length 8. What is the joint norm, and what are the two lengths after clipping to 5? (Answer: $\sqrt{36 + 64} = 10$. Everything is multiplied by 0.5, so 3 and 4. Clipping each matrix alone to 5 would give 5 and 5 and change the direction.)

**2. The floor for other tasks.** What is the lowest loss with a double softmax for 2 classes, and for 1,000? (Answer: $\ln(1 + 1/e) = 0.313$ and $\ln(1 + 999/e) = 5.91$. With 1,000 classes the starting loss is $\ln 1000 = 6.91$, so the loss can never improve by more than 1.)

**3. Read a report.** The starting loss is 2.31. One batch reaches 0.002. The drop ratio is 0.95, gradient growth is 1.00, and disagreement is 0.0000001. The training loss stays at 2.30 for three passes. What do you check next? (Answer: the labels, with the label signal and by eye. The machinery works, so the data is the suspect.)

**4. Harder.** Add a sixth fault: the validation images are divided by 255 twice. Predict every line of the report before you run it. Which check would prove it? (Hint: run check 1 on *both* loaders and compare the ranges.)

## Check yourself

<details>
<summary>All layers have NaN gradients except the last two. Where is the source?</summary>

In the bad layer nearest to the loss, just before the two healthy ones. Gradients flow from the loss towards the input, so everything before the source was infected.
</details>

<details>
<summary>Why is a starting loss of 2.303 weak evidence that the code is right?</summary>

It only shows that the untrained model has no strong opinion. Shuffled labels, a double softmax and uncleared gradients all start near it too.
</details>

<details>
<summary>One batch can be fitted to nearly zero, but the full run learns nothing. What is ruled out?</summary>

A broken model, a broken loss and, mostly, a broken update. What is left is mainly the data: the labels, the preparation, or a task with no signal in the inputs.
</details>

## Summary

- Find the cause first. A lower rate can delay a NaN without repairing anything.
- Go in order: one batch by eye, starting loss, fit one batch, drop ratio, sizes per layer, curves.
- A NaN spreads from its source towards the loss in the forward pass, and towards the input in the backward pass.
- Clip by the joint norm, log the norm before clipping, and count how often the limit acts.
- For each suspicion, ask for the check that would prove it.

**Next: [5.19 Residual Connections](19-residual-networks.md).** One illness is left that no check of the code will find: a deeper network that does worse even on its own training data. The cure is a single addition.

## Further reading

- Karpathy, [*A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/) (2019). The habits behind this lesson, including the starting loss and fitting one batch.
- Pascanu, Mikolov and Bengio, [*On the difficulty of training Recurrent Neural Networks*](https://arxiv.org/abs/1211.5063) (2012). Clipping by norm, and why gradients explode.
- Stanford CS231n, [*Neural Networks Part 3*](https://cs231n.github.io/neural-networks-3/). Gradient checks and what to watch during training.
