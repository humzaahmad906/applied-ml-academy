# 5.17 Normalisation Layers

A good start gives every layer a signal of a healthy size, but only until the first update. A **normalisation layer** measures the signal while the network runs and corrects it at every step. This makes deep networks much easier to train. It also brings a new kind of bug, where the same model gives the same image two different answers.

By the end you will be able to:

- work out BatchNorm, LayerNorm and RMSNorm by hand, and say which numbers each one averages
- explain what changes between training mode and evaluation mode, and why
- predict when BatchNorm will fail, from the batch size alone
- freeze a pretrained network without its averages moving behind your back

**You need:** [lesson 5.16](16-signals-and-initialisation.md) for the size of a signal, and [lesson 5.4](../beginner/04-many-classes.md) for batches as matrices. **Time:** about 2 hours, plus the training runs.

The code is [`code/norms_lab.py`](../code/norms_lab.py). Its `check` has been run, the training has not. The packages are in the [set-up of the course](../README.md#setup).

> Run it yourself: `python code/norms_lab.py check` repeats the hand sums, with no download.

## 1. One image, two answers

You have trained a classifier. It runs in a service that handles several requests at once, as one batch. A user sends a photo and gets "shirt". They send the same photo again a minute later and get "coat". Nobody touched the weights.

The cause is a missing line, `model.eval()`. To see how that can change an answer, take one feature inside the network. The layer after it does not see the raw value. It sees the value *compared with the other images in the batch*: subtract the batch mean, then divide by the batch spread.

Our image has the value 3 for this feature.

- In a batch with an image that has the value 1, the mean is 2 and the spread is 1. Our image becomes $(3 - 2)/1 = +1$.
- In a batch with an image that has the value 5, the mean is 4 and the spread is 1. Our image becomes $(3 - 4)/1 = -1$.

The same image gives $+1$ or $-1$, depending on who came with it.

During training, this is what BatchNorm is meant to do. When you use the model, it is a bug.

## 2. BatchNorm

### The formula

Take a batch of $B$ rows and look at one feature, which is one column $x_1, \dots, x_B$.

$$
\mu = \frac{1}{B}\sum_i x_i \qquad v = \frac{1}{B}\sum_i (x_i - \mu)^2 \qquad
y_i = \gamma\,\frac{x_i - \mu}{\sqrt{v + \epsilon}} + \beta
$$

Each column gets its own $\mu$ and $v$. The $\epsilon$ is a tiny number (0.00001 in PyTorch) that avoids a division by zero.

The two learned numbers $\gamma$ (scale) and $\beta$ (shift) start at 1 and 0. Why undo the work we just did? Because mean 0 and spread 1 may be the wrong choice for the next layer. With mean 0, a ReLU removes about half of the values, always. With $\beta$ the network can move that point. What we gained is *control*: the size now depends on two numbers that training can adjust directly, not on the product of all the weights before them.

### By hand

A batch of two rows and two features: $(1, 10)$ and $(3, 20)$.

- Column 1: mean 2, variance $((-1)^2 + 1^2)/2 = 1$. The values become $-1$ and $1$.
- Column 2: mean 15, variance $((-5)^2 + 5^2)/2 = 25$, spread 5. The values become $-1$ and $1$.

The result is $(-1, -1)$ and $(1, 1)$. The second column was much larger than the first, and that difference has gone.

### The bias before it does nothing

A linear layer computes $z = Wx + b$. BatchNorm then subtracts the mean of $z$, and that mean contains the same $b$. So $b$ cancels, and $\beta$ does its job. That is why you often see `nn.Linear(..., bias=False)` or `nn.Conv2d(..., bias=False)` in front of a BatchNorm.

### The size of the weights stops mattering

Something similar holds for the weights. Double all the weights of the layer and $z$ doubles, its mean doubles and its spread doubles. The output of BatchNorm stays the same (if we ignore $\epsilon$). Write this as $f(aw) = f(w)$ for any $a > 0$. Take the slope with respect to $w$ on both sides. By the chain rule:

$$
a\,\nabla f(aw) = \nabla f(w) \quad\Rightarrow\quad \nabla f(aw) = \frac{1}{a}\,\nabla f(w)
$$

Weights that are twice as large get a gradient that is half as large. The step is half as long and the weights are twice as long, so the *relative* change is a quarter. In other words, with plain gradient descent the effective learning rate is $\eta / \|w\|^2$.

This has two consequences:

- **A brake.** If a step that is too long makes the weights grow, the next relative steps get smaller. This is one reason why networks with BatchNorm accept higher learning rates.
- **Weight decay changes its meaning.** Shrinking these weights does not make the function simpler, because the size has no effect on the output. It raises the effective learning rate instead. What weight decay does in a network without BatchNorm is in [lesson 5.7](../beginner/07-overfitting.md).

## 3. Two modes

In training, the batch supplies $\mu$ and $v$. In use, there may be one image and no batch. And as section 1 showed, an answer should not depend on the other images.

So BatchNorm keeps a **running average** of the means and variances that it saw in training, and uses those later. After each training batch:

$$
\text{running} \leftarrow 0.9 \times \text{running} + 0.1 \times \text{new}
$$

The 0.1 is called `momentum` in PyTorch. It has nothing to do with the momentum of an optimiser.

**By hand.** The running mean starts at 0 and the running variance at 1. Feed in the batch of section 2 once.

- Running means: $0.1 \times 2 = 0.2$ and $0.1 \times 15 = 1.5$.
- Running variances: PyTorch uses the version that divides by $B - 1$ here, so the new values are $2/1 = 2$ and $50/1 = 50$. That gives $0.9 + 0.2 = 1.1$ and $0.9 + 5 = 5.9$.

Now switch to evaluation mode and send in the first row, $(1, 10)$:

$$
\frac{1 - 0.2}{\sqrt{1.1}} = 0.763 \qquad \frac{10 - 1.5}{\sqrt{5.9}} = 3.499
$$

In training mode the same row gave $(-1, -1)$. The gap is this large because one batch is not enough to fill the averages. After $k$ batches the starting values still have a weight of $0.9^k$: 0.35 after 10 batches, and 0.005 after 50. If you evaluate a model after a handful of steps, a terrible score may come from the averages and not from the weights.

| | `model.train()` | `model.eval()` |
|---|---|---|
| Mean and variance come from | this batch | the running averages |
| Running averages | are updated | do not move |
| An answer depends on other images | yes | no |

`eval()` does not stop gradients, and `torch.no_grad()` does not switch the mode. You need both when you test: the first for correct answers, the second for memory and speed.

The running averages are not trained by the optimiser, so they are not parameters. PyTorch calls them **buffers**. They are part of the model all the same, and `state_dict()` includes them. If you copy only `model.parameters()` from one model to another, the averages stay behind, and nothing warns you.

## 4. What the batch size does

The batch mean is an estimate from $B$ values. Its error shrinks with the square root of $B$ (lesson 2.12, Samples and the central limit theorem). For a feature with spread 1:

| Batch size | Typical error of the mean, $1/\sqrt{B}$ |
|---|---|
| 128 | 0.09 |
| 16 | 0.25 |
| 2 | 0.71 |

With 128 images this noise is small. It may even help, because each image is seen with slightly different values each time.

With two images it is something else. Take any two values $a > b$. The mean is $(a + b)/2$ and the spread is $(a - b)/2$. So

$$
\frac{a - \mu}{\sqrt{v}} = \frac{(a - b)/2}{(a - b)/2} = +1 \quad\text{and for } b: \; -1
$$

**The answer is always $+1$ and $-1$.** Values of 3 and 1 give the same result as 3 and 2.9. Everything except "which one is larger" has been destroyed. Then in evaluation mode the running averages are used, and the network gets values that it never saw in training.

With one image, $a - \mu = 0$. All features become 0, whatever the image shows. PyTorch raises an error for this in training mode, if there is only one value per channel. A common way to meet it: the data set has 129 images, the batch size is 128, and the last batch holds one. Setting `drop_last=True` in the training loader solves that.

Two related traps:

- **Gradient accumulation does not help.** Four batches of 8 give the gradient of 32 images, but BatchNorm still computed its means from 8.
- **Several GPUs do not help by themselves.** Each one normalises its own part of the batch. `nn.SyncBatchNorm` shares the numbers between them, at a cost in time.

## 5. LayerNorm: turn the table

BatchNorm averages down a column. **LayerNorm** averages along a row: all features of *one* example. No other example is involved, so there is no batch to be too small, no running average, and no difference between the modes.

![Which numbers share one mean](../images/norm-axes.svg)

*Each square is one number. The green squares are averaged together to normalise the numbers in them.*

**By hand.** The same two rows, $(1, 10)$ and $(3, 20)$:

- Row 1: mean 5.5, variance $((-4.5)^2 + 4.5^2)/2 = 20.25$, spread 4.5. The row becomes $(-1, 1)$.
- Row 2: mean 11.5, spread 8.5. The row becomes $(-1, 1)$.

Look at that result. Two different inputs became *identical*. LayerNorm removes the mean and the size of every row, so two of its numbers are lost. With two features nothing else is left. With 100 or more, the pattern in the rest survives, and this is no problem in practice. But do not put a LayerNorm on a handful of raw input columns.

A longer row, $(1, 2, 3, 6)$: the mean is 3. The squared distances are 4, 1, 0 and 9, so the variance is $14/4 = 3.5$ and the spread is 1.871. The result is $(-1.069, -0.535, 0, 1.604)$.

## 6. RMSNorm: leave out the mean

**RMSNorm** keeps only the correction of the size. It divides by the root mean square and subtracts nothing:

$$
y = \gamma\,\frac{x}{\sqrt{\frac{1}{n}\sum_i x_i^2 + \epsilon}}
$$

For $(1, 2, 3, 6)$ the squares add up to 50, the mean square is 12.5, and its root is 3.536. The result is $(0.283, 0.566, 0.849, 1.697)$. The ratios between the numbers are unchanged: the last is still six times the first. And a zero stays a zero.

The [paper](https://arxiv.org/abs/1910.07467) proposes that the correction of the size is the part that matters, and that removing the mean can be skipped to save time. Many language models use it. You can see it as `LlamaRMSNorm` in the [Llama code of Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py) (checked 23 December 2026).

What do you give up? Add 100 to every number of the row: $(101, 102, 103, 106)$. LayerNorm gives the same answer as before, since the 100 disappears with the mean. RMSNorm divides by 103.0 and gives $(0.980, 0.990, 1.000, 1.029)$. The pattern has nearly gone under a large constant.

## 7. Images: which axes?

An image batch has the shape $(B, C, H, W)$: images, channels, height, width. Each layer averages over some axes and keeps the others apart.

| Layer | Averages over | Number of means |
|---|---|---|
| `BatchNorm2d(C)` | $B, H, W$ | $C$, one per channel |
| `LayerNorm([C, H, W])` | $C, H, W$ | $B$, one per image |
| `GroupNorm(G, C)` | $H$, $W$ and the channels of one group | $B \times G$ |

BatchNorm also averages over the pixels, because a channel should mean the same thing everywhere in the image. So a small batch of large images still gives many values per channel. They are not independent though, since pixels of one image are alike. That is why the batch size still matters.

**GroupNorm** splits the channels into groups and normalises each group within one image. With one group it treats the image as LayerNorm does. With as many groups as channels, each channel stands alone. It was [designed](https://arxiv.org/abs/1803.08494) for tasks such as detection, where large images leave room for only a few per batch.

**A trap.** `nn.LayerNorm(C)` normalises the **last** axis. For text of shape `(batch, tokens, features)` that is correct. For images the last axis is the *width*. Usually the sizes differ and PyTorch raises an error. But with 32 channels and images 32 wide, it runs without a word and normalises rows of pixels.

## 8. Build it

BatchNorm is the interesting one, because it has two modes and a memory:

```python
class BatchNorm(nn.Module):
    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.eps, self.momentum = eps, momentum
        self.weight = nn.Parameter(torch.ones(num_features))             # learned scale
        self.bias = nn.Parameter(torch.zeros(num_features))              # learned shift
        self.register_buffer("running_mean", torch.zeros(num_features))  # saved, not trained
        self.register_buffer("running_var", torch.ones(num_features))

    def forward(self, x):
        axes = (0,) if x.dim() == 2 else (0, 2, 3)
        shape = (1, -1) if x.dim() == 2 else (1, -1, 1, 1)
        if self.training:
            n = x.numel() // x.shape[1]                                  # values per mean
            if n < 2:
                raise ValueError("BatchNorm needs more than one value per channel in training mode")
            mean = x.mean(axes)
            var = x.var(axes, correction=0)
            with torch.no_grad():
                self.running_mean.lerp_(mean, self.momentum)
                self.running_var.lerp_(var * n / (n - 1), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        x = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
        return x * self.weight.view(shape) + self.bias.view(shape)
```

Four details:

- `self.training` is the switch that `train()` and `eval()` set, in every layer of the model at once.
- `lerp_(new, 0.1)` moves a tensor 10% of the way to `new`, in place. That is the running average.
- The running averages are updated under `no_grad`. The mean and variance used in the formula are **not**. Every image influenced them, so the gradient must flow through them too.
- `correction=0` divides by $n$, and the factor $n/(n-1)$ gives the other version for the running variance. The [PyTorch page](https://docs.pytorch.org/docs/2.16/generated/torch.nn.BatchNorm1d.html) describes both.

The other two layers fit in a few lines, because they have no memory:

```python
def forward(self, x):                                                    # RMSNorm
    return x / torch.sqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight
```

`check` tests the hand sums. Then it compares our layers with PyTorch's: outputs and gradients for three training steps, and outputs in evaluation mode. Testing only one mode would miss half of the bugs in this layer.

## 9. Where to put it, and why it works

In a plain network the usual order is linear, normalisation, ReLU. Do not normalise the final logits: their size expresses how certain the model is.

In transformers there are two orders. *Post-norm* normalises after each block's output has been added to its input. *Pre-norm* normalises the input of each block, and leaves the direct path untouched. [Xiong and others](https://arxiv.org/abs/2002.04745) show that pre-norm gives better behaved gradients at the start and depends less on warm-up. Course 6 builds these blocks.

**Why does BatchNorm help?** The [original paper](https://arxiv.org/abs/1502.03167) said that each layer suffers when the distribution of its inputs keeps moving, and that BatchNorm stops this movement. Later, [Santurkar and others](https://arxiv.org/abs/1805.11604) argued from experiments that this has little to do with it, and that BatchNorm makes the loss surface smoother. The brake of section 2 is another part of the story. That it often helps is well supported. Why it helps is still debated.

| Situation | First choice | Reason |
|---|---|---|
| CNN, 32 or more images per GPU | BatchNorm | the common choice, well tested |
| Large images, few per batch | GroupNorm | does not use the batch |
| Text, sequences, transformers | LayerNorm or RMSNorm | lengths differ, and rows stay independent |
| Fine-tuning a pretrained model | whatever it came with | its weights were trained with that layer |

## 10. The experiment

**Setup.** Batch sizes 2, 16 and 128. A network with four hidden layers of 128 units on 10,000 Fashion-MNIST images, for three passes. Four versions: no normalisation, BatchNorm, LayerNorm and RMSNorm. Loaders and training loop come from [lesson 5.6](../beginner/06-training-loop.md).

**A fair test:**

- Each of the 12 combinations gets the same four learning rates and keeps the one with the lowest validation loss.
- The final runs use five new seeds. The test images are used only there.
- **Compare layers within one batch size.** Three passes at batch size 2 give 15,000 updates, and at 128 only 237. So a difference *between* batch sizes mixes two causes, the number of updates and the normalisation.

The script also scores each BatchNorm network a second time without `eval()`, with test batches of the same size as in training.

> Run it yourself: `python code/norms_lab.py`

**How to read the results.**

- *BatchNorm at 128 against LayerNorm at 128.* If the five scores overlap, this test does not separate them.
- *BatchNorm at 2.* Section 4 predicts trouble. Look at how far it falls behind LayerNorm at the same batch size, compared with the distance at 128.
- *With and without `eval()`.* At batch size 2, the version without it still sees the $+1$ and $-1$ values it was trained on, so it might even score *higher*. Its answers would still depend on the neighbour in the batch. It would show that the running averages are a poor stand-in for what the network saw in training.
- *No normalisation.* Four layers are not deep. If this version is as good as the others, that is a fair result.

## 11. Where it breaks

**A frozen backbone that moves.** You take a pretrained network, set `requires_grad = False` everywhere, and train a new head. The weights stay fixed. But the running averages are not updated by gradients. They are updated by every forward pass in training mode. So `model.train()` slowly replaces the averages of the original data with those of yours, and the "frozen" part changes. The remedy is evaluation mode for exactly these layers:

```python
def freeze_batchnorm(model):
    for module in model.modules():
        if isinstance(module, (BatchNorm, nn.modules.batchnorm._BatchNorm)):
            module.eval()
            module.requires_grad_(False)
```

Call it after **every** `model.train()`, because that call switches all layers back.

**Data that has changed.** The running averages describe the training images. If the live images are darker, evaluation mode still subtracts the old mean. LayerNorm uses the image itself, so it depends less on this.

**Batches that are not mixed.** If the training loader does not shuffle, a batch may hold one class only. BatchNorm then subtracts what the images have in common, which is exactly what tells you the class. Always shuffle the training data.

**A test score that is too good.** With the model in training mode and test images sorted by class, the other images in the batch give hints about the answer. A quick check: score the test set with batch size 1 and with 100. In evaluation mode the two must agree, apart from rounding.

## Exercises

**1. By hand.** Normalise the batch $(2, 0)$, $(4, 0)$, $(6, 6)$ with BatchNorm, without $\gamma$, $\beta$ and $\epsilon$. (Answer: column 1 has mean 4 and variance $8/3$, spread 1.633, giving $-1.225, 0, 1.225$. Column 2 has mean 2 and variance $(4 + 4 + 16)/3 = 8$, spread 2.828, giving $-0.707, -0.707, 1.414$.)

**2. Count the means.** A batch of 8 images with 64 channels of 16 by 16 pixels. How many values go into one mean for `BatchNorm2d(64)`, `LayerNorm([64, 16, 16])` and `GroupNorm(8, 64)`? (Answer: $8 \times 256 = 2{,}048$. $64 \times 256 = 16{,}384$. Each group has 8 channels, so $8 \times 256 = 2{,}048$.)

**3. Slopes that cancel.** Explain why the gradient that comes out of a LayerNorm, for one row, always adds up to zero. (Answer: adding the same constant to all inputs of the row does not change the output, so it does not change the loss. The change of the loss for such a step is the sum of the slopes, so the sum is zero.)

**4. Write a test.** Write a test that fails when a model depends on the other images in its batch. (Answer: run an image alone and inside a batch, and compare the two outputs with a small tolerance. Do it in the mode the service uses.)

**5. Harder.** Add GroupNorm to `norms_lab.py` for inputs of shape `(B, C, H, W)`, and compare it with `nn.GroupNorm`, outputs and gradients. (Hint: reshape to `(B, G, C // G, H, W)` and average over the last three axes.)

## Check yourself

<details>
<summary>Which axes does BatchNorm average for images, and which one does it keep?</summary>

It averages over the images, the height and the width. It keeps the channels apart, so there is one mean per channel.
</details>

<details>
<summary>Your model scores well in training and badly right after you load it in a service. Which two things do you check first for BatchNorm?</summary>

That the service calls `eval()`, and that the running averages were saved and loaded with the weights.
</details>

<details>
<summary>Why does BatchNorm with a batch of two give only +1 and -1?</summary>

The mean lies in the middle and the spread is half of the distance. Every pair of different values lands on the same two points.
</details>

<details>
<summary>You set requires_grad to False for a whole network. Is it frozen?</summary>

Not if it contains BatchNorm layers in training mode. Their running averages still move with every forward pass.
</details>

## Summary

- All these layers subtract, divide, or both. They differ in *which numbers share one mean*.
- BatchNorm compares an image with its batch. So it needs a decent batch size, two modes and running averages.
- LayerNorm and RMSNorm use one example only, and behave the same in training and in use. RMSNorm skips the mean.
- With normalisation, the size of the weights before it does not change the output. It changes the effective learning rate.
- Freezing weights does not freeze BatchNorm.

**Next: [5.18 When Training Goes Wrong](18-broken-training.md).** You now know what a healthy network looks like inside. We use it to find out, in a fixed order of checks, why a sick one explodes, stalls or lies.

## Further reading

- Ioffe and Szegedy, [*Batch Normalization*](https://arxiv.org/abs/1502.03167) (2015), and Santurkar and others, [*How Does Batch Normalization Help Optimization?*](https://arxiv.org/abs/1805.11604) (2018). Read them together.
- Ba, Kiros and Hinton, [*Layer Normalization*](https://arxiv.org/abs/1607.06450) (2016).
- Zhang and Sennrich, [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467) (2019).
- Wu and He, [*Group Normalization*](https://arxiv.org/abs/1803.08494) (2018).
