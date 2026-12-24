# 5.19 Residual Connections

[Lesson 5.9](../beginner/09-small-cnn.md) ended with a reason to go deeper: more layers see more of the picture. So stack fifty layers. When people did this around 2015, the deeper network came out worse, and not for the reason everybody expected. The repair is one addition. It is now in nearly every deep network, including transformers and the networks that generate images.

By the end you will be able to:

- tell a network that cannot be trained well from one that overfits, using two curves
- derive what the addition does to the gradient, and say what it does not fix
- build plain and residual networks that differ in the addition and in nothing else
- read the code of a ResNet-18 and count its layers

**You need:** [lesson 5.16](16-signals-and-initialisation.md) on vanishing signals, [lesson 5.17](17-normalisation.md) on BatchNorm, and [lesson 5.9](../beginner/09-small-cnn.md). **Time:** about 2 hours, plus the training runs.

The code is in [`code/residual_lab.py`](../code/residual_lab.py). Other lessons import its `SmallResNet`.

## 1. The problem

He and others trained plain stacks of 3x3 convolutions on two datasets ([paper](https://arxiv.org/abs/1512.03385), 2015). "Plain" means that each layer feeds the next and nothing else. On CIFAR-10, small colour photos in ten classes, they compared 20 layers with 56. On ImageNet, large photos in 1,000 classes, they compared 18 with 34. These are their top-1 errors on ImageNet, from Table 2, checked on 2026-12-23:

| | 18 layers | 34 layers |
|---|---|---|
| Plain | 27.94% | 28.54% |
| Residual | 27.88% | 25.03% |

Look at the first row. The deeper plain network is worse.

The first guess is overfitting: a bigger model learned its training pictures by heart. In [lesson 5.7](../beginner/07-overfitting.md) you saw how that looks: training error goes down, validation error goes up. Here it was different. **The deeper plain network also had a higher training error**, on both datasets. A model that memorises does well on what it memorises. This one could not even do that.

### Why this is strange

Take the trained 20-layer network. Add 36 layers that each copy their input. The result has 56 layers and exactly the same error as before. So a 56-layer network with a training error at least as low **exists**. Training did not find it.

That separates two kinds of failure:

| | Training error | Validation error | The name |
|---|---|---|---|
| The model memorised | low | high | overfitting |
| The optimiser did not get there | **high** | high | an **optimisation** failure |

The cures are opposite. More data, dropout or weight decay help with the first. They make the second worse, because they make training harder still. Always look at the training error before you choose a cure.

## 2. The idea: learn the change

In a plain network, a block of two layers has to produce its whole output from nothing. Call the output it should produce $H(x)$.

If the best thing this block can do is "leave $x$ alone", it must learn to copy. For a 3x3 convolution with 64 channels in and out, a copy means: in every filter, the centre weight for its own channel is 1, and everything else is 0. That is 64 ones and

$$
64 \times 64 \times 9 - 64 = 36{,}800
$$

zeros, all to be found by gradient descent from a random start. And this must happen in both layers.

A **residual block** adds the input to its output:

$$
\text{output} = F(x) + x
$$

$F$ is the same two layers as before. The path that carries $x$ around them is the **shortcut**, or skip connection. Now the layers only have to learn the difference, $F(x) = H(x) - x$, which is the **residual**. To leave $x$ alone, $F$ must be 0, and weights near zero do that. Doing nothing is now the easy case.

![A plain block and a residual block side by side](../images/residual-block.svg)

The block can still learn anything that the plain block could. We did not remove any option. We moved the starting point from "destroy the input" to "keep the input".

## 3. What the addition does to the gradient

Use single numbers first. A plain layer is $y = F(x)$ with slope $F'(x)$. In a stack, the chain rule multiplies the slopes. A residual layer is $y = x + F(x)$, so its slope is

$$
\frac{dy}{dx} = 1 + F'(x)
$$

**By hand, 20 layers.** Suppose every plain layer has a slope of 0.5. Then the first layer receives

$$
0.5^{20} = 0.000000954
$$

of the signal: about one millionth. Suppose every residual layer has $F' = 0.1$. Then

$$
(1 + 0.1)^{20} = 6.73
$$

The signal arrives. Even when $F'$ is almost 0, the 1 is still there.

### Where the 1 goes

Multiply out three residual layers with slopes $a, b, c$ in their $F$ parts:

$$
(1+a)(1+b)(1+c) = 1 + (a + b + c) + (ab + ac + bc) + abc
$$

With all three equal to 0.1 that is $1 + 0.3 + 0.03 + 0.001 = 1.331$.

Every term is a route through the network. For each block, the signal goes either through the layers or around them. Three blocks give $2^3 = 8$ routes. The plain network has only the last one, $abc$, and it is the smallest.

The term 1 goes around everything. It connects the loss directly to the first block. The terms with one letter pass through one block each. So the early layers get a useful signal from the first step, whatever the later layers are doing. [Veit and others (2016)](https://arxiv.org/abs/1605.06431) followed this view and reported that in a residual network of 110 layers, most of the gradient comes from routes only 10 to 34 layers deep.

With vectors, the slope becomes a matrix and the 1 becomes the identity matrix $I$: the block's Jacobian is $I + J_F$. The argument is the same.

### What it does not fix

**Growth.** Look at the 6.73 again. It is not 1. With $F' = 0.5$ it would be $1.5^{20}$, which is about 3,325. An addition stops signals from vanishing. It does not stop them from exploding.

The forward direction has the same problem. Suppose $F(x)$ has about the same variance as $x$ and is not related to it. Then each addition doubles the variance: after 10 blocks it is $2^{10} = 1{,}024$ times as large. With BatchNorm at the end of $F$, its variance starts near 1 in every block. Then each block adds about 1, and after 10 blocks we are near 11, not 1,024. This is a rough sum, since it leaves out the ReLU after the addition. It shows why the shortcut and normalisation go together.

**A slope of zero.** If $F' = -1$, then $1 + F' = 0$. Nothing forbids it. It is just unlikely to happen in all directions at once.

## 4. What the paper says about the cause

You will often read: "Deep plain networks fail because the gradient vanishes. Shortcuts fix the gradient." The sum above makes this sound proven. The authors say something else.

Their plain networks used BatchNorm, which keeps the signals at a healthy size. They checked the gradients in the backward pass and found them healthy too. They write that the difficulty is "unlikely to be caused by vanishing gradients". Their guess is that deep plain networks improve extremely slowly, and they leave the reason open.

So keep three statements apart:

1. **Without normalisation**, a deep plain network does suffer from vanishing or exploding signals, and shortcuts help against the first. That is [lesson 5.16](16-signals-and-initialisation.md).
2. **With normalisation**, the gradient did not vanish in their tests, and deep plain networks still trained badly.
3. **Why** is not settled. A gradient can have a good size and still point in a direction that is of little use, because so many layers change at once. [Li and others (2017)](https://arxiv.org/abs/1712.09913) drew the loss around trained networks. At 56 layers it is far rougher without shortcuts. At 20 layers there is little difference.

This is a good habit in general. A neat piece of algebra can be correct and still not be the explanation for what you see. The lab prints the gradient sizes, so that you can check the popular story for yourself.

## 5. When the sizes differ

$F(x) + x$ needs two tensors of the same shape. But a CNN halves its maps and adds channels from time to time. In such a block, $x$ is `(B, 16, 28, 28)` and $F(x)$ is `(B, 32, 14, 14)`. The shortcut has to change too. There are two common ways:

- **Without weights.** Take every second pixel in both directions, and fill the missing channels with zeros. The paper calls this option A and uses it for its CIFAR-10 networks.
- **With a 1x1 convolution** of stride 2, followed by BatchNorm. This is option B. It is what `torchvision` does in its ResNets.

Option B is the usual choice in practice. We use option A, for one reason: it has no weights. A plain and a residual network then have **exactly** the same parameters, and any difference in our lab comes from the addition alone.

Whichever you choose, keep the other shortcuts free of anything else. A [follow-up paper (2016)](https://arxiv.org/abs/1603.05027) tried scaling, gates and 1x1 convolutions on all the shortcuts, and each gave a worse result. If every block multiplies the shortcut by 0.5, ten blocks leave $0.5^{10} \approx 0.001$, and the direct route is gone.

### The order inside a block

The original block does: convolution, norm, ReLU, convolution, norm, **add**, ReLU. The last ReLU sits on the main path, so in every block it cuts the sum at zero.

The same follow-up paper moves norm and ReLU in front of each convolution: norm, ReLU, convolution, norm, ReLU, convolution, **add**. Now nothing at all sits on the main path. This is called **pre-activation**. For a network of 1,001 layers on CIFAR-10, it reports an error of 4.92% against 7.61% with the original order. At 110 layers the difference is small: 6.37% against 6.61%. So the order matters most when the network is very deep. Modern transformers mostly use the same idea and put the norm first. Course 6 returns to it.

## 6. Build it

```python
class Block(nn.Module):
    """Two 3x3 convolutions. With residual=True the input is added to the result."""

    def __init__(self, c_in, c_out, stride, residual):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(c_out)
        self.stride, self.extra, self.residual = stride, c_out - c_in, residual

    def shortcut(self, x):
        """Match the new size without weights: skip pixels, add channels of zeros."""
        x = x[:, :, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, 0, self.extra))

    def forward(self, x):
        out = F.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        if self.residual:
            skip = self.shortcut(x)
            assert skip.shape == out.shape, (skip.shape, out.shape)
            out = out + skip
        return F.relu(out)
```

Three details:

- `F.pad` counts axes from the last one backwards. The first two numbers are for the width, the next two for the height, and the last two for the channels: none in front, `extra` behind.
- **The `assert` is not decoration.** PyTorch stretches an axis of size 1 to fit, as you saw in [lesson 5.5](../beginner/05-tensors-and-shapes.md). Add a grey input `(B, 1, 28, 28)` to maps of shape `(B, 64, 28, 28)` and you get no error: the picture is added to all 64 channels. The network trains, and it is not the network you meant.
- The ReLU comes after the addition. Put it before, at the end of $F$, and the residual can never be negative. Each block could then only add to the signal and never correct it downwards.

`SmallResNet` puts these blocks in a row. A first convolution makes `width` channels. Then come three stages. Stages 2 and 3 start with stride 2 and double the channels. At the end there is global average pooling and one linear layer. With `blocks=(2, 2, 2)` the depth is

$$
1 + 2 \times (2 + 2 + 2) + 1 = 14
$$

layers with weights: the first convolution, two in each block, and the linear layer. In general it is $2 \times (\text{number of blocks}) + 2$.

## 7. Read a real one: ResNet-18

`torchvision.models.resnet18` has the same parts at a larger size. Reading its [source](https://github.com/pytorch/vision/blob/main/torchvision/models/resnet.py) is a good exercise, because you now know every line:

| Part | What it does | Layers with weights |
|---|---|---|
| `conv1`, `maxpool` | 7x7 convolution with stride 2, then a pool with stride 2: a 224 photo becomes 56 | 1 |
| `layer1` to `layer4` | 2 blocks each, with 64, 128, 256 and 512 channels | $4 \times 2 \times 2 = 16$ |
| `avgpool`, `fc` | global average, then 1,000 classes | 1 |

That gives 18. The 1x1 convolutions on the shortcuts are left out of the count by custom. ResNet-34 has the same blocks in numbers 3, 4, 6, 3: $1 + 2 \times 16 + 1 = 34$.

The model has 11,689,512 parameters ([model page](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html), checked 2026-12-23). Its head has $512 \times 1{,}000 + 1{,}000 = 513{,}000$ of them. Compare this with VGG-16 in [lesson 5.9](../beginner/09-small-cnn.md), where one layer of the head held 74%.

**ResNet-50 and deeper** use a different block, the **bottleneck**. A 1x1 convolution goes from 256 channels to 64, a 3x3 works there, and another 1x1 goes back to 256:

$$
256 \times 64 + 64 \times 64 \times 9 + 64 \times 256 = 16{,}384 + 36{,}864 + 16{,}384 = 69{,}632
$$

weights. Two 3x3 convolutions at 256 channels would need $2 \times 256 \times 256 \times 9 = 1{,}179{,}648$, about 17 times more. The expensive layer works on few channels, and the shortcut carries many.

**Which to use?** In your own work you will rarely train one from scratch. You will load weights that were trained on many photos, as in [lesson 5.10](../beginner/10-transfer-learning.md). ResNet-18 is a good first choice when you want something quick that everyone understands.

### ConvNeXt: a block that learned from transformers

Vision transformers ([lesson 5.25](25-vision-transformers.md)) overtook networks like ResNet-50. Is a transformer better because of attention, or because of everything around it?

The authors of [ConvNeXt (2022)](https://arxiv.org/abs/2201.03545) tested this (paper read on 25 December 2026). They first trained a plain ResNet-50 with a modern recipe. Its ImageNet accuracy rose from 76.1% to 78.8% with no change to the network at all. Then they changed one thing at a time. Three changes concern the block:

1. **The wide part goes in the middle:** 96 channels, then 384, then 96, as in the small network (MLP) inside a transformer.
2. **The spatial convolution moves to the front and grows to 7x7.** It is **depthwise**: each channel has its own kernel and sees no other channel.
3. **One norm and one activation per block**, not three of each: LayerNorm, and GELU, a smooth relative of ReLU.

*By hand*, without biases and norms. A normal 7x7 convolution on 96 channels has $96 \times 96 \times 49 = 451{,}584$ weights. The depthwise one has $96 \times 49 = 4{,}704$. The two 1x1 layers have $2 \times 96 \times 384 = 73{,}728$. Together the block has 78,432, close to the 69,632 of the bottleneck.

![A ResNet bottleneck block, narrow in the middle, beside a ConvNeXt block, wide in the middle](../images/bottleneck-and-convnext.svg)

Compare the widths: one block squeezes in the middle, the other one opens up. The thick line is the shortcut, and it is still there.

Looking around (7x7) and thinking (1x1) are now two separate steps, as attention and MLP are in a transformer. The final network reached 82.0%, against 81.3% for Swin-T, a transformer of about the same cost. So much of the gain came from what stands around attention.

**When to use it:** a pretrained ConvNeXt is a good body for a detector, or for a small device without fast attention.

## 8. Lab: depth with and without the addition

> Run it yourself: `python code/residual_lab.py` (add `--quick` for a short test that only shows that everything works)

**The question.** Does a deeper plain network reach a worse training loss, and does the addition repair it?

**What is compared.** Six networks: 8, 20 and 44 layers, each plain and residual, all with `width=16`. The plain and the residual network of one depth have the same number of parameters and the same layers. `residual=False` removes the additions and nothing else.

**The data.** 10,000 training images from Fashion-MNIST, the same for all, with the usual validation and test images.

**How the test stays honest:**

- Every network gets the same two learning rates, the same number of epochs, and the same schedule: warm-up for one epoch, then a cosine decay.
- Here the rate is chosen on the **training loss** at the end, not on validation loss. The question is how well each network can be trained, so each gets the rate that trains it best. The seed used for choosing is not reported, and the test set chooses nothing.
- Three new seeds are reported one by one.

**The scores, in this order:** the training loss of the last epoch, then the lowest validation loss, then the test accuracy with a paired 95% bootstrap range over the images for residual minus plain. Start with the training loss, because that is where the claim is.

**How to read it:**

| What you see | What it means |
|---|---|
| Plain-44 has a higher training loss than plain-20, and residual-44 does not have it over residual-20 | the effect from the paper, in small |
| Plain gets better with depth all the way | 44 layers are not deep enough on these small pictures, or the training was long enough to catch up. The paper's result does not say at which depth trouble starts |
| Residual-44 has the lowest training loss but a worse validation loss than residual-20 | overfitting. The addition did its work, and now you have the other problem. Use [lesson 5.7](../beginner/07-overfitting.md) |
| The seeds of one network differ as much as plain and residual do | you cannot tell yet. Run more seeds |

**One thing that depth changes besides difficulty.** The 8-layer network has a receptive field of 25 pixels, and the pictures are 28 wide. The 20-layer one has 81. So "deeper is better" from 8 to 20 may be about seeing more, not about having more layers. The comparison between plain and residual at the **same** depth is free of this.

**The gradient check.** For each run, the script prints the gradient size in the first and last block before training starts. If plain-44 has a first-block gradient many thousand times smaller than its last-block one, the vanishing story fits. If the first is as large or larger, and the network still trains worse, vanishing is not the cause. A much larger one means that the signal grows on its way back, which is a different problem. This looks only at one batch before the first step, so it is a hint and not a proof.

## 9. Where it breaks

**Shapes that fit by accident.** The addition accepts `(B, 64, 1, 1)` and `(B, 64, 14, 14)` too. Compare the shapes before you add, always.

**Too deep for the data.** Shortcuts let you train more layers. They do not say that you need them. In the same paper, a network of 1,202 layers on CIFAR-10 had a test error of 7.93%, worse than the 6.43% of the one with 110 layers. The training errors were similar. The authors blame overfitting on a small dataset.

**An active shortcut that hides dead layers.** If the $F$ part of a block learns nothing, the network still works, because $x$ passes by. A bug inside $F$, such as a layer that was never registered with the optimiser, will not crash and may only cost a little accuracy. Print the gradient size of each block now and then.

**The start of training.** In a very deep residual network, the additions can make the first steps unstable. For 110 layers, the authors first trained with a lower rate and raised it after about 400 steps. Another common remedy is to start the last norm of each block with a scale of 0, so that every block begins as a pure copy. `torchvision` offers it as `zero_init_residual=True`. Never do this in a plain network. There, a scale of 0 makes the output 0.

## Exercises

**1. By hand.** A stack of 10 layers has slopes of 0.8 in a plain network. In the residual version, $F' = -0.2$ in every layer. What reaches the first layer in each? (Answer: $0.8^{10} = 0.107$ in both, because $1 - 0.2$ is also 0.8. The addition helps because slopes lie near 1 when $F$ is small.)

**2. Name the failure.** Three networks have (training error, validation error) of A (2%, 14%), B (13%, 15%) and C (6%, 8%). You want to improve A and B. What do you try first for each? (Answer: A overfits: more data or stronger regularisation. B is not even trained well: check the learning rate, normalisation and shortcuts. Dropout would make B worse.)

**3. Count.** How many layers with weights has `SmallResNet(blocks=(3, 4, 6))`, and how many blocks change the shape? (Answer: $2 \times 13 + 2 = 28$. Two, the first of stage 2 and the first of stage 3.)

**4. Field.** Use the calculator from lesson 5.9 on `SmallResNet` with `blocks=(2, 2, 2)`. (Answer: 53 pixels: 3 after the first convolution, 11 after stage 1, 25 after stage 2, 53 after stage 3.)

**5. Code.** Write a pre-activation block and swap it in. Remember that the end of the network now needs a norm and a ReLU before the average, because the last block no longer has them. Compare at 44 layers with three seeds.

**6. Remove a block.** Train residual-20. Then, without more training, replace one block that keeps its shape by a plain copy and measure the validation accuracy. Do it for each such block in turn. Do the same with plain-20. Which network do you expect to suffer more, and why? (Hint: count the routes in section 3 that survive.)

## Check yourself

<details>
<summary>A deeper network has higher validation error. What do you look at next?</summary>

Its training error. If that is higher too, the network was not trained well. If it is lower, the network overfits.
</details>

<details>
<summary>Why is it easier for a residual block to do nothing?</summary>

It only needs F(x) = 0, and weights near zero give that. A plain block has to learn an exact copy: ones in the right places and zeros everywhere else.
</details>

<details>
<summary>Do residual connections prevent exploding gradients?</summary>

No. The slope of each block is 1 + F'(x), and a product of numbers above 1 grows. Normalisation, careful starting weights and clipping deal with growth.
</details>

<details>
<summary>Why does our plain network have the same number of parameters as the residual one?</summary>

The shortcut uses no weights: it skips pixels and pads channels with zeros. So the addition is the only difference between the two.
</details>

## Summary

- Deep plain networks can have a higher **training** error than shallow ones. That is a failure to optimise, not overfitting.
- A residual block computes $F(x) + x$. Doing nothing becomes easy, and the slope becomes $1 + F'(x)$.
- The addition stops signals from vanishing. It does not stop them from growing, so it needs normalisation.
- The authors do not think that vanishing gradients explain their result. The reason is not settled.
- Check shapes before adding. Broadcasting can hide a wrong shortcut.

**Next: [5.20 Faster Training: 16-bit and Compile](20-faster-training.md).** The deep network trains. Now we make it train faster, and check that it still gives the same answers.

## Further reading

- He, Zhang, Ren and Sun, [*Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385) (2015). Sections 1, 3 and 4.2 are clear and short.
- He, Zhang, Ren and Sun, [*Identity Mappings in Deep Residual Networks*](https://arxiv.org/abs/1603.05027) (2016). Why the shortcut should stay clean.
- Veit, Wilber and Belongie, [*Residual Networks Behave Like Ensembles of Relatively Shallow Networks*](https://arxiv.org/abs/1605.06431) (2016). The view of many routes.
