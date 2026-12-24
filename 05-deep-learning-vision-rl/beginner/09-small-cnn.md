# 5.9 A Small CNN

A single 3x3 convolution answers small questions: is there an edge here, a dark spot, a corner? No answer to such a question tells you whether the picture shows a shoe or a bag. To recognise a whole object, a network must combine small answers into larger ones. This lesson stacks convolutions into a **convolutional neural network**, or CNN, and works out what each layer can see, what it costs, and what it throws away.

By the end you will be able to:

- predict the shape, the parameter count and the field of view of every layer before running anything
- explain what pooling does, and why it only helps a little against shifts
- say what global average pooling gives you and what it destroys
- compare a CNN with a fully connected network in a way that is fair

**You need:** convolutions from [lesson 5.8](08-convolution.md) and the training loop from [lesson 5.6](06-training-loop.md). **Time:** about 2 hours, plus the training runs.

The code is in [`code/cnn_lab.py`](../code/cnn_lab.py). Later lessons and projects import its `SmallCNN`.

## 1. The problem

Take a 28x28 picture of an ankle boot from Fashion-MNIST. Slide one 3x3 kernel over it. Each output number depends on 9 pixels out of 784. It can say "bright above dark". It cannot say "there is a heel at the back and a shaft on top", because no single window contains both.

Three ideas for a fix:

1. **Use a kernel as large as the picture.** Then we are back to a fully connected layer, with nothing shared between places.
2. **Stack 3x3 layers.** The second layer reads the first layer's answers, so it sees a little further. This works, but slowly: we will see that each layer adds only 2 pixels to the width of the view.
3. **Stack them, and shrink the maps on the way.** On a smaller map, the same 3x3 kernel covers more of the original picture.

Idea 3 is a CNN. The shrinking step is usually **pooling**.

## 2. Pooling

**Max pooling** with size 2 cuts a map into 2x2 blocks and keeps the largest number of each. **Average pooling** keeps the mean. By hand:

$$
\begin{pmatrix} 1 & 3 & 2 & 4 \\ 5 & 6 & 1 & 2 \\ 0 & 1 & 8 & 9 \\ 2 & 3 & 4 & 7 \end{pmatrix}
\ \xrightarrow{\text{max}}\
\begin{pmatrix} 6 & 4 \\ 3 & 9 \end{pmatrix}
\qquad
\xrightarrow{\text{average}}\
\begin{pmatrix} 3.75 & 2.25 \\ 1.5 & 7 \end{pmatrix}
$$

Three facts follow:

- **It has no weights.** There is nothing to learn. Each channel is pooled on its own.
- **Height and width halve**, so the next layer has a quarter of the positions to visit.
- **Max pooling keeps "was it there?" and drops "where exactly?"** In the top left block, the 6 could have been in any of the four cells.

In the backward pass, max pooling sends the whole slope to the winning cell and zero to the other three. Average pooling sends a quarter to each.

### Does pooling make the network ignore shifts?

You will often read that it does. Check it on one row, with pools of 2:

| Row | After max pooling |
|---|---|
| (5, 0, 0, 0) | (5, 0) |
| (0, 5, 0, 0), moved by 1 | (5, 0), the same |
| (0, 0, 5, 0), moved by 2 | (0, 5), moved by one cell |

So sometimes nothing changes, and sometimes the output jumps a whole cell. Now a feature that is two pixels wide:

| Row | After max pooling | Mean of the output |
|---|---|---|
| (0, 5, 5, 0) | (5, 5) | 5 |
| (0, 0, 5, 5), moved by 1 | (0, 5) | 2.5 |

The same feature, moved by one pixel, now has half the total. It is the stride problem of [lesson 5.8](08-convolution.md) again: pooling with size 2 also takes steps of 2. Pooling makes a network **less sensitive** to small shifts in some positions. It does not make it blind to them. [Zhang (2019)](https://arxiv.org/abs/1904.11486) studies this effect and blurs the map slightly before each reduction to lessen it. Our lab measures how much shifts hurt.

## 3. How far can one cell see?

The **receptive field** of a cell is the set of input pixels that can change it. We want its width after every layer.

Two numbers are enough, both starting at 1:

- the **field** $r$: the width in input pixels seen by one cell
- the **jump** $j$: how far apart, in input pixels, two neighbouring cells are

Take a layer with kernel $k$ and stride $s$. Its window covers $k$ cells of the layer below. The first already sees $r$ pixels, and each of the other $k - 1$ sits $j$ pixels further along. So

$$
r_{\text{new}} = r + (k - 1)\, j, \qquad j_{\text{new}} = j \times s
$$

Update $r$ first, with the old jump. Padding does not appear, because it changes where cells sit, not how far they see. Pooling counts as a layer like any other.

**A deeper example.** Two 3x3 convolutions and a pool, then the same again:

| Layer | $k$ | $s$ | Field | Jump after |
|---|---|---|---|---|
| conv | 3 | 1 | $1 + 2 \times 1 = 3$ | 1 |
| conv | 3 | 1 | $3 + 2 \times 1 = 5$ | 1 |
| pool | 2 | 2 | $5 + 1 \times 1 = 6$ | 2 |
| conv | 3 | 1 | $6 + 2 \times 2 = 10$ | 2 |
| conv | 3 | 1 | $10 + 2 \times 2 = 14$ | 2 |
| pool | 2 | 2 | $14 + 1 \times 2 = 16$ | 4 |

Before the first pool, a convolution adds 2 pixels. After it, the same convolution adds 4. After two pools it would add 8. That is why shrinking matters: without it, reaching across a 224-pixel photo with 3x3 kernels takes 112 layers.

**The model of this lesson** has only one convolution in each block, so its field is smaller: 3, 4, 8, then **10** pixels.

![One cell of the last map depends on ten input pixels along each axis](../images/receptive-field.svg)

**A warning about this number.** It is an outer limit. Pixels in the middle of the field count for more than those at its edge. You can see why with two layers of kernels that are all ones. The centre pixel reaches the output by three routes, its neighbours by two, and the outermost by one: weights 1, 2, 3, 2, 1. With more layers this becomes a bell shape. [Luo and others (2016)](https://arxiv.org/abs/1701.04128) found that the part that matters in practice covers only a fraction of the full field. So plan for a field clearly larger than the object.

## 4. The whole network

```python
class SmallCNN(nn.Module):
    """(B, C, H, W) -> (B, num_classes)."""

    def __init__(self, in_channels=1, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.head = nn.Linear(64, num_classes)

    def forward(self, x):
        maps = self.features(x)                         # (B, 64, H/4, W/4)
        return self.head(maps.mean(dim=(2, 3)))         # average each map, then vote
```

The ReLU between the convolutions is needed for the same reason as in [lesson 5.2](02-one-neuron.md). Two convolutions with nothing between them are equal to one larger convolution.

Follow one Fashion-MNIST picture through, and count the parameters (weights and biases) as you go:

| Step | Shape | Parameters |
|---|---|---|
| input | 1 x 28 x 28 | |
| conv, 32 filters | 32 x 28 x 28 | $32 \times 1 \times 9 + 32 = 320$ |
| pool | 32 x 14 x 14 | 0 |
| conv, 64 filters | 64 x 14 x 14 | $64 \times 32 \times 9 + 64 = 18{,}496$ |
| pool | 64 x 7 x 7 | 0 |
| average each map | 64 | 0 |
| linear | 10 | $64 \times 10 + 10 = 650$ |

The total is $320 + 18{,}496 + 650 = \mathbf{19{,}466}$.

![SmallCNN from left to right, from one picture to 64 small maps and 10 class scores](../images/small-cnn.svg)

The maps get smaller while their number grows, and nearly all weights sit in the second convolution.

The maps shrink while the number of channels grows. Almost every CNN has this pattern. As the network goes deeper, it keeps less about *where* and more about *what*. When both sides halve and the channels double, the numbers per picture halve, while a 3x3 convolution from one stage to the next costs about the same number of multiplications. The work is spread evenly.

## 5. The head: flatten or average?

After the last pool we have 64 maps of 7x7. A classifier needs one list of numbers per picture. There are two common ways.

**Flatten.** Write all $64 \times 7 \times 7 = 3{,}136$ numbers in one line and put fully connected layers on top. With a hidden layer of 128, that head has

$$
3{,}136 \times 128 + 128 + 128 \times 10 + 10 = 402{,}826
$$

parameters. With the convolutions, the model has $402{,}826 + 18{,}816 = 421{,}642$. More than 95% of them sit in the head. The convolutions, which do the seeing, are a small part.

**Global average pooling.** Take the mean of each map. That leaves 64 numbers and needs 650 parameters. [Lin and others (2013)](https://arxiv.org/abs/1312.4400) proposed it as less likely to overfit than fully connected layers. It has a second advantage: the result has 64 numbers for any picture size, so the same model accepts 28x28 and 64x64.

### What the average really does

Write $h_p$ for the 64 numbers at position $p$ of the last map, $W$ and $b$ for the linear layer, and $P$ for the number of positions, here 49. The model computes

$$
W \left( \frac{1}{P} \sum_p h_p \right) + b = \frac{1}{P} \sum_p \left( W h_p + b \right)
$$

The two sides are equal because a linear layer can be moved inside a mean. Read the right side: **every position makes its own class scores, and the network takes the average of 49 votes.**

And how far does each voter see? 10x10 pixels, from section 3. So `SmallCNN` never sees the whole boot. It asks 49 small windows "does this patch look like part of a boot?" and counts the votes. It cannot know that the heel was below the shaft and not above it.

For ten kinds of clothes, patches may be enough. If the parts are the same and only their arrangement differs, they are not. The cure is a larger field before the average, which means more layers. That is the plan of [lesson 5.19](../intermediate/19-residual-networks.md).

**What it destroys.** Take a map that is 1 in the top left cell and 0 elsewhere, and another that is 1 in the bottom right cell. Both have the mean $1/49$. After averaging they are the same number, and no later layer can tell them apart. For "is there a boot?" that is what we want. For "where is the boot?" it is fatal. Project 5 (lesson [5.33](../intermediate/33-project-agent-that-sees.md)) has an agent that must know where it stands, and it has to flatten for this reason.

## 6. From LeNet to VGG

Three older networks explain habits you will still see.

**LeNet-5 (1998)** read handwritten digits. Convolution, shrink, convolution, shrink, then fully connected layers: the same order as ours, with [about 60,000 parameters](https://en.wikipedia.org/wiki/LeNet). The template has hardly changed.

**[AlexNet](https://proceedings.neurips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html) (2012)** used the same template at a much larger scale: 1.3 million training images, 1,000 classes, 60 million parameters, trained on GPUs. What was new was mostly the scale, together with ReLU and stronger regularisation.

**VGG (2014)** asked what kernel size to use, and answered: 3x3 everywhere, just more of them. The reason is a sum you can do. Two stacked 3x3 layers see 5x5 pixels, the same as one 5x5 layer. At 64 channels in and out, without biases:

- one 5x5 layer: $64 \times 64 \times 25 = 102{,}400$ weights
- two 3x3 layers: $2 \times 64 \times 64 \times 9 = 73{,}728$ weights

The stack is 28% smaller, and it has an extra ReLU in the middle, so it can bend more. The price is one more set of maps to keep in memory during training.

VGG also shows the weakness of the flattened head. VGG-16 as shipped in `torchvision` has 138,357,544 parameters ([model page](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vgg16.html), checked 2026-12-23). Its last maps are 512 x 7 x 7, which is 25,088 numbers, and the next layer has 4,096 units:

$$
25{,}088 \times 4{,}096 + 4{,}096 = 102{,}764{,}544
$$

One layer out of sixteen holds 74% of the model. Before you try to make a model smaller, find out where its parameters are. It is often one place.

## 7. Two calculators

Sums like these are easy to get wrong, so let the computer check yours. The field calculator is the formula of section 3:

```python
def receptive_field(layers):
    """layers: (kernel, stride) pairs, first layer first. Returns (field, jump) after each."""
    field, jump, rows = 1, 1, []
    for kernel, stride in layers:
        field += (kernel - 1) * jump                    # reach grows by the old jump
        jump *= stride                                  # then neighbours move apart
        rows.append((field, jump))
    return rows
```

There is also a way to **measure** the field without any formula. Put a random picture through the network, pick one cell in the middle of the last map, and call `backward()` on it. Every input pixel with a slope other than zero can change that cell:

```python
    x = torch.rand(1, 1, size, size, requires_grad=True)
    maps = model(x)
    middle = maps.shape[-1] // 2
    maps[0, :, middle, middle].sum().backward()
    rows = x.grad[0, 0].abs().sum(dim=1).nonzero()
    return int(rows.max() - rows.min()) + 1
```

The two should agree. If the measured width is smaller, some ReLUs may have been off for that picture, so try another. If it is larger, your list of layers is wrong. This also works for models you did not write, where you have no list.

## 8. Lab: is the CNN better, and why?

> Run it yourself: `python code/cnn_lab.py` (add `--quick` for a short test that only shows that everything works)

"The CNN beats the fully connected network" is easy to show and easy to show unfairly. Decide first what is held equal.

**Three models:**

| Name | Parameters | Why it is here |
|---|---|---|
| `SmallCNN` | 19,466 | the model we care about |
| MLP with 24 hidden units | 19,090 | about the same number of parameters |
| MLP with 128 hidden units | 101,770 | so nobody can say the MLP was too small |

**Equal parameters are not equal work.** The CNN does 225,792 multiplications in the first convolution, 3,612,672 in the second and 640 in the head: 3,839,104 per picture. The small MLP does 19,056. That is about 200 times less. If the CNN wins, it wins for its size, not for its running time. Say so when you report it.

**Question 1: how does the gap change with the amount of data?** The models train on 1,000, 5,000 and 55,000 images. A convolution starts out "knowing" that patterns are local and can appear anywhere. The MLP has to learn it from examples. If that explanation is right, the CNN's lead should be largest with little data.

**Question 2: what happens when the test pictures move?** The trained models are tested on pictures shifted right by 0 to 4 pixels. No model saw shifted pictures in training.

**How the test stays honest:**

- All models get the same training images, and three learning rates each. The rate is chosen on validation loss, with a seed that is not reported.
- Three new seeds are then trained and reported one by one.
- The test images are used once per trained model, and choose nothing.
- For each test image we take the share of seeds that got it right, CNN minus MLP, and draw a 95% bootstrap range over the images. This is the paired comparison of [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). It covers luck in the choice of test images. The separate seeds show luck in the training.

**How to read it:**

- **First check `best epoch`.** If it is the last epoch for some model, that model was still improving. Raise the number of epochs for all of them. If the chosen rate is the smallest or largest of the three, widen the list for all.
- **The CNN leads everywhere, most with little data.** This fits the explanation. It does not prove it.
- **The lead does not shrink with more data.** Then built-in knowledge is not the whole story. The CNN may simply be a better family of functions for pictures, or the MLPs may be too small to use the data.
- **The wide MLP matches the CNN at 55,000 images.** Entirely possible, since Fashion-MNIST pictures are centred and all the same size. That removes much of what a convolution is good at. It would be a statement about this dataset, not about photos.
- **Everyone falls with shifts.** Expect some of this for the CNN too, for the reasons in section 2. The interesting number is how much more or less it falls than the MLPs.

**One confusion to know about.** Moving a picture right by 4 pixels also cuts 4 columns off its right side. So each fall mixes two causes: the shift, and the missing part. All models get the same cut pictures, so the comparison between them stays fair. Exercise 4 separates the causes.

## 9. Where it breaks

**Small things disappear.** An object 3 pixels wide on the input is less than one cell wide after two pools. Its signal is mixed with the background around it. If you look for small objects, shrink later, or keep the early, large maps and use them too. [Lesson 5.24](../intermediate/24-segmentation.md) does the second.

**Odd sizes.** Pooling a map of 7x7 with size 2 gives 3x3, and the last row and column are dropped without a word. If something important sits on that side of your pictures, it is gone. Pad the input to a size that divides evenly.

**A flattened head fixes the picture size.** The first linear layer expects exactly 3,136 numbers. Another picture size raises a shape error. Global average pooling accepts any size, but that is not the same as working on any size. If a boot is twice as large as in training, a 10x10 window sees half as much of it, and the votes change. The model runs, and it is quietly worse.

**Training without normalisation.** `SmallCNN` has none, which is fine at two layers. At twenty it would be hard to train ([lesson 5.17](../intermediate/17-normalisation.md)).

## Exercises

**1. Shapes.** A 3x64x64 picture goes into `SmallCNN(in_channels=3, num_classes=37)`. Give the shape after each pool and the number of parameters. (Answer: 32x32x32, then 64x16x16. Parameters: $896 + 18{,}496 + 2{,}405 = 21{,}797$.)

**2. Field.** Add a third block, conv then pool, to the end of `SmallCNN`. What is the field after the third pool? (Answer: 10, then $10 + 2 \times 4 = 18$, then $18 + 4 = 22$.)

**3. Which parts?** Two classes show the same two shapes, 14 pixels apart. In class A the circle is left of the square, in class B it is right of it. Can `SmallCNN` learn this? (Answer: not from the arrangement, because no 10x10 window contains both shapes and the average forgets where each vote came from. It could still cheat with a clue near the picture's border, since padding looks different there.)

**4. Two causes.** Pad all pictures with 4 zeros on each side, in training and testing, so that a shift of 4 cuts nothing off. Repeat question 2 of the lab. Which part of the fall was the missing columns? Note that the MLPs now have 1,296 inputs, so choose their hidden sizes again.

**5. Pool or stride.** Replace each max pool by giving the convolution before it a stride of 2. The parameter count stays the same. What happens to the field? Compare the two on validation data with three seeds. (Field: 3, then $3 + 2 \times 2 = 7$, against 10 with pooling.)

## Check yourself

<details>
<summary>Why does a 3x3 convolution after a pool see further than one before it?</summary>

Neighbouring cells are now 2 input pixels apart, not 1. Three cells side by side cover more of the picture. In the formula, the jump has doubled.
</details>

<details>
<summary>Your model is too large to ship. Where do you look first?</summary>

At the first linear layer after a flatten. It often holds most of the parameters. Global average pooling removes it. If instead the model is too slow, look at the early convolutions, which run on the largest maps.
</details>

<details>
<summary>Is a network with max pooling and global average pooling invariant to shifts?</summary>

Only roughly. A shift that is not a multiple of the total stride can change what the pools pick, and the borders behave differently. Test it.
</details>

<details>
<summary>When must you not use global average pooling?</summary>

When the answer depends on where something is: boxes, masks, reading a layout, or an agent looking at a map.
</details>

## Summary

- One 3x3 layer sees 3 pixels. Stacking and shrinking widen the view: $r_{\text{new}} = r + (k-1)j$, then $j_{\text{new}} = j \times s$.
- Pooling halves the maps and has no weights. It softens small shifts and does not remove their effect.
- `SmallCNN` has 19,466 parameters. A flattened head would make it 421,642.
- Global average pooling is a vote among small windows. It forgets where they were.
- Compare models with something held equal, and say what was not equal.

**Next: [5.10 Transfer Learning and Augmentation](10-transfer-learning.md).** `SmallCNN` had thousands of pictures of each class. You will rarely have that many, so we start from a network that has already seen a million photos. If you follow only the reinforcement learning path, go straight to lesson 5.12.

## Further reading

- Simonyan and Zisserman, [*Very Deep Convolutional Networks for Large-Scale Image Recognition*](https://arxiv.org/abs/1409.1556) (2014). The VGG paper. Section 2.3 has the argument for 3x3 kernels.
- Lin, Chen and Yan, [*Network In Network*](https://arxiv.org/abs/1312.4400) (2013). Global average pooling and 1x1 convolutions.
- Luo and others, [*Understanding the Effective Receptive Field in Deep Convolutional Neural Networks*](https://arxiv.org/abs/1701.04128) (2016).
- [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist). 60,000 training and 10,000 test images, MIT licence.
