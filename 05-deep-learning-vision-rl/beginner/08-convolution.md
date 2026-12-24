# 5.8 Convolution by Hand

In lesson [5.6](06-training-loop.md) you gave Fashion-MNIST pictures to a fully connected network by flattening each one into 784 numbers. That falls apart for photographs. This lesson shows why, then builds the operation that replaced it: the **convolution**, a small grid of weights that slides over the picture and does the same sum at every stop.

By the end you will be able to:

- fill in a convolution's output map on paper, with stride and padding
- work out the output size, the number of weights and the number of multiplications of any convolution layer
- write a multi-channel convolution with loops and check it against PyTorch
- prove that a shifted input gives a shifted output, and say when that stops being true

**You need:** NumPy arrays from lesson 1.11 (NumPy arrays and speed), tensor shapes from [lesson 5.5](05-tensors-and-shapes.md), and gradients from [lesson 5.3](03-gradient-engine.md). **Time:** about 2 hours with the lab.

The code is in [`code/convolution_lab.py`](../code/convolution_lab.py). It runs on a CPU and downloads nothing.

## 1. The problem

A common input size for photo classifiers is 224 pixels high, 224 wide, with three colours. That is

$$
224 \times 224 \times 3 = 150{,}528
$$

numbers. Connect them to a hidden layer of 1,000 units. Every unit has one weight per input, so the first layer alone needs

$$
150{,}528 \times 1{,}000 = 150{,}528{,}000
$$

weights. At 4 bytes each, that is about 602 MB for one layer.

Size is only the first problem. Two others are worse:

1. **Nothing is shared.** Suppose a unit learns to notice a vertical edge in the top left corner. Its weights are tied to those exact pixels. The same edge ten pixels to the right meets different weights, which know nothing about it. The network has to learn "vertical edge" again for every place, from examples at every place.
2. **Neighbours mean nothing.** Shuffle the pixels of every training picture in the same way. To us the pictures are now noise. A fully connected network does not care: rename its inputs and it is the same network. So it cannot be using the fact that pixel 5 sits next to pixel 6.

This layer ignores two facts about pictures. Small patterns, such as edges, are **local**: you can see them in a few neighbouring pixels. And they can appear **anywhere**. A convolution builds both facts into the layer.

## 2. How a picture is stored

A grey picture is a grid of brightness values, with shape `(H, W)`: height first, then width. If you are used to `(x, y)`, this is the other way round.

A colour picture has three such grids, for red, green and blue. Each is a **channel**. Most libraries load a photo with channels last, as `(224, 224, 3)`. PyTorch layers want channels first, `(3, 224, 224)`.

PyTorch adds the batch at the front, so a layer sees `(B, C, H, W)`. To go from the first layout to the second, move the axis: `x.permute(2, 0, 1)`. Do not use `reshape`. It gives the right shape and scrambles the picture without an error, as [lesson 5.5](05-tensors-and-shapes.md) showed.

One more trap. Files store brightness as whole numbers from 0 to 255 in the type `uint8`. In NumPy, taking 20 from 10 in that type wraps around to 246. Convert to floating point and divide by 255 first.

## 3. Slide, multiply, add

Take a 5x5 grey picture. It is dark on the left (0) and bright on the right (1), and all five rows are the same:

$$
(0,\ 0,\ 1,\ 1,\ 1)
$$

Take a 3x3 grid of weights, called a **kernel**, whose three rows are all

$$
(1,\ 0,\ -1)
$$

Lay the kernel on the top left corner of the picture. Multiply each weight by the pixel under it and add the nine products. That is one output number. Move the kernel one step right and repeat, then do the next row. The grid of sums is called a **feature map**.

![A 3x3 window on a 5x5 image filling one cell of a 3x3 map](../images/convolution-window.svg)

All rows are equal, so do one row and multiply by three:

- **Columns 1 to 3**, pixels (0, 0, 1): $0 \times 1 + 0 \times 0 + 1 \times (-1) = -1$. Three rows give **-3**.
- **Columns 2 to 4**, pixels (0, 1, 1): $0 + 0 - 1 = -1$. Three rows give **-3**.
- **Columns 3 to 5**, pixels (1, 1, 1): $1 + 0 - 1 = 0$. Three rows give **0**.

Moving down changes nothing. The full map is three rows of (-3, -3, 0).

The kernel asks "is the left side brighter than the right side here?" Where the picture is flat, the answer is 0. The minus sign says that the bright side is on the right. This kernel is an **edge detector**, and it is nine numbers.

Other kernels ask other questions:

| Kernel | What it does |
|---|---|
| all nine weights $1/9$ | averages the neighbourhood, so it blurs |
| 1 in the centre, 0 elsewhere | copies the picture |
| rows (1,1,1), (0,0,0), (-1,-1,-1) | finds horizontal edges |

In a neural network nobody picks these numbers. They start random, and training sets them.

**A note on the word.** In mathematics, a convolution flips the kernel before sliding it. Without the flip it is called cross-correlation, and that is what PyTorch's layer does. For learned weights it does not matter. It matters when you copy fixed numbers from another library.

## 4. Where the formula comes from

Sliding is not a trick. Start from a fully connected layer, ask for the two facts from section 1, and you arrive at it with no choice left.

In one dimension, the input $x$ has 5 numbers and the output $y$ has 3. A full layer is $y = Wx$ with 15 free weights.

**Ask for local.** Output $i$ may only look at inputs $i$, $i+1$, $i+2$. All other weights become 0, and 9 are left.

**Ask for the same question everywhere.** The three weights in each row must be the same three numbers $a, b, c$:

$$
W = \begin{pmatrix} a & b & c & 0 & 0 \\ 0 & a & b & c & 0 \\ 0 & 0 & a & b & c \end{pmatrix}
$$

Now 3 free weights are left. Multiply out the first row and you get $y_1 = a x_1 + b x_2 + c x_3$: the kernel laid on the first three inputs. So **a convolution is a fully connected layer with most weights fixed at zero and the rest forced to be equal**. The second part has a name, **weight sharing**.

So it can never represent something that a full layer could not. It wins only when the options it gives up were useless, which is the case when patterns are local and can appear anywhere.

### What the gradient does with a shared weight (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Training needs the slope of the loss for each weight. A shared weight is used at many places, so its slope is the **sum** over those places. It is the rule from [lesson 5.3](03-gradient-engine.md): a value used twice collects two contributions.

Take input $x = (1, 2, 3)$ and kernel $(a, b)$, so

$$
y_1 = 1a + 2b, \qquad y_2 = 2a + 3b
$$

Suppose the loss sends back slopes of 1 for $y_1$ and -1 for $y_2$. Then

$$
\frac{\partial L}{\partial a} = 1 \times 1 + (-1) \times 2 = -1, \qquad
\frac{\partial L}{\partial b} = 1 \times 2 + (-1) \times 3 = -1
$$

Every position in the picture teaches the same few weights. This is why shared weights can be learned from fewer pictures.

## 5. Stride and padding

### Padding: what to do at the edge

Our 5x5 picture gave a 3x3 map. A 3x3 kernel cannot be centred on an edge pixel, so each layer loses one pixel on every side. After ten such layers, a 28x28 picture is 8x8.

**Padding** adds a border before sliding, normally of zeros. For an odd kernel size $k$, padding $(k-1)/2$ keeps the size the same.

The zeros are not neutral. Pad our example and look at the last column of the map. The window now covers pixels (1, 1, 0), where the 0 is padding. A middle row gives $1 \times 1 + 0 \times 1 - 1 \times 0 = 1$, and three of them give **+3**. The kernel found the edge of the photo, not an edge in the photo.

### Stride: take bigger steps

The **stride** is how far the kernel moves each time. Stride 2 visits every second position, so the map has about half the height and half the width. It is a cheap way to shrink maps.

### The size formula

Along one axis, let $n$ be the input size, $k$ the kernel size, $p$ the padding on each side, and $s$ the stride. After padding there are $n + 2p$ cells. The first window starts at the first cell. The last one must start at least $k$ cells from the end, so it can move $n + 2p - k$ cells in all. It moves $s$ at a time, and an incomplete step does not count. Add 1 for the starting place:

$$
\text{size} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1
$$

The brackets $\lfloor\ \rfloor$ mean "round down".

**Example.** $n = 28$, $k = 3$, $p = 1$, $s = 2$. The fraction is $27/2 = 13.5$, which rounds down to 13, plus 1 gives **14**.

With $n = 27$ the size is 14 again. Two inputs give the same output size, so you cannot always work backwards. This returns when we grow maps again in [lesson 5.24](../intermediate/24-segmentation.md).

## 6. Many channels

Real layers have several channels in and several out. Two rules cover it:

1. **A filter has one kernel for each input channel.** Slide them together, and add their results into one number. The output of one filter is one map, however many channels came in.
2. **Each output channel has its own filter.**

So the weights of a layer have shape `(C_out, C_in, k, k)`, plus one bias for each output channel.

**By hand.** One position, two input channels, kernel size 2:

$$
\text{channel 1: } \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix} \text{ with kernel } \begin{pmatrix} 1 & 0 \\ 0 & 1 \end{pmatrix}
\qquad
\text{channel 2: } \begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix} \text{ with kernel } \begin{pmatrix} 0 & 2 \\ 1 & 0 \end{pmatrix}
$$

Channel 1 gives $1 + 1 = 2$. Channel 2 gives $2 + 1 = 3$. With a bias of -1, the output is $2 + 3 - 1 = 4$. One number, not two.

### Count the weights, then count the work

Take the photo from section 1 and 64 filters of size 3x3, padding 1, stride 1.

**Weights:** $64 \times 3 \times 3 \times 3 = 1{,}728$, plus 64 biases, is **1,792**. The picture's height and width are not in this sum at all. The same layer works on a photo of any size.

**Work:** every filter does its 27 multiplications at every one of the $224 \times 224 = 50{,}176$ positions:

$$
50{,}176 \times 64 \times 27 = 86{,}704{,}128
$$

multiplications for one photo. So a convolution is small to store, but not free to run. When somebody calls a CNN "light", ask which of the two they mean.

### Three variations you will meet

**1x1 convolution.** The kernel covers one pixel, so it sees no neighbours. It mixes channels: at each position it makes $C_{out}$ new numbers from the $C_{in}$ old ones. It is the usual way to change the number of channels.

**Depthwise separable convolution.** A normal convolution looks at neighbours and mixes channels in one step. You can split it. First give each channel its own single 3x3 kernel (`groups=C_in` in PyTorch), then mix with a 1x1 convolution. From 64 to 128 channels, without biases:

- normal: $128 \times 64 \times 9 = 73{,}728$ weights
- split: $64 \times 9 + 128 \times 64 = 576 + 8{,}192 = 8{,}768$ weights

That is about 8.4 times fewer, and the multiplications fall by the same factor. The price is that the split version cannot represent every normal one.

**Dilation.** Leave gaps between the kernel's weights. A 3x3 kernel with dilation 2 touches 9 pixels spread over a 5x5 area. In general it reaches over $d(k-1) + 1$ cells. Put that in place of $k$ in the size formula.

## 7. Shift the input, and the output shifts

This is called **translation equivariance**, and the proof is short. In one dimension, the convolution is

$$
y[i] = \sum_m w[m]\, x[i + m]
$$

Move the input right by $t$ places: $x'[i] = x[i - t]$. The new output is

$$
y'[i] = \sum_m w[m]\, x'[i + m] = \sum_m w[m]\, x[(i - t) + m] = y[i - t]
$$

The new map is the old map, moved by the same $t$. The proof used one fact: $w[m]$ does not depend on $i$. That is weight sharing.

Keep two words apart:

- **Equivariant:** the output moves along with the input. Convolution does this.
- **Invariant:** the output does not change at all. A classifier wants this in the end: a shoe is a shoe on the left or on the right. Convolution alone does not give it. [Lesson 5.9](09-small-cnn.md) adds the step that gets close.

### Two things break the proof

**Stride.** With stride 2 we keep only every second value of the map. Take a single bright dot in a row of seven, and a kernel that likes thin lines:

$$
x = (0,0,0,1,0,0,0), \qquad w = (-1, 2, -1)
$$

With stride 1 the map is (0, -1, 2, -1, 0). With stride 2 we keep positions 1, 3 and 5: **(0, 2, 0)**. The dot is found clearly.

Move the dot one place right. With stride 1 the map is (0, 0, -1, 2, -1), the old one moved, as promised. With stride 2 we keep **(0, -1, -1)**. The strong 2 fell between two steps.

The proof still holds when the shift is a multiple of the stride. For other shifts there is no output shift that matches.

**Edges.** The proof assumes that $x$ goes on forever. Near a border of a real picture, the window covers padding, and padding does not move when the content moves. So values near the border differ, and each further layer spreads the difference inwards.

## 8. Build it

One channel first. The two loops say where the window stands, and the last line is "multiply and add":

```python
def conv2d_single(image, kernel, stride=1, padding=0):
    """image (H, W), kernel (kh, kw). Slide, multiply, add."""
    image = np.pad(image, padding)                      # zeros on all four sides
    kh, kw = kernel.shape
    rows = output_size(image.shape[0], kh, stride)
    cols = output_size(image.shape[1], kw, stride)
    out = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            top, left = i * stride, j * stride
            patch = image[top:top + kh, left:left + kw]
            out[i, j] = (patch * kernel).sum()
    return out
```

`output_size` is the formula from section 5. The stride appears twice: in the number of windows, and in where each window starts. Forget the second, and the output has the right shape and the wrong content.

Now the channels. The code is the two rules from section 6:

```python
def conv2d(images, weight, bias=None, stride=1, padding=0):
    """images (C_in, H, W), weight (C_out, C_in, kh, kw) -> (C_out, H', W')."""
    maps = []
    for o, filt in enumerate(weight):                   # one filter makes one map
        total = sum(conv2d_single(channel, kernel, stride, padding)
                    for channel, kernel in zip(images, filt, strict=True))
        maps.append(total + (0.0 if bias is None else bias[o]))
    return np.stack(maps)
```

`strict=True` makes `zip` raise an error if the number of channels is wrong. Without it, extra channels would be dropped silently.

**Is it correct?** The script draws random shapes, strides, paddings and weights, and compares every result with `torch.nn.functional.conv2d`. The height and width differ, so swapped axes cannot hide. The numbers are 64-bit, so any gap larger than rounding error is a bug.

## 9. The version people use

```python
layer = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
maps = layer(images)          # images (B, 3, H, W), maps (B, 64, H, W)
```

- `padding="same"` keeps the size, but only works with stride 1.
- Set `bias=False` when a BatchNorm layer follows. BatchNorm subtracts the mean and adds its own bias, so the first bias has no effect ([lesson 5.17](../intermediate/17-normalisation.md)).

## 10. Lab: does the map really move?

**Is "shift, then filter" the same as "filter, then shift"?**

> Run it yourself: `python code/convolution_lab.py`

**The setup.** The script makes a 40x40 scene of random numbers and takes two 28x28 photos of it. The second is taken a little to the left, so everything in it appears 1 or 2 pixels further right. New content comes in at the side, as it does with a real camera.

**The score.** Filter both photos with the same random 3x3 kernel. Slide the first map right by a whole number of cells, and take the mean gap on the columns that both have. We try every slide from 0 up to the shift, and keep the best.

**The four settings:**

| Setting | What the proof says |
|---|---|
| stride 1, no padding, 1 pixel | exact match, up to rounding |
| stride 1, padding 1, 1 pixel | match inside, gap at the border columns |
| stride 2, no padding, 1 pixel | no slide matches |
| stride 2, no padding, 2 pixels | exact match after sliding by 1 cell |

**How to read it.** The script prints the mean gap, and the gap in the first, middle and last shared column.

- If the first setting shows more than rounding error, there is a bug. Fix it before reading anything else.
- In the second, look at the three columns, not at the mean. A gap in the middle column would mean that something other than padding is wrong.
- Compare the third with the fourth. The layer is the same, and only the size of the shift changed.

Random numbers are a hard case, because every pixel differs from its neighbours. Real photos are smoother. What this costs a whole classifier is a question for the lab in [lesson 5.9](09-small-cnn.md).

## 11. Where it breaks

**Position carries meaning.** Weight sharing assumes that a pattern means the same in every place. In a photo of a street it does. In a scanned form, a number in the top right box is a date and the same number at the bottom is a total. A convolution treats both alike. In that case, give the position to the network, for example as two extra input channels that hold the row and the column.

**Neighbours are not really neighbours.** A convolution will run on a table of customer data. But column 3 is next to column 4 only because someone typed them in that order. Use it where distance means something: pictures, sound, time series.

**Wrong layout, no error.** A photo of shape `(224, 224, 3)` raises an error in a layer that expects 3 channels. A photo whose height and width are swapped does not. Nor does one with its colours in the order blue, green, red, which some libraries use. Look at a picture just before it enters the model, every time you build a new data pipeline.

## Exercises

**1. By hand.** Use the 5x5 picture from section 3 and the kernel with rows (1,1,1), (0,0,0), (-1,-1,-1). What is the map, and why? (Answer: all zeros. This kernel compares the top with the bottom, and the picture does not change from top to bottom.)

**2. Sizes.** An input of 32x32 goes through a convolution with kernel 5, padding 0, stride 1, then one with kernel 3, padding 1, stride 2. Give both sizes. (Answer: 28, then $\lfloor 27/2 \rfloor + 1 = 14$.)

**3. Weights and work.** A layer takes 16 channels to 32 with 5x5 kernels, padding 2, stride 1, with biases, on maps of 20x20. Count the weights and the multiplications. (Answer: $32 \times 16 \times 25 + 32 = 12{,}832$ weights. Multiplications: $400 \times 12{,}800 = 5{,}120{,}000$.)

**4. Padding by hand.** For the example in section 3 with padding 1, fill in the top row of the map. (Answer: 0, -2, -2, 0, 2. Only two of the three rows under the kernel hold real pixels.)

**5. Harder.** The edge kernel of section 3 is the column (1,1,1) times the row (1,0,-1). Count the multiplications per position when you slide the row first and the column second. (Answer: 3 + 3 = 6 in place of 9. Most learned kernels do not split.)

## Check yourself

<details>
<summary>Why does the picture's size not appear in the number of weights?</summary>

The same kernel is used at every position. A bigger picture means more positions, so more work and larger maps, but the same weights.
</details>

<details>
<summary>Is a convolution with stride 1 invariant to shifts?</summary>

No. It is equivariant: the map moves with the input, away from the borders.
</details>

<details>
<summary>Your edge kernel fires along the whole border of every photo. Why?</summary>

Zero padding. The jump from picture to zeros looks like a real edge. `padding_mode="reflect"` in `nn.Conv2d` mirrors the picture there instead.
</details>

## Summary

- A fully connected layer on a 224x224 photo with 1,000 units needs 150,528,000 weights, and shares nothing between places.
- A convolution slides one small kernel everywhere. It is a full layer with two demands added: look only nearby, and ask the same question at every place.
- Output size is $\lfloor (n + 2p - k)/s \rfloor + 1$. Weights have shape `(C_out, C_in, k, k)`.
- Few weights does not mean little work. Count both.
- Shift the input and the map shifts with it. Stride and borders spoil this.

**Next: [5.9 A Small CNN](09-small-cnn.md).** One layer sees edges and never the whole shoe. We stack layers, work out how far each one can see, and find out where a network keeps its weights.

## Further reading

- Dumoulin and Visin, [*A guide to convolution arithmetic for deep learning*](https://arxiv.org/abs/1603.07285) (2016). Every combination of stride and padding, with drawings.
- [PyTorch `Conv2d`](https://docs.pytorch.org/docs/2.16/generated/torch.nn.Conv2d.html). The size formula with dilation, and the options for groups and padding.
- Goodfellow, Bengio and Courville, [*Deep Learning*](https://www.deeplearningbook.org/), chapter 9. Convolution as a very strong assumption about the weights.
