# 5.5 Tensors, Shapes and Shape Errors

A model predicts three numbers, 1, 2 and 3. The right answers are 1, 2 and 3. So the squared error must be zero:

```python
pred = model(x)                    # shape (3, 1), values 1, 2, 3
target = torch.tensor([1., 2., 3.])  # shape (3,)
loss = ((pred - target) ** 2).mean()
```

The loss is 1.333. Nothing crashed, and no error was raised. The two shapes look almost the same, and PyTorch combined them in a way nobody meant.

Shape mistakes come in two kinds. Some stop the program with an error, and those are the friendly ones. Others give a result of a sensible size with wrong numbers in it. In this lesson you learn to repair the first kind quickly, and to catch the second kind at all.

By the end you will be able to:

- predict the shape of a result before you run the line
- explain what a tensor looks like in memory, and why `view` sometimes refuses
- read a shape error in four steps, without guessing
- find the silent mistakes with a check that takes one line

**You need:** NumPy arrays and broadcasting from lessons 1.11 (NumPy arrays and speed) and 1.12 (Broadcasting), matrix products from lesson 2.4 (Batches, shapes and einsum), and gradients ([5.3](03-gradient-engine.md)). **Time:** about 2 hours with the quiz.

The code is in [`code/shapes_lab.py`](../code/shapes_lab.py). It needs only PyTorch and downloads nothing.

## 1. Where the 1.333 comes from

Broadcasting lines up two shapes from the **right**. Two sizes fit if they are equal, or if one of them is 1. A missing size counts as 1.

```text
pred      3  1
target       3      read as 1 3
result    3  3
```

The 1 in `pred` stretches to 3, and the missing size of `target` stretches to 3. Every prediction is compared with *every* target:

$$
\begin{pmatrix}1\\2\\3\end{pmatrix} - \begin{pmatrix}1&2&3\end{pmatrix}
= \begin{pmatrix}0&-1&-2\\1&0&-1\\2&1&0\end{pmatrix}
$$

The squares add up to $0+1+4+1+0+1+4+1+0 = 12$. Divided by nine entries, that is 1.333.

**What would a model learn from this loss?** Call the predictions $p_i$ and the targets $t_j$. The loss is the mean of $(p_i - t_j)^2$ over all pairs. The slope for one prediction is

$$
\frac{\partial L}{\partial p_i} = \frac{2}{9}\sum_j (p_i - t_j) = \frac{2}{3}\,(p_i - \bar t)
$$

It is zero when $p_i$ equals the average target $\bar t$. So the model is taught to give the same answer, 2, for every input. In that case the loss is $\frac{1}{3}(1 + 0 + 1) = 0.667$. That is *lower* than the 1.333 of the perfect predictions. Training runs, the loss falls, and the model gets worse at its job.

If your regression model predicts nearly the same number for everything, check these two shapes first. The library function `F.mse_loss` prints a warning in this case, but it still returns the wrong number. A formula written by hand says nothing.

The repair is `pred.squeeze(1)`, which removes the axis of size 1. Write the axis number. Plain `squeeze()` removes *all* axes of size 1, so a last batch with a single example loses its batch axis too.

## 2. What a tensor is

A tensor is a row of numbers in memory, plus a description of how to read it:

| Part | Question it answers | Typical values |
|---|---|---|
| shape | how many entries along each axis? | `(32, 1, 28, 28)` |
| dtype | what kind of number? | `float32`, `int64`, `uint8` |
| device | where does it live? | `cpu`, `cuda`, `mps` |
| stride | how far apart in memory are neighbours on each axis? | `(784, 784, 28, 1)` |

Get used to saying the axes aloud: "32 images, 1 channel, 28 rows, 28 columns". The first axis is nearly always the batch, written $B$. Images in PyTorch are $(B, C, H, W)$.

**Three facts about dtype** cover most accidents:

- Weights and inputs are `float32`. NumPy makes `float64` by default, so `torch.from_numpy` often brings the wrong type. On `mps`, `float64` [does not exist](https://docs.pytorch.org/docs/2.16/notes/mps.html) at all (checked 2026-12-23).
- Class labels are `int64`, because they are positions, not amounts.
- Images from files are `uint8`, whole numbers from 0 to 255. They wrap around when they overflow: $200 + 100 = 300$ becomes $300 - 256 = 44$. Brightening such an image turns bright spots dark. Convert to float *before* doing arithmetic.

## 3. Strides, and why `view` refuses

Take the table

$$
x = \begin{pmatrix}0&1&2\\3&4&5\end{pmatrix}
$$

In memory it is the row 0, 1, 2, 3, 4, 5. To go one row down, jump 3 places. To go one column right, jump 1. So the strides are $(3, 1)$, and entry $(i, j)$ sits at place $3i + j$.

Now transpose it. PyTorch moves nothing. It swaps the shape to $(3, 2)$ and the strides to $(1, 3)$. Entry $(i, j)$ of `x.T` sits at place $i + 3j$. This is instant for any size, and the two tensors **share memory**: if you change one, the other changes too. Such a second description of the same memory is called a **view**.

![Reading the table in order takes steps of 1; reading the transpose jumps 3 forward and 2 back](../images/strides.svg)

Now ask for `x.T.view(6)`, one flat row of six. Reading `x.T` row by row gives 0, 3, 1, 4, 2, 5. In memory these jumps are $+3, -2, +3, -2, +3$. A flat tensor has *one* stride, one fixed jump. No single number describes this path, so `view`, which promises never to copy, refuses with an error.

There is a rule you can check by hand. Two neighbouring axes can be merged without copying when

$$
\text{stride of the outer axis} = \text{stride of the inner axis} \times \text{size of the inner axis}
$$

For `x`: $3 = 1 \times 3$, yes. For `x.T`: $1$ against $3 \times 2 = 6$, no.

| Call | What it does | Copies? |
|---|---|---|
| `view(shape)` | new shape, same reading order | never; raises an error if impossible |
| `reshape(shape)` | new shape, same reading order | only if it must |
| `permute(axes)`, `transpose`, `.T` | new axis order, so another reading order | never |
| `contiguous()` | lays the numbers out in the current reading order | only if needed |
| `x[0]`, `x[:, 2:5]` | part of the tensor | no, it is a view |
| `x[mask]`, `x[index_tensor]` | chosen entries | always |

In daily work, use `reshape`. Use `view` when a hidden copy would be a problem, because it tells you loudly.

Broadcasting uses the same trick. A stretched axis has **stride 0**: moving along it stays at the same number. So stretching $(3, 1)$ to $(3, 1000)$ costs no memory. The *result* of the operation does, of course, which is how a small shape mistake can also fill your memory.

### `reshape` is not `permute`

This is the mistake that costs the most, because both give the shape you asked for. Turn the same $(2, 3)$ table into shape $(3, 2)$:

$$
\text{permute: } \begin{pmatrix}0&3\\1&4\\2&5\end{pmatrix}
\qquad
\text{reshape: } \begin{pmatrix}0&1\\2&3\\4&5\end{pmatrix}
$$

`permute` moves axes: what was a column is now a row. `reshape` deals the numbers out again in reading order, and columns are torn apart.

The classic case is a photo stored as (height, width, colour) that must become (colour, height, width). With `reshape(3, H, W)`, the "red" channel is really the top third of the picture, with red, green and blue values side by side. The shape is right. The model trains, but on a scrambled image, and only a poor score hints at it.

**A rule to remember:** use `reshape` to join neighbouring axes or to split one axis. Use `permute` to change their order. To see whether you did it right, *look* at one image after all your processing, or test with a tensor made by `arange`, where every number tells you where it came from.

## 4. Four places where shapes go wrong

### Reductions and `keepdim`

`x.sum(dim=1)` adds up *along* axis 1, and that axis disappears: $(R, C)$ becomes $(R,)$. Now divide each row by its sum:

```python
x / x.sum(dim=1)                    # wrong
x / x.sum(dim=1, keepdim=True)      # right
```

In the wrong line, $(R,)$ is lined up from the right, so it meets the *columns*. If $R \ne C$, you get an error. If the table is square, you get nonsense in silence. Take rows (1, 3) and (1, 1), with row sums 4 and 2:

| | First row | Second row |
|---|---|---|
| Wrong | $1/4,\ 3/2$ = 0.25, 1.5 | $1/4,\ 1/2$ = 0.25, 0.5 |
| Right | $1/4,\ 3/4$ = 0.25, 0.75 | $1/2,\ 1/2$ = 0.5, 0.5 |

With `keepdim=True` the sums have shape $(R, 1)$ and stretch across each row. This is why a test with a square table is a bad test. **Use a different size for every axis**, such as $(2, 3, 5)$. Then most mix-ups become loud.

### Picking one entry per row

Cross-entropy needs, for each example, the log-probability of its own right class. We have `logp` of shape $(B, C)$ and labels of shape $(B,)$. Suppose $B = 2$, $C = 3$ and the labels are (2, 0). We want entry $(0, 2)$ and entry $(1, 0)$: two numbers.

`logp[:, labels]` does something else. It says "all rows, and of each the columns 2 and 0", which gives four numbers in shape $(B, B)$. Take the mean, and the loss mixes the classes of different examples.

```python
picked = logp.gather(1, labels.unsqueeze(1)).squeeze(1)      # (B,)
```

`gather(1, index)` reads, for each place $(i, j)$ of the index, the entry `logp[i, index[i, j]]`. The index must have the same number of axes as the input, and [the two do not broadcast](https://docs.pytorch.org/docs/2.16/generated/torch.gather.html). So `unsqueeze(1)` first makes the labels $(B, 1)$, and `squeeze(1)` removes that axis again. You will use this line for cross-entropy, for the value of a chosen action in [5.13](13-q-learning.md), and for its log-probability in [5.30](../intermediate/30-policy-gradients.md).

### Batched products

`@` multiplies the **last two** axes and treats everything before them as a batch: $(B, n, m)\ @\ (B, m, p)$ gives $(B, n, p)$. The batch axes follow the broadcasting rule, so one matrix $(m, p)$ can serve the whole batch.

The trap is a batch of *vectors*. Take $A$ of shape $(8, 5, 4)$ and $v$ of shape $(8, 4)$, one vector per matrix. `A @ v` does not see eight vectors. It sees one $8 \times 4$ matrix, and complains that 4 and 8 do not match. Had the batch size been 4, it would have multiplied happily, with wrong numbers. Make the vectors into columns: `(A @ v.unsqueeze(2)).squeeze(2)`, with shapes $(8,5,4)\,@\,(8,4,1) \to (8,5,1) \to (8,5)$.

### Values that should not carry gradients

A tensor computed from weights remembers how it was made. Sometimes you want only its value.

- **`x.detach()`** gives the same numbers, in the same memory, without the history. Take $w = 3$. The slope of $w \cdot w$ is $2w = 6$. The slope of `w * w.detach()` is only 3, because the second factor now counts as a constant.
- **`with torch.no_grad():`** records no history for anything computed inside. Use it when nothing in a block needs gradients, as in validation ([5.6](06-training-loop.md)).

Use `detach` when *one part* of a loss is a fixed target. In 5.13 a network learns towards a target that comes from a network. Forget the `detach` there, and the target is trained too.

## 5. Read an error in four steps

Do not add `squeeze`, `.T` or `unsqueeze` until the error goes away. It will go away at some point, and you will have turned a loud mistake into a silent one. Do this:

1. **Operation.** Which operation complains? Look at the last line of *your* code in the traceback, not at the library lines below it.
2. **Shapes.** Which shapes arrived there? The message usually has them. If not, print them.
3. **Axis.** Write the shapes under each other with names, and find the axis that does not fit.
4. **Last correct line.** Go *backwards* to the last place where the shape was still what you meant. The bug is right after it, often far from the crash.

**An example.** A linear classifier for 28 by 28 images, `nn.Linear(784, 10)`, stops with

```text
mat1 and mat2 shapes cannot be multiplied (896x28 and 784x10)
```

1. *Operation:* the matrix product inside the linear layer.
2. *Shapes:* 896 by 28 meets 784 by 10. We never made anything of size 896. So take it apart: $896 = 32 \times 28$, and 32 is our batch size. The input was $(32, 1, 28, 28)$, and PyTorch joined all axes except the last: $32 \times 1 \times 28 = 896$.
3. *Axis:* the layer reads the **last** axis and wants 784. It got 28, the width of the image.
4. *Last correct line:* the batch from the loader was right. Between the loader and the layer, nobody flattened the images.

The repair is `images.flatten(start_dim=1)`, which gives $(32, 784)$. It is not `reshape(784, -1)`, although that also produces a 784 somewhere: it would give $(784, 32)$ and mix all images together.

**Taking apart a strange number is the most useful habit here.** Ask which of your sizes multiply to it.

| The message says | Usual cause |
|---|---|
| `mat1 and mat2 shapes cannot be multiplied (AxB and CxD)` | B and C should be equal. Images not flattened, or a wrong layer size |
| `The size of tensor a (X) must match the size of tensor b (Y) at non-singleton dimension D` | Broadcasting failed on axis D. "Non-singleton" means that neither size is 1 |
| `view size is not compatible with input tensor's size and stride` | `view` after `permute`. Is `reshape` really what you mean? See section 3 |
| `expected input[4, 28, 28, 1] to have 1 channels, but got 28 channels` | Channels are last. Use `permute(0, 3, 1, 2)` |
| `stack expects each tensor to be equal size` | The loader joins examples of different sizes. Resize or pad them |
| `expected target dtype to be Long or Byte, but got Float` | Labels for cross-entropy must be class numbers |
| `Expected all tensors to be on the same device` | The model moved to the GPU and the batch did not, or a tensor inside the model is not a buffer (5.6) |

The exact words change between versions. The numbers in them are what you need.

## 6. Make silent mistakes loud

Reading errors only helps when there is one. For the rest, write down what you believe, in code. Our helper compares a shape with a short description:

```python
def expect(tensor, spec, **known):
    names = spec.split()
    shape = tuple(tensor.shape)
    problem = f"expected ({', '.join(names)}) with {known}, got {shape}"
    if len(names) != len(shape):
        raise ValueError(f"{problem}: {len(names)} axes expected, {len(shape)} found")
    sizes = dict(known)
    for axis, (name, size) in enumerate(zip(names, shape)):
        wanted = int(name) if name.isdigit() else sizes.setdefault(name, size)
        if wanted != size:
            raise ValueError(f"{problem}: axis {axis} should be {wanted}")
    return sizes
```

A number must match. A name such as `B` accepts any size, but the *same* size wherever it appears. The function returns the sizes it found, so that a second tensor can be held to them:

```python
sizes = expect(pred, "B 1")
expect(target, "B", **sizes)
loss = ((pred.squeeze(1) - target) ** 2).mean()
```

`setdefault` does the work: it stores the size the first time a name appears, and returns the stored one after that.

Where do you put these checks? At the borders: what comes out of the loader, what goes into the model, and what goes into the loss. A shape check costs almost nothing, because it never looks at the numbers.

It has a limit. `expect` sees sizes, not meanings. A photo rearranged with `reshape` passes. Only a test on values, or your eyes, will find that one.

**At work** people use two libraries for the same ideas. [einops](https://einops.rocks/) writes the rearrangement as a sentence: `rearrange(photo, "h w c -> c h w")`. You cannot confuse `reshape` with `permute` there, because you name every axis. jaxtyping puts shapes into type hints and can check them while the program runs. Use one of them in a large project. For a small one, twelve lines are enough.

For a model with many layers, `trace` in our script attaches a hook to every layer and lists its output shape. If a layer fails, it still shows how far the data got. This gives you step 4, the last correct line, for free.

## 7. The lab

**Part 1: six broken functions.** The script holds six functions, each with a repair: the squared error, the missing flatten, `view` on a transpose, the photo channels, the row shares, and the class picker.

Read each broken function *first* and write down three things: the shape it returns, whether it raises an error, and, if not, which numbers are wrong. All inputs are tiny.

> Run it yourself: `python code/shapes_lab.py check`. Compare it with your notes.

Count how many of the six raise an error. The others are the ones to remember, because nothing would have told you. For each of those, ask whether `expect` would have caught it.

**Part 2: predict, then run.** The quiz shows 15 short expressions, such as `zeros(8, 1) + zeros(8)`. Type the shape, or the word `error`. At the end it counts your misses per kind.

> Run it yourself: `python code/shapes_lab.py quiz`

- **Misses in "broadcast":** write both shapes under each other, right-aligned, every time. Do not do it in your head.
- **Misses in "index":** remember that a single number removes its axis, a slice keeps it, and an index tensor puts its own shape there.
- **Misses in "product":** cover everything but the last two axes with your hand. Do those two fit?
- **No misses:** good. Now make up five harder ones for a colleague.

Change the sizes before you repeat the quiz, or you test your memory.

## 8. Where it breaks

- **Tests with convenient sizes.** A batch of 1, a square image or $B = C$ hides mistakes, because wrong axes happen to fit. Test with sizes that are all different.
- **The last batch.** Code that writes 128 where it means `x.shape[0]` fails at the end of the first epoch, on the short batch. Never write the batch size inside a model.
- **`-1` in `reshape`.** It means "work out this size", so it accepts whatever arrives. `reshape(-1, 784)` on images of 56 by 56 pixels quietly makes four "images" out of each one. Prefer `flatten(start_dim=1)`, which keeps the batch axis.
- **Changing a view.** `row = x[0]` followed by `row += 1` also changes `x`. Use `x[0].clone()` when you need your own copy.
- **Checks that hide the reason.** If you added a `squeeze` and cannot say which axis of size 1 it removes and where that axis came from, you have not found the bug.

## Exercises

**1. Predict.** Give the shape or say "error": (a) $(4,1,6) + (5,1)$, (b) $(7,3)\,@\,(2,3,5)$, (c) `zeros(2,3,4).sum(dim=1)`, (d) $(6,2) + (6,)$. (Answer: (a) $(4,5,6)$. (b) $(2,7,5)$. (c) $(2,4)$. (d) error, because 2 meets 6.)

**2. Strides.** A tensor of shape $(2,3,4)$ is fresh in memory. Give its strides. Then give shape and strides after `permute(2, 0, 1)`. Can `view` merge the last two axes of the result? (Answer: $(12,4,1)$. After the permute, shape $(4,2,3)$ and strides $(1,12,4)$. Yes: $12 = 4 \times 3$. The two axes were neighbours before and still are.)

**3. Four steps.** A model for colour images of 32 by 32 ends in `nn.Linear(2048, 10)`. The error says `(16x4096 and 2048x10)`. The layer before gives 64 channels. What is the size of the map, and what are two possible causes? (Answer: $4096 / 64 = 64$, so the map is 8 by 8. The linear layer expects $2048 / 64 = 32$ places, which is not a square map. So its author probably planned 32 channels at 8 by 8 and later changed the channels, or simply got the sum wrong. The repair is `nn.Linear(4096, 10)`, or 32 channels.)

**4. Silent or loud?** `row_shares_broken` gets a table of shape $(5, 3)$, then $(3, 3)$, then $(1, 3)$. What happens each time? (Answer: an error; silently wrong; correct, because the single sum divides everything.)

**5. Extend `expect`.** Let the spec `"B ... 3"` accept any number of axes in the middle. Write the tests first, one of them with no axis in the middle. (Hint: split the names at `...`, then check the front from the left and the back from the right.)

## Check yourself

<details>
<summary>Your regression model predicts almost the same number for every input. Which shape bug do you check first?</summary>

Predictions of shape (B, 1) against targets of shape (B,). The loss then compares every prediction with every target, and its best answer is the average target.
</details>

<details>
<summary>Why does transposing a huge matrix take no time?</summary>

No numbers move. Only the shape and the strides are swapped. The cost comes later, when something reads the memory in jumps or needs a real copy.
</details>

<details>
<summary>When do you use reshape, and when permute?</summary>

`reshape` joins neighbouring axes or splits one, and keeps the reading order. `permute` changes the order of the axes. If an axis has to move, `reshape` is wrong even when the final shape is right.
</details>

<details>
<summary>What does expect not see?</summary>

Anything where the sizes are right and the meaning is wrong, such as height and width swapped on a square image, or a photo rearranged with `reshape`.
</details>

## Summary

- Broadcasting lines up from the right and stretches sizes of 1. A $(B,1)$ against a $(B,)$ becomes a $(B,B)$ table without a word.
- A tensor is a row of memory plus shape and strides. `permute` changes the description. `view` needs one regular path through memory.
- `reshape` keeps the reading order, `permute` changes it. They can give the same shape with different content.
- For an error: operation, shapes, axis, last correct line. Take strange numbers apart into your own sizes.
- For the silent ones: name the axes with `expect` at the borders, and test with sizes that are all different.

**Next: [5.6 Modules, Data and the Training Loop](06-training-loop.md).** The shapes are right. Now the network must learn, and a training loop with one missing line looks almost healthy.

## Further reading

- [PyTorch: Broadcasting semantics](https://docs.pytorch.org/docs/2.16/notes/broadcasting.html). The exact rule, with examples.
- [PyTorch: Tensor views](https://docs.pytorch.org/docs/2.16/tensor_view.html). Which operations return a view and which copy.
- [einops](https://einops.rocks/). Rearranging with named axes.
