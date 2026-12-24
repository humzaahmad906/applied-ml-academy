# 2.27 Project 3: An Image Compressor

A photo of 427 × 640 pixels with three colours is 819,840 numbers. Send it as it is, and you send 819,840 bytes. But a photo is full of repetition. A strip of sky looks much like the strip next to it. Can we store the pattern once?

[Lesson 2.25](25-svd.md) gave you the tool: the SVD finds the best small copy of any matrix. In this project you turn it into a compressor that writes a real file, reads it back, and picks its own size from the quality you ask for. Then you put it against two opponents at the same number of bytes. One of them is JPEG.

**You need:** [lesson 2.25](25-svd.md) and [lesson 2.26](26-pca.md). **Time:** about half a day.

The code is in [`code/image_compression_project.py`](../code/image_compression_project.py). It has not been run on the photos yet, so this lesson shows no scores. You fill in the report at the end.

## The task

**In:** a colour photo and a target quality.

**Out:** a file, and a photo rebuilt from that file and nothing else.

**The question to answer:** at equal bytes, is the SVD a good way to store a photo?

We use the two sample photos that come with [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_sample_image.html), `china.jpg` and `flower.jpg`. Both have the shape (427, 640, 3), with whole numbers from 0 to 255 (`uint8`, one byte each). Both are under a Creative Commons licence (CC BY 2.0), so name the source if you publish a picture.

**Build and tune on `china.jpg` only.** Leave `flower.jpg` closed until step 6. Every choice you make while looking at a photo suits that photo a little.

The packages are those of [Set up once](../README.md#setup).

```bash
python code/image_compression_project.py check
```

The `check` command needs no photo. It tests the code against the hand sums below.

## Step 1: Count before you code

Take one colour. It is a matrix with 427 rows and 640 columns, so $427 \times 640 = 273{,}280$ numbers. A copy of rank $k$ needs:

- $U$: 427 rows and $k$ columns
- the $k$ singular values
- $V^T$: $k$ rows and 640 columns

Together that is $k(427 + 1 + 640) = 1068k$ numbers. For $k = 20$ it is 21,360, or **7.8%** of the original. That looks wonderful. But we were counting numbers, and a disk stores **bytes**. A pixel takes one byte. The entries of $U$ and $V^T$ are fractions, some of them negative. Stored as `float32`, each takes four bytes:

$$
\frac{21{,}360 \times 4}{273{,}280} = \frac{85{,}440}{273{,}280} = 31.3\%
$$

The same mistake moves the point where compression stops being worth it:

| Counted in | Rank $k$ costs | Original | Largest $k$ that saves anything |
|---|---|---|---|
| numbers | $1068k$ | 273,280 | 255 |
| bytes | $4272k$ | 273,280 | **63** |

Above $k = 63$, the "compressed" file is larger than the photo. From here on, we only count bytes.

## Step 2: Say what "quality" means

Start with the **mean squared error** (MSE): the average of (original − copy)² over all pixels and colours. Its scale is awkward, so people who work with images turn it into **PSNR**, the peak signal-to-noise ratio, measured in decibels (dB):

$$
\text{PSNR} = 10 \log_{10} \frac{255^2}{\text{MSE}}
$$

The 255 is the largest value a pixel can have. Higher is better, and a perfect copy has an infinite PSNR.

**By hand.** Suppose every pixel is wrong by 10. Then the MSE is 100, and $255^2 = 65{,}025$, so

$$
\text{PSNR} = 10 \log_{10} 650.25 = 28.13 \text{ dB}
$$

Cut the squared error to a tenth, and PSNR rises by exactly 10 dB. Halve it, and PSNR rises by $10\log_{10} 2 = 3.01$ dB.

PSNR has a weakness: it treats every pixel alike. A faint grain over the whole sky and one ruined face can have the same score. So look at the picture too.

## Step 3: One grey channel

Average the three colours into one grey matrix, and build the smallest thing that could work:

```python
channel = load_photo("china.jpg").mean(axis=2)
U, s, Vt = truncate(channel, min(channel.shape))
copy = rebuild(U[:, :k], s[:k], Vt[:k])
```

`truncate` and `rebuild` come from [`svd_lab.py`](../code/svd_lab.py) in lesson 2.25. We compute the full SVD once and cut it at any $k$.

There is a strong test here. By lesson 2.25, the squared error of the copy is the sum of the dropped $\sigma^2$. So the code computes the error twice, once from the pixels and once from the singular values, and stops if they differ.

> Run it yourself: `python code/image_compression_project.py grey`

Open the three pictures in `image_project_out/`, for $k$ = 5, 20 and 60. With a small $k$, look for a pattern of horizontal and vertical smears. Each piece $\sigma_i u_i v_i^T$ is one column pattern times one row pattern, so it always covers the full height and width. Find a sharp slanted edge in the photo, and watch how it recovers compared with a level one.

## Step 4: Let the target choose k

A user wants to say "at least 30 dB", not to choose $k$. The singular values already hold the error of every $k$, so we can answer without building a single copy. First turn the target round:

$$
\text{MSE allowed} = \frac{255^2}{10^{\,\text{target}/10}}
$$

For 30 dB that is $65{,}025/1000 = 65.0$. Multiply by the number of values in the photo to get the total squared error we may make: $65.025 \times 819{,}840 \approx 53.3$ million. Then take the smallest $k$ whose dropped $\sigma^2$ stay within that budget.

**A small example.** A grey picture of 10 × 10 pixels has $\sigma^2$ = 90,000, 8,000, 1,500, 600 and 100, and then zeros. We allow an MSE of 10, so a total of $10 \times 100 = 1{,}000$.

| $k$ | Dropped | Allowed? |
|---|---|---|
| 1 | 8,000 + 1,500 + 600 + 100 = 10,200 | no |
| 2 | 1,500 + 600 + 100 = 2,200 | no |
| 3 | 600 + 100 = 700 | **yes** |

So $k = 3$. The MSE is $700/100 = 7$ and the PSNR is $10\log_{10}(65{,}025/7) = 39.7$ dB.

### Three colours

A colour photo is three matrices, so we run three SVDs, for red, green and blue. We use the **same $k$** for all three, and add up their squares before we compare with the budget. That is simple, but not the best split. Exercise 2 improves it.

```python
def choose_k(parts, shape, target):
    allowed = 255**2 / 10 ** (target / 10) * np.prod(shape)
    squares = sum(s**2 for _, s, _ in parts)               # the three colours together
    dropped = squares.sum() - np.cumsum(squares)           # dropped[i]: what is lost with k = i + 1
    return int(np.argmax(dropped <= allowed)) + 1
```

`np.argmax` gives the position of the first true value. Position 0 means $k = 1$.

## Step 5: Clip, save, and read it back

The copy contains values such as 261.4 and −3.2. A pixel cannot hold those. Converted straight to `uint8`, they can turn into nonsense, such as a black dot in a bright sky. So work in this order:

```python
def to_bytes(values):
    return np.rint(np.clip(values, 0, 255)).astype(np.uint8)
```

**Clipping can only help.** The true pixel lies between 0 and 255. If the copy says 261.4, moving it to 255 brings it closer to every value in that range. So the squared error goes down or stays the same, never up.

**Rounding is different.** It moves a value by at most 0.5, and that can go either way. So the PSNR of the finished picture will not be exactly the one you computed from the singular values.

Now write $U$, $s$ and $V^T$ to disk as `float32`. The rule for the rest of the project: **judge only what you read back from the file.** Arrays still in memory can hide a wrong type or a missing part.

The `.npz` format adds a header for each array, so the file is a little larger than your sum. We compare with the sum, which favours the SVD slightly.

## Step 6: Give it real opponents

A score means nothing until you know what a simple method does with the same bytes. Each opponent gets the budget that the SVD used.

**Opponent 1: shrink and enlarge.** Make the photo smaller until it fits the budget, and enlarge it again for viewing. Shrinking both sides by a factor $r$ multiplies the bytes by $r^2$. For $k = 20$ the budget is $3 \times 85{,}440 = 256{,}320$ bytes, so

$$
r = \sqrt{256{,}320 / 819{,}840} = 0.559
$$

which gives a photo of 357 × 238 pixels, or 254,898 bytes.

**Opponent 2: JPEG.** [Pillow](https://pillow.readthedocs.io/en/stable/handbook/image-file-formats.html) saves it with a `quality` from 0 to 95. The script tries every setting from 1 to 95 and asks two questions:

- What is the best PSNR that fits **our budget**?
- What is the smallest file that reaches **our PSNR**?

Run it on the photo you know. Try a few targets and settle on one:

> Run it yourself: `python code/image_compression_project.py report china.jpg --target 30`

If the report says that the result is larger than the raw pixels, your target asks for more than 63 pieces. Write that down, and try a lower target.

**Now freeze everything**: the target, the code, the way you count bytes. Then open the second photo, once:

> Run it yourself: `python code/image_compression_project.py report flower.jpg --target 30`, with your own target in place of 30

### How to read the result

- **The SVD beats shrinking on both photos.** Its patterns are worth the bytes they cost.
- **Shrinking wins.** Then the clever method lost to the obvious one. Say so in your first sentence.
- **The two photos disagree.** Look at which one has long level and upright shapes.
- **JPEG needs fewer bytes for the same PSNR.** The next section explains why this would not be surprising. If it does not, check your byte counts first.

Two warnings for your report. **Two photos are not a test set.** Say what happened on these two, not what happens on photos in general. And both samples are stored as JPEG files, so they have already been through JPEG once, which may give it an advantage.

## Why people use JPEG

JPEG makes four choices that ours does not. The first three are in section 4.3 of [the standard](https://www.w3.org/Graphics/JPEG/itu-t81.pdf) (opened on 23 December 2026).

1. **It works in blocks of 8 × 8 pixels.** Each of our pieces covers the whole width and height, so one small detail needs many pieces that cancel each other everywhere else.
2. **It rounds the coefficients.** Each block becomes 64 numbers, and each number is rounded in steps that can be coarse. We spend four full bytes on every number.
3. **It packs the result.** After rounding, many values are zero, and long runs of zeros take very little space.
4. **Its patterns are fixed.** Every JPEG reader already knows the 64 basic patterns, so the file does not contain them. Our $U$ and $V^T$ *are* the patterns, and we pay for them in every file.

The SVD is still the best copy **of rank $k$**, but that never meant the best copy for a number of bytes.

The SVD pays off where the same patterns serve many examples, as in PCA. Small factors also save work inside models, as LoRA does in [lesson 7.30](../../07-llm-applications/advanced/30-lora.md).

## Where it breaks

**A diagonal line.** A black $n \times n$ picture with one white line from corner to corner is the identity matrix times 255. Each row has its white pixel in a column where every other row is black, so no row is a mix of the others. Its rank is $n$, and all its singular values are equal. Keep $k$ of the $n$ pieces, and you keep only the share $k/n$ of the squared size. With $n = 60$ and $k = 15$, you lose $45/60 = 75\%$.

Turn the line level, and all the white is in one row. The rank is 1, and a single piece rebuilds it exactly. The SVD only sees repetition along rows and columns.

**Noise.** Random grain has no pattern to share, so its squared size is spread over all the pieces. The `check` command prints how much the first 6 of 60 pieces keep for a random square. If the pieces were all equal, it would be 10%. It is more, because the largest come first. The `grey` command prints the same share for the photo, with its mean brightness removed so that the comparison is fair. Grain in a photo is therefore expensive to store.

## Extension: blocks of 8 × 8

Cut one colour into blocks of 8 × 8. The height 427 is not a multiple of 8, so repeat the last row until there are 432. That gives $54 \times 80 = 4{,}320$ blocks. Write each block as a row of 64 numbers. Now you have a table of shape (4320, 64), and PCA from lesson 2.26 applies: 64 columns that repeat each other a lot.

**Count first.** With $k$ directions, you store $4320k$ scores, $64k$ numbers for the directions and 64 for the mean:

$$
4384k + 64
$$

At $k = 20$ the whole-image method used 21,360 numbers. For blocks, $k = 4$ costs 17,600 and $k = 5$ costs 21,984. So four numbers per block is what you can afford. Compare both at that budget, and look for the new kind of error: visible edges between blocks.

Do not run a separate SVD on each block. Even rank 1 needs $8 + 1 + 8 = 17$ numbers, or 68 bytes as `float32`, for a block that had 64 bytes to begin with.

## Your report

Fill in the form, then write at most ten sentences.

| | china.jpg | flower.jpg |
|---|---|---|
| Target PSNR, chosen before opening flower.jpg | | |
| $k$ | | |
| Raw bytes | | |
| SVD: bytes, PSNR | | |
| Shrink and enlarge: bytes, PSNR | | |
| JPEG in the same budget: bytes, PSNR | | |
| JPEG at the same PSNR: bytes | | |
| Worst area you can see, and why the SVD fails there | | |

Your sentences should answer: Does the SVD beat the simple method? What does JPEG need for the same quality? Did the second photo change your mind?

### Marking list

| Part | Points | Full marks when |
|---|---|---|
| Correct maths | 20 | the pixel error and the dropped $\sigma^2$ agree, and `check` passes |
| Honest sizes | 20 | all sizes are in bytes, and the photo is judged from the file |
| Fair opponents | 20 | same budget for all, and the JPEG question asked both ways |
| Clean test | 15 | nothing was changed after `flower.jpg` was opened |
| Reading the pictures | 15 | one visible fault is explained by rank, not only described |
| Clear conclusion | 10 | the first sentence answers the question, even if the SVD lost |

There are no points for a high PSNR.

## Exercises

**1. By hand.** A grey photo has 1,000 × 1,500 pixels. How many bytes does a copy of rank 50 need in `float32`? What share is that, and what is the largest $k$ that saves anything? (Answer: $50 \times 2501 \times 4 = 500{,}200$ bytes, or 33.3% of 1,500,000. One piece costs 10,004 bytes, so the largest $k$ is 149.)

**2. Split the pieces better.** Let each colour have its own $k$, with the same total number of pieces. How do you choose? (Answer: put the $\sigma^2$ of all three colours in one list, sort it, and keep the largest. Every piece costs the same bytes, so take those that remove the most error.)

**3. Half the bytes.** `float16` takes two bytes per number. Its largest value is 65,504. Show that a singular value of this photo could be larger than that, and find a way round it. (Answer: the largest singular value is at most the length of the whole matrix. For an all-white channel that length is $255 \times \sqrt{273{,}280} \approx 133{,}300$. Store $U\sqrt{\Sigma}$ and $\sqrt{\Sigma}\,V^T$ instead. The square root is at most about 365, and $s$ no longer needs its own place. Measure the PSNR again, because the numbers are rounded more.)

**4. Explain it.** A friend says: "I kept 7.8% of the image and it looks the same, so SVD compresses 13 times." Correct them in two sentences. (Answer: They counted numbers, not bytes; with `float32` the file is 31.3% of the raw pixels, about 3.2 times smaller. "Looks the same" needs a number such as PSNR and a close look at the edges.)

## Check yourself

<details>
<summary>The SVD gives the best copy of rank k. Why can JPEG still win?</summary>

"Best" is for a fixed rank, not for a fixed number of bytes. JPEG is not limited to low rank. It works on small blocks, rounds its numbers, packs them, and does not store its patterns.
</details>

<details>
<summary>Why keep flower.jpg closed until the end?</summary>

You choose the target and fix the code while looking at china.jpg. A fresh photo shows whether those choices hold elsewhere.
</details>

## Summary

- A copy of rank $k$ costs $k(m + n + 1)$ numbers. Count bytes, not numbers.
- The singular values give the error of every $k$ in advance, so a target quality can choose $k$.
- Compare at equal bytes, with a simple method and with the tool people really use.
- "Optimal" always means optimal for some cost: here rank, not bytes.

**Next: [2.28 The Bell Curve in Many Dimensions](28-multivariate-normal.md).** The covariance matrix told us how a cloud of points is stretched. Next we turn it into a full probability, and ask what one column says about another.

## Further reading

- Eckart and Young, [*The Approximation of One Matrix by Another of Lower Rank*](https://doi.org/10.1007/BF02288367) (1936). The result behind this project.
- [The JPEG standard, ITU-T T.81](https://www.w3.org/Graphics/JPEG/itu-t81.pdf) (1992). Section 4 is a readable overview.
