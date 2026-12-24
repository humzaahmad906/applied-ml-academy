# 5.24 Segmentation with a U-Net

A model has to mark the pet in a photo, pixel by pixel. Suppose the pet covers 10% of the picture. A model that answers "background" for every pixel is right 90% of the time. It has never found a pet, and its accuracy looks fine.

In lesson 5.23 a detector drew boxes. A box around a sleeping cat also holds half the sofa. To cut the cat out, we need a label for **every pixel**. That task is called **segmentation**.

By the end you will be able to:

- explain why a mask with high accuracy can be useless, and score it with IoU and Dice
- build a U-Net and say what each part is for
- work out a transposed convolution by hand
- choose a loss that does not ignore small objects
- decide when to train your own model and when to use SAM

**You need:** convolution ([5.8](../beginner/08-convolution.md)), pooling and the receptive field ([5.9](../beginner/09-small-cnn.md)), BatchNorm ([5.17](17-normalisation.md)), the training loop ([5.6](../beginner/06-training-loop.md)) and IoU for boxes ([5.22](22-iou-nms-map.md)).

The code is in [`code/segmentation_lab.py`](../code/segmentation_lab.py).

> Run it yourself: `python code/segmentation_lab.py --check` tests the hand sums of this lesson and needs no data.

## 1. Two kinds of mask

A **mask** is a picture of labels. It has the height and width of the photo, and each cell holds a class number instead of a colour.

- **Semantic segmentation** gives each pixel a class. Two cats that touch become one "cat" area.
- **Instance segmentation** gives each object its own mask: cat 1, cat 2.

Use semantic masks when the question is "how much" or "where". Use instance masks when you must count objects. The classic instance model is [Mask R-CNN](https://arxiv.org/abs/1703.06870), [a two-stage detector](NEW-1-detector-families.md) with one more branch that draws a mask inside each box.

## 2. Look at the labels first

The data is the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/): 37 breeds of cats and dogs, about 200 photos of each, with a licence of CC BY-SA 4.0 (page checked on 23 December 2026).

Each photo comes with a **trimap**, a mask with three values. The [paper](https://www.robots.ox.ac.uk/~vgg/publications/2012/parkhi12a/parkhi12a.pdf) names the three regions foreground, background and ambiguous. The ambiguous region is mostly the edge of the animal. In the files, 1 is the pet, 2 is the background and 3 is the unclear part.

Do not take that on trust. The dataset page does not list the numbers, and the [TensorFlow segmentation tutorial](https://www.tensorflow.org/tutorials/images/segmentation) uses the same files and describes 2 as the border and 3 as the surroundings, which is the other way round. A model trained on the wrong reading still trains, and its loss still falls. So open three masks and look: the unclear part is a thin band around the animal, and the background is the large area that reaches the edges of the photo.

Our training labels are 1 for pet, 0 for background and 255 for unclear. 255 means "do not judge this pixel". The loss and the scores both skip it. We should not punish the model for a question that the labellers left open.

### Resizing can invent a class

The photos have many sizes, so we resize all of them to 128 x 128. For the photo, a smooth resize is right: a new pixel is a mix of its neighbours. For the mask it is a disaster.

*By hand.* A pet pixel (1) lies next to an unclear pixel (3). Smooth resizing puts a new pixel between them, with the mean value $(1 + 3)/2 = 2$. But 2 is background. We have drawn a thin line of background around the pet, and no error was raised.

Class numbers are names, not amounts. So a mask is always resized with the **nearest** rule, which copies one of the existing values:

```python
image = image.resize(shape, Image.Resampling.BILINEAR)
trimap = trimap.resize(shape, Image.Resampling.NEAREST)
```

If we flip the photo for augmentation (lesson [5.10](../beginner/10-transfer-learning.md)), the mask must flip with it. The code throws one coin and uses it for both.

## 3. Score a mask

Take a picture of 100 pixels with an object of 10. A model marks 8 pixels as object: 6 are right (hits) and 2 are wrong (false). It misses 4.

**Accuracy.** Wrong pixels: $2 + 4 = 6$. So 94 of 100 are right: 94%. The model that finds nothing gets 90%. The 88 easy background pixels fill the score.

**IoU** is the same idea as for boxes: the pixels in both masks, divided by the pixels in at least one.

$$
\text{IoU} = \frac{\text{hits}}{\text{hits} + \text{false} + \text{missed}} = \frac{6}{6 + 2 + 4} = 0.5
$$

**Dice** divides twice the overlap by the two sizes added together:

$$
\text{Dice} = \frac{2 \times \text{hits}}{\text{predicted} + \text{true}} = \frac{2 \times 6}{8 + 10} = 0.667
$$

Correct background pixels appear in neither formula. The empty mask now gets 0 in both.

**The two are the same score on different scales.** Let $I$ be the overlap and $S$ the two sizes added together. The union is $S - I$, because adding the sizes counts the overlap twice. So IoU is $I/(S - I)$ and Dice is $2I/S$. Divide the top and bottom of Dice by $S - I$:

$$
\text{Dice} = \frac{2\,\text{IoU}}{1 + \text{IoU}}
$$

Check: $2 \times 0.5 / 1.5 = 0.667$. For one mask, Dice is never lower than IoU, and the two always agree on which of two masks is better. So Dice 0.80 in one paper and IoU 0.67 in another may be the same quality. Dice is also the F1 score, computed over pixels.

### One number per image, or one for all?

There are two ways to score a whole test set:

- **Pooled:** add up the hits, false and missed pixels of all images, then divide once.
- **Per image:** compute IoU for each image, then take the mean.

*By hand.* Image A has a large dog. The overlap is 900 pixels and the union is 1,000, so IoU is 0.9. Image B has a small far-away cat of 10 pixels, missed completely, so IoU is 0.

- Pooled: $900 / 1{,}010 = 0.891$.
- Per image: $(0.9 + 0)/2 = 0.45$.

The pooled score hides a total failure, because small objects bring few pixels. The per-image score shows it, but it is jumpy when objects are tiny. Report both. If they are far apart, look at the small objects.

What if an image has no pet and the model marks none? Then both formulas give 0/0. The model did the right thing, so our function returns 1.0. Other tools may choose differently, so say it in your report.

```python
def mask_scores(pred, target, ignore=255):
    valid = target != ignore
    p = (pred == 1) & valid
    t = (target == 1) & valid
    inter = (p & t).sum().item()
    size_p, size_t = p.sum().item(), t.sum().item()
    if size_p + size_t == 0:
        return {"iou": 1.0, "dice": 1.0}
    return {"iou": inter / (size_p + size_t - inter), "dice": 2 * inter / (size_p + size_t)}
```

Pass one image to get the per-image score.

## 4. What and where pull in opposite directions

To label a pixel, the model needs two things.

**What is it?** A patch of white fur looks like a patch of white blanket. The model must see a large area to know. That calls for a large receptive field, and pooling gets there cheaply.

**Where exactly does it end?** That calls for full resolution, and pooling throws it away.

*By hand.* Max pooling turns the pair (0, 1) into 1. It also turns (1, 0) into 1. After pooling, nobody can say which of the two pixels was lit.

We could keep full resolution everywhere. But then the receptive field grows by only 2 pixels per 3x3 layer. Covering 68 pixels would take 34 layers, all working on the full picture.

So do both. An **encoder** shrinks the picture and learns *what*. A **decoder** grows it back. And at each size, a **skip connection** hands the encoder's sharp map straight to the decoder.

![Encoder on the left, decoder on the right, three skips across](../images/unet.svg)

This is the **U-Net**, named after the shape of the drawing. It was [published in 2015](https://arxiv.org/abs/1505.04597) for medical images. It returns in lesson [5.37](../advanced/37-diffusion.md).

These skips are not the residual connections of lesson [5.19](19-residual-networks.md). A residual connection **adds** its input to the output, to make deep networks easier to train. A U-Net skip **joins** the two maps side by side as extra channels, to bring back the detail. The next convolution learns how to combine them.

### How much does the bottom see?

Use the rule of lesson 5.9: each layer adds (kernel - 1) times the current step between neighbours, and each pooling doubles the step.

| After | Step | Receptive field |
|---|---|---|
| two convolutions | 1 | 5 |
| pool, two convolutions | 2 | 6, then 14 |
| pool, two convolutions | 4 | 16, then 32 |
| pool, two convolutions | 8 | 36, then 68 |

A cell at the bottom sees 68 of the 128 pixels on each side. The decoder's own convolutions widen this a little more, to about 100. A white dog that fills the frame may get a hole in the middle, because from there the model sees only white.

## 5. Growing a picture back

How do you turn 16 x 16 into 32 x 32? You can copy each value into a 2 x 2 block. Or you can learn the enlargement with a **transposed convolution**.

A normal convolution collects: many inputs, one output. A transposed convolution hands out. Each input value multiplies the whole kernel and stamps the result on the output. The stride says how far the stamp moves. Where stamps overlap, they add.

*By hand.* Input (1, 2), kernel (1, 1, 1), stride 2:

| Position | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| stamp of the 1 | 1 | 1 | 1 | | |
| stamp of the 2 | | | 2 | 2 | 2 |
| **sum** | **1** | **1** | **3** | **2** | **2** |

Two values became five. In general the length is $(n - 1) \times s + k = (2 - 1) \times 2 + 3 = 5$, without padding.

**Why "transposed"?** Write a normal convolution from 5 values to 2 as a matrix of 2 rows and 5 columns. Its transpose has 5 rows and 2 columns, so it takes 2 values to 5. Here those columns are (1, 1, 1, 0, 0) and (0, 0, 1, 1, 1), which are the two stamps. It is not the inverse of the convolution. It restores the size, never the lost values.

**The checkerboard.** Position 3 received two stamps and its neighbours received one. For a flat input (1, 1, 1), the output is (1, 1, 2, 1, 2, 1, 1): a pattern that is not in the input. In two dimensions this gives a [checkerboard](https://distill.pub/2016/deconv-checkerboard/). It happens when the kernel size cannot be divided by the stride. We use kernel 2 and stride 2, so the stamps lie side by side and never overlap.

## 6. Build it

Each box in the drawing is a `double_conv`: twice a 3x3 convolution, BatchNorm and ReLU. The forward pass is the drawing in code:

```python
s1 = self.down1(x)                                  # w,  H,   W
s2 = self.down2(F.max_pool2d(s1, 2))                # 2w, H/2, W/2
s3 = self.down3(F.max_pool2d(s2, 2))                # 4w, H/4, W/4
y = self.bottom(F.max_pool2d(s3, 2))                # 8w, H/8, W/8
y = self.dec3(self.join(self.up3(y), s3))
y = self.dec2(self.join(self.up2(y), s2))
y = self.dec1(self.join(self.up1(y), s1))
return self.head(y)
```

Follow the first decoder step for `width=16`. The bottom map is 128 x 16 x 16. `up3` makes it 64 x 32 x 32. The skip `s3` is also 64 x 32 x 32. Joined, they are 128 x 32 x 32, and `dec3` brings them back to 64 channels.

Three details matter:

- **The size must be divisible by 8.** With height 100, pooling gives 50, 25, 12. The way back gives 24, and 24 does not match 25. The model checks this first.
- **The head is a 1x1 convolution.** It is one small linear classifier, applied at every pixel. It gives two logits per pixel, and `argmax(1)` turns them into a label.
- **No layer has a fixed input size.** You can train on 128 x 128 and use the model on 256 x 192. But objects then have another size in pixels, so test it.

## 7. A loss that cares about small objects

Each pixel is a classification, so the first choice is cross-entropy from lesson [5.4](../beginner/04-many-classes.md), averaged over the pixels. `F.cross_entropy` accepts `(B, 2, H, W)` logits with `(B, H, W)` labels, and `ignore_index=255` skips the unclear pixels.

Its weakness: every pixel has one vote, and the background has most of them. Imagine a model early in training that has learned nothing about the picture. It can only give the same pet probability $p$ to all pixels. Which $p$ does each loss prefer, when 10 of 100 pixels are pet?

**Cross-entropy.** The loss is $-(0.1 \ln p + 0.9 \ln(1 - p))$. Its slope is zero at $p = 0.1$. So the model settles at 0.1 for every pixel, `argmax` says "background" everywhere, and we have our useless mask.

**Dice.** Use probabilities in place of hard labels. The overlap is $10p$, the predicted size is $100p$ and the true size is 10:

$$
\text{Dice}(p) = \frac{2 \times 10p}{100p + 10} = \frac{2p}{10p + 1}
$$

This grows as $p$ grows. At $p = 0.1$ it is 0.1. At $p = 1$ it is $2/11 = 0.182$. So Dice pushes a clueless model towards "all pet", not "all background".

**Look at the slopes.** Write soft Dice as $2I/S$. For one pixel, the slope with respect to its probability is

$$
\frac{2(S - I)}{S^2} \ \text{ for a pet pixel}, \qquad \frac{-2I}{S^2} \ \text{ for a background pixel}
$$

With all $p = 0.1$, we have $I = 1$ and $S = 10 + 10 = 20$. A pet pixel gets $38/400 = 0.095$. A background pixel gets $-2/400 = -0.005$. Each pet pixel pulls 19 times as hard. The 10 pet pixels pull $+0.95$ in total, the 90 background pixels pull $-0.45$, and the pet side wins.

So why not use Dice alone? It has two weak points.

1. If the overlap $I$ is near zero, the slope for background pixels is near zero too. Wrong pixels far from the pet are hardly corrected.
2. If a batch has no pet at all, $2I/S$ is 0 whatever the model says, so there is nothing to learn from.

Cross-entropy is steady in both cases. So we add the two. In code (`dice_loss`), a small constant keeps the fraction defined when both masks are empty.

Dice as a loss was introduced in the [V-Net paper](https://arxiv.org/abs/1606.04797), for medical scans.

## 8. The lab: do the skips earn their place?

Section 4 claims that skips bring back lost detail. Test it. We compare two models:

- **U-Net**, as above.
- **No skips.** The same layers, but the decoder receives zeros where the skip would be.

Both have 482,754 weights. The weights that read the zeros can never help, so the second model has about 10% fewer useful ones.

**Baselines come first.** Three masks that need no learning:

1. All background. Its IoU is 0 on every image that has a pet.
2. All pet. Its pooled IoU equals the share of judged pixels that are pet.
3. An ellipse in the centre, with one size for all photos, chosen on the validation set.

The third one is serious. The dataset's authors removed photos where the pet was not in the centre (section 2 of their paper). So a network that beats the ellipse only a little may have learned little more than "pets are in the middle".

**How the test stays honest**

- The official `test` split is used once, after all choices. Validation is 15% of the official `trainval` split, with the same share from every breed.
- Each model gets the same three learning rates, chosen on validation loss. Then three new seeds with the chosen rate.
- For the comparison we take each test image, average its IoU over the seeds, and subtract the two models. A bootstrap over the images gives the 95% range of the mean difference (lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).

> Run it yourself: `python code/segmentation_lab.py --quick` for a short trial on a small subset, then `python code/segmentation_lab.py` for the full lab.

**How to read the output**

- *The range is above zero, and all seeds agree.* The skips help on this data. Then open some masks. If section 4 is right, the gain should sit at ears, legs and tails.
- *The range includes zero.* You have not shown that skips help. That is possible here: the pets are large and the unclear edge is not scored. Report "no clear difference at this size".
- *Seeds of one model differ more than the two models do.* Run more seeds before you claim anything.

The script also prints the ten worst test images. Look at them and sort them by cause.

## 9. Where it breaks

**1. The ignored edge flatters you.** The hardest pixels are the ones we do not score. If clean edges are your product, label them and score them apart.

**2. Two pets that touch.** Our model answers one question per pixel: pet or not. To count touching animals you need instance segmentation.

**3. Photos with no pet.** The model has never seen an empty answer, so it may find a pet in a photo of a chair. Add such photos if users will send them. We return to this in [the project](28-project-pet-inspector.md).

**4. Going back to the original size.** The mask is 128 x 128 and the photo may be 2,000 pixels wide. Enlarge the two *logit* maps smoothly and then take `argmax`. Logits are amounts, so mixing them is allowed. Enlarging the finished labels gives stairs.

## 10. Train your own, or use SAM?

| Situation | Good first choice |
|---|---|
| Fixed classes, some labelled masks | A pretrained encoder with a decoder, tuned on your data |
| You can point at the object, or need help with labelling | A promptable model such as SAM 2 |
| A small, fast model, or unusual images such as X-rays | Your own U-Net |

**SAM** (Segment Anything Model) comes from Meta. You give it a photo and a point or a box, and it returns a mask for the thing there. It needs no training, and it gives no class name.

```python
predictor = SAM2ImagePredictor.from_pretrained("facebook/sam2.1-hiera-small")
with torch.inference_mode():
    predictor.set_image(photo)                       # an RGB array, H x W x 3
    masks, scores, _ = predictor.predict(point_coords=np.array([[x, y]]),
                                         point_labels=np.array([1]))   # 1 = this is the object
```

One click is ambiguous: do you mean the collar, the head or the dog? That is why `predict` returns several masks by default, each with the model's own estimate of its quality. You must still measure against your own labels.

### Inside SAM

Why is the first click slow and every later click fast? (Papers read on 25 December 2026.)

[SAM](https://arxiv.org/abs/2304.02643) (2023) has one heavy part, an image encoder. It runs once per photo. Two light parts run for every click: a prompt encoder for points and boxes, and a mask decoder. With the stored picture features, those two need about 50 ms in a web browser.

[SAM 2](https://arxiv.org/abs/2408.00714) (2024) reads a video frame by frame. Before the decoder, the frame's features look at a **memory**: what the model kept from recent frames and from the frames where you clicked. A photo is a video with one frame.

![SAM encodes a photo once and decodes per click. SAM 2 adds attention to a memory](../images/sam-and-sam-2.svg)

SAM 2 is SAM with one new step and a memory; without earlier frames the memory is empty.

[SAM 3](https://arxiv.org/abs/2511.16719) (2025) takes a phrase. A detector in the style of DETR (lesson [5-NEW-1](NEW-1-detector-families.md)) finds *all* matching things, and a tracker like that of SAM 2 follows them. Both use one shared encoder.

![SAM 3: one encoder, a detector and a tracker, and a step that matches their results](../images/sam-3.svg)

The detector answers what and where, the tracker answers which one is it over time.

*By hand.* A separate score says "is this thing in the photo at all?", and it multiplies the score of every candidate. A candidate has 0.9. With presence 0.95 it gets $0.9 \times 0.95 = 0.855$, with presence 0.1 only 0.09. So a dog that looks a bit like a cat brings no mask when no cat is there.

**Where it breaks:** the memory keeps mistakes, too. After a dog was hidden for long, the mask may continue on the wrong dog. Click again on that frame.

### Versions and habits

State of the versions on 23 December 2026: [SAM 2](https://github.com/facebookresearch/sam2) has code and weights under Apache 2.0. The newer [SAM 3](https://github.com/facebookresearch/sam3) also takes a short text such as "a striped cat" and finds all matching objects. Its latest weights, SAM 3.1, came out in March 2026. You must request access, and Meta's own SAM License forbids some uses, so read it first.

A good habit is to let SAM draw a first mask and let a person correct it. But if SAM draws both the training and the test masks, you measure how well you copy SAM.

## Exercises

**1. By hand.** An object has 20 pixels. The model marks 25, and 15 of them are right. The picture has 200 pixels. Work out accuracy, IoU and Dice. (Answer: 10 false and 5 missed, so accuracy is $185/200 = 92.5\%$. IoU is $15/30 = 0.5$. Dice is $30/45 = 0.667$.)

**2. By hand.** Transposed convolution of (3, 1) with kernel (1, 2), first with stride 2, then with stride 1. (Answer: (3, 6, 1, 2), then (3, 7, 2).)

**3. Break it.** Change `NEAREST` to `BILINEAR` for the trimap. Which value grows near the edge of the pet, and why is there no error? (Answer: value 2 appears between the pet and the unclear band. It is a legal value, so only looking can catch it.)

**4. Compare losses.** Train the U-Net with cross-entropy alone and with the sum, with the same number of learning rate trials. Split the images into three groups by the size of the pet. Where would you expect a difference? (Answer: with small pets, because there the background has the most votes. If you see none, plain cross-entropy is enough for this data.)

## Check yourself

<details>
<summary>A model has 97% pixel accuracy on road cracks. Is it good?</summary>

You cannot tell. If cracks cover 3% of the pixels, a model that marks nothing also gets 97%. Ask for the IoU of the crack class, and for the score of the empty mask.
</details>

<details>
<summary>What do the U-Net skips bring that the bottom of the network cannot?</summary>

The exact position of edges. Pooling keeps that something is there and forgets where it was inside each 2 x 2 block. The skips hand over the maps from before the pooling.
</details>

<details>
<summary>The pooled IoU is 0.88 and the per-image mean is 0.55. What do you look at first?</summary>

Images with small objects. They bring few pixels to the pooled score but count fully in the per-image mean.
</details>

## Summary

- Segmentation gives each pixel a class. Semantic masks merge touching objects, and instance masks keep them apart.
- Accuracy counts easy background. IoU and Dice do not. They are tied by Dice = 2 IoU / (1 + IoU).
- A U-Net shrinks the picture to learn what is there, grows it back, and uses skips to recover where.
- Cross-entropy lets the large class win. Dice pulls hard on the few object pixels. The sum covers the weak points of each.
- Resize masks with the nearest rule, flip photo and mask together, and compare with an ellipse before you praise a network.

**Next: [5.25 Vision Transformers](25-vision-transformers.md).** Our U-Net cannot see the whole photo at once. We build a model in which every part of the picture can look at every other part from the first layer.

## Further reading

- Ronneberger, Fischer and Brox, [*U-Net: Convolutional Networks for Biomedical Image Segmentation*](https://arxiv.org/abs/1505.04597) (2015). Short, and the famous drawing is on the second page.
- Kirillov and others, [*Segment Anything*](https://arxiv.org/abs/2304.02643) (2023). The first SAM.
