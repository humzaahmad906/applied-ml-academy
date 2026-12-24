# 5.23 Build a One-Stage Detector

In [lesson 5.22](22-iou-nms-map.md) we learned to score a list of boxes. Now we build the network that makes the list. It is a small CNN like the one in [lesson 5.9](../beginner/09-small-cnn.md) with a different last layer. The hard part is deciding what each output should say when the picture holds one object, or three, or none.

By the end you will be able to:

- explain why a network with four outputs cannot find two objects
- turn boxes into a target grid and back again, by hand and in code
- show how empty background drowns the loss, and derive two cures
- find the best score your design allows, before you train it
- choose between a one-stage, a two-stage and a set-based detector

**You need:** lessons 5.9 and 5.22, binary cross-entropy, and the training loop from [lesson 5.6](../beginner/06-training-loop.md). **Time:** about 3 hours, plus training time.

The code is [`code/detector_lab.py`](../code/detector_lab.py). It draws its own pictures, so there is no dataset to download.

## 1. Four outputs meet two objects

Take a CNN that classifies photos. Replace its last layer with four numbers: centre x, centre y, width and height. Train it with squared error on photos with one dog. This works, and it is called **object localisation**.

Now show it a photo with two dogs, one centred at x = 16 and one at x = 48. Which one should the four numbers describe? The labels do not say. If the training data lists either dog first, half of the time each, then the network sees the target 16 as often as 48. Squared error has one best answer to that: the mean, 32. The box lands between the dogs, where there is nothing.

Eight numbers do not help by themselves. Which dog goes in the first four? The problem is **assignment**: every output needs a rule that says which object it is responsible for. Detectors differ mostly in that rule.

## 2. A grid: let the place decide

Lay a grid over the picture. **The cell that holds the centre of an object is responsible for that object.** All other cells must say "nothing here".

A CNN gives us this grid for free. Our pictures are 64 by 64 pixels. Three poolings divide the size by 8, so the last feature map is 8 by 8. The number of pixels per cell, 8, is the **stride**.

Each cell outputs:

- one number for each class, passed through a sigmoid: "the centre of an ellipse is in me", and so on
- four numbers for the box

Our script draws three classes of shapes, so each cell has 3 + 4 = 7 outputs and the network returns `(B, 7, 8, 8)`. The last layer is a 1x1 convolution. There is no "background" class: in an empty cell every class number is close to 0.

**Can a cell see enough?** An object can be much larger than 8 pixels. What counts is the receptive field from lesson 5.9. Our body has eight 3x3 convolutions with a pooling after the second, fourth and sixth. The field grows 3, 5, 6, then 10, 14, 16, then 24, 32, 36, then 52, 68. That covers our largest shapes, which are 28 pixels, with room to spare.

## 3. Encoding a box

The same weights work in every cell, so a cell does not know well where it is. It can say where the object is *compared to itself*. So we encode.

An object has its centre at (30, 20) and is 16 wide and 24 high. The stride is 8.

**Which cell?** Divide the centre by the stride: 30/8 = 3.75 and 20/8 = 2.5. The whole parts are column 3 and row 2.

**Where in the cell?** The parts after the point: $d_x = 0.75$ and $d_y = 0.5$. They always lie between 0 and 1.

**How large?** Divide by the stride and take the logarithm:

$$
\ln(16/8) = 0.693 \qquad \ln(24/8) = 1.099
$$

![An 8 by 8 grid. The cell in column 3, row 2 holds the centre of the object](../images/grid-cell.svg)

Why a logarithm? A width must be positive, and $e^{\text{anything}}$ is. And an error of 0.1 in the log is the same share of any object: $e^{0.1} = 1.105$, so a 10 pixel shape becomes 11.05 and a 28 pixel shape becomes 30.9. In raw pixels, a loss would care most about large objects.

**Decoding** runs backwards:

$$
x = (3 + 0.75) \times 8 = 30 \qquad y = (2 + 0.5) \times 8 = 20
$$

$$
w = 8\,e^{0.693} = 16 \qquad h = 8\,e^{1.099} = 24
$$

The corners are (30 - 8, 20 - 12, 30 + 8, 20 + 12) = (22, 8, 38, 32).

In the script, `encode` writes the target grid, and `grid_to_boxes` decodes all cells at once:

```python
def grid_to_boxes(values):                       # (B, 4, GRID, GRID)
    rows, cols = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    corner = torch.stack([cols, rows]).to(values)
    centre = (corner + values[:, :2]) * STRIDE
    size = values[:, 2:].clamp(max=4).exp() * STRIDE
    return torch.cat([centre - size / 2, centre + size / 2], dim=1).permute(0, 2, 3, 1)
```

Look at `[cols, rows]`. Tensors are indexed row first, boxes are written x first, and x is the *column*. Swap them and every box is mirrored along the diagonal. The loss still falls, because training uses the encoded numbers. So **test that decode undoes encode** before you train anything, with a box that is not on the diagonal and not square. Ours, at column 3, row 2, 16 by 24, is such a box.

## 4. Two centres in one cell

A cell has one set of box numbers. If two centres fall in the same cell, one object has no place in the target. Our `encode` keeps the smaller one. [FCOS](https://arxiv.org/abs/1904.01355), a well-known one-stage detector, uses the same rule for a place inside several boxes.

How often does it happen? Suppose a picture has three objects and each centre falls in any of the 64 cells with equal chance. The second misses the first with chance 63/64, and the third misses both with 62/64:

$$
1 - \frac{63}{64} \times \frac{62}{64} = 1 - 0.954 = 0.046
$$

About one such picture in 22. Our script does not place shapes evenly, so its rate differs.

Do not drop these pictures from the test set because "the network cannot get them right anyway". Users will send them, and the score should show the limits of the design.

### Measure the ceiling before you train

Take the target grid of each test picture. Pretend it came out of a network, decode it, run NMS and score it. This is a detector that has learned its targets perfectly. **No amount of training is expected to beat it**, because it already gives what the loss asks for.

> Run it yourself: `cd code && python detector_lab.py --ceiling`

It prints the objects lost to a shared cell and the AP of the perfect network:

- **Just below 1:** the design is fine, and any large gap later comes from training.
- **Far below 1:** stop. Longer training cannot fix it. You need a finer grid, or more boxes for each cell.
- **Close to 0:** there is a bug in encode, decode or the score.

Real detectors raise the ceiling with several grids of different stride, called a **feature pyramid**. Small objects go to a fine grid, large ones to a coarse grid.

## 5. The loss, and the empty cells

Training has two parts, and they apply to different cells:

- **Class loss, on every cell.** Binary cross-entropy for each class number: 1 for the class whose centre is here, 0 for the rest.
- **Box loss, only on cells that own an object.** An empty cell has no right box, and a made-up target would train the shared weights to give wrong ones. We use the absolute error of the four encoded numbers.

We add the two and divide by the number of *objects*, not by the number of cells.

Take one object and, to keep the sums short, one class. The object owns 1 cell, and the other **63 cells are empty**.

Suppose each empty cell gives the right answer, "nothing", a chance of 0.9. The object cell is badly wrong: it gives the object a chance of 0.1.

- Each empty cell costs $-\ln 0.9 = 0.105$. All 63 cost 6.64.
- The object cell costs $-\ln 0.1 = 2.303$.

The cells that are *already right* make up 74% of the loss. The one real mistake comes second. And this is mild. The [RetinaNet paper](https://arxiv.org/abs/1708.02002) describes detectors that look at about 100,000 places in each photo, with a handful of objects.

### Focal loss

Let $p_t$ be the chance the network gives to the *right* answer, whether that is "object" or "nothing". Plain cross-entropy is $-\ln p_t$. **Focal loss** multiplies it by how wrong the network still is:

$$
\text{FL} = -(1 - p_t)^{\gamma} \ln p_t
$$

With $\gamma = 0$ we are back at cross-entropy. We use $\gamma = 2$, which worked well in the paper.

| Chance given to the right answer | Plain loss | Factor $(1-p_t)^2$ | Focal loss |
|---|---|---|---|
| 0.9 | 0.105 | 0.01 | 0.00105 |
| 0.1 | 2.303 | 0.81 | 1.865 |

The easy cell became 100 times cheaper. The hard one lost a fifth. Our picture again:

- 63 empty cells: $63 \times 0.00105 = 0.066$
- The object cell: 1.865

Now the one mistake makes up 97% of the loss.

```python
def focal_loss(logits, targets, gamma):
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    wrong = torch.sigmoid(logits * (1 - 2 * targets))          # 1 - p_t
    return wrong ** gamma * loss
```

The second line gives the chance of the *wrong* answer. For a target of 1 it is $\sigma(-z) = 1 - \sigma(z)$, and for a target of 0 it is $\sigma(z)$. We never subtract from 1, so no digits are lost when the network is very sure.

The paper adds a second weight, $\alpha$, that treats object and empty cells differently. `torchvision.ops` has [`sigmoid_focal_loss`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.sigmoid_focal_loss.html) with `alpha=0.25` and `gamma=2` as defaults. To compare it with ours, pass `alpha=-1`, which turns that weight off.

### A cure that costs nothing: the starting bias

Before the first step, a normal network gives every cell a chance near 0.5. One object and 63 empty cells then cost $63 \times 0.693 = 43.7$ against 0.693. The first steps only teach the network that objects are rare. We know that already, so we want the first answer to be "object, with chance 0.01". Solve $\sigma(b) = 0.01$ for the bias of the class outputs:

$$
b = \ln\frac{0.01}{0.99} = -4.595
$$

Now the empty cells cost $63 \times 0.01005 = 0.633$ and the object cell costs 4.605. The object leads from the first step. RetinaNet uses the same start value, and its authors report steadier training with plain cross-entropy too. So in our experiment **both sides get this start**, or we would test two changes at once.

## 6. From grid to list

At test time, `decode` turns the output into the list of boxes that lesson 5.22 can score:

1. Take the sigmoid of all $3 \times 64 = 192$ class numbers.
2. Keep those above a low cut, 0.01.
3. Decode their boxes and clip them to the picture.
4. Run NMS for each class apart, then keep the best 100.

Why do we need NMS if each object belongs to exactly one cell? If a centre lies near the edge between two cells, both see almost the same pixels, and both give a fair chance to "it is in me". Each then draws a good box on the same object. Nothing lets the two cells settle who owns it.

## 7. The experiment

**Question.** Does focal loss beat plain cross-entropy on this task, when both get the same care?

**Data.** The script draws one to three shapes on a coloured background with noise. Width and height are drawn separately, from 10 to 28 pixels. Colours are random, so they do not give the class away. Shapes may overlap, up to a limit. There are 4,000 training pictures, 500 for validation and 1,000 for the test, each from its own seed. Shared cells stay in.

**Methods.** The same network, start and optimiser. The only difference is $\gamma$, 0 or 2. Each side gets the same three learning rates, chosen by AP on validation pictures. Then each trains again with three new seeds. That makes 12 training runs.

**Two marks to read the score against:**

- **The ceiling** from section 4.
- **The average box.** This baseline never looks at the picture. It always returns the mean training box of each class, with a score equal to how common the class is.

**Score.** AP50-95 on the test pictures, with AP50 next to it. For the gain we bootstrap the test pictures 500 times, and work out the difference in AP each time, averaged over the three seeds.

> Run it yourself: `cd code && python detector_lab.py`

To see that everything works, try `--epochs 2` first, and ignore the scores.

**How to read it:**

- **Range fully above zero:** focal loss helped here. Check that the gain is larger than the spread between seeds.
- **Range includes zero:** no clear difference. This is a fair result. Our pictures have 64 cells, not 100,000, and the starting bias has already removed much of the problem.
- **Range below zero:** focal loss hurt. One possible reason is the balance with the box loss. Focal loss makes the class part smaller, so the box part takes a larger share of each step. Exercise 5 tests this.

Do not pick the winner by its training or validation *loss*. The two losses measure different things. Only AP is a common ruler.

### Now make the shapes smaller

> Run it yourself: `cd code && python detector_lab.py --small`

This trains and tests on shapes of 6 to 12 pixels. Two effects push the score down:

- **The ruler is stricter.** An error of 2 pixels leaves a 16 pixel shape at IoU 0.778 and a 6 pixel shape at 0.5 (lesson 5.22).
- **There is less to see.** A 6 pixel triangle is smaller than one cell. After three poolings little of its outline is left.

To tell them apart, compare AP50 with AP50-95. If AP50 holds and the average falls, the ruler is the main reason. If AP50 falls as well, the shapes are not found or not told apart. The usual cure is a finer grid: remove one pooling and you get 16 by 16 cells with a stride of 4. You pay with four times as many cells, nearly all empty.

## 8. Three families of detectors

| | How an object gets its output | Good | Bad |
|---|---|---|---|
| **One-stage** (YOLO, SSD, RetinaNet, FCOS) | by place, on a dense grid | simple, one pass | many empty places, needs NMS |
| **Two-stage** ([Faster R-CNN](https://arxiv.org/abs/1506.01497)) | a first network proposes regions, a second looks at each again | few empty regions reach stage two, boxes are refined | more parts, more work for each photo |
| **Set-based** ([DETR](https://arxiv.org/abs/2005.12872)) | by the cheapest one-to-one matching | no grid rule, no NMS | the paper reports weaker results on small objects and very long training |

**Two-stage** solves the imbalance by filtering. The first stage throws away most of the background. The Faster R-CNN paper keeps 300 proposals for each photo.

**DETR** changes the assignment. It outputs a fixed number of boxes with no order. During training, it matches boxes to real objects one to one, so that the total cost is as low as possible. Say two outputs and two dogs have these costs:

| | Dog 1 | Dog 2 |
|---|---|---|
| Output 1 | 1 | 2 |
| Output 2 | 2 | 5 |

A greedy rule gives dog 1 to output 1, the cheapest pair, and is left with 5: total 6. Swapping costs 2 + 2 = 4, so the matching swaps. Every output without a dog must say "no object". So a second box on the same dog is punished in training, and the network learns not to draw it. The outputs can settle who takes which dog, because they exchange information through attention (course 6).

"One-stage is fast, two-stage is accurate" is an old rule that the RetinaNet paper set out to break. Compare models by measured score and cost, not by family.

## 9. A detector you did not train

For real photos, start with a pretrained model. `torchvision` offers Faster R-CNN, FCOS, RetinaNet, SSD and SSDlite, trained on COCO. Some rows from [its table](https://docs.pytorch.org/vision/stable/models.html), checked 2026-12-23. "Box mAP" is the average over ten IoU limits, in percent, on the COCO validation photos:

| Model | Box mAP | Weights | GFLOPS |
|---|---|---|---|
| SSDlite320, MobileNetV3 | 21.3 | 3.4M | 0.58 |
| FCOS, ResNet-50 | 39.2 | 32.3M | 128.21 |
| RetinaNet, ResNet-50, v2 | 41.5 | 38.2M | 152.24 |
| Faster R-CNN, ResNet-50, v2 | 46.7 | 43.7M | 280.37 |

FCOS is the closest relative of what you built: one stage, no preset box shapes, NMS at the end.

```python
weights = FCOS_ResNet50_FPN_Weights.DEFAULT
model = fcos_resnet50_fpn(weights=weights).eval()
found = model([weights.transforms()(image)])[0]      # boxes, labels, scores
```

> Run it yourself: `cd code && python detector_lab.py --photo your_photo.jpg`

This downloads the weights the first time and writes `detections.png`. Try a crowd, a very small object, and an object that is not in COCO.

Four things to know:

- The model takes a **list** of pictures, which may differ in size, and gives back a list of dicts.
- It already runs NMS and drops low scores. For AP, lower its score cut when you build it, for example `score_thresh=0.01`, or you cut off recall.
- In `torchvision`, class 0 is the background. Your own classes start at 1.
- The weights may carry conditions from their training data. The [`torchvision` README](https://github.com/pytorch/vision#pre-trained-model-license) leaves it to you to check this before you use them in a product.

For your own classes, keep the pretrained body and replace the last layer, as in [lesson 5.10](../beginner/10-transfer-learning.md). The [official tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html) shows the few lines for Faster R-CNN. Label a test set of your own photos first, and score the model before you train it further.

## 10. Classes given as words

Every detector so far has a fixed list of classes. If you want "guide dog harness", you must label photos and train. An **open-vocabulary** detector takes the class as text when you use it.

Look again at the last layer. For each class it holds a vector of weights, and the class number of a place is the dot product of the features there with that vector. So a class *is* a vector. [Lesson 7.22](../../07-llm-applications/intermediate/22-clip.md) shows how CLIP trains a text encoder and an image encoder so that a text and a fitting picture get similar vectors. Then the text encoder can *write* the class vector. OWL-ViT ([Minderer and others, 2022](https://arxiv.org/abs/2205.06230)) does this: it starts from such a pair of encoders, gives every patch of the picture a box and a feature vector, and trains on photos with labelled boxes. The code below uses its successor, OWLv2.

**By hand.** One place in the photo has the feature vector $(0.8, 0.6)$. The text encoder gives $(1, 0)$ for "dog" and $(0.6, 0.8)$ for "cat". All have length 1, so the dot products are cosines: 0.8 and $0.48 + 0.48 = 0.96$. Cosines lie close together, so the model learns a scale and a shift. Say they are 10 and $-9$. The logits are $-1$ and $0.6$, and the sigmoids are 0.27 and 0.65. For a third class you encode one more text. No weight changes.

```python
detector = pipeline("zero-shot-object-detection", model="google/owlv2-base-patch16-ensemble")
found = detector(image, candidate_labels=["a photo of a dog", "a photo of a harness"], threshold=0.1)
```

> Run it yourself: `cd code && python detector_lab.py --photo your_photo.jpg --words "a photo of a dog" "a photo of a harness"`

This needs `transformers` and downloads the weights the first time. Ask for something that is in the photo, then for something that is *not*. A box for the second is the error to worry about.

Models differ in where text and picture meet. OWL-ViT keeps them apart until the last product, so the vectors of your words can be stored. [Grounding DINO](https://arxiv.org/abs/2303.05499) mixes them inside the network and also accepts phrases that describe one particular object. [YOLOE](https://arxiv.org/abs/2503.07465) aims at speed and folds the text part into its weights before use. SAM 3 from [lesson 5.24](24-segmentation.md) returns masks for a phrase. Licences differ, so read them.

**Four traps when you test one:**

- **Asking only for what is there.** If you give the model just the classes that each photo contains, it can never invent the others. Ask every photo for your whole list. The OWL-ViT paper does so with all 1,203 classes of its test set.
- **"Zero-shot" on well-known classes.** The same paper says that most COCO classes were in its training data. A good COCO score says little about your harness. Only your own labelled photos do.
- **One threshold for all words.** Scores for different texts are not on one scale. Choose a threshold for each class on validation photos.
- **The wording.** "Harness" and "a photo of a dog harness" are two different class vectors. Choose the wording on validation photos too.

When is it the right tool? Use it for rare classes, for lists that change every week, and to draw first boxes that a person corrects. If the list is fixed and you have labels, train a small detector as well and compare score and cost on the same test photos. Boxes for the test set must be checked by a person, or you measure how well you copy the first model.

## 11. Where it breaks

- **Crowds.** Shared cells lose objects in the target, and NMS loses more at the end.
- **Sizes not seen in training.** A shape of 50 pixels asks for a number the network never had to give.
- **Objects cut by the edge.** Our shapes always lie fully inside. Real objects do not. Decide whether a label covers the visible part or the whole object.
- **Pictures with no object.** Our data has none. If your camera mostly sees an empty road, put empty photos in training, validation and test.

## Exercises

**1. Encode by hand.** Stride 8. An object has corners (40, 8, 52, 24). Give the cell, the offsets and the two logs. Then decode them.

**2. Change the exponent.** Work out the focal loss for a right-answer chance of 0.9 and 0.1 with $\gamma = 1$. In the picture with 63 empty cells at 0.9 and one object at 0.1, what share of the loss belongs to the object?

**3. The slope of focal loss.** Training follows the slope, not the loss. With $z$ the logit of the right answer and $p = \sigma(z)$, show that for $\gamma = 2$ the slope is $(1-p)^2\,(2p \ln p - (1 - p))$. Compare it with plain cross-entropy at $p = 0.9$.

**4. A finer grid.** Change the network and `STRIDE` so that the grid is 16 by 16. Which of the two effects in section 7 does this reduce?

**5. Fair balance.** Give both losses the same three values of `box_weight`, say 0.5, 1 and 2, chosen on validation AP. Does your answer to the main question change?

<details>
<summary>Answers</summary>

**1.** The centre is (46, 16) and the size 12 by 16. 46/8 = 5.75 and 16/8 = 2, so column 5, row 2, offsets 0.75 and 0. The logs are ln 1.5 = 0.405 and ln 2 = 0.693. Back: x = 5.75 x 8 = 46, y = 2 x 8 = 16, w = 8 x 1.5 = 12, h = 8 x 2 = 16.

**2.** At 0.9: 0.1 x 0.105 = 0.0105. At 0.1: 0.9 x 2.303 = 2.072. The empty cells cost 63 x 0.01054 = 0.664. The object has 2.072/2.736 = 76%.

**3.** Let $L = -(1-p)^2 \ln p$. Then $dL/dp = 2(1-p)\ln p - (1-p)^2/p$. Multiply by $dp/dz = p(1-p)$ to get the result. At 0.9 it is 0.01 x (1.8 x (-0.105) - 0.1) = -0.0029. For cross-entropy the slope is p - 1 = -0.1. So the slope shrinks about 35 times, while the loss shrinks 100 times.

**4.** Mainly the second one: a small shape now covers more cells and keeps more outline. The ruler does not change.

**5.** There is no fixed answer. If the gain disappears, the first result was about the balance between the two parts, not about easy and hard cells.

</details>

## Check yourself

<details>
<summary>The loss falls nicely, but AP is near zero. What do you test first?</summary>

That decode undoes encode, on a box that is off the diagonal and not square. Then run the ceiling test. A swap of rows and columns does not show in the loss.
</details>

## Summary

- Finding several objects is a problem of assignment. In a grid detector, the cell that holds the centre owns the object.
- Boxes are encoded as an offset in the cell and the log of the size. Test that decoding gives the box back.
- Score the perfect network first. It shows the ceiling of the design, shared cells included.
- Nearly all cells are empty, and their small losses add up. Focal loss makes easy cells cheap, and a starting bias of -4.595 removes the first flood.
- An open-vocabulary detector gets its class vectors from a text encoder. Test it with words that are not in the photo.
- One-stage, two-stage and set-based detectors answer the same two questions: who owns the object, and what do we do with the background?

**Next: [5.24 Segmentation with a U-Net](24-segmentation.md).** A box around a cat holds a lot of carpet. We go from boxes to a label for every pixel.

## Further reading

- Lin and others, [*Focal Loss for Dense Object Detection*](https://arxiv.org/abs/1708.02002) (2017).
- Zhou and others, [*Objects as Points*](https://arxiv.org/abs/1904.07850) (2019). Close to our design, but it avoids NMS by looking for peaks.
