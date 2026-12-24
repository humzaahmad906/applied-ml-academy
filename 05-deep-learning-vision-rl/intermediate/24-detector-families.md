# 5.24 Detectors Today: One Stage, Two Stages, or a Set

A shoe shop has a camera above each shelf, and the boots stand in pairs. Seen from the front, the boxes of a left and a right boot overlap with an IoU of 0.6. The grid detector of [lesson 5.23](23-one-stage-detector.md) finds both. Then NMS with a limit of 0.5 deletes one of them.

Raise the limit to 0.7 and both boots stay. But now some single shoes keep two boxes, because two answers for the *same* shoe can overlap by 0.6 too. NMS sees boxes and scores, never the photo, so it cannot know which case it has. Can a network learn to give one box for each shoe by itself?

By the end you will be able to:

- name the body, the neck and the head of a detector, and say who owns an object in it
- follow a proposal through a two-stage detector, with the numbers
- match outputs to objects by hand, and explain why a set detector needs no NMS
- say what made set detectors fast
- choose between a one-stage, a two-stage and a set-based detector

**You need:** lessons [5.22](22-iou-nms-map.md) and [5.23](23-one-stage-detector.md). We explain attention here in three sentences. [Lesson 5.26](26-vision-transformers.md) shows it at work on pictures. **Time:** about 2.5 hours.

The code is [`code/matching_lab.py`](../code/matching_lab.py). It needs only NumPy and PyTorch, and no GPU. Facts about models and licences were read on 25 December 2026.

## 1. Body, neck, head

Nearly every detector has three parts.

The **body** is a network that was trained before on many photos, as in [lesson 5.10](../beginner/10-transfer-learning.md). It turns the photo into feature maps. It is also called the backbone.

The **neck** mixes maps of different sizes. Look at what a body gives us:

- An early map is fine. It has many cells, so it knows well *where* things are. But each cell has seen only a small patch, so it knows little about *what* they are.
- A late map is coarse. Each cell has seen a large part of the photo and knows what is there, but not exactly where.

A detector needs both. The [feature pyramid](https://arxiv.org/abs/1612.03144) (2016) enlarges the coarse map step by step and adds the finer map of the same size at each step. The result is a set of maps that all know what, and each at its own scale. Small objects are found on the fine map, large ones on the coarse map. The U-Net of the [next lesson](25-segmentation.md) joins coarse and fine maps for the same reason.

The **head** turns the maps into classes and boxes. Here the families differ, and the difference is the question of lesson 5.23: **who owns an object?**

![Three detector families after the same body and neck. One stage answers at every place, two stages propose 300 regions and look again, a set detector lets 100 queries answer. Only the first two need NMS](../images/detector-families.svg)

Ask of each row who owns an object: a place, a proposal, or a query.

The next three sections explain the numbers. Real models vary in body and neck too: the first set detector used one coarse map and no pyramid.

## 2. Two stages: propose, then look again

In lesson 5.23 the empty cells drowned the loss, and we changed the loss. A **two-stage detector** solves the same problem by filtering. [Faster R-CNN](https://arxiv.org/abs/1506.01497) (2015) is the well-known one.

**Stage one proposes.** A small network slides over the feature map. At each place it starts from 9 fixed box shapes, called **anchors**: 3 sizes times 3 proportions. For each anchor it answers two questions. Is there any object here, of whatever class? And how should the anchor move and stretch to fit it?

The paper gives a typical map of about 2,400 places. So stage one makes

$$
2{,}400 \times 9 = 21{,}600
$$

guesses. NMS removes copies, and at most 300 **proposals** go on. That is 1 guess in 72. Most of the empty background is gone before stage two starts.

**Stage two looks again.** Each proposal is cut out of the feature map, not out of the photo. The body runs once, and all proposals share its work.

Proposals have all sizes, but the layers after them want one size. So each piece is divided into a fixed number of parts, and each part gives its largest value. This is called **RoI pooling** (RoI means region of interest).

**By hand.** A proposal covers 14 by 8 cells of the map. We want 7 by 4. Then $14/7 = 2$ and $8/4 = 2$, so each output cell takes the largest of 2 by 2 cells. A proposal of 28 by 16 cells also becomes 7 by 4, from parts of 4 by 4.

```python
def pool_region(feature_map, box, size):
    x1, y1, x2, y2 = box
    return F.adaptive_max_pool2d(feature_map[None, y1:y2, x1:x2], size)[0]
```

The Faster R-CNN of `torchvision` uses pieces of 7 by 7, as in the picture above.

The second head sees only this piece. It names the class, or says "background", and corrects the box once more. So every box is refined twice: from anchor to proposal, and from proposal to answer.

[Mask R-CNN](https://arxiv.org/abs/1703.06870) (2017) adds a third branch beside class and box, which draws a mask inside each proposal. It also repairs the cutting. Our sum came out even, but a real proposal has corners such as 13.4. RoI pooling rounds them, and a shift of half a cell can be many pixels in the photo. **RoIAlign** does not round. It reads values between the cells.

**What it costs.** The work of stage two grows with the number of proposals. And NMS is needed twice: on the proposals, and on the final boxes, because two proposals can end on the same shoe. Our two boots are still in danger.

## 3. One stage, grown up

The YOLO models are the best-known one-stage detectors. Your detector from lesson 5.23 is a small relative. Three things are different in a present one.

**Several grids at once.** You had one grid with a stride of 8. [YOLO26](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolo26.md) (2026) predicts on three maps, and its [configuration](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/models/26/yolo26.yaml) names strides from 8 to 32.

**By hand.** A picture of 640 by 640 with strides 8, 16 and 32 gives grids of 80, 40 and 20 cells on each side:

$$
80^2 + 40^2 + 20^2 = 6{,}400 + 1{,}600 + 400 = 8{,}400 \text{ places}
$$

The documentation gives the same number as the length of the output.

**Several places for each object.** You gave each object to one cell: the one with its centre. The neighbours had to say "nothing", although they see nearly the same pixels. Present one-stage detectors usually give an object to several good places in training. The network then gets more right examples from each photo. The price: several places learn to draw the same shoe, so NMS *must* follow. This is called **one-to-many** assignment.

**A second head that gives one answer.** YOLO26 trains two heads on the same maps. One learns one-to-many. The other learns **one-to-one**: each object belongs to a single place, and all other places must stay silent. After training you choose:

- The default is the one-to-many head with NMS. The documentation says that it is usually slightly more accurate.
- With `nms=False` you get the one-to-one head. Its answers need no NMS.

The [paper](https://arxiv.org/abs/2606.03748) still calls the one-to-one head the default. So check which head your version runs, and do not rely on memory.

The paper credits this pair of heads to the earlier YOLOv10. One answer for each object is also the idea of the third family.

## 4. A set: DETR

[DETR](https://arxiv.org/abs/2005.12872) (2020) drops places altogether. It has 100 learned vectors, the **object queries**. Each may name one object in the photo, or say "no object". Their answers have no order. They are a set.

How does a query look at the photo? By **attention**, in three sentences. The query is compared with every cell of the feature map by a dot product, which gives one number for each cell. A softmax turns these numbers into shares that add up to 1. The query then receives the average of the cells, weighted by the shares, so it takes most from the cells that fit it best.

![DETR: a CNN makes features, a transformer encoder mixes them, a decoder turns four object queries into four answers, each a class with a box or 'no object'](../images/detr-figure-2.png)
<sub>Picture: [Figure 2](https://arxiv.org/abs/2005.12872) by Carion et al., [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). Cropped.</sub>

Follow one coloured square from the bottom to its answer: one query, one box.

From left to right:

1. The **backbone**, a CNN, turns the photo into features. A cell does not know its place, so a **positional encoding** is added: numbers that say where the cell lies.
2. In the **encoder**, the cells look at each other. A cell on a boot can learn what stands beside it.
3. In the **decoder**, the queries do two things in every layer. They look at each other, and they look at the cells of the photo.
4. **FFN** is a small network of a few linear layers, the same one for every query. It gives a class and a box, or "no object".

The drawing shows 4 queries, the model has 100.

### Who owns which object?

The outputs have no order, so training needs a rule. DETR takes the **cheapest one-to-one matching**. A cost says how badly an output fits an object: a wrong class and a far box are expensive. Say two outputs and two boots have these costs:

| | Boot 1 | Boot 2 |
|---|---|---|
| Output 1 | 1 | 2 |
| Output 2 | 2 | 5 |

A greedy rule takes the cheapest pair first. It gives boot 1 to output 1 and is left with 5: total 6. Swapping costs 2 + 2 = 4, so the matching swaps. With two outputs you can try both ways. With many, programs use the **Hungarian algorithm**, which finds the cheapest matching without trying them all. Our script tries them all, because it has at most 8 outputs.

Matched outputs are trained on the class and the box of their object. **Every other output must say "no object".**

### Why there are no doubles

Two facts work together:

- **The loss punishes copies.** Say output 7 draws a good box on boot 1, but output 1 owns that boot. Then output 7 was wrong. In a one-to-many detector the same answer would have been right.
- **The queries can settle it.** They see each other in the decoder. If one query takes the left boot, another can notice it and take the right boot, or stay silent. In lesson 5.23 two neighbouring cells had no way to do this.

The paper tests this. It runs NMS on the answers of each decoder layer. After the first layer NMS helps, because the queries had little chance to talk. After the last layers it makes the score slightly *worse*: it deletes right boxes. That is what happened to our boots.

### The price

The paper is open about two weak points:

- **Small objects.** DETR is better than its Faster R-CNN on large objects and worse on small ones. It looks at one coarse map, because a fine one would be too expensive.
- **Training time.** 300 epochs took 3 days on 16 GPUs, and the comparison with Faster R-CNN used 500 epochs. At the start a query looks everywhere a little. Learning where to look takes long.

## 5. Three repairs that made it fast

**First repair: look at few points.** Why was a fine map too expensive? In the encoder every cell looks at every cell. Take a map of 128 by 128:

$$
128 \times 128 = 16{,}384 \text{ cells} \qquad 16{,}384^2 = 268{,}435{,}456 \text{ pairs}
$$

[Deformable DETR](https://arxiv.org/abs/2010.04159) (2020) gives each query a **reference point**. From its own vector, the query works out a few shifts away from this point, and it reads the maps only there. The shifts are learned. The paper uses 4 points on each of 4 maps, for each attention head. For one head:

$$
16{,}384 \times 4 \times 4 = 262{,}144 \text{ reads} \qquad \frac{268{,}435{,}456}{262{,}144} = 1{,}024 \text{ times fewer}
$$

Now fine maps are affordable, and small objects get better. Training gets shorter too, because a query starts near its point and does not have to search the whole photo. The authors report better results than DETR with ten times fewer epochs.

![Full attention looks at every cell. Deformable attention looks at a few learned points around a reference point. RF-DETR joins this with a pretrained vision transformer](../images/detr-repairs.svg)

The query learns where to look, so fine maps become affordable. The upper right grid shows one head on one map.

**Second repair: order the work.** Set detectors were still too costly for live video. [RT-DETR](https://arxiv.org/abs/2304.08069) (2023) looks for the waste in the encoder. It separates two jobs that were done together: cells of one map look at each other, and maps of different size are joined. It also starts the decoder from promising places in the photo instead of from fixed queries. The authors call it the first real-time detector that works without NMS, as far as they know. You can also use fewer decoder layers after training, to trade accuracy for speed.

**Third repair: start from a strong body.** [RF-DETR](https://arxiv.org/abs/2511.09554) (2025) follows the lower row of the picture:

1. The body is a vision transformer ([lesson 5.26](26-vision-transformers.md)) that was already trained without labels, by a method called DINOv2. [Lesson 5.36](../advanced/36-learning-without-labels.md) explains this kind of training. Some of its layers look only inside **windows**, which saves work.
2. A **projector** turns its output into maps of several sizes. This is the neck.
3. A deformable decoder with a few layers reads the maps.
4. The boxes come out without NMS.

Its training has one more trick. Every step uses a randomly chosen size of the model: another picture size, another number of windows, decoder layers or queries. So one training gives many models. Afterwards you try the sizes on your validation photos and keep the one that fits your time limit. Queries with low scores and late decoder layers can be dropped without training again. The authors also report that the DINOv2 weights help clearly on small datasets.

## 6. Which one today?

First the families, with their trade-offs:

| | How an object gets its output | Good | Bad |
|---|---|---|---|
| **One-stage** (YOLO, SSD, RetinaNet, FCOS) | by place, on a dense grid | simple, one pass | many empty places, needs NMS (YOLO26 can do without) |
| **Two-stage** (Faster R-CNN, Mask R-CNN) | a first network proposes regions, a second looks at each again | few empty regions reach stage two, boxes are refined | more parts, more work for each photo, needs NMS |
| **Set-based** (DETR, RT-DETR, RF-DETR) | by the cheapest one-to-one matching | no grid rule, no NMS | the first one was weak on small objects and slow to train; the repairs aim at both |

Then some models that you can load:

| Model | Who owns an object | NMS | Starts from | Licence |
|---|---|---|---|---|
| Faster R-CNN v2 (`torchvision`) | a proposal | yes | a CNN, ResNet-50 | BSD for the code |
| FCOS (`torchvision`) | a place | yes | a CNN, ResNet-50 | BSD for the code |
| [YOLO26](https://github.com/ultralytics/ultralytics/blob/main/docs/en/models/yolo26.md) | a place | by default yes, `nms=False` without | its own CNN | AGPL-3.0, or a paid licence |
| [RF-DETR](https://github.com/roboflow/rf-detr) | a query | no | a pretrained ViT | Apache 2.0 for the package and the sizes Nano to Large |

[Lesson 5.23](23-one-stage-detector.md#9-a-detector-you-did-not-train) has scores and sizes for the first two, and the remark on their weights.

**Read the licence first.** AGPL-3.0 can oblige you to publish the code of your whole product. The YOLO26 page says that this also holds for models you train on your own data, and for private tools inside a company. Ask your company before you use it. For RF-DETR, look at the size you load: detection in Atto, Femto, Pico, XL and 2XL comes under another licence.

"One-stage is fast, two-stage is accurate" is an old rule that the [RetinaNet paper](https://arxiv.org/abs/1708.02002) set out to break. Today the families borrow from each other: YOLO26 trains a one-to-one head like a set detector, and RF-DETR without its decoder is a one-stage detector, as its authors point out. Compare models by measured score and cost on *your* photos, not by family. A useful order:

1. Label a test set of your own photos, with close pairs in it.
2. Take one model from each of two families, with licences that you may use. Train both with the same photos and the same care.
3. Compare AP, the time for one photo on your machine with NMS included, and the missed boots in close pairs.

## 7. The lab: doubles or one box?

**Question.** Two trainings differ only in who may own an object. Does this alone decide whether doubles appear?

**Data.** A shelf is a row of 64 numbers. Each shoe is a low step, 10 to 14 cells wide, with a peak in its middle, and there is noise on top. A shelf holds 1 to 4 shoes. About half of the shelves have a close pair: the second shoe has the same width $w$ and is moved by $w/4$. The overlap is $\frac{3}{4}w$ and the union is $\frac{5}{4}w$, so the IoU is $3/5 = 0.6$, like our boots.

**The network.** `SlotDetector` is a tiny DETR: two convolutions, learned numbers for the place, 8 queries and a decoder of two layers. Each query answers with a score, a centre and a width.

**Two trainings.** Start, data and number of steps are the same for each seed.

- `"one"`: the cheapest matching owns the shoes. All other queries must say "no object".
- `"many"`: in addition, every query whose centre is less than 3 cells from a shoe is right.

This is the whole difference in the code:

```python
owner = torch.full(outputs.shape[:2], -1)                 # -1 is "no object"
if assign == "many":                                      # every query near a shoe is right
    near, which = away.min(dim=-1)
    owner = torch.where(near < 3, which, owner)
chosen, _ = best_matching(cost)                           # and each shoe has at least one owner
```

**Score.** Each answer goes to the shoe that it overlaps most. We count two mistakes: the share of answers that are doubles, and the share of close pairs in which a shoe is missed. Each network is scored without NMS, with NMS at 0.5 and with NMS at 0.7. A score cut that is right for one training may be wrong for the other. So each combination gets its own cut, chosen by F1 on validation shelves. The test shelves are used once.

> Run it yourself: `python code/matching_lab.py lab`

It trains with three seeds and takes about a minute on a laptop's CPU. `python code/matching_lab.py hand` checks the sums of this lesson.

**How to read it:**

- **"many" without NMS has many more doubles than "one" without NMS, for all seeds:** the assignment makes the doubles, not the network.
- **NMS at 0.5 lowers the doubles of "many", but the missed pairs jump up:** this is the boots problem. A limit of 0.7 should lose fewer pairs and leave more doubles.
- **NMS at 0.5 makes "one" worse:** the network had already given one box for each shoe, and NMS deleted right ones, as in the DETR paper. A limit of 0.7 deletes far fewer and can even remove a few leftover doubles.
- **"one" has as many doubles as "many", or misses as many pairs as "many" with NMS:** then one-to-one did not help here. Train longer before you believe it: one-to-one gives fewer right examples and can need more steps.
- **The seeds disagree:** use more seeds.

The lab shows what the assignment does. It does not say which product is better.

## 8. Where it breaks

- **More objects than queries.** A set detector has a fixed number of answers. DETR cannot name more than 100 objects, however clear they are. Count the objects in your fullest photo first. One-to-one heads on a grid have a limit as well: YOLO26 returns at most 1,000 boxes.
- **"No NMS" does not mean "no doubles".** One answer for each object is learned, not guaranteed. Copies can come back on photos unlike the training photos, so look at close pairs and crowds yourself.
- **Old thresholds.** A score of 0.5 from a set detector does not mean the same as 0.5 from a dense one. If you change the model, choose the threshold again on validation photos.
- **Small objects.** They still need fine maps, or a larger input picture.
- **Speed tables.** Some tables leave out the time for NMS, which depends on how many boxes there are. The YOLO26 page says that its times do. Measure the whole way from photo to boxes.

## Exercises

**1. Match by hand.** Two outputs and two objects have the costs [[1, 3], [2, 2]] (one row for each output). What do the greedy rule and the best matching cost?

**2. More places.** A picture of 1,280 by 1,280 goes through strides 8, 16 and 32. How many places are there?

**3. A close pair.** Two boxes are 10 by 10. One is moved by 2 to the right. What is their IoU? Does NMS with a limit of 0.5 delete one?

**4. Too many parcels.** DETR with 100 queries sees a photo with 130 parcels. What happens?

**5. Think.** Your camera shows single shoes, never pairs. Which family do you choose, and why?

<details>
<summary>Answers</summary>

**1.** Both 3. Greedy takes the 1 and is left with 2. The other way costs 3 + 2 = 5. Greedy is not always wrong, but you cannot rely on it.

**2.** The grids have 160, 80 and 40 cells on each side: 25,600 + 6,400 + 1,600 = 33,600.

**3.** The overlap is 8 x 10 = 80 and the union 100 + 100 - 80 = 120, so the IoU is 80/120 = 0.67. That is above 0.5, so yes, it deletes one.

**4.** Each query gives at most one box, so at least 30 parcels are missed. Training longer does not help. You need more queries, or you cut the photo into parts.

**5.** There is no single answer. Without close pairs, NMS does no harm, so the main advantage of a set detector is gone. Compare the measured score, the speed on your machine and the licence. Also ask whether the camera will *always* show single shoes.

</details>

## Check yourself

<details>
<summary>Why can you not take a one-to-many detector and simply switch NMS off?</summary>

In training, several places were told that they are right for the same object. So they all answer. One box for each object has to be part of the training, through a one-to-one assignment.
</details>

## Summary

- A detector has a body, a neck that joins coarse and fine maps, and a head. One-stage, two-stage and set-based detectors answer the same two questions in the head: who owns the object, and what do we do with the background?
- Faster R-CNN filters 21,600 guesses down to 300 proposals, brings each to one size and looks again.
- Giving an object to many places teaches faster but makes doubles, so NMS follows. Giving it to one makes NMS unnecessary.
- DETR matches queries to objects one to one at the lowest total cost. Every other query must say "no object", and the queries see each other.
- Looking at a few learned points, a leaner encoder and a pretrained body made set detectors fast.
- Choose by score, time and licence on your own photos.

**Next: [5.25 Segmentation with a U-Net](25-segmentation.md).** A box around a cat holds a lot of carpet. We go from boxes to a label for every pixel.

## Further reading

- Ren and others, [*Faster R-CNN*](https://arxiv.org/abs/1506.01497) (2015). Section 3 describes the first stage.
- Carion and others, [*End-to-End Object Detection with Transformers*](https://arxiv.org/abs/2005.12872) (2020). Read section 4.3 for what the queries learn.
- Robinson and others, [*RF-DETR*](https://arxiv.org/abs/2511.09554) (2025). Figure 2 shows the full model.
