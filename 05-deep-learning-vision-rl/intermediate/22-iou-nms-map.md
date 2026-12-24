# 5.22 Scoring a Detector: IoU, NMS and mAP

A classifier gives one answer for each photo, so we can count how many answers are right. A **detector** gives a list: this box is a dog, that box is a dog, this one is a cat. The list can be any length, and so can the list of real objects. What does "right" mean now?

We build the score first and the detector second (lesson 5.23). If you cannot work out the score by hand, you cannot tell a better detector from a luckier one.

By the end you will be able to:

- work out how well two boxes overlap, on paper and in code
- remove duplicate boxes, and say when that step deletes a real object
- compute average precision by hand, and explain what mAP averages over
- predict how a change to a detector moves its score, before you run it

**You need:** precision and recall from course 4, tensor broadcasting from [lesson 5.5](../beginner/05-tensors-and-shapes.md). **Time:** about 2 hours with the lab.

The code is [`code/boxes_lab.py`](../code/boxes_lab.py). It needs only PyTorch and NumPy, and no GPU.

## 1. Every dog found, five boxes on each

A photo has 3 dogs. A detector returns 15 boxes: five on each dog, all in good places. How accurate is it?

Accuracy is the share of answers that are right. But the detector was also right about every place where it did *not* draw a box, and there is no limit to how many such places there are. **Detection has no true negatives you can count**, so accuracy does not exist.

Precision and recall do not need them:

- **Recall:** of the real dogs, what share did we find? All 3 of 3, so 1.
- **Precision:** of the boxes we drew, what share is right? It depends on a rule. If every box on a dog counts, precision is 15/15 = 1. If each dog may be claimed once, it is 3/15 = 0.2.

Anyone who counts dogs with this detector gets 15. So the second rule is the useful one: **one box for each object, and every extra box is a mistake.**

## 2. Three ways to write a box

A box is four numbers, in one of three common formats:

| Format | The four numbers | Where you meet it |
|---|---|---|
| `xyxy` | left, top, right, bottom | `torchvision` detectors and operations |
| `xywh` | left, top, width, height | the COCO dataset files and COCO result files |
| `cxcywh` | centre x, centre y, width, height | many networks predict this form inside |

The x axis points right. The y axis points **down**, because pixel rows are counted from the top. So "top" is the smaller y.

The numbers (20, 30, 60, 70) are 40 wide and 40 high as `xyxy`, and 60 wide and 70 high as `xywh`. Both are legal boxes, so a mix-up raises no error. When a detector scores close to zero, first draw five boxes on their photos.

We always use `xyxy`.

## 3. IoU: how well do two boxes agree?

How close is a predicted box to a real one? Distance between the corners is a poor measure: 10 pixels is a small mistake on a bus that fills the photo and a total miss on a bird that is 8 pixels wide.

**Intersection over union** (IoU) has no such problem:

$$
\text{IoU}(A, B) = \frac{\text{area of } A \cap B}{\text{area of } A \cup B}
= \frac{I}{|A| + |B| - I}
$$

$I$ is the shared area. We subtract it once below the line because $|A| + |B|$ counts it twice. IoU is 1 when the boxes are the same and 0 when they do not touch. Enlarging the photo changes nothing.

### Work it out by hand

Three boxes, each 10 by 10, so each has area 100:

- A = (0, 0, 10, 10)
- B = (2, 0, 12, 10)
- C = (5, 5, 15, 15)

The shared part runs from the **larger** left edge to the **smaller** right edge. The same goes for top and bottom.

**A and B.** Across: from 2 to 10, so 8. Down: from 0 to 10, so 10. Shared area 80.

$$
\text{IoU} = \frac{80}{100 + 100 - 80} = 0.667
$$

**A and C.** Across 5 to 10, down 5 to 10. Shared area 25, so $25/175 = 0.143$.

**B and C.** Across 5 to 12, down 5 to 10. Shared area 35, so $35/165 = 0.212$.

### What does 0.5 look like?

The usual limit for "this box is on the object" is an IoU of 0.5. Slide a box of width $w$ sideways by $d$ pixels. The shared width is $w - d$ and the total width is $w + d$, and the height cancels:

$$
\text{IoU} = \frac{w - d}{w + d}
$$

Set this to 0.5 and you get $d = w/3$. So a box may miss by a third of its width and still count. That sounds loose. But see what the same 2 pixel mistake does to objects of different widths:

| Width of the object | 40 | 16 | 8 | 6 |
|---|---|---|---|---|
| IoU after a 2 pixel slide | 0.905 | 0.778 | 0.6 | 0.5 |

For small objects, 0.5 is strict. One more pixel and the 6 pixel object is lost. When a detector does badly on small things, part of the reason is the ruler.

### In code

Broadcasting gives the IoU of every predicted box with every real box:

```python
def iou_matrix(a, b):
    top_left = torch.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    overlap = (bottom_right - top_left).clamp(min=0).prod(dim=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(dim=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(dim=1)
    return overlap / (area_a[:, None] + area_b[None, :] - overlap)
```

The slices have shapes `(N, 1, 2)` and `(1, M, 2)`. Together they give `(N, M, 2)`: one corner for each pair of boxes.

The `clamp(min=0)` matters. For boxes in opposite corners of the photo, both differences are negative, and their product would be a positive area.

## 4. NMS: remove the copies

A detector draws five boxes on one dog because many places in the network look at the same dog, and each makes its own guess. **Non-maximum suppression** (NMS) cleans up afterwards:

1. Take the box with the highest score. Keep it.
2. Delete every remaining box whose IoU with it is above a limit.
3. Repeat with what is left.

Use the boxes from section 3 with scores A 0.9, B 0.8, C 0.7, and a limit of 0.5.

- Keep A. Its IoU with B is 0.667, above the limit, so B goes. Its IoU with C is 0.143, so C stays.
- Keep C. Nothing is left. The result is A and C.

```python
def nms(boxes, scores, iou_threshold=0.5):
    order = scores.argsort(descending=True, stable=True)
    keep = []
    while len(order) > 0:
        best, rest = order[0], order[1:]
        keep.append(int(best))
        overlap = iou_matrix(boxes[best][None], boxes[rest])[0]
        order = rest[overlap <= iou_threshold]
    return torch.tensor(keep, dtype=torch.int64)
```

NMS runs **for each class separately**. A person on a horse gives two boxes that overlap a lot, and both are right.

### NMS can delete a real object

NMS assumes that two boxes with a large overlap show the same object. In a crowd that is false. Suppose A and B from our example are two real dogs, one behind the other. Their true boxes have an IoU of 0.667. A perfect detector returns both, and NMS at 0.5 throws one away.

Raise the limit to 0.7 and both dogs survive. So does every duplicate with an IoU below 0.7. **No limit is right for both cases**, because NMS sees only boxes and scores, never the photo. Three ways out:

- Choose the limit on validation photos that include crowds.
- **[Soft-NMS](https://arxiv.org/abs/1704.04503)** lowers the score of an overlapping box instead of deleting it. The second dog slides down the list but does not vanish.
- Train the network to give one box for each object, so that NMS is not needed. DETR does this (lesson [5-NEW-1](NEW-1-detector-families.md)).

## 5. Which boxes are hits?

Before we can count, each box must be marked as a **hit** or a **miss**. The rule used by the [COCO evaluation code](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py), for one photo and one class:

1. Go through the predicted boxes, highest score first.
2. Give each box the real object it overlaps most, among those **not yet taken**.
3. If that IoU reaches the limit, it is a hit and the object is taken. If not, it is a miss.

The order matters. Say one dog has two boxes: score 0.9 with IoU 0.62, and score 0.8 with IoU 0.96. At a limit of 0.5, the first box takes the dog. The second box is much better placed and still counts as a miss, because the dog is gone. In the code, `match` sets a taken object's column to -1, so no later box can win it:

```python
for i in scores.argsort(descending=True, stable=True):
    value, j = overlap[i].max(dim=0)
    if value >= iou_threshold:
        hits[i] = True
        overlap[:, j] = -1.0          # this object is taken
```

## 6. Average precision

Each box has a score. Where do we cut? A high cut keeps few boxes, with good precision and poor recall. A low cut does the opposite. Two detectors compared at one cut can swap places at another. So we do not choose. We sort **all** boxes of one class, from all photos together, by score. Then we walk down the list and write down precision and recall after each box. **Average precision** (AP) is the area under that curve.

### By hand

A test set has 4 real dogs. The detector returns 5 boxes. After matching, in order of score: hit, miss, hit, hit, miss.

| Box | Result | Hits so far | Precision | Recall |
|---|---|---|---|---|
| 1 | hit | 1 | 1/1 = 1 | 1/4 = 0.25 |
| 2 | miss | 1 | 1/2 = 0.5 | 0.25 |
| 3 | hit | 2 | 2/3 = 0.667 | 0.5 |
| 4 | hit | 3 | 3/4 = 0.75 | 0.75 |
| 5 | miss | 3 | 3/5 = 0.6 | 0.75 |

Recall can only rise. Precision jumps up and down. At box 3, precision is 0.667 and recall 0.5. One box further, both are 0.75, so nobody would stop at box 3. So we replace each precision with the best one at that recall *or any higher recall*. This is called the **envelope**.

- Recall from 0 to 0.25: best precision 1
- Recall from 0.25 to 0.75: best precision 0.75
- Recall above 0.75: never reached, so 0

![Precision against recall for the five boxes, with the envelope and the area under it](../images/precision-recall.svg)

The area is three strips and one that is empty:

$$
\text{AP} = 0.25 \times 1 + 0.25 \times 0.75 + 0.25 \times 0.75 + 0.25 \times 0 = 0.625
$$

There is a shorter way. Recall rises only at hits, and each hit raises it by $1/n$, with $n$ real objects. So

$$
\text{AP} = \frac{1}{n} \sum_{\text{hits}} \text{(envelope precision at that hit)}
$$

Here that is $(1 + 0.75 + 0.75)/4 = 0.625$. **Each real object gives one share.** A found object earns up to 1, less if misses stand above it in the list. A lost object earns 0.

### The 101-point rule

COCO does not take the exact area. It reads the envelope at 101 recall values, 0, 0.01, 0.02, up to 1, and averages them. For our example:

- 0 to 0.25 is 26 points with precision 1
- 0.26 to 0.75 is 50 points with precision 0.75
- 0.76 to 1 is 25 points with 0

$$
\frac{26 \times 1 + 50 \times 0.75}{101} = \frac{63.5}{101} = 0.629
$$

Close to 0.625 but not equal. Do not compare an AP from one program with an AP from another unless both use the same rule.

### In code

```python
order = np.argsort(-scores, kind="stable")
hits = hits[order]
found = np.cumsum(hits)
precision = found / np.arange(1, len(hits) + 1)
recall = found / n_truth
envelope = np.maximum.accumulate(precision[::-1])[::-1]
```

The last line is the envelope: flip the list, take the running maximum, flip it back. The exact area is then `envelope[hits].sum() / n_truth`, the short formula above. For the COCO rule, `np.searchsorted` finds where recall first reaches each of the 101 values.

## 7. From AP to mAP

One AP belongs to one class and one IoU limit. Two averages remain.

**Over classes.** Take the plain mean of the APs. A class with 20 objects counts as much as one with 20,000. That stops a detector from hiding a rare class, but the rare class also has the shakiest AP.

**Over IoU limits.** At a limit of 0.5, a sloppy box and a perfect one earn the same. So COCO repeats everything at ten limits, 0.50, 0.55, up to 0.95, and averages. Take a photo with one dog and one box with IoU 0.72. It is a hit at 0.50 to 0.70 and a miss at the other five, so the mean AP is 0.5.

The names are confusing, because [COCO writes AP for the average over classes as well](https://cocodataset.org/#detection-eval) (checked 2026-12-23):

| You read | It means |
|---|---|
| AP50 or mAP@0.5 | mean over classes, IoU limit 0.5 |
| AP75 | mean over classes, IoU limit 0.75 |
| AP, mAP or mAP@[.5:.95] | mean over classes **and** ten limits |

AP50 is the most forgiving of the three. If somebody quotes "mAP 0.6", ask which one before you compare.

COCO also reports small, medium and large objects apart (below $32^2$ pixels, up to $96^2$, and above). The average can hide a detector that finds nothing small.

## 8. What AP does not tell you

**It does not say where to cut.** Your product needs one cut. Choose it on validation photos, from what a miss and a false alarm cost you: lesson 4.11 (Scores, thresholds and rare classes). Report precision and recall at that cut next to AP.

**It sees only the order of the scores.** A detector whose "0.9" is right half of the time can still have a high AP. If someone will read the score as a chance, check it as in lesson 4.12 (Can you trust the probability?).

**It hides low-scored rubbish.** Misses that stand below the last hit cost nothing, as box 5 shows. Take it away and AP is still 0.625. That is why detectors are scored with a very low cut.

**It is only as good as the labels.** An unlabelled dog turns a correct box into a miss. Read the highest-scored misses first.

**It is one number from one test set.** To compare two detectors, score both on the same photos. Then bootstrap the difference, as in [lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). Draw whole photos, not boxes, since the boxes in one photo belong together, and work out both APs again on each draw.

## 9. The lab: predict, then run

The script invents a detector. It places one to four objects on each of 200 empty pictures. The pretend detector finds each object with a chance of 85%, with corners a few pixels off, and sometimes adds a box on nothing. We chose these settings, so the size of AP means nothing here. Only the **changes** matter.

Before you run it, write down for each change: does AP50 go up, go down or stay? And AP75?

1. Halve every score.
2. Copy every box. Put all copies at the very end of the list.
3. Copy every box. Put each copy just after its original.
4. The same as 3, then NMS at 0.5.
5. Move every box 4 pixels to the right.
6. Drop the lower half of the boxes by score.
7. Give every box a random score.
8. Add one empty box with score 1 to each picture.

> Run it yourself: `python code/boxes_lab.py`

<details>
<summary>How to reason about each one</summary>

**1. The same.** The order did not change.

**2. The same.** Each copy finds its object taken, so it is a miss, but it stands below every hit. Five boxes on each dog, and AP does not notice. The user does.

**3. Down a lot.** Now half of the boxes above any hit are copies, so precision is close to half of what it was, and AP with it.

**4. About where it was.** NMS removes the copies. It may also remove an empty box that overlaps a better one.

**5. Down, and more at AP75.** For a 27 pixel object a slide of 4 gives $23/31 = 0.74$. That passes at 0.5 and fails at 0.75, before we count the detector's own errors.

**6. Down or the same, never up.** The dropped boxes were at the end of the list. Their hits raised recall, and their misses cost the boxes above them nothing.

**7. Usually down.** The boxes are as good as before, but the order is lost. If AP hardly moves, the scores carried little information to begin with.

**8. Down.** The new misses stand above everything, so they lower precision at every hit.

</details>

If a row surprises you, take three pictures, write down the sorted hits and misses, and use the short formula from section 6.

## 10. The tools people use

**Boxes and NMS: `torchvision.ops`.** [`box_iou`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.box_iou.html) and [`nms`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.nms.html) do what ours do, in compiled code. [`batched_nms`](https://docs.pytorch.org/vision/stable/generated/torchvision.ops.batched_nms.html) also takes a class number for each box and treats the classes apart. With tied scores, the CPU and the GPU may keep different boxes, so tests should avoid ties, as ours does.

> Run it yourself: `python code/boxes_lab.py --check`

This needs `torchvision`. It compares both functions on 100 sets of 60 random boxes. Expect an IoU gap the size of rounding, and the same kept boxes in every round.

**AP: `pycocotools`.** `torchvision.ops` has no AP. The [`pycocotools`](https://pypi.org/project/pycocotools/) package holds the reference COCO code. It reads your labels and your results from JSON files:

```python
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

truth = COCO("labels.json")
found = truth.loadRes("results.json")     # image_id, category_id, bbox, score
run = COCOeval(truth, found, iouType="bbox")
run.evaluate()
run.accumulate()
run.summarize()                           # the 12 COCO numbers
```

Two traps: the `bbox` in both files is `xywh`, and `iouType` is `"segm"` by default, which scores masks, not boxes. Use this code for any number you publish. Use your own to see which boxes were hits.

## Exercises

**1. IoU by hand.** P = (0, 0, 20, 10) and Q = (10, 0, 30, 10). What is the IoU? If P is the truth, is Q a hit at 0.5?

**2. AP by hand.** 3 real objects. In order of score: hit, hit, miss, miss, hit. Work out the exact AP.

**3. Five boxes on each dog.** Three dogs, five good boxes on each. The list is sorted like this: all five of dog 1, all five of dog 2, all five of dog 3. What is the exact AP? What would it be if the first box of each dog came before all copies?

**4. Two boxes, one dog.** Use the example in section 5: score 0.9 with IoU 0.62, then score 0.8 with IoU 0.96. Work out AP (exact area) at limits 0.5 and 0.75, then the average over the ten limits.

**5. Code.** Write `soft_nms(boxes, scores, drop)`. Take the best box, multiply every other score by $1 - \text{IoU}$ with it if the IoU is above 0.5, and repeat. Remove a box when its score falls below `drop`. What happens to A, B and C?

<details>
<summary>Answers</summary>

**1.** Shared: 10 across, 10 down, so 100. Union: 200 + 200 - 100 = 300. IoU = 0.333. A miss, although half of the object is covered.

**2.** Precision at the hits: 1, 1, 3/5 = 0.6. The envelope does not change them. AP = (1 + 1 + 0.6)/3 = 0.867.

**3.** Hits are at places 1, 6 and 11. Precision there: 1, 2/6 = 0.333, 3/11 = 0.273. AP = 1.606/3 = 0.535. With the first boxes in front, the hits are at places 1, 2 and 3, and AP is 1.

**4.** At 0.5 the first box is a hit, so AP is 1. At 0.75 the first box is a miss and the second takes the dog: precision 1/2 at the only hit, so AP is 0.5. The first box passes at 0.50, 0.55 and 0.60, which gives 1 three times. At the other seven limits, 0.65 to 0.95, only the second passes, which gives 0.5 seven times. The mean is (3 + 3.5)/10 = 0.65.

**5.** A stays at 0.9. B becomes 0.8 x (1 - 0.667) = 0.267. C stays at 0.7, because its IoU is below 0.5. The order is now A, C, B. With `drop` at 0.2, B survives.

</details>

## Check yourself

<details>
<summary>AP50 is high and AP75 is low. What do you fix?</summary>

The box positions and sizes, not the class scores. The detector finds the objects but places the boxes loosely. Check for small objects too, where a shift of two pixels is enough.
</details>

<details>
<summary>Someone raises the score cut from 0.05 to 0.5 before evaluation, and AP falls. Is the detector worse?</summary>

No. The boxes that were cut held some hits, and recall now stops earlier. Score with a low cut, and choose the cut for users separately.
</details>

## Summary

- IoU is shared area over total area. It does not depend on the size of the photo, but the same error in pixels hurts small objects more.
- NMS keeps the best box and deletes those that overlap it. It fails when real objects overlap.
- A hit is the highest-scored box that takes a free object with enough IoU. Every further box on that object is a miss.
- AP is one share for each real object: the envelope precision at its hit, or 0 if it is never found. mAP averages over classes, and often over ten IoU limits.
- AP depends only on the order of the scores. It does not choose your cut.

**Next: [5.23 Build a One-Stage Detector](23-one-stage-detector.md).** We build a network that draws the boxes, and meet its main problem: nearly all of the picture is empty.

## Further reading

- [COCO detection evaluation](https://cocodataset.org/#detection-eval). The official rules, one page.
- Rezatofighi and others, [*Generalized Intersection over Union*](https://arxiv.org/abs/1902.09630) (2019). What to do when two boxes do not touch and IoU is 0 whatever the distance.
