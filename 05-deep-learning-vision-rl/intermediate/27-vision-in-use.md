# 5.27 A Vision Model in Use

Suppose a classifier names 91 of 100 test pictures correctly. On its first morning above a real table it gets 60 of 100 right. Nobody has touched the weights. What do you look at first?

It is not bad luck. The 95% range around 60 of 100 is about ±10 points, and 91 is far outside. Something is different. It may be the program, the camera, the light, the speed, or the mix of things on the table. Each has its own check, and most take minutes. Training again takes longer and may repair the wrong thing.

By the end you will be able to:

- prove that the live program feeds the network the same numbers as the training program did
- fit a wide picture into a square network, and bring its boxes back
- work out whether the camera can see what you ask for, and whether the program keeps up
- split a score by slice, and predict it for another mix
- choose which pictures to keep and label, without spoiling your test

**You need:** a trained classifier ([5.9](../beginner/09-small-cnn.md)), boxes ([5.22](22-iou-nms-map.md)), the order of checks from [5.18](18-broken-training.md), and the paired range of lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). **Time:** about 2.5 hours, plus one short training run.

The code is in [`code/vision_use_lab.py`](../code/vision_use_lab.py). Its sums have been checked, and its lab has only been tried with made-up pictures, so this lesson shows no scores.

> Run it yourself: `python code/vision_use_lab.py hand` checks the sums of this lesson. It downloads nothing.

**The example.** We use the returns desk, an invented clothes shop. Parcels come back, a camera hangs above a table, and a program names each item: T-shirt, trousers, bag, ankle boot and so on, ten names in all. About 200 items come on a normal day.

## 1. Same weights, other numbers

Before you blame the world, compare the pixels. A network never sees "a photo". It sees a tensor, and two programs can make two different tensors from one file.

*By hand.* One pixel is red: (200, 30, 30). The training program reads it as red, green, blue. The live program uses OpenCV, which [stores colours in the order blue, green, red](https://github.com/opencv/opencv/blob/4.x/modules/imgcodecs/include/opencv2/imgcodecs.hpp) (checked 24 December 2026). It hands you (30, 30, 200). Now both are prepared for a pretrained ResNet-18. Its [weights expect](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) values from 0 to 1, then a mean of 0.485 and a spread of 0.229 for the first channel:

$$
\frac{200/255 - 0.485}{0.229} = 1.31 \qquad \frac{30/255 - 0.485}{0.229} = -1.60
$$

No error appears, because both are legal numbers.

**The test is short.** Save one picture from the live camera as a file. Send this file through the training program and through the live program. Stop both just before the first layer, and compare:

```python
gap = (from_training - from_live).abs()
print(from_training.shape, from_live.shape, gap.max())
print(from_training.mean(dim=(1, 2)), from_live.mean(dim=(1, 2)))     # one mean for each colour
```

| What you see | The usual suspect |
|---|---|
| The first and the third mean have roughly changed places, the second is equal | colour order |
| One tensor holds numbers in the hundreds | 0 to 255 in one program, 0 to 1 in the other |
| Height and width are swapped, or the picture lies on its side | the turn note of the photo, see below |
| Small gaps, mostly at edges | another way to resize |

**The turn note.** Many cameras store a photo lying on its side, together with a small note that says "turn me". It is part of the hidden EXIF data. OpenCV normally follows it. In Pillow you ask for it with [`ImageOps.exif_transpose`](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html). So one file can stand upright in one program and lie down in the other.

If the two tensors do not agree, repair that first. If they do, you may look at the world. Lesson [10.14](../../10-mlops/intermediate/14-training-serving-skew.md) shows the same illness in tables, and how to turn this comparison into an automatic check.

## 2. Fit a wide picture into a square, and come back

A camera gives 1280 x 720 pixels. Your detector wants 640 x 640. There are three ways:

- **Squeeze** it. Every circle becomes an oval, and shoes get narrow.
- **Crop** the middle. The shapes stay right, and the sides are gone.
- **Shrink it evenly and fill the rest with grey bars.** This is called a **letterbox**. Everything is there, only smaller.

*By hand.* The scale is the smaller of $640/1280 = 0.5$ and $640/720 = 0.89$, so 0.5. The picture becomes 640 x 360. Then $640 - 360 = 280$ rows are left: 140 grey rows above and 140 below.

The network finds a bag in the square at (100, 200, 300, 400), as left, top, right, bottom. Where is it in the camera picture? Go back in the opposite order: first take off the bars, then divide by the scale.

$$
x: \frac{100}{0.5} = 200 \ \text{ to } \ \frac{300}{0.5} = 600 \qquad
y: \frac{200 - 140}{0.5} = 120 \ \text{ to } \ \frac{400 - 140}{0.5} = 520
$$

![A wide picture is scaled into a square with grey bars, and the box is brought back](../images/letterbox-and-back.svg)

If you forget the bars, y runs from 400 to 800. The picture has only 720 rows. So when boxes are right from left to right and too low, suspect forgotten bars.

```python
def letterbox(image, size, grey=0.5):
    height, width = image.shape[-2:]
    scale = min(size / width, size / height)
    new_width, new_height = round(width * scale), round(height * scale)
    small = F.interpolate(image[None], size=(new_height, new_width), mode="bilinear", antialias=True)[0]
    left, top = (size - new_width) // 2, (size - new_height) // 2
    square = torch.full((image.shape[0], size, size), grey)
    square[:, top:top + new_height, left:left + new_width] = small
    return square, scale, (left, top)
```

Keep the scale and the bars next to the picture, because `box_back` in the script needs both. And use the same way of fitting in training. A network that never saw grey bars may find something in them.

## 3. Can the camera see it at all?

The shop asks: "Can it also tell us whether a button is missing?" Before you train anything, do a sum.

*By hand.* The picture shows 1.6 m of the table and is 640 pixels wide. One pixel is $1600/640 = 2.5$ mm. A button of 10 mm covers 4 pixels. If the classifier shrinks the picture to 224, one pixel is $1600/224 = 7.1$ mm, and the button covers 1.4 pixels. **No network finds what is not there.**

How many pixels do you need? Shrink a few sharp photos step by step, until *you* cannot answer the question any more. Suppose that is below 12 pixels for a button. Then one pixel may cover $10/12 = 0.83$ mm, and the picture needs $1600/0.83 = 1920$ pixels across.

| Choice | Price |
|---|---|
| Hang the camera lower | it sees less of the table |
| A second camera, only for details | a second thing that gets dirty, moves and fails |
| Cut the picture into **tiles** | one run for each tile, and boxes to join |

For tiles, count first. A picture of 1920 x 1080 in squares of 640 needs 3 across and, since $1080/640 = 1.7$, 2 down. That is six runs in place of one. But the 3 across only touch, and a button on a cut is two half buttons. So let the tiles overlap by at least the size of the thing you look for. Then you need 4 across, which makes eight runs. NMS (5.22) removes the copies in the overlap.

## 4. The time budget

The program should show the name while the item still lies there. The camera sends ten pictures a second, so there are 100 ms for each. Suppose the parts take:

| Read | Prepare | Network | Afterwards | Together |
|---|---|---|---|---|
| 8 ms | 12 ms | 60 ms | 10 ms | 90 ms |

It fits. Then the shop puts the program on a cheaper computer, and the work takes 130 ms.

*By hand.* After one minute, 600 pictures have come. The program has finished $60{,}000/130 = 461$ of them. So 139 are waiting. Picture 461 was taken at second 46, so **the newest answer on the screen is 14 seconds old.** And an item that is put down now has to wait until the queue is done: $139 \times 0.13 = 18$ seconds.

**Nothing crashed.** Each answer may even be right, for an item that has already left the table. The staff will say "it calls everything by the wrong name". The delay grows as long as the camera runs, so a short test hardly shows it.

> Run it yourself: `python code/vision_use_lab.py queue`. `queue_age` plays this queue. Read the two ages on each line, every picture in order and newest only. Which one grows with the time, and when? The last line times `SmallCNN` on your own CPU.

Three cures, and what they cost:

1. **Keep only the newest picture.** When the program is free, it takes the latest one and drops the others. An answer is then at most $100 + 130 = 230$ ms old when it appears. You lose pictures. To name an item that does not matter. To count things on a fast belt it does.
2. **Join pictures into a batch.** Four cameras in one batch usually cost less than four single runs. But the first picture has to wait for the last.
3. **Do less.** A smaller network, a smaller input, or weights with fewer bits (lesson [6.28](../../06-llms-from-scratch/intermediate/28-quantised-inference.md) explains how). Each can cost accuracy, so score it again, slice by slice.

**Measure the slow ones.** Suppose 90 of 100 pictures take 70 ms and 10 take 170. The mean is 80 ms, and everything looks fine. So report the **95th percentile**, a time that at least 95 of 100 pictures keep to. Here it is 170 ms. Leave out the first runs, and wait for the GPU before you look at the clock (lesson [5.20](20-faster-training.md)). And measure on the computer of the shop, with reading and preparing included.

## 5. One score hides the bad corner

Suppose you have 1,000 test pictures from the desk. In daylight there are 900, and 94% of the answers are right. In the evening there are 100, and 70% are right.

$$
0.9 \times 0.94 + 0.1 \times 0.70 = 0.916
$$

In winter it gets dark early, and half of the pictures are evening pictures:

$$
0.5 \times 0.94 + 0.5 \times 0.70 = 0.82
$$

**The model did not change. The mix did.**

So do two things. Give each **slice**, a part of the pictures that you can name, its own score. And work out the total with the shares of the real desk, not with those of the test set.

Name the slices before you look at the scores: day and evening, dark and light clothes, each class. Always write the count next to the score. For 70 of 100 evening pictures the range is ±9 points.

## 6. A new camera

On a Tuesday somebody replaces the camera. It hangs a little higher, and the picture is brighter and sharper. People like it better. For the network it is another world.

Nobody may tell you. So build two cheap alarms.

**Ten reference items.** Keep ten items in a box, with known names, chosen so that the model names them well. Every morning somebody lays them under the camera. If each of them fails with a chance of 5%, how often are three or more of ten wrong by luck?

$$
1 - (0.95^{10} + 10 \times 0.05 \times 0.95^9 + 45 \times 0.05^2 \times 0.95^8) = 0.012
$$

About once in 87 mornings. So after three wrong answers, look at the camera before the shop opens. Write down the shares of the answers too, because they can sink before an answer flips. The box tests the camera and the light. It does not test the new winter collection.

**Two numbers for each day.** Log the mean brightness of the pictures, and the share of answers that were "not sure". Neither needs a label. Lesson [10.24](../../10-mlops/intermediate/24-drift.md) compares such numbers with last month.

**The shape of the change tells you where to look.** A step at one moment points to something that somebody did: a release, a camera, a lamp. A slow slope points to dust, the season, or other clothes. So keep a diary of every change to the table and the program, with the time.

## 7. The loop that makes it better

Which pictures do you keep and label? Suppose somebody has time for 40 labels a day. At 10 seconds each that is 400 seconds, about 7 minutes. Split them:

- **20 at random.** They *measure*. After five days you have 100, and a score near 90% has a range of about ±6 points.
- **20 with the lowest top share.** The top share is the chance that the model gives its own answer. These pictures *teach*, because the model hesitates there.

`pick_to_label` draws the random ones **first**, from all pictures. The other way round, the "random" ones would come from the easier rest, and score too well.

**Never measure on the unsure ones.** They were picked because they are hard, so their score says nothing about a normal day. Lesson [10.15](../../10-mlops/intermediate/15-labels.md) works out how large that mistake can be.

**Corrections by the staff** are a gift with a slant. They contain the mistakes that somebody noticed. A sandal called "bag" is noticed. A shirt called "T-shirt" may not be. Use corrections for training, never as a score. If the truth comes only weeks later, see lesson [10.25](../../10-mlops/intermediate/25-late-labels.md).

**Keep the old test set and add a new one from the desk.** The old one shows what you broke, the new one what you repaired. As in 5.26, neighbouring pictures of one item are copies, so all pictures of one item belong on one side. If the model will go to other desks, keep one desk out of training and test on it.

**Pictures of a work place show the people who work there.** You need the item, not the hands, the face or the name badge. Point the camera at the table only, store the crop around the item, and drop everything else. Give each stored picture a reason and an end date. Find out what the law asks *before* you save the first one, and tell the staff.

## 8. What you hand over

Weights alone are not a vision system. Hand over a package:

- the weights, with a version
- the preparation of the picture: size, bars or crop, colour order, scale
- the names of the classes, in the order of the outputs
- the limit for "not sure", and the mix of pictures it was chosen on
- the reference items, the test pictures, and the score of each slice
- a list of what nobody tested

Put as much of the preparation as you can **inside the model**, as `BreedNet` ([5.10](../beginner/10-transfer-learning.md)) does with the mean and the spread. They are saved with the weights, so nobody can forget them. The rest should be one function that training and the live program both import.

Other lessons own the next steps: another format or a small device, with proof that the numbers stay the same ([7.38](../../07-llm-applications/advanced/38-export-and-small-devices.md)), a service that stops cleanly ([9.7](../../09-cloud-kubernetes/beginner/07-running-a-service.md)), and a new version on a small part of the traffic, with a way back ([9.23](../../09-cloud-kubernetes/intermediate/23-serving-on-kubernetes.md)).

## 9. Lab: seven new cameras

`change_camera` fakes a new camera. It changes finished pictures in seven ways: `darker`, `blur`, `shift`, `turn`, `zoom`, `noise` and `lamp`, where one half of the table gets dark.

The lab trains `SmallCNN` on 10,000 Fashion-MNIST pictures. Then it scores the same 2,000 test pictures as they are and under each change. The difference gets a paired range.

**First write down** which three changes you expect to hurt most, and why. `SmallCNN` lets many small windows vote (5.9). Which changes alter what a window sees, and which only move it?

> Run it yourself: `python code/vision_use_lab.py camera --quick` to see that it works, then `python code/vision_use_lab.py camera`

**How to read it.** Start with the plain score. If it is close to 0.10, the model learned nothing, and the rest means nothing. Then sort the changes into four groups:

| What you see | Where the cure belongs |
|---|---|
| It hurts, and you can undo it (dark, turned by a known angle) | the preparation. The last two rows, "dark, stretched" and "turned back", show how much comes back |
| It hurts, and the information is gone (strong blur, much noise) | the hardware: focus, light, lens. More training helps a little at best |
| It hurts because training never showed it (shift, zoom, turned by any angle) | augmentation ([5.10](../beginner/10-transfer-learning.md)), or real pictures from the new camera |
| The range contains zero | nowhere. Spend your time on another row |

Look at the weakest class in each row too. A small fall in the total can be a collapse of one class.

**Now try one cure.** `--cure` trains a second model that sees half of its batches under this change, each by a random amount:

> Run it yourself: `python code/vision_use_lab.py camera --cure turn`

Read the last two lines: second model minus first, on plain and on turned pictures. If it wins on the turned pictures and the range on the plain ones contains zero, the cure looks good. If it loses on the plain ones, the change must be frequent enough to be worth that. If it wins nowhere, the network may be too small for both jobs, or the training too short.

One seed is one training run, so repeat with `--seed 1` and `--seed 2` before you believe a small gain. And a real camera changes several things at once. The lab teaches you to sort causes. It does not tell you how your camera will behave.

## 10. Where it breaks

- **Testing on the pictures that the old camera liked.** If the old system saved only pictures on which it was sure, your test set has no hard ones.
- **Training on corrections only.** The model may forget the normal day. Mix them with old pictures and random new ones.
- **A limit for "not sure" from the old mix.** With more evening pictures its promise no longer holds. Check it again after each change of camera, mix or model.
- **Two programs that prepare pictures.** Sooner or later somebody improves only one of them.

## Exercises

**1. By hand.** A camera gives 1920 x 1080, the network wants 640 x 640. What are the scale, the new size and the bars? The network reports a box whose top is at y = 100. What do you think of it?

**2. By hand.** A picture comes every 200 ms, and the work takes 250 ms. Nothing is dropped. After 2 minutes, how many pictures wait? How old is the newest answer? How long does an item wait that is put down now?

**3. By hand.** The scores by slice are: shoes 0.96, bags 0.90, coats 0.75. This week the shares are 60%, 30% and 10%, next week 20%, 20% and 60%. What are the two totals? Is the model worse next week?

**4. Decide.** Since Tuesday at 14:00 the live program is worse for all classes, by about the same amount. Have the clothes changed, or the program?

**5. Harder.** The staff correct only what they notice. Suppose they notice half of the mistakes. On a day with 200 items there are 8 corrections. What do you know about the accuracy, and how would you find out more?

<details>
<summary>Answers</summary>

**1.** The scale is $640/1920 = 1/3$. The size is 640 x 360, with 140 grey rows above and below. A top at y = 100 lies inside the upper bar, where there is no picture. The box is wrong, or the live program uses other bars than you think. If many boxes do this, suspect the bars.

**2.** 600 pictures came, and $120{,}000/250 = 480$ are done, so 120 wait. The newest answer belongs to picture 480, taken 24 seconds ago ($120 \times 0.2$). An item that is put down now waits $120 \times 0.25 = 30$ seconds.

**3.** $0.6 \times 0.96 + 0.3 \times 0.90 + 0.1 \times 0.75 = 0.921$, and $0.2 \times 0.96 + 0.2 \times 0.90 + 0.6 \times 0.75 = 0.822$. The model is the same. It was always weak on coats, and now there are more.

**4.** Probably the program or the camera. A step at one moment, equal for all classes, points to something that somebody did. Customers do not change their returns at 14:00. Check the diary, then run the comparison of section 1.

**5.** There were at least 8 mistakes, so at most 96% were right. If half are noticed, there were about 16, and 92% were right. But "half" is a guess, and it differs by class. To know it, label a random sample of the items, also those that nobody corrected.
</details>

## Check yourself

<details>
<summary>All boxes are too low, but right from left to right. What was forgotten?</summary>

The grey bars above the picture. Subtract them before you divide by the scale.
</details>

<details>
<summary>The program needs 130 ms for each picture, and one comes every 100 ms. Why does a short test look fine?</summary>

The queue starts empty and grows a little with each picture. After ten seconds the delay is small, after an hour it is many minutes. Drop old pictures, or make the work shorter than the gap.
</details>

<details>
<summary>Why do you label 20 random pictures if the unsure ones teach more?</summary>

The random ones are the only fair measure of a normal day. The unsure ones were chosen because they are hard.
</details>

<details>
<summary>In the lab, a change hurts and nothing in the preparation can undo it. Name two cures.</summary>

If the information is still in the picture, augmentation or real pictures from the new camera. If it is gone, as with strong blur, better light, focus or a better camera.
</details>

## Summary

- Compare the pixels first. Colour order, scale, resizing and the turn note raise no error.
- A letterbox keeps shapes right. To bring a box back, take off the bars, then divide by the scale.
- Work out millimetres per pixel before you train, and milliseconds per picture before you ship.
- A total depends on the mix. Score each slice, and weigh the slices as the real desk does.
- Random pictures measure, unsure pictures teach, and corrections show only what somebody noticed.

**Next: [5.28 Project 4: A Pet Photo Inspector](28-project-pet-inspector.md).** You know what goes wrong between a test score and a working camera. In the project you build a tool that can say "not sure".

## Further reading

- Hendrycks and Dietterich, [*Benchmarking Neural Network Robustness to Common Corruptions and Perturbations*](https://arxiv.org/abs/1903.12261) (2019). Everyday damage to pictures as a test.
- Koh, Sagawa and others, [*WILDS: A Benchmark of in-the-Wild Distribution Shifts*](https://arxiv.org/abs/2012.07421) (2020). Ten data sets in which the test comes from other hospitals, cameras or places than the training.
