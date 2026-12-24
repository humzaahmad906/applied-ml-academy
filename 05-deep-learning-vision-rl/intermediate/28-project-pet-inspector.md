# 5.28 Project 4: A Pet Photo Inspector

An animal shelter wants to sort its photos. Somebody uploads a picture, and the program should name the breed. The first version always answers. It names a breed for a blurred cat behind a curtain, and for a photo of an empty sofa. These answers look the same as the good ones, so the staff soon stop believing any of them.

In this project you build a better version. It names the breed, draws the outline of the animal, and says "not sure" when it should. On the way you answer a question that many people settle by feeling: **does it help to remove the background first?**

**You need:** lessons [5.10](../beginner/10-transfer-learning.md) (transfer learning) and [5.24](24-segmentation.md) (U-Net). Lesson [5.27](27-vision-in-use.md) helps you to think about its use. **Time:** about two days, most of it waiting and reading errors.

The code is in [`code/project_pets/inspector.py`](../code/project_pets/inspector.py). It has not been run on the photos yet, so this lesson shows no scores. The report in step 7 is a blank form.

## The task

**In:** one photo.

**Out:** a mask of the pet, and one of three answers: a breed, "not sure" with the three closest breeds, or "not sure: I see no pet".

| Piece | From | Job here |
|---|---|---|
| `UNet`, `mask_scores` | [5.24](24-segmentation.md) | draw the mask and score it |
| `BreedNet`, `breed_split` | [5.10](../beginner/10-transfer-learning.md) | name the breed, split the photos |
| `fit`, checkpoints | [5.6](../beginner/06-training-loop.md) | train |
| `risk_and_share`, `choose_threshold`, `grad_cam`, `pixel_saliency` | new | "not sure", and looking at errors |

The data is the Oxford-IIIT Pet set again: 37 breeds, with a mask for each photo.

## Step 1: Write down the question and the pass mark

Why might the background matter? If most photos of one breed were taken on grass and most of another on a sofa, a model can use the grass. It will score well here and fail in a shelter where every photo has the same grey wall. Cutting out the pet removes this shortcut.

It can also do harm. The mask may cut off an ear. And the background can hold honest help, such as the size of the animal next to a chair.

So we compare three systems:

![The three systems: full photo, predicted mask, true mask](../images/three-systems.svg)

- **full**: the whole photo goes to breed model A. This is the baseline.
- **predicted**: the U-Net draws a mask, everything outside is painted in one colour, and breed model B sees only the pet.
- **true**: the same as "predicted", but with the mask that a person drew.

**You cannot ship the third system.** Nobody draws a mask for each new photo. It is a ceiling: what model B could do if the U-Net made no mistakes. The gap between "predicted" and "true" is the price of bad masks.

**The pass mark**, written before the first run:

1. The report gives the gain "predicted minus full" on the test photos with its paired 95% range, and names the system to ship by the rule in step 4.
2. Among the photos that get an answer, at most 5% are wrong. The report says how many photos get one.
3. 30 errors are sorted by cause.

"Removing the background does not help" is a full pass.

## Step 2: One split for all models

Three networks learn here, and one feeds another. That makes a hidden leak easy.

Suppose you take the U-Net that you trained in lesson 5.24. It used another split, so some photos that are validation photos *here* were training photos *there*. On those, its masks are too good, so the "predicted" system looks better than it is, and nothing warns you.

The rule: **a photo is on the same side for every model in the chain.** That is why the project does not use `pet_mask_loaders`. It splits the photos once with `breed_split` and trains everything on the same training part. The class `PetScenes` returns photo, mask and breed together.

Photo and mask must also stay together under augmentation: one random square and one coin for the flip, used for both. The mask is resized with `NEAREST`, because a smooth resize would invent values between "pet" and "background".

### What model B is trained on

Should model B learn from true masks or from predicted ones? Predicted sounds right, since that is what it will see later. But the U-Net was trained on these same photos, so its masks there are better than any it will draw in real life. We use the true masks, which is simple. The cost is that B never sees a bad mask before the test. Idea 2 at the end repairs this.

The painted colour is the ImageNet mean, (0.485, 0.456, 0.406). After the normalisation inside `BreedNet` it becomes exactly 0. Black would become about $-2$. The unclear border of the true mask stays visible, so that no fur is lost.

## Step 3: Train

> Run it yourself: `python code/project_pets/inspector.py train --quick`, then the same line without `--quick`

There are three models: the mask model, breed model A and breed model B. Each gets three learning rates with the first seed, and the one with the lowest validation loss gets two more seeds. That makes $3 \times (3 + 2) = 15$ runs. Finished runs are skipped if you start again.

If the validation IoU of the masks is poor, fix the U-Net first with lesson 5.24. Otherwise you will learn only that bad masks do harm.

## Step 4: Choose the system and the threshold

> Run it yourself: `python code/project_pets/inspector.py choose`

This command uses the validation photos only. It makes two decisions and saves them in `settings.json`.

**Which system?** The rule is fixed in the code: ship "predicted" only if the whole range of its gain over "full" is above zero, and all three seeds agree on the sign. Otherwise ship "full". The simple system wins a tie, because in the other one every bad mask can become a wrong breed.

**When is it "not sure"?** The model gives 37 probabilities. We call the largest one its **confidence**, and it answers only when the confidence reaches a threshold. A high threshold means few errors and many refusals.

Work it out for five photos, sorted by confidence:

| Confidence | Right? | Share answered if we stop here | Error among the answered |
|---|---|---|---|
| 0.95 | yes | 1/5 | 0 |
| 0.90 | yes | 2/5 | 0 |
| 0.80 | no | 3/5 | 1/3 |
| 0.70 | yes | 4/5 | 1/4 |
| 0.60 | no | 5/5 | 2/5 |

Say we accept an error of at most 25%. The threshold is then 0.70, and four of five photos get an answer. Note that the error is not a smooth curve. At 0.80 it is 1/3, above the limit, and at 0.70 it falls back to 1/4. A search that stops at the first violation would answer only two photos. The function looks at all cuts and takes the one that answers the most:

```python
def choose_threshold(confidence, right, limit=ERROR_LIMIT):
    thresholds, share, error = risk_and_share(confidence, right)
    allowed = np.flatnonzero(error <= limit)
    return float(thresholds[allowed[-1]]) if len(allowed) else math.inf     # inf: never answer
```

**How sure is the threshold itself?** We have 740 validation photos. If 592 of them (80%) get an answer and 5% of those are wrong, the range is $\pm 1.96\sqrt{0.05 \times 0.95 / 592} = \pm 1.8$ points. We also picked the cut that looked best. So on new photos the error may well be above 5%. If a broken limit would be expensive, choose the threshold for 3% and keep 5% as the promise.

A confidence of 0.9 does not have to mean "right 9 times in 10". That is the subject of lesson 4.12 (Can you trust the probability?). Here we only need confident photos to be right more often than doubtful ones.

## Step 5: Look at 30 errors

> Run it yourself: `python code/project_pets/inspector.py errors`

You get a picture and a form for 30 random mistakes on the validation photos. Next to each photo is a **heatmap** of where the breed model found its evidence. The main method is **Grad-CAM**.

### How Grad-CAM works

The backbone ends with 512 maps of 7 by 7 cells. Each map reacts to some pattern, and each cell covers a region of the photo. We ask two questions:

1. *How much does map $k$ matter for this class?* Take the slope of the class score with respect to every cell of the map, and average the slopes. Call this weight $\alpha_k$.
2. *Where is the pattern?* Look at the values $A_k$ of the map.

Multiply and add over the maps. Keep only what speaks **for** the class:

$$
\text{heat}(i, j) = \text{ReLU}\Big(\sum_k \alpha_k A_k(i, j)\Big)
$$

By hand, with two maps and weights 2 and $-1$. In one cell the maps have the values 3 and 4: $2 \times 3 - 1 \times 4 = 2$, so the cell is warm. In another cell they are 1 and 5: $2 - 5 = -3$, and ReLU makes it 0. That cell holds evidence *against* the class.

For our network the weights have a simple form. The score is a linear layer on the average of each map, so one cell of map $k$ changes the score by $w_k / 49$, where $w_k$ is the head's weight for this class. Grad-CAM only needs the slope, so it also works for other networks.

### A finer map: the slope of every pixel

You can also go all the way back to the photo. Take the slope of the class score with respect to each pixel, and show its size. A bright pixel is one where a small change would move the score a lot. This is a **saliency map** ([Simonyan and others, 2013](https://arxiv.org/abs/1312.6034)). It has one value per pixel, so it can point at an eye. It is also speckled, and a small sum shows why.

Take the score $s = 4 \times \text{ReLU}(x_1 - 0.5) + x_2$. At $x_1 = 0.51$ the slopes are $(4, 1)$. At $x_1 = 0.49$ they are $(0, 1)$. The two photos look the same to you, but the first pixel went from most important to not important. A network has many thousands of such switches.

A simple repair is **SmoothGrad** ([Smilkov and others, 2017](https://arxiv.org/abs/1706.03825)): add a little noise to the photo several times and average the slopes. If half of the copies land on each side of the switch, the average is $(2, 1)$, which is a fairer picture of the neighbourhood.

```python
noisy = (image + spread * noise).requires_grad_(True)              # (copies, 3, H, W)
slope, = torch.autograd.grad(model(noisy)[:, target].sum(), noisy)
heat = slope.mean(0).abs().amax(0)                                 # average, then the strongest colour
```

The `errors` command draws this map as the third picture. Read the two maps together: Grad-CAM for the region, saliency for the detail inside it. And read the slope for what it is. It says what *would change* the score, not what the score is made of.

### What a heatmap does not tell you

The Grad-CAM map has 7 by 7 cells, stretched to 224 by 224 pixels. It cannot point at an eye. And a map that covers the animal is **not proof** that the model used the animal correctly. A study of such methods found that some of them give much the same picture whatever the model has learned, so that judging by eye can mislead ([Adebayo and others, 2018](https://arxiv.org/abs/1810.03292)). Plain slopes and Grad-CAM passed their checks, and a popular method called Guided Backprop did not. You can copy the test: draw the map again with random weights. If it hardly changes, it shows the photo and not the model.

The form helps with two numbers: the share of the heat that lies on the pet, and the share of the photo that is pet. If a cat fills 60% of the photo and 60% of the heat is on the cat, the heat is no better aimed than chance.

Use the heatmap to *get* an idea, and a comparison, such as our three systems, to *test* it.

### Sort the causes

Write one cause for each photo: look-alike breed, background, bad mask, pet small or cut off, odd pose or light, doubtful label, other. Then count.

- **Mostly look-alikes.** No trick with the background will help. Larger crops or more photos of those breeds might.
- **Mostly small or cut off.** Our centre crop may remove part of the animal. You could crop around the mask.
- **Mostly bad masks.** Improve the U-Net, or ship "full".

If you change something, go back to step 3. The test photos are still closed.

## Step 6: Test once

> Run it yourself: `python code/project_pets/inspector.py test`

The test uses the 3,669 official test photos, the saved system and the saved threshold. If `test.json` exists, it refuses to run. It reports:

- the accuracy of the three systems, when all of them must answer every photo
- the three paired gains, with ranges over photos and one number per seed
- the share of photos that get an answer, and the error among them
- the error when only the surest 50, 70, 80, 90 or 100% are answered

### How to read the gains

| "true" minus "full" | "predicted" minus "full" | Meaning |
|---|---|---|
| clearly above 0 | clearly above 0 | Removing the background helps, even with imperfect masks. Ship it |
| clearly above 0 | around 0 or below | The idea is good and the masks are not. Work on the U-Net |
| around 0 | around 0 | On this data the background neither helps nor hurts. Ship "full" |
| clearly below 0 | below 0 | The background, or the shape of the cut-out, matters. Model A uses something that B cannot see |

The last row needs care. "The background helps" can be good or bad news. The test photos come from the same source as the training photos, so this test **cannot** tell honest help from a shortcut. For that you need photos from another place, such as the shelter's own.

### How to read "not sure"

If the error among the answered is above 5%, the pass mark is missed. Look at the range, and do not move the threshold on the test photos. If the error is fine but only half of the photos get an answer, ask the people who use the tool whether that is enough.

## Step 7: The report

| Setup | |
|---|---|
| Code version, device, date of the test | fill in |
| Chosen rate for each of the three models | fill in |
| System and threshold from `settings.json` | fill in |
| How often you went back from step 5 to step 3 | fill in |

| Test photos | Mean over seeds | Range | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| Accuracy, full | | | | | |
| Accuracy, predicted | | | | | |
| Accuracy, true | | | | | |
| Predicted minus full | | | | | |
| True minus full | | | | | |
| Mask IoU per photo | | | not printed | not printed | not printed |

| Shipped system (seed 0) | Value | Range |
|---|---|---|
| Share of photos answered | | |
| Error among the answered (mark: at most 5%) | | |

| Cause of the 30 errors | Count |
|---|---|
| look-alike / background / bad mask / small or cut off / pose or light / label / other | |

**In words:** does removing the background help? Which system do you ship? Show three errors, and say what you would do next.

## Use it on your own photos

> Run it yourself: `python code/project_pets/inspector.py photo my_cat.jpg`

It prints the answer and writes the mask next to the photo.

Now try photos **without** a pet: a sofa, a street, a person. The breed model has 37 outputs that always add up to 1. It has no output for "none of these", so it must give its belief to some breed. The threshold catches some of these photos, but it was chosen on pets only and promises nothing here. The second guard is the mask: if less than 1% of the photo is marked as pet, the tool says that it sees none. The U-Net was also trained only on photos with a pet, so this guard can fail too.

Collect 50 such photos and count how many get a breed. If it is more than you can accept, add photos without pets to the training of the U-Net, with an empty mask.

## Whose photos are these?

### One average can hide a group

The pet photos were collected by somebody, somewhere, with some camera. The shelter's photos will differ. So will parts of your own test set, and one accuracy hides that.

An example with made-up counts: 740 photos, of which 700 were taken in good light and 40 in a dark kennel. The model gets 658 of the bright ones right (94%) and 24 of the dark ones (60%). Together that is $682/740 = 92.2\%$, which sounds fine. For the animals in the kennel it is not.

The same thing happens with people, and then it does real harm. [Buolamwini and Gebru (2018)](https://proceedings.mlr.press/v81/buolamwini18a.html) tested three commercial systems that guess gender from a face. The largest error for lighter-skinned men was 0.8%. For darker-skinned women it reached 34.7%. In two well-known face sets that they examined, about 80% and 86% of the people had lighter skin.

What to do:

1. **Name the groups before you look at scores.** Here: light, coat colour, age of the animal, phone or camera. If you search through many groups afterwards, some will look bad by chance.
2. **Report each group with its count and its range.** For 24 of 40 the range is $\pm 1.96\sqrt{0.6 \times 0.4/40} = \pm 15$ points. That is too wide to say how bad it is, but enough to see a problem. For $\pm 5$ points you need about 370 dark photos.
3. **Report "not sure" for each group too.** One threshold can leave most dark photos without an answer while the total looks good.
4. **Repair the data first.** Collect more photos of the weak group, for training *and* for the test. Extra weight on 40 photos cannot replace variety that is not there.
5. **Write it down.** Where the photos come from, who is missing, and what the set is not fit for. [Datasheets for Datasets](https://arxiv.org/abs/1803.09010) has a list of questions.

### People in the picture

Shelter photos show more than pets: a child with a puppy, a name badge, a number plate. A phone photo can also carry the place where it was taken, in its hidden EXIF data. Nobody agreed to be in your training set.

- **Do not keep what you do not need.** For the breed you need the animal. Store the crop, not the whole scene. If a fixed camera only has to count dogs, store the count and drop the frames.
- **Blur faces before the photos are stored or labelled.** This may cost little: a [study on ImageNet](https://arxiv.org/abs/2103.06191) blurred the faces in all photos and lost at most about 1 point of accuracy. But a face finder misses some faces, and clothes or a house can still give a person away. Check a sample by eye.
- **Drop the hidden data.** Copy only the pixels into a new picture, after applying the turn that phones store there:

```python
upright = ImageOps.exif_transpose(photo).convert("RGB")
clean = Image.fromarray(np.asarray(upright))            # pixels only: no place, no time, no camera
```

- **Be able to delete.** If a person asks, you must find the photo, its crops and its saved features. Keep a list of what came from which upload, and set a date on which originals go.

**Finding** a face to blur it is one thing. **Recognising** who it is is another. In the EU, data that identifies a person by the body is a [special category](https://gdpr-info.eu/art-9-gdpr/) that may not be processed without one of a few listed reasons, such as explicit consent. The [AI Act](https://artificialintelligenceact.eu/article/5/) also bans building face recognition databases by untargeted scraping of pictures. (Both checked 2026-12-23.) Other countries have other rules, so ask a lawyer before you build anything that recognises people. And ask first whether it should be built. "The model is accurate" does not answer that.

## Where it breaks

- **Two animals.** The mask covers both, and one breed is named.
- **Mixed breeds and other animals.** A rabbit or a mixed-breed dog gets the closest of the 37 names. A shelter has many mixed breeds, so ask first whether a breed name is the right output at all.
- **The centre crop.** A pet at the edge of a wide photo is cut off before any model sees it.
- **New places.** The threshold belongs to photos like these. Check it again with labelled photos from the place where you use it.

## Go further

1. **Background only.** Turn the cut-out around: paint the *pet* in one colour and keep the rest. Train a breed model on that. What would a score far above 1 in 37 tell you?
2. **Honest masks for model B.** Split the training photos into two halves. Train one U-Net on each half and let it draw the masks for the *other* half. Train model B on those.
3. **By hand.** Five photos with confidence 0.99, 0.97, 0.90, 0.85, 0.40 are right, wrong, right, right, right. Which threshold does `choose_threshold` pick for a limit of 20%, and which for 10%?

<details>
<summary>Answers</summary>

**1.** The rest of the photo then tells something about the breed. Part of it may be the outline: a painted pet still has a shape, and the shape shows the ears. To separate the two, paint a full rectangle around the pet. If the score stays high, the place gives the breed away.

**2.** Every mask now comes from a model that did not train on that photo, so model B sees realistic mistakes. For new photos you still use one U-Net trained on all training photos.

**3.** The errors after each photo are 0, 1/2, 1/3, 1/4 and 1/5. For 20%, all five can be answered, so the threshold is 0.40. For 10%, only the first cut is allowed, and the threshold is 0.99.
</details>

## Summary

- Models that feed each other must share one split, or good-looking masks hide a leak.
- A ceiling system with perfect masks tells you whether the idea or the mask is the problem.
- "Not sure" is a threshold on confidence, chosen on validation, and its own error has a range.
- Grad-CAM shows where the evidence for a class was found. It gives ideas. Comparisons test them.
- Report every group with its count and range, and keep people out of photos that are about pets.
- A classifier without a "none of these" output will name a breed for a sofa.

**Next: [5.29 Policy Gradients Derived](29-policy-gradients.md).** If vision is all you want, you have finished this level: you can stop here, or go on to Advanced at lesson 5.34. Otherwise we return to agents. In rock-paper-scissors every fixed choice can be beaten, so we stop learning values only and learn the policy itself.

## Further reading

- Selvaraju and others, [*Grad-CAM*](https://arxiv.org/abs/1610.02391) (2016). The method of step 5.
- Geifman and El-Yaniv, [*Selective Classification for Deep Neural Networks*](https://arxiv.org/abs/1705.08500) (2017). How to choose the threshold so that the error limit holds with high probability.
