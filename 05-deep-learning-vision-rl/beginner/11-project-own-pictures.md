# 5.11 Project 1: A Classifier for Your Own Pictures

An example. A program tells mugs from bottles, with a perfect score on its test pictures. You carry it into the kitchen, and it calls every mug a bottle. All bottles had been photographed on the wooden table, and the kitchen has a wooden worktop. The program never learned bottles. It learned wood.

The code was right. The mistake was made with the camera, before any training. Now you hold the camera yourself.

By the end you will be able to:

- write a rule for your labels, and test whether you follow it yourself
- find bad and doubled pictures before a network sees them
- split pictures so that the test asks the question you care about
- train a classifier on 108 photos, and let it say "not sure"
- report what it can do with a new thing in a new place, and how sure you are of that

**You need:** lessons [5.5](05-tensors-and-shapes.md) to [5.10](10-transfer-learning.md). **Time:** one to two days, about half a day of it with a camera in your hand.

The code is in [`code/project_pictures/pictures.py`](../code/project_pictures/pictures.py). It was tried with drawn pictures and random weights only, not with real photos. So this lesson shows no scores.

## The task

Choose three kinds of things that you have at home, for example mugs, shoes and bags. Take the photos, label them and train a small classifier. Then say how far it can be trusted on **a thing that it has never seen, in a room that it has never seen**. The returns desk of lesson [5.1](01-the-job.md) meets this question every Monday: new items, same names.

The size of the set is fixed, so that everybody can finish:

- 3 classes, and 5 different things in each class
- 12 photos of each thing: 6 in one place and 6 in another

That is $3 \times 5 \times 12 = 180$ photos. Later you add 15 more in a third place.

The file name carries the truth: `data/my_pictures/<class>/<thing>_<place>_<number>.jpg`. An example is `mug/blue_kitchen_03.jpg`. Do not use `_` inside the name of a thing. The third place must be called `new_place`.

**The pass mark.** Write it into the [report form](../code/project_pictures/report.md) before step 6:

1. The classifier is better than a very simple rule, the mean colour of step 4, on things that it has never seen.
2. You write one sentence about the new place that another person could check.

A low score with the right reason passes. A high score from an unfair split does not.

**No camera?** The script can draw a practice set of mugs, bottles and books:

> Run it yourself: `python code/project_pictures/pictures.py draw`

Then start at step 2 with `check`, and say in the report that the pictures are drawn. You skip the hardest part, which is choosing what to photograph.

Results go to `runs/pictures/my_pictures/`. With `--folder` you can use another set of pictures.

## Step 1: Write the guide first

Is a cup without a handle a mug? Is a boot a shoe? Decide before you take photos, or you will decide differently each time.

Fill in the [label guide](../code/project_pictures/guide.md). Half a page is enough: what counts, what does not, and what happens to difficult cases. Some things must never be in a photo: **no people, no faces, no letters, no screens.** A person in the background did not agree to be there.

Now test the guide. Collect 20 pictures of things near the border: cups, glasses, boots, slippers, purses. Write down a label for each. A few hours later, do it again without looking at the first list.

Suppose 17 of 20 labels are the same. Then you agree with yourself on 85%, and three pictures need a better rule. No model can follow a rule that you do not follow yourself. Keep these 20 pictures out of the project folder. Lesson [10.15](../../10-mlops/intermediate/15-labels.md) covers labels made by several people.

## Step 2: Take the photos, then check them

These rules save you from the wooden table:

- **Every thing visits both places.** Otherwise the place gives the class away.
- **Mix the order.** Do not take all shoes in the evening. Light can give a class away too.
- **Change the angle and the distance** between photos.
- **Keep the thing in the middle.** The network gets a square from the centre of each photo, so anything at the edge is lost.

The script reads `.jpg` and `.png`. If your phone saves another format, such as `.heic`, export the photos as JPEG.

> Run it yourself: `python code/project_pictures/pictures.py check`

It counts the photos for each thing and place. It lists broken files, unreadable names, photos with a side under 224 pixels, and pairs that are nearly the same. It also puts all photos on one sheet, `all_photos.png`. Look at it for five minutes.

### The hidden data of a phone

A phone writes notes into each photo, called **EXIF data**. One note says how the phone was held. A program that ignores it sees some of your mugs lying on their side. Another note may hold the place where the photo was taken, which is probably your home.

So `check` writes clean copies, and every later step uses only those:

```python
upright = ImageOps.exif_transpose(photo).convert("RGB")
# (large photos are made smaller here)
return Image.fromarray(np.asarray(upright))         # a new picture: no place, no time, no camera
```

The first line [turns the picture as the note says](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html) (read on 24 December 2026). Your **original** photos still hold the notes. Do not put them into a public repository.

### How it finds nearly equal photos

Two files can show the same photo although every pixel differs a little, for example after a change of brightness. So the script shrinks each photo to a tiny grey picture and asks one question at each place: **is this pixel darker than its right neighbour?** Yes is 1, no is 0.

By hand, on 3 rows of 4 pixels, where larger numbers are brighter:

| Row | Question by question | Bits |
|---|---|---|
| 10, 20, 15, 30 | 10 < 20 yes, 20 < 15 no, 15 < 30 yes | 1 0 1 |
| 40, 35, 50, 45 | no, yes, no | 0 1 0 |
| 5, 5, 9, 8 | no, yes, no | 0 1 0 |

Make the whole photo brighter by 12. Every pixel changes, and every answer stays the same. The nine bits are a **fingerprint** of the photo.

Another photo has the rows (30, 12, 25, 20), (10, 35, 20, 45) and (9, 5, 2, 8). Its bits are 0 1 0, 1 0 1 and 0 0 1. Eight of nine differ from the first, so this is a different picture.

The script uses 8 rows of 9 pixels, which gives 64 bits, and reports pairs that differ in at most 3. It can be wrong, so look at each pair before you delete one. A pair "under TWO NAMES" is serious: one photo stands for two different things.

## Step 3: Split by thing, not by photo

You need photos to learn from (training), to choose settings with (validation), and for one honest look at the end (test). If you shuffle all photos and cut, you ruin the test.

**By hand.** Put the 180 photos at random into 60%, 20% and 20%. Take one test photo of the blue mug. The blue mug has 11 other photos. Each of them is *not* in training with a chance of about 0.4. The chance that none of the 11 is in training is about

$$
0.4^{11} \approx 0.00004, \quad \text{or 1 in 24,000}
$$

So nearly every test photo has a brother in training. The test would ask "do you remember this mug?" and not "do you recognise *a* mug?" This is leakage, as in lesson [4.3](../../04-machine-learning/beginner/03-splits-and-leakage.md).

The cure is to split the **things**. In each class, three things go to training, one to validation and one to the test:

```python
for i, k in enumerate(rng.permutation(len(things))):
    part[things[k]] = ("test", "val")[i] if i < 2 else "train"
```

> Run it yourself: `python code/project_pictures/pictures.py split`

With 12 photos of each thing, that gives $9 \times 12 = 108$ photos for training, 36 for validation and 36 for the test. The choice is saved. If you add a new thing later, it goes to training, and no thing ever changes sides.

Now you know which three things are test things. **Take the 15 extra photos:** each test thing 5 times in a third room, with another background and another light. Name them `new_place`, as in `mug/blue_new_place_01.jpg`. Do not add them to the folder before step 8.

(The practice set already holds them. No score uses them before `test`.)

## Step 4: Two floors

- **Always the most common class.** With equal classes this is right for one photo in three, 33%.
- **The nearest mean colour.** Average each photo to three numbers: how red, how green, how blue. Average these over each class. Then name a new photo after the class with the closest colour.

> Run it yourself: `python code/project_pictures/pictures.py baseline`

The second rule cannot see a shape. So if it does **well**, that is bad news: the background, the light or the colour of your things gives the answer away, and a network will find that too. Read the lines for each class. If all mugs are named correctly and the others are mixed up, go back to step 2 and take new photos of the mugs in both places.

To see a set that is wrong on purpose, draw one in which every bottle stands on the same wood. Then run `check`, `split` and `baseline` with the same `--folder`:

> Run it yourself: `python code/project_pictures/pictures.py draw --trap --folder data/trap`

## Step 5: One batch first

> Run it yourself: `python code/project_pictures/pictures.py train --one-batch`

First the program must learn 8 photos by heart. That is overfitting (lesson [5.7](07-overfitting.md)), and here we want it. Without any knowledge, the loss for three classes is $\ln 3 = 1.10$. After 300 steps on the same 8 photos it should be far below that, with all 8 right.

If it is not, do not take more photos. The problem is a bug or a contradiction, for example the same photo under two labels.

The first run downloads the weights of ResNet-18, about 45 MB. Without internet, add `--weights none` to both `train` commands. The network then has random weights. That shows only that everything is connected.

## Step 6: Train

> Run it yourself: `python code/project_pictures/pictures.py train`

This is the frozen network of lesson [5.10](10-transfer-learning.md). The backbone does not change, so each photo always gives the same 512 numbers. The script computes them once, saves them, and trains only the last layer. That takes seconds on an ordinary processor.

The last layer has $512 \times 3 + 3 = 1{,}539$ weights, or about 14 for each of the 108 training photos. That is enough to learn them by heart, so the script tries three learning rates and keeps the one with the lowest validation loss, from its best epoch.

How to read the lines:

- **Training loss low, validation loss much higher.** The head remembers your nine things and does not know the class. More *different things* help most.
- **The chosen rate is the smallest or largest of the three.** A better one may lie outside. Add it to `RATES` in the script.

## Step 7: Look at every mistake

> Run it yourself: `python code/project_pictures/pictures.py errors`

The file `errors.png` shows all 36 validation photos, mistakes first. Under each stand the share that the network gave to its answer, the true name and the given name. In the report, give every mistake one of four causes:

| Cause | What to do |
|---|---|
| Wrong label | Correct the file name. If the guide was unclear, change the guide, and check all photos of that kind |
| Bad photo: dark, blurred, cut off | Will users send such photos? Then keep it, and add more to training. If not, take it again |
| Unlike all others: the only glass mug | Add a *new thing* of this kind to training |
| No idea | Write that, and invent nothing |

After a repair, run `check`, `split`, `train` and `errors` again. Never delete a photo only because the network gets it wrong.

### When should it say "not sure"?

The network gives three shares that add up to 1. If the largest is below a limit, the answer becomes "not sure". Six example answers, sorted by share:

| Share | 0.98 | 0.91 | 0.84 | 0.72 | 0.66 | 0.51 |
|---|---|---|---|---|---|---|
| Right? | yes | yes | yes | no | yes | no |

- No limit: 6 answers, 2 wrong.
- Limit 0.6: 5 answers, 1 wrong.
- Limit 0.8: 3 answers, 0 wrong. But one good answer is lost.

At the returns desk a question costs 15 seconds and a wrong shelf 5 minutes, so asking is cheap. The command prints the same counts for your validation photos. Write your rule into the report *before* you look, for example "the lowest limit with at most 1 wrong answer in 20". Then save your number:

> Run it yourself: `python code/project_pictures/pictures.py errors --limit 0.7`

You have now used validation for the rate, the epoch and the limit. So its score is a little too good, and the test is still closed.

## Step 8: The test, once

Put the 15 photos of the new place into the folder and run `check` again. Then:

> Run it yourself: `python code/project_pictures/pictures.py test`

It scores the 36 photos in the known places and the 15 in the new place. Both show the same three things, so a gap points to the place. It also gives the score of the mean colour, and what is left with your limit. A second look needs `--again`, and `test.json` counts how often you looked.

**How sure is the score?** Suppose 90% of the 36 photos are right. Luck alone can move such a score, and a 95% range shows by how much. With the simple formula of lesson [2.14](../../02-maths-for-ml/beginner/14-confidence-intervals.md):

$$
1.96 \times \sqrt{\frac{0.9 \times 0.1}{36}} = 0.098
$$

That is about 10 points on each side, and even this is too hopeful. The formula believes in 36 independent photos, but you have three things, 12 times each. With 15 photos the range is wider still. (The script uses the safer Wilson range of the same lesson.)

| What you see | What it means |
|---|---|
| Good in both groups, clearly above mean colour | It works for these three things in these three rooms. You have shown no more than that |
| Good in the known places, poor in the new one | It uses the place or the light. Take training photos in more rooms |
| Poor in both, good on validation | Your test things differ from the training things, or your choices fitted validation too closely. Look at each class |
| No better than mean colour | The pass mark is missed. Say so, and use step 7 to say why |

An example of a sentence that others can check: "In the hall, in lamp light, it named 9 of 15 photos correctly, and all 6 mistakes were shoes called bags."

If you change something now, the next test needs new things.

## Try it

> Run it yourself: `python code/project_pictures/pictures.py try some_photo.jpg`

Now give it a photo of a chair. The network knows three words, and the shares still add up to 1. The limit may not catch this, because you chose it on your three classes. Project 4 ([lesson 5.28](../intermediate/28-project-pet-inspector.md)) goes further with this question.

## Mark your own work

One point for each line that is true:

1. The guide was written before the photos.
2. My agreement with myself on 20 pictures is in the report.
3. No person, face, letter or address is in any picture.
4. The split is by thing.
5. Both floors are in the report.
6. The one-batch check passed before the real training.
7. The rate and the limit were chosen on validation photos.
8. Every validation mistake has a cause, even if the cause is "no idea".
9. The test was opened once, or the report says how often.
10. The score in the new place stands next to the test score.

With drawn pictures, lines 1 to 3 do not count.

## Exercises

**1.** All your shoes were photographed in the evening, the other things at noon. Which floor of step 4 shows it?

**2.** You take 12 more photos of the blue mug, which is a training thing. Does that help the network with a mug that it has never seen?

**3.** Validation says 95%, the new place 60%. Name your next two steps, in order.

<details>
<summary>Answers</summary>

**1.** The nearest mean colour. Evening photos are darker or more yellow, so three numbers are enough to find the shoes.

**2.** Little. The network sees the same mug from a few more sides. A sixth mug helps more, because it shows what mugs have in common.

**3.** First look at the mistakes in the new place, and write down their causes. Then take training photos in more rooms and more kinds of light. To measure the gain, you need a fourth room, because you have already looked at the third.
</details>

## Go further

- **Unfreeze.** Train the backbone too, with a small rate, as in lesson 5.10. Choose on validation, as before.
- **A second person.** Give your guide and 30 photos to a friend. Where do you disagree?

## Check yourself

<details>
<summary>Why is a good score for the mean colour bad news?</summary>

This rule sees no shapes. If it can name the classes, then the background, the light or the colours of the things give them away. A network will use the same clue.
</details>

<details>
<summary>What does a split by photo measure, and what does a split by thing measure?</summary>

By photo, you mostly measure memory for things that were also in training. By thing, you measure whether the class was learned.
</details>

<details>
<summary>Why do the 15 photos in the new place show the test things?</summary>

Then only the place differs between the two groups. And it is the case that you care about: a new thing in a new room.
</details>

## Summary

- The largest mistakes happen before training: an unclear label, one background for each class, the same photo twice.
- Split by the unit that will be new in real use. Here it is the thing, not the photo.
- A rule that sees only the mean colour warns you when the pictures give the answer away.
- Choose the rate and the "not sure" limit on validation. Open the test once.

**Next: [5.12 Values and the Bellman Equation](12-values-and-bellman.md).** If vision is all you want, you have finished this level: you can stop here, or go on to Intermediate at lesson 5.15. If you go on in Beginner, the pictures stay behind for a while. An agent acts, and learns only later whether it was a good idea.

## Further reading

- Karpathy, [*A Recipe for Training Neural Networks*](https://karpathy.github.io/2019/04/25/recipe/) (2019). Look at the data, get simple baselines, overfit one batch: the order of this project.
- Beery, Van Horn and Perona, [*Recognition in Terra Incognita*](https://arxiv.org/abs/1807.04975) (2018). Animals photographed by fixed cameras. The models do poorly at new places.
- Geirhos and others, [*Shortcut Learning in Deep Neural Networks*](https://arxiv.org/abs/2004.07780) (2020). Why networks learn the wood and not the bottle.
