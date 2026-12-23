# 5.12 Project 1: A Trainer You Can Trust

A colleague says, "My network reaches 92%." You ask for the script and get a notebook. The learning rate was changed by hand several times. The run died once and was started again from saved weights. The 92% is the best of all scores seen, each on the test images. Maybe the network is good. There is no way to know.

In this project you build a small training program whose result can be checked. One plan file says what will be tried. One command does it. If the computer dies in the middle, the same command continues, and on a CPU it ends with exactly the same weights as a run that was never stopped. The test images are opened once.

**You need:** lessons 5.1 to 5.11, and [`SmallCNN` from lesson 5.14](14-small-cnn.md). You can use that class here before you read how it works. **Time:** about a day, with waiting.

The code is in [`code/project_trainer/`](code/project_trainer/). It has not been run yet, so this lesson shows no scores. The report in step 7 is a blank form for you.

| File | Job |
|---|---|
| `plan.json` | every setting, written before the first run |
| `trainer.py` | trains, continues, compares, tests |
| `test_trainer.py` | five kinds of check that run on drawn stripes, with no download |

## The task

**In:** Fashion-MNIST, small grey pictures of clothes in 10 classes ([source, MIT licence](https://github.com/zalandoresearch/fashion-mnist)).

**Out:** a tested classifier, and a one-page report that another person can check.

Three models take part:

| Model | What it is | Weights |
|---|---|---|
| `linear` | one layer, 784 to 10 | $784 \times 10 + 10 = 7{,}850$ |
| `mlp` | 784 to 128, ReLU, 128 to 10 | $100{,}480 + 1{,}290 = 101{,}770$ |
| `cnn` | `SmallCNN`, two convolution layers | $320 + 18{,}496 + 650 = 19{,}466$ |

The linear model is the baseline. The MLP answers a second question: does the CNN win because it is bigger? It cannot, since it has about a fifth of the MLP's weights. If it wins, the reason is in how it uses them.

The training loop, the data split and the checkpoint functions come from [`training_lab.py`](code/training_lab.py) in [lesson 5.9](09-training-loop.md). The project adds what sits around them.

## Step 1: Write the plan and the pass mark

This is the whole plan:

```json
{
  "models": ["linear", "mlp", "cnn"],
  "rates": [0.0003, 0.001, 0.003, 0.01],
  "seeds": [0, 1, 2],
  "epochs": 15,
  "batch_size": 128,
  "weight_decay": 0.01,
  "split_seed": 0,
  "copy_similarity": 0.99
}
```

Three models times four learning rates gives **12 trials**, and the script refuses a plan with more. All 12 use the first seed. For each model, the rate with the lowest validation loss wins. That winner is then trained with the two other seeds. So the full project is $12 + 3 \times 2 = 18$ runs.

Why a limit? Every trial is another chance to be lucky. The validation part has 5,000 images. For a model that is right 90% of the time, the 95% range is about

$$
1.96 \times \sqrt{\frac{0.9 \times 0.1}{5000}} = 0.008
$$

on each side. Two equally good settings can easily differ by half a point. Keep the best of 100 settings and you keep a lucky one ([lesson 7.3](../07-llm-applications/03-build-the-test-first.md)).

Every model gets the same four rates, because **equal effort** is part of a fair comparison.

`split_seed` decides which images are for validation, and it never changes. A run seed decides only the starting weights and the order of the batches.

**The pass mark.** Write it down now:

1. A stopped and continued run gives the same weights as an unbroken one, on the CPU.
2. The CNN beats the linear model on the test images, and the whole 95% range of the paired gain is above zero. If not, the report explains why.
3. The report names the settings, the number of trials, the recall of every class and the causes of 20 errors.

You can fail the second line and still have done the project well.

## Step 2: Test the program before you trust it

> Run it yourself: `python -m pytest project_trainer` (from the course's `code/` folder)

The tests draw striped images: five directions, two stripe widths, ten easy classes. They check that:

- **each model can learn one batch.** The loss on 30 images must fall below a quarter of its starting value. A model that cannot learn 30 images by heart has a bug ([lesson 5.10](10-broken-training.md)).
- **save and load return the same outputs.** The test first makes sure that the two models give *different* outputs before loading. Otherwise it would also pass if loading did nothing.
- **a continued run equals an unbroken one.** More about this in the next step.
- **changed settings are refused**, and **the near-copy finder ignores brightness.**

The one-batch test has a level that we chose. If the loss stops at a third instead of a quarter, look at the learning rate. If it does not move at all, look at the wiring.

The `train` command repeats this check on 32 real images before 18 runs are wasted. The first loss should be near $\ln 10 = 2.303$, the loss of a model that gives each class the same chance.

## Step 3: Continue a run without changing it

Saving the weights is not enough. Suppose the run stops after epoch 8 of 15 and you load only the weights. Three things are lost.

**The optimiser's memory.** Adam keeps running averages for every weight. Without them it starts over, and [lesson 5.4](04-optimisers.md) showed that Adam's first step has the same size for a tiny gradient and a large one. A model that was settling down gets a jolt.

**The place in the schedule.** We use cosine decay, so after 8 of 15 epochs the rate has fallen to

$$
\tfrac{1}{2}\left(1 + \cos\frac{8\pi}{15}\right) = \tfrac{1}{2}(1 - 0.105) = 0.448
$$

of its starting value. A new schedule starts at 1 again, which is 2.2 times too high.

**The order of the batches.** The shuffle comes from a random number generator. After a restart, it begins with the order of epoch 1, not epoch 9.

The first two are easy: save them. For the third, you could store the state of every random generator, and there are several. We use a simpler idea. **At the start of each epoch, seed everything from the run seed and the epoch number.**

```python
def seed_epoch(train_loader, seed, epoch):
    number = 1000 * seed + epoch
    set_seed(number)
    if train_loader.generator is not None:
        train_loader.generator.manual_seed(number)
```

Now the randomness of epoch 9 depends on nothing that happened before it. The main loop, slightly shortened:

```python
for epoch in range(state["epochs_done"], end):
    seed_epoch(train, config["seed"], epoch)
    history = fit(model, train, val, loss_fn, optimizer, epochs=1, device=device, scheduler=scheduler)
    ...
    state["epochs_done"] = epoch + 1
    state["scheduler"] = scheduler.state_dict()
    if state["val_loss"][-1] == min(state["val_loss"]):
        save_checkpoint(folder / "best.pt", model, extra={"config": config, "epoch": epoch})
    save_checkpoint(folder / "last.pt", model, optimizer, extra=state)
```

Two details matter.

`fit` loads the best weights when it ends, but training must go on from the *latest* weights. So we ask for one epoch at a time. The best of one epoch is that epoch, and the loop keeps the best checkpoint itself.

`last.pt` is written **last**. Imagine a crash between the two saves. `best.pt` may already hold epoch 9 while `last.pt` still says 8. The next start repeats epoch 9 with the same seed and writes the same file again. In the other order, a new best model could be lost for good.

Each checkpoint also holds its settings. If you edit the plan and start again, the program stops with an error instead of mixing two settings in one model.

### How exact is "the same"?

On the CPU of one machine, with the same PyTorch version, the test asks for equal weights to the last bit. On a GPU, some operations may add numbers in a different order, so small differences can appear. PyTorch says that [full reproducibility is not guaranteed](https://docs.pytorch.org/docs/stable/notes/randomness.html) across versions and devices (checked 2026-12-23). On a GPU, expect the validation losses of the two runs to be close, not equal.

## Step 4: Train

> Run it yourself: `python project_trainer/trainer.py train --quick`, then the same line without `--quick`

The quick version uses 2,000 training images, two epochs and its own folder. It only shows that everything is connected. The validation images stand in for the test images, so the real test set stays closed.

Each finished run is skipped when you start the command again. To see step 3 at work, press Ctrl+C in the middle of a run and repeat the command.

The program prints the lowest validation loss for each rate. Read it like this:

- **The best rate is in the middle.** The plan covered the useful area.
- **The best rate is at an edge**, 0.0003 or 0.01. A better one may lie outside. You may write a *new* plan with other rates, but count all trials, old and new, in the report.
- **All rates give nearly the same loss.** Do not read meaning into the order.

If training loss is low and validation loss is not, the model overfits ([lesson 5.7](07-overfitting.md)).

## Step 5: Read 20 errors

> Run it yourself: `python project_trainer/trainer.py errors`

This takes a **random** sample of 20 mistakes of the CNN on the validation images. It writes a picture, `errors.png`, and a form, `errors.csv`, with an empty column for the cause.

Why random? The most confident errors are a special group. A random sample shows the *usual* error. Why validation? Because you may want to act on what you see. If you change the model after reading test errors, the test is used up.

Use a few fixed causes, so that you can count them:

| Cause | Example |
|---|---|
| the two classes look alike | a shirt without visible buttons |
| the detail is lost at 28 by 28 pixels | a zip or a collar cannot be seen |
| the label looks wrong | you would not have chosen it either |
| no excuse | the picture is clear, and the model is wrong |

With 20 errors the counts are rough. If 5 of 20 fall under one cause, the true share could be anywhere from about 11% to 47% (the Wilson range from lesson 7.3). That is enough to decide where to look next, not to quote as a rate.

## Step 6: Look for copies, then test once

### Near-copies

Suppose one shoe was photographed twice, and one photo is in the training part and the other in the test part. The model can remember the first and get the second right without having learned anything about shoes.

The `copies` command compares every test image with every training image. To compare two images, it subtracts each image's mean, divides by its length, and takes the dot product. The result is a similarity of at most 1.

Work out one case with four pixels. Take $a = (0, 0, 1, 1)$ and $c = (0, 1, 1, 1)$.

- $a$ minus its mean 0.5 is $(-0.5, -0.5, 0.5, 0.5)$, with length 1.
- $c$ minus its mean 0.75 is $(-0.75, 0.25, 0.25, 0.25)$, with length $\sqrt{0.75} = 0.866$.
- The dot product is $0.375 - 0.125 + 0.125 + 0.125 = 0.5$, so the similarity is $0.5 / 0.866 = 0.577$.

Now take $b = (0.1, 0.1, 0.5, 0.5)$, $a$ with less contrast. Subtract the mean 0.3, divide by the length 0.4, and you get $a$'s numbers again. The similarity is 1.

> Run it yourself: `python project_trainer/trainer.py copies`

The picture `copies.png` shows the 12 pairs closest to the mark of 0.99. If they are clearly different items, the mark is too low. If they are the same item, there are more copies below the mark. Two plain black trousers can look the same without being the same, so this is a warning and not a proof. This step uses no test label and no prediction, so it does not spend the test.

### The test

> Run it yourself: `python project_trainer/trainer.py test`

It runs once. If `test.json` exists, the program refuses.

Each model gives three answers per image, one per seed. The score of an image is the share of seeds that got it right. Then we subtract image by image, the **paired** comparison from lesson 7.3.

An example with made-up counts and one seed: on 10,000 images, the CNN fixes 300 errors of the linear model and breaks 100 images that were right. The gain is $(300 - 100)/10{,}000 = 0.02$. The differences are $+1$, $-1$ or 0, so their variance is

$$
\frac{300 + 100}{10{,}000} - 0.02^2 = 0.0396
$$

and the range is $0.02 \pm 1.96 \times \sqrt{0.0396/10{,}000} = 0.02 \pm 0.0039$. Suppose the two accuracies were 0.90 and 0.92 and we ignored the pairing. The half-width would be $1.96 \times \sqrt{(0.09 + 0.0736)/10{,}000} = 0.0079$, twice as wide for the same data.

This range covers luck in the choice of test images, not luck in the training. So the program also prints the gain for each seed. **If one of the three seeds shows the opposite sign, do not call it a clear win**, however narrow the range is.

### How to read the outcome

| What you see | What to conclude |
|---|---|
| CNN minus linear: range above zero, same sign in all seeds | The pass mark is met |
| Range crosses zero | No clear gain. Look at training loss: was the CNN trained long enough? |
| CNN beats linear, but not the MLP | Hidden units help. This test does not show that convolution does |
| The gain shrinks a lot without near-copies | Part of the gain was memory. Report the smaller number |

Look at the **recall per class** too. The test set has 1,000 images of each class, so an accuracy of 90% can hide a class at 70%. A recall of 80% on 1,000 images has a range of about 2.5 points on each side ($1.96 \times \sqrt{0.8 \times 0.2 / 1000} = 0.025$).

## Step 7: The report

Copy this form and fill it in from your run.

**Setup**

| | |
|---|---|
| Plan file, code version (git commit) | fill in |
| Device and PyTorch version | fill in |
| Number of trials, including abandoned plans | fill in |
| Chosen rate for linear, MLP, CNN | fill in |
| Any chosen rate at the edge? | fill in |
| Tests passed on the CPU, date | fill in |
| Test images with a near-copy | fill in |

**Scores on the test images**

| | Mean over seeds | Range | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|
| Linear accuracy | | | | | |
| MLP accuracy | | | | | |
| CNN accuracy | | | | | |
| CNN minus linear | | | | | |
| CNN minus linear, no near-copies | | | | | |
| CNN minus MLP | | | | | |

**Recall per class (CNN):** ten numbers. Underline the lowest.

**In words**

- Pass or fail on each of the three lines from step 1.
- The causes of the 20 errors, with counts.
- One change you would try next, and what you expect it to do.
- What this test cannot tell you. One to start with: these are centred pictures on a plain background, not photos from a phone.

## Where it breaks

- **Choosing by test score.** Run the test, change a rate, delete `test.json`, run again. The program cannot stop you. The number then no longer means what the report says.
- **Results without a code version.** The checkpoint stores the settings, not the code. If you change how `SmallCNN` uses its layers and keep the folder, old weights still load. Commit before you train. Keep `data/` and `runs/` out of git.

## Go further

1. **Break the resume.** In a copy, leave out the line that loads the scheduler. Which test fails? Then restore it and leave out the re-seeding of the loader instead.
2. **Add a fourth model**, for example `SmallResNet` from [lesson 5.15](15-residual-networks.md). It must follow the same rules: the same four rates, chosen on validation. The limit of 12 trials now forces a decision. Which one do you make?
3. **Work it out.** A second model fixes 60 errors and breaks 40 on 10,000 images. Is the gain clear?

<details>
<summary>Answers</summary>

**1.** In both cases `test_a_stopped_run_ends_with_the_same_weights` fails. Without the scheduler's state, the continued part starts from the right rate but then follows the beginning of the cosine curve, which is almost flat. Without re-seeding, the continued part sees another batch order.

**2.** Give all four models three rates, or start a new plan and drop a model you no longer need. Giving only the new model fewer rates would be unfair to it.

**3.** The gain is $20/10{,}000 = 0.002$. The variance is $100/10{,}000 - 0.002^2 = 0.009996$, so the half-width is $1.96 \times \sqrt{0.009996/10{,}000} = 0.00196$. The range is from 0.00004 to 0.00396. It only just clears zero, for one seed. That is weak evidence, and the gain is small enough to ask whether anybody would notice it.
</details>

## Summary

- A result can be trusted when another person can repeat it: one plan, one command, saved settings.
- To continue a run exactly, save the weights, the optimiser and the schedule, and make each epoch's randomness depend only on the seed and the epoch.
- Give every model the same number of trials. Choose on validation. Open the test once.
- Compare image by image, and look at every seed.
- Check for near-copies and read random errors.

**Next: [5.13 Convolution by hand](13-convolution.md).** We used the CNN as a closed box. Now we open it.

## Further reading

- [PyTorch notes on reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html). What can and cannot be repeated exactly.
- Xiao, Rasul and Vollgraf, [*Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms*](https://arxiv.org/abs/1708.07747) (2017). How the images were made.
