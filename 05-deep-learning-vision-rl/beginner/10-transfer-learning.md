# 5.10 Transfer Learning and Augmentation

You have 37 breeds of cats and dogs and about 200 photos of each. Half of them must be kept for testing. You take a well-known network with 18 layers, start from random weights and train. The training loss falls nicely. On new photos the network is poor.

It had to learn everything from a few thousand pictures: what an edge is, what fur is, what an ear is, and only then what makes a Birman different from a Ragdoll. A network trained on a far larger set of everyday photos already knows edges, fur and ears. We can start there.

By the end you will be able to:

- replace the last layer of a pretrained network and count what is new
- choose between freezing the old layers and tuning them, and defend the choice with data
- explain two silent bugs: wrong normalisation, and BatchNorm that moves inside a "frozen" network
- pick augmentations that keep the label true

**You need:** [a small CNN](09-small-cnn.md), [the training loop](06-training-loop.md), [overfitting](07-overfitting.md), and Adam from lesson [2.21](../../02-maths-for-ml/intermediate/21-momentum-and-adam.md). **Time:** about 3 hours, plus waiting for the lab.

The code is in [`code/transfer_lab.py`](../code/transfer_lab.py). It has not been run yet, so this lesson shows no scores. You will produce them.

**Two words before you start.** ResNet-18 is a CNN like `SmallCNN`, with more layers and two extra parts. A **shortcut** adds the input of a few layers to their output, which keeps a deep network easy to train (lesson [5.19](../intermediate/19-residual-networks.md) shows why). **BatchNorm** is a layer that rescales each channel with the mean and the spread of the batch, and keeps running averages of both for later use (lesson [5.17](../intermediate/17-normalisation.md)). You need no more than that here.

## 1. The problem

The data is the [Oxford-IIIT Pet set](https://www.robots.ox.ac.uk/~vgg/data/pets/): 37 breeds with roughly 200 photos each, shared under CC BY-SA 4.0. The owners of the photos keep their copyright. The official split has 3,680 photos for training and validation and 3,669 for the test. (Checked 2026-12-23.)

ResNet-18 has about 11 million weights. After we put 20 photos per breed aside for validation, $3{,}680 - 37 \times 20 = 2{,}940$ photos are left. That is about 3,800 weights for every photo. A network with that much freedom can learn each photo by heart ([lesson 5.7](07-overfitting.md)), and nothing forces it to find what the breed looks like.

Weight decay, early stopping and a smaller network all *limit* the model. None of them *adds* knowledge about pictures.

## 2. What can be reused

The first layers of an image network react to edges and colours. The next ones combine those into textures and simple shapes. The last ones react to larger things like faces and paws. Only the final linear layer turns this into class names, and those are not our classes. So we cut the network in two:

- the **backbone**: everything up to the last feature maps
- the **head**: the last linear layer, which we throw away and replace

This is **transfer learning**: start a new task from weights that were learned on another one. The other task here is ImageNet, a collection of photos in 1,000 classes.

How general are the layers? Yosinski and colleagues tested this in 2014 by moving layers from one network to another. They found that early layers are general, that later layers become more and more special to their first task, and that features transfer less well when the two tasks are far apart ([paper](https://arxiv.org/abs/1411.1792)). Section 10 comes back to the last point.

### Count what is new

ResNet-18 ends with 512 feature maps. They are averaged into 512 numbers, and a linear layer makes 1,000 scores from them. That old head has $512 \times 1000 + 1000 = 513{,}000$ weights. The whole network has 11,689,512, so the backbone has

$$
11{,}689{,}512 - 513{,}000 = 11{,}176{,}512
$$

Our new head has 37 outputs:

$$
512 \times 37 + 37 = 18{,}981
$$

If only the head is trained, we fit about 6 weights per photo, not 3,800.

## 3. Three ways to start

![Three ways to start: random weights, a frozen backbone, and a fine-tuned backbone](../images/three-starts.svg)

**From scratch.** Everything is random and everything learns. This is the baseline. Without it you cannot say what the pretrained weights are worth.

**Frozen.** The backbone keeps its ImageNet weights and never changes. Only the new head learns. The network becomes a fixed machine that turns a photo into 512 numbers, followed by logistic regression with 37 classes. It is cheap, because no gradients are needed for the backbone, and it has little room to overfit. It also cannot improve the 512 numbers: if they do not separate two breeds, no head can.

**Fine-tuned.** The backbone starts from the ImageNet weights and learns too, but slowly. It can adjust its features to our breeds. It has 11 million free weights again, so it can overfit, and it can also destroy what it knew.

### Why "slowly"?

Lesson [2.21](../../02-maths-for-ml/intermediate/21-momentum-and-adam.md) showed that Adam moves each weight by about the learning rate per step, whatever the size of the gradient. With a rate of 0.001, a weight that is pushed the same way for 100 steps moves by about $100 \times 0.001 = 0.1$.

Is 0.1 a lot? In `torchvision`, the 3x3 convolutions with 512 output channels start with He initialisation based on the outputs. This is a rule that sets the spread of the random starting weights from the size of the layer (lesson [5.16](../intermediate/16-signals-and-initialisation.md)). Here the spread is

$$
\sqrt{\frac{2}{512 \times 3 \times 3}} = \sqrt{\frac{2}{4608}} = 0.021
$$

Trained weights have another spread, but this gives the scale. A move of 0.1 is almost five times as large as a typical starting weight. After 100 such steps, little of the old weight is left. With a rate of 0.0001 the move is 0.01, about half a typical weight. That is an adjustment and not a replacement.

This is a worst case, since most weights are not pushed the same way every time. But the new head is random, so at the beginning it sends meaningless gradients back into good features.

So we use two learning rates: a normal one for the head, which has everything to learn, and one that is ten times smaller for the backbone. In PyTorch these are called **parameter groups**:

```python
def parameter_groups(model, lr):
    head = {"params": list(model.head.parameters()), "lr": lr}
    if model.mode == "frozen":
        return [head]
    factor = BACKBONE_FACTOR if model.mode == "tuned" else 1.0
    return [{"params": list(model.backbone.parameters()), "lr": lr * factor}, head]
```

The factor of 0.1 is a common starting point, not a law. Another recipe trains the head alone for a while, then unfreezes the rest. Both protect a good backbone from a random head.

## 4. Silent bug one: the wrong normalisation

A pretrained network expects its input on the scale that it was trained on. For these weights, each colour channel had a mean subtracted and was divided by a spread. For red the numbers are 0.485 and 0.229.

What happens if you forget it? Take a red value of 0.5, a middle grey.

- Normalised, the network sees $(0.5 - 0.485)/0.229 = 0.066$, close to zero, as it should for a middle value.
- Not normalised, it sees 0.5. For this network, 0.5 *means* a pixel of $0.485 + 0.5 \times 0.229 = 0.600$.

Without normalisation, black (0) is read as 0.485 and white (1) as 0.714. Every photo arrives as a pale, foggy picture with less than a quarter of its contrast. The network may still recognise something, so the score does not drop to zero. **No error is raised.** You may decide that transfer learning does not work for your data, and never find out why.

The cure is to take the numbers from the weights themselves. In `torchvision`, each set of weights carries its own preprocessing:

```python
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
own = WEIGHTS.transforms()      # resize to 256, crop the centre to 224, scale to 0..1, normalise
```

We go one step further and put the mean and the spread **inside the model**, as buffers. Then all our code can use plain images from 0 to 1, and the numbers are saved in the checkpoint. Nobody can load the model and forget them.

```python
# in BreedNet.__init__
net = resnet18(weights=None if mode == "scratch" else WEIGHTS)
self.backbone = nn.Sequential(*list(net.children())[:-2])       # drops the pooling and the old head
self.head = nn.Linear(net.fc.in_features, num_classes)
self.register_buffer("mean", torch.tensor(own.mean).view(1, 3, 1, 1))
self.register_buffer("std", torch.tensor(own.std).view(1, 3, 1, 1))
if mode == "frozen":
    self.backbone.requires_grad_(False)
```

The forward pass has two halves, because project 5.28 needs the feature maps on their own:

```python
def features(self, images):
    return self.backbone((images - self.mean) / self.std)           # (B, 512, H/32, W/32)

def classify(self, maps):
    return self.head(maps.mean(dim=(2, 3)))

def forward(self, images):
    return self.classify(self.features(images))
```

Do not trust this rewrite. Check it: for one photo, our transform plus our normalisation must give the same numbers as `WEIGHTS.transforms()`. The `--check` option does that.

## 5. Silent bug two: a frozen backbone that moves

You set `requires_grad` to `False` for all backbone weights. You train the head. At the end, the backbone gives different features from before. How?

The answer is BatchNorm. Besides its weights, it holds a running mean and a running variance for every channel ([lesson 5.17](../intermediate/17-normalisation.md)). These are not parameters. They are **buffers**, and no optimiser changes them. The layer updates them itself on every forward pass in training mode. `requires_grad` has no effect on that.

How fast does it go? With PyTorch's default momentum of 0.1, each batch does

$$
\text{running} \leftarrow 0.9 \times \text{running} + 0.1 \times \text{batch}
$$

After 20 batches, the share of the original value is $0.9^{20} = 0.12$. After 100 batches it is $0.9^{100} = 0.00003$. So one short epoch replaces the ImageNet statistics completely.

A frozen backbone must therefore be in evaluation mode, always. But a normal training loop calls `model.train()` at the start of every epoch, and that switches the whole network back. So we change what `train()` means for this model:

```python
def train(self, mode=True):
    super().train(mode)
    if self.mode == "frozen":
        self.backbone.eval()
    return self
```

To test it, copy the whole `state_dict` of the backbone, take one training step, and compare. The `state_dict` holds the buffers too. Comparing only the parameters would miss the bug.

For the **fine-tuned** model we leave BatchNorm in training mode, with 32 photos per batch. With very small batches, say 2 or 4, it can be better to keep the old averages there as well.

## 6. Augmentation: new photos that cost nothing

**Augmentation** changes each training photo a little, at random, every time it is loaded. The network rarely sees exactly the same picture twice, so learning pixels by heart stops paying off.

When you flip a photo and keep the label, you tell the model a fact: *left and right do not matter here*. An augmentation is a piece of knowledge about the task. If it is false, you teach something false.

| Change | Pets | Other tasks |
|---|---|---|
| Mirror left and right | safe: a mirrored beagle is a beagle | wrong for text and for arrows |
| Turn upside down | adds photos that never occur | fine for satellite images |
| Crop part of the photo | safe if enough of the animal is left | wrong for counting objects |
| Shift the colours | risky: coat colour separates some breeds | wrong for sorting ripe from unripe fruit |

We use three: a random crop, a mirror flip, and small changes of brightness and contrast.

```python
v2.RandomResizedCrop(size, scale=(0.5, 1.0)), v2.RandomHorizontalFlip(),
v2.ColorJitter(brightness=0.2, contrast=0.2)
```

The number to think about is `scale`. It is a share of the **area**. The `torchvision` default starts at 0.08, which is good for ImageNet training from zero. A crop with 8% of the area has sides of about $\sqrt{0.08} = 0.28$ of the photo. For a pet, that can be a piece of carpet with the label "Siamese". With 0.5, the sides are about $\sqrt{0.5} = 0.71$ of the photo or more.

**Always look at 20 augmented photos before you train.** If you cannot name the class yourself, the label is no longer true.

Two rules:

- **Training part only.** Validation and test photos get the plain, fixed transform.
- **Split first, then augment.** If you make altered copies and split afterwards, copies of one photo land on both sides.

## 7. The experiment

**The question:** how much is the ImageNet start worth, and is it better to freeze or to tune? The answer should depend on the number of photos, so we test three amounts.

> Run it yourself: `python code/transfer_lab.py --check`, then `python code/transfer_lab.py --quick`, then `python code/transfer_lab.py`

**Data.** From the official training part, 20 photos per breed are for validation, 740 in total. From the rest we take 5 per breed, 20 per breed, or all (about 80). The smaller sets are contained in the larger ones. The official test photos are used for the final scores.

**What keeps it fair:**

- *The same number of updates.* With 5 photos per breed there are only $37 \times 5 = 185$ photos, or 6 batches of 32. Ten normal epochs would be 60 updates, against 920 for the full set, and the small set would lose for that reason alone. So an "epoch" is always 100 batches, drawn with repeats, and every run has 10 of them. Each of the 185 photos is then seen about $32{,}000 / 185 = 173$ times, in different crops. In the full set it is about 11 times.
- *The same effort.* Each method gets three learning rates at each size, and the one with the lowest validation loss wins. The rates differ between the methods, because a new linear head alone can take larger steps.
- *Three seeds* for the chosen setting. A seed changes the head, the order and the crops.
- *Paired ranges.* For each test photo we take the share of seeds that got it right, and subtract method from method ([lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).

**The floor.** The test photos are spread almost evenly over the breeds, so guessing is right about once in 37 times, or 2.7%.

How much can we see? For a score near 80% on 3,669 test photos, the range is $\pm 1.96\sqrt{0.8 \times 0.2 / 3669} = \pm 1.3$ points. On the 740 validation photos it is $\pm 2.9$ points.

### How to read the result

The script prints each accuracy with its range, then two gains for each size: frozen minus scratch, and tuned minus frozen.

| What you see | What it means |
|---|---|
| Frozen beats scratch by a lot at 5 per breed, by less with all photos | The usual hope: prior knowledge matters most when data is short |
| Frozen does **not** beat scratch at 5 per breed | Suspect a bug before a discovery. Run `--check`, and look at normalisation first |
| Tuned minus frozen has a range across zero | No clear reason to tune. Freeze: it is cheaper and has less to go wrong |
| Tuned is worse than frozen at 5 per breed, better with all | A typical pattern of overfitting: 11 million weights need photos |
| Tuned is worse at every size | The backbone rate may still be too high, or the best rate is at the edge of the three we tried |

Then look at the gain for each seed. If the three seeds disagree about the sign, the range over photos is too optimistic, because it knows nothing about luck in training.

## 8. Freeze or tune? A decision

| Your situation | Start with |
|---|---|
| Few photos, similar to everyday photos | Frozen |
| Few photos, very different (X-rays, radar) | Frozen, but expect less. Look for weights from a closer field |
| Many photos, similar | Tuned, small backbone rate |
| Many photos, very different | Tuned, and compare with scratch |

This table only tells you where to *start*. Train the frozen model first in any case. It is the baseline that tuning has to beat.

A trick makes frozen models even cheaper. Without augmentation, each photo always gives the same 512 numbers. Compute them once, save them, and train the head on the saved numbers.

The same choice returns with language models. LoRA ([lesson 7.30](../../07-llm-applications/advanced/30-lora.md)) sits between the two: the old weights stay frozen, and small new matrices learn.

## 9. What does the backbone look for? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Section 2 said that early layers react to edges and later ones to larger things. How can anyone know? Training keeps the pictures fixed and changes the weights. Now turn this around: **keep the weights fixed and change the picture.** The backward pass gives slopes for pixels as easily as for weights.

### A picture that one channel likes

Pick one feature map. Start from a grey picture and move the pixels *up* the slope of its mean value. The result shows what this channel answers to. This is called **feature visualisation**.

By hand, take a "network" with two pixels and the score $s = 2x_1 - x_2$. The slope is $(2, -1)$. From $(0.5, 0.5)$ the score is 0.5. A step of 0.1 gives $(0.7, 0.4)$ and a score of 1.0. We keep pixels between 0 and 1, so the climb ends at $(1, 0)$ with a score of 2. The best picture is bright where the weight is positive and dark where it is negative. It is a drawing of the weights.

In a deep network the plain climb usually finds noise that no photo contains. A common cure is to shift the picture a little at random before each step, so that only patterns which survive a shift can grow ([Olah and others, 2017](https://distill.pub/2017/feature-visualization/)):

```python
for _ in range(steps):
    shift = torch.randint(-8, 9, (2,), generator=generator).tolist()
    moved = image.roll(shift, dims=(2, 3))
    maps = part((moved - model.mean) / model.std)       # the first blocks of the backbone
    loss = -maps[0, channel].mean()                     # minus: we want it large
    image.grad, = torch.autograd.grad(loss, image)
    optimizer.step()                                    # the optimiser holds the image, not the weights
    with torch.no_grad():
        image.clamp_(0, 1)
```

> Run it yourself: `python code/transfer_lab.py --picture 12`

It writes two pictures for channel 12 of the third block group: one from the ImageNet weights, one from random weights. If you can see a pattern on the left only, training put it there. If both look alike, you are looking at the method, not at what was learned. Many channels fit no simple word, so do not force a name on them. Before you call a channel a "fur detector", also look at the real photos that excite it most.

If you start from a photo and not from grey, the network strengthens whatever it already sees a little of. That is **DeepDream**.

### Style transfer: match statistics, not pixels

Now ask for a picture with the *content* of your cat photo and the *style* of a painting. [Gatys and others](https://arxiv.org/abs/1508.06576) did it with a frozen network and two losses on its feature maps:

- **Content:** the maps of one deeper layer should equal those of the photo, cell by cell.
- **Style:** the maps should fire *together* as they do in the painting, no matter where. For maps $i$ and $j$ with $N$ cells, average the product: $G_{ij} = \frac{1}{N}\sum_c F_{ic}F_{jc}$. This table is the **Gram matrix**.

By hand, with a "stripes" map, an "orange" map and four cells:

| Picture | Stripes | Orange | $G$ of stripes and orange |
|---|---|---|---|
| Painting | (1, 1, 0, 0) | (1, 1, 0, 0) | $2/4 = 0.5$ |
| Same pattern, moved | (0, 1, 0, 1) | (0, 1, 0, 1) | $2/4 = 0.5$ |
| Stripes here, orange there | (1, 1, 0, 0) | (0, 0, 1, 1) | $0$ |

The place does not matter, but orange *stripes* do. Each map alone is active in half of the cells every time, so only the product sees the difference.

```python
def gram(maps):                                         # (C, H, W)
    flat = maps.flatten(1)
    return flat @ flat.T / flat.shape[1]                # (C, C)
```

Add the two losses with weights you choose, and climb down on the pixels. A large style weight dissolves the cat. The [official PyTorch tutorial](https://docs.pytorch.org/tutorials/advanced/neural_style_tutorial.html) has the full program. It needs many steps for each picture, so [later work](https://arxiv.org/abs/1603.08155) trained a second network to do it in one pass. What stayed useful is the idea of a **perceptual loss**: compare pictures by the features of a frozen network.

It also gave a warning about our backbones. [Geirhos and others](https://arxiv.org/abs/1811.12231) used pictures whose shape and texture disagree, and found that CNNs trained on ImageNet go mostly by texture, where people go by shape. Your backbone may know fur better than it knows cats.

## 10. Where it breaks

**This example is friendly.** The ImageNet classes that come with these weights [include](https://github.com/pytorch/vision/blob/main/torchvision/models/_meta.py) beagle, pug, boxer, Persian cat and Siamese cat. These are also classes in our data. The backbone was trained to separate some of these very breeds, so a large gain here does not promise one on X-rays or circuit boards. Kornblith and colleagues found that ImageNet weights gave only small benefits on two small sets with fine differences between classes ([paper](https://arxiv.org/abs/1805.08974)). Test on your own data.

**Photos may have been seen before.** We have not checked whether some pet photos are also in ImageNet. If they are, the pretrained models have an unfair advantage on them.

**The backbone brings its habits.** If its training photos often showed one kind of object in one kind of place, the features may mix the two. Project 5.28 tests whether the background plays a role in our breeds.

**Weights have terms.** The `torchvision` project says that its pretrained models [may have their own licences or terms](https://github.com/pytorch/vision#pre-trained-model-license) that come from the training data. Check before you put them in a product.

## Exercises

**1. By hand.** You have 120 product classes. How many weights does the new head of ResNet-18 have? What share of the whole new network is that?

**2. By hand.** A "frozen" backbone was left in training mode for 10 batches. What share of the original running mean is left?

**3. Decide.** Two example results, tuned minus frozen on the same 1,000 test photos. (a) +0.8 points, range from -0.9 to +2.5. (b) +4.1 points, range from +2.2 to +6.0, but one of three seeds shows -0.5. What do you ship, or do next, in each case?

**4. Judge the augmentation.** Which of these keep the label? (a) Mirror flip for reading house numbers. (b) A 90 degree turn for finding ships in satellite images. (c) Strong colour shifts for telling a green from a red apple. (d) A crop with 10% of the area for "is there a dog in this photo?"

**5. Derive an attack (optional).** A trained network can be fooled by a small change of the input. Let $g$ be the gradient of the loss with respect to the pixels. You may change each pixel by at most $\varepsilon$. (a) For a very small change $\delta$, the loss grows by about $g \cdot \delta$. Which $\delta$ makes this largest? (b) Compute it for $g = (0.5, -2, 0.1)$ and $\varepsilon = 0.1$. (c) An image has $3 \times 224 \times 224$ numbers. If the average size of $g$ is 0.001 and $\varepsilon = 0.01$, how much does the loss grow? (d) Write it in PyTorch for `BreedNet`.

**6. Harder.** Remove the augmentation and run the tuned model at 5 per breed and with all photos. Before you run it, write down at which size you expect the larger loss, and why.

<details>
<summary>Answers</summary>

**1.** $512 \times 120 + 120 = 61{,}560$. The new network has $11{,}176{,}512 + 61{,}560 = 11{,}238{,}072$ weights, so the head is 0.55% of it.

**2.** $0.9^{10} = 0.35$, about a third.

**3.** (a) Ship the frozen model. The range contains zero, and the frozen one is simpler. (b) The photos agree, but the training does not. Run more seeds before you decide. If most of them show a gain near 4 points, tune.

**4.** (a) No, mirrored digits are not digits. (b) Yes, there is no "up" in a photo from above. (c) No, the colour is the answer. (d) No. The crop may contain no dog, and the label would still say that there is one.

**5.** (a) Each pixel adds $g_i \delta_i$ on its own, with $|\delta_i| \le \varepsilon$. The best choice is $\varepsilon$ where $g_i$ is positive and $-\varepsilon$ where it is negative, so $\delta = \varepsilon \cdot \text{sign}(g)$. The loss grows by $\varepsilon \sum |g_i|$. This is the **fast gradient sign method**, FGSM.

(b) $\delta = (0.1, -0.1, 0.1)$. The growth is $0.1 \times (0.5 + 2 + 0.1) = 0.26$.

(c) There are 150,528 numbers, so $0.01 \times 150{,}528 \times 0.001 = 1.5$. No pixel changes by more than 1% of the full range, but 150,528 small pushes in the right direction add up. This is a straight-line estimate, and the real loss bends.

(d) The normalisation is inside `BreedNet`, so $\varepsilon$ is on the 0 to 1 scale of the image:

```python
def fgsm(model, images, labels, eps):
    model.eval()
    images = images.clone().requires_grad_(True)
    loss = nn.functional.cross_entropy(model(images), labels)
    grad, = torch.autograd.grad(loss, images)
    return (images + eps * grad.sign()).clamp(0, 1).detach()
```

Compare with random noise of the same size, $\varepsilon$ times a random sign for each pixel. If noise does the same damage, you did not need the gradient.

**6.** At 5 per breed each photo is seen about 173 times, with all photos about 11 times. So the small set gives the network many more chances to learn exact pixels, and augmentation should matter more there.
</details>

## Check yourself

<details>
<summary>Why does a new head need a larger learning rate than the backbone?</summary>

The head is random and has everything to learn. The backbone already holds useful weights, and a large rate would overwrite them within a few hundred steps.
</details>

<details>
<summary>You set requires_grad to False everywhere in the backbone, and its outputs still change after training. Why?</summary>

BatchNorm updates its running mean and variance on each forward pass in training mode. They are buffers, not parameters. Put the backbone in evaluation mode, and make sure that the training loop does not switch it back.
</details>

## Summary

- Transfer learning keeps the backbone of a trained network and replaces the head. For ResNet-18 and 37 breeds, the new part has 18,981 weights and the old part 11,176,512.
- Freeze first, because it is cheap and hard to break. Tune with a small backbone rate if a paired test on your data shows a clear gain.
- Two bugs raise no error: the wrong normalisation, and BatchNorm statistics that move in a frozen backbone. Check both with code.
- An augmentation is a claim about your task. Use only claims that are true, on the training part only.
- Optional: the slope of a score for the pixels shows what a channel answers to (section 9), and it can also fool the network (exercise 5).
- Pets are an easy case, because some of these breeds are ImageNet classes.

**Next: [5.11 Project 1: A Classifier for Your Own Pictures](11-project-own-pictures.md).** So far somebody else took the photos and wrote the labels. In the project you do both, and the hardest mistakes happen before any training.

## Further reading

- Yosinski, Clune, Bengio and Lipson, [*How transferable are features in deep neural networks?*](https://arxiv.org/abs/1411.1792) (2014). Which layers can be moved, tested layer by layer.
- Kornblith, Shlens and Le, [*Do Better ImageNet Models Transfer Better?*](https://arxiv.org/abs/1805.08974) (2018). 16 networks on 12 data sets, frozen and tuned.
- Goodfellow, Shlens and Szegedy, [*Explaining and Harnessing Adversarial Examples*](https://arxiv.org/abs/1412.6572) (2014). The source of exercise 5.

