# 5.35 Learning Without Labels

A camera above a conveyor belt has taken 200,000 photos of machine parts. Somebody has labelled 500 of them. (An example.) A network trained on the 500 learns some of them by heart. The other 199,500 teach nothing.

Can a network learn to see from pictures that nobody has labelled? It needs a task, and the task needs an answer. The trick of **self-supervised learning** is to make a task whose answer is already in the picture.

By the end you will be able to:

- say why comparing pixels does not teach a network what is in a picture
- work out the contrastive loss for pictures by hand and in code
- explain **collapse**, and what stops it in SimCLR, MoCo, BYOL and DINO
- test features honestly with a linear probe
- decide whether to pretrain yourself or to load a finished model

**You need:** augmentation and freezing ([5.10](../beginner/10-transfer-learning.md)), vision transformers ([5.25](../intermediate/25-vision-transformers.md)), and the contrastive loss for text ([7.7](../../07-llm-applications/beginner/07-embeddings.md#the-loss)).

The code is in [`code/self_supervised_lab.py`](../code/self_supervised_lab.py).

> Run it yourself: `python code/self_supervised_lab.py --check` tests the hand sums of this lesson. It needs no data.

## 1. The first idea fails

The obvious task: squeeze a picture into a short vector, rebuild the picture from it, and punish the difference in pixels. This is an **autoencoder**. No labels needed.

*By hand.* Take a row of four pixels with stripes: (1, 0, 1, 0). Compare it with two others:

- the same stripes, one pixel further: (0, 1, 0, 1). The squared error is $1 + 1 + 1 + 1 = 4$.
- plain grey: (0.5, 0.5, 0.5, 0.5). The squared error is $4 \times 0.25 = 1$.

By pixels, grey is four times closer to our stripes than the same stripes one step to the side. That is the opposite of what we want. So a network that is rewarded for small pixel errors spends its effort on brightness and large areas, not on what is shown.

## 2. Puzzles, and how networks cheat

The first answer was to invent puzzles, called **pretext tasks**. Only what the network learns on the way matters.

- **[Rotation](https://arxiv.org/abs/1803.07728).** Turn the picture by 0, 90, 180 or 270 degrees and ask which it was. To know that a dog is upside down, it helps to know what a dog looks like.
- **[Relative position](https://arxiv.org/abs/1505.05192).** Show two tiles and ask where the second lies from the first.

In the second one, the network could tell where a tile came from in the photo, whatever was on it. The cause was the lens. Many lenses bend colours slightly differently, so the colour channels drift apart towards the edge of the photo. The network read the lens error, not the objects.

This is a **shortcut**: a way to the right answer that does not need what you hoped to teach. And a puzzle teaches only what it needs. Rotation says nothing about a round washer, which looks the same at every angle.

## 3. Two views of one picture

A better task starts from a statement that is nearly always true: **if I crop a photo in two ways, both crops still show the same thing.** So their vectors should be close. The vectors of different photos should be far apart.

We take a batch of $N$ pictures and make two random **views** of each: another crop, another brightness, perhaps mirrored. That gives $2N$ views. Each view has one partner, and the other $2N - 2$ views are wrong answers. Each view must pick its partner out of the rest. This is [SimCLR](https://arxiv.org/abs/2002.05709).

The loss is the one from lesson 7.7, with two small changes. All views are of the same kind, so every view asks the question once. And a view must not be compared with itself, because it would always win.

$$
\ell_i = -\ln \frac{e^{s_{i,\text{partner}}/\tau}}{\sum_{j \neq i} e^{s_{ij}/\tau}}
$$

Here $s_{ij}$ is the cosine between views $i$ and $j$, and $\tau$ is the temperature.

### By hand

Two pictures, A and B, so four views. All vectors have length 1:

$$
a_1 = (1, 0) \quad a_2 = (0.8, 0.6) \quad b_1 = (0.6, 0.8) \quad b_2 = (0, 1)
$$

Take $\tau = 0.5$, which doubles each cosine before the exponential.

*View $a_1$.* The cosines with $a_2$, $b_1$, $b_2$ are 0.8, 0.6 and 0. The exponentials of 1.6, 1.2 and 0 are 4.953, 3.320 and 1. The partner gets $4.953 / 9.273 = 0.534$, a loss of 0.627.

*View $a_2$.* The cosines with $a_1$, $b_1$, $b_2$ are 0.8, **0.96** and 0.6. The exponentials are 4.953, 6.821 and 3.320. The partner gets $4.953/15.094 = 0.328$, a loss of 1.114. This view prefers the wrong picture.

The other two are mirror images: $b_2$ has the loss of $a_1$, and $b_1$ the loss of $a_2$. The mean is **0.871**.

```python
def nt_xent(z1, z2, tau=0.5):
    n = len(z1)
    z = F.normalize(torch.cat([z1, z2]), dim=1)      # 2n vectors of length 1
    scores = z @ z.T / tau                           # every view against every view
    scores = scores.masked_fill(torch.eye(2 * n, dtype=torch.bool, device=z.device), float("-inf"))
    partner = (torch.arange(2 * n, device=z.device) + n) % (2 * n)
    return F.cross_entropy(scores, partner)
```

The $-\infty$ on the diagonal gives a view a share of zero for itself. Its partner sits $n$ rows further, and the `%` wraps around.

**A useful number.** If all vectors are equal, every candidate gets the same share, and the loss is $\ln(2N - 1)$. For our four views that is $\ln 3 = 1.099$. For a batch of 256 pictures it is $\ln 511 = 6.24$. A loss that stays there means that nothing is learned.

### The views decide what is learned

The network is told that two views are the same. So it learns to ignore whatever differs between them. **Your augmentations are your labels.**

- *Without changes of colour, there is a shortcut.* Two crops of one photo mostly share their colours. The SimCLR authors showed that a histogram of the colours alone is enough to tell photos apart. So they distort the colours strongly.
- *With changes of colour, colour is lost.* That is right for dogs and wrong for ripe tomatoes.
- *Cropping can remove the subject.* A scratch of 20 pixels may be in one crop and not in the other. Then you teach the network that scratched and clean are the same.

### A head to throw away

SimCLR puts a small network of two layers, the **projection head**, between the features and the loss. After training, the head is deleted and the features *before* it are used. Why? The loss rewards forgetting. The head can do the forgetting and leave the layer below richer. The authors tested it (their table 3): from the features before the head, a small network could tell which of four rotations had been applied with 67.6% accuracy. From the features after the head it was 25.6%, close to the 25% of pure guessing. If your features look poor, first check which layer you took.

## 4. MoCo: many wrong answers on a small machine

More wrong answers make a harder question, so SimCLR used batches of 4,096 pictures on 128 TPU cores. What if your GPU holds 256?

The wrong answers are only vectors to compare with, so we can keep those of earlier batches. [MoCo](https://arxiv.org/abs/1911.05722) stores them in a **queue** of 65,536 vectors. New ones go in at the front and the oldest drop out.

But old vectors were made by an older network. With batches of 256, the oldest are $65{,}536 / 256 = 256$ steps old. If the network has changed a lot since then, the comparison means little. The solution is a second network that makes the stored vectors and changes slowly:

$$
\theta_{\text{slow}} \leftarrow m\,\theta_{\text{slow}} + (1 - m)\,\theta_{\text{fast}}
$$

*By hand.* After 256 steps, the part of the slow network that is still the old one is $m^{256}$.

- With $m = 0.999$: $0.999^{256} = 0.774$. The oldest vector in the queue comes from a network that is still 77% the same mix.
- With $m = 0.9$: $0.9^{256}$ is about $2 \times 10^{-12}$. Nothing is left of it.

The paper tested this with a smaller queue: the linear test gave 59.0% with $m = 0.999$, 55.2% with $m = 0.9$, and training failed with $m = 0$.

**A flaw in both methods:** every other picture counts as wrong. With ten equally common classes and 510 wrong answers, about 51 of them show the same class. We push shoes away from shoes. With few kinds of pictures, such as photos from one belt, this matters more. Do we need the push at all?

## 5. Collapse

Remove the push. Keep only "two views of one picture should be close". There is a perfect answer: **give every picture the same vector.** The distance is zero, the loss is zero, and the features are worthless. This is **collapse**.

It is the best solution of that loss. So ask of every method: *what stops the collapse?*

![Three ways to learn from pictures without labels](../images/against-collapse.svg)

### BYOL: two unequal sides

[BYOL](https://arxiv.org/abs/2006.07733) has two networks. The **online** network learns by gradient. The **target** network is its slow copy, as in MoCo. The online side sees one view and must predict what the target says about the other view, using a small extra network, the **predictor**. No gradient flows into the target.

The constant vector is still a perfect solution. Training just does not go there. The authors removed the parts one at a time (their table 5, accuracy of a linear test on ImageNet):

| Predictor | Slow copy | Accuracy |
|---|---|---|
| yes | yes | 72.5% |
| yes | no | 0.3% |
| no | yes | 0.2% |
| no | no | 0.1% |

With 1,000 classes, 0.1% is guessing. Later, [SimSiam](https://arxiv.org/abs/2011.10566) worked without a slow copy, but not without the stopped gradient: with a gradient into both sides it fell to 0.1%.

Why does it work? A rough picture: if both sides could move, they would meet in the middle, and all pictures would meet with them. With one side held still, the other can only follow. That is an intuition, not a proof.

### Forbid it directly

Another family adds a rule to the loss: the vectors in a batch must stay spread out. [VICReg](https://arxiv.org/abs/2105.04906) adds a penalty when the standard deviation of any output, taken over the batch, falls below 1, and another when two outputs always move together. Recent work continues here. [LeJEPA](https://arxiv.org/abs/2511.08544) (November 2025) pushes the vectors towards the shape of a round Gaussian cloud and needs neither a slow copy nor a stopped gradient. [VISReg](https://arxiv.org/abs/2606.02572) (June 2026) combines the two ideas. Both are young.

### An alarm for your own training

In BYOL a falling loss is no good news, because collapse also has a low loss. Measure the vectors:

1. Scale each to length 1.
2. Take the standard deviation of each output over many pictures, and average.
3. Multiply by $\sqrt{d}$ for vectors of size $d$.

If the vectors point in all directions, the squares of the $d$ numbers add up to 1, so each is about $1/d$, the deviation is about $1/\sqrt{d}$, and the result is about **1**. If all are the same, it is **0**.

There is a half-way case: the vectors differ, but only along a few directions. This [dimensional collapse](https://arxiv.org/abs/2110.09348) can also happen with contrastive losses. `used_directions` in the script counts them from the singular values (lesson [2.25](../../02-maths-for-ml/advanced/25-svd.md)).

> Run it yourself: `python code/self_supervised_lab.py --collapse` trains on small drawn shapes: once with the pull only, once with BYOL and once with SimCLR, next to an untrained network.

Read the spread first. For "pull only" it should go towards 0. Do not be surprised by a small spread in the untrained network: its outputs share a large common part. What counts is whether training raises it. Then compare each accuracy with the *untrained* network, not with zero.

## 6. DINO: a teacher without knowledge

[DINO](https://arxiv.org/abs/2104.14294) uses student and slow copy too, but compares shares instead of vectors. The network ends in 65,536 outputs, and softmax turns them into shares. Think of them as groups without names. The student must give the same shares as the teacher, with cross-entropy as the loss.

The views are unequal. The teacher sees only large crops. The student also sees small ones. From an ear alone, the student must say what the teacher said about the whole dog. So it has to learn that ears belong to dogs.

Collapse can now happen in two ways: all pictures land in one group, or all get equal shares for all groups. DINO uses two operations on the teacher's scores, one against each.

*By hand.* Two groups. The teacher's scores are (3, 1) for picture 1 and (3, 2) for picture 2.

- **Sharpen only**, which means dividing by a small temperature of 0.1. Picture 1 has a gap of $2/0.1 = 20$, and picture 2 a gap of $1/0.1 = 10$. Both get more than 0.9999 for group 1. All pictures are in one group.
- **Centre only.** Subtract the mean score of each group, here (3, 1.5). (DINO uses a running mean over many batches.) The scores become (0, -0.5) and (0, 0.5). At a temperature of 1, the shares of group 1 are 0.622 and 0.378. No group leads any more, but the answers are vague, and training can slide towards 0.5 for everything.
- **Both.** The gaps of 0.5 become 5, and the shares of group 1 are 0.993 and 0.007.

The paper shows that training collapses if either is missing. It also reports a side effect: in a ViT trained this way, the attention of the class token follows the outline of the main object, though nobody showed it one.

### DINOv2 and DINOv3

[DINOv2](https://arxiv.org/abs/2304.07193) added a second task: hide some patches from the student and let it match the teacher's output *for each hidden patch*. It was trained on 142 million pictures, chosen automatically to resemble a set of good collections. In their test, chosen pictures beat unchosen ones on most benchmarks.

[DINOv3](https://arxiv.org/abs/2508.10104) (August 2025) went to 1,689 million pictures and a ViT with 6.7 billion weights. The authors met a problem: with long training, the vectors for whole pictures kept improving while the vectors of single patches got worse. Their repair, **Gram anchoring**, takes all patch vectors of a picture and writes down the cosine of each pair. This table must stay close to the table of an *earlier* version of the network. The large model then taught smaller ones, from 21 million weights up.

## 7. Hide and rebuild

Lesson 5.25 introduced the **masked autoencoder** ([MAE](https://arxiv.org/abs/2111.06377)): hide 75% of the patches and rebuild their pixels. Here is what makes it work.

**Why so much?** Neighbouring patches look alike. If you hide a few, copying the neighbours is a good shortcut. If you hide most, the neighbours are gone too.

**Why is it cheap?** The large encoder sees only visible patches. *By hand:* of 196 patches, 49 remain. The pairs in attention fall from $196^2 = 38{,}416$ to $49^2 = 2{,}401$, which is 16 times fewer.

![A masked autoencoder: 49 of 196 patches go through a large encoder. A small decoder gets them together with 147 placeholders and rebuilds the picture. The error counts only on hidden patches.](../images/masked-autoencoder.svg)

The large box sees a quarter of the picture, and it is the only part you keep. The decoder is small and is thrown away after training.

```python
def random_masking(tokens, hidden_share=0.75):
    b, n, d = tokens.shape
    keep = int(n * (1 - hidden_share))
    visible = torch.rand(b, n, device=tokens.device).argsort(dim=1)[:, :keep]   # a random choice per picture
    mask = torch.ones(b, n, dtype=torch.bool, device=tokens.device)
    mask.scatter_(1, visible, False)                         # True where hidden
    return tokens.gather(1, visible[:, :, None].expand(-1, -1, d)), mask
```

The positions must be added *before* this step, or the encoder does not know where its patches come from. The loss is taken on hidden patches only.

But section 1 called pixel errors a bad teacher. It shows: MAE features are weaker under a linear layer, and strong after tuning. In the paper's comparison of ViT-L models, a contrastive model scored 77.6% with a linear layer and MAE 73.5%. After tuning all layers, MAE had 84.9% and the contrastive model 84.1%.

A third way keeps the hiding and drops the pixels: predict the *features* of the hidden part, as a slow copy sees them. This is the idea behind the patch task of DINOv2 and behind the JEPA models of lesson [5.42](42-world-models-and-robots.md).

## 8. Did it learn anything?

The pretraining loss cannot tell you. There are three common tests, and all need some labels:

| Test | What is trained | What it tells you |
|---|---|---|
| nearest neighbours | nothing | whether similar pictures already lie close together |
| **linear probe** | one linear layer on frozen features | whether the classes can be separated by a flat cut |
| fine-tuning | everything | how good the network is as a starting point |

The MAE numbers above show that the tests can disagree about who is best. Choose the one that matches your use.

**Keep the probe honest:**

- Use `eval()`, so that BatchNorm does not move (lesson 5.10). Scale the features with numbers from the training part only.
- Choose the strength of regularisation inside the labelled training pictures. With 100 labels, a validation set of 5,000 labelled pictures is a cheat.
- Always probe an **untrained** network too. Its score is your zero.
- Keep the test pictures out of the pretraining as well. Near copies count too: 30 photos of the same part must all be on one side.

## 9. What you do at work

You will rarely start from zero. Load a finished model, freeze it and probe it (this snippet follows the documentation and was not run with the real weights):

```python
from transformers import AutoImageProcessor, AutoModel

processor = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
model = AutoModel.from_pretrained("facebook/dinov2-small").eval()
inputs = processor(images=photos, return_tensors="pt")
with torch.no_grad():
    tokens = model(**inputs).last_hidden_state       # (B, 1 + patches, size)
whole, places = tokens[:, 0], tokens[:, 1:]          # class token, patch tokens
```

Use `whole` for classes and search, and `places` for segmentation and depth. Check that slice for each model: DINOv3 puts extra tokens, called registers, between the class token and the patches.

Read the licence too. DINOv2 is under [Apache 2.0](https://github.com/facebookresearch/dinov2). DINOv3 has [its own licence](https://github.com/facebookresearch/dinov3), and you must request access to the weights. (Checked 2026-12-23.)

| Your case | Start with |
|---|---|
| Everyday photos, few labels | Frozen DINOv2 or DINOv3 with a linear layer |
| You want to search with words | CLIP ([7.22](../../07-llm-applications/intermediate/22-clip.md)). The models of this lesson know no words |
| Pictures unlike photos (microscope, radar, X-ray), many unlabelled, few labelled | Probe a finished model first. If it is poor, *continue* its pretraining on your pictures |

Look for a model from your field first. DINOv3 also comes in a version trained on satellite pictures.

## 10. Lab: how many labels does it save?

You have 55,000 Fashion-MNIST pictures and labels for only 100 or 1,000 of them. Does pretraining on the rest help? The script pretrains the residual network of lesson 5.19 without labels, once with rotation and once with SimCLR. Then it compares:

- a probe on the untrained, the rotation and the SimCLR features
- training from zero with the few labels only
- tuning the SimCLR network with the same few labels

All methods get the same labelled pictures, and every setting is chosen inside them. Three seeds change the start, the order and the choice of labelled pictures. Differences come with a bootstrap range over the test pictures.

> Run it yourself: `python code/self_supervised_lab.py --quick` for a short trial, then `python code/self_supervised_lab.py`

**How to read it**

- *SimCLR probe above untrained probe.* The pretraining taught something. This is the first thing to check.
- *Rotation close to SimCLR.* Possible here: clothes have a clear "up", so rotation is a fair puzzle.
- *Tuning beats "labels only" at 100 labels, and less at 1,000.* The usual hope: free pictures replace labels.
- *No gain.* Look at the spread first. Then draw 20 pairs of views. If you cannot see that a pair belongs together, the crop is too strong. Otherwise report that it did not help.

## 11. Where it breaks

**The views remove what you need.** You train with mirrored pictures and later must tell left shoes from right ones. *Check:* probe for the property itself first.

**The data is lopsided.** If 95% of the photos show an empty belt, a random batch contains mostly empty belts, and the contrastive loss pushes them apart by dust and light. Remove near copies and balance the set.

## Exercises

**1. By hand.** Work out the loss of view $a_1$ in section 3 with $\tau = 0.1$. (Answer: the exponentials of 8, 6 and 0 are 2,981, 403.4 and 1. The partner gets 0.881, a loss of 0.127.)

**2. Collapse.** What is the SimCLR loss of a collapsed network with 128 pictures in a batch? (Answer: $\ln(2 \times 128 - 1) = \ln 255 = 5.54$.)

**3. Choose the views.** You want to find tumours by their colour in microscope pictures, which have no "up". Which would you use: rotation as a puzzle, rotation as an augmentation, strong colour changes? (Answer: rotation as an augmentation is good, because direction carries no meaning. As a puzzle it is unsolvable. Strong colour changes remove what you need, so use weak ones that copy the real differences between labs.)

## Check yourself

<details>
<summary>Your BYOL loss falls quickly to almost zero. Good news?</summary>

You cannot know from the loss. A constant output also gives zero. Measure the spread of the vectors and probe the features.
</details>

<details>
<summary>What stops collapse in SimCLR, in BYOL, in DINO and in MAE?</summary>

SimCLR: the push away from other pictures. BYOL: the predictor and a target that gets no gradient. DINO: centring and sharpening of a slow teacher. MAE: each picture has its own pixels as the answer.
</details>

## Summary

- Self-supervised learning makes tasks whose answers are already in the picture. Pixel errors and simple puzzles invite shortcuts.
- Two views of one picture should agree. The views decide what the features ignore, so choose them for your task.
- Agreement alone has a worthless perfect solution, collapse. Every method needs a reason why it does not end there.
- DINO models learn with a slow copy as teacher. MAE hides most of the picture and rebuilds it.
- Judge features with a probe, next to an untrained network. At work, start from a finished model.

**Next: [5.36 From Flat Pictures to 3D](36-three-dimensions.md).** A photo has lost the distance to everything in it. We get it back.

## Further reading

- Chen and others, [*A Simple Framework for Contrastive Learning of Visual Representations*](https://arxiv.org/abs/2002.05709) (2020). SimCLR. Clear experiments on views, heads and batch sizes.
- Caron and others, [*Emerging Properties in Self-Supervised Vision Transformers*](https://arxiv.org/abs/2104.14294) (2021). DINO. Section 5.3 is about collapse.
- Siméoni and others, [*DINOv3*](https://arxiv.org/abs/2508.10104) (2025). Long. Read section 4 on patch features that get worse.
