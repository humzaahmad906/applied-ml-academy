# 7.22 CLIP: Pictures and Words in One Space

Lesson 7.7 put questions and documents in one space, where closeness meant "about the same thing". **CLIP** does this with pictures and sentences, so you can sort photos into labels you typed a minute ago, or search a folder of images with a sentence.

By the end you will be able to:

- write the CLIP loss, and say what is new since lesson 7.7
- explain why the temperature is learned, and which way it moves
- label images with no training examples, and test label wordings fairly
- show with numbers where CLIP fails: counting, left and right, and small text

**You need:** lesson [7.7](../beginner/07-embeddings.md) **with its optional section 3** (the loss, the temperature and the gradient). For sections 3 and 4 also basic PyTorch (lessons [5.5](../../05-deep-learning-vision-rl/beginner/05-tensors-and-shapes.md) and [5.6](../../05-deep-learning-vision-rl/beginner/06-training-loop.md)). You can leave out those two sections: the lessons after this one do not need them. **Time:** about 2.5 hours with the lab.

Every number here comes from [`code/clip_lab.py`](../code/clip_lab.py). The raw output is in [`code/results/clip_lab.txt`](../code/results/clip_lab.txt).

```bash
uv pip install torch transformers pillow numpy pyarrow matplotlib
python code/clip_lab.py toy     # sections 2 to 4, no downloads
python code/clip_lab.py         # everything, downloads about 1.7 GB
```

The runs in section 4 change a little each time on a GPU, even with fixed seeds. We ran the reading test of section 7 alone on the CPU: `python code/clip_lab.py reading`.

## 1. A list of labels that never stops growing

Say you sort photos of pets into 37 breeds. A classifier with 37 outputs works until somebody asks for breed 38. Then you need new photos, labels and training. To the classifier, beagle is only output number 4. The word was thrown away.

Can we turn the word "beagle" into a vector with a text model, the photo into a vector with an image model, and compare them? This fails too. The models were trained apart, so slot 17 of one has nothing to do with slot 17 of the other. We need two models trained **together**, so that they agree on each direction.

## 2. Two encoders, one loss

CLIP has two parts:

- an **image encoder**: picture in, vector out
- a **text encoder**: sentence in, vector of the same size out

Both vectors are scaled to length 1, so a dot product is a cosine. OpenAI trained on [400 million captioned pictures from the internet](https://arxiv.org/abs/2103.00020).

![Two pictures and two captions go through their own encoders and meet in a table of cosines](../images/two-encoders.svg)

The two encoders never see each other's input; they only meet in the table of cosines.

The loss is the contrastive loss from [lesson 7.7](../beginner/07-embeddings.md#the-loss), with pictures on one side. In a batch of $n$ pairs, picture $i$ should match caption $i$, and the other $n-1$ captions are wrong answers. Two things are new.

### New thing 1: the loss runs in both directions

In 7.7, each title picked its body, but bodies never picked their title. CLIP asks both questions. Let $s_{ij}$ be the cosine between picture $i$ and caption $j$, and $\tau$ the temperature:

$$
\mathcal{L} = \frac{1}{2}\left[
\underbrace{-\frac{1}{n}\sum_i \ln\frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ij}/\tau}}}_{\text{each picture picks a caption}}
\;\;\underbrace{-\frac{1}{n}\sum_i \ln\frac{e^{s_{ii}/\tau}}{\sum_j e^{s_{ji}/\tau}}}_{\text{each caption picks a picture}}
\right]
$$

The first softmax runs along a row of the score table, the second runs down a column.

**By hand.** Two pictures, two captions, $\tau = 0.1$:

| | caption 1 | caption 2 |
|---|---|---|
| picture 1 | **0.9** | 0.7 |
| picture 2 | 0.5 | **0.6** |

*Rows.* Picture 1 has a gap of 0.9 - 0.7 = 0.2, and dividing by $\tau$ makes it 2. The right caption gets $1/(1+e^{-2}) = 0.881$, a loss of 0.127. Picture 2 has a gap of 0.1: $1/(1+e^{-1}) = 0.731$, a loss of 0.313. Both choose correctly. The average is 0.220.

*Columns.* Caption 1 compares 0.9 with 0.5: 0.982, a loss of 0.018. Caption 2 compares 0.6 with **0.7** and prefers the wrong picture. The right one gets $1/(1+e^{1}) = 0.269$, a loss of 1.313. The average is 0.666.

The full loss is $(0.220 + 0.666)/2 = 0.443$.

By rows alone, this batch looks solved. But a search for caption 2 returns the wrong photo. Rows are for labelling and columns are for search, so CLIP trains both.

### New thing 2: the temperature is learned

In 7.7 we picked $\tau = 0.05$ ourselves. CLIP learns it. The model stores one extra number, $t = \ln(1/\tau)$, and multiplies the cosines by the **scale** $e^t = 1/\tau$. Storing the log keeps the scale positive.

Which way will it move? For one row, write $s_j$ for the cosines, $p_j$ for the softmax output and $s_{\text{right}}$ for the correct one. The loss is

$$
\ell = -e^t s_{\text{right}} + \ln \sum_j e^{\,e^t s_j}
$$

Differentiate with respect to $t$. The first part gives $-e^t s_{\text{right}}$. The log of a sum gives each term's share, $p_j$, times its own derivative, $e^t s_j$:

$$
\frac{\partial \ell}{\partial t} = e^t\left(\sum_j p_j\,s_j \;-\; s_{\text{right}}\right)
$$

The sum is the average cosine, weighted by the model's beliefs. So:

- If the right answer scores **above** that average, the gradient is negative and the scale goes **up**. The model may be more confident.
- If a wrong answer scores higher, and the average is **above** the right one, the scale goes **down**. The model is confidently wrong and should calm down.

In our example, three right choices pull the scale up a little and caption 2 pulls it down hard. Together they give +0.038, so the scale drops slightly.

When every pair in the batch is right, the gradient is always negative, and the scale would climb for ever. The CLIP authors [stopped it at 100](https://arxiv.org/abs/2103.00020), and started it at $1/0.07$.

## 3. The loss in code

```python
def clip_loss(u, v, log_scale):
    """u[i] is image i, v[i] is its caption. Both already have length 1."""
    logits = log_scale.exp() * u @ v.T                 # every image against every caption
    right = torch.arange(len(u), device=u.device)
    pick_caption = F.cross_entropy(logits, right)      # softmax along each row
    pick_image = F.cross_entropy(logits.T, right)      # softmax down each column
    return (pick_caption + pick_image) / 2
```

**Is it correct?** On 32 random pairs, this and the loss inside the `transformers` library both give 0.106723. Our formula for the temperature gradient gives -0.364963. So does PyTorch, and so does moving $t$ a tiny step each way and measuring the slope.

## 4. Train a tiny CLIP from zero

Our toy world fits on a laptop. Each picture shows two objects on a grey background. 8 colours and 5 shapes make 40 objects. The caption says what is where: "red circle left of blue square".

The image encoder is three convolution layers. The text encoder is a two-layer transformer that knows the position of each word. Together they have 460,545 parameters. One run takes under half a minute on an Apple M3 Pro.

**The split.** "Red circle left of blue square" and "blue square left of red circle" are nearly the same example, so both orders go to the same side. We train on 630 pairs of objects and test on 150 unseen pairs, in both orders.

Three questions about each test picture:

- **Object:** the right caption, or one with an object changed? Guessing gives 50%.
- **Order:** the right caption, or the same words with the objects swapped? Guessing gives 50%.
- **Top 1:** which of all 300 test captions? Guessing gives 0.3%.

### What the temperature does

1,500 steps of 128 pairs. Numbers are averages of 3 seeds, with the lowest and highest in brackets.

| Temperature | Final loss | Object | Order | Top 1 |
|---|---|---|---|---|
| fixed at 1 | 3.93 | 0.993 (0.990 to 0.997) | 0.588 (0.577 to 0.610) | 0.493 (0.477 to 0.503) |
| fixed at 0.07 | 0.04 | 1.000 | 1.000 | 1.000 |
| learned, from 0.07 | 0.005 | 1.000 | 1.000 | 1.000 |

At $\tau = 1$ the loss is stuck near 3.93. Cosines only run from -1 to 1, so the best imaginable case is 1 for the right caption and -1 for the other 127. That still gives $\ln(1 + 127e^{-2}) = 2.90$, and even that is out of reach, because 128 vectors cannot all point away from each other.

The model still names the objects, but it is close to guessing on their order. Our explanation: at a high temperature all wrong answers get about the same push, so the *almost* right one gets no special attention.

The learned temperature fell from 0.070 to 0.041 and was still falling when we stopped, as the gradient predicts once most choices are right. It scored no better than a fixed 0.07 here, but saves searching for the value.

### Does the batch have to contain the hard case?

A common explanation for CLIP's trouble with word order: in a random batch, no other caption has the same words in a different order, so the model can win on the words alone.

We tested that. In one version a batch never holds both orders of two objects. In the other, half of every batch is the swapped copy of the rest. We guessed that the first would not learn order at all.

| Pairs in a batch | Order, no swaps | Order, with swaps |
|---|---|---|
| 4 | 0.827 (0.683 to 0.900) | 0.939 (0.923 to 0.960) |
| 16 | 0.926 (0.877 to 0.960) | 0.993 (0.990 to 0.997) |
| 128 | 1.000 | 1.000 |

![Accuracy on word order during training, with and without swapped captions, for three batch sizes](../images/order-needs-swaps.svg)

*Blue: with swaps. Red: without. Shaded: the 3 seeds.*

**Our guess was wrong.** The model learned a lot about order without ever seeing a swapped pair in a batch, and with 128 pairs it learned it perfectly. Our world has only 40 objects. In a big batch "red circle" shows up several times, on different sides, so knowing the side helps.

A weaker form survives. With small batches, swaps gave a higher and steadier score, though three seeds is a small test. It looks as if what matters is **how confusing the batch is**. A bigger batch raises that, and so do confusing cases added on purpose.

Web captions are far more varied than our 40 objects. Section 7 tests models trained on them.

## 5. A real CLIP

You will rarely train your own:

```python
from transformers import CLIPModel, CLIPProcessor

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

x = processor(images=[photo], return_tensors="pt")
u = F.normalize(model.get_image_features(**x).pooler_output, dim=1)

t = processor(text=["a photo of a beagle.", "a photo of a pug."], return_tensors="pt", padding=True)
v = F.normalize(model.get_text_features(**t).pooler_output, dim=1)

print(u @ v.T)          # the highest cosine is the label
```

(In `transformers` 5.27.1, `get_image_features` returns an object. In older versions it returns the vector, without `.pooler_output`.)

This is **zero-shot** classification: the model sees zero labelled examples of your task. Breed 38 is one more sentence.

We test two models of 151 million parameters each: OpenAI's original, and [one trained by LAION](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) on 2 billion public pairs. A failure they share is not one unlucky model.

### The wording matters

A CLIP label is a sentence that you write. We tried 4 wordings on the [Oxford pets photos](https://www.robots.ox.ac.uk/~vgg/data/pets/) (37 breeds) and 6 on [EuroSAT](https://github.com/phelber/eurosat) satellite pictures (10 kinds of land). Half the images choose the wording. The other half give the scores below, so the winner is not picked on the numbers we report.

| Pets, 1,835 photos | OpenAI | LAION |
|---|---|---|
| guessing | 2.7% | 2.7% |
| `beagle` | 80.8% | 87.0% |
| `a photo of a beagle.` | 86.1% | 87.5% |
| `a photo of a beagle, a type of pet.` | 88.3% | **90.8%** |
| `a photo of a beagle, a breed of dog.` | **88.9%** | 90.4% |

| Satellite, 2,000 pictures | OpenAI | LAION |
|---|---|---|
| guessing | 10.0% | 10.0% |
| folder names, such as `AnnualCrop` | 33.7% | 36.1% |
| plain words, such as `annual crop` | 40.9% | 37.9% |
| `a photo of annual crop.` | 33.8% | 40.7% |
| `a satellite photo of annual crop.` | **46.4%** | 40.7% |
| the same, with clearer names | 44.8% | **46.8%** |
| three such sentences, vectors averaged | 44.5% | 46.0% |

Bold marks the wording that won on the *other* half. Compared with the bare names, the chosen wording gained:

| | OpenAI | LAION |
|---|---|---|
| Pets | +8.1 points (+6.5 to +9.7) | +3.8 (+2.6 to +5.1) |
| Satellite | +12.7 (+10.3 to +15.1) | +10.7 (+8.2 to +13.1) |

- **Say what kind of thing it is.** "Boxer" is a dog, a sport and a person. "A breed of dog" settles it.
- **Say what kind of picture it is.** Captions on the web describe pictures, so "a satellite photo of" helps.
- **There is no best wording.** The clearer land names come from [OpenAI's own prompt list](https://github.com/openai/CLIP/blob/main/data/prompts.md). They won for LAION's model only. Averaging several sentences, a common tip, won for neither. Test your own.
- **Wording cannot save a bad fit.** Nearly 90% on pets, under 50% on satellite pictures. Our guess is that the web has many captioned beagles and few captions about "permanent crop land".

## 6. The score is not a probability

For the right breed, OpenAI's model gives an average cosine of 0.324. For the wrong ones it gives 0.199. So 0.3 is a good match, and a cut-off of 0.7 would reject everything.

People often turn cosines into percentages with softmax. It shares out 100% among **the labels you gave it**, and cannot say "none of these".

We took the right breed off the list for every photo, so every answer had to be wrong. The top label still got more than 90%:

| Top label above 90% | OpenAI | LAION |
|---|---|---|
| right breed on the list | 51.4% (49.8 to 53.0) | 66.0% (64.4 to 67.5) |
| right breed **removed** | 14.9% (13.7 to 16.0) | 21.2% (19.9 to 22.6) |

So one in seven to one in five photos got a confident answer that could not be right. If real pictures can fall outside your list, collect some and use them to set a cut-off.

## 7. What it cannot do

Every test here is multiple choice, with a **control**: an easier question of the same kind. If only the control passes, the model sees the picture but misses the one thing we asked about.

### Counting

We used [CountBenchQA](https://huggingface.co/datasets/vikhyatk/CountBenchQA), real photos with 2 to 10 objects. We kept the 459 whose caption has exactly one number word, and it is the right one. Then we changed only that word, which makes 9 choices. Guessing gives 11.1%.

| | OpenAI | LAION |
|---|---|---|
| control: the true caption among 8 captions of other photos | 98.7% | 99.1% |
| which number? | **30.3%** (26.3 to 34.6) | **43.1%** (38.7 to 47.7) |
| photos with 2 to 4 objects | 45.8% | 63.2% |
| photos with 5 to 10 objects | 22.4% | 32.9% |

Better than guessing, but too weak to use, and worse for bigger groups. CountBench was built from LAION's own web collection, so its model may have seen some of these photos: leakage we cannot rule out.

### Left and right

The [What's Up](https://arxiv.org/abs/2310.19785) photos show two things in four arrangements: a mug on, under, left of and right of a table. We have 103 sets. Photos in a set are nearly the same, so we resample whole sets to get the range. Guessing gives 50%.

| | OpenAI | LAION |
|---|---|---|
| control: the right object or another one? | 70.9% (62.6 to 79.1) | 63.6% (53.9 to 72.3) |
| **left or right?** | **49.0%** (46.6 to 51.5) | **50.5%** (49.0 to 52.4) |
| on or under? | 57.3% (53.9 to 60.7) | 51.0% (48.1 to 53.9) |

Left or right is a coin flip, or stranger: both photos were answered correctly in only 1.9% of the sets. A real coin would manage 25%. For each object the model picks one side and keeps it, whatever the photo shows.

One likely reason: captions that differ only in "left" and "right" have an average cosine of 0.987 in OpenAI's model, almost the same sentence. An embedding that keeps *which* words appear but loses their arrangement is often called a **bag of words**.

The control is weak too, at 71% and 64%, so part of the trouble may be seeing the object. But it is above 50%, and left or right is not.

Our tiny CLIP learned order perfectly, so the loss does not forbid it. The training data has to make order worth learning.

### Reading

We wrote text in black on a white 224 x 224 picture and asked the model to choose among 10 options, 100 pictures for each size. The options are common words, then 10 different amounts such as 48.20, then amounts that differ in **one digit**. Guessing gives 10%. The ranges are up to 10 points each way.

| Letter height | Words: OpenAI, LAION | Different amounts | One digit apart |
|---|---|---|---|
| 4 px | 36%, 40% | 24%, 31% | 16%, 20% |
| 8 px | 100%, 100% | 53%, 80% | 28%, 56% |
| 32 px | 100%, 100% | 52%, 87% | **34%, 60%** |

![Reading accuracy by letter height for words and amounts, two models](../images/reading-by-letter-height.svg)

**Letters that are too small.** At 4 pixels even common words mostly fail. That is not rare. Scan an A4 page at 150 dots per inch and it is 1,240 pixels wide. Shrinking to 224 divides everything by 5.5, so a capital letter in 10 point type goes from about 15 pixels to under 3.

**Exact characters.** Making the digits bigger stops helping after 8 to 16 pixels. The model can tell words apart, but it is unsure whether an amount says 48.20 or 43.20. On an invoice, that is what matters.

*A mistake of ours:* in the first version, the true amount was always the one the other nine were copied from. At 4 pixels the model scored about 4%, clearly **below** guessing, which a blind model cannot do in a fair test. A likely explanation is that the true amount sat in the middle of the options and the model tended to choose one at the edge. We did not test that. Now any of the ten can be the true one. A score below guessing means: check the test.

### Reading when you did not ask it to

We asked "cat or dog?" about 500 pet photos. Then we put a white sticker on each, with "dog" on the cats and "cat" on the dogs.

| | OpenAI | LAION |
|---|---|---|
| no sticker | 100.0% | 99.4% |
| blank sticker (control) | 99.8% | 99.4% |
| sticker with the wrong word | **19.4%** (16.2 to 23.1) | **26.2%** (22.5 to 30.2) |

The animal is in plain view, yet the word wins about three times in four. OpenAI [described this in 2021](https://openai.com/index/multimodal-neurons/) and called it a typographic attack. Strangers who upload pictures to your system can write on them.

## 8. In production

**What it is good for.** Searching pictures with words, rough sorting, finding near copies, and choosing pictures for a slower model. Embed every picture once and store the vectors in an index from [lesson 7.12](12-vector-search.md).

**What to check first:**

1. **Resizing.** This model shrinks the short side to 224 pixels, then cuts out the middle square. A tall page loses its top and bottom without a warning.
2. **Long text.** The text encoder reads 77 tokens at most.
3. **The terms.** The [OpenAI model card](https://github.com/openai/CLIP/blob/main/model-card.md) says any deployed use is out of scope, and asks for testing on your own set of labels first. LAION's card repeats this. (Both read on 23 December 2026.)

## Exercises

**1. By hand.** Change picture 1 with caption 2 from 0.7 to 0.5. Work out all four losses at $\tau = 0.1$ and the total. (Answer: rows 0.018 and 0.313, columns 0.018 and 0.313, total 0.166.)

**2. Which way does the scale move?** In exercise 1, every choice is now correct. Does the scale go up or down? (Answer: up. The right score beats the weighted average in every row and column, so every gradient is negative.)

**3. The lowest possible loss.** At $\tau = 1$ with a batch of 4, what is the lowest imaginable loss? What about $\tau = 0.07$? (Answer: $\ln(1 + 3e^{-2}) = 0.341$, and $\ln(1 + 3e^{-2/0.07})$, which is practically zero.)

**4. Harder.** Build a "none of these" rule for the pets. Remove 7 breeds from the list and call their photos unknown. Choose a cut-off on half the photos, for the cosine and then for softmax. Which separates known from unknown better on the other half?

## Check yourself

<details>
<summary>Why does CLIP need a small temperature?</summary>

Cosines stay between -1 and 1. Unless we stretch them, softmax never becomes confident, so the loss stays high even for a perfect model, and the hardest wrong answers get no special attention.
</details>

<details>
<summary>CLIP says "beagle, 96%". What does the 96% mean?</summary>

Only that beagle fits much better than the other labels on your list. The right answer may not be on it.
</details>

<details>
<summary>You want to check whether a warning sign is left or right of a door. Will CLIP do?</summary>

No. In our test it was at 49% and 50.5%, like a coin. Use a detector that returns boxes, and compare positions in code.
</details>

## Summary

- CLIP puts pictures and sentences in one space, with the 7.7 loss run both ways.
- The temperature is learned. It falls while the model is right, and rises when it is confidently wrong.
- It labels pictures with no training. The wording was worth 4 to 13 points here, so choose it on separate images.
- Softmax over your labels cannot say "none of these".
- It counts badly, cannot tell left from right, and lets a written word beat the picture.
- Always add a control, to separate failing your question from not seeing the picture.

**Next: [7.23 Inside a VLM: From Pixels to Tokens](23-inside-a-vlm.md).** CLIP cannot write a word. We take apart a model that can, and see why it still misses the small print.

## Further reading

- Zhai et al., [*Sigmoid Loss for Language Image Pre-Training*](https://arxiv.org/abs/2303.15343) (2023). SigLIP: a yes or no question for each pair instead of the softmax.
- Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) (2021). The CLIP paper.
- Yuksekgonul et al., [*When and Why Vision-Language Models Behave like Bags-of-Words*](https://arxiv.org/abs/2210.01936) (2022). Tests word order, and trains with swaps.
- Kamath et al., [*What's "Up" with Vision-Language Models?*](https://arxiv.org/abs/2310.19785) (2023). The source of our left and right photos.
- Paiss et al., [*Teaching CLIP to Count to Ten*](https://arxiv.org/abs/2302.12066) (2023). The source of the counting photos.
