# 5.26 Vision Transformers

Take a picture of 28 x 28 pixels with a small square in the top-left corner and another in the bottom-right corner. Each square is either dim or bright. The question is: **are the two equally bright?**

The `SmallCNN` of lesson [5.9](../beginner/09-small-cnn.md) cannot, however long you train it. We will prove that in a moment. The reason is simple: no part of that network ever sees both corners at once.

A **vision transformer**, or **ViT**, is built the other way round. It cuts the picture into tiles, and from the first layer every tile can look at every other tile. That sounds like a clear win. It is not, and we will see the price.

By the end you will be able to:

- turn a picture into a row of tokens and build a small ViT
- work out one attention step by hand
- say why the model needs positions, and prove what happens without them
- compare a ViT with a CNN fairly at several data sizes
- argue for either one, given the data you have

**You need:** the receptive field ([5.9](../beginner/09-small-cnn.md)), residual connections ([5.19](19-residual-networks.md)), LayerNorm ([5.17](17-normalisation.md)) and softmax ([5.4](../beginner/04-many-classes.md)).

The code is in [`code/vit_lab.py`](../code/vit_lab.py).

> Run it yourself: `python code/vit_lab.py --check` tests the hand sums and both proofs of this lesson. It needs no data and no training.

## 1. What the small CNN cannot do

After its last pooling layer, each cell of `SmallCNN` sees 10 x 10 pixels. Our squares are 4 x 4, in opposite corners of a 28 x 28 picture. To touch both, a cell would have to cover rows 4 to 25, which is 22 rows. So every cell sees the first square, or the second, or neither.

Then the network averages all cells and applies one linear layer. An average is a sum, and a linear layer keeps sums. So each class score has this form:

$$
\text{score} = \text{base} + f(\text{first square}) + g(\text{second square})
$$

Let $s$ be the score for "equal" minus the score for "different". Write D for dim and B for bright. The formula forces

$$
s(D, D) + s(B, B) = s(D, B) + s(B, D)
$$

because both sides contain the same four terms: $f(D)$, $f(B)$, $g(D)$, $g(B)$, and the base twice.

The right answers need $s(D,D)$ and $s(B,B)$ above zero, so the left side is positive. They need $s(D,B)$ and $s(B,D)$ below zero, so the right side is negative. That is a contradiction. For any weights, at least one of the four pictures comes out wrong. If all four are equally common, the best possible accuracy is 75%.

It is XOR from lesson [5.2](../beginner/02-one-neuron.md), with corners in place of inputs.

**This is not a proof against CNNs.** A deeper CNN has cells that see the whole picture, and then the argument falls apart. The exact claim is: a CNN can relate two places only after enough layers for one cell to cover both. With 3x3 layers and no pooling, covering 28 pixels takes 14 layers, since $1 + 2 \times 14 = 29$. Attention needs one.

## 2. A picture as a row of tokens

A transformer works on a row of vectors, called **tokens**. In text, a token is a piece of a word. In a picture we use square tiles, called **patches**.

*By hand.* A picture of 32 x 32 with patches of 4 x 4 has $32/4 = 8$ patches on each side, so $8 \times 8 = 64$ tokens. With three colours, one patch holds $4 \times 4 \times 3 = 48$ numbers. One linear layer, the same for all patches, turns these 48 numbers into a vector of the size the model works with. This step is the **patch embedding**.

You already know a layer that does all this. A convolution with kernel 4 and stride 4 takes a 4 x 4 window, multiplies it with shared weights, and jumps to the next window without overlap. That is a patch embedding:

```python
self.embed = nn.Conv2d(in_channels, dim, kernel_size=patch, stride=patch)
x = self.embed(images).flatten(2).transpose(1, 2)   # (B, tokens, dim)
```

`flatten(2)` joins height and width into one axis, and `transpose` puts the tokens before the channels. The script checks this against plain cutting.

![Picture in patches, a row of tokens, blocks, a mean and the class scores](../images/vit.svg)

## 3. One attention step by hand

In **attention**, each token asks a question of all tokens and takes home a mix of their answers. For that, each token makes three vectors, each with its own learned linear layer:

- a **query**: what am I looking for?
- a **key**: what do I have to offer?
- a **value**: what do I hand over if someone picks me?

The score between two tokens is the dot product of the query of one and the key of the other. Softmax turns the scores into shares that add up to 1. The output is the mix of the values with these shares.

*By hand.* One query and three tokens:

| Token | Key | Value | Score with query (1, 0) |
|---|---|---|---|
| 1 | (1, 0) | (10, 0) | 1 |
| 2 | (0, 1) | (0, 10) | 0 |
| 3 | (1, 1) | (5, 5) | 1 |

1. Divide the scores by $\sqrt{2}$, because the keys have 2 numbers: 0.707, 0, 0.707.
2. Softmax. The exponentials are 2.028, 1 and 2.028, and their sum is 5.056. The shares are **0.401, 0.198, 0.401**.
3. Mix the values: $0.401 \times (10, 0) + 0.198 \times (0, 10) + 0.401 \times (5, 5) = (6.017, 3.983)$. (Use the shares before rounding.)

```python
def attention(query, key, value):
    scores = query @ key.transpose(-2, -1) / math.sqrt(key.shape[-1])
    weights = scores.softmax(dim=-1)
    return weights @ value, weights
```

Why the square root? With more numbers in each key, dot products grow, softmax puts everything on one token, and the gradient fades. The division keeps the scores in a useful range.

Notice what the sum did not use: *where* the tokens are. That is the strength of attention, and its weakness.

This is as much attention as we need here. Lesson 6.6 (Attention by hand) treats it in full, and lesson 6.7 (Many heads and positions: RoPE and long context) explains why models run several attention steps side by side, called **heads**.

## 4. The model does not know where anything is

Take the ViT without any position information. Shuffle the patches of a picture like the pieces of a puzzle. What changes in the output? Nothing at all.

The reason, step by step:

1. The patch embedding treats every patch alike, so it gives the same vectors in a new order.
2. In attention, each token gets a softmax over all tokens, then a sum. A sum does not care about order. So each token gets the same result as before, in its new place.
3. The small network after attention works on each token alone.
4. The mean at the end is a sum again. The order disappears.

To this model, a shoe and a shuffled shoe are the same picture. It sees a **bag of patches**.

The fix is short. We learn one vector for each place in the grid and add it to the token in that place:

```python
self.positions = nn.Parameter(torch.randn(1, n_tokens, dim) * 0.02)
x = x + self.positions
```

Nothing tells the model that place 1 and place 2 are neighbours. It must find that out from the training pictures.

The [ViT paper](https://arxiv.org/abs/2010.11929) tested this (its table 8, one training setting). With no positions the model scored 0.614 on their test, and with positions 0.642. Whether the positions were numbered in one row or by row and column made almost no difference (0.642 and 0.640).

## 5. The whole model

One block has two halves. First the tokens exchange information, then each token is worked on alone by a small two-layer network, the **MLP**. Both halves have a LayerNorm in front and a residual connection around them:

```python
def forward(self, x):
    y = self.norm1(x)
    x = x + self.attn(y, y, y, need_weights=False)[0]
    return x + self.mlp(self.norm2(x))
```

`self.attn` is PyTorch's `nn.MultiheadAttention` with `batch_first=True`. Without that flag it expects the tokens on the first axis and the batch on the second. The shapes `(B, tokens, dim)` would still fit, and the pictures of a batch would quietly look at each other. `need_weights=False` lets PyTorch use its faster attention code.

![One block: norm, attention, addition, then norm, MLP, addition](../images/vit-block.svg)

Blue is the only place where patches exchange anything; the thick line carries the tokens past both halves.

**From tokens to one answer.** We take the mean over all tokens and apply a linear layer. The original ViT does it differently. It adds one more learned token, the **class token**, which belongs to no patch. It collects information in every block, and only its final vector is used. The paper reports that both ways work about equally well, but that they needed different learning rates. We use the mean because it is simpler.

**Count the weights.** Our model has patches of 4 x 4 on 28 x 28 grey pictures, so 49 tokens, each of size 64, and 4 blocks:

| Part | Weights |
|---|---|
| patch embedding | $16 \times 64 + 64 = 1{,}088$ |
| positions | $49 \times 64 = 3{,}136$ |
| 4 blocks of 33,472 each | 133,888 |
| last LayerNorm | 128 |
| linear layer, 10 classes | $64 \times 10 + 10 = 650$ |
| **total** | **138,890** |

Nearly everything is in the blocks. The number of weights does not depend on the size of the picture, except for the positions. The amount of *work* does.

## 6. The cost of looking everywhere

Every token looks at every token. With $n$ tokens that makes $n^2$ pairs in each block. Our picture of 32 x 32 with patches of 4 has 64 tokens, or 65 with a class token, and $65^2 = 4{,}225$ pairs.

Now a normal photo of 224 x 224 pixels:

| Patch size | Tokens | Pairs in each block |
|---|---|---|
| 32 | 49 | 2,401 |
| 16 | 196 | 38,416 |
| 8 | 784 | 614,656 |
| 1 (each pixel) | 50,176 | about 2.5 billion |

Halving the patch size gives 4 times the tokens and 16 times the pairs. That is why ViTs use coarse patches.

And coarse patches hurt small things. With patches of 16, a sign that is 10 pixels wide sits inside one patch, or is cut in two by a patch border. All its detail must pass through one linear layer. For detection and segmentation, where small things matter, this is a real limit.

One way out is the [Swin Transformer](https://arxiv.org/abs/2103.14030). Tokens look only at tokens in the same window, and the windows shift between layers so that information can cross over. The cost then grows in step with the size of the picture, not with its square. In other words, it puts some of the CNN's habits back.

![A token looks at all 64 tokens, at the 16 of its window, and at 16 others after the windows move](../images/swin-windows.svg)

Follow the blue area: after two layers, news has crossed the old window lines. In the drawing a token compares itself with the 16 tokens of its window and not with 64, and the moved windows of the next layer join what the first ones had cut.

## 7. What a CNN knows before it has seen any data

A convolution has two assumptions built in:

- **Neighbours belong together.**
- **A pattern means the same everywhere.** The same kernel slides over the whole picture.

Such built-in assumptions are called an **inductive bias**. For photos both are mostly true, so a CNN starts with knowledge that it does not have to pay for with data.

A ViT has much less of this. Inside a patch it is local, and all patches share the same layers. But any token may look at any other, and even "place 1 is next to place 2" must be learned.

So you would expect the CNN to win with few pictures, because its assumptions replace data. With many pictures the freer ViT can catch up. The ViT paper found this pattern. Pretrained on ImageNet, its models were below ResNets of similar size. Pretrained on 300 million pictures, they were ahead.

Three warnings before you turn that into a rule:

1. **It depends on how you train.** [A later study](https://arxiv.org/abs/2106.10270) found that stronger augmentation and regularisation, with more computing, can match the effect of about ten times more data.
2. **The CNN moved too.** [ConvNeXt](https://arxiv.org/abs/2201.03545) took a ResNet, borrowed design choices from transformers one at a time, and reported results that compete with Swin (its block is drawn in lesson [5.19](19-residual-networks.md)).
3. **It is about training from zero.** Most people start from pretrained weights. Then the data that matters most is the data of the pretraining.

### Pretraining without labels

If a ViT needs many pictures, where do they come from? Labels are expensive, so hide part of the picture and let the model fill it in. In a [masked autoencoder](https://arxiv.org/abs/2111.06377), about 75% of the patches are removed at random. The encoder sees only the rest, and a small decoder must rebuild the missing pixels. Then the decoder is thrown away and the encoder is tuned on your labels. Tokens make this easy: a ViT can simply skip the hidden patches, while a convolution needs a full grid. The other large family, which pulls matching pairs together, is the contrastive loss of lesson [7.7](../../07-llm-applications/beginner/07-embeddings.md), and CLIP in lesson [7.22](../../07-llm-applications/intermediate/22-clip.md) uses it.

## 8. Lab 1: the two corners

The script draws the pictures. Each noisy background appears four times, once with each pair of squares, so the 75% limit of section 1 holds exactly. Four models are trained with the same rules: `SmallCNN`, the deeper `SmallResNet` of lesson 5.19, our ViT, and a ViT with one block.

> Run it yourself: `python code/vit_lab.py --corners`

How to read it:

- *`SmallCNN` above 75%.* Impossible by the proof. If you see it, look for a bug in the test data first.
- *`SmallResNet` above 75%.* Its cells see the whole picture, so nothing forbids it. This shows that the limit came from the receptive field, not from convolution as such.
- *The one-block ViT near 100%.* One attention step was enough to compare the corners.
- *A ViT stuck near 50%.* Being able to express an answer does not mean that training finds it. Check the training loss, the learning rate and the number of epochs before you blame the design.

## 9. Lab 2: how much data?

The question: which model is better on Fashion-MNIST with 1,000, 10,000 and 55,000 training pictures? We compare our ViT (138,890 weights), a `SmallResNet` with `width=16` (172,218 weights) and the ViT without positions.

**How the test stays honest**

- All models use the same pictures at each size, the same optimiser (AdamW with warm-up and cosine decay, lesson [5.15](15-optimisers.md)) and the same number of epochs.
- Each model gets the same three learning rates at each size. The choice is made on validation loss with a spare seed. One shared rate would be unfair, because the two designs may like different ones.
- Then three new seeds are trained and scored on the test set of 10,000 pictures.
- The script reports the difference between two models with a bootstrap range over the pictures (lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).

> Run it yourself: `python code/vit_lab.py --quick` for a short trial, then `python code/vit_lab.py`. The full lab trains 54 models.

**How to read it**

- *The CNN leads at 1,000 and the gap shrinks with more data.* This fits section 7. Look at the gap, not only at who wins.
- *The CNN leads at every size.* This also fits. 55,000 small pictures are few for a ViT. You may not claim that the ViT "would win with more", because you did not test it.
- *The ViT leads at 1,000.* This would speak against the story. First check that the CNN's best rate was not at the edge of the three you tried.
- *The ViT without positions is only a little worse.* Then this dataset can mostly be solved by which patches are there, not by where they are. It is no reason to drop positions elsewhere.
- *A range that includes zero.* No clear difference at that size. Write that.

One more limit: we use no augmentation, which matters more for a ViT (section 7). The result holds for plain training only.

## 10. Where it breaks

### A new image size

A ViT is trained at 224 x 224 with patches of 16. That gives $14 \times 14 = 196$ positions. You want to use it at 384 x 384, which has $24 \times 24 = 576$ patches. The model has learned 196 vectors, and 380 places have none.

A CNN with a global average at the end would simply run. The ViT needs a repair: lay the 196 vectors out as a 14 x 14 grid, treat them as a small picture, and stretch it smoothly to 24 x 24.

```python
grid = positions.reshape(1, side, side, dim).permute(0, 3, 1, 2)
grid = F.interpolate(grid, size=(new_side, new_side), mode="bicubic", align_corners=False)
```

This is `resize_positions` in our script. If the model has a class token, take its vector out first, because it has no place in the grid. Three things to remember:

- Stretching makes the code run. It does not promise the old quality. Tune the model at the new size, then measure.
- The cost jumps. With a class token, $577^2 / 197^2 = 8.6$ times the pairs.
- A trap: if the *number* of patches is equal but the shape differs, such as 7 x 28 in place of 14 x 14, nothing fails and every position is wrong.

### Small shifts

Move a picture by 4 pixels with patches of 16. Every patch now holds other content. A CNN's maps mostly move along with the picture. A ViT has to learn from examples that they mean the same.

### Attention maps as proof

Attention shares drawn over a photo look like an explanation. They show where one head in one block took its values from. After several blocks, each token is already a mix of many. Treat such a picture as a hint, as you will with Grad-CAM in [the next project](29-project-pet-inspector.md).

## 11. CNN or ViT?

| Your case | Start with | Why |
|---|---|---|
| Few thousand labelled pictures, no fitting pretrained weights | CNN | Its assumptions replace data |
| Pretrained weights that fit your pictures | Either. Test both | The pretraining matters more than the design |
| Small objects, large pictures | CNN, or a windowed design such as Swin | Global attention is costly, coarse patches lose detail |
| Pictures together with text | ViT | Its output is already a row of tokens. See lesson [7.23](../../07-llm-applications/intermediate/23-inside-a-vlm.md) |
| Small device | Measure on that device | The number of weights does not tell you the speed |

At work you load a pretrained model. Changing from one family to the other is one line in `torchvision`:

```python
weights = torchvision.models.ViT_B_16_Weights.DEFAULT
model = torchvision.models.vit_b_16(weights=weights)
preprocess = weights.transforms()
```

Always take the transforms that belong to the weights. For features without tuning, a common choice is [DINOv2](https://arxiv.org/abs/2304.07193), a ViT pretrained without labels. Freeze it, train one linear layer on top, and compare it with your tuned CNN on the same split.

## Exercises

**1. By hand.** Use the table of section 3 with the query (0, 1). (Answer: the scores are 0, 1, 1. The shares are 0.198, 0.401, 0.401. The output is (3.983, 6.017), the mirror image.)

**2. By hand.** A photo of 96 x 96 with patches of 8 and a class token. How many tokens and how many pairs? What if the patch size is 16? (Answer: $12 \times 12 + 1 = 145$ tokens and 21,025 pairs. With 16: $6 \times 6 + 1 = 37$ tokens and 1,369 pairs.)

**3. Count.** You double `dim` from 64 to 128. By about what factor does one block grow? (Answer: about 4, because most of its weights are matrices of size `dim` times `dim`. Exactly: 132,480 against 33,472.)

**4. Widen the CNN.** Replace the global average in `SmallCNN` by flattening and two linear layers with a ReLU between them. Does the proof of section 1 still hold? (Answer: no. The hidden layer receives the cells of both corners and can compare them. This is the hidden layer that solved XOR.)

**5. Argue the other side.** A colleague has 2,000 labelled X-rays and wants a ViT, because "transformers are better". Write three sentences against it and three for it. (Answer: against: few pictures, small details that coarse patches blur, and weights pretrained on normal photos may not fit. For: pretrained weights made from X-rays may exist as a ViT, large structures on both sides can be compared directly, and more unlabelled X-rays could be used for masked pretraining. The test on a held-out set decides.)

## Check yourself

<details>
<summary>Why is a convolution with stride equal to its kernel the same as a patch embedding?</summary>

Each window covers exactly one patch, the windows do not overlap, and the same weights are used for every window.
</details>

<details>
<summary>You shuffle the patches and the output of a ViT does not change. What is missing?</summary>

The positions. Attention followed by a mean treats the tokens as a bag.
</details>

<details>
<summary>What does "a CNN has more inductive bias" mean in plain words?</summary>

It assumes before training that near pixels belong together and that a pattern means the same everywhere. If that is true for your data, it needs fewer examples.
</details>

<details>
<summary>Your ViT scores below a CNN on 3,000 pictures. Name two fair next steps.</summary>

Start both from pretrained weights, and give both the same number of learning rate trials with suitable augmentation. Then compare again on the same test pictures.
</details>

## Summary

- A ViT cuts a picture into patches, turns each into a token, adds a learned position, and lets all tokens look at each other in every block.
- One attention step can compare two far corners. A CNN needs enough layers for one cell to cover both.
- Without positions, a ViT sees a bag of patches.
- The cost grows with the square of the number of tokens, so patches are coarse and small objects suffer.
- A CNN starts with useful assumptions and needs less data. A ViT must learn them or get them from pretraining.

**Next: [5.27 Video: Pictures in Time](27-video.md).** Is a door opening or closing? One picture cannot say.

## Further reading

- Dosovitskiy and others, [*An Image is Worth 16x16 Words*](https://arxiv.org/abs/2010.11929) (2020). The ViT paper. Read section 3.1 and appendix D.
- Steiner and others, [*How to train your ViT?*](https://arxiv.org/abs/2106.10270) (2021). Data against augmentation, tested on a large scale.
- He and others, [*Masked Autoencoders Are Scalable Vision Learners*](https://arxiv.org/abs/2111.06377) (2021). The idea of section 7 in full.
