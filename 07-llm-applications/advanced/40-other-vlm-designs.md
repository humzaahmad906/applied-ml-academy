# 7.40 Other Ways to Build a Vision Model

A model from lesson 7.23 reads your delivery notes well enough. Then three requests arrive: questions about an album of 200 photos, a red box around each damaged parcel, and the moment when the gate opened in a one-hour video.

The album breaks the budget: 200 pages at 832 tokens is 166,400 tokens, and that model's limit is 8,192. The box needs an answer that is a place, not a sentence. And most of the video never reaches the model. This lesson shows other designs, and what each one pays for.

By the end you will be able to:

- compare learned queries, cross-attention and tokens in the prompt, with sums
- work out a sigmoid loss by hand
- turn the box a model writes into the right pixels
- calculate what a video costs, and what falls between its frames

**You need:** lessons [7.22](../intermediate/22-clip.md) and [7.23](../intermediate/23-inside-a-vlm.md). **Time:** about 2.5 hours.

The lab is [`code/vlm_designs_lab.py`](../code/vlm_designs_lab.py). It downloads no model and needs no GPU. No real model was run for this lesson: it contains sums and published facts, not measurements. All web sources were read on 23 December 2026.

## 1. What you trade

Every design trades **detail** (how many pixels stand behind one vector), **cost** (how many vectors the language model reads, in how many layers) and **training effort** (how many new weights must be trained). The projector from 7.23 is cheap to train and keeps a fair amount of detail, but its cost grows with the picture. The next two designs attack that cost.

## 2. A fixed number of tokens from learned queries

### The idea

What if we fix the number of tokens first? Take 64 vectors that belong to the model, not to the picture. Call them **queries**. They are learned in training. Each one looks at all the patches through attention and collects what it needs. 64 queries go in, so 64 vectors come out, for a stamp or for a poster. This is **cross-attention**: the queries are our own, and the keys and values come from the patches.

Two well-known versions:

- The **Perceiver resampler** in [Flamingo](https://arxiv.org/abs/2204.14198) gives 64 tokens for each picture or video.
- The **Q-Former** in [BLIP-2](https://arxiv.org/abs/2301.12597) uses 32 queries of 768 numbers. It has 188 million weights of its own, between a frozen encoder and a frozen language model.

### By hand

One query, three patches. The match scores are 2, 0 and 0. Each patch holds one number: 10, 20 and 30. Softmax divides $e^2 = 7.389$, 1 and 1 by their sum, 9.389, which gives weights of 0.787, 0.107 and 0.107. The output is

$$
0.787 \times 10 + 0.107 \times 20 + 0.107 \times 30 \approx 13.2
$$

Nobody can tell from 13.2 that the other two patches held 20 and 30. **One query returns one blend.** A real layer has several heads, so it can keep a few things apart, but the number of queries still sets the size of the bucket.

### In code

The core of `QueryPool`, without normalisation and the feed-forward part:

```python
self.queries = nn.Parameter(torch.randn(64, 768) * 0.02)

def forward(self, patches):                          # (batch, any number, 768)
    q = self.queries.expand(len(patches), -1, -1)    # the same 64 questions for every picture
    q = q + self.attn(q, patches, patches)[0]        # queries from us, keys and values from the picture
    return self.out(q)                               # (batch, 64, 576)
```

> Run it yourself: `python code/vlm_designs_lab.py pool`

Look at the output shape for three different numbers of patches. It must not change.

### What it costs in detail

Suppose that 64 queries serve the whole page of 1,536 x 2,048 pixels from 7.23. Each token stands for $3{,}145{,}728 / 64 = 49{,}152$ pixels. A digit of 10 point type took about 13 pixels across and 29 down, with its line spacing, or 377 pixels. So one token must carry about $49{,}152 / 377 \approx 130$ characters. With tiles and pixel shuffle it was 11.

Run the queries on each tile and you are back at 832 tokens. The saving and the lost detail are the same thing.

**Place** suffers too. After pixel shuffle, a token always covers the same square of the tile. A learned query covers whatever it attended to.

The [Idefics3 paper](https://arxiv.org/abs/2408.12637) says that Idefics2 could go down to 64 tokens and keep its performance on most tasks, *except* those that need a lot of text reading. Its authors then moved to pixel shuffle. So use few queries for questions about the whole scene, and not for forms, receipts or tables.

## 3. Cross-attention inside the language model

So far the picture sits in the row with the text, and every layer reads it again. Flamingo adds new layers between those of the language model. There the text asks (queries) and the picture answers (keys and values). The picture takes **no places in the row**, and the original language model can stay frozen.

But a new layer starts with random weights, which would break a good model. So Flamingo puts a gate on each one, a learned number $\alpha$ that starts at 0:

$$
\text{text} \leftarrow \text{text} + \tanh(\alpha) \cdot \text{CrossAttention}(\text{text}, \text{image})
$$

Since $\tanh(0) = 0$, on day one the model behaves exactly like the original. A closed gate can still learn, because the slope of $\tanh$ at 0 is 1. The weights behind it start to learn once it has moved.

### The sum

Take a language model with 40 layers, a page of 832 image tokens and a question of 100 text tokens. For cross-attention we use 8 extra layers. ([Llama 3.2 Vision](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/mllama/configuration_mllama.py) has 8 among its 40 by default. We add them, to keep the sum simple.)

A token attends to itself and everything before it, so a row of $n$ tokens has $n(n+1)/2$ pairs in each layer.

**In the prompt.** The row has 932 tokens:

$$
40 \times \frac{932 \times 933}{2} = 40 \times 434{,}778 = 17{,}391{,}120 \text{ pairs}
$$

**Cross-attention.** The row has 100 tokens, and in 8 layers each one also looks at 832 image vectors:

$$
40 \times \frac{100 \times 101}{2} + 8 \times 100 \times 832 = 202{,}000 + 665{,}600 = 867{,}600 \text{ pairs}
$$

That is 20 times fewer.

| | In the prompt | Cross-attention |
|---|---|---|
| places used in the row | 932 | 100 |
| entries in the KV cache | $40 \times 932 = 37{,}280$ | $40 \times 100 + 8 \times 832 = 10{,}656$ |

The **KV cache** is what each layer remembers while the answer is written ([lesson 7.18](../intermediate/18-serving-and-cost.md)). Here it is 3.5 times smaller. The sum leaves out the vision encoder and the rest of each layer, so "20 times fewer pairs" does not mean "20 times faster".

> Run it yourself: `python code/vlm_designs_lab.py cross`

The script checks that a closed gate leaves the text unchanged. It also prints two more cases. With 64 image tokens, or with 2,000 text tokens, the gap is much smaller.

### What you pay

- **New weights.** Flamingo's authors tested how often to add a layer. One after every fourth block made training 66% faster than one at every block, for a score 1.9% lower.
- **Fewer chances to look.** Only 8 layers can go back to the picture, not all 40.
- **Pictures cannot meet directly.** In Flamingo a text token reads only the last picture before it. Earlier ones reach it only through the text in between. A long album becomes affordable, but "what changed between photo 1 and photo 2?" becomes harder.
- **Special code.** Check that your serving software supports it.

Flamingo combines both ideas: a resampler makes 64 tokens, and cross-attention reads them.

## 4. Which image encoder?

### SigLIP: a yes or no question for each pair

CLIP asks: "which of these captions belongs to this picture?" [SigLIP](https://arxiv.org/abs/2303.15343) asks about each pair alone: "do these two belong together?"

The logit of picture $i$ with caption $j$ is $t \cdot s_{ij} + b$, where $s_{ij}$ is the cosine, $t$ the scale from 7.21 and $b$ a learned **bias**. Let $z_{ij}$ be $+1$ for a right pair and $-1$ for a wrong one:

$$
\mathcal{L} = \frac{1}{n}\sum_i \sum_j \ln\left(1 + e^{-z_{ij}(t\, s_{ij} + b)}\right)
$$

**By hand.** We take the table from 7.22, with $t = 10$ and $b = -7$ as an example:

| Pair | Cosine | Logit | Right pair? | Loss |
|---|---|---|---|---|
| picture 1, caption 1 | 0.9 | 2 | yes | $\ln(1+e^{-2}) = 0.127$ |
| picture 1, caption 2 | 0.7 | 0 | no | $\ln(1+e^{0}) = 0.693$ |
| picture 2, caption 1 | 0.5 | -2 | no | $\ln(1+e^{-2}) = 0.127$ |
| picture 2, caption 2 | 0.6 | -1 | yes | $\ln(1+e^{1}) = 1.313$ |

The sum is 2.260, and divided by $n = 2$ the loss is **1.130**.

The softmax loss for this table was 0.443. The two sizes cannot be compared, but the complaints can. In its row, picture 2 was fine for softmax, because 0.6 beats 0.5. The sigmoid says that 0.6 is under its line, whoever else is in the row. The line is where the logit is 0: $s = -b/t = 0.7$.

Now take 0.3 away from every cosine. The gaps stay the same, so softmax still gives 0.443. The sigmoid loss rises to 2.693, because both right pairs are now far below 0.7.

> Run it yourself: `python code/vlm_designs_lab.py sigmoid`

So the sigmoid learns a fixed line between "match" and "no match", and softmax learns only an order. So a sigmoid can say "none of these", which softmax could not in 7.22. But the line was learned on web captions, so check the cut-off on your own pictures.

**Why the bias?** With 128 pairs, each picture has 1 right caption and 127 wrong ones. With all cosines at 0 and no bias, every pair costs $\ln 2 = 0.693$, so the wrong pairs cost 88.0 together and drown the right one. The authors start with $b = -10$, so that "no" is the default. Then the 127 wrong pairs cost only $127 \times 0.0000454 = 0.006$.

**Why use it?** Softmax needs a full row of scores at once. The sigmoid loss is a sum over pairs, so each GPU can work on a piece. The paper reports a clear lead over softmax for batches below 16,000, which closes as batches grow.

### DINO: features without words

A caption such as "a parcel on a pallet" does not say where the edge of the parcel is. [DINOv2](https://arxiv.org/abs/2304.07193) learns from pictures alone. Such features tend to be good at shape, edges and position, but they have no link to words. The VLM must learn that link in training.

The [Cambrian-1 study](https://arxiv.org/abs/2406.16860) compared more than 20 encoders inside VLMs. Encoders trained with language were stronger in general. Adding DINOv2 next to them improved benchmark scores, especially on tasks about vision itself. The price is a second encoder to run.

[SigLIP 2](https://arxiv.org/abs/2502.14786) instead adds self-supervised losses and a captioning task to the training of one encoder. The [Qwen3-VL report](https://arxiv.org/abs/2511.21631) says that model starts from SigLIP 2.

You rarely swap the encoder of a finished VLM, because the rest was trained on its vectors. But find out which one is inside, so you know what to test first.

## 5. Pointing at things

### A box is written like any other answer

A box is four numbers: left, top, right and bottom. A point is two. A VLM writes them token by token, in one of two common ways:

- **As plain text.** Qwen3-VL answers with JSON such as `{"bbox_2d": [250, 300, 500, 550], "label": "parcel"}`. The numbers run from 0 to 1,000, whatever the size of the picture ([official example](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/2d_grounding.ipynb)).
- **As special tokens.** [PaliGemma](https://arxiv.org/abs/2407.07726) adds 1,024 new tokens to the vocabulary, `<loc0000>` to `<loc1023>`. A box is four of them, in the order top, left, bottom, right.

On a picture 1,600 pixels wide, one step of 1,000 is 1.6 pixels, which is rarely the limit. The loss is a weaker point. If the answer is `<loc0400>`, cross-entropy counts `<loc0399>` and `<loc0900>` as equally wrong. It does not know that 399 is close.

### Which numbers did the model mean?

Four things can differ:

1. **The scale.** 0 to 1,000, 0 to 1,023, or pixels.
2. **Pixels of which picture?** The original, or the one after resizing? The same notebook says that Qwen2.5-VL used absolute coordinates and Qwen3-VL relative ones. A new version can break your code without an error.
3. **The order.** Left first or top first.
4. **Padding.** Some pipelines shrink a picture and add grey bars to make it square. The scale then covers the bars too.

### By hand: resizing and padding

A photo is 1,600 wide and 1,200 high. The model wants a square of 640.

- **Scale:** the smaller of 640/1,600 and 640/1,200, so **0.4**. The new size is 640 x 480.
- **Padding:** 160 rows are missing, so **80 on top** and 80 below. None at the sides.

![A photo shrunk and padded to a square, with the same box in both](../images/box-padding.svg)

The model writes `[250, 300, 500, 550]` on a scale of 0 to 1,000 over the padded square. Go back in reverse order:

| Step | Left | Top | Right | Bottom |
|---|---|---|---|---|
| the model wrote | 250 | 300 | 500 | 550 |
| to pixels of the square: x 0.64 | 160 | 192 | 320 | 352 |
| remove the padding: 80 from top and bottom | 160 | 112 | 320 | 272 |
| undo the scale: / 0.4 | **400** | **280** | **800** | **680** |

```python
scale, left, top = letterbox(width, height, side)
out = [(v / 1000 * side - pad) / scale for v, pad in zip(box, (left, top, left, top))]
```

If a picture was only resized, and the scale is relative, one step is enough: $v / 1{,}000$ times the original width or height.

### The mistake that looks fine

Forget the padding, use the short formula, and you get (400, 360, 800, 660). Only top and bottom are off.

**IoU** is the area two boxes share, divided by the area they cover together (course 5 has more). The shared part is $400 \times 300 = 120{,}000$, and together they cover 160,000, so the IoU is **0.75**. If you count 0.5 as a hit, this bug passes.

Now a flat parcel near the top edge, truly at (400, 40, 800, 140). The model correctly writes (250, 150, 500, 212.5). The short formula gives a top of 180 and a bottom of 255. The boxes do not touch, and the IoU is **0**. The model was right both times. Objects near the middle hide the bug, and objects near the edge show it.

> Run it yourself: `python code/vlm_designs_lab.py boxes`

Each box goes to the model's scale and back, and must return unchanged.

## 6. Video: frames times tokens

A video is a stack of pictures, so it costs frames times tokens for each frame. Both can be cut: you keep only some frames, which is called **sampling**, and you shrink each one.

We use the rules of Qwen3-VL, read from the [video processor in `transformers` 5.27.1](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_vl/video_processing_qwen3_vl.py) and the [2B model's settings](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/video_preprocessor_config.json):

- take 2 frames per second, but never more than 768 frames, spread evenly
- two frames share one set of tokens
- one token covers 32 x 32 pixels
- all frames together may have at most 25,165,824 pixels. If they have more, every frame is made smaller

### By hand: one minute

A clip of 60 seconds, 640 x 480.

- **Frames:** $60 \times 2 = 120$, which makes 60 pairs.
- **Budget:** $120 \times 640 \times 480 = 36{,}864{,}000$ pixels. Too many.
- **Shrink:** each side by $\sqrt{36{,}864{,}000 / 25{,}165{,}824} = 1.21$. That gives 529 x 397, rounded down to steps of 32: **512 x 384**.
- **Tokens:** $16 \times 12 = 192$ for each pair, and $60 \times 192 =$ **11,520**. At full size it would be 18,000.

### By hand: one hour

- **Frames:** 7,200 at 2 per second, but the limit is **768**.
- **Gap between frames:** $3{,}600 / 767 = 4.7$ seconds.
- **Shrink:** $768 \times 307{,}200$ pixels is 9.375 times the budget, so each side shrinks by 3.06, to **192 x 128**.
- **Tokens:** $6 \times 4 = 24$ for each pair, and $384 \times 24 =$ **9,216**.

An hour costs *less* than a minute here. The model sees a tiny picture every 4.7 seconds, and nothing gave an error.

### What falls between the frames

If frames are $g$ seconds apart and an event lasts $d$ seconds, starting at a random moment, the chance that a frame shows it is $\min(1, d/g)$. A gate that opens for 1 second in the one-hour video has a chance of $1/4.7 = 0.21$. About four times in five, no frame shows it, and the model can only guess.

To see *movement* you need at least two frames. The chance that two fall inside the event is $d/g - 1$, limited to between 0 and 1.

### Where does each token sit?

A language model marks positions by counting: 0, 1, 2 and so on. With RoPE, a query and a key are turned by an angle that depends on that number ([lesson 6.7](../../06-llms-from-scratch/beginner/07-heads-and-rope.md)). For a picture, one count is a poor description. In a grid 26 tokens wide, the token directly below is 26 places away. In a grid 16 wide, it is 16 away. The same neighbour, two distances.

**M-RoPE**, from the [Qwen2-VL paper](https://arxiv.org/abs/2409.12191), gives each token three numbers: time, height and width. The pairs of numbers in each head are shared out, so some turn by time, some by height and some by width. For text, all three numbers are equal, and it works like normal RoPE.

*By hand.* Three words, then a picture of 2 rows and 3 columns, then one word:

| Token | Time | Height | Width |
|---|---|---|---|
| words 1 to 3 | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 |
| picture, top row | 3, 3, 3 | 3, 3, 3 | 3, 4, 5 |
| picture, bottom row | 3, 3, 3 | 4, 4, 4 | 3, 4, 5 |
| word 4 | 6 | 6 | 6 |

"Directly below" is now always one step in height, whatever the width of the picture. The next word starts at the largest number so far plus one: $5 + 1 = 6$. Plain counting would give 9. So pictures also use up fewer positions, though the same number of *tokens*. The cost does not change.

In Qwen2-VL the time number grows with each frame. Qwen3-VL treats each pair of frames as its own picture and writes the time as text, as we see next. It also mixes the three kinds over fast and slow pairs. In blocks, its [report](https://arxiv.org/abs/2511.21631) says, the speeds were unbalanced, which hurt on long videos.

**Where it breaks.** The table has 10 tokens, but the next position is 7. Code that continues an answer with "position = number of tokens in the cache" gives 10, and the text after the picture is placed wrongly. The [`transformers` code](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) keeps the difference, here $7 - 10 = -3$, for this reason. If you export such a model or write your own loop, compare its positions with the original for one prompt with a picture. Text alone will not show the bug.

### Which second is this?

The order of the frames does not say how many seconds lie between them. The time has to be put in. Flamingo sampled 1 frame per second and added a learned vector for the position in time. Qwen3-VL [writes the time as text](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_vl/processing_qwen3_vl.py), such as `<12.3 seconds>`, before each pair of frames.

This text is computed from the frame rate. If you pass frames without the rate, that code assumes 24 per second and logs a warning, and the times can all be wrong.

> Run it yourself: `python code/vlm_designs_lab.py video`

Could you answer your question from pictures of that size, at that gap?

**For a long video,** search first, then look. Find the right minute with something cheap, such as a transcript or one [CLIP](../intermediate/22-clip.md) vector for each second. Then send only that minute, with more frames per second.

## 7. Models that also make pictures

One way is to turn a picture into tokens from a fixed list, so that the model can write it like a sentence. [Chameleon](https://arxiv.org/abs/2405.09818) turns 512 x 512 pixels into 1,024 tokens from a list of 8,192. Its authors say that these rebuild pictures with a lot of text badly. [Transfusion](https://arxiv.org/abs/2408.11039) predicts tokens for text and uses diffusion for pictures, in one transformer. Course 5 teaches diffusion. To *read* documents you need neither.

## 8. Choosing a design

| Task | What limits it | Design to look for |
|---|---|---|
| forms, receipts, small print | pixels behind one token | tiles or near-original size, light pooling, tokens in the prompt |
| one general question for each photo | cost | a small fixed number of tokens |
| long chat about many pictures | places in the row | cross-attention, or few tokens for each picture |
| comparing two pictures | both visible together | tokens in the prompt for both |
| boxes and points | position, and a known coordinate system | a model trained to write boxes, tokens that keep their place |
| exact edges, measuring | the exact place of every object | a detector or segmentation model (course 5), then code |
| short video, fast action | gap between frames | more frames per second, smaller frames |
| long video, one event | sampling | search first, then a short clip |

The design tells you what can go wrong. Your test set ([lesson 7.5](../beginner/05-build-the-test-first.md)) tells you whether it does.

## 9. The experiment: find out what the boxes mean

If the documentation is missing or old, use drawings.

**The data.** Draw 40 pictures, each with one coloured rectangle, so you know the true box. Use wide and tall pictures, and put many rectangles **near an edge**. A centred square in a square picture looks the same under every reading.

**What is compared.** The same 40 answers, read in four ways: with or without padding, left first or top first. `rank_box_formats` returns the average IoU of each. If it writes pixels of the resized picture, first divide them by the resized width and height, and multiply by 1,000.

**Keeping it honest.** Choose the reading on 20 drawings and report its IoU on the other 20, with a range from `bootstrap_diff` for the gap to the second best.

**How to read it:**

- *One reading is far ahead.* That is the format. Keep the drawings as a test for the next version.
- *Two readings are close.* Your drawings are too central or too square. Draw harder ones.
- *All are poor.* Draw a few answers and look. If all are wrong in the same way, it is another format. If they are scattered, the model cannot point.

This finds the format, not the skill. For skill, test on your own photos.

## 10. Where it breaks

**Small text after pooling.** The model describes the page well and invents the batch number. Work out the characters for each token. Crop the field or use a model with more tokens.

**Boxes in the wrong coordinate system.** The boxes are good in the middle and bad at the edges. Draw them on the picture before you compute any score. Also check photos stored sideways: if one program turns them and another does not, the boxes are turned.

**Events between frames.** The model says that nothing happened. Work out the gap, then save the exact frames it received and look at them. If you cannot see the event, neither can it.

## Exercises

**1. Sigmoid loss.** In the table of section 4, change picture 1 with caption 2 from 0.7 to 0.5. What is the new loss? (Answer: that logit becomes -2, with a loss of 0.127. The sum is $0.127 + 0.127 + 0.127 + 1.313 = 1.694$, so the loss is 0.847.)

**2. A box.** A picture is 2,000 wide and 1,000 high, shrunk and padded to a square of 800. The model writes (250, 300, 750, 400) on a scale of 0 to 1,000. Where is the box in the original? (Answer: the scale is 0.4 and the padding is 200 on top. In the square: (200, 240, 600, 320). Without padding: (200, 40, 600, 120). In the original: **(500, 100, 1,500, 300)**.)

**3. An event.** A truck stops for 3 seconds in the one-hour video. What is the chance that one frame shows it? That two do? (Answer: $3/4.7 = 0.64$, and 0, because 3 is less than the gap.)

## Check yourself

<details>
<summary>A model turns every picture into 64 tokens. Will a sharper photo help it read a receipt?</summary>

Only up to a point. Everything still has to fit in 64 vectors. Crop it, so that they cover less.
</details>

<details>
<summary>Your boxes have an average IoU of 0.75. Is the model a bit imprecise?</summary>

Maybe, or your conversion is wrong. A model's errors are scattered. A conversion error follows a pattern, and is often worst near an edge.
</details>

## Summary

- Learned queries give a fixed number of tokens. The cost is known, but small text is lost.
- Cross-attention keeps the picture out of the row and saves attention, but new layers must be trained.
- SigLIP asks yes or no for each pair and learns a fixed line. CLIP's softmax learns only an order. DINO features add shape and position.
- A box is just written numbers. Find out the scale, order, resizing and padding first.
- For video, work out the gap between frames before you ask about an event.

**Next: [7.41 Fine-Tuning a VLM: Which Part Should Learn?](41-fine-tuning-a-vlm.md)** What if the model reads the page well enough, but keeps getting your fields wrong? We train a small VLM on receipts, and ask which part of it should learn.

## Further reading

- Alayrac et al., [*Flamingo: a Visual Language Model for Few-Shot Learning*](https://arxiv.org/abs/2204.14198) (2022). The resampler, the gates, and a test of how many layers to add.
- Zhai et al., [*Sigmoid Loss for Language Image Pre-Training*](https://arxiv.org/abs/2303.15343) (2023). SigLIP, with short code for the loss.
- Bai et al., [*Qwen3-VL Technical Report*](https://arxiv.org/abs/2511.21631) (2025). Tokens in the prompt, and time as text.
