# 7.23 Inside a VLM: From Pixels to Tokens

Imagine you photograph a delivery note, sharp enough to read every word when you zoom in. You ask a model for the batch number in the small print. It answers at once, in the right format, with the wrong digits.

The photo was fine, but the model never received it. Before the first layer ran, the page was resized, cut up and squeezed into a few hundred vectors. We will follow a page through that and count what is left.

A **VLM** (vision language model) is a model that takes pictures and text, and writes text. By the end you will be able to:

- name the three parts of a VLM and say what each one does
- work out by hand how many tokens a picture costs
- build the patch step and the projector step yourself
- explain why small print gets lost, and which setting to change
- describe the stages in which these models are trained

**You need:** lesson 7.22, and a rough idea of how a transformer works: lessons [6.3](../../06-llms-from-scratch/beginner/03-bpe-tokenizer.md) (tokens) and [6.6](../../06-llms-from-scratch/beginner/06-attention-by-hand.md) (attention) are enough. **Time:** about 2.5 hours with the lab.

The lab is [`code/vlm_parts_lab.py`](../code/vlm_parts_lab.py). It has not been run yet, so this lesson contains no measured results. Every shape and count below is computed from the model's published files, not printed from a run.

```bash
uv pip install torch torchvision transformers pillow numpy
python code/vlm_parts_lab.py plan      # token counts, no model needed
python code/vlm_parts_lab.py shapes    # the shape at every step, downloads about 0.5 GB
```

## 1. Three parts

CLIP gave one vector for a whole picture. That can say "a delivery note", but it cannot hold every number printed on it, and CLIP cannot write an answer anyway.

A language model can write, but its input is a row of vectors, one for each token. So the plan is: **turn the picture into vectors of the same kind, and put them in the row next to the text.** A common VLM design has three parts:

1. A **vision encoder**: a transformer that turns a picture into many vectors, one for each small square.
2. A **projector**: a small layer that turns those vectors into the size the language model expects. Also called a connector.
3. A **language model**, which reads image vectors and text vectors in one row and writes the answer.

![A picture goes through a vision encoder and a connector, joins the text tokens in one row, and a language model writes the answer](../images/vlm-base.svg)

Every VLM in this course is this drawing with some part changed, so learn the three boxes first.

We will take apart [SmolVLM-256M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct), which is small and has an Apache 2.0 licence. Its vision encoder comes from SigLIP, a relative of CLIP. Its language model is SmolLM2 with 135 million parameters. The numbers we need are in [`config.json`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/config.json) and [`preprocessor_config.json`](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/blob/main/preprocessor_config.json) (read on 23 December 2026):

| Setting | Value | Meaning |
|---|---|---|
| `size.longest_edge` | 2,048 | the longest side is resized to this many pixels |
| `max_image_size.longest_edge` | 512 | the side of one tile |
| `patch_size` | 16 | the side of one patch |
| vision `hidden_size` | 768 | numbers in one vision vector |
| `scale_factor` | 4 | how strongly the projector squeezes |
| text `hidden_size` | 576 | numbers in one language model vector |

## 2. Patches: a picture as a row of vectors

A transformer needs a row of items. So we cut the picture into squares, called **patches**. One tile of 512 x 512 pixels has $512 / 16 = 32$ patches of 16 x 16 on each side, so $32 \times 32 = 1{,}024$ patches.

Each patch has $16 \times 16$ pixels with three colour values, so it is a list of $16 \times 16 \times 3 = 768$ numbers. In code, cutting is only a reshape:

```python
def cut_patches(tile, patch=16):
    h, w, c = tile.shape                                                  # 512, 512, 3
    x = tile.reshape(h // patch, patch, w // patch, patch, c)
    return x.transpose(0, 2, 1, 3, 4).reshape(-1, patch * patch * c)      # 1024, 768
```

Next, each list is multiplied by a learned matrix, which gives a vector of 768 numbers. (The real code uses a convolution with a step of 16, which is the same calculation.) Both are 768 long only by coincidence.

A transformer does not know the order of its items, so the model adds a learned **position vector** to each patch, one for each of the 1,024 places.

Then come 12 transformer layers. Every patch looks at every other patch in its tile, so half a digit can learn from its neighbour. The shape stays 1,024 x 768.

## 3. The projector: 1,024 vectors become 64

We could give the language model all 1,024 vectors. For a page made of 13 tiles that is 13,312 vectors, and this model's limit is 8,192 tokens in total (`max_position_embeddings`). So the projector has two jobs: fewer vectors, and the right size.

**Job 1: fewer.** Take each block of 4 x 4 neighbouring patches and glue the 16 vectors end to end into one long vector. This is called **pixel shuffle**. Nothing is lost yet.

*By hand.* A grid of 4 x 4 patches, one number per patch, blocks of 2 x 2:

| | | | |
|---|---|---|---|
| 1 | 2 | 3 | 4 |
| 5 | 6 | 7 | 8 |
| 9 | 10 | 11 | 12 |
| 13 | 14 | 15 | 16 |

The first block is the top left corner: 1, 2, 5, 6. So 16 vectors of length 1 become 4 vectors of length 4:

`(1, 2, 5, 6)`, `(3, 4, 7, 8)`, `(9, 10, 13, 14)`, `(11, 12, 15, 16)`

For the real model the block is 4 x 4, so 1,024 vectors of 768 become

$$
\frac{1{,}024}{4 \times 4} = 64 \text{ vectors of } 768 \times 16 = 12{,}288
$$

**Job 2: the right size.** Multiply each long vector by a learned matrix of $12{,}288 \times 576$. Now it is as long as a text vector. That matrix has 7,077,888 numbers, and it is the whole learned part of the projector.

```python
def pixel_shuffle(x, r=4):                                    # x: (tiles, 1024, 768)
    n, seq, d = x.shape
    side = int(seq ** 0.5)                                    # 32
    x = x.reshape(n, side // r, r, side // r, r, d)
    x = x.transpose(2, 3)                                     # bring each block together
    return x.reshape(n, (side // r) ** 2, r * r * d)          # (tiles, 64, 12288)
```

**This is where detail gets squeezed.** 12,288 numbers become 576, which is 21 times fewer. Whatever the matrix drops, the language model never sees. And one image token now covers $4 \times 16 = 64$ pixels on each side.

Some models use a **perceiver resampler** instead: a fixed set of learned vectors that collect information from all patches. The [Idefics3 paper](https://arxiv.org/abs/2408.12637) says its authors moved from a resampler to pixel shuffle to read text better. The [SmolVLM paper](https://arxiv.org/abs/2504.05299) calls the block size a trade: bigger blocks hurt tasks that need exact positions, such as reading text, but in their tests small models gained more from 4 x 4 blocks than from 2 x 2, because the row is shorter.

## 4. Tiling: how a page gets more than 64 tokens

Shrink a full A4 page to 512 x 512, and ordinary print is a few pixels high. So the processor keeps the page large and cuts it into tiles. Each tile goes through the encoder like a picture of its own.

Here are the steps, read from the [image processor's source code](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/idefics3/image_processing_idefics3.py) in `transformers` 5.27.1:

1. Resize the picture so that its **longest side is 2,048**. Keep the shape.
2. Round both sides **up** to a multiple of 512, and resize to that. This can stretch the picture a little.
3. Cut into tiles of 512 x 512.
4. Add one more tile: the whole picture squeezed to 512 x 512. This **overview** shows how the parts fit together.

### By hand: one page

A page of 1,536 x 2,048 pixels.

- The longest side is 2,048 and both sides are multiples of 512, so nothing changes.
- $2{,}048 / 512 = 4$ rows and $1{,}536 / 512 = 3$ columns, so 12 tiles, plus the overview: **13**.
- Each gives 64 tokens: $13 \times 64 =$ **832 image tokens**.

![A page cut into 12 tiles and an overview, then turned into 832 image tokens](../images/page-to-tokens.svg)

There are also marker tokens, such as `<row_1_col_2>`, which say which tile comes next. Two for each of the 12 tiles and three around the overview make 27, plus at most five for line breaks. So the page costs at most 864 tokens before you ask anything.

The limit is 8,192 tokens. $8{,}192 / 864 = 9.5$, so nine pages fit and ten do not.

### The shape at every step

Computed from the config files, for this one page:

| Step | Shape |
|---|---|
| tiles going in | 13 x 3 x 512 x 512 |
| after cutting into patches | 13 x 1,024 x 768 |
| after 12 vision layers | 13 x 1,024 x 768 |
| after pixel shuffle | 13 x 64 x 12,288 |
| after the projector's matrix | 13 x 64 x 576 |
| placed in one row | 832 x 576 |
| with text, through 30 language layers | (832 + markers and text) x 576 |
| scores for the next token | one per vocabulary entry: 49,280 |

The `shapes` part of the lab prints this from the real model, and checks our `pixel_shuffle` against the library's. If the printout differs from the table, trust the printout.

### Joining picture and text

The prompt contains 832 copies of a special token, `<image>`. Each one is a placeholder. The model turns the whole prompt into vectors as usual, then replaces the placeholders with the image vectors, in order:

```python
row = embed(input_ids)                              # (length, 576), text and placeholders
row[input_ids == IMAGE_TOKEN] = image_vectors       # (832, 576)
answer = language_model(row)
```

From here on they are like any other tokens. The two counts must match, or the library raises an error.

### Why not one big picture?

Tiling saves work. In a transformer layer every item looks at every other, so the work grows with the square of the length. Thirteen tiles of 1,024 patches need $13 \times 1{,}024^2 \approx 13.6$ million pairs in each layer. All 13,312 patches together would need $13{,}312^2 \approx 177$ million, which is 13 times more.

The price is that the encoder never sees across the edge of a tile. Only the language model can join a number that an edge cut in half.

## 5. Why the small print is lost

An A4 page is 11.69 inches tall. At 2,048 pixels that is about 175 pixels per inch. Type in 10 point is $10/72$ of an inch, so about 24 pixels from line top to line bottom, and one digit is about 13 pixels wide. (We assume a digit is a little over half as wide as the type size. Fonts differ.)

One image token covers 64 x 64 pixels:

- across: $64 / 13 \approx 5$ characters
- down: with 12 point line spacing, a line takes 29 pixels, so about 2.2 lines

So one token must carry about $5 \times 2.2 = 11$ characters.

Now let the longest side be 512, with no tiles. Everything is 4 times smaller in each direction. The type is 6 pixels high, and one token covers 16 times more of the page: about **176 characters in one vector of 576 numbers**.

So there are two limits:

- **Pixels.** At 6 pixels high, a 3 and an 8 may be the same grey smudge. No later step can bring back what the resize removed.
- **Tokens.** Even when the pixels are sharp, too many characters may share one vector.

A model that cannot read something may not say so. It writes a likely next token, and a likely batch number looks just like a real one. Lesson 7.25 shows how to catch this.

### The token count depends on the setting, not on your file

In step 1 the processor resizes the longest side **to** 2,048, not *down to* 2,048. A small picture is made bigger.

*By hand.* A logo of 200 x 200 pixels becomes 2,048 x 2,048. That is 4 x 4 tiles plus the overview, 17 in all, and $17 \times 64 =$ **1,088 tokens**. The tiny logo costs more than a full page, because a square needs four columns and the page needs three.

So a smaller file saves no tokens here. To change the cost, change the setting:

```python
inputs = processor(text=[prompt], images=[[page]], size={"longest_edge": 1024}, return_tensors="pt")
```

| Longest side | Tiles for our page | Image tokens |
|---|---|---|
| 512 | overview only | 64 |
| 1,024 | 2 x 2 + overview | 320 |
| 1,536 | 3 x 3 + overview | 640 |
| 2,048 | 4 x 3 + overview | 832 |

Why 3 x 3 in the third row? The page becomes 1,152 x 1,536, and the width is rounded up to 1,536. So the page is stretched sideways by a third. The same happens in the first two rows.

### Other models count differently

These rules belong to one family of models. Qwen3-VL cuts no tiles. It keeps the picture near its own size, uses patches of 16 and glues blocks of 2 x 2, so one token covers 32 x 32 pixels ([config](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json), read on 23 December 2026). Our page would cost $(1{,}536/32) \times (2{,}048/32) = 48 \times 64 = 3{,}072$ tokens, 3.7 times as many, and a smaller file *does* cost less.

Before you use any VLM, find out how it resizes, how many pixels one token covers, and the most tokens a picture can cost. Lesson [7-NEW-1](../advanced/NEW-1-comparing-vlms.md) puts eight present models next to each other.

## 6. How a VLM is trained

In this design the vision encoder and the language model already exist. Only the projector is new, and it starts with random numbers. If you train everything at once, the random projector sends nonsense into a good language model, and the large errors that come back can damage it. So a common recipe starts gently:

**Stage 1: line up the two parts.** Freeze the encoder and the language model. Train only the projector, on pictures with short captions. The [LLaVA paper](https://arxiv.org/abs/2304.08485) used about 595,000 pairs for this stage. The projector learns to produce vectors that the language model already understands.

**Stage 2: learn to follow instructions.** Unfreeze more parts and train on questions and answers about pictures: documents, charts, photos. LLaVA trained the projector and the language model here, and kept the encoder frozen all the way.

Some models add stages. The [Idefics3 paper](https://arxiv.org/abs/2408.12637) (table 3) used three before the instruction stage. The original parts were frozen in the first, and later stages trained them through DoRA, a cheaper way to train a large model (a variant of LoRA, lesson 7.30). The largest picture size grew from 364 to 1,820 pixels on a side, because small pictures are cheaper to start with.

**What is the loss?** The same as for any language model: guess the next token, scored with cross-entropy. Only the text answer is scored. The gradient passes back through the language model into the projector, and into the encoder if it is not frozen. So if a caption can be guessed without looking, there is little reason for the picture side to improve. It is the rule from lesson 7.7: a model learns only what its task forces it to learn.

## 7. The experiment

Section 5 says what *can* get through, not what the model reads. The `reading` part of the lab tests that.

**The question.** For the same page, how do tokens, time and reading accuracy change with the size setting?

**The data.** The lab draws 40 invented delivery notes, so the model cannot have seen them in training. Each has six labels, such as "Batch number", with six random digits. Two are printed in type of size 24, two in 40 and two in 72 pixels, on a page 2,048 pixels tall. The sizes appear in random order, otherwise small print would always be near the top.

**The conditions.** All of them use the same 40 pages:

| Condition | Image tokens | What it changes |
|---|---|---|
| setting 512 | 64 | few pixels, few tokens |
| setting 1,024 | 320 | |
| setting 1,536 | 640 | |
| setting 2,048 | 832 | the default |
| page shrunk to 512 first, then setting 2,048 | 832 | few pixels, **many** tokens |

The last row is a control. A bigger setting brings both more pixels and more tokens. The control keeps the tokens and removes the detail.

**The score.** An answer is right only if all six digits match. Guessing at random gives one in a million. Reading the wrong number from the page counts as wrong.

**The range.** The six numbers on one page share a layout, so they are not separate tests. We take one score per page, and resample pages with `bootstrap_diff`. Nothing is trained or tuned, so no split is needed. If you use these pages to *choose* a setting, test your choice on new pages.

**The time.** One warm-up call for each condition, then the median. It depends on your machine.

> Run it yourself: `python code/vlm_parts_lab.py shapes && python code/vlm_parts_lab.py reading`

**How to read the result**, starting with the small type:

- *Accuracy rises with the setting, and the control is poor.* The lost pixels were the problem, and more tokens cannot replace them.
- *Accuracy rises, and the control does nearly as well.* The small file had enough detail, and the extra tokens did the work.
- *Accuracy stops rising before 2,048.* You can save tokens, if this also holds for the smallest type you care about.
- *Accuracy is low everywhere, even for the biggest type.* Size is not the problem. The model is too weak for this task. Try a larger one with `--model`.
- *The range of a difference includes zero.* You cannot tell the two settings apart on 40 pages. Draw more with `--pages`.

These pages are clean, with no folds or shadows. A good score here does not promise one on phone photos.

## 8. In production

1. **Someone else may resize your picture.** Read a hosted model's documentation for the largest size it keeps.
2. **Crop before you ask.** If the batch number is always in the bottom right corner, send only that corner. All the tokens then go to the part that matters.
3. **Text cut by a tile edge.** If one field on a form keeps failing, draw the 512-pixel grid over the page and see whether an edge runs through it.
4. **Stretched pictures.** Rounding up changes the shape of the page, as exercise 3 shows.
5. **Cost.** Image tokens take time and memory on every request, like text tokens. Lesson 7.18 works out the bill.

## Exercises

**1. A square photo.** A photo is 3,000 x 3,000. How many image tokens at the default setting? And if you first shrink it to 1,000 x 1,000? (Answer: 1,088 both times. Both are resized to 2,048 x 2,048, which gives 17 tiles.)

**2. The bigger brother.** [SmolVLM-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct/blob/main/config.json) uses tiles of 384, patches of 14, blocks of 3 x 3 and a [longest side](https://huggingface.co/HuggingFaceTB/SmolVLM-Instruct/blob/main/preprocessor_config.json) of 1,536. How many tokens does our 1,536 x 2,048 page cost? (Answer: $384/14 = 27.4$, so 27 whole patches on each side, or 729. Dividing by 9 gives 81 tokens per tile. The page becomes 1,152 x 1,536, which is 3 columns and 4 rows, so 13 tiles with the overview and $13 \times 81 = 1{,}053$ tokens.)

**3. A long receipt.** A receipt is 600 x 3,000. Find its size after both steps, its tokens, and how much it is stretched sideways. (Answer: step 1 gives 409.6 x 2,048, which the code makes 410 x 2,048. Step 2 rounds the width up to 512. That is 4 tiles plus the overview, $5 \times 64 = 320$ tokens, stretched by $512/410 = 1.25$. Letters shrink to $2{,}048/3{,}000 = 0.68$ of their height.)

**4. Fix it.** For the same receipt, how could you get more detail without changing the model? (Answer: cut it into two halves with a small overlap and send two pictures. A half of 600 x 1,500 is resized to about 820 x 2,048, so letters are twice as high as before.)

**5. Harder.** Extend `draw_page` so that some numbers sit exactly on a tile edge at setting 2,048 and others in the middle of a tile, in the same type size. Is there a difference? Decide on the number of pages before you look.

## Check yourself

<details>
<summary>What does the projector do that the vision encoder does not?</summary>

It makes the vectors the length the language model expects, and in this model it also cuts their number from 1,024 to 64 per tile.
</details>

<details>
<summary>You resize a blurry 400-pixel photo to 4,000 pixels before sending it. Does this help SmolVLM read it?</summary>

No. The processor already resizes to 2,048, so the token count is the same, and enlarging adds no detail.
</details>

<details>
<summary>A VLM misreads a small number. What first?</summary>

Find out how many pixels high the number is after the processor has resized the page. If it is only a few, crop the area or raise the size setting. A better prompt cannot restore missing pixels.
</details>

## Summary

- A VLM is a vision encoder, a projector and a language model. The picture becomes extra tokens in the row of text.
- In SmolVLM-256M, a tile of 512 x 512 becomes 1,024 patches and then 64 tokens. Each token covers 64 x 64 pixels.
- Our page costs 13 tiles, or 832 image tokens. A tiny square logo costs 1,088, because small pictures are enlarged.
- Small print can be lost twice: when the page is resized, and when many characters share one token.
- Token rules differ between models. Read the config and the processor first.
- Training often starts with the projector alone, then unfreezes more. Only the text answer is scored.

**Next: [7.24 Speech: Sound to Text and Back](24-speech.md).** Pictures became tokens. Sound can too, and it brings its own mistakes.

## Further reading

- Marafioti et al., [*SmolVLM: Redefining small and efficient multimodal models*](https://arxiv.org/abs/2504.05299) (2025). The model we took apart.
- Laurençon et al., [*Building and better understanding vision-language models*](https://arxiv.org/abs/2408.12637) (2024). The Idefics3 paper, with a survey of the choices.
- Liu et al., [*Visual Instruction Tuning*](https://arxiv.org/abs/2304.08485) (2023). LLaVA, and the two training stages.
- Dosovitskiy et al., [*An Image is Worth 16x16 Words*](https://arxiv.org/abs/2010.11929) (2020). Where patches as tokens became popular.
