# 7.42 Comparing Vision-Language Models: Open Any Config and Place It

Your delivery-note reader must change its model. Three colleagues send three links.

One page of 1,536 x 2,048 pixels costs 832 tokens today. In the first candidate it costs 3,328 tokens, in the second 266. The third has no vision encoder at all. Which one can read a batch number in small print? A leaderboard does not say. The `config.json` gives a first answer: it shows how the picture is cut, and how many pixels stand behind one token.

By the end you will be able to:

- place any open vision-language model on the drawing from lesson 7.23
- compute what one page costs in it, before you download it
- explain M-RoPE and DeepStack, two names you will meet in many model cards
- say which parts were trained together, and which were frozen
- decide what to test first

**You need:** lessons [7.23](../intermediate/23-inside-a-vlm.md) and [7.41](41-other-vlm-designs.md). Lesson [6.7](../../06-llms-from-scratch/beginner/07-heads-and-rope.md) on RoPE helps in section 4. **Time:** about 2.5 hours.

The lab is [`code/vlm_compare_lab.py`](../code/vlm_compare_lab.py). It needs only NumPy and downloads nothing. **No model was run for this lesson.** The token counts are computed from the resizing rules that each maker published. All model facts were read on 25 December 2026.

## 1. One drawing, six questions

Look once more at the [drawing of the three parts](../intermediate/23-inside-a-vlm.md#1-three-parts) in lesson 7.23: a vision encoder, a connector, a language model. Present models still fit on it. To place one, ask six questions:

| Question | Where the answer stands |
|---|---|
| 1. Which encoder, and where does it come from? | `vision_config`, model card |
| 2. How is the picture cut, and how many tokens may it cost? | `preprocessor_config.json` or `processor_config.json` |
| 3. What is the connector? | `spatial_merge_size`, `downsample_ratio`, `pooling_kernel_size` |
| 4. Where does each token sit? | `rope_scaling` or `rope_parameters` |
| 5. Where does the picture enter the language model? | the row, unless a key such as `deepstack_visual_indexes` says more |
| 6. What was trained together? | model card or report, almost never the config |

## 2. How is the picture cut?

Four rules are in use:

- **Fixed square.** [PaliGemma](https://arxiv.org/abs/2407.07726) always resizes to 224, 448 or 896 pixels on each side, which gives 256, 1,024 or 4,096 tokens. This is simple, but a tall page is squeezed.
- **Tiles and an overview.** You know this from SmolVLM. [InternVL3.5](https://arxiv.org/abs/2508.18265) uses tiles of 448 pixels, up to 12 of them. A tile has 1,024 patches, and four patches become one token, so a tile costs 256.
- **Native size.** Qwen3-VL and its successors, Kimi K3 and Mistral Large 4 keep the picture near its own size. They round the sides to whole tokens and take what comes, up to a limit. The idea of packing pictures of any shape into one batch comes from [NaViT](https://arxiv.org/abs/2307.06304) (2023).
- **A budget.** In Gemma 4 you choose 70, 140, 280, 560 or 1,120 tokens. The picture is then scaled to the largest size that fits, and small pictures are scaled up. DeepSeek-V4.1 stands between the last two rules: native size, but never more than 1,024 tokens.

![The same page cut in four ways: squeezed into a square, in 12 tiles with an overview, in a grid at its own size, and shrunk to fit a budget](../images/four-ways-to-cut.svg)

The page is the same; only the rule decides whether it costs 266 tokens or 4,096.

Compare the round stamp. In the square it is no longer round. In the tiles, edges cut through it. At native size it is whole. In the budget it is whole but small, so each token has to describe more of it.

### By hand: one page in eight settings

| Model | Rule | Sum | Image tokens |
|---|---|---|---|
| SmolVLM | 12 tiles and an overview, 64 each | 13 x 64 | 832 |
| [InternVL3.5-8B](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/got_ocr2/image_processing_got_ocr2.py) | 3 x 4 tiles and an overview, 256 each | 13 x 256 | 3,328 |
| [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/preprocessor_config.json), Qwen3.5, 3.8, Qwen4 | 32 x 32 pixels per token | 48 x 64 | 3,072 |
| [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/main/media_utils.py) | 28 x 28, sides padded up | 55 x 74 | 4,070 |
| [Mistral Large 4](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/pixtral/image_processing_pixtral.py) | longest side 1,540, then 28 x 28 | 42 x 55 | 2,310 |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/main/inference/image_processor.py) | 42 x 42, at most 1,024 with markers | 27 x 36 | 972 |
| [Gemma 4](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/gemma4/image_processing_gemma4.py), default budget of 280 | 48 x 48 | 14 x 19 | 266 |
| Gemma 4, budget of 1,120 | 48 x 48 | 28 x 38 | 1,064 |

Two of them in full.

**Gemma 4 at 280.** The budget is $280 \times 48 \times 48 = 645{,}120$ pixels, and the page has 3,145,728. Both sides shrink by the same factor:

$$
\sqrt{645{,}120 / 3{,}145{,}728} = 0.453
$$

That gives 695.6 x 927.4 pixels. In cells of 48 this is 14.5 x 19.3, rounded down to **14 x 19 = 266**.

**Mistral Large 4.** The longest side may have 1,540 pixels, and $2{,}048 / 1{,}540 = 1.33$. So the page becomes 1,155 x 1,540. In cells of 28 this is 41.25 x 55, rounded up to **42 x 55 = 2,310**.

Markers come on top. DeepSeek adds one at the end of each row and two around the picture: $36 \times 28 + 2 = 1{,}010$.

### Then the detail

In lesson 7.41, one digit of 10 point type with its spacing took 377 pixels of this page. Divide the pixels of the page by the tokens:

| Model | Pixels of the page per token | Characters per token |
|---|---|---|
| Qwen3-VL | 1,024 | 2.7 |
| Gemma 4 at 1,120 | 2,957 | 7.8 |
| DeepSeek-V4.1-Flash | 3,236 | 8.6 |
| Gemma 4 at 280 | 11,826 | 31 |

Few tokens are cheap, but each one must carry more. So "Gemma cannot read small print" may only mean "nobody raised the budget".

### The small photo

Now a photo of 640 x 480. The order changes:

- Qwen3-VL: $20 \times 15 = 300$ tokens. It costs less because it is smaller.
- Gemma 4 at 280: $19 \times 14 = 266$. It is scaled up to fill the budget.
- InternVL3.5: **3,328** again. The rule looks for the grid whose *shape* is closest. The photo is 4 : 3, and 4 x 3 tiles is the only grid of up to 12 with exactly this shape.

For such cases InternVL3.5 has a second version, Flash. It adds a router, a small network that decides for each tile whether it gets 256 or 64 tokens.

> Run it yourself: `python code/vlm_compare_lab.py page --width 640 --height 480`

Try the sizes of your own pictures, and look for the model whose cost jumps.

## 3. The connector

This part has become almost the same everywhere: glue neighbouring patches together, as in the pixel shuffle of lesson 7.23, then a small network (an MLP, two matrices with a bend between them) brings the vector to the right length.

What differs is the size of the block. InternVL, Qwen, Kimi and Mistral join 2 x 2 patches. DeepSeek and Gemma 4 join 3 x 3. Some do not glue: PaliGemma keeps every patch and has a single matrix, Gemma 4 31B averages each block, and [Molmo3](https://huggingface.co/allenai/Molmo3-8B/blob/main/config.json) lets a small attention layer blend each block of 2 x 2.

Multiply patch and block, and you have the pixels behind one token: $16 \times 2 = 32$ for Qwen, $14 \times 3 = 42$ for DeepSeek, $16 \times 3 = 48$ for Gemma.

The learned queries of lesson 7.41 are missing here. They always return the same number of tokens, and in most of these models the number now follows the picture.

## 4. Where does each token sit?

A language model marks positions by counting: 0, 1, 2 and so on. With RoPE, a query and a key are turned by an angle that depends on that number ([lesson 6.7](../../06-llms-from-scratch/beginner/07-heads-and-rope.md)). For a picture, one count is a poor description. In a grid 26 tokens wide, the token directly below is 26 places away. In a grid 16 wide, it is 16 away. The same neighbour, two distances.

### M-RoPE: three numbers for each token

**M-RoPE**, from the [Qwen2-VL paper](https://arxiv.org/abs/2409.12191), gives each token three numbers: time, height and width. The pairs of numbers in each head are shared out, so some turn by time, some by height and some by width. For text, all three numbers are equal, and it works like normal RoPE.

*By hand.* Three words, then a picture of 2 rows and 3 columns, then one word:

| Token | Time | Height | Width |
|---|---|---|---|
| words 1 to 3 | 0, 1, 2 | 0, 1, 2 | 0, 1, 2 |
| picture, top row | 3, 3, 3 | 3, 3, 3 | 3, 4, 5 |
| picture, bottom row | 3, 3, 3 | 4, 4, 4 | 3, 4, 5 |
| word 4 | 6 | 6 | 6 |

![Positions of three words, a picture of two rows and three columns and one more word, under plain counting, M-RoPE and V2PE](../images/picture-positions.svg)

Follow the thick arrow to the cell below: only M-RoPE gives it the same distance in every picture. (The third panel comes in a moment.)

"Directly below" is now always one step in height, whatever the width of the picture. The next word starts at the largest number so far plus one: $5 + 1 = 6$. Plain counting would give 9. So pictures also use up fewer positions, though the same number of *tokens*. The cost does not change.

In Qwen2-VL the time number grows with each frame. Qwen3-VL treats each pair of frames as its own picture and writes the time as text ([lesson 7.41](41-other-vlm-designs.md#which-second-is-this)). It also mixes the three kinds over fast and slow pairs. In blocks, its [report](https://arxiv.org/abs/2511.21631) says, the speeds were unbalanced, which hurt on long videos.

**Where it breaks.** The table has 10 tokens, but the next position is 7. Code that continues an answer with "position = number of tokens in the cache" gives 10, and the text after the picture is placed wrongly. The [`transformers` code](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) keeps the difference, here $7 - 10 = -3$, for this reason. If you export such a model or write your own loop, compare its positions with the original for one prompt with a picture. Text alone will not show the bug.

### In blocks, or interleaved

RoPE turns its first pairs fast and its last pairs slowly. Take a tiny head with six pairs, from fast to slow, and share them between T, H and W:

- in blocks: `T T H H W W`. Time gets only fast pairs, width only slow ones.
- interleaved: `T H W T H W`. Each kind gets a fast and a slow pair.

The config shows it. [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/main/config.json) has `"mrope_section": [16, 24, 24]`: 16 pairs for time, 24 for height, 24 for width, in blocks. [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json) has `[24, 20, 20]` and `"mrope_interleaved": true`. Qwen3.5 to Qwen4 have `[11, 11, 10]`, still interleaved.

### Smaller steps

[InternVL3](https://arxiv.org/abs/2504.10479) keeps one number for each token, but a picture token adds only a small step $\delta$, from 1 down to 1/256. This is called **V2PE**. *By hand* with $\delta = 1/4$, the third panel: the words sit at 0, 1, 2, the six picture tokens at 2.25, 2.5, 2.75, 3, 3.25 and 3.5, and the next word at 4.5. This saves positions, so long inputs stay in the range the model knows. But "directly below" still depends on the width.

Kimi K3 goes the other way: its full attention layers get no position numbers at all, and other layers keep track of the order ([report](https://github.com/MoonshotAI/Kimi-K3), section 2).

**Inside the encoder** the same question returns. The learned position vectors of lesson 7.23 exist for one fixed grid. An encoder for any size uses RoPE with a height and a width, or stretches its learned table to the new grid. Qwen3-VL does both.

> Run it yourself: `python code/vlm_compare_lab.py positions`

## 5. One look at the encoder, or several?

So far the language model gets the output of the encoder's *last* layer. By then each vector is a summary: "part of a table", "a signature". Traces of single edges and thin strokes are easier to find in earlier layers.

**[DeepStack](https://arxiv.org/abs/2406.04334)** (2024) found a cheap way to send more of the picture. It adds extra visual features to the image tokens *between* the first layers of the language model. Adding does not make the row longer.

Qwen3-VL takes these extra features from earlier encoder layers. In the 2B model they come from layers 5, 11 and 17, counted from 0. Each has its own connector, which Qwen calls a merger.

![DeepStack in Qwen3-VL-2B: the encoder's last output becomes image tokens, and outputs of layers 5, 11 and 17 are added after the first three language layers](../images/deepstack.svg)

Three more looks at the picture, and the row does not get longer.

Walk through it from the picture upwards:

1. The picture passes all 24 encoder layers. The last output takes the outer path on the left, through the usual merger, into the row. This is the model of lesson 7.23.
2. On the way, the output after layer 5 goes to the right, through its own merger. It is added to the image tokens after language layer 1.
3. The output after layer 11 is added after language layer 2, and the one after layer 17 after language layer 3.
4. Layers 4 to 28 work as always. Text tokens receive nothing.

*By hand.* Follow one number of one image token. After language layer 1 it is 0.50, and the merger sends 0.20, so it becomes 0.70. Say layer 2 changes it to 0.60, and the next merger sends -0.10: 0.50. Say layer 3 makes it 0.55, and the last merger sends 0.05: 0.60. The values changed three times. The number of tokens never did.

```python
def add_features(hidden, extra, is_image):
    out = hidden.copy()
    out[is_image] += extra          # text tokens stay as they are
    return out                      # same shape as before
```

Molmo3 also uses two encoder layers (`"vision_feature_layer": [24, 18]`), but joins them *before* the connector, end to end.

In Qwen3.5, [Qwen3.8](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json) and [Qwen4](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json) the key `deepstack_visual_indexes` is still there, with an empty list. The configs do not say why, so we do not know. A trick that helped one generation is not a law.

## 6. Joined late, or grown together?

**Joined late.** Take a finished encoder and a finished language model, and train a new connector between them. This is LLaVA from lesson 7.23. Qwen3-VL starts this way too: first only the merger learns, then everything. [Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) keeps its encoder frozen.

**Grown together.** Pictures are part of the language model's pretraining.

- InternVL3 and 3.5 start from finished parts, but then train all of them on text and pictures in one stage.
- [DeepSeek-V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) and [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B) mix in pictures from the start. Their own encoders are trained first and then frozen: at DeepSeek until the last part of pretraining ([report](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)), at Mistral until fine-tuning ([report](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/assets/technical_report.pdf)).
- Kimi K3 trains its encoder from zero on "guess the next token". Its report gives training stability as the main reason: with a start from SigLIP, the gradients kept jumping.

**No encoder.** [Gemma 4 12B](https://github.com/huggingface/transformers/blob/main/docs/source/en/model_doc/gemma4_unified.md) drops the first box. A square of 48 x 48 pixels with three colours is $48 \times 48 \times 3 = 6{,}912$ raw numbers. A matrix turns them into 3,840, a learned vector for the place is added, and a second matrix of 3,840 x 3,840 follows, with norms around them. *By hand:*

$$
6{,}912 \times 3{,}840 + 3{,}840 \times 3{,}840 = 26.5 + 14.7 \approx 41.3 \text{ million numbers}
$$

The encoder of [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it) has about 550 million. But now the language model itself has to learn to see. [EVE](https://arxiv.org/abs/2406.11832) tried this in 2024.

![Four present models in the same drawing, bottom to top: page, encoder, connector, language model. Gemma 4 12B has no encoder](../images/vlm-families.svg)

Three boxes, four models: say for each column which box is unusual.

This is the drawing of lesson 7.23, turned upright. Start at the bottom. The first column has the usual three boxes. In the second, the connector has three helpers. In the third, it joins more patches, and fewer tokens arrive. In the fourth, the arrow passes the empty place of the encoder.

**Careful with words.** "Early fusion" and "natively multimodal" are used loosely. Ask two things instead: did pictures take part in pretraining, and is there an encoder?

**Who may look at whom?** In a normal language model a token sees only what comes before it. For a picture this makes little sense, because its top left corner does not come "before" the rest. In PaliGemma the picture and the question look both ways, and only the answer is written in order. Gemma 4 has a setting for this too: `"use_bidirectional_attention": "vision"`.

## 7. The big comparison

Read this table **down the columns**. Most cells in a column are nearly the same, and the few that differ are what you should test. "Not stated" means that we found no source from the maker. "RoPE, no M-RoPE key" means that the config sets up RoPE but does not split it into time, height and width.

| Model | Encoder | Cut | Pixels per token | Connector | Positions in the row | Picture enters | Training |
|---|---|---|---|---|---|---|---|
| [InternVL3.5-8B](https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF/blob/main/config.json), Aug 2025 | InternViT, 24 layers, width 1,024 | tiles of 448, up to 12 | 28 x 28 of a tile | 2 x 2, MLP | counting | row | finished parts, then all together |
| [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/blob/main/config.json), Oct 2025 | from SigLIP 2, 24 layers, 1,024 | native | 32 x 32 | 2 x 2, MLP | M-RoPE, interleaved | row, and DeepStack in 3 layers | merger first, then all |
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it/blob/main/config.json), Mar 2026 | 27 layers, 1,152, about 550M | budget 70 to 1,120 | 48 x 48 | 3 x 3 pooled, one matrix | RoPE, no M-RoPE key | row, both ways inside a picture | not stated |
| [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it/blob/main/config.json), Jun 2026 | none | budget 70 to 1,120 | 48 x 48 | two matrices, norms | RoPE, no M-RoPE key | row, both ways inside a picture | no encoder to train |
| [Kimi K3](https://huggingface.co/moonshotai/Kimi-K3/blob/main/config.json), Jun 2026 | own, 27 layers, 1,024, about 0.4B | native, up to 16,384 tokens | 28 x 28 | 2 x 2, MLP | none in full attention | row | together from the start |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/config.json), Aug 2026 | 27 layers, 1,152 | native | 32 x 32 | 2 x 2, MLP | M-RoPE, interleaved | row | not stated |
| [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json), Sep 2026 | own, 32 layers, 1,024 | native, up to 1,024 tokens | 42 x 42 | 3 x 3, MLP | RoPE, no M-RoPE key | row | together, encoder frozen until late |
| [Mistral Large 4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B/blob/main/config.json), Sep 2026 | own, 30 layers, 2,048, 1.6B | native, side up to 1,540 | 28 x 28 | 2 x 2, MLP | RoPE, no M-RoPE key | row | together, encoder frozen until fine-tuning |

## 8. Place a new one

A new model appears. Go in this order:

1. Find `vision_config`. Count the layers. No layers means no encoder.
2. Multiply `patch_size` by the block size. That is the side of one token in pixels.
3. Open the preprocessor file. Look for tiles, a limit or a budget. Compute your own page.
4. Look for `mrope_section` in the text part. If you find only other RoPE settings, write "RoPE, no M-RoPE key".
5. Look for keys that send the picture somewhere other than the row. Check that the list is not empty.
6. Read the model card for "frozen" and "pretraining". If you find nothing, write "not stated".

Try it on these lines, shortened from the config of Qwen3.8-27B:

```json
{"text_config": {"num_hidden_layers": 64, "hidden_size": 5120,
                 "rope_parameters": {"mrope_interleaved": true, "mrope_section": [11, 11, 10]}},
 "vision_config": {"depth": 27, "hidden_size": 1152, "patch_size": 16,
                   "spatial_merge_size": 2, "deepstack_visual_indexes": []}}
```

An encoder of 27 layers. $16 \times 2 = 32$ pixels on each side of a token, so our page costs 3,072. The connector joins 2 x 2. M-RoPE, interleaved. The picture enters only in the row, because the DeepStack list is empty. Training: not in the config.

> Run it yourself: `python code/vlm_compare_lab.py place`

It places five models. Add the lines of another config to `CONFIGS` and compare its answers with yours.

**What to test first:**

| You found | Test this |
|---|---|
| many pixels behind one token | small print, with your smallest type |
| tiles | numbers that lie across an edge |
| a budget | the default against the maximum |
| a frozen encoder | pictures unlike web photos: thermal paper, X-rays ([lesson 7.44](44-fine-tuning-a-vlm.md)) |
| no M-RoPE | tables, and questions with "directly below" |

These are guesses about weak points. Your test set decides.

Back to the three links. For small print, the model with 3,328 tokens has the most detail and the highest cost. The one with 266 is not out: raise its budget to 1,120 and test again. The one without an encoder follows the same budget rule, so the same advice holds.

## 9. Where it breaks

**The default is not the maximum.** Gemma 4 can spend 1,120 tokens, but the library sends 280 unless you ask. Print the number of image tokens of one real request.

**A key can be present and unused**, like the empty DeepStack list. It can also be overruled: the preprocessor file of InternVL3.5-8B says `"crop_to_patches": false`, but the [processor code](https://github.com/huggingface/transformers/blob/v5.27.1/src/transformers/models/internvl/processing_internvl.py) sets it to true.

**The same count can hide a different page.** One model may have shrunk it first. Compare the height of your letters after resizing, as in lesson 7.23.

## Exercises

**1. A photo** of 1,600 x 1,200. How many tokens in Qwen3-VL, and in Gemma 4 at 280? (Answer: $50 \times 37.5$, rounded to 38, so 1,900. Gemma: $19 \times 14 = 266$.)

**2. M-RoPE.** Two words, a picture of 3 rows and 2 columns, one word. What is the position of the last word? (Answer: the words sit at 0 and 1. Height runs from 2 to 4 and width from 2 to 3, so the last word gets 5. There are 8 tokens before it, so the difference is $5 - 8 = -3$.)

**3. Raw numbers.** A config says `patch_size` 14 and `downsample_ratio` 3. How many raw numbers stand behind one token? (Answer: $42 \times 42 \times 3 = 5{,}292$.)

**4. Think.** Gemma 4 fails on your batch numbers. What do you change first, and what does it cost? (Answer: the budget, from 280 to 1,120. That is four times the image tokens, 1,064 instead of 266 for our page.)

**5. Your own.** Place a model of your choice in the table of section 7. Write "not stated" where you find nothing.

## Check yourself

<details>
<summary>Why does DeepStack not make a request longer?</summary>

The extra features are added to image tokens that are already in the row. The values change, the number of tokens does not.
</details>

<details>
<summary>A model is called "natively multimodal". What do you still not know?</summary>

Whether it has an encoder, whether that was frozen, and when pictures joined the training.
</details>

## Summary

- Present models still fit on one drawing. Six questions place them.
- The cutting rule decides the cost: our page costs from 266 to 4,096 tokens.
- Divide the pixels by the tokens before you blame a model for bad reading.
- M-RoPE gives a token a time, a height and a width. DeepStack adds earlier encoder features without a longer row.
- Models also differ in their history: joined late, grown together, or without an encoder. Where the maker says nothing, write "not stated".

**Next: [7.43 Models That See, Draw and Speak](43-models-that-draw-and-speak.md).** So far the picture only goes in. What has to change so that a picture, or a voice, comes out?

## Further reading

- Bai et al., [*Qwen3-VL Technical Report*](https://arxiv.org/abs/2511.21631) (2025). Sections 2.1 and 2.2: interleaved M-RoPE and DeepStack.
- Zhu et al., [*InternVL3*](https://arxiv.org/abs/2504.10479) (2025). V2PE, and training in one stage.
- Moonshot AI, [*Kimi K3*](https://github.com/MoonshotAI/Kimi-K3) (2026). Section 2.4: why an encoder may start from zero.
