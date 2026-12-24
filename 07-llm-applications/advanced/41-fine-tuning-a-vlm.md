# 7.41 Fine-Tuning a VLM: Which Part Should Learn?

In lesson 7.25 a model read receipts from a prompt alone. Suppose you look through its mistakes. On one receipt it puts the cash into `total`. On another it writes `Rp 24,000` where you want `24,000`. On a third it returns a sentence instead of JSON. The digits it returns are printed on the page. It can read. It does not know what *you* want.

That is a job for fine-tuning. But a VLM has three parts, and you must choose which ones to change. Choose wrongly and you train for hours on a part that was never the problem.

By the end you will be able to:

- turn a picture and an answer into a training example, and check it token by token
- decide what to freeze, and give a reason
- put LoRA on the language layers, the vision layers or both, and count the new numbers by hand
- keep all receipts from one shop on one side of the split, as far as the data allows
- test whether the tuned model looks at the picture at all

**You need:** lessons 7.29, 7.30, 7.23 and 7.25. **Time:** about 2.5 hours, plus training.

The lab is [`code/vlm_tune_lab.py`](../code/vlm_tune_lab.py). It has not been run yet, so this lesson contains no measured results.

```bash
uv pip install torch torchvision transformers datasets peft pillow numpy
python code/vlm_tune_lab.py show       # one training example, and the parameter counts
```

The training needs a GPU, your own or a free one in a notebook service. Without one, do `show`, the sums and the exercises. They hold the decisions of this lesson.

## 1. Is it a reading problem or a habit problem?

Before you train, sort the mistakes of the untuned model into two piles:

- **Habit:** wrong format, wrong key, a value from the wrong line, extra words, a calculated value. The right characters were read, or could have been.
- **Reading:** 16.84 instead of 16.34, letters missing, nonsense where the print is small.

The piles need different cures. Habits live mostly in the language model, which decides what to write. Reading depends on the picture side, and first of all on pixels. If the digits are 6 pixels high after resizing, no training brings them back. Crop, or raise the size setting. Lesson 7.23 has the arithmetic.

So the cheap things come first: a better prompt, a bigger picture, a stronger model. Fine-tuning is for what is left, when the same kind of mistake comes back again and again.

This gives us a guess to test: **if most mistakes are habits, tuning the language layers should be enough.** It is only a guess. Section 6 describes an experiment that could prove it wrong.

## 2. A training example

One example is a picture, a request and the answer you want:

```json
{"messages": [
  {"role": "user", "content": [
    {"type": "image"},
    {"type": "text", "text": "Read this receipt and return one JSON object with exactly these keys: ..."}]},
  {"role": "assistant", "content": [
    {"type": "text", "text": "{\"items\": [\"7.00\", \"6.50\"], \"subtotal\": \"13.50\", \"discount\": null, ...}"}]}
]}
```

Four rules for the answers:

1. **Same keys, same order, every time.** The model should never have to guess the format.
2. **Write `null` for what is not printed.** If your training answers always have a value, you teach the model to invent one.
3. **Copy, do not clean.** If the receipt says `24,000`, the answer says `24,000`. Turn it into a number later, in code. Otherwise the model has to learn reading and converting at once.
4. **Use the same prompt you will use later.** The tuned model gets used to it.

### What the model really sees

The chat template turns this into one row of tokens. For SmolVLM it looks like this, with the picture markers shortened:

```text
<|im_start|>User:[picture tokens]Read this receipt ... Return only the JSON.<end_of_utterance>
Assistant: {"items": ["7.00", "6.50"], ...}<end_of_utterance>
```

The end token is part of the answer. Leave it out and the model never learns to stop, which is how lesson 7.29 began.

### Which tokens count?

Only the answer should be scored. Everything else gets the label `-100`, which PyTorch ignores. For a VLM there is one more thing to hide: the `<image>` placeholders. They are not text. Nobody wants a model that predicts them.

*By hand, with example numbers.* A receipt photo of 864 x 1,296 pixels is resized to 1,536 x 2,048, so it costs 832 image tokens (lesson 7.23). Add about 30 markers. Say the prompt has 120 tokens and the answer has 80. That is $832 + 30 + 120 + 80 = 1{,}062$ tokens, of which 80 count.

Now suppose you forget the mask. The placeholders and the prompt are the same in every example, so the model soon predicts them almost perfectly, with a loss near 0. Let the answer still be poor, with a loss of 2.0 per token. The average is

$$
\frac{982 \times 0 + 80 \times 2.0}{1{,}062} = 0.15
$$

A loss of 0.15 looks like success. The answers are as bad as before. With the mask, the same model shows its real loss of 2.0.

Here is the core of `encode`:

```python
prompt = processor.apply_chat_template(messages, add_generation_prompt=True)    # ends with "Assistant:"
inputs = processor(text=[prompt], images=[[picture]], return_tensors="pt")
answer = processor.tokenizer(" " + answer_json + "<end_of_utterance>",
                             add_special_tokens=False, return_tensors="pt")["input_ids"]

ids    = torch.cat([inputs["input_ids"], answer], dim=1)
labels = torch.cat([torch.full_like(inputs["input_ids"], -100), answer], dim=1)
```

We turn the prompt and the answer into tokens **separately** and then join them. The other common way is to encode the whole text, encode the prompt alone, and mask as many tokens as the prompt has. That can be off by one, because a tokenizer may join the last character of the prompt with the first of the answer. Joining token lists avoids the problem, and at test time the prompt ends in exactly the same tokens.

**Look at one example before you train.** `python code/vlm_tune_lab.py show` prints every token and whether it counts. Check three things: the first token that counts opens the answer, the last one is `<end_of_utterance>`, and no `<image>` counts.

## 3. What to freeze

| Part | What it knows | Reason to train it | Risk |
|---|---|---|---|
| vision encoder | shapes, letters, objects | your pictures look unlike its training pictures: a rare script, thermal paper, X-rays | it can lose general sight, and a small set of pictures may not replace it |
| projector | how to hand the picture over | rarely enough by itself | every image token passes through it, so an error here touches everything |
| language model | what to write, and in what form | format, keys, which line to choose | it can lose other skills |

There is also a price. If the vision encoder is frozen, no gradients are needed there, so its inner results do not have to be stored. For a receipt it handles 13 tiles of 1,024 patches in 12 layers. Training it means keeping all of that in memory until the backward pass.

Recipes differ. [LLaVA](https://arxiv.org/abs/2304.08485) kept its vision encoder frozen in both training stages. [Idefics3](https://arxiv.org/abs/2408.12637) trained its original parts with DoRA, a variant of LoRA, after the first stage. So there is no rule to copy, only a choice to test. Lesson [7-NEW-1](NEW-1-comparing-vlms.md) shows what present models did. We keep the projector frozen in every version, so that only one thing changes at a time.

## 4. LoRA on one part or the other

LoRA keeps a weight matrix fixed and trains two thin matrices next to it. For a matrix with $a$ inputs and $b$ outputs, rank $r$ adds $r \times (a + b)$ new numbers. Lesson 7.30 derives this.

We use [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) (Apache 2.0), which has the same vision encoder and tiling as the 256M model in lesson 7.23, and a larger language model. The sizes come from its [config](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct/blob/main/config.json), read on 23 December 2026. We put LoRA on the four attention matrices of each layer.

**Language layers.** There are 32 layers with vectors of 960. It has 15 heads of 64 numbers for the queries, but only 5 for keys and values. So those two matrices are $960 \to 320$. At rank 8:

- query and output: $8 \times (960 + 960) = 15{,}360$ each
- key and value: $8 \times (960 + 320) = 10{,}240$ each
- one layer: $51{,}200$. All 32 layers: **1,638,400**

**Vision layers.** There are 12 layers with vectors of 768, and all four matrices are $768 \to 768$:

- one matrix: $8 \times (768 + 768) = 12{,}288$
- one layer: $49{,}152$. All 12 layers: **589,824**

Both together make 2,228,224 new numbers. The model has 507 million, so that is 0.44%.

Notice that rank 8 gives the language side **2.8 times more** to train. If it wins, is that because it was the right part, or because it had more room? To separate the two, we add a vision version at rank 22: $12 \times 4 \times 22 \times 1{,}536 = 1{,}622{,}016$, almost the same as the language version.

### The trap: names that match both parts

The `peft` library finds the matrices by name. A common setting is a list:

```python
LoraConfig(r=8, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
```

A list matches the **end** of each name. In SmolVLM the language layers have a `q_proj`, and so do the vision layers. So this setting, which looks like the usual one for a language model, also trains the vision encoder. And it does so only in part, because the output matrix there is called `out_proj` and does not match. You get $12 \times 3 \times 12{,}288 = 442{,}368$ vision numbers that you did not ask for, and no message.

The [official SmolVLM notebook](https://github.com/huggingface/smollm/blob/main/vision/finetuning/Smol_VLM_FT.ipynb) (read on 23 December 2026) uses a list with these names in it. That may be what its authors want. You should know that it happens.

To be exact, give one pattern instead of a list. `peft` then compares it with the whole name:

```python
LANGUAGE = r".*text_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)"
VISION   = r".*vision_model\.encoder\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|out_proj)"
```

Then count what is trained, for each part:

```python
def trainable(model):
    count = {"vision_model": 0, "connector": 0, "text_model": 0}
    for name, p in model.named_parameters():
        if p.requires_grad:
            count[next(k for k in count if k in name)] += p.numel()
    return count
```

`show` prints this next to our hand count. If the two disagree, stop and find out why. It is a quick check that can save a wasted run.

## 5. An honest split

We use [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) again (CC BY 4.0): 800 training receipts, 100 for validation, 100 for test. The test receipts are the same 100 as in lesson 7.25, so the two lessons can be compared.

What makes two receipts nearly the same? **The shop.** Two receipts from one cafe share the layout, the font, the words and the items. If one is in training and the other in the test, the model can score well by remembering the cafe. Then it meets a new cafe, and the score falls.

The right fix is to put each shop on one side only. **CORD does not allow this.** Its authors [removed the shop details](https://github.com/clovaai/cord) before publishing, for legal reasons. The dataset does not say which receipts belong together, and does not promise that its own split separates them.

So we use the best hint we have: the names of the things bought.

```python
def drop_shared(receipts, against):
    """Remove every receipt that shares an item name with one in `against`."""
    seen = set().union(*(item_names(r) for r in against))
    return [r for r in receipts if not item_names(r) & seen]
```

We keep the test receipts as they are and remove from the training set every receipt that shares an item name with a test or validation receipt. Names are compared by letters only, so `Kopi Susu` and `KOPI SUSU 1` count as the same.

Be clear about what this does:

- It removes too much. Two unrelated restaurants both sell white rice.
- It also misses some. Two receipts from one cafe with different drinks stay on both sides.

So it lowers the leak and does **not** guarantee that no shop is on both sides. Say this next to any score you report. On your own data you will know the customer or the shop. Then split by that, and none of this is needed.

If you add changed copies of pictures, such as tilted or darker ones, split first and copy later. Otherwise a copy of a test receipt can end up in training.

### Pages you make yourself

Can you skip the labelling, and draw the receipts with a program? You choose the values, so every label is free and correct. This helps most where real pages are short of something.

*By hand.* 20 of your 400 receipts have a discount, which is 5%. You want 25%. If you add $n$ generated receipts that all have one, then

$$
\frac{20 + n}{400 + n} = 0.25 \quad\Rightarrow\quad n = \frac{100 - 20}{0.75} = 106.7, \text{ so } 107
$$

But now every generated page has a discount. The model may learn "this clean font means a discount". So generate pages *without* one as well, and keep some real ones of each kind.

**What goes wrong.** Your program makes flat, sharp, evenly lit pages in three fonts. A customer sends a creased receipt, at an angle, with a shadow of a hand. The model has never seen that. Three things reduce the gap:

- **Damage the pages:** tilt, perspective, blur, shadow, faded print. [Augraphy](https://arxiv.org/abs/2208.14558) is a library for the marks of printers, scanners and folds. Look at 20 results next to 20 real photos. If you can sort them at a glance, so can the model. If *you* cannot read a value any more, the label is now teaching it to guess.
- **Vary the layout** more than the values. A thousand receipts from one template are one receipt.
- **Make the sums agree.** Random amounts teach the model that a total has nothing to do with its items.

**Can it work at all?** The [Donut paper](https://arxiv.org/abs/2111.15664) (2021) tried generated pages in *pretraining*. For pulling fields out of documents, generated pages were enough. For questions about document pictures, real scans mattered. So it depends on the task, and you have to test it.

**The test is always real.** Compare three versions with the same number of updates: real pages only, generated only, and both. Score all three on the same real receipts.

- *Both beats real only.* Keep the generated pages. Then try twice as many.
- *Generated only does well on generated pages and badly on real ones.* That is the gap. Sort the failures by cause, and add that kind of damage.
- *Both is no better than real only.* Label another 50 real pages instead.

## 6. The experiment

**The question.** Does tuning on receipts help on new receipts, and which part has to learn?

**The versions.** All start from the same model and see the same 400 receipts, in the same order, for two passes:

| Version | New numbers |
|---|---|
| untuned | 0 |
| language, rank 8 | 1,638,400 |
| vision, rank 8 | 589,824 |
| vision, rank 22 | 1,622,016 |
| both, rank 8 | 2,228,224 |

One receipt is processed at a time and the gradients of 8 are added up, so there are $400 \times 2 / 8 = 100$ updates. The learning rate is $10^{-4}$, with a short warm-up. If fewer than 400 receipts survive the shop filter, the script uses what is left and prints the number.

**The score.** `field_scores` from lesson 7.25: precision, recall, and wrong, missing and invented fields. We compare versions on the share of printed fields that are right on each receipt, and give the range with `bootstrap_diff`.

**Who picks the winner?** The validation receipts. We report all versions on the test set, but the one we would ship is the one that won on validation. Picking the best of four on the test set would flatter it, as lesson 7.5 showed.

**The control: wrong pictures.** Each tuned model is also asked about the test receipts with the pictures moved along by one, so every question comes with somebody else's receipt. The score should collapse. If it does not, the model has learned what receipts *usually* say and is not reading this one. Judge the size of the drop by the total, which is hard to guess. A field that is often `null` or repeats in many shops is easy to guess.

> Run it yourself: `python code/vlm_tune_lab.py show && python code/vlm_tune_lab.py run`

**Where to run it.** Use a machine with an NVIDIA GPU, or Colab. The script needs no changes there, so there is no separate notebook. Upload `vlm_tune_lab.py`, `documents_lab.py` and `bm25_lab.py`, choose a GPU, and run:

```text
!pip install -U transformers datasets peft
!python vlm_tune_lab.py show
!python vlm_tune_lab.py run --save adapters
```

We have not measured the time or the memory. Start with `--train 16 --epochs 1` to see whether everything works and how long one update takes. If memory runs out while a vision version is training, add `--save-memory`. It throws away inner results and calculates them again when needed, so it is slower. If you built Project 3 (lesson 7.26), its `--adapter` option takes one of the folders that `--save` writes here. Name the same base model with `--model`.

### How to read the result

- *Language helps, vision does not, even at rank 22.* The mistakes were habits. Keep the vision encoder frozen, and save the memory.
- *Vision at rank 8 is weak and at rank 22 is strong.* The number of new parameters mattered. Do not claim that the vision side cannot help.
- *Both is better than language alone, and the range excludes zero.* Some reading errors could be trained away. Check that wrong digits became fewer, not only wrong keys.
- *Precision rises and invented values fall, while recall stays the same.* The model learned to say `null`. That can be worth shipping although it reads no more than before.
- *Recall rises and invented values rise too.* It fills more boxes, right or wrong. Compare the cost of the two errors before you call this better.
- *Everything rises, but the total barely falls with wrong pictures.* Do not trust the gain. Look for repeated receipts first.
- *Nothing helps.* Then ask whether the print is large enough, whether 100 updates are too few, and whether a stronger untuned model already does better. The last is the cheapest way out, so compare with the VLM from lesson 7.25 on the same receipts.

One run with one seed is thin evidence. The range from the bootstrap covers the choice of *receipts*, not the luck of the *training run*. Before you rely on a small difference, repeat with `--seed 1` and `--seed 2`.

## 7. Where it breaks

1. **Different resizing in training and use.** If you train at one size setting and serve at another, the letters have a different height from what the model practised on. Save the processor with the adapter, and load both.
2. **Labels with mistakes.** The model learns them faithfully. Read 30 training answers next to their pictures. If the label says 60.000 and the picture says 66.000, no setting will save you.
3. **Fields that are rarely printed.** If a discount appears on few receipts, "always `null`" already scores well on that field. Look at each field, and at how often it is printed.
4. **Lost skills.** A model tuned on receipts may get worse at everything else. Lesson 7.36 shows how to test for that.
5. **New layouts.** A new till or a new country is new data. Keep a small, growing set of the receipts that failed, and test every new version on it.

## Exercises

**1. Count it.** You put rank 16 on the language side only, on query and value. How many new numbers? (Answer: query $16 \times 1{,}920 = 30{,}720$, value $16 \times 1{,}280 = 20{,}480$. Together 51,200 for each layer, and 1,638,400 for 32 layers. That is the same as rank 8 on all four.)

**2. The mask.** In the example of section 2 you mask the image placeholders and forget the prompt. The prompt and markers have a loss near 0 and the answer has 2.0. What does the loss show? (Answer: $80 \times 2.0 / (30 + 120 + 80) = 0.70$. Better than 0.15, and still far too kind.)

**3. Smaller pictures.** You lower the longest side to 1,024 to save time. How many image tokens does the 864 x 1,296 receipt cost, and what do you risk? (Answer: it becomes 1,024 x 1,024, which is 4 tiles and the overview, $5 \times 64 = 320$ tokens instead of 832. Letters are half as high, so small print may be lost.)

**4. Which pile?** Sort these into habit or reading: (a) the answer starts with "Sure, here is the JSON", (b) 8 is read as 3 on faded paper, (c) the cash is given as the total, (d) a tax of 10% is returned although none is printed. (Answer: (a), (c) and (d) are habits. (b) is reading.)

**5. Harder.** Add a version that also trains the projector. In `peft`, `modules_to_save` trains a whole layer instead of adding LoRA. Work out first how many numbers that adds: the projector is one matrix of $12{,}288 \times 960$. Is the comparison with the other versions still fair? (Answer to the count: 11,796,480, which is seven times the language version.)

## Check yourself

<details>
<summary>Why are the image placeholders masked in the loss?</summary>

They only mark where the picture vectors go. Predicting them teaches nothing, and because they are easy and numerous, they make the loss look small.
</details>

<details>
<summary>You passed <code>target_modules=["q_proj", "v_proj"]</code> to tune the language model. What else may be training?</summary>

The vision encoder, if its layers use the same names. Count the trainable numbers for each part, or use a pattern with the full path.
</details>

<details>
<summary>The tuned model scores much better. With the wrong pictures it scores almost the same. What happened?</summary>

It answers from habit and not from the picture. Look for repeated receipts between training and test, and for fields that are nearly always the same.
</details>

<details>
<summary>Why compare vision at rank 22 with language at rank 8?</summary>

At the same rank the language side gets 2.8 times more new numbers. Rank 22 makes the counts almost equal, so the comparison is about the part and not about the size.
</details>

<details>
<summary>Can we promise that no shop is in both training and test?</summary>

No. CORD has no shop names. Removing shared item names lowers the overlap but cannot rule it out.
</details>

## Summary

- Sort the mistakes first. Training can fix habits. It cannot bring back pixels.
- Score only the answer. Mask the prompt, the markers and the image placeholders, and print one example to check.
- Names such as `q_proj` exist in both parts of the model. Use a full pattern and count what is trained.
- Compare versions with the same data, the same steps and a similar number of new parameters.
- Split by shop. If the data does not tell you the shop, reduce the overlap and say that you could not remove it.
- Ask the model about the wrong pictures. If the score stays high, it is not reading.

**Next: [7.42 Final Project: Ship One Product](42-final-project.md).** You take one product from the brief to the release gate. Then something breaks, and you defend what you decided.

## Further reading

- Hu et al., [*LoRA: Low-Rank Adaptation of Large Language Models*](https://arxiv.org/abs/2106.09685) (2021). The method.
- Laurençon et al., [*Building and better understanding vision-language models*](https://arxiv.org/abs/2408.12637) (2024). What was frozen and trained in each stage of Idefics3.
- The [`peft` guide to LoRA](https://huggingface.co/docs/peft/package_reference/lora). See `target_modules` and `modules_to_save`.
