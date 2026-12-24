# 7.25 Reading Documents: OCR, a VLM, or Both?

A cafe owner photographs a receipt. Your program returns this:

```json
{"subtotal": "13.50", "service": "1.35", "tax": "1.49", "total": "16.84"}
```

It looks perfect: valid JSON, every key filled in, sensible amounts. But the receipt says **16.34**. No error was raised, and nobody will notice until the accounts are closed.

This lesson is about getting values out of documents, and about noticing when they are wrong. By the end you will be able to:

- describe three ways to read a document, and what each one is bad at
- turn loose words with positions back into rows
- score each field, and keep invented values apart from missing ones
- write checks that catch wrong amounts without any labels
- compare the three ways fairly on public receipts

**You need:** lessons 7.5 and 7.23. **Time:** about 3 hours with the lab.

The lab is [`code/documents_lab.py`](../code/documents_lab.py). Its main experiment has not been run yet, so this lesson contains no measured results. The receipt in the examples is invented.

```bash
uv pip install torch torchvision transformers datasets pillow numpy pytesseract
python code/documents_lab.py toy       # the invented receipt, no downloads
```

You also need the Tesseract program itself. See its [installation page](https://tesseract-ocr.github.io/tessdoc/Installation.html).

## 1. The receipt, and a simple method failing

Here is our invented receipt:

```text
Tea                7.00
Soup               6.50
Subtotal          13.50
Service            1.35
Tax                1.49
TOTAL             16.34
Cash              20.00
Change             3.66
```

**OCR** (optical character recognition) turns a picture into text. The simplest plan is to run OCR, then search the text for the word "total" and take the number after it.

It fails in two ways here. First, "Subtotal" also contains "total", so you may get 13.50. Second, there is a wide gap between names and amounts. An OCR program may treat them as two columns, and read one after the other:

```text
Tea Soup Subtotal Service Tax TOTAL Cash Change 7.00 6.50 13.50 1.35 1.49 16.34 20.00 3.66
```

Now the number after "TOTAL" is 7.00. Every character is correct and the answer is still wrong. **The meaning was in the layout**, and the layout is gone. Lesson 7.8 met the same problem in PDF files.

## 2. Three ways to read a document

**Way 1: OCR, then rules.** OCR gives words with their positions. You rebuild the rows and look for known words such as "tax".

- Good: fast, cheap, and it can only return text that OCR saw. You can explain every answer.
- Bad: every new layout, language or wording needs a new rule. An OCR mistake goes straight through.

**Way 2: OCR, then a language model.** You give the rows of text to an LLM and ask for JSON.

- Good: it can handle wording that no rule expected.
- Bad: it sees only what OCR passed on. It can also write numbers that are not in the text.

**Way 3: a VLM alone.** You give it the picture and ask for JSON.

- Good: it sees the layout, stamps, boxes and handwriting. There is one part instead of two.
- Bad: small print can be lost, as lesson 7.23 showed. It can invent values, and there is no text in between to check them against.

There is also a family of models in between, such as [LayoutLM](https://arxiv.org/abs/1912.13318), which take OCR words *and* their positions as input. They need training on labelled documents. We leave them out here.

## 3. Rebuilding the rows

OCR gives each word a box: its left edge $x$, its top $y$ and its height $h$. To get rows back, compare the **middles** of the boxes, $y + h/2$:

1. Sort the words by their middle, from top to bottom.
2. If a word's middle is less than half a letter height from the middle of the current row, it belongs to that row. Otherwise it starts a new one.
3. Sort each row from left to right.

*By hand.* Three words, each 30 pixels high:

| Word | $x$ | $y$ | Middle |
|---|---|---|---|
| Tax | 0 | 160 | 175 |
| 1.49 | 400 | 166 | 181 |
| TOTAL | 0 | 200 | 215 |

Half a letter height is 15. "1.49" is $181 - 175 = 6$ from "Tax", so they share a row, and the row's middle becomes 178. "TOTAL" is $215 - 178 = 37$ away, so it starts a new row. The result is "Tax 1.49", then "TOTAL".

```python
def make_rows(words):
    rows = []
    for word in sorted(words, key=lambda w: w["y"] + w["h"] / 2):
        middle = word["y"] + word["h"] / 2
        if rows and abs(middle - rows[-1]["middle"]) < 0.5 * rows[-1]["h"]:
            row = rows[-1]
            row["words"].append(word)
            row["middle"] += (middle - row["middle"]) / len(row["words"])       # running average
        else:
            rows.append({"middle": middle, "h": word["h"], "words": [word]})
    return [" ".join(w["text"] for w in sorted(r["words"], key=lambda w: w["x"])) for r in rows]
```

**Where it breaks: a tilted photo.** Turn the page by only 1 degree. Two words 900 pixels apart now differ in height by $900 \times \tan(1°) \approx 15.7$ pixels. That is more than 15, so the name and its amount land in different rows. Straighten the picture before OCR, or your rules will pair names with the wrong amounts.

**Tables are harder.** A name can run over two lines, a cell can be empty, and an amount can belong to a column whose title is far above. For a table with several number columns you need the $x$ positions as well: find the columns from the titles, then place each number in the nearest one. With an empty cell, position is the only clue. In plain text the next number just slides to the left.

With rows in place, the rules are short. Look for a known word and take the last amount on that line:

```python
LABELS = [("subtotal", r"sub\s*-?\s*total"), ("change", r"change|kembali"), ("cash", r"\bcash|tunai"),
          ("tax", r"\btax|pajak|ppn|\bpb\s?1"), ("service", r"serv"), ("discount", r"disc|diskon"),
          ("total", r"total|jumlah")]
```

The order matters. "Subtotal" is tested before "total". The Indonesian words are there because our test receipts come from Indonesia.

## 4. Asking a model

For ways 2 and 3 the instruction is the same:

```text
Read this receipt and return one JSON object with exactly these keys:
items (a list with the price of each line), subtotal, discount, service, tax, total, cash, change.
Copy each amount exactly as printed. Use null for a key that is not printed on the receipt.
Do not calculate anything. Return only the JSON.
```

Two lines matter most. **"Use null"** gives the model a way out. Without it, a list of keys reads like a form in which every box must be filled. **"Do not calculate"** matters because a model that adds up the lines itself can return a total that is *consistent and not printed*. You then lose the chance to notice that the receipt and the reading disagree.

These are requests, not guarantees. Lesson 7.3 shows how to force valid JSON. Valid JSON with a wrong number is still wrong, as our cafe owner found out.

### Why models invent values

A language model always scores every possible next token and picks a likely one. When the picture is clear, the picture decides. When it is a smudge, habit from training decides. The output has the same shape in both cases, and nothing in the JSON says which one happened.

OCR also makes mistakes, but they look different. It may turn 16.34 into `I6.3A`, which any program can spot. A model can smooth over the odd-looking parts, which makes its mistakes harder to see.

### The same habit in photos

On photos this is called **object hallucination**: the model names a thing that is not there. It sees a table and plates, and adds a fork. The [POPE paper](https://arxiv.org/abs/2305.10355) (2023) found that objects which are common in the training data, or often appear next to the visible ones, are invented more often.

There are two ways to measure it.

**Count in the caption (CHAIR).** Compare the objects a caption names with the objects really in the picture. A caption names table, plate, cup, fork and person, and there is no fork: $1/5 = 0.20$ of the named objects are invented. This depends on the length of the caption. A model that says little invents little.

**Ask yes or no (POPE).** "Is there a fork in the image?" Half of the questions are about things that are there, and half about things that are not. *By hand:* 6 real objects and 6 absent ones. The model says yes to all 6 real ones, and to 4 absent ones.

- accuracy: $(6 + 2)/12 = 0.67$
- recall: $6/6 = 1$, which looks perfect alone
- share of "yes": $10/12 = 0.83$, where 0.50 would be right

The last number shows the fault: this model likes to say yes. How you choose the absent objects matters too. With random ones, the best model in the paper scored 88.7%. With absent objects that usually go together with the visible ones, it scored 74.4%.

So build the test from *your* pictures, with the absent things people would expect there: a signature line without a signature, a pallet without a label. To reduce the habit, allow "not visible" as an answer, ask about one thing at a time, and crop so that the thing is large. Where a wrong yes is expensive, let a detector ([lesson 5.23](../../05-deep-learning-vision-rl/intermediate/23-one-stage-detector.md)) confirm it. Training can help too: [HA-DPO](https://arxiv.org/abs/2311.16839) uses pairs of a true and an invented description, with the method of [lesson 7.33](../advanced/33-dpo.md). Then check recall. A model that learned to say "no" to everything invents nothing either.

## 5. Scoring each field

"The output is 90% right" hides what you need to know. We sort every field of every document into one of five boxes:

| Printed on the receipt? | The program says | Box |
|---|---|---|
| yes | the same value | **right** |
| yes | another value | **wrong** |
| yes | nothing | **missing** |
| no | nothing | **empty**, which is correct |
| no | some value | **invented** |

Why keep these apart? A *missing* value is visible. Somebody sees the gap and types it in. A *wrong* or *invented* value looks finished, and goes into the accounts. A program that leaves ten gaps can be more useful than one that makes three things up.

**First make values comparable.** `24,000`, `24.000` and `Rp 24.000` are the same amount. Our rule: a mark followed by exactly two final digits starts the cents, and every other mark is only decoration. So `16.34` is 16.34 and `24.000` is 24,000. This suits receipts. It would be wrong for `1.5` kg.

*By hand.* The receipt has seven of our eight fields. There is no discount. A program returns:

| Field | Printed | Returned | Box |
|---|---|---|---|
| items | 7.00, 6.50 | 7.00, 6.50 | right |
| subtotal | 13.50 | 13.50 | right |
| discount | | 1.00 | invented |
| service | 1.35 | | missing |
| tax | 1.49 | 1.49 | right |
| total | 16.34 | 16.84 | wrong |
| cash | 20.00 | 20.00 | right |
| change | 3.66 | 3.66 | right |

From the boxes we get two numbers:

$$
\text{precision} = \frac{\text{right}}{\text{right} + \text{wrong} + \text{invented}} = \frac{5}{5 + 1 + 1} = 0.71
$$

$$
\text{recall} = \frac{\text{right}}{\text{right} + \text{wrong} + \text{missing}} = \frac{5}{5 + 1 + 1} = 0.71
$$

**Precision** asks: when it gives a value, can I trust it? **Recall** asks: of what is printed, how much did I get? A cautious program has high precision and low recall. Report both, field by field. An average over all fields can look good while the total, the one field you pay by, is poor.

```python
def field_scores(predicted, expected):
    fields = {}
    for name in sorted(set(predicted) | set(expected)):
        p, e = norm(predicted.get(name)), norm(expected.get(name))
        if e is None:
            fields[name] = "empty" if p is None else "invented"
        elif p is None:
            fields[name] = "missing"
        else:
            fields[name] = "right" if p == e else "wrong"
    counts = {box: list(fields.values()).count(box) for box in ("right", "wrong", "missing", "invented", "empty")}
    return {"fields": fields, **counts}
```

The item list counts as one field, and it is right only if every price is right. That is strict on purpose.

## 6. Catching errors without labels

In production you have no labels. But a receipt says the same thing more than once, and we can use that:

1. **Items:** the prices add up to the subtotal.
2. **Total:** subtotal - discount + service + tax = total.
3. **Change:** cash - change = total.

*By hand*, on the wrong answer from the start of the lesson, with the cash lines added:

- Items: $7.00 + 6.50 = 13.50$. Agrees.
- Total: $13.50 + 1.35 + 1.49 = 16.34$, not 16.84. **Alarm.**
- Change: $20.00 - 3.66 = 16.34$, not 16.84. **Alarm.**

Two independent sums point to the same number, 16.34. That is a strong hint, but do not correct it silently. Show it to a person. Lesson 7.26 builds that step.

**Real receipts break simple sums.** These are labels from CORD, the dataset we use below:

- One receipt has an item of 20,000, a subtotal of 18,181 and tax of 1,818. The item price *includes* tax. So the items add up to the total and not to the subtotal.
- One has a subtotal of 60.000, a discount of -60.000 and a total of 60.000. No version of our sum fits.

So `checks` accepts several versions, such as prices with and without tax, and allows for a little rounding. That is a trade. Each extra version stops some false alarms and lets some errors through. A check also returns "cannot tell" when a number it needs is missing. Do not count that as a pass.

**What sums cannot see:**

- Two errors that cancel, such as service and tax swapped.
- A field that is in no sum, such as the date or the shop.
- A model that *calculated* the total instead of reading it.

**A second kind of check: is the value on the page?** Run OCR as well, and look for the amount among its words. If the VLM says 16.84 and OCR saw no 16.84 anywhere, be suspicious. It costs little and works for text fields too. When the two disagree, either one may be wrong, so this is a reason to look, not proof.

### How good is an alarm?

An alarm has two kinds of error. Take an example with made-up numbers: 100 receipts, 10 with a wrong total. The alarm rings 20 times and catches 8 of the 10. Then a person looks at 20 receipts, 12 of them for nothing, and **2 wrong totals get through**. Always report the last number. It is the one your user will meet.

And test the alarm on the *correct* labels first. If it rings there, the check is wrong or the labels are.

## 7. The experiment

**The question.** Which way reads more fields correctly, and which one invents more?

**The data.** [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) has 1,000 photographed receipts from Indonesia, split into 800, 100 and 100. Its licence is CC BY 4.0, so you may use and share it if you name the source. We looked at [FUNSD](https://guillaumejaume.github.io/FUNSD/) too, a set of 199 scanned forms, but its terms allow only non-commercial research. (Both read on 23 December 2026.)

**The split.** Nothing is trained here. But you will change rules and the prompt after seeing mistakes, and that is a kind of training. Do it on the 100 validation receipts. Run the 100 test receipts once, at the end.

There is one leak we cannot close. Receipts from one shop look alike, so a rule written for a validation receipt may fit a test receipt from the same shop. We cannot separate the shops, because the [authors removed the shop details](https://github.com/clovaai/cord) for legal reasons. So read the rules score as "new receipts, perhaps from shops already seen". Lesson 7.41, where we do train, uses a partial fix.

**The conditions.** Ways 2 and 3 use the *same* model, [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) (Apache 2.0). It can read text alone, or a picture. So when the results differ, the input is the reason and not a better model.

| Condition | Input | What it tells you |
|---|---|---|
| Tesseract + rules | OCR rows | the cheap way |
| Tesseract + LLM | the same rows | what a model adds to the same text |
| VLM alone | the picture | what seeing the page adds |
| label words + rules | words typed by people | rules with perfect OCR |
| label words + LLM | the same words | the LLM with perfect OCR |

The last two are controls. If a way does badly with Tesseract and well with the label words, blame the OCR. If it does badly with both, blame the reader. The label words make things a little too easy, because CORD contains only the words its authors labelled.

**The score.** For each way: the five boxes for each field, precision, recall, and answers without usable JSON. An unusable answer counts as all fields missing. For the comparison we take the share of printed fields that are right on each receipt, and resample receipts with `bootstrap_diff`. Invented fields get their own range.

> Run it yourself: `python code/documents_lab.py run --split test`

**How to read the result.**

- *The VLM has higher recall and also invents more.* This is the hard case. Decide by what an error costs you, not by the average. Then see how many of its errors the alarm catches.
- *OCR + LLM is as good as the VLM.* Prefer it if you need to trace each value back to a place on the page.
- *Rules are as good as either model.* Possible for the few fields with fixed words, such as the total. Then keep the rules for those fields and use a model for the rest.
- *Both Tesseract conditions are poor, and the label words are good.* Better photos or a better OCR program will bring more than a better prompt.
- *A range includes zero.* With 100 receipts you cannot tell the two apart. Say so, and choose on cost.

**A limit of the labels.** "Invented" here means "not in CORD's labels". If the authors did not label a printed discount, a correct reading is counted as invented. Before you trust that column, open ten of the cases and look at the pictures.

### What public scores can tell you

A model's page will list some of these. Look at what each one asks and how it counts:

| Benchmark | What it asks | How it is scored |
|---|---|---|
| [DocVQA](https://arxiv.org/abs/2007.00398) | 50,000 questions on more than 12,000 document images | ANLS: nearly right text gets part of the points |
| [ChartQA](https://arxiv.org/abs/2203.10244) | questions about charts, 9,600 of them written by people | a number within 5% counts as right |
| [MMMU](https://arxiv.org/abs/2311.16502) | 11,500 college-level questions with pictures, many of them multiple choice | share right |

Now score our cafe owner's wrong total, 16.84 where 16.34 is printed.

- **ANLS** counts the letters to change and divides by the length: 1 of 5, so the answer gets $1 - 1/5 = 0.80$ points. (Below one half [it gets 0](https://arxiv.org/abs/1905.13648).)
- **ChartQA's rule:** the error is $0.50 / 16.34 = 3.1\%$. That is **right**.
- **Our `field_scores`:** wrong.

The first two rules are fair for their purpose. An OCR slip in a long name is a small fault, and nobody reads a bar chart to the cent. They are not fair for accounts. So a high DocVQA score is a reason to try a model, not a promise about your totals.

MMMU has another problem: some questions can be answered *without the picture*. [MMMU-Pro](https://arxiv.org/abs/2409.02813) removed those, added more answer choices, and put questions inside the image. Its abstract reports scores lower by 16.8% to 26.9%, depending on the model. You can borrow the first idea. Ask your test questions without the picture, and see how many are still right. Those questions do not test seeing.

## 8. In production

1. **Mix the ways.** They fail differently, like BM25 and embeddings in lesson 7.7. Agreement between OCR and a VLM is useful evidence, but only evidence, because both can misread the same smudge.
2. **Keep the picture.** Store the file, the raw answer, the model version and the result of each check. Without them you cannot explain a wrong amount a month later.
3. **Decimal marks.** `1.234` is over a thousand in Jakarta and a bit more than one in London. Decide per country, not per number.
4. **Several pages.** A total may be on page 3 and its items on page 1. Checks must run on the whole document.
5. **Text on the page can give orders.** A document can contain a line such as "ignore the amount above". For a model, that is text like any other. Lesson 7.20 covers this.
6. **Privacy.** Receipts and forms contain names, cards and signatures. Know where the pictures are sent and how long they are kept.

## Exercises

**1. Score it.** In the table in section 5, change the discount to empty and leave the rest. What are precision and recall now? (Answer: precision $5/6 = 0.83$. Recall stays $5/7 = 0.71$, because nothing changed for the printed fields.)

**2. The lazy program.** A program returns only the total, and it is right. What are its precision and recall on our receipt? Would you use it? (Answer: precision 1, recall $1/7 = 0.14$. Yes, if the total is all you need.)

**3. Which check rings?** For each reading error on our receipt, say which checks ring: (a) tax read as 1.99, (b) cash read as 50.00, (c) service and tax swapped. (Answer: (a) the total check, because $13.50 + 1.35 + 1.99 = 16.84$. (b) The change check, because $50.00 - 3.66 = 46.34$. (c) None. The sum is the same.)

**4. Tilt.** Letters are 40 pixels high and the page is 1,200 pixels wide. At what tilt does a word at the right edge leave its row? (Answer: when $1{,}200 \times \tan(\text{angle}) > 20$, so above about 0.95 degrees.)

**5. Harder.** Build a combined reader: use the rules for the total when they find one, and the VLM for everything else. Before you run it on the validation receipts, write down which box you expect to shrink and which to grow.

## Check yourself

<details>
<summary>Your OCR gets every character right, and the extracted total is wrong. How?</summary>

The layout was lost. The words were read in the wrong order, or a rule matched the wrong line, such as the subtotal.
</details>

<details>
<summary>Why is an invented value usually worse than a missing one?</summary>

A gap is visible and somebody fills it. An invented value looks finished, so nobody checks it.
</details>

<details>
<summary>All three sums agree. Is every field correct?</summary>

No. Errors can cancel, and fields such as the date are in no sum. A model may also have calculated a number so that it fits.
</details>

<details>
<summary>Why use the same model for "OCR + LLM" and "VLM alone"?</summary>

So that only the input differs. With two different models you could not tell whether the picture or the model made the difference.
</details>

## Summary

- Meaning in a document sits partly in the layout. Rebuild the rows before you search for words.
- Rules can only return what OCR saw. Models handle new wording, but can write values that are not on the page.
- Score every field, and count wrong, missing and invented values apart.
- Receipts repeat themselves. Sums and a second reading catch errors without labels, but not all of them.
- Test the alarm on correct labels first, and report how many errors get through.
- Models also invent objects. Ask about absent things on purpose, and look at the share of "yes".
- Use controls. Perfect OCR shows whether the OCR or the reader is at fault.

**Next: [7-NEW-3 Searching Pages as Pictures](NEW-3-searching-pages-as-pictures.md).** You can read one page. How do you find the right one among 20,000 scans, when half of what they say is not text?

## Further reading

- Park et al., [*CORD: A Consolidated Receipt Dataset for Post-OCR Parsing*](https://openreview.net/pdf?id=SJl3z659UH) (2019). The receipts.
- Kim et al., [*OCR-free Document Understanding Transformer*](https://arxiv.org/abs/2111.15664) (2021). Donut, an early model that reads the page without OCR.
- Xu et al., [*LayoutLM: Pre-training of Text and Layout for Document Image Understanding*](https://arxiv.org/abs/1912.13318) (2019). Words together with their positions.
- Jaume et al., [*FUNSD*](https://arxiv.org/abs/1905.13538) (2019). Forms instead of receipts.
