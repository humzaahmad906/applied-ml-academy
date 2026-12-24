# 7.27 Project 3: Document Reader

A photo of a receipt goes in. Checked JSON comes out, or the receipt goes to a person with a reason attached. That last part is the project.

By the end you will be able to:

- join a vision model, a few sums and a person into one working reader
- write a rule that decides which documents a person must see
- measure how many errors get past that rule

**You need:** [lesson 7.3](../beginner/03-reliable-output.md) on reliable output, [lesson 7.5](../beginner/05-build-the-test-first.md) on ranges, and lessons [7.23](23-inside-a-vlm.md) and [7.25](25-reading-documents.md) on vision models and receipts. **Time:** about a day, some of it waiting for the model.

The code is in [`code/project_reader/`](../code/project_reader/). It has not been run on the receipts yet, so this lesson contains no results.

**Without a GPU.** Start with `python code/project_reader/evaluate.py toy`: no model, no download. For the real run, try a smaller model on the CPU, the one you took apart in lesson 7.23. We have not run it with this code, so we do not know how long it takes:

```bash
python code/project_reader/evaluate.py choose --model HuggingFaceTB/SmolVLM-256M-Instruct
```

`test` then uses the same model, because `choose` saves its name. This model will probably read worse: it is much smaller, and its [page](https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct) names only English, while the receipts are Indonesian (read on 24 December 2026). So expect more receipts to go to a person, and perhaps a failed pass mark. It can also happen that no rule fits, and then there is nothing to test. Each of these is a real result: it tells you what the rules are worth when the reader is weak.

The answers are saved after the last receipt, so you wait only once for each split. If you stop earlier, nothing is saved. No paid account is needed.

## 1. The task

You work for a company that pays back its staff for meals. People send photos of receipts, and today someone types the amounts into a system. The company wants a program to do most of it.

For each photo, the program returns eight fields: `items` (a list of prices), `subtotal`, `discount`, `service`, `tax`, `total`, `cash` and `change`. It also returns a status:

- **accepted**: the values go straight into the system, and nobody looks at them
- **person**: someone checks the values against the photo first

Send everything to a person, and you saved no work. Accept everything, and wrong amounts are paid. So we need two numbers, always shown together:

1. **Sent to a person** = receipts sent / all receipts
2. **Accepted with an error** = accepted receipts that hold an error / accepted receipts

The second number is divided by the *accepted* receipts, not by all of them.

**What counts as an error?** A receipt holds an error if any of its eight fields is wrong, missing or invented, using the boxes from `field_scores` in lesson 7.25. One bad price in a list of ten makes the whole receipt bad.

## 2. The pass mark, fixed now

We write this down before any receipt is read:

| Rule | Limit |
|---|---|
| Sent to a person | at most 50% |
| Accepted with an error | the **top of the 95% range** is at most 10% |

These limits are choices. In your own project, ask the people who pay for the mistakes.

Why the top of the range, and not the score itself? Because the test has only 100 receipts, and we only count errors among the accepted ones. Suppose 50 are accepted.

- **No errors in 50.** The Wilson range from lesson 7.5 has a simple top when there are no errors: $z^2/(n+z^2)$. With $z = 1.96$, $z^2 = 3.84$, so the top is $3.84/53.84 = 7.1\%$. Pass.
- **One error in 50.** The score is 2%, but the range goes from 0.4% to 10.5%. The limit is inside the range, so we cannot tell.

So if the program sends exactly half of the 100 test receipts to a person, it needs a clean sheet to pass. A small test cannot prove a small error rate.

The script gives one of three answers:

- **PASS**: few enough are sent, and the whole range is at or under 10%
- **FAIL**: too many are sent, or the whole range is over 10%
- **CANNOT TELL**: the limit is inside the range, so you need more receipts

## 3. The starting point

**The data** is [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), the same receipts as in lesson 7.25: 1,000 photos from Indonesia, split into 800, 100 and 100, with a CC BY 4.0 licence.

**The first program** is the simplest one that works end to end: ask the model for JSON, and accept everything that can be read. In the script this rule is called `accept if readable`. It is our baseline.

**The parts you already have:**

| Part | From |
|---|---|
| `load_model`, `ask`, `read_json` | `documents_lab.py`, lesson 7.25 |
| `checks`, `field_scores`, `on_page` | `documents_lab.py`, lesson 7.25 |
| `load_base` (loads a model for a tuned adapter), `drop_shared` (section 5) | `vlm_tune_lab.py`. You do not need its lesson (7.44) |
| `wilson` | `testing_lab.py`, lesson 7.5 |

There are only two new files. `reader.py` is the product. `evaluate.py` is the test. Keep them apart: the product must never be able to see a correct answer.

```bash
uv pip install torch torchvision transformers datasets peft pillow numpy pytesseract
python code/project_reader/evaluate.py toy
```

You also need the [Tesseract program](https://tesseract-ocr.github.io/tessdoc/Installation.html). The `toy` part needs no model and no download. It prints the hand examples from step 3 below.

## 4. Build it

### Step 1: read the image

```python
def read_image(processor, model, image):
    return read_json(ask(processor, model, TASK, image)), [w["text"] for w in ocr_words(image)]
```

Two readers look at the same photo. The vision model gives us the fields. Tesseract gives us a plain list of words, which we use later as a second opinion.

The default model is `Qwen/Qwen3-VL-2B-Instruct`, untuned, as in lesson 7.25. If you come back after lesson 7.44 with a tuned model, you can use its adapter instead:

```bash
python code/project_reader/evaluate.py choose --model HuggingFaceTB/SmolVLM-500M-Instruct --adapter path/to/adapter
```

Which is better? Run `choose` for both and compare them on validation, never on the test receipts. The script writes the settings of the last run to `code/project_reader/rule.json`, so finish with the one you want to keep.

### Step 2: check the shape

Lesson 7.3 separates two questions: is the answer in the right *form*, and is it *true*? Form comes first, because it is cheap.

- `read_json` returns `None` if there is no JSON it can read. That receipt goes to a person.
- `shape_errors` lists each field that is not an amount, for example a total of `"see below"`, and an `items` value that is not a list.
- A receipt with no total goes to a person. The total is what the company pays, so an empty one is never fine.

An empty `discount` is different. A receipt need not print every field, so an empty one alone is not a reason for doubt. This leaves a gap: if the model misses a discount that *is* printed, only the sums can notice.

### Step 3: let the receipt check itself

A receipt repeats itself. The items add up to the subtotal. The subtotal, service and tax add up to the total. Cash minus change gives the total. The function `checks` tests these three sums and gives each one of three answers: agrees, does not agree, or cannot tell.

Here is the invented receipt from lesson 7.25, read correctly:

| Tea | Soup | Subtotal | Service | Tax | Total | Cash | Change |
|---|---|---|---|---|---|---|---|
| 7.00 | 6.50 | 13.50 | 1.35 | 1.49 | 16.34 | 20.00 | 3.66 |

**An error the checks catch.** The model reads the total as 16.84.

- Items: $7.00 + 6.50 = 13.50$. Agrees with the subtotal.
- Total: $13.50 + 1.35 + 1.49 = 16.34$, not 16.84. **Does not agree.**
- Change: $20.00 - 3.66 = 16.34$, not 16.84. **Does not agree.**

Two sums fail, so the receipt goes to a person, with both reasons attached.

**An error the checks miss.** The model reads every number correctly, but puts two of them in the wrong place: service 1.49 and tax 1.35.

- Items: $7.00 + 6.50 = 13.50$. Agrees.
- Total: $13.50 + 1.49 + 1.35 = 16.34$. Agrees.
- Change: $20.00 - 3.66 = 16.34$. Agrees.

All three sums agree, and two fields are wrong. The receipt is accepted, and the tax report is wrong by 0.14. Adding does not care about order, so no stricter sum can fix this. Tesseract does not help either: 1.49 and 1.35 are both really on the page.

There are more errors of this kind:

- **Prices that already include tax.** `checks` accepts a total with or without the tax added, since both kinds of receipt exist. Say the subtotal is 20.00, the total is 20.00, and the included tax of 1.82 is read as 7.82. The version without tax gives $20.00 = 20.00$, so the sum agrees and the wrong tax goes through.
- **Small errors on big totals.** The checks allow for rounding: 0.011 plus 0.05% of the total. For a total of 48,000 that is $0.011 + 24 = 24.011$. An error of 20 passes.
- **Fields in no sum.** If you add the shop name or the date, no sum will ever touch them. A wrong shop name passes every check here. CORD cannot even measure this, because its authors removed the shop details, so our eight fields leave it out. Section 7 returns to it.

So "all sums agree" does not mean "correct".

### Step 4: silence is not a pass

Now a receipt where the model returned only a total, 16.84, and left everything else empty. Which sums fail? None. Every check says "cannot tell", because the numbers it needs are missing.

A rule that says "send it if a sum fails" would accept this receipt. The *less* the model reads, the quieter that alarm gets.

The fix is to ask for proof. The rule has a setting called `need`: how many sums must have *agreed* before we accept. With `need` at 1, the receipt above goes to a person, because none of its sums could be confirmed.

A higher `need` is safer and costs more. A receipt paid by card has no cash or change printed, so it can never reach 3, however well it was read.

### Step 5: ask the second reader

The last setting is `page`. When it is on, the total must also be among the words Tesseract found. This catches a total that the model calculated or made up and that is printed nowhere.

But when Tesseract cannot read a crumpled receipt, a correct total goes to a person for nothing. So this is a setting to test, not a fixed part of the rule.

### Step 6: put the rule in one place

```python
def reasons(values, page_words, rule):
    """Why a person should look at this document. An empty list means: accept it."""
```

It returns reasons, not a score, so the person knows where to look.

`package` then builds the final JSON. For the misread total, with `need` at 1, it looks like this (the values are left out here):

```json
{
  "status": "person",
  "reasons": ["the total sum does not agree", "the change sum does not agree"],
  "checks": {"items": true, "total": false, "change": false}
}
```

One thing is missing on purpose: the program never repairs a value. Both failed sums point to 16.34, and it is tempting to write that in. But if the subtotal had been the wrong number, the "repair" could replace a correct total with a wrong one and silence the alarm that saw the problem. Show the hint to the person and let them decide.

## 5. Choose the rule on validation

There are nine rules to compare:

- the baseline, `accept if readable`
- "no failed sum", with `need` at 0, 1, 2 or 3, each with `page` off and on: $4 \times 2 = 8$

```bash
python code/project_reader/evaluate.py choose
```

This reads each validation receipt once and saves the answers to a file. All nine rules are then scored on the same answers. If you change the prompt, delete that file, or you will score the old answers again.

**How the winner is picked** is written in `choose_rule`, before any result exists:

1. Drop every rule that sends more than 50% to a person.
2. Of the rest, take the one with the lowest share of errors among accepted receipts.
3. If two are equal, take the one that sends fewer.

If no rule fits the budget, the script says so and writes nothing. Then the reader needs work, not the rule.

**Look at the labels first.** The script prints how many of the *correct* labels fail a sum. Lesson 7.25 shows real CORD receipts whose sums do not work even when every field is right. Every rule that uses sums sends those receipts to a person, no matter how good the model is.

**Then read the accepted errors one by one.** The script counts which fields they are in. Open the photos and sort them: swapped fields, a missed discount, a wrong item price.

### Keeping the split honest

- **Similar receipts.** Receipts from one shop look alike, and CORD does not say which shop a receipt is from. `drop_shared` removes validation receipts that share an item name with a test receipt. This lowers the overlap but may not remove it.
- **The test photos stay closed.** `choose` loads the test split only to compare item names. The model reads none of it.
- **The best of nine looks too good.** We pick the lowest of nine error rates, and part of that is luck (lesson 7.5 shows how this works). So the validation score of the winner is not the result. The test score is.
- **The test set is not brand new.** Lesson 7.25 scores models on the same 100 test receipts, and so does lesson 7.44. Do not let those results change what you do here. Choose your model by its validation score only.

## 6. Open the test once

When `rule.json` is final, and only then:

> Run it yourself: `python code/project_reader/evaluate.py choose && python code/project_reader/evaluate.py test`

The script reads the 100 test receipts, applies the chosen rule and the baseline, and writes `code/project_reader/test_report.txt`. If that file already exists, it refuses to run.

### The report

Copy the numbers from `test_report.txt` into this table.

| Test receipts | Accept if readable | Chosen rule |
|---|---|---|
| Name and settings of the rule | accept if readable | fill in |
| Model and adapter | fill in | fill in |
| **Sent to a person** (count, share, range) | fill in | fill in |
| **Accepted with an error** (count, share, range) | fill in | fill in |
| Receipts with an error, and how many were caught | fill in | fill in |
| Sent for nothing (no error in them) | fill in | fill in |
| Fields wrong in accepted receipts | fill in | fill in |
| Verdict | not judged | fill in |

### How to read it

Here is an example with **made-up numbers**. Of 100 receipts, 40 are sent to a person. Of the 60 accepted, 3 hold an error.

- Sent: $40/100 = 40\%$, range 31% to 50%.
- Accepted with an error: $3/60 = 5\%$, range 1.7% to 13.7%.

The 5% looks fine, but the range includes 10%, so the verdict is "cannot tell". The errors are *not* 3 out of 100: only accepted receipts count.

What each outcome would mean:

- **PASS.** On receipts like these, the rule keeps its promise. It says nothing about invoices, or about receipts from another country.
- **Too many errors get through.** Look at the fields. If they are swaps, the sums cannot help, and you need a better reader or another kind of check.
- **Too many are sent.** If "sent for nothing" is high, the rule is too nervous. If it is low, the model is weak.
- **The chosen rule is no better than the baseline.** Then the sums did not earn their place on this data. Report it anyway.

If you do not pass, do not adjust the rule and run the test again. Go back to validation, and collect new receipts for the next test.

## 7. Before real people use it

**The person is part of the system.** They need the photo, the values and the reasons on one screen. They make mistakes too, so slip in a few receipts with known errors now and then, and see if they are found.

**Keep checking the accepted ones.** In production you have no labels, so errors that get through are silent. Send a small random sample of the *accepted* receipts to a person as well. That keeps the second number up to date. [Lesson 7.20](20-keeping-it-healthy.md) covers watching a system after launch.

**Protect fields that no sum covers.** For a shop name, compare with a list of known shops and send unknown names to a person. For a date, refuse dates in the future. A wrong name that is on the list still passes, so measure these fields on their own.

## 8. Try it yourself

**1.** The model reads the soup as 7.00 and the tea as 6.50. Do the checks see it? Does our score see it?

<details>
<summary>Answer</summary>

Neither does. The sum is still 13.50, and `field_scores` sorts the prices before it compares them, so the lists are equal. We never asked for item names, so nothing in the output is wrong.
</details>

**2.** No errors are found among 20 accepted receipts. Does this pass?

<details>
<summary>Answer</summary>

No. The top of the range is $3.84/23.84 = 16.1\%$, which is over 10%. The verdict is "cannot tell". On a test of 100 it would fail anyway, because 80 receipts were sent to a person.
</details>

### Ideas to go further

- **Two models.** Read each receipt with two different models, and send it to a person when they disagree on a field. This might catch swaps, which sums never can.
- **Only the total.** Count a receipt as bad only if its total is wrong. Set a new pass mark first.

## Summary

- Report two numbers together: the share sent to a person, and the share of accepted documents that still hold an error. Give both a range.
- Sums catch a misread total. They cannot catch two swapped values that still add up, or a field that is in no sum.
- A check that cannot run is not a pass. Ask for sums that agree, not only for no alarm.
- Choose the rule on validation, open the test once, and accept "cannot tell" as an answer.

**Next: [7.28 From a Vague Request to a Decision](../advanced/28-from-request-to-decision.md).** You can now build, test, price, watch and repair a product that answers from documents, and one that reads them. This is the end of the Intermediate level, and you may stop here. If you go on, Advanced starts with a sentence that no code can answer yet: "Put AI in the inbox."
