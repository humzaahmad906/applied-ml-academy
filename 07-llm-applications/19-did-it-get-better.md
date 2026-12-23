# 7.19 Did It Get Better?

You tuned a model, and its score on your task went up. Can you ship it? Not yet. Three questions are still open. Would a better prompt have done the same for free? What did the model get worse at? And is the model you ship the model you tested?

This lesson answers them with one small function that compares two lists of outputs. Most of the work is in reading its answer, above all before you say "nothing got worse".

By the end you will be able to:

- compare a tuned model with the right rivals, including the base model with a good prompt
- put an honest range on a change, even when nothing seems to have changed
- tell "it did not get worse" apart from "we could not see"
- merge an adapter into a model, and work out by hand why that changes nothing on paper
- quantize in the right order, and test the model that users will really get

**You need:** lesson 7.3 (paired tests), 7.14 (LoRA), 7.15 (quantizing) and 7.18, whose model we test. **Time:** about 2 hours, plus GPU time.

The code is in [`code/compare_models_lab.py`](code/compare_models_lab.py). The experiment has not been run yet, so this lesson reports no scores for real models. The hand examples use made-up counts, and need no GPU:

```bash
cd code
pip install torch transformers peft datasets numpy
python compare_models_lab.py maths
```

## 1. The problem

Here is a report with invented numbers:

> We tuned the model on 1,200 puzzles. The score went from 55% to 64%. We also checked reading comprehension: it went from 71% to 67.5%, which is not significant. Ready to ship.

It has four holes:

1. **55% with which prompt?** The tuned model learned from 1,200 puzzles. The base model may have had one line of instructions.
2. **"Not significant" is not "no loss".** It can also mean that the test was too small to see one.
3. **One other skill was checked.** Users will ask for more than that.
4. **What was tested?** If the shipped model will be merged and quantized, these scores belong to a different model.

## 2. One function to compare two models

Both models answer the same examples, in the same order. There are four cases:

| | New model right | New model wrong |
|---|---|---|
| **Old model right** | no change | **broke**: $b$ |
| **Old model wrong** | **fixed**: $c$ | no change |

Only $b$ and $c$ tell us anything about the change. Lesson 7.3 used them for McNemar's test, which asks whether a split like this could be luck. Now we also want a *range* for the change.

### The range, step by step

Give each example a number $d_i$: $+1$ if it was fixed, $-1$ if it broke, 0 if nothing changed. With $n$ examples, the average is the change in the pass rate:

$$
\bar{d} = \frac{c - b}{n}
$$

The variance of a list is the average of the squares minus the square of the average. The squares are 1 for every fixed or broken example and 0 for the rest, so

$$
\text{var} = \frac{b + c}{n} - \left(\frac{c - b}{n}\right)^2
$$

The standard error of an average is $\sqrt{\text{var} / n}$. Put the $n$ inside, and the 95% range is

$$
\frac{c - b}{n} \;\pm\; 1.96 \times \frac{1}{n}\sqrt{\,b + c - \frac{(c - b)^2}{n}\,}
$$

### Where this goes wrong

Suppose nothing changed: $b = c = 0$. The formula gives a range from 0 to 0. It claims to be *completely sure* that there is no change at all. The bootstrap from lesson 7.4 has the same fault here, because it draws again and again from a list of zeros. And "nothing changed" is exactly the case we care about when we look for lost skills.

Agresti and Min (2005) give a simple repair. Add half an example to each of the four cells first. Then $b$ and $c$ each grow by 0.5, and $n$ grows by 2. The R package [PropCIs](https://cran.r-project.org/web/packages/PropCIs/PropCIs.pdf) documents it.

With $n = 500$ and nothing changed, $b$ and $c$ become 0.5 and $n$ becomes 502. The range is

$$
0 \pm 1.96 \times \frac{\sqrt{0.5 + 0.5}}{502} = 0 \pm 0.4\%
$$

### Two examples by hand

These counts are made up. Both tests have 200 examples.

**The model's own task.** It fixed 30 and broke 12. The change is $18/200 = +9$ points. For the range, use $b = 12.5$, $c = 30.5$ and $n = 202$:

$$
\frac{18}{202} \pm 1.96 \times \frac{1}{202} \sqrt{43 - \frac{18^2}{202}} = 0.089 \pm 1.96 \times \frac{6.434}{202} = 0.089 \pm 0.062
$$

So the range is +2.7 to +15.2 points, all of it above zero. The model got better, though by how much is not clear.

**Another skill.** It fixed 4 and broke 11. The change is $-7/200 = -3.5$ points. With $b = 11.5$ and $c = 4.5$:

$$
\frac{-7}{202} \pm 1.96 \times \frac{1}{202} \sqrt{16 - \frac{7^2}{202}} = -0.035 \pm 0.039
$$

The range is -7.3 to +0.4 points, and McNemar gives $p = 0.12$. "Not significant", says the report in section 1. But look at the left end. **The data fits a loss of seven points just as well as it fits no loss.**

### "Not worse" needs a line in the sand

To say that a skill was *kept*, decide first how much loss you could live with. Call it the **margin**. Then ask where the range lies:

| The whole range is | Say |
|---|---|
| above zero | better |
| below zero | worse |
| above minus the margin, and it includes zero | no loss bigger than the margin |
| none of these | cannot tell |

With a margin of 3 points, our second example is "cannot tell", because -7.3 is far below -3.

Choose the margin before you see any result.

### The code

```python
def compare_models(old_outputs, new_outputs, check, margin=0.03):
    old, new = (np.array([float(check(i, o)) for i, o in enumerate(outputs)])
                for outputs in (old_outputs, new_outputs))
    n, fixed, broke = len(old), int(np.sum(new > old)), int(np.sum(new < old))
    if set(np.concatenate([old, new])) <= {0.0, 1.0}:
        low, high = paired_range(broke, fixed, n)      # the formula above
    else:
        _, low, high = bootstrap_diff(old, new)        # scores between 0 and 1
    ...                                                # the verdict, as in the table
```

`check(i, output)` scores one output for example `i`. It can return right or wrong, or a number between 0 and 1. The function returns the two scores, the change with its range, the two counts, the McNemar p-value and the verdict.

Look at `fixed` and `broke` too. A model that fixed 60 and broke 60 has the same score as before, and it is a very different model.

## 3. The rival you must not forget

"Better than the base model" is the easy comparison. The fair one is **the base model with a good prompt**, because that is what you would use if you had not tuned at all. A tuned model has to be trained, stored, served, and trained again when the base model is replaced.

So there are three systems, and each pair answers its own question:

| Compare | It tells you |
|---|---|
| Base, and base with a good prompt | What prompting alone can do |
| Base, and tuned | What training did in total |
| **Base with a good prompt, and tuned** | **Whether the training was worth it** |

Give the prompt a real chance. A week on training against two minutes on the prompt measures your effort, not the methods. In the lab, the base model gets three different prompts: one that repeats the rules, one with two solved examples, and one that asks the model to try several combinations. The best one is picked on 100 *training* puzzles. Picking it on the test set would be the trap from lesson 7.3.

The solved examples in a prompt must not come from the test set. Each of ours has at least one number above 20, and every test puzzle uses only 1 to 20.

## 4. Looking for lost skills

### Why a skill can get worse

Training changes weights that the model uses for everything. The loss, or the reward, looks only at your task. If a change helps your task and hurts reading, nothing pushes back. Losing old skills while learning new ones is called **catastrophic forgetting**.

It comes in two forms:

- **The habit changed.** The model still knows the answer, but gives it in the wrong form. A model trained to write `<answer>` tags may put them everywhere.
- **The knowledge is gone.** The form is fine and the answer is wrong.

So count *unreadable* answers apart from *wrong* ones. If the loss is all in the first group, a clearer prompt might bring the skill back.

### Which skills to test

You cannot test everything. Choose:

1. **What your users do besides the main task.** This comes before any public test.
2. **Something far from the task**, to catch general damage.
3. **Something with an exact check**, so that no judge adds noise.

Then ask whether the test can show a loss at all. If the base model scores no better than guessing, there is nothing to lose, and "no change" means nothing. Print the score of guessing next to every result. For yes-or-no questions, that is the score you get by always giving the more common answer.

Public tests have a known problem: the base model may have seen them during its own training. So do not quote the scores as a measure of skill. The *change* is safer, because both models come from the same base.

### How many examples?

If few answers change, and about as many up as down, the half-width of the range is roughly $1.96 \sqrt{q/n}$, where $q$ is the share of answers that changed. Suppose $q$ is 10%:

| Examples $n$ | Range |
|---|---|
| 100 | ± 6.2 points |
| 200 | ± 4.4 points |
| 500 | ± 2.8 points |
| 2,000 | ± 1.4 points |

With 500 you can just about support a margin of 3, so the lab uses 500 per skill. To halve the range, you need four times the examples.

The more skills you test, the more likely it is that one looks worse by luck. Decide on the list in advance, and report all of it.

## 5. Merging the adapter

A LoRA adapter (lesson 7.14) is a pair of small matrices next to a big one. To serve one single model, we can add them into the big matrix and throw the adapter away. This is **merging**:

$$
W' = W + s\, B A \qquad s = \frac{\alpha}{r}
$$

On paper nothing changes, because $(W + s\,BA)\,x = Wx + s\,B(Ax)$. Check it with small numbers:

$$
W = \begin{pmatrix} 1 & 2 \\ 0 & 1 \end{pmatrix}
\quad B = \begin{pmatrix} 1 \\ 2 \end{pmatrix}
\quad A = \begin{pmatrix} 0.5 & -1 \end{pmatrix}
\quad s = 2
\quad x = \begin{pmatrix} 1 \\ 1 \end{pmatrix}
$$

**Kept apart.** $Wx = (3, 1)$. Then $Ax = 0.5 - 1 = -0.5$, and $s\,B(Ax) = 2 \times (-0.5, -1) = (-1, -2)$. The sum is $(2, -1)$.

**Merged.** $s\,BA = 2 \times \begin{pmatrix} 0.5 & -1 \\ 1 & -2 \end{pmatrix} = \begin{pmatrix} 1 & -2 \\ 2 & -4 \end{pmatrix}$, so $W' = \begin{pmatrix} 2 & 0 \\ 2 & -3 \end{pmatrix}$ and $W'x = (2, -1)$. The same.

A computer rounds after every step, and the two ways take different steps. So the results can differ in the last digits. When two tokens are almost equally likely, that can be enough to pick the other one, and the rest of the answer may then go another way. Expect tiny gaps in the numbers and perhaps a few changed answers. A big gap points to a mistake, such as the wrong base model.

With the PEFT library it is one line:

```python
model = PeftModel.from_pretrained(base, adapter_path)
model = model.merge_and_unload(safe_merge=True)    # use the return value
```

`safe_merge=True` checks for broken values (NaN) in the result ([PEFT documentation](https://huggingface.co/docs/peft/package_reference/tuners), checked on 23 December 2026).

**Should you merge at all?** Merge if you serve one model, or if you want to quantize the result. Keep the adapter apart if many adapters share one base model, or if you want to be able to switch it off.

## 6. Quantizing after merging

**Quantizing** stores each weight with fewer bits by rounding it to a coarse grid (lesson 7.15). Order matters here, and one weight is enough to see why.

Say the grid has steps of 0.1. The base weight is 0.42, and the adapter wants to add 0.04. The exact result is 0.46.

- **Merge, then round.** $0.42 + 0.04 = 0.46$, which rounds to **0.5**. The error is 0.04.
- **Round, merge, round again.** 0.42 becomes 0.4. Adding 0.04 gives 0.44, and that rounds back to **0.4**. The error is 0.06, and the update is gone.

In the second way, an update smaller than half a step can vanish completely. It does not always happen. With a base weight of 0.46 and an update of 0.02, both ways end at 0.5.

The second way is what happens when you merge into a model that is already quantized. The [PEFT documentation](https://huggingface.co/docs/peft/developer_guides/quantization) says so (checked on 23 December 2026): the base weight is turned back into normal numbers, the adapter is added, and the result is quantized again. So the usual advice is to load the base model in full precision, merge, and then quantize once.

There is a twist for QLoRA. There the adapter was trained next to a *quantized* base. In our example it learned to add 0.04 to 0.4, not to 0.42. Merging it into the full-precision model gives a model that was never trained in that form. Test it, and do not trust the recipe.

### What the lab does

Support for real 4-bit models differs by machine and version. [`bitsandbytes`](https://github.com/bitsandbytes-foundation/bitsandbytes), for example, lists Apple chips only with macOS 14 or later (checked on 23 December 2026). To run anywhere, the lab only *imitates* quantizing. It cuts the weights into blocks of 32, rounds each block to a few even steps, and stores the result as normal numbers:

```python
def fake_quantize(w, bits, block=32):
    top = 2 ** (bits - 1) - 1                          # 7 steps each side of zero for 4 bits
    flat = w.reshape(-1)
    blocks = F.pad(flat, (0, -len(flat) % block)).reshape(-1, block)
    step = blocks.abs().amax(dim=1, keepdim=True).clamp(min=1e-12) / top
    return ((blocks / step).round() * step).reshape(-1)[:len(flat)].reshape(w.shape)
```

The rounding error is real. The memory saving is not. Real methods such as NF4 place their steps differently, so the scores will differ as well. Before you ship, repeat the test with the exact files and the exact software that will serve them.

## 7. The experiment

**The model.** The `careful` adapter from lesson 7.18, seed 0. We fixed that choice in advance. Taking the best of three seeds would be picking a winner on the test set.

**Its own task.** The 300 test puzzles from lesson 7.18, which share no set of numbers with the training puzzles.

**Two skills it was not trained on**, with 500 examples each:

- **Reading:** yes-or-no questions about a passage, from [BoolQ](https://huggingface.co/datasets/google/boolq) (licence CC BY-SA 3.0). What makes two examples nearly the same? The passage. We keep one question for each.
- **School science:** questions with several options, from [ARC-Easy](https://huggingface.co/datasets/allenai/ai2_arc) (licence CC BY-SA 4.0).

**Six systems.** Base, base with the best prompt, tuned, merged, and merged with imitated 8-bit and 4-bit weights. All of them always take the likeliest token.

**The margin** is 3 points, for every comparison. For your product, it depends on what a lost answer costs.

> Run it yourself (after the runs of lesson 7.18): `cd 07-llm-applications/code && python compare_models_lab.py prompts && for s in base base-prompt tuned merged q8 q4; do python compare_models_lab.py run $s; done && python compare_models_lab.py parity && python compare_models_lab.py report`

The report has four blocks.

**Block 1, its own task.** Look at "base-prompt to tuned" first.

- *Better:* the training gave something that our best prompt did not.
- *Cannot tell, or no loss:* you have no evidence that the training was worth it. Ship the prompt.
- *Worse:* the prompt wins.

**Block 2, the other skills.** This is where the lesson either finds a lost skill or does not.

- *A skill is worse:* say which one, and by how much, with the range. Then look at the unreadable answers. If they explain the loss, the habit changed. If not, read the broken examples. Whether to ship depends on who needs that skill.
- *No loss above the margin:* write it in exactly those words. A sentence like "on 500 reading questions, any loss is smaller than 3 points" is a claim that you can defend. "The model kept all its skills" is not.
- *Cannot tell:* do not round it up to "fine". Get more examples.
- *The base model is close to guessing:* the test shows nothing either way. Replace it.

**Block 3, shipping step by step.** On paper, tuned and merged are the same model. If many answers change, look at `parity`, which prints the largest gap in the raw scores of the two models. If that gap is large, suspect the merge. Then come 8-bit and 4-bit, each against the merged model.

**Block 4, start against finish.** Three steps can each lose 2 points, and each can pass with "no loss above 3". Together that is 6. So the last block compares the quantized model directly with the place where we started: the base model with a good prompt for the puzzles, and the plain base model for the other skills. **If you read only one block, read this one.** It is the only one about the model that users get.

## 8. Where this breaks

**1. The test set wears out.** Each time you change something and test again, you learn a bit about these examples. After many rounds you have tuned on them. Keep a final set for the end (lesson 7.3).

**2. Averages hide groups.** A model can keep its average and lose all its skill on long passages, or in one language. If a group matters to you, give it its own row, with enough examples for a range.

**3. The skills you did not think of.** Ship to a small share of users first, and keep the old model ready.

**4. Different settings.** Another system prompt, temperature or length limit makes the comparison worthless. Change one thing at a time.

## Exercises

**1. By hand.** On 400 examples, a tuned model fixed 9 and broke 25. Work out the change and its range. What is the verdict with a margin of 3 points? (Answer: the change is $-16/400 = -4.0$ points. With $b = 25.5$, $c = 9.5$ and $n = 402$, the range is $-0.040 \pm 0.029$, so -6.8 to -1.1. All of it is below zero, so it is worse.)

**2. Kept or not?** On 1,000 examples, a model fixed 10 and broke 12. What can you say with a margin of 3 points, and with a margin of 1 point? (Answer: the change is -0.2 points, and the range is -1.1 to +0.7. With 3 points: no loss above the margin. With 1 point: cannot tell, because -1.1 is below -1.)

**3. Merge by hand.** Use the matrices from section 5 with $s = 1$ and $x = (2, 1)$. Do it both ways. (Answer: $Wx = (4, 1)$ and $Ax = 0$, so the adapter adds nothing and the result is $(4, 1)$. Merged: $W' = \begin{pmatrix} 1.5 & 1 \\ 1 & -1 \end{pmatrix}$, and $W'x = (4, 1)$.)

**4. A vanishing update.** The grid has steps of 0.1 and the base weight is 0.27. For which positive updates does "round, merge, round again" leave the weight at 0.3? (Answer: 0.27 becomes 0.3. Adding less than 0.05 rounds back to 0.3, so every update below 0.05 is lost.)

**5. Harder.** Choose a skill that your own users need, and write 200 examples with an exact check. Before you run anything, write down your margin, and use section 4 to say whether 200 examples can support it. (No fixed answer. If 10% of the answers change, 200 examples give about ± 4.4 points, so a margin of 3 is too tight.)

## Check yourself

<details>
<summary>The tuned model beats the base model clearly. What is still missing?</summary>

A comparison with the base model and a good prompt. Without it you do not know whether the training was needed.
</details>

<details>
<summary>The change on a skill is "not significant". Did the model keep the skill?</summary>

Not necessarily. Look at the low end of the range. If it is below the loss you could accept, you cannot tell.
</details>

<details>
<summary>Not one answer changed on 500 examples. Why is the range not zero?</summary>

You saw only 500 examples. A change that affects very few cases could easily be missed.
</details>

<details>
<summary>Why merge before quantizing, and not after?</summary>

Merging into quantized weights rounds twice, and a small update can disappear in the second rounding. Merging in full precision rounds once.
</details>

<details>
<summary>Every step from tuning to 4-bit passed its test. Why test again from start to finish?</summary>

Small losses add up. Each step can stay inside the margin while the total does not.
</details>

## Summary

- Compare a tuned model with the base model *and a good prompt*. That is the choice you really have.
- Count what was fixed and what broke, and put a range on the change. The usual formulas claim certainty when nothing changed. Adding half an example to each cell repairs that.
- "Not significant" does not mean "not worse". Choose a margin first, and claim only "no loss bigger than the margin".
- Merge in full precision, then quantize once. Then test the exact model that you ship against the place where you started.

**Next: [7.19b Run your tuned model yourself](19b-run-it-yourself.md)**, then [7.20 Project 2: a small model against a big prompt](20-project-small-model.md). In the project you use `compare_models` to decide whether a small tuned model can replace a large one with a long prompt, on quality, time and cost.

## Further reading

- Agresti and Min, *Simple improved confidence intervals for comparing matched proportions*, Statistics in Medicine 24(5), 2005. Where the half-example repair comes from.
- [PEFT documentation: merging](https://huggingface.co/docs/peft/package_reference/tuners) and [PEFT with quantized models](https://huggingface.co/docs/peft/developer_guides/quantization).
- [Transformers documentation: choosing a quantization method](https://huggingface.co/docs/transformers/main/en/quantization/selecting). Which methods run on which hardware.
