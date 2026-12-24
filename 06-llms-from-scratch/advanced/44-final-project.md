# 6.44 Final Project: The Best Model for a Fixed Budget

Project 1 trained a 5.8 million parameter model on 16 million tokens, because those were round numbers that fit on a laptop. Nobody asked whether that was a good use of the compute. Lesson 6.21 says it probably was not: at that budget, a smaller model trained on more tokens should do better.

In this project you take the exact compute of one project 1 run and spend it properly. You choose the size with an IsoFLOP search, build it with the changes that earned their place in project 2, then make it cheaper to serve with quantisation and speculative decoding. At each step a pass mark, fixed in advance, says whether it worked. You finish with a model card and a cost sheet that anyone can redo by hand. Before the first run you write a plan and defend it. In the middle, one run goes wrong on purpose, and you find out why.

**You need:** projects [1](../beginner/13-project-story-model.md) and [2](../intermediate/19-project-modern-model.md), and lessons [6.20](../intermediate/20-evaluating-base-models.md), [6.21](../intermediate/21-scaling-laws.md), [6.29](../intermediate/29-quantised-inference.md), [6.31](../intermediate/31-speculative-decoding.md), [6.33](33-from-goal-to-run-plan.md) and [6.40](40-when-a-long-run-goes-wrong.md). **Time:** four to five days.

**Starting at this level?** Run Project 1 first: the script loads its tokenizer, validation tokens and models. Without Project 2, leave `modern` as it is, and say so in the card: it has the changes of rung E, but not its wider feed-forward.

The code is in [`code/final_project/final_project.py`](../code/final_project/final_project.py), a blank [`model_card.md`](../code/final_project/model_card.md), and [`incident.py`](../code/final_project/incident.py) and [`watch.py`](../code/final_project/watch.py) for section 12. **Nothing has been run on the project yet** (the incident commands only on lesson 6.40's tiny model), so this lesson shows no scores.

## 1. The brief

**The budget.** One project 1 run cost, by the 6ND rule of [lesson 6.9](../beginner/09-flops-and-memory.md),

$$
C = 6 \times 5{,}767{,}168 \times 16{,}384{,}000 = 5.67 \times 10^{14} \text{ FLOPs}
$$

Each final model gets exactly this, so "beats project 1" means something.

**The parts.** The script imports from the labs of this course:

| Function | From | Job here |
|---|---|---|
| `isoflop_minimum` | [6.21](../intermediate/21-scaling-laws.md) | the bottom of a loss-against-size bowl |
| `quantize_model` | [6.29](../intermediate/29-quantised-inference.md) | weight-only int8 and int4 copies |
| `speculative_generate` | [6.31](../intermediate/31-speculative-decoding.md) | a draft proposes, the target checks |
| `bits_per_byte`, `ngram_overlap` | [6.20](../intermediate/20-evaluating-base-models.md) | the score, and the overlap check |
| `train`, `generate`, `TinyLM` and the rest | 6.8 to 6.12, project 1 | as before |
| `logged_train`, `make_fault`, `replay`, `robust_alarm` | [6.40](40-when-a-long-run-goes-wrong.md) | the incident |

The tokenizer and the validation tokens are those of project 1.

**On a laptop.** With `STEPS = 500` in project 1 (its **No GPU?** route, the small route here), $C$ is a quarter as large, $1.42 \times 10^{14}$, and the search uses $C/8$ and $C/2$ so that no search run is shorter than about 70 steps (see the steps table in section 5). `SEARCH_SHARES` does this for you.

## 2. Fix the pass marks first

Commit these first.

| | Pass mark | Why it is strict enough |
|---|---|---|
| 1 | every final seed has lower bits per byte than every project 1 seed | by luck only 1 time in 20, as shown in project 2 |
| 2 | the int8 copy (group 64) is at most 1% above the full model in bits per byte | a cheaper model that is clearly worse is not a free gain |
| 3 | greedy speculative output equals the target's greedy output, token for token, on every prompt | speculative decoding must not change what is generated |

Four more parts are required without a pass mark: the overlap check, a blind reading, the model card and the cost sheet. A project that fails a mark and says why is finished.

The 1% in mark 2 is our choice. For a model that runs on a phone you might accept more loss for a smaller file. Change it now, if you like, and write one sentence on why.

## 3. Write the plan and defend it

Before the first run, copy the form of [lesson 6.33](33-from-goal-to-run-plan.md) and fill it in for this project:

```bash
mkdir -p code/final_project/results
cp code/run_plan_form.md code/final_project/results/run_plan.md
```

The goal is the brief of section 1, the pass marks those of section 2. Hold equal the tokenizer, validation tokens, learning rate and compute per final run. The size has three options, each with its "wins when": the search, the 20-tokens rule ($N = 2.17$ million, section 5) and project 1's size. Among the risks, name the incident of section 12 and its first sign.

The checker reads budget rows written like `1.0 C1` and a row named Total. By hand, at width 128:

| Part | Compute |
|---|---|
| Size search | 0.9375 C1 |
| Draft | 0.0625 C1 |
| Final runs, three seeds | 3.0 C1 |
| Incident, calm and planted | 0.12 C1 |
| Total | 4.12 C1 |

The incident is two runs of 400 steps, $2 \times 6 \times 1{,}703{,}936 \times 8{,}192 \times 400 = 6.7 \times 10^{13}$ FLOPs, replays not counted. On the small route C1 is $1.42 \times 10^{14}$ (say so in the goal), the search is 1.875 and the incident 0.47. There is no reserve: say in the risks what a failed final run costs.

> Run it yourself: `python code/run_plan_lab.py form code/final_project/results/run_plan.md`

Then answer five objections in two or three sentences each, before the first run, and again at the end with a number from your own runs. Keep both.

1. **"Skip the search; use 20 tokens per parameter."** The search costs 0.94 C1. What must it show to be worth that?
2. **"One seed at the full budget is enough."**
3. **"Quantise to int4, not int8."** Section 7 gives both sizes.
4. **"Your search runs are too short to trust."** The shortest is 137 steps, with 13 of warm-up (68 and 6 on the small route).
5. **"The overlap check makes the scores meaningless."** Does overlap change the order of the models, or only their level?

## 4. Step 1: more tokens

```bash
python code/final_project/final_project.py data ~/data/TinyStories
```

A smaller model at the same budget reads more tokens: $D = C / (6N)$. For the smallest size in our grid, width 128 with $N = 1{,}703{,}936$,

$$
D = \frac{5.67 \times 10^{14}}{6 \times 1{,}703{,}936} = 55.5 \text{ million tokens}
$$

That is over three times what project 1 encoded. This step encodes that much with the **same tokenizer**, then 500,000 more as a new held-out part. Validation is not touched.

## 5. Step 2: choose the size

```bash
python code/final_project/final_project.py search
```

The grid is three widths, all with 6 layers, heads of 32, 2 key-value heads and the other changes you kept in project 2. Set those in the `modern` function first, to match your project 2 report.

| Width | Parameters | N for 6ND | Steps at C/16 | Steps at C/4 | Steps at C |
|---|---|---|---|---|---|
| 128 | 1,705,600 | 1,703,936 | 423 | 1,692 | 6,769 |
| 192 | 3,148,224 | 3,145,728 | 229 | 917 | 3,667 |
| 256 | 5,278,976 | 5,275,648 | 137 | 547 | 2,186 |

On the small route, with $C/8$ and $C/2$:

| Width | Steps at C/8 | Steps at C/2 | Steps at C |
|---|---|---|---|
| 128 | 212 | 846 | 1,692 |
| 192 | 115 | 458 | 917 |
| 256 | 68 | 273 | 547 |

Each step is 8,192 tokens. Check one row: at C/4 and width 192, $D = 1.417 \times 10^{14} / (6 \times 3{,}145{,}728) = 7.51$ million tokens, and $7.51 \times 10^6 / 8{,}192 = 917$ steps.

For each of two small budgets, C/16 and C/4, the script trains all three sizes with one seed and scores each on the **held-out training tokens**. It never uses validation to choose, because the size is a choice, and choices made on the test make the test too kind.

Each run's cosine schedule ends at its own last step. A run cut from a longer schedule would be scored before its learning rate came down.

### From two bowls to one size

`isoflop_minimum` fits a parabola in $\log N$ through the three losses of one budget and returns the $N$ at its bottom. That gives $N_1$ at budget $C_1$ and $N_2$ at $C_2$. Lesson 6.21 showed that the best size grows as a power of compute, $N_{opt} \propto C^a$. Two points fix the exponent:

$$
a = \frac{\ln(N_2 / N_1)}{\ln(C_2 / C_1)}, \qquad N(C) = N_2 \left(\frac{C}{C_2}\right)^a
$$

**An example, with made-up minima.** Say the bottom is at $N_1 = 1.0$ million at C/16 and $N_2 = 1.8$ million at C/4. Then $C_2 / C_1 = 4$, and

$$
a = \frac{\ln 1.8}{\ln 4} = \frac{0.588}{1.386} = 0.424, \qquad N(C) = 1.8 \times 10^6 \times 4^{0.424} = 3.24 \text{ million}
$$

The nearest size in the grid, in ratio, is width 192 with 3.15 million. The script picks it.

Two reference points, so you know what to expect. The rule of thumb of 20 tokens per parameter gives $C = 6N \cdot 20N$, so $N = \sqrt{C / 120} = 2.17$ million. With the roughly 50 tokens per parameter that lesson 6.21 found from Chinchilla's published fit at $10^{21}$ FLOPs, $N = \sqrt{C/300} = 1.37$ million. Both are well below project 1's 5.8 million. Your search may disagree with both. Our models are tiny, and the published fits come from much larger ones.

**How to read the outcomes:**

- **Both bowls have their bottom inside the grid and $0 < a < 1$.** Use the prediction.
- **A bottom is at or beyond an edge of the grid.** The parabola is guessing outside the points it saw. The script prints `NOT INSIDE THE GRID` and falls back to width 256. Better: add a width on that side, 96 or 320, and run the search again.
- **$a$ is negative or above 1.** The two bowls disagree too much to fit. Usually the losses at C/16 are too noisy, because those runs are very short. The script falls back. Say so in the model card.
- **The bowl is flat.** The three losses are within the seed spread you saw in project 1. Then the size barely matters at this budget, and the smaller model is the better choice, because it is cheaper to serve.

The search costs $3 \times (1/16 + 1/4) \times C = 0.9375\,C$, or $3 \times (1/8 + 1/2) \times C = 1.875\,C$ on the small route. That goes in the cost sheet.

## 6. Step 3: train and pass mark 1

```bash
python code/final_project/final_project.py train --seed 0
python code/final_project/final_project.py train --seed 1
python code/final_project/final_project.py train --seed 2
python code/final_project/final_project.py score
```

`score` loads the three project 1 models and the three final models and computes **bits per byte** for each, on the project 1 validation tokens. With one tokenizer for both, bits per byte puts the models in the same order as loss per token. We use it anyway because it is the number the model card needs: [lesson 6.20](../intermediate/20-evaluating-base-models.md) showed that it stays fair when someone compares your model with one that has a different tokenizer.

The byte count passed to `bits_per_byte` is the UTF-8 length of every predicted token, from the vocabulary table. If your version of the function also scores the first token, add its bytes. It is one token in a million, and the same for both models, so the order cannot change.

**How to read the outcomes:**

- **PASS.** The search and the changes together beat project 1 at equal compute. The model card can say so, with the spread.
- **The means are lower, but the seeds overlap.** Not shown. Look at which part to blame: compare the final model with project 2's rung E at the same width, if you have it. If E alone beats project 1 and the final does not, the size choice hurt.
- **Worse.** Check the search first: a fallback, or a size at the grid's edge. Then the learning rate: everything here used project 1's rate, and a smaller model may want a different one.

## 7. Step 4: quantise and pass mark 2

```bash
python code/final_project/final_project.py quantise
```

It makes three weight-only copies of the seed 0 model with `quantize_model`: int8 with groups of 64, and int4 with groups of 64 and 128. For each it prints bits per byte, the change against the full model, and the largest difference in any logit on a fixed batch of 8 validation windows.

**The size, by hand.** Each group of weights stores one scale. With an fp16 scale, a group of 64 int8 weights takes $64 + 2 = 66$ bytes, so $1 + 2/64 = 1.03125$ bytes per weight. For the width 256 model, the linear layers of the blocks hold $983{,}040 + 3{,}244{,}032 = 4{,}227{,}072$ weights:

| Format | Bytes per weight | Block weights |
|---|---|---|
| bf16 | 2 | 8.45 MB |
| int8, group 64 | 1.03125 | 4.36 MB |
| int4, group 64 | 0.53125 | 2.25 MB |

The tied embedding, $4{,}096 \times 256 = 1{,}048{,}576$ weights, is 2.10 MB more at bf16. In a model this small it is a large share of the file. `quantize_model` works on `nn.Linear` layers only. If your output head is a linear layer that shares its weight with the embedding, check that the copy is still tied, or that both were changed the same way. The logit check catches a mistake here.

**How to read the outcomes:**

- **int8 within 1%, int4 worse.** Fewer bits mean coarser steps, so more rounding error. Whether int4 is good enough depends on what you accept.
- **int8 outside the tolerance.** Look for outliers in the weights, as in lesson 6.29. Try groups of 32. If the max logit difference is very large, suspect a bug before the method.
- **int4 with group 128 worse than group 64.** Expected: one large weight spoils the scale of more weights.

## 8. Step 5: a draft and pass mark 3

```bash
python code/final_project/final_project.py draft
python code/final_project/final_project.py speculate
```

The draft has 2 layers and width 128, with the same tokenizer. Its matrix-multiply weights are $2 \times 196{,}608 + 524{,}288 = 917{,}504$, and it is trained on C/16, which is 6.4 million tokens.

`speculate` runs the five prompts of project 1 twice on the final seed 0 model: once with `generate`, once with `speculative_generate` and $k = 4$, both greedy, 200 new tokens. Lesson 6.31 proved that the accept rule leaves the target's distribution unchanged. With greedy decoding that means the **exact same tokens**. Any difference is a bug, usually in the cache when a rejected draft token has to be rolled back.

It also prints the acceptance rate $\alpha$, the measured tokens per target call, and what the formula of lesson 6.31 predicts:

$$
\frac{1 - \alpha^{k+1}}{1 - \alpha}
$$

Lesson 6.31 worked $\alpha = 0.8$, $k = 4$ to 3.3616 tokens per call. If your measured number is well below the formula, acceptance is not the same at every position: a draft can agree on easy words and fail several times in a row on hard ones.

**More tokens per call is not the same as faster.** Each target call checks 5 positions, and the draft costs time too. Time both ways before you claim a speed-up, and name the device.

## 9. Step 6: overlap and blind reading

```bash
python code/final_project/final_project.py overlap ~/data/TinyStories
python code/final_project/final_project.py samples
```

`overlap` reports the share of validation 13-grams that also appear in the first 20 million characters of the training file. TinyStories was written by a model following templates, so stories share phrases. A high share does not mean the test is broken. It means part of "predicting validation" is recalling phrases from training, and the model card must say so. Only part of the training text is searched, so the true share is at least this high.

`samples` writes one continuation per model and prompt, shuffled and labelled X and Y, with the key in a separate file. Mark every sample on project 1's three questions (grammar, characters, ending) **before** you open the key, or you will read your favourite more kindly. Better still, ask someone else.

## 10. Step 7: the cost sheet

```bash
python code/final_project/final_project.py cost --flops 2e12
```

`2e12` is an example. Put your own measured speed in its place: tokens per second from project 1's `budget` step, times its training FLOPs per token. Without `--flops`, the sheet shows FLOPs only.

Every line comes from a formula, so do it by hand first:

| Line | Sum | FLOPs |
|---|---|---|
| Size search | $3 \times (1/16 + 1/4) \times C$ | $5.32 \times 10^{14}$ |
| Draft | $C / 16$ | $3.54 \times 10^{13}$ |
| Final, three seeds | $3C$ | $1.70 \times 10^{15}$ |
| **Total** | $4C$ | $2.27 \times 10^{15}$ |
| Project 1, three seeds | $3C$ | $1.70 \times 10^{15}$ |

Each final model costs the same as each project 1 model, but the project as a whole costs a third more. On the small route, $1.875\,C + C/16 + 3C = 4.94\,C$, about two thirds more. Write that in the card.

The sheet also gives training memory, $16$ bytes per parameter for fp32 weights, gradients and AdamW state, the size of each quantised copy, and the KV cache from lesson 6.12. With 2 key-value heads of 32 in 6 layers at bf16, that is $2 \times 6 \times 2 \times 32 \times 2 = 1{,}536$ bytes per token, for every width in our grid, because the head size and the number of key-value heads do not change with width.

## 11. The model card

Fill in [`model_card.md`](../code/final_project/model_card.md). Three lines need thought:

- **Kind.** This is a base model that continues children's stories. It follows no instructions, and nothing was done to make it safe.
- **Licence.** TinyStories is CDLA-Sharing-1.0. Read what that asks of results you share, and write what you decided.
- **Limits.** Quote two samples where it fails. Name what the tests cannot tell you: one kind of text, one small size, validation close to training.

## 12. A run goes wrong

No pass mark notices a run that broke and went on: a loss a little high looks like a size a little wrong. Here a fault of [lesson 6.40](40-when-a-long-run-goes-wrong.md) is planted in a run of your model, and you find it from the log.

**1. Alarms first.** [`watch.py`](../code/final_project/watch.py) has one function, `alarms(log)`, which returns `(step, text)` pairs and reads only the columns of `logged_train`, listed in the file. Its example rule (the gradient norm above five times its median of the last 50 steps) misses the faults that leave the gradient norm alone. Add rules, at most five in all, before you plant anything.

**2. A calm run.** `calm` trains the chosen size (from `results/search.json`, else width 128) for 400 steps on the project's tokens, on the CPU so that replays are exact: $3.35 \times 10^{13}$ FLOPs, about 6 minutes at the example speed of lesson 6.33. More than two alarms on a calm run means nobody will read them: change the rules. Zero on one seed promises nothing for the next.

> Run it yourself: `python code/final_project/incident.py calm`

**3. Plant a fault.** `plant` runs again from another seed, with one hidden fault of lesson 6.40 starting between steps 150 and 300. It saves the log to `code/final_project/incident/seed_3/log.csv` with a checkpoint every 50 steps, and prints the alarms. Do not open `incident/answer.json`. If a gradient stops being finite, the run stops at once and saves no log: that is the loudest alarm of all. Write it in the review, and plant again with another seed.

> Run it yourself: `python code/final_project/incident.py plant --seed 3`

**4. Find it**: the cause, the first bad step and the decision. The first bad step is the first row in which any column shows the fault. A fault in the update, such as lost optimiser state, shows in `update_ratio` at once and in the loss one row later, because a row's loss comes before its update.

> Run it yourself: `python code/final_project/incident.py replay --seed 3 --from 200`

Checkpoints are saved after their step, so to replay step 200 itself, give `--from 199`. It trains again from the last checkpoint at or before that step and prints both losses. A replay that repeats the bad steps puts the cause in the data; a clean one puts it in the job.

Decide: continue, roll back and skip the bad batches, roll back with a lower learning rate, or change the recipe. Give the cost in steps: from 250 back to the checkpoint at 200 is 50 steps, 12.5% of the run.

**5. Score**, with your own cause and step:

> Run it yourself: `python code/final_project/incident.py score --seed 3 --cause bit_flip --step 212`

It says what is right, how soon after the fault your first alarm rang, and the answer.

**6. Write two texts.** Before `score`, a hand-over note of five lines: what you saw, what you think, what you did, what to watch. After it, a review of one page with one change that would have shown the fault earlier. Fill in the card's line on incidents.

## 13. Mark your own work

One point for each line you can **show**.

**Plan**
1. The pass marks and settings were committed before the first run.
2. The `modern` function matches the rungs your project 2 report kept.

**Size**

3. The search was scored on held-out training tokens, never on validation.
4. The model card says whether both bowls were inside the grid, and what was done if not.
5. You redid one row of the steps table by hand.

**Results**

6. Pass mark 1, with all six values and both spreads.
7. Pass mark 2, with the max logit difference and the sizes by hand.
8. Pass mark 3 on every prompt, and the acceptance rate next to the formula.

**Checks and cost**

9. The overlap share, with the amount of training text searched.
10. Blind marks written before the key was opened.
11. The cost sheet redone by hand, search and draft included.
12. A model card that a stranger could use to decide whether to use the model.

**Plan and incident**

13. The plan and the five answers were written before the first run, and answered again at the end with your own numbers.
14. Your alarms gave at most two alerts on the calm run, and that number is in the report.
15. An alarm fired within 10 steps of the fault. If not, the review says which rule would have seen it.
16. The cause and the first bad step are right, and the decision is defended with its cost in steps.

**13 to 16:** ready to show. **9 to 12:** good, now close the gaps. **Below 9:** go back to the first line you missed. Lines 1, 3, 10 and 13 are required, because without them the scores cannot be trusted.

## Exercises

**1. By hand.** Your search says $N_1 = 1.2$ million at C/16 and $N_2 = 1.5$ million at C/4. What are $a$ and $N(C)$, and which width does the script pick?

<details>
<summary>Answer</summary>

$a = \ln 1.25 / \ln 4 = 0.223 / 1.386 = 0.161$. $N(C) = 1.5 \times 10^6 \times 4^{0.161} = 1.5 \times 10^6 \times 1.25 = 1.875$ million. In ratio, $1.875 / 1.704 = 1.10$ and $3.146 / 1.875 = 1.68$, so width 128.
</details>

**2. By hand.** The int4 copy with groups of 128 and fp16 scales: bytes per weight, and the size of the width 256 model's block weights?

<details>
<summary>Answer</summary>

$0.5 + 2/128 = 0.515625$ bytes per weight. $4{,}227{,}072 \times 0.515625 = 2{,}179{,}584$ bytes, about 2.18 MB.
</details>

## Summary

- Fix the compute, then choose the size: an IsoFLOP search on small budgets, scored on held-out training tokens, extrapolated by a power law.
- Beat the old model at equal compute with the 1-in-20 seed rule, in bits per byte.
- Quantise and check: bits per byte, the largest logit difference, and the size by hand.
- Speculative decoding must give the same greedy tokens. More tokens per call is not yet a speed claim.
- Count all the compute, the search included, and write a model card a stranger can use.
- Plan and answer five objections before the first run. When a run breaks, find the cause from the log and a replay.

## Further reading

- Hoffmann et al., [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) (2022). The IsoFLOP method used in step 2.
- Leviathan, Kalman and Matias, [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) (2023). The proof behind pass mark 3.
- Mitchell et al., [*Model Cards for Model Reporting*](https://arxiv.org/abs/1810.03993) (2019). Where the model card comes from.

This is the end of the course. You can plan a run, defend it with your own numbers, keep it alive when it breaks, and say plainly what your model can and cannot do. You may stop here, or go on to [course 7](../../07-llm-applications/README.md), which builds applications on models like this one, or [course 11](../../11-system-design/README.md), which designs the systems around them.
