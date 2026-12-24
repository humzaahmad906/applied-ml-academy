# 6.19 Project 2: Faster and Better

You have met RoPE (lesson 6.7), RMSNorm and SwiGLU (lesson 6.8), fused attention and `torch.compile` (lesson 6.15), and grouped-query attention (lesson 6.17). Every one of them is in modern models, and every paper that introduced one reported a gain. Your story model is not those papers. On 16 million tokens and 6 layers, some of these changes may do nothing, and one bad comparison can make a change look good when it is only a lucky seed.

In this project you change the project 1 model **one idea at a time**, with the same tokens and nearly the same number of parameters, three seeds per step. For each step you report loss, speed, memory and cache size, and you say plainly when a change is inside the noise.

**You need:** [Project 1](../beginner/13-project-story-model.md) and its three models, and lessons [6.7](../beginner/07-heads-and-rope.md), [6.8](../beginner/08-transformer-block.md), [6.14](14-an-experiment-that-answers.md), [6.15](15-fast-attention.md), [6.16](16-find-the-slow-part.md) and [6.17](17-smaller-attention.md). **Time:** about two days. If you start at this level, run Project 1's steps `data`, `bigram`, `train` (three seeds) and `score` first; on the small route that takes an afternoon.

The code is in [`code/project_modern_model/modern_model.py`](../code/project_modern_model/modern_model.py). It reuses the token files, the scoring function and the settings of project 1. **It has not been run yet**, so this lesson shows no scores.

## 1. The ladder

Each rung changes one idea from the rung above it.

| Rung | Change | What it should change |
|---|---|---|
| A | project 1: LayerNorm, learned positions, GELU | the reference |
| B | RMSNorm in place of LayerNorm | loss a little, speed a little |
| C | RoPE in place of learned positions | loss |
| D | SwiGLU in place of GELU | loss |
| E | 2 key-value heads in place of 8 (GQA) | cache size; loss should not get worse |
| F | fused attention (`scaled_dot_product_attention`) | speed and memory; loss not at all |
| G | `torch.compile` on top | speed; loss not at all |

The last column is a prediction. Write your own in the report before you train. Rungs F and G are different in kind: they change **how** the same numbers are computed, not **what** is computed. So for them, a loss change is not a gain. It is a sign of a bug.

### Why not change everything at once?

If the full modern model beats project 1, you know the bundle helps, but not which part. One part may help a lot while another hurts a little. A ladder tells you what each part earns **on top of the parts below it**, which is not the same as what it earns alone. Say which order you used.

## 2. Fix the rules first

Commit these before the first run.

1. **Same tokens.** Every run sees the same 16,384,000 training tokens of project 1, for the same 2,000 steps, with the same batch, learning rate and schedule. (On the small route of lesson 6.13: 4,096,000 tokens and 500 steps.)
2. **Same size.** Every rung has a total parameter count within 1% of rung A's 5,836,032.
3. **Three seeds.** Seeds 0, 1 and 2 for rungs A to E. Rung A's are the three models from project 1, reused.
4. **One scorer.** Validation loss on the same 999,936 predicted tokens, by the same `val_loss` as project 1.
5. **The noise rule** in section 4, fixed now.

Write the rules on one experiment card ([lesson 6.14](14-an-experiment-that-answers.md)) before the first run, with the smallest effect your three seeds can show.

Rule 1 has one weakness. Every rung uses rung A's learning rate, so a change that needs a different rate is at a disadvantage. Exercise 3 tests this.

## 3. Keep the size equal, by hand

Rule 2 is where the work is. Some changes add or remove weights, and a model with more weights can win just for being bigger. Run the check:

```bash
python code/project_modern_model/modern_model.py check
```

It prints each rung's count from `count_params`, its change against A, and the module's own count. Do the sums by hand first.

**B, RMSNorm.** In our model each norm has one weight vector of 256 and no bias, whether it is LayerNorm or RMSNorm. Nothing changes: **5,836,032**.

**C, RoPE.** RoPE rotates the queries and keys and has no weights. The learned position table goes, and with it $256 \times 256 = 65{,}536$ weights. That gives 5,770,496, which is **1.12% smaller**. Rule 2 fails.

So we give the weights back where they do work, in the feed-forward layer. A GELU feed-forward has $2 \times 256 \times d_{ff}$ weights per layer. Raising $d_{ff}$ from 1,024 to 1,048 adds $6 \times 2 \times 256 \times 24 = 73{,}728$ weights over six layers:

$$
5{,}770{,}496 + 73{,}728 = 5{,}844{,}224 \quad (+0.14\%)
$$

So rung C has RoPE **and** a slightly wider feed-forward. That is the price of equal size. A smaller model with RoPE would mix the RoPE effect with a size effect. Either way two things move; we keep the size fixed, and say so.

**D, SwiGLU.** SwiGLU has three matrices, so $3 \times 256 \times d_{ff}$ per layer. With the course value $d_{ff} = 704$, that is 540,672, against $2 \times 256 \times 1{,}048 = 536{,}576$ for rung C's GELU. Six layers add $6 \times 4{,}096 = 24{,}576$:

$$
5{,}844{,}224 + 24{,}576 = 5{,}868{,}800 \quad (+0.56\%)
$$

This is the "modern" model of the course.

**E, GQA.** With 2 key-value heads, the key and value projections shrink from $256 \times 256$ to $256 \times 64$ each. Per layer that saves $2 \times 256 \times 192 = 98{,}304$ weights, and $589{,}824$ over six layers. The model drops to **5,278,976**, which is **9.5% smaller**. Rule 2 fails badly.

Give it back in the feed-forward again: $3 \times 256 \times (832 - 704) = 98{,}304$ per layer, exactly what GQA removed. With $d_{ff} = 832$ the total is **5,868,800** again. Then rung E answers a sharp question: with the same budget of weights, is it better to spend them on key-value heads or on the feed-forward?

**F and G** change no weights.

If the module count differs from the formula, stop: one of the two is wrong.

## 4. Inside the noise or not

Three seeds of the same recipe give three different losses. This is the **spread** you saw in project 1. When a new rung's mean loss is lower than the old one's, the question is whether the gap is bigger than what luck alone would make.

The script uses one simple rule:

- **clear gain**: all three new losses are below all three old ones
- **clear loss**: all three new losses are above all three old ones
- **inside the noise**: anything else

**Why this rule?** Suppose the change does nothing. Then the six losses are six draws from the same spread, and every way of saying "these three are new, these three are old" is equally likely. There are

$$
\binom{6}{3} = 20
$$

such ways. In exactly one of them, the three new losses are the three lowest. So a change that does nothing still gets "clear gain" 1 time in 20 by luck. This is a permutation test, from lesson 2.15 (Is it luck? Permutation tests), done on the smallest data that can give an answer.

**An example, with made-up losses.** Old rung: 2.10, 2.14, 2.12. New rung: 2.08, 2.09, 2.13. The mean falls from 2.120 to 2.100, a gain of 0.020. But 2.13 is above 2.10 and 2.12, so the rule says **inside the noise**. Report the gain and the verdict together: "0.020 lower on average, inside the noise of three seeds".

The rule has two limits.

- **It cannot see small gains.** If the true gain is much smaller than the spread, three seeds will rarely separate. "Inside the noise" means "not shown", not "no effect". More seeds would help. With 4 against 4 the chance by luck drops to $1/\binom{8}{4} = 1/70$.
- **Seeds are paired, and the rule ignores that.** Seed 0 of rung B saw batches in the same order as seed 0 of rung A. You could compare seed by seed instead: if all three paired differences point the same way, the chance by luck is $1/2^3 = 1/8$. That is weaker than 1 in 20, which is why we keep the first rule.

Six steps are six tests, so one false "clear gain" is no longer rare. Treat a single clear gain with care until new seeds repeat it.

## 5. Step 1: speed, memory and cache

```bash
python code/project_modern_model/modern_model.py speed
```

For each rung it builds the model, runs 5 training steps that are not timed, then times 20 more on random ids. The untimed steps matter most for rung G: `torch.compile` compiles the model the first time it runs, and compiling takes far longer than a step. It prints three numbers per rung:

- **Tokens per second** during training. Compare rungs on one device only.
- **Memory.** On `cuda` this is the peak memory held by tensors, `torch.cuda.max_memory_allocated`, reset before each rung. On `mps` it is what the Metal driver holds at the end, `torch.mps.driver_allocated_memory`, which includes cached blocks and is not a peak. On the CPU the script does not measure memory. Only compare memory on `cuda` with confidence.
- **Cache bytes per token**, from the formula of [lesson 6.12](../beginner/12-kv-cache.md): $2 \times 6 \times 8 \times 32 \times 2 = 6{,}144$ bytes in bf16 with 8 key-value heads, and $2 \times 6 \times 2 \times 32 \times 2 = 1{,}536$ with 2. At a full context of 256 tokens that is 1,572,864 against 393,216 bytes.

> Run it yourself: `python code/project_modern_model/modern_model.py speed`, twice. If the two runs differ by more than the gap between two rungs, that gap is timing noise. Close other programs and time more steps.

To see where a rung spends its time, profile one step of it as in [lesson 6.16](16-find-the-slow-part.md), and name its slowest operator in the report.

**How to read it:**

- **Fused attention (F) is not faster than E.** At context 256 the attention matrix per head is only $256 \times 256$. The matrix multiplies of the feed-forward dominate, so the attention kernel has little to save. Lesson 6.15 explains why the gain grows with context. Try `CTX = 1024` in a copy of the settings to see it.
- **Fused attention uses less memory.** The hand version keeps the full score matrix for the backward pass. A fused kernel recomputes it in tiles, as in lesson 6.15. This should show on `cuda` and grow with context.
- **`torch.compile` (G) is slower.** Check that compiling was in the warm-up. If speed is still lower, your device may not have a fast backend for it. That is a finding, not a failure.
- **GQA (E) is not faster in training.** Expected. GQA saves cache memory and memory traffic during generation, not FLOPs during training. Its gain is in the cache column.

**Compiling has a cost of its own.** **An example, with made-up numbers:** if compiling takes 60 seconds and makes a 30-minute run 10% faster, it saves $0.1 \times 1{,}800 = 180$ seconds, a net gain of 120. On a 5-minute run it saves 30 and loses 30 overall.

## 6. Step 2: train the ladder

```bash
python code/project_modern_model/modern_model.py train --rung B_rmsnorm --seed 0
```

Repeat for seeds 1 and 2, then for rungs C, D and E. Rung A is project 1, so do not train it again. For F and G one seed is enough, because they should give the same loss as E up to rounding. If seed 0 of F or G lands outside the range of E's three seeds, the script says so: train all three and look for a bug in the fused path, such as a mask that is wrong or a missing scale.

That is 3 × 4 + 2 = 14 runs; plan with project 1's time per seed. On the small route of lesson 6.13 (500 steps), the 14 runs take about 5.5 hours at the example speed of $10^{11}$ FLOP/s; with 2,000 steps about 22 hours. Run them over several nights if you must. If that is too much, drop a rung such as B and say so. Do not drop seeds.

A compiled model is saved from its inner module, `_orig_mod`, so it loads into a plain `TinyLM`.

## 7. Step 3: score the ladder

```bash
python code/project_modern_model/modern_model.py score
```

For each rung it prints the mean loss, the spread, the change against the rung above, and the verdict from section 4.

**How to read the outcomes:**

- **A rung gives a clear gain.** Keep it. Report the size of the gain next to the spread.
- **A rung is inside the noise.** Report it as not shown. Keep it only for another reason you can state: RMSNorm because it is simpler, RoPE because it does not need a table that limits the context, GQA because the cache is four times smaller.
- **A rung gives a clear loss.** Before you drop it, check that it was built right. A wrong RoPE frequency or a SwiGLU with the gate on the wrong branch can lose for reasons that have nothing to do with the idea. Then try the learning rate, as in exercise 3.
- **GQA is inside the noise.** That is the good result for GQA: a four times smaller cache at no visible cost in loss.
- **F or G changes the loss beyond E's range.** A bug, always. Find it before you trust the speed numbers, because a kernel that computes the wrong thing can be fast.

## 8. The report

Copy this form into `results/report.md`.

**Setup**

| | |
|---|---|
| Date and commit of the rules | |
| Device | |
| Rungs trained, and any you dropped | |
| Predictions made before training (one line per rung) | |

**The ladder**

| Rung | Parameters | Loss, mean | Spread | Change | Verdict | Tokens/s | Memory | Cache bytes/token |
|---|---|---|---|---|---|---|---|---|
| A GPT-2 style | 5,836,032 | | | | | | | 6,144 |
| B RMSNorm | 5,836,032 | | | | | | | 6,144 |
| C RoPE | 5,844,224 | | | | | | | 6,144 |
| D SwiGLU | 5,868,800 | | | | | | | 6,144 |
| E GQA | 5,868,800 | | | | | | | 1,536 |
| F fused | 5,868,800 | | one seed | | | | | 1,536 |
| G compiled | 5,868,800 | | one seed | | | | | 1,536 |

**In words**

- Which rungs you keep for the final project, and the reason for each: a clear gain, or a reason you can state.
- Which predictions were wrong.
- The smallest effect your seeds could show (lesson 6.14), and which rungs are below it.
- The slowest operator of the rung you profiled.
- Whether the full ladder, E against A, is a clear gain.
- What this test cannot tell you. Start with these: everything here is one model size and one token budget, and gains often change with scale. And every rung used rung A's learning rate.

## Exercises

**1. By hand.** Rung E with $d_{ff} = 704$, no give-back. What are its parameters and the change against A? Does it pass rule 2?

<details>
<summary>Answer</summary>

$5{,}868{,}800 - 589{,}824 = 5{,}278{,}976$, which is $5{,}278{,}976 / 5{,}836{,}032 - 1 = -9.5\%$. It fails. It answers a different question: is a smaller model with GQA as good as a bigger one without?
</details>

**2. By hand.** With 4 seeds per rung, what is the chance that a change that does nothing gets "clear gain" by luck? And with 2?

<details>
<summary>Answer</summary>

$1/\binom{8}{4} = 1/70$, about 0.014. With 2 seeds: $1/\binom{4}{2} = 1/6$, about 0.17, which is far too often to trust.
</details>

**3. The learning rate.** Pick the rung with the largest clear loss, or the smallest gain. Train it at half and at double the learning rate, seed 0, using the **held-out training tokens** of project 1 as the score, never validation. If another rate is better, retrain all three seeds of that rung and of the rung above it at the better rate. Does the verdict change?

<details>
<summary>What it shows</summary>

If the verdict flips, the earlier result was about the learning rate, not the idea. Tuning only the new rung would be unfair to the old one, which is why both are retrained.
</details>

**4. Another order.** Swap rungs C and D: SwiGLU before RoPE. Work out $d_{ff}$ for SwiGLU with learned positions so that the total stays within 1% of A.

<details>
<summary>Answer</summary>

With the position table, SwiGLU at $d_{ff} = 704$ gives $5{,}868{,}800 + 65{,}536 = 5{,}934{,}336$, +1.68%. Too big. With $d_{ff} = 680$: $3 \times 256 \times 680 = 522{,}240$ per layer, $6 \times (522{,}240 - 540{,}672) = -110{,}592$, so $5{,}823{,}744$, which is $-0.21\%$. It passes.
</details>

## Check yourself

<details>
<summary>Why give the RoPE rung a wider feed-forward?</summary>

Removing the position table makes the model 1.12% smaller, which breaks the size rule. The weights go back where they do work, and the report says that two things changed.
</details>

<details>
<summary>Fused attention changes the loss by more than the seed spread. What do you conclude?</summary>

That it is a bug. Fused attention computes the same function, so only rounding should differ.
</details>

<details>
<summary>GQA is inside the noise. Do you keep it?</summary>

Yes, if the cache matters: the same loss as far as three seeds can tell, with a cache four times smaller.
</details>

## Summary

- Change one idea at a time, and say in which order, because each gain is measured on top of the rungs below.
- Keep the parameter count within 1%, and do the sums by hand. Giving weights back is part of the change.
- With three seeds, "every new loss below every old one" happens by luck 1 time in 20. Anything less is inside the noise.
- Speed changes must not change the loss. If they do, it is a bug.
- GQA's gain is in the cache column. Fused attention's gain grows with context.

**Next: [6.20 Evaluating a Base Model](20-evaluating-base-models.md).** Your ladder compared models with one tokenizer and one test text. Next we ask how to compare models that do not cut text the same way, and what an average score hides.

## Further reading

- Shazeer, [*GLU Variants Improve Transformer*](https://arxiv.org/abs/2002.05202) (2020). SwiGLU and the other gated feed-forward layers, tested at equal size.
- Narang et al., [*Do Transformer Modifications Transfer Across Implementations and Applications?*](https://arxiv.org/abs/2102.11972) (2021). Many proposed changes, retested in one codebase; the authors found that most did not meaningfully improve performance.
- [`torch.compile` documentation](https://docs.pytorch.org/docs/2.16/generated/torch.compile.html), PyTorch 2.16. Modes and recompiling, read 23 December 2026.
