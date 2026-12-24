# 6.33 From a Vague Goal to a Run Plan

Here is an example of a request: "Our story app needs a model that keeps track of who is who in long stories, and it must run on a phone. You have 20 times the compute of one Project 1 run. Plan it."

That is a budget of $20 \times 5.67 \times 10^{14} = 1.13 \times 10^{16}$ FLOPs, about 31 hours at an example speed of $10^{11}$ FLOP/s. Nobody has said what "keeps track" means, how long "long" is, or how big a phone is. Start training tonight and you spend the budget on a guess. This lesson turns the request into a one-page plan that a colleague can attack before a single run.

By the end you will be able to:

- turn a vague goal into a score and a pass mark, and check the data before you plan
- work out the limits from serving and from the budget, and say which one binds
- size a model and its tokens from a budget by hand, with a share for proxies and a reserve
- build a ladder of gates whose cost, pass rule and failure action are fixed in advance
- defend the plan against objections with numbers, and say what would change it

**You need:** the experiment card and the noise sums of [lesson 6.14](../intermediate/14-an-experiment-that-answers.md), scaling laws ([lesson 6.21](../intermediate/21-scaling-laws.md)), bits per byte ([lesson 6.20](../intermediate/20-evaluating-base-models.md)) and FLOPs per token ([lesson 6.9](../beginner/09-flops-and-memory.md)). **Time:** about 2.5 hours.

The code is [`code/run_plan_lab.py`](../code/run_plan_lab.py), with the blank form [`code/run_plan_form.md`](../code/run_plan_form.md). It trains no model. Its `check`, `sums` and `form` commands were tried on a CPU; `lengths` has not been run on TinyStories.

**If you start at this level.** The course model is a 6-layer transformer of width 256 with 8 query heads of 32, trained on TinyStories with a 4,096-token BPE. The modern version (rung E of [Project 2](../intermediate/19-project-modern-model.md)) uses RMSNorm, RoPE, SwiGLU and 2 key-value heads, 5,868,800 parameters, and a KV cache of 1,536 bytes per token in bf16. One [Project 1](../beginner/13-project-story-model.md) run is $C_1 = 6ND = 6 \times 5{,}767{,}168 \times 16{,}384{,}000 = 5.67 \times 10^{14}$ FLOPs; plans here count compute in $C_1$. From lesson 6.14: an experiment card is fixed before the first run, three seeds with a spread of $\sigma$ can usually show an effect of $2.8\,\sigma\sqrt{2/3}$, and "not shown" is not "no effect".

## 1. Turn the goal into a measurement

"Keeps track of who is who" is not a number. The first job is to find one that moves when the behaviour gets better and does not move for other reasons.

A name that comes back later in a story is a test of tracking: to predict "Lily" in "Lily smiled", the model must remember who is in the story. So the score is:

- **The name score:** the mean loss on the tokens of names that appear again at least 100 tokens after their first use, on validation stories. A name here is a capitalised word that is not the first word of a sentence. That rule is crude, and the plan says so.
- **A guard score:** bits per byte on all validation text ([lesson 6.20](../intermediate/20-evaluating-base-models.md)). It must not get worse. A change that tracks names better and writes worse stories is not what was asked for.

Both pass marks are fixed now, before any result: the name score must improve beyond the seed noise (the rule of lesson 6.14), and bits per byte must not be clearly worse by the same rule.

**Measure the present model first.** Score rung E on both, at its context of 256. This costs no training. It is also the first option of section 4: perhaps the model already tracks names well enough, and nobody had measured it.

## 2. Look at the data before you plan

A model learns long-range tracking only from text in which it is needed. If most stories are shorter than 256 tokens, a longer context sees nothing new: the windows of 1,024 tokens are filled with several unrelated stories, and a name never needs to be remembered across a story boundary.

> Run it yourself: `python code/run_plan_lab.py lengths data/TinyStories-valid.txt`

It splits the file at `<|endoftext|>`, counts the tokens of the first 2,000 stories with your tokenizer from lesson 6.3 (in `data/tokenizer.json`), and prints the median length and the share of stories longer than 100, 256, 512 and 1,024 tokens. Without the tokenizer it divides bytes by 4 and says that the lengths are a rough guess. Run it on the first part of the training file too: the plan needs long stories to train on as well as to test on.

How to read it:

- **Many stories are longer than 256 tokens.** A longer context has something to learn from. Go on.
- **Few stories pass 256, and few names reappear more than 100 tokens later.** Then the name score has few tokens and a large noise, and a longer context cannot learn much. The plan needs other data, or the goal must change ("track names within 256 tokens"). Say this to the person who asked, before you spend anything.

This is a check that can change the whole plan. It costs a few minutes. Put it first.

## 3. Limits from serving

The phone sets a limit on memory. Suppose (an example) the app team allows **40 MB** for weights and cache together. Activations and the program itself are left out here; a real plan asks for them too.

**Weights.** In int8 with groups of 64 and a 2-byte scale per group ([lesson 6.29](../intermediate/29-quantised-inference.md)), a weight costs

$$
1 + \frac{2}{64} = 1.03125 \text{ bytes}
$$

**Cache.** With 6 layers, 2 key-value heads of 32 and bf16, one token costs $2 \times 6 \times 2 \times 32 \times 2 = 1{,}536$ bytes. At 1,024 tokens:

$$
1{,}536 \times 1{,}024 = 1{,}572{,}864 \text{ bytes} = 1.57 \text{ MB}
$$

**What fits.** $(40 - 1.57) \times 10^6 / 1.03125 = 37.3$ million weights. Section 5 will show that the budget affords about 8 million. So here **memory is not the binding limit; compute is.**

## 4. Options, each with "wins when"

Name every option, including the one that costs nothing, and the condition under which it wins.

| Option | Wins when | Here |
|---|---|---|
| **Do nothing** | The present model already passes once measured | Possible. Section 1 measures it first |
| **A longer context, the same design** | The model tracks names when it can see them, and the stories are long | The cheapest real change. The main candidate |
| **A smaller cache** (one key-value head, or a sliding window; [6.17](../intermediate/17-smaller-attention.md)) | The cache is the binding limit | It is not: 1.57 MB of 40. A window would also cut off the names it must reach |
| **A hybrid** with a few attention layers ([6.36](36-hybrids.md)) | Contexts far beyond ours, where the cache would not fit | Loses here. Its gain is memory we do not lack, and exact recall of a detail, such as a name, is where its other layers are weakest |
| **A mixture of experts** ([6.34](34-mixture-of-experts.md)) | FLOPs are scarce and memory is not | Loses: the phone must hold every expert, so for the same memory a dense model is stronger |
| **Distillation** from a larger model ([6.26](../intermediate/26-distillation.md)) | A good teacher exists and its outputs cost less than the compute they save | No teacher here. Keep it for a second plan |

The choice: **a longer context of 1,024, the same design, at the size the budget allows**, if the data check of section 2 passes. RoPE matters here: it has no position table, so a longer context adds no weights. With learned positions, it would add $1{,}024 \times 256$ of them.

## 5. Size and tokens from the budget

**Split the budget first.** Keep 20% for proxies and 10% in reserve for reruns after a failure ([lesson 6.40](40-when-a-long-run-goes-wrong.md)):

$$
\text{proxies } 0.2 \times 20 = 4\,C_1, \qquad \text{reserve } 0.1 \times 20 = 2\,C_1, \qquad \text{full run } 14\,C_1 = 7.94 \times 10^{15}
$$

**Size by the 20-tokens rule** of lesson 6.21. With $D = 20N$ and $C = 6ND = 120N^2$:

$$
N = \sqrt{\frac{7.94 \times 10^{15}}{120}} = 8.13 \text{ million}, \qquad D = 163 \text{ million tokens}
$$

One shape with that many: 6 layers of width 256, 2 key-value heads, and a SwiGLU feed-forward widened from 704 to 1,323. Each extra unit of feed-forward width adds $6 \times 3 \times 256 = 4{,}608$ weights, so $5{,}278{,}976 + 619 \times 4{,}608 = 8{,}131{,}328$.

**Now the attention bill.** $6N$ counts only the weights. The attention scores and the weighted sum add $3 \times 4LdT = 12LdT$ FLOPs per training token ([lesson 6.9](../beginner/09-flops-and-memory.md)), and they grow with the context:

$$
12 \times 6 \times 256 \times 1{,}024 = 18{,}874{,}368 \text{ FLOPs per token}
$$

Against $6N = 48.8$ million, that is **39% on top**. The 20-tokens plan no longer fits in $14\,C_1$. Three ways out:

1. **Keep the size, read fewer tokens.** $7.94 \times 10^{15} / (48.8 + 18.9) \times 10^6 = 117$ million tokens, 14.4 per weight.
2. **Shrink the model to keep 20 tokens per weight.** Solve $20N(6N + 18.9 \times 10^6) = 7.94 \times 10^{15}$: $N = 6.71$ million, $D = 134$ million.
3. **Keep both and pay.** $163 \times 10^6 \times 67.7 \times 10^6 = 1.10 \times 10^{16}$ FLOPs, $19.4\,C_1$. That eats the proxies and the reserve. No.

The plan takes **option 1**, and says why: lesson 6.21 showed that the loss bowl is flat near its bottom, so 14 tokens per weight instead of 20 costs little, while the extra weights stay useful. Option 2 is a fair choice too. What matters is that the plan states which one, and that the bill includes attention.

**Time.** At the example speed, the full run is $7.94 \times 10^{15} / 10^{11} = 79{,}400$ seconds, 22 hours. Measure your own speed at context 1,024 before you trust that.

> Run it yourself: `python code/run_plan_lab.py sums --total 20 --proxy 0.2 --reserve 0.1`

It prints the split in $C_1$, $N$ and $D$ by the 20-tokens rule, the attention share, the tokens the full run affords with attention, and the bytes of weights and cache. Each number should match a sum above. Change `--ctx` to 512 and see how the attention share and the tokens move.

## 6. The ladder of proxies, with gates fixed in advance

A **gate** is a proxy experiment with a pass rule fixed before it runs, and an action for each result. Each gate costs more than the one before, and you only pay for it if the one before passed.

**Gate 1.** The width-128 model of the final project's grid (6 layers, $N = 1{,}703{,}936$). Two arms: context 256 (today's recipe) and context 1,024. Four seeds each, $C_1/8$ of compute per run:

$$
2 \times 4 \times \tfrac{1}{8} = 1\,C_1
$$

Equal compute, not equal tokens: at 1,024 a run reads $7.09 \times 10^{13} / (6 \times 1{,}703{,}936 + 12 \times 6 \times 128 \times 1{,}024) = 3.6$ million tokens, at 256 it reads 5.6 million. That is the real trade of the full run, so the gate should face it. **Pass:** every long-context seed below every short-context seed on the name score (by luck 1 in 70 with four seeds), and bits per byte not clearly worse. **Fail:** stop. Write the null result of lesson 6.14, with the smallest effect four seeds could show, and spend what is left on another option.

**Gate 2.** A second size, width 192, the same two arms, three seeds, $C_1/2$ each:

$$
2 \times 3 \times \tfrac{1}{2} = 3\,C_1
$$

**Pass:** the gain keeps its sign and does not shrink against gate 1. **Fail:** if the gain shrinks, expect it to shrink again at the full size. Train the full run at context 256, or go back to the person who asked.

**Gate 3: the full run.** $14\,C_1$, one seed. One, because the evidence is made at the gates, with seeds; the full run makes the model. Three full seeds would cost $42\,C_1$.

**Reserve.** $2\,C_1$ for a rerun after a failure. In total, $1 + 3 + 14 + 2 = 20\,C_1$.

**The rule that is easiest to break.** A proxy must be able to see the effect. Names that reappear 100 tokens later need a context of more than 100 tokens, and names that reappear beyond 256 need the full 1,024. A gate at context 256 against 256 would show nothing and prove nothing. So every gate uses the full context in its long arm. A second warning: 3.6 million tokens is a short run. If the name score is still falling fast at the end of gate 1, the gate may be too short to see the effect, and the plan should say what it does then (here: move $1\,C_1$ of the reserve into longer gate 1 runs, and say so).

## 7. Risks, each with its first sign and what you do

| Risk | First sign | Response |
|---|---|---|
| Instability at the longer context | The largest attention logit grows step after step ([lesson 6.40](40-when-a-long-run-goes-wrong.md)) | Roll back to the last checkpoint, lower the learning rate, rerun from the reserve |
| Stories too short | Section 2: few stories pass 256 tokens | Other data, or a narrower goal. Before any gate |
| The test leaking into training | Validation text found in the training file by the overlap check of [lesson 6.20](../intermediate/20-evaluating-base-models.md) | Remove the shared stories from training, score again |
| An interrupted run | The job stops, or a checkpoint is missing | Save often enough that a restart loses little; see [lesson 11.27](../../11-system-design/advanced/27-training-run.md) for the save interval. The reserve pays for the lost steps |

A risk without a first sign is a worry, not a plan.

## 8. The one-page form

Everything above fits in [`code/run_plan_form.md`](../code/run_plan_form.md). Its sections:

1. **Goal**, in one sentence.
2. **Measure and pass marks.**
3. **What stays equal** between the arms of every gate.
4. **Options, and when each wins.**
5. **The choice, and why**, with size and tokens worked from the budget.
6. **The ladder of gates**: each gate's cost, pass rule and what happens if it fails.
7. **Budget**: proxies, full run, reserve, total, in $C_1$.
8. **Risks**, each with first sign and response.
9. **What would change the decision.**
10. **What this plan will not do.**
11. **Five objections and answers.**

Section 9 of the form is the one people skip, and it is the test of the whole plan. If no result of any gate could change the decision, the gates are decoration. Here, three things would: the data check of section 2, a failed gate 1, and a gain that shrinks at gate 2. Section 10 protects you later: this plan does not make the model follow requests, does not test stories in other languages, and does not measure speed on a real phone.

Copy the form to `runs/run_plan.md` and fill it in for this example. Then:

> Run it yourself: `python code/run_plan_lab.py form runs/run_plan.md`

It names every empty section (lines starting with `>` are hints and do not count), and checks that the budget rows, written like `1.0 C1`, add up to the Total. "complete" does not mean good: a box that says "TBD" passes. The core of the check:

```python
def check_form(path):
    sections, name = {}, None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            name = line[3:].strip()
            sections[name] = []
        elif name and line.strip() and not line.startswith(">"):
            sections[name].append(line)
    problems = [f"empty section: {s}" for s, lines in sections.items() if not lines]
    rows = re.findall(r"^\|\s*([^|]+?)\s*\|\s*([\d.]+)\s*C1\s*\|",
                      "\n".join(sections.get("Budget", [])), re.M)
    parts = {k.lower(): float(v) for k, v in rows}
    if "total" not in parts:
        problems.append("the budget table has no Total row in C1")
    elif abs(sum(v for k, v in parts.items() if k != "total") - parts["total"]) > 1e-6:
        problems.append("the budget rows do not add up to the Total")
    return problems
```

For writing a design page for a whole system, the same habit is taught in [lesson 11.1](../../11-system-design/beginner/01-from-request-to-design.md), and for recording why a decision was made, in [lesson 11.25](../../11-system-design/advanced/25-decisions.md).

## 9. Defend it

Write the five strongest objections and answer each with a number, before the first run. Here are five, with answers.

**"Skip the proxies and start the big run."** The proxies cost $4\,C_1$, 20% of the budget. Gate 1 alone, at $1\,C_1$, can stop a $14\,C_1$ run that would show nothing. And the full run has one seed, so on its own it cannot even tell a gain from luck: the evidence has to come from the gates.

**"Why not a hybrid?"** A hybrid saves cache memory at long contexts. At 1,024 tokens our cache is 1.57 MB of a 40 MB budget, so there is nothing to save. And its linear layers are weakest at exactly what we need, recalling one detail from far back ([lesson 6.36](36-hybrids.md)). It would win at contexts many times ours.

**"Three seeds at full size, or nothing."** Three full runs cost $3 \times 14 = 42\,C_1$, more than twice the budget. To fit three seeds in $14\,C_1$, each run gets $4.67\,C_1$, and the model shrinks by $\sqrt{3}$ to about 4.7 million weights at 20 tokens per weight. That is a fair plan for a different question, "is the gain reliable at a middle size?", which gate 2 already answers with three seeds.

**"The phone team now says 20 MB."** $(20 - 1.57) \times 10^6 / 1.03125 = 17.9$ million weights fit. The plan does not change. It changes below about 10 MB: our model needs $8.13 \times 1.03125 + 1.57 = 9.96$ MB.

**"The name score improves, but bits per byte gets worse: ship or not?"** The pass marks were fixed in section 1: bits per byte must not be clearly worse. If it is clearly worse, the plan says no, and that was decided before anyone saw the numbers. What you can do is report the trade in numbers, and offer one experiment from the reserve to repair it. If bits per byte is worse but inside the noise, it passes, and the report says "not shown to be worse", not "no worse".

## Where it breaks

- **A goal measured by what is easy instead of what matters.** Overall loss is easy to compute and says little about names. Check that the score moves for the reason you care about.
- **Proxies that cannot see the effect**, because their context, length or data lack what the effect needs.
- **No reserve.** One failure, and the plan ends with nothing or with a half-trained model.
- **Gates whose rule is set after the result.** Then they cannot fail, and a gate that cannot fail is not a gate.
- **A plan in which no result could change the decision.** Then the plan is a justification, and the gates are a cost.

## Exercises

1. Find $N$ and $D$ for a full run of $10\,C_1$ at 20 tokens per parameter. (Answer: $5.67 \times 10^{15} / 120 = 4.73 \times 10^{13}$, so $N = 6.87$ million and $D = 137$ million.)
2. How many bytes do 8.13 million weights take in int8 with groups of 64 and 2-byte scales? (Answer: $8.13 \times 10^6 \times 1.03125 = 8.38$ MB.)
3. A gate has two arms, five seeds and $C_1/8$ per run. What does it cost? (Answer: $2 \times 5 / 8 = 1.25\,C_1$.)
4. Describe a goal for which the right plan is no run at all. (Answer, for example: "fewer stories that stop in the middle". Read the samples first. If the stories stop because generation ends at a fixed number of tokens, the repair is a setting in the app, and no training can change it. Or: the present model, once measured, already passes the mark.)

## Check yourself

<details>
<summary>Why measure the present model before planning any run?</summary>

It costs no training and it is an option: if it already passes, the right plan is to do nothing. It also gives the baseline every gate compares against.
</details>

<details>
<summary>The phone allows 40 MB and the budget affords 8 million weights. Which limit binds, and why does it matter?</summary>

Compute. About 37 million weights would fit in memory. Options whose gain is memory, such as hybrids or a smaller cache, then win nothing here.
</details>

<details>
<summary>Why does the full run have one seed when the gates have three or four?</summary>

The gates make the evidence, so they need seeds to separate a gain from luck. The full run makes the model. Three of them would cost 42 C1.
</details>

<details>
<summary>Gate 1 compares context 256 with context 256 plus a better optimiser. What is wrong?</summary>

The long arm does not have the long context, so it cannot see names that reappear beyond 256 tokens. A proxy must be able to see the effect it tests.
</details>

## Summary

- Turn the goal into a score that moves for the right reason, plus a guard score, and fix both pass marks before any run. Measure the present model first.
- Check the data: a longer context cannot learn from stories that are shorter than it.
- Work out the limits from serving and from the budget, and say which binds. Here memory allows 37 million weights; compute allows 8.
- Keep 20% for proxies and 10% in reserve, size the run by hand, and include attention, which adds 39% at 1,024 tokens.
- Build gates with costs, pass rules and failure actions fixed in advance, write it on one page, and answer five objections with numbers.

**Next: [6.34 Mixture of Experts](34-mixture-of-experts.md).** A plan names its options before it chooses. The first option is a model that is much larger than its cost per token: a mixture of experts.

## Further reading

- Godbole and others, [*Deep Learning Tuning Playbook*](https://github.com/google-research/tuning_playbook). Its "incremental tuning strategy" and "exploration vs exploitation" sections are a careful way to spend a budget in stages. Opened 25 December 2026.
- Hoffmann and others, [*Training Compute-Optimal Large Language Models*](https://arxiv.org/abs/2203.15556) (2022). Where the 20-tokens rule of section 5 comes from. Opened 25 December 2026.
- Sardana and others, [*Beyond Chinchilla-Optimal: Accounting for Inference in Language Model Scaling Laws*](https://arxiv.org/abs/2401.00448) (2024). Why a model that will be served a lot, as on a phone, should be smaller and trained longer. Opened 25 December 2026.
