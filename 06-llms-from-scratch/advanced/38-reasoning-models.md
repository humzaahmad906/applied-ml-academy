# 6.38 Reasoning Models and Test-Time Compute

Ask a language model for 17 x 24 and demand one token as the reply. The model gets one pass through its layers. Ask whether a hard theorem is true, and it gets exactly the same. A fixed stack of layers does not think longer because the question is harder.

There is a way out that needs no new architecture: let the model write more tokens. Sometimes this extra work buys a lot. Sometimes it makes a wrong answer *more* certain, and we will work out by hand when that happens.

By the end you will be able to:

- explain why written steps help, and why long chains break
- calculate what voting and best-of-n can and cannot give you
- choose between scoring the answer and scoring each step
- explain how reasoning is trained, including the four changes of DAPO and the recipe of DeepSeek-R1
- set a thinking budget with a sum

**You need:** lessons [6.11](../beginner/11-decoding.md) (sampling) and [6.25](../intermediate/25-post-training-theory.md) (reward models), and [lesson 7.35](../../07-llm-applications/advanced/35-grpo.md) for GRPO by hand. **Time:** about 2 hours with the lab.

The code is in [`code/reasoning_lab.py`](../code/reasoning_lab.py). It simulates the solver, so it needs no model.

## 1. Why written steps help

A **chain of thought** is the text that a model writes between the question and the answer:

```text
17 x 24 = 17 x 20 + 17 x 4
        = 340 + 68
        = 408
```

Two things happen here.

**More steps in a row.** Our small model has 6 layers. Work that needs ten steps, each using the result of the one before, does not fit into 6 layers. But 30 written tokens are 30 passes in a row, and each one can read what was written before. For some tasks this is proved. [Merrill and Sabharwal](https://arxiv.org/abs/2310.07923) show that standard transformers that answer at once cannot solve some simple problems, such as following a finite-state machine, and that intermediate tokens extend what they can do.

**A place to keep results.** Once 340 is written down, every later token can look at it with attention.

So a chain is a waste on a question without partial results, such as "What is the capital of France?"

[Wei et al.](https://arxiv.org/abs/2201.11903) made the idea popular in 2022 by putting worked examples with written steps into the prompt. It helped, but only in sufficiently large models. Section 2 shows one reason why.

But the chain is no true record of why the model answered. [Turpin et al.](https://arxiv.org/abs/2305.04388) reordered the options in a prompt's examples so that the right one was always (A). The models drifted towards (A), and their explanations never mentioned it.

## 2. Why long chains break

Suppose a solution has $K$ steps, each step is right with chance $s$, and one wrong step ruins the answer. If the steps are independent:

$$
P(\text{all right}) = s^K
$$

With $s = 0.98$ and $K = 50$ that is $0.98^{50} = 0.364$. A model that is right 98% of the time at each step fails almost two times out of three. With $s = 0.9$ it gets there after only ten: $0.9^{10} = 0.349$.

Now let the model check itself. After each step it notices a mistake with chance $d$ and does the step again. (We assume that it never rejects a correct step.) One try ends right with chance $s$, or wrong and unnoticed with chance $(1-s)(1-d)$. Otherwise it starts over, which does not change the odds. So:

$$
s' = \frac{s}{s + (1-s)(1-d)}
$$

With $s = 0.98$ and $d = 0.8$: $s' = 0.98 / (0.98 + 0.02 \times 0.2) = 0.98/0.984 = 0.99593$. Over 50 steps, $0.99593^{50} = 0.816$.

Checking took us from 36% to 82%. A model that can notice and repair mistakes can use a long chain. A model that cannot only gets more chances to slip.

## 3. Ask many times and vote

The simplest way to use more compute is to sample $n$ chains at a temperature above 0, take the final answer from each, and return the most common one. This is **self-consistency** ([Wang et al., 2022](https://arxiv.org/abs/2203.11171)).

### The sum behind it

Start with the harshest case: there are only two possible answers. Each sample is right with chance $p$, independently. With $n$ odd, the vote is right if more than half of the samples are:

$$
P(\text{vote right}) = \sum_{k > n/2} \binom{n}{k} p^k (1-p)^{n-k}
$$

For $n = 5$ and $p = 0.6$, we need 3, 4 or 5 right:

$$
10 \times 0.6^3 \times 0.4^2 + 5 \times 0.6^4 \times 0.4 + 0.6^5 = 0.3456 + 0.2592 + 0.0778 = 0.683
$$

For $p = 0.4$ the same sum gives 0.317. **Voting made it worse.** A vote pushes the result towards whatever the model says most often. Above one half that is the truth. Below one half it is the mistake.

### With many possible answers

Most questions have more than one wrong answer. Then the right answer does not need half of the votes. It only needs to be the most common one. Take $p = 0.4$ again:

| The other 60% of the samples | Vote with $n = 1$ | $n = 5$ | $n = 15$ |
|---|---|---|---|
| spread over four answers, 0.15 each | 0.400 | 0.549 | 0.780 |
| 0.45 on one tempting mistake, 0.15 on another | 0.400 | 0.415 | 0.410 |

(These are exact sums over all possible vote counts, with ties split evenly.) With very many samples, the first row goes to 1 and the second to 0.

So the question to ask is not "how often is my model right?" but **"is the right answer more common than its most common mistake?"**

### Samples are not independent

If a model misreads a question, it tends to misread it every time. Say that in 20% of the questions every sample falls into the same trap, and that in the other 80% each sample is right with chance 0.75. One sample is then right with chance $0.8 \times 0.75 = 0.6$, the same as in our first example. But no vote can ever pass 0.8, because the trapped questions stay wrong for any $n$.

**The accuracy of one sample does not tell you what voting will bring.** Measure the curve.

### What was reported

In the paper, voting beat a single greedy chain by 17.9 points on GSM8K (school maths) and by 3.9 points on ARC-challenge (science questions). They sampled 40 chains, but advise starting with 5 or 10, because the gain levels off quickly. Low agreement between samples was also a sign of a wrong answer.

Voting needs answers that can be compared: "24" and "24.0" must count as one vote, and an essay cannot be counted at all.

## 4. Pick the best one

Look again at $n = 5$, but ask whether *at least one* sample is right:

$$
P(\text{at least one}) = 1 - (1-p)^n
$$

For $p = 0.6$ that is $1 - 0.4^5 = 0.990$. For $p = 0.4$ it is $1 - 0.6^5 = 0.922$. This number is called **pass@5**. The votes gave 0.683 and 0.317. The right answer is nearly always in the pile, and voting does not find it.

A judge could. In **best-of-n** we sample $n$ solutions, score each with a **verifier**, and return the highest. pass@n is the ceiling, reached only by a perfect verifier. For most tasks the verifier is a trained model, and it makes mistakes.

We take the *maximum* of $n$ scores, and a maximum looks for extremes. Suppose 1 wrong solution in 100 is written so that it fools the verifier completely. Among 5 wrong solutions, the chance to meet at least one of them is $1 - 0.99^5 = 4.9\%$. Among 100, it is $1 - 0.99^{100} = 63.4\%$.

[Cobbe et al.](https://arxiv.org/abs/2110.14168), who introduced GSM8K, saw this with a trained verifier. Accuracy rose up to 400 solutions per question, and then went down. Their explanation: search finds solutions that fool the verifier. It is reward hacking (lesson 7.35) without any training.

## 5. Score the answer or score each step?

A verifier can be trained in two ways.

- An **outcome reward model** (ORM) sees whether the final answer was right. Labels are cheap, but a solution with a wrong step and a lucky answer counts as good.
- A **process reward model** (PRM) gives every step a score: the chance that this step is correct. It can say *where* a solution went wrong.

![An outcome score judges the end of a solution. A process score judges every step](../images/step-scores.svg)

### From step scores to one number

To rank solutions we need one number per solution. Two common choices are the product and the minimum. Take two solutions with four steps:

| Step scores | Product | Minimum |
|---|---|---|
| 0.9, 0.9, 0.9, 0.9 | $0.9^4 = 0.656$ | 0.9 |
| 0.99, 0.99, 0.5, 0.99 | $0.99^3 \times 0.5 = 0.485$ | 0.5 |

Both put the first solution ahead, and the minimum names the bad step directly. The product has a side effect: twenty steps at 0.97 give $0.97^{20} = 0.544$, less than the 0.656 above.

In [*Let's Verify Step by Step*](https://arxiv.org/abs/2305.20050) (Lightman et al., 2023) the choice hardly mattered: 78.2% with the product and 77.6% with the minimum. What did matter was the kind of label. Choosing among 1,860 solutions per problem, the PRM solved 78.2% of a test set from MATH, the ORM 72.4% and voting 69.6%. The price was 800,000 step labels from people.

### Labels without people

[Math-Shepherd](https://arxiv.org/abs/2312.08935) replaced the people with sampling. Stand at step $i$, let a model finish the solution $N$ times, and count how many endings reach the known answer:

- **soft label:** the share of endings that are right
- **hard label:** 1 if at least one ending is right, else 0

With $N = 8$ and 6 right endings, the soft label is 0.75 and the hard label is 1.

How far can we trust these? If the true share is 0.75, the soft label has a standard deviation of $\sqrt{0.75 \times 0.25 / 8} = 0.153$, so labels of 0.6 and 0.9 are both ordinary. The hard label has a different problem. Suppose a step is *wrong*, but an ending still stumbles onto the right answer 5% of the time. Then the chance of at least one hit in 8 is $1 - 0.95^8 = 0.337$. A third of such wrong steps get the label "good", and more endings make it worse.

## 6. Where to spend the compute

| Way | Tokens | Waiting time | Needs |
|---|---|---|---|
| One longer chain | more | longer | a model that repairs its mistakes |
| $n$ chains and a vote | $n$ times | one chain, side by side | comparable answers |
| $n$ chains and a verifier | $n$ times, plus scoring | one chain, plus scoring | a tested verifier |

**Can this replace a bigger model?** [Snell et al.](https://arxiv.org/abs/2408.03314) (2024) compared the two at equal compute on MATH, against a model about 14 times larger. Two things decide. The first is difficulty: on questions that the small model can sometimes solve, test-time compute could win, but on the hardest ones a larger model was the better investment. The second is traffic. Training is paid once, thinking on every request. The more requests you serve, the better the case for the larger model.

Section 4 explains the first point. If $p$ is zero, $1 - (1-p)^n$ is zero for any $n$. Test-time compute multiplies a chance that is already there.

## 7. Training a model to reason

So far the model was fixed. Now we train it to write one good long chain. When code can check the final answer, we can use reinforcement learning. This is called **RLVR**, reinforcement learning with verifiable rewards. Lesson 7.35 derives the policy gradient. Here we ask what it does with a right-or-wrong reward.

### What the gradient compares

Let $p$ be the chance of a right answer to one question, and $g = \nabla \ln \pi(y)$ the push that makes answer $y$ more likely. The reward is 1 or 0, so the policy gradient is

$$
\nabla p = p\, g_R
$$

where $g_R$ is the average of $g$ over the right answers. Let $g_W$ be the average over the wrong ones. The average of $g$ over *all* answers is zero (step 3 in lesson 7.35), so $p\, g_R + (1-p)\, g_W = 0$, which gives $g_W = -\frac{p}{1-p}\, g_R$. Then

$$
g_R - g_W = g_R\left(1 + \frac{p}{1-p}\right) = \frac{g_R}{1-p}
\quad\Rightarrow\quad
\boxed{\nabla p = p\,(1-p)\,(g_R - g_W)}
$$

The model moves towards whatever its right answers have *in common that its wrong answers lack*. If right answers contain more checking, checking gets reinforced. So does anything else that goes with a right answer.

The factor $p(1-p)$ says which questions teach. At $p = 0.5$ it is 0.25. At $p = 0.05$ it is 0.0475, and at 0 or 1 nothing is learned. The reward can only strengthen behaviour that already happens sometimes.

### The simplest version: keep the right ones

You can use this without any reinforcement learning code. The loop is called **expert iteration**:

1. Sample several answers to each question from the current model.
2. Keep the ones that pass the check.
3. Fine-tune on them, with the ordinary loss of lesson 6.25.
4. Repeat with the new model.

Why does it work? Fine-tuning pushes along $g$ for every kept answer, and a wrong answer adds nothing. Averaged over all samples, the first push is $p\, g_R$, and that is $\nabla p$ from above. **The first step of expert iteration is a policy gradient step.** After that the two part. Expert iteration keeps training on the same answers, while the policy gradient samples new ones. And it never pushes *down* on wrong answers.

**Easy questions take over.** Sample 8 answers each. A question with $p = 0.9$ gives 7.2 kept answers on average, one with $p = 0.1$ gives 0.8. The easy one gets 9 times the weight, and there is little left to learn from it. So keep at most a few *different* answers per question. The hard one yields at least one answer with chance $1 - 0.9^8 = 57\%$. If training lifts it to $p = 0.3$, the next round gives 2.4. This is why you repeat.

**Lucky answers get in.** Take multiple choice with four options. The model knows half of the questions and gets those right 90% of the time. On the others it guesses, and is right 25% of the time. Of the kept answers, $0.125 / (0.45 + 0.125) = 22\%$ are guesses with invented reasoning. Prefer questions where a guess rarely hits, and read a sample of what you keep.

The name comes from [work on board games](https://arxiv.org/abs/1705.08439) (2017), where a tree search played the expert. For language models, [STaR](https://arxiv.org/abs/2203.14465) (2022) added a trick for failed questions: show the model the right answer, and let it write the reasoning. [Yuan et al.](https://arxiv.org/abs/2308.01825) pooled correct samples from several models, and report 49.3% on GSM8K for a 7B model, against 35.9% with plain fine-tuning. More *different* solutions helped more.

Try this before GRPO. It needs only a sampler, a check and the trainer you already have.

### DAPO: four repairs

[DAPO](https://arxiv.org/abs/2503.14476) (2025) lists what went wrong with plain GRPO on long chains, and changes four things.

**1. A higher upper clip.** GRPO stops rewarding a token once its chance has grown by a factor $1 + \varepsilon$ in one round. With $\varepsilon = 0.2$, a token at 0.9 has a limit of 1.08, which is no limit at all. A rare token at 0.01 is stopped at 0.012. So common habits grow freely and rare ideas do not, and the model loses variety. DAPO keeps the lower limit at 0.2 and raises the upper one to 0.28.

**2. Drop the groups that teach nothing.** If all answers in a group are right, or all are wrong, every advantage is 0. DAPO keeps sampling until the batch contains only mixed groups. This is the factor $p(1-p)$ again.

**3. Average over tokens, not over answers.** Take one answer with 100 tokens and one with 900. If you first average inside each answer, a token in the short one weighs $\frac{1}{2 \times 100} = 0.005$ and a token in the long one $\frac{1}{2 \times 900} = 0.00056$, nine times less. Then endless repetition in long answers is barely punished. DAPO gives each of the 1,000 tokens the same weight, 0.001.

**4. A soft limit on length.** An answer cut off at the limit gets a bad reward even if its reasoning was fine. DAPO adds a penalty that grows slowly before the limit. With $L_{max} = 20{,}480$ and a zone of $L_{cache} = 4{,}096$:

$$
\text{penalty} = \frac{(L_{max} - L_{cache}) - |y|}{L_{cache}}
$$

It starts at 16,384 tokens. At 18,432 it is $(16{,}384 - 18{,}432)/4{,}096 = -0.5$, and from 20,480 on it is -1.

DAPO also removes the KL term of lesson 6.25. For long reasoning, the authors say, the model moves far from where it started anyway. The paper adds the repairs one after another, and the score on AIME 2024 (a maths competition) rises from 30 for plain GRPO to 50. That does not tell you what each repair is worth alone.

`dapo_loss` in the script holds repairs 1 and 3.

### The recipe of DeepSeek-R1

The [R1 paper](https://arxiv.org/abs/2501.12948) describes two models.

**R1-Zero** starts from a base model, with no supervised fine-tuning in between. The reward has two parts: is the answer right, and is the reasoning inside the `<think>` tags? The average score on AIME 2024 rose from 15.6% to 77.9% during training, and the answers grew longer. The model began to check itself and to start again, without a single example of that. But its chains were hard to read and mixed English with Chinese.

**R1** repairs that in four stages:

1. **Cold start:** fine-tune on a few thousand long, readable examples.
2. **First RL stage:** checkable rewards, plus a reward for staying in one language. The paper notes that this last reward costs a little performance.
3. **Sample and filter:** let the model from stage 2 write solutions, keep the correct and readable ones, and fine-tune on about 800,000 examples, of which about 600,000 are reasoning.
4. **Second RL stage:** reasoning again, plus a reward model for general helpfulness.

The team did not reward steps. Their reasons: a "step" is hard to define, automatic step labels may be poor, and a learned judge invites reward hacking. They still call PRMs useful for *ranking* solutions.

A 32B model trained on R1's answers with plain supervised learning then beat the same size of model trained with RL directly, on every benchmark in their comparison. Lesson [6.26](../intermediate/26-distillation.md) explains distillation.

### New skill, or a better aim?

[Yue et al.](https://arxiv.org/abs/2504.13837) (2025) compared models before and after RLVR with pass@k. For small $k$ the trained model wins. For $k$ in the tens or hundreds, the base model passes it. Their reading: training made good answers *more likely*, but added no solutions that the base model could never find. Our gradient fits this picture, since it only strengthens what was sampled. So measure pass@k of the base model on your task first. If it is near zero even for large $k$, better data or a better base model will probably do more than RL.

## 8. The lab

> Run it yourself: `cd 06-llms-from-scratch/code && python reasoning_lab.py vote`

Three worlds, and in each one a sample is right 40% of the time: with a single possible mistake, with ten, and with ten plus a trap that catches every sample in 30% of the questions. Follow each voting curve from $n = 1$ to $n = 65$. A falling curve means that the most common answer is a mistake. Rising and then flat below 1 is the sign of shared mistakes. (The command `steps` tests the sampled labels of section 5.)

> Run it yourself: `python reasoning_lab.py best`

This picks the best of $n$ with four verifiers: one that only guesses, a weak one, a good one, and the good one when 2% of the wrong answers can fool it. The first should stay near 0.4; if not, the code is wrong. If the last two part as $n$ grows, you are watching search find the holes in the judge.

**Your own model.** Take a few hundred questions with known answers, sample 17 answers for each, and save them in the format shown at the top of the script.

> Run it yourself: `python reasoning_lab.py mine answers.jsonl`

| What you see | What to do |
|---|---|
| Vote rises, then goes flat | Use the smallest $n$ on the flat part |
| Vote is flat or falls, "at least one right" is high | Voting is the wrong tool. A verifier could help |
| Both stay low | More samples will not help. Change the model or the data |

Choose $n$ on one set of questions, and report the result on another with a range ([lesson 7.5](../../07-llm-applications/beginner/05-build-the-test-first.md)).

## 9. Setting a thinking budget

[s1](https://arxiv.org/abs/2501.19393) (2025) controls the length of thinking with two small tricks. To stop early, force the token that ends the thinking. To go on, block that token and append the word "Wait". Scores rose, then flattened at about six forced continuations. Forcing more led to loops.

So treat thinking as a purchase. If going from one budget to the next raises accuracy by $\Delta a$ and costs $\Delta T$ tokens, a right answer is worth $v$ and a token costs $c$, then go on only while

$$
\Delta a \cdot v > \Delta T \cdot c
$$

An example with made-up numbers. A right answer saves 0.50 dollars, and output costs 10 dollars per million tokens, so 0.00001 per token.

| Budget | Accuracy | Extra value | Extra cost | Worth it? |
|---|---|---|---|---|
| 500 tokens | 0.70 | | | |
| 2,000 | 0.78 | $0.08 \times 0.50 = 0.040$ | $1{,}500 \times 0.00001 = 0.015$ | yes |
| 8,000 | 0.80 | $0.02 \times 0.50 = 0.010$ | $6{,}000 \times 0.00001 = 0.060$ | no |

If a right answer were worth 10 dollars, the last step would add 0.20 and the decision would flip. Do this for each kind of question, because easy ones may need no thinking at all.

## Exercises

**1. Three votes.** Work out the vote for $n = 3$ with two possible answers and $p = 0.4$. (Answer: $3 \times 0.16 \times 0.6 + 0.064 = 0.352$.)

**2. Checking.** A chain has 20 steps with $s = 0.95$. How likely is a perfect chain without checking, and with $d = 0.5$? (Answer: $0.95^{20} = 0.358$. With checking $s' = 0.95/(0.95 + 0.05 \times 0.5) = 0.97436$, and $s'^{20} = 0.595$.)

**3. Harder.** Change `best_of_n` so that it first groups the solutions by answer, adds up the verifier scores inside each group, and returns the group with the highest total. Take the answers from `simulate_answers`, and use scores that are never negative. When should it beat plain best-of-n? (Answer: when a few wrong solutions fool the verifier, because one high score can no longer win alone. It should do worse when the wrong solutions agree with each other.)

## Check yourself

<details>
<summary>pass@20 is 95%, the vote of 20 gives 50%. What does the gap tell you?</summary>

The right answer is almost always among the samples, but it is often not the most common. A good verifier could find it.
</details>

<details>
<summary>Why can best-of-n get worse with more samples?</summary>

More samples mean more chances that a wrong solution fools the verifier and lands on top.
</details>

<details>
<summary>Why does RLVR teach nothing on a question the model never solves?</summary>

There is no difference between right and wrong answers to learn from. The factor p(1 - p) is zero.
</details>

## Summary

- Written steps give a model more passes in a row. Long chains need a model that catches its own mistakes.
- Voting strengthens the most common answer, right or wrong. Shared mistakes put a ceiling on it.
- pass@n is the limit for a perfect verifier. A real one can be fooled, and more search finds the holes.
- RLVR pushes towards what right answers have and wrong ones lack. Expert iteration is its simplest form: sample, keep the right ones, fine-tune, repeat.
- More thinking is a purchase. Compare the extra accuracy with the extra tokens.

**Next: [6.39 Inside an RL Run: Rollouts, Judges and Stale Weights](39-inside-an-rl-run.md).** A reasoning recipe is a loop: write answers, judge them, update, repeat. Next we look inside that loop as a system, where most of the time and many of the bugs are.

## Further reading

All opened on 23 December 2026.

- Lightman et al., [*Let's Verify Step by Step*](https://arxiv.org/abs/2305.20050) (2023). The appendix compares ways to combine step scores.
- DeepSeek-AI, [*DeepSeek-R1*](https://arxiv.org/abs/2501.12948) (2025). Read the unsuccessful attempts too.
