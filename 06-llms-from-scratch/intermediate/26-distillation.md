# 6.26 Distillation

Our 6-layer story model from [6.10](../beginner/10-training-loop.md) has 5,836,032 parameters. Suppose it must run somewhere small, and only 2 layers fit: 2,688,256 parameters. The obvious plan is to train the 2-layer model on the same stories in the same way.

That throws away the best thing we own. The big model has already learned which next tokens are likely, at every position of every story. The small model, trained on text, sees only the one token that happened to come next. **Distillation** trains the small model, the **student**, on what the big one, the **teacher**, believes.

By the end you will be able to:

- show why a teacher's full distribution teaches more than the one real token
- derive why a temperature needs a factor $T^2$
- choose between the two directions of KL, and say what each does to a student
- explain sequence-level and on-policy distillation as two ways to measure KL over whole answers
- say when distillation fails: different tokenizers, a teacher that is too large, and licence terms

**You need:** the KL divergence from lesson 2.22 (Entropy, cross-entropy and KL), the softmax gradient from lesson 2.23 (Softmax and its gradient), sampling from [6.11](../beginner/11-decoding.md), and [6.25](25-post-training-theory.md). **Time:** about 2 hours, plus training time for the lab.

The code is in [`code/distill_lab.py`](../code/distill_lab.py).

## 1. The problem: one token at a time

Take one position: "Lily went to the park with her ___". Suppose the true chances of the next token are $p = [0.5, 0.3, 0.2]$ for "mom", "dog" and "friend". The story file contains one of them, say "dog". The student, with chances $q$, is trained on that one token.

By lesson 2.23, the gradient of the cross-entropy with respect to the student's logits is $q - e_y$, where $e_y$ is a vector with a 1 at the real token. The real token is a random draw from $p$, so the gradient is random too:

- **On average** it is $q - p$. That is the signal we want.
- **Its noise**, the expected squared distance from that average, is $\sum_i p_i (1 - p_i) = 1 - \sum_i p_i^2$.

For our $p$ the noise is $1 - (0.25 + 0.09 + 0.04) = 0.62$. Now say the student is already close, with $q = [0.6, 0.3, 0.1]$. The signal has size $\|q - p\|^2 = 0.01 + 0 + 0.01 = 0.02$. The noise is 31 times larger. You would need about 31 real tokens after this exact context before the noise in their average fell to the size of the signal. But a context of a dozen tokens almost never appears twice.

A teacher that knows $p$ can hand it over directly. The target is then $p$ itself, the gradient is exactly $q - p$, and the noise is zero. A **soft target** is the average of all the hard labels the teacher could have drawn.

The teacher does not know the true $p$, of course. It gives its own estimate, mistakes included, so the student learns faster towards the teacher, not past it.

## 2. Soft targets and temperature

[Hinton, Vinyals and Dean](https://arxiv.org/abs/1503.02531) named the method in 2015. A good teacher is often very sure of itself, so the useful part, the ranking of the wrong tokens, sits in tiny numbers.

So divide the logits by a **temperature** $T$ before the softmax, for teacher and student alike:

$$
p_i(T) = \frac{e^{v_i / T}}{\sum_j e^{v_j / T}}
$$

Take teacher logits $v = [4, 2, 0]$:

| $T$ | Teacher's chances |
|---|---|
| 1 | 0.867, 0.117, 0.016 |
| 2 | 0.665, 0.245, 0.090 |
| 4 | 0.506, 0.307, 0.186 |
| 10 | 0.402, 0.329, 0.269 |

At $T = 1$ the third token is nearly invisible. At $T = 2$ the student is told clearly that it is less likely than the second, but not impossible.

### Why the loss needs $T^2$

The soft loss is the KL from teacher to student, both at temperature $T$. Call the student's logits $z$. The derivative with respect to $z_i$ is the softmax gradient, with one extra factor $1/T$ from the division inside:

$$
\frac{\partial}{\partial z_i} \text{KL}\big(p(T) \,\|\, q(T)\big) = \frac{1}{T}\big(q_i(T) - p_i(T)\big)
$$

Now let $T$ grow. Then $e^{v_i/T} \approx 1 + v_i/T$, and if the logits of each model add up to zero (subtracting a constant never changes a softmax), the sum below is about $N$, the number of tokens:

$$
p_i(T) \approx \frac{1 + v_i/T}{N}
\qquad
q_i(T) - p_i(T) \approx \frac{z_i - v_i}{N T}
$$

Put it into the derivative:

$$
\frac{\partial}{\partial z_i} \text{KL} \approx \frac{z_i - v_i}{N T^2}
$$

Two things follow. **The gradient shrinks like $1/T^2$**, so if you raise $T$ without a correction, you also quietly lower the learning rate. Multiplying the loss by $T^2$ undoes that. And at high $T$, the soft loss is the same as making the student's logits equal the teacher's: **matching logits is distillation at very high temperature**.

Check it with the student $z = [2, 2, 0]$. With zero means, $z - \bar z = [0.67, 0.67, -1.33]$ and $v - \bar v = [2, 0, -2]$, so the limit is $\frac{1}{3}[-1.33, 0.67, 0.67] = [-0.444, 0.222, 0.222]$. The gradient of $T^2 \times \text{KL}$, worked out exactly:

| $T$ | Gradient of $T^2 \times$ KL |
|---|---|
| 1 | -0.399, 0.351, 0.048 |
| 2 | -0.486, 0.355, 0.131 |
| 10 | -0.470, 0.258, 0.212 |
| 100 | -0.447, 0.226, 0.221 |

The size stays about the same at every temperature and moves towards the limit. Without the factor, the row for $T = 10$ would be a hundred times smaller.

Which $T$ is best? In Hinton's experiments on handwritten digits, students with 300 or more units per layer did about equally well for any temperature above 8, and a student with 30 units did clearly better between 2.5 and 4. A very small student seems better off ignoring the teacher's most negative logits. Tune $T$ on held-out data.

Many recipes also add the ordinary loss on the real token, with a weight: the teacher's opinion plus the truth.

## 3. Which KL?

KL has a direction (lesson 2.22). Distillation must pick one.

- **Forward KL**, $\text{KL}(p \,\|\, q)$, teacher first. Averaged over the teacher's chances, so the student pays heavily wherever the teacher has mass and it does not.
- **Reverse KL**, $\text{KL}(q \,\|\, p)$, student first. Averaged over the student's own chances, so it pays for putting mass where the teacher does not.

A worked example. The teacher thinks two tokens are equally good and one is bad: $p = [0.49, 0.02, 0.49]$. Two students cannot copy that exactly:

![The teacher with two good tokens, a student that spreads out, and a student that picks one](../images/two-kls.svg)

**Forward, student A** $= [0.3, 0.4, 0.3]$:

$$
0.49 \ln\frac{0.49}{0.3} + 0.02 \ln\frac{0.02}{0.4} + 0.49 \ln\frac{0.49}{0.3} = 0.240 - 0.060 + 0.240 = 0.421
$$

**Forward, student B** $= [0.9, 0.05, 0.05]$: $-0.298 - 0.018 + 1.118 = 0.802$. B is punished for nearly ignoring the third token.

**Reverse, student A**: $0.3 \ln\frac{0.3}{0.49} + 0.4 \ln\frac{0.4}{0.02} + 0.3 \ln\frac{0.3}{0.49} = -0.147 + 1.198 - 0.147 = 0.904$. The big cost is the 0.4 on the bad token.

**Reverse, student B**: $0.547 + 0.046 - 0.114 = 0.479$.

So the two directions disagree about which student is better. Forward KL prefers A: it **covers** everything the teacher allows, and hardly minds that it also put 0.4 on a token the teacher thought nearly impossible. Reverse KL prefers B: it **seeks one mode** and stays where the teacher is confident, at the price of dropping a good option.

When sampling, student A writes the bad token 40% of the time. Student B writes a good one 90% of the time, but rarely the other good one. A small student that cannot copy every mode will either write some nonsense or lose some variety. The [MiniLLM paper](https://arxiv.org/abs/2306.08543) argues for reverse KL for this reason: forward KL makes the student give too much probability to the "empty" regions of the teacher's distribution. The [GKD paper](https://arxiv.org/abs/2306.13649) found that the best divergence depended on the task, and that mode-seeking ones gave less varied text.

## 4. From tokens to whole answers

What we really want to match is the probability of whole answers. An answer's probability is a product over its tokens, so the KL between two models over whole answers splits into a sum. For forward KL:

$$
\text{KL}(p \,\|\, q) = \sum_t \mathbb{E}_{y_{<t} \sim p}\Big[\text{KL}\big(p(\cdot \mid y_{<t}) \,\|\, q(\cdot \mid y_{<t})\big)\Big]
$$

The KL at each position, averaged over beginnings $y_{<t}$ **written by the first model**. For reverse KL the beginnings come from the student.

**By hand, with two tokens.** Each token is a or b. The teacher picks a first with 0.8, then a with 0.9 after a, and 0.5 after b. The student says 0.6, then 0.7 after a, and 0.1 after b.

- First token: $0.8 \ln\frac{0.8}{0.6} + 0.2 \ln\frac{0.2}{0.4} = 0.0915$
- Second token after a: $0.9 \ln\frac{0.9}{0.7} + 0.1 \ln\frac{0.1}{0.3} = 0.1163$
- Second token after b: $0.5 \ln\frac{0.5}{0.1} + 0.5 \ln\frac{0.5}{0.9} = 0.5108$

The beginnings come from the teacher, so weight them 0.8 and 0.2: $0.0915 + 0.8 \times 0.1163 + 0.2 \times 0.5108 = 0.2867$. Working directly with the four whole answers aa, ab, ba, bb gives 0.2867 too. The `maths` command checks both directions.

This one formula sorts all the methods. **Who writes the beginnings?**

| Method | Beginnings come from | Target at each position | Which KL |
|---|---|---|---|
| Soft targets on our text (section 2) | the data | the teacher's full distribution | forward, with the data standing in for the teacher |
| Sequence-level | the teacher, by sampling | the token the teacher wrote | forward, estimated from samples |
| On-policy | the student | the teacher's full distribution | reverse |

## 5. Sequence-level: train on the teacher's writing

[Kim and Rush](https://arxiv.org/abs/1606.07947) had the teacher write, and trained the student with the plain next-token loss on what it wrote. If the teacher samples, this estimates the forward KL over whole answers, from samples. They used beam search instead, to approximate the teacher's single most likely answer.

That sounds like a poor approximation. In their German to English model, the greedy answer held on average only 1.3% of the teacher's probability. It still worked well. The student also became much more certain: in English to German, its own most likely answer held 16.9% of its probability, against 0.9% for a student trained on the real data. So these students did well with simple greedy decoding, without beam search.

The big advantage: **it needs only text**. No logits and no shared vocabulary, so it is the only choice when the teacher is behind an API.

## 6. On-policy: let the student write

So far the student trains on beginnings it did not write. At use, it continues its *own* text. After its first odd token it is somewhere it never trained on. This is **exposure bias**.

**On-policy distillation** fixes it. The student writes. The teacher reads the student's text and gives, at every position, its full distribution. The student lowers the reverse KL there:

```python
def reverse_kl(student_logits, teacher_logits):
    student = F.log_softmax(student_logits.float(), dim=-1)
    teacher = F.log_softmax(teacher_logits.float(), dim=-1)
    return (student.exp() * (student - teacher)).sum(-1).mean()
```

Both logits are computed on the student's sample. This is exact at each position, but it ignores how today's token changes which positions come later. [Thinking Machines Lab](https://thinkingmachines.ai/blog/on-policy-distillation/) reports leaving that out on purpose too.

**It is the objective of 6.25 again.** There we maximised $\mathbb{E}_\pi[r] - \beta\, \text{KL}(\pi \,\|\, \pi_{\text{ref}})$. Take a reward of $r(y) = \ln \pi_T(y)$, the teacher's log-probability, set $\beta = 1$, and let the reference be uniform over all answers. The best policy is then the reference times $e^{r}$, which is $\pi_T$ itself. So on-policy distillation is reinforcement learning with a reward that the teacher hands out **at every token**, not once per answer. This is the usual explanation for why it can need far less compute than learning from one score at the end.

The [Qwen3 report](https://arxiv.org/abs/2505.09388) compares the two from the same 8-billion-parameter starting point (its Table 21). Reinforcement learning reached 67.6 on the AIME'24 maths test in 17,920 GPU hours. On-policy distillation from a larger teacher reached 74.4 in 1,800 GPU hours. The teachers were larger Qwen3 models.

The cost is the sampling: the student writes in every step of training, which is slow (lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md)), and the teacher stays loaded to read.

### Reasoning distillation

The best-known case of sequence-level distillation is reasoning. The [first version of the DeepSeek-R1 paper](https://arxiv.org/abs/2501.12948v1) fine-tuned six smaller open models, from 1.5 to 70 billion parameters, on 800,000 samples curated with R1. Only SFT, no reinforcement learning. They also ran large-scale reinforcement learning directly on a 32-billion-parameter base model. On AIME 2024, the distilled 32B model scored 72.6, and the one trained by reinforcement learning scored 47.0 (their Table 6). Their conclusion: copying what a stronger model found is cheaper than finding it again, while going beyond the teacher may still need more reinforcement learning. Lesson [6.38](../advanced/38-reasoning-models.md) shows how the teacher learned it.

The student also copies the teacher's habits. Say the teacher writes 5,000 tokens of thinking for an easy question. Then so will the student, and every one of them costs money at use.

## 7. Build it

The soft loss is a few lines:

```python
def soft_loss(student_logits, teacher_logits, T=2.0):
    teacher = F.log_softmax(teacher_logits.float() / T, dim=-1)
    student = F.log_softmax(student_logits.float() / T, dim=-1)
    per_token = (teacher.exp() * (teacher - student)).sum(-1)
    return per_token.mean() * T * T
```

- **Both use the same $T$.** At use, the student runs at $T = 1$.
- **`.float()` before the softmax.** bf16 keeps only about three significant digits, so the small differences between unlikely tokens get lost.
- **The mean is over tokens, not over the vocabulary.** PyTorch's `F.kl_div` with its default `reduction="mean"` divides by the vocabulary size too, and its [documentation](https://docs.pytorch.org/docs/2.16/generated/torch.nn.functional.kl_div.html) warns that this is not the true KL. It also takes the student first, in logs, which is the reverse of the written order.

For sequence-level distillation, `teacher_pool` lets the teacher continue the first 16 tokens of each training window up to 257 tokens, with its KV cache from [6.12](../beginner/12-kv-cache.md). It samples at temperature 1 by default, and `--teacher-temperature 0` makes it greedy. With greedy choice, it must give the same tokens as running the whole text again at each step. That was checked on a small random model.

## 8. The real tool

[TRL](https://huggingface.co/docs/trl/distillation_trainer) has a `DistillationTrainer` for on-policy distillation (version 1.20.0, documentation checked on 23 December 2026):

```python
from datasets import load_dataset
from trl import DistillationTrainer

trainer = DistillationTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    teacher_model="Qwen/Qwen2.5-1.5B-Instruct",
    train_dataset=load_dataset("trl-lib/ultrafeedback-prompt", split="train"),
)
trainer.train()
```

- **The data is prompts only.** The student writes the answers.
- **`beta` picks the direction.** Its loss is a mix of the two KLs: `beta=0.0` gives forward KL, `beta=1.0` reverse. The default is 1.0. This is not the $\beta$ of 6.25.
- **`temperature`**, default 1.0, is used both for the student's sampling and for the loss.
- **The vocabularies must match.** The page says so outright for several teachers; logit-level matching needs it in every case.

For the mixes of section 4, the experimental [`GKDTrainer`](https://huggingface.co/docs/trl/gkd_trainer) has `lmbda`, the share of batches the student writes, and `seq_kd=True`, which lets the teacher write.

## 9. The experiment

**The question.** For a 2-layer student, does it help to learn from the 6-layer teacher instead of from the text alone? And which way?

**The runs.** Three ways to train the same student, three seeds each:

| Run | Trains on | Loss |
|---|---|---|
| `hard` | real training windows | next-token loss on the real token |
| `soft` | the same windows | soft loss against the teacher, $T = 2$ |
| `sequence` | the teacher's writing, each started from 16 real tokens | next-token loss on the teacher's token |

**Keeping it fair.** All runs use the same number of windows (8,192), the same steps, batch size and learning rate. `hard` and `soft` use the very same windows, so only the target differs. The teacher was trained on the training file only, and the score is on the separate validation file, which no model has seen.

**The score.** Bits per byte on validation, from lesson [6.20](20-evaluating-base-models.md). Lower is better. The script prints each seed, the lowest and highest per method, and each method minus `hard`, seed by seed. It also prints the teacher's own score, a useful ceiling.

> Run it yourself: `python distill_lab.py run --teacher ../runs/gpt2_style_seed0.pt --data-dir ../data`

How to read what comes out:

| What you see | What it means |
|---|---|
| `soft` below `hard` for all three seeds, by more than the spread of the seeds | The teacher's distribution helped this student |
| `soft` and `hard` overlap | No gain you can show at this budget. Try a smaller pool: soft targets should matter most when real data is short |
| `sequence` worse than `hard` | The teacher's sampled stories are worse data than real ones for this score. Read some of them |
| `sequence` better with `--teacher-temperature 0` | Greedy stories are more peaked, as in Kim and Rush. Check that they do not repeat ([6.11](../beginner/11-decoding.md)) |

Bits per byte measures how well the student predicts real stories. A student trained on greedy teacher text may score worse and still write nicer stories, so read ten samples from each, with the same seeds and prompts.

## 10. Where it breaks

**1. Different tokenizers.** Soft targets compare two distributions over the same tokens. With different vocabularies there is no row to compare, and even where tokens look alike, the two models cut text at different places. Then only text is left to share, which means sequence-level distillation.

**2. A teacher that is too good.** You might expect a better teacher to give a better student. [Cho and Hariharan](https://arxiv.org/abs/1910.01348) found that larger models often do not make better teachers, because small students cannot copy them, and that a teacher whose own training was stopped early can work better. [Mirzadeh et al.](https://arxiv.org/abs/1902.03393) proposed a middle-sized "teaching assistant" between the two. Cho and Hariharan tested a chain of steps like that and found it did not help in their setting. Test on your own pair of models.

**3. The teacher's mistakes become the student's.** Facts, biases and wordiness all come along.

**4. The terms of use.** Distilling from a model you do not own is a legal question first. Three examples, read on 23 December 2026:

- The [OpenAI terms of use](https://openai.com/policies/row-terms-of-use/) (effective 1 January 2026) say users may not "use Output to develop models that compete with OpenAI".
- The [Llama 3.1 licence](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) allows using its outputs to train another model. If you distribute that model, its name must begin with "Llama".
- The [DeepSeek-R1 model card](https://huggingface.co/deepseek-ai/DeepSeek-R1) says the weights are under the MIT licence and allow "distillation for training other LLMs".

Read your teacher's actual terms. This is not legal advice.

## Exercises

**1. By hand.** Teacher logits $[3, 1]$. Find the teacher's chances at $T = 1$ and at $T = 2$. (Answer: the gap is 2 at $T = 1$, so the first token gets $1/(1 + e^{-2}) = 0.881$ and the second 0.119. At $T = 2$ the gap is 1: 0.731 and 0.269.)

**2. Both directions.** The teacher is $[0.5, 0.5]$ and the student $[0.9, 0.1]$. Compute both KLs. (Answer: forward is $0.5 \ln(0.5/0.9) + 0.5 \ln(0.5/0.1) = -0.294 + 0.805 = 0.511$. Reverse is $0.9 \ln 1.8 + 0.1 \ln 0.2 = 0.529 - 0.161 = 0.368$. Reverse KL minds less that the student dropped half of the teacher's options.)

**3. Mix in the truth.** Add a weight $\alpha$ to `train_student` so the loss is $\alpha$ times the hard loss plus $(1 - \alpha)$ times the soft one, and try 0, 0.5 and 1 with three seeds. Which $\alpha$ do you choose, and on which data? (No fixed answer. Choose on a part of the training file you set aside, never on validation.)

**4. Harder.** Add an `onpolicy` method. Each step, let the student continue 16 real tokens with `teacher_pool` (it works for any model), run both models on the result, and train on `reverse_kl` for the positions after the prompt. Count the tokens it trains on, and compare with `soft` at an equal count. (No fixed answer. Report the time per step too. It will be much higher.)

## Check yourself

<details>
<summary>Why can one soft target teach more than one real token?</summary>

The real token is one draw from the right distribution. Its gradient is right on average but very noisy. The soft target is the average of all the draws, so its gradient has no noise from sampling.
</details>

<details>
<summary>Your student must write text that a reader trusts. Which KL do you lean towards?</summary>

Reverse KL. It punishes the student for writing what the teacher finds unlikely. It may lose some variety, so check that the answers are not all alike.
</details>

<details>
<summary>The teacher is behind an API that returns text only. What can you do?</summary>

Sequence-level distillation: collect its answers and train on them with the next-token loss. First check that its terms of use allow it.
</details>

## Summary

- A real token is a noisy sample of the next-token distribution. A teacher's soft target is the average itself, so each position teaches more.
- A temperature makes the small chances visible. The gradient then shrinks like $1/T^2$, so the loss is multiplied by $T^2$. At high $T$ it becomes logit matching.
- Forward KL makes the student cover all the teacher's options. Reverse KL makes it stay where the teacher is sure.
- Over whole answers, the question is who writes the beginnings. The data or the teacher gives forward KL and off-policy training. The student gives reverse KL and on-policy training, which is 6.25's objective with a reward at every token.
- It fails across tokenizers, with teachers that are too large for the student, and where the terms forbid it.

**Next: [6.27 Open a Released Model and Prove It Matches](27-open-a-released-model.md).** Until now every model was one we trained ourselves. Next we load a model that somebody else trained, and prove that our code computes exactly what theirs does.

## Further reading

- Hinton, Vinyals and Dean, [*Distilling the Knowledge in a Neural Network*](https://arxiv.org/abs/1503.02531) (2015). Section 2.1 has the $1/T^2$ argument.
- Kim and Rush, [*Sequence-Level Knowledge Distillation*](https://arxiv.org/abs/1606.07947) (2016). Training on the teacher's own writing.
- Agarwal et al., [*On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes*](https://arxiv.org/abs/2306.13649) (2024). The GKD paper, with the mix of who writes and which KL.
- Gu et al., [*MiniLLM: On-Policy Distillation of Large Language Models*](https://arxiv.org/abs/2306.08543) (2024). The case for reverse KL.
