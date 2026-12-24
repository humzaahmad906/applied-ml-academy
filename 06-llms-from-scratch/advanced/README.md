<p align="center">
  <img width="100%" src="../images/banner.svg" alt="LLMs from Scratch cover">
</p>

<h1 align="center">6. LLMs from Scratch: Advanced</h1>

<p align="center">Decide, defend, repair: run plans, architectures, broken runs, reasoning, RL systems and a look inside.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [6.32 From a Vague Goal to a Run Plan](32-from-goal-to-run-plan.md) |
| Size | 12 lessons, 1 of them a project. About 28 hours for the lessons, plus training, and 4 to 5 days for the project |
| Before you start | The [Intermediate](../intermediate/README.md) level, or a job in which you train, tune or serve language models |
| Tools used | PyTorch, NumPy. Small simulations for what needs a cluster. The ideas of expert parallelism, state space models, verifiers and asynchronous RL |
| Install | [Set up once](../README.md#setup) |
| After this | Course [11, System Design to Principal](../../11-system-design/README.md) |

## Who this is for

You train, tune or serve language models at work, or you finished Intermediate. Now people ask you *what* to run, which architecture is worth it, what to do when a run breaks in the middle, and whether a reward that goes up means a model that got better.

**Start here if you can** test a change against seed noise, profile a training step, explain bits per byte and a scaling law, work out the memory of training with ZeRO or FSDP, write down the KL-regularised objective of post-training, and explain a paged KV cache.

You do not have to read all twelve lessons in a row. 6.33 to 6-NEW-3 are the architecture options and belong together; 6.38 and 6.39 belong together. The final project needs 6.32 and 6.37, and the models of Projects 1 and 2.

<a id="lessons"></a>
## Lessons

- 6.32 [From a Vague Goal to a Run Plan](32-from-goal-to-run-plan.md): a measure, options, a budget, gates and objections, on one page. About 2.5 hours
- 6.33 [Mixture of Experts](33-mixture-of-experts.md): many more weights at the same cost per token, and the router that collapses. About 2.5 hours, plus training
- 6.34 [Before Attention: Recurrent Networks, LSTM and Seq2seq](34-recurrent-networks.md): why recurrence forgot and why it was slow. About 2.5 hours, plus training
- 6.35 [Linear Attention, State Space Models and Hybrids](35-hybrids.md): a memory that never grows, and what it cannot recall. About 2.5 hours
- 6.36 [Sparse Attention and New Residual Paths](36-sparse-attention-and-new-residuals.md): what has been shown and what has only been claimed. About 2.5 hours
- 6-NEW-2 [Diffusion Language Models](NEW-2-diffusion-language-models.md): fill a whole block of blanks at once, and repair it. About 2 hours
- 6-NEW-3 [Open Models Side by Side](NEW-3-open-models-side-by-side.md): eight models from 2026, placed with seven questions. About 2 hours
- 6.37 [When a Long Run Goes Wrong](37-when-a-long-run-goes-wrong.md): logs, alarms, replays, and the decision in the first hour. About 3 hours
- 6.38 [Reasoning Models and Test-Time Compute](38-reasoning-models.md): voting, verifiers and RL with checkable rewards. About 2 hours
- 6.39 [Inside an RL Run: Rollouts, Judges and Stale Weights](39-inside-an-rl-run.md): the RL loop as a system, where time and bugs hide. About 3 hours
- 6.40 [Looking Inside a Model](40-looking-inside-a-model.md): probes, the logit lens, patching and sparse autoencoders. About 3 hours
- 6.41 **[Final Project: The Best Model for a Fixed Budget](41-final-project.md)**: a defended plan, a size search, a shrunk model, and a run that goes wrong. Four to five days

<a id="the-model"></a>
## The course model in one page

All lessons use one small model, trained on **TinyStories** with a byte-level BPE of 4,096 tokens. Work that needs a cluster is done by hand sums and small simulations, never by claims about runs that did not happen.

| | GPT-2 style (Project 1) | Modern with GQA (Project 2, rung E) |
| --- | --- | --- |
| Layers, width, heads, context | 6, 256, 8 heads of 32, 256 | the same, 2 key-value heads |
| Norm, positions, feed-forward | LayerNorm, learned, GELU 1,024 | RMSNorm, RoPE, SwiGLU 832 |
| Parameters (tied embedding) | 5,836,032 | 5,868,800 |
| KV cache in bf16, per token | 6,144 bytes | 1,536 bytes |

**The budget unit.** One Project 1 run is $C_1 = 6ND = 5.67 \times 10^{14}$ FLOPs (16,384,000 tokens). Plans and the final project count compute in $C_1$. On the small route for a laptop, a run is 500 steps and a quarter of that.

**If you start here,** the final project needs the models of Projects 1 and 2. Run [Project 1](../beginner/13-project-story-model.md) on its small route (an afternoon). If you skip [Project 2](../intermediate/19-project-modern-model.md), leave the final project's `modern()` as it is and say so in your plan: it has the changes of rung E, but not its wider feed-forward.

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| experiment card, noise rule | the pass mark fixed first; every new seed below every old one | [6.1](../beginner/01-the-job.md), [6.14](../intermediate/14-an-experiment-that-answers.md) |
| 6ND, MFU | training FLOPs; the share of peak speed you get | [6.9](../beginner/09-flops-and-memory.md) |
| roofline | a step is limited by compute or by memory traffic | [6.15](../intermediate/15-fast-attention.md) |
| GQA, MLA | key-value heads shared between query heads; a compressed cache | [6.17](../intermediate/17-smaller-attention.md) |
| bits per byte | loss that is fair across tokenizers | [6.20](../intermediate/20-evaluating-base-models.md) |
| IsoFLOP, tokens per parameter | sizes compared at equal compute; the split of a budget | [6.21](../intermediate/21-scaling-laws.md) |
| ZeRO, FSDP | training state split across GPUs | [6.24](../intermediate/24-many-gpus.md) |
| KL-regularised objective | reward minus $\beta$ times the distance from the reference model | [6.25](../intermediate/25-post-training-theory.md) |
| paged cache, prefill, decode | the cache in fixed blocks; reading the prompt, writing one token at a time | [6.29](../intermediate/29-serving-internals.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. A colleague tuned the learning rate five times for the new model and once for the old. The new one wins by 0.03, and the seed spread is about 0.02. What do you say?</summary>

The best of five tries is lower by about 1.16 spreads by luck alone, about 0.023 here. Most of the gain may be the tuning. Gap: lesson [6.14](../intermediate/14-an-experiment-that-answers.md).
</details>

<details>
<summary>2. A step should take 0.8 seconds by its FLOPs and takes 2.1. What do you do before you change any code?</summary>

Profile it, and compare self time by label: data, forward, backward, optimizer. Find the part that is slow first. Gap: lesson [6.16](../intermediate/16-find-the-slow-part.md).
</details>

<details>
<summary>3. Why does GQA speed up writing text but barely change training time?</summary>

Writing is limited by reading the cache, which GQA makes smaller. Training does almost the same arithmetic. Gap: lesson [6.17](../intermediate/17-smaller-attention.md).
</details>

<details>
<summary>4. Two models with different tokenizers have losses of 2.0 and 1.6 per token. Which is better?</summary>

You cannot tell from that. Compare bits per byte on the same text. Gap: lesson [6.20](../intermediate/20-evaluating-base-models.md).
</details>

<details>
<summary>5. With a fixed budget, roughly how should you split it between parameters and tokens, and why is "20 tokens per parameter" not the whole story?</summary>

Both should grow about as the square root of compute. The constant depends on data, tokenizer and recipe, and on what serving the model will cost. Gap: lesson [6.21](../intermediate/21-scaling-laws.md).
</details>

<details>
<summary>6. A 7-billion-parameter model on 8 GPUs with ZeRO stage 3: how much training state per GPU, in fp32 with AdamW?</summary>

$7 \times 10^9 \times 16 / 8 = 14$ GB, before activations. Gap: lesson [6.24](../intermediate/24-many-gpus.md).
</details>

<details>
<summary>7. In the KL-regularised objective, what happens as beta goes to zero?</summary>

The policy chases the reward alone and can move far from the reference: the way to reward hacking. Gap: lesson [6.25](../intermediate/25-post-training-theory.md).
</details>

<details>
<summary>8. Your loader gives fluent text, and a loss 4% worse than the released model should give. Where do you look?</summary>

Run the same input through both implementations and compare layer by layer: RoPE layout and theta, tying, the norm eps. Gap: lesson [6.27](../intermediate/27-open-a-released-model.md).
</details>

<details>
<summary>9. Why does a server keep the KV cache in fixed-size blocks?</summary>

So that memory is not reserved for answers that may never be written, and so that a shared beginning can be stored once. Gap: lesson [6.29](../intermediate/29-serving-internals.md).
</details>

<details>
<summary>10. Speculative decoding with greedy sampling changed one word of the output. Is that a fair price for the speed?</summary>

No. With the right accept rule the text is exactly the same. A difference is a bug, usually when a rejected guess is rolled back. Gap: lesson [6.30](../intermediate/30-speculative-decoding.md).
</details>

If you miss one or two, read the lessons that are named. If you miss four or more, take [Intermediate](../intermediate/README.md) first. It is faster than reading Advanced twice.

## What you can do at the end

- turn a vague goal into a measure, a budget, a ladder of gated proxies and a one-page plan, and defend it against objections
- weigh dense models, mixtures of experts, recurrent models, hybrids and sparse attention for a given limit, with numbers
- keep a long run alive: log what matters, set alarms that fire once, tell data from instability from hardware with a replay, and choose the cheapest repair
- explain where reasoning gains come from, and run the RL loop as a system: busy writers, stale weights, judges that can be fooled
- say what an interpretability result shows, and what it does not
- deliver a model trained to a budget, with a plan, an incident review and a model card that a stranger can use

The final project asks for all of this at once. You get the brief and the forms, not the steps.

## What this level does not make you ready for

- **Senior by itself.** The adverts that we read on 24 December 2026 for senior and staff roles in this field often ask for years of experience: of the 32 adverts in our sample that gave a number of years, the middle value was 5, and most of them were senior or staff roles. These lessons give you the decisions to practise. The years give you the judgement.
- **Running a thousand GPUs.** The sums are here; the experience of a cluster is not. [Lesson 9.22](../../09-cloud-kubernetes/intermediate/22-batch-and-training.md) shows the cluster side.
- **A research record.** Some research adverts ask for published work or a PhD. This course teaches you to read and test papers, not to have written them.
