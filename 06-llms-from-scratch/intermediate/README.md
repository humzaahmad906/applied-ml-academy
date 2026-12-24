<p align="center">
  <img width="100%" src="../images/banner.svg" alt="LLMs from Scratch cover">
</p>

<h1 align="center">6. LLMs from Scratch: Intermediate</h1>

<p align="center">The working job: fair experiments, speed, evaluation, scale, post-training and serving.</p>

<p align="center">
  <a href="#lessons">Lessons</a> · <a href="#check">Check yourself</a> · <a href="../README.md">The whole course</a> · <a href="../../README.md">All courses</a>
</p>

| | |
| --- | --- |
| Start here | [6.14 An Experiment That Answers a Question](14-an-experiment-that-answers.md) |
| Size | 19 lessons, 2 of them projects. About 38 hours for the lessons, plus training, and 2 to 3 days for each project |
| Before you start | The [Beginner](../beginner/README.md) level, or a small transformer that you have built and trained yourself |
| Tools used | PyTorch, NumPy. Transformers and tokenizers for a few checks. The ideas of FlashAttention, FSDP, vLLM and GGUF |
| Install | [Set up once](../README.md#setup) |
| Next level | [Advanced](../advanced/README.md) |

## Who this is for

You have built and trained a small transformer, here or elsewhere. Now you want to do what a research engineer does every week: test a change so that luck cannot fool you, find out why a step is slow, score models fairly, reason about training at a size you cannot afford, and serve a model to many people at once.

**Start here if you can** count the parameters and FLOPs of a transformer by hand, write a training loop that cannot leak the targets, add a KV cache that gives exactly the same text, and say why the loss of a fresh model starts near the logarithm of the vocabulary size.

Take the check below. If you miss one or two questions, read the lessons that are named and come back. If you miss five or more, start with [Beginner](../beginner/README.md).

**If you start here, make the three models of Project 1 first.** Lessons 6.17, 6.19 and 6.20 read them. Run the steps `data`, `bigram`, `train` (seeds 0, 1 and 2) and `score` of [Project 1](../beginner/13-project-story-model.md). On a laptop without a GPU, use its small route of 500 steps: about 25 minutes per seed at an example speed.

<a id="lessons"></a>
## Lessons

- 6.14 [An Experiment That Answers a Question](14-an-experiment-that-answers.md): what to hold equal, how many seeds, and how to report a null result. About 2.5 hours
- 6.15 [Fast Attention](15-fast-attention.md): the roofline, the online softmax and FlashAttention. About 2.5 hours
- 6.16 [Find the Slow Part: Profiling a Training Step](16-find-the-slow-part.md): expected time first, then the profiler. About 2.5 hours
- 6.17 [Smaller Attention: MQA, GQA, MLA and Windows](17-smaller-attention.md): a smaller KV cache, and what it costs. About 2.5 hours
- 6.18 [Reading Papers, with a Glossary and a Timeline](18-papers-glossary-timeline.md): three passes and the questions to ask. About 1.5 hours
- 6.19 **[Project 2: Faster and Better](19-project-modern-model.md)**: five modern changes, one at a time, three seeds each. About two days
- 6.20 [Evaluating a Base Model](20-evaluating-base-models.md): bits per byte, ranges, contamination and benchmarks. About 2 hours
- 6.21 [Scaling Laws](21-scaling-laws.md): the best size for a budget, derived and measured. About 2 hours, plus a long run
- 6.22 [Data for Pretraining](22-pretraining-data.md): from a raw crawl to a training set, and near-duplicates. About 2 hours
- 6.23 [Encoders: BERT, Labels and Tags](23-encoders.md): models that read both ways, and when to use one. About 3 hours
- 6.24 [Training on Many GPUs in PyTorch](24-many-gpus.md): DDP, ZeRO, FSDP and checkpoints of a split model. About 3 hours
- 6.25 [From Base Model to Assistant: the Theory](25-post-training-theory.md): preferences, the KL objective and reward hacking. About 2 hours
- 6.26 [Distillation](26-distillation.md): a small model taught by a large one. About 2 hours, plus training
- 6.27 [Open a Released Model and Prove It Matches](27-open-a-released-model.md): config, safetensors, the name map and a parity ladder. About 2.5 hours
- 6-NEW-1 [What Changed Since GPT-2: Six Models on One Drawing](NEW-1-what-changed-since-gpt-2.md): seven questions, one drawing, and gpt-oss-20b counted to the last weight. About 2 hours
- 6.28 [Quantised Inference](28-quantised-inference.md): 8 and 4 bits, GPTQ, AWQ and the cache. About 2 hours
- 6.29 [Serving Internals](29-serving-internals.md): pages, shared prefixes, and prefill against decode. About 2 hours
- 6.30 [Speculative Decoding and Multi-Token Prediction](30-speculative-decoding.md): guess ahead without changing the text. About 2 hours
- 6.31 **[Project 3: A Small Inference Engine](31-project-inference-engine.md)**: batching and a paged cache, proved against one-at-a-time decoding. Two to three days

The order follows the work. First you learn to test a change (6.14), then to make the model fast (6.15 to 6.17), then you test five claims from papers in Project 2. Then you score models and reason about scale (6.20 to 6.24), turn a base model into an assistant (6.25, 6.26), and serve a model (6.27 to 6.30). Project 3 puts serving together.

<a id="the-model"></a>
## The course model in one page

All lessons use one small model, trained on **TinyStories**, short children's stories (CDLA-Sharing-1.0, in `data/`). The tokenizer is a byte-level BPE with 4,096 tokens.

| | GPT-2 style (Project 1) | Modern (Project 2) |
| --- | --- | --- |
| Layers, width, heads, context | 6, 256, 8 heads of 32, 256 | the same |
| Norm, positions, feed-forward | LayerNorm, learned, GELU 1,024 | RMSNorm, RoPE, SwiGLU 704 (832 with GQA, to keep the size) |
| Key-value heads | 8 | 8, or 2 with GQA |
| Parameters (tied embedding) | 5,836,032 | 5,868,800 |
| KV cache in bf16, per token | 6,144 bytes | 6,144, or 1,536 with GQA |

One Project 1 run is 2,000 steps of 32 rows of 256 tokens: 16,384,000 tokens and $6ND = 6 \times 5{,}767{,}168 \times 16{,}384{,}000 = 5.67 \times 10^{14}$ FLOPs. A fresh model starts at a loss of $\ln 4{,}096 = 8.318$. The code is `Config`, `TinyLM` and `count_params` in [`block_lab.py`](../code/block_lab.py), `train` in [`train_lab.py`](../code/train_lab.py) and `generate` in [`kv_cache_lab.py`](../code/kv_cache_lab.py).

**Words we use without explaining them again**

| Word | Meaning | Lesson |
| --- | --- | --- |
| experiment card | question, one change, what stays equal, score, pass mark, cost, what it cannot tell | [6.1](../beginner/01-the-job.md) |
| perplexity | $e^{\text{loss}}$: how many tokens the model is choosing among, on average | [6.2](../beginner/02-bigram-model.md) |
| BPE | a tokenizer that merges the most common pair of pieces, again and again | [6.3](../beginner/03-bpe-tokenizer.md) |
| logits | the scores before softmax, one per token of the vocabulary | [6.4](../beginner/04-neural-next-token.md) |
| RoPE | positions marked by turning pairs of numbers in queries and keys | [6.7](../beginner/07-heads-and-rope.md) |
| residual stream | the vector that every block reads and adds to | [6.8](../beginner/08-transformer-block.md) |
| 6ND, MFU | training FLOPs of N weights on D tokens; the share of the chip's peak you actually get | [6.9](../beginner/09-flops-and-memory.md) |
| warm-up, cosine schedule | the learning rate rises, then falls along a cosine | [6.10](../beginner/10-training-loop.md) |
| KV cache | the keys and values kept so that each new token is computed once | [6.12](../beginner/12-kv-cache.md) |
| the noise rule | every new seed below every old seed: by luck 1 time in 20 with three seeds each | [6.13](../beginner/13-project-story-model.md) |

<a id="check"></a>
## Check yourself before you start

<details>
<summary>1. Two runs, one seed each: A ends at 1.92, B at 1.90. What do you need before you call B better?</summary>

The spread over seeds, the same tokens, the same parameter count and the same tuning effort, and a pass mark fixed before the runs. Gap: lesson [6.1](../beginner/01-the-job.md).
</details>

<details>
<summary>2. A model with a vocabulary of 4,096 starts training at a loss of 25. What is wrong?</summary>

A fresh model should be near uniform, $\ln 4{,}096 = 8.318$. Far above that, the starting weights are too large. Gap: lesson [6.4](../beginner/04-neural-next-token.md).
</details>

<details>
<summary>3. Why do we divide attention scores by the square root of the head size?</summary>

So that the scores of random vectors have a variance near 1 whatever the size, and the softmax does not start saturated. Gap: lesson [6.6](../beginner/06-attention-by-hand.md).
</details>

<details>
<summary>4. How many weights does one SwiGLU feed-forward layer have with width 256 and inner size 704?</summary>

$3 \times 256 \times 704 = 540{,}672$. Gap: lesson [6.8](../beginner/08-transformer-block.md).
</details>

<details>
<summary>5. Why does training cost about 6N FLOPs per token, and what does 6N leave out?</summary>

2N forward and 4N backward. It leaves out attention, which grows with the context. Gap: lesson [6.9](../beginner/09-flops-and-memory.md).
</details>

<details>
<summary>6. How many bytes per weight does training in fp32 with AdamW keep?</summary>

16: the weight, its gradient and two averages, 4 bytes each. Gap: lesson [6.9](../beginner/09-flops-and-memory.md).
</details>

<details>
<summary>7. Your loss is computed as <code>cross_entropy(model(x), x)</code>. What is wrong?</summary>

The targets must be the inputs moved by one token. Here each position predicts the token it already sees. Gap: lesson [6.10](../beginner/10-training-loop.md).
</details>

<details>
<summary>8. Why does greedy decoding often repeat itself?</summary>

Once a phrase makes itself the most likely next phrase, greedy picks it again and again. Gap: lesson [6.11](../beginner/11-decoding.md).
</details>

<details>
<summary>9. Cached and uncached greedy output differ. Is the model bad?</summary>

No. The cache path has a bug, most often the wrong start position or the wrong mask. Gap: lesson [6.12](../beginner/12-kv-cache.md).
</details>

<details>
<summary>10. A 6-layer model has 8 key-value heads of 32 numbers, in bf16. How many bytes of cache per token?</summary>

$2 \times 6 \times 8 \times 32 \times 2 = 6{,}144$. Gap: lesson [6.12](../beginner/12-kv-cache.md).
</details>

If you miss one or two, read the lessons that are named. If you miss five or more, take [Beginner](../beginner/README.md) first.

## What you can do at the end

- design an experiment that answers a question, with the right number of seeds, and report a null result honestly
- write down the expected time of a step, profile it, and find the part that is slow
- make attention and its cache smaller and faster, and say what each change costs
- read a paper in three passes and test its claim on your own model
- score base models fairly across tokenizers, and spot contamination
- choose a model size for a budget, follow data from a crawl to a training set, and work out the memory of training on many GPUs
- explain the maths that turns a base model into an assistant, and how reward hacking shows itself
- load a released model and prove that your code computes what the original does
- build a small inference engine with batching and a paged cache, and prove its text is exact

You will have two more projects to show: a ladder of five changes tested fairly, and an inference engine.

## What this level does not make you ready for

- **Training at the scale of a frontier lab.** You will work out the sums of thousands of GPUs, but you will not have run them. Adverts for pre-training ask for that experience.
- **Writing GPU kernels.** 6.15 shows one kernel in Triton. Kernel work is a specialism of its own and needs a GPU.
- **Running a production serving system.** Project 3 is the core of one, without service levels, many machines or on-call. [Lesson 7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md) covers cost and capacity.
- **Senior roles.** Choosing what to run, and what to do when a long run breaks, is the next level.
