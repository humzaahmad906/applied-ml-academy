<p align="center">
  <img width="100%" src="images/banner.svg" alt="LLM Foundation-Model Engineer cover">
</p>

<h1 align="center">LLM Foundation-Model Engineer</h1>

<p align="center">Become the engineer who builds language models, not just calls them. Tokenizer, transformer, kernels, parallelism, scaling, inference, and alignment, a modern LLM end to end. The deepest track we offer.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-22-c6a04e?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-24-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [Language Models From Scratch, A Self-Study Course](00-README.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | LLMs, Agents & NLP |
| Time | About 48 hours, self-paced |
| Level | Advanced |

## About the course

Become the engineer who builds language models, not just calls them. Tokenizer, transformer, kernels, parallelism, scaling, inference, and alignment, a modern LLM end to end. The deepest track we offer.

## Who should join

- Engineers building LLM apps, RAG and agents
- ML practitioners moving into GenAI
- Anyone who wants to know how LLMs work inside

## Prerequisites

It helps to finish these courses first:

- [06. Linear Algebra for ML](../06-linear-algebra/)
- [07. Calculus & Gradients](../07-calculus-gradients/)
- [14. PyTorch Essentials](../14-pytorch-essentials/)
- [13. Deep Learning & Neural Nets](../13-deep-learning-foundations/)
- [20. GenAI Engineer](../20-vlm-guide/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Implement a BPE tokenizer, transformer, and training loop from scratch
- Reason about FLOPs, memory, and parallelism for real training runs
- Optimize inference: KV cache, quantization, speculative decoding
- Align a base model with SFT, DPO, and GRPO
- Answer frontier-lab interview questions across four banks

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 22.0 [Language Models From Scratch, A Self-Study Course](00-README.md) - A self-contained course that takes you from the raw ideas to a working language model.
- 22.1 [Tokenization](01-tokenization.md) - A language model does not see text.
- 22.2 [Resource Accounting: FLOPs, Memory, and Precision](02-resource-accounting.md) - Before you write a single line of the model you should be able to answer three questions for any
- 22.3 [The Modern Transformer, Block by Block](03-architecture.md) - You are going to implement a decoder-only Transformer from primitives, so you need to know what
- 22.3b [Hybrid and Linear Attention](03b-hybrid-and-linear-attention.md) - The block you built in the last chapter has one structural flaw that no amount of RMSNorm, RoPE, or
- 22.4 [Mixture of Experts](04-mixture-of-experts.md) - Mixture of experts (MoE) is the main way to make a model with more parameters without making
- 22.5 [How GPUs Actually Execute Your Code](05-gpus.md) - This chapter is the pivot from "what the model is" to "how to make it fast." You cannot optimize
- 22.6 [Kernels, Fusion, and FlashAttention (with Triton)](06-kernels-triton.md) - Earlier we saw that the way to go fast is to stop making round-trips to HBM.
- 22.7 [Parallelism: Training Across Many Devices](07-parallelism.md) - Once a model or its training state does not fit on one GPU, or one GPU is too slow, you split the
- 22.8 [Scaling Laws and Compute-Optimal Training](08-scaling-laws.md) - You have a fixed compute budget.
- 22.9 [Inference: Serving the Model Cheaply](09-inference.md) - Training happens once.
- 22.9b [Distillation: Training a Small Model to Imitate a Large One](09b-distillation.md) - In the previous chapter we made a fixed model cheaper to serve, quantizing its weights,
- 22.10 [Evaluation: Measuring Whether the Model Is Any Good](10-evaluation.md) - Training and inference are the easy part in the sense that they either run or they do not.
- 22.11 [Data: Building a Pretraining Corpus](11-data.md) - The uncomfortable truth of the field is that data quality moves the loss curve more than almost
- 22.12 [Alignment: From Base Model to Assistant](12-alignment.md) - A pretrained base model is a next-token predictor.
- 22.13 [The Five Builds](13-assignments.md) - Reading the chapters gives you the map.
- 22.14 [The 2026 Stack and Recent Techniques](14-modern-stack.md) - The core chapters teach the durable concepts.
- 22.15 [Interview Bank: Frontier-Lab Level](15-interview-bank.md) - These are the kinds of questions asked for senior applied ML and inference roles at labs like
- 22.16 [Interview Bank II: Implementation Drills](16-interview-bank-implementation.md) - The first interview bank tests whether you can reason, estimate, and design out loud.
- 22.17 [Interview Bank III: Derivations & First Principles](17-interview-bank-derivations.md) - This is the whiteboard round.
- 22.18 [Interview Bank IV: Breadth & Rapid-Fire, Part 1 of 4: Tokenization, MoE internals & GPUs](18-interview-bank-breadth.md) - The first three interview banks went deep on estimation, systems, inference, and post-training.
- 22.18b [Interview Bank IV: Breadth & Rapid-Fire, Part 2 of 4: Scaling laws, data & evaluation](18b-interview-bank-breadth.md) - This is part 2 of 4 of the Interview Bank IV: Breadth & Rapid-Fire lesson.
- 22.18c [Interview Bank IV: Breadth & Rapid-Fire, Part 3 of 4: Sampling, long context & alignment mechanics](18c-interview-bank-breadth.md) - This is part 3 of 4 of the Interview Bank IV: Breadth & Rapid-Fire lesson.
- 22.18d [Interview Bank IV: Breadth & Rapid-Fire, Part 4 of 4: Rapid-fire & how to practice](18d-interview-bank-breadth.md) - This is part 4 of 4 of the Interview Bank IV: Breadth & Rapid-Fire lesson.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../21-fine-tuning-llms/">← Fine-Tuning LLMs in Practice</a> · <a href="../README.md">All courses</a> · <a href="../23-ai-security/">AI Security &amp; Guardrails →</a></p>
