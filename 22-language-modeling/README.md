# Course 22: LLM Foundation-Model Engineer

![What this course covers](images/overview.svg)

Become the engineer who builds language models, not just calls them. Tokenizer, transformer, kernels, parallelism, scaling, inference, and alignment — a modern LLM end to end. The deepest track we offer.

**Track:** LLMs, Agents & NLP · **Lessons:** 24 · **Time:** about 48 hours · **Level:** Advanced

## Before you start

It helps to finish these courses first:

- [Linear Algebra for ML](../06-linear-algebra/)
- [Calculus & Gradients](../07-calculus-gradients/)
- [PyTorch Essentials](../14-pytorch-essentials/)
- [Deep Learning & Neural Nets](../13-deep-learning-foundations/)
- [GenAI Engineer](../20-vlm-guide/)

## What you will be able to do

- Implement a BPE tokenizer, transformer, and training loop from scratch
- Reason about FLOPs, memory, and parallelism for real training runs
- Optimize inference: KV cache, quantization, speculative decoding
- Align a base model with SFT, DPO, and GRPO
- Answer frontier-lab interview questions across four banks

## Lessons

| # | Lesson |
|---|---|
| 00 | [Language Models From Scratch — A Self-Study Course](00-README.md) |
| 01 | [Tokenization](01-tokenization.md) |
| 02 | [Resource Accounting: FLOPs, Memory, and Precision](02-resource-accounting.md) |
| 03 | [The Modern Transformer, Block by Block](03-architecture.md) |
| 03b | [Hybrid and Linear Attention](03b-hybrid-and-linear-attention.md) |
| 04 | [Mixture of Experts](04-mixture-of-experts.md) |
| 05 | [How GPUs Actually Execute Your Code](05-gpus.md) |
| 06 | [Kernels, Fusion, and FlashAttention (with Triton)](06-kernels-triton.md) |
| 07 | [Parallelism: Training Across Many Devices](07-parallelism.md) |
| 08 | [Scaling Laws and Compute-Optimal Training](08-scaling-laws.md) |
| 09 | [Inference: Serving the Model Cheaply](09-inference.md) |
| 09b | [Distillation: Training a Small Model to Imitate a Large One](09b-distillation.md) |
| 10 | [Evaluation: Measuring Whether the Model Is Any Good](10-evaluation.md) |
| 11 | [Data: Building a Pretraining Corpus](11-data.md) |
| 12 | [Alignment: From Base Model to Assistant](12-alignment.md) |
| 13 | [The Five Builds](13-assignments.md) |
| 14 | [The 2026 Stack and Recent Techniques](14-modern-stack.md) |
| 15 | [Interview Bank: Frontier-Lab Level](15-interview-bank.md) |
| 16 | [Interview Bank II: Implementation Drills](16-interview-bank-implementation.md) |
| 17 | [Interview Bank III: Derivations & First Principles](17-interview-bank-derivations.md) |
| 18 | [Interview Bank IV: Breadth & Rapid-Fire — Part 1 of 4: Tokenization, MoE internals & GPUs](18-interview-bank-breadth.md) |
| 18b | [Interview Bank IV: Breadth & Rapid-Fire — Part 2 of 4: Scaling laws, data & evaluation](18b-interview-bank-breadth.md) |
| 18c | [Interview Bank IV: Breadth & Rapid-Fire — Part 3 of 4: Sampling, long context & alignment mechanics](18c-interview-bank-breadth.md) |
| 18d | [Interview Bank IV: Breadth & Rapid-Fire — Part 4 of 4: Rapid-fire & how to practice](18d-interview-bank-breadth.md) |

## Homework

Practice tasks for every lesson are collected in [homework.md](homework.md). Do them in order and keep your answers in your own repo. Learning in public helps: post what you built and what you learned.

## Navigation

← Previous: [Fine-Tuning LLMs in Practice](../21-fine-tuning-llms/) · [All courses](../README.md) · Next: [AI Security & Guardrails](../23-ai-security/) →
