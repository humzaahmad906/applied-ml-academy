# Course 21: Fine-Tuning LLMs in Practice

![What this course covers](images/overview.svg)

Adapt open LLMs to your task, hands-on: LoRA/QLoRA on one GPU, a real TRL SFT run, DPO preference tuning, honest evaluation, and serving adapters with vLLM — decision to deployment.

**Track:** LLMs, Agents & NLP · **Lessons:** 7 · **Time:** about 12 hours · **Level:** Intermediate → Advanced

## Before you start

It helps to finish these courses first:

- [PyTorch Essentials](../14-pytorch-essentials/)
- [GenAI Engineer](../20-vlm-guide/)

## What you will be able to do

- Decide when to fine-tune vs prompt vs RAG, and prove it with an eval
- Train LoRA/QLoRA adapters with HuggingFace TRL, PEFT, and unsloth
- Go beyond SFT with DPO preference tuning and know when it helps
- Evaluate, quantize with a parity check, and serve adapters on vLLM

## Lessons

| # | Lesson |
|---|---|
| 01 | [When to Fine-Tune (and When Not To)](01-when-to-fine-tune.md) |
| 02 | [Data Preparation: The Part That Actually Decides Your Result](02-data-preparation.md) |
| 03 | [LoRA and QLoRA: Fine-Tuning on One GPU](03-lora-and-qlora.md) |
| 04 | [The Training Run: A Real SFT Loop](04-the-training-run.md) |
| 05 | [Preference Tuning: Beyond SFT with DPO](05-preference-tuning.md) |
| 06 | [Evaluation: Did It Actually Improve?](06-evaluation.md) |
| 07 | [Serving, Quantization, and an End-to-End Project](07-serving-and-project.md) |

## Homework

Practice tasks for every lesson are collected in [homework.md](homework.md). Do them in order and keep your answers in your own repo. Learning in public helps: post what you built and what you learned.

## Navigation

← Previous: [GenAI Engineer](../20-vlm-guide/) · [All courses](../README.md) · Next: [LLM Foundation-Model Engineer](../22-language-modeling/) →
