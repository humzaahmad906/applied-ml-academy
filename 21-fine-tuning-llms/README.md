<p align="center">
  <img width="100%" src="images/banner.svg" alt="Fine-Tuning LLMs in Practice cover">
</p>

<h1 align="center">Fine-Tuning LLMs in Practice</h1>

<p align="center">Adapt open LLMs to your task, hands-on: LoRA/QLoRA on one GPU, a real TRL SFT run, DPO preference tuning, honest evaluation, and serving adapters with vLLM, decision to deployment.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-21-a855f7?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-7-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [When to Fine-Tune (and When Not To)](01-when-to-fine-tune.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | LLMs, Agents & NLP |
| Time | About 12 hours, self-paced |
| Level | Intermediate to Advanced |

## About the course

Adapt open LLMs to your task, hands-on: LoRA/QLoRA on one GPU, a real TRL SFT run, DPO preference tuning, honest evaluation, and serving adapters with vLLM, decision to deployment.

## Who should join

- Engineers building LLM apps, RAG and agents
- ML practitioners moving into GenAI
- Anyone who wants to know how LLMs work inside

## Prerequisites

It helps to finish these courses first:

- [14. PyTorch Essentials](../14-pytorch-essentials/)
- [20. GenAI Engineer](../20-vlm-guide/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Decide when to fine-tune vs prompt vs RAG, and prove it with an eval
- Train LoRA/QLoRA adapters with HuggingFace TRL, PEFT, and unsloth
- Go beyond SFT with DPO preference tuning and know when it helps
- Evaluate, quantize with a parity check, and serve adapters on vLLM

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 21.1 [When to Fine-Tune (and When Not To)](01-when-to-fine-tune.md) - Fine-tuning is the most over-reached-for tool in the applied LLM toolbox.
- 21.2 [Data Preparation: The Part That Actually Decides Your Result](02-data-preparation.md) - Fine-tuning quality is decided at the dataset, not the training loop.
- 21.3 [LoRA and QLoRA: Fine-Tuning on One GPU](03-lora-and-qlora.md) - Full fine-tuning updates every weight in the model.
- 21.4 [The Training Run: A Real SFT Loop](04-the-training-run.md) - You have a clean dataset (Lesson 02) and a LoRA/QLoRA config (Lesson 03).
- 21.5 [Preference Tuning: Beyond SFT with DPO](05-preference-tuning.md) - SFT teaches the model to imitate good answers.
- 21.6 [Evaluation: Did It Actually Improve?](06-evaluation.md) - A falling loss curve tells you the model fit your training data.
- 21.7 [Serving, Quantization, and an End-to-End Project](07-serving-and-project.md) - You have a fine-tuned adapter that beats the base model on a clean eval.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../20-vlm-guide/">← GenAI Engineer</a> · <a href="../README.md">All courses</a> · <a href="../22-language-modeling/">LLM Foundation-Model Engineer →</a></p>
