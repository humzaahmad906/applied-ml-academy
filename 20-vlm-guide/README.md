<p align="center">
  <img width="100%" src="images/banner.svg" alt="GenAI Engineer cover">
</p>

<h1 align="center">GenAI Engineer</h1>

<p align="center">Become a generative-AI engineer: attention, KV cache, RAG, and agents, and the tradeoffs behind each. Foundations through frontier, senior-level throughout. The vocabulary and mental models the rest build on.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-20-8b5cf6?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-25-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [The LLM / VLM / RAG / Agents Knowledge Map](00_README_and_roadmap.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | LLMs, Agents & NLP |
| Time | About 36 hours, self-paced |
| Level | Foundations |

## About the course

Become a generative-AI engineer: attention, KV cache, RAG, and agents, and the tradeoffs behind each. Foundations through frontier, senior-level throughout. The vocabulary and mental models the rest build on.

## Who should join

- Engineers building LLM apps, RAG and agents
- ML practitioners moving into GenAI
- Anyone who wants to know how LLMs work inside

## Prerequisites

It helps to finish these courses first:

- [01. Python for Data & ML](../01-python-foundations/)
- [12. Machine Learning Foundations](../12-ml-foundations/)
- [14. PyTorch Essentials](../14-pytorch-essentials/)
- [04. APIs & Web Services](../04-apis-web-services/)
- [03. Software Engineering Practices](../03-software-engineering-practices/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Explain attention, KV cache, and modern decoder design
- Design retrieval-augmented generation pipelines
- Build and reason about agentic systems
- Read papers and speak the vocabulary fluently

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 20.0 [The LLM / VLM / RAG / Agents Knowledge Map](00_README_and_roadmap.md) - Goal of this guide: make you able to open *any* new paper in these four areas and understand it without needing to look anything up.
- 20.1 [Foundations](01_foundations.md) - Everything downstream is a variation on what's in this chapter.
- 20.2 [Large Language Models, Part 1 of 3: Architecture & Variants](02_llms.md) - This is the core chapter.
- 20.2b [Large Language Models, Part 2 of 3: Pretraining & Post-training](02b_llms.md) - This is part 2 of the Large Language Models lesson.
- 20.2c [Large Language Models, Part 3 of 3: Reasoning, Decoding & Long Context](02c_llms.md) - This is part 3 of the Large Language Models lesson.
- 20.3 [Inference & Efficiency](03_inference_and_efficiency.md) - This chapter is "how to make a trained model fast, small, and cheap to serve." It applies to both LLMs and VLMs.
- 20.4 [Vision-Language Models (VLMs / Multimodal LLMs)](04_vlms.md) - Assumes the foundations and the LLM chapter.
- 20.5 [Retrieval-Augmented Generation (RAG)](05_rag.md) - RAG = give the LLM relevant external knowledge at inference time by retrieving it and putting it in the context, instead of relying only on the model's frozen weights.
- 20.6 [Agentic Systems](06_agents.md) - An agent is an LLM placed in a loop where it can take actions (call tools), observe the results, and decide what to do next, in pursuit of a goal, rather than...
- 20.6b [Agent Safety and Guardrails](06b_agent_safety_and_guardrails.md) - The previous chapter gave an agent tools, a browser, a database, an API client, an email sender, and turned it loose in a loop.
- 20.6c [Computer-Use and GUI Agents](06c_computer_use_agents.md) - A computer-use agent is an agent (the loop from the agents chapter) whose action space is *the graphical user interface itself*, it looks at a screenshot, moves a...
- 20.7 [Reading Papers, Canonical List, Glossary & Staying Current](07_reading_papers_and_glossary.md) - This is the reference layer: a method for reading any paper fast, the canonical papers that define the field (read these and 90% of new work is recognizable as...
- 20.8 [The Progression: A Chained Lineage (2017 to 2026), Part 1 of 2: Prehistory & Main Spine](08_progression_timeline.md) - This part (1 of 2) covers Part 0 (prehistory) and Part 1 (the main architecture/pretraining/alignment spine).
- 20.8 [The Progression, Explained for a Junior ML Engineer, Part 1 of 2: Prehistory & Main Spine](08_progression_timeline_EXPLAINED.md) - This is a companion to the progression timeline.
- 20.8b [The Progression: A Chained Lineage (2017 to 2026), Part 2 of 2: Efficiency, Reasoning, Multimodal, RAG & Agents Lineages](08b_progression_timeline.md) - This is part 2 of the progression timeline.
- 20.8b [The Progression, Explained for a Junior ML Engineer, Part 2 of 2: Efficiency, Reasoning, Multimodal, RAG & Agents, Explained](08b_progression_timeline_EXPLAINED.md) - This is part 2 of the companion to the progression timeline.
- 20.9 [Interview Q&A (the full bank), Part 1 of 2: Foundations through RAG](09_interview_qa.md) - Built from what's actually asked in 2025–2026 LLM/ML-engineer interviews, plus the deep-dive and "modify the architecture" style that separates strong candidates.
- 20.9b [Interview Q&A (the full bank), Part 2 of 2: VLMs, Agents, Deep-Dives & System Design](09b_interview_qa.md) - This is part 2 of the interview Q&A bank.
- 20.10 [Build a Tokenizer, Attention, and a Transformer Block](10_lab_foundations.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/vlm-guide/notebooks/10_lab_foundations.ipynb)
- 20.11 [Decoding and LoRA Fine-Tuning](11_lab_llms.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/vlm-guide/notebooks/11_lab_llms.ipynb)
- 20.12 [KV Cache, Quantization, and Benchmarking](12_lab_inference_efficiency.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/vlm-guide/notebooks/12_lab_inference_efficiency.ipynb)
- 20.13 [Vision-Language Models: CLIP Similarity and a Small VLM](13_lab_vlms.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/vlm-guide/notebooks/13_lab_vlms.ipynb)
- 20.14 [Build a RAG Pipeline End to End](14_lab_rag.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/vlm-guide/notebooks/14_lab_rag.ipynb)
- 20.15 [Build a ReAct Agent with Tool Use](15_lab_agents.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/vlm-guide/notebooks/15_lab_agents.ipynb)
- 20.16 [Capstone: Serve a Local RAG Agent Behind an API](16_lab_capstone.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/vlm-guide/notebooks/16_lab_capstone.ipynb)

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../19-nlp-with-transformers/">← NLP with Transformers</a> · <a href="../README.md">All courses</a> · <a href="../21-fine-tuning-llms/">Fine-Tuning LLMs in Practice →</a></p>
