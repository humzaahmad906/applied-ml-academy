<p align="center">
  <img width="100%" src="images/banner.svg" alt="NLP with Transformers cover">
</p>

<h1 align="center">NLP with Transformers</h1>

<p align="center">Modern NLP from word vectors to reasoning models: tokenization, the transformer, pretraining and post-training, PEFT, RAG, evaluation, and interpretability, with six Colab labs, three interview banks, and a portfolio capstone.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-19-0d9488?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-27-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [NLP with Transformers, A Job-Focused Specialization](00-README.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | LLMs, Agents & NLP |
| Time | About 40 hours, self-paced |
| Level | Intermediate to Advanced |

## About the course

Modern NLP from word vectors to reasoning models: tokenization, the transformer, pretraining and post-training, PEFT, RAG, evaluation, and interpretability, with six Colab labs, three interview banks, and a portfolio capstone.

## Who should join

- Engineers building LLM apps, RAG and agents
- ML practitioners moving into GenAI
- Anyone who wants to know how LLMs work inside

## Prerequisites

It helps to finish these courses first:

- [14. PyTorch Essentials](../14-pytorch-essentials/)
- [13. Deep Learning & Neural Nets](../13-deep-learning-foundations/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Explain and implement the transformer stack: tokenization, attention, RoPE, pretraining objectives
- Fine-tune encoders and small LLMs for real tasks, classification, NER, SFT, DPO
- Build and evaluate RAG systems with golden sets, judges, and regression gates
- Reason about decoding, test-time compute, and inference cost like a senior engineer
- Pass NLP/LLM interview loops: concepts, implementation drills, and applied design

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 19.0 [NLP with Transformers, A Job-Focused Specialization](00-README.md) - Natural language processing after the recurrent era, taught for people who want to
- 19.1 [The NLP Landscape in 2026](01-nlp-landscape.md) - Natural language processing stopped being a collection of specialized subfields and became, for most
- 19.2 [Word Vectors: The Representation That Started It All](02-word-vectors.md) - Before a model can do anything with language it has to turn discrete tokens into numbers, and *how* it
- 19.3 [Tokenization: Turning Text into Model Inputs](03-tokenization.md) - A transformer never sees text.
- 19.4 [The Transformer Architecture](04-transformer-architecture.md) - The transformer (Vaswani et al., 2017) won because it removed the sequential bottleneck.
- 19.5 [Pretraining: Objectives, Data, and Compute](05-pretraining.md) - Everything useful a language model knows, grammar, facts, code, the shape of an
- 19.6 [Transfer Learning: The Applied-NLP Workhorse](06-transfer-learning-tasks.md) - Most NLP in production is not a chatbot.
- 19.7 [Post-Training: Turning a Base Model into an Assistant](07-post-training.md) - A base model is not a chatbot.
- 19.8 [Adaptation: Prompting and Parameter-Efficient Fine-Tuning](08-prompting-peft.md) - Once a model is post-trained (post-training), you rarely change its weights to
- 19.9 [RAG and Agents: Grounding Models in the World](09-rag-agents.md) - A pretrained model knows only what was in its training data, frozen at some cutoff, blended
- 19.10 [Evaluation: The Skill That Gets You Hired](10-evaluation.md) - Anyone can prompt a model and eyeball the output.
- 19.11 [Reasoning Models: CoT, Verifiers, and RL with Verifiable Rewards](11-reasoning.md) - A base transformer does a fixed amount of computation per token: one forward pass, O(1) depth
- 19.12 [Inference and Decoding: Sampling, KV Cache, and Speculative Decoding](12-inference-decoding.md) - Training gets the attention, but the model spends its whole deployed life doing inference, and that is
- 19.13 [Interpretability: Reading What the Model Is Doing](13-interpretability.md) - A transformer is a program you never wrote.
- 19.14 [Multimodality: When the Model Also Sees and Hears](14-multimodality.md) - Most real documents aren't clean text.
- 19.15 [Risks and Safety: What Can Go Wrong and Who Owns It](15-risks-and-safety.md) - Every model you ship is a liability surface.
- 19.16 [The Modern NLP Stack: Tools, Models, and a 90-Day Plan](16-modern-stack.md) - Every module in this course taught a mechanism.
- 19.17 [Lab 1: Embeddings and Tokenizers](17-lab-embeddings-tokenizers.md) - ![Open In...
- 19.18 [Lab 2: Transformer From Scratch](18-lab-transformer-from-scratch.md) - ![Open In...
- 19.19 [Lab 3: Fine-Tune an Encoder (the production workhorse)](19-lab-finetune-encoder.md) - ![Open In...
- 19.20 [Lab 4: SFT then DPO on a Small Model](20-lab-sft-dpo.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/nlp-with-transformers/notebooks/20-lab-sft-dpo.ipynb)
- 19.21 [Lab 5: RAG with a Real Eval Harness](21-lab-rag-eval.md) - ![Open In Colab](https://colab.research.google.com/github/humzaahmad906/applied-ml-academy/blob/main/content/nlp-with-transformers/notebooks/21-lab-rag-eval.ipynb)
- 19.22 [Lab 6: Reasoning & Decoding](22-lab-reasoning-decoding.md) - ![Open In...
- 19.23 [Interview Bank: Concepts and Breadth](23-interview-concepts.md) - This is the breadth bank: the conceptual questions asked across the whole surface of a modern NLP/LLM
- 19.24 [Interview Bank: Implementation Drills](24-interview-implementation.md) - The implementation round is where "I understand transformers" gets tested against "I can write
- 19.25 [Interview Bank: Applied NLP System Design](25-interview-applied-design.md) - The applied design round is where NLP hiring decisions actually get made.
- 19.26 [Capstone: Production Support Intelligence System](26-capstone.md) - Every module in this course taught one skill in isolation.

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../18-reinforcement-learning/">← Reinforcement Learning Foundations</a> · <a href="../README.md">All courses</a> · <a href="../20-vlm-guide/">GenAI Engineer →</a></p>
