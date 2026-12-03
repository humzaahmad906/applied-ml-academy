<p align="center">
  <img width="100%" src="images/banner.svg" alt="AI Security &amp; Guardrails cover">
</p>

<h1 align="center">AI Security &amp; Guardrails</h1>

<p align="center">Secure the ML systems everyone else just ships. Prompt injection, jailbreaks, data poisoning, model-file RCE, guardrail models, agent least-privilege, and red-teaming, the adversarial layer the flagship GenAI tracks leave out.</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-23-b91c1c?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-7-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [The AI Threat Landscape](01-the-ai-threat-landscape.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | LLMs, Agents & NLP |
| Time | About 10 hours, self-paced |
| Level | Intermediate to Advanced |

## About the course

Secure the ML systems everyone else just ships. Prompt injection, jailbreaks, data poisoning, model-file RCE, guardrail models, agent least-privilege, and red-teaming, the adversarial layer the flagship GenAI tracks leave out.

## Who should join

- Engineers building LLM apps, RAG and agents
- ML practitioners moving into GenAI
- Anyone who wants to know how LLMs work inside

## Prerequisites

It helps to finish these courses first:

- [20. GenAI Engineer](../20-vlm-guide/)
- [04. APIs & Web Services](../04-apis-web-services/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Map any AI system's attack surface to the OWASP LLM Top 10 (2025)
- Defend against prompt injection, jailbreaks, data/model poisoning, and leakage
- Deploy layered guardrails and least-privilege agent architectures that hold when filters fail
- Red-team with PyRIT/garak and ship against NIST AI RMF and EU AI Act obligations

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 23.1 [The AI Threat Landscape](01-the-ai-threat-landscape.md) - Every course you have taken so far asked one question of a model: *is it accurate?* This course asks a different one: *what happens when someone is actively trying to...
- 23.2 [Prompt Injection](02-prompt-injection.md) - Prompt injection is the number-one entry on the OWASP LLM Top 10 for the second edition running, and it is the vulnerability that most cleanly illustrates why LLM...
- 23.3 [Jailbreaks and Model Abuse](03-jailbreaks-and-model-abuse.md) - Lesson 02 was about attacking the *application*, overriding the developer's instructions to hijack behavior and tools.
- 23.4 [Data, Privacy, and Leakage](04-data-privacy-and-leakage.md) - The last two lessons attacked the model at inference time through the prompt.
- 23.5 [Guardrails and Defenses](05-guardrails-and-defenses.md) - The previous lessons made a hard argument: the core LLM vulnerabilities cannot be detected or trained away, only contained.
- 23.6 [Securing Agents and Tools](06-securing-agents-and-tools.md) - Everything so far has been building to this lesson.
- 23.7 [Red-Teaming and Governance](07-red-teaming-and-governance.md) - You have a threat model (Lesson 01), you understand the attacks (02–04), and you can layer filters and architecture against them (05–06).

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../22-language-modeling/">← LLM Foundation-Model Engineer</a> · <a href="../README.md">All courses</a> · <a href="../24-agentic-ai-engineering/">Agentic AI Engineering →</a></p>
