<p align="center">
  <img width="100%" src="images/banner.svg" alt="Agentic AI Engineering cover">
</p>

<h1 align="center">Agentic AI Engineering</h1>

<p align="center">Build AI agents that work outside a demo: tools, RAG, memory, multi-agent systems, optimization, agent data, evals, safety, coding agents and proactive agents. Based on Stanford CS 329Z (Fall 2026).</p>

<p align="center">
  <img src="https://img.shields.io/badge/Course-24-7c3aed?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Lessons-20-0f172a?style=for-the-badge" alt="">
  <img src="https://img.shields.io/badge/Price-Free-brightgreen?style=for-the-badge" alt="">
</p>

<p align="center">
  <a href="#syllabus">Syllabus</a> · <a href="homework.md">Homework</a> · <a href="../projects/">Projects</a> · <a href="../README.md">All courses</a>
</p>

> [!NOTE]
> This course follows the structure of Stanford **CS 329Z: Engineering AI Agents** (Fall 2026) by Diyi Yang, Michael Ryan and John Yang. The lessons are written fresh for this repo and link the original [slides](https://cs329z.stanford.edu/). The labs use Stanford's MIT-licensed [starter code](https://github.com/cs329z).

## Quick links

| Resource | Link |
| --- | --- |
| Start here | [Course Guide](00-course-guide.md) |
| Homework | [homework.md](homework.md) |
| Course map | [Overview diagram](#course-map) |
| Track | LLMs, Agents & NLP |
| Time | About 45 hours, self-paced |
| Level | Intermediate to Advanced |

## About the course

Build AI agents that work outside a demo: tools, RAG, memory, multi-agent systems, optimization, agent data, evals, safety, coding agents and proactive agents. Based on Stanford CS 329Z (Fall 2026).

## Who should join

- Engineers building LLM apps, RAG and agents
- ML practitioners moving into GenAI
- Anyone who wants to know how LLMs work inside

## Prerequisites

It helps to finish these courses first:

- [01. Python for Data & ML](../01-python-foundations/)
- [04. APIs & Web Services](../04-apis-web-services/)
- [19. NLP with Transformers](../19-nlp-with-transformers/)
- [20. GenAI Engineer](../20-vlm-guide/)

## How to take the course

1. Read the lessons in order. Each one builds on the one before.
2. Type out and run every code example yourself.
3. After each lesson, do its task in [homework.md](homework.md). Keep your answers in your own GitHub repo.
4. When you finish, build one of the [projects](../projects/) that uses this course.
5. Learn in public: post what you built and what you learned.

## What you will be able to do

- Build a tool-calling agent harness from scratch, with memory, compaction and guardrails
- Choose between workflows, single agents and multi-agent systems, and justify it
- Optimize agents with prompt search, SFT and RL, and pick the right data to train on
- Design benchmark tasks and graders that are hard to game, and report pass@k and pass^k
- Threat-model an agent and defend it against prompt injection

<a id="course-map"></a>
## Course map

<p align="center"><img width="100%" src="images/overview.svg" alt="Course map"></p>

<a id="syllabus"></a>
## Syllabus

- 24.0 [Course Guide](00-course-guide.md) - This course teaches you how to build AI agents that work in the real world, not just in a demo.
- 24.1 [What an AI Agent Is](01-what-agents-are.md) - "Agent" is used for everything from a chatbot to a fully autonomous coder.
- 24.2 [LLMs for Agent Builders](02-llms-for-agent-builders.md) - You will not train the model, but its design sets the limits of your agent: how much context it can use, how fast it answers, what it is good at.
- 24.3 [Retrieval for Agents (RAG)](03-rag-for-agents.md) - A model only knows what it saw in training.
- 24.4 [Tool Use, Function Calling and MCP](04-tool-use-and-mcp.md) - Tools are what turn a chatbot into an agent.
- 24.5 [Frameworks, Harnesses and Orchestration](05-frameworks-and-harnesses.md) - You can write an agent loop in 30 lines.
- 24.6 [Agent Design Patterns and Context Management](06-design-patterns-and-context.md) - Most agent systems are built from a small set of known patterns.
- 24.7 [Agent Memory](07-memory.md) - Without memory, an agent forgets everything when the session ends.
- 24.8 [Multi-Agent Systems](08-multi-agent-systems.md) - Splitting work across several agents sounds powerful, and sometimes it is.
- 24.9 [Optimizing Agents (Prompts and Weights)](09-optimization.md) - Changing a few words in a prompt can move accuracy by several points.
- 24.10 [Eval-Driven Development with Harbor and Terminal-Bench](10-eval-driven-development.md) - In normal software, the code is the source of truth.
- 24.11 [What Data Agents Need](11-agent-data.md) - Lesson 09 kept the model mostly fixed.
- 24.12 [Data Selection and Quality](12-data-selection.md) - Making agent tasks and trajectories is now cheap.
- 24.13 [Benchmarks and How to Trust a Score](13-benchmarks.md) - Every claim that an agent "got better" rests on a benchmark.
- 24.14 [Graders, LLM-as-Judge and pass@k](14-graders-and-pass-k.md) - A benchmark is only as good as its grader.
- 24.15 [Agent Safety and Guardrails](15-safety.md) - A chatbot's output is read by a person.
- 24.16 [Coding and Software Agents](16-coding-agents.md) - Coding agents are the most used agents today, and the place where agent research moves fastest.
- 24.17 [Proactive Agents](17-proactive-agents.md) - Most agents wait for you to ask.
- 24.18 [Lab 1, Build an Agent Harness](18-lab-build-an-agent-harness.md) - Starter code: cs329z/assignment1-harness (MIT, Stanford CS 329Z).
- 24.19 [Lab 2, Build an Evaluation Task](19-lab-build-an-eval-task.md) - Starter code: cs329z/assignment2-harness (MIT, Stanford CS 329Z).

## Homework

Every lesson ends with a practice task. They are collected in [homework.md](homework.md).

---

<p align="center"><a href="../23-ai-security/">← AI Security &amp; Guardrails</a> · <a href="../README.md">All courses</a> · <a href="../25-cloud-linux/">Cloud &amp; Linux Fundamentals →</a></p>
