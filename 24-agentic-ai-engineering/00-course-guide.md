# 00: Course Guide

This course teaches you how to build AI agents that work in the real world, not just in a demo. You will learn what an agent is, how to give it tools, memory and context, how to make several agents work together, how to improve an agent with data, and how to measure and secure it.

## Where this course comes from

The course follows the structure of Stanford **CS 329Z: Engineering AI Agents** (Fall 2026), taught by Diyi Yang, Michael Ryan and John Yang. Their slides are public on the [course site](https://cs329z.stanford.edu/) and their code is MIT licensed on [GitHub](https://github.com/cs329z).

The lessons here are written fresh for this repo, in plain words. They do not copy the slides. Each lesson links the matching Stanford slide deck so you can read the original. The two labs use Stanford's open starter code directly.

## The one idea that ties it together

Building an agent rests on three things. Keep them in mind in every lesson.

1. **The system.** The model, the prompts, the tools, the loop around them.
2. **The data.** Demonstrations, rollouts and environments the system learns from.
3. **The evals.** The tasks and metrics that tell you if a change helped.

If one of these is missing, you are guessing. Most of this course is about making each one solid.

## How to take this course

- Read the lessons in order. Each one builds on the one before.
- Do the "Try it" task at the end of each lesson. They are collected in `homework.md`.
- Lessons 18 and 19 are the labs. They take the most time and teach the most. Do not skip them.
- Budget: the labs call real models through OpenRouter. Each lab run costs a few dollars at most. The lecture 5 notebook costs about one cent.

## What you need

- Python and the command line (courses 01 and 02 in this repo).
- Basic LLM ideas: tokens, prompts, embeddings (course 19 or 20 in this repo).
- Docker for lab 2.
- An OpenRouter API key.

## Lesson map

| Part | Lessons |
|---|---|
| Foundations | 01 What agents are, 02 LLMs for agent builders |
| Building blocks | 03 RAG, 04 Tools and MCP, 05 Frameworks and harnesses, 06 Design patterns and context |
| Scaling up | 07 Memory, 08 Multi-agent systems |
| Making it better | 09 Optimization, 11 Agent data, 12 Data selection |
| Measuring it | 10 Eval-driven development, 13 Benchmarks, 14 Graders and pass@k |
| Real-world agents | 15 Safety, 16 Coding agents, 17 Proactive agents |
| Labs | 18 Build an agent harness, 19 Build an eval task |
