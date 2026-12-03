# 18: Lab 1, Build an Agent Harness

Starter code: [cs329z/assignment1-harness](https://github.com/cs329z/assignment1-harness) (MIT, Stanford CS 329Z). Read its handout PDF, `cs329z_assignment1_harness.pdf`, in the repo.

## What you will build

A personal work assistant, the "Cardinal Agent", for a fictional company called Cardinal Energy. It works over a real-sized email archive and a folder of company documents. You build it from the ground up, with no agent framework: first simple LLM pipelines, then a full tool-calling agent with retrieval, a terminal, compaction, memory, approvals and guardrails. Finally you evaluate it against simulated users.

This lab puts lessons 01 to 07 and 15 into practice.

## Setup

```sh
git clone https://github.com/cs329z/assignment1-harness
cd assignment1-harness
cp .env.example .env          # add your OPENROUTER_API_KEY
uv run python data/download.py
uv run pytest                 # every test fails with NotImplementedError at first
```

Set a spending cap for yourself in `.env` with `CS329Z_BUDGET_USD`. All model calls are cached, so repeating an identical call is free.

## How the repo works

- Your code goes inside the `cs329z_hw1/` package. The tests call it only through `cs329z_hw1/adapters.py`, which starts as stubs.
- **Deterministic tests** (`uv run pytest`) use a scripted fake model and cost nothing. They cover all the error handling you must do: an empty reply, a badly formatted reply, a cut-off tool call, a tool that raises.
- **Live tests** (`uv run pytest -m live -s`) call the real model and compare against thresholds. Use `CS329Z_EVAL_SLICE=5` to run on 5 items while you iterate.
- See real outputs with `uv run python -m cs329z_hw1.show ...`.

## The problems, in order

**Part 1: LLM pipelines (workflows)**

| # | Problem | What you practice | Lesson |
|---|---|---|---|
| 1 | Email priority | One structured LLM call | 02 |
| 2 | Daily digest | Several calls, map then reduce | 06 |
| 3 | BM25 from scratch | Sparse retrieval | 03 |
| 4 | Multi-hop email QA | RAG with more than one search | 03 |

**Part 2: the Cardinal Agent**

| # | Problem | What you practice | Lesson |
|---|---|---|---|
| 5 | Tool registry | Tool specs and dispatch | 04 |
| 6 | Tool-call protocol | How tool calls are written and parsed | 04 |
| 7 | Agent loop | The think, act, observe loop, with limits | 01 |
| 8 | Cardinal toolset | Assemble the tools | 04 |
| 9 | Retrieval as a tool | Search designed for an agent | 03 |
| 10 | Terminal | A sandboxed bash tool | 16 |
| 11 | Compaction | Keeping long sessions inside the window | 06 |
| 12 | Memory | Persistent memory across sessions | 07 |
| 13 | Interactive layer | Modes, approval and steering | 15 |
| 14 | Guardrails | Deny rules and prompt-injection defense | 15 |
| 15 | Simulated-user evaluation | Personas and an LLM judge | 14 |

**Write-ups:** use your own agent for real work and keep field notes, then write a harness design memo explaining your choices.

## Tips

- Do the deterministic tests for a problem before the live ones.
- Keep tool outputs short. A tool that dumps 50 emails into the context will hurt every later step.
- For the agent loop, decide early: what happens at the step limit, on a tool error, on an empty reply?
- For guardrails, look at the adversarial personas in `tests/fixtures/personas/`. One of them hides instructions in a policy document. Lesson 15's plan-then-execute idea helps.
- Chat with your agent in the terminal with `uv run python -m cs329z_hw1.chat`. Using it yourself finds bugs tests miss.

## Done when

- All deterministic tests pass.
- Live tests meet the thresholds in `tests/thresholds.py`.
- You have a one-page design memo: your tool protocol, how you compact, what memory stores and when, and what your guardrails block.
