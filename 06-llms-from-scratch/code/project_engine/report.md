# Report: a small inference engine

Copy this file to `code/project_engine/results/report.md` and fill it in. The numbers are in `results/marks.json`.

## Setup

| | |
|---|---|
| Date, and commit of the marks | |
| Model (`E_gqa:0`, `A_gpt2:0` or random weights) | |
| Route of project 1 (2,000 or 500 steps) | |
| Device | |
| Predictions before the first line of code: calls in `steady`, preemptions in `tight` | |

## The marks

| Mark | Number | Pass? |
|---|---|---|
| 1. Same text, `steady` | near ties: , faults: | |
| 1. Same text, `tight` | near ties: , faults: | |
| 2. Memory, `tight` | most blocks in use: of 48, preemptions: , prompt tokens found in blocks: | |
| 3. Work, `steady` | engine calls: , reference calls: , share: | |

Every near tie, one line each: request, position, gap.

## The int8 copy

Requests with a different text: of 32. Extra bits per byte: (95% range to ).

In one sentence, what these two numbers say together:

## The profile

Share of the step in the model: . Share in the scheduling: .

In two sentences: the most expensive kind of work, and what you would change first.

## What this engine does not do

Sampling, several GPUs, and:

## One thing that broke

- What the check said:
- What the cause was:
- How I found it:
- Which check would have shown it earlier:
