# 19: Lab 2, Build an Evaluation Task

Starter code: [cs329z/assignment2-harness](https://github.com/cs329z/assignment2-harness) (MIT, Stanford CS 329Z). Read its handout PDF, `cs329z_assignment2_evaluation.pdf`, in the repo.

## What you will build

Your own agent benchmark task in the Harbor format, the same format Terminal-Bench uses. First you run existing tasks (HumanEval, a SWE-bench Verified task and a Terminal-Bench task) and read the agent trajectories. Then you design, build and validate a new task, run a model on it five times, and write a report. Finally you peer-review someone else's task.

This lab puts lessons 10, 13 and 14 into practice.

## Setup

You need [uv](https://docs.astral.sh/uv/) and Docker.

```sh
git clone https://github.com/cs329z/assignment2-harness
cd assignment2-harness
cp .env.example .env          # add your API key
uv sync
uv run harbor --version
```

On an Apple Silicon Mac, run `export DOCKER_DEFAULT_PLATFORM=linux/amd64` before the SWE-bench task.

## Step 1: run the example tasks

Look at `tasks/humaneval-0/`. It has every part of a Harbor task:

```
instruction.md          the request
task.toml               metadata
environment/Dockerfile  the starting machine
solution/solve.sh       the reference ("oracle") solution
tests/test.sh           runs the checks
tests/test_outputs.py   the checks
```

Run it, then run the SWE-bench and Terminal-Bench examples from the handout. For each, open the trajectory and answer: where did the agent spend most of its steps? Where did it go wrong, if it did?

## Step 2: create your own task

Put it at `tasks/<your-task-id>/`. Your task must:

- Have a clear problem statement and test a capability you can explain.
- Be **multi-turn**: the agent must explore, act and react to what it sees, not answer in one step.
- Build its environment from a clean checkout, with all inputs included.
- Give the oracle full reward through the **same** verifier used for models.
- Check real outcomes. "The file exists" is not enough.
- Return a reward between 0 and 1.
- Look like real work, not a puzzle made hard by vague instructions or fragile setup.

Validate with the oracle as you go:

```sh
uv run harbor run --path tasks/<task-id> --agent oracle \
  --n-attempts 1 --n-concurrent 1 \
  --job-name <task-id>-oracle --jobs-dir tasks/<task-id>/artifacts --yes
```

Then attack your own verifier. Write a wrong solution, a half solution and a shortcut solution. The verifier should reject all three, and still accept a correct solution that differs from your oracle.

## Step 3: five model attempts and a report

Run the pinned agent five times. Report the score of each run, pass@k and pass^k (lesson 14), and what the failures had in common. Failures only count as evidence of difficulty if the task is clear, solvable, and failed for reasons tied to the capability you are testing.

## Step 4: peer review

Review another person's task as a benchmark designer would. Is the instruction aligned with the verifier? Can it be hacked? Is it realistic? Is the difficulty real or caused by vagueness?

## Before you finish

```sh
uv run python check_submission.py
```

It lists missing files and unanswered placeholders.

## Done when

- The oracle scores 1.0, and your wrong, partial and shortcut solutions score lower.
- You have five model attempts with trajectories saved.
- Your report explains what the task measures, why the verifier is trustworthy, and what the failures show.
