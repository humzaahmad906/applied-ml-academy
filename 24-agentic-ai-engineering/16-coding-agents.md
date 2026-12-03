# 16: Coding and Software Agents

Stanford slides: [Lecture 18, Coding and Software Agents](https://web.stanford.edu/class/cs329z/slides/lecture18.pdf)

## Why this matters

Coding agents are the most used agents today, and the place where agent research moves fastest. They also show clearly how agents and their evals improve together.

## What a coding agent is

Formally: **a ReAct agent whose environment is a terminal and whose action is a bash command.** It writes code, runs it, reads the output, changes the environment and repeats. Tasks range from fixing a GitHub issue to writing a whole codebase.

## A short history of machines that code

- **1950s, compilers:** called "automatic programming" at the time. You wrote Fortran, the machine wrote assembly.
- **1960s to 1980s, program synthesis:** *inductive* (learn a program from input and output examples) and *deductive* (derive a program from a formal spec, correct by construction).
- **2010s:** natural language as the spec. Neural program synthesis.
- **2020s:** pretrained models for code (CodeBERT and others), then LLMs.

## How evaluation changed

Three realizations moved evaluation from comparing text to running code:

1. **Similar text does not mean working code.** Two very different programs can do the same thing. HumanEval (164 Python functions with unit tests) judged by running tests instead.
2. **Coding is interactive.** People write, run and fix. InterCode treated coding as an environment: code is the action, execution output is the observation. Giving models a terminal helped on every task.
3. **Real tasks are harder.** Real repos have big APIs, many dependencies and unclear bugs. **SWE-bench** turned real GitHub issues and their fixing pull requests into tasks with hidden tests. Models struggled at first.

From 2020 to 2024 the shift was: *generate a function from a prompt and compare text* → *work in a terminal and pass hidden tests*.

## How the agents evolved

- **Retrieval baseline:** find likely files with RAG, then edit. Weak.
- **SWE-agent:** introduced the **Agent-Computer Interface (ACI)**. The harness should be designed for the model, just as a UI is designed for people: compact file viewers, an edit command with linting, short and clear outputs. Removing failed attempts from the history also helped, since models tend to repeat mistakes in context.
- **Then a burst of designs:**
  - *AutoCodeRover:* structured code search.
  - *OpenHands:* broad toolkit and platform.
  - *Agentless:* a fixed workflow, localize → repair → validate. Competitive and cheap.
  - *SWE-Search:* tree search with backtracking.
  - *mini-SWE-agent:* about 100 lines, bash only. Shows strong models need less scaffolding.
  - *live-SWE-agent:* the model writes its own tools as it goes.

The trend: from fixed workflows to model-driven agents, with **less scaffolding as models get stronger**.

```python
# The heart of a bash-only coding agent
while True:
    reply = llm(history)
    cmd = extract_bash(reply)                    # the one action type
    if cmd is None or "TASK_DONE" in reply:
        break
    out = run(cmd, timeout=60)                   # fresh subprocess, in a sandbox
    history.append({"role": "user", "content": out[-4000:]})   # trim long output
```

## Agents and evals improve together

1. Evals find hard, realistic tasks.
2. Builders create similar environments at scale (SWE-smith, R2E-Gym).
3. Models are post-trained on them.
4. Models saturate the eval, and harder evals appear. Repeat.

Today's coding benchmark families:

- **Repo editing:** SWE-bench and its multilingual and larger follow-ups.
- **Mixed terminal tasks:** Terminal-Bench.
- **Training models:** MLE-bench, PaperBench, PostTrainBench.
- **Writing whole codebases:** Commit0, NL2Repo, ProgramBench.
- **Security:** CyBench and CyberGym (capture-the-flag).
- **Finding bugs:** new benchmarks for bug discovery.

## Key takeaways

- A coding agent is ReAct in a terminal with bash as the action.
- Running tests replaced comparing text.
- The harness (ACI) matters, but strong models need less of it.
- Agents and evals push each other forward.

## Try it

Run [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) on a small bug in one of your own repos (or a toy repo you make with one failing test). Read the full trajectory. Count: how many commands before it first ran the tests? Did it ever repeat a failed command? Write one change to the instructions that would have saved steps, and test it.
