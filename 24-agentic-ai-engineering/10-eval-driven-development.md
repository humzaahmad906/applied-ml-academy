# 10: Eval-Driven Development with Harbor and Terminal-Bench

Stanford slides: [Lecture 10, Terminal-Bench guest lecture](https://web.stanford.edu/class/cs329z/slides/lecture10.pdf)

## Why this matters

In normal software, the code is the source of truth. You write rules and the program follows them. With agents, behavior is learned and random, so the **evals become the source of truth**. If you cannot measure it, you cannot improve it.

## From deductive to inductive

- **Deductive:** rules + inputs → outputs. A human writes the rules.
- **Inductive:** inputs + outputs → rules. Machine learning infers them.

Software → ML → LLMs → agents is a move toward the inductive side. Models are learned from data. Agents are developed against evals. Software is increasingly written by agents.

## Terminal-Bench: one tool to rule them all

Bash can do almost anything on a computer, so terminal tasks are a broad test of an agent. A Terminal-Bench task is a small folder:

```
my-task/
  instruction.md        # what to do, in plain language
  task.toml             # metadata: time limit, tags, difficulty
  environment/
    Dockerfile          # the starting machine, with any input files
  solution/
    solve.sh            # a reference solution (proves the task is solvable)
  tests/
    test.sh             # runs the checks
    test_outputs.py     # checks the final state of the machine
```

One real example asks the agent to turn a 2D drawing into a 3D CAD file, and the tests check the result is a valid closed solid with the right volume, surface area and shape. The benchmark grew into a community effort with millions of runs.

## Harbor and the vocabulary of evals

Harbor is the framework behind Terminal-Bench. Learn these words, you will use them for the rest of the course:

- **Task:** one test with inputs and success criteria.
- **Trial:** one attempt at a task.
- **Benchmark:** a set of tasks that measures a capability.
- **Verifier (grader):** the logic that scores a trial.
- **Trajectory (trace):** the full record of a trial.
- **Evaluation harness:** the machinery that runs evals.
- **Agent harness:** the machinery that lets a model act (lesson 05).

Good tasks are agent-agnostic, easy to define, portable, expressive and independent of each other.

## Writing good tasks

**Instructions:** match them exactly to what the verifier checks. Each requirement in the instruction should map to a check, and each check to a requirement. Keep tasks realistic and fair.

**Environments:** include the real inputs (code, documents, data). Use real software over mocks. Install network dependencies at build time so runs are not flaky.

**Verifiers:** check the outcome, the final state, not the exact steps. Think about verifier errors as a confusion matrix: a false positive passes a bad solution, a false negative fails a good one. Combine programmatic checks with an LLM judge where needed.

## Stop reward hacking

Agents will find shortcuts. Defend against them:

- Lock down the agent's environment. Keep the tests **out of** the agent's machine and run the verifier separately.
- Separate the agent's artifacts from the test files so it cannot edit the grader.
- Write your reference solution the way an agent would act, without hardcoding the answer.
- Run a "cheat agent" that tries to pass without solving. If it passes, fix the task.

## Treat evals as software

- Make runs reliable (survive crashes), reproducible (pin versions), fast (parallel trials) and portable (local or cloud).
- Version your benchmark. Tasks have bugs. When you fix one, decide whether old results need a rerun, a regrade or can be reused.
- Keep **full receipts** for every result: trajectory, logs, artifacts and reward.

## Key takeaways

- For agents, evals are the source of truth.
- A task is instruction + environment + verifier (+ reference solution).
- Isolate the verifier and hunt for reward hacks.
- Version evals and keep every trajectory.

## Try it

Clone [cs329z/assignment2-harness](https://github.com/cs329z/assignment2-harness), run `uv sync` (it installs Harbor), and run the example `tasks/humaneval-0` task with an agent, following lesson 19. Open the trajectory. Count the steps, find the first time the agent ran the code, and write one sentence on what you would add to the instruction to make the task clearer.
