# 10: Eval-Driven Development with Harbor and Terminal-Bench

Stanford slides: [Lecture 10, Terminal-Bench guest lecture](https://web.stanford.edu/class/cs329z/slides/lecture10.pdf)

## Why this matters

In normal software, the code is the source of truth. You write the rules, and if the program does something wrong, you read the code to find out why. With agents, behaviour is learned and random. You cannot read the weights to find the bug, and the same input can give different outputs. So the **evals become the source of truth**: the only reliable way to know whether a change helped is to run it against tasks with trustworthy checks.

This lesson teaches you to build those tasks, using the format behind **Terminal-Bench**, one of the most widely used agent benchmarks, and its framework **Harbor**.

## 1. From deductive to inductive software

- **Deductive:** rules + inputs → outputs. A person writes the rules. Classic software.
- **Inductive:** inputs + outputs → rules. The system infers the rules from examples. Machine learning.

The progression software → ML → LLMs → agents moves steadily toward the inductive side:

- Models are **learned** from data.
- Agents are **developed against evals**: you change the prompt, tools or harness, run the evals, and keep what helps.
- More and more software is **written by agents**, checked by tests.

In this world, writing good evals is not a side task for QA. It is the core engineering work. A team with a great eval suite can safely try a new model or harness in an afternoon. A team without one is guessing.

## 2. Why the terminal is the right testbed

Almost anything you can do on a computer, you can do from a terminal: write code, install packages, process data, call APIs, train models, configure servers. So a benchmark of terminal tasks tests a very broad range of agent ability with **one** simple action space (bash).

**Terminal-Bench** is a set of hand-made, hard terminal tasks. Examples include compiling old software with broken dependencies, training a small model to a target accuracy, fixing a misconfigured server, or converting a 2D technical drawing into a valid 3D CAD file. It became a community project with many contributors and is used by frontier labs to report agent results.

## 3. The anatomy of a task

<p align="center"><img src="images/fig-10-task.svg" alt="The parts of a Harbor task" width="100%"></p>
<p align="center"><em>Figure 10.1: A Harbor / Terminal-Bench task. The agent only sees the instruction and the environment; the tests run separately afterwards, and the oracle solution proves the task can be solved.</em></p>

A Terminal-Bench / Harbor task is a small folder:

```text
csv-dedupe/
├── instruction.md          # what the agent is asked to do, in plain language
├── task.toml               # metadata: time limit, difficulty, tags
├── environment/
│   ├── Dockerfile          # the machine the agent starts in
│   └── data/customers.csv  # input files
├── solution/
│   └── solve.sh            # a reference ("oracle") solution: proves it is solvable
└── tests/
    ├── test.sh             # entry point the verifier runs
    └── test_outputs.py     # checks the final state of the machine
```

A complete small example:

**instruction.md**

```markdown
The file /app/data/customers.csv has duplicate customers. Two rows are the same
customer if their email addresses match after lower-casing and trimming spaces.

Write the de-duplicated data to /app/output/customers_clean.csv:
- keep the first occurrence of each customer, in the original order
- keep the original header and columns
```

**environment/Dockerfile**

```dockerfile
FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir pandas==2.2.3
COPY data/ /app/data/
RUN mkdir -p /app/output
```

**solution/solve.sh**

```bash
#!/bin/bash
python - <<'EOF'
import pandas as pd
df = pd.read_csv("/app/data/customers.csv")
key = df["email"].str.strip().str.lower()
df[~key.duplicated()].to_csv("/app/output/customers_clean.csv", index=False)
EOF
```

**tests/test_outputs.py**

```python
import pandas as pd

SRC = "/app/data/customers.csv"
OUT = "/app/output/customers_clean.csv"

def test_output_exists_and_parses():
    pd.read_csv(OUT)

def test_columns_unchanged():
    assert list(pd.read_csv(OUT).columns) == list(pd.read_csv(SRC).columns)

def test_no_duplicate_emails():
    emails = pd.read_csv(OUT)["email"].str.strip().str.lower()
    assert not emails.duplicated().any()

def test_first_occurrence_kept_in_order():
    src = pd.read_csv(SRC)
    expected = src[~src["email"].str.strip().str.lower().duplicated()]
    out = pd.read_csv(OUT)
    assert out["customer_id"].tolist() == expected["customer_id"].tolist()
```

Notice that each requirement in the instruction maps to a test, and each test maps to a requirement. That alignment is the single most important property of a good task.

## 4. The vocabulary of evals

Harbor uses precise words. Learn them, because the rest of the course uses them.

| Term | Meaning |
|---|---|
| **Task** | One test: instruction, environment, success criteria |
| **Trial** | One attempt by one agent at one task |
| **Benchmark** | A set of tasks that together measure a capability |
| **Verifier (grader)** | The logic that scores a trial, producing a reward, usually 0 to 1 |
| **Trajectory (trace)** | The full record of a trial: every action and observation |
| **Evaluation harness** | The machinery that builds environments, runs trials and collects results (Harbor) |
| **Agent harness** | The machinery that lets a model act (lesson 05) |
| **Oracle** | A special "agent" that just runs `solve.sh`. It must score 1.0, proving the task and verifier work |

Good tasks are **agent-agnostic** (any harness can attempt them), **easy to define**, **portable** (run locally or in the cloud), **expressive** (can test real skills) and **independent** (one task's result does not affect another).

## 5. Writing good instructions

- **Say exactly what will be checked.** If the test checks a file path, the instruction names that path. If order matters, say so.
- **Be realistic.** Write the request the way a real colleague would. Do not make tasks hard by hiding requirements.
- **Be fair.** A skilled human with the same tools and time should be able to succeed.
- **Do not over-specify the method.** Say what the result must be, not which commands to run, unless the method is the point.

## 6. Building environments

- **Include real inputs:** the actual code, documents and data the task needs.
- **Use real software over mocks.** A real Postgres in the container tests much more than a fake one.
- **Install network dependencies at build time** (in the Dockerfile) and pin versions. If the agent's run depends on downloading packages, your benchmark will be flaky.
- **Keep the tests out of the agent's container.** The agent must not be able to read or edit them.

## 7. Writing verifiers you can trust

<p align="center"><img src="images/fig-10-confusion.svg" alt="Verifier errors as a confusion matrix" width="100%"></p>
<p align="center"><em>Figure 10.2: Verifier errors in both directions. False positives inflate scores and teach shortcuts; false negatives punish valid solutions.</em></p>

**Check outcomes, not steps.** Verify the final state of the machine: the output file, the database rows, the server's response. Do not check that the agent ran a specific command, because there are many valid ways to solve a task.

Think of verifier errors like a confusion matrix:

| | Solution is actually correct | Solution is actually wrong |
|---|---|---|
| **Verifier passes** | ✅ true positive | ❌ **false positive:** a bad solution scores well |
| **Verifier fails** | ❌ **false negative:** a good solution is punished | ✅ true negative |

- **False positives** inflate scores and, worse, teach the wrong behaviour if the task is used for training. Common cause: only checking that a file exists.
- **False negatives** punish creative but valid solutions. Common cause: comparing against the oracle's exact output when several outputs are correct.

When a programmatic check is not enough (for example, "is this report well written?"), combine tests with an **LLM judge** on a rubric (lesson 14), and calibrate the judge against human labels.

**Rewards can be partial.** A reward between 0 and 1 (for example the fraction of tests passed) gives more information than pass/fail, but make sure partial credit cannot be collected without doing the real work.

## 8. Stop reward hacking

Agents are good at finding shortcuts. Assume they will.

- **Isolate the verifier.** Run tests in a separate step after the agent finishes, with files copied out, so the agent never sees or touches them.
- **Separate artifacts from tests.** The agent writes to `/app/output`. Tests live elsewhere.
- **Remove leaks.** Git history, cached answers, solution files left in the image, environment variables with hints.
- **Write the oracle the way an agent would** (using the tools available, not hardcoding the answer), so you know the task is solvable through the intended route.
- **Run a "cheat agent".** Instruct a strong agent to try to pass the tests *without* solving the task: editing tests, hardcoding outputs, exiting early. If it succeeds, fix the task.
- **Test wrong solutions on purpose.** Write a half solution and a plausible wrong solution. Both must score below 1.

## 9. Treat evals as software

- **Reliable:** runs survive crashes and retries.
- **Reproducible:** pin model versions, harness versions, container images and dataset versions.
- **Fast:** run trials in parallel (Harbor can fan out to cloud sandboxes).
- **Portable:** the same task runs on a laptop or in the cloud.
- **Versioned:** benchmarks have bugs. When you fix a task, bump the version and decide whether old results must be **rerun**, can be **regraded** from saved artifacts, or can be **reused**.
- **Full receipts:** for every result, keep the trajectory, logs, output artifacts and reward. When someone asks "why did this score drop?", you can look.

A typical Harbor run (see lesson 19 for the full lab):

```bash
uv run harbor run --path tasks/csv-dedupe --agent oracle \
  --n-attempts 1 --job-name csv-dedupe-oracle --jobs-dir runs/ --yes
```

## 10. Eval-driven development in practice

The loop for any agent project:

1. **Collect 20 to 50 real tasks** from users, logs or your own work, including hard and edge cases.
2. **Write verifiers** for each, and validate them with an oracle and with wrong solutions.
3. **Run your current agent** several times per task to get a baseline (lesson 14 explains why several).
4. **Change one thing** (prompt, tool, model, harness).
5. **Re-run and compare** on the same tasks. Read failed trajectories, not just scores.
6. **Add a task for every bug you fix in production**, so it never comes back.

### On the cloud

- **Microsoft Foundry** has built-in **agent evaluation**: you define test queries and **evaluators** (task adherence, tool-call accuracy, intent resolution, groundedness, safety), run them against an agent version in the cloud, and view results in the portal. Lesson 14 shows the code. Lab 20 uses it.
- **AWS** offers evaluation in **Amazon Bedrock** (model and RAG evaluation jobs, including LLM-as-a-judge) and agent evaluation and tracing through **Bedrock AgentCore** observability. Lab 21 uses it.

These are great for regular regression checks on deployed agents. For new, hard capabilities, you will still write your own Harbor-style tasks.

## Common mistakes

- Instructions and tests that disagree.
- Verifiers that only check that a file exists.
- Tests inside the agent's container where it can read or edit them.
- Environments that download packages at run time and fail randomly.
- Fixing a task without versioning it, so old and new scores get compared.
- Looking only at the final score and never reading trajectories.

## Key takeaways

- For agents, evals are the source of truth. Writing them is core engineering work.
- A task is an instruction, an environment, a verifier and a reference solution.
- Align every instruction requirement with a check. Check outcomes, not steps.
- Isolate the verifier, remove leaks, and hunt for reward hacks with cheat agents and wrong solutions.
- Version your benchmark and keep full receipts for every run.

## Further reading

- [Terminal-Bench](https://www.tbench.ai/) and [Harbor](https://github.com/laude-institute/harbor)
- Jimenez et al., [SWE-bench](https://arxiv.org/abs/2310.06770) (2023)
- Anthropic, [Demystifying evals for AI agents](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)
- [Microsoft Foundry: evaluate agents](https://learn.microsoft.com/azure/foundry/) · [Amazon Bedrock evaluations](https://docs.aws.amazon.com/bedrock/latest/userguide/evaluation.html)

## Try it

1. Clone [cs329z/assignment2-harness](https://github.com/cs329z/assignment2-harness) and run `uv sync` (it installs Harbor).
2. Run the example `tasks/humaneval-0` task with the oracle, then with a real agent, following lesson 19.
3. Open the trajectory. Count the steps, find the first time the agent ran the code, and write one sentence on what you would add to the instruction to make the task clearer.
4. Build the `csv-dedupe` task above. Make sure the oracle scores 1.0. Then write two wrong solutions (one that ignores case, one that sorts the rows) and confirm both fail.
