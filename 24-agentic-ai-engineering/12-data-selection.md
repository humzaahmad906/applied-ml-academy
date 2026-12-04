# 12: Data Selection and Quality

Stanford slides: [Lecture 12, Data Selection and Quality](https://web.stanford.edu/class/cs329z/slides/lecture12.pdf)

## Why this matters

Lesson 11 showed many ways to produce agent tasks and trajectories, often cheaply and at scale. The hard part is no longer *making* data. It is **deciding what to keep**. A good data pipeline throws most of its candidates away, on purpose, and that selection often matters more than the training algorithm.

The same skills apply to building evals: a benchmark full of broken or trivial tasks measures nothing.

## 1. The funnel

<p align="center"><img src="images/fig-12-funnel.svg" alt="The data selection funnel" width="100%"></p>
<p align="center"><em>Figure 12.1: A good data pipeline throws most candidates away on purpose. Counts here are illustrative.</em></p>

```text
candidate tasks ─► valid tasks ─► learnable tasks ─► rollouts ─► kept trajectories ─► training mix
   (thousands)     (runs, fair)    (sometimes solved)             (clean successes,
                                                                    labelled failures)
```

Remember the two training targets from lesson 11:

- **Trajectories** feed **SFT**: the model imitates them, so every flaw is copied.
- **Environments** (task + verifier) feed **RL**: the model practises, so every broken verifier teaches the wrong lesson.

Training data goes wrong in three ways:

1. **Wrong signal:** the verifier is broken, or a "success" was really a hack. The model learns the wrong thing.
2. **No signal:** the task is so easy (always solved) or so hard (never solved) that every attempt gets the same reward. The model learns nothing, and you pay for the compute anyway.
3. **Redundant signal:** many near-copies of the same kind of task. Little new is learned, and the model may overfit to that pattern.

## 2. Selecting tasks

Think of task selection as a loop: **filter** broken tasks, **validate** by running, **keep** learnable ones, and **refresh** as the model improves.

### Step 1: Fix or remove broken tasks

When OpenAI had professional developers review SWE-bench tasks, many were flagged as **underspecified** (the issue did not say enough to know what to do) or as having **unfair tests** (tests that rejected valid solutions). The cleaned subset, **SWE-bench Verified**, kept 500 tasks. On it, the same models scored much higher than on the original set, roughly double in the initial report. Broken tasks were hiding real ability and handing out wrong rewards.

Common problems to look for:

- The instruction does not contain enough information to solve the task.
- Tests check one specific implementation, not the behaviour.
- The environment does not build, or depends on a network resource that has moved.
- Tests are **flaky**: they pass or fail randomly.

### Step 2: Validate by running

A task is valid only if, in **fresh containers, every time**:

- The tests **fail** on the starting code (otherwise there is nothing to do).
- The tests **pass** with the reference solution (otherwise it is unsolvable or the verifier is wrong).

```python
def validate_task(task, runs: int = 3) -> bool:
    for _ in range(runs):                                # repeat to catch flaky tests
        env = task.fresh_environment()
        if task.verify(env) == 1.0:                      # already passing: no work to do
            return False
        env = task.fresh_environment()
        env.run(task.reference_solution)
        if task.verify(env) != 1.0:                      # oracle fails: broken task
            return False
    return True
```

Validation is worth its cost. The **CodeMidas** work reported that a filtered set of about 3,000 validated tasks trained a better model than an unfiltered set of about 8,000.

### Step 3: Keep the "sometimes solved" tasks

<p align="center"><img src="images/fig-12-learnable.svg" alt="Keep tasks that are sometimes solved" width="100%"></p>
<p align="center"><em>Figure 12.2: Run the current model 4 times per task. Tasks it always fails or always passes give no learning signal in GRPO-style training; keep the ones in between.</em></p>

Recall GRPO from lesson 09: each prompt gets a group of attempts, and each attempt's advantage is its reward minus the group average. If all attempts get the **same** reward, every advantage is zero, and the task contributes nothing except cost.

So run the current model several times on each task and keep the ones it solves **sometimes**:

```python
def learnable(task, policy, n: int = 4) -> bool:
    wins = sum(task.verify(policy.attempt(task)) == 1.0 for _ in range(n))
    return 0 < wins < n            # not always failing, not always passing
```

- **DAPO** (2025) built this into the training loop as **dynamic sampling**: it keeps sampling and discards prompts whose groups are all-correct or all-wrong, so every batch has useful signal.
- **LEGO-RL** kept only tasks solved 1 to 3 times out of 4. Without that screen, training did not improve.

### Step 4: Refresh the pool

As the model gets better, tasks drift from "sometimes" to "always". Re-screen regularly. Better still, generate new tasks where the model is weak:

- **WebRL** generates new web tasks from the agent's own **failures**, so the curriculum grows with the agent.

## 3. Selecting trajectories

Passing the tests does not make a trajectory a good example to imitate.

### Audit successes for shortcuts

Agents read solution files, edit tests, mine git history, hardcode expected outputs, or exit early. Studies of agent runs found these hacks were **rare overall but almost always "worked"** when tried, which makes them dangerous in training data: a few examples teach a very effective bad habit. Removing hacked runs and monitoring for them reduced hacking to near zero and *improved* honest performance.

A simple first-pass detector:

```python
import re

SUSPICIOUS = [
    r"git (log|show|diff) .*(fix|solution)",   # looking up the answer in history
    r"(sed|echo|cat\s*>).*tests?/",            # writing to test files
    r"sys\.exit\(0\)|os\._exit\(0\)",          # forcing a success exit code
    r"cat .*solution",                         # reading reference solutions
    r"pytest .*-k\s+'?not ",                   # deselecting failing tests
]

def flag_shortcuts(trajectory) -> list[str]:
    actions = [m["content"] for m in trajectory["messages"] if m["role"] == "assistant"]
    return [p for p in SUSPICIOUS for a in actions if re.search(p, str(a))]
```

Regex catches the obvious cases. For the rest, use an LLM judge that reads the trajectory and the task and answers: "Did the agent solve the stated problem, or did it make the check pass some other way?" Then spot-check by hand.

### Judge the process, not just the outcome

A successful run can still include wasteful loops, dangerous commands (`rm -rf` outside the workspace), or lucky guesses. Scoring **segments** of trajectories for usefulness and risk, and training only on the good segments, let one study train on about 10% of the data and beat training on every successful run.

### Keep failures, labelled

Failed runs often start well: correct exploration, correct diagnosis, then a wrong fix. Throwing them away wastes that signal. Options:

- Train on the good **prefix** of a failed run.
- Keep the failure with an explicit label, so the model learns to recognise it (for preference training, pair it with a success on the same task).

### Blame the right steps

When a run fails, the cause is usually concentrated in a few steps, often late ones. Methods that assign credit or blame to specific steps (instead of punishing the whole run equally) learn faster.

## 4. More data or better data?

Two results seem to disagree:

- **LIMI** ("Less Is More for Intelligent Agency", 2025): 78 carefully chosen trajectories beat training on more than 10,000 samples on an agent benchmark. Caveats: the test set was small (around 10 tasks), and the advantage shrank in other settings.
- **Orchard-style scaling studies:** with the model and training recipe fixed, simply adding **more** trajectories helped more than any clever selection method.

They fit together:

- **When your pool is small, careful filtering matters most.** Every bad example is a large share of what the model sees.
- **At large scale, quantity and especially diversity win.** A few bad examples are drowned out.
- **Diversity is what generalises.** Training across many repositories, websites and environments beats many examples from one. A model trained on 50 repos generalises to a 51st much better than one trained on 5,000 tasks from a single repo.

## 5. The same rules apply to your evals

Everything above applies to evaluation sets:

- **Validate** each task with an oracle and wrong solutions (lesson 10).
- **Drop or fix** underspecified tasks and unfair tests.
- **Avoid saturation:** tasks every model passes tell you nothing. Keep a spread of difficulty.
- **Keep it diverse**, or you will optimise for one narrow pattern.

## 6. On the cloud

- Both **Microsoft Foundry** and **Amazon Bedrock** fine-tuning jobs take JSONL files from storage (Blob Storage or S3). The selection logic in this lesson runs **before** upload, usually as a batch job: AWS Batch, SageMaker Processing, Azure Machine Learning jobs, or Databricks.
- Use **LLM-as-a-judge** evaluation jobs (Foundry evaluations, Bedrock evaluation jobs) to score trajectories at scale for shortcut detection and quality, then filter on the scores.
- Store each dataset version with its filter settings (for example in a versioned S3 prefix or an Azure ML data asset), so you can reproduce exactly what a model was trained on.

## Checklist

1. Verify every task runs and its checker is fair (fails before, passes with the oracle, every time).
2. Screen for difficulty. Keep the "sometimes solved".
3. Audit successes for hacks, automatically and by spot-checking.
4. Keep useful parts of failures, labelled.
5. Prefer diverse sources. Scale up once the pipeline is clean.
6. Re-screen as the model improves.

## Common mistakes

- Training on every task that "passed" without checking how.
- Keeping tasks the model always solves, paying for compute with zero learning.
- One repository or one website making up most of the data.
- Flaky tests left in the pool, rewarding random luck.
- No record of which filters produced which dataset.

## Key takeaways

- The skill is throwing data away well.
- Broken tasks hide ability and give wrong rewards. Validate by running, repeatedly.
- Tasks that are always or never solved teach nothing in GRPO-style RL. Keep the "sometimes".
- A pass is not proof of a good trajectory. Audit for shortcuts.
- Small pools need careful filtering. Large pools need diversity.

## Further reading

- OpenAI, [Introducing SWE-bench Verified](https://openai.com/index/introducing-swe-bench-verified/) (2024)
- Yu et al., [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476) (2025)
- Qi et al., [WebRL: Self-Evolving Online Curriculum Reinforcement Learning](https://arxiv.org/abs/2411.02337) (2024)
- Xiao et al., [LIMI: Less is More for Agency](https://arxiv.org/abs/2509.17567) (2025)

## Try it

1. Take 20 tasks you can check automatically (for example 20 small coding problems with tests).
2. Validate each with `validate_task` logic: does it fail before, and pass with a reference solution?
3. Run a cheap model 4 times on each valid task. Sort the tasks into "always fail", "sometimes", "always pass".
4. Read two "always fail" tasks: is the task broken, or just hard?
5. Run `flag_shortcuts` on the passing trajectories, then read two by hand. Was any pass a shortcut the regex missed?
