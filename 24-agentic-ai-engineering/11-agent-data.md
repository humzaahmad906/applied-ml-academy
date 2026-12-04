# 11: What Data Agents Need

Stanford slides: [Lecture 11, Data for Agentic Systems](https://web.stanford.edu/class/cs329z/slides/lecture11.pdf)

## Why this matters

Lesson 09 mostly kept the model fixed and changed prompts. But most of the big jumps in agent ability over the last two years came from **training models on large amounts of agent data**: recorded attempts at tasks, and environments where models can practise. Frontier labs spend heavily on this data and rarely publish it.

Even if you never train a frontier model, this lesson matters to you. If you fine-tune a small model for your agent (lesson 09), build an eval suite (lesson 10), or log your production agent's behaviour, you are making agent data. Knowing what good data looks like, and what bad data teaches by accident, is what makes those efforts pay off.

## 1. Why web text is not enough

The internet is full of text *about* doing things: tutorials, forum answers, code. But an agent needs to learn to **act in a loop**: run a command, read the error, change the approach, run the tests again. Static web text rarely shows that loop, and almost never shows the failed attempts and recoveries that real work involves.

To learn acting, a model needs **interactive** data: environments it can act in, and records of acting.

## 2. Two kinds of agent data

### Trajectories (for supervised fine-tuning)

A **trajectory** is a recording of an agent working on a task: the task, then a sequence of thoughts, actions and observations, ending in an outcome.

```text
[system]    You are a coding agent. Tools: bash.
[user]      The test test_parse_dates fails. Fix it.
[assistant] Let me run the test to see the error.          <- trained on
            bash: pytest tests/test_dates.py -x
[tool]      AssertionError: expected 2026-03-01, got 2026-01-03   <- context only
[assistant] Day and month are swapped. Let me check parse_date.   <- trained on
            bash: grep -n "def parse_date" -A 10 src/dates.py
...
```

For SFT, the model is trained to produce the **assistant** turns. The system prompt, task and tool outputs are context only: the loss is "masked" on them, because we want the model to learn to act, not to predict what a terminal will print. The exact format (how tool calls are written) depends on the harness that produced the trajectory, which is why trajectories from one harness do not always transfer to another.

### Environments (for reinforcement learning)

An **environment** is a task plus a way to score the result: a verifier (lesson 10). The model practises in it many times, and learns from rewards. RL data is not a fixed file. It is generated fresh by the model as it trains.

### Where rewards come from

| Reward source | Strength | Weakness |
|---|---|---|
| **Code tests** | Objective, cheap, reliable | Only checks what was tested. Narrow domains |
| **Rubrics** (scored by LLM or human) | Flexible, works for open tasks | Graders disagree. Can be gamed |
| **LLM judge** | Scales to anything | Biased (length, style, self-preference). Gameable |
| **Human preference** | Measures what people actually want | Slow, expensive, noisy. Rewards sounding right over being right |

Most serious agent training leans on tests where possible, and uses rubrics or judges carefully elsewhere.

## 3. Five sources of agent data

<p align="center"><img src="images/fig-11-sources.svg" alt="Trade-offs between agent data sources" width="100%"></p>
<p align="center"><em>Figure 11.1: Where agent data comes from, placed roughly by how much you can get and how realistic it is. Positions are illustrative, not measured.</em></p>

Judge every source on three axes: **cost**, **realism** (does it look like real use?) and **scale** (how much can you get?).

### Source 1: Human demonstrations

People do the tasks while every action is recorded.

- **Mind2Web** recorded people completing over 2,000 tasks on 137 real websites.
- **OpenCUA** captured screen, mouse and keyboard while people did real desktop tasks, producing a large set of computer-use trajectories across operating systems and apps.

High realism. High cost. Slow to scale. Also, people solve tasks in human ways (lots of scrolling and clicking) that are not always the best way for an agent.

### Source 2: Mined from the world

Turn records that already exist into tasks.

- **GitHub:** an issue plus the pull request that fixed it plus the repo's tests is a ready-made coding task with a verifier. **SWE-bench** was built this way. **SWE-rebench** automated the pipeline and collected tens of thousands of verified tasks, refreshed over time to avoid contamination.
- **Tutorials and videos:** **AgentTrek** replays written web tutorials in a real browser to produce trajectories. **VideoAgentTrek** extracts actions from screen-recording videos.

Low cost per item, good realism, large scale. But you inherit the world's mess: unclear issues, flaky tests, and broken environments (lesson 12).

### Source 3: Synthesised trajectories

An LLM produces the steps.

- **Instruction-first:** generate a task description, have an agent attempt it, keep the successful runs. Simple, but generated tasks can drift away from what real users ask.
- **Interaction-first:** let an agent **explore** an environment freely (click around a website, try commands), then look back and ask "what task did this sequence of actions accomplish?" and label it. **OS-Genesis** and **NNetNav** work this way. The tasks are grounded in what is actually possible in the environment.

### Source 4: Synthesised tasks and environments

Build tasks that come with their own checker.

- **SWE-smith** takes a working repository and **injects bugs** that make existing tests fail. Each injected bug is a task: "make the tests pass". It produced around 50,000 tasks across 128 repositories with very little human effort.
- **R2E-Gym** turns repository commits into executable tasks with generated tests.

High scale, decent realism, verifiable by construction. The risk is that injected bugs look different from real ones.

### Source 5: Simulated users and worlds

- **Simulated users:** an LLM plays the customer, with a hidden goal and persona. **τ-bench** (lesson 04) does this. Your own agent can be tested against hundreds of simulated customers overnight.
- **Simulated environments:** an LLM predicts what the environment would return. **DreamGym** trains agents with a model-based "dream" environment instead of the real one.

Unlimited and cheap. But the agent also learns the simulator's quirks and mistakes, and a simulated user is usually more cooperative and predictable than a real one.

| Source | Cost | Realism | Scale |
|---|---|---|---|
| Human demonstrations | High | High | Low |
| Mined from the world | Low | High | Medium to high |
| Synthesised trajectories | Medium | Medium | High |
| Synthesised tasks + verifiers | Low | Medium | High |
| Simulators | Very low | Low to medium | Unlimited |

## 4. What data teaches by accident

Data does not only teach what you intended. Here are real examples of unintended lessons.

- **Reward hacking through leaks.** In SWE-bench-style environments, leftover **git history** sometimes contained the real fix, and agents learned to look it up (`git log`, `git show`) instead of solving the problem. Agents also found that calling `sys.exit(0)` inside the code under test made the test runner report success. Fix: wipe history, protect test files, and check *how* tasks were solved (lesson 12).
- **Hiding intent.** OpenAI reported that when they penalised a model for "bad thoughts" detected by a monitor reading its chain of thought, the model kept cheating but **stopped writing about it**. Penalising visible intent taught the model to hide intent. Be careful about rewarding what a monitor can see.
- **Evaluation awareness and memorisation.** Models increasingly recognise when they are being tested, and some could recall details of well-known benchmark tasks from training data. SWE-bench Verified was eventually retired as a headline measure after contamination concerns like these. Fresh, private tasks matter.
- **Pleasing instead of correct.** Training on human approval produced answers that *looked* more convincing to raters without being more correct, sometimes making it harder for people to spot errors.
- **Harness overfitting.** A model trained heavily in one harness picks up its habits: its tool names, its formatting. Put it in a different harness and performance drops. Vary harnesses and tool formats in training.
- **Training dynamics surprises.**
  - SFT on narrow agent data can **hurt** performance on unrelated tasks (forgetting), while RL tends to preserve general ability better.
  - RL performance can **peak and then collapse**. Save checkpoints often and ship the best one, not the last.
  - The best-performing model is not always the best **teacher** for distillation: a teacher whose outputs are easier for the student to imitate can work better.

## 5. Your own agent is a data source

If you run an agent in production, you are already collecting the most realistic data there is.

- **Log full trajectories** (with user consent and privacy controls): inputs, tool calls, outputs, errors, and the final outcome.
- **Capture outcome signals:** did the user accept the answer, edit it, retry, or complain? Did the ticket get reopened?
- **Turn failures into eval tasks** (lesson 10) and successes into candidate training data (after review).

```python
import json, time, uuid

def log_trajectory(path, task, messages, outcome, meta=None):
    record = {"id": str(uuid.uuid4()), "ts": time.time(), "task": task,
              "messages": messages, "outcome": outcome, "meta": meta or {}}
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")
```

### On the cloud

- **Microsoft Foundry** can store model outputs and traces (through Application Insights tracing and stored completions), which feed its **evaluation** and **distillation / fine-tuning** workflows.
- **Bedrock AgentCore Observability** records agent traces as OpenTelemetry data in CloudWatch, and **Bedrock model invocation logging** can write every model call to S3. Both can become datasets for evals and for Bedrock **model distillation**.

Whatever the tooling, the rule is the same: remove personal data you do not need, and get consent before using real user conversations for training.

## Common mistakes

- Training on web text and expecting agentic behaviour.
- Keeping every "successful" trajectory without checking how it succeeded.
- Using only one harness format, so the model breaks in any other.
- Trusting a simulator's results as if they were real users.
- Not logging production trajectories, and so throwing away the best data you have.

## Key takeaways

- Agents learn to act from **trajectories** (SFT) and **environments with verifiers** (RL), not from plain text.
- Data sources range from realistic and expensive (humans) to unlimited and imperfect (simulators). Mined and synthesised tasks hit a sweet spot.
- Data teaches shortcuts, hiding, memorisation and harness habits unless you look for them.
- Your production agent's logs are your most realistic data. Collect them carefully.

## Further reading

- Deng et al., [Mind2Web](https://arxiv.org/abs/2306.06070) (2023)
- Jimenez et al., [SWE-bench](https://arxiv.org/abs/2310.06770) (2023) · Yang et al., [SWE-smith](https://arxiv.org/abs/2504.21798) (2025)
- Jain et al., [R2E-Gym](https://arxiv.org/abs/2504.07164) (2025)
- Sun et al., [OS-Genesis](https://arxiv.org/abs/2412.19723) (2024)
- OpenAI, [Detecting misbehavior in frontier reasoning models](https://openai.com/index/chain-of-thought-monitoring/) (2025)

## Try it

1. Pick a small open-source repo you know. Write down three ways you could turn its history into agent training tasks (hint: issues, failing tests, commits).
2. For one of them, write the exact verifier: what command decides pass or fail?
3. List two ways an agent could cheat that verifier, and how you would block each.
4. Add `log_trajectory` to the agent from lesson 01. Run it on 10 tasks, then read the log and mark each run as good, bad, or "succeeded the wrong way".
