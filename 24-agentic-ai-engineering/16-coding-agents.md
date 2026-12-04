# 16: Coding and Software Agents

Stanford slides: [Lecture 18, Coding and Software Agents](https://web.stanford.edu/class/cs329z/slides/lecture18.pdf)

## Why this matters

Coding agents are the most widely used agents today: Claude Code, Codex, Cursor, GitHub Copilot's agent mode, Devin, OpenHands and many more. They are also where agent research moves fastest, because code has something most domains lack: **a cheap, objective check** (does it compile, do the tests pass?). Studying coding agents teaches you how agents and their evaluations improve together, and how much the harness matters.

## 1. What a coding agent is

<p align="center"><img src="images/fig-16-terminal.svg" alt="A coding agent works in a terminal loop" width="100%"></p>
<p align="center"><em>Figure 16.1: A coding agent is the agent loop with bash as the action. Running the tests is how it checks its own work.</em></p>

A clean definition: **a coding agent is a ReAct agent (lesson 01) whose environment is a computer and whose actions are terminal commands.**

- The agent **writes code** or commands.
- It **runs** them and reads the output (standard output, errors, test results).
- It **changes the environment** (edits files, installs packages).
- It **repeats** until done.

Typical tasks range from fixing a GitHub issue in a large repo, to adding a feature, to writing a whole codebase from a description.

## 2. A short history of machines that code

- **1950s, compilers.** At the time this was called **automatic programming**: you wrote Fortran, and the machine wrote the assembly for you.
- **1960s to 1980s, program synthesis.**
  - **Inductive synthesis:** learn a program from input/output examples, by searching over possible programs. (Excel's Flash Fill, 2013, is a famous descendant.)
  - **Deductive synthesis:** derive a program from a formal specification through steps that preserve correctness, so the result is correct by construction.
- **2010s:** natural language as the specification. Neural networks learn to translate descriptions into code (NL2Bash, early neural program synthesis).
- **2020s:** pretrained models for code (code2vec, CodeBERT), then large language models trained on huge amounts of code (Codex, 2021), and now agents.

## 3. How evaluation changed

Three realisations moved code evaluation from comparing text to running code.

**1. Similar text does not mean working code.** Early metrics like BLEU and **CodeBLEU** compared generated code with a reference solution by text overlap. But two programs can look completely different and both be correct, or look almost identical and one be broken. **HumanEval** (2021) switched to **running unit tests**: 164 hand-written Python function problems, each checked by tests. It also introduced the **pass@k** metric (lesson 14).

**2. Coding is interactive.** People write, run, read the error and fix. HumanEval, MBPP and APPS were one-shot: write the function, done. **InterCode** (2023) framed coding as an **environment**: code is the action, execution output is the observation. Giving models a terminal and multiple turns improved results on every task they tried.

**3. Real tasks are harder.** Real codebases have large APIs, many dependencies, long files and vague bug reports. **SWE-bench** (2023) built tasks from real GitHub issues and the pull requests that fixed them, in 12 popular Python repositories. The agent gets the repo and the issue text. Hidden tests from the fixing PR decide success. At launch, the best systems solved only a few percent of tasks.

In four years the question changed from *"can it write a function from a docstring?"* to *"can it work in a real repo through a terminal and pass hidden tests?"*

## 4. How the agents evolved

### The retrieval baseline

SWE-bench's first baselines used **retrieval** (BM25, lesson 03) to find the likely files, pasted them into the prompt, and asked the model to write a patch in one go. A model fine-tuned on similar issue/PR pairs (SWE-Llama) was also tried. Results were weak: finding the right place in a big repo, and getting the patch exactly right without running anything, is hard.

### SWE-agent and the Agent-Computer Interface

Why not just give the model a plain terminal? Because models are not humans:

- They act in **discrete steps** and cannot "glance" at a file.
- Long, noisy outputs **flood their context**.
- They cannot use interactive tools like `vim` or GUIs well.

**SWE-agent** (2024) introduced the **Agent-Computer Interface (ACI)**: tools designed for the model, the way a user interface is designed for people. For example:

- A **file viewer** that shows 100 lines at a time with line numbers, and commands to scroll and jump.
- A **search** command that returns a compact list of matches instead of pages of `grep` output.
- An **edit** command that replaces a line range and runs a **linter immediately**, rejecting edits that introduce syntax errors.
- **Short, informative feedback**, including an explicit message when a command succeeds with no output.

Its analysis also found that agents **repeat mistakes visible in their history**. Hiding failed attempts from the context (a form of observation masking, lesson 06) helped.

### The scaffold explosion (2024 onward)

| System | Key idea |
|---|---|
| **AutoCodeRover** | Structured code search over classes and methods (program structure, not just text) |
| **OpenHands** | A broad open platform: sandboxed runtime, browser, many agent types and evals |
| **Agentless** | Not an agent at all: a fixed **localise → repair → validate** workflow. Competitive, cheap and predictable |
| **SWE-Search** | Tree search over actions with backtracking: spend more compute, explore alternatives |
| **mini-SWE-agent** | About 100 lines, **bash only**, a flat history. Shows that strong models need little scaffolding |
| **live-SWE-agent** | The agent writes **its own tools** on the fly as it works |

The trend: from **workflows** where the designer decides the steps, to **agents** where the model drives, with **less scaffolding as models get stronger**. Models are now trained on many scaffolds, so they adapt to different harnesses.

### The core of a bash-only coding agent

````python
import re, subprocess

SYSTEM = """You are a software engineer working in a git repository at /repo.
Each reply: think briefly, then give exactly ONE bash command in a ```bash block.
Run the tests to check your work. When the task is complete and tests pass, reply with TASK_DONE."""

def extract_bash(text: str) -> str | None:
    m = re.search(r"```bash\n(.*?)```", text, re.S)
    return m.group(1).strip() if m else None

def run(cmd: str, timeout: int = 60) -> str:
    try:
        p = subprocess.run(cmd, shell=True, cwd="/repo", capture_output=True,
                           text=True, timeout=timeout)          # run inside a sandbox container!
        out = (p.stdout + p.stderr).strip() or "(command succeeded with no output)"
        return f"exit code {p.returncode}\n{out}"
    except subprocess.TimeoutExpired:
        return f"Command timed out after {timeout}s. Try a faster or narrower command."

def coding_agent(llm, task: str, max_steps: int = 50) -> list[dict]:
    history = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    for _ in range(max_steps):
        reply = llm(history)
        history.append({"role": "assistant", "content": reply})
        if "TASK_DONE" in reply:
            break
        cmd = extract_bash(reply)
        if cmd is None:
            history.append({"role": "user", "content": "Please give exactly one ```bash command."})
            continue
        out = run(cmd)
        if len(out) > 6000:                                        # keep context small
            out = out[:3000] + "\n...[output truncated]...\n" + out[-3000:]
        history.append({"role": "user", "content": out})
    return history
````

That is essentially the whole idea of mini-SWE-agent. Everything else (better tools, context management, sandboxing, parallel attempts) is refinement.

## 5. Agents and evals improve together

<p align="center"><img src="images/fig-16-cycle.svg" alt="Agents and evals improve in a cycle" width="100%"></p>
<p align="center"><em>Figure 16.2: Progress in coding agents comes from a cycle: hard evals expose failures, builders make similar training environments, models improve, and the eval saturates.</em></p>

A cycle drives progress:

1. **Evals** find hard, realistic tasks that current agents fail.
2. **Builders** create similar environments at scale (SWE-smith, R2E-Gym, lesson 11).
3. **Models** are post-trained on those environments with RL.
4. Models **saturate** the eval, and harder evals appear. Repeat.

Today's coding benchmark families:

| Family | Examples | Tests |
|---|---|---|
| Repo editing | SWE-bench, SWE-bench Verified, Multilingual, Pro | Fixing issues in real repos |
| Mixed terminal tasks | Terminal-Bench | Broad command-line skill |
| Training models | MLE-bench, PaperBench, PostTrainBench | Running ML experiments, reproducing papers |
| Whole codebases | Commit0, NL2Repo, ProgramBench | Writing a library or program from a spec |
| Security | CyBench, CyberGym | Capture-the-flag and vulnerability tasks |
| Finding bugs | Newer bug-discovery benchmarks | Finding bugs nobody has reported yet |

## 6. Using coding agents well in your own work

Practical lessons from teams that use coding agents daily:

- **Tests are the steering wheel.** An agent with a fast, reliable test suite can fix and refactor safely. Without tests, it guesses.
- **Write an instructions file.** Most coding agents read a repo file (for example `AGENTS.md` or `CLAUDE.md`) with build commands, test commands, code style and "do not touch" rules. It is cheap context with a big payoff.
- **Small, clear tasks.** "Add pagination to the `/orders` endpoint, with tests" beats "improve the API".
- **Review everything.** Read the diff as you would a junior colleague's pull request. Watch for weakened tests and silently skipped checks (lesson 15).
- **Sandbox it.** Run agents in a container or a cloud sandbox with no production secrets.
- **Parallel attempts plus tests** (pass@k with a verifier) is a cheap way to boost success on hard tasks.

## 7. On the cloud: coding agents and sandboxes

- **AWS:** **Bedrock AgentCore Code Interpreter** gives agents a managed, isolated sandbox to run code (Python, JavaScript, TypeScript), usable as a tool from Strands or any framework. AgentCore Runtime can host a coding agent with per-session isolation. **Amazon Q Developer** and **Kiro** are AWS's own coding assistants.
- **Azure:** Foundry Agent Service includes a **Code Interpreter** tool that runs Python in a sandbox. **Azure Container Apps dynamic sessions** provide isolated sandboxes on demand for running untrusted code. **GitHub Copilot's coding agent** works on issues inside GitHub Actions runners and opens pull requests.

```python
# Strands agent with the AgentCore Code Interpreter as a tool (sketch; see the Strands and AgentCore docs)
from strands import Agent
from strands_tools.code_interpreter import AgentCoreCodeInterpreter

ci = AgentCoreCodeInterpreter(region="us-east-1")
agent = Agent(tools=[ci.code_interpreter],
              system_prompt="Write and run Python to answer data questions. Show the code you ran.")
agent("Generate 1,000 samples from a normal distribution and report the mean and std.")
```

The value of a managed sandbox: the code the model writes runs somewhere with **no access to your secrets or network**, and is thrown away afterwards.

## Common mistakes

- Letting a coding agent run on your laptop with your real credentials.
- No tests, so "it works" means "it compiled".
- Accepting diffs that edit or delete tests to make them pass.
- Huge, vague tasks with no definition of done.
- Not giving the agent the build and test commands, so it wastes steps discovering them.

## Key takeaways

- A coding agent is ReAct in a terminal, with bash (or code) as the action.
- Evaluation moved from comparing text to running hidden tests in real repos.
- The Agent-Computer Interface matters, but strong models need less scaffolding over time.
- Agents and evals push each other forward in a cycle.
- In practice: tests, an instructions file, small tasks, review and sandboxes.

## Further reading

- Chen et al., [Evaluating Large Language Models Trained on Code (HumanEval)](https://arxiv.org/abs/2107.03374) (2021)
- Yang et al., [InterCode](https://arxiv.org/abs/2306.14898) (2023)
- Jimenez et al., [SWE-bench](https://arxiv.org/abs/2310.06770) (2023)
- Yang et al., [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering](https://arxiv.org/abs/2405.15793) (2024)
- Xia et al., [Agentless](https://arxiv.org/abs/2407.01489) (2024) · Zhang et al., [AutoCodeRover](https://arxiv.org/abs/2404.05427) (2024)
- [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) · [OpenHands](https://github.com/All-Hands-AI/OpenHands)
- [AgentCore Code Interpreter](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/code-interpreter-tool.html) · [Azure Container Apps dynamic sessions](https://learn.microsoft.com/azure/container-apps/sessions)

## Try it

1. Make a toy repo with one small function and one failing test (for example a date parser that swaps day and month).
2. Run the `coding_agent` above (inside a Docker container) or [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) on it.
3. Read the full trajectory. How many commands before it first ran the tests? Did it ever repeat a failed command?
4. Add a short `AGENTS.md` with the test command and one style rule. Run again. Did it save steps?
5. Run it 5 times. Report pass@1 and pass@5 (lesson 14).
