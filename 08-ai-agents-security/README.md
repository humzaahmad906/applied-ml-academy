<p align="center">
  <img width="100%" src="images/banner.svg" alt="AI Agents and Security cover">
</p>

<h1 align="center">8. AI Agents and Security</h1>

<p align="center">Three levels, from your first agent loop to agents that you can defend in a review and on a bad day.</p>

<p align="center">
  <a href="#levels">Choose a level</a> · <a href="#lessons">Lessons</a> · <a href="../README.md">All courses</a> · <a href="../docs/faq.md">FAQ</a>
</p>

| | |
| --- | --- |
| Start here | [Choose a level](#levels) |
| Size | 39 lessons in 3 levels, 4 of them projects |
| Level | Beginner, Intermediate, Advanced |
| Before you start | Beginner needs Python up to lesson 1.10 and lessons 7.1 and 7.3. The page of each level says what it needs |
| Tools used | Python's standard library, MCP and OpenAI SDKs, Docker, Playwright, DSPy |
| Code | [code/](code/) |

An agent is a model that may ask your code to do things, again and again, until a job is done. Two jobs grow around it. The **agent engineer** builds it: the loop, the tools, the tests. The **AI security engineer** asks what a stranger could make it do, and limits that. In a small team this is one person, so every level of this course has both sides.

The work grows like this. First you build a small, defined piece with help: a tool, a test, a repair. Then you own an agent that works with real customers and real money. Later you decide whether an agent is the right answer at all, you review the agents of other people, and you lead the day on which one of them does harm.

All security lessons are for defence. You attack only your own agent, in an invented shop.

<a id="levels"></a>
## Choose a level

| | [Beginner](beginner/README.md) | [Intermediate](intermediate/README.md) | [Advanced](advanced/README.md) |
| --- | --- | --- | --- |
| Start here if you can | write Python functions and small classes, and call a language model or say what it does | build a small agent with tools, limit it and test it with repeated runs | run an agent with real users, and attack and repair it |
| You learn to | build a small agent, keep it harmless, and show how often it works | connect it, let it remember and survive a crash, then find and close its weak points | decide, design, review, and lead when something breaks |
| Lessons | 8.1 to 8.9 | 8.10 to 8.25 | 8.26 to 8.39 |
| Time | about 15 hours and a project of 1 to 2 days | about 28 hours and two projects of a day each | about 28 hours and a project of 4 to 5 days |
| At the end | an assistant with small powers and a one-page report | an agent that handles bookings, and a weak one that you broke and repaired | a release decision, a design that you defended, and an incident that you solved |

**Not sure?** The page of each level has a short check. Each question names the lesson that closes the gap. You may start at any level, and stop at the end of any level.

**Is this enough for a job?** Not by itself. We read 102 adverts for these two jobs on 24 December 2026. Only two were for students or new graduates. 65 gave a number of years, and the middle value was 6. Most people come to this work from software, machine learning or security. A small, safe agent inside a job that you already have is a good first step. Each page says what its level makes you ready for, and what it does not.

## How to take the course

1. Take the check on the page of a level, and start where you miss only a few questions.
2. Read the lessons of a level in order. In Beginner, skip what is marked optional.
3. Do the sums on paper before you read the answer.
4. Run the scripts yourself. A lesson gives the command and says how to read the result.
5. Build the projects. They put the lessons together, and they are what you can show.

**You do not need a paid account.** The scripts bring a scripted model that plays fixed answers, so you can test everything around the model for free. That says nothing about a real model, and the lessons remind you of it. If you want one, you can use a paid service with a spending limit, or a model on your own computer.

<a id="setup"></a>
### Set up once

Course 1 starts scripts with `uv run`. Here we write `python`, so make one environment for the whole course. In a terminal, go to the folder `08-ai-agents-security/` and type:

```bash
uv venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python code/job_lab.py
```

Type the `activate` line again in each new terminal. All commands in the lessons run from this folder. Most scripts need nothing but Python. Install a package only when you reach its lesson:

| For | Type |
| --- | --- |
| any lesson with a real model (`--real NAME`), also one on your own computer | `uv pip install openai` |
| the official MCP library in 8.10 | `uv pip install "mcp>=2,<3"` |
| the box in 8.15 | [Docker](https://docs.docker.com/get-started/get-docker/), as a program on your computer |
| the ready-made filter in 8.20, a large download and optional | `uv pip install transformers torch` |
| the real browser in 8.29 | `uv pip install playwright`, then `playwright install chromium` |
| the sound in 8.30 | `uv pip install numpy` |
| the library in 8.31 | `uv pip install dspy` |

For a model on your own computer, a program such as [Ollama](https://docs.ollama.com/api/openai-compatibility) offers the same interface. Start it, load a model that can use tools, and add `--base-url http://localhost:11434/v1` to the command. A small local model makes more mistakes. For this course that is useful.

What an environment is: lesson [1.18](../01-python-software-engineering/beginner/18-packages-and-environments.md). Where keys belong: lesson [1.23](../01-python-software-engineering/intermediate/23-settings-secrets-logs.md).

<a id="lessons"></a>
## Lessons

### [Beginner](beginner/README.md)

- 8.1 [The Job: Build the Agent, Then Defend It](beginner/01-the-job.md)
- 8.2 [The Agent Loop](beginner/02-the-agent-loop.md)
- 8.3 [Tools a Model Can Use](beginner/03-tools.md)
- 8.4 [Safe from the First Day](beginner/04-safe-from-the-first-day.md)
- 8.5 [Workflow, Plan or Agent?](beginner/05-workflow-or-agent.md)
- 8.6 [Build a Test for an Agent](beginner/06-tasks-and-graders.md)
- 8.7 [Once Is Not Enough: pass@k and pass^k](beginner/07-repeated-runs.md)
- 8.8 [Find the Step That Went Wrong](beginner/08-reading-traces.md)
- 8.9 **[Project 1: A Counter Assistant with Small Powers](beginner/09-project-counter-assistant.md)**

### [Intermediate](intermediate/README.md)

- 8.10 [MCP: One Plug for Many Tools](intermediate/10-mcp.md)
- 8.11 [What the Model Sees](intermediate/11-context.md)
- 8.12 [Memory Between Sessions](intermediate/12-memory.md)
- 8.13 [Agentic RAG: When to Search Again](intermediate/13-search-agents.md)
- 8.14 [When It Crashes Halfway](intermediate/14-surviving-a-crash.md)
- 8.15 [Coding Agents and the Box They Run In](intermediate/15-coding-agents.md)
- 8.16 [Working with a Coding Agent](intermediate/16-working-with-a-coding-agent.md)
- 8.17 **[Project 2: An Agent You Can Trust With Bookings](intermediate/17-project-booking-agent.md)**
- 8.18 [What Can Go Wrong?](intermediate/18-threat-model.md)
- 8.19 [Prompt Injection Against Your Own Agent](intermediate/19-prompt-injection.md)
- 8.20 [Filters and What They Miss](intermediate/20-guardrails.md)
- 8.21 [Give It Less Power](intermediate/21-permissions-and-approval.md)
- 8.22 [Whose Key Is It? Identity for Agents](intermediate/22-whose-key-is-it.md)
- 8.23 [Managed Agent Services](intermediate/23-managed-agents.md)
- 8.24 [Attack It Before Others Do](intermediate/24-red-teaming.md)
- 8.25 **[Project 3: Break Your Agent, Then Repair It](intermediate/25-project-attack-and-repair.md)**

### [Advanced](advanced/README.md)

- 8.26 [From a Wish to an Agent Design](advanced/26-from-wish-to-agent-design.md)
- 8.27 [Agents That Start Themselves](advanced/27-agents-that-start-themselves.md)
- 8.28 [One Agent or Many?](advanced/28-many-agents.md)
- 8.29 [Agents That Use a Screen](advanced/29-computer-use.md)
- 8.30 [Voice Agents](advanced/30-voice-agents.md)
- 8.31 [Let a Program Tune the Prompt](advanced/31-tuning-prompts.md)
- 8.32 [Training on What Your Agent Did](advanced/32-agent-training.md)
- 8.33 [What a Model Gives Away](advanced/33-privacy.md)
- 8.34 [Things You Download](advanced/34-supply-chain.md)
- 8.35 [Jailbreaks: Getting Past a Refusal](advanced/35-jailbreaks.md)
- 8.36 [Designs That Hold When the Model Is Fooled](advanced/36-secure-designs.md)
- 8.37 [Reviewing an Agent, and Standards That Help](advanced/37-reviews-and-standards.md)
- 8.38 [When an Agent Does Harm](advanced/38-when-an-agent-does-harm.md)
- 8.39 **[Final Project: Ship an Agent](advanced/39-final-project.md)**
