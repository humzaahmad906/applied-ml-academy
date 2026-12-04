# 08: Multi-Agent Systems

Stanford slides: [Lecture 8, Multi-Agent Systems](https://web.stanford.edu/class/cs329z/slides/lecture08.pdf)

## Why this matters

"Use a team of agents" sounds powerful: a researcher, a coder, a reviewer, each an expert. Sometimes it is. But every extra agent adds cost, latency, handoff losses and new ways to fail. Several careful studies found that a **single well-built agent often matches or beats a multi-agent system** on the same task. This lesson helps you decide when multiple agents are worth it, and how to build them so they work.

## 1. Single agent or many?

A **multi-agent system (MAS)** is a group of agents working toward a shared goal. Building one means designing three things:

- **Orchestration:** who decides what happens next?
- **Communication:** who talks to whom, and in what format?
- **Coordination:** who owns which task, what is shared, and how are conflicts resolved?

**Potential benefits**

- **Parallelism:** independent subtasks run at the same time, so the work finishes sooner.
- **Specialisation:** each agent has a focused prompt and only the tools it needs.
- **Context isolation:** each agent has its own context window, so none of them drowns (lesson 06).
- **Diversity:** different agents explore different approaches.

**Real costs**

- **Coordination overhead:** messages between agents cost tokens and time.
- **Information loss at handoffs:** each summary passed between agents drops detail.
- **Conflicting actions:** two agents edit the same file, or promise the customer different things.
- **Error propagation:** one agent's mistake becomes another's "fact".
- **Engineering complexity:** harder to debug, test and trace.

**The rule:**

1. Always build a strong **single-agent baseline** first.
2. Move to multiple agents only when subtasks are **truly separable** and you have **measured** a bottleneck (context overflow, latency, or quality on a specific subtask).
3. Compare on the same tasks, at the same cost budget.

A quick cost sanity check:

```python
def mas_cost(n_workers, tokens_per_worker, orchestrator_tokens, price_per_1k):
    return (n_workers * tokens_per_worker + orchestrator_tokens) / 1000 * price_per_1k

single = 120_000 / 1000 * 0.005                      # one agent, 120k tokens
multi  = mas_cost(4, 60_000, 30_000, 0.005)          # 4 workers + orchestrator
print(f"single ${single:.2f} vs multi ${multi:.2f}") # single $0.60 vs multi $1.35
```

Multi-agent systems commonly use several times more tokens than a single agent. Anthropic reported that its multi-agent research system used about 15 times more tokens than a normal chat, and was worth it only because research tasks are valuable and highly parallel.

## 2. Orchestration patterns

<p align="center"><img src="images/fig-08-orchestration.svg" alt="Three ways to organise several agents" width="100%"></p>
<p align="center"><em>Figure 8.1: Three orchestration patterns. More connections means more coordination: cost usually grows from independent to centralised to swarm.</em></p>

| Pattern | How it works | Good for | Watch out for |
|---|---|---|---|
| **Independent** | Agents work alone, then an aggregator merges results | Voting, brainstorming, broad search | No correction mid-way. Duplicated work |
| **Centralised** | One orchestrator assigns tasks and makes decisions | Most business workflows | The orchestrator is a bottleneck and a single point of failure |
| **Decentralised (swarm)** | Agents talk to each other on a shared channel and hand off freely | Open-ended exploration | Highest cost. Can become chaotic or loop |
| **Hybrid** | An orchestrator plus limited peer-to-peer chat | Large, complex projects | Needs clear rules about who decides what |

Cost usually grows: single < centralised < swarm.

**DyLAN** (Dynamic LLM-Agent Network) shows a smarter middle ground. It scores how useful each agent's contributions are, drops agents that contribute little, and **stops early** when a large majority (for example two thirds) agree. You get most of the benefit of a team at a lower cost.

## 3. Communication

### Handoff vs. agent-as-a-tool

<p align="center"><img src="images/fig-08-handoff.svg" alt="Handoff versus agent as a tool" width="100%"></p>
<p align="center"><em>Figure 8.2: With a handoff, control and the conversation move to the specialist. With agent-as-a-tool, the main agent stays in charge and only gets a short result back, which is easier to test and trace.</em></p>

There are two basic ways for agents to work together, and the choice matters a lot:

- **Handoff:** control moves to another agent, who now owns the conversation. "Transferring you to the billing specialist." Good when the specialist must talk to the user directly.
- **Agent as a tool:** the main agent calls another agent like a function and gets a result back. The main agent stays in control. Easier to reason about, test and trace. Usually the better default.

```python
from strands import Agent, tool

research_agent = Agent(system_prompt="You research a topic and return 5 key facts with sources.",
                       tools=[web_search])
writer_agent = Agent(system_prompt="You write clear, short summaries from given facts.")

@tool
def research(topic: str) -> str:
    """Research a topic and return key facts with sources."""
    return str(research_agent(topic))

@tool
def write_summary(facts: str) -> str:
    """Turn a list of facts into a short summary."""
    return str(writer_agent(facts))

orchestrator = Agent(
    system_prompt="Answer research questions. First call research, then write_summary.",
    tools=[research, write_summary],
)
orchestrator("Compare pgvector and Qdrant for a small RAG app.")
```

Each worker has its own context. The orchestrator only sees their short outputs.

### Shared message boards

In **MetaGPT**, agents with software-company roles (product manager, architect, engineer) publish structured documents (requirements, designs) to a shared pool and **subscribe** to the kinds of messages they care about. Structured documents lose less information than free-form chat.

### Agent2Agent (A2A) protocol

MCP (lesson 04) standardises how an agent talks to **tools**. **A2A**, started by Google in 2025 and now a Linux Foundation project, standardises how an agent talks to **another agent**, even one built by a different company on a different framework.

- Each agent publishes an **Agent Card**: a JSON document describing its name, skills, inputs, outputs, endpoint and authentication.
- A client agent discovers the card, sends a **task**, and tracks its status (submitted, working, input-required, completed).
- Results come back as **artifacts** (text, files, structured data). Long tasks can stream updates.

```json
{
  "name": "invoice-checker",
  "description": "Checks supplier invoices against purchase orders.",
  "url": "https://agents.example.com/invoice-checker",
  "skills": [{"id": "check_invoice", "description": "Compare an invoice PDF to its PO and list mismatches."}],
  "defaultInputModes": ["application/pdf", "text/plain"],
  "defaultOutputModes": ["application/json"]
}
```

Use MCP when the other side is a tool you call with clear inputs. Use A2A when the other side is an autonomous agent that may take time, ask questions, or do multi-step work.

## 4. Coordination infrastructure

- **Task ledger:** one shared list of tasks, owners, dependencies, status and blockers. **Magentic-One** (Microsoft, 2024) has its orchestrator keep two ledgers: a **task ledger** (facts and the plan) and a **progress ledger** (what is done, who is next, whether the team is stuck). An ordinary issue tracker works well as a ledger for coding agents.
- **Shared memory:** **G-Memory** stores team experience at three levels: general insights, how past tasks relate to each other, and the detailed interaction logs.
- **Isolation for parallel coding:** give each coding agent its own **git worktree and branch**. They cannot overwrite each other's files. You merge later, with tests as the judge. The cost is merge conflicts.

```bash
git worktree add ../agent-a -b agent-a/fix-auth
git worktree add ../agent-b -b agent-b/add-tests
# run one agent in each folder, then merge the branches with CI as the gate
```

## 5. How multi-agent systems fail

**The curse of coordination.** In **CooperBench**, a benchmark of collaborative coding tasks, two agents working together did *worse* than a single agent doing all the work alone. Coordination costs outweighed the benefits.

**Behavioural failures** borrowed from human group dynamics:

- **Conformity:** agents quickly agree with the first confident answer, even a wrong one.
- **Loss of diversity:** a "team" of copies of the same model with similar prompts brings little new.
- **Goal clashes:** two agents with competing goals resolve conflicts badly, sometimes by overriding each other.
- **Endless discussion:** debate without a rule for when to stop.

**Common failure categories.** A study of many multi-agent traces (the MAST taxonomy, 2025) grouped failures into: **system design** issues (bad role definitions, missing stop conditions), **inter-agent misalignment** (ignoring or withholding information, derailing the task), and **weak verification** (no one checks the result properly, or checks stop too early).

Defences:

- Give every agent a **clear role, inputs, outputs and stopping rule**.
- Pass **structured** messages (lists, JSON, documents), not chatty paragraphs.
- Make one agent (or a test suite) responsible for **verification**.
- Add **diversity on purpose**: different models, or different instructions.
- Cap rounds and total tokens.

## 6. Case study: a swarm that built a C compiler

In early 2026, Anthropic described running many Claude coding agents in parallel over a long period to write a C compiler from scratch that could build real software. What made it work was mostly not clever agent design:

- **A strong test suite** defined "done" and caught regressions. Tests were the coordinator.
- **Agents picked their own tasks** from a shared, git-synced task folder, each in its own worktree.
- **Coordination rules were written down** in files every agent read: how to claim a task, how to merge, what not to touch.
- **Knowledge was saved across sessions** in notes files, so new agents did not repeat old mistakes.
- **Complementary roles** (for example, some agents fixing failing tests, others improving code quality) instead of everyone doing the same thing.

The lesson: in a successful multi-agent system, the **environment** (tests, task ledger, written rules, isolation) does most of the coordination.

## 7. On the cloud: multi-agent services

### AWS

- **Strands Agents** supports **agents as tools** (the example above), **swarm** (agents hand off to each other with shared context), **graph** (explicit workflow between agents) and **A2A**.
- **Amazon Bedrock Agents multi-agent collaboration** lets you set up a **supervisor** agent that delegates to **collaborator** agents, in the console or the API.
- **Bedrock AgentCore Runtime** can host agents that speak **A2A** as well as MCP, so agents built by different teams can call each other.

```python
from strands import Agent
from strands.multiagent import Swarm

researcher = Agent(name="researcher", system_prompt="Find facts. Hand off to writer when done.")
writer = Agent(name="writer", system_prompt="Write the answer. Hand off to reviewer.")
reviewer = Agent(name="reviewer", system_prompt="Check facts and tone. Return the final text.")

swarm = Swarm([researcher, writer, reviewer], max_handoffs=10)
result = swarm("Write a short brief on carbon pricing in the EU.")
```

### Azure

- **Microsoft Agent Framework** has built-in orchestrations: **sequential**, **concurrent**, **handoff**, **group chat** and **Magentic** (inspired by Magentic-One, with a task and progress ledger). They support checkpoints and human approval steps.
- **Foundry Agent Service** lets agents call other agents as tools and supports **A2A**, and Foundry's **workflows** let you chain agents with branching logic, visually or in code.

Whichever cloud you use, the advice from section 1 holds: build and measure a single-agent baseline first.

## Common mistakes

- Starting with five agents because it looks impressive in a diagram.
- Letting agents chat in free text with no structure or stopping rule.
- Nobody owning verification, so a confident wrong answer passes through.
- Two agents writing to the same files or the same customer with no ownership rules.
- Comparing a multi-agent system against a weak single agent, or at a different cost budget.

## Key takeaways

- Every extra agent must earn its cost. Start with one strong agent.
- Choose orchestration (independent, centralised, swarm, hybrid) to fit the task. Agent-as-a-tool is usually the safest default.
- MCP connects agents to tools. A2A connects agents to agents.
- Coordinate through the environment: a task ledger, shared memory, isolation and tests.
- Plan for conformity, error propagation and weak verification.

## Further reading

- Hong et al., [MetaGPT](https://arxiv.org/abs/2308.00352) (2023)
- Fourney et al., [Magentic-One](https://arxiv.org/abs/2411.04468) (2024)
- Liu et al., [Dynamic LLM-Agent Network (DyLAN)](https://arxiv.org/abs/2310.02170) (2023)
- Cemri et al., [Why Do Multi-Agent LLM Systems Fail? (MAST)](https://arxiv.org/abs/2503.13657) (2025)
- Anthropic, [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025)
- [Agent2Agent (A2A) protocol](https://a2a-protocol.org/) · [Strands multi-agent](https://strandsagents.com/) · [Agent Framework orchestrations](https://learn.microsoft.com/agent-framework/)

## Try it

Build a two-version research assistant for "compare three vector databases":

1. **Version A:** one agent with a web search tool.
2. **Version B:** an orchestrator that sends one worker per database (agent as a tool), then merges the answers.
3. Run each version three times. Record quality (your own 1 to 5 score against a checklist of facts you decided in advance), total tokens and wall-clock time.
4. Was version B worth it? Under what conditions would it be?
5. Bonus: rebuild version B with Strands `Swarm` or an Agent Framework concurrent orchestration, and compare token use with your hand-built version.
