# 08: Multi-Agent Systems

Stanford slides: [Lecture 8, Multi-Agent Systems](https://web.stanford.edu/class/cs329z/slides/lecture08.pdf)

## Why this matters

Splitting work across several agents sounds powerful, and sometimes it is. But it adds cost, handoff losses and new ways to fail. Often a single good agent wins. This lesson helps you decide.

## Single agent or many?

A multi-agent system (MAS) is a group of agents working on a shared task. You must design **orchestration** (who decides), **communication** (who talks to whom, how) and **coordination** (who owns which task, shared memory, conflicts).

**Benefits:** parallel work, specialists, smaller focused contexts, broader exploration.

**Costs:** coordination overhead, information lost at handoffs, conflicting actions, errors spreading, more engineering.

Research shows single agents often match or beat MAS. The rule:

- Use **one agent** when steps depend tightly on each other.
- Try **many agents** only when subtasks really are separable *and* you have measured a bottleneck.
- Always start with a strong single-agent baseline.

## Orchestration patterns

| Pattern | How it works | Good for | Watch out for |
|---|---|---|---|
| Independent | Agents work alone, an aggregator merges | Voting, broad search | No mid-course correction |
| Centralized | One orchestrator assigns and decides | Most business tasks | Orchestrator is a bottleneck |
| Decentralized (swarm) | Agents talk all-to-all on a shared channel | Large exploration | Highest cost, chaos |
| Hybrid | Orchestrator plus peer chat | Complex projects | Needs clear rules |

Cost order: single < orchestrated < swarm. DyLAN shows a smart middle ground: score each agent's usefulness, drop weak ones, and stop early when two thirds agree.

## Communication

- **Handoff:** control moves to a specialist, who now owns the conversation.
- **Agent as a tool:** the caller keeps control and gets a bounded result back. Usually easier to reason about.
- **Message boards:** agents post to a shared space (MetaGPT, OpenAI Swarm).
- **A2A (Agent2Agent) protocol:** a standard like MCP, but between agents. Each agent publishes an **Agent Card** describing its skills, inputs and outputs. Agents discover each other, send tasks, track progress and exchange artifacts.

## Coordination infrastructure

- **Task ledger:** one shared list of plans, owners, dependencies and blockers. Magentic-One's orchestrator keeps one. An issue tracker works well too.
- **Shared memory:** G-Memory keeps three graphs: general lessons, how tasks relate, and exact interaction logs.
- **Worktree isolation:** for coding, give each agent its own git worktree and branch, then merge with tests. The price is merge work later.

## How MAS fail

- **Curse of coordination:** in CooperBench, one agent doing collaborative coding tasks alone beat two agents working together.
- **Behavioral failures:** agents copy each other's idea (conformity), resolve goal clashes by force, lose diversity, or argue.
- **Common categories:** bad system design, poor communication between agents, weak verification, broken expectations or commitments.

## Case study: a swarm that wrote a C compiler

A 2026 experiment ran many coding agents in a loop to build a C compiler. What made it work:

- A strong test suite guided everything.
- Agents picked their own tasks from a git-synced folder, each in its own worktree.
- Coordination rules were written down, and knowledge was saved across sessions.
- Agents had complementary goals rather than all doing the same thing.

## Key takeaways

- Every extra agent must earn its cost. Start with one.
- Pick orchestration, communication and coordination to fit the task.
- Use a task ledger, shared memory and isolation.
- Plan for error spread, conformity and goal clashes.

## Try it

Build a two-version research assistant for "compare three vector databases". Version A: one agent with a search tool. Version B: an orchestrator that sends one worker per database, then merges. Run each three times. Compare quality (your own 1 to 5 score), tokens used and time. Was B worth it?
