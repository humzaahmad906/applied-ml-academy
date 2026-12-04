# 06: Agent Design Patterns and Context Management

Stanford slides: [Lecture 6, Design Patterns and Scaffolds](https://web.stanford.edu/class/cs329z/slides/lecture06.pdf)

## Why this matters

Most successful agent systems are built from a small set of known patterns. Knowing them stops you from inventing a worse version under pressure. Patterns are "half-baked", though: they give you a shape, and you finish it for your problem.

The second half of this lesson is about the **context window**, the agent's working memory. Almost every long-running agent eventually fails because its context fills up with the wrong things. Managing context is one of the most important skills in agent engineering.

## 1. First decision: workflow or agent?

The difference is **who controls the flow** (lesson 01).

| Choose a workflow when | Choose an agent when |
|---|---|
| The steps are known and repeatable | The steps depend on what is discovered |
| You need predictable cost and latency | Flexibility matters more than cost |
| Mistakes are expensive and must be auditable | The task is open-ended, like research or debugging |
| Example: classify a ticket, then draft a reply | Example: find out why this customer was charged twice |

In practice many systems are **workflows with agentic steps inside**: a fixed pipeline where one step is "let an agent investigate".

## 2. Five workflow patterns

<p align="center"><img src="images/fig-06-patterns.svg" alt="The five workflow patterns" width="100%"></p>
<p align="center"><em>Figure 6.1: The five workflow patterns side by side. Yellow boxes are LLM calls; real systems combine several patterns.</em></p>

These come from Anthropic's *Building effective agents* guide and are now standard vocabulary. Each example below uses a simple `llm(prompt) -> str` helper so you can see the shape without framework noise.

### Pattern 1: Prompt chaining

Split a task into fixed steps. Each step's output is the next step's input. Add **gates** (checks) between steps.

```python
outline = llm(f"Write a 5-point outline for a blog post about: {topic}")
if len(outline.splitlines()) < 5:                   # gate: cheap programmatic check
    outline = llm(f"Expand this to exactly 5 points:\n{outline}")
draft = llm(f"Write the post from this outline:\n{outline}")
final = llm(f"Edit for clarity and short sentences:\n{draft}")
```

Slower than one call, but each step is easier, so the result is more accurate.

### Pattern 2: Routing

Classify the input, then send it to a specialised prompt or model. A big use is **cost**: send easy requests to a small cheap model and hard ones to a large model.

```python
route = llm(f"Classify as 'refund', 'tech' or 'other'. Reply with one word.\n\n{ticket}").strip().lower()
handlers = {"refund": refund_agent, "tech": tech_agent}
reply = handlers.get(route, general_agent)(ticket)
```

### Pattern 3: Parallelisation

- **Sectioning:** split into independent subtasks and run them at the same time. Example: one call checks a pull request for security issues, another for style, another for tests.
- **Voting:** run the same task several times and combine. Example: three calls judge whether content is harmful, and you flag it if two agree.

```python
import asyncio

async def review(pr_diff: str) -> dict:
    security, style, tests = await asyncio.gather(
        allm(f"List security issues in this diff:\n{pr_diff}"),
        allm(f"List style issues in this diff:\n{pr_diff}"),
        allm(f"Which changes lack tests?\n{pr_diff}"),
    )
    return {"security": security, "style": style, "tests": tests}
```

### Pattern 4: Orchestrator-workers

A central LLM breaks the task down **at runtime** and hands pieces to workers, then combines the results. Unlike sectioning, the subtasks are not known in advance. Example: "Update all places in the codebase that use the old API." The orchestrator decides which files need work.

### Pattern 5: Evaluator-optimizer

One LLM writes, another critiques, and the writer revises. Loop until the evaluator is satisfied or a limit is hit.

```python
draft = llm(f"Translate to formal Urdu:\n{text}")
for _ in range(3):
    critique = llm(f"Check this translation for accuracy and tone. "
                   f"Reply 'OK' if it is good, otherwise list problems.\n\n"
                   f"Source:\n{text}\n\nTranslation:\n{draft}")
    if critique.strip().upper().startswith("OK"):
        break
    draft = llm(f"Revise the translation to fix these problems:\n{critique}\n\n{draft}")
```

This works only when (a) the feedback is **specific** and (b) the writer can **act** on it. A real signal (a failing test, a compiler error) is much better than an LLM's opinion.

### Combining patterns

Real systems combine these. Stanford's **STORM**, which writes Wikipedia-style articles, runs research from several "perspectives" in parallel (sectioning), uses an orchestrator to build the outline, and revises sections against sources (evaluator-optimizer).

## 3. Agent patterns: reasoning and acting

When the model controls the flow, these patterns shape how it thinks and acts.

- **ReAct:** reason before each action (lesson 01). The default.
- **Reflexion:** after a failed attempt, write a short note on what went wrong, store it, and read it at the start of the next attempt. Gains come mostly from **external feedback** (tests, error messages). Self-critique alone helps much less, and can even talk the model out of a correct answer.
- **CRITIC:** the checker uses tools too: it runs the code, or searches the web to verify a claim, before critiquing.
- **CodeAct:** let the model act by **writing code** instead of JSON tool calls. One code block can loop over 50 files, call three tools, and store intermediate results in variables. Tasks finish in fewer turns, with fewer tokens.

```python
# JSON tool calls: 50 round trips
# {"tool": "read_file", "args": {"path": "a.py"}} ... x50

# CodeAct: one action
results = []
for path in list_files("src/"):
    text = read_file(path)
    if "old_api(" in text:
        results.append(path)
print(results)
```

The trade-off: running model-written code needs a **sandbox** (lesson 15).

- **ReWOO (Reasoning WithOut Observation):** write the whole plan first, with placeholders for results ("#E1 = search(...)"), then run all steps. Fewer tokens, because the model does not re-read the growing history at each step. Weaker when early results should change the plan.
- **LLMCompiler:** plan, find which steps are independent, **run them in parallel**, and replan if needed. Most APIs now support **parallel tool calls**, which is a simple form of this.

## 4. Context management

<p align="center"><img src="images/fig-06-context.svg" alt="Context management keeps the window focused" width="100%"></p>
<p align="center"><em>Figure 6.2: What the context window holds after 30 tool calls, with no management and with three common techniques. Old tool outputs are usually the biggest and least useful part.</em></p>

The context window is the agent's **working memory**. It is small (relative to a long task), expensive, and quality drops as it fills (lesson 02). Two principles:

1. **Focus:** at each step, include only what that step needs.
2. **Continuity:** never lose the goal, the constraints, and the progress so far.

There is a tension: focus pushes you to drop things, continuity pushes you to keep them. The five techniques below manage that tension. Most real agents combine several.

### Technique 1: Event log

Store every event (user message, model action, tool result) **outside** the context in an append-only log. Build each prompt from the log, choosing what to include. You never lose information; you only choose what to show. OpenHands works this way.

### Technique 2: Memory offloading

Let the agent write important facts to a file or memory store, then drop them from the context. "Write your plan and progress to `NOTES.md`." When it needs them, it reads the file. MemGPT (lesson 07) formalised this. Coding agents commonly keep a to-do list file.

### Technique 3: Compaction (summarisation)

When the context nears its limit, replace old turns with a summary.

```python
def compact(messages, llm, keep_last=10, max_tokens=60_000):
    if count_tokens(messages) < max_tokens:
        return messages
    system, old, recent = messages[0], messages[1:-keep_last], messages[-keep_last:]
    summary = llm(
        "Summarise this agent history for the agent itself. Keep: the goal, decisions made, "
        "exact file paths, IDs, error messages, and what is still left to do. "
        "Drop: raw tool output that is no longer needed.\n\n" + render(old))
    return [system, {"role": "user", "content": f"[Summary of earlier work]\n{summary}"}] + recent
```

The danger is losing a detail that matters later. The prompt above explicitly asks to keep exact paths, IDs and errors, which are what usually gets lost. Note that compaction changes the prefix, so it breaks prompt caching once (lesson 02). Compact rarely, not every turn.

### Technique 4: Observation masking

Old tool **outputs** are usually the biggest and least useful part of the history. Keep the agent's **actions** (so it remembers what it did) and replace old outputs with a short placeholder.

```python
def mask_old_observations(messages, keep_last=5):
    tool_idxs = [i for i, m in enumerate(messages) if m["role"] == "tool"]
    for i in tool_idxs[:-keep_last]:
        messages[i] = {**messages[i], "content": "[old tool output removed to save space]"}
    return messages
```

Research on coding agents found this simple trick works about as well as LLM summarisation, at a fraction of the cost.

### Technique 5: Context isolation

Give a subtask to a **sub-agent** with its own fresh context. "Search the codebase for every use of `old_api` and return a list." The sub-agent may read 100 files, but the main agent only receives the short answer. The cost: the sub-agent does not know everything the main agent knows, so instructions must be complete.

A related idea is **progressive disclosure** for skills and tools: list only the names and one-line descriptions at first, and load the full instructions only when the agent decides to use one. This is how "skill" files in modern agents work.

| Technique | Saves context by | Risk |
|---|---|---|
| Event log | Choosing what to show from full history | Complexity |
| Memory offloading | Moving facts to files | Agent forgets to read them |
| Compaction | Summarising old turns | Loses key details |
| Observation masking | Dropping old tool outputs | Needs to re-run a tool |
| Isolation | Sub-agents with own context | Sub-agent lacks context |

## 5. Case study: Pi, a minimal harness

Pi's philosophy is "adapt Pi to your workflow, not the other way round". It is worth studying because it shows how much you can leave out.

- **Four tools:** `read`, `write`, `edit`, `bash`. Everything else, such as search or git, goes through bash.
- **ReAct loop** with JSON tool calls.
- **History as a tree.** You can go back to any earlier point and branch, trying a different approach without losing the first one.
- **Context:** an event log, skill files loaded only when needed, and compaction when full.
- **Left out on purpose:** sub-agents, permission prompts, plan mode, to-do lists. Users add them as extensions if they want them.
- **Safety:** it runs with your user's permissions and does not ask before acting. That is maximum power and no guardrails. You must add your own (run it in a container, lesson 15).

The lesson: a small, well-understood core plus the right extensions often beats a large framework you do not understand.

## 6. On the cloud: patterns as building blocks

Both clouds ship these patterns ready-made.

- **Microsoft Agent Framework workflows** provide **sequential**, **concurrent** (fan-out/fan-in), **handoff** and **group chat** orchestrations, plus a graph API for your own patterns. Workflows can **checkpoint** state and pause for **human approval**. Foundry also has a visual workflow designer.
- **Strands Agents** supports **agents as tools** (orchestrator-workers), **swarm** (agents hand off to each other), **graph** (explicit workflow) and **workflow** patterns. Its **conversation managers** handle context for you: a sliding window that drops the oldest turns, or a summarising manager that compacts them.

```python
from strands import Agent
from strands.agent.conversation_manager import SlidingWindowConversationManager

agent = Agent(
    tools=[search_docs],
    conversation_manager=SlidingWindowConversationManager(window_size=20),  # keep last 20 messages
)
```

Whether you use these or write your own, the questions are the same: who controls the flow, what each step needs in context, and what gets dropped.

## Common mistakes

- Using an agent where a three-step chain would do.
- Evaluator-optimizer loops with vague feedback ("make it better"), which change the output without improving it.
- Keeping every tool output forever, then wondering why the agent forgot the goal.
- Summaries that drop the exact error message or file path the agent needs ten steps later.
- Sub-agents given one-line instructions and none of the context they need.

## Key takeaways

- Choose workflow or agent by how predictable the task is. Mix them freely.
- The five workflow patterns are chaining, routing, parallelisation, orchestrator-workers and evaluator-optimizer.
- Agent patterns: think before acting, act in code when it saves turns, plan ahead or in parallel, verify with real feedback.
- Manage context actively with event logs, offloading, compaction, observation masking and isolation.
- Agent Framework and Strands provide these patterns as building blocks.

## Further reading

- Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents) (2024)
- Wang et al., [Executable Code Actions Elicit Better LLM Agents (CodeAct)](https://arxiv.org/abs/2402.01030) (2024)
- Xu et al., [ReWOO](https://arxiv.org/abs/2305.18323) (2023) · Kim et al., [LLMCompiler](https://arxiv.org/abs/2312.04511) (2023)
- Gou et al., [CRITIC](https://arxiv.org/abs/2305.11738) (2023)
- Shao et al., [STORM](https://arxiv.org/abs/2402.14207) (2024)
- [Microsoft Agent Framework workflows](https://learn.microsoft.com/agent-framework/) · [Strands multi-agent patterns](https://strandsagents.com/)

## Try it

1. Take a task you do weekly (for example "summarise this week's merged PRs and post the summary to chat"). Draw it twice: once as a workflow using the patterns above, once as an agent.
2. For each design, write down what goes into the context window at step 5. Which design is cheaper? Which handles a surprise (an empty week, a huge PR) better?
3. Take any agent you have (or the one from lesson 01) and add `mask_old_observations`. Give it a task that needs 15+ tool calls. Compare total tokens and success with and without masking.
4. Write a compaction prompt for your agent and test it: compact a long history, then ask the agent a question that needs a detail from the compacted part. Did the detail survive?
