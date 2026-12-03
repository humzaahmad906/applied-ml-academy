# 05: Frameworks, Harnesses and Orchestration

Stanford slides: [Lecture 5, Frameworks](https://web.stanford.edu/class/cs329z/slides/lecture05.pdf) · Code: [cs329z/lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) (MIT)

## Why this matters

You can write an agent loop in 30 lines. But real systems need typed contracts, branching, retries, logs and the ability to survive a crash. Frameworks give you these. You should know what each one hides, so you can debug it.

## The agency spectrum

- **Model:** one call.
- **Workflow (compound AI system):** your program controls the flow, and calls the model at fixed points.
- **Agent:** the model controls the flow.

Frameworks exist at each level.

## DSPy: programs, not prompts

DSPy splits an LLM program into three parts:

- **Signatures:** the contract. `"email -> event_name, date, start_time"`.
- **Modules:** how to fulfil it. `dspy.Predict`, `dspy.ChainOfThought`, `dspy.ReAct` (an agent with tools), `dspy.BestOfN`.
- **Optimizers:** improve prompts or weights from data and a metric (lesson 09).

```python
import dspy

class ExtractEvent(dspy.Signature):
    """Pull the calendar event out of an email."""
    email: str = dspy.InputField()
    event_name: str = dspy.OutputField()
    date: str = dspy.OutputField(desc="YYYY-MM-DD")
    start_time: str = dspy.OutputField(desc="HH:MM, 24h")

extract = dspy.ChainOfThought(ExtractEvent)
```

You never hand-write the prompt. That makes it easy to swap models and to optimize.

## LangGraph: workflows as graphs

- **State:** a shared object (often the message history) that nodes read and update.
- **Nodes:** plain functions.
- **Edges:** control flow. **Conditional edges** branch on the state.
- A graph has START and END. `create_agent` builds the standard "LLM plus tools" loop for you.

LangGraph is good when you want explicit control: "classify, then if urgent go to node A, else node B".

## Agent harnesses

A **harness** is everything around the model: the tools, how history is stored, how context is trimmed, how commands run. Open-source examples show very different choices:

| Harness | Key choices |
|---|---|
| mini-SWE-agent | Bash only, a flat message list, each command in a fresh subprocess |
| OpenHands | Event log storage, a persistent terminal, a "stuck detector" for repeated actions |
| Pi | Four tools (read, write, edit, bash), a tiny prompt, history as a tree you can branch |
| OpenClaw | Always-on, wakes on a schedule, identity and memory in Markdown files |

The same model can score very differently in different harnesses. Some call this the **harness tax**. Research like Meta-Harness even uses an agent to improve the harness automatically.

## Orchestration: surviving failure

Long-running agents crash, time out and hit flaky APIs. **Temporal** is a durable execution engine:

- **Activities:** single units of work that may fail (an LLM call, an API call).
- **Workflows:** chains of activities. Their progress is saved by the server.
- **Workers:** processes that pull tasks from a queue and run them.

If a worker dies, the workflow resumes where it stopped. Retries, timeouts and timers ("wait 3 days, then follow up") are handled by the server.

For **observability**, trace every model call, tool call and state change. MLflow, LangSmith and Langfuse all do this.

## Best practices

- **Keep it simple.** Start with a workflow. Add agency and tools only when you can justify them.
- **Make failures visible and recoverable.** Traces, timeouts, retry limits, cost budgets.
- **Run your own evals.** Public coding benchmarks are not your task. Build a small set of real and edge-case tasks.
- **Know what is under the abstraction.** Frameworks hide details, and failures are harder to find through layers.

## Key takeaways

- DSPy: typed signatures, swappable modules, optimizers.
- LangGraph: explicit state, nodes and edges.
- The harness changes results as much as the model can.
- Use durable execution and tracing for anything long-running.

## Try it

Clone [cs329z/lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) and run `./setup.sh`. Work through the notebook: build the event extractor in DSPy, the same flow as a LangGraph graph, and the Temporal workflow with a flaky activity. The whole notebook costs about one cent. Then write a short note: which framework would you pick for a support-ticket triage bot, and why?
