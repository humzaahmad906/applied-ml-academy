# 05: Frameworks, Harnesses and Orchestration

Stanford slides: [Lecture 5, Frameworks](https://web.stanford.edu/class/cs329z/slides/lecture05.pdf) · Code: [cs329z/lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) (MIT)

## Why this matters

You saw in lesson 01 that an agent loop is about 30 lines of Python. So why do frameworks exist? Because real systems need more than the loop: typed inputs and outputs, branching logic, retries when an API fails, saving progress so a crash does not lose an hour of work, logs you can search, and a way to improve prompts with data. Frameworks package these.

But every framework also **hides** something. When an agent misbehaves, you need to know what the framework sent to the model and why. This lesson teaches three frameworks that sit at different levels, what an **agent harness** is, and how the two big clouds package the same ideas.

## 1. The agency spectrum

<p align="center"><img src="images/fig-05-spectrum.svg" alt="From a single model call to a full agent" width="100%"></p>
<p align="center"><em>Figure 5.1: The agency spectrum. Moving right gives the model more control over the flow: more flexible, less predictable, and usually more expensive.</em></p>

Before picking a framework, decide how much control the model gets.

```text
Model call ──────► Workflow (compound AI system) ──────► Agent
one prompt         your code controls the flow           the model controls the flow
                   the model fills in steps              your code supplies tools and limits
```

- **Single model call:** one prompt, one answer. "Summarise this email."
- **Workflow:** your program decides the steps. "Extract the event from the email, check the calendar, then draft a reply."
- **Agent:** the model decides. "Sort out my calendar for next week."

The three frameworks below fit naturally at different points: **DSPy** for well-defined LLM programs you want to optimise, **LangGraph** for explicit workflows and controlled agents, and **Temporal** for making any long-running process survive failures.

## 2. DSPy: programs, not prompts

DSPy (from Stanford) asks you to stop writing prompt strings by hand. You describe *what* each step must do, and DSPy writes, parses and later optimises the prompts.

It has three parts.

**Signatures** are typed contracts:

```python
import dspy

dspy.configure(lm=dspy.LM("openai/gpt-4o-mini", temperature=0))

class ExtractEvent(dspy.Signature):
    """Pull the calendar event out of an email."""
    email: str = dspy.InputField()
    event_name: str = dspy.OutputField()
    date: str = dspy.OutputField(desc="YYYY-MM-DD")
    start_time: str = dspy.OutputField(desc="HH:MM, 24-hour")
    duration_minutes: int = dspy.OutputField()
```

**Modules** decide *how* to fulfil the signature:

```python
extract = dspy.Predict(ExtractEvent)           # one direct call
extract_cot = dspy.ChainOfThought(ExtractEvent) # reason first, then answer

result = extract_cot(email="Team sync moved to Tue 9 Dec, 3pm, half an hour.")
print(result.date, result.start_time, result.duration_minutes)
print(result.reasoning)                          # ChainOfThought adds this field
```

Other modules include `dspy.ReAct` (an agent with tools), `dspy.BestOfN` (sample several and keep the best by a metric) and `dspy.Refine`. Because the contract is separate from the strategy, you can swap `Predict` for `ChainOfThought`, or one model for another, without rewriting prompts.

A DSPy agent with tools:

```python
def add_event(name: str, date: str, start: str, minutes: int) -> str:
    """Add an event to the calendar."""
    return f"Added {name} on {date} at {start} for {minutes} min"

agent = dspy.ReAct("request -> confirmation", tools=[add_event], max_iters=5)
print(agent(request="Put lunch with Ali on 2026-12-10 at 13:00 for an hour").confirmation)
```

**Optimizers** improve the program from examples and a metric. This is DSPy's real strength, and lesson 09 covers it in depth.

## 3. LangGraph: workflows as explicit graphs

LangGraph (from the LangChain team) models your system as a **graph**:

- **State:** a typed dictionary shared by all nodes.
- **Nodes:** ordinary functions that read the state and return updates.
- **Edges:** which node runs next. **Conditional edges** choose the next node from the state.

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class TicketState(TypedDict):
    text: str
    category: str
    reply: str

def classify(state: TicketState) -> dict:
    t = state["text"].lower()
    return {"category": "billing" if "charge" in t or "refund" in t else "general"}

def billing_reply(state: TicketState) -> dict:
    return {"reply": "Billing team: we are checking your charge now."}

def general_reply(state: TicketState) -> dict:
    return {"reply": "Thanks, a support agent will reply soon."}

graph = StateGraph(TicketState)
graph.add_node("classify", classify)
graph.add_node("billing", billing_reply)
graph.add_node("general", general_reply)
graph.add_edge(START, "classify")
graph.add_conditional_edges("classify", lambda s: s["category"],
                            {"billing": "billing", "general": "general"})
graph.add_edge("billing", END)
graph.add_edge("general", END)

app = graph.compile()
print(app.invoke({"text": "I was charged twice!"})["reply"])
```

In a real system, `classify` would call an LLM. The point is that **the control flow is visible and testable**: you can unit-test each node and draw the graph. LangGraph also provides:

- **Prebuilt agents** (`create_agent` / `create_react_agent`, depending on version) for the standard "LLM plus tools" loop.
- **Checkpointers** that save state after every node, so you can pause for human approval and resume later.
- **Streaming** of intermediate steps to a UI.

Use LangGraph when you want explicit control: "If the ticket is about billing and over $500, route to a human."

## 4. Agent harnesses: everything around the model

A **harness** (also called a scaffold) is all the code around the model in an agent: the system prompt, the tool set and how tool calls are parsed, how history is stored, how the context is trimmed, how commands are executed, and when to stop.

The harness matters as much as the model. The same model can score very differently on the same benchmark in different harnesses, and researchers have started optimising harnesses automatically (for example, the **Meta-Harness** work uses an agent to propose and test harness changes).

Compare four open-source harnesses:

| Harness | Tools | History | Execution | Notable idea |
|---|---|---|---|---|
| **mini-SWE-agent** | Bash only | A flat list of messages | Each command in a fresh subprocess | About 100 lines. Strong models need little scaffolding |
| **OpenHands** | Bash, editor, browser and more | An **event log** that prompts are built from | A persistent sandboxed terminal | A "stuck detector" catches repeated actions |
| **Pi** | read, write, edit, bash | A **tree**, so you can branch from any point | Your own shell | Minimal core, everything else is an extension |
| **OpenClaw** | Skills and MCP servers | Markdown memory files | Always-on, wakes on messages or a schedule | A personal agent, not a coding tool |

When you read or build a harness, ask five questions:

1. **Action space:** what can the agent do? (JSON tools? Bash? Code?)
2. **Observation:** what does it see after acting, and how is long output trimmed?
3. **Memory:** what persists across steps and sessions?
4. **Context policy:** what is dropped or summarised when the window fills?
5. **Stopping:** when does it stop, and what happens at a limit?

Lab 1 (lesson 18) has you build a harness from scratch and answer these yourself.

## 5. Orchestration: surviving failure with Temporal

<p align="center"><img src="images/fig-05-temporal.svg" alt="Durable execution resumes after a crash" width="100%"></p>
<p align="center"><em>Figure 5.2: Durable execution: each finished activity is recorded. When a worker crashes, a new one replays the history and continues from the next activity instead of starting over.</em></p>

Long-running agents hit flaky APIs, rate limits, timeouts and crashed machines. If an agent is 40 minutes into a task and the process dies, you do not want to start over.

**Temporal** is a **durable execution** engine. You write normal-looking code, and Temporal records every step's result on its server so the code can resume exactly where it stopped.

- **Activities:** single units of work that might fail: an LLM call, an HTTP request, a database write. Temporal retries them based on a policy.
- **Workflows:** the code that calls activities in order. Workflow code must be **deterministic** (no random numbers, no direct network calls, no reading the clock directly). All side effects go in activities. This is what lets Temporal replay the workflow after a crash.
- **Workers:** your processes that run workflows and activities. They pull tasks from a queue on the Temporal server.

```python
from datetime import timedelta
from temporalio import activity, workflow
from temporalio.common import RetryPolicy

@activity.defn
async def call_llm(prompt: str) -> str:
    return await my_llm_client.complete(prompt)        # may fail: rate limit, timeout

@activity.defn
async def send_email(to: str, body: str) -> None:
    await my_email_client.send(to, body)

@workflow.defn
class FollowUpWorkflow:
    @workflow.run
    async def run(self, customer: str) -> str:
        retry = RetryPolicy(maximum_attempts=5, initial_interval=timedelta(seconds=2))
        draft = await workflow.execute_activity(
            call_llm, f"Draft a polite follow-up to {customer}",
            start_to_close_timeout=timedelta(seconds=60), retry_policy=retry)
        await workflow.sleep(timedelta(days=3))       # durable timer: survives restarts
        await workflow.execute_activity(
            send_email, args=[customer, draft],
            start_to_close_timeout=timedelta(seconds=30), retry_policy=retry)
        return "sent"
```

The `workflow.sleep(timedelta(days=3))` line shows the power: a three-day wait that survives deploys, crashes and restarts, with no cron job and no database table of "things to do later".

### Observability: see what happened

Whatever framework you use, **trace every step**: each model call (prompt, response, tokens, latency, cost), each tool call (arguments, result, errors) and each state change. Tools include LangSmith, Langfuse, MLflow Tracing and Arize Phoenix. Most now speak **OpenTelemetry**, an open standard for traces, so you can send traces to whatever backend your company already uses. Both big clouds collect agent traces with OpenTelemetry too (section 6).

## 6. On the cloud: managed agent runtimes

Both Azure and AWS offer the same three layers: an **open-source SDK** to write the agent, a **managed runtime** to host it, and built-in **observability**.

### Azure: Microsoft Agent Framework and Foundry Agent Service

- **Microsoft Agent Framework** is Microsoft's open-source SDK for Python and .NET. It brings together ideas from Semantic Kernel and AutoGen: agents, tools, multi-agent **workflows** (graph-based, with checkpointing and human-in-the-loop), and MCP support.
- **Foundry Agent Service** hosts agents in three ways:
  - **Ephemeral agents:** defined in your code and run in your process, using Foundry models (the Agent Framework example in lesson 04).
  - **Prompt agents:** saved, versioned agent definitions (model, instructions, tools) stored in your Foundry project and called through the Responses API.
  - **Hosted agents:** your own Agent Framework (or other) code, packaged and run by Foundry and exposed through the same API.
- **Tracing:** connect Application Insights to the project to see every run, tool call and token count.

```python
# Call a saved Foundry prompt agent, multi-turn
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient

project = AIProjectClient(endpoint=FOUNDRY_PROJECT_ENDPOINT, credential=DefaultAzureCredential())
openai = project.get_openai_client(agent_name="support-agent")
conversation = openai.conversations.create()
r1 = openai.responses.create(conversation=conversation.id, input="Where is order 1042?")
r2 = openai.responses.create(conversation=conversation.id, input="Can you change the address?")
print(r2.output_text)
```

### AWS: Strands Agents and Amazon Bedrock AgentCore

- **Strands Agents** is AWS's open-source SDK (lesson 04). It is "model-driven": you give a model, a system prompt and tools, and the model runs the loop.
- **Bedrock AgentCore** is a set of managed services for running agents built with *any* framework (Strands, LangGraph, CrewAI, your own):
  - **Runtime:** serverless hosting with an isolated session per user and long-running sessions.
  - **Memory:** short-term and long-term memory (lesson 07).
  - **Gateway:** turn APIs and Lambda functions into MCP tools (lesson 04).
  - **Identity:** handle sign-in to AWS and third-party services on the user's behalf.
  - **Code Interpreter** and **Browser:** sandboxed code execution and a cloud web browser as tools.
  - **Observability:** OpenTelemetry traces in CloudWatch.

The smallest AgentCore Runtime app (`pip install bedrock-agentcore strands-agents`):

```python
from bedrock_agentcore import BedrockAgentCoreApp
from strands import Agent

app = BedrockAgentCoreApp()
agent = Agent(system_prompt="You are a helpful support agent.")

@app.entrypoint
def invoke(payload: dict) -> dict:
    result = agent(payload.get("prompt", ""))
    return {"result": str(result)}

if __name__ == "__main__":
    app.run()          # serves POST /invocations and GET /ping on port 8080
```

You can run that file locally and test it with `curl`, then deploy it with the AgentCore CLI. Lab 21 walks through it end to end, and lab 20 does the same on Foundry.

### Which to choose?

| If you... | Lean toward |
|---|---|
| Want the clearest view of what is sent to the model | Your own loop (lesson 01), or DSPy |
| Need branching, approvals and resumable state | LangGraph or Agent Framework workflows |
| Run processes that last hours or days | Temporal, or a managed runtime with long sessions |
| Are on Azure, with Microsoft 365 and Entra ID | Agent Framework + Foundry Agent Service |
| Are on AWS, with IAM and Lambda | Strands + Bedrock AgentCore |
| Must stay portable across clouds | An open SDK + MCP tools + OpenTelemetry tracing |

## 7. Best practices

- **Start simple.** One model call, then a workflow, then an agent. Add a framework when you feel a specific pain it removes.
- **Make failures visible and recoverable:** timeouts on every call, retry limits, cost budgets, and traces you can read.
- **Build your own evals early.** A public coding benchmark is not your task. Twenty real examples from your users beat any leaderboard.
- **Know what is under the abstraction.** Turn on debug logging and read the actual prompts your framework sends at least once.
- **Keep tools portable.** Expose tools through MCP so you can change frameworks or clouds without rewriting them.

## Key takeaways

- Frameworks sit at different points on the model → workflow → agent spectrum.
- DSPy separates the contract (signature) from the strategy (module) and can optimise prompts.
- LangGraph makes control flow explicit with state, nodes and edges.
- The harness changes results as much as the model can. Know its action space, observations, memory, context policy and stopping rule.
- Temporal gives durable execution. Foundry Agent Service and Bedrock AgentCore give managed runtimes, memory, tools and tracing.

## Further reading

- Khattab et al., [DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines](https://arxiv.org/abs/2310.03714) (2023)
- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [Temporal: what is durable execution?](https://docs.temporal.io/evaluate/understanding-temporal)
- [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) · [OpenHands](https://github.com/All-Hands-AI/OpenHands)
- [Microsoft Agent Framework](https://learn.microsoft.com/agent-framework/) · [Microsoft Foundry Agent Service](https://learn.microsoft.com/azure/foundry/agents/)
- [Strands Agents](https://strandsagents.com/) · [Amazon Bedrock AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/what-is-bedrock-agentcore.html)

## Try it

1. Clone [cs329z/lecture5-frameworks](https://github.com/cs329z/lecture5-frameworks) and run `./setup.sh`. Work through the notebook: the event extractor in DSPy, the same flow as a LangGraph graph, and the Temporal workflow with a flaky activity. The whole notebook costs about one cent.
2. In the Temporal part, kill the worker in the middle of a workflow and restart it. Confirm the workflow resumes without repeating finished activities.
3. Turn on debug logging in DSPy or LangGraph and copy one full prompt the framework sent. What did it add that you did not write?
4. Write a short note: which framework would you pick for a support-ticket triage bot, and why? Which would you pick for an agent that follows up with customers over two weeks?
