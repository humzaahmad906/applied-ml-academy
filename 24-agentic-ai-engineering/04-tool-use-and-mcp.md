# 04: Tool Use, Function Calling and MCP

Stanford slides: [Lecture 4, Tool Use](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf)

## Why this matters

Tools turn a chatbot into an agent. Without tools a model can only produce text. With tools it can look things up, calculate exactly, and change things in the world: create a ticket, query a database, send an email. Most agent bugs in production are tool bugs: the wrong tool, wrong arguments, or a tool that returns something the model cannot use. This lesson is about designing tools that models use well.

## 1. What a tool is

A **tool** is a function the model can *ask* you to run. The model never runs code itself. It writes a request ("call `get_order` with `order_id = 1042`"), your code runs the function, and you send the result back.

Tools fill three gaps:

| Gap | Example | Tool |
|---|---|---|
| Things the model cannot compute reliably | 4,817 × 3,092, date arithmetic, exact string matching | Calculator, Python interpreter |
| Things it never saw | Your customer list, today's prices, last night's logs | Database query, search, API |
| Things it cannot reach | Sending an email, creating a calendar event | Email API, calendar API |

## 2. How models learned to use tools

It helps to know where tool use came from, because the ideas still shape how tools are designed.

- **Toolformer (2023):** the model was shown text and inserted candidate API calls, like `[Calculator(400/1400)]`. Each call was run. A call was **kept only if its result made the following text easier to predict**. The model was then fine-tuned on the kept examples. In effect, the model taught itself when tools help. A 6.7B model with tools beat much larger models on maths and fact lookups.
- **ToolkenGPT:** each tool became a special token in the vocabulary. When the model generated that token, it switched into "fill in arguments" mode.
- **ToolLLM and Gorilla:** fine-tuned models on thousands of real APIs. Gorilla added a **retriever** that fetches the right API documentation at call time, and trained the model to ignore irrelevant docs, which cut hallucinated API calls.

Today you rarely train for tools. Frontier models support **function calling** natively: you describe tools with JSON schemas, and the model returns structured calls.

## 3. Three generations of tool interfaces

```text
REST API (for people)   ─►  Function calling (for one model)  ─►  MCP (for an ecosystem)
read docs, write HTTP       JSON schema per tool, per app          write once, any client discovers it
```

### Generation 1: REST APIs

APIs were designed for human developers who read documentation. A model can call them by writing HTTP requests, but it has to understand authentication, pagination and error formats, and it makes mistakes.

### Generation 2: Function calling

<p align="center"><img src="images/fig-04-roundtrip.svg" alt="A function call round trip" width="100%"></p>
<p align="center"><em>Figure 4.1: The model never runs code. It asks for a tool by name with arguments; your harness checks the request, runs the function, and sends the result back.</em></p>

You give the model a list of **tool schemas**. The model returns a function name and JSON arguments. Your harness validates and runs it.

```json
{
  "name": "find_free_slots",
  "description": "List free time slots on one date. Call this before add_event to avoid double-booking.",
  "parameters": {
    "type": "object",
    "properties": {
      "date": {"type": "string", "description": "Date in YYYY-MM-DD format"},
      "duration_minutes": {"type": "integer", "minimum": 5, "maximum": 480}
    },
    "required": ["date", "duration_minutes"],
    "additionalProperties": false
  }
}
```

The weakness: every app writes its own schemas for every tool. If ten apps need GitHub, GitHub's tools get written ten times.

### Generation 3: MCP (Model Context Protocol)

<p align="center"><img src="images/fig-04-mcp.svg" alt="MCP connects many clients to many servers" width="100%"></p>
<p align="center"><em>Figure 4.2: Without MCP every app writes its own wrapper for every tool. With MCP a tool is written once as a server, and any MCP client can discover and call it.</em></p>

**MCP** is an open protocol (introduced by Anthropic in late 2024 and now supported by OpenAI, Microsoft, Google, AWS and most agent frameworks). It splits the world into:

- **MCP servers:** expose capabilities. A GitHub server, a Postgres server, your company's internal server.
- **MCP clients:** apps and agents that connect to servers. A chat app, an IDE, your own agent.

A server can offer three kinds of things:

- **Tools:** functions the model can call.
- **Resources:** data the app can read (files, records).
- **Prompts:** reusable prompt templates.

The client asks `tools/list` to **discover** tools at runtime, and `tools/call` to run one. Messages use JSON-RPC over standard input/output (for local servers) or HTTP (for remote servers). Write a server once, and every MCP client can use it.

Here is a complete MCP server using the official Python SDK (`pip install mcp`):

```python
# notes_server.py
import json
from pathlib import Path
from mcp.server.fastmcp import FastMCP

NOTES = Path("notes.json")
mcp = FastMCP("notes")

def _load() -> list[dict]:
    return json.loads(NOTES.read_text()) if NOTES.exists() else []

@mcp.tool()
def list_notes(tag: str | None = None) -> list[dict]:
    """List saved notes. Optionally filter by tag (for example 'work')."""
    notes = _load()
    return [n for n in notes if tag is None or tag in n.get("tags", [])]

@mcp.tool()
def add_note(text: str, tags: list[str] | None = None) -> str:
    """Save a short note. Use tags to group related notes."""
    notes = _load()
    notes.append({"id": len(notes) + 1, "text": text, "tags": tags or []})
    NOTES.write_text(json.dumps(notes, indent=2))
    return f"Saved note {len(notes)}"

if __name__ == "__main__":
    mcp.run()          # stdio transport by default
```

The SDK builds each tool's JSON schema from the type hints and docstring. Connect it to any MCP client (Claude Desktop, VS Code, Cursor, or your own agent) by pointing the client at `python notes_server.py`.

## 4. Designing tools that models use well

Anthropic's guide on writing tools for agents and years of practice agree on these rules:

1. **Write the description for the model, not for a human developer.** Say *when* to use the tool and *how* it relates to other tools: "Call this before `add_event`." Mention the format of tricky arguments.
2. **Fewer, higher-level tools beat many low-level ones.** Instead of `list_users`, `list_events`, `create_event`, offer `schedule_meeting(attendees, duration, earliest_date)` that does the lookups inside. Every extra schema costs context and adds a chance to pick wrong.
3. **Use clear, distinct names.** `search_emails` and `search_docs`, not `search` and `find`.
4. **Constrain arguments with the schema:** enums for fixed choices, `minimum`/`maximum`, `required`, `additionalProperties: false`.
5. **Return only what the model needs.** Return a short summary and IDs, not a 50 KB JSON blob. Offer a `detail` flag or a follow-up tool if the full record is sometimes needed.
6. **Return errors as helpful text.** `"date must be YYYY-MM-DD, got '7/4'"` lets the model fix its call. A Python traceback, or worse a crash, does not.
7. **Make tools safe to retry (idempotent)** where you can. Models do retry. A `create_invoice` that creates a second invoice on retry is a real bug. Accept a client-supplied ID to deduplicate.
8. **Separate read tools from write tools,** so you can require approval only for writes (lesson 15).

```python
from datetime import date

def find_free_slots(date_str: str, duration_minutes: int) -> str:
    try:
        day = date.fromisoformat(date_str)
    except ValueError:
        return f"Error: date must be YYYY-MM-DD, got {date_str!r}. Please retry."
    if not 5 <= duration_minutes <= 480:
        return "Error: duration_minutes must be between 5 and 480."
    slots = calendar.free_slots(day, duration_minutes)      # your real logic
    if not slots:
        return f"No free {duration_minutes}-minute slots on {day}. Try another date."
    return "Free slots: " + ", ".join(s.strftime("%H:%M") for s in slots[:10])
```

## 5. Measuring tool use

You need to test tool use at three levels.

**Single call.** Did the model pick the right tool with valid arguments? The **Berkeley Function-Calling Leaderboard (BFCL)** checks this three ways: comparing the call's structure to the expected call (AST match), actually running it, and checking the final state. It also tests **relevance detection**: when no tool fits, the right answer is to not call any tool.

**Many calls.** Did the agent call the right tools in a valid order? **ToolBench** uses thousands of real APIs with instructions that need several calls.

**Conversations under rules.** **τ-bench** (tau-bench) simulates a customer (played by an LLM) talking to your agent, which must use tools while following a policy, such as an airline's change rules. It reports **pass^k**: the chance that *all* k repeated attempts succeed. An agent that solves a task 60% of the time looks fine on one try and terrible on pass^8. For anything customer-facing, pass^k is the number that matters (lesson 14).

A small test harness of your own is worth more than any leaderboard:

```python
CASES = [
    {"prompt": "Book 30 min with Sara on 2026-12-08", "expect_tool": "find_free_slots"},
    {"prompt": "What's 2+2?",                          "expect_tool": None},   # no tool needed
    {"prompt": "Cancel event 77",                      "expect_tool": "delete_event"},
]

def first_tool(prompt: str) -> str | None:
    msg = client.chat.completions.create(
        model="gpt-4o-mini", tools=TOOL_SCHEMAS, temperature=0,
        messages=[{"role": "user", "content": prompt}]).choices[0].message
    return msg.tool_calls[0].function.name if msg.tool_calls else None

for case in CASES:
    got = [first_tool(case["prompt"]) for _ in range(5)]
    ok = sum(g == case["expect_tool"] for g in got)
    print(f"{ok}/5  {case['prompt']!r}  got={set(got)}")
```

## 6. How tool use fails

| Level | Failure | Example |
|---|---|---|
| One call | Wrong tool | Calls `search_docs` when it needed `search_emails` |
| One call | Invented or wrong-typed arguments | `order_id: "the last one"` |
| One call | Calls a tool that does not exist | `send_slack_message` when you only gave email |
| Several calls | Skips a step | Adds the event without checking free slots |
| Several calls | Wrong order | Sends the summary before the data is fetched |
| Several calls | Loops | Retries the same failing call ten times |
| Conversation | Breaks a policy | Refunds a non-refundable ticket because the user insisted |
| Conversation | Guesses instead of asking | Picks one of two people named "Sara" |
| Conversation | Inconsistent | Different answer to the same request on each run |

## 7. On the cloud: tools in Microsoft Foundry and AWS Bedrock

Both clouds now treat tools, and MCP in particular, as first-class.

### Azure: Microsoft Foundry Agent Service

In Foundry you can give an agent:

- **Function tools:** your own Python functions. With **Microsoft Agent Framework**, a function becomes a tool with a decorator.
- **Built-in tools:** web search, Azure AI Search, file search, code interpreter, SharePoint and more, connected through your project.
- **MCP tools:** point the agent at any remote MCP server. You can require human approval before each call.

A local function tool with Agent Framework (`pip install agent-framework-foundry`):

```python
import asyncio, os
from typing import Annotated
from pydantic import Field
from agent_framework import Agent, tool
from agent_framework.foundry import FoundryChatClient
from azure.identity import AzureCliCredential

@tool(approval_mode="never_require")
def get_order_status(
    order_id: Annotated[int, Field(description="Numeric order id, e.g. 1042")],
) -> str:
    """Look up the shipping status of one order."""
    return {1042: "Shipped, arrives Friday"}.get(order_id, "Order not found")

async def main():
    agent = Agent(
        client=FoundryChatClient(
            project_endpoint=os.environ["FOUNDRY_PROJECT_ENDPOINT"],
            model=os.environ["FOUNDRY_MODEL"],
            credential=AzureCliCredential(),
        ),
        instructions="You are a support agent. Use tools for order questions.",
        tools=get_order_status,
    )
    print(await agent.run("Where is order 1042?"))

asyncio.run(main())
```

A saved ("prompt") agent in Foundry with a remote MCP server, using `azure-ai-projects` 2.x:

```python
from azure.identity import DefaultAzureCredential
from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import PromptAgentDefinition, MCPTool

project = AIProjectClient(endpoint=FOUNDRY_PROJECT_ENDPOINT, credential=DefaultAzureCredential())
agent = project.agents.create_version(
    agent_name="docs-helper",
    definition=PromptAgentDefinition(
        model="gpt-5-mini",
        instructions="Answer Azure questions using the Microsoft Learn tool. Cite links.",
        tools=[MCPTool(server_url="https://learn.microsoft.com/api/mcp",
                       server_label="microsoft_learn",
                       require_approval="always")],   # a person approves each call
    ),
)
```

### AWS: Strands Agents and Bedrock AgentCore Gateway

**Strands Agents** (`pip install strands-agents`) is AWS's open-source agent SDK. A Python function becomes a tool with `@tool`. The docstring becomes the description and the `Args:` section describes each parameter:

```python
from strands import Agent, tool
from strands.models import BedrockModel

@tool
def get_order_status(order_id: int) -> str:
    """Look up the shipping status of one order.

    Args:
        order_id: Numeric order id, for example 1042.
    """
    return {1042: "Shipped, arrives Friday"}.get(order_id, "Order not found")

model = BedrockModel(model_id="global.anthropic.claude-sonnet-4-6", region_name="us-east-1", temperature=0.2)
agent = Agent(model=model, tools=[get_order_status],
              system_prompt="You are a support agent. Use tools for order questions.")
agent("Where is order 1042?")
```

(Model IDs change often. Copy a current one from the Bedrock console's model catalog.)

**Bedrock AgentCore Gateway** solves generation 3 at company scale: it takes existing **APIs (OpenAPI specs) and AWS Lambda functions** and exposes them as **MCP tools** behind one endpoint, with authentication handled by **AgentCore Identity**. Your agents, on any framework, then discover the tools through MCP instead of each team writing its own wrappers.

### Same idea, three names

| Concept | Plain code | Azure | AWS |
|---|---|---|---|
| Function tool | JSON schema + function | `@tool` in Agent Framework | `@tool` in Strands |
| Shared tool server | Your own MCP server | `MCPTool` on a Foundry agent | AgentCore Gateway (APIs and Lambda to MCP) |
| Approval for risky calls | Your own check | `require_approval` / `approval_mode` | Your own check, or an interrupt in Strands |

## Common mistakes

- Thirty tools in every request "just in case".
- Descriptions that say what a tool *is* but not *when* to use it.
- Returning raw API responses with hundreds of fields.
- Crashing the loop on a tool error instead of returning the error as text.
- Write tools that are not idempotent, so a retry charges a customer twice.
- Testing tool choice once instead of several times per case.

## Key takeaways

- A tool is a function the model asks you to run. You stay in control of execution.
- Function calling describes tools with JSON schemas. MCP makes tools shareable across every app and agent.
- Good tools are few, clearly named, described for the model, tightly typed, and return short results and readable errors.
- Test tool choice, arguments, order and reliability over repeated runs (pass^k).
- Foundry and Bedrock AgentCore both support function tools and MCP natively.

## Further reading

- Schick et al., [Toolformer](https://arxiv.org/abs/2302.04761) (2023)
- Patil et al., [Gorilla: Large Language Model Connected with Massive APIs](https://arxiv.org/abs/2305.15334) (2023)
- [Model Context Protocol documentation](https://modelcontextprotocol.io/)
- Anthropic, [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents)
- [Berkeley Function-Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html) · Yao et al., [τ-bench](https://arxiv.org/abs/2406.12045) (2024)
- [Microsoft Foundry Agent Service](https://learn.microsoft.com/azure/foundry/agents/) · [Strands Agents](https://strandsagents.com/) · [Bedrock AgentCore Gateway](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/gateway.html)

## Try it

1. Run the `notes_server.py` MCP server above and connect it to any MCP client.
2. Try to break it: ask for something no tool can do, give a date in the wrong format, and ask an ambiguous question ("delete my note"). Does the model refuse, ask, or make something up?
3. Improve the tool descriptions and error messages based on what you saw. Re-run the same prompts.
4. Build the small test harness in section 5 for your tools, with at least 8 cases including 2 where no tool should be called. Run each case 5 times and report the pass rate.
5. Bonus: give the same tools to a Strands agent on Bedrock or an Agent Framework agent on Foundry, and compare pass rates across two models.
