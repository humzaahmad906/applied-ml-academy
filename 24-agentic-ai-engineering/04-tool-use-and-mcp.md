# 04: Tool Use, Function Calling and MCP

Stanford slides: [Lecture 4, Tool Use](https://web.stanford.edu/class/cs329z/slides/lecture04.pdf)

## Why this matters

Tools are what turn a chatbot into an agent. A model cannot reliably multiply big numbers, does not know today's date, and cannot touch your database. A tool can.

## What a tool is

A tool is a **function the model can ask you to run**. The model writes the function name and the arguments. Your code runs it and hands back the result.

Tools cover three gaps:

- **Things the model cannot compute:** exact maths, long logic, exact string operations.
- **Things it never saw:** private data, recent events, rare facts.
- **Things it cannot reach:** APIs, databases, files, live data like time and prices.

## How models learned to call tools

- **Toolformer:** the model inserted candidate API calls into text, ran them, and kept only the calls that made the next words easier to predict. Then it trained on that data. A 6B model beat a much larger one on several tasks.
- **ToolkenGPT:** each tool becomes a special token. When the model predicts it, generation pauses to fill in arguments.
- **ToolLLM and Gorilla:** fine-tune on thousands of real APIs. Gorilla adds a retriever that finds the right API doc and trains the model to ignore bad retrieved docs.

Today you mostly do not train for tools. Frontier models already support **function calling**: you describe tools with JSON schemas and the model picks one.

## Three generations of tool interfaces

1. **REST APIs:** built for people. The model must read docs and write HTTP requests by hand.
2. **Function calling:** built for models. Each tool has a JSON schema. The harness checks the arguments and runs the function. You still write a schema per tool, per app.
3. **MCP (Model Context Protocol):** built for an ecosystem. A **server** exposes tools (plus resources and prompts). Any **client** can discover them at runtime with `tools/list` and run them with `tools/call`, over JSON-RPC. Write the server once and every MCP-aware app can use it.

A function-calling tool schema looks like this:

```json
{
  "name": "find_free_slots",
  "description": "List free time slots on a date. Use before adding an event.",
  "parameters": {
    "type": "object",
    "properties": {
      "date": {"type": "string", "description": "YYYY-MM-DD"},
      "duration_minutes": {"type": "integer", "minimum": 5}
    },
    "required": ["date", "duration_minutes"]
  }
}
```

Good tool design tips:

- Write the description for the model: say **when** to use the tool, not just what it does.
- Keep the number of tools small. Every schema costs context.
- Return errors as readable text ("date must be YYYY-MM-DD") so the model can fix its call.
- Make tools safe to retry where you can.

## Measuring tool use

- **BFCL (Berkeley Function-Calling Leaderboard):** checks if calls are right by comparing the call structure, by running them, and by checking the final state. It also checks **relevance detection**: refusing when no tool fits.
- **ToolBench:** thousands of real APIs with realistic instructions.
- **τ-bench:** an agent talks to a simulated user and uses tools under a policy (for example, airline rules). It reports **pass^k**: did *all* k tries succeed? This rewards being reliable, not just lucky once.

## How tool use fails

- **One call:** wrong tool, made-up or wrongly typed arguments, a tool that does not exist.
- **Several calls:** skipping a needed step, wrong order, retrying a failing call forever.
- **In a conversation:** breaking a policy, guessing instead of asking the user, acting differently on each retry.

## Key takeaways

- Tools let a model compute, know and reach things it otherwise cannot.
- Function calling describes tools with schemas. MCP makes tools shareable across apps.
- Write tool descriptions for the model, keep the set small, and return readable errors.
- Evaluate tool choice, arguments, order and reliability across repeated runs.

## Try it

Write a tiny MCP server (the official Python SDK takes about 20 lines) with two tools over a JSON file of your choice, for example `list_notes` and `add_note`. Connect it to any MCP client. Then try to break it: ask for something no tool can do, and give a wrong date format. Does the model refuse, ask, or make something up?
