# 06: Agent Design Patterns and Context Management

Stanford slides: [Lecture 6, Design Patterns and Scaffolds](https://web.stanford.edu/class/cs329z/slides/lecture06.pdf)

## Why this matters

Most agent systems are built from a small set of known patterns. Knowing them saves you from inventing a worse version. Patterns are "half-baked" though: you always finish them for your own problem.

## First choice: workflow or agent?

The key difference is **who controls the flow**.

- **Workflow:** your code. Predictable, easy to reproduce and debug. Use it when the task has a clear, repeatable shape. Example: classify a support ticket, then draft a reply.
- **Agent:** the model. Flexible. Use it for open-ended tasks. Example: investigate and fix a customer's problem using several tools.

## Five workflow patterns

These come from Anthropic's "Building effective agents" guide.

1. **Prompt chaining:** split a task into steps, each feeding the next. Slower, more accurate.
2. **Routing:** classify the input, then send it to a specialized prompt or model. Send easy cases to a cheap model to save money.
3. **Parallelization:** *sectioning* (independent subtasks at the same time) or *voting* (same input several times, then combine).
4. **Orchestrator-workers:** one model splits the task at runtime and hands parts to workers. Good when you cannot predict the subtasks.
5. **Evaluator-optimizer:** one model writes, another critiques, repeat. Works only if the feedback is clear and the writer can use it.

Real systems combine these. Stanford's STORM, which writes Wikipedia-style articles, mixes parallel research, orchestration and evaluate-then-improve.

## Agent patterns: reasoning and acting

- **ReAct:** think before each action. Still the default.
- **Reflexion:** after a failure, write down what went wrong and keep it as memory for the next try. External feedback (a test result) helps much more than the model judging itself.
- **CRITIC:** the checker can use tools too, for example running code or searching to verify a claim.
- **CodeAct:** let the model act by writing code instead of JSON tool calls. Code can loop, combine tools and store variables, so tasks finish in fewer turns.
- **ReWOO:** plan all steps first, then run them. Fewer tokens.
- **LLMCompiler:** plan, run independent steps in parallel, and replan if needed. Today this shows up as **parallel tool calls**.

## Context management

The context window is the agent's working memory, and it is small and expensive. Two principles:

1. **Focus:** keep only what the current step needs.
2. **Continuity:** never lose the goal, the constraints or the progress so far. Append rather than rewrite, to keep the KV cache.

Five techniques, usually combined:

| Technique | What it does | Example |
|---|---|---|
| Event log | Store every event forever. Build each prompt from the log. | OpenHands |
| Memory offloading | Write facts to files or a memory store, then drop them from context | MemGPT |
| Compaction | Summarize old turns into fewer tokens | Most coding agents |
| Observation masking | Hide or cut old tool outputs, keep the actions | Cheap, works well for long logs |
| Context isolation | Give a subtask to a subagent with a fresh context. Load skills only when needed ("progressive disclosure") | Skill files, subagents |

## Case study: Pi, a minimal harness

Pi's philosophy is "adapt Pi to your workflow, not the other way round".

- **Four tools:** read, write, edit, bash. Everything else is done through bash.
- **ReAct loop** with JSON tool calls.
- **History is a tree**, so you can go back to an earlier point and try another branch.
- **Context:** event log, skill files loaded on demand, compaction.
- **Missing by design:** subagents, permission prompts, plan mode, to-do lists. The community adds them as extensions.
- **Safety:** it runs with your user's permissions and asks no questions. That is power with no guardrails, so you must add your own.

## Key takeaways

- Choose workflow or agent by how predictable the task is.
- Build bigger systems by combining the five workflow patterns.
- Think before acting, plan, act in code when it helps, and verify with real feedback.
- Manage context actively: offload, compact, mask and isolate.

## Try it

Take a task you do weekly (for example, "summarize this week's PRs and post the summary to chat"). Draw it twice: once as a workflow using the patterns above, once as an agent. For each, list what goes into the context window at step 5. Which design is cheaper? Which handles a surprise better?
