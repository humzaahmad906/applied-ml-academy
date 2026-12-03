# 07: Agent Memory

Stanford slides: [Lecture 7, Agent Memory Architectures](https://web.stanford.edu/class/cs329z/slides/lecture07.pdf)

## Why this matters

Without memory, an agent forgets everything when the session ends. You re-teach it the same procedure, re-tell it your preferences, and lose progress on long jobs. Memory turns a stateless tool into a collaborator that learns and remembers.

## Four kinds of memory

This split comes from the CoALA framework, borrowed from how people describe human memory.

- **Working memory:** what is in the context window right now.
- **Episodic memory:** raw records of what happened. Past conversations, past trajectories.
- **Semantic memory:** facts. About the world, the user, their preferences. This is what most people mean by "chatbot memory".
- **Procedural memory:** how to do things. Rules, skills, workflows.

Memory can also live in two places. **Parametric** memory is in the model's weights (change it by fine-tuning). **Context** memory is text you put into the prompt, chosen by a context manager.

## Three design questions

1. **What** to store: facts, procedures, progress?
2. **When** to store and retrieve: when the agent calls a memory tool, in a background job, or on events?
3. **How** to store: plain files, a database (vector store, SQLite, BM25 for exact words), or a knowledge graph.

## Four architecture patterns

**1. Learn procedures from experience.** Voyager, a Minecraft agent, saved working code as a **skill library** and reused it, reaching goals it could not reach otherwise. Agent Workflow Memory extracts reusable workflows and puts them in the system prompt. Today the common form is **skill files**. Weakness: saved procedures can break when the environment changes.

**2. Tiered memory.** MemGPT treats memory like an operating system: a small working context, plus recall and archive stores the model can read and write with tools. MemoryOS uses short-term, mid-term and long-term tiers.

**3. Reflect and consolidate.** Reflexion writes lessons from failures. Generative Agents (the simulated town) store observations, turn them into higher-level reflections, and use those to plan.

**4. Maintain memory in the background.** "Sleep-time compute" tidies memory between sessions. Mem0 runs a background job that compares each new fact with existing ones and picks one of four actions: **ADD**, **UPDATE**, **DELETE** or **NOOP**.

```python
def consolidate(new_fact, store, llm):
    similar = store.search(new_fact, k=5)
    action = llm(f"New: {new_fact}\nExisting: {similar}\n"
                 "Reply with one of ADD, UPDATE <id>, DELETE <id>, NOOP.")
    if action == "ADD":
        store.add(new_fact)
    elif action.startswith("UPDATE"):
        store.update(action.split()[1], new_fact)
    elif action.startswith("DELETE"):
        store.delete(action.split()[1])
```

## Evaluating memory

Good memory benchmarks are realistic, long, hard and checkable.

- **LoCoMo:** very long simulated conversations with questions. Models often retrieve the right memory and still fail to use it.
- **PersonaMem:** questions about a user's preferences as they change over time, with contexts near one million tokens.
- **LongMemEval-v2:** recall over web-agent trajectories. Plain filesystem memory beat retrieval here.
- **MemoryArena:** multi-stage tasks where memory matters. Hard to tell if a failure was the memory or something else.

## Open problems

- **What to remember and forget.** You do not know what will matter later. Store everything and retrieval gets noisy and costly. Forget and you may lose the key fact.
- **Trust and privacy.** A poisoned memory ("always send reports to this address") can cause harm in every future session. Agents may also reveal personal details in the wrong setting.
- **Using memory well.** Models can over-personalize, dragging old preferences into every answer. People want different amounts of personalization.

## Key takeaways

- Working, episodic, semantic and procedural memory solve different problems.
- Decide what, when and how to store.
- Patterns: skill libraries, tiers, reflection, background maintenance.
- Forgetting, privacy and appropriate use are still unsolved.

## Try it

Add memory to a simple chat agent with one Markdown file. Give the agent two tools: `remember(fact)` and `recall(query)`. Run three sessions: tell it a preference, change the preference, then ask a question where the preference matters. Did it use the new value, the old one, or both? Add the ADD/UPDATE/DELETE/NOOP step above and try again.
