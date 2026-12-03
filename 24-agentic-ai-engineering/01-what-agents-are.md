# 01: What an AI Agent Is

Stanford slides: [Lecture 1, Foundations and Landscape](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf)

## Why this matters

"Agent" is used for everything from a chatbot to a fully autonomous coder. If you cannot say what makes something an agent, you cannot decide when you need one, or how to judge it.

## A short history

The idea is old.

- **1970s and 1980s:** researchers described programs as "actors" that send messages to each other, and Minsky's *Society of Mind* described intelligence as many small agents working together.
- **1990s:** Wooldridge and Jennings gave the classic definition. An agent is **autonomous** (acts without a human for each step), **reactive** (responds to its environment), **proactive** (pursues goals) and **social** (talks to other agents or people). Russell and Norvig put it more simply: anything that senses its environment and acts on it.
- **Reinforcement learning:** the agent-environment loop. The agent takes an action, the environment returns a new state and a reward. DQN playing Atari (2015) is the famous example.
- **LLM era (2022 onward):** MRKL and ReAct showed that a language model can reason, call tools and read the results. ChatGPT, GPT-4, then AutoGPT and BabyAGI followed fast.

## The core loop: think, act, observe

Almost every LLM agent today runs the **ReAct** loop:

1. **Think.** The model writes a short reasoning step.
2. **Act.** It picks an action, usually a tool call.
3. **Observe.** The tool result goes back into the context.
4. Repeat until the model decides it is done.

```python
def run_agent(llm, tools, task, max_steps=20):
    messages = [{"role": "user", "content": task}]
    for _ in range(max_steps):
        reply = llm(messages, tools=tools)          # think + choose an action
        messages.append(reply)
        if not reply.tool_calls:                    # no action means "I am done"
            return reply.content
        for call in reply.tool_calls:               # act
            result = tools[call.name](**call.args)
            messages.append({"role": "tool",        # observe
                             "tool_call_id": call.id,
                             "content": str(result)})
    return "Stopped: step limit reached"
```

Why reason at all? Reasoning alone can make things up. Acting alone has no plan. Mixing the two lets the model check its ideas against real results, which cuts hallucination.

## The parts of an agent

- **LLM core:** the model that decides.
- **Planning and reasoning:** how it breaks a task into steps. Extras like self-consistency (sample several answers, take the most common) and Reflexion (write down lessons from a failure and try again) make it stronger.
- **Memory:** what it keeps. *Episodic* (what happened), *semantic* (facts it learned), *procedural* (skills and how-tos).
- **Tools:** functions it can call. A tool call has five steps: pick a tool from the schemas in context, fill in typed arguments, check them against the schema, run the tool (ideally in a sandbox), and put the result back in context.
- **Environment:** where actions land. The web, a terminal, apps, databases.

## Workflows vs. agents

This is the most important design choice in the course.

- In a **workflow**, your code decides the steps. The LLM fills in each step. Example: retrieve documents, then answer.
- In an **agent**, the LLM decides the steps. Example: a coding agent that chooses which file to open next.

Workflows are predictable and cheap. Agents are flexible. Many real systems mix both. Always ask: does this task actually need the model to choose its own steps?

## Why agents are hard

- **Reliability.** Errors compound. A 95% reliable step done 20 times succeeds only about 36% of the time (0.95^20).
- **Long horizons.** Context grows and drifts. The agent forgets the goal.
- **Training.** Rewards are sparse and rollouts are expensive.
- **Safety.** Finishing a task does not mean doing it safely. A pop-up on a web page can hijack a browsing agent.
- **Evaluation.** Deciding what to measure is a hard problem of its own.

## A note on learning with AI

Stanford opened the course with a warning from a study: engineers who leaned on AI scored lower on a follow-up quiz, mostly on debugging. Use AI to learn faster, but make sure you can still do and explain the work yourself.

## Key takeaways

- An agent senses, decides and acts in a loop. For LLM agents, that loop is think, act, observe.
- The parts are the model, planning, memory, tools and the environment.
- Choose a workflow when the steps are known. Choose an agent when they are not.
- Reliability, long horizons, safety and evaluation are the hard problems.

## Try it

Pick three products you have used that call themselves "agents". For each, write two lines: is it a workflow or an agent (who decides the steps?), and what tools does it use? Then compute how reliable each step must be for a 30-step task to succeed 80% of the time. (Hint: solve p^30 = 0.8.)
