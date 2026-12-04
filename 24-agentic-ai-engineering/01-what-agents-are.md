# 01: What an AI Agent Is

Stanford slides: [Lecture 1, Foundations and Landscape](https://web.stanford.edu/class/cs329z/slides/lecture01.pdf)

## Why this matters

The word "agent" is used for almost anything today: a chatbot with one tool, a script that calls an LLM twice, or a coding assistant that works for an hour on its own. If you cannot say clearly what makes something an agent, you will make two kinds of mistakes. You will build an agent where a simple script would be cheaper and more reliable. Or you will judge an agent with the wrong test, because you did not know what it was supposed to do.

By the end of this lesson you will be able to define an agent, name its parts, write the basic loop in plain Python, and decide when a task needs an agent at all.

## A short history: the idea is older than LLMs

The idea of a program that acts on its own is about 50 years old. Knowing the history helps, because many "new" agent ideas are old ideas with a better model inside.

- **1970s and 1980s: actors and societies.** Carl Hewitt's *actor model* described programs as many small units that send messages to each other. Marvin Minsky's *Society of Mind* argued that intelligence comes from many simple agents working together. Today's multi-agent systems (lesson 08) are a direct descendant.
- **1990s: the classic definition.** Michael Wooldridge and Nick Jennings said an agent has four properties:
  - **Autonomous:** it acts without a person approving every step.
  - **Reactive:** it notices changes in its environment and responds.
  - **Proactive:** it pursues goals, it does not only react. (Lesson 17 is about this.)
  - **Social:** it communicates with people or other agents.
  Russell and Norvig's textbook gave a simpler version that is still the best one to remember: *an agent is anything that perceives its environment through sensors and acts on it through actuators.*
- **Reinforcement learning.** RL formalised the loop. At each step the agent sees a **state**, picks an **action**, and the environment returns a new state and a **reward**. DeepMind's DQN, which learned to play Atari games from pixels (published in Nature in 2015), made this loop famous.
- **The LLM era (2022 onward).** Two papers changed things. **MRKL** (2022) proposed routing parts of a question to tools such as a calculator. **ReAct** (Yao et al., 2022) showed that a language model can alternate between writing a reasoning step and calling a tool, then read the tool's result and continue. Projects like AutoGPT and BabyAGI (2023) put this loop on top of GPT-4 and went viral, mostly because they were impressive for five minutes and unreliable after that. That gap between "impressive demo" and "reliable system" is what this course is about.

## The core loop: think, act, observe

<p align="center"><img src="images/fig-01-loop.svg" alt="The think, act, observe loop" width="100%"></p>
<p align="center"><em>Figure 1.1: The agent loop. The model thinks, calls a tool, reads the result, and goes round again until it answers without a tool call.</em></p>

Almost every LLM agent you will meet runs a version of the ReAct loop.

1. **Think.** The model writes a short piece of reasoning: "The user wants last month's sales. I should query the database."
2. **Act.** It chooses an action. In modern systems this is usually a **tool call**: a function name plus arguments, written as structured data.
3. **Observe.** Your code runs the tool and puts the result back into the conversation.
4. **Repeat** until the model replies without asking for a tool. That reply is the final answer.

Here is a complete, runnable version using the OpenAI Python SDK. The same shape works with any provider that supports tool calling (Anthropic, Gemini, OpenRouter and so on).

```python
import json
from openai import OpenAI

client = OpenAI()

# 1. The tools: plain Python functions.
def get_weather(city: str) -> str:
    fake = {"lahore": "34°C, sunny", "london": "12°C, rain"}
    return fake.get(city.lower(), f"No data for {city}")

TOOLS = {"get_weather": get_weather}

# 2. Their schemas: what the model sees.
TOOL_SCHEMAS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

def run_agent(task: str, max_steps: int = 10) -> str:
    messages = [{"role": "user", "content": task}]
    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, tools=TOOL_SCHEMAS)
        msg = response.choices[0].message
        messages.append(msg)                      # keep the model's turn

        if not msg.tool_calls:                    # no tool call means "done"
            return msg.content

        for call in msg.tool_calls:               # act
            args = json.loads(call.function.arguments)
            try:
                result = TOOLS[call.function.name](**args)
            except Exception as err:              # errors go back to the model
                result = f"Tool error: {err}"
            messages.append({                     # observe
                "role": "tool",
                "tool_call_id": call.id,
                "content": str(result),
            })
    return "Stopped: reached the step limit."

print(run_agent("Is it warmer in Lahore or London right now?"))
```

Read this code carefully, because every later lesson changes one part of it:

- `messages` is the agent's **working memory**. Lessons 02, 06 and 07 are about what goes in it.
- `TOOL_SCHEMAS` is how the agent sees its tools. Lesson 04 is about designing them.
- `max_steps` is a safety limit. Without it, a confused agent can loop forever and spend your money.
- The `try/except` turns a crash into a message the model can read and react to. This one line makes agents much more robust.

### Why make the model "think" at all?

The ReAct paper compared three options on question-answering and decision tasks:

- **Reason only** (chain-of-thought): the model thinks step by step but cannot check anything, so it can confidently make up facts.
- **Act only:** the model calls tools but has no plan, so it wanders.
- **Reason and act together:** each thought is checked against a real observation, and each action has a reason behind it.

Reasoning plus acting did best and was also easier for people to inspect, because you can read *why* each action was taken. Modern "reasoning models" do much of this thinking internally, but the principle is the same.

## The parts of an agent

It helps to name the parts, because each one fails in its own way.

| Part | What it does | Example | Lesson |
|---|---|---|---|
| **LLM core** | Decides what to do next | GPT, Claude, Llama | 02 |
| **Planning and reasoning** | Breaks a goal into steps | "First find the file, then fix it, then run tests" | 06 |
| **Memory** | Keeps information across steps or sessions | A notes file, a vector store | 07 |
| **Tools** | Let the agent compute, look things up, and change things | Search, SQL, bash, email | 04 |
| **Environment** | The world the actions land in | A repo, a browser, a company's apps | 10 |

Two planning add-ons you will see often:

- **Self-consistency:** sample several reasoning paths and take the most common final answer. It trades cost for accuracy.
- **Reflexion:** after a failure, the agent writes a short note on what went wrong ("I edited the wrong file") and reads that note on its next try. This works best when the failure signal is real, such as a failing test, rather than the model's own opinion.

Memory is usually split into three kinds (more in lesson 07):

- **Episodic:** what happened ("Yesterday the deploy failed because of a missing env var").
- **Semantic:** facts ("The user's team is called Payments").
- **Procedural:** how to do things ("To release, run these four commands").

### What happens inside one tool call

A tool call looks like one step, but it is five:

1. **Select:** the model picks a tool from the schemas in its context.
2. **Fill:** it writes arguments that should match the schema's types.
3. **Validate:** your code checks the arguments. Is `date` really a date? Is the file path inside the allowed folder?
4. **Execute:** your code runs the tool, ideally in a **sandbox** (an isolated environment where damage is contained).
5. **Return:** the result goes back into the context as an observation.

Most tool bugs happen at step 2 (wrong or invented arguments) and step 5 (a huge result floods the context). Good harnesses defend both.

## Workflows vs. agents: the most important design choice

The key question is: **who decides the next step, your code or the model?**

- In a **workflow**, your code fixes the steps. The LLM fills in each step. Example: "Classify this support ticket, then pick the matching template, then fill it in." Always three steps, in that order.
- In an **agent**, the model decides the steps as it goes. Example: "Find out why this customer was charged twice and fix it." It might check the payments table, then the logs, then the refund API. You cannot know in advance.

| | Workflow | Agent |
|---|---|---|
| Who controls flow | Your code | The model |
| Predictability | High | Lower |
| Cost and latency | Low and fixed | Higher and variable |
| Handles surprises | Poorly | Well |
| Easy to test | Yes | Harder |

A practical rule: **start with the simplest thing that works.** Try one LLM call. If that is not enough, try a fixed workflow. Move to an agent only when the steps really depend on what the model discovers along the way. Many production "agents" are workflows with one agentic step inside. Anthropic's guide *Building effective agents* makes the same recommendation.

## Why agents are hard

### 1. Reliability compounds

<p align="center"><img src="images/fig-01-compound.svg" alt="Task success falls as steps add up" width="100%"></p>
<p align="center"><em>Figure 1.2: If each step works with probability p, a task of n steps works with probability p to the power n. At 95% per step, 20 steps succeed only 36% of the time.</em></p>

If each step works 95% of the time and a task needs 20 steps, the chance that every step works is 0.95^20 ≈ 0.36. Your "95% accurate" agent finishes the task about a third of the time. This is why small per-step improvements matter so much, and why agents need ways to notice and recover from errors (retries, tests, checks) rather than just being "more accurate".

```python
for p in (0.90, 0.95, 0.99):
    print(p, "->", round(p ** 20, 2), "success over 20 steps")
# 0.9 -> 0.12, 0.95 -> 0.36, 0.99 -> 0.82
```

### 2. Long horizons drift

As a task gets longer, the context fills with tool output. The original goal is now thousands of tokens back. Models pay less attention to it, and the agent can drift: it fixes a side issue and forgets the main one. Lessons 06 and 07 cover the fixes (compaction, memory, sub-agents).

### 3. Training is expensive

To train an agent with reinforcement learning, you need many full attempts ("rollouts") in a real environment. Each one may take minutes and many model calls, and the reward often comes only at the very end (sparse reward). Lessons 09, 11 and 12 cover how people deal with this.

### 4. Safety is not the same as success

An agent that finishes the task may still have done it badly: deleted files it should not have, emailed the wrong person, or followed an instruction hidden in a web page. Researchers have shown that a single pop-up on a web page can redirect browsing agents. Lesson 15 is about this.

### 5. Evaluation is hard

What do you even measure? The final answer? Every step? Cost? Whether a user would be happy? Agents are random, so one run proves little. Lessons 10, 13 and 14 are about this.

## On the cloud: where each part lives

Every part above has a managed version on the two big clouds. You will meet these throughout the course, and build with them in labs 20 and 21.

| Part | Azure | AWS |
|---|---|---|
| LLM core | Models deployed in **Microsoft Foundry** | Models in **Amazon Bedrock** |
| The loop (SDK) | **Microsoft Agent Framework** | **Strands Agents** |
| Hosting | **Foundry Agent Service** (prompt and hosted agents) | **Bedrock AgentCore Runtime** |
| Tools | Function tools, built-in tools, MCP tools in Foundry | Strands tools, **AgentCore Gateway** (APIs to MCP) |
| Memory | Foundry conversations + your memory store | **AgentCore Memory** |
| Retrieval | **Azure AI Search** | **Bedrock Knowledge Bases** |
| Safety | **Azure AI Content Safety** (Prompt Shields) | **Bedrock Guardrails** |
| Evaluation and traces | Foundry evaluations, Application Insights | Bedrock evaluations, AgentCore Observability (CloudWatch) |

The ideas in this course are the same on any cloud. The services only change *where* each part runs and how much you have to build yourself.

## Common mistakes

- **Building an agent when a workflow would do.** If you can draw the steps on a whiteboard in advance, you probably want a workflow.
- **No step limit, no cost limit.** Always cap steps, tokens and money.
- **Letting tool errors crash the loop.** Return errors as text so the model can recover.
- **Dumping huge tool results into context.** Truncate or summarise long outputs.
- **Testing with one run.** Agents are random. Run each test several times (lesson 14).

## A note on learning with AI

The Stanford course opened with a study in which engineers who leaned heavily on an AI assistant while learning a new library scored lower on a follow-up quiz than those who did not, with the biggest gap on debugging questions. The lesson is not "avoid AI". It is: use AI to go faster, but make sure you can still explain and debug the work yourself. Type the code in this course, run it, and break it on purpose.

## Key takeaways

- An agent perceives, decides and acts in a loop. For LLM agents that loop is think, act, observe.
- The parts are the LLM, planning, memory, tools and the environment. Each fails differently.
- Prefer a workflow when the steps are known in advance. Use an agent when they are not.
- Per-step errors compound, so recovery matters as much as accuracy.

## Further reading

- Yao et al., [ReAct: Synergizing Reasoning and Acting in Language Models](https://arxiv.org/abs/2210.03629) (2022)
- Anthropic, [Building effective agents](https://www.anthropic.com/research/building-effective-agents) (2024)
- Shinn et al., [Reflexion: Language Agents with Verbal Reinforcement Learning](https://arxiv.org/abs/2303.11366) (2023)
- Wang et al., [Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171) (2022)
- Russell and Norvig, *Artificial Intelligence: A Modern Approach*, chapter 2, "Intelligent Agents"

## Try it

1. Run the agent above (or port it to your provider). Add a second tool, `convert_c_to_f(celsius: float)`, and ask "What is the weather in Lahore in Fahrenheit?" Print `messages` at the end and label each entry as think, act or observe.
2. Make the weather tool raise an exception for one city. Confirm the agent recovers and explains the problem instead of crashing.
3. Pick three products you have used that call themselves "agents". For each, write two lines: is it a workflow or an agent (who decides the steps?), and what tools does it use?
4. Compute how reliable each step must be for a 30-step task to succeed 80% of the time. (Hint: solve p^30 = 0.8, so p = 0.8^(1/30).)
