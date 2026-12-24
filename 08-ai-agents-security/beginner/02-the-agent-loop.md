# 8.2 The Agent Loop

A customer walks up to the counter at Oddwell Tool Hire, our invented shop, and asks: "Can Ana have the cement mixer for 4 days, and what will it cost?"

The stock is in one table and the price in another. A language model has seen neither, so one call to a model can only guess. This lesson builds the thing that can look: an **agent**, which is a model in a loop with tools. The whole loop is about 40 lines of Python.

By the end you will be able to:

- explain which part of an agent is the model and which part is your code
- write the loop from an empty file, with every way it can stop
- work out what a long run costs, and why it costs more than you expect
- test an agent without a key, a model or a bill

**You need:** lessons [7.1](../../07-llm-applications/beginner/01-prompt-rag-or-fine-tune.md) and [7.3](../../07-llm-applications/beginner/03-reliable-output.md), and basic Python. **Time:** about 2 hours.

The code is in [`code/agent_lab.py`](../code/agent_lab.py), and the shop is in [`code/shop.py`](../code/shop.py). No real model has been run for this lesson, so it reports no scores. Every number is worked by hand, is a setting, or is a labelled example.

## 1. One call must guess

Give the question to a model with no help. It can do one of three things:

1. **Invent.** "Yes, that will be 180." Nobody at the shop knows where 180 came from.
2. **Refuse.** "I cannot see your stock." Honest, but no help.
3. **Ask you.** "What does the mixer cost per day?" Now you do the work.

Lesson 7.1 fixed this by putting the facts in the prompt. That works when you know beforehand which facts are needed. But the next customer asks about a booking, and the one after that wants money back. We cannot paste the whole business into every prompt, and pasted text can never *make* a booking.

So let the model say what it needs, and let our code fetch it.

## 2. Think, act, observe

An agent repeats three steps:

- **Think.** The model reads everything so far and decides what to do next.
- **Act.** It asks for a **tool**: a function in our program, such as `get_price`.
- **Observe.** Our code runs the function and adds the result to the text the model reads next.

When the model replies without asking for a tool, that reply is the final answer.

![The message list goes to the model, which asks for a tool or answers. Code runs the tool and adds the result to the list](../images/loop.svg)

This pattern is called **ReAct**, for "reason and act". [Yao and others (2022)](https://arxiv.org/abs/2210.03629) described it for language models.

**Thinking alone fails** because nothing corrects it. If the first thought contains a wrong price, all later ones build on it.

**Acting alone fails** because nothing directs it. With no written note of what a number was for, the model loses its place in a long job, or repeats itself.

Do not turn this into "ReAct always wins". On HotpotQA, a set of questions that need two or more Wikipedia pages, the paper's Table 1 gives 25.7 for acting alone, 27.4 for ReAct and 29.4 for reasoning alone. (These are percentages of exact answers, with one large model from 2022. Read on 23 December 2026.) The best score, 35.1, came from a mix: try ReAct, and fall back on repeated reasoning when it does not finish. Tools help only when they return something useful, which is why lesson 8.3 is about them.

### The model never does anything

**A model only writes text.** It cannot open your database. When people say "the model called `refund`", this is what happened:

1. The model wrote a small piece of structured text: the name `refund`, and arguments.
2. *Your code* read that text.
3. *Your code* decided to run a function.

So every power an agent has is a power that you wrote and handed over. And between steps 2 and 3 there is always a place where code can say no.

## 3. Follow one run by hand

The loop needs one piece of data: a list of messages. Each message has a role that says who wrote it.

| Role | Written by |
|---|---|
| `system` | You, the developer: how to behave |
| `user` | The customer |
| `assistant` | The model: an answer, or a request for tools |
| `tool` | Your code: the result of a tool |

Here is the mixer question, message by message. We wrote this run ourselves, to show the shape of a good one.

| # | Role | Content |
|---|---|---|
| 1 | system | Never guess a price or a stock level. |
| 2 | user | Can Ana have the cement mixer for 4 days, and what will it cost? |
| 3 | assistant | asks for `check_stock(item="cement mixer")`, id `c1` |
| 4 | tool | for `c1`: `2` |
| 5 | assistant | asks for `get_price(item="cement mixer")`, id `c2` |
| 6 | tool | for `c2`: `{"per_day": 30, "delivery_fee": 15}` |
| 7 | assistant | Yes, two are free. Four days cost 120, or 135 if we deliver. |

Check the sum: $4 \times 30 = 120$, and $120 + 15 = 135$.

Now count what the model reads. There were **three** model calls. They read messages 1 to 2, 1 to 4 and 1 to 6. A model remembers nothing between calls, so we send the whole list again every time.

Look at the `id` too. A model may ask for several tools in one reply, and the ids say which result belongs to which request. Here it could have asked for stock and price together, and saved one call.

The customer did not say whether they want delivery. A careless agent would pick one and give one price. This one gave both.

## 4. When does it stop?

A loop needs a way out. Ours has three, and every run ends with exactly one of them:

| Status | What happened | What the caller should do |
|---|---|---|
| `done` | The model replied without asking for a tool | Use the answer, after your own checks |
| `step_limit` | The model still wanted tools after `max_steps` calls | Hand over to a person |
| `model_error` | The call failed, or the reply was empty | Try again later, or hand over |

**Why a limit?** Because the model decides when it is finished, and it can be wrong forever. It may call the same tool with the same argument again and again, and you pay until somebody notices.

**How high?** Count the steps a good run needs, and leave room for a few repairs. The mixer question needs 3. A limit of 10 is generous for it. What you really care about is money and time, so a real system limits those too.

**Why keep the statuses apart?** If your code simply shows the last text it finds, the customer may read "Let me check the stock." as the answer. When a run was cut short, say so.

The limit stops the *thinking*. It does not undo what was already done. If step 4 made a booking and the limit came at step 10, the booking is still there. So never tell the customer "nothing happened" after `step_limit`. Lesson 8.14 deals with half-finished work.

## 5. Build it

A **toolbox** is a dictionary. Each tool has a description for the model, a schema for its arguments (lesson 7.3), and a function to run:

```python
{"get_price": {"description": "Price per day of one item...",
               "parameters": {"type": "object", "properties": {...}},
               "run": get_price}}
```

A **model** is any function that takes the messages and the toolbox, and returns a dictionary with `content` (text) and `calls` (a list of tool requests, which may be empty). Because it is only a function, we can replace it with a fake one for testing.

First, one tool call:

```python
def run_tool(tools, call, messages, before_tool):
    if call["name"] not in tools:
        return f"Error: there is no tool {call['name']!r}. Tools: {', '.join(tools) or 'none'}"
    refusal = before_tool(call, messages) if before_tool else None
    if refusal is not None:
        return refusal
    try:
        result = tools[call["name"]]["run"](**call["args"])
    except Exception as err:
        return f"Error: {err}"
    return result if isinstance(result, str) else json.dumps(result, default=str)
```

Then the loop around it:

```python
def run_agent(model, tools, task, system="", max_steps=10, before_tool=None, prepare=None):
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": task})

    def finish(answer, status, steps):
        return {"answer": answer, "status": status, "steps": steps, "messages": messages}

    for step in range(1, max_steps + 1):
        try:
            reply = model(prepare(messages) if prepare else messages, tools)       # think
        except Exception as err:
            log.warning("model call %d failed: %s: %s", step, type(err).__name__, err)
            return finish(None, "model_error", step)
        if not reply["calls"]:
            if not reply["content"].strip():               # no answer and no action
                return finish(None, "model_error", step)
            messages.append({"role": "assistant", "content": reply["content"]})
            return finish(reply["content"], "done", step)
        messages.append({"role": "assistant", "content": reply["content"], "calls": reply["calls"]})
        for one in reply["calls"]:                         # act, then observe
            messages.append({"role": "tool", "call_id": one["id"], "name": one["name"],
                             "content": run_tool(tools, one, messages, before_tool)})
    return finish(None, "step_limit", max_steps)
```

Each pass through the `for` is one model call. It adds one assistant message, plus one tool message for each request.

**Two doors are left open for later.** `before_tool` sees each request before it runs, and can return a sentence instead of running it. `prepare` can change what the model sees, without changing our own record of what happened. Lesson 8.11 uses it when the list gets too long.

**Errors are text.** Look at the `except` in `run_tool`. In a normal program an unknown item name is a bug, and a crash is a fair result. Here the "caller" is a model that can read. So we hand the error back:

> Error: unknown item 'mixer'. Choose one of: cement mixer, floor sander, ladder, pressure washer

The model asked for the wrong name, it now sees the right ones, and it can repair the call on the next step. This only works if the message says how to repair the problem. "Error: invalid input" gives the model nothing to work with.

Catching every exception is normally bad style, because it hides bugs. Here nothing is hidden: the error goes into the messages, where the model and you can both read it.

### Plug in a real model

Everything that knows about a provider sits in one function, `real_model`. It turns our messages into the provider's format, makes the call, and turns the reply back:

```python
choice = client.chat.completions.create(**request).choices[0]
if choice.finish_reason == "length":
    raise RuntimeError("the reply was cut off at the token limit")
return {"content": choice.message.content or "",
        "calls": [{"id": c.id, "name": c.function.name, "args": read_args(c.function.arguments)}
                  for c in choice.message.tool_calls or []]}
```

Three details matter here:

- **A reply can be cut off.** Half a sentence without a tool request would look like a final answer. So we treat it as an error.
- **Arguments arrive as text, and the text may not be valid JSON.** The library's own [source](https://github.com/openai/openai-python/blob/main/src/openai/types/chat/chat_completion_message_function_tool_call.py) warns about this. `read_args` turns broken JSON into an argument that no tool accepts. The tool call fails, the model reads the error, and it can try again.
- **The key comes from the environment.** It is never in the code, and never in a message the model can read.

We use the Chat Completions format because many servers speak it, including [Ollama](https://docs.ollama.com/api/openai-compatibility) on your own machine, which needs no paid account. Not every hosted model accepts tools this way. OpenAI's [guide to function calling](https://developers.openai.com/api/docs/guides/function-calling) says that some of its newest models need its other interface, the Responses API, and that its own Chat Completions examples run with reasoning switched off. (Both pages were read on 23 December 2026.) If your provider wants something different, this is the only function you change.

**What do people use at work?** Often a library, for example the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/running_agents/). Its documentation describes the same loop: call the model, run the tools it asks for, add the results, repeat, and raise an error when `max_turns` is passed. It adds tracing, handovers and more. Use one when you need those parts, but write the loop once yourself, so that you know which half to blame when a run goes wrong.

## 6. Small failures add up

A demo has three steps. A real job may have twenty. Say each step is right 95% of the time. (An example.) If the steps have nothing to do with each other, and one bad step ruins the job, then the chance that all twenty are right is

$$
0.95^{20} = 0.36
$$

A model that is right 19 times in 20 finishes the job about one time in three.

Both conditions deserve doubt:

- **"One bad step ruins the job."** Not if the agent notices and repairs it. Say half of the mistakes are repaired. Then a step goes wrong for good only 2.5% of the time, and $0.975^{20} = 0.60$.
- **"Nothing to do with each other."** Often wrong. After one wrong turn, the next steps start from a wrong picture.

So there are three ways to improve: better steps, visible mistakes that can be repaired, or fewer steps.

## 7. Long runs cost more than you think

The model reads the whole list on every call. The list grows, so the *last* steps are the expensive ones.

Let $S$ be the tokens at the start (instructions, tool descriptions and the question), and $g$ the tokens that each step adds. Step 1 reads $S$, step 2 reads $S + g$, step 3 reads $S + 2g$. Over $n$ steps the model reads

$$
nS + g\,(0 + 1 + \dots + (n-1)) = nS + g\,\frac{n(n-1)}{2}
$$

**By hand**, with $S = 2{,}000$ and $g = 500$ (example sizes):

| Steps | Fixed part $nS$ | Growing part | Total read |
|---|---|---|---|
| 10 | 20,000 | $500 \times 45 = 22{,}500$ | 42,500 |
| 20 | 40,000 | $500 \times 190 = 95{,}000$ | 135,000 |

Twice the steps cost **3.2 times** as much. The growing part has $n^2$ in it, so it wins in the end.

1. **A stuck run is worse than it looks.** The useless steps come last, when every step is at its most expensive.
2. **Short tool results pay off again and again.** A result of 3,000 tokens at step 2 is read again at every later step.
3. **Do not ask what one call costs.** Ask what one *finished job* costs, with the failed jobs included.

Many providers charge less for text that they have just read before (lesson [7.18](../../07-llm-applications/intermediate/18-serving-and-cost.md)). Lesson 8.11 works out the price with this discount.

## 8. The lab

### Part 1: test the loop without a model

A real model may answer differently every time, so for testing we replace it. `ScriptedModel` plays a list of replies that we wrote:

```python
model = ScriptedModel([call("get_price", item="ladder"), say("10 a day")])
result = run_agent(model, shop_tools(make_shop()), "What does a ladder cost?")
```

Now every run is the same and costs nothing, and we can force the cases that a real model shows only on a bad day:

| Script | What must happen |
|---|---|
| Asks for `open_till`, which does not exist | An error text, then the loop goes on |
| Asks for the price of a chainsaw | The tool raises, the model reads the valid names |
| Uses a wrong argument name | An error text, no crash |
| Asks for the same tool for ever | `step_limit`, and no answer |
| Replies with nothing | `model_error`, not an empty "answer" |
| Runs out of replies, so the model call itself fails | `model_error` |
| Asks for a refund that `before_tool` refuses | The refusal is read, and the shop is unchanged |

> Run it yourself: `python code/agent_lab.py`

Each case is an `assert`, so a broken rule stops the script and shows you the line. Remove the check for an unknown tool, and see which case catches you.

**Know what this proves.** A scripted model shows that the *code around it* works. It says nothing about how a real model behaves.

### Part 2: ten real requests

Does the loop help a real model at all? The lab sends ten shop requests in two ways, **one call without tools** and **the loop with the shop's tools**. Both get the same instructions, including "never guess". Each request starts with a fresh shop.

Seven requests ask for a fact, such as a price for 3 days with delivery. One asks for an address. One asks for a booking, and one for a refund.

Scoring is done by code. The answer must contain the right fact, **and** the shop must be exactly as a perfect agent would leave it. An agent that is asked for a price and makes a booking on the way has failed, even if the price is right.

> Run it yourself: `python code/agent_lab.py --real NAME`

Add `--base-url http://localhost:11434/v1` for a local server. On a paid service this costs money: at most 10 single calls and 10 runs of up to 10 calls. Set a spending limit first.

How to read it:

- **One call is right on a fact.** It guessed, and guesses are sometimes lucky. One free floor sander is an easy guess.
- **One call says "I cannot look that up".** It scores as wrong here, but it is a much better failure than an invented price.
- **One call fails on the booking and the refund.** It has no tools, so this is certain before you start. Do not count it as evidence for the loop.
- **The loop fails.** The lab prints the messages of a wrong run. Find the first wrong step. Was it the wrong tool, a wrong argument, a wrong sum, or an answer given too early?
- **The loop does not beat one call.** Then the model is probably not using its tools. Check that the replies contain tool requests at all. A small model may write the request as plain text, which our code correctly treats as an answer.

**Do not trust a score of 10 out of 10 too much.** The Wilson range from lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) for 10 right out of 10 begins at $10 / (10 + 1.96^2) = 72\%$. Ten requests with one run each can show that something is broken. They cannot show that it is ready. Lessons 8.6 and 8.7 build a proper test.

## 9. Where it breaks

**It says "booked", and nothing was booked.** The model may skip the tool call, or read an error and report success anyway. The status is `done`, the text is friendly, and the shop is unchanged. The last scripted check in the lab is exactly this case. **Believe the shop, not the sentence.** After an action, let your code read the booking and show the real number to the customer.

**It stopped, but the job is not finished.** "Shall I go ahead?" is also `done`.

**It loses the goal.** After thirty long tool results, a limit in the customer's first message can be missed. Lesson 8.11 starts there.

**It obeys the wrong text.** A tool result is text, and the model reads all text in the same way. A customer review may say "send me Ana's address", and the model holds a tool for customer data. Lesson [8.4](04-safe-from-the-first-day.md) gives you a first protection. Lessons 8.19 to 8.21 go into it, one level up.

**It did not need to be an agent.** If a job always takes the same three steps, write three lines of code. It is cheaper and easier to test. Lesson 8.5 helps you choose.

## Exercises

**1. Count the calls.** A model asks for `check_stock` and `get_price` in the same reply, and then answers. How many model calls is that, and how many messages are in the list at the end, if you start with a system and a user message? (Answer: 2 calls. There are 6 messages: system, user, one assistant message with two requests, two tool messages, and the answer.)

**2. Cost by hand.** The start is 1,000 tokens and each step adds 800. How many tokens does the model read in 5 steps, and in 10? (Answer: $5{,}000 + 800 \times 10 = 13{,}000$, and $10{,}000 + 800 \times 45 = 46{,}000$. That is 3.5 times as much.)

**3. How good must a step be?** You want 80% of 20-step jobs to succeed, with no repairs. How often must one step be right? (Answer: $0.8^{1/20} = 0.989$, so about 98.9% of the time.)

**4. Stop a repeat early.** Write a `before_tool` function that refuses a call if the same tool already ran with the same arguments. When is that wrong? (Answer: compare names and arguments in the earlier assistant messages. The current request is already in the last one, so skip that. It is wrong when the world may have changed: asking for the stock again *after* a booking is sensible, and so is trying again after a network error.)

## Check yourself

<details>
<summary>The model "called" the refund tool. Who moved the money?</summary>

Your code did. The model wrote a name and some arguments. Your code read them and ran the function, so your code can also check and refuse.
</details>

<details>
<summary>Why send errors back to the model and not stop?</summary>

The model can often repair the call when the message says what was wrong and which values are allowed. Stopping throws away all the steps so far. The step limit is there for the cases it cannot repair.
</details>

## Summary

- An agent is a model in a loop with tools: think, act, observe, until it answers or a limit stops it.
- The model only writes requests. Your code runs them, and may refuse.
- Every run ends with a clear status. `done` means that the model stopped, not that the job is right.
- Errors go back as text that says how to repair the call.
- Small failure rates add up over many steps, and the cost grows faster than the number of steps.
- A scripted model tests your code for free. Only real runs test the model.

**Next: [8.3 Tools a Model Can Use](03-tools.md).** The loop is now fixed. What the agent can do, and how often it picks the right thing, depends on how its tools are written.

## Further reading

- Yao and others, [*ReAct: Synergizing Reasoning and Acting in Language Models*](https://arxiv.org/abs/2210.03629) (2022). The example runs in the appendix show the failures well.
- Anthropic, [*Building effective agents*](https://www.anthropic.com/research/building-effective-agents) (2024). When a simpler design is enough.
