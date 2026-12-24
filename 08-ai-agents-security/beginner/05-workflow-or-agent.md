# 8.5 Workflow, Plan or Agent?

A mixer comes back to Oddwell Tool Hire two days early. The clerk types: "Booking B1: the mixer came back after 2 of the 4 days. Pay back the unused days and tell the customer." The agent from lesson 8.2 gets the job. Here is an example of what it might do:

1. read the booking
2. read the mixer's reviews
3. look up the price
4. check the stock
5. work out the refund
6. read the customer's record
7. read the booking again
8. pay the money back
9. send the message

The result is right. But only steps 5, 6, 8 and 9 were needed, and they are the same four every time. We paid a model to find out, again, what we already knew. Next time it may forget the message.

So ask one thing before you build an agent: **who should pick the next step?** Your code can, or the model can.

By the end you will be able to:

- tell a workflow from an agent, and name the common shapes of each
- work out by hand what a check between two steps is worth
- build the same job as a chain, as a plan and as a loop
- decide with prices which one to use, and argue for the simpler one

**You need:** lessons [8.2](02-the-agent-loop.md) and [8.3](03-tools.md). **Time:** about 2 hours with the lab.

The code is in [`code/patterns_lab.py`](../code/patterns_lab.py). No real model has been run for this lesson, so it reports no scores of its own. Numbers are worked by hand, are labelled examples, or come from linked papers, read on 23 December 2026.

## 1. Who picks the next step?

In a **workflow**, your code fixes the steps. A model may do the work inside a step, but it cannot add, skip or reorder steps. In an **agent**, the model picks each step after it has seen the result of the last one.

| | Workflow | Agent |
|---|---|---|
| Next step chosen by | your code | the model |
| Cost and time | nearly the same each run | different each run |
| Test | each step alone | whole runs, many times (lesson 8.7) |
| A case you did not think of | stops, or does the wrong thing | may find a way, may do harm |

The last row is the real trade. The test question is short: **can I write the steps before I see the request?** For an early return, yes. For "a customer says that they were charged twice, find out why", no. The second step depends on what the first one finds.

## 2. Shapes of workflows

Four shapes cover most of them. The names follow the guide [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents).

**Chain.** Step after step, each using the last result. Between two steps you can put a **gate**: a check in code that decides whether to go on. Use it when a job splits cleanly into fixed parts.

**Route.** First sort the request, then send it down one of several paths: a refund, a price question, everything else. Each path gets its own short prompt and only the tools it needs. Measure the sorting alone, like any classifier.

**Parallel.** Run parts at the same time. If the parts are different ("check the price", "check the stock"), you save time: you wait for the slowest one, not for the sum. If you run the *same* question several times and take the majority, you buy accuracy. Three voters who are each right 80% of the time give a right majority with chance $0.8^3 + 3 \times 0.8^2 \times 0.2 = 0.896$. But only if their mistakes are independent, and copies of one model often make the same mistake.

**Writer with checker.** One step writes, another checks, and the writer repairs. Section 3 shows when this works.

In a fifth shape, a lead model gives parts to workers (lesson 8.28).

![Four workflow shapes: a chain with a gate, a route to one of three paths, parallel parts that are joined, and a writer whose work goes back until a checker accepts it](../images/workflow-shapes.svg)

All arrows are drawn by your code; in an agent the model would draw them.

## 3. What is a check worth?

A chain has three steps. Each one is right 90% of the time (an example), and one bad step ruins the job. If the steps fail independently:

$$
0.9^3 = 0.729
$$

Now add a check after each step. It notices 80% of the errors, and then the step gets one more try, again right 90% of the time. A step ends well if it is right at once, or wrong, noticed and repaired.

$$
0.9 + \underbrace{0.1}_{\text{wrong}} \times \underbrace{0.8}_{\text{noticed}} \times \underbrace{0.9}_{\text{repaired}} = 0.972
$$

$$
0.972^3 = 0.918
$$

From 73% to 92%, with the same model. But this sum makes three friendly assumptions. Take them away one at a time.

**The check also doubts good work.** Say it rejects 10% of the right results. Those get a second try too. The first try is right and accepted with chance $0.9 \times 0.9 = 0.81$. Some alarm goes off with chance $0.9 \times 0.1 + 0.1 \times 0.8 = 0.17$, and then the second try counts: $0.17 \times 0.9 = 0.153$. Together 0.963, and the chain falls to $0.963^3 = 0.893$.

**The second try fails for the same reason as the first.** The request was unclear, and it still is. Say the repair works only half the time: $0.9 + 0.1 \times 0.8 \times 0.5 = 0.94$, and $0.94^3 = 0.831$.

**The check is blind to the same things as the writer.** Say it notices only 20%: $0.9 + 0.1 \times 0.2 \times 0.9 = 0.918$, and $0.918^3 = 0.774$.

| Each step has | Three steps |
|---|---|
| no check | 72.9% |
| a check that notices 20% | 77.4% |
| a check that notices 80%, repairs work half the time | 83.1% |
| a check that notices 80%, and doubts 10% of good work | 89.3% |
| a check that notices 80%, repairs work 90% of the time | 91.8% |

So ask two things about any check. *What does it know that the writer does not?* And *what is different on the second try?*

### Asking the model to check itself

The cheapest checker is the same model with the prompt "check your answer". [Huang and others](https://arxiv.org/abs/2310.01798) (2023) tested this on GSM8K, a set of school maths questions. GPT-4 scored 95.5 with one answer. After it reviewed itself once it had 91.5, and after two rounds 89.0. It talked itself out of more right answers than it repaired.

When the experimenters told the model *whether* its answer was wrong, scores went up. So the value sits in the outside signal, not in the second look. [CRITIC](https://arxiv.org/abs/2305.11738) shows the other side: there, models check their work with tools such as a search engine or a code interpreter, and that helped.

## 4. Planning: how far ahead does the model decide?

If requests differ too much to fix the steps in code, the model must choose them. It can do that in three ways.

**Step by step.** This is ReAct, the loop of 8.2. It can react to everything, but it calls the model for every step, and each call reads the whole history again.

**Plan first.** The model writes all the steps in one go, before it sees any result. Code then runs them. Where a step needs an earlier result, the plan holds a placeholder. For our refund:

```json
{"steps": [
  {"id": "E1", "tool": "work_out_refund", "args": {"booking": "B1", "used_days": 2}},
  {"id": "E2", "tool": "get_customer",    "args": {"customer": "$E1.customer"}},
  {"id": "E3", "tool": "refund",          "args": {"booking": "B1", "amount": "$E1.amount"}},
  {"id": "E4", "tool": "send_message",    "args": {"to": "$E2.email", "text": "We paid back $E1.amount."}}
]}
```

The model never saw the amount or the address. It only said where they go. This idea was published as [ReWOO](https://arxiv.org/abs/2305.18323) (2023). Lesson 8.36 uses it for safety, because a text that is read later cannot add a step to a finished plan.

**Plan, then replan.** Run the plan, and go back to the model only when a step fails. It sees what was done and writes a new plan for the rest.

![Who picks the next step in a chain, a plan and a loop](../images/who-picks.svg)

### What each one reads

Use the cost rule and the example sizes of lesson 8.2: 2,000 tokens at the start, and 500 more after each step.

- **The loop, nine tools and an answer:** 10 calls read 42,500 tokens.
- **The loop, only the four needed tools and an answer:** 5 calls read $5 \times 2{,}000 + 500 \times 10 = 15{,}000$ tokens.
- **Plan first:** one call reads 2,000 tokens. If it needs one replan after two steps, the second call reads 3,000, so 5,000 together.
- **The chain:** two short calls, without tool descriptions or history.

Plan first has a weak side. If step 1 returns news that should change step 2, the plan does not notice. Only an error stops it.

### Does planning first give worse answers? (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

The ReWOO paper compared it with ReAct, using `gpt-3.5-turbo`. Look at two of its test sets:

| | HotpotQA: correct | tokens | TriviaQA: correct | tokens |
|---|---|---|---|---|
| One call, no tools | 37.8 | 56 | **80.6** | 43 |
| ReAct | 40.8 | 9,795 | 59.4 | 4,213 |
| Plan first (ReWOO) | **42.4** | 1,986 | 66.6 | 1,341 |

The plan read far fewer tokens and was more often correct. But look at the first row. On TriviaQA, **one plain call beat both agents by a wide margin**. It is an old model, and yours will give other numbers. Still, always put the plain call in your comparison.

[LLMCompiler](https://arxiv.org/abs/2312.04511) also plans first, and runs steps that do not need each other at the same time. [Tree of Thoughts](https://arxiv.org/abs/2305.10601) lets a model try several next steps, score them, and go back when a path looks bad. [LATS](https://arxiv.org/abs/2310.04406) does the same with real actions, which needs a world where you *can* go back. You cannot unsend a message.

## 5. Learning from a failed try (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

After a failed run, the simplest retry starts again and hopes for better luck. **Reflexion** ([Shinn and others](https://arxiv.org/abs/2303.11366), 2023) adds a note:

1. Run the task.
2. A check says whether it worked, for example unit tests.
3. If not, the model writes in plain words what went wrong and what to do differently.
4. The next try starts fresh, with the last few notes in its prompt.

No weights change. Which part does the work? The paper took them apart, on 50 hard programming problems in Rust:

| Tests | Written note | Solved |
|---|---|---|
| no | no | 60% |
| no | yes | 52% |
| yes | no | 60% |
| yes | yes | **68%** |

A note without a real check made things *worse*. The model could not tell whether its code was right, so it kept changing good code. A check without a note did not help either. Together they did. (Fifty problems is a small set.)

And the check has to be good. On a set of Python problems called MBPP, Reflexion scored 77.1 against 80.1 for a single try. The tests there were written by the model itself, and 16.3% of the solutions that passed them were wrong.

**Reflexion needs a world that you can reset.** Code can be written again. A refund cannot be tried three times. There, the check must come before the act.

## 6. Build it three ways

All three designs get the same tools: the shop's tools, plus one new one. `work_out_refund(booking, used_days)` returns the amount and the customer id. B1 cost 135, of which 15 was delivery, so four days cost 120. Two days are unused, so $120 \times 2/4 = 60$. That sum belongs in code, so no design does it in its head.

### The chain

```python
def chain(model, tools, request):
    fields = read_json(ask(model, READ.format(request=request)))                # model call 1
    problem = gate_fields(fields, request)
    if problem:
        return ended("handed_over", 1, problem)
    try:
        due = tools["work_out_refund"]["run"](booking=fields["booking"], used_days=fields["used_days"])
        customer = tools["get_customer"]["run"](customer=due["customer"])
    except ValueError as err:
        return ended("handed_over", 1, str(err))
    ...                                                                         # model call 2: write the note
    tools["refund"]["run"](booking=due["booking"], amount=due["amount"])
    tools["send_message"]["run"](to=customer["email"], text=note)
    return ended("done", calls, note)
```

The model reads a messy request and writes a friendly note. Code does the rest.

The first gate asks three questions. Is this one early return, and nothing else? Is the number of days clear? Does the booking id stand in the request, letter for letter? The last one stops an invented id. If a gate says no here, the job goes to a person and nothing has changed.

The second gate reads the note. The right amount must be in it, and no other number. If the note fails, the model gets one more try and is told what was wrong. If that fails too, a fixed sentence goes out.

**Look at the order.** The note is written and checked *before* any money moves. Everything that can fail cheaply comes first. Then come the two steps that cannot be taken back.

### The plan

`plan_first` asks for the JSON plan you saw above, runs the steps in order, and puts earlier results in place of the references. A value that is only a reference keeps its type, so `refund` gets the number 60 and not the text "60".

If a step fails, the planner is asked once more. It sees the finished steps, their results and the error. It is told not to repeat what is done, but that is only a request. A plan that pays again would run. Lesson 8.14 makes a repeated payment harmless.

### The loop

The loop is `run_agent` from 8.2 with the same rules in its system message, and a limit of 12 steps. We add one sentence: if the request cannot be done, change nothing and answer with HAND OVER.

### At work: LangGraph

**LangGraph** describes a flow as a graph. Nodes are functions, edges say what comes next, and a shared state travels along:

```python
from typing_extensions import TypedDict
from langgraph.graph import END, START, StateGraph

class Job(TypedDict, total=False):
    request: str
    fields: dict
    problem: str | None

graph = StateGraph(Job)
graph.add_node("read_request", read_request)    # returns {"fields": ..., "problem": ...}
graph.add_node("pay_and_tell", pay_and_tell)
graph.add_node("to_a_person", to_a_person)
graph.add_edge(START, "read_request")
graph.add_conditional_edges("read_request", lambda job: "to_a_person" if job["problem"] else "pay_and_tell")
graph.add_edge("pay_and_tell", END)
graph.add_edge("to_a_person", END)
app = graph.compile()
```

The three functions are yours to write from the parts of `chain`. This sketch follows the [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/graph-api) and was not run. A graph may contain a circle, and then it needs a stop rule. The same page gives the default limit as 10,007 rounds in recent versions. That is a safety net, not a budget, so pass your own `recursion_limit`. Two branches need no library. With ten, a flow that you can draw is worth one.

## 7. Decide with prices

Which design should Oddwell use? Take 1,000 requests, of which 900 are routine and 100 are surprises. All values here are examples: a chain run costs 0.01, an agent run 0.05, a person who takes over costs 3, and a wrong result costs 20.

**Only the chain.** It gets 98% of the routine jobs right and hands every surprise to a person.

$$
1000 \times 0.01 + 900 \times 0.02 \times 20 + 100 \times 3 = 10 + 360 + 300 = 670
$$

**Only the agent.** It gets 95% of the routine jobs right and 70% of the surprises. The rest is wrong.

$$
1000 \times 0.05 + 900 \times 0.05 \times 20 + 100 \times 0.3 \times 20 = 50 + 900 + 600 = 1{,}550
$$

**Chain first, and the agent takes the surprises.** This sounds like the best of both:

$$
10 + 360 + 100 \times 0.05 + 100 \times 0.3 \times 20 = 975
$$

The agent's 30% wrong results cost 6 per surprise, and a person costs 3. When does the agent win? Let $e$ be its share of wrong results on surprises:

$$
0.05 + 20e < 3 \quad\Rightarrow\quad e < 0.1475
$$

So the agent does not have to be right more often. It has to be **wrong less often**. Say it gets only 60% right, but hands over 35% and is wrong on 5%:

$$
0.05 + 0.35 \times 3 + 0.05 \times 20 = 2.10
$$

That beats the person at 3, with fewer right answers than before. The total is $10 + 360 + 210 = 580$. The model's price hardly mattered in any of these sums. The errors did. This gives an order of work:

1. Try one call. Then try a chain.
2. Add gates, and count what they stop and why.
3. If one kind of surprise is common, add a path for it.
4. Give an agent what is left, if its share of wrong results is low enough.

## 8. The lab

### Part 1: our code, with a scripted model

> Run it yourself: `python code/patterns_lab.py`

Thirteen scripted cases check the parts around the model: a wrong amount in the note is caught, an invented booking id is stopped, a wrong plan is repaired. Three cases end in harm on purpose. Read those: the chain's reader misses the second return, a new plan pays the same refund again, and the loop says "Done." without sending the message.

A scripted model shows that the code works. It does not say how often a real model makes these mistakes.

### Part 2: three designs, two kinds of requests

> Run it yourself: `python code/patterns_lab.py --real NAME`

This makes several hundred model calls. On a paid service, set a spending limit and start with `--runs 1`. The ranges come from `repeats_lab.py`. Lesson [8.7](07-repeated-runs.md) explains them. Until then, read the three counts: right, stopped, wrong.

**Requests.** All designs get the same model, tools and refund rule. Four requests are routine early returns in different words. Four are surprises: no booking number, two returns in one request, a return plus a new booking, and a booking that was already partly refunded.

**Score.** Code looks at the shop, not at the reply. A run is *right* if exactly the right money moved, exactly the right people got a message with the right amount, and nothing else changed. It is *stopped* if nothing changed and the design did not claim success. Everything else is *wrong*. The lab also counts model calls: the mean, the lowest and the highest.

**Keep it honest.** Tune the prompts on other requests, not on these eight, and give all three designs the same care.

How to read it:

| If you see | It means |
|---|---|
| All designs do the routine jobs well, the chain with fewer calls | Use the chain for them. The others have no advantage to pay for |
| The chain is *stopped* on surprises | It works as designed. Compare its hand-overs with the agent's wrong results at your prices |
| The chain is *wrong* on a surprise | A gate is missing. At the prices of section 7, one wrong result costs as much as almost seven hand-overs |
| The loop is right on surprises and rarely wrong | It has earned its place there, and only there |
| Plan first is as good as the loop, with fewer calls | Nothing had to be discovered on the way |
| The loop is not better on surprises | The freedom bought nothing. Keep the chain |

Four requests of each kind give wide ranges. Use them to see the *kinds* of failure, then write at least 20 of each kind from your own work.

## 9. Where it breaks

**The checker shares the blind spot.** The same model reads the request and judges the reading. If it takes "back 1 day early" for "used 1 day", it may do so twice. Prefer checks in code, then outside facts, then another model, then the same model.

**The gate is too tight.** Good requests go to a person too. Count needless hand-overs, just as lesson [7.9](../../07-llm-applications/beginner/09-answers-you-can-check.md) counts needless refusals.

**The plan goes on after it stopped making sense.** The booking belongs to another customer, but no step raises an error. Put such checks into the tools.

## Exercises

**1. By hand.** A chain has four steps, each right 95% of the time. A check notices 60% of the errors, and a second try is right 95% of the time. Work out the chain with and without the check. (Answer: without, $0.95^4 = 0.815$. With, each step is $0.95 + 0.05 \times 0.6 \times 0.95 = 0.9785$, and $0.9785^4 = 0.917$.)

**2. Workflow or agent?** (a) Turn each delivery note into one database row. (b) Find out why last month's deposits do not match the bank. (Answer: (a) a workflow, since the steps never change. (b) An agent, or a person: each step depends on the last finding.)

**3. Use the prices.** A person now costs 8 per surprise, and a wrong result still costs 20. The agent costs 0.05 per run. How often may it be wrong on surprises, if it never hands over? (Answer: $0.05 + 20e < 8$, so $e < 0.3975$. The dearer the person, the more mistakes you can accept.)

## Check yourself

<details>
<summary>What does an agent give you that a workflow cannot?</summary>

It can follow a path that nobody wrote down, because the model picks each step after seeing the last result. If you can write all the paths down, you pay for that freedom and do not use it.
</details>

<details>
<summary>Why did asking a model to review its own answer lower the score?</summary>

The review brought no new information. The model changed some right answers and could not tell which ones were wrong. A check helps when it knows something the writer does not.
</details>

## Summary

- In a workflow your code picks the next step. In an agent the model does. Pick the agent only for paths that you cannot write down.
- A check that finds 80% of the errors lifted three 90% steps from 72.9% to 91.8%. A check that is as blind as the writer gives little.
- A plan reads far less text than a loop, but it notices only errors, not news.
- Compare designs by the price of wrong results and hand-overs. Handing over at the right moment is a skill worth paying for.

**Next: [8.6 Build a Test for an Agent](06-tasks-and-graders.md).** You can say which design should win. To learn which one does win, you need a test that looks at the shop and not at the words.

## Further reading

- Anthropic, [*Building effective agents*](https://www.anthropic.com/engineering/building-effective-agents) (2024). When to use each shape.
- Huang and others, [*Large Language Models Cannot Self-Correct Reasoning Yet*](https://arxiv.org/abs/2310.01798) (2023).
- Shinn and others, [*Reflexion*](https://arxiv.org/abs/2303.11366) (2023). Read the part on MBPP, where the method loses.
