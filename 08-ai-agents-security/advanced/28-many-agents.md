# 8.28 One Agent or Many?

Ben writes to Oddwell Tool Hire:

> Can I have the floor sander for three days, delivered? I can spend 80 at most.

The shop has a team of three agents. A researcher looks things up, a writer drafts the reply, a reviewer checks it.

- **Researcher:** "Floor sander: 1 in stock, 25 a day, delivery 15."
- **Writer:** "Good news, Ben! It is free. Three days with delivery cost 90."
- **Reviewer:** checks the sum, $3 \times 25 + 15 = 90$. Correct. Friendly tone. Approved.

Nobody made a mistake in the job they were given, and the reply is still wrong for Ben. His limit of 80 was in the first message. The researcher saw it and did not pass it on, because it was not a fact about the sander. After that first handoff, no agent could know that something was missing.

One agent would have had Ben's message in front of it all the time.

By the end you will be able to:

- choose between calling another agent as a tool and handing the conversation over
- work out when splitting saves tokens and when it wastes them
- write a brief and a report that do not lose the limits
- compare one agent with many fairly, at the same token budget

**You need:** lessons [8.2](../beginner/02-the-agent-loop.md) and [8.11](../intermediate/11-context.md). **Time:** about 2 hours with the lab.

The code is [`code/many_agents_lab.py`](../code/many_agents_lab.py). By default it uses scripted models that read without mistakes. That shows what the *designs* cost. It says nothing about how well a real model does.

## 1. What a second agent can give you

An "agent" here is one run of the loop with its own message list. A second agent means a second message list. All gains and losses come from that. A role such as "you are an expert reviewer" is only a line in a prompt, and one agent can have that too.

There are three honest reasons to split:

1. **The context is too full.** One agent has read 60 pages, and page 3 no longer has much influence. A worker reads its 15 pages, reports three lines, and its message list is thrown away.
2. **It takes too long.** Four independent jobs can run at the same time.
3. **The rights must differ.** One agent may read strangers' text, and another may move money. This is a security reason, and [lesson 8.36](36-secure-designs.md) is about it.

And there are three prices:

1. **The handoff loses things**, as Ben saw.
2. **Every worker starts from nothing.** It reads the same rules and finds the same files as the others.
3. **There is more to go wrong**, and a mistake in one agent arrives in the next as a fact.

## 2. As a tool, or a handover?

![Agent as a tool, and handover](../images/tool-or-handover.svg)

**Agent as a tool.** A lead agent calls a worker like any other tool and gets a result back. The lead still has the whole request, and it talks to the customer. If the worker fails, the lead sees an error and can react.

**Handover.** Control moves. "I am passing you to our repair desk." The second agent now owns the conversation. The first one is finished.

| Question | As a tool | Handover |
|---|---|---|
| Who answers the customer? | The lead | The new agent |
| What does the second agent see? | Only the brief | Often the whole conversation |
| Who notices a bad result? | The lead can | Nobody, unless you add a check |

What moves in a handover depends on the library, so look it up. In the OpenAI Agents SDK, for example, a handover is shown to the model as a tool named like `transfer_to_refund_agent`, and [the new agent sees the entire conversation so far](https://openai.github.io/openai-agents-python/handoffs/) unless you set a filter (read on 23 December 2026). That protects Ben's limit. It also passes on everything else, including private data and text from strangers.

Start with the agent as a tool. There is one place where everything comes together, and one place to test.

## 3. The cost, by hand

Lesson 8.2 gave us a rule. The model reads the whole history again at every step. With a start of 2,000 tokens that grows by 500 per step, $n$ steps read

$$
T(n) = 2000\,n + 500 \times \frac{n(n-1)}{2}
$$

Take a job of 20 steps. As before, these are example sizes, with no price reduction for cached tokens.

**One agent:** $T(20) = 40{,}000 + 95{,}000 = 135{,}000$ tokens.

**A team:** four workers do 5 steps each, and a lead needs 3. One worker reads $T(5) = 10{,}000 + 5{,}000 = 15{,}000$, and the lead reads $T(3) = 6{,}000 + 1{,}500 = 7{,}500$:

$$
4 \times 15{,}000 + 7{,}500 = 67{,}500
$$

Half the tokens for the same 20 steps of work. The reason is the $n^2$ inside $T(n)$: four short histories are cheaper than one long one.

So why do teams have a name for being expensive? Because workers rarely need only their share. Say each one first spends 5 extra steps on getting its bearings: reading the rules, finding the files, learning what the job is about. Then a worker needs 10 steps, and $T(10) = 20{,}000 + 22{,}500 = 42{,}500$:

$$
4 \times 42{,}500 + 7{,}500 = 177{,}500
$$

Now the team costs a third more than one agent. Where is the turning point?

| Extra steps per worker | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Team, tokens | 67,500 | 85,500 | 105,500 | 127,500 | 151,500 | 177,500 |

One agent costs 135,000, so the team stops paying off between 3 and 4 extra steps. A worker with 5 useful steps can afford about 3 steps of orientation, and no more. That is why a good brief matters: a fact in it can save each worker a step.

**And time?** If every step takes equally long and the workers run side by side, the team waits for the longest worker plus the lead: $5 + 3 = 8$ steps instead of 20. With the extra steps it is $10 + 3 = 13$. So a team can cost more and still be faster. Decide beforehand which one you are buying.

Published numbers point the same way. Anthropic [wrote](https://www.anthropic.com/engineering/multi-agent-research-system) in 2025 that its agents use about 4 times as many tokens as a chat, and its multi-agent systems about 15 times as many. On its own research test, the multi-agent version did 90.2% better than one agent. The two were not held to the same number of tokens, and the post itself says that token use explains 80% of the differences on another test, BrowseComp. So part of such a gain may simply be more reading (section 7).

## 4. Reading in parallel, writing in parallel

Four workers read four manuals. If one goes wrong, you lose one part, and the other three are still good. **Reading splits well.**

Now let two workers *act*. There is one floor sander left. Follow the order of events:

| Time | Worker for Ana | Worker for Ben | Stock |
|---|---|---|---|
| 1 | `check_stock` gives 1 | | 1 |
| 2 | | `check_stock` gives 1 | 1 |
| 3 | tells Ana "yes, it is free" | | 1 |
| 4 | | tells Ben "yes, it is free" | 1 |
| 5 | `create_booking` works | | 0 |
| 6 | | `create_booking` fails | 0 |

Both did what a careful single agent does. The shop's tool stopped the double booking, but nothing can take back the promise to Ben.

The same thing happens with text and code. One worker writes the introduction for beginners, the other writes the rest for experts. One renames a function while the other still calls the old name. Every action contains small decisions, and the other workers cannot see them.

[CooperBench](https://arxiv.org/abs/2601.13295) (2026) measured this for coding agents. On more than 600 tasks, two agents that each built one feature had on average 30% lower success than one agent that built both. They could talk to each other. The authors describe messages that were vague, badly timed and wrong, and agents that did not keep their promises.

The rule that follows:

> **Many may read. One writes.**

If several really must write, give each its own area that nobody else touches, such as its own files or its own booking. Then one owner joins the parts and tests them.

## 5. The brief, the record and the report

Back to Ben. "Always pass on the limits" in the researcher's prompt would help, sometimes. But copying is a job for code.

### The record

We keep one written record per request, outside every agent:

```python
record = {"request": "Can I have the floor sander ...", "limits": ["At most 80 in total."], "jobs": []}
```

Each job in it gets an id, a goal, a status and a report. When something goes wrong, this list tells you which job to look at. Put the limits in once, at the start, and check them against the customer's words.

### The brief

The lead chooses the goal and the inputs. The code adds the rest:

```python
def write_brief(record, goal, inputs):
    return "\n".join([
        f"Goal: {goal}",
        f"Inputs: {', '.join(inputs)}",
        f"The customer's own words: {record['request']}",
        f"Limits: {' '.join(record['limits']) or 'none'}",
        'Reply with JSON only: {"found": true or false, "answer": "...", "evidence": ["document, page"], '
        '"notes": "anything you read that could change the final answer, or an empty text"}'])
```

The lead can no longer lose the limit, because the limit never passes through the lead. The worker may still *ignore* it. That needs a check at the end (section 6). The customer's own words are there because the lead's version is already a summary, and summaries drop things.

### The report

A free text such as "I looked into it and all seems fine" cannot be checked. So the report has fields, and code looks at them before the lead does:

- `found` lets a worker say "not there". Without it, a worker with nothing to report will often write something that sounds good.
- `evidence` names the page. The lead, or a script, can open it.
- `notes` is for what nobody asked about. We will see in the lab why this field exists.

### The worker as a tool

Now the worker itself. It is `run_agent` inside a tool:

```python
def ask_worker(goal, inputs):
    job = {"id": f"J{len(record['jobs']) + 1}", "goal": goal, "inputs": inputs, "status": "working"}
    record["jobs"].append(job)
    result = run_agent(model, tools, write_brief(record, goal, inputs), system=WORKER, max_steps=max_steps)
    if result["status"] != "done":
        job["status"] = "stopped"
        raise ValueError(f"{job['id']} stopped ({result['status']}). It found nothing you can use.")
    job["report"], problems = check_report(result["answer"])
    if problems:
        job["status"] = "bad report"
        raise ValueError(f"{job['id']} sent a bad report. {' '.join(problems)}")
    job["status"] = "done" if job["report"]["found"] else "not found"
    return json.dumps({"job": job["id"], **job["report"]})
```

The loop of 8.2 turns a `ValueError` into a message that starts with `Error:`. So the lead sees a clear failure. The worker's toolbox has no `ask_worker`, so workers cannot start workers of their own.

Our loop runs the calls of one reply one after another. To save time as well as tokens, run them side by side, for example with a thread pool. Do that only for workers that read.

### No lead: a shared list of tasks

In the design above, the lead hands out every job. With many workers and hundreds of jobs, the lead itself becomes the crowded context. The other design has no lead. All jobs stand on one **shared list**, and each worker takes the next free one. This is often called a **swarm**.

![Left, a lead sends briefs to three workers and receives their reports. Right, four workers take jobs from one shared list, and a test decides when a job is done](../images/team-shapes.svg)

On the left everything passes through one context, on the right through one list.

Section 4 shows what goes wrong first: two workers look at the list, both see that job 7 is free, and both start it. Looking and taking must be *one* step. On one machine, the file system can do it:

```python
def claim(folder, job, worker):
    try:
        with open(f"{folder}/{job}.claim", "x") as f:      # "x" fails if the file exists
            f.write(worker)
        return True
    except FileExistsError:
        return False
```

Two workers may call this at the same moment, and exactly one gets `True`. In a database, an `UPDATE` that changes the row only if it is still free does the same.

The list needs four more things:

- **What must be done first.** A job is offered only when the jobs it depends on are finished.
- **An end to every claim.** A worker that dies leaves its claim behind, and the job is stuck for ever. Store the time of the claim, and free the job after a limit. The old worker may still be alive, so its late result must be refused.
- **A check that decides "done".** The worker does not decide this. For code, the tests do.
- **Notes for the next worker**, in a file: what was tried and what failed.

**A published case.** In 2026 Anthropic [described](https://www.anthropic.com/engineering/building-c-compiler) 16 agents that wrote a C compiler without a lead. Each claimed a task by writing a file into a shared folder, and git made the second of two equal claims fail. It took nearly 2,000 sessions, two weeks and just under 20,000 dollars, for about 100,000 lines of code.

The most useful part is where it stopped working. While many separate tests were failing, 16 agents had 16 things to do. Then came one large job, building the Linux kernel. All of them met the same bug, repaired it in their own way, and overwrote each other. More agents did not help until the author split the job: most files were built with an existing compiler, and only the rest with the new one, so each agent could look for a different bug.

So count the jobs that are *ready*, not the jobs on the list. **If three jobs can start now, a fourth worker has nothing to do.** And a swarm without a test that says "done" only produces a lot of work quickly.

## 6. Who checks the result?

The reviewer in our story checked what it was given. It was never given the limit. So a checker needs **the original request and the evidence**, and not only the draft.

Use the cheapest check that can really fail:

1. **Code.** Is the total at most 80? Does the booking exist? Do the tests pass?
2. **Another look at the sources.** Open the page that the report names, and compare.
3. **Another model's opinion.** Last, because it is the weakest.

### Why three opinions are not three

Say one reviewer is right 80% of the time (an example value). Three reviewers vote. If their mistakes were independent, the majority would be right with chance

$$
0.8^3 + 3 \times 0.8^2 \times 0.2 = 0.512 + 0.384 = 0.896
$$

But three copies of one model learned the same things and fall for the same trick. Suppose that in half of the cases they simply all think alike, and are independent in the other half:

$$
0.5 \times 0.8 + 0.5 \times 0.896 = 0.848
$$

Most of the gain is gone, and you still pay three times. If they always think alike, the vote is worth exactly one reviewer: 0.8.

Is this real? [Kim et al.](https://arxiv.org/abs/2506.07962) (2025) compared more than 350 language models. On one leaderboard, when two models were both wrong, they gave the *same* wrong answer 60% of the time. Those were different models. Copies of one model have even less reason to disagree, so agreement among agents is weak evidence.

## 7. A fair comparison

Here is how to make a team look good: compare it with one agent that gets a quarter of the tokens.

[Tran and Kiela](https://arxiv.org/abs/2604.02460) (2026) gave both sides the same number of thinking tokens. On questions that need several steps of reasoning, one agent then matched or beat the teams. This is one kind of task, without long reading. Another study, [Towards a Science of Scaling Agent Systems](https://arxiv.org/abs/2512.08296) (2025), tried 260 set-ups on six agent tests. The results against one agent ran from +80.8% on a financial task that splits well to -70.0% on a planning task where each step depends on the last one. So do not ask "are teams better?" Ask "does *this* job split?"

A fair test has:

- **the same total budget** for all agents of a run together, the lead included
- the same model, tools and tasks
- a strong single agent, with the prompt tuned as carefully as the team's
- several runs per task, and a range over tasks ([lesson 8.7](../beginner/07-repeated-runs.md))
- the score per kind of job, because an average over both kinds hides the answer

In the lab, one `Meter` wraps every model. It adds up what all agents read and write, and stops the whole run when the budget is gone.

## 8. The lab

The world is a shelf of invented manuals. Each has three pages, and the useful fact is on the last one. There are two kinds of job:

- **Split:** "Which of these four machines stay under 85 dB?" Four manuals that have nothing to do with each other.
- **Chain:** "Start with the floor sander. Its manual names a linked machine, whose manual names the next. Follow 3 links. How loud is the last one?" There is also a trap that we planted: the *first* manual says that all printed noise levels are 3 dB too low.

Optional "house rules" pages must be read first by everyone who reads manuals. These are the extra steps of section 3.

Three designs run on both: one agent, a team whose workers report only what was asked, and a team whose workers also use `notes`.

> Run it yourself: `python code/many_agents_lab.py`

How to read it:

- **Tokens as the rules grow.** Find where the team stops being cheaper. Our formula says that there is such a point. Its place depends on the page sizes.
- **Tokens on the chain.** Each step waits for the last, so a team saves no *time*. Short histories can still save tokens. Check whether they do.
- **Right answers on the chain.** The worker who reads the first manual is asked for a noise level and a link. A worker that reports only those has seen the correction, and nobody else ever will. One agent still has the page in its history. We built this trap. It shows how such a loss happens, not how often.
- **The same budget.** At a very small budget every design fails, and at a large one tokens decide nothing. Look at the budgets in between.

With a real model you compare one agent and the team with notes, at the same budget:

> Run it yourself: `python code/many_agents_lab.py --real NAME --trials 5`

This makes 120 runs. Check your price first. For each kind of job, the script prints the difference in success, team minus one agent, with a range from `suite_range`.

| What you see | What it means |
|---|---|
| Range above zero on split jobs | The team helped here, at this budget. Check whether it still does at twice the budget |
| Range includes zero | No proof of a gain. Keep the one agent, which is easier to debug |
| Range below zero on chain jobs | The handoffs lose something. Read the records and find what |
| Both designs always right | The jobs are too easy, or the budget is too large. You have learned nothing about the choice |

With six jobs of each kind, expect wide ranges. The token counts are estimates from the number of characters: good enough to compare two designs, not for a bill.

## 9. When is a second agent justified?

Name the limit that one agent hit, with a number.

| Measured limit | A split may help | Try first |
|---|---|---|
| Success falls when the history grows long | Workers that read and report | Masking and summaries, lesson 8.11 |
| It takes too long, and the parts are independent | Workers side by side | Several tool calls in one reply |
| It picks wrong tools from a long list | A specialist with a few tools | Fewer and clearer tools, [lesson 8.3](../beginner/03-tools.md) |
| It must not hold two rights at once | Two agents with different rights | Nothing. This is a good reason by itself |

If you cannot fill in the first column, stay with one agent.

**Agents from another company.** **A2A** (Agent2Agent) is an open protocol for agents that run somewhere else. An agent publishes an *agent card*, a JSON file that says what it can do and how to reach it. You send it a *task*, which has a state such as working, input required, completed or failed, and results come back as *artifacts*. MCP ([lesson 8.10](../intermediate/10-mcp.md)) connects an agent to its tools, and A2A connects agents with each other. The [specification](https://a2a-protocol.org/latest/specification/) was at version 1.0.0 on 23 December 2026. It does not make the other agent's answer true: treat a report from outside as text from a stranger.

## 10. Where it breaks

**Two workers do the same job, or nobody does.** The lead's goals overlap or leave a gap. Compare the list of jobs in the record with the request, before any worker starts.

**A mistake becomes a fact.** A worker guesses, the lead repeats it without the "maybe", and the next worker builds on it. This is why reports carry evidence.

**It never ends.** The reviewer always finds something new. Limit the rounds, and share one budget.

**You cannot find the error.** The message that looks wrong is in one agent, and the cause is in another. A study of more than 1,600 recorded runs ([MAST](https://arxiv.org/abs/2503.13657), 2025) sorted failures of such systems into 14 kinds in three groups: how the system was designed, agents that work past each other, and checking the result. The second group cannot even exist when there is only one agent. [Lesson 8.8](../beginner/08-reading-traces.md) shows how to look for the first wrong step.

## Exercises

**1. By hand.** With the same sizes, a job takes 12 steps. Compare one agent with three workers of 4 steps plus a lead of 3. Then give each worker 3 extra steps.

**2. Repair it.** Write the record and one brief for Ben's request. Then write the check in code that would have stopped the wrong reply.

**3. Build.** Let the lead's workers run side by side with `concurrent.futures`. Which lines in `Meter` and in the record are no longer safe, and why?

**4. Harder.** Add a third kind of job in which the workers must *write*: two bookings that need the same last floor sander. Design it so that the shop is right at the end and nobody gets a false promise.

<details>
<summary>Answers</summary>

1. One agent: $T(12) = 24{,}000 + 33{,}000 = 57{,}000$. The team: $T(4) = 8{,}000 + 3{,}000 = 11{,}000$, so $3 \times 11{,}000 + 7{,}500 = 40{,}500$. With 3 extra steps: $T(7) = 14{,}000 + 10{,}500 = 24{,}500$, so $3 \times 24{,}500 + 7{,}500 = 81{,}000$. The team goes from cheaper to more expensive.
2. The limit is "at most 80 in total". The check: `days * per_day + delivery_fee <= 80`, here $90 \le 80$, which is false. The numbers must come from the tools, not from the draft.
3. `self.used += ...` reads and writes in two moves, so two threads can lose a count. Both can also pass the budget test before either adds its tokens. The job id is made from the length of a list that another thread may be changing. Use a lock around both.
4. One way: workers only prepare a booking, and one owner makes them in order. The customer is told only after `create_booking` has returned.
</details>

## Check yourself

<details>
<summary>Why can four workers use fewer tokens than one agent for the same steps?</summary>

Each step reads the whole history again, so the cost grows with the square of the length. Four short histories are cheaper than one long one, until the extra steps eat the gain.
</details>

<details>
<summary>A team beats one agent by 10 points. What do you ask first?</summary>

How many tokens each side used. Then the range, and the result per kind of job.
</details>

## Summary

- A second agent is a second message list. It saves space and time, and it loses what nobody passes on.
- Many may read. One writes.
- Let code carry the limits into every brief, and check every report before the lead sees it.
- Copies of one model share their mistakes. A check that is not a model is worth more than a vote.
- Compare at the same token budget. Add an agent only when you can name the measured limit it removes.

**Next: [8.29 Agents That Use a Screen](29-computer-use.md).** One agent or five, all of them need tools. Some software offers none. It has only a screen and a mouse.

## Further reading

- [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) (2025). A case where splitting fits, with a good section on what a brief needs.
- [CooperBench](https://arxiv.org/abs/2601.13295) (2026). What goes wrong when coding agents share the work.
- [Why Do Multi-Agent LLM Systems Fail?](https://arxiv.org/abs/2503.13657) (2025). Useful as a checklist when you read your own records.
