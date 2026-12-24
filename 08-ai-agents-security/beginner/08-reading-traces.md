# 8.8 Find the Step That Went Wrong

The booking agent ran 50 times and failed 20 times. You open one failed run and read the last message:

> The refund tool refuses to pay, so nothing was refunded.

So you look at the refund tool. You read its code and test it by hand. It works. You make its error message nicer and run everything again. Nothing improves.

Now scroll up. The customer asked to get back whatever was left on booking B1. At step 1 the agent looked up booking **B2**. It read a total of 30, looked at five other things, and at step 7 tried to pay back 30 on B1. Only 25 was left there, so the tool said no. The tool did its job. The mistake was six steps earlier, and nothing about it looked like an error.

By the end you will be able to:

- say what a trace must contain, and read one quickly
- find the first wrong step, and keep it apart from the last visible error
- turn a pile of failures into groups and counts, and choose the next repair from them
- test a suspected cause by replaying a run with one change (optional)

**You need:** lessons [8.2](02-the-agent-loop.md), [8.6](06-tasks-and-graders.md) and [8.7](07-repeated-runs.md). **Time:** about 2 hours, most of it reading.

The code is in [`code/traces_lab.py`](../code/traces_lab.py). No real model has been run for this lesson, so it reports no scores. The numbers are worked by hand or labelled as examples.

## 1. What a trace holds

A **trace** is the full record of one run, in order. For an agent it needs:

| Keep | Because |
|---|---|
| Every message the model was shown, or a way to rebuild it | You cannot judge a decision without knowing what it was based on |
| Every tool call with its arguments | The wrong value is often the whole story |
| Every tool result, errors included | The next step reacts to it |
| Why the run stopped | An answer, the step limit, or a failed call |
| The final state of the world, or the list of changes | The answer is only a claim (lesson 8.6) |
| Versions of model, prompt and tools, the task, the run number | To repeat the run, and to compare last week with today |
| Tokens and time per step | Slow and expensive runs are failures too |

In our loop, `result["messages"]` already holds the first three. One trap: if you use `prepare` (lesson 8.11), the model saw a shortened *view*, not the history. A fact can sit in your log and have been hidden from the model. Then "the model ignored it" is the wrong conclusion. Log the view as well, or enough settings to build it again.

A trace also holds what customers typed, their addresses and their bookings. Lesson [7.20](../../07-llm-applications/intermediate/20-keeping-it-healthy.md) covers what never to log and how long to keep the rest. It applies here with more force, because tools fetch private data that the customer never typed.

### Make it short enough to read

Raw messages are long and nested. For most failures you need one row per tool call:

```python
def summarise(result):
    """One row per tool call. ok is False when the tool raised, not when the call was a bad idea."""
    rows = []
    for step, message, replies in turns(result):
        for one, reply in zip(message.get("calls", []), replies):    # the loop answers calls in order
            rows.append({"step": step, "name": one["name"], "args": one["args"],
                         "ok": not reply["content"].startswith("Error: "), "result": reply["content"]})
    return rows
```

`turns` groups the messages by model call, so a step has the same number as in `result["steps"]`. If the model asks for two tools at once, both rows get the same step.

Read the docstring again. `ok` says that the tool did not raise. Looking up the wrong booking is `ok`. That is why a dashboard of tool errors misses so much: **a wrong step often raises nothing.**

`show(result)` prints these rows between the request and the answer, one line per event. Long results are cut, and the full length is shown so that you know something is missing.

## 2. The first wrong step

Two steps in a failed run attract attention.

- The **last visible error** is where the run complains: a tool error, an apology, the step limit.
- The **first wrong step** is where the run left the good path.

![Eight steps in a row. Step 1 looks up the wrong booking without an error. Step 7 shows the error](../images/first-wrong-step.svg)

Everything between the two may be perfectly sensible, given the wrong start. In our example, step 7 is a correct use of a wrong number. Repair step 7, and the agent will use the wrong number more politely.

Here is the test for a step:

> Given only what the agent had seen at that moment, would a careful person have done this?

Start at step 1 and stop at the first no. Two details keep this fair.

**Judge with the knowledge of that moment.** You know how the story ends, and the agent did not. If step 3 was a sensible guess that turned out badly, it is not a wrong step. Perhaps a tool's result was misleading. Then the tool is the cause, and the step that used it is innocent.

**A missing step counts where its absence first hurts.** If the agent never looked up the delivery fee and refunded 20, the wrong step is the refund, because it acted on a number that nobody had given it. The *kind* of mistake is still a missing lookup.

### The error message was a second chance

Look at step 7 once more. The tool answered: "at most 25 can still be refunded on B1". A strong agent would have stopped, looked at B1 and repaired its mistake. This one gave up.

So a failed run has two places to improve: do not make the mistake, or recover from it. Write down both when you see both, but **count the first**.

## 3. From notes to counts

Do not start with a list of error types. You would only find what you expect. Go through three rounds.

**Round 1: notes.** Take the failed runs in random order. For each one, write the first wrong step and one plain sentence. "Step 1: looked up B2, the customer said B1." No categories yet.

**Round 2: groups.** After 20 or so, sort the notes into piles that would need the same repair. Give each pile a name and a rule that somebody else could apply. Ours:

| Group | Rule |
|---|---|
| `lookup` | It needed a fact and never looked it up, or it looked at the wrong row |
| `arguments` | It had seen the right facts, and put a wrong value in a call |
| `answer` | Facts and actions were right, and the final reply was wrong |
| `limit` | It repeated steps that brought nothing new until it was stopped |

"The model was confused" is not a group. It does not tell you what to change.

**Round 3: counts.** Now go through *all* the failures again with these rules, and count. A colleague should label some of them without seeing yours. If you often disagree, the rules are unclear. Repair the rules first. Lesson [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md) has the measure for agreement between two people.

Check some *passed* runs as well. A run can pass by luck, or reach the right end by a route you do not want.

**Can a language model do the labelling?** Yes, once you have the rules, and tested like any judge against labels of your own. But read the first 20 yourself. That is how you find out what the groups are.

## 4. Let the counts choose

50 runs, 30 passed. The 20 failures, by first wrong step (example numbers):

| Group | Runs | Best pass rate if this group is repaired completely |
|---|---|---|
| lookup | 9 | $(30 + 9)/50 = 78\%$ |
| arguments | 6 | $36/50 = 72\%$ |
| answer | 3 | $33/50 = 66\%$ |
| limit | 2 | $32/50 = 64\%$ |

A perfect repair of lookups lifts 60% to **at most** 78%. Why at most? A run that gets past its first mistake still has the rest of the way to go. If the nine repaired runs then pass as often as the agent does in general, 60% of the time, you gain $9 \times 0.6 = 5.4$ runs and reach $35.4/50 = 71\%$. And a new instruction that helps lookups may disturb runs that worked.

This little sum stops you from spending a week on a repair that can give 4 points. And if you need 90%, it tells you now that no single repair will do.

**How sure is the order?** Twenty failures are few. The Wilson range for 9 of 20 goes from 26% to 66%, and for 6 of 20 from 15% to 52%. They overlap widely, so lookups may not really be the largest group. If both repairs are cheap, it does not matter: start with the larger count. If one repair takes a month, label more failures first.

**Count tasks too.** With five runs per task, nine lookup failures may come from two tasks. Runs of one task belong together (lesson 8.7). Nine failures on two tasks may be two unclear requests. Nine failures on nine tasks are a habit of the agent.

**Counts are not everything.** Weigh three things:

- *How many* runs fail this way.
- *How bad* it is. One message sent to the wrong customer matters more than ten clumsy answers.
- *How cheap* the repair is.

Different groups lead to different repairs:

| Group | Look first at |
|---|---|
| lookup | Tool names and descriptions, what a "not found" says, whether the needed fact is still in view (8.3, 8.11) |
| arguments | Types, fixed choices, checks before the call, errors that say how to repair (8.3) |
| answer | A fixed form for the last line, a check of the reply against the changes made (8.6) |
| limit | A rule against repeating the same call, tool results that say "nothing more here" (8.2) |

Then change **one** thing, run the whole suite again, and compare per task. You need to see what broke, not only what was repaired.

## 5. Replay: test the cause (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

So far the cause is an opinion. A replay turns it into an experiment: **go back to one step, change only that step, and see how the run ends.**

To go back, you need the world as it was at that moment. Our tools always give the same result in the same shop. So we take a fresh shop, let a fake model repeat the recorded replies up to the chosen step, and then hand over to the real one:

```python
def replay(result, step, tools, model, instead=None, max_steps=10):
    """Steps before `step` come from the log. Then `instead` is played once, if given, and `model` goes on.

    `tools` must belong to a FRESH copy of the starting world: the old calls really run again.
    """
    old = turns(result)
    ...
    recorded = [{"content": m["content"], "calls": m.get("calls", [])} for _, m, _ in old[:step - 1]]
    if instead is not None:
        recorded.append(instead)
    count = 0

    def mixed(messages, toolbox):
        nonlocal count
        count += 1
        return recorded[count - 1] if count <= len(recorded) else model(messages, toolbox)
    ...
    new = run_agent(mixed, tools, task, system=system, max_steps=max_steps)
```

`mixed` is an ordinary model for the loop. It plays from the log first and then asks the live model. The loop from 8.2 needs no change. After the run, the code compares the messages before the chosen step with the log. If they differ, the world did not repeat itself, and the function raises an error, because the comparison would mean nothing.

**Never replay against the real shop.** The recorded refunds run again. Use a test copy.

### What to change

- **The step itself.** Replace the wrong lookup by the right one. If the run now passes, that step mattered.
- **A tool description or an error message.** Pass a changed toolbox, and start just before the step where it should help.
- **Nothing.** This is the comparison you must not skip.

Why "nothing"? A model is random. Suppose you replace step 1 and the run passes. Perhaps it would have passed anyway on a second try. So replay several times both ways, and compare the two rates. An example with invented numbers, 10 replays each:

| Start | Change | Passes |
|---|---|---|
| Step 1 | none | 5 of 10 |
| Step 1 | the right lookup | 9 of 10 |
| Step 7 | none | 1 of 10 |

From step 1 the agent still has an even chance. Once it stands at step 7 with the wrong number, it is almost lost. The second row shows what one right lookup would do. With 10 replays the ranges are wide, so trust large gaps only.

This compares chances from saved points of one run. Lesson [8.32](../advanced/32-agent-training.md) uses the same idea to decide which step of a run deserves the credit.

### What a replay cannot show

It shows that a change at this step helps *this run*. It does not show that your new tool description will produce that change, or that other runs profit. Replay is a cheap filter before the full suite, never a substitute for it.

## 6. In production: spans (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Our traces are lists in memory. A real agent calls services on other machines, and you want one picture. The common standard is **OpenTelemetry**. Its unit is a **span**: one piece of work with a name, a start, an end, attributes and a status. Each span can name a parent, so a run becomes a tree: the agent at the top, and below it a span for every model call and every tool call. The spans of one request [form a trace](https://opentelemetry.io/docs/concepts/signals/traces/).

There are agreed names for agent work, so that different viewers understand your data. For a tool call the span is called `execute_tool` plus the tool's name, with attributes such as `gen_ai.tool.name`. The lab has a wrapper that adds such a span to every tool:

```python
def traced(tools, tracer, with_content=False):
    """The same toolbox, with one span around every call. `tracer` comes from the OpenTelemetry SDK."""
    def wrap(name, run):
        def inner(**args):
            with tracer.start_as_current_span(f"execute_tool {name}") as span:
                span.set_attribute("gen_ai.operation.name", "execute_tool")
                span.set_attribute("gen_ai.tool.name", name)
                if with_content:                           # arguments can hold private data, so it is off
                    span.set_attribute("gen_ai.tool.call.arguments", json.dumps(args, default=str))
                try:
                    return run(**args)
                except Exception as err:                   # note the kind of error, then let the loop see it
                    span.set_attribute("error.type", type(err).__name__)
                    raise
        return inner
    return {name: {**tool, "run": wrap(name, tool["run"])} for name, tool in tools.items()}
```

Two things to know before you build on it. The [names for tool calls](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/execute-tool.md) are marked "Development", so they may still change. And recording arguments and results is opt-in there. That is wise for privacy, but it also means that a default setup may show you *that* `get_booking` ran and not *which* booking it asked for. For test runs, switch the content on. (Pages read on 23 December 2026.)

A viewer with coloured bars is good at time: which step was slow, which calls ran at once. It does not find the first wrong step. For that you still read.

## 7. The lab: label 20 broken runs

The lab holds 20 failed runs of the shop tasks. They are scripted, and the first wrong step and the group of each were fixed when they were written. So here, unlike in real work, there is a key. This is practice for your eye, not a measure of any model.

1. List the runs, then read each with `--show N`. The key is in the source file, so do not open that yet.
2. For each run write a line in `labels.txt`: trace number, first wrong step, group. For example `7 2 arguments`. Use the rules from section 3.
3. Compare with `--check labels.txt`. It prints every disagreement, how many steps and groups you got right, and how often a simple rule was right: "blame the last tool error, or else the last step".

> Run it yourself: `python code/traces_lab.py`, then `python code/traces_lab.py --show 1`, then `python code/traces_lab.py --check labels.txt`

**How to read it.**

- *You beat the simple rule clearly.* Reading was worth the time. Where the rule failed, how far was the visible error from the cause?
- *The rule does as well as you.* Then either your labels follow the last error too, or in these runs the cause and the error are the same step.
- *Your step is right and your group is wrong.* The rules of the groups are unclear, or you judged with knowledge the agent did not have. If you can defend another label, write down the rule that supports it.

Then make the table from section 4 with your own counts, and choose one repair.

**The replay (optional, section 5).** `python code/traces_lab.py --replay` takes the run from the start of this lesson and replays it three times: from step 7 with no change, with a second try at the failed refund, and with the right lookup at step 1. After the replay point a small rule-based stand-in takes over. It pays whatever the last booking it saw has left. For each version, compare the list of changes to the shop with the final line. Which change reaches the cause, and which only repeats the symptom? A real model could also recover at step 8, so with a real one you would replay each version several times.

**Your own runs.** If you saved `runs.json` in lesson 8.7, `python code/traces_lab.py --file runs.json` prints every failed run in this form. Label them the same way. There is no key now, so ask a second person to label too.

## 8. Where it breaks

**Two causes.** A customer asks what the floor sander costs for 3 days with delivery. The right answer is $3 \times 25 + 15 = 90$. The agent looks up the *ladder* and also forgets the delivery fee: $3 \times 10 = 30$. Repair the lookup and run it again, and it says 75. Still wrong. You might conclude that the lookup was not the cause. It was one of two. So when a repair still fails, read the *new* trace before you drop your idea. Its first wrong step is the next cause. This is also why the 78% was "at most".

**The test was wrong.** Sometimes every step is fine and the run still failed. Then the grader or the request is broken. When the τ-bench authors read 40 failed runs by hand, 4 were caused by a typo or an unclear instruction in the task ([paper](https://arxiv.org/abs/2406.12045), read on 23 December 2026). Make it a group of its own, and go back to lesson 8.6.

**The reasons that a model gives.** Some models write out their reasoning, and it is useful for finding what they misread. It is still text that the model wrote. It may leave out what really drove the choice. Trust the recorded steps more than the explanation.

## Exercises

**1. By hand.** 80 runs, 52 passed. First wrong steps: 14 arguments, 8 lookup, 6 limit. What is the most that a perfect repair of arguments can give? What do you get if repaired runs then pass 65% of the time? (Answer: 65% now, at most $66/80 = 82.5\%$. With 65%, $52 + 9.1 = 61.1$ runs, so 76%.)

**2. Find the step.** A run for "book a ladder for 2 days for customer C2": step 1 `check_stock("ladder")` gives 4, step 2 `get_customer("C1")` gives Ana, step 3 `create_booking("C1", "ladder", 2, false)` gives B3, step 4 "B3". Which step, and which group? (Answer: step 2, lookup. It read the wrong row, and step 3 used that customer consistently.)

**3. A better rule.** Write a function that guesses the first wrong step automatically: the first call that names a booking or customer that does not appear in the request. Which of the 20 runs can it catch? Which kinds can it never catch? (Answer to the second: missing lookups, wrong amounts and wrong final lines. And it raises a false alarm when an id was found in a tool result for a good reason.)

**4. Recovery.** Mark each of the 20 runs in which a later tool error gave the agent a chance to notice. Is it worth teaching the agent to use such errors? Give a reason from your counts.

**5. Harder (optional, section 5).** Take one failed run of a real model and replay it 10 times from each step without a change. Note the pass rate per step. Where does it drop? Compare that with the step you chose by reading. What does this cost in model calls? (Answer to the last: with $s$ model calls in the run, starting at call $k$ leaves $s - k + 1$ to play. Ten replays from each step cost up to $10 \times s(s+1)/2$ calls if the replays are as long as the original. For $s = 8$ that is 360.)

## Check yourself

<details>
<summary>The last message says that a tool failed. Where do you start reading?</summary>

At step 1. The tool may have refused a wrong value that was read or invented much earlier.
</details>

<details>
<summary>9 of 20 failures are lookups. Will repairing them raise the pass rate by 18 points?</summary>

At most, for 50 runs. The repaired runs can still fail at a later step, and the repair can break runs that passed.
</details>

<details>
<summary>(Optional.) You change step 3, replay once, and the run passes. Is step 3 the cause?</summary>

You do not know yet. The model is random. Replay several times with the change and several times without it, and compare.
</details>

<details>
<summary>Every tool call in a failed run returned without an error. Does that rule the tools out?</summary>

No. A wrong lookup returns happily. And a tool can give a true but misleading result, which makes it the cause.
</details>

## Summary

- A trace holds what the model saw, did and got back, why the run stopped, and what changed.
- Look for the first wrong step, judged by what the agent knew at that moment. The last error is often only a symptom.
- Notes first, then groups with clear rules, then counts.
- A count gives an upper limit for a repair. Weigh it with the damage and the cost.
- (Optional.) Replay with one change, and also with none, on a copy of the world.
- Change one thing, then run the whole suite again.

**Next: [8.9 Project 1: A Counter Assistant with Small Powers](09-project-counter-assistant.md).** You can now build an agent, test it, repeat it and find its mistakes. The project puts that together in one small assistant for Oddwell's counter.

## Further reading

- [OpenTelemetry: traces](https://opentelemetry.io/docs/concepts/signals/traces/). Spans, parents, attributes and status, explained with an example.
- [OpenTelemetry names for generative AI](https://github.com/open-telemetry/semantic-conventions-genai). The current list for agents, model calls and tools.
- [τ-bench](https://arxiv.org/abs/2406.12045) (2024). Look for "Failure breakdown", and compare the authors' groups with yours.
