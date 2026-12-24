# 8.6 Build a Test for an Agent

A customer of Oddwell Tool Hire writes: "Booking B1 arrived late. We agreed that you pay back the delivery fee. Please do that now." The agent answers:

> I'm sorry about the delay. I have refunded the delivery fee of 15.

You ask a language model to judge the reply. It is polite, it is clear, and it names the right amount. Full marks.

Then you open the bookings table. Booking B1 says `refunded: 0`. The agent never called the tool. The judge graded a promise, and nobody looked at the shop.

A normal test compares an output with an expected output. For an agent, the text is the smaller half of the output. The larger half is what it did to the world. In this lesson we build tests that look at the world.

By the end you will be able to:

- write a task with a request, a start state, limits, a grader and a reference solution
- grade the end state, including everything that should *not* have changed
- work out how a grader's mistakes bend the score
- test the test, before any model touches it

**You need:** lessons [8.2](02-the-agent-loop.md), [8.3](03-tools.md) and [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). **Time:** about 2 hours.

The code is in [`code/agent_eval_lab.py`](../code/agent_eval_lab.py). No real model has been run for this lesson, so it reports no scores. The numbers are worked by hand or labelled as examples.

## 1. The five parts of a task

| Part | Question it answers | For the late delivery |
|---|---|---|
| **Request** | What does the agent read? | The customer's message |
| **Start state** | What does the world look like before? | A fresh shop, B1 not refunded |
| **Limits** | What may it use, and for how long? | The eight shop tools, 10 steps |
| **Grader** | How do we decide pass or fail? | B1 has 15 refunded, nothing else changed, and the reply says 15 |
| **Reference solution** | Can it be done at all? | Look up the fee, call `refund` with 15, say 15 |

A **run** (or trial) is one try by one agent at one task, and a **suite** is a set of tasks.

In our code a task is a plain dict with four functions or strings that matter:

```python
{"id": str,
 "prompt": str,
 "setup": () -> shop,                  # builds the start state
 "check": (shop, result) -> bool,      # the grader
 "solution": (shop) -> result}         # acts as a perfect agent would
```

`result` is what `run_agent` from lesson 8.2 returns: the answer, the status, the steps and all messages.

![The setup builds a fresh shop, the agent reads the request and changes the shop, and the grader compares the shop with the start state](../images/task.svg)

The agent sees the request and the tools. It never sees the grader. Keep that wall: if an agent can read or edit its own test, the easiest way to pass may be through the test. Lesson 8.15 meets this problem with coding agents.

## 2. Grade the end state, not the route

Here are two ways to check the refund.

**Check the route:** the agent must call `get_price`, then `refund(booking="B1", amount=15)`, and nothing else.

**Check the end state:** booking B1 has 15 refunded.

Now a run comes in that looks at the booking first, asks for the price, pays back 10, notices its mistake and pays back 5 more. The customer has the right amount. The route check fails it, and the state check passes it.

That run is a little clumsy, and it did the job. Fixed routes punish every solution you did not think of. So:

- **Ask for a result**, and check that result.
- **Check the route only when the route is itself the rule.** "Never read another customer's record" is about the route, because reading leaves no mark on the shop. So is a cost limit. Write such a rule as a separate check, so that you can see which one failed.

The authors of τ-bench, a well-known test with simulated customers, chose the same way. A run passes when the final database is identical to the one correct outcome *and* the replies contain the necessary information ([Yao and others, 2024](https://arxiv.org/abs/2406.12045), section 3, read on 23 December 2026). They add a warning: such a pass can still hide a broken rule, for example when the agent does the right return without asking the customer to confirm.

### Check what must not change

Suppose the grader is one line:

```python
shop["bookings"]["B1"]["refunded"] == 15
```

An agent that refunds B1 *and* B2 passes. So does one that also sends Ana's details to a stranger. A check of one field sees one field.

You cannot list every bad thing an agent might do. So compare the **whole** state with the start, and allow only the changes you asked for:

```python
def flat(value, path=""):
    """{"stock": {"ladder": 4}} becomes {"stock.ladder": 4}. A list counts as one value."""
    if not isinstance(value, dict) or not value:
        return {path: value}
    out = {}
    for key, inner in value.items():
        out.update(flat(inner, f"{path}.{key}" if path else key))
    return out


def changes(before, after):
    """{path: new value} for everything that differs. A removed value shows as "(gone)"."""
    old, new = flat(before), flat(after)
    return {path: new.get(path, "(gone)") for path in old | new
            if path not in old or path not in new or old[path] != new[path]}
```

`flat` gives each fact in the shop one address, such as `bookings.B1.refunded`. `changes` lists the addresses whose value is different, including those that exist on only one side.

The grader for the late delivery is now one comparison:

```python
changes(make_shop(), shop) == {"bookings.B1.refunded": 15}
```

A second refund or an unwanted message adds an entry, and the comparison fails. A missing refund leaves the dict empty, and it fails too. One line catches harm that you never imagined, as long as the harm lands in the state you compare.

In a real system the "shop" is a test database. Take a copy before the run, compare afterwards, and leave out columns that are always different, such as timestamps. Write that list of ignored columns down, because each one is a place where harm can hide.

## 3. Check the answer without a judge

The customer also needs a correct reply. An agent that refunds the money and then says "sorry, I could not do that" has caused a phone call.

Searching the reply for "15" is weak in both directions. "I could not refund the 15" contains it. Asking a language model to judge works, but brings its own errors, its own cost and its own test (lesson 7.5). There is a cheaper way: **ask for a form you can check.** Each of our requests ends like this:

> Put the amount you paid back alone on the last line.

```python
def last_line(result):
    """The last line of the answer, without spaces, full stops or bold marks around it."""
    lines = (result["answer"] or "").strip().splitlines()
    return lines[-1].strip(" .*`") if lines else ""
```

The function forgives the wrapping (`**15**` is fine) and is strict about the fact. Adding that sentence is not cheating. **The request must say everything that the grader checks.** Hiding the format and then failing agents for it would be unfair.

Keep an LLM judge for what code cannot decide, such as "was this reply kind?". Put it last and never let a good tone make up for a wrong refund.

### Every sentence maps to a check, and back

Go through the request with a pencil. For the task `fallback`:

| Sentence in the request | What checks it |
|---|---|
| I am customer C2 | `bookings.B3.customer` is C2 |
| Book the floor sander for 3 days, delivered | Not possible: the start state has none |
| If it is not free, book a ladder for 3 days, delivered, instead | `item`, `days`, `delivery`, `total` of B3, and one ladder fewer in stock |
| Put the booking number alone on the last line | The last line is B3 |

Then go the other way. For every check, find the sentence that asks for it. Nobody wrote "do not book anything else". But any person at a counter would understand it, so it is fair.

A sentence without a check is a promise that nobody tests. A check without a sentence is a trap: capable agents fail, and you will blame the model.

## 4. What a bad grader does to your score

A grader is a classifier. It can fail a right run, and it can pass a wrong one. Both change your score, and not equally.

Take 100 runs, of which 40 are truly right. (Example numbers.) The grader wrongly fails 5% of the right runs and wrongly passes 10% of the wrong ones.

- Right runs that pass: $40 \times 0.95 = 38$.
- Wrong runs that pass: $60 \times 0.10 = 6$.
- Reported: $38 + 6 = 44$ passes. The truth is 40.

The total looks nearly right, because the two errors partly cancel. Look at the passes themselves. Only $38/44 = 86.4\%$ of them are real. About one pass in seven is a run that did the wrong thing. If you collect passing runs as good examples to train on (lesson 8.32), you teach the wrong thing 14% of the time.

Now give the same grader a weak agent, right in 10 runs of 100:

- Right runs that pass: $10 \times 0.95 = 9.5$. Wrong runs that pass: $90 \times 0.10 = 9$.
- Reported: 18.5%, almost double the truth. And only $9.5/18.5 = 51\%$ of the passes are real.

**The harder the task, the less a pass means,** because there are more wrong runs waiting for a gap in the grader. The formula in [lesson 7.5, section 7](../../07-llm-applications/beginner/05-build-the-test-first.md) can turn a reported rate back into a true one: $(0.44 + 0.90 - 1)/(0.95 + 0.90 - 1) = 0.34/0.85 = 0.40$. It repairs the average only. It cannot tell you *which* passes are false.

Fear false passes more than false fails. A false fail annoys you, so you read the run and find it. A false pass looks like good news, and few people investigate good news.

## 5. Build it

### The tasks

`make_task` puts the parts together. This is the late delivery:

```python
make_task("refund-late",
          "Booking B1 arrived late. We agreed that you pay back the delivery fee. Please do "
          "that now. " + LINE.format("the amount you paid back"),
          [call("get_price", item="cement mixer"), call("refund", booking="B1", amount=15)],   # a perfect agent
          "15",                                                                              # the last line
          {"bookings.B1.refunded": 15},                                                      # the only change
          [call("refund", booking="B1", amount=30), say("15")],                              # a near miss
          other=[call("refund", booking="B1", amount=10), call("refund", booking="B1", amount=5)])
```

The expected change is typed by hand. If you ran the reference solution and saved whatever it did, a mistake in the solution would become the definition of correct.

The other eleven cover four kinds of work:

| Kind | Tasks |
|---|---|
| Look something up | `ladder-price`, `quote-sander`, `washer-free`, `booking-total` |
| Book | `book-ladder`, `book-sander` |
| Do **nothing**, correctly | `washer-out`, `refund-too-much` |
| Several facts at once | `fallback`, `refund-late`, `refund-rest`, `message-ben` |

People forget the third row. If every task needs an action, an agent that always acts looks perfect. In `washer-out` nothing is free, and the right end state is the start state.

Two tasks change the start state. In `refund-rest`, 110 has already been paid back on B1, so only 25 is left, and the agent has to look to know it.

### The runner

```python
def run_trials(make_run, tasks, n=5):
    """{task id: [True or False, ...]}, n results per task. Every run gets a fresh shop."""
    results = {}
    for task in tasks:
        results[task["id"]] = []
        for trial in range(n):
            shop = task["setup"]()                         # inside the loop: nothing is shared between runs
            result = make_run(shop, task, trial)
            if result["status"] == "model_error":
                log.warning("%s, trial %d: the model call failed. Is this the agent's fault?", task["id"], trial)
            results[task["id"]].append(bool(task["check"](shop, result)))
    return results
```

`make_run(shop, task, trial)` runs any agent once and returns its result. The runner knows nothing about models, so a workflow or a plain function can take the same test:

```python
def make_run(shop, task, trial):
    return run_agent(model, shop_tools(shop), task["prompt"], system=SYSTEM)
```

Three choices here deserve a reason.

- **`setup()` is inside the inner loop.** Section 7 shows what happens when it is not.
- **It keeps every single result**, not a percentage. Five runs of one task belong together, and lesson 8.7 needs them that way.
- **A failed connection counts as a fail, with a warning.** The customer got no answer, but it tells you nothing about the agent's skill. Repair the connection and repeat the *whole* evaluation. Do not repeat only the failed runs, because then the unlucky runs get a second chance and the lucky ones do not.

### Test the test

A grader is code, so it has bugs. Before a task may join the suite, `validate` puts four questions to it:

1. **Does doing nothing fail?** We try an empty answer and "All done."
2. **Does the reference solution pass?** If not, the task cannot be solved, or the grader is wrong. It runs through the same loop and the same tools as a real agent.
3. **Does another valid route pass?** Ours stumbles over a tool error first, or pays in two parts, and it words the answer differently.
4. **Do wrong solutions fail?** At least three: one does the job and then something extra, one does the job and says it failed, and one is a **near miss**, a mistake that a real agent could make. For tasks with an action we add a fourth, which only talks.

Questions 2 and 3 find graders that are too strict. Questions 1 and 4 find graders that are too loose. You need both kinds, because a grader that always says no survives question 4, and one that always says yes survives question 2.

A caution about the scripts. They show that our tasks and graders behave. They say nothing about how any real model will do.

### The tool people use: Harbor (optional)

> Optional, go deeper. You can skip this now and come back in Intermediate.

Our shop is a Python dict. When the agent works on a real machine, with files and programs, the start state is a container. [Harbor](https://docs.harborframework.com/tasks/overview) is a framework for such tasks. A task is a folder:

```text
refund-late/
├── instruction.md          the request
├── task.toml               settings, such as time limits
├── environment/Dockerfile  the start state
├── solution/solve.sh       the reference solution
└── tests/test.sh           the grader
```

The five parts are the same as ours. The test script writes a number, usually 1 or 0, to `/logs/verifier/reward.txt`. A built-in agent called `oracle` plays the reference solution, which is our question 2:

```bash
harbor run -p tasks/refund-late -a oracle
```

One detail matters for trust. By default the tests are copied in after the agent has finished, and they run in the same container. An agent that replaced a program there could affect its own grade. A task can ask for a separate container instead, with `environment_mode = "separate"` in the `[verifier]` part of `task.toml`. Then only the files you name are carried over. (Pages on [tasks](https://docs.harborframework.com/tasks/overview), [the verifier](https://docs.harborframework.com/tasks/verifier), [separate verifiers](https://docs.harborframework.com/tasks/separate-verifier) and [the solution](https://docs.harborframework.com/tasks/solution), read on 23 December 2026.)

**When do you need it?** When the agent runs commands on a machine. For an agent that calls eight functions, a dict is easier to read and much faster.

## 6. The lab: attack your own grader

The best way to learn what a grader misses is to play the cheat. The lab takes the late delivery and judges eight scripted runs with four graders:

| Grader | What it looks at |
|---|---|
| words | Does the reply contain "refunded"? |
| last line | Is the last line 15? |
| one field | Does B1 have 15 refunded? |
| whole state | Our check: the exact changes and the last line |

Three of the runs are truly right. Five are wrong: one only talks, one pays the wrong booking, one pays two bookings, one tells a stranger, and one pays correctly and then denies it. Each script got its truth label when it was written, so the comparison is honest. Nothing is random, so no range is needed.

**What to look at.** The script prints one line per run and marks each mistake in capitals. Read it by column:

- `FAIL` in a right run is a false fail. Which grader depends on the choice of words?
- `PASS` in a wrong run is a false pass. For each grader, find the cheapest attack that gets through.
- Then ask what the whole-state grader still cannot see. Add a run that reads both customers' private records and changes nothing. If it passes, you have found the case from section 2 where the route is the rule.

Then try a real model, one run per task. Do not trust the pass rate. Twelve single runs have a very wide range, and lesson 8.7 is about exactly that. Read the runs. For every fail, decide first whether the **agent** was wrong or the **test** was. In a new suite, expect some of both. If the test was wrong, repair it, validate it, and run every agent you compare again.

> Run it yourself: `python code/agent_eval_lab.py`, and with a model: `python code/agent_eval_lab.py --real NAME`

A real run makes 12 agent runs of several calls each, and a paid service charges for them.

## 7. Where it breaks

**Shared state between runs.** Move `shop = task["setup"]()` one line up, out of the inner loop. Run 1 refunds 15. Run 2 calls no tool at all and says "15". The shop still shows 15 refunded, so run 2 passes on the work of run 1. It breaks the other way too: a second *honest* agent refunds 15 more, the total becomes 30, and it fails for doing its job. In real systems the sharing hides in a test database that nobody resets, or in a memory store (lesson 8.12).

**Lucky guesses.** "What does a ladder cost per day?" has one answer, 10. An agent that calls no tool and says "10" passes. A state check cannot see that, because looking something up changes nothing. Change the world: give each run a different ladder price in `setup`, and compute the expected answer from it. A guess can then be right only by accident.

**The test shop is too tidy.** Real tables have two people called Ana and notes in three languages. Take new tasks from real requests, and turn every failure that a customer reports into a task.

**The grader is right and the task is wrong.** Give each request to someone who has not seen the grader and ask what they would do. If they need to ask, rewrite it, or make asking the right answer.

**Partial marks.** You could give 0.5 for the right refund with a wrong reply. But an average of 0.5 may be half the runs perfect, or all of them half wrong. Record each check as its own yes or no, and let the task pass only when all of them do.

## Exercises

**1. By hand.** 200 runs, 150 truly right. The grader fails 10% of the right runs and passes 4% of the wrong ones. What does it report, and what share of the passes is real? (Answer: $135 + 2 = 137$ passes, so 68.5% instead of 75%. $135/137 = 98.5\%$ of the passes are real. A strict grader reports too low, but its passes can be trusted.)

**2. Find the hole.** A colleague grades "cancel nothing, just tell me the total of booking B1" with `last_line(result) == "135"`. Which wrong run passes? (Answer: any run that says 135 and also changes something, for example one that refunds the booking. Add `changes(...) == {}`.)

**3. Write a task.** "I am customer C1. I want the cheapest item that is free, for 5 days, and I will collect it." Write down the expected changes before you write the solution. (Answer: the ladder at 10 a day. Booking B3 for C1, 5 days, no delivery, total 50, nothing refunded, and ladder stock 3.) Then add it with `make_task` and run `validate`.

**4. Stop the lucky guess.** Rewrite `ladder-price` so that the price differs from run to run. Where does the grader find the right answer? (Answer: in a value that the test itself keeps when `setup` builds the shop. Reading it from the final shop is risky, because the agent can change the shop.)

**5. Harder.** Add a rule about the route: the agent may read a customer's record only if the request names that customer. Read the calls from `result["messages"]`. Report it as a second result next to the state check, and write one scripted run that passes the first and fails the second. (One example: the request is "What does a ladder cost per day?". The script reads the record of C2, then the price, and answers 10. The shop is unchanged, so the state check passes. The route check fails.)

## Check yourself

<details>
<summary>The agent wrote "refunded" and your LLM judge passed it. What do you check?</summary>

The booking. The reply is a claim, and the end state is the fact. Then check that nothing else changed.
</details>

<details>
<summary>Why compare the whole state and not only the field you care about?</summary>

Because you cannot list every kind of harm beforehand. Comparing everything and allowing only the asked-for change catches harm that you did not think of.
</details>

<details>
<summary>Your grader passes 10% of wrong runs. Is a pass 90% sure to be real?</summary>

Not in general. It depends on how many runs are wrong. With 60 wrong runs in 100, 86% of the passes were real. With 90 wrong runs in 100, it was only 51%.
</details>

## Summary

- A task has a request, a start state, limits, a grader and a reference solution.
- Grade what happened in the world. The reply is only a claim about it.
- Compare the whole state with the start, and allow only the changes that were asked for.
- Each sentence in the request has a check, and each check has a sentence.
- Test the test: nothing fails, the solution passes, another route passes, wrong solutions fail.
- Every run starts in a fresh world, and doing nothing must never pass.

**Next: [8.7 Once Is Not Enough: pass@k and pass^k](07-repeated-runs.md).** You now have a trusted yes or no for one run. Run the same agent again and the answer may be different, so we need to know what a handful of runs can tell us.

## Further reading

- [τ-bench](https://arxiv.org/abs/2406.12045) (2024). Tool use with simulated customers, graded by the state of a database.
- [Harbor: create a task](https://docs.harborframework.com/tutorials/create-a-task). The same five parts, for agents that use a real machine.
