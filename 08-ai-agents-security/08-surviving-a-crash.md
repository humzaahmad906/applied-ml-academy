# 8.8 When It Crashes Halfway

Ana hired a cement mixer for four days and brought it back a day early. Oddwell Tool Hire owes her one day, 30. The shop's agent gets the job:

1. look up booking B1
2. refund 30
3. send Ana a message
4. say that it is done

The refund goes through. Then the server restarts for an update, and the agent dies before step 3. Ana has her money and no message.

The simple repair is to start the job again. The new agent knows nothing about the old one. It refunds 30 and writes to Ana, and the shop has now paid 60.

An agent that crashes leaves the world half changed. This lesson is about getting from "half" to "done" without doing anything twice.

By the end you will be able to:

- write a journal that lets a run continue where it stopped
- explain why no journal can close the last gap alone, and close it with a key
- decide which errors to try again, and when to stop and call a person
- let a run wait three days for an approval without keeping a process alive

**You need:** the loop from [lesson 8.1](01-the-agent-loop.md) and a little SQL. **Time:** about 2 hours with the lab.

The code is [`code/durable_lab.py`](code/durable_lab.py). Its default model is scripted. That tests the *code around* the model and says nothing about how a real one behaves.

## 1. How often does this happen?

One step rarely fails. A run has many steps.

Take ten steps that each fail 5% of the time, as an example. If the failures are independent, all ten pass with chance

$$
0.95^{10} = 0.599
$$

So about 40% of the runs meet at least one failure. Now allow three tries per step. A step fails only if all three tries fail, which has chance $0.05^3 = 0.000125$:

$$
(1 - 0.000125)^{10} = 0.9988
$$

That is 99.9%. Trying again looks like a complete answer. (How to space the tries is in lesson 1.24, Calling an API that fails.)

But the sum treats "failed" as "nothing happened". There are really three outcomes:

| What happened | What the caller sees | Try again? |
|---|---|---|
| The action worked, and the reply arrived | A result | No need |
| The action never happened | An error or a timeout | Safe |
| The action worked, and the reply was lost | The same timeout | **Does it twice** |

From the caller's side, the last two rows look the same. A timeout does not mean "no". It means "I do not know".

**By hand.** Say that one of those five failures in a hundred is a lost reply, so 1% of all tries. (These are example values.) In 1,000 refunds, about 10 lose their reply on the first try. The second try acts again in 96% of cases: 95% that work normally, plus 1% that work and lose the reply again. That makes $10 \times 0.96 = 9.6$ double payments, before we even count third tries.

Retries raised the success rate and added about ten double refunds. A crash is the same: a process that dies just after paying has also lost its reply.

## 2. Write it down: the journal

The agent forgets because its history lives in memory. So we keep a **journal**: a record on disk of each step and its result. A new process reads it and skips the steps that are finished. Running again from the top, with saved results in place of finished steps, is called **replay**.

When should we write? Look at the two simple choices for the refund:

- **Write after acting.** If we die in between, the journal says nothing. The new process pays again.
- **Write before acting.** If we die in between, the journal says "paid" and no money moved. The new process skips the refund, and Ana never gets it.

So we write twice: `started` before, `done` after.

![One step with four places to crash](images/08-crash-window.svg)

Now there are four places to die in one step, and three states to find in the journal:

| Journal says | What we know | What to do |
|---|---|---|
| nothing | It did not happen | Do it |
| `started` | It may have happened | ? |
| `done` | It happened, and here is the result | Use the saved result |

The journal does not remove the doubt. It shows us exactly where the doubt is.

**Can a cleverer journal remove it?** No. The money moves in one system and the journal is in another. There is always a moment when only the first has changed.

There is one exception. If the action itself is a change in *the same database* as the journal, put both in one transaction. The [SQLite documentation](https://sqlite.org/atomiccommit.html) describes the promise: either all changes in a transaction happen, or none do. Then the gap is gone. Use this whenever you can. A payment company, an email server and a partner's booking system are not in your database.

## 3. Build the journal

One table is enough, with one row per step:

```sql
CREATE TABLE steps (run TEXT, step TEXT, request TEXT, status TEXT, result TEXT,
                    PRIMARY KEY (run, step))
```

The heart of the lab is a function that does a step only if it still needs doing. Here it is without the crash points and the saved errors:

```python
def do(self, run, step, request, act, redo=True):
    request = fingerprint(request)
    row = self.read(run, step)
    if row:
        old_request, status, result = row
        if old_request != request:
            raise NeedsPerson(f"{step} is not the step that was recorded")
        if status == "done":
            return json.loads(result)
        if not redo:                       # started, and we do not know the end
            raise NeedsPerson(f"{step} started, result unknown")
    self.write(run, step, request, "started")
    result = act()
    self.write(run, step, request, "done", result)
    return result
```

Four details matter:

- **`write` commits at once.** A row that is still waiting in an open transaction is lost in a crash, exactly when we need it.
- **The step has a name that comes out the same next time.** We count: `model:1`, `tool:1`, `model:2`, `tool:2`. Replay walks the same path, so it counts the same way.
- **The `fingerprint`** is a hash of the request. If step `tool:2` was "refund 30" and is now "refund 35", something has changed, and using the old result would be wrong. We stop with a clear message.
- **A clear "no" is a result too.** If the shop answers "at most 135 can be refunded", the full version saves that error. Otherwise a replay could get a different answer and leave the recorded path.

### Two wrappers

The loop from 8.1 does not change. We wrap what we give it. `durable_model` sends each model call through `do`, and `durable_tools` does the same with each tool. Both keep a counter for the step's name.

After a crash we call `run_agent` again from the start. It "asks" the model and gets the saved reply, at no cost. It "runs" the tool and gets the saved result. Soon it has rebuilt the whole message list and reaches the first step that is not in the journal. From there on, it is live.

### Why save the model's reply?

The tools change the world, and the model only talks. So why not save tool results alone, and ask the model again?

Because it may answer differently. Follow this crash:

1. The model says: refund 30. The tool pays.
2. The process dies.
3. The new process asks the model again. This time it reasons that the delivery fee should be shared, and says: refund 35.

The journal has "refund 30" as done. If your code treats "refund 35" as a new step, Ana gets 65. Our fingerprint check stops the run instead, which is safe, but now a person has to finish the job.

A saved reply prevents all of this. **The model's reply is a decision, and a decision is made once.** Even with temperature 0, do not count on getting the same text twice from a hosted model.

## 4. Close the gap: idempotency keys

We still have the row that says `started`. The only system that knows whether the money moved is the one that moved it. So we let it help.

We send a **key** with the request: a text that names this one action, for example `run-1/tool:2`. If the same key arrives again, the service does nothing and returns the first answer. An action that has the same effect when it is done once or many times is called **idempotent**, so this is an **idempotency key**.

Here is the service's side, when it has its own database:

```python
def refund_once(con, key, booking, amount):
    with con:                                              # one transaction
        new = con.execute("INSERT OR IGNORE INTO refund_keys VALUES (?, ?, ?)",
                          (key, booking, amount)).rowcount
        if new:
            con.execute("UPDATE bookings SET refunded = refunded + ? WHERE id = ?", (amount, booking))
            return "refunded"
        old = con.execute("SELECT booking, amount FROM refund_keys WHERE key = ?", (key,)).fetchone()
        if old != (booking, amount):
            raise ValueError("This key was already used for another request.")
        return "refunded"
```

This needs `key` to be the table's primary key. The key and the money change in one transaction, so there is no moment with one and without the other. The gap has moved to the one place where it can be closed: the exception from section 2.

Real services work this way. [Stripe's documentation](https://docs.stripe.com/api/idempotent_requests) (read on 23 December 2026) says that its first API version saves the first reply for a key, returns it to later requests with that key, and gives an error if the parameters are different.

### What makes a good key?

| Key | Problem |
|---|---|
| A new random value for every try | The service sees new requests. No protection at all |
| `B1:30`, made from the arguments | A second, honest refund of 30 next week is silently skipped |
| The run and the step, `run-1/tool:2` | Works, if replay gives the same step the same name |

The rule: **one intention, one key.** Trying again is the same intention. A new wish from the customer is a new one. The key must also exist before the first try. Making one after a failure is too late.

### Keys do not live forever

The same Stripe page says that keys of its first API version may be removed once they are at least 24 hours old. After that, the key counts as new.

Now imagine a crash on Friday evening that somebody notices on Monday. The journal says `started`. The run resumes, sends the same key, and the service has forgotten it. Ana gets 60 after all.

So store the time of `started` too (our small table does not). If the key may be too old, look before you send.

### When the service takes no key

Many do not. You have three choices, from best to worst:

1. **Look before you act.** Read the booking. If `refunded` is already 30, mark the step as done. This works when the result can be seen, and when nobody else could have caused it.
2. **Stop and ask a person.** Slow, but nothing is done twice. It is `redo=False` in our code.
3. **Do it again and accept the double.** Fine for setting an address to a fixed value. Not for money.

These choices have names. Doing it again gives **at least once**. Stopping gives **at most once**. "Exactly once" is not a third setting that you switch on. It is *at least once* on your side, plus a service that ignores repeats.

## 5. What to try again

| Error | Example | Do this |
|---|---|---|
| It can pass | timeout, "too many requests", connection lost | Wait, then try again **with the same key** |
| It will not pass | unknown booking, amount too high | Give the text to the model, which can choose another way |
| Unknown after the last try | three timeouts in a row on a refund | Stop the run |

The third row is easy to get wrong. The loop of 8.1 turns a failing tool into a message for the model, which is right for the second row. Do that here and the model reads "Error: timeout" and sensibly calls `refund` again. That is a new step with a **new key**, and everything we built is bypassed.

The lab's `with_retry` tries three times after a `TemporaryError`, always with the same key, and then raises `NeedsPerson`. That is a `BaseException`, so the loop's `except Exception` does not catch it and the run really stops.

## 6. Waiting days for a person

Some refunds need the owner's yes. It is Friday, and the owner is back on Monday. A process that sleeps for three days may not survive the weekend's updates.

With a journal, waiting is just a crash that we planned:

1. The model asks for `refund(B1, 30)`.
2. `before_tool` finds no answer in the journal. It writes a row, `approval:1`, with the status `waiting`, and ends the process.
3. On Monday the owner clicks "yes". That writes the answer into the row.
4. Somebody starts the run again. Replay rebuilds the history from the journal, finds the "yes", and goes on to pay.

Nothing runs in between. `ask_person` and `answer` in the lab do this. The approval row keeps the fingerprint of the exact action, so a yes to "refund 30" cannot be used for "refund 300". Which actions need a person at all is the subject of [lesson 8.22](22-permissions-and-approval.md).

There is one new danger. The journal gives back what `get_booking` said on *Friday*. If a colleague refunded Ana by hand on Saturday, the agent does not know. So check again at the moment of acting. The best place is inside the tool: our `refund` never pays more than the booking's total, whatever the agent believes. A stronger version takes the expected state too: "refund 30 if 0 has been refunded so far".

## 7. The tool for work: Temporal

At work you also need to notice that a process died, start it again elsewhere, and keep timers. Systems that do this are called **durable execution** engines. [Temporal](https://docs.temporal.io/) is one, and you already know its main ideas:

| Ours | Temporal |
|---|---|
| The loop, replayed from the top | A **workflow** |
| `act`, run once and saved | An **activity** |
| The `steps` table | The **event history** |
| The fingerprint check | A non-determinism error |
| `ask_person` and `answer` | A **signal** and a wait condition |

The refund, with `pay_refund` as an activity you have written:

```python
from datetime import timedelta
from temporalio import workflow
from temporalio.common import RetryPolicy

@workflow.defn
class RefundWorkflow:
    def __init__(self):
        self.approved = False

    @workflow.signal
    def approve(self):
        self.approved = True

    @workflow.run
    async def run(self, booking: str) -> str:
        await workflow.wait_condition(lambda: self.approved)       # may take days
        return await workflow.execute_activity(
            pay_refund, booking,
            start_to_close_timeout=timedelta(seconds=10),
            retry_policy=RetryPolicy(maximum_attempts=3))
```

Three things from its documentation (read on 23 December 2026) follow from this lesson:

- **[Workflow code must take the same path every time](https://docs.temporal.io/workflow-definition).** No random numbers, clock or network calls. Model calls belong in activities, for the reason in section 3.
- **[An activity may run more than once](https://docs.temporal.io/activity-definition).** If the worker finishes the job and crashes before it reports, the activity is tried again. That is our gap, in their system. The page points to idempotency keys, enforced by the called service.
- **[By default, an activity is tried again without limit](https://docs.temporal.io/encyclopedia/retry-policies).** A refund without a key, under that default, is dangerous. Set a limit and send a key.

So you still need keys. LangGraph has a similar trap: its guide says that when a paused node continues, [the code before the pause runs again](https://docs.langchain.com/oss/python/langgraph/interrupts).

**Do you need one?** If an agent only reads and answers in seconds, no: start again from the top. If it changes one thing in your own database, use a transaction. If it takes minutes, waits for people or touches several outside systems, a tool like this is worth its server and its rules.

## 8. The lab: kill it everywhere

**Count first.** The run has 4 model calls and 3 tool calls, so 7 steps. Each step has 4 places to die: before `started`, after `started`, after acting, and after `done`. That is 28 crash points.

For each point the lab makes a fresh shop, runs until the crash, opens the journal again and resumes. Then it reads the **shop**, not the agent's answer: `refunded` must be 30, and Ana must have one message.

It compares five set-ups. You can predict most of it on paper. The refund is step 4 of 7, so its places are numbers 13 to 16, and the money moves just before number 15.

- **No journal:** every crash from number 15 on pays twice. That is 14 of the 28.
- **Journal, repeat a step that was only `started`:** only number 15 pays twice. The journal closes 13 of the 14 holes.
- **Journal, stop if unsure:** never pays twice. But at number 14 no money has moved, and at number 15 it has. The program cannot tell these apart, so it needs a person both times.
- **Journal and keys:** should be right at every point. If a row is wrong, check first that the key is the same in both lives.
- **Keys, but replies not saved:** the fake model says 35 when it is asked again. There are only 12 points, because model calls are not steps here. Look for runs that stop because the recorded step does not match.

Two small tests follow: a lost reply, tried again with and without a key, and a run that waits for a person.

> Run it yourself: `python code/durable_lab.py`

With a real model, the lab crashes once, right after the refund, with no journal and then with journal and keys:

> Run it yourself: `python code/durable_lab.py --real NAME`

Look at `refunded` in both cases. A real model without a journal may read the booking again, see `refunded: 30`, and decide not to pay twice. One such run proves nothing. The journal and the key do not depend on the model being clever.

**What the lab does not show.** The crash is a Python exception, not a power cut, and there is only one process. Exercise 4 comes closer.

## 9. Where it breaks

**Two processes resume the same run.** Both see the same `started` row, and both act. The key saves the refund. Tools without keys are done twice. Give each run an owner with a time limit, called a **lease**, and let a process act only while it holds the lease.

**You change the prompt while runs are waiting.** On Monday the new system prompt gives a new fingerprint, and every waiting run stops. Store the version of the prompt, the tools and the model with each run. Let old runs finish on the old version, or cancel them and start again on purpose.

**The journal keeps private data.** Decide who can read it and when it is deleted. Do not put an email address in a key.

**The run can never finish.** Say the refund is paid, and Ana's address does not work. You cannot roll back an outside system. You can only do a new action that balances the old one, called a **compensation**, or finish another way. Here a phone call is better than taking the money back.

**The final answer is lost.** If the last reply is saved but never shown, the customer asks again. That starts a *new* run with new keys, and pays again. The run's own id must come from the customer's request, for example the ticket number, and not from the moment the program started.

## Exercises

**1. By hand.** A run has 5 model calls and 4 tool calls. How many crash points does it have with our four places per step? With a journal and no keys, how many of them can repeat an action, if 2 of the 4 tools change something?

**2. Think.** Someone makes the key from the run and the *try number*: `run-1/tool:2/try-1`. What happens after a lost reply?

**3. Build.** Add a third way to handle an unsure refund: read the booking first, and mark the step as done if `refunded` is already right. At which crash points does it need a person? What would fool it?

**4. Harder.** Replace the exception with a real death. Keep the shop in SQLite, use `refund_once`, run the agent in a child process with `subprocess`, and call `os._exit(1)` at crash point $n$. Check the database after each restart.

<details>
<summary>Answers</summary>

1. Nine steps x 4 = 36 crash points. Only the place after acting and before `done` can repeat a change, so 2 of the 36.
2. The second try has another key, so the service treats it as a new request and pays again. The key must be the same for all tries.
3. None, as long as nobody else touches the booking: it shows 0 or 30. It is fooled by a colleague who refunded 30 by hand, by an earlier honest refund, and by a service that shows changes late.
4. No fixed answer. If the count of crash points is not what you worked out on paper, find out why before you look at the refunds.
</details>

## Check yourself

<details>
<summary>The journal says "started" and nothing more. What do you know?</summary>

Only that the action may have happened. Send it again with the same key, look at the outside system, or ask a person.
</details>

<details>
<summary>Why must the model's reply be in the journal?</summary>

Asked again, the model may choose another action. Then the saved steps no longer fit the new plan, and the difference can be paid out.
</details>

## Summary

- A crash leaves the world half changed. Starting again repeats the finished half.
- A journal writes `started` before and `done` after each step. Replay skips what is done.
- One gap stays: acted, but not recorded. A key that the service remembers closes it, for as long as the service remembers.
- Save the model's replies as well. A decision is made once.
- Waiting for a person is a planned crash. Check the world again before you act.

**Next: [8.9 One agent or many?](09-many-agents.md)** So far one agent does everything. We look at what happens when it hands part of the work to another, and what gets lost on the way.

## Further reading

- [Stripe: idempotent requests](https://docs.stripe.com/api/idempotent_requests).
- [Temporal: activity definition](https://docs.temporal.io/activity-definition).
- [SQLite: atomic commit](https://sqlite.org/atomiccommit.html). This lesson's journal, one level down.
