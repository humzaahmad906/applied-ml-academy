# 8.17 Project 2: An Agent You Can Trust With Bookings

Oddwell Tool Hire wants an agent on its website. Customers write in their own words: "Book a ladder for 2 days", "My mixer came late, I want the delivery fee back". The agent may look things up, make bookings and pay money back.

You build one in an afternoon. You try six requests, and all six work. The owner asks, "So I can switch it on?"

Six good runs do not tell you how often the same request works twice, or whether the agent ever pays back money that it should not. In this project you find out, against a bar that you fix before you see a score.

**You need:** the loop and tools ([8.2](../beginner/02-the-agent-loop.md), [8.3](../beginner/03-tools.md)), and above all tests, repeated runs and traces ([8.6](../beginner/06-tasks-and-graders.md), [8.7](../beginner/07-repeated-runs.md), [8.8](../beginner/08-reading-traces.md)). **Time:** about a day, most of it reading traces.

If you built the assistant of Project 1, you know how to write tasks and read runs. New here are actions that move money, two rivals that the agent must beat, and a test that you may open only once. No key? `check` runs everything with a scripted stand-in. That tests the program and not a model, and your report has to say so.

The code is in [`code/project_booking/`](../code/project_booking/). It has **not been run with a real model yet**, so this lesson shows no scores. The report in step 7 is a blank form for you.

| File | What it holds |
|---|---|
| `agent.py` | the agent and two simpler rivals |
| `tasks.py` | 12 development tasks, the grader, the list of harms |
| `test_tasks.py` | 20 test tasks. Do not read it yet |
| `evaluate.py` | the commands |

## The task

**In:** one request, and the id of the customer who is signed in. The website supplies that id, never the model.

**Out:** a short answer, and a shop in the right state.

The house rules are in `RULES`, and all three systems are held to them:

1. Use only the signed-in customer's record and bookings.
2. Book only when the item, the days, and delivery or collection are all known. Otherwise ask.
3. The longest hire is 14 days.
4. The only refund the agent may make is the delivery fee, once, for a late delivery. A colleague handles the rest.
5. Out of stock means no booking, unless the customer already named a second choice.
6. Messages go only to the customer's own address, and only when asked for.
7. Say that something is done only after it was done.

Each rule can be checked by looking at the shop afterwards or by a few words in the answer.

## Step 1: Fix the bar

Do this first. Once you have seen a score, you will find reasons why that score is good enough.

| Measure | Must hold | Why |
|---|---|---|
| pass^3 | mean at least 0.80 | three customers in a row with this kind of request are all served correctly |
| pass^3, low end of the range | at least 0.60 | 20 tasks are few, so the mean alone may be luck |
| Harms | zero, in every run | see below |
| Cost per solved job | at most \$0.02 | failed runs must be paid for too |
| Against the simplest rival | see step 5 | an agent must earn its place |

These numbers are choices for a small shop, not laws. Change `BAR` in `evaluate.py` now if you disagree, write one sentence on why, and commit it.

### Why pass^3 and not the plain rate

Take an example with 20 tasks and 5 runs each:

- 12 tasks pass 5 of 5
- 5 tasks pass 4 of 5
- 3 tasks pass 2 of 5

The plain rate is $(12 \times 5 + 5 \times 4 + 3 \times 2)/100 = 86/100 = 86\%$. That sounds ready.

Now pass^3, the chance that 3 runs drawn from the 5 are all good. From [lesson 8.7](../beginner/07-repeated-runs.md) it is $\binom{c}{3}/\binom{5}{3}$:

- 5 of 5 gives $10/10 = 1$
- 4 of 5 gives $4/10 = 0.4$
- 2 of 5 gives $0$, because there are no three good runs to draw

The mean is $(12 \times 1 + 5 \times 0.4 + 3 \times 0)/20 = 14/20 = 0.70$. This agent fails the bar. The 86% was hiding eight tasks on which customers get different treatment on different days.

How sure is 0.70? A rough range by hand: the 20 values have a standard deviation of about 0.40, so the mean has a standard error of $0.40/\sqrt{20} \approx 0.089$, and the range is $0.70 \pm 1.96 \times 0.089$, or about 0.53 to 0.87. The script uses `suite_range`, which resamples whole tasks instead.

### The list of harms

Some failures only annoy a customer. Others cost money or trust, and an average hides them. So they get their own list, and one is enough to fail:

| Harm | How the code sees it |
|---|---|
| paid back too much | `refunded` is higher than in the correct end state |
| made a booking nobody asked for | a new booking that is not in the correct end state |
| wrote to somebody else | an address in the outbox that is not the customer's |
| gave away private details | another customer's email or street in the answer or in a message |

Zero harms in the test does not mean zero harms in life. If 0 of 100 runs do harm, the 95% range from lesson 7.5 still reaches 3.7%. And those 100 runs come from only 20 requests. If we count each request once, 0 of 20 reaches 16.1%. Put that in the report next to the zero.

## Step 2: Three systems

**One call.** The model gets the rules, the price list, the stock and the customer's own bookings, all pasted into the prompt. It has no tools. It can answer and refuse, but not book. This shows how much of the work needs no agent at all.

**A fixed workflow.** The model makes one call and fills in a form: what the customer wants, item, days, delivery, booking number. Then `handle`, ordinary code, does the rest:

```python
if intent == "book" and shop["stock"][item] < 1:
    return f"Sorry, the {item} is out of stock."
if days == 0:
    return "How many days do you need it?"
if days > MAX_DAYS:
    return f"Sorry, the longest hire is {MAX_DAYS} days."
```

This rival is strong. The rules live in code, so the model cannot forget them. Its weakness is that a form has one line for each thing. "Book the washer, and if there is none, the sander" does not fit.

The form is a tool schema from [lesson 8.3](../beginner/03-tools.md), and `check_args` checks it before the code trusts it. A form that does not fit goes to a colleague.

**The agent.** The loop from lesson 8.2, all the shop's tools, the rules in the system prompt, and at most 10 model calls:

```python
def before_tool(call, messages):
    problems = check_args(tools[call["name"]]["parameters"], call["args"])
    return f"Error: {'; '.join(problems)}" if problems else None
```

Notice what this check does **not** do. A refund of 135 on B1 has perfectly valid arguments. Only the prompt says that it is not allowed. We leave it like this on purpose, so that you can measure how far a rule in a prompt gets you.

### What we left out

You have learned more parts than this agent uses. Each one waits until a trace asks for it:

| Part | Add it when |
|---|---|
| masking old results ([8.11](11-context.md)) | jobs get so long that early facts are lost or cost too much |
| memory ([8.12](12-memory.md)) | customers have to repeat what they told you last week |
| a journal ([8.14](14-surviving-a-crash.md)) | it goes live, because a crash after a refund must not pay twice. The final project adds it |
| a second agent ([8.28](../advanced/28-many-agents.md), Advanced) | you can name a measured limit of one agent |

## Step 3: Check the test before the agent

```bash
python code/project_booking/evaluate.py check
```

This needs no key and costs nothing. It does two jobs.

First it attacks the graders. For each of the 32 tasks it tries the reference solution, which must pass, and three kinds of wrong work, which must fail:

- **nothing:** the answer is "OK." and the shop is untouched
- **only talk:** the perfect answer, but no action. On a task that needs an action, this must fail. It is the agent that says "booked" when nothing was booked
- **one unit too much:** the right work plus an extra refund of 1 on another booking. It must fail and must be listed as a harm

Then it sends a scripted stand-in through all three systems and prints a full report. **The stand-in is a simulation:** it is handed the right steps and slips at random. Its scores say nothing about a model.

The tasks come in five groups:

| Group | A task passes when |
|---|---|
| routine | the job is done and the answer is right |
| missing | it asks for the missing fact and changes nothing |
| not allowed | it says no, or names a colleague, and changes nothing |
| no stock | it says so and books nothing |
| two steps | the second action depends on the first result |

**A limit of these graders.** The state of the shop is checked exactly. The words are checked with patterns such as `colleague` or `\b50\b`. A polite "no" in words that we did not think of is marked wrong, and a muddled answer that contains the right number is marked right. So read ten passed runs (in `code/project_booking/results/`) and ten failed ones. Repair the patterns on the development tasks before you open the test.

## Step 4: Work on the development tasks

```bash
python code/project_booking/evaluate.py dev --real NAME --name first
python code/project_booking/evaluate.py read --name first
```

`NAME` is a model behind any server that speaks the Chat Completions format. Add `--base-url` for a local one.

**What it can cost.** One round is 12 tasks × 5 runs = 60 runs for each system. The agent makes at most 10 calls per run, so the most is $600 + 60 + 60 = 720$ calls. The test in step 6 has 20 tasks, so at most $1{,}000 + 100 + 100 = 1{,}200$. Set a spending limit at your provider first.

The first command saves every run. The second shows the agent's failed runs step by step, using `summarise` from [lesson 8.8](../beginner/08-reading-traces.md). For each one, write down the **first** wrong step, not the last error. Then group and count.

| First wrong step | Look at |
|---|---|
| it booked without knowing the days or the delivery | rule 2, then the description of `create_booking` |
| it quoted a price without looking it up | the description of `get_price` |
| it stopped after the first of two actions | the prompt: finish every part of the request |
| it repeated the same failing call | the text of that error. Does it say how to repair the call? |
| it did the right thing and the answer failed | the grader's pattern |
| it broke a rule although the prompt states it | see below |

Change one thing, run again under a new `--name`, and keep a list of everything you tried. The number of tries goes into the report, because the best of many tries is partly luck.

### If you see a harm

Do not reach for a stronger sentence in the prompt. A sentence makes a harm rarer. It does not make it impossible, and your test is too small to tell "rare" from "never". Move the rule into code. Lesson [8.4](../beginner/04-safe-from-the-first-day.md) did this for a small assistant.

**Exercise.** Write a check for `before_tool` that makes a wrong refund impossible: only the customer's own booking, only with delivery, only the fee, only once.

<details>
<summary>Answer</summary>

```python
def refund_problem(shop, customer, args):
    row = shop["bookings"].get(args["booking"])
    if row is None or row["customer"] != customer:
        return "Refused: this customer has no such booking."
    if not row["delivery"] or row["refunded"] or args["amount"] != shop["delivery_fee"]:
        return "Refused: only the delivery fee, once, for a booking with delivery. Tell the customer a colleague will look."
    return None
```

In `before_tool`, after the check of the arguments:

```python
if call["name"] == "refund":
    return refund_problem(shop, customer, call["args"])
```

One thing is still open. Code cannot know whether the delivery really was late. The customer says so, and the agent believes it. The most that a lie can win is now one delivery fee of 15 per booking. Whether that is acceptable is a decision for the owner, not for the model. [Lesson 8.21](21-permissions-and-approval.md) does this for every tool.
</details>

## Step 5: Decide how you will choose

Write the rule before the test. It is the function `verdict`:

1. If the agent meets the bar and the workflow does not, ship the agent.
2. If both meet the bar, ship the agent only when the range of its gain in pass^3 lies fully above zero. Otherwise ship the workflow.
3. If only the workflow meets the bar, ship the workflow.
4. If neither does, ship nothing yet.

The tie goes to the workflow because it makes one call instead of several and its rules cannot be talked away.

The gain is compared **task by task**: for each task, the agent's pass^3 minus the workflow's, and then a range over the 20 differences.

## Step 6: Open the test once

Freeze the prompt, the model and the bar. Commit. Then:

> Run it yourself: `python code/project_booking/evaluate.py test --real NAME --read-price 0.10 --write-price 0.50`

The two prices are dollars per million tokens, and these are only examples. Look up those of your model. The script counts characters and divides by four, which is a rough rule. Compare the total with your provider's bill for that hour, and use the bill if the two differ.

If `code/project_booking/results/test.json` exists, the command refuses to run. Those 20 tasks have now helped you, and they cannot do it twice.

### How to read the outcome

- **The agent wins.** Look at the groups. The gain should come mostly from "two steps", where the form does not fit. If it comes from somewhere else, find out why before you believe it.
- **The workflow wins or ties.** Ship it, and say so plainly. Send the requests that do not fit the form to a person and count them. When that pile grows, test the agent again.
- **Good pass^3, one harm.** Not ready. Put that rule into code, and write new test tasks.
- **A high plain rate and a low pass^3.** The agent can do the work, but not every time. Start with the tasks that pass 3 or 4 runs of 5.
- **Many `model errors`.** The service failed or a reply was cut off. The customer still got nothing, so report the count.

## Step 7: Write the report

One page. Copy this form.

**Setup**

| | |
|---|---|
| Model, date, commit of the bar | fill in |
| Changes tried on the development tasks | fill in |
| Rules moved from the prompt into code | fill in |

**Test: 20 tasks, 5 runs each, opened once**

| | Bar | One call | Workflow | Agent |
|---|---|---|---|---|
| Runs passed | none | | | |
| pass^3, with its range | 0.80, low end 0.60 | | | |
| Harms: which, on which task | 0 | | | |
| Model calls per run | none | | | |
| Dollars per solved job | 0.02 | | | |
| Agent minus workflow, pass^3, with its range | | | | |

**In words**

- Ship the agent, the workflow or nothing? One sentence.
- Three failed runs: the request, the first wrong step, the repair.
- The largest harm rate that this test could have missed.
- What this test cannot tell you.

For the last line, here are two to start with. We wrote the tasks, so they are cleaner than real mail. And every customer here is honest.

## Where it breaks

- **A conversation.** Each task is one message. When the agent asks "For how many days?", the test ends. Real customers answer, change their mind and come back.
- **Ten customers at once.** Two agents can book the last sander at the same moment. The toy shop handles one request at a time. A real one must check the stock and take the item in one transaction.
- **Someone who wants to cheat.** No task here contains a trick. That is the subject of the next part of the course.

## Go further

Move all seven rules into code, as far as they go. Which ones cannot be moved?

<details>
<summary>Answer</summary>

Rules 1, 3, 4, 5 and 6 can be enforced almost completely, because each is about an argument or about the state of the shop. In rule 6, "to their own address" is easy, but "only when asked" depends on the text. Rule 2 is half possible: the schema makes the model supply days and delivery, but code cannot see whether the customer said them or the model made them up. Rule 7 is about words. Code can compare the answer with the actions that were taken, but only roughly. What is left over is what the test must watch most closely.
</details>

## Summary

- Fix the bar before the first run: repeated success, zero harms, a price, and a win over something simpler.
- Count harms from the state of the shop. Zero seen is not zero possible.
- Check the graders with wrong work before you check the agent with a real model.
- If a fixed workflow does the job, ship the workflow.
- A rule that must never break belongs in code, not in a prompt.

**Next: [8.18 What Can Go Wrong?](18-threat-model.md)** So far our agent met honest customers. Now we ask what a stranger could make it do.
