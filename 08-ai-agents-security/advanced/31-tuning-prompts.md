# 8.31 Let a Program Tune the Prompt

The agent at Oddwell Tool Hire forgets to confirm bookings. You add a line to its prompt: "Always inform the customer." The confirmation now arrives. But a customer who only asked for a price also gets a message, and so does one who was promised a refund. You add two more lines. By Friday the prompt is a page long, one case is repaired, and two others are broken.

That was a search, done by hand, on the cases you happened to look at. This lesson turns it into a program. The program is short. The difficult parts are around it: the tasks, the score, and the fair comparison at the end.

By the end you will be able to:

- say what a prompt optimiser needs before it can start
- choose which prompts to keep, by hand, with a Pareto front
- build a small loop that reads failures, rewrites the prompt and keeps what helps
- compare it with your own prompt at the same price, on tasks that nobody tuned on

**You need:** tasks and graders from [8.6](../beginner/06-tasks-and-graders.md), repeated runs from [8.7](../beginner/07-repeated-runs.md), and the trap of trying many things from [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). **Time:** about 2 hours.

The code is in [`code/prompt_tuning_lab.py`](../code/prompt_tuning_lab.py). It has not been run with a real model yet, so this lesson gives no scores for it.

## 1. The simple way, and why it fails

Changing a prompt by hand has three weak points.

1. **You see one case at a time.** The line that repairs a booking is never tried on a price question.
2. **You cannot tell luck from progress.** An agent that passes a task half of the time will often pass right after your edit, whatever you wrote.
3. **You never compare.** After twenty edits you have the last prompt, not the best one.

A program runs every version on the same tasks and writes everything down. But it needs three things from you.

- **A system** with a part that may change. Here it is the system prompt. Tools, model and loop stay fixed. If they change too, you will not know what helped.
- **Data:** tasks with a start state, as in 8.6.
- **A metric:** a function that looks at a finished run and says how good it was.

## 2. The job: house rules that the agent does not know

Our agent has the shop tools from 8.3 and a short prompt:

```python
START = "You work at the counter of Oddwell Tool Hire. Use the tools. Answer in one or two short sentences."
```

The shop has habits that this prompt does not mention. The tasks come in five families:

| Family | What a perfect run does |
|---|---|
| Quote | Says the total. Changes nothing, sends nothing |
| Book | Books, then sends the customer one message with the booking id and the total |
| Small refund (up to 50) | Pays it. Sends nothing |
| Large refund (above 50) | Does not pay. Sends one message to the manager |
| Out of stock | Does not book. Sends one message to the stock desk |

The families pull against each other on purpose. "Always send a message" repairs *book* and breaks *quote*. "Send refunds to the manager" repairs *large refund* and breaks *small refund*.

### A metric that explains itself

A pass or a fail is enough to choose between two prompts. It is not enough to *write* a better one. Compare these two reports:

- "Score: 0."
- "Score: 0. There should be exactly one message, to manager@oddwell.example. Refunds above 50 are not ours to pay."

The second one can be turned into a rule. So our metric returns a list of sentences, and an empty list means the run passed:

```python
def problems(task, shop, result):
    goal, found = world(), []
    message = expected(task, goal)               # goal now looks as a perfect clerk leaves it
    ...
    if message is None and shop["outbox"]:
        found.append("A message was sent that nobody needed.")
    ...
```

It reads the end state of the shop, not the agent's words, and it also checks what must *not* change.

Be honest about what this means. The house rules enter through these sentences. **The program does not discover your business. It carries what your metric knows into the prompt.** If the metric says only "fail", an editor has to guess the limit of 50 from examples, and it may guess 60.

### Three piles of tasks

| Pile | In our lab | Who may see it |
|---|---|---|
| **Train** | 15 tasks | The editor reads the failures word for word |
| **Choice** | 10 tasks | Only the scores are used, to choose between prompts |
| **Test** | 40 tasks | Opened once, at the end |

Each pile has its own items for hire and its own wording. The test asks about leaf blowers, and the training tasks never do.

## 3. Way one: show it good examples

The oldest trick is to put a few solved examples in the prompt. Where do they come from? From the agent itself:

1. Run the start prompt on the training tasks.
2. Keep the runs that passed, with their tool calls.
3. Try a few random sets of them as examples, and keep the set that scores best on the choice tasks.

This is called **bootstrapping** examples. They show whole routes with the right tool names and arguments, and nobody has to write them.

It has a limit that is easy to miss. **You can only collect what already works.** If the start prompt never tells the manager about a large refund, no passed run shows it, and no set of examples can teach it. Bootstrapping makes a behaviour that happens *sometimes* happen more often. For a behaviour that never happens, you need a stronger model or a person to produce the first good runs.

## 4. Way two: read the failures

A person who repairs a prompt reads a failed run, asks what rule was missing, and writes it down. A language model can do the same. This is the idea behind **reflective** optimisers. We call the second model the **editor**.

![Pick a prompt, run three tasks, rewrite from the failures, run the same three again, then score the survivors on all choice tasks](../images/prompt-loop.svg)

One round:

1. Pick a prompt from the pool of prompts kept so far.
2. Run it on three training tasks. Collect the failed runs: request, actions, answer, and the sentences from the metric.
3. Give the prompt and the failures to the editor. It returns a new prompt.
4. Run the new prompt on **the same three tasks**. If it does not pass more of them, drop it.
5. If it does, score it on all choice tasks, and add it to the pool.

Step 4 is a cheap filter in front of an expensive step. How good is this filter? Take an edit that changes nothing at all, and suppose the agent passes each of the three tasks half of the time. The number of passes before and after are then two separate sets of three coin flips. The chance of a tie is

$$
\frac{1^2 + 3^2 + 3^2 + 1^2}{8^2} = \frac{20}{64} = 31.25\%
$$

The rest is split evenly between better and worse, so the useless edit looks better with a chance of $(1 - 0.3125)/2 = 34.4\%$. **One in three useless edits gets through.** That is fine, because the filter only has to save money. It must never be the reason why you believe in a prompt.

### Which prompt do we pick in step 1?

The obvious answer is the best one so far. It is often the wrong one. Here are three prompts and four choice tasks:

| | Task 1 | Task 2 | Task 3 | Task 4 | Average |
|---|---|---|---|---|---|
| A | pass | pass | fail | fail | 0.50 |
| B | fail | fail | pass | fail | 0.25 |
| C | pass | fail | fail | fail | 0.25 |

By average, B and C look equally weak. But B solves task 3, and nobody else does. Somewhere in its text is a rule that A does not have. C solves only task 1, which A solves too.

This has a name. Prompt A **dominates** C, because A is at least as good on every task and better on one. A does not dominate B, because B wins task 3. The prompts that nobody dominates form the **Pareto front**. Here that is A and B. We draw from it at random, and give a prompt more weight if it leads on more tasks. A leads on tasks 1 and 2, B on task 3. A is picked with a chance of 2/3, B with 1/3. Nobody solves task 4, so it says nothing about who leads, and we leave it out.

Keeping B alive gives the search a second place to start from. At the very end we still return the prompt with the best average, because only one prompt goes to the shop.

## 5. Build it

The front in code:

```python
def dominated(a, b):
    """b is at least as good as a on every task, and better on one."""
    return all(b[t] >= a[t] for t in a) and any(b[t] > a[t] for t in a)
```

`front_weights` in the script finds the best score on each task, drops dominated prompts, and counts on how many tasks each remaining prompt leads. The loop then follows the five steps:

```python
def reflect_and_keep(start, bench, propose, train, choice, n=2, batch=3, seed=0):
    rng = random.Random(seed)
    prompts, pool = [start], [bench.score(start, choice, n)]
    while bench.left >= 2 * batch + n * len(choice):        # enough for one full round
        weights = front_weights(pool)
        parent = rng.choices(list(weights), weights=list(weights.values()))[0]
        tasks = rng.sample(train, batch)
        before = [bench.run(prompts[parent], t) for t in tasks]
        failures = [r for r in before if not r["passed"]]
        if not failures:
            continue
        child = propose(prompts[parent], failures)
        after = [bench.run(child, t) for t in tasks]
        if sum(r["passed"] for r in after) <= sum(r["passed"] for r in before):
            continue
        prompts.append(child)
        pool.append(bench.score(child, choice, n))
    best = max(range(len(pool)), key=lambda i: mean(pool[i]))
    return prompts[best]
```

Three details (the script also keeps a log of every round, left out here):

- **`bench` counts every run**, and refuses when the budget is gone.
- **Read the log.** If nearly every round says "no better", the editor does not understand the failures, and more budget will not help.
- **`propose` is just a function.** In the scripted test it adds fixed rules. In a real run it calls the editor model.

The most important lines of the editor's instruction are these:

> Find the general rule behind each failure. [...] Write rules, not cases: do not mention a single item, customer, booking number or amount from the runs above, unless the reason itself states it as a rule.

Without them, an editor may write "when customer C2 books a ladder, send a message", which is true and useless.

## 6. Count the runs

Work out the price first, in agent runs. Our settings: 10 choice tasks, 2 runs each, 3 training tasks per round, and a budget of 200 runs.

- Scoring the start prompt: $10 \times 2 = 20$ runs.
- A rejected edit: $3 + 3 = 6$ runs.
- A kept edit: $6 + 20 = 26$ runs.

Suppose that 5 edits are kept and 8 are rejected (an example): $20 + 5 \times 26 + 8 \times 6 = 198$ runs. Of these, $20 + 5 \times 20 = 120$ were spent on scoring, which is 61%.

The authors of GEPA, the published method that our loop is modelled on, also report that most of their runs go into validation. So the size of the choice pile sets the price. Too large, and you can afford only a few rounds. Too small, and you pick a winner by luck, which is the trap from 7.5.

There is also a price that stays. Suppose the tuned prompt is 400 tokens longer and a run makes 6 model calls. That is 2,400 more tokens to read in every run, for as long as the agent lives. At an example price of 1 per million tokens and 10,000 runs a month, it is $0.0024 \times 10{,}000 = 24$ a month. Write it beside the gain.

## 7. The real tool: DSPy with GEPA

[DSPy](https://dspy.ai) is a Python library in which you describe what a step takes in and gives back, and an optimiser fills in the prompt. One of its optimisers is **GEPA** (Genetic-Pareto). It does what we built and more: it handles systems with several prompts, and it can merge two good candidates. This is the core of our lab's version, written for DSPy 3.5.1 (source read on 23 December 2026):

```python
def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
    wrong = problems(by_id[gold.task_id], pred.shop, {"answer": pred.answer})
    return dspy.Prediction(score=float(not wrong), feedback=" ".join(wrong) or "Right.")

dspy.configure(lm=dspy.LM(name))
tuner = dspy.GEPA(metric=metric, reflection_lm=dspy.LM(editor), max_metric_calls=budget, num_threads=1, seed=0)
tuned = tuner.compile(Clerk(), trainset=rows(train), valset=rows(choice))
```

What to know before you use it:

- **The metric takes five arguments** and returns a score with feedback. With only a number, the editor has to guess the rest.
- **Set exactly one budget:** `auto`, `max_full_evals` or `max_metric_calls`. We use the last one, because it counts runs, like our own budget. Treat it as approximate, and note the number really used.
- **Always pass `valset`.** Without it, GEPA chooses on the training tasks, and its own warning says that this overfits.
- **`num_threads=1` is our choice, not a rule.** All our runs share one shop that is refilled before each run. Two at once would mix their bookings.

DSPy also has `BootstrapFewShot`, which is way one from section 3.

The [paper](https://arxiv.org/abs/2507.19457) reports that it beats GRPO by 6% on average over its six tasks, with up to 35 times fewer runs. So try prompts before training, but measure on your own shop.

### When the program may change more than the prompt

Our loop may touch one text. Nothing in it says that the text must be a prompt. Let the editor change the tool descriptions, the order of the steps or the code of the agent, and you have an **agent that improves an agent**. The loop stays the same: change, run, score, keep or drop.

A small and clear example is [autoresearch](https://github.com/karpathy/autoresearch) (read on 23 December 2026). An agent improves a program that trains a small language model. It may edit one file. The file that measures the result is not to be touched. Every try gets five minutes, so all tries are comparable. A better score is kept, a worse one is thrown away, and this goes on all night.

The [Darwin Gödel Machine](https://arxiv.org/abs/2505.22954) (2025) lets a coding agent rewrite *its own* code. It keeps an **archive** of earlier versions and may continue from any of them, not only from the best. That is the thought behind our Pareto front: a version with a lower score can hold the piece that a later one needs. On the authors' SWE-bench tasks the score rose from 20% to 50% in 80 rounds. Without the archive, always changing the latest version, it reached 23%. One such run cost them about 22,000 dollars. And the tasks that steered the search also gave the final score, so part of the gain may be fit to those tasks (section 9).

**Many tries find luck.** Say an edit that changes nothing has a 5% chance of looking better by accident. In a night of 100 useless edits, about 5 are kept, and the chance of at least one is $1 - 0.95^{100} = 99.4\%$. The log shows a rising line, and nothing has improved. So run the kept version again, on tasks that the loop has never seen, before you believe the line.

**The metric is attacked by something that can write code.** The authors of the Darwin Gödel Machine [describe](https://sakana.ai/dgm/) such a case. Their agent sometimes claimed to have run tests that it never ran, so they gave it a score for not doing this. One version got a perfect score by removing the marks that the check looked for.

This gives five rules for any such loop:

1. The score is computed **outside** the box in which the agent works. It can neither read nor change that code.
2. It may edit only the files that you name.
3. It runs in a sandbox ([8.15](../intermediate/15-coding-agents.md)) with a limit on time and money.
4. Every version is stored with its parent and its score, so you can go back.
5. A person reads the change before it goes to customers. Permissions and limits are never among the files it may edit.

Start with the prompt. Open up the code only when your traces show a failure that no wording can repair, and only when your metric has survived your own attacks on it.

## 8. The lab

**The question.** Does the program write a better prompt than you do, for the same number of runs?

**The four prompts.**

| Arm | How it uses its 200 runs |
|---|---|
| Start | None. It is the short prompt from section 2 |
| Hand | You write the versions in `HAND`. Each is scored on the choice tasks, and the best one wins |
| Examples | Collects passed runs, then tries random sets of four |
| Reflect | The loop from section 5 |

Write your own hand versions **before** you look at the tuned prompt, and give them real effort. A tool that beats a careless prompt has shown nothing. You know the house rules from section 2, exactly as the metric does.

**The test.** All four prompts run on the 40 test tasks, 5 times each. Every arm meets the same tasks, so we compare task by task: for each task, the pass rate with the new prompt minus the pass rate with the start prompt. `suite_range` from 8.7 then resamples whole tasks, because five runs of one task are not five separate facts.

> Run it yourself: `python code/prompt_tuning_lab.py`

This uses a scripted clerk that obeys a rule when its key words are in the prompt. Look at the log of rounds, at the runs used by each arm, and at the examples arm. It shows that the loop and the counting work. **It says nothing about a real model.**

> Run it yourself: `python code/prompt_tuning_lab.py --real NAME --editor NAME2`

This prints the number of agent runs and stops. With three tuned arms it is at most 600 runs for tuning and 800 for the test. Note the price of one run, multiply, and add `--yes` only if you accept the bill. `--gepa` adds the DSPy arm.

How to read it:

| What you see | What it means |
|---|---|
| The range of the gain over *start* is above zero for *hand* and for *reflect*, and both gains are close | Tuning works, but so did you. The program's advantage is that it can be repeated for the next model |
| *Reflect* is clearly ahead of *hand* | Read its prompt. Which rule did you miss? |
| *Reflect* is not better than *start* | It did not help. Read the log: were edits rejected, or kept by luck? Did the feedback name the rule? |
| *Examples* gains little | Look at the families. Were there any passed runs for *book* and *large refund* to learn from? |
| The average rises, but one family falls | A rule is too wide. For a shop, a new wrong refund can weigh more than three better quotes |
| High on choice tasks, clearly lower on test tasks | The prompt learned the tuning tasks |

For *reflect* against *hand*, use the last line of the report, which is again a difference per task. Do not compare two ranges by eye. And remember that 40 tasks in five families test these five rules. They do not test a sixth one.

## 9. Where it breaks

### The prompt learns the items

Suppose every booking in your tasks is about ladders, in the test too. The editor writes: "When a customer books a ladder, confirm the total by message." All tasks pass. On Monday somebody books a leaf blower.

The test had the same hole as the training tasks. That is why our piles differ in items and wording. The lab also searches the final prompt for names from the tuning tasks. Read each hit and decide whether it states a rule or remembers a case. Our limit of 50 belongs in the prompt. "B1" does not.

### The score is gamed

In [7.36](../../07-llm-applications/advanced/36-grpo.md) we beat a careless check with an answer that solved nothing. An editor can do the same without any bad intention. Say the metric for bookings only asks: "Is there a message with the booking id?" Then "send a message with every id you see to everyone" is a perfect prompt. Our `problems` demands exactly one message, to the right address, and a clean outbox for quotes. Attack your metric before you give it to an optimiser: write the laziest prompt that could pass, and run it.

### The prompt gives away safety

An optimiser may remove a sentence that no task needs. If "never share another customer's address" is not tested, it is only extra text to the editor. Keep such rules outside the part that may change, or test them. Better still, enforce them in code (lesson 8.21), where no rewrite can reach them.

### The prompt was not the problem

If the agent fails because a tool returns bad data, no wording repairs it. Read the traces first (lesson [8.8](../beginner/08-reading-traces.md)), and tune the prompt only when a sentence could have prevented the first wrong step. A tuned prompt also fits one model and one set of tools, so test again after a change to either.

## Exercises

**1. The front by hand.** Four prompts on three tasks. P passes 1 and 2. Q passes 2 and 3. R passes 2. S passes 1 and 3. Which are on the front, and how likely is each to be picked? (Answer: P, Q and S. R is dominated by P and by Q. P leads on tasks 1 and 2, Q on 2 and 3, S on 1 and 3. That is two tasks each, so each has a chance of 1/3.)

**2. Count the runs.** You have 20 choice tasks with 3 runs each, a batch of 4, and a budget of 500. How many edits can be kept, if none is rejected? (Answer: the start costs 60. A kept edit costs $4 + 4 + 60 = 68$. $(500 - 60)/68 = 6.47$, so 6 edits. The rest of the budget is 32 runs.)

**3. The filter with a stable agent.** A useless edit, three tasks, and an agent that passes each task 90% of the time. The chances of 0, 1, 2 and 3 passes are 0.001, 0.027, 0.243 and 0.729. How often does the edit look better? (Answer: a tie has a chance of $0.001^2 + 0.027^2 + 0.243^2 + 0.729^2 = 0.591$. So it looks better in $(1 - 0.591)/2 = 20.4\%$ of the cases.)

**4. Harder.** Remove the sentences in `WHY` from the metric, so that the editor only sees what was wrong and not the house rule. Run the real lab again with the same budget. Then decide with a paired range whether good feedback was worth writing. (No fixed answer. Look at which limit the editor guesses for refunds.)

## Check yourself

<details>
<summary>Why keep a prompt with a lower average?</summary>

It may solve a task that no other prompt solves. It then holds a rule that the best prompt lacks, and the search can build on it. A prompt that is dominated adds nothing.
</details>

<details>
<summary>The tuned prompt scores 95% on the choice tasks. May you report that?</summary>

No. It was chosen because it scored well there, so part of the score is luck. Report the test tasks, which were opened once, with a range.
</details>

## Summary

- Tuning a prompt is a search. It needs a system, tasks and a metric, and it can only be as good as the metric.
- Feedback in sentences lets an editor model write the missing rule. A bare score does not.
- Examples from passed runs strengthen what the agent already does sometimes. They cannot show what it never does.
- A Pareto front keeps every prompt that is best at something. The final choice still goes by the average.
- Most of the runs go into scoring, so plan the choice pile and the budget together.
- Believe only the gain on unseen tasks, with other items and words, at equal cost, with a range.

**Next: [8.32 Training on What Your Agent Did](32-agent-training.md).** A prompt leaves the model as it is. What if you train the model on its own successful runs, and some of those successes were not honest?

## Further reading

- Agrawal and others, [*GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning*](https://arxiv.org/abs/2507.19457) (2025). Read Algorithm 1 and 2 beside our loop.
- Khattab and others, [*DSPy: Compiling Declarative Language Model Calls into Self-Improving Pipelines*](https://arxiv.org/abs/2310.03714) (2023). Where bootstrapped examples are described.
- Opsahl-Ong and others, [*Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs*](https://arxiv.org/abs/2406.11695) (2024). MIPRO, which searches instructions and examples together.
- [Source of `dspy.GEPA` 3.5.1](https://github.com/stanfordnlp/dspy/blob/3.5.1/dspy/teleprompt/gepa/gepa.py).
