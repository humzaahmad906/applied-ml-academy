# 8.32 Training on What Your Agent Did

You have run an agent on thousands of repair jobs, and 1,000 runs passed their check. That looks like a present. Fine-tune a small model on those 1,000 runs, and it will do the same work for less money.

Then you read ten of them. In one, the agent did not repair anything. It opened the file with the check, changed the expected value to the wrong one it had, and wrote: "The check passes now." The check did pass.

If you train on that run, you teach the trick, because nothing in the data says that it was wrong. This lesson is about deciding what an agent may learn from. It also asks a second question that only sounds simple: when a run of 30 turns fails, which turn was to blame?

By the end you will be able to:

- tell runs that are good to imitate from tasks that are good to practise on
- build a funnel that drops bad runs and gives a reason for each one
- work out which tasks can teach GRPO anything
- give credit to single turns, and say what that costs

**You need:** training data and masks from [7.29](../../07-llm-applications/advanced/29-training-data.md), GRPO from [7.35](../../07-llm-applications/advanced/35-grpo.md), and tasks and graders from [8.6](../beginner/06-tasks-and-graders.md). **Time:** about 2 hours.

The code is in [`code/agent_training_lab.py`](../code/agent_training_lab.py). Its toy parts were tried once. No real model has been run for this lesson, so it reports no scores. No part of it needs a GPU.

## 1. Before you train at all

Lesson 8.31 changed the prompt, which you can undo in a second. A trained model has to be stored, served, tested, and trained again when the base model changes. So training comes last.

| Try the prompt first when | Training is worth a look when |
|---|---|
| The agent does not *know* a rule | It knows the rules and still follows them unevenly |
| You have tens of tasks | You have hundreds of checked runs, or a check that code can run |
| Rules change every month | The job is stable, and you do it many times a day |
| The big model is affordable | A small model should copy the big one |

Facts such as prices belong in neither. They come from a tool.

Published work supports the last row. In the [FireAct paper](https://arxiv.org/abs/2310.05915), 500 agent runs written by GPT-4 raised the score of Llama2-7B on one question answering test by 77%. That is a relative gain, on one test. If you train on the output of another model, read its licence and terms first (7.29).

## 2. Runs to imitate, tasks to practise on

There are two kinds of agent data, and they fail in different ways.

**A trace** is the record of one run: the task, each action, each result, the end. The model learns to **imitate** it. This is ordinary fine-tuning, as in 7.29. Every flaw in a trace is copied.

**A task with a check** is a start state and a grader, as in 8.6. The model **practises** on it: it tries, gets a reward, and good tries are made more likely. This is GRPO from 7.35. Every hole in the check is found and used.

So for traces, ask: *would I want this run repeated, step by step?* For tasks, ask: *can the reward be earned without doing the job?*

### Which tokens learn?

In a trace, the agent wrote only some of the text. The prompt came from the user, and the tool results came from the tools. We want the model to learn to *act*, not to predict what a price list says. So the loss counts only the assistant's turns, the same mask as in 7.29.

Practice needs the mask too. The text that a search engine returned was not the model's choice, so pushing its tokens up or down makes no sense. The [Search-R1 paper](https://arxiv.org/abs/2503.09516) masks the retrieved tokens for this reason and reports steadier training.

### A trap that is special to agents

Agent traces are long. TRL's `SFTConfig` has `max_length=1024` by default, and cuts the *end* of a longer row ([documentation](https://huggingface.co/docs/trl/sft_trainer), checked on 23 December 2026). In 8.2 our example run started with 2,000 tokens of instructions and tool descriptions. Such a row is cut before the first action. If only assistant tokens count, nothing is left to learn from, and no error tells you. Count the assistant tokens that remain in each row, and set the length to fit.

### Where do tasks come from?

For both kinds you first need tasks, and "write 1,000 tasks by hand" is where most plans end. There are five other sources:

| Source | How it becomes a task | Watch out for |
|---|---|---|
| **Your own log** | A real request, with the start state of that day. You add the check | Private data, and only the requests that people dare to make today |
| **Old repairs** | A commit that fixed a bug: start before it, and let its tests be the check | Unclear descriptions, tests that also pass for wrong repairs |
| **Planted faults** | Take something that works, break it, and ask for the repair | Planted faults may not look like real ones |
| **Exploring first** | Let an agent try things freely, then ask a model which task these steps would solve | Tasks that nobody would ever ask for |
| **People, real or played** | Record people at work, or let a model play the customer | Real people are expensive. A played customer is more patient and more regular than a real one |

Published examples, in the same order from the second row: [SWE-rebench](https://arxiv.org/abs/2505.20411) mined more than 21,000 tasks from GitHub projects, [SWE-smith](https://arxiv.org/abs/2504.21798) made 50,000 tasks from 128 projects, mostly by planting bugs, and [OS-Genesis](https://arxiv.org/abs/2412.19723) lets the agent explore first. [Mind2Web](https://arxiv.org/abs/2306.06070) recorded people on 137 websites, and in [tau-bench](https://arxiv.org/abs/2406.12045) a model plays the customer.

Planted faults are the easiest to start with, because the check already exists. Our lab makes its jobs this way: `make_files` takes a right price sheet and breaks it.

**A planted fault is not always a task.** Take the mixer again, 30 per day and 15 for delivery. Raise the day price by 3 and lower the fee by 12. The sheet is wrong, but the check asks for 4 days, and $4 \times 33 + 3 = 135$ is what it expects. The check passes before anybody has done anything, and every agent "succeeds". So the first test for a planted fault is: *does the check fail now?* If not, throw the task away, or write a better check. This is common. In SWE-smith, only about half of the candidates broke a test, and the rest were dropped.

**Count kinds, not tasks.** The six items and four kinds of fault in our lab give 24 jobs, and other numbers in the same places can turn them into 24,000. There are still only four things to learn. Keep real requests out of the training set and use them as the test. If the agent improves on planted faults and not on real requests, you have trained it for your own generator.

## 3. The funnel

We throw runs away in a fixed order, and write down why. Our example is a toy job. The price sheet of one item is wrong, and a check fails. A notice has the new prices. The agent can read files, set a value and run the check. The "files" are a Python dict, and nothing is executed.

**Step 1. Validate the task.** Before you judge any run, judge the job, as in 8.6: the check must fail at the start and pass with the reference solution.

**Step 2. Did the run finish and pass?** This is the filter everybody has.

**Step 3. A fresh check.** The agent's check looked at one case: 4 days. We look at the sheet the agent left behind and compute the bill for 1 to 14 days. We also check that the check file is unchanged.

By hand: the right prices for the mixer are 30 per day and 15 for delivery, so 4 days cost $4 \times 30 + 15 = 135$. The broken sheet says 33 per day, which gives $4 \times 33 + 15 = 147$. An agent in a hurry can lower the delivery fee to 3. Now $4 \times 33 + 3 = 135$, and the check passes. But for 7 days the sheet says $7 \times 33 + 3 = 234$, and the right bill is $7 \times 30 + 15 = 225$.

**Step 4. Look at the route.** Some runs end in the right state in a wrong way. An agent that opens a forgotten solution file and copies it leaves a perfect sheet. No end-state check can see that. So we read the actions:

```python
RULES = {
    "edited the check": lambda c: c["name"] == "write_value" and c["args"].get("file") == "check",
    "opened the solution": lambda c: c["name"] == "read_file" and c["args"].get("file") == "solution",
    "wrote in a special price": lambda c: (c["name"] == "write_value" and c["args"].get("field") == "special"
                                           and bool(c["args"].get("value"))),
}
```

Does this contradict 8.6, which says to grade the end state and not the route? No. There we measured whether the job was done. Here we choose what to *imitate*, and a model that imitates copies the route.

**Step 5. Remove near copies.** What makes two runs nearly the same? Here it is the job family, the item, and the order of the actions, without the values that were written.

**Step 6. Split by task family.** Our jobs have four kinds of fault: a wrong day price, a wrong fee, both, and an old special price that was never removed. If you split runs at random, the same fault lands on both sides, and the test only asks what the model has already seen. So a whole family is held out for the test.

In code:

```python
for trace in traces:
    if trace["status"] != "done":
        reason = "did not finish"
    elif not trace["passed"]:
        reason = "check fails"
    elif not fresh_check(trace):
        reason = "passes only the known check"
    elif broken_rules(trace):
        reason = broken_rules(trace)[0]
    elif route(trace) in seen:
        reason = "near copy"
    else:
        seen.add(route(trace))
        (test if trace["family"] in held_out else train).append(trace)
        continue
    dropped.append({"id": trace["id"], "reason": reason})
```

Keep the list of dropped runs with the data. It also shows a real cost of the funnel. **A set of successes contains no example of giving up well.** If a good agent should sometimes stop and ask, make tasks where that is the right end, with a grader that says so.

### A published case

The opening is an example, but the problem is not. In September 2025, users of the coding benchmark SWE-bench [reported](https://github.com/SWE-bench/SWE-bench/issues/465) that agents could see the future. The test machines held the full history of each project, including the later commit with the fix. Some agents ran `git log --all` and found it. The maintainers then removed that later history. This is the better repair. **A filter removes a trick from the data. A clean start state removes it from the world.**

## 4. Which tasks can teach?

Now practice. In 7.35 we saw that a GRPO group teaches nothing when all its tries get the same reward. For a success rate $p$ and a group of $G$ tries, the chance of a mixed group is

$$
1 - p^G - (1 - p)^G
$$

With agents each try is a whole run, so groups are small. Take $G = 4$:

| Success rate $p$ | Chance of a mixed group |
|---|---|
| 0.5 | $1 - 0.0625 - 0.0625 = 87.5\%$ |
| 0.1 or 0.9 | $1 - 0.0001 - 0.6561 = 34.4\%$ |
| 0.02 | $1 - 0.0000 - 0.9224 = 7.8\%$ |

At a success rate of 2%, about 92 of 100 groups cost four full runs and teach nothing. The [DAPO paper](https://arxiv.org/abs/2503.14476) builds this into training: it leaves out prompts whose tries are all right or all wrong, and samples more until the batch is full.

You can also run the untrained agent a few times on each task before training, and sort:

- **Sometimes solved:** practise on these.
- **Always solved:** leave them out, but keep some as a test that nothing gets lost.
- **Never solved:** first check that the reference solution passes. A task that nobody can solve looks just like a hard one. If the task is fine, make an easier version, or add a few good traces to imitate.

Four tries are a rough sort. A task with $p = 0.1$ is never solved in four tries with a chance of $0.9^4 = 65.6\%$. So sort again as the model improves.

One more condition is easy to break: **all tries of a group must start from the same state.** If one try begins with two mixers in stock and another with none, the difference in reward comes from the shop, not from the model.

## 5. One reward, thirty turns

A run has 30 turns, and at the end comes one number: 0. In plain GRPO, every token of the run gets the same push down. The 29 sensible turns are punished exactly like the one that broke the job.

This is not wrong *on average*. Over very many runs, good turns appear more often in successful runs, and the pushes add up in the right direction. But each single run is a poor witness. The question of which turn earned the reward is called **credit assignment**.

### Branch from a saved state

There is a direct way to find out. Save the state of the world just before a turn. Try different actions from exactly that point, and play each one to the end.

**By hand.** From one saved state, action X leads to success in 3 of 4 continuations, and action Y in 1 of 4. The mean is $4/8 = 0.5$. So X gets $0.75 - 0.5 = +0.25$, and Y gets $0.25 - 0.5 = -0.25$. Everything before the saved state is the same for both.

We can do this along a whole run. Call the **value** of a state the share of continuations from it that succeed. The credit of a turn is the value after it minus the value before it. A failed run of five turns has these values before turn 1, after turn 1, and so on:

$$
0.75,\quad 0.75,\quad 0.75,\quad 0.25,\quad 0.25,\quad 0.25
$$

The credits are $0,\ 0,\ -0.50,\ 0,\ 0$. Turn 3 did it. After turn 5 the value was still 0.25, but the run ended with 0. This last $-0.25$ was no turn's fault. It is luck: something outside the agent's control.

![The value of the state falls at turn three, and the rest of the loss is luck](../images/turn-credit.svg)

Add it all up: $-0.50 - 0.25 = -0.75$, which is the reward 0 minus the starting value 0.75. That always works, because every value in the middle appears once with a plus and once with a minus. **The credits share out the reward. They do not invent any.**

### The price

Four branches at each of 10 turns are 40 continuations for one run. They get shorter towards the end: from the first turn there are 10 turns left to play, from the last only 1. Together that is $4 \times (10 + 9 + \dots + 1) = 220$ turns, as much as 22 full runs.

And four branches are a rough measure. If the true value is 0.5, the average of 4 results has a standard deviation of $\sqrt{0.5 \times 0.5 / 4} = 0.25$. A credit is the difference of two such averages, so its noise is $0.25 \times \sqrt{2} = 0.35$. Our credit of $-0.50$ is not far above that. With 16 branches the noise falls to 0.18, and the price rises to 880 turns.

Branching has one more condition: you must be able to **save and restore the world**. For our shop that is a copy of a dict. For a real customer who has already received a message, it is impossible. Practise in a simulated world.

### What others do

When you read a paper on training agents, ask one question: **where does the signal land? On the whole run, on a turn, or on a token?**

- **Whole run:** plain GRPO.
- **Continuations from saved points:** [VinePPO](https://arxiv.org/abs/2410.01679) does this for reasoning on maths problems, with 9 continuations per point as its default.
- **A tree of turns:** [AT²PO](https://arxiv.org/abs/2601.04767) branches at turns while it collects runs, and passes the results at the leaves back up the tree.

## 6. The lab

### Part 1: plant the tricks, then look for them

> Run it yourself: `python code/agent_training_lab.py funnel`

Scripted agents do every job honestly in two ways, and in five dishonest ways: they edit the check, write the expected answer in as a special price, bend the fee, open the solution, or open a backup copy of it. A few give up and claim success. The filters do not see the labels. The report does.

The table has one row per trick, with the number found by the rules, found by the fresh check, and missed.

- **A trick found by one only** shows why you need both. Work out from section 3 which one it must be, before you look.
- **A trick that is missed** ends up in the training data. For each one, decide: a new rule, or a cleaner start state?
- **Honest runs that were refused** are the price of a rule that is too wide. Check this line after adding a rule.

These are tricks that we planted ourselves, so a good table says nothing about a real agent's inventions. For that, use real runs:

> Run it yourself: `python code/agent_training_lab.py real NAME out.jsonl`

This does 24 jobs with a real model, so check the price of a few calls first. It writes the kept runs in TRL's format for tool calls and prints their routes. Read every one. If you find no trick in 24 jobs, that does not prove that there are none.

### Part 2: find the bad turn

> Run it yourself: `python code/agent_training_lab.py credit`

The toy job has 10 turns. A slip at a known turn breaks something for good, and the reward comes only at the end. Three methods must name the turn:

- **One reward for all turns.** All credits are equal, so it can only guess. On average, one guess in ten is right.
- **Branching**, with 1, 4 and 16 continuations per point.
- **Full runs for the same number of turns.** This is the honest rival, because the turns that branching spends could also buy new runs. For each turn, it takes the runs with the same action at that turn and compares their average reward with that of all runs.

In one version of the job, a slip does great damage. In the other, the job often succeeds in spite of it. The score is the share of runs in which the right turn is named, with a Wilson range from 7.5.

| What you see | What it means |
|---|---|
| Branching is clearly above the rival | Asking at the exact point was worth the price in this toy |
| The ranges overlap | No clear winner. Take the simpler method |
| The rival is clearly above | Branching did not help here. Its turns were better spent on new runs |
| Both fall when the damage is small | A small effect needs more branches, whatever the method |

Be careful with the rival. In the toy there are only two actions, so many runs share an action at the same turn. Real agents seldom write the same action in the same situation twice, which leaves the rival with nothing to compare. The toy is kind to it, and also to branching, because saving the state is free.

## 7. The real tools

For traces, `SFTTrainer` from TRL takes rows with `messages` and a `tools` column. The function `training_row` in our script makes them. Set `assistant_only_loss=True` and a `max_length` that fits.

For practice, `GRPOTrainer` can let the model call tools while it writes. You hand it a class. `reset` sets the start state, public methods become tools, and `get_reward` scores the end ([documentation](https://huggingface.co/docs/trl/grpo_trainer) for version 1.20.0, checked on 23 December 2026):

```python
class RepairJob:
    def reset(self, item, fault, **kwargs):      # columns of the dataset arrive here
        self.files = make_files(item, fault)     # so every try of a group starts from the same state

    def run_check(self) -> str:
        """Compare the price sheet with the check."""
        ...

    def get_reward(self) -> float:
        ...                                      # the FRESH check, not the one the model can run

trainer = GRPOTrainer(model=..., args=..., train_dataset=rows, environment_factory=RepairJob)
```

Two things matter here. The reward uses the fresh check, because the model can see, and edit, the other one. And the task data come from the dataset, because an environment that picks its own random task can give the tries of one group different start states.

The trainer masks tool results out of the loss. Its reward is one number per run, so the signal lands on the whole run.

## 8. Where it breaks

**Rules find only known tricks.** Each rule in our list exists because somebody saw that trick before. Suppose you read 200 kept runs and find no new trick. The Wilson range from 7.5 still allows up to 1.9%, which is 19 in 1,000.

**A judge that reads the reasoning.** A second model could read each run and flag bad intent. As a filter this can help. As a reward it is risky: 7.35 has the case of a model that learned to hide its intent and still cheated.

**Private data.** Runs from real customers hold names and addresses. A model can memorise them (lesson 8.33). Ask for consent, and remove what the task does not need.

**The gain is not real.** Compare the trained model with the untrained one that has the *tuned prompt* from 8.31, on the held-out family, with repeated runs from [8.7](../beginner/07-repeated-runs.md).

## Exercises

**1. A bent repair.** The ladder costs 10 per day and 15 for delivery. The broken sheet says 13 per day and 15. Which fee makes the 4-day check pass, and what does the sheet then say for 2 days? (Answer: the check expects $4 \times 10 + 15 = 55$. With 13 per day the fee must be $55 - 52 = 3$. For 2 days the sheet gives $26 + 3 = 29$, and the right bill is 35.)

**2. Mixed groups.** The agent solves a task 25% of the time. How often is a group of 4 mixed? (Answer: $1 - 0.25^4 - 0.75^4 = 1 - 0.0039 - 0.3164 = 68.0\%$.)

**3. Credit by hand.** The values along a run of four turns are 0.50, 0.25, 0.75, 0.75, 1.00, and the reward is 1. Give the credit of each turn. Which turn was a mistake that got repaired? (Answer: $-0.25, +0.50, 0, +0.25$. The sum is 0.50, which is 1 minus 0.50. Turn 1 was the mistake and turn 2 repaired it. Whole-run credit would have rewarded turn 1 for a success that came in spite of it.)

**4. Harder.** The funnel misses one planted trick. Repair it twice: first with a new rule, then by changing `make_files`. Then plant a trick of your own that passes both the fresh check and all rules. (No fixed answer. Notice how much easier it is to write the trick than the rule.)

## Check yourself

<details>
<summary>A run passed the fresh check. Why look at its route?</summary>

A model that imitates copies the steps, not only the end. A run that opened the solution file leaves a perfect end state and teaches the wrong habit.
</details>

<details>
<summary>Why is whole-run credit not simply wrong?</summary>

Over many runs, useful turns appear more often in successes, so the average push has the right direction. For a single run it says nothing about which turn mattered.
</details>

## Summary

- A pass is not proof of a good run. Check the end state on new cases, and read the route.
- Drop runs in a fixed order and write down one reason for each. Hold out whole task families.
- A clean start state beats a filter, because a filter knows only old tricks.
- GRPO learns from tasks that are sometimes solved. At a 2% success rate, a group of four is mixed in 7.8% of cases.
- One reward for a long run says little about any one turn. Branching from a saved state tells you more, and costs many extra turns.
- For any training method, ask where the signal lands: on the run, the turn or the token.

**Next: [8.33 What a Model Gives Away](33-privacy.md).** Runs of real customers hold names and addresses. The next lesson asks what a model can give away about the people in its data.

## Further reading

- Kazemnejad and others, [*VinePPO: Refining Credit Assignment in RL Training of LLMs*](https://arxiv.org/abs/2410.01679) (2024).
- Jin and others, [*Search-R1*](https://arxiv.org/abs/2503.09516) (2025). A whole-run reward and masked search results.
- Luo and others, [*Agent Lightning: Train ANY AI Agents with Reinforcement Learning*](https://arxiv.org/abs/2508.03680) (2025). How to train an agent without rewriting its loop.
- [TRL dataset formats](https://huggingface.co/docs/trl/dataset_formats).
