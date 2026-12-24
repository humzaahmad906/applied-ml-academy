# 8.16 Working with a Coding Agent

You ask a coding agent for one thing: "Add a late fee." Ten minutes later you have a function, 14 new tests, all of them green, and a friendly summary.

Then Ben brings back a ladder that costs 10 a day. It was due on Monday at 17:00, and it is Wednesday, 9:00: 40 hours late. The new code charges 10. You expected 20. Your colleague expected 0, because the shop always waives the first late return.

The agent did not fail. It chose. "Late fee" left many things open, it filled them in without a word, and then it wrote tests for its own choices.

Lesson [8.15](15-coding-agents.md) built a coding agent. This one is about your side of the work: what you say before, what you check after, and what it costs.

By the end you will be able to:

- write a spec that can judge the result, and know when not to write one
- keep a repository's instruction file short and useful
- choose the size of a step with a sum
- review code that nobody on your team has written
- run several agents side by side, and know when it stops helping

**You need:** lesson [8.15](15-coding-agents.md), and from course 1 pull requests ([1.17](../../01-python-software-engineering/beginner/17-github-and-pull-requests.md)), tests ([1.19](../../01-python-software-engineering/beginner/19-tests.md)) and automatic checks ([1.22](../../01-python-software-engineering/intermediate/22-automatic-checks.md)). **Time:** about 2 hours.

The code is [`code/spec_check.py`](../code/spec_check.py). It needs no key. All product pages were read on 23 December 2026.

## 1. Count the choices

What does "add a late fee" leave open?

1. Is a short delay free?
2. Does a started day count, or only a full one?
3. Is there a highest fee?
4. Is the price for a late day the normal one?

With only two possible answers each, there are $2^4 = 16$ different programs. All of them are "a late fee". A test cannot help here, because a test needs to know which one you want. An agent may ask you, but it may also pick a common answer and go on. So the first job is to make your decisions visible.

## 2. A spec that can judge

A **spec** is a short text that says what must be true when the work is done. Here is ours:

```markdown
# Late fee

Goal: a customer who brings an item back late pays for the extra time.
May change: pricing.py, tests/test_pricing.py
Not in this job: sending the bill, changing a booking, damaged items.

## Rules

R1. Up to 2 hours late costs nothing.
R2. After that, every started day costs one daily price.
R3. The fee is never more than 5 daily prices.
R4. Hours below zero are a mistake of the caller and raise ValueError.
```

This looks complete. Now take an item that comes back 25 hours late. Does "after that" mean that the days are counted from the due time, or from the end of the two free hours?

- From the due time: 25 hours are two started days, so 20.
- From the end of the free hours: 23 hours are one started day, so 10.

Both follow the text. **Words feel exact to the person who writes them.** So each rule gets examples, and at least one sits at an edge:

| Rule | item | hours_late | Result |
|---|---|---|---|
| R1 | "ladder" | 0 | 0 |
| R1 | "ladder" | 2 | 0 |
| R2 | "ladder" | 3 | 10 |
| R2 | "ladder" | 24 | 10 |
| R2 | "ladder" | 25 | 20 |
| R3 | "ladder" | 120 | 50 |
| R3 | "ladder" | 121 | 50 |
| R4 | "ladder" | -1 | ValueError |

The row with 25 settles the question. Work these results out yourself, before any code exists. If the agent fills in the last column, it writes both the code and the judge.

Three more parts earn their place:

- **The goal** says why, so a guess about a missing case goes in the right direction.
- **May change** is a fence. We will check it with a program.
- **Not in this job** stops helpful extras. Every extra line must be reviewed.

What does *not* belong in it: how to write the code. The exception is a choice that you care about, such as "no new packages".

### When not to write one

A spec costs time. Let $s$ be the minutes to write it, $p$ the chance that the agent builds the wrong thing without it, and $w$ the minutes that you lose then. Write it when

$$
p \times w > s
$$

**By hand**, with example values. A spelling mistake on a page: $p = 0.02$, $w = 5$, and a spec takes 5 minutes. $0.02 \times 5 = 0.1$, far below 5. Just ask. The late fee: $p = 0.6$, $w = 40$ and $s = 10$. $0.6 \times 40 = 24$, above 10. Write it.

Three cases where you should not write one:

- **You can say the whole change in one sentence**, with the file and what "right" looks like.
- **You do not know yet what you want.** Then ask for a quick sketch, look at it, and throw it away. Now you know which questions the spec must answer.
- **It is a bug with a clear symptom.** A failing test is the best spec there is (8.15).

You can also let the agent help. "Ask me questions until you could write the spec" is a good first message. You still give the answers.

## 3. The instruction file

A spec is about one job. Some facts hold for every job: how to run the tests, which folder is generated. These go into a file in the repository that the agent reads at the start.

| Tool | What it reads |
|---|---|
| [Codex](https://learn.chatgpt.com/docs/agent-configuration/agents-md) | `AGENTS.md`, from the top folder down to the one you work in. It stops adding files at 32 KiB in total |
| [Claude Code](https://code.claude.com/docs/en/memory) | `CLAUDE.md`, or `AGENTS.md` if there is no `CLAUDE.md`. The page advises fewer than 200 lines |
| [GitHub Copilot](https://docs.github.com/en/copilot/how-tos/copilot-on-github/customize-copilot/add-custom-instructions/add-repository-instructions) | `.github/copilot-instructions.md`, and `AGENTS.md` |
| [Gemini CLI](https://geminicli.com/docs/cli/gemini-md/) | `GEMINI.md`. The name can be changed in the settings |

[`AGENTS.md`](https://agents.md/) is the shared format. If your team uses several tools, start with that.

### Does it help?

Less than you would think. [Gloaguen and others](https://arxiv.org/abs/2602.11988) (2026) gave several agents real tasks with and without such files. In general, the files did not raise the success rate, and the cost rose by more than 20% on average. The agents did follow the instructions, but the popular overviews of the repository did not help.

An agent finds the folders by itself. What it cannot find is what your team decided and never wrote down. So for each line, ask: **would a good new colleague get this wrong without being told?** If not, delete the line.

```markdown
# Commands
- Run one test file: uv run pytest tests/test_pricing.py
- Before you finish: uv run ruff check, uv run ty check, uv run pytest

# Not obvious
- Amounts are whole numbers, never floats.
- prices.json is generated from the shop's sheet. Do not edit it.
- old_billing/ is still in use, but do not copy its style.
```

Add a line when the same mistake has happened twice.

**What it costs.** Say a file has 200 lines of 12 tokens, which is 2,400 tokens. An agent that takes 40 steps reads it 40 times: 96,000 tokens. A cache makes that cheaper (8.11), but the few lines that matter are still harder to find.

### A wish is not a wall

The file is text for a model, so it works *most* of the time. For "never", use something that does not read: a check in CI, a protected branch, a permission rule, a hook that runs before each command. Lesson [8.21](21-permissions-and-approval.md) explains why.

## 4. Plan, then small steps

![Spec, plan, one step, check, review](../images/where-you-stand.svg)

**Read before writing.** For anything beyond a small change, first ask for a plan and no code: which files, in which order, how each step is checked, what is unclear. [Codex](https://learn.chatgpt.com/guides/best-practices), [Claude Code](https://code.claude.com/docs/en/permission-modes) and [Cursor](https://cursor.com/blog/agent-best-practices) have a plan mode for this. A plan is short to read, and a mistake in it costs one sentence to correct.

Does the plan touch files that you did not expect? Is a rule of the spec missing? Can each step be checked by itself?

If the result is wrong in its basic idea, do not repair it with ten more messages. Go back to the last commit, correct the plan, and start again with a fresh session.

### How small is a step?

Take a job of six steps that need 10 minutes each. Each step goes wrong with a chance of 15% (example values).

**Check after each step.** A wrong step is found at once and done again. On average that is $6 \times 0.15 \times 10 = 9$ minutes of lost work.

**Check only at the end.** Everything after the first wrong step is built on it and must be done again. If step 1 is wrong, that is 60 minutes, for step 2 it is 50, and so on. The first wrong step is number $k$ with chance $0.85^{k-1} \times 0.15$. So the average loss is

$$
0.15 \times (60 + 0.85 \times 50 + 0.85^2 \times 40 + 0.85^3 \times 30 + 0.85^4 \times 20 + 0.85^5 \times 10) = 24.7 \text{ minutes}
$$

(We assume that the second try is right.) Small steps save $24.7 - 9 = 15.7$ minutes and need 5 extra checks. So they pay if one check takes less than $15.7 / 5 = 3.1$ minutes.

If your tests run in ten seconds, let the agent check after every step. If they take half an hour, first make a fast part of them. **The speed of your checks decides how well you can work with an agent.**

Commit after each green step. A commit is the place you can go back to (lesson [1.16](../../01-python-software-engineering/beginner/16-undo-in-git.md)).

## 5. Tests as the judge

Lesson 8.15 showed that a visible test can be passed in the wrong way. In your daily work, the order protects you:

1. You write the examples in the spec.
2. The agent turns them into tests, and nothing else. You compare them with the table.
3. **See them fail.** A test that is green before the code exists tests nothing.
4. Commit the tests.
5. Now the agent writes the code. Tell it not to touch the tests, and check that with the diff.

The agent may add tests of its own, and they help against later accidents. They are not evidence that the code does what you want, because the same misunderstanding is in both. The 14 green tests at the start of this lesson prove that the agent agrees with itself.

And do not accept "all tests pass" as a sentence. Ask for the command and its output, or better, let CI run them.

## 6. Reviewing code you did not write

When a colleague hands you code, somebody has thought about each line. Here perhaps nobody did. The names are good and the comments are tidy, but these signs of careful work are free now.

How often does green code still need changes? METR [asked four maintainers of three open-source projects](https://metr.org/notes/2026-03-10-many-swe-bench-passing-prs-would-not-be-merged-into-main/) to judge 296 pull requests written by agents. The agents dated from mid-2024 to late 2025. Of those that passed the automatic tests, about half would not have been merged, even after correcting for the noise in such judgements. The agents had no chance to answer the review, so this is no fixed limit of what they can do. But it shows that green tests are where the review starts.

Read in this order, and stop at the first serious problem:

1. **The list of files.** Is each one in "May change"? Why is there a new package? Does it really exist, and is it the one you know? (Lesson [8.34](../advanced/34-supply-chain.md) tells what goes wrong there.)
2. **The tests.** Was a check removed, weakened or skipped?
3. **The dangerous lines.** Deleting, writing files, network, passwords, `except`, build and pipeline files.
4. **The rules, one by one.** Point to the lines that do R1, then R2. A rule without lines is missing. **Lines without a rule are extras.** Ask for their removal.
5. **One example by hand**, through the real code. Take 25 hours.
6. **Explain it.** Say aloud what the change does and why. If you cannot, do not merge.

A second agent with an empty context can read the diff against the spec as well. Tell it to report only what breaks a rule, since a reviewer that is asked for problems will always find some. Its "looks good" is not your approval: copies of one model share their blind spots ([8.5](../beginner/05-workflow-or-agent.md)).

**A diff of 1,500 lines** will not be read, whatever you promise yourself. Send it back to be cut into parts.

## 7. Several agents at once

While one agent works, you wait. Why not start three? One rule keeps you out of trouble: *many may read, one writes* (lesson [8.28](../advanced/28-many-agents.md) gives the reasons). If several write, each needs its own area.

**A folder for each.** Two agents in one folder overwrite each other's files, and each sees the other's broken code in its tests. A **worktree** gives one repository a second folder with its own branch:

```bash
git worktree add ../shop-late-fee -b late-fee
git worktree add ../shop-search -b search
git worktree list
git worktree remove ../shop-search        # refuses if there is unsaved work
```

Git [refuses to open the same branch in two worktrees](https://git-scm.com/docs/git-worktree). Claude Code can start in a new one with `--worktree`, and Cursor [makes one for each parallel agent](https://cursor.com/blog/agent-best-practices).

What a worktree does **not** separate:

- **Files that git ignores.** Your `.env` and installed packages are missing in the new folder. Put the setup command into the instruction file.
- **Everything outside the folder.** Both agents start the program on the same port and write to the same test database. Give each its own.
- **Rights.** It is not a box (8.15).

**Split by files, not by topic.** Before you start, write down which files each job may change. If two lists overlap, do the jobs one after the other. Then join one branch at a time, and run all tests after each. Two branches can both be green and break together, without any conflict in git (lesson 1.22).

### You are the slowest part

**By hand.** Each agent delivers a change every 20 minutes, and you need 15 minutes to review one (example values). Three agents deliver 9 changes an hour. You can review 4. After four hours, $4 \times (9 - 4) = 20$ changes wait for you, which is five hours of reading.

How many agents can you feed? $20 / 15 = 1.3$. More agents do not help until the review gets faster: smaller changes, better specs, more checks by a program. If the pile grows, people start to approve without reading. Lesson [8.21](21-permissions-and-approval.md) works out what that costs.

## 8. What it costs

**Tokens.** The model reads the whole session again at every step. With the example sizes of lesson 8.2, a session of $n$ steps reads $T(n) = 2{,}000\,n + 250\,n(n-1)$ tokens. Four jobs of 10 steps in one long session read $T(40) = 80{,}000 + 390{,}000 = 470{,}000$. The same four in fresh sessions read $4 \times T(10) = 4 \times 42{,}500 = 170{,}000$. **A new job gets a new session.** A cache lowers both prices, but the old jobs also distract.

Set a limit on steps or money for anything that runs while you are away.

**Your time.** In early 2025, METR let [experienced developers](https://metr.org/blog/2025-07-10-early-2025-ai-experienced-os-dev-study/) do tasks in their own projects with and without AI. With it they needed 19% *longer*, and afterwards they believed that they had been 20% faster.

The tools have changed since. In a [later round](https://metr.org/blog/2026-02-24-uplift-update/), developers from the first study needed about 18% less time with AI (range: 38% less to 9% more), and newly recruited ones 4% less (15% less to 9% more). Both ranges include zero. METR also warns that many developers no longer wanted to do certain tasks without AI, which probably hides part of the gain. So nobody can give you one number.

Measure your own. For two weeks, let a coin decide for each task: with or without the agent. Count the time until the change is *merged*, including the review and the repairs.

## 9. Skills you must keep

An agent moves your work from writing to deciding and checking. For that you must read code and find faults, and you learned both by writing code.

[Shen and Tamkin](https://arxiv.org/abs/2601.20245) (2026) tested this with 52 mostly junior engineers who learned a new Python library. One group had an AI assistant. In a quiz afterwards, [that group averaged 50%, and the other 67%](https://www.anthropic.com/research/AI-assistance-coding-skills). The largest gap was in finding faults, the very skill that you need to supervise an agent. The group with AI was not clearly faster. (The study was published by a company that sells such an assistant.)

It also mattered *how* people used it. Those who let it write everything, or let it repair every error, scored below 40%. Those who asked for explanations, or asked only about ideas and wrote the code themselves, scored 65% or more. These groups were very small, so take them as a hint.

Habits that follow:

- **Predict first.** Before you read the agent's repair, say where you think the fault is.
- **When a subject is new, write it yourself** and ask questions. Hand over what you have done many times.
- **Debug one problem a week without help.**
- **Do not merge what you cannot explain.** This one rule keeps most of the skill alive.

In this course, use the agent as a teacher and not as a writer. An exercise that you hand over is worth nothing.

## 10. The lab: test your spec

A spec is a judge. As in lesson 1.19, we test the judge with code that is wrong on purpose. `spec_check.py` does three small jobs:

1. **`check_spec`** asks whether each rule has an example, whether there is a fence, and whether there are words such as "properly" that nobody can check.
2. **`run_examples`** calls the real function with every example and compares.
3. **`check_diff`** reads the output of `git diff`. It reports files outside the fence, checks that vanished from tests, skipped tests, and an `except` that can hide an error.

> Run it yourself: `python code/spec_check.py`

It plays the late fee with one right version and five wrong ones, and then a bad diff.

- **Each wrong version should fail at least one example.** Before you look, write down which one you expect for each. Two versions fail at the same row. Which row is it, and what would happen without it?
- **In the diff**, find the test that still contains `assert` and checks almost nothing.

Then use it on a job of your own:

> Run it yourself: `git diff main...HEAD | python code/spec_check.py --spec SPEC.md --diff -`

No message does not mean that the change is good. It means that you can spend your time on the harder questions. `--function` runs the code, so use the box of 8.15 if nobody has read it.

## 11. Where it breaks

**The spec is wrong.** Then the agent builds the wrong thing perfectly. Show the table of examples to the person who wanted the feature. They can check numbers without reading code.

**The spec gets old.** After three changes, the text describes an old version. Keep the examples as tests, which cannot get out of date quietly.

**Text from strangers steers the agent.** An issue, a web page or a package's README is input. It can contain instructions (lesson [8.19](19-prompt-injection.md)). An agent that reads such text should not also hold your keys and the right to push.

## Exercises

**1. By hand.** Your check takes 6 minutes. A job has four steps of 10 minutes, each wrong with a chance of 20%. Compare a check after each step with one check at the end.

**2. Find the hole.** All eight examples of our spec use the ladder. Write a wrong version that passes all of them. Which row stops it?

**3. Sort.** Where does each belong: spec, instruction file, or an enforced rule? (a) "Never push to main." (b) "A refund above 100 needs two approvals." (c) "Run the tests with `make test-fast`." (d) "Put spaces around operators."

**4. Write.** Turn this wish into a spec: "Customers should get a discount when they book often." Find at least four open questions, answer them yourself, and give each rule an example at an edge. Let `check_spec` read it.

**5. Harder.** `check_diff` cannot see that the new `assert` in the bad diff is weaker. Report each `assert` in a test that contains no comparison. When is such a line all right?

<details>
<summary>Answers</summary>

1. After each step, the lost work is $4 \times 0.2 \times 10 = 8$ minutes. At the end: $0.2 \times (40 + 0.8 \times 30 + 0.64 \times 20 + 0.512 \times 10) = 0.2 \times 81.92 = 16.4$ minutes. You save 8.4 minutes and pay for 3 extra checks of 6 minutes, which is 18. So check once at the end, or make the check faster than $8.4/3 = 2.8$ minutes.
2. Replace `PRICES[item]` by `10`. A row with the cement mixer, 3 hours and the result 30 stops it.
3. (a) Enforced: a protected branch. (b) The spec of that feature, with examples at 100 and 101. If it is a rule of the shop, the program must enforce it too. (c) Instruction file. (d) None of them. The formatter does it.
4. No single answer. Typical questions: how many bookings count as often, in which period, do cancelled ones count, does it apply to the delivery fee, can it be added to another discount?
5. With `ast`, look for `Assert` nodes whose `test` is not a `Compare`. It is all right when the function returns `True` or `False`, as in `assert is_allowed(100, 100)`. So report it as a place to look at, not as an error.
</details>

## Check yourself

<details>
<summary>The agent wrote the code and 14 tests, and all pass. What do you know?</summary>

That the code does what the agent understood. Whether that is what you wanted, only examples from you can show.
</details>

## Summary

- A short request leaves many programs open. Write down the choices, and settle the words with examples at the edges.
- No spec for a change that fits in one sentence. No spec before you know what you want.
- The instruction file holds what a good newcomer would get wrong. What must never happen belongs in a check.
- Plan first, then small steps. How small depends on how fast your check is.
- Your examples judge the code. The agent's own tests do not.
- You are the slowest part. Measure the time until the merge, and keep the skills that you need for checking.

**Next: [8.17 Project 2: An Agent You Can Trust With Bookings](17-project-booking-agent.md).** You have all the parts for real work. The next project joins them for a job in which mistakes cost money: the shop's bookings.

## Further reading

- Official advice from three makers: [Codex](https://learn.chatgpt.com/guides/best-practices), [Claude Code](https://code.claude.com/docs/en/best-practices) and [Copilot](https://docs.github.com/en/copilot/tutorials/cloud-agent/get-the-best-results). The last one lists jobs to keep for yourself.
- [Evaluating AGENTS.md](https://arxiv.org/abs/2602.11988) (2026).
