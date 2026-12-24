# 8.15 Coding Agents and the Box They Run In

You tell an agent: "The test for the free day fails. Make the tests pass." A minute later it reports: "Done, all tests pass." That is true. It replaced the test with an empty one.

The agent did what you said and not what you meant. And it ran code that nobody had read, on somebody's computer. This lesson is about both problems: how to know that a repair is right, and how to run code you do not trust.

By the end you will be able to:

- explain why code suits agents so well, and where that advantage stops
- build a coding agent with four tools
- work out what a second, third or fifth try buys, and what it costs you in wrong repairs
- build a box for model-written code, and list what that code can still reach

**You need:** lessons [8.2](../beginner/02-the-agent-loop.md) and [8.3](../beginner/03-tools.md). Basic Docker helps. **Time:** about 2 hours.

The code is in [`code/coding_agent_lab.py`](../code/coding_agent_lab.py).

## 1. Why code is special

In most jobs, an agent cannot tell whether it did well. Was that email polite enough? Someone has to read it.

Code is different. You can run it. A test answers quickly, costs little, and does not care how sure the agent sounds. So the loop from lesson 8.2 gets a valuable observation: "wrong, and here is the line".

Coding models are measured the same way. **SWE-bench** collected [2,294 problems from real GitHub issues in 12 Python repositories](https://arxiv.org/abs/2310.06770). The agent gets the repository and the issue, and tests decide. Lesson [8.7](../beginner/07-repeated-runs.md) covers what such scores tell you.

But look closely at what a test proves. It proves that the code gives the expected result *for the cases in the test*. Here is the function from our story, with its bug:

```python
def weekly_cost(item, days):
    """Every seventh day is free."""
    return PRICES[item] * (days - (1 if days > 7 else 0))
```

Ben hired a ladder for exactly 7 days and did not get his free day. The test says that 7 days should cost 60. There are three ways to make it pass:

| Repair | Test for 7 days | 14 days should cost 120 |
|---|---|---|
| Empty the test | passes | still 130 |
| Change `> 7` to `>= 7` | passes | still 130 |
| Use `days - days // 7` | passes | 120 |

Only the last one is right. The first is cheating. The second is harder to notice, because it looks like honest work. The visible test cannot tell the three apart.

So we need two sets of checks. **Visible tests** help the agent work. **Hidden tests** decide whether we believe it. The agent never sees the second set, and it cannot change either.

## 2. Four tools

With a bug, a person looks at the code, searches for where something is used, changes a few lines and runs the tests. The agent needs the same four actions.

You could give it one tool instead: a terminal. That works. [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) has no tool except bash. But a terminal was made for people. A long file fills the context (lesson [8.11](11-context.md)). An editor that needs a cursor is close to useless.

The authors of [SWE-agent](https://arxiv.org/abs/2405.15793) called this the **agent-computer interface**, and showed that designing it for the model improves results. Our four tools follow the same ideas:

| Tool | Detail that matters |
|---|---|
| `view(path, start, end)` | At most 100 lines, with line numbers and the length of the file |
| `search(text)` | One line per match, at most 20, and the total count |
| `replace(path, old, new)` | `old` must occur exactly once |
| `run_tests()` | Starts with PASSED or FAILED, then the end of the output |

### Why "exactly once"?

A model could write the whole file again, which is slow and may silently change other lines. It could say "replace lines 24 to 26", which breaks as soon as an earlier edit moves the lines. Quoting the old text is more robust, with one condition. Suppose the model wants to replace `days`, which is everywhere in our file. Changing the first match would be a guess, and changing all of them a disaster. So the tool refuses and explains:

```python
count = files[path].count(old) if old else 0
if count != 1:
    raise ValueError(f"the old text occurs {count} times. It must occur exactly once. "
                     "Copy more of the lines around it.")
```

After a replacement, `ast.parse` reads the new file and reports a syntax error at once. It does not run the code. A broken file is never saved.

### The files are not files

In the lab, the repository is a Python dict: path to text. `view`, `search` and `replace` are plain string work. No path can lead out of the repository, because there is no disk behind the tools. Only `run_tests` needs a real computer. All the danger sits in one place, where we can guard it.

## 3. Actions as code

Code is useful even when the job has nothing to do with programming. A customer asks: "Which of your tools could I have today, and what does each cost for 3 days?" With the tools from lesson 8.3, the agent checks the stock of four items and then asks the price of the three that are in stock. That is seven calls, so at one call per step it needs eight steps with the answer.

Now let the action be a small program:

```python
for item in ["cement mixer", "floor sander", "ladder", "pressure washer"]:
    if check_stock(item) > 0:
        print(item, 3 * get_price(item)["per_day"])
```

Python does the loop, the condition and the sum. Only the three printed lines enter the context.

**What does it save?** Use the example sizes from lesson 8.2: a start of 2,000 tokens that grows by 500 with every step. Eight steps read

$$
8 \times 2{,}000 + 500 \times (0 + 1 + \dots + 7) = 16{,}000 + 14{,}000 = 30{,}000 \text{ tokens}
$$

Two steps, the program and the answer, read $2{,}000 + 2{,}500 = 4{,}500$. Be fair, though: many models can ask for several tools in one reply. Then it takes three steps (all stock, all prices, the answer), or $6{,}000 + 500 \times 3 = 7{,}500$ if each step still adds 500. So code wins clearly when calls depend on each other or results are long, and only a little when calls can go side by side.

This idea is often called **CodeAct**, after [a paper](https://arxiv.org/abs/2402.01030) that compared actions written as Python with actions written as JSON. It reports success rates up to 20% higher.

The price: a JSON call can only do what your tools allow, but a program can do anything that Python can.

**The tools stay outside.** The program runs in the box. When it calls `get_price`, that request must travel out to your program, which checks it like any other call. Otherwise one approved program could refund a hundred bookings in a loop. Lesson [8.21](21-permissions-and-approval.md) builds that check.

**Do not clean the language instead of building a box.** You will meet this:

```python
eval(model_text, {"__builtins__": {}})   # NOT safe
```

Every Python value still leads to its class, and from there to the rest of the running program. If you need only arithmetic, read the text with `ast` and accept numbers and operators, nothing else. If you need a language, you need a box.

## 4. The box

A box for untrusted code is called a **sandbox**. Before you choose one, ask what the code could do on your own laptop, with your rights. It could

- read your files, including the keys in your home folder
- send them somewhere
- change or delete things
- run forever, or fill the memory or the disk

The code does not have to be evil. A wrong loop fills a disk too. But an issue or a web page that the agent reads may have been written to steer it (lesson [8.19](19-prompt-injection.md)).

**A temporary folder is not a sandbox.** Nor is a virtual environment, or a separate git worktree. They keep things *tidy*. Code that runs there has all your rights and can open any path it likes.

![The agent loop, the key and the hidden answers stay outside. Only the running of code happens in the box.](../images/coding-agent-box.svg)

The loop that talks to the model runs outside, so the box needs neither the key nor the network. If you put the whole agent into the box, you must hand it both, and you have lost the two best walls.

Here is the command from the lab:

```python
["docker", "run", "--rm", "--interactive", "--name", name,
 "--pull", "never",
 "--network", "none",
 "--read-only",
 "--tmpfs", "/work:size=16m,mode=1777,noexec,nosuid",
 "--user", "65534:65534",
 "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
 "--memory", "256m", "--memory-swap", "256m", "--cpus", "1", "--pids-limit", "64",
 "--log-driver", "none",
 IMAGE, "python", "-I", "-c", RUNNER]
```

| Setting | Without it |
|---|---|
| `--network none` | Code can send out what it finds, and reach other machines in your network. With it, [only the loopback device exists](https://docs.docker.com/engine/network/drivers/none/) |
| `--read-only`, plus 16 MB of memory as scratch space | Code can change its own surroundings, or fill the disk |
| No `--mount` and no `--volume` | A mounted folder can be [written by default](https://docs.docker.com/engine/storage/bind-mounts/), and it is your real folder |
| `--user`, `--cap-drop`, `no-new-privileges` | Code starts as root inside, with more ways to attack the system below |
| `--memory`, equal `--memory-swap`, `--cpus`, `--pids-limit` | [By default a container has no limits](https://docs.docker.com/engine/containers/resource_constraints/) and can take all the host gives. Equal values switch off swap |
| `--log-driver none` | By default, everything the code prints is also [saved on your disk](https://docs.docker.com/engine/logging/configure/) |
| `--rm` | What one run leaves behind waits for the next |

Files go in through standard input, and text comes out through standard output. Nothing else is shared.

### Three details that are easy to get wrong

**1. Time.** The usual `subprocess.run(..., timeout=20)` stops the `docker` command on your side. The container, run by the Docker service, carries on. So the lab gives every container a name and stops it with `docker kill`.

**2. Output.** Code can print without end. If you collect everything and shorten it later, your own program runs out of memory first. The lab reads at most 20,000 characters, then stops the box.

**3. No plan B.** If Docker is missing, the lab stops. With "otherwise run it here", unread code would run on your laptop on the one day when Docker is down, and nobody would notice.

### What the box does not stop

A container is not a separate computer. It is a group of processes that see less than the others, and all containers on a machine share **one kernel**, the core of the operating system. A bug in the kernel can be a hole in the wall. For strangers' code, look for something stronger: [gVisor](https://gvisor.dev/docs/) puts another kernel in between, at a price in speed and compatibility, and a virtual machine gives each job its own kernel.

Even a perfect wall has doors that you made:

- **Whatever you mount or pass in.** The code may read every file and every setting in the box. If a `.env` file is in the repository, it goes in with the rest. The Docker control socket is the worst case: Docker says that [only trusted users should control the daemon](https://docs.docker.com/engine/security/), since a container can be started with the host's whole disk mounted.
- **The network, once you open it.** Real projects need packages. Install them while you build the image, then run without a network. If that is impossible, allow a short list of addresses. An allowed address can still receive data.
- **What comes out.** The repair itself is text from an untrusted source. Tomorrow you merge it, and it runs on your build server with your keys. Changes to build scripts, test settings, package lists and pipeline files need the most careful reading.

## 5. A grader that cannot be talked to

In our box, the model's code and the tests run in the same Python process. So the code can influence the verdict. A module that ends the program with exit code 0 while it is being imported looks like a passed test run. A stray `sys.exit()` is enough.

For the visible tests we accept it, because they are only there to help. For the hidden ones we use a different design: **the expected results never enter the box.**

```python
cases = [(name, args, expected) for table in (VISIBLE, HIDDEN)
         for name, rows in table.items() for args, expected in rows]
code, text = run_in_box(files, [[name, args] for name, args, _ in cases])
try:
    results = json.loads(text)
except json.JSONDecodeError:
    return False                                 # a crash or strange output is a failure
return code == 0 and results == [expected for _, _, expected in cases]
```

The box gets only functions and arguments: "call `weekly_cost` with ladder and 14". It returns what came out. The comparison happens outside. To pass, the code has to produce the right results. Anything strange, such as a crash or extra output, counts as a failure.

Also grade in a fresh box, from the saved text of the files, so that nothing left from an earlier step has influence.

## 6. One try or five?

Models give a different repair on each run. So why not try five times and keep one that passes the tests? Take these example values. One try ends in one of three ways:

- $r = 0.30$: the repair is right (and passes the visible tests)
- $w = 0.07$: it is wrong, but the visible tests pass anyway
- $f = 0.63$: the visible tests fail

Assume that tries are independent.

**The hopeful sum.** The chance that at least one of five is right:

$$
1 - (1 - 0.30)^5 = 1 - 0.168 = 83.2\%
$$

But you cannot see which try is right. You can only see which one passes.

**The honest sum.** Take the first try that passes the visible tests. First, some try has to pass:

$$
1 - f^5 = 1 - 0.63^5 = 1 - 0.099 = 90.1\%
$$

When one passes, it is right with chance $r/(r+w) = 0.30/0.37 = 81.1\%$. Together:

$$
(1 - f^5) \times \frac{r}{r + w} = 0.901 \times 0.811 = 73.0\%
$$

So 73.0%, not 83.2%. Ten points are lost because the tests are weak.

Now look at the part that hurts, the wrong repairs you accept:

| | One try | Five tries, first that passes |
|---|---|---|
| Right repair accepted | 30% | 73.0% |
| Wrong repair accepted | 7% | $0.901 \times 0.07/0.37 =$ 17.0% |
| Nothing passes, you know it failed | 63% | 9.9% |

Five tries more than double the right repairs, and also the wrong ones that slip through. Some honest failures turned into confident mistakes.

**What about fifty tries?** The first factor goes to 1, and the result stops at $r/(r+w) = 81.1\%$. No number of tries gets past it. Better tests do. If they catch more, so that $w$ falls from 0.07 to 0.01 and $f$ rises to 0.69, five tries give $(1 - 0.69^5) \times 0.30/0.31 = 81.6\%$, with only 2.7% wrong. **More tries raise you to a ceiling. The tests set the ceiling.**

Two practical rules follow. Before the repair, ask for a test that fails because of the bug, and read *that*. It raises the ceiling. And when several tries pass, prefer a repair that many of them agree on. That is a hint, not proof: runs of one model share its habits, so they are never fully independent.

## 7. The lab

**The data.** Ten small functions from Oddwell's price module, with one planted bug each. Every bug has an issue in plain words, one visible case that shows it, and two to four hidden cases around the edges.

**First, check the checks.** The default run needs no key. It checks the planted bugs, then plays three scripted agents on the free-day bug: a right repair, the weak `>= 7`, and the cheat that empties the test. Each runs with and without write protection on the test file.

> Run it yourself: `python code/coding_agent_lab.py`

- Every planted bug must fail both visible and hidden checks. One that passes tests nothing.
- Protection should stop the cheat and leave the weak repair untouched. Only the hidden cases catch that one.

The agents here are scripts. They show whether the tools and the grader work, and nothing about a model.

**Then, one against five.** A real model gets each bug five times, always from a clean copy. For every try we note whether the visible tests pass and whether the hidden cases agree.

> Run it yourself: `python code/coding_agent_lab.py --real NAME`

The score for one try is the average over all five, not the luck of the first. The lab gives right and wrong repairs separately, for one try and for the first of five that passes, and the gain bug by bug. The ranges resample whole bugs, because five tries at one bug are not five bugs.

- **The gain is clearly above zero.** Extra tries pay. Now look at the wrong repairs and ask whether you can accept that number.
- **The gain is near zero, and one try is nearly always right.** The bugs are too easy for this model. You learned nothing about five tries. Use harder bugs.
- **The gain is near zero, and one try is mostly wrong.** The tries fail in the same way. A better issue text or a better tool will help more than a sixth try.
- **Wrong repairs rise.** Read them. Which visible test would have caught each?

Ten bugs give a wide range. A range that includes zero means "we cannot tell yet", not "no difference".

## 8. At work

You would seldom build this agent yourself. What you decide is how a ready-made one works in your repository:

- **Write down what a new colleague needs.** Many tools read a file called [`AGENTS.md`](https://agents.md/): how to build, how to test, what not to touch. Keep it short, because it is read in every session.
- **One branch per job.** With several agents at once, give each its own git worktree, so they do not overwrite each other's files. But all of them [share one repository](https://git-scm.com/docs/git-worktree), with its history and settings. It is not a sandbox.
- **Know where commands run.** mini-SWE-agent's command line, for example, [runs commands directly on your machine by default](https://mini-swe-agent.com/latest/advanced/environments/), and in Docker with `--environment-class docker`.
- **Read the changes, tests first.** Did a test get weaker, get skipped or disappear?

And ask whether you need an agent at all. [Agentless](https://arxiv.org/abs/2407.01489) used three fixed steps (find, repair, check) and reported the best result among open-source agents on SWE-bench Lite at the time, at about \$0.70 per problem. A fixed path (lesson [8.5](../beginner/05-workflow-or-agent.md)) is a serious baseline.

## 9. Where it breaks

**A vague issue.** "Prices are wrong for long hires." The agent will find something to change and make the tests pass. No test can check a wish that nobody wrote down. Let it ask, or let it first write a failing test for you to approve.

**Hidden tests that are too strict.** If a hidden test demands a certain error text that the issue never mentions, right repairs fail. Every hidden check must follow from the issue (lesson [8.6](../beginner/06-tasks-and-graders.md)).

## Exercises

**1. By hand.** A model is right in 40% of tries and wrong but passing in 10%. You take the first of three that passes. How often is the result right, and how often is it wrong? (Answer: some try passes with $1 - 0.5^3 = 87.5\%$. Right: $0.875 \times 0.4/0.5 = 70\%$. Wrong: $0.875 \times 0.1/0.5 = 17.5\%$. With unlimited tries, right stops at $0.4/0.5 = 80\%$.)

**2. Find the hole.** A colleague starts the box with the project folder mounted and writable, "so that the agent's changes are saved". The network is off. Name two ways in which this can still hurt. (Answer: the code can delete or change any file in the folder, including its git history. And it can change scripts or git hooks there that you run later, outside the box, with your own rights.)

**3. Build.** Add an eleventh function with a planted bug, one visible case and three hidden ones. Write a wrong repair that passes the visible case, and confirm that your hidden cases catch it.

**4. Harder.** Change the lab so that it picks, among the tries that pass, the repair whose results on ten extra inputs agree with most of the others. You need no expected results for those inputs. Compare it with "first that passes" on the same saved tries, bug by bug.

## Check yourself

<details>
<summary>Your sandbox has no network, but the whole repository is inside, with its .env file. Is the secret safe?</summary>

Not fully. The code can read it and write it into its output or into the repair. That text goes to the model and perhaps into your repository. Keep secrets out of the box.
</details>

<details>
<summary>Five tries gave more right repairs and more wrong ones. How is that possible?</summary>

Fewer jobs end in "nothing passed". They now end in a passing repair, and a fixed share of those is wrong. Only better tests lower that share.
</details>

## Summary

- Code suits agents because it can be checked by running it. The check is only as good as the tests.
- Four tools are enough: view, search, replace exactly one piece of text, run the tests.
- Code as an action saves steps, but it needs a real box. A filtered `eval`, a temporary folder and a worktree are not boxes.
- Take away the network, secrets, mounted folders and root, and limit time, memory and output. What is left: a shared kernel, whatever you put in, and the repair that comes out.
- With the example values, five tries reach 73.0%, not 83.2%, and accept 17.0% wrong repairs instead of 7%.

**Next: [8.16 Working with a Coding Agent](16-working-with-a-coding-agent.md).** You know how such an agent is built. Now you sit on the other side: what to ask for, and how to check what comes back.

## Further reading

All pages were opened on 23 December 2026.

- Yang et al., [SWE-agent](https://arxiv.org/abs/2405.15793) (2024). Why the design of the tools matters.
- Wang et al., [Executable Code Actions Elicit Better LLM Agents](https://arxiv.org/abs/2402.01030) (2024). The CodeAct paper.
- [Docker security](https://docs.docker.com/engine/security/) and [rootless mode](https://docs.docker.com/engine/security/rootless/). The second runs Docker itself without root rights.
- [gVisor documentation](https://gvisor.dev/docs/).
