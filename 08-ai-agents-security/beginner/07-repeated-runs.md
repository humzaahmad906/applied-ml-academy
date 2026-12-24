# 8.7 Once Is Not Enough: pass@k and pass^k

You show the booking agent to the owner of Oddwell Tool Hire. "Refund the delivery fee on B1." It pays back 15 and says so.

The next morning a second customer sends the same request, almost word for word. This time the agent refunds the whole booking.

Nobody changed anything. A language model picks its words with some chance, so one run is one sample. The demo showed that the agent *can* do it. The customer needs to know that it *will*.

By the end you will be able to:

- choose between pass@k (one good run is enough) and pass^k (every run must be good)
- work out both from a handful of runs, and explain the formulas by counting
- put an honest range on the score when runs of one task belong together
- read a public benchmark score and say what is missing

**You need:** lessons [8.6](06-tasks-and-graders.md) and [7.5](../../07-llm-applications/beginner/05-build-the-test-first.md). **Time:** about 2 hours.

The code is in [`code/repeats_lab.py`](../code/repeats_lab.py). No real model has been run for this lesson, so it reports no scores of its own. The numbers are worked by hand, labelled as examples, or linked to a source.

## 1. Any of k, or all of k

Run the agent $k$ times on one task. There are two useful questions.

- **pass@k**: what is the chance that **at least one** of the $k$ runs passes?
- **pass^k** (say "pass hat k"): what is the chance that **all** $k$ runs pass?

Which one matters depends on what happens to the runs.

| | pass@k | pass^k |
|---|---|---|
| What happens to a bad run | You throw it away | A customer gets it |
| You need | A check that can pick the good run | Nothing |
| Example | Five patches, and tests that choose one | Five customers with the same request |
| As $k$ grows | It rises | It falls |

pass@k has a hidden condition. Someone or something must recognise the good run *without knowing the answer*. For code, tests can do that, though not perfectly (lesson 8.15). For a refund there is no second try, because the money is gone.

If each run of a task passes with chance $p$, and the runs are independent, then

$$
\text{pass@}k = 1 - (1-p)^k \qquad\qquad \text{pass\^{}}k = p^k
$$

Put in $p = 0.9$, an example value. Then pass^3 is $0.9^3 = 0.729$ and pass^8 is $0.9^8 = 0.430$. "Works nine times out of ten" sounds good, and it serves eight customers in a row less than half the time.

**How to choose $k$.** Take it from the use, before you see results. For pass@k, it is the number of tries you will pay for. For pass^k, ask how many times the same kind of request should go right in a row before you would trust the agent. This course uses $k = 3$ as a modest bar.

## 2. Estimate it from a few runs

You do not know $p$. You ran one task $n$ times and saw $c$ passes. The tempting move is to take $c/n$ for $p$ and raise it to the power $k$. That is wrong, and a tiny case shows why.

### The tempting way fails

Suppose the truth is $p = 0.5$, and we want pass^2. The right answer is $0.5^2 = 0.25$. We run the task twice. Three things can happen:

| Passes in 2 runs | Chance | Tempting: $(c/2)^2$ | Counting pairs |
|---|---|---|---|
| 0 | 0.25 | 0 | 0 |
| 1 | 0.50 | 0.25 | 0 |
| 2 | 0.25 | 1 | 1 |

Average over many tasks like this one. The tempting way gives $0.50 \times 0.25 + 0.25 \times 1 = 0.375$. That is half as much again as the truth. The last column gives $0.25 \times 1 = 0.25$, which is exactly right.

The tempting way is biased because a power curve bends upwards. A lucky run raises the result by more than an unlucky one lowers it. For pass@k the same mistake pushes the other way, and gives too low a value.

### Count groups instead

Here is the idea behind the last column. You have $n$ runs. Pick $k$ of them. In how many of the possible picks did all $k$ pass?

There are $\binom{n}{k}$ ways to pick $k$ runs from $n$ (read "$n$ choose $k$"). If $c$ runs passed, there are $\binom{c}{k}$ picks that contain only passes. So

$$
\text{pass\^{}}k = \frac{\binom{c}{k}}{\binom{n}{k}}
$$

For pass@k, count the picks where *everything failed*. There are $n - c$ failures, so $\binom{n-c}{k}$ such picks. All other picks hold at least one pass:

$$
\text{pass@}k = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}
$$

**Why is it fair?** Each pick is $k$ separate runs, so each pick has chance $p^k$ of being all passes. The estimate is the average over all picks, and an average of things that are each right on average is right on average. The picks overlap. That changes how much the estimate jumps around, not where its centre is.

The pass@k formula was published with the HumanEval coding test ([Chen and others, 2021](https://arxiv.org/abs/2107.03374)). pass^k was introduced with τ-bench ([Yao and others, 2024](https://arxiv.org/abs/2406.12045)).

**By hand.** Five runs, three passes, $k = 3$. Call the runs P1, P2, P3, F1, F2. There are $\binom{5}{3} = 10$ ways to pick three. Only one of them, P1 P2 P3, is all passes, so pass^3 is $1/10 = 0.1$. None of them is all failures, because there are only two failures, so pass@3 is 1.

```python
def pass_at_k(n, c, k):
    """Estimated chance that at least one of k runs passes, from c passes in n runs of one task."""
    check_counts(n, c, k)
    return 1 - comb(n - c, k) / comb(n, k)                 # comb() is 0 when there are fewer than k failures


def pass_hat_k(n, c, k):
    """Estimated chance that all k runs pass, from c passes in n runs of one task."""
    check_counts(n, c, k)
    return comb(c, k) / comb(n, k)
```

`check_counts` refuses $k > n$. You cannot learn from three runs how five in a row would go.

For a single task the estimate is coarse. With $n = 5$ and $k = 3$, pass^3 can only be 0, 0.1, 0.4 or 1. Read it only as an average over many tasks.

## 3. Task first, then average

Three tasks, five runs each, $k = 3$:

| Task | Passes | Rate | pass@3 | pass^3 |
|---|---|---|---|---|
| easy | 5 of 5 | 1.0 | 1 | 1 |
| middle | 3 of 5 | 0.6 | 1 | 0.1 |
| hard | 1 of 5 | 0.2 | 0.6 | 0 |
| **Mean** | | **0.600** | **0.867** | **0.367** |

(Hard, pass@3: four failures, so $\binom{4}{3} = 4$ of the 10 picks are all failures, and $1 - 0.4 = 0.6$.)

Now the shortcut: 9 of 15 runs passed, so $p = 0.6$ and pass^3 is $0.6^3 = 0.216$. That is far below 0.367. The shortcut pretends that every task has the same chance. In truth the passes are bunched: the easy task has five of them, and it can deliver three in a row every time.

The same gap shows up in published results. The τ-bench paper reports that GPT-4o passed about 61% of its shop tasks in a single run, and about 25% for pass^8. Raising the pooled rate to the power 8 gives $0.61^8 = 0.019$, or 2%. The real figure is more than ten times higher, because some tasks were solved nearly always and others nearly never.

**Score each task first, then average.**

### One average, two agents

Agent A solves half of the tasks every time and never solves the others. Agent B flips a fair coin on each task. Both pass 50% of their runs.

![Two grids of tasks and runs with equal numbers of passes. Agent A's passes fill four whole rows. Agent B's passes are spread over all rows](../images/two-agents.svg)

| $k = 4$ | Agent A | Agent B |
|---|---|---|
| Rate | 0.50 | 0.50 |
| pass@4 | 0.50 | $1 - 0.5^4 = 0.94$ |
| pass^4 | 0.50 | $0.5^4 = 0.06$ |

If you can check the runs and pick, B is far better: it can do almost everything if you let it try. If every run meets a customer, A is far better, and it is easier to repair. You know which half fails, so you can send those requests to a person. With B, any request may go wrong at any time.

So report the plain rate, and next to it the one of the two that fits the use. When pass@k is high and pass^k is low, the agent has the ability and lacks the steadiness: try clearer tools and instructions. When both are low, it cannot do these tasks, and trying again will not help.

## 4. The range: 500 runs are not 500 facts

> Optional, go deeper: the formula with ρ, from "How much less?" to the end of "More runs or more tasks?". Read the start of this section, and "Let the computer do it" at the end, in any case.

You run 100 tasks 5 times each, and 70% of the runs pass (example numbers). How sure is the 70%?

The quick way treats it as 500 independent results. The standard formula gives $1.96\sqrt{0.7 \times 0.3 / 500} = 0.040$, so plus or minus 4.0 points.

But the five runs of one task are not independent. If the first run of "quote the sander" fails because the request is confusing, the other four probably fail too. The fifth run tells you less than a run of a new task would.

**How much less?** Let $\rho$ (rho) be the correlation between two runs of the same task. It is 0 when the runs share nothing, like agent B, and 1 when they always agree, like agent A. Let one run have variance $s^2$. The mean of $n$ runs of one task has the variance

$$
\frac{s^2}{n}\bigl(1 + (n-1)\rho\bigr)
$$

It comes from adding up all pairs: $n$ runs with their own variance $s^2$, and $n(n-1)$ ordered pairs that each share $\rho s^2$, all divided by $n^2$. The part in brackets is called the **design effect**.

With $n = 5$ and $\rho = 0.5$, it is $1 + 4 \times 0.5 = 3$. So 500 runs are worth about $500/3 = 167$ independent ones, and the range is

$$
1.96\sqrt{\frac{0.7 \times 0.3}{167}} = 0.070
$$

That is plus or minus 7.0 points, not 4.0. A gain of 5 points looks solid in the first calculation and not in the second.

### More runs or more tasks?

Suppose you could run each of the 100 tasks forever. The noise between runs disappears, but the variance per task only falls to $\rho s^2$. The range stops at $1.96\sqrt{0.5 \times 0.21/100} = 0.064$, or 6.4 points. After five runs you were already at 7.0.

Now spend the same 500 runs on 500 *different* tasks, once each. All are independent, and the range is 4.0 points. **For a tighter score, add tasks, not runs.** You still need repeated runs, because without them you cannot see pass^k at all. Three to five runs per task is a sensible start.

### Let the computer do it: resample tasks

There is a way without any formula. The **bootstrap** draws as many tasks as you have, at random and with repeats, works out the score, and does this 10,000 times. The middle 95% of the scores is the range. It works if you resample the right thing. Draw whole tasks, with all their runs, and never single runs:

```python
def suite_range(results, score, rounds=10_000, seed=0):
    """(mean, low, high): the mean score over tasks, with a 95% range from resampling WHOLE TASKS."""
    per_task = [score(runs) for runs in results.values()]
    if not per_task:
        raise ValueError("no tasks")
    rng, size = random.Random(seed), len(per_task)
    means = sorted(sum(rng.choices(per_task, k=size)) / size for _ in range(rounds))
    return sum(per_task) / size, means[int(0.025 * rounds)], means[int(0.975 * rounds)]
```

`score` turns the runs of one task into one number, so the same function gives a range for the rate, for pass@k and for pass^k:

```python
results = run_trials(make_run, TASKS, n=5)                 # from lesson 8.6
suite_range(results, rate)
suite_range(results, hat(3))                               # hat(3) scores one task with pass^3
```

**Comparing two agents.** Run both on the same tasks and look at the difference per task (lesson 7.5, section 5). The function already does this. Give it both lists of runs for each task, and a score that subtracts:

```python
both = {task: (old[task], new[task]) for task in old}
suite_range(both, lambda pair: hat(3)(pair[1]) - hat(3)(pair[0]))
```

If the whole range is above zero, the new agent is steadier on tasks like these. If the range includes zero, you have not shown a difference.

## 5. Reading a benchmark

A **benchmark** is a public suite that many people run, so that scores can be compared. But two scores on the same tasks can still answer different questions.

### The protocol is part of the score

Before you compare two numbers, find these for both:

| Ask | Why it changes the score |
|---|---|
| How many tries per task, and who picked the best? | Best of 5 is pass@5. Next to a single run it looks like progress |
| Which tools, and is the internet open? | A public task may have its solution online |
| Limits on steps, time and money | A larger budget solves more tasks |
| Which program around the model? | You measure the pair, model and harness, never the model alone |
| Runs, range and cost | Without them you cannot tell a gain from luck |

### Leaked tasks and broken tasks

**Contamination** means that a model saw the tasks or their answers during training. It then remembers instead of solving, and the score rises while the skill does not. Public tasks are copied to many web pages, so an old public benchmark is always under suspicion.

**Broken tasks** have a grader that rejects right solutions or a request that leaves out something the grader wants. Famous suites have them too.

SWE-bench is a good case, because its tasks are real: fix a bug from a real project, and hidden tests decide. In 2024 OpenAI had engineers review its tasks and published 500 of them as **SWE-bench Verified**. Then:

- **February 2026.** OpenAI [stopped using it](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/). It had audited 138 of the 500, picked because one of its models often failed them. It found serious problems in the tests or the description of 59.4% of those. It also reported that every leading model it tested could reproduce the original fix, or details of the problem, for some of the tasks. It recommended a newer suite, SWE-bench Pro.
- **July 2026.** OpenAI [audited SWE-bench Pro](https://openai.com/index/separating-signal-from-noise-coding-evaluations) and withdrew that advice. Of the 731 public tasks, a review with software agents and a researcher marked 200 as broken (27.4%). A separate review by engineers marked 249 (34.1%). Its summary is about 30%.

(Both pages read on 23 December 2026. OpenAI sells models that are ranked on these suites, so it has an interest here.)

Read the first number with care. It is *not* 59.4% of the benchmark. The 138 were chosen because they were often failed, and broken tasks are often failed. What follows is about $0.594 \times 138 = 82$ flawed tasks, which is at least $82/500 = 16.4\%$ of the suite. Nobody can say from this audit how many flaws sit in the other 362.

Now think about the top of such a leaderboard. If a test demands a detail that the request never mentions, an agent passes by luck or by remembering the original fix. So near the top, a higher score can mean *more* leakage. What to do:

1. Use public benchmarks to make a shortlist, not a decision.
2. Decide with your own private tasks, checked as in lesson 8.6.
3. Read failures *and* passes. Your own suite can have the same flaws.

## 6. The lab

### Part 1: does the method find a known truth?

With a real agent you never know the true rate, so we **simulate**. Each fake task gets a hidden pass rate from a fixed distribution with mean 0.7, spread so that runs of one task tend to agree (a correlation of 0.5). Then each task is "run" five times by drawing random numbers. These are not agents. They test our arithmetic.

One evaluation has 40 tasks. The lab makes 400 such evaluations with a fixed seed, and asks two things.

**Which estimate of pass^3 is centred on the truth?** It compares three: count groups per task, cube each task's rate, and cube the pooled rate. The truth is known exactly from the distribution. The first average should land close to it. From sections 2 and 3 you can say beforehand on which side the other two should land. Decide before you run it. If the first is clearly off, there is a bug.

**Which range keeps its promise?** A 95% range should contain the truth in about 95 of 100 evaluations. The lab counts this for the range over whole tasks, and for a Wilson range that treats all 200 runs as independent. If the second holds the truth much less often, it is too narrow, and you have seen section 4 happen. If both are near 95%, correlation did no harm here. Try `A, B = 7, 3` in the script, which makes the tasks much more alike, and compare.

> Run it yourself: `python code/repeats_lab.py`

### Part 2: a real agent

The same script runs the 12 shop tasks five times each with a real model. That is 60 agent runs with several calls each, so check the price first, and start with `--n 2 --k 2`.

> Run it yourself: `python code/repeats_lab.py --real NAME --save runs.json`

Fix the model, the system prompt, $n$ and $k$ before you start. Then read the output in this order:

1. **The list of tasks.** Which tasks are 5 of 5, which are 0 of 5, and which are in between? A 0 of 5 may be a broken task, so read one of its runs.
2. **The number of different runs per task.** See section 7.
3. **The three scores with their ranges.** With only 12 tasks the ranges will be wide. Twelve tasks can find big problems and cannot rank two good agents.

Then run a second model, or a changed prompt, and compare them per task. If the range of the difference includes zero, keep the cheaper one, or write more tasks. Lesson 8.8 reads the failures in `runs.json`.

## 7. Where it breaks

**Runs that share a cache.** To save money, some systems store an answer and return it when the same request comes again. Then five runs are one run and four copies. pass@5 and pass^5 come out equal, and the agent looks perfectly steady. The lab counts how many of the five runs were different. If that number is 1 for *every* task, suspect a cache. On an easy task, five equal runs can be real. (The provider's prompt cache is harmless here. It saves work on reading and still writes a new reply.)

**"Temperature 0, so one run is enough."** Temperature 0 lowers the randomness of the model's choice of words. It does nothing about customers who word the same request differently. Test the settings that you will ship.

**All tasks pass.** If all 12 tasks score 5 of 5, every resample is perfect too, and the range is from 1 to 1. That is not certainty. The bootstrap can only reuse what it saw. Use the Wilson range on *tasks*: 12 of 12 gives a true share of about 76% to 100%.

**The same words five times.** pass^k tells you how steady the agent is on one wording. Write three versions of the important requests, keep them together as one group, and resample the group.

## Exercises

**1. By hand.** A task passes 4 of 5 runs. Work out pass@2 and pass^2. (Answer: there are 10 pairs. One failure cannot fill a pair, so pass@2 is 1. $\binom{4}{2} = 6$ pairs are all passes, so pass^2 is 0.6.)

**2. The shortcut.** Two tasks, 4 runs each, with 4 and 0 passes. Work out pass^2 the right way, and with the pooled rate. (Answer: 1 and 0, so 0.5. The pooled rate is 0.5, and squared it gives 0.25.)

**3. The design effect (optional, section 4).** 50 tasks, 10 runs each, 80% pass, correlation 0.4. What is the range, and what would the quick way say? (Answer: the design effect is $1 + 9 \times 0.4 = 4.6$, so 500 runs are worth 109. The range is $1.96\sqrt{0.16/109} = 0.075$, or 7.5 points. The quick way says 3.5.)

**4. Read a claim.** "Our agent solves 71% of the suite, up from 68%. 100 tasks, best of 3 runs." Name three problems. (Answer: best of 3 is pass@3, and it is not said whether the 68% was measured the same way. No range is given, and on 100 tasks a gap of 3 points is well inside the noise. Cost and limits are missing.)

**5. Harder (optional, section 4).** You can pay for 300 runs. Use `fake_suite` to compare 300 tasks x 1 run, 100 x 3 and 30 x 10. For each, repeat the evaluation 400 times and record how much the estimated rate varies. Which of the three can estimate pass^3 at all? (Answer: the rate varies least with 300 x 1 and most with 30 x 10. With correlation 0.5 the standard errors are about 2.6, 3.7 and 6.2 points. But one run per task says nothing about pass^3, so 100 x 3 is the smallest honest choice.)

## Check yourself

<details>
<summary>Why not raise the average pass rate to the power k?</summary>

Tasks differ. The passes are bunched in the easy tasks, and those can pass many times in a row. Score each task first, then average.
</details>

<details>
<summary>pass@3 and pass^3 are nearly equal. What does that tell you?</summary>

The agent is consistent: each task passes nearly always or nearly never. Or the runs are copies from a cache. Check that first.
</details>

## Summary

- pass@k: one good run is enough, and something can pick it. pass^k: every run counts.
- Count groups of $k$ runs. Do not raise an observed rate to a power.
- Score each task, then average over tasks.
- Runs of one task belong together. Resample whole tasks, or the range is too narrow.
- A result is: tasks, $n$, $k$, protocol, score, range and cost.
- Public benchmarks leak and contain broken tasks. Decide with your own.

**Next: [8.8 Find the Step That Went Wrong](08-reading-traces.md).** Now you know how often the agent fails. Next we open the failed runs and find out why.

## Further reading

- [Evaluating Large Language Models Trained on Code](https://arxiv.org/abs/2107.03374) (2021). The pass@k formula, with the proof that it is right on average, and a plot of what goes wrong with the shortcut.
- [τ-bench](https://arxiv.org/abs/2406.12045) (2024). Where pass^k comes from.
- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024). Grouped questions, repeated answers and paired comparisons, with the formulas.
