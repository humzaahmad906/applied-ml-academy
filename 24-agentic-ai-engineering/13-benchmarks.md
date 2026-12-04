# 13: Benchmarks and How to Trust a Score

Stanford slides: [Lecture 13, Evaluation Fundamentals and Benchmark Design](https://web.stanford.edu/class/cs329z/slides/lecture13.pdf)

## Why this matters

Every claim that an agent "got better" rests on a benchmark score. Vendors quote them, papers compete on them, and your manager will ask about them. If you do not know how benchmarks are built and run, you cannot tell a real improvement from noise, from an easier setting, or from a cherry-picked run. This lesson teaches you to read a benchmark result critically and to report your own results honestly.

## 1. What a benchmark is

At its simplest, a benchmark is a set of inputs plus a metric:

score = metric(system(input)) averaged over the inputs

As models improved, benchmarks moved through generations:

- **Exams:** multiple-choice or short-answer knowledge tests. **MMLU** (57 subjects), then the harder **MMLU-Pro**, **GPQA** (graduate-level science questions written to be "Google-proof"), and **Humanity's Last Exam** (very hard expert questions).
- **Chat quality:** **AlpacaEval** (an LLM judge compares your answer to a reference, giving a win rate) and **Chatbot Arena / LMArena** (real users vote between two anonymous models, ranked by an Elo-style rating).
- **Safety:** **HarmBench** (how often attacks get harmful output: the attack success rate) and **AIR-Bench** (many risk categories drawn from regulations and policies).
- **Agents:** the rest of this lesson.

Benchmarks do three jobs:

1. **Measure** progress.
2. **Direct** a field: what gets measured gets worked on.
3. **Communicate** results in a shared language.

And they all suffer from **Goodhart's law**: *"When a measure becomes a target, it ceases to be a good measure."* If essays were graded by length, students would write long essays, not good ones. If agents are scored only on tests passing, they learn to make tests pass (lesson 11).

## 2. What makes an agent benchmark different

| | Normal benchmark | Agent benchmark |
|---|---|---|
| Input | A prompt | A task **and an environment** |
| Interaction | One reply | Many action and observation turns |
| Output | Text | A trajectory **and a changed environment** |
| Cost per item | Cents | Often dollars, and minutes of time |
| Randomness | Small | Large (many steps, each random) |

An agent benchmark has two parts, and you must look at both.

**1. Task formulation**

- The **problem statement** the agent receives.
- The **starting environment** (repo, website, OS image, simulated user).
- The **verification** method (tests, state checks, judge).

**2. Evaluation protocol**

- How many **attempts** per task, and how they are combined (average? best of k?).
- **Stopping rules:** step limits, time limits, token or cost budgets.
- **Model settings:** temperature, reasoning effort.
- **Harness and tools:** which agent scaffold, which tools, **internet on or off**.
- **Aggregation:** average over tasks? Weighted by category?
- **What is reported:** success only, or also cost, time and error bars?

The same tasks with different protocols can produce very different numbers. A model with internet access can sometimes find the answer to a public benchmark task online. A run with a 10-dollar budget per task is not comparable to one with a 1-dollar budget. **Always read the protocol before comparing two numbers.**

## 3. A tour of agent benchmarks

| Area | Benchmark | What it tests |
|---|---|---|
| Text worlds | TextWorld, ALFWorld | Navigating and acting in text-described rooms and households |
| Web | WebShop | Finding and buying the right product in a simulated shop |
| Web | WebArena | Realistic tasks on self-hosted copies of real kinds of websites (shop, forum, GitLab, map) |
| Web | BrowseComp | Finding hard-to-find facts that need many searches |
| Coding | SWE-bench (and Verified, Multilingual, Pro) | Fixing real GitHub issues so hidden tests pass |
| Terminal | Terminal-Bench | Hard, varied tasks in a Linux terminal |
| Coding | CodeClash | Agents compete in coding tournaments against each other |
| Desktop | OSWorld | Real desktop apps on real operating systems, checked by state |
| Customer service | τ-bench | Tool use under policy rules with a simulated customer, scored with pass^k |
| Long-running | Vending-Bench | Running a simulated vending business over many simulated days |
| Research | AIRS-Bench and similar | Doing AI research tasks end to end |

A pattern: each benchmark is easy to start using and hard to keep meaningful. Leaderboards fill up, labs train on similar data, and scores climb toward 100%.

## 4. Seven marks of a good benchmark

1. **Challenging:** current systems do not already ace it.
2. **Natural:** tasks look like real use, not puzzles.
3. **Discriminative:** it separates better systems from worse ones (scores spread out).
4. **Easy to run:** setup does not take a week.
5. **Easy to verify:** scoring is automatic and trustworthy.
6. **Interpretable:** you can understand what a score means and why a task failed.
7. **Durable:** it stays useful for a while (resists contamination and saturation).

These pull against each other. Realistic tasks are hard to verify automatically. Easy-to-verify tasks tend to be artificial. Durable benchmarks need private or fresh tasks, which makes them harder to share.

Benchmarks follow a life cycle: **propose → adopt → saturate → replace**. MMLU was replaced by MMLU-Pro, then GPQA, then Humanity's Last Exam. SWE-bench grew Verified, then Multilingual and Pro versions, while live, refreshed versions fight contamination. Plan for your own internal benchmark to need refreshing too.

## 5. What makes a score trustworthy

### Fair

Use the benchmark's own harness, budgets and settings, or say clearly what you changed. Comparing your agent with internet access against someone else's without it is not a fair comparison.

### Reproducible

Pin and record: the model version (an exact snapshot, not "latest"), the harness version and config, the dataset version, the container images, and the random seeds where possible.

### Transparent

Report:

- The **number of tasks** and **number of runs** per task.
- **Error bars** or confidence intervals.
- **Cost** and **time** per task.
- Any tasks **excluded**, and why.

### Honest

- **Never tune on the test set.** Use a separate development set for all decisions.
- **Do not report the best of 10 runs as if it were a single run.** If you used best-of-k, say so (that is pass@k, lesson 14).
- **Release or describe the exact system** you evaluated.

### How big is the noise? A quick calculation

<p align="center"><img src="images/fig-13-ci.svg" alt="Confidence intervals for benchmark scores" width="100%"></p>
<p align="center"><em>Figure 13.1: 95% confidence intervals. On 100 tasks, 70% and 67% overlap almost completely, so the gap means very little. On 500 tasks the bands are narrower.</em></p>

For a benchmark with n tasks and a success rate p, the **standard error** of the success rate is about √(p(1−p)/n). A 95% confidence interval is roughly ±1.96 standard errors.

```python
import math

def ci95(p: float, n: int) -> tuple[float, float]:
    se = math.sqrt(p * (1 - p) / n)
    return round(p - 1.96 * se, 3), round(p + 1.96 * se, 3)

print(ci95(0.70, 100))   # (0.61, 0.79): a +-9 point band
print(ci95(0.70, 500))   # (0.66, 0.74): +-4 points
print(ci95(0.67, 100))   # (0.578, 0.762): overlaps heavily with 0.70
```

So "70% vs 67% on 100 tasks" is **not** a meaningful difference. Two more things make the noise bigger for agents:

- **Run-to-run randomness:** the same agent on the same tasks can score differently on each run. Run several times and report the mean and spread.
- **Tasks are not equal:** a few hard tasks may decide the ranking.

When comparing two systems on the **same** tasks, a **paired** comparison is more sensitive: look at tasks one passes and the other fails. A simple **bootstrap** over tasks gives a confidence interval for the difference:

```python
import random

def bootstrap_diff(a: list[int], b: list[int], iters: int = 10_000, seed: int = 0):
    """a, b: per-task results (1/0) for two systems on the SAME tasks."""
    rng = random.Random(seed)
    n, diffs = len(a), []
    for _ in range(iters):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(a[i] - b[i] for i in idx) / n)
    diffs.sort()
    return diffs[int(0.025 * iters)], diffs[int(0.975 * iters)]

# if the interval includes 0, you have not shown that one system is better
```

And always look at **cost**: an agent that scores 70% at 3 dollars per task may be worse for your business than one that scores 67% at 30 cents.

## 6. Building an internal benchmark for your agent

Public benchmarks tell you about general ability. For your product, you need your own:

1. **Collect real tasks:** from logs, support tickets, or users. Include easy, typical and hard ones, plus known past failures.
2. **Write verifiers** (lesson 10) or rubrics (lesson 14). Validate them.
3. **Keep it private** so it does not leak into anyone's training data.
4. **Define the protocol:** runs per task, budgets, model settings. Write it down.
5. **Track over time:** every model, prompt or harness change gets a run, with cost and error bars.
6. **Refresh:** add new tasks every month. Retire tasks everything passes.

### On the cloud

- **Microsoft Foundry** keeps evaluation runs with their datasets, evaluators and per-item results, so you can compare agent versions side by side in the portal (lesson 14 shows the code).
- **Amazon Bedrock** evaluation jobs store datasets and results in S3, and you can compare models or RAG setups across jobs.

They make tracking easy, but they do not choose your tasks or check your statistics. That part is on you.

## Common mistakes

- Comparing numbers from different protocols (tools, internet, budget, attempts).
- Declaring a winner from a 2 to 3 point gap on 100 tasks.
- Reporting the best of several runs as a single run.
- Tuning prompts while looking at test-set results.
- Ignoring cost and latency.
- Relying only on public benchmarks for product decisions.

## Key takeaways

- An agent benchmark is task + environment + verifier + protocol. Read the protocol first.
- Good benchmarks balance challenge, realism, verifiability and durability, and get replaced as they saturate.
- Trustworthy scores are fair, reproducible, transparent and honest.
- Report runs, error bars and cost. Use paired comparisons and bootstrap intervals.
- Build a private internal benchmark from real tasks for product decisions.

## Further reading

- Hendrycks et al., [MMLU](https://arxiv.org/abs/2009.03300) (2020) · Rein et al., [GPQA](https://arxiv.org/abs/2311.12022) (2023)
- Zhou et al., [WebArena](https://arxiv.org/abs/2307.13854) (2023) · Xie et al., [OSWorld](https://arxiv.org/abs/2404.07972) (2024)
- Kapoor et al., [AI Agents That Matter](https://arxiv.org/abs/2407.01502) (2024): on cost-aware, reproducible agent evaluation
- Miller, [Adding Error Bars to Evals](https://arxiv.org/abs/2411.00640) (2024)

## Try it

1. Pick one agent leaderboard you have seen quoted. Find its protocol: attempts per task, harness, tools, internet access, budget, cost reporting.
2. Write down two things that could make the top two entries not comparable.
3. Compute the 95% interval for the top score with `ci95`. Does it overlap with the second place?
4. If you have per-task results for two systems (or can produce them with your own agent and two models), run `bootstrap_diff`. Can you claim one is better?
