# 13: Benchmarks and How to Trust a Score

Stanford slides: [Lecture 13, Evaluation Fundamentals and Benchmark Design](https://web.stanford.edu/class/cs329z/slides/lecture13.pdf)

## Why this matters

Every claim that an agent "got better" rests on a benchmark. If you do not know how benchmarks are built, you cannot tell a real gain from noise, a harder setting, or a cherry-picked run.

## What a benchmark is

At its simplest: a set of prompts plus a metric. `score = metric(LM(prompt))`.

As models improved, benchmarks moved through categories:

- **Exams:** MMLU, MMLU-Pro, GPQA (written by PhDs), Humanity's Last Exam.
- **Chat:** AlpacaEval (win rate vs. a reference), Chatbot Arena (live human votes, Elo).
- **Safety:** HarmBench (attack success rate), AIR-Bench (many risk categories).
- **Agents:** the rest of this lesson.

Benchmarks **measure** progress, give a field a shared **direction**, and let people **communicate** results. But Goodhart's law applies: "When a measure becomes a target, it ceases to be a good measure." Grade essays by length and you get long essays, not good ones.

## What makes an agent benchmark different

| | Normal benchmark | Agent benchmark |
|---|---|---|
| Input | A prompt | A task **and an environment** |
| Interaction | One reply | Many action and observation turns |
| Output | Text | A trajectory **and a changed environment** |

An agent benchmark has two parts:

1. **Task formulation:** the problem statement, the starting environment, and how the result is verified.
2. **Evaluation protocol:** how many attempts per task, when a run stops, the model settings, which harness and tools, internet on or off, how runs are combined, and which costs are reported.

Two teams can use the same tasks with different protocols and get very different numbers. Always read the protocol.

## A tour of agent benchmarks

- **Text and household:** TextWorld, ALFWorld.
- **Web:** WebShop, WebArena, BrowseComp (hard-to-find facts).
- **Coding and terminal:** SWE-bench, Terminal-Bench, CodeClash.
- **Desktop and customer service:** OSWorld, τ-bench.
- **Long-running business and research:** VendingBench (run a vending business over time), AIRS-bench.

## Seven marks of a good benchmark

Challenging, natural (looks like real use), discriminative (separates good from bad systems), easy to run, easy to verify, interpretable, durable.

These pull against each other. Realistic tasks are hard to verify. Easy-to-verify tasks are often unnatural. Benchmarks are living software and follow a cycle: **propose → adopt → saturate → replace** (MMLU → MMLU-Pro → GPQA → HLE).

## What makes a score trustworthy

- **Fair:** use the benchmark's own harness, budgets and settings, or clearly say what you changed.
- **Reproducible:** pin the model snapshot, harness, dataset and container versions.
- **Transparent:** report the number of runs, error bars, cost per task and any excluded tasks. 70% vs. 67% may be inside the error bars, and the 70% may cost three times more.
- **Honest:** never tune on the test set. Do not report the best of 10 runs as a single run. Release the exact system you evaluated.

A quick error-bar check: with n tasks and accuracy p, the standard error is about sqrt(p(1-p)/n). For p = 0.7 and n = 100 that is about 0.046, so a 95% interval is roughly ±9 points. A 3-point gap on 100 tasks means very little.

## Key takeaways

- An agent benchmark = task + environment + verifier + protocol.
- Read the protocol before comparing numbers.
- Good benchmarks balance realism, ease of verification and durability, and get replaced as they saturate.
- Report runs, error bars and cost. Never tune on test.

## Try it

Pick one agent leaderboard you have seen quoted. Find its protocol: attempts per task, harness, tool access, internet, cost reporting. Write down two things that could make the top two entries not comparable. Then compute the 95% error bar for the top score using the formula above.
