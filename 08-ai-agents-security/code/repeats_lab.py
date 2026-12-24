"""Repeated runs, pass@k, pass^k and ranges, from lesson 8.7. The simulation was tried once; no part has been run with a real model yet.

python code/repeats_lab.py                                 # hand examples, then a simulation: no key, no cost
python code/repeats_lab.py --real NAME                     # 12 shop tasks x 5 runs: costs money on a paid service
python code/repeats_lab.py --real NAME --save runs.json    # the same, and keep every run for lesson 8.8

The simulated agents are random numbers with a known pass rate. They test our formulas, not any model.
"""
import argparse
import json
import logging
import math
import random
from math import comb

from agent_eval_lab import SYSTEM, TASKS, run_trials
from agent_lab import real_model, run_agent
from shop import shop_tools


# ---------- 1. One task ----------
def check_counts(n, c, k):
    if not 0 <= c <= n or not 1 <= k <= n:
        raise ValueError(f"need 0 <= c <= n and 1 <= k <= n, got n={n}, c={c}, k={k}")


def pass_at_k(n, c, k):
    """Estimated chance that at least one of k runs passes, from c passes in n runs of one task."""
    check_counts(n, c, k)
    return 1 - comb(n - c, k) / comb(n, k)                 # comb() is 0 when there are fewer than k failures


def pass_hat_k(n, c, k):
    """Estimated chance that all k runs pass, from c passes in n runs of one task."""
    check_counts(n, c, k)
    return comb(c, k) / comb(n, k)


# ---------- 2. Many tasks ----------
def rate(runs):
    return sum(runs) / len(runs)


def hat(k):
    """A score for suite_range: pass^k of one task."""
    return lambda runs: pass_hat_k(len(runs), sum(runs), k)


def at(k):
    return lambda runs: pass_at_k(len(runs), sum(runs), k)


def suite_range(results, score, rounds=10_000, seed=0):
    """(mean, low, high): the mean score over tasks, with a 95% range from resampling WHOLE TASKS."""
    per_task = [score(runs) for runs in results.values()]
    if not per_task:
        raise ValueError("no tasks")
    rng, size = random.Random(seed), len(per_task)
    means = sorted(sum(rng.choices(per_task, k=size)) / size for _ in range(rounds))
    return sum(per_task) / size, means[int(0.025 * rounds)], means[int(0.975 * rounds)]


def wilson(good, n, z=1.96):
    """95% range for a pass rate, from lesson 7.5. Only for results that are independent."""
    p = good / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return mid - half, mid + half


# ---------- 3. Simulation with a known truth ----------
A, B = 0.7, 0.3                                            # task pass rates come from a Beta(0.7, 0.3) distribution
TRUE_RATE = A / (A + B)                                    # 0.7
TRUE_HAT_3 = A * (A + 1) * (A + 2) / ((A + B) * (A + B + 1) * (A + B + 2))


def fake_suite(rng, tasks, n):
    """Each task gets its own hidden pass rate, then n random runs."""
    suite = {}
    for i in range(tasks):
        p = rng.betavariate(A, B)
        suite[f"t{i}"] = [rng.random() < p for _ in range(n)]
    return suite


def simulate(repeats=400, tasks=40, n=5, k=3):
    """Repeat a whole evaluation many times. Which estimate is centred on the truth, and which range holds it?"""
    rng = random.Random(0)
    guesses = {"count, then average": [], "cube each task's rate": [], "cube the pooled rate": []}
    holds = {"rate, whole tasks": 0, "rate, all runs as independent": 0, "pass^3, whole tasks": 0}
    for i in range(repeats):
        suite = fake_suite(rng, tasks, n)
        every_run = [run for runs in suite.values() for run in runs]
        mean, low, high = suite_range(suite, hat(k), rounds=1000, seed=i)
        guesses["count, then average"].append(mean)
        guesses["cube each task's rate"].append(sum(rate(runs) ** k for runs in suite.values()) / tasks)
        guesses["cube the pooled rate"].append(rate(every_run) ** k)
        holds["pass^3, whole tasks"] += low <= TRUE_HAT_3 <= high
        _, low, high = suite_range(suite, rate, rounds=1000, seed=i)
        holds["rate, whole tasks"] += low <= TRUE_RATE <= high
        low, high = wilson(sum(every_run), len(every_run))
        holds["rate, all runs as independent"] += low <= TRUE_RATE <= high

    print(f"\nSIMULATION: {repeats} evaluations of {tasks} tasks x {n} runs. True pass^{k} = {TRUE_HAT_3:.3f}")
    for name, values in guesses.items():
        print(f"  {name:32} average estimate {sum(values) / repeats:.3f}")
    print("How often did a range that should hold the truth 95% of the time hold it?")
    for name, count in holds.items():
        print(f"  {name:32} {count / repeats:.1%}")


# ---------- 4. The hand examples ----------
def hand_examples():
    three = {"easy": [True] * 5, "middle": [True] * 3 + [False] * 2, "hard": [True] + [False] * 4}
    for name, score in (("rate", rate), ("pass@3", at(3)), ("pass^3", hat(3))):
        print(f"{name:8}{[round(score(runs), 3) for runs in three.values()]}  mean {suite_range(three, score)[0]:.3f}")
    pooled = rate([run for runs in three.values() for run in runs])
    print(f"cubing the pooled rate gives {pooled ** 3:.3f}")


# ---------- 5. A real agent ----------
def fingerprint(result):
    """What the agent did and said, without the ids of its calls."""
    return json.dumps([[m["content"], [[c["name"], c["args"]] for c in m.get("calls", [])]]
                       for m in result["messages"] if m["role"] == "assistant"], sort_keys=True)


def real_runs(name, base_url, n, k, save):
    model, log = real_model(name, base_url), []

    def make_run(shop, task, trial):
        result = run_agent(model, shop_tools(shop), task["prompt"], system=SYSTEM)
        log.append({"task": task["id"], "trial": trial, "result": result})
        return result

    results = run_trials(make_run, TASKS, n=n)
    for row in log:
        row["passed"] = results[row["task"]][row["trial"]]
    if save:
        with open(save, "w", encoding="utf-8") as file:
            json.dump(log, file, indent=1)

    for task_id, runs in results.items():
        different = len({fingerprint(row["result"]) for row in log if row["task"] == task_id})
        print(f"{task_id:18}{sum(runs)} of {n} passed, {different} different runs")
    print(f"\n{name}: {len(TASKS)} tasks, n = {n} runs per task, k = {k}")
    for label, score in (("rate", rate), (f"pass@{k}", at(k)), (f"pass^{k}", hat(k))):
        mean, low, high = suite_range(results, score)
        print(f"  {label:8}{mean:.2f}  range {low:.2f} to {high:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", metavar="NAME", help="name of a real model")
    parser.add_argument("--base-url", help="address of a server that speaks the Chat Completions format")
    parser.add_argument("--n", type=int, default=5, help="runs per task")
    parser.add_argument("--k", type=int, default=3, help="runs in a row that must pass")
    parser.add_argument("--save", metavar="FILE", help="write every run to this JSON file")
    options = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if options.real:
        if not 1 <= options.k <= options.n:
            parser.error("k must be between 1 and n")
        real_runs(options.real, options.base_url, options.n, options.k, options.save)
    else:
        hand_examples()
        simulate()


if __name__ == "__main__":
    main()
