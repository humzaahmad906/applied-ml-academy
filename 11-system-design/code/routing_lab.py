"""The full experiments have not been run yet; the functions were tried on toy input only.

One model or several? Lesson 11.17.

python code/routing_lab.py          # plain Python, no model and no API

Everything here is SIMULATED. The questions, both models and the checker are random numbers whose
quality we set ourselves. The lab shows when routing can pay, not how good any real model is.
"""
import random
from math import exp

SMALL, LARGE, CHECK = 0.001, 0.010, 0.0001        # dollars for each question: examples
SMALL_S, LARGE_S, CHECK_S = 1.0, 4.0, 0.2         # seconds: examples
WRONG = 0.20                                      # dollars that one wrong answer costs: an example


# ---------- 1. Sums ----------
def cascade_sum(count, small_right, caught, false_alarms, large_right, small=SMALL, large=LARGE):
    """Small model first, then the large one for whatever the checker sends on. Returns (sent, dollars, right).

    caught: share of the wrong small answers that is sent on; false_alarms: share of the right ones.
    """
    right, wrong = count * small_right, count * (1 - small_right)
    sent = wrong * caught + right * false_alarms
    return sent, count * small + sent * large, right * (1 - false_alarms) + sent * large_right


def tokens_read(steps, first, more):
    """Tokens an agent reads in all, if each step reads everything that came before it."""
    return steps * first + more * steps * (steps - 1) // 2


def task_cost(run, success, human):
    """Dollars for each task, when a person does every task that the agent fails, and we notice each failure."""
    return run + (1 - success) * human


# ---------- 2. Questions, models and a checker ----------
def sigmoid(x):
    return 1 / (1 + exp(-x))


def make_questions(count, checker, seed):
    """Each question: (small is right, large is right, checker score, score of a router that sees only the question).

    A hidden difficulty makes both models fail on the same questions more often than by chance.
    checker: 0 is a random score, 1.5 is useful, 6 is nearly perfect. High scores mean "send it on".
    """
    rng, out = random.Random(seed), []
    for _ in range(count):
        hard = rng.gauss(0, 1)
        small = rng.random() < sigmoid(1.9 - 1.5 * hard)          # right about 80% of the time
        large = rng.random() < sigmoid(4.0 - 1.5 * hard)          # right about 95% of the time
        after = checker * (not small) + rng.gauss(0, 1)           # has seen the small answer
        before = checker * hard + rng.gauss(0, 1)                 # has seen only the question
        out.append((small, large, after, before))
    return out


def run_cascade(questions, limit):
    """Small, then check, then large when the score is above the limit. Returns (dollars, right, seconds) for each."""
    out = []
    for small, large, score, _ in questions:
        sent = score > limit
        out.append((SMALL + CHECK + sent * LARGE, large if sent else small, SMALL_S + CHECK_S + sent * LARGE_S))
    return out


def run_router(questions, limit):
    """Choose one model from the question alone, then call only that one."""
    out = []
    for small, large, _, score in questions:
        sent = score > limit
        out.append((CHECK + (LARGE if sent else SMALL), large if sent else small, CHECK_S + (LARGE_S if sent else SMALL_S)))
    return out


def always(questions, use_large):
    return [(LARGE, q[1], LARGE_S) if use_large else (SMALL, q[0], SMALL_S) for q in questions]


def random_mix(questions, dollars):
    """What you get if the same money is spread by a coin: a straight line between the two models. Average right."""
    share = min(1.0, max(0.0, (dollars - SMALL) / (LARGE - SMALL)))
    small, large = (sum(q[i] for q in questions) / len(questions) for i in (0, 1))
    return small + share * (large - small)


def summary(rows):
    """Average dollars, share right, average seconds, seconds of the slowest 5%, and the total price with errors."""
    n = len(rows)
    dollars, right = sum(r[0] for r in rows) / n, sum(r[1] for r in rows) / n
    seconds = sorted(r[2] for r in rows)
    return dollars, right, sum(seconds) / n, seconds[int(0.95 * n)], dollars + (1 - right) * WRONG


def pick_limit(questions, run):
    """The limit with the lowest total price on the development questions. Sending nothing or everything may win."""
    column = 2 if run is run_cascade else 3
    scores = sorted(q[column] for q in questions)
    limits = [float("-inf"), float("inf")] + [scores[int(len(scores) * k / 40)] for k in range(1, 40)]
    return min(limits, key=lambda limit: summary(run(questions, limit))[4])


# ---------- 3. An agent with limits ----------
def run_agent(step, max_steps, max_dollars, step_ceiling):
    """Calls step(k) -> (done, dollars) until it is done or a limit stops it. The limits are here, not in a prompt.

    step_ceiling: the most one step can cost. We stop BEFORE a step that could break the budget.
    """
    spent = 0.0
    for k in range(1, max_steps + 1):
        if spent + step_ceiling > max_dollars:
            return "stopped: money", k - 1, spent
        done, dollars = step(k)
        spent += dollars
        if done:
            return "done", k, spent
    return "stopped: steps", max_steps, spent


def step_price(k, first=2000, more=1000, written=150, read_price=2.00, write_price=10.00):
    """Dollars for step k without a prefix cache, at the Sonnet 5.6 prices of lesson 7.18."""
    return ((first + (k - 1) * more) * read_price + written * write_price) / 1e6


def simulated_agent(rng, needed=8, step_works=0.85, stuck=0.05):
    """A task needs 8 good steps, some steps fail, and a few tasks can never be finished."""
    state = {"good": 0, "stuck": rng.random() < stuck}

    def step(k):
        state["good"] += rng.random() < step_works
        return (not state["stuck"] and state["good"] >= needed), step_price(k)
    return step


def agent_experiment(max_steps, tasks, seed, human=5.0):
    """Average dollars for each task (with the person who does the rest), and the share that finished."""
    rng, spent, done = random.Random(seed), 0.0, 0
    for _ in range(tasks):
        state, _, dollars = run_agent(simulated_agent(rng), max_steps, float("inf"), 0)
        spent, done = spent + dollars, done + (state == "done")
    return spent / tasks + (1 - done / tasks) * human, done / tasks


def span(values, digits=3, scale=1):
    return f"{min(values) * scale:.{digits}f} to {max(values) * scale:.{digits}f}"


def main():
    print("--- 1. The sums of the lesson, for 1,000 questions")
    sent, dollars, right = cascade_sum(1000, 0.8, 0.75, 0.2, 0.95)
    print(f"cascade: {sent:.0f} sent on, ${dollars:.2f}, {right:.1f} right")
    print(f"agent, 8 steps: {tokens_read(8, 2000, 1000):,} tokens read; 16 steps: {tokens_read(16, 2000, 1000):,}")
    for success in (0.8, 0.6):
        print(f"task that works {success:.0%} of the time: ${task_cost(0.10, success, 5):.2f}")

    print(f"\n--- 2. SIMULATION: limit chosen on 2,000 questions, tested on 5,000 others, 10 repeats, a wrong answer costs ${WRONG}")
    print(f"{'checker':<9}{'design':<14}{'$ per 1,000':>18}{'right %':>18}{'coin, same $':>18}{'seconds':>16}{'slowest 5%':>14}{'$ with errors':>18}")
    for checker in (0, 0.75, 1.5, 3, 6):
        table = {name: [] for name in ("small alone", "large alone", "cascade", "router")}
        for seed in range(10):
            dev, test = make_questions(2000, checker, 2 * seed), make_questions(5000, checker, 2 * seed + 1)
            rows = {"small alone": always(test, False), "large alone": always(test, True),
                    "cascade": run_cascade(test, pick_limit(dev, run_cascade)),
                    "router": run_router(test, pick_limit(dev, run_router))}
            for name, r in rows.items():
                s = summary(r)
                table[name].append(s + (random_mix(test, s[0]),))
        for name, runs in table.items():
            c = list(zip(*runs))
            print(f"{checker:<9}{name:<14}{span(c[0], 2, 1000):>18}{span(c[1], 1, 100):>18}{span(c[5], 1, 100):>18}"
                  f"{span(c[2], 1):>16}{span(c[3], 1):>14}{span(c[4], 2, 1000):>18}")

    print("\n--- 3. SIMULATION: where to stop an agent. 2,000 tasks, 10 repeats, a person does the rest for $5")
    for limit in (8, 10, 12, 16, 24, 50, 100):
        c = list(zip(*(agent_experiment(limit, 2000, seed) for seed in range(10))))
        print(f"at most {limit:>3} steps: ${span(c[0])} a task, {span(c[1], 1, 100)}% finished")


if __name__ == "__main__":
    main()
