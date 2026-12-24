"""Lab for lesson 11.29. Tried once to see that it works, and its functions are checked on the hand sums.
The lesson quotes no result of the simulation. Every input below is an example, so the output is too.

    python code/many_teams_lab.py        plain Python, no packages, no network

The low and high weeks are invented. Put in the pieces, the weeks and the arrows of your own plan.
"""
import math
import random

# name: ((low, likely, high) weeks, what it waits for). A task stands below everything that it waits for.
TASKS = {
    "contracts": ((1, 2, 4), []),
    "stock": ((5, 6, 10), ["contracts"]),
    "forecast": ((6, 8, 14), ["contracts"]),
    "page": ((2, 3, 5), ["contracts"]),
    "checkout": ((3, 4, 7), ["contracts"]),
    "join": ((1, 2, 5), ["stock", "forecast", "page", "checkout"]),
    "trial": ((3, 3, 4), ["join"]),
}
RUNS = 5000
SEED = 29


# ---------- 1. The order of the work ----------
def longest_path(tasks, weeks):
    """Length of the plan in weeks, and the names on its longest path."""
    end, before = {}, {}
    for name, (_, waits_for) in tasks.items():
        before[name] = max(waits_for, key=lambda w: end[w], default=None)
        end[name] = weeks[name] + (end[before[name]] if waits_for else 0)
    name = max(end, key=end.get)
    length, path = end[name], []
    while name is not None:
        path.append(name)
        name = before[name]
    return length, path[::-1]


def likely(tasks):
    return {name: weeks[1] for name, (weeks, _) in tasks.items()}


def one_run(tasks, rng):
    """One possible course of the project: each task drawn between its low and its high value."""
    return {name: rng.triangular(low, high, middle) for name, ((low, middle, high), _) in tasks.items()}


def finish_weeks(tasks, runs=RUNS, seed=SEED):
    """The finish week of each run, sorted."""
    rng = random.Random(seed)
    return sorted(longest_path(tasks, one_run(tasks, rng))[0] for _ in range(runs))


def path_shares(tasks, runs=RUNS, seed=SEED):
    """For each task, the share of runs in which it lies on the longest path."""
    rng = random.Random(seed)
    counts = dict.fromkeys(tasks, 0)
    for _ in range(runs):
        for name in longest_path(tasks, one_run(tasks, rng))[1]:
            counts[name] += 1
    return {name: count / runs for name, count in counts.items()}


def on_time(finish, week):
    """Share of runs that are done by the end of `week`."""
    return sum(f <= week for f in finish) / len(finish)


def week_for(finish, share):
    """Smallest whole week by which at least `share` of the runs are done."""
    return math.ceil(finish[math.ceil(share * len(finish)) - 1])


def longer(tasks, name, extra):
    """The same tasks, with `extra` weeks added to one of them."""
    weeks, waits_for = tasks[name]
    return {**tasks, name: (tuple(w + extra for w in weeks), waits_for)}


# ---------- 2. Borders, promises and the first join ----------
def pairs(n):
    """How many pairs of teams there are among n teams."""
    return n * (n - 1) // 2


def share_out(allowed, parts):
    """What is left of the allowed failures after every part has its share. Below zero: the promise is wrong."""
    return round(allowed - sum(parts.values()), 9)


def cost_of_late_join(join_week, weeks_by_team, contracts=2):
    """Team-weeks of work done by the end of `join_week`, if nothing has been joined before."""
    return contracts + sum(min(w, join_week - contracts) for w in weeks_by_team.values())


def check_hand_sums():
    plan = likely(TASKS)
    assert sum(plan.values()) == 28
    assert longest_path(TASKS, plan) == (15, ["contracts", "forecast", "join", "trial"])
    for name, weeks, length in (("page", 1, 15), ("forecast", 6, 13), ("forecast", 4, 13)):
        assert longest_path(TASKS, {**plan, name: weeks})[0] == length
    assert (pairs(6), pairs(7), pairs(8)) == (15, 21, 28)
    assert share_out(5, {"stock": 1.5, "warehouse": 1.5, "carrier": 2}) == 0
    assert share_out(5, {"stock": 1.5, "warehouse": 1.5, "carrier": 4}) == -2
    teams = {name: plan[name] for name in ("stock", "forecast", "page", "checkout")}
    assert (cost_of_late_join(4, teams), cost_of_late_join(10, teams)) == (10, 23)
    assert round(0.8 ** 4, 2) == 0.41 and round(0.9 ** 3, 2) == 0.73


def main():
    check_hand_sums()
    length, path = longest_path(TASKS, likely(TASKS))
    print(f"The plan with the likely weeks: {length} weeks, along {' > '.join(path)}")

    finish = finish_weeks(TASKS)
    print("\n1. How often is the project done by the end of a week?")
    for week in range(length - 1, length + 9):
        print(f"  week {week}: {on_time(finish, week):.0%}")
    print(f"  a date that holds in 8 of 10 runs: the end of week {week_for(finish, 0.8)}")

    print("\n2. How often is each task on the longest path?")
    for name, share in path_shares(TASKS).items():
        print(f"  {name:<10} {share:.0%}")

    print("\n3. One more week for one task: by how much does the average finish move?")
    average = sum(finish) / RUNS
    for name in TASKS:
        print(f"  {name:<10} {sum(finish_weeks(longer(TASKS, name, 1))) / RUNS - average:+.2f} weeks")


if __name__ == "__main__":
    main()
