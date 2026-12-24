"""Lab for lesson 11.28. Not run yet at full size: its functions were checked on toy inputs,
and short trial runs only showed that it starts and ends.

    python code/fair_share_lab.py

Three teams share one pool of GPUs. The same jobs are played under three rules:

    fixed      a team never gets more than its quota
    borrow     idle quota may be borrowed, and a running job is never stopped
    take-back  the same, but the owner may stop borrowed jobs to get its quota back

All teams, sizes and rates are made up. A job is GPUs times hours. Machines are left
out: the pool is one number, so a job never waits because its GPUs are spread out.
Only the standard library is needed.
"""

import argparse
import math
import random

TICK = 0.25                                          # hours
SIZES = [4, 8, 16, 32]
POLICIES = ("fixed", "borrow", "take-back")


def fair_shares(capacity, demands, weights=None):
    """Raise all shares together; a team stops when it has what it asked for."""
    weights = weights or [1.0] * len(demands)
    shares = [0.0] * len(demands)
    open_teams = {i for i, d in enumerate(demands) if d > 0}
    left = float(capacity)
    while open_teams and left > 1e-9:
        level = left / sum(weights[i] for i in open_teams)
        full = {i for i in open_teams if demands[i] - shares[i] <= level * weights[i] + 1e-9}
        if not full:                                 # nobody is satisfied: split the rest and stop
            for i in open_teams:
                shares[i] += level * weights[i]
            break
        for i in full:
            left -= demands[i] - shares[i]
            shares[i] = float(demands[i])
        open_teams -= full
    return shares


def make_jobs(quotas, hours, load, busy_part, together, seed):
    """Random jobs. Each team has busy weeks and quiet weeks.

    `load` is the average demand of a team as a share of its quota, `busy_part` the share
    of weeks that are busy. With `together` all teams are busy in the same weeks.
    """
    rng = random.Random(seed)
    weeks = math.ceil(hours / 168)
    common = [rng.random() < busy_part for _ in range(weeks)]
    jobs = []
    for team, quota in quotas.items():
        busy = common if together else [rng.random() < busy_part for _ in range(weeks)]
        sizes = [s for s in SIZES if s <= quota]
        mean_job = sum(sizes) / len(sizes) * 6.0     # GPU-hours: 6 hours on average
        for week, is_busy in enumerate(busy):
            # Quiet weeks ask for a tenth of the average, busy weeks for the rest.
            factor = (1 - 0.1 * (1 - busy_part)) / busy_part if is_busy else 0.1
            rate = quota * load * factor / mean_job  # jobs an hour
            t = week * 168 + rng.expovariate(rate)
            while t < min((week + 1) * 168, hours):
                jobs.append({"team": team, "size": rng.choice(sizes), "arrives": t,
                             "work": max(TICK, rng.expovariate(1 / 6.0))})
                t += rng.expovariate(rate)
    return sorted(jobs, key=lambda j: j["arrives"])


def play(jobs, quotas, policy, hours, save_every=1.0, restart=0.25):
    """Run the jobs under one rule. Returns totals in GPU-hours and waits in hours."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy}")
    if any(j["size"] > quotas[j["team"]] for j in jobs):
        raise ValueError("a job is larger than its team's quota and could never start")
    capacity = sum(quotas.values())
    jobs = [dict(j, done=0.0, starting=0.0, wait=0.0, owed=0.0) for j in jobs]
    waiting = {team: [] for team in quotas}
    running = []                                     # oldest start first
    stopped = 0
    lost = 0.0
    upcoming = iter(jobs)
    following = next(upcoming, None)

    def used(team):
        return sum(j["size"] for j in running if j["team"] == team)

    def free():
        return capacity - sum(j["size"] for j in running)

    def start(team):
        running.append(waiting[team].pop(0))

    def drop(job):
        running[:] = [j for j in running if j is not job]    # by identity: two jobs may look equal

    def take_back(needed):
        """Stop the newest jobs of teams above their quota until `needed` GPUs are free."""
        nonlocal stopped, lost
        for job in reversed(list(running)):
            if free() >= needed:
                return
            if used(job["team"]) > quotas[job["team"]]:
                drop(job)
                saved = math.floor(job["done"] / save_every) * save_every
                lost += (job["done"] - saved) * job["size"]
                stopped += 1
                job.update(done=saved, starting=restart)
                waiting[job["team"]].insert(0, job)

    for tick in range(round(hours / TICK)):
        now = tick * TICK
        while following is not None and following["arrives"] <= now:
            waiting[following["team"]].append(following)
            following = next(upcoming, None)

        for team, quota in quotas.items():           # first: everybody's own quota
            while waiting[team] and used(team) + waiting[team][0]["size"] <= quota:
                size = waiting[team][0]["size"]
                if free() < size and policy == "take-back":
                    take_back(size)
                if free() < size:
                    break
                start(team)
        while policy != "fixed":                     # then: borrow what is idle
            fits = [t for t in quotas if waiting[t] and waiting[t][0]["size"] <= free()]
            if not fits:
                break
            start(min(fits, key=lambda t: used(t) / quotas[t]))

        for team, queue in waiting.items():
            for job in queue:
                job["wait"] += TICK
            if queue and used(team) + queue[0]["size"] <= quotas[team]:
                queue[0]["owed"] += TICK             # inside its quota, and still not running
        for job in list(running):
            step = TICK
            paid = min(step, job["starting"])        # a restart holds GPUs and does no work
            job["starting"] -= paid
            lost += paid * job["size"]
            job["done"] += step - paid
            if job["done"] >= job["work"]:
                drop(job)

    finished = [j for j in jobs if j["done"] >= j["work"]]
    useful = sum(min(j["done"], j["work"]) * j["size"] for j in jobs)
    waits = sorted(j["wait"] for j in jobs)
    owed = sorted(j["owed"] for j in jobs)
    rank = max(0, math.ceil(0.95 * len(jobs)) - 1)
    return {"useful": useful / (capacity * hours),
            "lost": lost / (capacity * hours),
            "mean wait": sum(waits) / len(waits) if waits else 0.0,
            "p95 wait": waits[rank] if waits else 0.0,
            "p95 owed": owed[rank] if owed else 0.0,
            "worst owed": owed[-1] if owed else 0.0,
            "stopped": stopped,
            "unfinished": len(jobs) - len(finished)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quotas", type=int, nargs="+", default=[32, 32, 36])
    p.add_argument("--load", type=float, default=0.6, help="average demand as a share of quota")
    p.add_argument("--busy-part", type=float, default=0.4, help="share of weeks that are busy")
    p.add_argument("--together", action="store_true", help="all teams are busy in the same weeks")
    p.add_argument("--save-every", type=float, default=1.0, help="hours of work between checkpoints")
    p.add_argument("--restart", type=float, default=0.25, help="hours to start a stopped job again")
    p.add_argument("--weeks", type=int, default=12)
    p.add_argument("--seeds", type=int, default=10)
    a = p.parse_args()

    print("fair shares of 100 GPUs for demands 20, 50, 60:", fair_shares(100, [20, 50, 60]))
    quotas = {f"team {chr(65 + i)}": q for i, q in enumerate(a.quotas)}
    hours = a.weeks * 168
    results = {policy: [] for policy in POLICIES}
    for seed in range(a.seeds):
        jobs = make_jobs(quotas, hours, a.load, a.busy_part, a.together, seed)
        for policy in POLICIES:                      # the same jobs for every rule
            results[policy].append(play(jobs, quotas, policy, hours, a.save_every, a.restart))

    print(f"\naverage over {a.seeds} seeds, lowest and highest seed in brackets")
    for key in results["fixed"][0]:
        print(f"\n{key}")
        for policy in POLICIES:
            values = [r[key] for r in results[policy]]
            shown = [f"{v:.1%}" if key in ("useful", "lost") else f"{v:,.1f}"
                     for v in (sum(values) / len(values), min(values), max(values))]
            print(f"  {policy:<11}{shown[0]:>9}   ({shown[1]} to {shown[2]})")


if __name__ == "__main__":
    main()
