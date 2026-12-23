"""Lab for lesson 9.20. Not run yet as a whole: only its functions were checked on toy inputs.

    python kueue_lab.py
    python kueue_lab.py --save-every 0       jobs without checkpoints

A Monday morning on a shared cluster, under four rules for who gets the next GPU.
The rules follow the idea of Kueue in simple form; this is not Kueue's code.
Times are in minutes. Nothing here talks to a cluster.
"""

import argparse
import sys
from dataclasses import dataclass

POLICIES = {
    "one line": {"borrow": True, "reclaim": False},     # first come, first served, no teams
    "fixed quota": {"borrow": False, "reclaim": False},
    "borrow": {"borrow": True, "reclaim": False},
    "borrow + reclaim": {"borrow": True, "reclaim": True},
}


@dataclass
class Job:
    name: str
    team: str
    gpus: int
    minutes: float
    arrive: float = 0.0
    priority: int = 0
    done: float = 0.0                  # minutes of work that are safe
    started: float | None = None       # start of the current attempt
    first_start: float | None = None
    finish: float | None = None
    lost: float = 0.0                  # minutes of work done twice


def used_by(running, team):
    return sum(job.gpus for job in running if job.team == team)


def choose_victims(job, running, quotas, free):
    """Jobs to stop so that `job` fits, or None. Only teams above their quota lose jobs."""
    victims, left = [], list(running)
    # Lowest priority first, then the one that started last.
    for candidate in sorted(running, key=lambda j: (j.priority, -j.started)):
        if free >= job.gpus:
            break
        if candidate.team != job.team and used_by(left, candidate.team) > quotas[candidate.team]:
            left.remove(candidate)
            victims.append(candidate)
            free += candidate.gpus
    if free < job.gpus:
        return None
    for victim in list(victims):       # give back what was not needed after all
        if free - victim.gpus >= job.gpus:
            victims.remove(victim)
            free -= victim.gpus
    return victims


def next_admission(waiting, running, quotas, borrow=True, reclaim=True):
    """Return (job, jobs to stop) for the next job that may start, or None."""
    free = sum(quotas.values()) - sum(job.gpus for job in running)

    def borrows(job):
        return used_by(running, job.team) + job.gpus > quotas[job.team]

    # Jobs inside their own quota go before jobs that borrow.
    for job in sorted(waiting, key=lambda j: (borrows(j), -j.priority, j.arrive)):
        if borrows(job) and not borrow:
            continue
        if job.gpus <= free:
            return job, []
        if reclaim and not borrows(job):
            victims = choose_victims(job, running, quotas, free)
            if victims is not None:
                return job, victims
    return None


def next_in_line(waiting, running, total):
    """First come, first served. If the first job does not fit, everybody waits."""
    first = min(waiting, key=lambda job: job.arrive, default=None)
    if first and first.gpus <= total - sum(job.gpus for job in running):
        return first, []
    return None


def simulate(jobs, quotas, policy, save_every=0.0):
    """Run all jobs to the end. Changes the jobs and returns them."""
    total = sum(quotas.values())
    if any(job.gpus > total for job in jobs):
        raise ValueError("a job is bigger than the whole cluster")
    if policy == "fixed quota" and any(job.gpus > quotas[job.team] for job in jobs):
        raise ValueError("a job is bigger than the quota of its team")
    future = sorted(jobs, key=lambda job: job.arrive)
    waiting, running, now = [], [], 0.0
    while future or waiting or running:
        while future and future[0].arrive <= now:
            waiting.append(future.pop(0))
        while True:
            if policy == "one line":
                choice = next_in_line(waiting, running, total)
            else:
                choice = next_admission(waiting, running, quotas, **POLICIES[policy])
            if choice is None:
                break
            job, victims = choice
            for victim in victims:
                reached = victim.done + now - victim.started
                safe = max(victim.done, reached // save_every * save_every) if save_every else 0.0
                victim.lost += reached - safe
                victim.done, victim.started = safe, None
                running.remove(victim)
                waiting.append(victim)
            waiting.remove(job)
            job.started = now
            job.first_start = now if job.first_start is None else job.first_start
            running.append(job)
        times = [job.started + job.minutes - job.done for job in running]
        times += [future[0].arrive] if future else []
        now = min(times)
        for job in [j for j in running if j.started + j.minutes - j.done <= now]:
            job.finish = now
            running.remove(job)
    return jobs


def monday():
    """Team A sends 50 jobs at minute 0. Team B sends one job at minute 15."""
    jobs = [Job(f"a{i:02}", "A", gpus=2, minutes=60) for i in range(50)]
    return jobs + [Job("b", "B", gpus=4, minutes=30, arrive=15)]


def ring_seconds(gigabytes, workers, gbit_per_second):
    """Seconds for one ring all-reduce. Counts sending only, without delays or overheads."""
    sent = 2 * (workers - 1) / workers * gigabytes
    return sent * 8 / gbit_per_second


def efficiency(compute, communicate):
    return compute / (compute + communicate)


def main(save_every):
    lines = [f"{'rule':18}{'B waits':>9}{'A done':>9}{'B done':>9}{'GPU-min lost':>14}"]
    for policy in POLICIES:
        jobs = simulate(monday(), {"A": 8, "B": 8}, policy, save_every)
        a, b = [j for j in jobs if j.team == "A"], jobs[-1]
        lost = sum(j.lost * j.gpus for j in jobs)
        lines.append(f"{policy:18}{b.first_start - b.arrive:9.0f}{max(j.finish for j in a):9.0f}"
                     f"{b.finish:9.0f}{lost:14.0f}")
    lines.append("")
    lines.append(f"{'workers':>8}{'Gbit/s':>8}{'all-reduce s':>14}{'efficiency':>12}")
    for workers in (2, 4, 16):
        for speed in (10, 100):
            seconds = ring_seconds(1, workers, speed)
            lines.append(f"{workers:8}{speed:8}{seconds:14.2f}{efficiency(0.5, seconds):12.0%}")
    sys.stdout.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-every", type=float, default=10, help="minutes between checkpoints, 0 for none")
    main(parser.parse_args().save_every)
