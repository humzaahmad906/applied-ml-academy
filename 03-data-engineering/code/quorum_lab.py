"""Lesson 3.9b: copies of data. Run in full on 23 December 2026 (it takes under a second); the lesson quotes no results.

Counts stale reads for every quorum of a small cluster, lets a half-finished
write appear and vanish, compares three ways to read your own writes from a
late copy, and holds every possible election after a crash. Nothing is random
and there is no network: the servers are Python objects. Real databases
(Postgres, Cassandra, etcd) were not started for this lesson.

    python code/quorum_lab.py            # all four parts
    python code/quorum_lab.py quorum     # one part: quorum, vanish, lag or vote
"""
import sys
from itertools import combinations, product


# ---------- part 1: which copies does a read meet? ----------

def count_stale(n, w, r):
    """Try every set of w written copies with every set of r read copies."""
    stale = total = 0
    for written in combinations(range(n), w):
        for asked in combinations(range(n), r):
            total += 1
            stale += not set(written) & set(asked)
    return stale, total


def quorum_part(n=3):
    print(f"\nN = {n}")
    print("W  R  W+R>N  stale reads  writes survive  reads survive")
    for w, r in product(range(1, n + 1), repeat=2):
        stale, total = count_stale(n, w, r)
        print(f"{w}  {r}  {str(w + r > n):5}  {stale:4} of {total:<4}  "
              f"{n - w} down          {n - r} down")


# ---------- part 2: a write that failed, and is seen anyway ----------

def write(copies, reached, version, value):
    for i in reached:
        if version > copies[i][0]:
            copies[i] = (version, value)


def read(copies, asked, write_back=False):
    """Ask some copies and believe the newest version."""
    newest = max(copies[i] for i in asked)
    if write_back:
        write(copies, asked, *newest)
    return newest


def count_going_back(write_back, n=3, r=2):
    """A write reached one copy only. Two reads follow. Is the second one older?"""
    back = total = 0
    for first, second in product(combinations(range(n), r), repeat=2):
        copies = [(1, "old")] * n
        write(copies, [0], 2, "new")
        one = read(copies, first, write_back)
        two = read(copies, second, write_back)
        total += 1
        back += two < one
    return back, total


# ---------- part 3: read your own writes from a late follower ----------

def ask_any(gap, lag):
    """Read the follower at once. gap: time since my write. lag: its delay."""
    return {"stale": lag > gap, "leader": False, "wait": 0}


def ask_leader_after_write(gap, lag, window=10_000):
    if gap <= window:
        return {"stale": False, "leader": True, "wait": 0}
    return ask_any(gap, lag)


def ask_with_position(gap, lag, patience=500):
    """Wait until the follower has reached my write; give up and ask the leader."""
    missing = max(0, lag - gap)
    if missing > patience:
        return {"stale": False, "leader": True, "wait": patience}
    return {"stale": False, "leader": False, "wait": missing}


def compare_reads(gaps=(20, 200, 2_000, 20_000), lags=(5, 50, 500, 5_000, 30_000)):
    """Every pair of a gap and a lag, in milliseconds. The values are invented."""
    result = {}
    for method in (ask_any, ask_leader_after_write, ask_with_position):
        answers = [method(gap, lag) for gap, lag in product(gaps, lags)]
        result[method.__name__] = {
            "reads": len(answers),
            "stale": sum(a["stale"] for a in answers),
            "sent to the leader": sum(a["leader"] for a in answers),
            "longest wait (ms)": max(a["wait"] for a in answers),
        }
    return result


# ---------- part 4: who may become the leader? ----------

def votes_for(logs, candidate, voter, compare_logs=True):
    """A log is a list of terms. The later last term wins, then the longer log."""
    if not compare_logs:
        return True
    mine, theirs = logs[candidate], logs[voter]
    return (mine[-1], len(mine)) >= (theirs[-1], len(theirs))


def count_lost_elections(holders, n=5, compare_logs=True):
    """The first `holders` servers have a new entry. Hold every election."""
    logs = [[1, 1] if i < holders else [1] for i in range(n)]
    lost = won = 0
    majority = n // 2 + 1
    for group in combinations(range(n), majority):          # the servers still alive
        for candidate in group:
            votes = sum(votes_for(logs, candidate, voter, compare_logs) for voter in group)
            if votes >= majority:
                won += 1
                lost += len(logs[candidate]) == 1           # this leader lacks the entry
    return lost, won


def main(parts):
    if "quorum" in parts:
        quorum_part(3)
        quorum_part(5)
    if "vanish" in parts:
        for write_back in (False, True):
            back, total = count_going_back(write_back)
            print(f"\nwrite back = {write_back}: {back} of {total} pairs of reads go back in time")
    if "lag" in parts:
        print()
        for name, row in compare_reads().items():
            print(name, row)
    if "vote" in parts:
        print("\ncopies of the entry | leaders without it, votes compare logs | votes do not")
        for holders in range(1, 6):
            print(holders, count_lost_elections(holders),
                  count_lost_elections(holders, compare_logs=False))


if __name__ == "__main__":
    names = ("quorum", "vanish", "lag", "vote")
    chosen = sys.argv[1:] or names
    if set(chosen) - set(names):
        sys.exit(f"unknown part, choose from: {', '.join(names)}")
    main(chosen)
