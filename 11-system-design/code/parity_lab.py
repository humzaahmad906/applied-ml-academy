"""Lesson 11.22: compare an old and a new system, group by group, before a move.

The full script has not been run yet. The small functions were checked on toy
input only: the counts worked by hand in the lesson. The `power` command was
tried with a handful of repeats, to see that it finishes.

    python code/parity_lab.py hand       the example from the lesson
    python code/parity_lab.py power      how often a check sees a group that got worse
    python code/parity_lab.py wrapper    old and new side by side, with a failing new system

Standard library only.
"""
import logging
import math
import random
import sys
import time

log = logging.getLogger(__name__)


# ---------- comparing decisions ----------

def paired_range(broke, fixed, n):
    """Change in the share of right decisions, with a 95% range.

    The formula of lesson 7.36: half an example is added to each of the four
    cells, so that "nothing changed" does not give a range of zero width.
    """
    b, c, m = broke + 0.5, fixed + 0.5, n + 2
    half = 1.96 / m * math.sqrt(b + c - (c - b) ** 2 / m)
    centre = (c - b) / m
    return centre - half, centre + half


def parity(rows, margin=0.01):
    """rows: dicts with group, old, new and truth. truth may be None if old == new.

    Returns one line of counts for each group, and one for "all".
    """
    counts = {}
    for row in rows:
        for name in ("all", row["group"]):
            c = counts.setdefault(name, dict(n=0, differ=0, fixed=0, broke=0, neither=0))
            c["n"] += 1
            if row["old"] == row["new"]:
                continue
            if row["truth"] is None:
                raise ValueError("a decision that differs has no truth yet: judge it first")
            c["differ"] += 1
            if row["new"] == row["truth"]:
                c["fixed"] += 1
            elif row["old"] == row["truth"]:
                c["broke"] += 1
            else:
                c["neither"] += 1
    for c in counts.values():
        c["low"], c["high"] = paired_range(c["broke"], c["fixed"], c["n"])
        c["move"] = c["low"] > -margin
    return counts


def make_rows(group, n, fixed, broke, neither):
    """Rows with exactly these counts. Decisions are "hold", "ship" or "ask"."""
    rows = [dict(group=group, old="ship", new="hold", truth="hold")] * fixed
    rows += [dict(group=group, old="ship", new="hold", truth="ship")] * broke
    rows += [dict(group=group, old="ship", new="hold", truth="ask")] * neither
    rows += [dict(group=group, old="ship", new="ship", truth=None)] * (n - len(rows))
    return rows


# ---------- running both systems ----------

def side_by_side(old, new, request, record, share=1.0, rng=random):
    """Answer with the old system. For a share of requests, also try the new one.

    The user always gets the old answer. An error in the new system is written
    down and goes no further. A slow new system still makes the user wait here:
    in a live service, put the second call on a queue.
    """
    answer = old(request)
    if rng.random() < share:
        start = time.perf_counter()
        try:
            other, error = new(request), None
        except Exception as problem:        # any fault of the new system must stay here
            log.warning("new system failed: %r", problem)
            other, error = None, repr(problem)
        record(dict(request=request, old=answer, new=other, error=error,
                    seconds=time.perf_counter() - start))
    return answer


# ---------- how large must a group be? ----------

def draw_counts(n, p_fixed, p_broke, rng):
    fixed = broke = 0
    for _ in range(n):
        u = rng.random()
        fixed += u < p_fixed
        broke += p_fixed <= u < p_fixed + p_broke
    return fixed, broke


def share_allowed(n, p_fixed, p_broke, margin, repeats, seed):
    """Share of repeated checks in which a group of size n is allowed to move."""
    rng = random.Random(seed)
    allowed = 0
    for _ in range(repeats):
        fixed, broke = draw_counts(n, p_fixed, p_broke, rng)
        allowed += paired_range(broke, fixed, n)[0] > -margin
    return allowed / repeats


# ---------- commands ----------

def hand():
    rows = make_rows("private", 9500, 170, 45, 25) + make_rows("business", 500, 10, 45, 5)
    print(f"{'group':10}{'n':>8}{'differ':>8}{'fixed':>7}{'broke':>7}{'net':>6}   range in points   move?")
    for name, c in parity(rows).items():
        print(f"{name:10}{c['n']:8}{c['differ']:8}{c['fixed']:7}{c['broke']:7}{c['fixed'] - c['broke']:6}"
              f"   {100 * c['low']:+.1f} to {100 * c['high']:+.1f}      {'yes' if c['move'] else 'no'}")


def power(repeats=500, margin=0.01):
    cases = {"no change": (0.025, 0.025), "2 points worse": (0.015, 0.035), "7 points worse": (0.02, 0.09)}
    print("share of checks that let the group move, margin", margin)
    print(f"{'group size':>12}" + "".join(f"{name:>18}" for name in cases))
    for n in (100, 500, 2000, 5000):
        shares = [share_allowed(n, f, b, margin, repeats, seed=n) for f, b in cases.values()]
        print(f"{n:12}" + "".join(f"{s:18.2f}" for s in shares))


def wrapper():
    def old(order):
        return "hold" if order["amount"] > 500 else "ship"

    def new(order):
        return "hold" if order["amount"] / order["past_orders"] > 100 else "ship"

    seen = []
    for order in (dict(amount=900, past_orders=30), dict(amount=80, past_orders=4),
                  dict(amount=60, past_orders=0)):
        side_by_side(old, new, order, seen.append)
    for line in seen:
        print(line)


if __name__ == "__main__":
    commands = dict(hand=hand, power=power, wrapper=wrapper)
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        sys.exit(__doc__)
    commands[sys.argv[1]]()
