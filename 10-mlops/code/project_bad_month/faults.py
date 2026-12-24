"""Not run on the real shop data yet. Hides the faults of project 4 and applies them to the shop's data.

Tried only on a small invented table. Do not read plan.sealed before you have scored the project:
the text in it is only scrambled, not protected.
"""
import base64
import hashlib
import json
import random
import secrets
from pathlib import Path

import pandas as pd

from shop_lab import break_orders

DATA_FAULTS = ("pence", "no_customer", "late_day")
CAUSES = DATA_FAULTS + ("wrong_model",)
WEEK = pd.Timedelta(days=7)


def draw_plan(mondays, seed):
    """Two or three different faults, at least two lists apart, and sometimes a harmless model change."""
    rng = random.Random(seed)
    causes = rng.sample(CAUSES, rng.choice([2, 3]))
    if "wrong_model" not in causes and rng.random() < 0.7:      # so a new version alone proves nothing
        causes.append("harmless_model")
    while True:                                    # list 0 is always quiet
        firsts = rng.sample(range(1, len(mondays) - 1), len(causes))
        if all(abs(a - b) >= 2 for i, a in enumerate(firsts) for b in firsts[:i]):
            break
    plan = []
    for cause, first in zip(causes, firsts):
        start = mondays[first]
        if cause in DATA_FAULTS:                   # begins on one of the days Monday to Friday before that list
            start = start - WEEK + pd.Timedelta(days=rng.randrange(5))
        plan.append({"cause": cause, "first_list": first, "start": str(start)})
    return sorted(plan, key=lambda event: event["first_list"])


def seal(mondays, path, seed=None):
    """Write the scrambled plan. Returns its hash, which proves later that nobody changed it."""
    seed = secrets.randbelow(10**9) if seed is None else seed
    text = json.dumps({"seed": seed, "plan": draw_plan(mondays, seed)})
    data = base64.b64encode(text.encode())
    Path(path).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def open_seal(path, expected_hash):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError("the sealed plan was changed after the start")
    return json.loads(base64.b64decode(data))["plan"]


def data_as_seen(orders, plan, repaired, now):
    """The lines that the shop's system shows at `now`, with every fault that has not been repaired."""
    seen = orders[orders["time"] < now]
    for event in plan:
        start = pd.Timestamp(event["start"])
        if event["cause"] in DATA_FAULTS and event["cause"] not in repaired and start < now:
            seen = break_orders(seen, event["cause"], start)
    return seen
