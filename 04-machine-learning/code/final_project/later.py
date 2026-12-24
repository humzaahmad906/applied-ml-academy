"""The months after your decision, for lesson 4.41. Do not read the code before your report is done.

Tried on 24 December 2026 with a few seeds, only to check that the code works.

from later import make_later
table = make_later(seed=4, picks=rule)   # rule: takes a table of customers, returns 0 or 1 for each

Customers whom the policy looked at from 1 December 2026 to 4 January 2027, with their outcome 90 days later.
"""
import numpy as np

import truth
from world import people

HOLDOUT = 0.10                  # this share, by coin, gets no offer whatever the policy says


def make_later(seed, picks, n=30_000):
    rng = np.random.default_rng([seed, 5])                        # parts 0 to 4 belong to world.py
    table = people(rng, n, 500_000)
    would_get = np.asarray(picks(table)).astype(int)
    holdout = (rng.random(n) < HOLDOUT).astype(int)
    offer = would_get * (1 - holdout)
    now = {"shift": truth.LATER_SHIFT, "helped": truth.LATER_EFFECT}
    chance = truth.stay_chance(table, shift=now["shift"]) + offer * truth.offer_effect(table, **now)
    stayed = (rng.random(n) < chance).astype(int)
    noise = rng.normal(1.0, 0.2, n).clip(0, 2)
    return table.assign(would_get=would_get, holdout=holdout, offer=offer, stayed=stayed,
                        margin_after=(stayed * table["margin_before"] * noise).round(2))
