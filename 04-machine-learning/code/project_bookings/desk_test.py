"""The test of the calls in lesson 4.31. INVENTED: the real hotels never ran it.

12,000 bookings with a high probability. For each one a coin decided: call or no call.
One row per booking, with these columns:

  hotel, segment   as in the bookings file
  called           1 if the coin said "call"
  cancelled        1 if the guest cancelled, and another guest took the room
  empty_night      1 if nobody slept in the room: a no-show, or a cancellation that came too late
  fell_through     1 if this guest did not come, for either reason

Checked on 24 December 2026. Do not read the code below before your report is written.
"""
import numpy as np
import pandas as pd

BOOKINGS = 12_000
SEGMENTS = ["Online", "Agency", "Groups", "Direct", "Corporate", "Other"]





















# ---------------------------------------------------------------------------
# STOP. The answers are below.
# ---------------------------------------------------------------------------
EMPTY = (0.18, 0.12)            # chance of an empty night: not called, called
CANCELLED = (0.06, 0.14)        # chance of a cancellation in time: a call reminds people
SEED = 84


def make_test(seed=SEED):
    """The effect is the same in every slice. Slices that look different do so by luck."""
    rng = np.random.default_rng(seed)
    n = BOOKINGS
    table = pd.DataFrame({
        "hotel": rng.choice(["City Hotel", "Resort Hotel"], size=n, p=[0.7, 0.3]),
        "segment": rng.choice(SEGMENTS, size=n, p=[0.42, 0.22, 0.14, 0.10, 0.07, 0.05]),
        "called": rng.integers(0, 2, size=n)})
    empty, cancelled = np.array(EMPTY)[table["called"]], np.array(CANCELLED)[table["called"]]
    draw = rng.random(n)
    table["empty_night"] = (draw < empty).astype(int)
    table["cancelled"] = ((draw >= empty) & (draw < empty + cancelled)).astype(int)
    table["fell_through"] = table["empty_night"] + table["cancelled"]
    return table
