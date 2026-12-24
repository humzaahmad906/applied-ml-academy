"""Not run on the real workbook. Tried on the invented shop on 24 December 2026. What the call list brings to the shared way.

"How likely is it that this customer buys again in the next 30 days?" with the same names as
final_project/task.py. Rows, models and scores come from shop_lab and gate_lab. Nothing is new here except the names.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import shop_lab
from gate_lab import MARGIN, SLICE_MARGIN, compare
from shop_lab import HORIZON, baseline, predict

FIRST_MONDAY = pd.Timestamp("2010-03-01")
LIST_SIZE = 100                     # the customers with the lowest chance get a call


def label(orders, rows, monday):
    """1 if the customer buys something in [monday, monday + 30 days), else 0."""
    return shop_lab._label(orders, rows, monday).to_numpy(dtype=float)


def make_rows(orders, mondays):
    parts = [shop_lab.snapshot(orders, monday) for monday in mondays]
    return pd.concat([part.assign(label=label(orders, part, monday)) for part, monday in zip(parts, mondays)],
                     ignore_index=True)


def train(rows, kind="boosting", seed=0, **params):
    return shop_lab.train_model(rows, kind, seed, **params)


def top(rows, estimate):
    """The customers to call. Ties go to the lowest customer number."""
    table = pd.DataFrame({"customer": rows["customer"].to_numpy(), "estimate": np.asarray(estimate)})
    return [int(c) for c in table.sort_values(["estimate", "customer"])["customer"].head(LIST_SIZE)]


def invalid(estimate):
    """Rows whose answer is not a chance."""
    estimate = np.asarray(estimate, dtype=float)
    return ~np.isfinite(estimate) | (estimate < 0) | (estimate > 1)


def gate(rows, new, old, first):
    """The comparison of lesson 10.16, on answers. first: `old` is the baseline and must be beaten."""
    if invalid(new).any():
        return {"passed": False, "reasons": [f"{int(invalid(new).sum())} answers cannot be used"], "scores": {}}
    uk, reasons, scores = (rows["is_uk"] == 1).to_numpy(), [], {}
    for name, mask in {"all": np.ones(len(rows), dtype=bool), "UK": uk, "not UK": ~uk}.items():
        if not mask.any():
            continue
        margin = SLICE_MARGIN if name != "all" else 0.0 if first else MARGIN
        s = scores[name] = compare(rows["label"][mask], np.asarray(old)[mask], np.asarray(new)[mask],
                                   rows["customer"][mask], margin)
        if s["verdict"] == "worse" or (name == "all" and s["verdict"] != "fine"):
            reasons.append(f"{name}: log loss changes by {s['diff']:+.4f} ({s['low']:+.4f} to {s['high']:+.4f}), allowed {margin}")
    return {"passed": not reasons, "reasons": reasons, "scores": scores}
