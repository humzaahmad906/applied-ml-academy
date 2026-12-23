"""Not run yet on the real data, so lesson 4.13 states no results from it.

The product: load the calls, fit a model, turn a probability into a call list, count the money.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from features_lab import make_preprocessor
from leakage_lab import time_split

SEED = 0
CALL_COST, SALE_VALUE = 5, 100              # example values: change them before you look at any score
CUT = CALL_COST / SALE_VALUE                # call when p is above this
BLOCK_ROWS, BLOCK_CALLS = 206, 25           # one call list; with little staff, 25 calls from each list
NUMERIC = ["age", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "day_of_week", "poutcome"]


# ---------- 1. Data ----------
def load_calls(path):
    """Columns known before the call, and y as 0 or 1. The rows stay in time order."""
    table = pd.read_csv(path, sep=";")
    X = table[NUMERIC + CATEGORICAL].copy()
    X["pdays"] = X["pdays"].where(X["pdays"] < 999)         # 999 means "never contacted before", so: missing
    return X, (table["y"] == "yes").to_numpy().astype(int)


def four_parts(n_rows):
    """Row positions in time order: train, calibration, validation, test."""
    rest, test = time_split(n_rows, 0.2)
    rest, validation = time_split(len(rest), 0.2)
    train, calibration = time_split(len(rest), 0.2)
    return {"train": train, "calibration": calibration, "validation": validation, "test": test}


def block_labels(n_rows):
    """Number the call lists 0, 1, 2, ... in time order. All have about BLOCK_ROWS rows."""
    n_blocks = max(1, round(n_rows / BLOCK_ROWS))
    return np.arange(n_rows) * n_blocks // n_rows


# ---------- 2. Models: each function returns "rows in, probability out" ----------
def make_model(name):
    if name == "logistic":
        model = LogisticRegression(max_iter=2000)
    else:                                                   # no early stopping: it would pick a random slice of time
        model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                               early_stopping=False, random_state=SEED)
    return Pipeline([("prep", make_preprocessor(NUMERIC, CATEGORICAL)), ("model", model)])


def fit_candidates(X, y, parts):
    """Four candidates: two models, each raw and calibrated on later rows than it was trained on."""
    train, calibration = parts["train"], parts["calibration"]
    fitted = {}
    for name in ["logistic", "boosting"]:
        raw = make_model(name).fit(X.iloc[train], y[train])
        repaired = CalibratedClassifierCV(FrozenEstimator(raw), method="sigmoid")
        fitted[f"{name}, raw"] = raw
        fitted[f"{name}, calibrated"] = repaired.fit(X.iloc[calibration], y[calibration])
    return {name: lambda rows, m=model: m.predict_proba(rows)[:, 1] for name, model in fitted.items()}


def fit_rule(X, y, parts):
    """The simple rule: the share of buyers for each past outcome, counted on train and calibration rows."""
    seen = np.concatenate([parts["train"], parts["calibration"]])
    share = pd.Series(y[seen]).groupby(X["poutcome"].iloc[seen].to_numpy()).mean()
    return lambda rows: rows["poutcome"].map(share).fillna(y[seen].mean()).to_numpy(float)


# ---------- 3. Decisions. 1 is a call, 0 is no call, and a fraction is a chance to be called ----------
def call_all_good(p):
    """Case A, enough staff: call everybody above the cut."""
    return (np.asarray(p) > CUT).astype(float)


def call_best(p, blocks):
    """Case B, little staff: the best BLOCK_CALLS of each list, if above the cut. People tied for the last places share them."""
    p, blocks = np.asarray(p, float), np.asarray(blocks)
    call = np.zeros(len(p))
    for b in np.unique(blocks):
        rows = np.flatnonzero(blocks == b)
        room = min(BLOCK_CALLS, len(rows))
        border = np.sort(p[rows])[::-1][room - 1]
        above, tied = p[rows] > border, p[rows] == border
        call[rows] = above + tied * (room - above.sum()) / tied.sum()
    return call * (p > CUT)


def profit(y, call):
    """Money per row: a call costs CALL_COST and a buyer who is called brings SALE_VALUE."""
    return np.asarray(call) * (SALE_VALUE * np.asarray(y) - CALL_COST)
