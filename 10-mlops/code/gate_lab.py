"""Lesson 10.12: a gate that a new model must pass. It has not been run on the real data yet.

Tried only on a small made-up shop: the functions work and the gate refuses planted faults.
The experiment in main() needs the Online Retail II file from lesson 10.1.
"""

import argparse
import time

import numpy as np
import pandas as pd

from shop_lab import (FEATURES, baseline, load_orders, log_loss, make_rows, predict,
                      snapshot, train_model)

MARGIN = 0.01          # overall log loss: the most we are willing to lose
SLICE_MARGIN = 0.02    # the same for one slice
ROUNDS = 2000          # bootstrap rounds
WRONG_WAY = 0.01       # average move in the wrong direction that we still accept
MIN_GAP = 0.10         # smallest gap in chance between the two known customers
MAX_SECONDS = 10.0     # scoring all rows once
TOLERANCE = 1e-9       # two answers that should be the same


# ---------- scores ----------

def row_loss(y, p):
    """Log loss of every row, clipped in the same way as shop_lab.log_loss."""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def customer_range(diff, customers, rounds=ROUNDS, seed=0):
    """Mean of diff with a 95% range. Whole customers are drawn, never single rows."""
    diff = np.asarray(diff, dtype=float)
    codes, names = pd.factorize(np.asarray(customers))
    total = np.bincount(codes, weights=diff)       # sum of differences per customer
    count = np.bincount(codes)                     # rows per customer
    rng = np.random.default_rng(seed)
    means = np.empty(rounds)
    for i in range(rounds):
        pick = rng.integers(0, len(names), len(names))
        means[i] = total[pick].sum() / count[pick].sum()
    low, high = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(low), float(high)


def verdict(mean, low, high, margin):
    """fine: a loss above the margin is ruled out. worse: clearly worse, and by more than the margin."""
    if high < margin:
        return "fine"
    if low > 0 and mean > margin:
        return "worse"
    return "undecided"


def compare(y, p_old, p_new, customers, margin, seed=0):
    loss_old, loss_new = row_loss(y, p_old), row_loss(y, p_new)
    mean, low, high = customer_range(loss_new - loss_old, customers, seed=seed)
    return {"rows": len(loss_old), "customers": int(pd.Series(np.asarray(customers)).nunique()),
            "old": float(loss_old.mean()), "new": float(loss_new.mean()),
            "diff": mean, "low": low, "high": high, "margin": margin,
            "verdict": verdict(mean, low, high, margin)}


def rate_among_lowest(rows, p, k=100):
    """Share of the k customers with the lowest chance, per Monday, who bought anyway."""
    table = pd.DataFrame({"as_of": rows["as_of"].to_numpy(),
                          "label": rows["label"].to_numpy(dtype=float), "p": p})
    lowest = table.sort_values("p", kind="stable").groupby("as_of").head(k)
    return float(lowest["label"].mean())


# ---------- behaviour ----------

def known_pair():
    """Two invented customers. Nobody in the team doubts who is more likely to come back."""
    loyal = {"days_since_order": 2, "orders_30d": 4, "orders_90d": 12, "spend_90d": 2400.0,
             "returns_90d": 0, "items_per_order": 120.0, "is_uk": 1}
    fading = {"days_since_order": 85, "orders_30d": 0, "orders_90d": 1, "spend_90d": 40.0,
              "returns_90d": 0, "items_per_order": 10.0, "is_uk": 1}
    return pd.DataFrame([loyal, fading])[FEATURES]


def check_known(model):
    loyal, fading = predict(model, known_pair())
    if loyal - fading < MIN_GAP:
        return [f"known case: the loyal customer gets {loyal:.2f}, the fading one {fading:.2f}"]
    return []


def check_direction(model, rows, days=14):
    """Waiting two weeks longer must not raise the chance, on average."""
    # Only customers for whom the change is possible: no order in the last 30 days,
    # and still inside the 90-day window afterwards.
    since = rows["days_since_order"]
    able = rows[(rows["orders_30d"] == 0) & (since >= 30) & (since + days < 90)]
    if able.empty:
        return ["direction: no rows to test on"]
    later = able.copy()
    later["days_since_order"] = later["days_since_order"] + days
    move = float(np.mean(predict(model, later) - predict(model, able)))
    if move > WRONG_WAY:
        return [f"direction: {days} more days of silence raise the chance by {move:.3f}"]
    return []


def check_invariance(model, rows, seed=0):
    """Row order, the customer number and the company in the batch must not matter."""
    p = predict(model, rows)
    order = np.random.default_rng(seed).permutation(len(rows))
    renamed = rows.copy()
    renamed["customer"] = np.arange(len(rows))
    alone = np.concatenate([predict(model, rows.iloc[[i]]) for i in order[:20]])
    problems = []
    for name, other, wanted in [("row order", predict(model, rows.iloc[order]), p[order]),
                                ("customer number", predict(model, renamed), p),
                                ("a row on its own", alone, p[order[:20]])]:
        if np.max(np.abs(other - wanted)) > TOLERANCE:
            problems.append(f"invariance: {name} changes the prediction")
    return problems


def check_output(model, rows):
    """One finite chance per row, inside the time limit (best of three)."""
    seconds = []
    for _ in range(3):
        start = time.perf_counter()
        p = np.asarray(predict(model, rows))
        seconds.append(time.perf_counter() - start)
    problems = []
    if p.shape != (len(rows),) or not np.isfinite(p).all() or p.min() < 0 or p.max() > 1:
        problems.append("output: not one chance between 0 and 1 for each row")
    if min(seconds) > MAX_SECONDS:
        problems.append(f"speed: {min(seconds):.1f} seconds for {len(rows)} rows")
    return problems


# ---------- the gate ----------

def gate(old_model, new_model, rows, slices=("is_uk",), seed=0):
    """Decide whether new_model may replace old_model. Nothing is changed or saved.

    rows: closed rows that neither model was trained on, with FEATURES, customer, as_of, label.
    old_model None: the new model must beat the predictions in rows["baseline"].
    """
    reasons = check_output(new_model, rows)
    if reasons:                                    # nothing else can be measured
        return {"passed": False, "reasons": reasons, "scores": {}}
    reasons += check_known(new_model)
    reasons += check_direction(new_model, rows)
    reasons += check_invariance(new_model, rows, seed)

    y, customers = rows["label"].to_numpy(dtype=float), rows["customer"].to_numpy()
    p_new = np.asarray(predict(new_model, rows))
    first = old_model is None
    p_old = rows["baseline"].to_numpy(dtype=float) if first else np.asarray(predict(old_model, rows))

    overall = compare(y, p_old, p_new, customers, 0.0 if first else MARGIN, seed)
    scores = {"overall": overall}
    if overall["verdict"] != "fine":
        need = "beat the baseline" if first else f"rule out a loss of {MARGIN}"
        reasons.append(f"overall: does not {need} "
                       f"({overall['diff']:+.4f}, range {overall['low']:+.4f} to {overall['high']:+.4f})")

    for column in slices:
        values = rows[column].to_numpy()
        for value in pd.unique(values):
            mask = values == value
            name = f"{column}={value}"
            scores[name] = compare(y[mask], p_old[mask], p_new[mask], customers[mask],
                                   SLICE_MARGIN, seed)
            if scores[name]["verdict"] == "worse":
                reasons.append(f"slice {name}: worse by {scores[name]['diff']:+.4f}")

    scores["rate_among_lowest"] = {"old": rate_among_lowest(rows, p_old),
                                   "new": rate_among_lowest(rows, p_new)}
    return {"passed": not reasons, "reasons": reasons, "scores": scores}


# ---------- a test of the data path, not of the model ----------

def sees_the_future(make_snapshot, orders, as_of):
    """True if the features change when every line from as_of on is deleted."""
    as_of = pd.Timestamp(as_of)
    full = make_snapshot(orders, as_of)
    cut = make_snapshot(orders[orders["time"] < as_of], as_of)
    keys = ["customer"] + FEATURES
    full = full[keys].sort_values("customer").reset_index(drop=True)
    cut = cut[keys].sort_values("customer").reset_index(drop=True)
    return not full.equals(cut)


def leaky_snapshot(orders, as_of):
    """The mistake: orders_30d is counted over the 30 days AFTER the Monday."""
    as_of = pd.Timestamp(as_of)
    rows = snapshot(orders, as_of)
    late = snapshot(orders, as_of + pd.Timedelta(days=30)).set_index("customer")["orders_30d"]
    rows["orders_30d"] = rows["customer"].map(late).fillna(0).astype(rows["orders_30d"].dtype)
    return rows


def leaky_rows(orders, rows):
    """The same rows, with orders_30d from the broken function."""
    parts = []
    for as_of, part in rows.groupby("as_of", sort=False):
        bad = leaky_snapshot(orders, as_of).set_index("customer")["orders_30d"]
        part = part.copy()
        part["orders_30d"] = part["customer"].map(bad).to_numpy(dtype=part["orders_30d"].dtype)
        parts.append(part)
    return pd.concat(parts)


def show(name, result):
    print(f"\n{name}: {'PASS' if result['passed'] else 'BLOCKED'}")
    for reason in result["reasons"]:
        print("  -", reason)
    for part, s in result["scores"].items():
        if part == "rate_among_lowest":
            print(f"  bought anyway among the 100 lowest: old {s['old']:.3f}, new {s['new']:.3f}")
        else:
            print(f"  {part:10s} {s['customers']:6d} customers  old {s['old']:.4f}  new {s['new']:.4f}"
                  f"  diff {s['diff']:+.4f} [{s['low']:+.4f}, {s['high']:+.4f}]  {s['verdict']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", default="data/online_retail_II.xlsx")
    orders = load_orders(parser.parse_args().orders)
    train, valid = make_rows(orders, "train"), make_rows(orders, "valid")

    old = train_model(train, kind="logistic")
    valid["baseline"] = baseline(train, valid)

    shuffled = train.copy()
    shuffled["label"] = np.random.default_rng(0).permutation(shuffled["label"].to_numpy())
    pence = train.copy()
    pence["spend_90d"] = pence["spend_90d"] * 100
    last_two = sorted(train["as_of"].unique())[-2:]

    good = train_model(train)
    leaked = train_model(leaky_rows(orders, train))
    show("first model against the baseline", gate(None, old, valid))
    show("good: boosting, all training weeks", gate(old, good, valid))
    show("bad 1: shuffled labels", gate(old, train_model(shuffled), valid))
    show("bad 2: leaked label, scored on its own leaked rows",
         gate(old, leaked, leaky_rows(orders, valid)))
    show("bad 2 again, scored on honest rows", gate(old, leaked, valid))
    show("bad 3: trained on spend in pence", gate(old, train_model(pence), valid))
    show("bad 4: trained on two weeks",
         gate(old, train_model(train[train["as_of"].isin(last_two)]), valid))

    monday = valid["as_of"].iloc[0]
    print("\nDoes the feature code see the future?")
    print("  snapshot:      ", sees_the_future(snapshot, orders, monday))
    print("  leaky_snapshot:", sees_the_future(leaky_snapshot, orders, monday))
    print(f"\ncheck: gate and shop_lab agree on log loss: "
          f"{np.isclose(row_loss(valid['label'], predict(good, valid)).mean(), log_loss(valid['label'], predict(good, valid)))}")


if __name__ == "__main__":
    main()
