"""Not run on the real data yet. The functions were tried on the invented shop of shop_lab.py only.

How often should the Monday model be trained again, and on how much history?
Replays seven plans inside the training and validation weeks. The test and live weeks are never opened.

uv pip install numpy pandas scikit-learn pyarrow openpyxl
python code/retrain_lab.py            # needs data/online_retail_II.xlsx, see lesson 10.1
python code/retrain_lab.py --toy      # an invented shop, only to see that the code works
"""
import sys

import numpy as np
import pandas as pd

from gate_lab import gate, row_loss
from shop_lab import customer_range, load_orders, make_rows, predict, toy_orders, train_model

WEEK = pd.Timedelta(weeks=1)
LABEL = pd.Timedelta(days=30)
WINDOW = 26                                    # weeks in the short history, and the least we train on


# ---------- 1. Which rows may be used? ----------
def closed_rows(rows, now):
    """Rows whose 30 days are over at `now`."""
    return rows[rows["as_of"] + LABEL <= pd.Timestamp(now)]


def last_weeks(rows, weeks):
    """The newest `weeks` Mondays. None keeps everything."""
    days = np.sort(rows["as_of"].unique())
    return rows if weeks is None else rows[rows["as_of"].isin(days[-weeks:])]


def split_for_gate(rows, now, gate_weeks=4):
    """The newest closed Mondays test, and the rows that were closed before the first of them train."""
    closed = closed_rows(rows, now)
    test = last_weeks(closed, gate_weeks)
    return closed_rows(rows, test["as_of"].min()), test


# ---------- 2. When is it worth the money? ----------
def weekly_cost(every, ageing, retrain):
    """Average cost per week if we retrain every `every` weeks and each week of age costs `ageing` more."""
    return retrain / every + ageing * (every - 1) / 2


def best_interval(ageing, retrain):
    return (2 * retrain / ageing) ** 0.5


# ---------- 3. One retrain, with its guards ----------
def retrain(rows, now, old_model, broken_rules, gate_weeks=4):
    """Returns (model to use, reason). Keeps the old model if anything is in doubt.

    `old_model` must not have seen the gate weeks. `broken_rules` comes from the data checks of lesson 10.6.
    """
    if broken_rules:
        return old_model, "not trained, the data is broken: " + "; ".join(broken_rules)
    train, test = split_for_gate(rows, now, gate_weeks)
    new_model = train_model(train)
    result = gate(old_model, new_model, test)
    return (new_model, "passed") if result["passed"] else (old_model, "refused: " + "; ".join(result["reasons"]))


# ---------- 4. The replay ----------
def replay(rows, every, window):
    """Scores every Monday with the model of that day. `every` None: train once and never again.

    Returns the rows from the first Monday that has 26 closed weeks, with the loss of each row and the model's age.
    """
    days = np.sort(rows["as_of"].unique())
    first = next(d for d in days if closed_rows(rows, d)["as_of"].nunique() >= WINDOW)
    parts, model, trained = [], None, None
    for day in days[days >= first]:
        if model is None or (every is not None and day - trained >= every * WEEK):
            model, trained = train_model(last_weeks(closed_rows(rows, day), window)), day
        today = rows[rows["as_of"] == day]
        parts.append(today.assign(loss=row_loss(today["label"], predict(model, today)), age=(day - trained) / WEEK))
    return pd.concat(parts, ignore_index=True)


def main():
    toy = "--toy" in sys.argv
    if toy:
        print("INVENTED ORDERS: these numbers say nothing about any shop.\n")
    orders = toy_orders(customers=1000) if toy else load_orders()
    rows = pd.concat([make_rows(orders, "train"), make_rows(orders, "valid")], ignore_index=True)

    never = replay(rows, None, WINDOW)
    weeks = never["as_of"].nunique()
    print(f"{weeks} Mondays from {never['as_of'].min():%Y-%m-%d} to {never['as_of'].max():%Y-%m-%d}, {len(never)} rows")
    print(f"never retrained: log loss {never['loss'].mean():.4f}\n")

    print("Loss minus the loss of 'never' on the same rows. Below zero: retraining helped. 95% range over customers")
    print(f"{'history':<12}{'every':>9}{'difference':>13}{'range':>24}{'worst Monday':>15}")
    gains = {}
    for name, window in (("all", None), ("26 weeks", WINDOW)):
        for every in (1, 4, 13):
            plan = replay(rows, every, window)
            gain = plan["loss"] - never["loss"]             # the rows are in the same order in both
            low, high = customer_range(plan["customer"], gain)
            by_day = gain.groupby(plan["as_of"]).mean()
            gains[f"{name}, {every}"] = by_day
            print(f"{name:<12}{every:>7} w{gain.mean():>+13.4f}{low:>+13.4f} to{high:>+8.4f}{by_day.max():>+15.4f}")

    print("\nThe same difference for each Monday (history, weeks between retrains)")
    table = pd.DataFrame(gains)
    table.insert(0, "age of 'never'", never.groupby("as_of")["age"].first())
    print(table.round(4).to_string())


if __name__ == "__main__":
    main()
