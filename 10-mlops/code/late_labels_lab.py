"""Not run yet on the real workbook. Scores with closed labels only, an early label, and an estimate without labels.

Tried on small made-up tables and on the invented shop of shop_lab.toy_orders, to see that the code works.

uv pip install pandas numpy pyarrow openpyxl scikit-learn
python code/late_labels_lab.py            # the real live weeks; needs the workbook from lesson 10.1
python code/late_labels_lab.py leavers    # the same, with an INJECTED change: half of the customers stop buying
"""
import sys

import numpy as np
import pandas as pd


# ---------- 1. Labels ----------
def closed(log, now, days=30):
    """The rows whose window of `days` is over at the moment `now`."""
    return log[log["as_of"] + pd.Timedelta(days=days) <= now].copy()


def add_labels(log, orders, days=30):
    """Adds `label`: 1 if the customer has an uncancelled purchase in [as_of, as_of + days), else 0.

    It cannot know whether the window is over. Call `closed` first, with at least as many days.
    """
    buys = orders[~orders["cancelled"] & orders["customer"].notna()]
    times = {c: np.sort(t.to_numpy()) for c, t in buys.groupby("customer")["time"]}
    never = np.array([], dtype="datetime64[ns]")
    label = []
    for customer, start in zip(log["customer"], log["as_of"]):
        t, end = times.get(customer, never), start + pd.Timedelta(days=days)
        first = np.searchsorted(t, np.datetime64(start), side="left")
        label.append(int(first < len(t) and t[first] < np.datetime64(end)))
    return log.assign(label=np.array(label, dtype=int))


# ---------- 2. Before the labels are there ----------
def expected_accuracy(p, cut=0.5):
    """The accuracy to expect if every chance in p is true."""
    p = np.asarray(p, float)
    return float(np.where(p >= cut, p, 1 - p).mean())


def expected_log_loss(p):
    """The log loss to expect if every chance in p is true."""
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return float(-(p * np.log(p) + (1 - p) * np.log(1 - p)).mean())


def early_check(history, week, groups=5):
    """Compares early buyers in `week` with what past customers with a similar p did. Both need `p` and `label`."""
    edges = np.unique(np.quantile(history["p"], np.arange(1, groups) / groups))
    past = history["label"].groupby(np.searchsorted(edges, history["p"])).mean()
    rate = past.reindex(np.searchsorted(edges, week["p"])).to_numpy()
    expected, seen = rate.sum(), int(week["label"].sum())
    return {"expected": float(expected), "seen": seen, "z": float((seen - expected) / np.sqrt((rate * (1 - rate)).sum()))}


# ---------- 3. The score when they are ----------
def loss_per_row(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -np.where(np.asarray(y) == 1, np.log(p), np.log(1 - p))


def mean_range(x, rounds=2000, seed=0):
    """95% bootstrap range of an average. One week holds each customer once, so rows are customers."""
    x = np.asarray(x, float)
    picks = np.random.default_rng(seed).integers(0, len(x), (rounds, len(x)))
    return tuple(np.quantile(x[picks].mean(axis=1), [0.025, 0.975]))


# ---------- 4. The replay ----------
def leavers(orders, start, share=0.5, seed=0):
    """INJECTED: from `start` on, a random share of the customers never buys again."""
    customers = np.sort(orders["customer"].dropna().unique())
    gone = np.random.default_rng(seed).choice(customers, int(share * len(customers)), replace=False)
    return orders[~((orders["time"] >= start) & orders["customer"].isin(gone))]


def replay(change=None):
    from shop_lab import SPLITS, baseline, load_orders, make_rows, predict, snapshot, train_model

    orders = load_orders()
    train = make_rows(orders, "train")
    model = train_model(train)

    def score(days):
        rows = pd.concat([snapshot(orders, d) for d in days], ignore_index=True)
        return rows.assign(p=predict(model, rows))

    if change == "leavers":
        orders = leavers(orders, pd.Timestamp("2011-10-10"))
        print("INJECTED: half of the customers stop buying on 10 October\n")
    past_days = [d for s in ("valid", "test") for d in pd.date_range(*SPLITS[s], freq="7D")]
    past = score(past_days)
    history = add_labels(past, orders, days=7)                      # what the old weeks looked like after 7 days
    print("Before launch: can we trust the estimate? All of these labels are closed")
    for as_of, week in add_labels(past, orders).groupby("as_of"):
        loss = loss_per_row(week["label"], week["p"])
        low, high = mean_range(loss)
        print(f"   {as_of.date()}  estimate {expected_log_loss(week['p']):.4f}  true {loss.mean():.4f} ({low:.4f} to {high:.4f})")
    print()
    live = pd.date_range(*SPLITS["live"], freq="7D")
    log = score(live)

    for now in pd.date_range(live[0], live[-1] + pd.Timedelta(days=30)):
        known = orders[orders["time"] < now]                        # nothing after today is visible
        for as_of, week in log[log["as_of"] <= now].groupby("as_of"):
            age, name = (now - as_of).days, f"{now.date()}  list of {as_of.date()}"
            if age == 0:
                print(f"{name}  estimate: log loss {expected_log_loss(week['p']):.4f}, buyers {week['p'].mean():.1%}")
            if age == 7:
                print(f"{name}  7 days:   {early_check(history, add_labels(closed(week, now, 7), known, 7))}")
            if age == 30:
                done = add_labels(closed(week, now), known)
                loss = loss_per_row(done["label"], done["p"])
                gain = loss_per_row(done["label"], baseline(train, done)) - loss
                low, high = mean_range(gain)
                print(f"{name}  CLOSED:   log loss {loss.mean():.4f}, buyers {done['label'].mean():.1%}, "
                      f"better than the baseline by {gain.mean():.4f} ({low:.4f} to {high:.4f})")

    now = pd.Timestamp("2011-10-24")
    print(f"\nThe wrong chart, drawn on {now.date()}: open lists are counted as if they were closed")
    wrong = add_labels(log[log["as_of"] < now], orders[orders["time"] < now])
    for as_of, week in wrong.groupby("as_of"):
        state = "closed" if as_of + pd.Timedelta(days=30) <= now else "OPEN"
        print(f"   {as_of.date()}  buyers {week['label'].mean():.1%}  log loss {loss_per_row(week['label'], week['p']).mean():.4f}  {state}")


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["leavers"]):
        sys.exit("usage: python code/late_labels_lab.py [leavers]")
    replay(*sys.argv[1:])
