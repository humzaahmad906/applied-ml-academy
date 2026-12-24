"""Not run yet on the real workbook. A log of every prediction, and percentiles that can be added up.

Tried on small made-up tables and on the invented shop of shop_lab.toy_orders, to see that the code works.

uv pip install pandas numpy pyarrow openpyxl scikit-learn
python code/prediction_log_lab.py log      # needs the workbook from lesson 10.1
python code/prediction_log_lab.py times    # a simulation with made-up times: only numpy
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEYS = ["customer", "as_of"]                       # every other known column of `rows` is a feature
NOT_FEATURES = KEYS + ["label", "baseline"]


# ---------- 1. The prediction log ----------
def plain(value):
    """A value that JSON can hold. A missing number becomes null, because NaN is not valid JSON."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def log_predictions(rows, p, version, path="predictions.jsonl"):
    """Appends one line per row. The id comes from the content, so an exact rerun gets the same ids."""
    names = [c for c in rows.columns if c not in NOT_FEATURES]
    lines = []
    for row, chance in zip(rows.to_dict("records"), p, strict=True):
        record = {"customer": int(row["customer"]), "as_of": pd.Timestamp(row["as_of"]).isoformat(),
                  "version": plain(version), "features": {c: plain(row[c]) for c in names}, "p": float(chance)}
        content = json.dumps(record, sort_keys=True, allow_nan=False)
        lines.append(json.dumps({"prediction_id": hashlib.sha256(content.encode()).hexdigest()[:16], **record}))
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(line + "\n" for line in lines))


def read_log(path="predictions.jsonl"):
    """The log as a table, features as columns. Lines with the same id are exact copies, so one is kept."""
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if not records:
        return pd.DataFrame(columns=["prediction_id", *KEYS, "version", "p"])
    table = pd.DataFrame([{**{k: v for k, v in r.items() if k != "features"}, **r["features"]} for r in records])
    table["as_of"] = pd.to_datetime(table["as_of"])
    return table.drop_duplicates("prediction_id").reset_index(drop=True)


# ---------- 2. What was done with the predictions ----------
def log_decisions(log, called, path="decisions.jsonl"):
    """One line per customer on the list that was really sent: the id, the rank (1 = lowest chance) and the action."""
    lowest = log.sort_values(["p", "customer"]).head(called)
    with open(path, "a", encoding="utf-8") as f:
        for rank, pid in enumerate(lowest["prediction_id"], start=1):
            f.write(json.dumps({"prediction_id": pid, "rank": rank, "action": "call"}) + "\n")


def what_moved_it(predict, row, typical):
    """How the chance changes when one feature at a time is set to a typical value. `row` is a table with one row."""
    p = float(predict(row)[0])
    changes = {}
    for name, value in typical.items():
        swapped = row.astype({name: float})
        swapped[name] = value
        changes[name] = float(predict(swapped)[0]) - p
    return pd.Series(changes).sort_values(key=abs, ascending=False)


# ---------- 3. Signals from a batch job ----------
def batch_signals(rows, orders, as_of, finished):
    """What a weekly job should report about itself. Times are pandas Timestamps."""
    seen = orders.loc[orders["time"] < as_of, "time"]
    return {"rows": len(rows), "customers_twice": int(rows["customer"].duplicated().sum()),
            "newest_order_age_hours": (as_of - seen.max()) / pd.Timedelta(hours=1),
            "finished_after_minutes": (finished - as_of) / pd.Timedelta(minutes=1)}


# ---------- 4. Percentiles ----------
def percentile(values, q):
    """Nearest rank: the smallest value that at least a share q of all values do not exceed."""
    return float(np.sort(values)[math.ceil(q * len(values)) - 1])


def buckets(values, bounds):
    """Counts per bucket. A value equal to a bound belongs to the bucket below it. The last bucket has no upper end."""
    return np.bincount(np.searchsorted(bounds, values, side="left"), minlength=len(bounds) + 1)


def bucket_percentile(counts, bounds, q):
    """A percentile from bucket counts, as if the values were spread evenly inside their bucket."""
    rank, total = q * counts.sum(), np.cumsum(counts)
    i = int(np.searchsorted(total, rank, side="left"))
    if i == len(bounds):
        return float(bounds[-1])                   # all we know: it is above the last bound
    low, before = (bounds[i - 1], total[i - 1]) if i else (0.0, 0)
    return float(low + (bounds[i] - low) * (rank - before) / counts[i])


# ---------- 5. The experiments ----------
def log_experiment():
    from shop_lab import FEATURES, SPLITS, load_orders, make_rows, predict, snapshot, train_model

    orders = load_orders()
    train = make_rows(orders, "train")
    model = train_model(train)
    folder = Path("data/log_10_19")
    folder.mkdir(parents=True, exist_ok=True)
    predictions, decisions = folder / "predictions.jsonl", folder / "decisions.jsonl"
    decisions.unlink(missing_ok=True)              # a fresh list of decisions; the prediction log may stay
    for as_of in pd.date_range(*SPLITS["live"], freq="7D"):
        rows = snapshot(orders, as_of)
        log_predictions(rows, predict(model, rows), version=1, path=predictions)
        log = read_log(predictions)
        log_decisions(log[log["as_of"] == as_of], called=100, path=decisions)
        print(as_of.date(), batch_signals(rows, orders, as_of, finished=as_of + pd.Timedelta(minutes=9)))
    print("rows in the log:", len(read_log(predictions)), "  size in MB:", predictions.stat().st_size / 1e6)

    # The complaint: "why did you call me in the week of 26 September?"
    log = read_log(predictions).merge(pd.read_json(decisions, lines=True), on="prediction_id")
    case = log[(log["as_of"] == "2011-09-26") & (log["rank"] == 1)]
    print("\nthe line in the log\n", case.T.to_string())
    typical = train[FEATURES].median()
    print("\nchange in the chance if this one feature had been typical")
    print(what_moved_it(lambda r: predict(model, r), case, typical).to_string())


def times_experiment():
    print("SIMULATION: made-up response times in seconds, two servers\n")
    rng = np.random.default_rng(0)
    a, b = rng.lognormal(np.log(0.08), 0.5, 9000), rng.lognormal(np.log(0.40), 0.6, 1000)
    both = np.concatenate([a, b])
    coarse = np.array([0.1, 1.0, 10.0])
    fine = np.array([0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0])
    for q in (0.50, 0.95, 0.99):
        print(f"{q:.0%}  all requests {percentile(both, q):.3f}"
              f"   mean of the two servers {(percentile(a, q) + percentile(b, q)) / 2:.3f}"
              f"   3 bounds {bucket_percentile(buckets(a, coarse) + buckets(b, coarse), coarse, q):.3f}"
              f"   14 bounds {bucket_percentile(buckets(a, fine) + buckets(b, fine), fine, q):.3f}")


if __name__ == "__main__":
    parts = {"log": log_experiment, "times": times_experiment}
    if len(sys.argv) != 2 or sys.argv[1] not in parts:
        sys.exit("usage: python code/prediction_log_lab.py log | times")
    parts[sys.argv[1]]()
