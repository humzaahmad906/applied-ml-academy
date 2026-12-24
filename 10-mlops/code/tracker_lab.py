"""Lab for lesson 10.4: a run tracker, and what picking the best of many runs does to a score.

Not run on the real workbook yet. Tracker, search and luck were tried on the invented shop
(--toy). The MLflow part has not been run, it follows the MLflow documentation.

    python code/tracker_lab.py luck              the best of n useless settings, pure simulation
    python code/tracker_lab.py search --toy      20 settings on validation, the winner once on test
    python code/tracker_lab.py search            the same on the real data
    python code/tracker_lab.py show              a table of all runs
    python code/tracker_lab.py diff ID ID        what two runs have in common and what not
    python code/tracker_lab.py mlflow ID         copy one run into MLflow (needs: mlflow)
"""

import argparse
import json
import math
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from repeat_lab import code_version, file_hash
from shop_lab import (_row_losses, baseline, customer_range, load_orders, log_loss, lowest_rate,
                      make_rows, predict, toy_orders, train_model)


# ---------- the tracker ----------

def _plain(value):
    """NumPy numbers, paths and dates as something JSON can hold."""
    return value.item() if hasattr(value, "item") else str(value)


def log_run(params, metrics, tags, folder="runs"):
    """Write one run to its own file, runs/<id>.json, and return the id."""
    for name, value in metrics.items():
        if not math.isfinite(value):
            raise ValueError(f"metric {name} is {value}: log the run without it, "
                             "and say what happened in a tag")
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    run = {"id": run_id, "time": now.isoformat(), "params": dict(params),
           "metrics": dict(metrics), "tags": dict(tags)}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    unfinished = folder / f"{run_id}.tmp"
    unfinished.write_text(json.dumps(run, indent=2, sort_keys=True, default=_plain))
    os.replace(unfinished, folder / f"{run_id}.json")
    return run_id


def load_runs(folder="runs"):
    """All runs, oldest first."""
    runs = [json.loads(path.read_text()) for path in Path(folder).glob("*.json")]
    return sorted(runs, key=lambda run: (run["time"], run["id"]))


def diff_runs(a, b):
    """Every param, tag and metric that differs: name -> (value in a, value in b)."""
    different = {}
    for part in ("params", "tags", "metrics"):
        for key in sorted(a[part].keys() | b[part].keys()):
            left, right = a[part].get(key, "not logged"), b[part].get(key, "not logged")
            if left != right:
                different[f"{part}.{key}"] = (left, right)
    return different


def test_looks(runs, data):
    """How often the test rows of this data were scored before."""
    return sum(run["tags"].get("stage") == "test" and run["tags"].get("data") == data
               for run in runs)


# ---------- luck ----------

def luck(n_settings, noise, rounds=20000, seed=0):
    """Average measured gain of the best of n settings whose true gain is zero."""
    rng = np.random.default_rng(seed)
    return float(rng.normal(0, noise, (rounds, n_settings)).max(axis=1).mean())


# ---------- the search ----------

def draw_settings(n, seed=0):
    """n random settings for boosting. Learning rate and penalty are drawn on a log scale."""
    rng = np.random.default_rng([seed, 1])
    return [{"learning_rate": round(float(10 ** rng.uniform(-2, -0.5)), 4),
             "max_iter": int(rng.integers(50, 401)),
             "max_leaf_nodes": int(rng.integers(4, 64)),
             "min_samples_leaf": int(rng.integers(10, 201)),
             "l2_regularization": round(float(10 ** rng.uniform(-2, 1.5)), 4)}
            for _ in range(n)]


def gain_with_range(rows, p_old, p_new):
    """Drop in log loss from old to new on the same rows, with a range over customers."""
    gain = _row_losses(rows["label"], p_old) - _row_losses(rows["label"], p_new)
    return (float(gain.mean()), *customer_range(rows["customer"], gain))


def search(orders, data, n=20, seed=0, folder="runs"):
    train, valid = make_rows(orders, "train"), make_rows(orders, "valid")
    tags = {"code": code_version(), "data": data, "stage": "validation"}

    old = train_model(train)
    p_old = predict(old, valid)
    log_run({"kind": "baseline"}, {"valid_log_loss": log_loss(valid["label"],
                                                              baseline(train, valid))},
            {**tags, "why": "four numbers by recency, the rule to beat"}, folder)
    log_run({"kind": "boosting", "seed": 0}, {"valid_log_loss": log_loss(valid["label"], p_old),
                                              "valid_lowest_100": lowest_rate(valid, p_old)},
            {**tags, "why": "default settings, the old model"}, folder)

    results = []
    for params in draw_settings(n, seed):
        p = predict(train_model(train, **params), valid)
        gain, low, high = gain_with_range(valid, p_old, p)
        run_id = log_run({"kind": "boosting", "seed": 0, **params},
                         {"valid_log_loss": log_loss(valid["label"], p), "valid_gain": gain,
                          "valid_gain_low": low, "valid_gain_high": high,
                          "valid_lowest_100": lowest_rate(valid, p)},
                         {**tags, "why": f"random search, {n} settings, seed {seed}"}, folder)
        results.append((gain, low, high, run_id, params))

    gain, low, high, run_id, params = max(results, key=lambda r: r[0])
    clear = sum(r[1] > 0 for r in results)
    print(f"{n} settings tried, {clear} with a range above zero on validation")
    print(f"winner {run_id}: {params}")
    print(f"  gain over the old model on validation {gain:+.4f} [{low:+.4f}, {high:+.4f}]")

    looks = test_looks(load_runs(folder), data)
    print(f"test look number {looks + 1} on this data"
          + ("" if looks == 0 else ": the test rows are no longer fresh"))
    test = make_rows(orders, "test")
    p_old, p_new = predict(old, test), predict(train_model(train, **params), test)
    gain, low, high = gain_with_range(test, p_old, p_new)
    print(f"  gain over the old model on test       {gain:+.4f} [{low:+.4f}, {high:+.4f}]")
    log_run({"kind": "boosting", "seed": 0, **params},
            {"test_log_loss": log_loss(test["label"], p_new), "test_gain": gain,
             "test_gain_low": low, "test_gain_high": high,
             "test_lowest_100": lowest_rate(test, p_new)},
            {**tags, "stage": "test", "parent": run_id,
             "why": f"winner of {n} on validation"}, folder)


# ---------- the same run in MLflow ----------

def to_mlflow(run, uri="sqlite:///mlflow.db"):
    import mlflow
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("buy-again")
    with mlflow.start_run(run_name=run["id"]):
        mlflow.log_params(run["params"])
        mlflow.log_metrics(run["metrics"])
        mlflow.set_tags(run["tags"])


def show(runs, metric):
    """Runs that have the metric, best first. Lower is better."""
    for run in sorted((r for r in runs if metric in r["metrics"]),
                      key=lambda r: r["metrics"][metric]):
        print(f"{run['id']}  {run['metrics'][metric]:.4f}  {run['tags'].get('why', '')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["luck", "search", "show", "diff", "mlflow"])
    parser.add_argument("ids", nargs="*")
    parser.add_argument("--data", default="data/online_retail_II.xlsx")
    parser.add_argument("--toy", action="store_true", help="use an invented shop")
    parser.add_argument("--folder", default="runs")
    parser.add_argument("--metric", default="valid_log_loss")
    parser.add_argument("--n", type=int, default=20)
    args = parser.parse_args()

    if args.command == "luck":
        for n in (1, 2, 5, 20, 100):
            limit = math.sqrt(2 * math.log(n))
            print(f"best of {n:3}: {luck(n, 1.0):.2f} x noise on average, "
                  f"upper limit {limit:.2f} x noise")
    elif args.command == "search":
        if args.toy:
            print("INVENTED ORDERS: these numbers say nothing about any shop.")
            search(toy_orders(), "toy", args.n, folder=args.folder)
        else:
            orders = load_orders(args.data)
            search(orders, file_hash(args.data), args.n, folder=args.folder)
    elif args.command == "show":
        show(load_runs(args.folder), args.metric)
    else:
        runs = {run["id"]: run for run in load_runs(args.folder)}
        missing = [i for i in args.ids if i not in runs]
        if missing or len(args.ids) != (2 if args.command == "diff" else 1):
            parser.error(f"give the ids of saved runs, not found: {missing}")
        if args.command == "mlflow":
            to_mlflow(runs[args.ids[0]])
        else:
            for name, (a, b) in diff_runs(*(runs[i] for i in args.ids)).items():
                print(f"{name}: {a} | {b}")


if __name__ == "__main__":
    main()
