"""Lab for lesson 10.3. Not run on the real workbook yet, only on the invented shop (--toy).

    python code/repeat_lab.py --toy                      change one suspect at a time, invented shop
    python code/repeat_lab.py                            the same on the real data
    python code/repeat_lab.py save here.npz              train once and save the predictions
    python code/repeat_lab.py compare here.npz there.npz compare two saved runs, e.g. of two machines

Needs what shop_lab.py needs. threadpoolctl comes with scikit-learn.
"""

import argparse
import hashlib
import json
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from shop_lab import (_row_losses, load_orders, log_loss, make_rows, predict, toy_orders,
                      train_model)

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Config:
    """Every setting that can change the model. Frozen: nobody can edit it halfway."""
    kind: str = "boosting"
    seed: int = 0
    max_iter: int = 100
    learning_rate: float = 0.1
    max_leaf_nodes: int = 31
    early_stopping: bool = False

    def params(self):
        settings = asdict(self)
        del settings["kind"], settings["seed"]
        return settings


# ---------- the fingerprint ----------

def file_hash(path):
    """SHA-256 of the bytes of a file, read in pieces."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while piece := f.read(1 << 20):
            digest.update(piece)
    return digest.hexdigest()


def code_version(folder=HERE):
    """The Git commit. If tracked files changed or Python files are new, a hash of that too."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=folder, check=True, capture_output=True).stdout
    commit = git("rev-parse", "HEAD").decode().strip()
    changes = git("diff", "HEAD", "--binary", "--", ".")
    new_files = git("ls-files", "--others", "--exclude-standard", "--", "*.py").decode().split("\n")
    for name in sorted(filter(None, new_files)):
        changes += name.encode() + (Path(folder) / name).read_bytes()
    if not changes:
        return commit
    return f"{commit}+changed-{hashlib.sha256(changes).hexdigest()[:12]}"


def fingerprint(config, data_path, lock_path, code=None):
    """The four inputs of a run, and one hash over all of them."""
    parts = {"code": code or code_version(), "config": asdict(config),
             "data": file_hash(data_path), "lock": file_hash(lock_path)}
    text = json.dumps(parts, sort_keys=True, separators=(",", ":"))
    return {**parts, "fingerprint": hashlib.sha256(text.encode()).hexdigest()}


# ---------- comparing two runs ----------

def lowest(rows, p, n=100):
    """The rows on the list: the n lowest chances of each Monday."""
    ranked = rows.assign(p=p).sort_values(["as_of", "p", "customer"])
    return set(ranked.groupby("as_of").head(n).index)


def compare(rows, p, q, tolerance=1e-9):
    """How far apart two sets of predictions for the same rows are."""
    p, q = np.asarray(p), np.asarray(q)
    if len(p) != len(q) or len(p) != len(rows):
        raise ValueError("the runs do not score the same rows")
    gap = np.abs(p - q)
    list_p, list_q = lowest(rows, p), lowest(rows, q)
    return {"same_bits": bool(np.array_equal(p, q)),
            "largest_gap": float(gap.max()),
            "rows_beyond_tolerance": float((gap > tolerance).mean()),
            "score_change": log_loss(rows["label"], q) - log_loss(rows["label"], p),
            "score_change_per_row": float(np.abs(_row_losses(rows["label"], q)
                                                 - _row_losses(rows["label"], p)).mean()),
            "list_changed": 1 - len(list_p & list_q) / len(list_p)}


# ---------- one suspect at a time ----------

def fit_predict(train, valid, config):
    return predict(train_model(train, config.kind, config.seed, **config.params()), valid)


def suspects(orders):
    """Pairs of runs that differ in exactly one thing: name, first prediction, second one."""
    train, valid = make_rows(orders, "train"), make_rows(orders, "valid")
    base = Config()
    stops = replace(base, early_stopping=True)
    first = fit_predict(train, valid, base)

    yield valid, "nothing changed", first, fit_predict(train, valid, base)
    yield (valid, "another seed", first, fit_predict(train, valid, replace(base, seed=1)))
    yield (valid, "another seed, with random early stopping",
           fit_predict(train, valid, stops), fit_predict(train, valid, replace(stops, seed=1)))
    shuffled = train.sample(frac=1, random_state=1)
    yield valid, "training rows in another order", first, fit_predict(shuffled, valid, base)
    with threadpool_limits(limits=1):
        single = fit_predict(train, valid, base)
    yield valid, "one thread instead of all", first, single
    # The last week before the final training Monday is missing, as if a file had arrived late.
    late = orders["time"].between(pd.Timestamp("2011-03-21"), pd.Timestamp("2011-03-28"),
                                  inclusive="left")
    shorter = make_rows(orders[~late], "train")
    yield valid, "one week of orders missing in training", first, fit_predict(shorter, valid, base)
    yield (valid, "learning rate 0.11 instead of 0.10", first,
           fit_predict(train, valid, replace(base, learning_rate=0.11)))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="suspects",
                        choices=["suspects", "save", "compare"])
    parser.add_argument("files", nargs="*")
    parser.add_argument("--data", default="data/online_retail_II.xlsx")
    parser.add_argument("--toy", action="store_true", help="use an invented shop")
    args = parser.parse_args()
    if len(args.files) != {"suspects": 0, "save": 1, "compare": 2}[args.command]:
        parser.error(f"wrong number of files for {args.command}")

    if args.command == "compare":
        one, two = (np.load(name) for name in args.files)
        for column in ("customer", "as_of", "label"):
            if not np.array_equal(one[column], two[column]):
                raise SystemExit(f"the two runs differ in {column}: compare the data first")
        rows = pd.DataFrame({c: one[c] for c in ("customer", "as_of", "label")})
        print(json.dumps(compare(rows, one["p"], two["p"]), indent=2))
        return

    if args.toy:
        print("INVENTED ORDERS: these numbers say nothing about any shop.")
    orders = toy_orders() if args.toy else load_orders(args.data)
    if args.command == "save":
        train, valid = make_rows(orders, "train"), make_rows(orders, "valid")
        np.savez(args.files[0], p=fit_predict(train, valid, Config()),
                 **{c: valid[c].to_numpy() for c in ("customer", "as_of", "label")})
        return
    for rows, name, p, q in suspects(orders):
        result = compare(rows, p, q)
        print(f"\n{name}")
        for key, value in result.items():
            print(f"  {key:22} {value if isinstance(value, bool) else format(value, '.3g')}")


if __name__ == "__main__":
    main()
