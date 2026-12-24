"""Train a tracked model with one command, then rebuild it from its run id.

Not run on the real workbook yet: every command was tried on an invented shop only (shop_lab.toy_orders).

python rebuild.py train --why "first full run"      # stored data -> checks -> model -> tracked run
python rebuild.py train --why "test" --fault pence  # spoil the newest week: this must be refused
python rebuild.py rebuild RUN_ID                    # train again and compare every test prediction
python rebuild.py probe                             # does the fingerprint notice a change in each part?
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
sys.path.insert(0, str(CODE))

from data_checks_lab import check_orders
from data_store_lab import get, put
from shop_lab import baseline, break_orders, load_orders, log_loss, make_rows, predict, train_model
from tracker_lab import load_runs, log_run

RAW = CODE.parent / "data" / "online_retail_II.xlsx"
CONFIG, LOCK, WORK = HERE / "config.json", HERE / "uv.lock", HERE / "work"
END = pd.Timestamp("2011-08-01")            # the last snapshot in the test rows: no later line reaches a feature
BATCH = pd.Timedelta(weeks=4)               # the newest lines, which are checked
REFERENCE = pd.Timedelta(weeks=52)          # the lines before them, which say what is usual
TOLERANCE = 1e-9


# ---------- 1. The fingerprint ----------
def sha(data):
    return hashlib.sha256(data).hexdigest()


def own_code():
    """Every Python file of ours that this process has imported, so nobody has to keep a list."""
    files = {Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, "__file__", None)}
    return sorted(f for f in files if f.suffix == ".py" and f.is_relative_to(CODE) and ".venv" not in f.parts)


def parts(code_files, config, data_key, lock):
    """The four things that decide the model, one hash each."""
    code = {f.name: sha(f.read_bytes()) for f in code_files}
    return {"code": sha(json.dumps(code, sort_keys=True).encode()),
            "config": sha(json.dumps(config, sort_keys=True).encode()),
            "data": data_key,
            "lock": sha(Path(lock).read_bytes())}


def fingerprint(four):
    return sha(json.dumps(four, sort_keys=True).encode())


def commit(files):
    """The commit that holds these exact files. Refuse if any of them has changes that Git does not have."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()
    names = [str(f) for f in files]
    dirty = git("status", "--porcelain", "--untracked-files=all", "--", *names)
    if dirty:
        raise SystemExit(f"commit these files first, or nobody can find them again:\n{dirty}")
    return git("rev-parse", "HEAD")


# ---------- 2. From a data key to predictions ----------
def restore(key, store):
    """A fresh copy of the raw file in a folder named after its content."""
    target = WORK / key[:16] / RAW.name
    target.parent.mkdir(parents=True, exist_ok=True)
    get(key, str(target), store=str(store))
    for old in target.parent.glob("*.parquet"):     # load_orders keeps a copy here, maybe made by older code
        old.unlink()
    return target


def check_newest(orders):
    start, time = END - BATCH, orders["time"]
    problems = check_orders(orders[(time >= start) & (time < END)],
                            orders[(time >= start - REFERENCE) & (time < start)], until=END)
    if problems:
        raise SystemExit("refused, nothing was trained:\n- " + "\n- ".join(problems))


def build(orders, config):
    """The whole path from orders to a model. train and rebuild both come through here."""
    train = make_rows(orders, "train")
    model = train_model(train, **config)
    test = make_rows(orders, "test")
    guesses = test[["customer", "as_of"]].assign(p=predict(model, test))    # predictions only: no test score
    return model, train, guesses.reset_index(drop=True)


# ---------- 3. The two commands ----------
def train(why, fault, store, runs):
    config = json.loads(CONFIG.read_text())
    if not LOCK.exists():
        raise SystemExit("no uv.lock: run `uv lock` and commit the file")
    home = None if fault else commit([*own_code(), CONFIG, LOCK])
    key = put(str(RAW), store=str(store))
    orders = load_orders(str(restore(key, store)))
    if fault:
        orders = break_orders(orders, fault, END - pd.Timedelta(weeks=1))
    check_newest(orders)
    if fault:
        raise SystemExit(f"the checks MISSED the fault {fault}. Nothing was trained.")

    model, train_rows, guesses = build(orders, config)
    valid = make_rows(orders, "valid")
    folder = WORK / key[:16]
    guesses.to_parquet(folder / "guesses.parquet")
    joblib.dump(model, folder / "model.joblib")
    four = parts(own_code(), config, key, LOCK)
    run = log_run(
        params=config,
        metrics={"valid_log_loss": float(log_loss(valid["label"], predict(model, valid))),
                 "valid_baseline": float(log_loss(valid["label"], baseline(train_rows, valid)))},
        tags={"why": why, "commit": home, "fingerprint": fingerprint(four), **four,
              "guesses": put(str(folder / "guesses.parquet"), store=str(store)),
              "model": put(str(folder / "model.joblib"), store=str(store)),
              "machine": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"},
        folder=str(runs))
    print(f"run {run}\nfingerprint {fingerprint(four)}")


def compare(old, new):
    """Largest difference between two sets of predictions, or a reason why they cannot be compared."""
    names = ["customer", "as_of"]
    if not old[names].astype(str).equals(new[names].astype(str)):
        return None, f"the rows differ: {len(old)} before, {len(new)} now, or another order"
    return float(np.abs(old["p"].to_numpy() - new["p"].to_numpy()).max()), ""


def rebuild(run_id, store, runs):
    found = [r for r in load_runs(str(runs)) if r["id"] == run_id]
    if not found:
        raise SystemExit(f"no run {run_id} in {runs}")
    run, tags = found[0], found[0]["tags"]
    now = parts(own_code(), run["params"], tags["data"], LOCK)      # settings and data key come from the run
    wrong = [name for name in now if now[name] != tags[name]]
    if wrong:
        raise SystemExit(f"different from the run: {', '.join(wrong)}.\nGet the right files first: "
                         f"git worktree add FOLDER {tags['commit']}   (FOLDER: a new one, outside this repository)")
    machine = f"{platform.system()} {platform.machine()}, Python {platform.python_version()}"
    if machine != tags["machine"]:
        print(f"note: trained on {tags['machine']}, rebuilding on {machine}")
    orders = load_orders(str(restore(tags["data"], store)))
    check_newest(orders)
    _, _, guesses = build(orders, run["params"])
    kept = WORK / "kept.parquet"
    get(tags["guesses"], str(kept), store=str(store))
    gap, reason = compare(pd.read_parquet(kept), guesses)
    if gap is None:
        raise SystemExit(f"NOT THE SAME MODEL: {reason}")
    print(f"{len(guesses)} predictions, largest difference {gap:.3g}")
    if not gap <= TOLERANCE:
        raise SystemExit("NOT THE SAME MODEL")
    print("REBUILT")


# ---------- 4. Test the fingerprint itself ----------
def probe():
    """Change one part at a time, on toy files, and see whether the fingerprint moves."""
    with tempfile.TemporaryDirectory() as folder:
        code, data, lock = (Path(folder) / n for n in ("features.py", "orders.csv", "uv.lock"))

        def mark(code_text="x = 1\n", config=None, data_text="a,1\n", lock_text="numpy 2.0\n"):
            for path, text in ((code, code_text), (data, data_text), (lock, lock_text)):
                path.write_text(text)
            key = put(str(data), store=str(Path(folder) / "store"))
            return fingerprint(parts([code], config or {"kind": "boosting", "seed": 0}, key, lock))

        first = mark()
        cases = {"nothing": (mark(), False),
                 "order of the settings": (mark(config={"seed": 0, "kind": "boosting"}), False),
                 "code": (mark(code_text="x = 2\n"), True),
                 "a setting": (mark(config={"kind": "boosting", "seed": 1}), True),
                 "data": (mark(data_text="a,2\n"), True),
                 "lock file": (mark(lock_text="numpy 2.1\n"), True)}
    bad = [name for name, (value, should_move) in cases.items() if (value != first) != should_move]
    if bad:
        raise SystemExit(f"wrong answer after changing: {', '.join(bad)}")
    print(f"all {len(cases)} cases behave")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("--store", default=HERE / "store", help="the shared data store")
    cli.add_argument("--runs", default=HERE / "runs", help="the folder with the run files")
    commands = cli.add_subparsers(dest="command", required=True)
    one = commands.add_parser("train")
    one.add_argument("--why", required=True)
    one.add_argument("--fault", choices=["pence", "no_customer", "late_day"])
    two = commands.add_parser("rebuild")
    two.add_argument("run_id")
    commands.add_parser("probe")
    args = cli.parse_args()
    if args.command == "train":
        train(args.why, args.fault, args.store, args.runs)
    elif args.command == "rebuild":
        rebuild(args.run_id, args.store, args.runs)
    else:
        probe()
