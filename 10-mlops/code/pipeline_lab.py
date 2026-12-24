"""Lesson 10.11: a small pipeline runner that skips work whose inputs did not change.

The runner and `demo` were tried on toy text files. The four shop steps were tried on an invented shop only, never on
the real workbook, and the DVC file in the lesson was written from the docs and never executed.

Run from the course folder:
    python code/pipeline_lab.py demo                   toy files, a few seconds
    python code/pipeline_lab.py shop                   load, features, train, report on the shop data
    python code/pipeline_lab.py shop --max-iter 200    the same with another training setting
    python code/pipeline_lab.py shop --fresh           also rebuild in an empty folder and compare
    python code/pipeline_lab.py step NAME IN... OUT    one step alone, for DVC
"""
import argparse
import hashlib
import inspect
import json
import os
import shutil
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from pathlib import Path


# ---------- the runner ----------

@dataclass
class Step:
    """func(*input_paths, out_path, **params) writes exactly one file, at out_path."""
    name: str
    func: callable
    inputs: list                                  # file paths, or names of other steps
    params: dict = field(default_factory=dict)    # must fit in JSON: no dates, no objects


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cache_key(step, paths):
    """A name for the result, made from everything we were told the result depends on."""
    parts = {"code": inspect.getsource(step.func), "params": step.params,
             "inputs": [file_hash(p) for p in paths]}
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def run(steps, folder="cache"):
    """Run what must run, in a valid order. Returns {name: {"path": str, "cached": bool}}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    by_name = {s.name: s for s in steps}
    if len(by_name) < len(steps):
        raise ValueError("two steps have the same name")
    graph = {s.name: [i for i in s.inputs if i in by_name] for s in steps}
    result = {}
    for name in TopologicalSorter(graph).static_order():       # raises CycleError on a loop
        step = by_name[name]
        paths = [result[i]["path"] if i in by_name else str(i) for i in step.inputs]
        out = folder / f"{name}-{cache_key(step, paths)}"
        cached = out.exists()
        if not cached:
            part = folder / f"{out.name}.{os.getpid()}.part"
            step.func(*paths, str(part), **step.params)
            if not part.exists():
                raise RuntimeError(f"step {name} did not write the path it was given")
            os.replace(part, out)                 # the final name appears only when the file is whole
        result[name] = {"path": str(out), "cached": cached}
    return result


def differs_from_fresh(steps, result):
    """Names of steps whose file differs from a rebuild in an empty folder."""
    with tempfile.TemporaryDirectory() as empty:
        clean = run(steps, empty)
        return [n for n in result if file_hash(result[n]["path"]) != file_hash(clean[n]["path"])]


# ---------- the four shop steps ----------
# `code` is the path of shop_lab.py. The steps do not read it. It is an input so that its content is in the key.

def load(workbook, code, out):
    from shop_lab import load_orders
    with tempfile.TemporaryDirectory() as empty:      # away from the Parquet copy that load_orders keeps
        load_orders(shutil.copy(workbook, empty)).to_parquet(out)


def features(orders, code, out):
    import pandas as pd
    from shop_lab import make_rows
    orders = pd.read_parquet(orders)
    parts = [make_rows(orders, split).assign(split=split) for split in ("train", "valid")]
    pd.concat(parts, ignore_index=True).to_parquet(out)


def train(rows, code, out, kind, seed, **settings):
    import joblib
    import pandas as pd
    from shop_lab import train_model
    rows = pd.read_parquet(rows)
    joblib.dump(train_model(rows[rows["split"] == "train"], kind=kind, seed=seed, **settings), out)


def report(rows, model, code, out):
    import joblib
    import pandas as pd
    from shop_lab import baseline, log_loss, predict
    rows = pd.read_parquet(rows)
    old, new = rows[rows["split"] == "train"], rows[rows["split"] == "valid"]
    scores = {"model": log_loss(new["label"], predict(joblib.load(model), new)),
              "baseline": log_loss(new["label"], baseline(old, new)), "rows": len(new)}
    Path(out).write_text(json.dumps(scores, indent=2, sort_keys=True))


SHOP = {"load": load, "features": features, "train": train, "report": report}


def shop_steps(workbook="data/online_retail_II.xlsx", settings=None):
    code = str(Path(__file__).with_name("shop_lab.py"))
    settings = {"kind": "boosting", "seed": 0, "max_iter": 100} | (settings or {})
    return [Step("load", load, [workbook, code]),
            Step("features", features, ["load", code]),
            Step("train", train, ["features", code], settings),
            Step("report", report, ["features", "train", code])]


# ---------- the toy lab ----------

def toy_load(raw, out):
    lines = [line.strip() for line in Path(raw).read_text().splitlines()]
    Path(out).write_text("\n".join(sorted(line for line in lines if line)))


def toy_features(orders, out):
    total = Counter()
    for line in Path(orders).read_text().splitlines():
        customer, pounds = line.split(",")
        total[customer] += int(pounds)
    Path(out).write_text(json.dumps(total, sort_keys=True))


def toy_features_commented(orders, out):
    # the same work as toy_features, with this comment added
    total = Counter()
    for line in Path(orders).read_text().splitlines():
        customer, pounds = line.split(",")
        total[customer] += int(pounds)
    Path(out).write_text(json.dumps(total, sort_keys=True))


def toy_features_rate(orders, out, rate_file):
    """Wrong on purpose: it reads a file that the runner only knows by name."""
    rate = int(Path(rate_file).read_text())
    total = Counter()
    for line in Path(orders).read_text().splitlines():
        customer, pounds = line.split(",")
        total[customer] += int(pounds) * rate
    Path(out).write_text(json.dumps(total, sort_keys=True))


def toy_train(table, out, share):
    total = json.loads(Path(table).read_text())
    Path(out).write_text(json.dumps({"cut": share * sum(total.values()) / len(total)}))


def toy_report(table, model, out):
    cut = json.loads(Path(model).read_text())["cut"]
    low = [c for c, v in json.loads(Path(table).read_text()).items() if v < cut]
    Path(out).write_text("\n".join(low))


def demo():
    with tempfile.TemporaryDirectory() as home:
        raw, rate = Path(home, "orders.csv"), Path(home, "rate.txt")
        raw.write_text("ann,10\nbob,4\nann,7\ncat,30\n")
        rate.write_text("1")

        def show(change, func=toy_features, share=0.5, params=None):
            steps = [Step("report", toy_report, ["features", "train"]),      # listed first on purpose
                     Step("train", toy_train, ["features"], {"share": share}),
                     Step("features", func, ["load"], params or {}),
                     Step("load", toy_load, [str(raw)])]
            result = run(steps, Path(home, "cache"))
            ran = [n for n, r in result.items() if not r["cached"]]
            wrong = differs_from_fresh(steps, result)
            print(f"{change:<34} ran: {', '.join(ran) or 'nothing':<32} differs from fresh: {wrong or 'no'}")

        show("first run")
        show("no change")
        show("training setting", share=0.6)
        show("back to the old setting")
        show("comment in features", func=toy_features_commented)
        raw.write_text(raw.read_text() + "\n\n")
        show("blank lines in the raw file")
        raw.write_text(raw.read_text() + "bob,9\n")
        show("one new order")
        hidden = {"func": toy_features_rate, "params": {"rate_file": str(rate)}}
        show("a step with a hidden file", **hidden)
        rate.write_text("100")
        show("the hidden file changes", **hidden)


def shop(args):
    steps = shop_steps(args.workbook, {"max_iter": args.max_iter})
    start = time.perf_counter()
    result = run(steps, args.folder)
    for name, r in result.items():
        print(f"{name:<9} {'skipped' if r['cached'] else 'ran':<8} {r['path']}")
    print(f"{time.perf_counter() - start:.1f} seconds")
    print(Path(result["report"]["path"]).read_text())
    if args.fresh:
        print("differs from a fresh build:", differs_from_fresh(steps, result) or "nothing")


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("demo")
    p = commands.add_parser("shop")
    p.add_argument("--workbook", default="data/online_retail_II.xlsx")
    p.add_argument("--folder", default="cache")
    p.add_argument("--max-iter", type=int, default=100)
    p.add_argument("--fresh", action="store_true")
    p = commands.add_parser("step")
    p.add_argument("name", choices=SHOP)
    p.add_argument("paths", nargs="+")
    args = parser.parse_args()
    if args.command == "demo":
        demo()
    elif args.command == "shop":
        shop(args)
    else:
        params = json.loads(Path("params.json").read_text()).get(args.name, {})
        SHOP[args.name](*args.paths, **params)


if __name__ == "__main__":
    main()
