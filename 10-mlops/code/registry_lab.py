"""Lesson 10.17: a model registry in one folder. It has not been run on the real data yet.

Tried on toy files: versions, moves, undo, a damaged file and two writers at once.
The part behind --orders needs the Online Retail II file from lesson 10.1.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Registry:
    """versions/<n>/ holds a model file and record.json. history/<n>.json holds one move each.

    now: a function that returns the time as text. Replace it to replay old dates.
    """

    def __init__(self, folder="registry", now=utc_now):
        self.folder, self.now = Path(folder), now
        self.versions = self.folder / "versions"
        self.moves = self.folder / "history"
        self.versions.mkdir(parents=True, exist_ok=True)
        self.moves.mkdir(exist_ok=True)

    # ---------- versions: written once, never changed ----------

    def add(self, model_path, record):
        """Copy the model in, with its record. Returns the new version number."""
        model_path = Path(model_path)
        draft = Path(tempfile.mkdtemp(prefix="draft-", dir=self.folder))
        try:
            target = draft / ("model" + model_path.suffix)
            shutil.copyfile(model_path, target)
            full = {**record, "file": target.name, "sha256": sha256(target), "added": self.now()}
            while True:
                version = max(self._numbers(self.versions), default=0) + 1
                full["version"] = version
                (draft / "record.json").write_text(json.dumps(full, indent=2, default=str))
                try:
                    os.rename(draft, self.versions / str(version))   # all or nothing
                    return version
                except OSError:                    # somebody else took this number
                    if not (self.versions / str(version)).exists():
                        raise
        finally:
            shutil.rmtree(draft, ignore_errors=True)

    def record(self, version):
        file = self.versions / str(version) / "record.json"
        if not file.exists():
            raise KeyError(f"no version {version}")
        return json.loads(file.read_text())

    def path(self, version):
        """The model file, after checking that it is still the one that was added."""
        record = self.record(version)
        file = self.versions / str(version) / record["file"]
        if sha256(file) != record["sha256"]:
            raise ValueError(f"version {version}: the file does not match its record. Do not load it.")
        return str(file)

    # ---------- aliases: only the history is stored ----------

    def history(self):
        return [json.loads((self.moves / f"{n}.json").read_text())
                for n in sorted(self._numbers(self.moves))]

    def _stack(self, alias, until=None):
        """Replay the moves. The last item is the current version, the one below it is undo."""
        stack = []
        for move in self.history():
            if move["alias"] != alias or (until is not None and move["time"] > until):
                continue
            if move["action"] == "point":
                stack.append(move["version"])
            else:
                stack.pop()
        return stack

    def resolve(self, alias):
        return self.resolve_at(alias, None)

    def resolve_at(self, alias, when):
        """The version behind the alias at a moment, for example '2011-10-03T09:00:00'."""
        stack = self._stack(alias, when)
        if not stack:
            raise KeyError(f"alias {alias!r} points at nothing")
        return stack[-1]

    def point(self, alias, version, who, why):
        self.record(version)                       # fails if the version does not exist
        number = len(self._numbers(self.moves)) + 1
        stack = self._stack(alias)
        if stack and stack[-1] == version:
            return                                 # already there: write nothing
        self._write_move(number, "point", alias, version, who, why)

    def undo(self, alias, who, why):
        """Go back to the version before the current one. Returns it."""
        number = len(self._numbers(self.moves)) + 1
        stack = self._stack(alias)
        if len(stack) < 2:
            raise ValueError(f"alias {alias!r} has no earlier version")
        self._write_move(number, "undo", alias, stack[-2], who, why)
        return stack[-2]

    def _write_move(self, number, action, alias, version, who, why):
        if not who or not why:
            raise ValueError("a move needs a who and a why")
        move = {"number": number, "time": self.now(), "action": action, "alias": alias,
                "version": version, "who": who, "why": why}
        handle, draft = tempfile.mkstemp(prefix="draft-", dir=self.folder)
        with os.fdopen(handle, "w") as f:
            json.dump(move, f)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(draft, self.moves / f"{number}.json")   # fails if the number is taken
        except FileExistsError:
            raise RuntimeError("somebody moved an alias at the same moment. Look, then decide again.") from None
        finally:
            os.unlink(draft)

    @staticmethod
    def _numbers(folder):
        return [int(p.stem) for p in folder.iterdir() if p.stem.isdigit()]


# ---------- the record that travels with a model ----------

NEEDED = ("code", "data", "schema", "environment")


def make_record(rows, features, code, data, **extra):
    """rows: the training rows. code: a commit. data: a key from lesson 10.5."""
    schema = {}
    for name in features:
        column = rows[name].astype(float)
        schema[name] = {"dtype": str(rows[name].dtype), "missing": float(column.isna().mean()),
                        "p01": float(column.quantile(0.01)), "median": float(column.median()),
                        "p99": float(column.quantile(0.99))}
    packages = {name: importlib.metadata.version(name)
                for name in ("scikit-learn", "numpy", "pandas")}
    return {"code": code, "data": data, "schema": schema,
            "environment": {"python": platform.python_version(), **packages}, **extra}


def missing_fields(record):
    return [name for name in NEEDED if not record.get(name)]


def changed_environment(record):
    """Packages whose version here differs from the one the model was trained with."""
    problems = []
    for name, wanted in record["environment"].items():
        here = platform.python_version() if name == "python" else importlib.metadata.version(name)
        if here != wanted:
            problems.append(f"{name}: trained with {wanted}, here {here}")
    return problems


def load_model(registry, alias):
    """Returns (version, model). The version is read once, so list and model always agree."""
    import joblib
    version = registry.resolve(alias)
    path = registry.path(version)                  # checks the hash
    problems = changed_environment(registry.record(version))
    if problems:
        raise RuntimeError("; ".join(problems))
    return version, joblib.load(path)              # joblib is pickle: this runs code


# ---------- the lab ----------

def toy_part(folder):
    """Every date and name here is invented."""
    clock = iter(["2011-09-05T08:00:00", "2011-09-19T08:00:00", "2011-10-03T08:00:00",
                  "2011-10-05T11:30:00", "2011-10-24T08:00:00"])
    time = {"now": "2011-09-01T00:00:00"}
    reg = Registry(folder / "toy", now=lambda: time["now"])
    for n in range(1, 5):
        file = folder / f"toy{n}.bin"
        file.write_text(f"model {n}")
        reg.add(file, {"note": f"toy model {n}"})
    for action, version in [("point", 1), ("point", 2), ("point", 3), ("undo", None), ("point", 4)]:
        time["now"] = next(clock)
        if action == "point":
            reg.point("champion", version, "sam", "passed gate")
        else:
            reg.undo("champion", "kim", "list looks wrong")
    for move in reg.history():
        print(move)
    for day in ["2011-09-12", "2011-10-04", "2011-10-10", "2011-10-31"]:
        print(day, "-> version", reg.resolve_at("champion", day + "T09:00:00"))

    file = Path(reg.path(2))
    file.write_text(file.read_text() + "!")        # one extra byte
    try:
        reg.path(2)
    except ValueError as error:
        print("refused:", error)


def shop_part(folder, orders_path):
    import joblib
    import numpy as np
    from shop_lab import FEATURES, load_orders, make_rows, predict, train_model

    orders = load_orders(orders_path)
    train, valid = make_rows(orders, "train"), make_rows(orders, "valid")
    reg = Registry(folder / "shop")
    kept = {}
    for kind in ("logistic", "boosting"):
        model = train_model(train, kind=kind)
        joblib.dump(model, folder / "model.joblib")
        version = reg.add(folder / "model.joblib", make_record(
            train, FEATURES, code="put your commit here", data=sha256(orders_path), kind=kind))
        kept[version] = predict(model, valid)
        reg.point("champion", version, "you", f"lab: {kind}")
    for step in ("after two moves", "after one undo"):
        version, model = load_model(reg, "champion")
        same = np.array_equal(predict(model, valid), kept[version])
        print(f"{step}: champion is version {version}, same predictions as before saving: {same}")
        if step == "after two moves":
            reg.undo("champion", "you", "lab: practise the way back")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", help="path to online_retail_II.xlsx, for the second part")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        toy_part(Path(folder))
        if args.orders:
            shop_part(Path(folder), args.orders)


if __name__ == "__main__":
    main()
