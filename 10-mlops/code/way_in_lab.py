"""Not run on the real workbook. Tried on the invented shop on 24 December 2026. Ten tests that fit any model.

python code/way_in_lab.py hand                                      the sums of the lesson
python code/way_in_lab.py check code/final_project/task.py          ten tests for one model
python code/way_in_lab.py check code/call_list_task.py --record my_statement.json
python code/way_in_lab.py planted                                   ten broken copies: does each test find its own mistake?
python code/way_in_lab.py planted code/final_project/task.py        the same, with copies of another file

Without --data the orders are invented. With --data data/online_retail_II.xlsx they are real, and nothing from
4 July 2011 or later is used. The checked file is RUN, so point this only at code that you trust.
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import joblib
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))

from shop_lab import load_orders, toy_orders

NAMES = ("make_rows", "label", "train", "predict", "baseline", "gate", "invalid", "top", "HORIZON", "FIRST_MONDAY")
KEYS = ["customer", "as_of", "label"]   # columns of every table of rows. All others are inputs of the model
TODAY = pd.Timestamp("2011-07-04")      # the same development date as in the final project
GATE_WEEKS = 5
TOLERANCE = 1e-9                        # relative: two answers that should be the same
ALONE = 20                              # rows that are asked one at a time


# ---------- loading a task ----------

def make_task(source, path):
    """A module made from source text. joblib finds functions by module name, so the name is registered."""
    task = ModuleType(Path(path).stem)
    task.__file__, task.source = str(path), source
    sys.modules[task.__name__] = task
    exec(compile(source, str(path), "exec"), task.__dict__)
    missing = [name for name in NAMES if not hasattr(task, name)]
    if missing:
        raise SystemExit(f"{path} does not have these names: {', '.join(missing)}")
    return task


def load_task(path):
    """Runs the file. Use it only on code that you trust."""
    path = Path(path).resolve()
    return make_task(path.read_text(), path)


# ---------- what all tests share ----------

def calendar(task, today=TODAY):
    """Five closed Mondays for the gate. Every training label closes before the first of them (lesson 10.36)."""
    def last_closed(moment):
        day = moment - task.HORIZON
        return (day - pd.Timedelta(days=day.dayofweek)).normalize()
    gate_days = pd.date_range(end=last_closed(today), periods=GATE_WEEKS, freq="7D")
    return pd.date_range(task.FIRST_MONDAY, last_closed(gate_days[0]), freq="7D"), gate_days


def prepare(task, orders, record=None):
    orders = orders[orders["time"] < TODAY]
    train_days, gate_days = calendar(task)
    train_rows, rows = task.make_rows(orders, train_days), task.make_rows(orders, gate_days)
    model = task.train(train_rows)
    week = rows[rows["as_of"] == gate_days[-1]].reset_index(drop=True)
    return SimpleNamespace(task=task, orders=orders, record=record, train_rows=train_rows, rows=rows, model=model,
                           monday=gate_days[-1], week=week, answers=np.asarray(task.predict(model, week), dtype=float))


def differ(a, b):
    """How many answers are not the same."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return max(a.size, b.size)
    return int((~np.isclose(a, b, rtol=TOLERANCE, atol=1e-12, equal_nan=True)).sum())


# ---------- the ten tests: each returns (passed, one sentence) ----------

def later_orders_change_nothing(c):
    """All lines from the Monday on are removed, except the very last one, which shows that the label is closed."""
    late = c.orders["time"] >= c.monday
    cut = c.orders[~late | (np.arange(len(c.orders)) == len(c.orders) - 1)]
    after = c.task.make_rows(cut, [c.monday])
    if list(after["customer"]) != list(c.week["customer"]):
        return False, "other customers appear when later orders are removed"
    moved = [name for name in c.week.columns.drop(KEYS) if differ(c.week[name], after[name])]
    return not moved, f"these inputs look ahead: {', '.join(moved)}" if moved else "no input looks ahead"


def two_trainings_agree(c):
    n = differ(c.answers, c.task.predict(c.task.train(c.train_rows), c.week))
    return n == 0, f"{n} of {len(c.week)} answers differ after a second training"


def row_order_does_not_matter(c):
    order = np.random.default_rng(0).permutation(len(c.week))
    n = differ(c.answers[order], c.task.predict(c.model, c.week.iloc[order]))
    return n == 0, f"{n} of {len(c.week)} customers get another answer when the rows are shuffled"


def one_row_alone(c):
    alone = np.concatenate([np.asarray(c.task.predict(c.model, c.week.iloc[[i]])) for i in range(min(ALONE, len(c.week)))])
    n = differ(c.answers[:len(alone)], alone)
    return n == 0, f"{n} of {len(alone)} customers get another answer when they are asked about alone"


def missing_column_is_refused(c):
    """An error is good. The same answers are fine too: then the model does not use the column."""
    silent = []
    for name in c.week.columns.drop(KEYS):
        try:
            other = c.task.predict(c.model, c.week.drop(columns=name))
        except Exception:                       # any refusal will do
            continue
        if differ(c.answers, other):
            silent.append(name)
    return not silent, f"answers without a word when these are missing: {', '.join(silent)}" if silent else "refused"


def answers_can_be_used(c):
    if not np.all(c.task.invalid(np.array([np.nan, np.inf]))):
        return False, "`invalid` accepts a missing or infinite answer"
    if c.answers.shape != (len(c.week),):
        return False, f"{c.answers.shape} answers for {len(c.week)} rows"
    n = int(np.sum(c.task.invalid(c.answers)))
    return n == 0, f"{n} of {len(c.week)} answers cannot be used"


def shuffled_labels_fail(c):
    """Against the baseline, where the margin is zero, and against the honest model, where a wide margin shows."""
    labels = np.random.default_rng(0).permutation(c.train_rows["label"].to_numpy())
    empty = c.task.predict(c.task.train(c.train_rows.assign(label=labels)), c.rows)
    rivals = {"the baseline": (c.task.baseline(c.train_rows, c.rows), True),
              "the honest model": (c.task.predict(c.model, c.rows), False)}
    let_in = [name for name, (old, first) in rivals.items() if c.task.gate(c.rows, empty, old, first=first)["passed"]]
    return not let_in, f"a model that learned nothing passes against {' and '.join(let_in)}" if let_in else "refused both times"


def baseline_is_a_real_rival(c):
    """The baseline goes through the gate as a candidate. Its opponent is one average for everybody."""
    base = np.asarray(c.task.baseline(c.train_rows, c.rows), dtype=float)
    average = np.full(len(c.rows), c.train_rows["label"].mean())
    result = c.task.gate(c.rows, base, average, first=False)
    return result["passed"], "; ".join(result["reasons"]) or "not worse than one average for everybody"


def loads_in_a_fresh_process(c):
    """Saves the model, starts a new Python, and compares the answers."""
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "case.joblib"
        try:
            joblib.dump(c.model, Path(folder) / "model.joblib")
        except Exception as error:              # pickle raises several kinds
            return False, f"cannot be saved: {type(error).__name__}"
        joblib.dump({"source": c.task.source, "path": c.task.__file__, "week": c.week}, file)
        start = f"import sys; sys.path.insert(0, {str(CODE)!r}); import way_in_lab; way_in_lab.answer_elsewhere(sys.argv[1])"
        done = subprocess.run([sys.executable, "-c", start, folder], capture_output=True, text=True, check=False)
        if done.returncode:
            return False, "a new process stops: " + (done.stderr.strip().splitlines() or ["no message"])[-1][:120]
        n = differ(c.answers, np.load(Path(folder) / "answers.npy"))
    return n == 0, f"{n} of {len(c.week)} answers differ in a new process"


def answer_elsewhere(folder):
    """Runs in the new process."""
    case = joblib.load(Path(folder) / "case.joblib")
    task = make_task(case["source"], case["path"])
    model = joblib.load(Path(folder) / "model.joblib")
    np.save(Path(folder) / "answers.npy", np.asarray(task.predict(model, case["week"]), dtype=float))


def record_names_somebody(c):
    if c.record is None:
        return None, "not given, use --record"
    statement = c.record.get("statement", c.record)     # a whole record, or only the part written by people
    empty = [name for name in ("owner", "purpose") if not str(statement.get(name) or "").strip()]
    return not empty, f"nobody wrote down: {', '.join(empty)}" if empty else "owner and purpose are there"


TESTS = {
    "orders after the Monday change nothing": later_orders_change_nothing,
    "two trainings agree": two_trainings_agree,
    "row order does not matter": row_order_does_not_matter,
    "one row alone, same answer": one_row_alone,
    "a missing column is refused": missing_column_is_refused,
    "all answers can be used": answers_can_be_used,
    "shuffled labels fail the gate": shuffled_labels_fail,
    "the baseline is a real rival": baseline_is_a_real_rival,
    "loads in a fresh process": loads_in_a_fresh_process,
    "the record has an owner and a purpose": record_names_somebody,
}


def check(task, orders, record=None):
    """[(name, passed, sentence)]. passed is None if the test could not be tried."""
    sys.modules[task.__name__] = task
    case, results = prepare(task, orders, record), []
    for name, test in TESTS.items():
        try:
            passed, sentence = test(case)
        except Exception as error:              # a crash is an answer too
            passed, sentence = False, f"stopped with {type(error).__name__}: {error}"
        results.append((name, None if passed is None else bool(passed), sentence))
    return results


# ---------- planted mistakes: a few lines at the end of a good file ----------

PLANTS = {
    "orders after the Monday change nothing": """
_make_rows = make_rows
def make_rows(orders, mondays):                 # the last order in the WHOLE file
    rows = _make_rows(orders, mondays)
    last = orders.dropna(subset=["customer"]).astype({"customer": "int64"}).groupby("customer")["time"].max()
    return rows.assign(days_since_order=(rows["as_of"] - rows["customer"].map(last)).dt.days)
""",
    "two trainings agree": """
_train = train
def train(rows, **settings):                    # a sample without a seed
    return _train(rows.sample(frac=0.8, random_state=np.random.default_rng()), **settings)
""",
    "row order does not matter": """
_predict = predict
def predict(model, rows):                       # sorts for itself, and does not say so
    return _predict(model, rows.sort_values("customer"))
""",
    "one row alone, same answer": """
_train, _predict = train, predict
def _relative(rows):                            # spend compared with the others in the same table
    return rows.assign(spend_90d=rows["spend_90d"] / rows["spend_90d"].mean())
def train(rows, **settings):
    return _train(_relative(rows), **settings)
def predict(model, rows):
    return _predict(model, _relative(rows))
""",
    "a missing column is refused": """
_predict = predict
def predict(model, rows):                       # "so that it never crashes"
    return _predict(model, rows.reindex(columns=shop_columns).fillna(0))
from shop_lab import FEATURES as shop_columns
""",
    "all answers can be used": """
_predict = predict
def predict(model, rows):                       # per recent order, and many customers have none
    with np.errstate(divide="ignore"):
        return _predict(model, rows) / rows["orders_30d"].to_numpy()
""",
    "shuffled labels fail the gate": """
_gate = gate
def gate(*args, **settings):                    # "only until the release is out"
    return {**_gate(*args, **settings), "passed": True}
""",
    "the baseline is a real rival": """
def baseline(train_rows, rows):                 # easy to beat
    return np.zeros(len(rows))
""",
    "loads in a fresh process": """
_train = train
def train(rows, **settings):                    # what a notebook cell does: the function lives in __main__
    from sklearn.preprocessing import FunctionTransformer
    main = sys.modules["__main__"]
    if not hasattr(main, "tidy"):
        exec("def tidy(x):\\n    return x", vars(main))
    model = _train(rows, **settings)
    model.steps.insert(0, ("tidy", FunctionTransformer(main.tidy)))
    return model
""",
    "the record has an owner and a purpose": "",  # the file is fine, the owner is empty
}
RECORD = {"owner": "Sam, account team lead", "purpose": "example"}


def planted(path=CODE / "call_list_task.py"):
    """One broken copy for each test, made in memory: (name of the test, task, record)."""
    path = Path(path).resolve()
    for name, lines in PLANTS.items():
        record = {**RECORD, "owner": ""} if not lines else RECORD
        yield name, make_task(path.read_text() + lines, path), record


# ---------- how long until we know ----------

def days_to_judged(asked, first_list, horizon_days):
    """Days from the wish to the first Monday on which the first list can be judged."""
    closed = pd.Timestamp(first_list) + pd.Timedelta(days=horizon_days)
    monday = closed + pd.Timedelta(days=(7 - closed.dayofweek) % 7)
    return (monday - pd.Timestamp(asked)).days


def hand():
    """The sums of the lesson."""
    assert pd.Timestamp("2011-03-01") + pd.Timedelta(days=15 + 12) == pd.Timestamp("2011-03-28")
    assert days_to_judged("2011-03-01", "2011-03-28", 30) == 62
    assert days_to_judged("2011-06-01", "2011-06-06", 30) == 40
    assert days_to_judged("2011-03-01", "2011-03-07", 30) == 41
    right = {7: 0.31, 9: 0.47}
    by_position = dict(zip([9, 7], right.values()))         # the rows came as 9, 7. The answers are for 7, 9
    assert by_position == {9: 0.31, 7: 0.47}
    assert sum(by_position.values()) == sum(right.values())


# ---------- commands ----------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["check", "planted", "hand"])
    parser.add_argument("file", nargs="?", help="a file with the ten names")
    parser.add_argument("--record", help="a record or statement as JSON")
    parser.add_argument("--data", help="the workbook. Without it the orders are invented")
    a = parser.parse_args()
    hand()
    if a.command == "hand":
        print("the sums of the lesson are right")
        return
    if a.command == "check" and not a.file:
        parser.error("check needs a file")
    orders = load_orders(a.data) if a.data else toy_orders()
    print("real orders" if a.data else "INVENTED ORDERS: a test of the code, not of the model")
    if a.command == "check":
        record = json.loads(Path(a.record).read_text()) if a.record else None
        results = check(load_task(a.file), orders, record)
        for name, passed, sentence in results:
            print(f"{ {True: 'ok', False: 'FAILED', None: '-'}[passed]:7}{name}: {sentence}")
        sys.exit(any(passed is False for _, passed, _ in results))
    weak = 0
    for made_for, task, record in planted(a.file or CODE / "call_list_task.py"):
        failed = {name: sentence for name, passed, sentence in check(task, orders, record) if passed is False}
        weak += made_for not in failed
        print(f"\nmistake planted for: {made_for}\n  " + (f"caught: {failed.pop(made_for)}" if made_for in failed
                                                       else "NOT CAUGHT: this test is weak"))
        for name, sentence in failed.items():
            print(f"  also failed: {name}: {sentence}")
    sys.exit(weak > 0)


if __name__ == "__main__":
    main()
