"""The steps of Project 3 (lesson 4.31). Set your choices in choices.py first.

Tried on 24 December 2026, only to check that every step works. The lesson states no results.

uv pip install numpy pandas scipy scikit-learn statsmodels
python code/project_bookings/project.py audit                      # step 1: look at the file
python code/project_bookings/project.py rows                       # step 2: from bookings to rows
python code/project_bookings/project.py rules                      # step 3: two simple rules
python code/project_bookings/project.py model                      # step 4: two models against the rules
python code/project_bookings/project.py errors --model NAME        # step 5: worst rows, slices, your repair
python code/project_bookings/project.py locked --model NAME        # step 6: ONCE. NAME is logistic or boosting
python code/project_bookings/project.py calls                      # step 7: read the test of the calls
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import choices as c
from ab_analysis_lab import diff_in_rates
from ab_traps_lab import srm_pvalue
from calibration_lab import fit_platt
from cross_validation_lab import paired_range
from errors_lab import beside, row_loss, slice_report, worst
from features_lab import make_preprocessor
from hotel import KNOWN, label, load, open_places, rows_at

DATA, RESULTS = HERE.parents[1] / "data" / "hotels.csv", HERE / "results"
TRAIN_END, CHOOSE_START, CHOOSE_END, LOCKED_START = map(
    pd.Timestamp, ["2016-10-31", "2016-11-01", "2017-02-28", "2017-03-01"])
MIN_ROWS, MIN_LEVEL = 50, 100   # smallest group of the rule; smallest category with a column of its own
MODELS = ("logistic", "boosting")
MEASURES = ("fell_through", "empty_night", "cancelled")


# ---------- shared ----------
def read_file():
    if not DATA.exists():
        raise SystemExit("data/hotels.csv is missing. The lesson gives the download command.")
    return load(DATA)


def make_rows(table):
    if c.DAYS_BEFORE is None:
        raise SystemExit("First decide how many days before arrival the list is made: DAYS_BEFORE in choices.py.")
    rows, funnel = rows_at(table, c.DAYS_BEFORE)
    return rows.assign(y=label(rows)), funnel


def parts(rows):
    """train, choose, locked. The gap is DAYS_BEFORE days: how the last training bookings ended must be known."""
    gap, day = pd.Timedelta(days=c.DAYS_BEFORE), rows["arrival"]
    if c.SPLIT == "random":
        day = pd.Series(np.random.default_rng(0).permutation(day.to_numpy()), index=rows.index)
    elif c.SPLIT != "time":
        raise SystemExit("SPLIT must be random or time")
    return {"train": rows[day <= TRAIN_END], "choose": rows[day.between(CHOOSE_START + gap, CHOOSE_END)],
            "locked": rows[day >= LOCKED_START + gap]}


def week_of(rows):
    return rows["arrival"].dt.to_period("W").astype(str).to_numpy()


def on_the_list(p, weeks):
    """The CALL_SHARE highest of each arrival week. Rows tied for the last places share them, as in Project 1."""
    p, call = np.asarray(p, float), np.zeros(len(p))
    for week in np.unique(weeks):
        rows = np.flatnonzero(weeks == week)
        room = max(1, round(c.CALL_SHARE * len(rows)))
        border = np.sort(p[rows])[::-1][room - 1]
        above, tied = p[rows] > border, p[rows] == border
        call[rows] = above + tied * (room - above.sum()) / tied.sum()
    return call


def reached(y, p, weeks):
    """For each booking that fell through: was it on the list? The mean is the main number."""
    return on_the_list(p, weeks)[y == 1]


def text(values, digits=3):
    return "{:+.{d}f} ({:+.{d}f} to {:+.{d}f})".format(*values, d=digits)


# ---------- step 1 ----------
def audit(_):
    table = read_file()
    print(f"{len(table)} bookings, arrivals from {table['arrival'].min():%d %B %Y} to {table['arrival'].max():%d %B %Y}")
    print(f"is_canceled = 1: {table['is_canceled'].mean():.1%}")
    print("reservation_status:", table["reservation_status"].value_counts().to_dict())
    copies = table.drop(columns=["arrival", "made", "ended"]).value_counts(dropna=False)
    print(f"Rows that repeat an earlier row exactly: {int((copies - 1).sum())}. Largest set of equal rows: {copies.max()}")

    seen = table[table["arrival"] <= CHOOSE_END]                 # the locked months stay closed
    y = seen["is_canceled"]
    print(f"\nEach column alone against is_canceled, arrivals up to {CHOOSE_END:%d %B %Y}. "
          "AUC: 0.5 is nothing, 1 knows the answer")
    lines = []
    for column, when in KNOWN.items():
        if column == "is_canceled":
            continue
        values = seen[column]
        if column == "reservation_status_date":
            values = (seen["ended"] - seen["arrival"]).dt.days
        if not pd.api.types.is_numeric_dtype(values):
            values = y.groupby(values).transform("mean")         # each value scored by its own share, answers included
        auc = roc_auc_score(y, values.fillna(-1))
        lines.append((column, when, max(auc, 1 - auc)))
    print(pd.DataFrame(lines, columns=["column", "known", "auc"]).sort_values("auc", ascending=False)
          .to_string(index=False, float_format="{:.3f}".format))
    print("Columns with many values, such as agent, look better here than they are.")
    print("\nOpen places in KNOWN (hotel.py):", ", ".join(open_places()) or "none")


# ---------- step 2 ----------
def show_rows(_):
    rows, funnel = make_rows(read_file())
    print(f"The list is made in the evening, {c.DAYS_BEFORE} days before arrival")
    for name, count in funnel.items():
        print(f"{count:8d} {name}")
    assert sum(list(funnel.values())[:-1]) == funnel["rows"]
    seen = rows[rows["arrival"] <= CHOOSE_END]
    print(f"\nShare of yes, arrivals up to {CHOOSE_END:%d %B %Y}. The later months stay closed.")
    for kind in ("is_canceled", "no_show", "fell_through"):
        print(f"  {kind:13s} {label(seen, kind).mean():.1%}" + ("   <- your LABEL" if kind == c.LABEL else ""))
    for title, names in {"hotel": seen["hotel"], "month": seen["arrival"].dt.to_period("M")}.items():
        print(f"\nBy {title}\n" + seen.groupby(names.rename(title))["y"].agg(rows="size", yes="sum", share="mean")
              .to_string(float_format="{:.3f}".format))
    print("\nParts:", {name: len(part) for name, part in parts(rows).items()})


# ---------- step 3 ----------
def groups(rows):
    lead = pd.cut(rows["lead_time"], [-1, 14, 30, 90, 180, 9999], labels=["0-14", "15-30", "31-90", "91-180", "181+"])
    return rows["hotel"] + ", " + rows["market_segment"] + ", " + lead.astype(str)


def fit_rules(train):
    """Two functions from rows to probabilities."""
    base = train["y"].mean()
    shares = train.groupby(groups(train))["y"].agg(["size", "mean"])
    shares = shares.loc[shares["size"] >= MIN_ROWS, "mean"]
    return {"base rate": lambda rows: np.full(len(rows), base),
            "group rate": lambda rows: groups(rows).map(shares).fillna(base).to_numpy(float)}


def score(scorers, rows, against=None):
    y, weeks = rows["y"].to_numpy(), week_of(rows)
    p = {name: scorer(rows) for name, scorer in scorers.items()}
    print(f"{len(rows)} rows in {len(np.unique(weeks))} arrival weeks, {y.sum()} yes ({y.mean():.1%})")
    for name in p:
        line = (f"  {name:26s} on the list {reached(y, p[name], weeks).mean():.1%} of the yes, "
                f"log loss {row_loss(y, p[name]).mean():.4f}, expected {p[name].sum():.0f}")
        if against and name != against:
            # paired_range gives new minus old. Here more is better, so above zero is good
            change = paired_range(reached(y, p[against], weeks), reached(y, p[name], weeks), groups=weeks[y == 1])
            line += f"\n{'':28s} minus {against}, share of the yes on the list: {text(change)}"
        print(line)
    return p


def rules(_):
    part = parts(make_rows(read_file())[0])
    train = part["train"]
    counts = train.groupby(groups(train))["y"].agg(rows="size", share="mean")
    print("Groups on the training part, highest share first\n"
          + counts[counts["rows"] >= MIN_ROWS].sort_values("share", ascending=False).to_string(float_format="{:.3f}".format))
    print(f"{(counts['rows'] < MIN_ROWS).sum()} groups are too small and get the base rate.\n\nOn the choosing weeks")
    score(fit_rules(train), part["choose"], against="base rate")


# ---------- step 4 ----------
def features(rows, repair):
    """The columns that a model may see: all of the file except the answer and your DROP, changed by my_columns."""
    unknown = set(c.DROP) - set(KNOWN)
    if unknown:
        raise SystemExit(f"DROP names columns that do not exist: {sorted(unknown)}")
    table = rows.drop(columns="y")
    if repair:
        table = c.my_columns(table.copy())
        if not table.index.equals(rows.index):
            raise SystemExit("my_columns must return the same rows in the same order")
    added = [column for column in table if column not in rows]
    X = table[[column for column in KNOWN if column not in {"is_canceled", *c.DROP}] + added].copy()
    if "reservation_status_date" in X:
        X["reservation_status_date"] = (rows["ended"] - rows["arrival"]).dt.days
    return X


def fit_model(train, name, repair=False):
    """Fit on the training part. Returns a function from rows to probabilities."""
    if open_places():
        raise SystemExit("KNOWN in hotel.py still has open places: " + ", ".join(open_places()))
    X = features(train, repair)
    numeric = [column for column in X if pd.api.types.is_numeric_dtype(X[column])]
    names = [column for column in X if column not in numeric]
    counts = {column: X[column].astype(str).value_counts() for column in names}
    common = {column: n.index[n >= MIN_LEVEL] for column, n in counts.items()}

    def prepare(rows):
        X = features(rows, repair)
        for column in names:                                     # rare names share one value, counted on training rows
            as_text = X[column].astype(str)
            X[column] = as_text.where(as_text.isin(common[column]), "rare")
        return X

    learner = (LogisticRegression(max_iter=2000) if name == "logistic" else
               HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50,
                                              early_stopping=False, random_state=0))
    pipe = make_pipeline(make_preprocessor(numeric, names), learner).fit(prepare(train), train["y"])
    return lambda rows: pipe.predict_proba(prepare(rows))[:, 1]


def model(_):
    part = parts(make_rows(read_file())[0])
    scorers = fit_rules(part["train"]) | {name: fit_model(part["train"], name) for name in MODELS}
    print("Dropped:", ", ".join(c.DROP) or "nothing", "| split:", c.SPLIT)
    score(scorers, part["choose"], against="group rate")


# ---------- step 5 ----------
def slices(rows):
    """Written down before the first look."""
    return {"hotel and segment": rows["hotel"] + ", " + rows["market_segment"],
            "days between booking and arrival": pd.cut(rows["lead_time"], [-1, 14, 30, 90, 180, 9999]).astype(str),
            "deposit": rows["deposit_type"], "type of customer": rows["customer_type"],
            "month": rows["arrival"].dt.to_period("M").astype(str),
            "earlier cancellations": np.where(rows["previous_cancellations"] > 0, "some", "none")}


def errors(name):
    part = parts(make_rows(read_file())[0])
    rows = part["choose"]
    first, last = fit_model(part["train"], name)(rows), fit_model(part["train"], name, repair=True)(rows)
    y, weeks = rows["y"].to_numpy(), week_of(rows)
    shown = ["arrival", "hotel", "market_segment", "deposit_type", "customer_type", "lead_time", "adults", "agent",
             "previous_cancellations", "reservation_status", "days_to_end", "p", "loss"]
    table = rows.assign(days_to_end=(rows["ended"] - rows["arrival"]).dt.days)
    print(f"{name} without my_columns, choosing weeks\n\nThe 50 worst rows\n"
          + worst(table, y, first)[shown].to_string(index=False, float_format="{:.3f}".format))
    print("\n50 random rows\n" + beside(table.assign(p=first, loss=row_loss(y, first)))[shown]
          .to_string(index=False, float_format="{:.3f}".format))
    for title, names in slices(rows).items():
        print(f"\nSlices by {title}\n" + slice_report(y, first, names, MIN_ROWS).round(3).to_string())
    if np.array_equal(first, last):
        print("\nmy_columns in choices.py changes nothing yet.")
        return
    print("\nWith my_columns minus without")
    print("  log loss, below zero is better:", text(paired_range(row_loss(y, first), row_loss(y, last), groups=weeks), 4))
    print("  share of the yes on the list, above zero is better:", text(paired_range(
        reached(y, first, weeks), reached(y, last, weeks), groups=weeks[y == 1])))


# ---------- step 6 ----------
def lock(step, facts):
    """Save a result that may be made only once."""
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / f"locked_{step}.json", "x") as f:
        json.dump(facts, f, indent=1)


def locked(name):
    if (RESULTS / "locked_model.json").exists():
        raise SystemExit("The locked months were opened before. See results/locked_model.json.")
    part = parts(make_rows(read_file())[0])
    first, last = fit_model(part["train"], name), fit_model(part["train"], name, repair=True)
    choose, rows = part["choose"], part["locked"]
    repaired = fit_platt(last(choose), choose["y"].to_numpy())   # lesson 4.12: learned on the choosing weeks only
    print("Locked months")
    p = score({"group rate": fit_rules(part["train"])["group rate"], f"{name}, first": first, f"{name}, last": last},
              rows, against="group rate")
    raw = p[f"{name}, last"]
    table = pd.DataFrame({"month": rows["arrival"].dt.to_period("M").astype(str), "rows": 1, "expected": raw,
                          "after repair": repaired(raw), "real": rows["y"]}).groupby("month").sum().round(0).astype(int)
    print(f"\nExpected and real, {name}, last version\n" + table.to_string())
    print("\nWho would be called, by probability alone?")
    decisions = []
    for saved in (1 / 3, 1 / 4):
        cut = c.CALL_COST / (c.EMPTY_COST * saved)
        for title, values in {"as they are": raw, "after repair": repaired(raw)}.items():
            on = values > cut
            share = rows["y"].to_numpy()[on].mean() if on.any() else float("nan")
            decisions.append({"a call saves": f"1 in {1 / saved:.0f}", "cut": cut, "probabilities": title,
                              "calls": int(on.sum()), "their real share": share})
    print(pd.DataFrame(decisions).to_string(index=False, float_format="{:.4f}".format))
    lock("model", {"model": name, "days_before": c.DAYS_BEFORE, "label": c.LABEL, "split": c.SPLIT, "drop": c.DROP,
                   "on the list": {n: float(reached(rows["y"].to_numpy(), v, week_of(rows)).mean()) for n, v in p.items()},
                   "months": table.to_dict("index"), "decisions": decisions})


# ---------- step 7 ----------
def calls(_):
    from desk_test import make_test
    if c.MAIN_MEASURE not in MEASURES:
        raise SystemExit(f"First set MAIN_MEASURE in choices.py to one of {', '.join(MEASURES)}, and write down why.")
    path = RESULTS / "locked_measure.json"
    if not path.exists():
        lock("measure", {"main measure": c.MAIN_MEASURE})
    chosen = json.loads(path.read_text())["main measure"]
    if chosen != c.MAIN_MEASURE:
        print(f"You chose {chosen} before you saw the test. It stays your main measure. Say in the report why you doubt it.\n")
    table = make_test()
    a, b = table[table["called"] == 0], table[table["called"] == 1]

    def change(measure, a=a, b=b):
        return diff_in_rates(a[measure].sum(), len(a), b[measure].sum(), len(b))

    print(f"Not called {len(a)}, called {len(b)}. p-value of a 50/50 split: {srm_pvalue([len(a), len(b)], [0.5, 0.5]):.2g}")
    print("Called minus not called, with 95% range")
    for measure in [chosen] + [m for m in MEASURES if m != chosen]:
        print(f"  {measure:13s} {a[measure].mean():.3f} and {b[measure].mean():.3f}, change {text(change(measure))}"
              + ("   <- your main measure" if measure == chosen else ""))
    print(f"\n{chosen} in 12 slices")
    before = {key: rows for key, rows in a.groupby(["hotel", "segment"])}
    for key, rows in b.groupby(["hotel", "segment"]):
        print(f"  {', '.join(key):24s} {len(before[key]) + len(rows):5d} bookings, change "
              + text(change(chosen, before[key], rows)))


if __name__ == "__main__":
    steps = {"audit": audit, "rows": show_rows, "rules": rules, "model": model, "errors": errors, "locked": locked,
             "calls": calls}
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=list(steps))
    parser.add_argument("--model", choices=MODELS, help="for the steps errors and locked")
    args = parser.parse_args()
    if (args.step in ("errors", "locked")) != bool(args.model):
        parser.error("--model belongs to the steps errors and locked, and they need it")
    steps[args.step](args.model)
