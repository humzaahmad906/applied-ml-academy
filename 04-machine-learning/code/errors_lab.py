"""Lesson 4.15. Where does the restaurant model fail? Worst rows, slices, and three repairs.

python code/errors_lab.py check                    # the hand sums of the lesson
python code/errors_lab.py                          # version 0: worst rows, random rows, slices
python code/errors_lab.py repair                   # three repairs, one after the other
python code/errors_lab.py locked                   # last version against version 0, once
python code/errors_lab.py repair --model boosting  # the same with another model (exercise 5)

All five commands were run on the invented bookings of lesson 4.14 on 24 December 2026.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from bookings_data import make_bookings
from bookings_lab import funnel, training_table
from cross_validation_lab import paired_range
from features_lab import make_preprocessor

NUMERIC = ["days_ahead", "party", "past", "share_empty"]
CATEGORICAL = ["restaurant", "source", "weekday"]
PARTS = {"train": ("2024-09-01", "2025-08-31"), "development": ("2025-09-01", "2025-11-30"),
         "locked": ("2025-12-01", "2026-02-28")}


# ---------- 1. Reading mistakes. Project 3 imports these four ----------
def row_loss(y, p):
    """Log loss of each row: minus the log of the probability given to what happened."""
    y, p = np.asarray(y), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return -np.log(np.where(y == 1, p, 1 - p))


def worst(table, y, p, k=50):
    """The k rows with the largest loss, worst first."""
    scored = table.assign(p=np.asarray(p), loss=row_loss(y, p))
    return scored.sort_values("loss", ascending=False, kind="stable").head(k)


def beside(table, k=50, seed=0):
    """k random rows, to read next to the worst ones."""
    return table.sample(n=min(k, len(table)), random_state=seed)


def slice_report(y, p, names, min_rows=50):
    """One line per slice. `names` holds the slice of each row. Slices under min_rows are left out."""
    rows = pd.DataFrame({"name": np.asarray(names), "y": np.asarray(y, dtype=float),
                         "p": np.asarray(p, dtype=float), "loss": row_loss(y, p)})
    rows["spread"] = rows["p"] * (1 - rows["p"])
    groups = rows.groupby("name")
    out = pd.DataFrame({"rows": groups.size(), "share": groups["y"].mean(), "loss": groups["loss"].mean()})
    rate = out["share"].clip(1e-6, 1 - 1e-6)
    out["base_loss"] = -(rate * np.log(rate) + (1 - rate) * np.log(1 - rate))   # best constant for this slice
    out["skill"] = 1 - out["loss"] / out["base_loss"]
    out["share_of_loss"] = groups["loss"].sum() / rows["loss"].sum()
    out["expected"], out["real"] = groups["p"].sum(), groups["y"].sum()
    out["gap_in_sd"] = (out["real"] - out["expected"]) / np.sqrt(groups["spread"].sum())
    return out[out["rows"] >= min_rows].sort_values("gap_in_sd", key=abs, ascending=False)


# ---------- 2. Three repairs ----------
def add_columns(table):
    """What the first model uses beside the columns of lesson 4.14."""
    share = table["past_empty"] / table["past"].where(table["past"] > 0)        # empty cell for "no past"
    return table.assign(share_empty=share, weekday=table["booked_for"].dt.day_name())


def repair_labels(tables, table):
    """If a bill exists, the guest came. For ALL rows, and for the past of each guest too."""
    events = tables["events"].copy()
    paid = events["booking_id"].isin(tables["bills"]["booking_id"])
    events.loc[paid & (events["kind"] == "no_show"), "kind"] = "arrived"
    fixed = training_table({**tables, "events": events}).set_index("booking_id")
    out = table.copy()
    for column in ("past", "past_empty", "empty"):
        out[column] = out["booking_id"].map(fixed[column])
    return add_columns(out)


def add_pair(table):
    return table.assign(large_hotel=((table["source"] == "hotel") & (table["party"] >= 5)).astype(int))


def add_concert(table, calendar):
    """The calendar is known months before, so it may be used at 10:00."""
    concert = table["booked_for"].dt.normalize().map(calendar.set_index("day")["concert"])
    return table.assign(concert_harbour=((concert == 1) & (table["restaurant"] == "Harbour")).astype(int))


def compare(old, new, weeks):
    """Mean change in loss with a 95% range, whole weeks resampled. Below zero: the repair helped."""
    return paired_range(old, new, groups=weeks)


# ---------- 3. The model and the data ----------
def part(table, name):
    first, last = PARTS[name]
    return table[table["booked_for"].dt.normalize().between(first, last)]


def fit_predict(table, name, model="logistic", extra=()):
    """Train on the training part, return a probability for each row of part `name`."""
    numeric = NUMERIC + list(extra)
    learner = (LogisticRegression(max_iter=1000) if model == "logistic" else
               HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, random_state=0))
    train = part(table, "train")
    pipe = make_pipeline(make_preprocessor(numeric, CATEGORICAL), learner)
    pipe.fit(train[numeric + CATEGORICAL], train["empty"])
    return pipe.predict_proba(part(table, name)[numeric + CATEGORICAL])[:, 1]


def week_of(rows):
    return rows["booked_for"].dt.to_period("W").astype(str).to_numpy()


def slices(rows, calendar):
    """The list of slices, written down before the first look. One array of names per question."""
    concert = rows["booked_for"].dt.normalize().map(calendar.set_index("day")["concert"])
    evening = pd.Series(np.where(concert == 1, "concert", "no concert"), index=rows.index)
    size = pd.cut(rows["party"], [0, 2, 4, 99], labels=["1-2", "3-4", "5+"]).astype(str)
    return {
        "restaurant and weekday": rows["restaurant"] + " " + rows["weekday"],
        "source and party": rows["source"] + " " + size,
        "restaurant and evening": rows["restaurant"] + " " + evening,
        "days ahead": pd.cut(rows["days_ahead"], [-1, 1, 7, 99], labels=["0-1", "2-7", "8+"]).astype(str),
        "past of the guest": np.where(rows["past"] == 0, "new guest", "known guest"),
    }


def versions(tables, table, model, name):
    """Four versions, each with one repair more: (title, rows of part `name`, probabilities)."""
    fixed = repair_labels(tables, table)
    paired = add_pair(fixed)
    full = add_concert(paired, tables["calendar"])
    plan = [("0. first model", table, ()), ("1. labels repaired", fixed, ()),
            ("2. + large hotel party", paired, ("large_hotel",)),
            ("3. + concert at Harbour", full, ("large_hotel", "concert_harbour"))]
    return [(title, part(t, name), fit_predict(t, name, model, extra)) for title, t, extra in plan]


def load():
    tables = make_bookings()
    print("Funnel:", funnel(tables, without_phoned=True).value_counts().to_dict())
    return tables, add_columns(training_table(tables, without_phoned=True))


# ---------- 4. The commands ----------
def check():
    close = lambda a, b, digits: abs(a - b) < 0.51 * 10 ** -digits
    assert close(row_loss([1], [0.02])[0], 3.91, 2) and close(row_loss([1], [0.30])[0], 1.20, 2)
    assert close(20 * 3.9 / (1000 * 0.40), 0.195, 3)
    assert close((900 * 0.30 + 100 * 0.80) / 1000, 0.35, 2) and close(80 / 350, 0.23, 2)
    base = lambda q: -(q * np.log(q) + (1 - q) * np.log(1 - q))
    assert close(base(0.5), 0.693, 3) and close(base(0.1), 0.325, 3)
    assert close(1 - 0.60 / base(0.5), 0.13, 2) and close(1 - 0.32 / base(0.1), 0.02, 2)
    # Section 4 through the function: 100 rows at 0.12, 30 of them empty.
    line = slice_report([1] * 30 + [0] * 70, [0.12] * 100, ["hotel"] * 100).loc["hotel"]
    assert close(line["expected"], 12, 6) and line["real"] == 30 and close(line["gap_in_sd"], 5.5, 1)
    assert close(0.006 / 0.04, 0.15, 2)
    assert close(1 - 0.45 / base(0.2), 0.10, 2) and close(1 - 0.64 / base(0.4), 0.05, 2)        # exercise 1
    assert close((51 - 36) / np.sqrt(400 * 0.09 * 0.91), 2.6, 1)                                # exercise 2
    print("The hand sums of the lesson hold.")


def look(model):
    tables, table = load()
    rows, p = part(table, "development"), fit_predict(table, "development", model)
    y, rate = rows["empty"].to_numpy(), part(table, "train")["empty"].mean()
    constant = row_loss(y, np.full(len(y), rate))
    print(f"\nDevelopment weeks: {len(rows)} rows. Loss of the constant {constant.mean():.4f}, "
          f"of the model {row_loss(y, p).mean():.4f}")
    seen = row_loss(part(table, "train")["empty"], fit_predict(table, "train", model)).mean()
    print(f"Loss of the model on its own training rows {seen:.4f}")
    print("model minus constant: {:+.4f}, 95% range {:+.4f} to {:+.4f}".format(
        *compare(constant, row_loss(y, p), week_of(rows))))

    # Other records beside each row. They come later or are not in the model. We read them, we do not train on them.
    status = tables["events"].set_index("booking_id")["kind"]
    concert = tables["calendar"].set_index("day")["concert"]
    shown = rows.assign(status=rows["booking_id"].map(status),
                        bill=rows["booking_id"].isin(tables["bills"]["booking_id"]).map({True: "yes", False: "no"}),
                        concert=rows["booked_for"].dt.normalize().map(concert))
    shown = shown.assign(day=shown["booked_for"].dt.date)
    columns = ["booking_id", "day", "weekday", "restaurant", "source", "party", "days_ahead", "past",
               "past_empty", "status", "bill", "concert", "p", "loss"]
    print("\nThe 50 worst rows\n" + worst(shown, y, p)[columns].round(3).to_string(index=False))
    random_rows = beside(shown.assign(p=p, loss=row_loss(y, p)))
    print("\n50 random rows\n" + random_rows[columns].round(3).to_string(index=False))
    for title, names in slices(rows, tables["calendar"]).items():
        print(f"\nSlices by {title}\n" + slice_report(y, p, names).round(3).to_string())


def repair(model):
    tables, table = load()
    steps = versions(tables, table, model, "development")
    y = steps[-1][1]["empty"].to_numpy()                   # the repaired labels judge every version
    last = steps[-1][1]
    where = {"1": (last["restaurant"] == "Market") & (last["weekday"] == "Sunday"),
             "2": last["large_hotel"] == 1, "3": last["concert_harbour"] == 1}
    print(f"\nDevelopment weeks, {len(y)} rows, repaired labels. Labels changed: "
          f"{int((steps[0][1]['empty'].to_numpy() != y).sum())}")
    before = row_loss(steps[0][1]["empty"], steps[0][2])
    old = row_loss(y, steps[0][2])
    print(f"{steps[0][0]:26s} loss {old.mean():.4f}  (on the labels as they were written: {before.mean():.4f})")
    for title, rows, p in steps[1:]:
        new, inside = row_loss(y, p), where[title[0]].to_numpy()
        change, low, high = compare(old, new, week_of(rows))
        print(f"{title:26s} loss {new.mean():.4f}  change {change:+.4f} ({low:+.4f} to {high:+.4f})  "
              f"in its slice of {inside.sum()} rows {(new - old)[inside].mean():+.3f}")
        old = new


def locked(model):
    tables, table = load()
    steps = versions(tables, table, model, "locked")
    _, rows, p = steps[-1]
    y = rows["empty"].to_numpy()
    first, last = row_loss(y, steps[0][2]), row_loss(y, p)
    print(f"\nLocked weeks, {len(y)} rows, repaired labels. First {first.mean():.4f}, last {last.mean():.4f}")
    print("last minus first: {:+.4f}, 95% range {:+.4f} to {:+.4f}".format(*compare(first, last, week_of(rows))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", nargs="?", default="look", choices=["check", "look", "repair", "locked"])
    parser.add_argument("--model", default="logistic", choices=["logistic", "boosting"])
    args = parser.parse_args()
    if args.command == "check":
        check()
    else:
        {"look": look, "repair": repair, "locked": locked}[args.command](args.model)
