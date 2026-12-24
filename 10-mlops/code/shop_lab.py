"""Lab for lesson 10.1, and the shop that the rest of the course imports.

Not run on the real workbook yet. The functions were checked on a small invented shop only
(`python shop_lab.py --toy`), and the Excel reader on two hand-made tables.

    python code/shop_lab.py            the experiment of lesson 10.1, needs data/online_retail_II.xlsx
    python code/shop_lab.py --toy      the same steps on an invented shop, to see that the code works

Data: Chen, D. (2012). Online Retail II. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D, licence CC BY 4.0.
Needs: numpy, pandas, scikit-learn, pyarrow, openpyxl.
"""

import argparse
import logging
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

FEATURES = ["days_since_order", "orders_30d", "orders_90d", "spend_90d",
            "returns_90d", "items_per_order", "is_uk"]
SPLITS = {"train": ("2010-03-01", "2011-03-28"), "valid": ("2011-05-02", "2011-05-30"),
          "test": ("2011-07-04", "2011-08-01"), "live": ("2011-09-05", "2011-11-07")}
WINDOW = pd.Timedelta(days=90)         # how far back the features look
HORIZON = pd.Timedelta(days=30)        # how far ahead the label looks
BUCKET_EDGES = [7, 30, 60]             # recency buckets 0-6, 7-29, 30-59, 60-89 days
UK = "United Kingdom"

# The UCI page and the workbook may spell the column names differently. Both are accepted.
NAMES = {"invoice": "invoice", "invoiceno": "invoice", "stockcode": "stock_code",
         "quantity": "quantity", "invoicedate": "time", "price": "price", "unitprice": "price",
         "customerid": "customer", "country": "country"}


# ---------- reading the orders ----------

def _text(column):
    """Codes as text. Excel stores 85048 as a number and 85123A as text in the same column."""
    def one(value):
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        return str(value).strip()
    return column.map(one).astype(str)


def _clean_sheet(sheet):
    names = {c: NAMES.get(str(c).lower().replace(" ", "")) for c in sheet.columns}
    sheet = sheet.rename(columns={c: n for c, n in names.items() if n})
    missing = sorted(set(NAMES.values()) - set(sheet.columns))
    if missing:
        raise ValueError(f"columns not found in the workbook: {missing}")
    invoice = _text(sheet["invoice"])
    return pd.DataFrame({
        "invoice": invoice,
        "stock_code": _text(sheet["stock_code"]),
        "quantity": sheet["quantity"].astype("int64"),
        "time": pd.to_datetime(sheet["time"]),
        "price": sheet["price"].astype("float64"),
        "customer": sheet["customer"].astype("Int64"),
        "country": sheet["country"].astype(str).str.strip(),
        "cancelled": invoice.str.upper().str.startswith("C"),
    })


def _join_sheets(sheets):
    """Stack the sheets. Where two overlap in time, keep only the lines of the later sheet."""
    sheets = sorted(sheets, key=lambda s: s["time"].min())
    parts = []
    for this, following in zip(sheets, sheets[1:]):
        cut = following["time"].min()
        end = this["time"].max()
        overlap = this["time"] >= cut
        logger.info("overlap from %s to %s: %d lines dropped from the earlier sheet, "
                    "%d lines in the later sheet for the same time",
                    cut, end, overlap.sum(), (following["time"] <= end).sum())
        parts.append(this[~overlap])
    parts.append(sheets[-1])
    orders = pd.concat(parts, ignore_index=True)
    return orders.sort_values("time", kind="stable", ignore_index=True)


def load_orders(path="data/online_retail_II.xlsx"):
    """One row per invoice line, oldest first. Lines without a customer are kept.

    Reading the workbook is slow, so a Parquet copy is saved next to it and used from then on,
    as long as it is newer than the workbook. A path that ends in .parquet is read directly.
    """
    path = Path(path)
    copy = path.with_suffix(".parquet")
    if path == copy or (copy.exists() and (not path.exists()
                                           or copy.stat().st_mtime >= path.stat().st_mtime)):
        return pd.read_parquet(copy)
    sheets = pd.read_excel(path, sheet_name=None)
    orders = _join_sheets([_clean_sheet(s) for s in sheets.values()])
    unfinished = copy.with_suffix(".tmp")
    orders.to_parquet(unfinished, index=False)
    os.replace(unfinished, copy)       # a crash can never leave half a copy under the real name
    return orders


# ---------- rows for the model ----------

def snapshot(orders, as_of):
    """What we knew at `as_of`: one row per customer with a purchase in the 90 days before it."""
    as_of = pd.Timestamp(as_of)
    seen = orders[(orders["time"] < as_of) & (orders["time"] >= as_of - WINDOW)
                  & orders["customer"].notna()]
    seen = seen.assign(customer=seen["customer"].astype("int64"),
                       value=seen["quantity"] * seen["price"])
    bought = seen[~seen["cancelled"]]
    returned = seen[seen["cancelled"]]

    by_customer = bought.groupby("customer")
    rows = pd.DataFrame({"last_time": by_customer["time"].max(),
                         "orders_90d": by_customer["invoice"].nunique()})
    recent = bought[bought["time"] >= as_of - pd.Timedelta(days=30)]

    def fill(series):                  # customers without such a line get zero
        return series.reindex(rows.index, fill_value=0)

    # Full days: an order on Sunday at 15:00 is 0 days old on Monday at 00:00.
    rows["days_since_order"] = (as_of - rows["last_time"]).dt.days
    rows["orders_30d"] = fill(recent.groupby("customer")["invoice"].nunique())
    # Cancelled lines have a negative quantity. abs() makes the sign certain.
    rows["spend_90d"] = (by_customer["value"].sum()
                         - fill(returned["value"].abs().groupby(returned["customer"]).sum()))
    rows["returns_90d"] = fill(returned.groupby("customer")["invoice"].nunique())
    rows["items_per_order"] = by_customer["quantity"].sum() / rows["orders_90d"]
    newest = bought.sort_values("time", kind="stable").groupby("customer")["country"].last()
    rows["is_uk"] = (newest == UK).astype("int64")
    rows = rows.reset_index()
    rows["as_of"] = as_of
    return rows[["customer", "as_of"] + FEATURES]


def _label(orders, rows, as_of):
    """1 if the customer has an uncancelled purchase in [as_of, as_of + 30 days)."""
    end = as_of + HORIZON
    if orders["time"].max() < end - pd.Timedelta(days=1):       # one quiet day is allowed
        raise ValueError(f"the label of {as_of:%Y-%m-%d} is not closed: "
                         f"orders end on {orders['time'].max()}, the label needs {end}")
    after = orders[(orders["time"] >= as_of) & (orders["time"] < end)
                   & ~orders["cancelled"] & orders["customer"].notna()]
    return rows["customer"].isin(after["customer"].astype("int64").unique()).astype("int64")


def make_rows(orders, split):
    """Every Monday of a split, with the features and the label."""
    first, last = SPLITS[split]
    parts = []
    for as_of in pd.date_range(first, last, freq="7D"):
        rows = snapshot(orders, as_of)
        rows["label"] = _label(orders, rows, as_of)
        parts.append(rows)
    return pd.concat(parts, ignore_index=True)


# ---------- model, score, baseline ----------

def train_model(rows, kind="boosting", seed=0, **params):
    """A fitted scikit-learn pipeline. `params` go to the classifier."""
    if kind == "logistic":
        settings = {"max_iter": 1000, **params}
        steps = [("scale", StandardScaler()),
                 ("model", LogisticRegression(random_state=seed, **settings))]
    elif kind == "boosting":
        # By default this class stops early on a random tenth of the rows once there are more
        # than 10,000. That is a random split inside our training data, so it is off here.
        settings = {"early_stopping": False, **params}
        steps = [("model", HistGradientBoostingClassifier(random_state=seed, **settings))]
    else:
        raise ValueError(f"kind must be 'boosting' or 'logistic', not {kind!r}")
    return Pipeline(steps).fit(rows[FEATURES], rows["label"])


def predict(model, rows):
    """Chance of buying again within 30 days, one number per row."""
    return model.predict_proba(rows[FEATURES])[:, 1]


def _row_losses(y, p):
    y, p = np.asarray(y, dtype=float), np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def log_loss(y, p):
    """Average of -ln(chance given to what happened). Lower is better."""
    return float(_row_losses(y, p).mean())


def baseline(train_rows, rows):
    """The buy-again rate of the training rows in the same recency bucket."""
    def bucket(r):
        return np.searchsorted(BUCKET_EDGES, r["days_since_order"], side="right")
    rates = train_rows["label"].groupby(bucket(train_rows)).mean()
    overall = train_rows["label"].mean()          # used if a bucket had no training row
    return rates.reindex(range(len(BUCKET_EDGES) + 1)).fillna(overall).to_numpy()[bucket(rows)]


# ---------- injected faults, used from Part 4 on ----------

def break_orders(orders, fault, start):
    """A changed copy of the orders. Only lines from `start` on are touched."""
    broken = orders.copy()
    late = broken["time"] >= pd.Timestamp(start)
    if fault == "pence":
        broken.loc[late, "price"] *= 100
    elif fault == "no_customer":
        broken.loc[late & (broken["country"] != UK), "customer"] = pd.NA
    elif fault == "late_day":
        broken = broken[~(late & (broken["time"].dt.dayofweek == 6))].reset_index(drop=True)
    else:
        raise ValueError(f"unknown fault: {fault!r}")
    return broken


# ---------- an invented shop, only to try the code ----------

def toy_orders(customers=300, seed=0):
    """Random orders with the columns of `load_orders`. No result on them means anything."""
    rng = np.random.default_rng(seed)
    start, days = pd.Timestamp("2009-12-01"), 739
    lines = []
    invoice = 100000
    for customer in range(customers):
        guest = rng.random() < 0.15
        country = UK if rng.random() < 0.8 else "France"
        moment = rng.exponential(40)
        gap = rng.gamma(2.0, 25.0)                # this customer's usual days between orders
        while moment < days:
            invoice += 1
            time = start + pd.Timedelta(days=int(moment), minutes=int(rng.integers(480, 1080)))
            size = int(rng.integers(1, 4))
            for _ in range(size):
                line = {"invoice": str(invoice), "stock_code": str(rng.integers(10000, 10100)),
                        "quantity": int(rng.integers(1, 25)), "time": time,
                        "price": round(float(rng.gamma(2.0, 1.5)) + 0.1, 2),
                        "customer": pd.NA if guest else 10000 + customer,
                        "country": country, "cancelled": False}
                lines.append(line)
            if rng.random() < 0.08:               # the last line comes back the next day
                lines.append({**line, "invoice": f"C{invoice}", "quantity": -line["quantity"],
                              "time": time + pd.Timedelta(days=1), "cancelled": True})
            moment += rng.exponential(gap) + 0.5
    orders = pd.DataFrame(lines).astype({"customer": "Int64"})
    orders = orders[orders["time"] < start + pd.Timedelta(days=days)]
    return orders.sort_values("time", kind="stable", ignore_index=True)


# ---------- the experiment of lesson 10.1 ----------

def customer_range(customers, values, rounds=2000, seed=0):
    """95% range of the mean of `values`, drawing whole customers instead of single rows."""
    groups = pd.DataFrame({"c": np.asarray(customers), "v": np.asarray(values)}).groupby("c")["v"]
    sums, counts = groups.sum().to_numpy(), groups.size().to_numpy()
    rng = np.random.default_rng(seed)
    means = np.empty(rounds)
    for i in range(rounds):
        drawn = rng.integers(0, len(sums), len(sums))
        means[i] = sums[drawn].sum() / counts[drawn].sum()
    return tuple(float(x) for x in np.quantile(means, [0.025, 0.975]))


def lowest_rate(rows, p, n=100):
    """Buy-again rate among the n lowest chances of each Monday, averaged over the Mondays."""
    ranked = rows.assign(p=p).sort_values(["as_of", "p", "customer"])
    return float(ranked.groupby("as_of").head(n).groupby("as_of")["label"].mean().mean())


def shares_a_window(rows, fit_rows):
    """Share of `rows` whose customer has a row in `fit_rows` less than 30 days away."""
    pairs = rows[["customer", "as_of"]].reset_index().merge(
        fit_rows[["customer", "as_of"]], on="customer", suffixes=("", "_fit"))
    near = pairs[(pairs["as_of"] - pairs["as_of_fit"]).abs() < HORIZON]
    return near["index"].nunique() / len(rows)


def report(name, fit_rows, rows, whole_weeks=True):
    """Score both models and the baseline on `rows`, after training on `fit_rows`.

    The list of 100 needs every customer of a Monday, so it makes no sense on a random sample.
    """
    def lowest(p):
        return f"   rate in the lowest 100 {lowest_rate(rows, p):.3f}" if whole_weeks else ""

    base = baseline(fit_rows, rows)
    print(f"\n{name}: {len(fit_rows)} rows to learn from, {len(rows)} rows to score")
    print(f"  rows that share a label window with a training row: "
          f"{shares_a_window(rows, fit_rows):.1%}")
    print(f"  buy-again rate, all rows: {rows['label'].mean():.3f}")
    print(f"  baseline  log loss {log_loss(rows['label'], base):.4f}{lowest(base)}")
    for kind in ("logistic", "boosting"):
        p = predict(train_model(fit_rows, kind), rows)
        gain = _row_losses(rows["label"], base) - _row_losses(rows["label"], p)
        low, high = customer_range(rows["customer"], gain)
        print(f"  {kind:9} log loss {log_loss(rows['label'], p):.4f}{lowest(p)}   "
              f"gain over baseline {gain.mean():+.4f} [{low:+.4f}, {high:+.4f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/online_retail_II.xlsx")
    parser.add_argument("--toy", action="store_true", help="use an invented shop")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    orders = toy_orders() if args.toy else load_orders(args.data)
    if args.toy:
        print("INVENTED ORDERS: these numbers say nothing about any shop.")
    print(f"{len(orders)} lines, {orders['time'].min()} to {orders['time'].max()}")
    print(f"without a customer: {orders['customer'].isna().mean():.1%}, "
          f"cancelled: {orders['cancelled'].mean():.1%}")

    train, valid = make_rows(orders, "train"), make_rows(orders, "valid")
    held_out = np.random.default_rng(0).random(len(train)) < 0.2
    report("Random split of the training weeks", train[~held_out],
           train[held_out].reset_index(drop=True), whole_weeks=False)
    report("Time split, scored on the validation weeks", train, valid)


if __name__ == "__main__":
    main()
