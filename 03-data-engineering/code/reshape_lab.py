"""Group, merge and reshape for lesson 3.10. Run at full size on 23 December 2026; the lesson quotes no results.

Builds a group-by and a pivot from integer codes, checks merges, and makes one
report in SQL and in pandas. Run from the code folder: python reshape_lab.py
"""
import numpy as np
import pandas as pd

from shop_data import load_sqlite, make_shop

REPORT_SQL = """
WITH order_totals AS (
    SELECT order_id, SUM(qty * unit_price_pence) AS value_pence
    FROM order_items
    GROUP BY order_id
),
report AS (
    SELECT substr(o.ordered_on, 1, 7) AS month,
           CASE WHEN o.customer_id IS NULL THEN 'guest'
                ELSE COALESCE(c.city, 'unknown') END AS city,
           COUNT(*) AS orders,
           COUNT(DISTINCT o.customer_id) AS buyers,
           SUM(t.value_pence) AS revenue
    FROM orders AS o
    JOIN order_totals AS t ON t.order_id = o.order_id
    LEFT JOIN customers AS c ON c.customer_id = o.customer_id
    WHERE o.status = 'paid'
    GROUP BY 1, 2
)
SELECT *, 1.0 * revenue / SUM(revenue) OVER (PARTITION BY month) AS share
FROM report
ORDER BY month, city
"""


# ---------- 1. Group-by from integer codes ----------
def make_codes(keys):
    """Give each different key a number, in order of first appearance. Missing is -1."""
    numbers, codes = {}, []
    for key in keys:
        if pd.isna(key):
            codes.append(-1)
        else:
            codes.append(numbers.setdefault(key, len(numbers)))
    return np.array(codes, dtype=np.int64), list(numbers)


def group_sum(codes, values, n_groups):
    known = codes >= 0
    return np.bincount(codes[known], weights=values[known], minlength=n_groups)


def group_transform(codes, values, n_groups):
    """The total of each row's group, one number per row."""
    totals = group_sum(codes, values, n_groups)
    return np.where(codes >= 0, totals[codes], np.nan)


def pivot_sum(row_keys, column_keys, values):
    """A grid of sums. A cell with no rows is missing, not zero."""
    row_codes, rows = make_codes(row_keys)
    column_codes, columns = make_codes(column_keys)
    cell = np.where((row_codes >= 0) & (column_codes >= 0),
                    row_codes * len(columns) + column_codes, -1)
    n_cells = len(rows) * len(columns)
    sums = group_sum(cell, values, n_cells)
    counts = np.bincount(cell[cell >= 0], minlength=n_cells)
    grid = np.where(counts > 0, sums, np.nan)
    return pd.DataFrame(grid.reshape(len(rows), len(columns)), index=rows, columns=columns)


# ---------- 2. Merges that are checked ----------
def predict_rows(left, right, key):
    """Rows of an inner and a left merge on one column, without doing the merge."""
    matches = left[key].map(right[key].value_counts()).fillna(0).astype(int)
    return int(matches.sum()), int(matches.clip(lower=1).sum())


def add_columns(left, right, key):
    """Left merge that may add columns but never rows. Returns the result and the misses."""
    if right[key].isna().any():
        raise ValueError(f"the lookup table has a missing {key}")
    merged = left.merge(right, on=key, how="left", validate="many_to_one", indicator=True)
    if len(merged) != len(left):
        raise ValueError(f"{len(left)} rows became {len(merged)}")
    misses = merged.loc[merged["_merge"] == "left_only", key]
    return merged.drop(columns="_merge"), misses


# ---------- 3. The same report in pandas ----------
def load_frames(shop):
    frames = {name: pd.DataFrame(rows) for name, rows in shop.items()}
    frames["orders"] = frames["orders"].astype({"customer_id": "Int64"})
    return frames


def paid_orders(frames):
    """One row per paid order, with its value."""
    items = frames["order_items"]
    totals = (items.assign(value_pence=items["qty"] * items["unit_price_pence"])
              .groupby("order_id", as_index=False)["value_pence"].sum())
    orders, misses = add_columns(frames["orders"], totals, "order_id")
    if len(misses):
        raise ValueError(f"{len(misses)} orders have no items")
    return orders[orders["status"] == "paid"]


def report_pandas(frames):
    paid = paid_orders(frames)
    rows, _ = add_columns(paid, frames["customers"][["customer_id", "city"]], "customer_id")
    city = rows["city"].fillna("unknown").mask(rows["customer_id"].isna(), "guest")
    report = (rows.assign(city=city, month=rows["ordered_on"].str[:7])
              .groupby(["month", "city"], as_index=False)
              .agg(orders=("order_id", "size"),
                   buyers=("customer_id", "nunique"),
                   revenue=("value_pence", "sum")))
    report["share"] = report["revenue"] / report.groupby("month")["revenue"].transform("sum")
    return report


def differences(left, right, keys):
    """Rows that are in one report only, or whose numbers differ."""
    both = left.merge(right, on=keys, how="outer", validate="one_to_one",
                      indicator=True, suffixes=("_sql", "_pandas"))
    bad = both["_merge"] != "both"
    for column in left.columns.difference(keys):
        gap = (both[f"{column}_sql"] - both[f"{column}_pandas"]).abs()
        bad |= ~(gap < 1e-9)              # a missing gap counts as a difference
    return both[bad]


def careless_totals(frames):
    """Paid revenue after four merges or groupings that run without an error."""
    paid = paid_orders(frames)
    customers = frames["customers"]
    with_city = paid.merge(customers[["customer_id", "city"]], on="customer_id", how="left")
    return {
        "joined to payments first":
            paid.merge(frames["payments"], on="order_id")["value_pence"].sum(),
        "default merge with customers":
            paid.merge(customers[["customer_id", "city"]], on="customer_id")["value_pence"].sum(),
        "default groupby on city":
            with_city.groupby("city")["value_pence"].sum().sum(),
        "merge without on=":
            paid.merge(customers)["value_pence"].sum(),
    }


def main():
    shop = make_shop()
    frames = load_frames(shop)
    paid = paid_orders(frames)
    truth = int(paid["value_pence"].sum())
    print("paid revenue, pence:", truth)

    print("\nOur group-by against pandas")
    values = paid["value_pence"].to_numpy()
    codes, names = make_codes(paid["customer_id"])
    ours = pd.Series(group_sum(codes, values, len(names)), index=names).sort_index()
    theirs = paid.groupby("customer_id")["value_pence"].sum()
    print("same totals:", np.array_equal(ours.to_numpy(), theirs.to_numpy()))
    print("lost with the guests, pence:", truth - int(ours.sum()))

    print("\nMerge orders to payments")
    inner, left = predict_rows(paid, frames["payments"], "order_id")
    actual = len(paid.merge(frames["payments"], on="order_id"))
    print("orders:", len(paid), "predicted inner:", inner, "left:", left, "actual inner:", actual)

    print("\nCareless versions, difference from the truth in pence")
    for name, total in careless_totals(frames).items():
        print(f"{name}: {int(total) - truth:+d}")

    print("\nOne report, two tools")
    with_sql = pd.read_sql(REPORT_SQL, load_sqlite(shop))
    with_pandas = report_pandas(frames)
    print("rows:", len(with_sql), len(with_pandas))
    print("rows that differ:", len(differences(with_sql, with_pandas, ["month", "city"])))
    print("both match the truth:", with_sql["revenue"].sum() == truth,
          with_pandas["revenue"].sum() == truth)

    print("\nWide and back")
    wide = with_pandas.pivot(index="city", columns="month", values="revenue")
    print(wide)
    long = wide.reset_index().melt(id_vars="city", var_name="month", value_name="revenue")
    print("cells:", len(long), "empty:", int(long["revenue"].isna().sum()),
          "total unchanged:", long["revenue"].sum() == truth)


if __name__ == "__main__":
    main()
