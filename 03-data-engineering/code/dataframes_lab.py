"""Lab for lesson 3.10. Tried once to find errors; the lesson quotes no results from it.

Part 1 checks two small models of pandas (label matching and copy-on-write).
Part 2 performs six edits and reports which ones reach the original frame.
Part 3 adds two columns by position label and by order_id on a larger shop.

Needs pandas 3 and shop_data.py. Run from the code/ folder:
    python dataframes_lab.py
"""

import warnings
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from shop_data import TINY, make_shop

# Write "yes" or "no" for each edit before you run the script.
PREDICTIONS = {
    "1 edit a filtered frame": None,
    "2 edit a column taken out": None,
    "3 two brackets in a row": None,
    "4 one loc on the frame": None,
    "5 edit through a second name": None,
    "6 edit inside a function": None,
}


# ---------- Model 1: matching by label ----------

def aligned_add(left, right):
    """Add two lists of (label, value) the way pandas adds two Series."""
    left_rows, right_rows = defaultdict(list), defaultdict(list)
    for label, value in left:
        left_rows[label].append(value)
    for label, value in right:
        right_rows[label].append(value)

    result = []
    for label in sorted(left_rows.keys() | right_rows.keys()):
        for a in left_rows.get(label, [None]):
            for b in right_rows.get(label, [None]):
                total = None if a is None or b is None else a + b
                result.append((label, total))
    return result


# ---------- Model 2: a small frame with copy-on-write ----------

@dataclass
class Column:
    values: np.ndarray
    share: list          # a list with one number: how many frames use this memory


class MiniFrame:
    def __init__(self, data):
        self.columns = {name: Column(np.array(v), [1]) for name, v in data.items()}

    @classmethod
    def _from_columns(cls, columns):
        frame = cls({})
        frame.columns = columns
        return frame

    def get(self, name):
        view = self.columns[name].values.view()
        view.flags.writeable = False
        return view

    def filter(self, mask):
        """Rows where mask is True. The rows are scattered, so NumPy must copy."""
        return MiniFrame({name: c.values[mask] for name, c in self.columns.items()})

    def head(self, n):
        """The first n rows. They lie side by side, so the memory is shared."""
        columns = {}
        for name, c in self.columns.items():
            c.share[0] += 1
            columns[name] = Column(c.values[:n], c.share)
        return MiniFrame._from_columns(columns)

    def set(self, name, mask, value):
        """Change one column in this frame only."""
        column = self.columns[name]
        if column.share[0] > 1:
            column.share[0] -= 1
            column = Column(column.values.copy(), [1])
            self.columns[name] = column
        column.values[mask] = value


def check_models():
    left = pd.Series([1, 2], index=["a", "b"])
    right = pd.Series([10, 20], index=["b", "c"])
    ours = aligned_add(left.items(), right.items())
    theirs = left + right
    assert [label for label, _ in ours] == list(theirs.index)
    for (_, a), b in zip(ours, theirs):
        assert (a is None and pd.isna(b)) or a == b

    frame = MiniFrame({"order_id": [100, 101, 102], "total": [2900, 800, 2500]})
    first = frame.head(2)
    assert np.shares_memory(first.get("total"), frame.get("total"))
    first.set("total", np.array([True, False]), 0)
    assert frame.get("total").tolist() == [2900, 800, 2500]
    assert first.get("total").tolist() == [0, 800]
    assert np.shares_memory(first.get("order_id"), frame.get("order_id"))


# ---------- Part 2: six edits ----------

def order_totals(shop):
    """One row per order, with order_id as the index and the value in pence."""
    items = pd.DataFrame(shop["order_items"])
    items["line_pence"] = items["qty"] * items["unit_price_pence"]
    totals = items.groupby("order_id")["line_pence"].sum()
    orders = pd.DataFrame(shop["orders"]).set_index("order_id")
    return orders.assign(total_pence=totals)[["status", "total_pence"]]


def edit_filtered(df):
    paid = df[df["status"] == "paid"]
    paid.loc[100, "total_pence"] = 0


def edit_column(df):
    totals = df["total_pence"]
    totals.loc[100] = 0


def edit_chained(df):
    df["total_pence"][df["status"] == "paid"] = 0


def edit_loc(df):
    df.loc[df["status"] == "paid", "total_pence"] = 0


def edit_second_name(df):
    same = df
    same.loc[100, "total_pence"] = 0


def edit_in_function(df):
    def add_vat_flag(frame):
        frame["has_vat"] = True
    add_vat_flag(df)


def six_edits():
    edits = [edit_filtered, edit_column, edit_chained,
             edit_loc, edit_second_name, edit_in_function]
    for (name, guess), edit in zip(PREDICTIONS.items(), edits):
        original = order_totals(TINY)
        before = original.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            edit(original)
        reached = "no" if original.equals(before) else "yes"
        kinds = ", ".join(w.category.__name__ for w in caught) or "no warning"
        print(f"{name:<30} you: {guess}  actual: {reached}  ({kinds})")


# ---------- Part 3: position labels against order_id ----------

def shipping_test(seed=7):
    """Add an invented shipping charge to paid orders in three ways."""
    orders = order_totals(make_shop(seed=seed)).reset_index()
    paid = orders[orders["status"] == "paid"]
    rng = np.random.default_rng(seed)
    charges = pd.DataFrame({
        "order_id": paid["order_id"].to_numpy(),
        "shipping_pence": rng.integers(1, 10, size=len(paid)) * 50,
    })
    truth = paid["total_pence"].to_numpy() + charges["shipping_pence"].to_numpy()
    truth = pd.Series(truth, index=paid["order_id"].to_numpy())

    careless = paid["total_pence"] + charges["shipping_pence"]
    by_position = careless.reindex(paid.index)
    by_position.index = truth.index
    shuffled = charges.sample(frac=1, random_state=seed)
    by_id = (paid.set_index("order_id")["total_pence"]
             + shuffled.set_index("order_id")["shipping_pence"]).reindex(truth.index)
    by_array = pd.Series(
        paid["total_pence"].to_numpy() + shuffled["shipping_pence"].to_numpy(),
        index=truth.index,
    )

    for name, result in [("row labels", by_position), ("order_id", by_id),
                         ("arrays, file shuffled", by_array)]:
        missing = int(result.isna().sum())
        wrong = int((result.notna() & (result != truth)).sum())
        print(f"{name:<24} missing: {missing}  wrong: {wrong}  orders: {len(truth)}")


if __name__ == "__main__":
    check_models()
    six_edits()
    shipping_test()
