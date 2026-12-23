"""Lab for lesson 3.11. The full lab has not been run yet; the functions were tried on a few rows.

Writes a dirty export to CSV, reads it back as text, profiles it, cleans it,
and scores the result against the faults that make_dirty planted.
The project in lesson 3.15 imports clean_orders from here.

Needs pandas 3, matplotlib and shop_data.py. Run from the code/ folder:
    python cleaning_lab.py
"""

import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from shop_data import make_dirty, make_shop, write_csv


# ---------- 1. Load and profile ----------

def load_text(path):
    """Every field as text, exactly as the file has it. Nothing is guessed."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def shape_of(text):
    """'2026-01-05' becomes '9999-99-99' and 'LONDON ' becomes 'A '."""
    text = re.sub(r"[A-Z]+", "A", text)
    text = re.sub(r"[a-z]+", "a", text)
    return re.sub(r"[0-9]", "9", text)


def profile(frame, top=4):
    """One line per column of a frame loaded with load_text."""
    lines = []
    for name in frame.columns:
        column = frame[name]
        filled = column[column.str.strip() != ""]
        shapes = filled.map(shape_of).value_counts().head(top)
        lines.append({
            "column": name,
            "blank": len(column) - len(filled),
            "distinct": filled.nunique(),
            "shapes": ", ".join(f"[{s}] x{n}" for s, n in shapes.items()),
        })
    return pd.DataFrame(lines)


# ---------- 2. Parse ----------

def tidy_text(column):
    """Text without spaces at the ends. Blank and missing both become <NA>."""
    text = column.astype("string").str.strip()
    return text.mask(text == "")


def parse_id(column):
    """Return whole-number ids, and a mask of values that are there but unreadable."""
    text = tidy_text(column).str.replace(r"\.0$", "", regex=True)
    readable = text.str.fullmatch(r"\d+", na=False)
    return text.where(readable).astype("Int64"), text.notna() & ~readable


def parse_day(column):
    """Accept 2026-01-05 and day-first 05/01/2026. Anything else becomes NaT."""
    text = tidy_text(column)
    parts = text.str.extract(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")
    turned = parts[2] + "-" + parts[1].str.zfill(2) + "-" + parts[0].str.zfill(2)
    is_iso = text.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
    return pd.to_datetime(text.where(is_iso, turned), format="%Y-%m-%d", errors="coerce")


def parse_stamp(column):
    return pd.to_datetime(tidy_text(column), format="%Y-%m-%dT%H:%M:%SZ",
                          errors="coerce", utc=True)


# ---------- 3. Clean ----------

def clean_orders(orders):
    """Return (clean rows, rejected rows with a reason). Their sizes add up to the input.

    The index of both results is the row number in the input, starting at 0.
    Dates and timestamps come back as ISO text, ids as Int64.
    Works without ordered_at and updated_at, but then it can only remove exact copies.
    """
    raw = orders.reset_index(drop=True)
    parsed = raw.copy()
    parsed["order_id"], bad_order = parse_id(raw["order_id"])
    parsed["customer_id"], bad_customer = parse_id(raw["customer_id"])
    day = parse_day(raw["ordered_on"])
    parsed["ordered_on"] = day.dt.strftime("%Y-%m-%d")
    parsed["status"] = tidy_text(raw["status"]).str.lower()

    # Later calls to note() never replace an earlier reason.
    reason = pd.Series(pd.NA, index=raw.index, dtype="string")

    def note(mask, text):
        reason.loc[mask & reason.isna()] = text

    note(bad_order | parsed["order_id"].isna(), "no readable order_id")

    # Which rows describe the same order?
    note(parsed.duplicated(keep="first"), "exact copy")
    if "updated_at" in raw:
        version = parse_stamp(raw["updated_at"])
        note(version.isna(), "unreadable updated_at")
        alive = reason.isna()
        newest = version[alive].groupby(parsed.loc[alive, "order_id"]).transform("max")
        older = (version[alive] < newest).reindex(raw.index, fill_value=False)
        note(older, "older version")
    alive = reason.isna()
    tied = parsed.loc[alive, "order_id"].duplicated(keep=False)
    note(tied.reindex(raw.index, fill_value=False), "versions disagree")

    # Is the row that is left usable?
    note(bad_customer, "unreadable customer_id")
    note(day.isna(), "unreadable ordered_on")
    if "ordered_at" in raw:
        moment = parse_stamp(raw["ordered_at"])
        same_day = moment.dt.strftime("%Y-%m-%d") == parsed["ordered_on"]
        note(~same_day.fillna(False).astype(bool), "ordered_on disagrees with ordered_at")
    note(parsed["status"].isna(), "missing status")

    kept = reason.isna()
    clean = parsed[kept]
    rejected = raw[~kept].assign(reason=reason[~kept])
    if len(clean) + len(rejected) != len(raw):
        raise AssertionError("rows were lost or added")
    return clean, rejected


def clean_items(items, orders, products):
    """Return (clean, rejected). A price in pounds is repaired only with evidence.

    Evidence: 100 times the value is a price that this same product really has,
    either on the price list or on another order line.
    """
    raw = items.reset_index(drop=True)
    parsed = raw.copy()
    for name in ["order_id", "line_no", "product_id", "qty"]:
        parsed[name], _ = parse_id(raw[name])
    price = pd.to_numeric(tidy_text(raw["unit_price_pence"]), errors="coerce").astype("float64")
    listed = pd.to_numeric(products["price_pence"]).to_numpy()
    list_price = dict(zip(parse_id(products["product_id"])[0], listed))

    known = {product: {int(value)} for product, value in list_price.items()}
    for product, value in zip(parsed["product_id"], price):
        if pd.notna(product) and pd.notna(value) and value == int(value):
            known.setdefault(product, set()).add(int(value))

    fixed, reasons = [], []
    order_ids = set(parse_id(orders["order_id"])[0].dropna())
    rows = parsed[["order_id", "line_no", "product_id", "qty"]].itertuples(index=False)
    for (order_id, line_no, product, qty), value in zip(rows, price):
        why = pd.NA
        if pd.isna([order_id, line_no, product, qty, value]).any():
            why = "unreadable number"
        elif order_id not in order_ids:
            why = "order does not exist"
        else:
            as_pence = round(value * 100)
            if as_pence in known[product]:
                value = as_pence
            elif value != int(value) or value < list_price.get(product, 0) / 10:
                why = "unit of price unclear"
        fixed.append(value)
        reasons.append(why)

    reason = pd.Series(reasons, index=raw.index, dtype="string")
    kept = reason.isna()
    clean = parsed[kept].assign(unit_price_pence=pd.Series(fixed, index=raw.index)[kept])
    clean["unit_price_pence"] = clean["unit_price_pence"].astype("int64")
    return clean, raw[~kept].assign(reason=reason[~kept])


def clean_cities(column, allowed):
    """Match on lower-case text. Return the official spelling, and a mask of unknown names."""
    text = tidy_text(column).str.replace(r"\s+", " ", regex=True)
    official = text.str.lower().map({name.lower(): name for name in allowed})
    return official, text.notna() & official.isna()


def cleaning_log(raw, clean, rejected):
    """One line per fate of a row. The lines must add up to the input."""
    if len(raw) != len(clean) + len(rejected):
        raise AssertionError("the log does not balance")
    log = rejected.groupby("reason").size().rename("rows").reset_index()
    kept = pd.DataFrame({"reason": ["kept"], "rows": [len(clean)]})
    return pd.concat([log, kept], ignore_index=True)


# ---------- 4. Five plots ----------

def draw_plots(orders, items, customers, payments, folder):
    """Save one picture per kind of fault. All inputs come from load_text."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(name, title):
        plt.title(title)
        plt.tight_layout()
        plt.savefig(Path(folder) / name, dpi=120)
        plt.close()

    price = pd.to_numeric(items["unit_price_pence"], errors="coerce")
    plt.hist(np.log10(price[price > 0]), bins=60)
    plt.xlabel("log10 of unit price")
    save("1-prices.png", "Prices on a log scale")

    customers["city"].map(repr).value_counts().sort_values().plot(kind="barh")
    save("2-cities.png", "Rows per city, spelled as in the file")

    orders.eq("").mean().sort_values().plot(kind="barh")
    save("3-blanks.png", "Share of blank fields per column")

    day = pd.to_datetime(orders["ordered_on"], format="%Y-%m-%d", errors="coerce")
    day.value_counts().sort_index().asfreq("D", fill_value=0).plot()
    save("4-orders-per-day.png", "Orders per day, ISO dates only")

    line = pd.to_numeric(items["qty"], errors="coerce") * price
    ordered = line.groupby(items["order_id"]).sum()
    paid = pd.to_numeric(payments["amount_pence"], errors="coerce")
    paid = paid.groupby(payments["order_id"]).sum()
    both = pd.concat({"items": ordered, "payments": paid}, axis=1).dropna()
    both.plot(kind="scatter", x="items", y="payments", s=6, loglog=True)
    save("5-items-against-payments.png", "Two sources for the same money")


# ---------- 5. Score ----------

def score(result, truth, key):
    """Compare a result with the correct rows. All three numbers should be 0."""
    def text(frame):
        return frame.astype("string").fillna("").replace(r"\.0$", "", regex=True)

    result, truth = text(result), text(truth)
    first = result.drop_duplicates(subset=key)
    both = first.merge(truth, on=key, suffixes=("", "_true"))
    values = [c for c in truth.columns if c not in key]
    damaged = pd.Series(False, index=both.index)
    for name in values:
        damaged |= both[name] != both[f"{name}_true"]
    return {"lost": len(truth) - len(both),
            "extra rows": len(result) - len(both),
            "wrong values": int(damaged.sum())}


def main():
    shop = make_shop()
    dirty, answers = make_dirty(shop)
    folder = Path(tempfile.mkdtemp(prefix="cleaning_lab_"))
    write_csv(dirty, folder)
    raw = {name: load_text(folder / f"{name}.csv")
           for name in ["orders", "order_items", "customers", "products", "payments"]}

    print(profile(raw["orders"]).to_string())
    print(profile(raw["order_items"]).to_string())
    draw_plots(raw["orders"], raw["order_items"], raw["customers"], raw["payments"], folder)
    print("Plots are in", folder)

    orders, bad_orders = clean_orders(raw["orders"])
    items, bad_items = clean_items(raw["order_items"], raw["orders"], raw["products"])
    print(cleaning_log(raw["orders"], orders, bad_orders).to_string())
    print(cleaning_log(raw["order_items"], items, bad_items).to_string())

    # The two one-line calls, on the frames that read_csv gives by default.
    lazy_orders = pd.read_csv(folder / "orders.csv").dropna().drop_duplicates()
    lazy_items = pd.read_csv(folder / "order_items.csv").dropna().drop_duplicates()
    true_orders = pd.DataFrame(shop["orders"])
    true_items = pd.DataFrame(shop["order_items"])
    item_key = ["order_id", "line_no"]
    print("orders, two calls:", score(lazy_orders, true_orders, ["order_id"]))
    print("orders, our way:  ", score(orders, true_orders, ["order_id"]))
    print("items, two calls: ", score(lazy_items, true_items, item_key))
    print("items, our way:   ", score(items, true_items, item_key))

    # Which planted faults did we catch?
    true_day = true_orders.set_index("order_id")["ordered_on"]
    our_day = orders.set_index("order_id")["ordered_on"]
    ids = answers["bad_date_ids"]
    found = int((our_day.reindex(ids).to_numpy() == true_day.reindex(ids).to_numpy()).sum())
    print(f"dates: found {found} of {len(ids)}")

    copies = bad_orders[bad_orders["reason"].isin(["exact copy", "older version"])]
    caught = set(copies["order_id"].astype(int))
    ids = set(answers["duplicate_order_ids"])
    print(f"repeats: found {len(caught & ids)} of {len(ids)}, false alarms {len(caught - ids)}")

    orphan_rows = bad_items[bad_items["reason"] == "order does not exist"]
    caught = set(zip(orphan_rows["order_id"].astype(int), orphan_rows["line_no"].astype(int)))
    ids = set(answers["orphan_item_keys"])
    print(f"orphans: found {len(caught & ids)} of {len(ids)}, false alarms {len(caught - ids)}")

    allowed = sorted({c["city"] for c in shop["customers"]})   # the shop's own list of cities
    city, unknown = clean_cities(raw["customers"]["city"], allowed)
    true_city = pd.DataFrame(shop["customers"])["city"]
    print(f"cities: wrong {int((city.notna() & (city != true_city)).sum())}, "
          f"missing {int(city.isna().sum())} (planted {len(answers['missing_city_ids'])}), "
          f"unknown names {int(unknown.sum())}")


if __name__ == "__main__":
    main()
