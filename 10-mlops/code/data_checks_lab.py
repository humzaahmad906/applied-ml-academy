"""Lesson 10.6: checks on a batch of orders before it reaches the model.

The experiment has not been run yet. The checks and all commands were tried on made-up order
tables only, never on the real workbook.

    python code/data_checks_lab.py hand       # the lesson's sums, no data needed
    python code/data_checks_lab.py overlap    # do the sheets of the workbook share dates and lines?
    python code/data_checks_lab.py quiet      # false alarms on training weeks, for several limits k
    python code/data_checks_lab.py lab        # clean weeks and three injected faults

All but `hand` need data/online_retail_II.xlsx (lesson 10.1).
"""
import re
import sys

import numpy as np
import pandas as pd

DAY = pd.Timedelta(days=1)
K = 5                    # width of the usual range, in median distances
SHARE_FLOOR = 0.005      # a share may always move by K times this much
VOLUME_FLOOR = 0.10      # the same for the logarithm of the lines per day
MIN_GROUP = 50           # below this many lines, a share says too little
PRICE_FACTOR = 10        # "far from the usual price" of the same product
PRICE_SHARE = 0.05       # this share of far-off prices breaks the rule
OPEN_SHARE = 0.8         # a weekday is usual if the shop traded on this share of them


def share(flags):
    return float(flags.mean()) if len(flags) >= MIN_GROUP else np.nan


def statistics(lines, days):
    """The numbers we compare between batches. `days` is the length of the batch."""
    uk = lines["country"] == "United Kingdom"
    missing = lines["customer"].isna()
    sold = ~lines["cancelled"].astype(bool)
    return {
        "lines per day": len(lines) / days,
        "share of lines from outside the UK": share(~uk),
        "share without a customer, UK lines": share(missing[uk]),
        "share without a customer, other lines": share(missing[~uk]),
        "share of cancelled lines": share(~sold),
        "share of sold lines with a quantity of zero or less": share(lines["quantity"][sold] <= 0),
        "share of lines with a price of zero or less": share(lines["price"] <= 0),
        "share of exact repeats of another line": share(lines.duplicated()),
    }


def usual_range(history, k=K, floor=SHARE_FLOOR):
    """Median plus and minus k median distances, as in lesson 3.24."""
    middle = np.median(history)
    distance = max(np.median(np.abs(np.asarray(history) - middle)), floor)
    return middle - k * distance, middle + k * distance


def reference_blocks(reference, days):
    """Cuts the reference, from its end backwards, into blocks as long as the batch."""
    first, end = reference["time"].min().normalize(), reference["time"].max().normalize() + DAY
    days = max(1, min(days, (end - first).days // 8))
    number = ((end - reference["time"]) / DAY // days).astype(int)
    full = (end - first).days // days
    return [statistics(lines, days) for i, lines in reference.groupby(number) if i < full]


def broken_shape(new, reference):
    problems = []
    missing = [c for c in reference.columns if c not in new.columns]
    extra = [c for c in new.columns if c not in reference.columns]
    if missing:
        problems.append(f"Columns are missing: {', '.join(missing)}.")
    if extra:
        problems.append(f"Unknown columns: {', '.join(extra)}.")
    for name in reference.columns.intersection(new.columns):
        if new[name].dtype != reference[name].dtype:
            problems.append(f"Column {name} has type {new[name].dtype}, "
                            f"not {reference[name].dtype}.")
    if new.empty:
        problems.append("The batch has no lines.")
    return problems


def broken_time(new, reference, end):
    problems = []
    if new["time"].isna().any():
        problems.append(f"{int(new['time'].isna().sum())} lines have no time.")
    late = int((new["time"] >= end).sum())
    if late:
        problems.append(f"{late} lines are dated after the end of the batch.")
    seen = np.intersect1d(new["invoice"].unique(), reference["invoice"].unique())
    if len(seen):
        problems.append(f"{len(seen)} invoices are already in the reference.")
    return problems


def broken_calendar(new, reference, until):
    """Looks for usual trading days without a single line."""
    traded = pd.DatetimeIndex(reference["time"].dt.normalize().unique())
    calendar = pd.date_range(traded.min(), traded.max())
    open_share = pd.Series(calendar.isin(traded)).groupby(calendar.dayofweek).mean()
    usual = set(open_share.index[open_share >= OPEN_SHARE])
    present = pd.DatetimeIndex(new["time"].dt.normalize().unique())
    problems = []
    if until is None:
        # Without the end of the batch we can only ask about a batch of about a week or more.
        silent = usual - set(present.dayofweek) if present.dayofweek.nunique() >= 4 else set()
    else:
        days = pd.date_range(present.min(), until - DAY)
        silent = {w for w in usual if (d := days[days.dayofweek == w]).size
                  and (~d.isin(present)).mean() >= 0.5}
        expected = days[days.dayofweek.isin(list(usual))]
        if len(expected) and present.max() < expected.max():
            problems.append(f"The newest line is from {present.max().date()}, "
                            f"but {expected.max().date()} is a usual trading day.")
    for weekday in sorted(silent):
        name = pd.Timestamp(2024, 1, 1 + weekday).day_name()
        problems.append(f"Usual trading days without any line: {name}.")
    return problems


def broken_prices(new, reference):
    usual = reference[reference["price"] > 0].groupby("stock_code")["price"].median()
    ratio = (new["price"] / new["stock_code"].map(usual)).astype(float)
    ratio = ratio[ratio > 0]
    far = share((ratio > PRICE_FACTOR) | (ratio < 1 / PRICE_FACTOR))
    if far > PRICE_SHARE:
        return [f"{far:.1%} of the prices are more than {PRICE_FACTOR} times away from "
                f"the usual price of the same product."]
    return []


def broken_ranges(new, reference, days, k):
    now, blocks, problems = statistics(new, days), reference_blocks(reference, days), []
    for name, value in now.items():
        history = [b[name] for b in blocks if not np.isnan(b[name])]
        if np.isnan(value) or len(history) < 5:
            continue
        if name == "lines per day":
            history = [h for h in history if h > 0]
            low, high = np.exp(usual_range(np.log(history), k, VOLUME_FLOOR))
            shown = f"{value:,.0f}, usually {low:,.0f} to {high:,.0f}"
        else:
            low, high = usual_range(history, k)
            shown = f"{value:.1%}, usually {max(low, 0):.1%} to {min(high, 1):.1%}"
        if not low <= value <= high:
            problems.append(f"Unusual {name}: {shown}.")
    return problems


def check_orders(new, reference, until=None, k=K):
    """One plain sentence per broken rule, an empty list if the batch is clean.

    new        the lines that just arrived
    reference  the accepted lines from before the batch, best the ones the model was trained on
    until      the end of the batch, for example Monday 00:00. Give it whenever you know it:
               without it, a missing last day can only be noticed in batches of a week or more.
    """
    problems = broken_shape(new, reference)
    if problems:
        return problems
    first = new["time"].min().normalize()
    end = pd.Timestamp(until) if until is not None else new["time"].max().normalize() + DAY
    days = max(1, int(np.ceil((end - first) / DAY)))
    return (broken_time(new, reference, end)
            + broken_calendar(new, reference, pd.Timestamp(until) if until is not None else None)
            + broken_prices(new, reference)
            + broken_ranges(new, reference, days, k))


# ---------- the lesson's commands ----------

def hand():
    lines, missing, per_invoice = 10_000, 0.22, 20
    for name, units in (("every line on its own", lines),
                        ("whole invoices of 20 lines", lines / per_invoice)):
        sd = np.sqrt(missing * (1 - missing) / units)
        print(f"{name}: one standard deviation {sd:.2%}, limit {missing + 3 * sd:.1%}")
    print("lines per day, middle 1,500 and typical factor 1.25:",
          f"{1500 / 1.25 ** 5:,.0f} to {1500 * 1.25 ** 5:,.0f}")
    lost = 780                                  # known customers among 800 lines from abroad
    print(f"foreign customers lost: overall {(2200 + lost) / lines:.1%}, "
          f"their own share {20 / 800:.1%} to {(20 + lost) / 800:.0%}")


def overlap(path="data/online_retail_II.xlsx"):
    from shop_lab import _clean_sheet
    sheets = [_clean_sheet(s) for s in pd.read_excel(path, sheet_name=None).values()]
    sheets = sorted(sheets, key=lambda s: s["time"].min())
    for number, sheet in enumerate(sheets, start=1):
        print(f"sheet {number}: {len(sheet)} lines, {sheet['time'].min()} to {sheet['time'].max()}")
    for this, following in zip(sheets, sheets[1:]):
        both = this[this["time"] >= following["time"].min()]
        found = both.merge(following.drop_duplicates(), how="left", indicator=True)["_merge"]
        print(f"lines of the earlier sheet in the shared time: {len(both)}, "
              f"also in the later sheet: {(found == 'both').sum()}")
        repeats = pd.concat([this[this["time"] < following["time"].min()], following])
        print(f"exact repeats left after cutting the earlier sheet: {repeats.duplicated().sum()}")


def week_before(orders, monday):
    return orders[(orders["time"] >= monday - 7 * DAY) & (orders["time"] < monday)]


def quiet(orders):
    """Every sentence on an untouched training week is a false alarm, or a real surprise."""
    mondays = pd.date_range("2010-12-06", "2011-04-25", freq="7D")
    for k in (3, 4, 5, 6, 8):
        ringing, sentences = 0, []
        for monday in mondays:
            before = orders[orders["time"] < monday - 7 * DAY]
            found = check_orders(week_before(orders, monday), before, monday, k)
            ringing += bool(found)
            sentences += [f"  {monday.date()}: {s}" for s in found]
        print(f"\nk = {k}: {ringing} of {len(mondays)} weeks ring")
        print("\n".join(sentences))


def rules(sentences):
    """The rule behind each sentence: its text without the numbers."""
    return {re.sub(r"\d[\d.,-]*", "N", s.split(":")[0]) for s in sentences}


def lab(orders, k=K):
    from shop_lab import break_orders
    reference = orders[orders["time"] < "2011-04-27"]       # the last training label closes here
    mondays = pd.date_range("2011-05-09", "2011-08-29", freq="7D")
    ringing, caught = 0, {}
    for monday in mondays:
        batch = week_before(orders, monday)
        clean = check_orders(batch, reference, monday, k)
        ringing += bool(clean)
        for sentence in clean:
            print(f"clean week before {monday.date()}: {sentence}")
        for fault in ("pence", "no_customer", "late_day"):
            for since, days in (("whole week", 7), ("from Thursday", 4)):
                broken = break_orders(batch, fault, monday - days * DAY)
                fresh = rules(check_orders(broken, reference, monday, k)) - rules(clean)
                row = caught.setdefault((fault, since), {"all rules": 0, "count only": 0,
                                                         "which": set()})
                row["all rules"] += bool(fresh)
                row["count only"] += "Unusual lines per day" in fresh
                row["which"] |= fresh
    print(f"\nk = {k}: {ringing} of {len(mondays)} clean weeks ring")
    for (fault, since), row in caught.items():
        print(f"{fault}, {since}: caught in {row['all rules']} of {len(mondays)} weeks, "
              f"by the line count alone in {row['count only']}")
        for rule in sorted(row["which"]):
            print(f"    {rule}")


def main():
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "hand":
        hand()
    elif command == "overlap":
        overlap()
    elif command in ("quiet", "lab"):
        from shop_lab import load_orders
        orders = load_orders()
        if command == "quiet":
            quiet(orders)
        else:
            lab(orders, float(sys.argv[2]) if len(sys.argv) > 2 else K)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
