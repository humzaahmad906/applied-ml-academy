"""Not run on the real data yet. The functions were tried on a small invented table of orders only.

An alarm table as code. Its limits come from ten quiet weeks, then it is replayed on the live weeks,
once as they were and once with injected faults. It is compared with "ring when any feature has PSI above 0.1".

uv pip install numpy pandas scikit-learn pyarrow openpyxl
python code/alarms_lab.py            # needs data/online_retail_II.xlsx, see lesson 10.1
python code/alarms_lab.py --toy      # an invented shop, only to see that the code works
"""
import sys
from dataclasses import dataclass, replace

import pandas as pd

from drift_lab import make_edges, psi
from shop_lab import (FEATURES, SPLITS, break_orders, load_orders, make_rows, predict, snapshot,
                      toy_orders, train_model)

WEEK = pd.Timedelta(days=7)
LIST_SIZE = 100
FAULTS = ("pence", "no_customer", "late_day")
STARTS = ("2011-09-05", "2011-09-19", "2011-10-03")


# ---------- 1. The table ----------
@dataclass(frozen=True)
class Alarm:
    signal: str
    action: str                 # "hold": do not send the list, call the owner now. "look": a task for this week.
    owner: str
    first_step: str
    low: float | None = None    # None: learn the limit from quiet weeks
    high: float | None = None


TABLE = [
    Alarm("list_names", "hold", "ML team", "Open the log of the scoring step", low=LIST_SIZE, high=LIST_SIZE),
    Alarm("hours_since_order", "hold", "data team", "Did yesterday's export arrive?", low=0),
    Alarm("lines_7d", "hold", "data team", "Count lines per day: is one day empty?"),
    Alarm("no_customer_7d", "hold", "data team", "Split the missing share by country", low=0),
    Alarm("price_7d", "hold", "data team", "Compare ten prices with the web shop"),
    Alarm("customers", "look", "ML team", "Compare with the same week last year"),
    Alarm("new_names", "look", "ML team", "Read ten new names and their features"),
    Alarm("mean_p", "look", "ML team", "Split the mean by recency bucket"),
]


def set_limits(table, quiet):
    """Fills the empty limits: the range of the quiet weeks, made wider by its own width."""
    done = []
    for alarm in table:
        low, high = quiet[alarm.signal].min(), quiet[alarm.signal].max()
        done.append(replace(alarm, low=low - (high - low) if alarm.low is None else alarm.low,
                            high=high + (high - low) if alarm.high is None else alarm.high))
    return done


def ringing(table, values, action="hold"):
    """The alarms that ring. A missing value (nan) rings too, because it is not inside the limits."""
    return [a for a in table if a.action == action and not (a.low <= values[a.signal] <= a.high)]


# ---------- 2. The signals ----------
def lowest(orders, as_of, model):
    """The scored rows of one Monday and the customers with the lowest chance to buy again."""
    rows = snapshot(orders, as_of)
    rows["p"] = predict(model, rows)
    return rows, set(rows.sort_values(["p", "customer"])["customer"].head(LIST_SIZE))


def signals(orders, as_of, model):
    """Everything the table needs for one Monday, from data that was there on that Monday."""
    as_of = pd.Timestamp(as_of)
    seen = orders[orders["time"] < as_of]
    week = seen[seen["time"] >= as_of - WEEK]
    rows, chosen = lowest(orders, as_of, model)
    _, before = lowest(orders, as_of - WEEK, model)
    values = {
        "list_names": len(chosen),
        "hours_since_order": (as_of - seen["time"].max()).total_seconds() / 3600,
        "lines_7d": len(week),
        "no_customer_7d": week["customer"].isna().mean(),
        "price_7d": week["price"].median(),
        "customers": len(rows),
        "new_names": len(chosen - before) / LIST_SIZE,
        "mean_p": rows["p"].mean(),
    }
    return values, rows, chosen


# ---------- 3. The noisy rival ----------
def red_features(reference, rows, limit=0.1):
    """The features that a common dashboard would paint red."""
    return [f for f in FEATURES
            if psi(reference[f], rows[f], make_edges(reference[f])) > limit]


# ---------- 4. The replay ----------
def mondays(first, last):
    return list(pd.date_range(first, last, freq="7D"))


def replay(orders, days, model, table, reference):
    """For each Monday: which signals ring, which features are red, and who is on the list."""
    out = {}
    for day in days:
        values, rows, chosen = signals(orders, day, model)
        out[day] = {"hold": {a.signal for a in ringing(table, values)},
                    "look": {a.signal for a in ringing(table, values, "look")},
                    "red": set(red_features(reference, rows)), "list": chosen}
    return out


def lists_sent(broken, clean, kind):
    """Broken lists that go out before the first ring that the clean replay does not have."""
    for sent, day in enumerate(sorted(broken)):
        if broken[day][kind] - clean[day][kind]:
            return sent
    return len(broken)


def main():
    toy = "--toy" in sys.argv
    if toy:
        print("INVENTED ORDERS: these numbers say nothing about any shop.\n")
    orders = toy_orders(customers=1000) if toy else load_orders()
    train = make_rows(orders, "train")
    model = train_model(train)
    quiet_days = mondays(*SPLITS["valid"]) + mondays(*SPLITS["test"])
    quiet = pd.DataFrame([signals(orders, day, model)[0] for day in quiet_days], index=quiet_days)
    table = set_limits(TABLE, quiet)

    print("Limits, from the ten quiet weeks")
    for a in table:
        print(f"   {a.signal:<20}{a.action:<6}quiet {quiet[a.signal].min():>10.3f} to {quiet[a.signal].max():<10.3f}"
              f"limits {a.low:>10.3f} to {a.high:<10.3f}{a.owner}")

    live = mondays(*SPLITS["live"])
    clean = replay(orders, live, model, table, train)
    print("\nLive weeks with no injected fault")
    for day in live:
        print(f"   {day:%Y-%m-%d}  " + "   ".join(f"{k}: {', '.join(sorted(clean[day][k])) or '-'}" for k in ("hold", "look", "red")))
    for kind, name in (("hold", "alarm table"), ("red", "any red feature")):
        print(f"   {name}: rings in {sum(bool(clean[d][kind]) for d in live)} of {len(live)} weeks")

    print("\nInjected faults: broken lists sent before the first new ring")
    print(f"   {'fault':<14}{'starts':<13}{'broken lists':>12}{'alarm table':>13}{'red features':>14}{'names changed, first and last list':>38}")
    for fault in FAULTS:
        for start in STARTS:
            days = [d for d in live if d >= pd.Timestamp(start) + WEEK]
            broken = replay(break_orders(orders, fault, start), days, model, table, train)
            changed = [len(broken[d]["list"] - clean[d]["list"]) for d in (days[0], days[-1])]
            print(f"   {fault:<14}{start:<13}{len(days):>12}{lists_sent(broken, clean, 'hold'):>13}"
                  f"{lists_sent(broken, clean, 'red'):>14}{changed[0]:>30}, {changed[1]}")


if __name__ == "__main__":
    main()
