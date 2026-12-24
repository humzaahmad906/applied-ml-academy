"""Sums and one count for a model design. Not run on the real workbook. Tried on the invented shop on 24 December 2026.

    python code/design_lab.py hand          every sum of the lesson, checked
    python code/design_lab.py count         how many cancelled lines find the sale they cancel? Needs data/online_retail_II.xlsx
    python code/design_lab.py count --toy   the same on the invented shop, only to see that the code works
"""
import argparse
import math
from statistics import NormalDist

import pandas as pd

from shop_lab import SPLITS, load_orders, toy_orders

DAY = pd.Timedelta(days=1)
WEEK = pd.Timedelta(days=7)


# ---------- 1. Is there a label? ----------
def match_returns(lines):
    """For each cancelled line, the number of earlier sale lines that fit.

    A sale fits if it has the same customer and product, and at least the cancelled quantity.
    A cancelled line without a customer fits nothing.
    """
    lines = lines.reset_index(drop=True)
    columns = ["customer", "stock_code", "quantity", "time"]
    returned = lines.loc[lines["cancelled"], columns].rename_axis("line").reset_index()
    sold = lines.loc[~lines["cancelled"] & lines["customer"].notna(), columns]
    pairs = returned.dropna(subset=["customer"]).merge(sold, on=["customer", "stock_code"], suffixes=("", "_sold"))
    fits = pairs[(pairs["time_sold"] < pairs["time"]) & (pairs["quantity_sold"] >= pairs["quantity"].abs())]
    return fits.groupby("line").size().reindex(returned["line"], fill_value=0)


# ---------- 2. What is it worth, and when do we know? ----------
def worth(flagged, right, stopped, saved, leave, margin):
    """Pounds per week. `stopped` is a share of the right ones, `leave` a share of all flagged ones."""
    return right * stopped * saved - flagged * leave * margin


def first_monday(moment):
    """The first Monday at 00:00 that is not before `moment`."""
    moment = pd.Timestamp(moment)
    day = moment.normalize() + (DAY if moment != moment.normalize() else 0 * DAY)
    return day + ((7 - day.dayofweek) % 7) * DAY


def timeline(start, horizon_days=30, gate_weeks=4):
    """When can one list be judged, and when can a retrain first learn from the model's own use?"""
    start, horizon = pd.Timestamp(start), pd.Timedelta(days=horizon_days)
    closes = start + horizon
    judged = first_monday(closes)                      # the first gate week must not overlap the first label
    retrain = first_monday(judged + (gate_weeks - 1) * WEEK + horizon)
    return {"label_closes": closes, "first_judged": judged, "first_retrain": retrain,
            "days_to_retrain": (retrain - start).days}


def people_to_see(p_without, p_with, power=0.8):
    """Size of each group for a two-sided test at 5%, the formula of the lesson on A/B tests."""
    z = NormalDist().inv_cdf(0.975) + NormalDist().inv_cdf(power)
    variance = p_without * (1 - p_without) + p_with * (1 - p_with)
    return math.ceil(z ** 2 * variance / (p_without - p_with) ** 2)


def weeks_to_see(p_without, p_with, per_week_each, power=0.8):
    return math.ceil(people_to_see(p_without, p_with, power) / per_week_each)


# ---------- 3. Commands ----------
def hand():
    """The sums of the lesson. An assert stops the program if one of them is wrong."""
    four = pd.DataFrame({
        "customer": pd.array([7, 7, 7, pd.NA], dtype="Int64"), "stock_code": "MUG",
        "quantity": [12, 6, -6, -12], "cancelled": [False, False, True, True],
        "time": pd.to_datetime(["2011-05-02 10:00", "2011-05-09 10:00", "2011-05-12 10:00", "2011-05-12 11:00"])})
    assert match_returns(four).tolist() == [2, 0]

    values = {"flagged": 100, "right": 24, "stopped": 0.25, "saved": 6, "leave": 0.02, "margin": 15}
    cases = [("the example", {}, 6), ("1 of 100 leaves", {"leave": 0.01}, 21), ("a return costs £20", {"saved": 20}, 90)]
    for name, change, expected in cases:
        week = worth(**{**values, **change})
        assert math.isclose(week, expected)
        print(f"{name:<22} £{week:.0f} a week, £{week * 52:,.0f} a year")
    assert math.isclose(worth(100, 40, 1 / 3, 6, 0.01, 15), 65)
    assert math.isclose(worth(1000, 80, 0.25, 6, 0.02, 15), -180)        # the question for everybody, no model
    assert math.isclose(worth(1000, 80, 0.25, 20, 0.02, 15), 100)

    for days, date, wait in ((30, "2011-12-05", 91), (90, "2012-03-26", 203), (14, "2011-10-24", 49)):
        plan = timeline("2011-09-05", days)
        assert (plan["first_retrain"], plan["days_to_retrain"]) == (pd.Timestamp(date), wait)
        print(f"label after {days} days: first list judged {plan['first_judged']:%d %B %Y}, "
              f"first retrain from own use {plan['first_retrain']:%d %B %Y}, after {wait} days")
    assert timeline("2011-09-05")["first_judged"] == pd.Timestamp("2011-10-10")

    for name, a, b, each, people, weeks in (("flagged orders, 24% to 18%", 0.24, 0.18, 50, 720, 15),
                                            ("all orders, 8% to 6%", 0.08, 0.06, 500, 2551, 6),
                                            ("people who leave, 1% to 3%", 0.01, 0.03, 500, 766, 2)):
        assert (people_to_see(a, b), weeks_to_see(a, b, each)) == (people, weeks)
        print(f"{name}: {people} in each group, {weeks} weeks at {each} a week in each")


def count(orders):
    """Only cancellations from 1 March 2010, so that 90 days of earlier sales exist, and none from later splits."""
    first, end = pd.Timestamp(SPLITS["train"][0]), pd.Timestamp(SPLITS["valid"][0])
    orders = orders[orders["time"] < end].reset_index(drop=True)
    fits = match_returns(orders)
    fits = fits[orders.loc[fits.index, "time"] >= first]
    returned = orders.loc[fits.index]
    print(f"{len(fits)} cancelled lines from {first:%Y-%m-%d} to {end - DAY:%Y-%m-%d}")
    print(f"without a customer number:  {returned['customer'].isna().mean():.1%}")
    for name, share in (("no sale fits", fits == 0), ("exactly one sale fits", fits == 1), ("several sales fit", fits > 1)):
        print(f"{name + ':':<27} {share.mean():.1%}")
    print(f"\nThe ten product codes that are cancelled most often:\n{returned['stock_code'].value_counts().head(10).to_string()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["hand", "count"])
    parser.add_argument("--toy", action="store_true", help="use the invented shop")
    args = parser.parse_args()
    if args.command == "hand":
        hand()
        return
    if args.toy:
        print("INVENTED ORDERS: these numbers say nothing about any shop.")
    count(toy_orders() if args.toy else load_orders())


if __name__ == "__main__":
    main()
